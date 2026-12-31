"""End-to-end assessment pipeline.

Order of work:

1. check the inputs are readable and long enough
2. redact personal details from the resume (before any analysis or provider call)
3. choose a provider (with a recorded, labelled fallback)
4. resume extraction, job description analysis and evidence matching (provider stages)
5. scoring, recommendation and interview guidance (deterministic Python)
6. assemble one validated ``AssessmentResult``

Provider output is verified before use: snippets must occur in the resume and every
requirement must be assessed. If that fails, the stage is repeated with the rule-based
provider and the result says so. Scoring and decisions never depend on a provider.
"""

import logging
import time
from collections.abc import Callable
from datetime import date

from hirelens.config import AppSettings, load_settings
from hirelens.core.decision_engine import recommend_decision
from hirelens.core.interview_generator import generate_interview_questions
from hirelens.core.scoring_engine import score_candidate
from hirelens.enums import PipelineStage, ProcessingMode
from hirelens.errors import HireLensError
from hirelens.ingestion.document_loader import load_pasted_text
from hirelens.ingestion.text_quality import require_sufficient_jd, require_sufficient_resume
from hirelens.privacy.redaction import redact_document
from hirelens.providers.base import AnalysisProvider
from hirelens.providers.json_validation import validate_evidence_output
from hirelens.providers.registry import ProviderRegistry, build_default_registry
from hirelens.providers.selection import (
    ProviderSelection,
    StageOutcome,
    build_processing_info,
    run_with_fallback,
    select_provider,
)
from hirelens.schemas import (
    AssessmentResult,
    DocumentText,
    EvidenceMatch,
    JobRequirement,
    ResumeProfile,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[PipelineStage, str], None]
"""Called as ``callback(stage, "start")`` and ``callback(stage, "done")``."""

DEFAULT_MAX_QUESTIONS = 8

_DETERMINISTIC = "Deterministic Python"
STAGE_LABELS: dict[PipelineStage, str] = {
    PipelineStage.RESUME_EXTRACTION: "resume extraction",
    PipelineStage.JD_ANALYSIS: "job description analysis",
    PipelineStage.EVIDENCE_MATCHING: "evidence matching",
    PipelineStage.SCORING: "scoring",
    PipelineStage.DECISION: "the recommendation step",
    PipelineStage.INTERVIEW_GUIDANCE: "interview guidance",
}


class PipelineError(HireLensError):
    """An unexpected failure inside a pipeline stage (not an input or provider problem)."""

    default_message = "The assessment could not be completed."


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _build_assumptions(matching_mode: ProcessingMode) -> list[str]:
    assumptions = [
        "Missing evidence in a resume is reported as 'not evidenced'. It is not treated as proof "
        "that the candidate lacks the ability.",
        "Employment gaps are reported as neutral facts and do not change the score.",
        "Name, gender, age, photograph and other personal characteristics are removed before "
        "analysis and are never used for scoring.",
        "Only the resume text and job description supplied were used. No availability, salary, "
        "references or background-check results were assumed.",
        "This is decision support. The final hiring decision rests with people.",
    ]
    if matching_mode is ProcessingMode.RULE_BASED:
        assumptions.append(
            "Rule-based matching compares wording (including simple synonyms for common verbs). "
            "It can miss equivalent experience described in very different words, so unmatched "
            "requirements deserve a human check."
        )
    elif matching_mode is ProcessingMode.LOCAL_EMBEDDING:
        assumptions.append(
            "Evidence matching used a local embedding model, which measures similarity of "
            "meaning. It is not generative AI. Resume extraction and job description analysis "
            "used rule-based methods. Similarity can overstate a link between related but "
            "different activities, so check key matches against the quoted evidence."
        )
    return assumptions


def run_assessment(
    resume_document: DocumentText,
    job_document: DocumentText,
    *,
    settings: AppSettings | None = None,
    registry: ProviderRegistry | None = None,
    selection: ProviderSelection | None = None,
    today: date | None = None,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
    progress: ProgressCallback | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> AssessmentResult:
    """Assess one resume against one job description.

    Raises:
        DocumentError subclasses: unreadable or too-short input (shown to the user).
        ProviderError subclasses: a provider failed and no fallback was possible.
        PipelineError: any other unexpected failure, naming the stage.
    """
    today = today or date.today()
    timings: dict[str, float] = {}
    outcomes: dict[PipelineStage, StageOutcome] = {}
    warnings: list[str] = []
    started = clock()

    def notify(stage: PipelineStage, status: str) -> None:
        if progress is None:
            return
        try:
            progress(stage, status)
        except Exception:  # noqa: BLE001 - a UI callback must not break the assessment
            logger.exception("Progress callback failed")

    def timed(stage: PipelineStage, work: Callable[[], object]) -> object:
        notify(stage, "start")
        stage_start = clock()
        try:
            return work()
        except HireLensError:
            raise
        except Exception as exc:
            logger.exception("Unexpected failure in stage %s", stage.value)
            raise PipelineError(
                f"An unexpected error occurred during {STAGE_LABELS[stage]}.",
                hint="Please try again. If it keeps happening, try different input files.",
                details=type(exc).__name__,
            ) from exc
        finally:
            timings[stage.value] = round(clock() - stage_start, 4)
            notify(stage, "done")

    # --- Inputs and privacy -------------------------------------------------------------------------
    require_sufficient_resume(resume_document)
    require_sufficient_jd(job_document)
    redacted_resume, redaction = redact_document(resume_document)
    warnings.extend(f"Resume: {w}" for w in resume_document.warnings)
    warnings.extend(f"Job description: {w}" for w in job_document.warnings)
    warnings.extend(redaction.warnings)

    # --- Provider ---------------------------------------------------------------------------------------------
    settings = settings or load_settings()
    if selection is None:
        selection = select_provider(settings, registry or build_default_registry())

    # --- Provider-backed stages --------------------------------------------------------------------------------
    def provider_stage(stage: PipelineStage, operation: Callable[[AnalysisProvider], object]):
        outcome = timed(stage, lambda: run_with_fallback(selection, operation, stage))
        outcomes[stage] = outcome
        return outcome.result

    profile: ResumeProfile = provider_stage(
        PipelineStage.RESUME_EXTRACTION, lambda p: p.extract_resume(redacted_resume)
    )
    profile = profile.model_copy(
        update={
            "redaction_applied": redaction.redaction_applied,
            "redacted_categories": redaction.categories,
        }
    )
    job: JobRequirement = provider_stage(
        PipelineStage.JD_ANALYSIS, lambda p: p.analyze_job(job_document)
    )

    reconcile_warnings: list[str] = []

    def match_and_verify(provider: AnalysisProvider) -> list[EvidenceMatch]:
        raw = provider.match_evidence(job, profile, redacted_resume)
        checked = validate_evidence_output(job, raw, redacted_resume.text, require_complete=True)
        reconcile_warnings[:] = checked.warnings
        return checked.matches

    matches: list[EvidenceMatch] = provider_stage(PipelineStage.EVIDENCE_MATCHING, match_and_verify)
    warnings.extend(reconcile_warnings)

    # --- Deterministic stages ----------------------------------------------------------------------------------------
    def deterministic(stage: PipelineStage, work: Callable[[], object]):
        result = timed(stage, work)
        outcomes[stage] = StageOutcome(
            result=None, mode=ProcessingMode.RULE_BASED, provider_name=_DETERMINISTIC
        )
        return result

    score_card = deterministic(
        PipelineStage.SCORING, lambda: score_candidate(job, profile, matches, today=today)
    )
    recommendation = deterministic(
        PipelineStage.DECISION,
        lambda: recommend_decision(
            job, profile, matches, score_card, document_quality=redacted_resume.quality_score
        ),
    )
    questions = deterministic(
        PipelineStage.INTERVIEW_GUIDANCE,
        lambda: generate_interview_questions(job, profile, matches, max_questions=max_questions),
    )

    # --- Assemble --------------------------------------------------------------------------------------------------------------
    warnings.extend(profile.extraction_warnings)
    warnings.extend(job.jd_warnings)
    timings["total"] = round(clock() - started, 4)
    processing = build_processing_info(selection, outcomes, timings)
    matching_mode = outcomes[PipelineStage.EVIDENCE_MATCHING].mode

    return AssessmentResult(
        processing=processing,
        resume_profile=profile,
        job_requirement=job,
        evidence_matches=matches,
        score_card=score_card,
        recommendation=recommendation,
        interview_questions=questions,
        warnings=_dedupe(warnings),
        assumptions=_build_assumptions(matching_mode),
    )


def assess_texts(resume_text: str, job_text: str, **kwargs) -> AssessmentResult:
    """Convenience wrapper for pasted text (used by tests, samples and scripts)."""
    return run_assessment(load_pasted_text(resume_text), load_pasted_text(job_text), **kwargs)


__all__ = ["STAGE_LABELS", "PipelineError", "assess_texts", "run_assessment"]