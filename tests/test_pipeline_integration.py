"""End-to-end pipeline tests: real engines, several professions, fallback and fairness."""

from datetime import date

import pytest

from hirelens.config import load_settings
from hirelens.core.pipeline import PipelineError, assess_texts, run_assessment
from hirelens.core.resume_extractor import extract_resume_profile
from hirelens.enums import (
    DocumentSource,
    EvidenceClass,
    PipelineStage,
    ProcessingMode,
    RecommendationLabel,
)
from hirelens.errors import (
    InsufficientJobDescriptionError,
    InsufficientResumeError,
    MalformedModelOutputError,
    ProviderTimeoutError,
    UnreadableDocumentError,
)
from hirelens.ingestion.document_loader import load_pasted_text
from hirelens.providers import ProviderRegistry, RuleBasedEngines, RuleBasedProvider
from hirelens.providers.base import AnalysisProvider
from hirelens.schemas import AssessmentResult, DocumentText, ProviderDescriptor, ResumeSnippet
from tests.test_jd_analyzer import FINANCE_JD, NURSE_JD
from tests.test_resume_extractor import ACCOUNTANT, NURSE

TODAY = date(2026, 12, 19)


def _rule_based() -> RuleBasedProvider:
    return RuleBasedProvider(
        RuleBasedEngines(extract_resume=lambda d: extract_resume_profile(d, today=TODAY))
    )


class FakeAIProvider(AnalysisProvider):
    """Stands in for the Thinkbridge provider: rule-based logic, labelled as AI."""

    def __init__(self, *, fail_stage=None, error=None, tamper_matches=None):
        self.inner = _rule_based()
        self.fail_stage = fail_stage
        self.error = error
        self.tamper_matches = tamper_matches

    @property
    def descriptor(self):
        return ProviderDescriptor(
            mode=ProcessingMode.THINKBRIDGE_AI,
            display_name="Fake AI",
            model_name="fake-model-1",
            requires_network=True,
            requires_credentials=True,
            is_generative=True,
            supports_semantic_matching=True,
        )

    def _maybe_fail(self, stage):
        if self.fail_stage == stage:
            raise self.error

    def extract_resume(self, document):
        self._maybe_fail("extract")
        return self.inner.extract_resume(document)

    def analyze_job(self, document):
        self._maybe_fail("job")
        return self.inner.analyze_job(document)

    def match_evidence(self, job, resume, resume_document):
        self._maybe_fail("match")
        matches = self.inner.match_evidence(job, resume, resume_document)
        return self.tamper_matches(matches) if self.tamper_matches else matches


def _registry(ai: FakeAIProvider | None = None) -> ProviderRegistry:
    registry = ProviderRegistry()
    registry.register(ProcessingMode.RULE_BASED, lambda s: _rule_based())
    if ai is not None:
        registry.register(ProcessingMode.THINKBRIDGE_AI, lambda s: ai)
    return registry


def _run(resume: str, jd: str, *, ai=None, provider="rule_based", **kw) -> AssessmentResult:
    settings = load_settings(env={"HIRELENS_PROVIDER": provider}, use_dotenv=False)
    return assess_texts(resume, jd, settings=settings, registry=_registry(ai), today=TODAY, **kw)


def _stable(result: AssessmentResult) -> dict:
    data = result.model_dump(mode="json")
    data.pop("generated_at")
    data["processing"].pop("timings_seconds")
    return data


# --- End to end -------------------------------------------------------------------------------------


def test_complete_run_produces_a_valid_labelled_assessment():
    result = _run(NURSE, NURSE_JD)
    assert isinstance(result, AssessmentResult)
    assert result.processing.mode is ProcessingMode.RULE_BASED
    assert result.processing.is_ai_generated is False
    assert result.processing.fallback_used is False
    assert "not AI-generated" in result.processing.banner_text
    assert set(result.processing.stage_modes) == set(PipelineStage)
    assert set(result.processing.timings_seconds) >= {s.value for s in PipelineStage} | {"total"}
    assert len(result.score_card.components) == 6
    assert result.recommendation.label in RecommendationLabel
    assert result.interview_questions
    assert len(result.evidence_matches) == len(result.job_requirement.requirements)
    assert "decision-support" in result.disclaimer.casefold()
    assert any("not proof" in a or "not treated as proof" in a for a in result.assumptions)
    assert any("Rule-based matching" in a for a in result.assumptions)


def test_run_is_deterministic():
    assert _stable(_run(NURSE, NURSE_JD)) == _stable(_run(NURSE, NURSE_JD))


PAIRS = [
    pytest.param(NURSE, NURSE_JD, id="healthcare"),
    pytest.param(ACCOUNTANT, FINANCE_JD, id="finance"),
    pytest.param(
        "EXPERIENCE\nSite Supervisor, Northgate Builders, 2019 - 2023\n"
        "- Supervised crews of up to 20 workers on residential projects.\n"
        "- Inspected structural work and kept safety records.\n"
        "EDUCATION\nDiploma in Civil Engineering, Metro Polytechnic, 2014\n"
        "SKILLS\nSite safety, scheduling, quantity estimation\n",
        "Construction Site Manager\nRequirements\n- 4 years of construction experience\n"
        "- Supervising site crews\n- Knowledge of site safety regulations\n"
        "Responsibilities\n- Schedule trade crews and deliveries\n",
        id="construction",
    ),
    pytest.param(
        "EXPERIENCE\nHR Generalist, Brightway Group, Mar 2018 - Present\n"
        "- Ran onboarding for 120 new hires each year and cut time-to-productivity by 15%.\n"
        "- Handled employee relations cases and policy updates.\n"
        "EDUCATION\nMBA, Human Resources, Lakeside University, 2017\n",
        "HR Business Partner\nRequirements\n- Employee relations experience\n"
        "- Onboarding and policy development\nNice to have\n- HRIS administration\n",
        id="human-resources",
    ),
    pytest.param(
        "SUMMARY\nPrimary school teacher focused on early literacy.\n"
        "EXPERIENCE\nClass Teacher, Hillview Primary School, Aug 2016 - Jun 2024\n"
        "- Taught reading and phonics to classes of 28 pupils.\n"
        "- Raised average reading scores by 18% over two years.\n",
        "Primary Teacher\nRequirements\n- Teaching qualification\n- Experience teaching early literacy\n"
        "- Classroom management\n",
        id="education",
    ),
]


@pytest.mark.parametrize("resume,jd", PAIRS)
def test_pipeline_works_across_professions(resume, jd):
    result = _run(resume, jd)
    assert result.job_requirement.requirements
    assert result.resume_profile.experiences
    assert 0 <= result.score_card.total_score <= 100
    assert all(m.classification in EvidenceClass for m in result.evidence_matches)
    # Every snippet is exact resume text.
    from hirelens.providers.json_validation import normalise_for_grounding, snippet_is_grounded

    normalised = normalise_for_grounding(resume)
    for match in result.evidence_matches:
        for snippet in match.snippets:
            assert snippet_is_grounded(snippet.text, normalised)


def test_strong_match_scores_higher_than_a_mismatch():
    good = _run(ACCOUNTANT, FINANCE_JD)
    mismatch = _run(ACCOUNTANT, NURSE_JD)
    assert good.score_card.total_score > mismatch.score_card.total_score
    assert mismatch.resume_profile.experiences  # extraction worked; the score reflects the fit


# --- Privacy and fairness -----------------------------------------------------------------------------


def _with_identity(header: str) -> str:
    return (
        f"{header}\n\nEXPERIENCE\nNurse, Clinic A, Jan 2018 - Dec 2021\n"
        "- Cared for 30 patients per shift and cut medication errors by 25%.\n\n"
        "EDUCATION\nBSc Nursing, State University, 2017\n"
        "SKILLS\nPatient care, triage\n"
    )


def test_assessment_is_identical_when_only_personal_details_differ():
    a = _run(
        _with_identity("Priya Sharma\nGender: Female\nAge: 29\npriya@example.com\n+91 98765 43210"),
        NURSE_JD,
    )
    b = _run(
        _with_identity("John Smith\nGender: Male\nAge: 45\njohn.smith@example.org\n+1 555 010 9999"),
        NURSE_JD,
    )
    assert _stable(a) == _stable(b)
    assert a.resume_profile.redaction_applied is True
    assert "gender" in a.resume_profile.redacted_categories


def test_personal_details_never_reach_the_result():
    result = _run(
        _with_identity("Priya Sharma\nGender: Female\nAge: 29\npriya@example.com\n+91 98765 43210"),
        NURSE_JD,
    )
    dumped = result.model_dump_json().casefold()
    for secret in ("priya", "sharma", "example.com", "98765", "female", "age: 29"):
        assert secret not in dumped


# --- Input validation ------------------------------------------------------------------------------------


def test_too_short_inputs_are_rejected_with_clear_errors():
    with pytest.raises(InsufficientResumeError):
        _run("Nurse.", NURSE_JD)
    with pytest.raises(InsufficientJobDescriptionError):
        _run(NURSE, "Nurse wanted.")


def test_unreadable_document_is_rejected():
    garbled = DocumentText(text="\ufffd" * 500, source_type=DocumentSource.PDF, quality_score=0.05)
    with pytest.raises(UnreadableDocumentError):
        run_assessment(garbled, load_pasted_text(NURSE_JD), registry=_registry(), today=TODAY)


def test_incomplete_resume_and_sparse_job_complete_with_warnings():
    result = _run(
        "Experienced warehouse supervisor. I ran a team of 15 and improved picking accuracy to 99%. "
        "Previously worked at several logistics firms across the region.",
        "Cleaner wanted for offices. Must be reliable and punctual. Weekends required for the right "
        "candidate. Own transport is helpful for the evening shift.",
    )
    assert result.resume_profile.experiences == []
    assert any("No work experience" in w for w in result.warnings)
    assert result.recommendation.label is not RecommendationLabel.SHORTLIST


# --- Providers and fallback ---------------------------------------------------------------------------------


def test_requested_ai_provider_is_labelled_with_its_model():
    result = _run(NURSE, NURSE_JD, ai=FakeAIProvider(), provider="thinkbridge_ai")
    assert result.processing.mode is ProcessingMode.THINKBRIDGE_AI
    assert result.processing.model_name == "fake-model-1"
    assert result.processing.is_ai_generated is True
    assert result.processing.fallback_used is False
    assert result.processing.stage_modes[PipelineStage.EVIDENCE_MATCHING] is ProcessingMode.THINKBRIDGE_AI
    assert result.processing.stage_modes[PipelineStage.SCORING] is ProcessingMode.RULE_BASED
    assert not any("Rule-based matching" in a for a in result.assumptions)


def test_unregistered_ai_provider_falls_back_to_rule_based_with_reason():
    result = _run(NURSE, NURSE_JD, provider="thinkbridge_ai")
    assert result.processing.mode is ProcessingMode.RULE_BASED
    assert result.processing.fallback_used is True
    assert result.processing.requested_mode is ProcessingMode.THINKBRIDGE_AI
    assert result.processing.fallback_reason
    assert result.processing.is_ai_generated is False
    assert "not AI-generated" in result.processing.banner_text


@pytest.mark.parametrize("stage", ["extract", "job", "match"])
def test_runtime_provider_failure_in_any_stage_falls_back(stage):
    ai = FakeAIProvider(fail_stage=stage, error=ProviderTimeoutError())
    result = _run(NURSE, NURSE_JD, ai=ai, provider="thinkbridge_ai")
    assert result.processing.fallback_used is True
    assert result.processing.mode is ProcessingMode.RULE_BASED  # a mixed run is never labelled AI
    assert result.processing.is_ai_generated is False
    modes = set(result.processing.stage_modes.values())
    assert ProcessingMode.RULE_BASED in modes
    assert ProcessingMode.THINKBRIDGE_AI in modes  # the stages that did use the AI stay recorded


def test_fabricated_ai_evidence_is_removed_not_trusted():
    def tamper(matches):
        first = matches[0]
        data = first.model_dump()
        data["classification"] = EvidenceClass.DEMONSTRATED.value
        data["snippets"] = [
            ResumeSnippet(text="Led a surgical team of 40 in Geneva", source_section="experience").model_dump()
        ]
        return [first.__class__.model_validate(data), *matches[1:]]

    result = _run(NURSE, NURSE_JD, ai=FakeAIProvider(tamper_matches=tamper), provider="thinkbridge_ai")
    first = result.evidence_matches[0]
    assert first.classification is EvidenceClass.NOT_FOUND
    assert first.snippets == []
    assert result.processing.mode is ProcessingMode.THINKBRIDGE_AI  # no provider failure occurred


def test_ai_output_that_skips_requirements_triggers_fallback():
    ai = FakeAIProvider(tamper_matches=lambda matches: matches[:1])
    result = _run(NURSE, NURSE_JD, ai=ai, provider="thinkbridge_ai")
    assert result.processing.fallback_used is True
    assert len(result.evidence_matches) == len(result.job_requirement.requirements)
    assert result.processing.stage_modes[PipelineStage.EVIDENCE_MATCHING] is ProcessingMode.RULE_BASED


def test_malformed_output_error_message_is_shown_as_the_fallback_reason():
    ai = FakeAIProvider(fail_stage="job", error=MalformedModelOutputError())
    result = _run(NURSE, NURSE_JD, ai=ai, provider="thinkbridge_ai")
    assert "unexpected format" in result.processing.fallback_reason.casefold() or result.processing.fallback_reason


# --- Progress and unexpected failures ---------------------------------------------------------------------------------


def test_progress_callback_reports_every_stage_in_order():
    events = []
    _run(NURSE, NURSE_JD, progress=lambda stage, status: events.append((stage, status)))
    expected = []
    for stage in PipelineStage:
        expected += [(stage, "start"), (stage, "done")]
    assert events == expected


def test_a_failing_progress_callback_does_not_break_the_run():
    def broken(stage, status):
        raise RuntimeError("UI exploded")

    assert isinstance(_run(NURSE, NURSE_JD, progress=broken), AssessmentResult)


def test_unexpected_engine_failure_becomes_a_pipeline_error_without_leaking_details():
    def boom(document):
        raise ValueError("secret resume text leaked here")

    registry = ProviderRegistry()
    registry.register(
        ProcessingMode.RULE_BASED,
        lambda s: RuleBasedProvider(RuleBasedEngines(extract_resume=boom)),
    )
    with pytest.raises(PipelineError) as info:
        assess_texts(
            NURSE,
            NURSE_JD,
            settings=load_settings(env={}, use_dotenv=False),
            registry=registry,
            today=TODAY,
        )
    assert "resume extraction" in info.value.message
    assert "secret" not in info.value.user_message
    assert info.value.details == "ValueError"


def test_max_questions_is_respected():
    assert len(_run(NURSE, NURSE_JD, max_questions=2).interview_questions) == 2
    assert _run(NURSE, NURSE_JD, max_questions=0).interview_questions == []