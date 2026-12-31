"""Evidence matching that adds semantic similarity to the rule-based matcher.

How it works
------------
1. The rule-based matcher runs first. Its result is the baseline.
2. Requirements and resume passages are embedded locally. For each requirement, the
   most similar passages are found by cosine similarity.
3. A classification may only be *raised* (for example NOT_FOUND to PARTIALLY_DEMONSTRATED)
   and only when the supporting passage is described work in a substantive resume
   section. It is never lowered.

Guardrails (the same principles as the rule-based matcher)
----------------------------------------------------------
* Skills lists and keyword lines never count as demonstrated work, so repetition
  cannot inflate a result.
* Constraints (licences, location, schedule and similar) are never upgraded by
  similarity. "Nurse" is semantically close to "nursing licence" but is not one.
* Every snippet is quoted from the resume and re-verified by the pipeline.
* Similarity measures closeness of meaning, not proof, so confidence is capped below
  the rule-based ceiling and every upgraded explanation says so.

The cosine thresholds below are starting values for sentence-embedding models such as
all-MiniLM-L6-v2. They are configurable and should be checked against real
resumes before being relied on.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from hirelens.core.evidence_matcher import (
    _SUBSTANTIVE_SECTIONS,
    _extract_passages,
    _Passage,
    _safe_snippet_text,
    match_requirements,
)
from hirelens.enums import EvidenceClass, RequirementCategory, ResumeSection
from hirelens.nlp.text_utils import strip_redaction_markers
from hirelens.providers.embedding_encoder import TextEncoder, cosine, encode_normalised
from hirelens.providers.json_validation import validate_evidence_output
from hirelens.schemas import (
    DocumentText,
    EvidenceMatch,
    JobRequirement,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
)

_RANK = {
    EvidenceClass.NOT_FOUND: 0,
    EvidenceClass.LISTED_WITHOUT_EVIDENCE: 1,
    EvidenceClass.UNCERTAIN: 2,
    EvidenceClass.PARTIALLY_DEMONSTRATED: 3,
    EvidenceClass.DEMONSTRATED: 4,
}
_MAX_SNIPPETS = 3
_MAX_PASSAGES = 400


@dataclass(frozen=True)
class EmbeddingThresholds:
    """Cosine similarity needed (against described work) for each class."""

    demonstrated: float = 0.62
    partial: float = 0.48
    uncertain: float = 0.36
    max_confidence: float = 0.80

    def __post_init__(self) -> None:
        if not 0.0 < self.uncertain < self.partial < self.demonstrated <= 1.0:
            raise ValueError("Thresholds must satisfy 0 < uncertain < partial < demonstrated <= 1.")
        if not 0.0 < self.max_confidence <= 1.0:
            raise ValueError("max_confidence must be in (0, 1].")


DEFAULT_THRESHOLDS = EmbeddingThresholds()


def _eligible(passage: _Passage) -> bool:
    """Only described work outside skills lists can support an upgrade."""
    return (
        passage.is_descriptive
        and passage.section is not ResumeSection.SKILLS
        and not passage.is_list
    )


def _target_class(score: float, passage: _Passage, t: EmbeddingThresholds) -> EvidenceClass | None:
    if score >= t.demonstrated and passage.section in _SUBSTANTIVE_SECTIONS:
        return EvidenceClass.DEMONSTRATED
    if score >= t.partial:
        return EvidenceClass.PARTIALLY_DEMONSTRATED
    if score >= t.uncertain:
        return EvidenceClass.UNCERTAIN
    return None


def _confidence(score: float, target: EvidenceClass, t: EmbeddingThresholds) -> float:
    base = {
        EvidenceClass.DEMONSTRATED: 0.50 + 0.40 * score,
        EvidenceClass.PARTIALLY_DEMONSTRATED: 0.35 + 0.40 * score,
        EvidenceClass.UNCERTAIN: 0.15 + 0.40 * score,
    }[target]
    return round(min(t.max_confidence, base), 2)


def _upgrade(
    base: EvidenceMatch,
    requirement: Requirement,
    ranked: Sequence[tuple[float, _Passage]],
    model_name: str,
    thresholds: EmbeddingThresholds,
) -> EvidenceMatch:
    if requirement.category is RequirementCategory.CONSTRAINT:
        return base
    candidates = [(s, p) for s, p in ranked if _eligible(p)]
    if not candidates:
        return base
    best_score, best_passage = candidates[0]
    target = _target_class(best_score, best_passage, thresholds)
    if target is None or _RANK[target] <= _RANK[base.classification]:
        return base

    snippets: list[ResumeSnippet] = []
    seen: set[str] = set()
    for _, passage in candidates:
        text = _safe_snippet_text(passage.text)
        if text and text.casefold() not in seen and len(snippets) < _MAX_SNIPPETS:
            seen.add(text.casefold())
            snippets.append(ResumeSnippet(text=text, source_section=passage.section))
    for existing in base.snippets:  # keep rule-based evidence that is not already included
        if existing.text.casefold() not in seen and len(snippets) < _MAX_SNIPPETS:
            seen.add(existing.text.casefold())
            snippets.append(existing)

    confidence = _confidence(best_score, target, thresholds)
    if requirement.ambiguity_note:
        confidence = min(confidence, 0.65)
    return base.model_copy(
        update={
            "classification": target,
            "snippets": snippets,
            "confidence": confidence,
            "explanation": (
                f"Semantic similarity ({best_score:.2f}, local embedding model {model_name}) "
                "links this requirement to described work in the resume, although the "
                "wording differs. Similarity is not proof; confirm the details directly."
            ),
        }
    )


def match_requirements_semantic(
    job: JobRequirement,
    resume: ResumeProfile,
    resume_document: DocumentText,
    encoder: TextEncoder,
    thresholds: EmbeddingThresholds = DEFAULT_THRESHOLDS,
) -> list[EvidenceMatch]:
    """Rule-based matches, raised where embeddings find equivalent described work.

    Returns one match per requirement, in job order, verified against the resume text.
    Provider errors from the encoder propagate so the pipeline can fall back.
    """
    baseline = match_requirements(job, resume, resume_document)
    if not job.requirements:
        return baseline

    passages = _extract_passages(resume_document.text)
    passages = [p for p in passages if strip_redaction_markers(p.text).strip()][:_MAX_PASSAGES]
    if not passages:
        return baseline

    passage_vectors = encode_normalised(encoder, [p.text for p in passages])
    requirement_vectors = encode_normalised(encoder, [r.text for r in job.requirements])
    if passage_vectors and requirement_vectors and len(passage_vectors[0]) != len(
        requirement_vectors[0]
    ):
        from hirelens.errors import MalformedModelOutputError

        raise MalformedModelOutputError("The embedding model returned inconsistent vector sizes.")

    by_requirement = {m.requirement_id: m for m in baseline}
    upgraded: list[EvidenceMatch] = []
    for requirement, req_vec in zip(job.requirements, requirement_vectors, strict=True):
        base = by_requirement[requirement.id]
        ranked = sorted(
            ((cosine(req_vec, vec), passage) for vec, passage in zip(passage_vectors, passages, strict=True)),
            key=lambda item: -item[0],
        )
        upgraded.append(_upgrade(base, requirement, ranked, encoder.model_name, thresholds))

    checked = validate_evidence_output(
        job, upgraded, resume_document.text, require_complete=True
    )
    return checked.matches


__all__ = [
    "DEFAULT_THRESHOLDS",
    "EmbeddingThresholds",
    "match_requirements_semantic",
]