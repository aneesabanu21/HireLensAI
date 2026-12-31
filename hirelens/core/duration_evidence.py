"""Evidence for requirements stated as a length of experience ("4+ years of ...").

A years-based requirement cannot be matched by wording, because a resume shows
experience through dates, not through a sentence saying "9 years". This pass checks
such requirements against the employment dates the resume states.

* Years in roles that relate to the requirement's subject meet the minimum:
  DEMONSTRATED.
* Only total years meet the minimum, so the relevance of the years is unclear:
  PARTIALLY_DEMONSTRATED.
* Fewer years than requested, or no usable dates: the matcher's result is unchanged.

The pass can only raise a classification, only for must-have requirements, and quotes
resume passages as evidence. Years are never inferred from graduation dates or age.
"""

import re
from datetime import date

from hirelens.core.evidence_matcher import _extract_passages, _Passage, _safe_snippet_text
from hirelens.enums import EvidenceClass, RequirementCategory, ResumeSection
from hirelens.nlp.text_utils import canonical_token, content_tokens
from hirelens.nlp.timeline import months_between
from hirelens.schemas import (
    DocumentText,
    EvidenceMatch,
    ExperienceEntry,
    JobRequirement,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
)

_YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\+|plus)?\s*(?:-\s*\d+(?:\.\d+)?\s*)?(?:years?|yrs?)\b", re.I)
_GENERIC = re.compile(
    r"\b(years?|yrs?|experience|experienced|professional|professionally|strong|proven|relevant|"
    r"minimum|least|work|working|demonstrated|hands|prior|solid|extensive|good|total|of|in|at|with)\b",
    re.I,
)
_RAISABLE = {
    EvidenceClass.NOT_FOUND,
    EvidenceClass.UNCERTAIN,
    EvidenceClass.LISTED_WITHOUT_EVIDENCE,
    EvidenceClass.PARTIALLY_DEMONSTRATED,
}
_MAX_SNIPPETS = 2


def required_years(text: str) -> float | None:
    """The minimum number of years a requirement asks for, if it states one."""
    match = _YEARS.search(text)
    return float(match.group(1)) if match else None


def _subject_tokens(text: str) -> set[str]:
    cleaned = _YEARS.sub(" ", text)
    cleaned = re.sub(r"\d+", " ", cleaned)
    cleaned = _GENERIC.sub(" ", cleaned)
    return {canonical_token(t) for t in content_tokens(cleaned)}


def _entry_tokens(entry: ExperienceEntry) -> set[str]:
    parts = [entry.title or "", *entry.responsibilities, *entry.achievements]
    return {canonical_token(t) for t in content_tokens(" ".join(parts))}


def _entry_months(entry: ExperienceEntry, latest_end: date | None) -> float:
    if entry.start_date is None:
        return 0.0
    end = entry.end_date or (latest_end if entry.is_current else None)
    if end is None or end < entry.start_date:
        return 0.0
    return months_between(entry.start_date, end)


def _related_months(resume: ResumeProfile, subject: set[str]) -> float:
    if not subject:
        return 0.0
    latest = resume.timeline.latest_end
    return sum(
        _entry_months(e, latest)
        for e in resume.experiences
        if subject & _entry_tokens(e)
    )


def _evidence_passages(passages: list[_Passage], subject: set[str]) -> list[_Passage]:
    described = [
        p
        for p in passages
        if p.is_descriptive and p.section is not ResumeSection.SKILLS and not p.is_list
    ]

    def overlap(p: _Passage) -> int:
        return len(subject & {canonical_token(t) for t in content_tokens(p.text)})

    ranked = sorted(described, key=lambda p: -overlap(p))
    return ranked[:_MAX_SNIPPETS]


def _raise(
    base: EvidenceMatch,
    requirement: Requirement,
    resume: ResumeProfile,
    passages: list[_Passage],
) -> EvidenceMatch:
    needed = required_years(requirement.text)
    if needed is None or needed <= 0:
        return base
    total_years = resume.timeline.total_experience_months / 12.0
    if total_years <= 0 or total_years < needed:
        return base

    subject = _subject_tokens(requirement.text)
    related_years = _related_months(resume, subject) / 12.0
    if subject and related_years >= needed:
        target, confidence = EvidenceClass.DEMONSTRATED, 0.70
        detail = (
            f"The stated dates show about {related_years:.1f} years in roles related to this "
            f"requirement, against the {needed:g} requested."
        )
    else:
        target, confidence = EvidenceClass.PARTIALLY_DEMONSTRATED, 0.50
        detail = (
            f"The stated dates show about {total_years:.1f} years of work in total, against the "
            f"{needed:g} requested, but the resume does not make clear how many of those years "
            "relate to this field."
        )

    if base.classification is target:
        return base

    chosen = _evidence_passages(passages, subject)
    snippets = []
    for passage in chosen:
        text = _safe_snippet_text(passage.text)
        if text:
            snippets.append(ResumeSnippet(text=text, source_section=passage.section))
    if not snippets:
        return base

    if requirement.ambiguity_note:
        confidence = min(confidence, 0.60)
    return base.model_copy(
        update={
            "classification": target,
            "snippets": snippets,
            "confidence": confidence,
            "explanation": detail + " Years are counted from the dates stated in the resume.",
        }
    )


def apply_duration_evidence(
    job: JobRequirement,
    resume: ResumeProfile,
    matches: list[EvidenceMatch],
    resume_document: DocumentText,
) -> list[EvidenceMatch]:
    """Raise must-have "N years" requirements that the stated dates satisfy."""
    by_id = {r.id: r for r in job.requirements}
    passages = _extract_passages(resume_document.text)
    result: list[EvidenceMatch] = []
    for match in matches:
        requirement = by_id.get(match.requirement_id)
        if (
            requirement is not None
            and requirement.category is RequirementCategory.MUST_HAVE
            and match.classification in _RAISABLE
            and required_years(requirement.text) is not None
        ):
            match = _raise(match, requirement, resume, passages)
        result.append(match)
    return result


__all__ = ["apply_duration_evidence", "required_years"]