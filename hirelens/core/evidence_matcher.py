"""Rule-based, domain-agnostic evidence matcher.

Compares each :class:`~hirelens.schemas.Requirement` in a job description against
actual passages in the (redacted) resume document and classifies support as one of
:class:`~hirelens.enums.EvidenceClass`.

Principles:
* Every positive or list-only match carries verbatim snippets grounded in the
  resume text (verified via :func:`~hirelens.providers.json_validation.validate_evidence_output`).
* ``NOT_FOUND`` always means *not evidenced in the resume*, never *lacks ability*,
  and never carries snippets.
* Keyword-stuffing defence: skills appearing only in list-style sections or keyword
  dumps are classified as ``LISTED_WITHOUT_EVIDENCE``, never ``DEMONSTRATED``,
  regardless of repetition count.
* No industry-specific dictionaries or external AI calls are used.
"""

from __future__ import annotations

from dataclasses import dataclass

from hirelens.enums import EvidenceClass, RequirementCategory, ResumeSection
from hirelens.nlp.similarity import RankedText, idf_for_passages, rank_evidence
from hirelens.nlp.stuffing_detector import StuffingReport, detect_stuffing
from hirelens.nlp.text_utils import (
    is_descriptive_sentence,
    is_list_like,
    segment_sections,
    semantic_tokens,
    split_sentences,
    strip_redaction_markers,
)
from hirelens.providers.json_validation import validate_evidence_output
from hirelens.schemas import (
    DocumentText,
    EvidenceMatch,
    JobRequirement,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
)

# --- Calibrated rule-based lexical thresholds ---------------------------------------

_DEMO_SCORE_MIN = 0.68
_DEMO_SHORT_TOKEN_COVERAGE = 0.85  # for concise 1-3 token requirements
_PARTIAL_SCORE_MIN = 0.38
_PARTIAL_TOKEN_COVERAGE = 0.50
_UNCERTAIN_SCORE_MIN = 0.24
_LISTED_TOKEN_COVERAGE = 0.65
_LISTED_SCORE_MIN = 0.50
_MAX_SNIPPETS_PER_MATCH = 3
_SNIPPET_MAX_CHARS = 300

# Rule-based lexical matching is honest about its confidence ceiling.
_RULE_BASED_DEMO_CONFIDENCE_CAP = 0.88
_AMBIGUOUS_REQ_CONFIDENCE_CAP = 0.70

_SUBSTANTIVE_SECTIONS = frozenset(
    {
        ResumeSection.EXPERIENCE,
        ResumeSection.PROJECTS,
        ResumeSection.ACHIEVEMENTS,
        ResumeSection.EDUCATION,
        ResumeSection.CERTIFICATIONS,
    }
)


@dataclass(frozen=True, slots=True)
class _Passage:
    text: str
    section: ResumeSection
    is_descriptive: bool
    is_list: bool

    @property
    def is_list_only_context(self) -> bool:
        return (self.section is ResumeSection.SKILLS or self.is_list) and not self.is_descriptive


def _safe_snippet_text(sentence: str) -> str:
    """Trim only at a word boundary without altering content (stays verbatim-grounded)."""
    text = sentence.strip()
    if len(text) <= _SNIPPET_MAX_CHARS:
        return text
    cut = text[:_SNIPPET_MAX_CHARS].rsplit(" ", 1)[0].strip()
    return cut if cut else text[:_SNIPPET_MAX_CHARS]


def _extract_passages(resume_text: str) -> list[_Passage]:
    passages: list[_Passage] = []
    seen: set[tuple[ResumeSection, str]] = set()
    for section in segment_sections(resume_text):
        if not section.lines:
            continue
        for sentence in split_sentences(section.text):
            cleaned_check = strip_redaction_markers(sentence).strip()
            if not cleaned_check or len(cleaned_check) < 2:
                continue
            # Also ignore pure punctuation leftovers after marker removal.
            if not any(ch.isalnum() for ch in cleaned_check):
                continue
            key = (section.section, sentence.strip().casefold())
            if key in seen:
                continue
            seen.add(key)
            list_shaped = is_list_like(sentence)
            descriptive = is_descriptive_sentence(sentence)
            # In certifications/education, short credential entries carry real evidence.
            if section.section in (ResumeSection.CERTIFICATIONS, ResumeSection.EDUCATION) and not list_shaped:
                descriptive = True
            passages.append(
                _Passage(
                    text=sentence.strip(),
                    section=section.section,
                    is_descriptive=descriptive,
                    is_list=list_shaped,
                )
            )
    return passages


def _to_snippets(ranked: list[RankedText], passages: list[_Passage]) -> list[ResumeSnippet]:
    snippets: list[ResumeSnippet] = []
    seen: set[str] = set()
    for item in ranked[:_MAX_SNIPPETS_PER_MATCH]:
        passage = passages[item.index]
        snippet_text = _safe_snippet_text(passage.text)
        key = snippet_text.casefold()
        if not snippet_text or key in seen:
            continue
        seen.add(key)
        snippets.append(ResumeSnippet(text=snippet_text, source_section=passage.section))
    return snippets


def _profile_listed_only(requirement_tokens: set[str], resume: ResumeProfile) -> bool:
    """True if the resume profile tracks this exact concept solely as listed-only."""
    if not requirement_tokens or not resume.skills:
        return False
    for skill in resume.skills:
        skill_tokens = set(semantic_tokens(skill.name))
        if skill_tokens and skill_tokens == requirement_tokens and skill.is_listed_only:
            return True
    return False


def _is_constraint_evidence(passage: _Passage) -> bool:
    if passage.section is ResumeSection.SKILLS:
        return False
    return not passage.is_list or passage.section in (
        ResumeSection.UNKNOWN,
        ResumeSection.CERTIFICATIONS,
        ResumeSection.EDUCATION,
        ResumeSection.SUMMARY,
    )


def _match_single(
    requirement: Requirement,
    passages: list[_Passage],
    passage_texts: list[str],
    idf: dict[str, float],
    stuffing: StuffingReport,
    resume: ResumeProfile,
) -> EvidenceMatch:
    match_id = f"E-{requirement.id}"
    req_tokens = semantic_tokens(requirement.text)
    if not req_tokens:
        return EvidenceMatch(
            id=match_id,
            requirement_id=requirement.id,
            requirement_text=requirement.text,
            snippets=[],
            classification=EvidenceClass.UNCERTAIN,
            confidence=0.20,
            explanation=(
                "This requirement contains mostly generic wording and could not be matched "
                "automatically; please review manually."
            ),
        )

    if not passages:
        return EvidenceMatch(
            id=match_id,
            requirement_id=requirement.id,
            requirement_text=requirement.text,
            snippets=[],
            classification=EvidenceClass.NOT_FOUND,
            confidence=0.50,
            explanation=(
                "No extractable resume passages were available to evaluate this requirement. "
                "Missing evidence does not mean the candidate lacks this ability."
            ),
        )

    ranked_all = rank_evidence(
        requirement.text,
        passage_texts,
        idf=idf,
        top_k=min(len(passage_texts), 12),
        min_score=0.01,
    )
    if not ranked_all:
        return EvidenceMatch(
            id=match_id,
            requirement_id=requirement.id,
            requirement_text=requirement.text,
            snippets=[],
            classification=EvidenceClass.NOT_FOUND,
            confidence=0.65,
            explanation=(
                "No supporting wording for this requirement was found in the resume text. "
                "Absence of evidence does not prove the candidate lacks this ability."
            ),
        )

    is_constraint = requirement.category is RequirementCategory.CONSTRAINT
    descriptive_ranked = [
        r
        for r in ranked_all
        if (_is_constraint_evidence(passages[r.index]) if is_constraint else (passages[r.index].is_descriptive and passages[r.index].section is not ResumeSection.SKILLS))
    ]
    list_ranked = [r for r in ranked_all if passages[r.index].is_list_only_context]
    other_ranked = [r for r in ranked_all if r not in descriptive_ranked and r not in list_ranked]

    is_short_req = len(set(req_tokens)) <= 3
    flagged = stuffing.is_flagged(requirement.text)
    listed_only_in_profile = _profile_listed_only(set(req_tokens), resume)

    def finalize_confidence(base: float) -> float:
        conf = min(_RULE_BASED_DEMO_CONFIDENCE_CAP, max(0.0, base))
        if requirement.ambiguity_note:
            conf = min(conf, _AMBIGUOUS_REQ_CONFIDENCE_CAP)
        return round(conf, 2)

    def ambiguity_suffix() -> str:
        return " The requirement phrasing is broad, so confirm expected depth in interview." if requirement.ambiguity_note else ""

    # 1. Check substantive descriptive evidence first (immune to unrelated keyword stuffing).
    if descriptive_ranked:
        best = descriptive_ranked[0]
        strong_demo = (
            best.result.score >= _DEMO_SCORE_MIN
            or (is_short_req and best.result.token_coverage >= _DEMO_SHORT_TOKEN_COVERAGE)
        )
        # Prefer substantive sections (experience/projects/education/certifications) for DEMONSTRATED.
        if strong_demo and (passages[best.index].section in _SUBSTANTIVE_SECTIONS or is_constraint):
            snippets = _to_snippets(descriptive_ranked, passages)
            if snippets:
                return EvidenceMatch(
                    id=match_id,
                    requirement_id=requirement.id,
                    requirement_text=requirement.text,
                    snippets=snippets,
                    classification=EvidenceClass.DEMONSTRATED,
                    confidence=finalize_confidence(0.55 + 0.35 * max(best.result.score, best.result.token_coverage)),
                    explanation=(
                        f"Supported by described work or documented detail in the resume "
                        f"(lexical match score {best.result.score:.2f})."
                        f"{ambiguity_suffix()}"
                    ),
                )

        if (
            strong_demo
            or best.result.score >= _PARTIAL_SCORE_MIN
            or best.result.token_coverage >= _PARTIAL_TOKEN_COVERAGE
        ):
            snippets = _to_snippets(descriptive_ranked, passages)
            if snippets:
                return EvidenceMatch(
                    id=match_id,
                    requirement_id=requirement.id,
                    requirement_text=requirement.text,
                    snippets=snippets,
                    classification=EvidenceClass.PARTIALLY_DEMONSTRATED,
                    confidence=finalize_confidence(0.40 + 0.35 * max(best.result.score, best.result.token_coverage)),
                    explanation=(
                        f"Partially supported by described work in the resume "
                        f"(lexical match score {best.result.score:.2f}); confirm full scope or "
                        f"depth directly."
                        f"{ambiguity_suffix()}"
                    ),
                )

    # 2. Check list-only evidence (keyword-stuffing defence: never upgraded to DEMONSTRATED).
    if list_ranked:
        best_list = list_ranked[0]
        if best_list.result.token_coverage >= _LISTED_TOKEN_COVERAGE or best_list.result.score >= _LISTED_SCORE_MIN:
            snippets = _to_snippets(list_ranked, passages)
            if snippets:
                stuffing_note = (
                    " Repetition or keyword-list patterns were detected for this term."
                    if flagged
                    else ""
                )
                return EvidenceMatch(
                    id=match_id,
                    requirement_id=requirement.id,
                    requirement_text=requirement.text,
                    snippets=snippets,
                    classification=EvidenceClass.LISTED_WITHOUT_EVIDENCE,
                    confidence=round(min(0.75, 0.45 + 0.25 * best_list.result.token_coverage), 2),
                    stuffing_flag=flagged,
                    explanation=(
                        "Appears in a skills list or keyword-style line without supporting "
                        "descriptions of applied work. Ask for concrete examples."
                        f"{stuffing_note}"
                    ),
                )

    # 3. Weak or non-descriptive prose matches -> UNCERTAIN (flag for human verification).
    weak_candidates = [r for r in (descriptive_ranked + other_ranked) if r.result.score >= _UNCERTAIN_SCORE_MIN]
    if weak_candidates:
        weak_candidates.sort(key=lambda item: (-item.result.score, item.index))
        best_weak = weak_candidates[0]
        snippets = _to_snippets(weak_candidates, passages)
        if listed_only_in_profile and snippets:
            return EvidenceMatch(
                id=match_id,
                requirement_id=requirement.id,
                requirement_text=requirement.text,
                snippets=snippets,
                classification=EvidenceClass.LISTED_WITHOUT_EVIDENCE,
                confidence=0.45,
                stuffing_flag=flagged,
                explanation=(
                    "Listed in the resume profile without clear supporting work evidence."
                ),
            )
        return EvidenceMatch(
            id=match_id,
            requirement_id=requirement.id,
            requirement_text=requirement.text,
            snippets=snippets,
            classification=EvidenceClass.UNCERTAIN,
            confidence=round(min(0.55, 0.20 + 0.40 * best_weak.result.score), 2),
            stuffing_flag=flagged,
            explanation=(
                f"Only indirect or partial wording was found "
                f"(lexical match score {best_weak.result.score:.2f}). Human review or "
                "interview verification is recommended."
            ),
        )

    # 4. No usable evidence found.
    return EvidenceMatch(
        id=match_id,
        requirement_id=requirement.id,
        requirement_text=requirement.text,
        snippets=[],
        classification=EvidenceClass.NOT_FOUND,
        confidence=0.60 if not requirement.ambiguity_note else 0.45,
        explanation=(
            "No supporting evidence for this requirement was found in the resume text. "
            "Missing evidence is not proof that the candidate lacks this ability."
        ),
    )


def match_requirements(
    job: JobRequirement,
    resume: ResumeProfile,
    resume_document: DocumentText,
) -> list[EvidenceMatch]:
    """Match every requirement in ``job`` against verbatim passages in ``resume_document``.

    Returns one grounded :class:`EvidenceMatch` per requirement in job order.
    """
    if not job.requirements:
        return []

    resume_text = resume_document.text
    passages = _extract_passages(resume_text)
    passage_texts = [p.text for p in passages]
    idf = idf_for_passages(passage_texts) if passage_texts else {}
    stuffing = detect_stuffing(resume_text)

    raw_matches = [
        _match_single(req, passages, passage_texts, idf, stuffing, resume)
        for req in job.requirements
    ]
    reconciled = validate_evidence_output(job, raw_matches, resume_text, require_complete=True)

    # Imported here because duration_evidence builds on this module's passage helpers.
    from hirelens.core.duration_evidence import apply_duration_evidence

    raised = apply_duration_evidence(job, resume, reconciled.matches, resume_document)
    return validate_evidence_output(job, raised, resume_text, require_complete=True).matches


__all__ = ["match_requirements"]