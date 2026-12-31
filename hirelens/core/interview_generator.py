"""Rule-based, evidence-grounded interview question generator.

Produces targeted :class:`~hirelens.schemas.InterviewQuestion` items linked to:
* timeline contradictions or overlapping role dates (``CLARIFY_INCONSISTENCY``),
* missing evidence on essential requirements or hard constraints (``MISSING_EVIDENCE``),
* list-only or flagged keyword claims (``VERIFY_CLAIM``),
* uncertain or partially demonstrated evidence (``VERIFY_CLAIM``),
* demonstrated claims and quantified outcomes to probe ownership and depth (``PROBE_DEPTH``).

Principles:
* Every question is tied to a real requirement, evidence match, or timeline fact; no
  generic boilerplate or invented candidate history.
* Explains *why* the question is asked (in the question framing) and lists concrete
  ``strong_answer_indicators`` describing what a strong response demonstrates.
* Linked evidence IDs always match ``evidence_matches`` so ``AssessmentResult``
  cross-reference validation passes.
* Fairness: never asks about protected attributes or personal reasons for career gaps.
"""

from __future__ import annotations

from collections.abc import Sequence

from hirelens.enums import EvidenceClass, QuestionPurpose, RequirementCategory
from hirelens.nlp.text_utils import has_quantification
from hirelens.schemas import (
    EvidenceMatch,
    InterviewQuestion,
    JobRequirement,
    ResumeProfile,
)

_MAX_SNIPPET_QUOTE = 120


def _short_quote(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) <= _MAX_SNIPPET_QUOTE:
        return cleaned
    return cleaned[:_MAX_SNIPPET_QUOTE].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def _priority_sort_key(
    category: RequirementCategory,
    is_hard: bool,
    importance: float,
) -> tuple[int, float]:
    if is_hard:
        rank = 0
    elif category is RequirementCategory.MUST_HAVE:
        rank = 1
    elif category is RequirementCategory.CONSTRAINT:
        rank = 2
    elif category is RequirementCategory.RESPONSIBILITY:
        rank = 3
    else:
        rank = 4
    return (rank, -importance)


def _question_for_match(
    match: EvidenceMatch,
    *,
    is_hard: bool,
    category: RequirementCategory,
) -> InterviewQuestion | None:
    req_text = match.requirement_text.rstrip(".").strip()
    snippet = _short_quote(match.snippets[0].text) if match.snippets else None

    if match.classification is EvidenceClass.NOT_FOUND:
        if is_hard:
            return InterviewQuestion(
                question=(
                    f"To verify a mandatory requirement not documented in your resume: "
                    f"do you currently meet '{req_text}', and what documentation or direct "
                    f"experience confirms it?"
                ),
                purpose=QuestionPurpose.MISSING_EVIDENCE,
                linked_evidence_id=match.id,
                strong_answer_indicators=[
                    "Gives a direct, unambiguous confirmation of meeting the mandatory requirement",
                    "Names verifiable proof, status, or practical details (dates, scope, or authority)",
                    "Flags any timing, transition, or prerequisite needed transparently",
                ],
            )
        if category is RequirementCategory.CONSTRAINT:
            return InterviewQuestion(
                question=(
                    f"Your resume does not mention the practical requirement '{req_text}'. "
                    f"How does this align with your current availability and preferences?"
                ),
                purpose=QuestionPurpose.MISSING_EVIDENCE,
                linked_evidence_id=match.id,
                strong_answer_indicators=[
                    "States clearly whether the constraint can be met sustainably",
                    "Identifies any lead time, notice period, or practical arrangement required",
                ],
            )
        return InterviewQuestion(
            question=(
                f"Your resume does not directly show '{req_text}'. Have you handled something "
                f"similar, and if so, can you walk through a concrete example?"
            ),
            purpose=QuestionPurpose.MISSING_EVIDENCE,
            linked_evidence_id=match.id,
            strong_answer_indicators=[
                "Describes a real situation where the skill or comparable problem was addressed",
                "Explains their specific role, actions taken, and the resulting outcome",
                "Is honest if direct experience is absent and outlines a realistic learning approach",
            ],
        )

    if match.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE:
        emphasis = (
            " (noted mainly as a repeated keyword without described work)"
            if match.stuffing_flag
            else " (listed without a supporting project or role example)"
        )
        return InterviewQuestion(
            question=(
                f"To verify a listed claim{emphasis}: describe a recent situation where you "
                f"applied '{req_text}' in practice, including what you personally delivered."
            ),
            purpose=QuestionPurpose.VERIFY_CLAIM,
            linked_evidence_id=match.id,
            strong_answer_indicators=[
                "Moves beyond definitions to a specific, dated work example",
                "Clearly distinguishes personal contribution from team activity",
                "Explains a real challenge, decision, or lesson encountered while applying it",
            ],
        )

    if match.classification is EvidenceClass.UNCERTAIN:
        context = f" (for example, your note: \"{snippet}\")" if snippet else ""
        return InterviewQuestion(
            question=(
                f"Evidence for '{req_text}' is unclear in the resume{context}. Could you "
                f"clarify the exact scope of your work and how it relates to this requirement?"
            ),
            purpose=QuestionPurpose.VERIFY_CLAIM,
            linked_evidence_id=match.id,
            strong_answer_indicators=[
                "Clarifies the exact problem solved, level of ownership, and frequency of use",
                "Connects prior experience clearly to the expectations of this role",
                "Identifies what parts were handled directly versus by colleagues",
            ],
        )

    if match.classification is EvidenceClass.PARTIALLY_DEMONSTRATED:
        context = f" Given \"{snippet}\"," if snippet else ""
        return InterviewQuestion(
            question=(
                f"To verify full depth on '{req_text}':{context} which aspects did you own "
                f"end-to-end, and which parts have you had less exposure to so far?"
            ),
            purpose=QuestionPurpose.VERIFY_CLAIM,
            linked_evidence_id=match.id,
            strong_answer_indicators=[
                "Names concrete responsibilities owned directly with measurable context",
                "Accurately distinguishes areas of depth from partial exposure",
                "Demonstrates sound judgment on trade-offs made within that work",
            ],
        )

    # DEMONSTRATED -> probe depth, ownership and measurement.
    if snippet and has_quantification(snippet):
        return InterviewQuestion(
            question=(
                f"To probe depth behind a documented outcome for '{req_text}' "
                f"(\"{snippet}\"): how was that result measured, and what was your specific "
                f"role in achieving it?"
            ),
            purpose=QuestionPurpose.PROBE_DEPTH,
            linked_evidence_id=match.id,
            strong_answer_indicators=[
                "Explains the baseline, measurement method, and timeframe honestly",
                "Clarifies personal decisions and trade-offs versus broader team effort",
                "Reflects on what worked well and what they would do differently",
            ],
        )
    if snippet:
        return InterviewQuestion(
            question=(
                f"To probe depth on '{req_text}' (based on \"{snippet}\"): walk through the "
                f"most complex decision or trade-off you faced in that work and its outcome."
            ),
            purpose=QuestionPurpose.PROBE_DEPTH,
            linked_evidence_id=match.id,
            strong_answer_indicators=[
                "Details constraints, alternatives considered, and why one path was chosen",
                "Describes the outcome with concrete quality, scale, or stakeholder evidence",
                "Shows ownership and ability to troubleshoot complications",
            ],
        )
    return None


def generate_interview_questions(
    job: JobRequirement,
    resume: ResumeProfile,
    evidence_matches: Sequence[EvidenceMatch],
    *,
    max_questions: int = 8,
) -> list[InterviewQuestion]:
    """Generate prioritized, evidence-grounded interview questions."""
    if max_questions <= 0:
        return []

    req_by_id = {r.id: r for r in job.requirements}
    questions: list[InterviewQuestion] = []
    seen_texts: set[str] = set()

    def add(item: InterviewQuestion | None) -> bool:
        if item is None or len(questions) >= max_questions:
            return False
        key = " ".join(item.question.casefold().split())
        if key in seen_texts:
            return False
        seen_texts.add(key)
        questions.append(item)
        return True

    # 1. Timeline contradictions (highest priority for accuracy/integrity).
    for contradiction in resume.contradictions:
        add(
            InterviewQuestion(
                question=(
                    f"To clarify a timeline inconsistency in the resume ({contradiction}): "
                    "could you confirm the correct dates for that role?"
                ),
                purpose=QuestionPurpose.CLARIFY_INCONSISTENCY,
                linked_evidence_id=None,
                strong_answer_indicators=[
                    "Provides clear, consistent start and end dates",
                    "Explains any formatting error, typo, or concurrent arrangement straightforwardly",
                ],
            )
        )

    # Sort matches into decision-relevant buckets by requirement priority.
    bucket_missing_hard: list[tuple[tuple[int, float], InterviewQuestion]] = []
    bucket_missing_must: list[tuple[tuple[int, float], InterviewQuestion]] = []
    bucket_listed_claims: list[tuple[tuple[int, float], InterviewQuestion]] = []
    bucket_uncertain_partial: list[tuple[tuple[int, float], InterviewQuestion]] = []
    bucket_depth_probes: list[tuple[tuple[int, float], InterviewQuestion]] = []
    bucket_other_gaps: list[tuple[tuple[int, float], InterviewQuestion]] = []

    for match in evidence_matches:
        req = req_by_id.get(match.requirement_id)
        category = req.category if req else RequirementCategory.MUST_HAVE
        is_hard = bool(req.is_hard_constraint) if req else False
        importance = req.importance if req else 0.5
        sort_key = _priority_sort_key(category, is_hard, importance)

        q = _question_for_match(match, is_hard=is_hard, category=category)
        if q is None:
            continue

        if match.classification is EvidenceClass.NOT_FOUND:
            if is_hard:
                bucket_missing_hard.append((sort_key, q))
            elif category is RequirementCategory.MUST_HAVE:
                bucket_missing_must.append((sort_key, q))
            else:
                bucket_other_gaps.append((sort_key, q))
        elif match.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE:
            bucket_listed_claims.append((sort_key, q))
        elif match.classification in (EvidenceClass.UNCERTAIN, EvidenceClass.PARTIALLY_DEMONSTRATED):
            bucket_uncertain_partial.append((sort_key, q))
        elif match.classification is EvidenceClass.DEMONSTRATED:
            bucket_depth_probes.append((sort_key, q))

    # 2. Emit prioritized buckets (ensure at least 1-2 depth probes aren't starved if room allows).
    for bucket in (
        bucket_missing_hard,
        bucket_missing_must,
        bucket_listed_claims,
        bucket_uncertain_partial,
    ):
        bucket.sort(key=lambda pair: pair[0])
        # Keep up to 3 items per bucket first so depth & inconsistency questions stay represented.
        for _, q in bucket[:3]:
            add(q)

    # 3. Overlapping role dates (neutral factual clarification).
    for overlap in resume.timeline.overlaps[:1]:
        add(
            InterviewQuestion(
                question=(
                    f"To clarify overlapping role dates ({overlap}): were these roles held "
                    "concurrently (for example part-time or consulting), or is one date a typo?"
                ),
                purpose=QuestionPurpose.CLARIFY_INCONSISTENCY,
                linked_evidence_id=None,
                strong_answer_indicators=[
                    "Explains the actual timeline and commitment clearly",
                    "Confirms there was no conflict with prior obligations",
                ],
            )
        )

    # 4. Depth probes on demonstrated evidence (strong claims / quantified outcomes).
    bucket_depth_probes.sort(key=lambda pair: pair[0])
    for _, q in bucket_depth_probes:
        add(q)

    # 5. If no quantified outcomes exist at all, add one targeted impact probe.
    has_quant_outcome = any(a.has_quantification for a in resume.achievements) or any(
        has_quantification(item)
        for exp in resume.experiences
        for item in exp.achievements
    )
    if not has_quant_outcome and resume.experiences:
        role_title = resume.experiences[0].title or "your most recent role"
        add(
            InterviewQuestion(
                question=(
                    f"To understand impact not quantified in the resume: in {role_title}, "
                    "what is one concrete outcome you improved, and how did you measure success?"
                ),
                purpose=QuestionPurpose.PROBE_DEPTH,
                linked_evidence_id=None,
                strong_answer_indicators=[
                    "Identifies a specific before-and-after change, volume, quality, or time measure",
                    "Explains why the outcome mattered to stakeholders or customers",
                ],
            )
        )

    # 6. Fill any remaining slots with overflow items from earlier buckets or nice-to-have gaps.
    overflow = [
        *bucket_missing_hard[3:],
        *bucket_missing_must[3:],
        *bucket_listed_claims[3:],
        *bucket_uncertain_partial[3:],
        *sorted(bucket_other_gaps, key=lambda pair: pair[0]),
    ]
    for _, q in overflow:
        add(q)

    return questions


__all__ = ["generate_interview_questions"]
