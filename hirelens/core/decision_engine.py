"""Deterministic, gate-based recruiter recommendation engine.

Produces one of the four required labels from ``hirelens.enums.RecommendationLabel``:
* ``SHORTLIST``     — strong evidence on most must-haves; remaining gaps verifiable in interview.
* ``HUMAN REVIEW``  — unclear/incomplete data, contradictions, unverified hard constraints,
                      borderline score or nuanced trade-offs.
* ``HOLD``          — potential fit, but material gaps make this lower priority right now.
* ``REJECT``        — one or more essential requirements are clearly absent with documented
                      basis *and* extraction/document confidence is sufficient.

Principles:
* The total score is a supporting signal; transparent gates determine the recommendation.
* Every recommendation records ``triggered_rules`` and recruiter-friendly justification.
* Separates evidence from inference: missing evidence is never described as proof that a
  candidate lacks an ability.
* Never uses protected or irrelevant traits.
"""

from __future__ import annotations

from collections.abc import Sequence

from hirelens.config import DECISION_THRESHOLDS, DecisionThresholds
from hirelens.core.scoring_engine import must_have_coverage
from hirelens.enums import (
    EvidenceClass,
    RecommendationLabel,
    ResumeSection,
)
from hirelens.schemas import (
    EvidenceMatch,
    JobRequirement,
    Recommendation,
    ResumeProfile,
    ScoreCard,
)

# Clear-absence reject threshold for must-have coverage (only when confidence is high).
_REJECT_MAX_MUST_HAVE_COVERAGE = 0.30
_REJECT_MAX_TOTAL_SCORE = 50.0


def _build_evidence_lists(
    job: JobRequirement,
    resume: ResumeProfile,
    evidence_matches: Sequence[EvidenceMatch],
    document_quality: float | None,
    thresholds: DecisionThresholds,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    req_by_id = {r.id: r for r in job.requirements}
    strengths: list[str] = []
    partial_matches: list[str] = []
    missing_evidence: list[str] = []
    uncertainties: list[str] = []
    concerns: list[str] = []

    for match in evidence_matches:
        req = req_by_id.get(match.requirement_id)
        tag = "[Hard constraint] " if (req and req.is_hard_constraint) else ""
        if match.classification is EvidenceClass.DEMONSTRATED:
            strengths.append(f"{tag}{match.statement}")
        elif match.classification is EvidenceClass.PARTIALLY_DEMONSTRATED:
            partial_matches.append(f"{tag}{match.statement}")
        elif match.classification is EvidenceClass.NOT_FOUND:
            missing_evidence.append(f"{tag}{match.statement}")
            if req and req.is_hard_constraint:
                concerns.append(
                    f"Hard constraint not evidenced in the resume: {req.text} "
                    "(verify before advancing or rejecting)."
                )
        elif match.classification is EvidenceClass.UNCERTAIN:
            uncertainties.append(f"{tag}{match.statement}")
            if req and req.is_hard_constraint:
                concerns.append(
                    f"Hard constraint evidence is unclear: {req.text}."
                )
        elif match.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE:
            concerns.append(f"{tag}{match.statement}")
            if match.stuffing_flag:
                concerns.append(
                    f"Keyword-stuffing pattern flagged for '{match.requirement_text}' "
                    "(repeated or list-only without described work)."
                )

    if document_quality is not None and document_quality < thresholds.min_document_quality:
        uncertainties.append(
            f"Document extraction quality is low ({document_quality:.2f} < "
            f"{thresholds.min_document_quality:.2f}); text may be incomplete."
        )
    if resume.extraction_confidence < thresholds.min_extraction_confidence:
        uncertainties.append(
            f"Resume extraction confidence is low ({resume.extraction_confidence:.0%} < "
            f"{thresholds.min_extraction_confidence:.0%})."
        )
    if resume.missing_sections:
        missing_names = ", ".join(s.value for s in resume.missing_sections)
        uncertainties.append(f"Standard resume section(s) not detected: {missing_names}.")
    if resume.contradictions:
        for item in resume.contradictions:
            concerns.append(f"Timeline inconsistency: {item}")
    if resume.timeline.gaps:
        uncertainties.append(
            f"{len(resume.timeline.gaps)} employment gap(s) over 3 months noted neutrally "
            "(not penalised; verify context only if role-relevant)."
        )
    if resume.timeline.overlaps:
        uncertainties.append(
            f"{len(resume.timeline.overlaps)} overlapping role period(s) noted for clarification."
        )
    if job.jd_warnings:
        uncertainties.append(
            f"Job description has {len(job.jd_warnings)} warning(s)/ambiguity note(s) that may "
            "affect requirement interpretation."
        )

    return strengths, partial_matches, missing_evidence, uncertainties, concerns


def recommend_decision(
    job: JobRequirement,
    resume: ResumeProfile,
    evidence_matches: Sequence[EvidenceMatch],
    score_card: ScoreCard,
    *,
    document_quality: float | None = None,
    thresholds: DecisionThresholds = DECISION_THRESHOLDS,
) -> Recommendation:
    """Apply transparent, deterministic gates to produce a :class:`Recommendation`."""
    match_by_req = {m.requirement_id: m for m in evidence_matches}
    mh_cov = must_have_coverage(job, evidence_matches)
    total = score_card.total_score

    strengths, partial_matches, missing_evidence, uncertainties, concerns = _build_evidence_lists(
        job, resume, evidence_matches, document_quality, thresholds
    )

    triggered_rules: list[str] = []
    review_reasons: list[str] = []
    documented_basis: list[str] = []

    must_haves = job.must_haves
    mh_matches = [match_by_req.get(r.id) for r in must_haves]
    mh_not_found = [
        req
        for req in must_haves
        if (m := match_by_req.get(req.id)) is None or m.classification is EvidenceClass.NOT_FOUND
    ]
    mh_listed_only = [
        req
        for req in must_haves
        if (m := match_by_req.get(req.id)) is not None
        and m.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE
    ]
    mh_uncertain = [
        req
        for req in must_haves
        if (m := match_by_req.get(req.id)) is not None
        and m.classification is EvidenceClass.UNCERTAIN
    ]
    mh_demonstrated = [
        req
        for req in must_haves
        if (m := match_by_req.get(req.id)) is not None
        and m.classification is EvidenceClass.DEMONSTRATED
    ]

    unverified_hard = [
        req
        for req in job.hard_constraints
        if (m := match_by_req.get(req.id)) is None
        or m.classification
        in (
            EvidenceClass.NOT_FOUND,
            EvidenceClass.UNCERTAIN,
            EvidenceClass.LISTED_WITHOUT_EVIDENCE,
        )
    ]

    low_doc_quality = (
        document_quality is not None and document_quality < thresholds.min_document_quality
    )
    low_extraction_conf = resume.extraction_confidence < thresholds.min_extraction_confidence
    sufficient_for_reject = (
        not low_doc_quality and resume.extraction_confidence >= thresholds.reject_min_confidence
    )

    # --- Collect human-review gate triggers ------------------------------------------

    if low_doc_quality:
        triggered_rules.append("low_document_quality")
        review_reasons.append(
            f"document extraction quality ({document_quality:.2f}) is below "
            f"{thresholds.min_document_quality:.2f}"
        )

    if low_extraction_conf:
        triggered_rules.append("low_extraction_confidence")
        review_reasons.append(
            f"resume extraction confidence ({resume.extraction_confidence:.0%}) is below "
            f"{thresholds.min_extraction_confidence:.0%}"
        )

    if resume.contradictions:
        triggered_rules.append("timeline_contradiction")
        review_reasons.append("the resume contains contradictory employment dates")

    if ResumeSection.EXPERIENCE in resume.missing_sections and job.experience_expectation.min_years:
        triggered_rules.append("missing_experience_section")
        review_reasons.append("no work-experience section was detected while the JD expects tenure")

    if unverified_hard:
        triggered_rules.append("unverified_hard_constraint")
        review_reasons.append(
            f"{len(unverified_hard)} hard constraint(s) are not clearly verified in the resume"
        )

    if must_haves and len(mh_uncertain) * 2 >= len(must_haves):
        triggered_rules.append("must_have_evidence_unclear")
        review_reasons.append("half or more of must-have requirements have unclear evidence")

    if not must_haves:
        triggered_rules.append("jd_missing_must_haves")
        review_reasons.append("the job description did not define explicit must-have requirements")

    # Borderline score around the shortlist threshold.
    near_shortlist_boundary = (
        abs(total - thresholds.shortlist_min_total) <= thresholds.review_boundary_margin
    )

    # Nuanced trade-off: high overall score but weak must-have coverage.
    high_score_weak_core = (
        bool(must_haves)
        and total >= thresholds.shortlist_min_total
        and mh_cov < thresholds.shortlist_min_must_have_coverage
    )

    # --- Decision priority: data-quality/human-review > clear shortlist > clear reject > hold ---

    # 1. Mandatory human-review gates (incomplete/unreliable data, contradictions, hard constraints).
    if review_reasons:
        label = RecommendationLabel.HUMAN_REVIEW
        reason_text = "; ".join(review_reasons)
        justification = (
            f"Human review is recommended ({reason_text}). "
            f"Current score is {total:.1f}/100 with {mh_cov:.0%} must-have coverage; "
            "verify missing or unclear evidence directly before deciding."
        )
        return Recommendation(
            label=label,
            justification=justification,
            triggered_rules=triggered_rules,
            strengths=strengths,
            partial_matches=partial_matches,
            missing_evidence=missing_evidence,
            uncertainties=uncertainties,
            concerns=concerns,
            documented_basis=[],
        )

    # 2. Clear shortlist gate.
    if (
        total >= thresholds.shortlist_min_total
        and mh_cov >= thresholds.shortlist_min_must_have_coverage
        and not near_shortlist_boundary
    ):
        triggered_rules.append("shortlist_threshold_met")
        justification = (
            f"Strong evidence supports {len(mh_demonstrated)} of {len(must_haves)} must-have "
            f"requirement(s) ({mh_cov:.0%} importance-weighted coverage) with an overall score "
            f"of {total:.1f}/100. Remaining gaps can be verified during interviews."
        )
        return Recommendation(
            label=RecommendationLabel.SHORTLIST,
            justification=justification,
            triggered_rules=triggered_rules,
            strengths=strengths,
            partial_matches=partial_matches,
            missing_evidence=missing_evidence,
            uncertainties=uncertainties,
            concerns=concerns,
            documented_basis=[],
        )

    # 3. Borderline score or nuanced trade-off -> human review.
    if high_score_weak_core:
        triggered_rules.append("high_score_weak_must_haves")
        justification = (
            f"Overall score is {total:.1f}/100, but must-have coverage is only {mh_cov:.0%} "
            f"(below {thresholds.shortlist_min_must_have_coverage:.0%}). Human review is needed "
            "to weigh broader strengths against core requirement gaps."
        )
        return Recommendation(
            label=RecommendationLabel.HUMAN_REVIEW,
            justification=justification,
            triggered_rules=triggered_rules,
            strengths=strengths,
            partial_matches=partial_matches,
            missing_evidence=missing_evidence,
            uncertainties=uncertainties,
            concerns=concerns,
            documented_basis=[],
        )

    if near_shortlist_boundary and mh_cov >= _REJECT_MAX_MUST_HAVE_COVERAGE:
        triggered_rules.append("borderline_shortlist_score")
        justification = (
            f"Score ({total:.1f}/100) sits within ±{thresholds.review_boundary_margin:.0f} "
            f"points of the shortlist threshold ({thresholds.shortlist_min_total:.0f}/100) with "
            f"{mh_cov:.0%} must-have coverage. Human review is recommended for this borderline case."
        )
        return Recommendation(
            label=RecommendationLabel.HUMAN_REVIEW,
            justification=justification,
            triggered_rules=triggered_rules,
            strengths=strengths,
            partial_matches=partial_matches,
            missing_evidence=missing_evidence,
            uncertainties=uncertainties,
            concerns=concerns,
            documented_basis=[],
        )

    # 4. Clear rejection gate (only with sufficient extraction confidence and documented basis).
    essential_absent = must_haves and (
        mh_cov < _REJECT_MAX_MUST_HAVE_COVERAGE
        and len(mh_demonstrated) == 0
        and len(mh_not_found) >= 1
        and total < _REJECT_MAX_TOTAL_SCORE
    )
    if essential_absent:
        if not sufficient_for_reject:
            triggered_rules.append("reject_blocked_low_confidence")
            justification = (
                f"Essential must-have requirements appear absent ({mh_cov:.0%} coverage), "
                f"but extraction confidence ({resume.extraction_confidence:.0%}) is below "
                f"{thresholds.reject_min_confidence:.0%}. Routing to human review rather than "
                "rejecting on potentially incomplete extraction."
            )
            return Recommendation(
                label=RecommendationLabel.HUMAN_REVIEW,
                justification=justification,
                triggered_rules=triggered_rules,
                strengths=strengths,
                partial_matches=partial_matches,
                missing_evidence=missing_evidence,
                uncertainties=uncertainties,
                concerns=concerns,
                documented_basis=[],
            )

        triggered_rules.append("essential_requirements_absent")
        for req in mh_not_found:
            documented_basis.append(
                f"Essential requirement '{req.text}' ({req.id}) is not evidenced anywhere in the resume."
            )
        for req in mh_listed_only:
            documented_basis.append(
                f"Essential requirement '{req.text}' ({req.id}) is listed only without supporting "
                "work evidence."
            )
        justification = (
            f"Documented screening score is {total:.1f}/100 with {mh_cov:.0%} must-have coverage "
            f"and {len(mh_not_found)} essential requirement(s) not evidenced in a high-confidence "
            f"extraction ({resume.extraction_confidence:.0%}). Note: this reflects missing "
            "documented evidence, not proof that the candidate lacks the ability."
        )
        return Recommendation(
            label=RecommendationLabel.REJECT,
            justification=justification,
            triggered_rules=triggered_rules,
            strengths=strengths,
            partial_matches=partial_matches,
            missing_evidence=missing_evidence,
            uncertainties=uncertainties,
            concerns=concerns,
            documented_basis=documented_basis,
        )

    # 5. Default: HOLD (potential fit, material gaps).
    triggered_rules.append("hold_material_gaps")
    gap_summary = (
        f"{len(mh_not_found)} must-have(s) not evidenced, {len(mh_listed_only)} listed only"
        if must_haves
        else "material evidence gaps remain"
    )
    justification = (
        f"Overall score is {total:.1f}/100 with {mh_cov:.0%} must-have coverage ({gap_summary}). "
        "The candidate shows potential fit but sits below the shortlist threshold; hold as "
        "lower priority pending stronger candidates or targeted clarification."
    )
    return Recommendation(
        label=RecommendationLabel.HOLD,
        justification=justification,
        triggered_rules=triggered_rules,
        strengths=strengths,
        partial_matches=partial_matches,
        missing_evidence=missing_evidence,
        uncertainties=uncertainties,
        concerns=concerns,
        documented_basis=[],
    )


__all__ = ["recommend_decision"]
