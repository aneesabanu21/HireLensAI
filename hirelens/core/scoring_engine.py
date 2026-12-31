"""Deterministic, explainable scoring engine for HireLens AI.

Computes the six mandatory weighted dimensions from ``hirelens.config.SCORING_WEIGHTS``:
* Must-have skills (30)
* Relevant experience (25)
* Domain / problem fit (15)
* Evidence of impact (15)
* Nice-to-have skills (10)
* Stability / practical constraints (5)

Principles:
* Purely deterministic Python — providers never alter weights, credits or caps.
* Keyword-stuffing resistant: list-only skills earn minimal credit (0.15; 0.05 when
  flagged by the stuffing detector) and cannot elevate domain or must-have scores.
* Differentiators cannot override missing core requirements (nice-to-have gate cap).
* Fairness: employment gaps are **never** penalised; they are reported neutrally for
  optional interview verification.
* Missing evidence lowers confidence and triggers uncertainty notes, never asserting
  that a candidate lacks an ability.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from hirelens.config import (
    DECISION_THRESHOLDS,
    EVIDENCE_CREDITS,
    DecisionThresholds,
)
from hirelens.enums import EvidenceClass, RequirementCategory, ScoreComponent
from hirelens.nlp.similarity import tfidf_cosine
from hirelens.nlp.text_utils import has_quantification, semantic_tokens
from hirelens.nlp.timeline import recency_factor
from hirelens.schemas import (
    ComponentScore,
    EvidenceMatch,
    JobRequirement,
    Requirement,
    ResumeProfile,
    ScoreCard,
)

# Reduced credit when a term is both list-only AND flagged by keyword-stuffing detection.
_STUFFED_LIST_CREDIT = 0.05

# Explicit caps that keep opaque or stuffed resumes from scoring high without real work.
_LIST_ONLY_MUST_HAVE_CAP = 20.0
_NO_EXPERIENCE_CAP = 25.0
_NO_DESCRIPTIVE_DOMAIN_CAP = 35.0
_NO_QUANTIFIED_IMPACT_CAP = 45.0


def _index_matches(evidence_matches: Sequence[EvidenceMatch]) -> dict[str, EvidenceMatch]:
    return {match.requirement_id: match for match in evidence_matches}


def _match_credit(
    match: EvidenceMatch | None,
    credits: Mapping[EvidenceClass, float],
) -> tuple[float, bool]:
    """Return ``(credit_0_to_1, stuffing_cap_applied)``."""
    if match is None:
        return 0.0, False
    if match.stuffing_flag and match.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE:
        return min(credits[match.classification], _STUFFED_LIST_CREDIT), True
    return credits[match.classification], False


def _weighted_requirement_score(
    requirements: Sequence[Requirement],
    match_index: Mapping[str, EvidenceMatch],
    credits: Mapping[EvidenceClass, float],
) -> tuple[float, list[str], list[str], dict[EvidenceClass, int]]:
    """Compute importance-weighted credit (0-100), evidence IDs, stuffing caps, and counts."""
    total_weight = sum(r.importance for r in requirements)
    if total_weight <= 0:
        return 0.0, [], [], {}

    weighted_sum = 0.0
    evidence_ids: list[str] = []
    caps: list[str] = []
    counts: dict[EvidenceClass, int] = {}

    for req in requirements:
        match = match_index.get(req.id)
        credit, stuffed_capped = _match_credit(match, credits)
        weighted_sum += req.importance * credit
        if match is not None:
            evidence_ids.append(match.id)
            counts[match.classification] = counts.get(match.classification, 0) + 1
            if stuffed_capped:
                caps.append(
                    f"Keyword-stuffing cap on {req.id}: listed/repeated without described work "
                    f"(credit capped at {_STUFFED_LIST_CREDIT:.0%})."
                )
        else:
            counts[EvidenceClass.NOT_FOUND] = counts.get(EvidenceClass.NOT_FOUND, 0) + 1

    return round((weighted_sum / total_weight) * 100.0, 2), evidence_ids, caps, counts


def _format_counts(counts: Mapping[EvidenceClass, int]) -> str:
    order = (
        (EvidenceClass.DEMONSTRATED, "demonstrated"),
        (EvidenceClass.PARTIALLY_DEMONSTRATED, "partially demonstrated"),
        (EvidenceClass.LISTED_WITHOUT_EVIDENCE, "listed only"),
        (EvidenceClass.UNCERTAIN, "uncertain"),
        (EvidenceClass.NOT_FOUND, "not evidenced"),
    )
    parts = [f"{counts[cls]} {label}" for cls, label in order if counts.get(cls, 0) > 0]
    return ", ".join(parts) if parts else "none assessed"


def must_have_coverage(
    job: JobRequirement,
    evidence_matches: Sequence[EvidenceMatch],
    *,
    credits: Mapping[EvidenceClass, float] = EVIDENCE_CREDITS,
) -> float:
    """Importance-weighted must-have evidence coverage (0-1).

    Returns ``1.0`` when the job defines no must-have requirements (no core gate fails).
    """
    must_haves = job.must_haves
    if not must_haves:
        return 1.0
    match_index = _index_matches(evidence_matches)
    score_100, _, _, _ = _weighted_requirement_score(must_haves, match_index, credits)
    return round(score_100 / 100.0, 4)


# --- Individual scoring dimensions ---------------------------------------------------


def _score_must_haves(
    job: JobRequirement,
    match_index: Mapping[str, EvidenceMatch],
    credits: Mapping[EvidenceClass, float],
) -> tuple[ComponentScore, float]:
    must_haves = job.must_haves
    if not must_haves:
        return (
            ComponentScore.create(
                ScoreComponent.MUST_HAVE_SKILLS,
                50.0,
                "No explicit must-have requirements were identified in the job description; "
                "assigned a neutral score pending hiring-manager clarification.",
                insufficient_information=True,
            ),
            0.5,
        )

    raw_score, evidence_ids, caps, counts = _weighted_requirement_score(
        must_haves, match_index, credits
    )
    coverage = round(raw_score / 100.0, 4)

    demonstrated = counts.get(EvidenceClass.DEMONSTRATED, 0)
    partial = counts.get(EvidenceClass.PARTIALLY_DEMONSTRATED, 0)
    listed = counts.get(EvidenceClass.LISTED_WITHOUT_EVIDENCE, 0)
    uncertain = counts.get(EvidenceClass.UNCERTAIN, 0)

    if demonstrated == 0 and partial == 0 and listed > 0 and raw_score > _LIST_ONLY_MUST_HAVE_CAP:
        raw_score = _LIST_ONLY_MUST_HAVE_CAP
        caps.append(
            f"List-only must-have cap ({_LIST_ONLY_MUST_HAVE_CAP:.0f}/100): must-have items "
            "only appear in keyword lists without supporting work evidence."
        )

    all_unclear = uncertain == len(must_haves) or not any(
        req.id in match_index for req in must_haves
    )
    explanation = (
        f"Assessed {len(must_haves)} must-have requirement(s): {_format_counts(counts)} "
        f"(importance-weighted coverage {coverage:.0%}). List-only keywords receive minimal "
        "credit to resist keyword stuffing."
    )
    if caps:
        explanation += f" Deductions/caps applied: {len(caps)}."

    component = ComponentScore.create(
        ScoreComponent.MUST_HAVE_SKILLS,
        round(max(0.0, min(100.0, raw_score)), 2),
        explanation,
        evidence_ids=evidence_ids,
        caps_applied=caps,
        insufficient_information=all_unclear,
    )
    return component, coverage


def _score_relevant_experience(
    job: JobRequirement,
    resume: ResumeProfile,
    match_index: Mapping[str, EvidenceMatch],
    credits: Mapping[EvidenceClass, float],
    ref_today: date,
) -> ComponentScore:
    caps: list[str] = []
    evidence_ids: list[str] = []
    notes: list[str] = []
    insufficient = False

    years_total = round(resume.timeline.total_experience_months / 12.0, 1)
    has_dated_roles = resume.timeline.total_experience_months > 0
    has_any_experience = bool(resume.experiences) or has_dated_roles

    # Sub-signal 1: Duration vs JD expectation (40 pts).
    min_years = job.experience_expectation.min_years
    if not has_dated_roles:
        duration_pts = 20.0 if has_any_experience else 0.0
        insufficient = True
        if has_any_experience:
            notes.append("experience roles lack usable dates (neutral 20/40 for duration)")
        else:
            notes.append("no dated work experience found (0/40 for duration)")
    elif min_years is not None and min_years > 0:
        ratio = min(1.0, years_total / min_years)
        duration_pts = round(40.0 * ratio, 2)
        notes.append(f"{years_total:.1f} yr(s) vs {min_years:g} yr(s) requested ({duration_pts:.1f}/40)")
    else:
        duration_pts = round(40.0 * min(1.0, years_total / 3.0), 2)
        notes.append(f"{years_total:.1f} yr(s) total with no JD minimum stated ({duration_pts:.1f}/40)")

    # Sub-signal 2: Responsibility / scope evidence (45 pts).
    resp_reqs = [r for r in job.requirements if r.category is RequirementCategory.RESPONSIBILITY]
    if resp_reqs:
        resp_score, resp_ids, resp_caps, resp_counts = _weighted_requirement_score(
            resp_reqs, match_index, credits
        )
        scope_pts = round(0.45 * resp_score, 2)
        evidence_ids.extend(resp_ids)
        caps.extend(resp_caps)
        notes.append(
            f"responsibility evidence {_format_counts(resp_counts)} ({scope_pts:.1f}/45)"
        )
    elif job.must_haves:
        mh_score, mh_ids, _, _ = _weighted_requirement_score(job.must_haves, match_index, credits)
        scope_pts = round(0.45 * mh_score, 2)
        evidence_ids.extend(mh_ids)
        notes.append(
            f"no separate JD responsibilities; using must-have evidence as proxy ({scope_pts:.1f}/45)"
        )
    else:
        scope_pts = 22.5
        insufficient = True
        notes.append("no JD responsibilities or must-haves to assess scope (neutral 22.5/45)")

    # Sub-signal 3: Recency (15 pts).
    if resume.timeline.currently_employed is True:
        recency_pts = 15.0
        notes.append("currently employed (15.0/15 recency)")
    elif resume.timeline.latest_end is not None:
        factor = recency_factor(resume.timeline.latest_end, ref_today)
        recency_pts = round(15.0 * factor, 2)
        notes.append(f"latest role recency factor {factor:.2f} ({recency_pts:.1f}/15)")
    else:
        recency_pts = 7.5
        notes.append("recency unknown due to missing dates (neutral 7.5/15)")

    raw_score = round(min(100.0, duration_pts + scope_pts + recency_pts), 2)

    if not has_any_experience and raw_score > _NO_EXPERIENCE_CAP:
        raw_score = _NO_EXPERIENCE_CAP
        caps.append(
            f"No work-experience cap ({_NO_EXPERIENCE_CAP:.0f}/100): no experience entries were "
            "extracted from the resume."
        )

    explanation = "Relevant experience combines: " + "; ".join(notes) + "."
    if resume.contradictions:
        explanation += " Note: timeline date contradictions were detected and should be verified."

    return ComponentScore.create(
        ScoreComponent.RELEVANT_EXPERIENCE,
        raw_score,
        explanation,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        caps_applied=caps,
        insufficient_information=insufficient,
    )


def _score_domain_fit(
    job: JobRequirement,
    resume: ResumeProfile,
    evidence_matches: Sequence[EvidenceMatch],
    credits: Mapping[EvidenceClass, float],
) -> ComponentScore:
    jd_parts = [job.title, job.domain_description or "", *job.responsibilities]
    jd_text = " ".join(p for p in jd_parts if p).strip()

    work_parts: list[str] = []
    if resume.summary:
        work_parts.append(resume.summary)
    for exp in resume.experiences:
        if exp.title:
            work_parts.append(exp.title)
        work_parts.extend(exp.responsibilities)
        work_parts.extend(exp.achievements)
    for proj in resume.projects:
        if proj.name:
            work_parts.append(proj.name)
        if proj.description:
            work_parts.append(proj.description)
        work_parts.extend(proj.outcomes)
    work_text = " ".join(p for p in work_parts if p).strip()

    has_descriptive_work = any(
        exp.responsibilities or exp.achievements for exp in resume.experiences
    ) or any(proj.description or proj.outcomes for proj in resume.projects)

    caps: list[str] = []
    insufficient = False
    if not jd_text or not work_text:
        return ComponentScore.create(
            ScoreComponent.DOMAIN_FIT,
            50.0 if not jd_text else 15.0,
            (
                "Insufficient job-description context to assess domain fit; neutral score assigned."
                if not jd_text
                else "No descriptive work or project history found to evaluate domain/problem fit."
            ),
            insufficient_information=True,
        )

    sim = tfidf_cosine(semantic_tokens(jd_text), semantic_tokens(work_text))
    sim_score = sim * 100.0

    relevant_reqs = {
        r.id
        for r in job.requirements
        if r.category in (RequirementCategory.MUST_HAVE, RequirementCategory.RESPONSIBILITY)
    }
    relevant_matches = [m for m in evidence_matches if m.requirement_id in relevant_reqs]
    if relevant_matches:
        ev_score = (
            sum(_match_credit(m, credits)[0] for m in relevant_matches) / len(relevant_matches)
        ) * 100.0
        raw_score = round(0.55 * sim_score + 0.45 * ev_score, 2)
        evidence_ids = [m.id for m in relevant_matches if m.classification is not EvidenceClass.NOT_FOUND]
    else:
        raw_score = round(sim_score, 2)
        evidence_ids = []
        insufficient = not job.domain_description

    if not has_descriptive_work:
        # Without described work the similarity rests on summary wording alone, so the
        # component is flagged as low-information whether or not the cap below binds.
        insufficient = True
    if not has_descriptive_work and raw_score > _NO_DESCRIPTIVE_DOMAIN_CAP:
        raw_score = _NO_DESCRIPTIVE_DOMAIN_CAP
        caps.append(
            f"Limited-context domain cap ({_NO_DESCRIPTIVE_DOMAIN_CAP:.0f}/100): resume lacks "
            "described role or project work to verify problem-domain similarity."
        )
        insufficient = True

    explanation = (
        f"Problem/domain alignment scored from lexical context similarity ({sim:.2f}) between "
        "JD role context and described candidate work (never employer names alone)"
        + (", blended with matched requirement evidence." if relevant_matches else ".")
    )
    return ComponentScore.create(
        ScoreComponent.DOMAIN_FIT,
        round(max(0.0, min(100.0, raw_score)), 2),
        explanation,
        evidence_ids=evidence_ids,
        caps_applied=caps,
        insufficient_information=insufficient,
    )


def _score_evidence_of_impact(
    resume: ResumeProfile,
    evidence_matches: Sequence[EvidenceMatch],
) -> ComponentScore:
    caps: list[str] = []
    quantified_texts: set[str] = set()
    total_bullets = 0

    for ach in resume.achievements:
        key = ach.text.casefold().strip()
        if ach.has_quantification:
            quantified_texts.add(key)
    for exp in resume.experiences:
        total_bullets += len(exp.responsibilities) + len(exp.achievements)
        for item in exp.achievements:
            if has_quantification(item):
                quantified_texts.add(item.casefold().strip())
    for proj in resume.projects:
        total_bullets += len(proj.outcomes) + (1 if proj.description else 0)
        for item in proj.outcomes:
            if has_quantification(item):
                quantified_texts.add(item.casefold().strip())

    # Trace back to matched evidence items whose snippets contain measurable quantities.
    evidence_ids = [
        m.id
        for m in evidence_matches
        if m.classification in (EvidenceClass.DEMONSTRATED, EvidenceClass.PARTIALLY_DEMONSTRATED)
        and any(has_quantification(s.text) for s in m.snippets)
    ]

    quant_count = len(quantified_texts)
    if total_bullets == 0 and quant_count == 0:
        return ComponentScore.create(
            ScoreComponent.EVIDENCE_OF_IMPACT,
            0.0,
            "No described role responsibilities, project descriptions or measurable outcomes "
            "were found in the resume.",
            evidence_ids=evidence_ids,
            insufficient_information=True,
        )

    if quant_count == 0:
        raw_score = min(_NO_QUANTIFIED_IMPACT_CAP, 25.0 + min(15.0, total_bullets * 2.5))
        caps.append(
            f"No-quantification cap ({_NO_QUANTIFIED_IMPACT_CAP:.0f}/100): described tasks were "
            "found, but no measurable outcomes, scale figures or percentages were detected."
        )
        explanation = (
            f"Found {total_bullets} described work/project statement(s) but 0 quantified outcomes. "
            "Impact should be probed in interview."
        )
    else:
        if quant_count == 1:
            base = 45.0
        elif quant_count == 2:
            base = 65.0
        elif quant_count == 3:
            base = 80.0
        else:
            base = min(92.0, 80.0 + (quant_count - 3) * 4.0)
        ratio = quant_count / max(quant_count, total_bullets)
        bonus = round(min(10.0, ratio * 15.0), 2)
        raw_score = round(min(100.0, base + bonus), 2)
        explanation = (
            f"Detected {quant_count} distinct quantified outcome/impact statement(s) across "
            f"{max(total_bullets, quant_count)} described work/project item(s) "
            f"(base {base:.0f} + density bonus {bonus:.1f})."
        )

    return ComponentScore.create(
        ScoreComponent.EVIDENCE_OF_IMPACT,
        round(max(0.0, min(100.0, raw_score)), 2),
        explanation,
        evidence_ids=evidence_ids,
        caps_applied=caps,
        insufficient_information=False,
    )


def _score_nice_to_haves(
    job: JobRequirement,
    match_index: Mapping[str, EvidenceMatch],
    credits: Mapping[EvidenceClass, float],
    mh_coverage: float,
    thresholds: DecisionThresholds,
) -> ComponentScore:
    nice = job.nice_to_haves
    if not nice:
        return ComponentScore.create(
            ScoreComponent.NICE_TO_HAVE_SKILLS,
            50.0,
            "No nice-to-have skills or differentiators were specified in the job description; "
            "neutral score assigned.",
            insufficient_information=True,
        )

    raw_score, evidence_ids, caps, counts = _weighted_requirement_score(nice, match_index, credits)

    if job.must_haves and mh_coverage < thresholds.nice_to_have_gate_coverage:
        capped = round(raw_score * thresholds.nice_to_have_gate_factor, 2)
        if capped < raw_score:
            caps.append(
                f"Nice-to-have gate cap (x{thresholds.nice_to_have_gate_factor:.2f}): must-have "
                f"coverage ({mh_coverage:.0%}) is below "
                f"{thresholds.nice_to_have_gate_coverage:.0%}, so differentiators cannot mask "
                "missing core requirements."
            )
            raw_score = capped

    explanation = (
        f"Assessed {len(nice)} nice-to-have requirement(s): {_format_counts(counts)}. "
        "Used as a differentiator only."
    )
    if caps:
        explanation += f" Deductions/caps applied: {len(caps)}."

    return ComponentScore.create(
        ScoreComponent.NICE_TO_HAVE_SKILLS,
        round(max(0.0, min(100.0, raw_score)), 2),
        explanation,
        evidence_ids=evidence_ids,
        caps_applied=caps,
        insufficient_information=False,
    )


def _score_stability_constraints(
    job: JobRequirement,
    resume: ResumeProfile,
    match_index: Mapping[str, EvidenceMatch],
) -> ComponentScore:
    constraints = job.constraints
    evidence_ids: list[str] = []
    caps: list[str] = []
    notes: list[str] = []
    insufficient = False

    if constraints:
        constraint_credits = {
            EvidenceClass.DEMONSTRATED: 1.0,
            EvidenceClass.PARTIALLY_DEMONSTRATED: 0.60,
            EvidenceClass.UNCERTAIN: 0.50,
            EvidenceClass.LISTED_WITHOUT_EVIDENCE: 0.40,
            # Unstated location/licence is uncertainty, not proven incompatibility.
            EvidenceClass.NOT_FOUND: 0.40,
        }
        total_weight = sum(c.importance for c in constraints)
        weighted_sum = 0.0
        unverified_hard = 0
        counts: dict[EvidenceClass, int] = {}
        for req in constraints:
            match = match_index.get(req.id)
            cls = match.classification if match else EvidenceClass.NOT_FOUND
            if match is not None:
                evidence_ids.append(match.id)
            counts[cls] = counts.get(cls, 0) + 1
            weighted_sum += req.importance * constraint_credits[cls]
            if req.is_hard_constraint and cls in (EvidenceClass.NOT_FOUND, EvidenceClass.UNCERTAIN):
                unverified_hard += 1

        raw_score = (weighted_sum / total_weight) * 100.0 if total_weight > 0 else 75.0
        if counts.get(EvidenceClass.NOT_FOUND, 0) > 0 or counts.get(EvidenceClass.UNCERTAIN, 0) > 0:
            insufficient = True
        notes.append(f"practical constraints: {_format_counts(counts)}")
        if unverified_hard:
            notes.append(f"{unverified_hard} hard constraint(s) need documented confirmation")
    else:
        raw_score = 75.0
        insufficient = True
        notes.append("no practical constraints specified in the JD (neutral baseline 75/100)")

    # Contradictory dates reduce reliability slightly (never penalise gaps!).
    if resume.contradictions:
        deduction = min(25.0, 10.0 * len(resume.contradictions))
        raw_score -= deduction
        caps.append(
            f"Timeline contradiction deduction (-{deduction:.0f}): {len(resume.contradictions)} "
            "date inconsistency(ies) require verification."
        )
        notes.append(f"{len(resume.contradictions)} date contradiction(s) flagged")

    if resume.timeline.gaps:
        notes.append(
            f"{len(resume.timeline.gaps)} employment gap(s) observed (not penalised in scoring)"
        )

    explanation = "Stability / practical constraints: " + "; ".join(notes) + "."
    return ComponentScore.create(
        ScoreComponent.STABILITY_CONSTRAINTS,
        round(max(0.0, min(100.0, raw_score)), 2),
        explanation,
        evidence_ids=evidence_ids,
        caps_applied=caps,
        insufficient_information=insufficient,
    )


# --- Public API ----------------------------------------------------------------------


def score_candidate(
    job: JobRequirement,
    resume: ResumeProfile,
    evidence_matches: Sequence[EvidenceMatch],
    *,
    today: date | None = None,
    thresholds: DecisionThresholds = DECISION_THRESHOLDS,
    credits: Mapping[EvidenceClass, float] = EVIDENCE_CREDITS,
) -> ScoreCard:
    """Compute a deterministic, fully explainable :class:`ScoreCard` (0-100)."""
    ref_today = today or date.today()
    match_index = _index_matches(evidence_matches)

    must_have_score, mh_coverage = _score_must_haves(job, match_index, credits)
    experience_score = _score_relevant_experience(job, resume, match_index, credits, ref_today)
    domain_score = _score_domain_fit(job, resume, evidence_matches, credits)
    impact_score = _score_evidence_of_impact(resume, evidence_matches)
    nice_score = _score_nice_to_haves(job, match_index, credits, mh_coverage, thresholds)
    stability_score = _score_stability_constraints(job, resume, match_index)

    components = [
        must_have_score,
        experience_score,
        domain_score,
        impact_score,
        nice_score,
        stability_score,
    ]
    insufficient_components = [c.component.label for c in components if c.insufficient_information]
    note_parts = [f"Resume extraction confidence: {resume.extraction_confidence:.0%}."]
    if insufficient_components:
        note_parts.append(
            f"Limited evidence for: {', '.join(insufficient_components)}."
        )
    if any(m.stuffing_flag for m in evidence_matches):
        note_parts.append("Keyword-stuffing safeguards reduced credit on flagged list-only terms.")
    if resume.contradictions:
        note_parts.append("Timeline date contradictions were detected; verify manually.")
    if resume.timeline.gaps:
        note_parts.append("Employment gaps are reported neutrally and do not reduce the score.")

    return ScoreCard.from_components(components, confidence_note=" ".join(note_parts))


__all__ = ["must_have_coverage", "score_candidate"]