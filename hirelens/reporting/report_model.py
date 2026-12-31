"""Renderer-independent structure of the recruitment assessment report.

``build_report`` turns an :class:`AssessmentResult` into plain sections. The Markdown and
DOCX writers only format these sections, so both outputs always say the same thing.
The report contains the redacted analysis only: never the original documents.
"""

from dataclasses import dataclass, field
from typing import Literal

from hirelens.config import SCORING_WEIGHTS
from hirelens.schemas import AssessmentResult
from hirelens.ui import view_models as vm

REPORT_TITLE = "HireLens AI - Recruitment Assessment Report"

PRIVACY_STATEMENT = (
    "Names, contact details and labelled personal fields (age, gender, marital status, "
    "religion, caste, nationality) are removed before analysis, and none of them is used "
    "for scoring. Employment gaps are shown for context and are never scored. Redaction is "
    "pattern based and may miss personal details written as free text."
)

MISSING_EVIDENCE_STATEMENT = (
    "'Not evidenced' means the resume does not show the requirement. It is not proof "
    "that the candidate lacks the skill or ability."
)


@dataclass(frozen=True)
class Block:
    kind: Literal["paragraph", "bullets", "table", "note"]
    text: str = ""
    items: tuple[str, ...] = ()
    headers: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Section:
    title: str
    blocks: list[Block] = field(default_factory=list)


@dataclass(frozen=True)
class Report:
    title: str
    subtitle: str
    sections: list[Section]


def _para(text: str) -> Block:
    return Block("paragraph", text=text)


def _note(text: str) -> Block:
    return Block("note", text=text)


def _bullets(items: list[str]) -> Block:
    return Block("bullets", items=tuple(items))


def _table(headers: list[str], rows: list[list[str]]) -> Block:
    return Block("table", headers=tuple(headers), rows=tuple(tuple(str(c) for c in r) for r in rows))


def _list_section(title: str, items: list[str], empty: str, note: str | None = None) -> Section:
    blocks = [_note(note)] if note else []
    blocks.append(_bullets(items) if items else _para(empty))
    return Section(title, blocks)


def build_report(result: AssessmentResult) -> Report:
    rec = result.recommendation
    card = result.score_card
    profile = result.resume_profile
    job = result.job_requirement
    info = result.processing
    style = vm.recommendation_style(rec.label)

    sections: list[Section] = []

    # 1. Recommendation
    rec_blocks = [
        _para(f"Recommendation: {rec.label.value}"),
        _para(f"Match score: {card.total_score:.1f} / 100"),
        _note(style["summary"] + " The recommendation is not decided by the score alone."),
        _para(rec.justification),
    ]
    if rec.documented_basis:
        rec_blocks += [_para("Documented basis:"), _bullets(rec.documented_basis)]
    rec_blocks.append(_para("Rules applied: " + ", ".join(rec.triggered_rules)))
    sections.append(Section("Recruiter recommendation", rec_blocks))

    # 2. Strengths, gaps
    sections.append(_list_section("Demonstrated strengths", rec.strengths, "None clearly demonstrated."))
    sections.append(_list_section("Partial matches", rec.partial_matches, "None."))
    sections.append(
        _list_section(
            "Missing evidence", rec.missing_evidence, "None.", note=MISSING_EVIDENCE_STATEMENT
        )
    )
    sections.append(_list_section("Uncertainties", rec.uncertainties, "None."))
    sections.append(_list_section("Potential concerns", rec.concerns, "None."))

    # 3. Score breakdown
    comp_rows = [
        [
            c.component.label,
            f"{c.weight:g}%",
            f"{c.raw_score:.1f}",
            f"{c.weighted_points:.1f}",
            "Limited information" if c.insufficient_information else "",
        ]
        for c in card.components
    ]
    score_blocks = [
        _table(["Component", "Weight", "Score (0-100)", "Points", "Note"], comp_rows),
        _para(
            "Weights: "
            + ", ".join(f"{c.label} {w:g}%" for c, w in SCORING_WEIGHTS.items())
            + "."
        ),
    ]
    if card.confidence_note:
        score_blocks.append(_note(card.confidence_note))
    for c in card.components:
        text = f"{c.component.label}: {c.explanation}"
        if c.caps_applied:
            text += " Limits applied: " + "; ".join(c.caps_applied) + "."
        score_blocks.append(_para(text))
    sections.append(Section("Score breakdown", score_blocks))

    # 4. Evidence comparison
    ev_rows = [
        [
            m.requirement_id,
            m.requirement_text,
            m.classification.label,
            vm.confidence_label(m.confidence),
            " | ".join(s.text for s in m.snippets) or "-",
            ", ".join(dict.fromkeys(s.source_section.value.replace("_", " ") for s in m.snippets))
            or "-",
            m.explanation,
        ]
        for m in result.evidence_matches
    ]
    ev_blocks = [
        _note(MISSING_EVIDENCE_STATEMENT),
        _table(
            ["ID", "Requirement", "Classification", "Confidence", "Resume evidence", "Section", "Explanation"],
            ev_rows,
        ),
    ]
    flagged = [m.requirement_id for m in result.evidence_matches if m.stuffing_flag]
    if flagged:
        ev_blocks.append(
            _para(
                "Repeated keywords without supporting context were detected for: "
                + ", ".join(flagged)
                + ". Credit was limited."
            )
        )
    sections.append(Section("Evidence comparison", ev_blocks))

    # 5. Interview guide
    iv_blocks: list[Block] = []
    if result.interview_questions:
        for i, q in enumerate(result.interview_questions, start=1):
            iv_blocks.append(_para(f"{i}. {q.question}"))
            iv_blocks.append(_note(f"Purpose: {q.purpose.value.replace('_', ' ')}"))
            iv_blocks.append(_para("A strong answer would show:"))
            iv_blocks.append(_bullets(list(q.strong_answer_indicators)))
    else:
        iv_blocks.append(_para("No interview questions were generated."))
    sections.append(Section("Interview guide", iv_blocks))

    # 6. Candidate profile
    prof_blocks = [
        _para(
            f"Extraction confidence: {vm.confidence_label(profile.extraction_confidence)}. "
            f"Experience found: {vm.format_months(profile.timeline.total_experience_months)}. "
            f"Skills found: {len(profile.skills)}."
        )
    ]
    if profile.summary:
        prof_blocks.append(_para(profile.summary))
    for title, rows in (
        ("Work experience", vm.experience_rows(profile)),
        ("Education", vm.education_rows(profile)),
        ("Certifications", vm.certification_rows(profile)),
    ):
        if rows:
            prof_blocks.append(_para(title))
            prof_blocks.append(_table(list(rows[0]), [[str(v) for v in r.values()] for r in rows]))
    if profile.skills:
        prof_blocks.append(_para("Skills: " + ", ".join(s.name for s in profile.skills)))
    if profile.timeline.gaps:
        prof_blocks.append(
            _para(
                "Employment gaps (context only, not scored): "
                + "; ".join(
                    f"{g.start:%b %Y} to {g.end:%b %Y} ({vm.format_months(g.months)})"
                    for g in profile.timeline.gaps
                )
            )
        )
    if profile.contradictions:
        prof_blocks.append(_para("Contradictory information to verify:"))
        prof_blocks.append(_bullets(profile.contradictions))
    sections.append(Section("Candidate profile (personal details removed)", prof_blocks))

    # 7. Job requirements
    job_blocks = [
        _para(
            f"Role: {job.title}. Seniority: {job.seniority.value.replace('_', ' ')}. "
            f"Experience: {job.experience_expectation.description or 'not stated'}."
        )
    ]
    req_rows = vm.requirement_rows(result)
    if req_rows:
        job_blocks.append(
            _table(
                ["ID", "Requirement", "Category", "Hard constraint"],
                [[r["ID"], r["Requirement"], r["Category"], r["Hard constraint"]] for r in req_rows],
            )
        )
    if job.jd_warnings:
        job_blocks.append(_para("Job description notes:"))
        job_blocks.append(_bullets(job.jd_warnings))
    sections.append(Section("Job requirement analysis", job_blocks))

    # 8. Reliability
    rel_blocks = [_para("Processing: " + info.banner_text)]
    if info.model_name:
        rel_blocks.append(_para(f"Model: {info.model_name}"))
    if info.stage_modes:
        rel_blocks.append(
            _table(
                ["Stage", "Processing"],
                [[r["Stage"], r["Processing"]] for r in vm.stage_mode_rows(result)],
            )
        )
    if result.warnings:
        rel_blocks.append(_para("Data quality notes:"))
        rel_blocks.append(_bullets(result.warnings))
    if result.assumptions:
        rel_blocks.append(_para("Assumptions:"))
        rel_blocks.append(_bullets(result.assumptions))
    sections.append(Section("Reliability, assumptions and limits", rel_blocks))

    # 9. Fairness
    sections.append(
        Section("Fairness and privacy", [_para(PRIVACY_STATEMENT), _note(result.disclaimer)])
    )

    subtitle = (
        f"{result.candidate_label} | Role: {job.title} | "
        f"Generated {result.generated_at:%Y-%m-%d %H:%M} UTC"
    )
    return Report(REPORT_TITLE, subtitle, sections)