"""Pure display helpers for the Streamlit app.

Nothing here imports Streamlit, so everything can be unit tested. The functions turn
:class:`~hirelens.schemas.AssessmentResult` data into plain rows and strings.
"""

import re
from typing import Any

from hirelens.enums import EvidenceClass, RecommendationLabel
from hirelens.schemas import (
    AssessmentResult,
    EvidenceMatch,
    ResumeProfile,
    Requirement,
)

# Colours are paired with text and an icon, so meaning never depends on colour alone.
RECOMMENDATION_STYLES: dict[RecommendationLabel, dict[str, str]] = {
    RecommendationLabel.SHORTLIST: {
        "icon": "✅",
        "color": "#1b7f4b",
        "summary": "Strong evidence for most essential requirements.",
    },
    RecommendationLabel.HUMAN_REVIEW: {
        "icon": "🔎",
        "color": "#b36b00",
        "summary": "Important evidence is unclear and needs a person's judgement.",
    },
    RecommendationLabel.HOLD: {
        "icon": "⏸️",
        "color": "#5a6b7d",
        "summary": "Potential, but material gaps make this a lower priority.",
    },
    RecommendationLabel.REJECT: {
        "icon": "⛔",
        "color": "#b3261e",
        "summary": "Essential requirements are clearly absent from the documents.",
    },
}

EVIDENCE_ICONS: dict[EvidenceClass, str] = {
    EvidenceClass.DEMONSTRATED: "🟢",
    EvidenceClass.PARTIALLY_DEMONSTRATED: "🟡",
    EvidenceClass.UNCERTAIN: "🟠",
    EvidenceClass.LISTED_WITHOUT_EVIDENCE: "⚪",
    EvidenceClass.NOT_FOUND: "🔴",
}

_MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]<>#$~|])")


def escape_markdown(text: str | None) -> str:
    """Escape characters that Streamlit's markdown would otherwise interpret.

    Resume text is untrusted. ``$`` is escaped so currency amounts are never
    rendered as maths, and ``<`` / ``>`` so text cannot become HTML.
    """
    if not text:
        return ""
    return _MARKDOWN_SPECIALS.sub(r"\\\1", text)


def recommendation_style(label: RecommendationLabel) -> dict[str, str]:
    return RECOMMENDATION_STYLES[label]


def format_duration(seconds: float) -> str:
    if seconds < 0.001:
        return "<1 ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.1f} s"


def confidence_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "High"
    if confidence >= 0.5:
        return "Medium"
    return "Low"


def format_months(months: float) -> str:
    whole = round(months)
    years, rest = divmod(whole, 12)
    parts = []
    if years:
        parts.append(f"{years} yr")
    if rest or not years:
        parts.append(f"{rest} mo")
    return " ".join(parts)


def component_rows(result: AssessmentResult) -> list[dict[str, Any]]:
    rows = []
    for comp in result.score_card.components:
        rows.append(
            {
                "Component": comp.component.label,
                "Weight (%)": round(comp.weight, 1),
                "Score (0-100)": round(comp.raw_score, 1),
                "Points": round(comp.weighted_points, 1),
                "Limited information": "Yes" if comp.insufficient_information else "No",
            }
        )
    return rows


def evidence_counts(matches: list[EvidenceMatch]) -> dict[str, int]:
    counts = {cls.label: 0 for cls in EvidenceClass}
    for match in matches:
        counts[match.classification.label] += 1
    return counts


def _requirement_lookup(result: AssessmentResult) -> dict[str, Requirement]:
    return {req.id: req for req in result.job_requirement.requirements}


def evidence_rows(result: AssessmentResult) -> list[dict[str, Any]]:
    lookup = _requirement_lookup(result)
    rows = []
    for match in result.evidence_matches:
        req = lookup.get(match.requirement_id)
        rows.append(
            {
                "ID": match.requirement_id,
                "Requirement": match.requirement_text,
                "Type": req.category.value.replace("_", " ") if req else "",
                "Classification": f"{EVIDENCE_ICONS[match.classification]} "
                f"{match.classification.label}",
                "Confidence": confidence_label(match.confidence),
                "Resume evidence": " | ".join(s.text for s in match.snippets),
                "Source section": ", ".join(
                    dict.fromkeys(s.source_section.value for s in match.snippets)
                ),
                "Explanation": match.explanation,
            }
        )
    return rows


def requirement_rows(result: AssessmentResult) -> list[dict[str, Any]]:
    return [
        {
            "ID": req.id,
            "Requirement": req.text,
            "Category": req.category.value.replace("_", " "),
            "Hard constraint": "Yes" if req.is_hard_constraint else "No",
            "Expected evidence": req.evidence_expected or "",
            "Note": req.ambiguity_note or "",
        }
        for req in result.job_requirement.requirements
    ]


def experience_rows(profile: ResumeProfile) -> list[dict[str, Any]]:
    rows = []
    for exp in profile.experiences:
        if exp.is_current:
            period = f"{exp.start_date:%b %Y} - present" if exp.start_date else "present"
        elif exp.start_date and exp.end_date:
            period = f"{exp.start_date:%b %Y} - {exp.end_date:%b %Y}"
        else:
            period = exp.raw_date_text or "Dates not found"
        rows.append(
            {
                "Title": exp.title or "Not found",
                "Organisation": exp.organization or "Not found",
                "Period": period,
                "Confidence": confidence_label(exp.confidence),
            }
        )
    return rows


def education_rows(profile: ResumeProfile) -> list[dict[str, Any]]:
    return [
        {
            "Qualification": e.degree or "Not found",
            "Field": e.field_of_study or "",
            "Institution": e.institution or "",
            "Year": e.year_completed or "",
        }
        for e in profile.education
    ]


def skill_rows(profile: ResumeProfile) -> list[dict[str, Any]]:
    return [
        {
            "Skill": s.name,
            "Listed in skills section": "Yes" if s.listed_in_skills_section else "No",
            "Used in described work": s.contextual_mentions,
        }
        for s in profile.skills
    ]


def certification_rows(profile: ResumeProfile) -> list[dict[str, Any]]:
    return [
        {"Certification": c.name, "Issuer": c.issuer or "", "Year": c.year or ""}
        for c in profile.certifications
    ]


def timing_rows(result: AssessmentResult) -> list[dict[str, str]]:
    return [
        {"Step": name.replace("_", " ").capitalize(), "Time": format_duration(sec)}
        for name, sec in result.processing.timings_seconds.items()
    ]


def stage_mode_rows(result: AssessmentResult) -> list[dict[str, str]]:
    return [
        {"Stage": stage.value.replace("_", " ").capitalize(), "Processing": mode.label}
        for stage, mode in result.processing.stage_modes.items()
    ]


def assessment_filename(result: AssessmentResult, extension: str) -> str:
    stamp = result.generated_at.strftime("%Y%m%d-%H%M")
    label = re.sub(r"[^A-Za-z0-9]+", "-", result.candidate_label).strip("-") or "candidate"
    return f"hirelens-assessment-{label}-{stamp}.{extension.lstrip('.')}"


def result_json_bytes(result: AssessmentResult) -> bytes:
    """Machine-readable export. Contains the redacted analysis only, never raw input."""
    return result.model_dump_json(indent=2).encode("utf-8")