"""Streamlit rendering functions. Display logic lives in ``view_models``."""

import pandas as pd
import streamlit as st

from hirelens.config import SCORING_WEIGHTS, AppSettings, load_settings
from hirelens.enums import ProcessingMode, QuestionPurpose
from hirelens.errors import HireLensError
from hirelens.reporting import build_docx_report, build_markdown_report
from hirelens.providers.registry import build_default_registry
from hirelens.schemas import AssessmentResult
from hirelens.ui import view_models as vm
from hirelens.ui.charts import component_points_figure, evidence_counts_figure

_PURPOSE_LABELS = {
    QuestionPurpose.MISSING_EVIDENCE: "Missing evidence",
    QuestionPurpose.VERIFY_CLAIM: "Verify a claim",
    QuestionPurpose.CLARIFY_INCONSISTENCY: "Clarify an inconsistency",
    QuestionPurpose.PROBE_DEPTH: "Probe depth",
}

_MODE_NOTES = {
    ProcessingMode.RULE_BASED: "Deterministic rules. Not AI-generated.",
    ProcessingMode.LOCAL_EMBEDDING: "Semantic matching on this computer; extraction stays "
    "rule-based. Needs the optional sentence-transformers package.",
    ProcessingMode.THINKBRIDGE_AI: "Thinkbridge AI model. Not available until its API "
    "details are confirmed.",
}


def _table(rows: list[dict], *, empty: str) -> None:
    if not rows:
        st.caption(empty)
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _bullets(items: list[str], *, empty: str) -> None:
    if not items:
        st.caption(empty)
        return
    for item in items:
        st.markdown(f"- {vm.escape_markdown(item)}")


# --- Sidebar ---------------------------------------------------------------------


def _engine_status(mode: ProcessingMode, registry, settings) -> tuple[bool, str]:
    """Whether ``mode`` can start right now, and a short reason if not."""
    if not registry.is_registered(mode):
        return False, "not available in this build"
    try:
        registry.create(mode, settings)
    except HireLensError as exc:
        return False, exc.user_message
    return True, "available"


def render_sidebar() -> ProcessingMode:
    """Render the sidebar and return the processing mode the user chose."""
    with st.sidebar:
        st.header("HireLens AI")
        st.caption("Evidence-based resume-to-job matching for recruiters.")

        st.subheader("Processing engine")
        registry = build_default_registry()
        try:
            settings = load_settings()
        except HireLensError:
            settings = AppSettings()  # a bad .env must not stop the page from loading
        registered = registry.registered_modes()
        default = settings.provider if settings.provider in registered else ProcessingMode.RULE_BASED
        chosen = st.radio(
            "Engine",
            registered,
            index=registered.index(default),
            format_func=lambda m: m.label,
            key="engine_mode",
            label_visibility="collapsed",
        )
        for mode in ProcessingMode:
            ok, reason = _engine_status(mode, registry, settings)
            icon = "🟢" if ok else "⚪"
            st.markdown(f"{icon} **{mode.label}**")
            st.caption(f"{_MODE_NOTES[mode]} Status: {reason}")
        st.caption(
            "If the chosen engine cannot run, the app falls back to the rule-based engine "
            "and says so. Every result is labelled with the engine that produced it."
        )

        st.subheader("Fairness and privacy")
        st.markdown(
            "- Names, contact details and labelled personal fields (age, gender, "
            "marital status, religion, caste, nationality) are removed before analysis.\n"
            "- Scores use only job-relevant evidence.\n"
            "- Employment gaps are shown for context and are never scored.\n"
            "- Documents are processed in memory and not stored by the app."
        )
        st.caption(
            "Redaction is pattern based and may miss personal details written as "
            "free text, such as an unlabelled age."
        )

        st.subheader("Human oversight")
        st.info(
            "HireLens AI is decision support. A person makes every hiring decision.",
            icon="ℹ️",
        )
    return chosen


# --- Results ---------------------------------------------------------------------


def render_processing_banner(result: AssessmentResult) -> None:
    info = result.processing
    text = info.banner_text
    if info.fallback_used:
        st.warning(text, icon="⚠️")
    else:
        st.info(text, icon="⚙️")


def render_summary(result: AssessmentResult) -> None:
    rec = result.recommendation
    style = vm.recommendation_style(rec.label)
    score = result.score_card.total_score

    left, right = st.columns([1, 2])
    with left:
        with st.container(border=True):
            st.caption("Recruiter recommendation")
            st.markdown(
                f"<div style='font-size:1.8rem;font-weight:700;color:{style['color']}'>"
                f"{style['icon']} {rec.label.value}</div>",
                unsafe_allow_html=True,
            )
            st.caption(style["summary"])
            st.metric("Match score", f"{score:.1f} / 100")
            st.caption("The recommendation is not decided by the score alone.")
    with right:
        with st.container(border=True):
            st.markdown("**Why this recommendation**")
            st.write(rec.justification)
            if rec.documented_basis:
                st.markdown("**Documented basis**")
                _bullets(rec.documented_basis, empty="")
            st.caption("Rules applied: " + ", ".join(rec.triggered_rules))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Demonstrated strengths")
        _bullets(rec.strengths, empty="No requirement is clearly demonstrated.")
        st.markdown("#### Partial matches")
        _bullets(rec.partial_matches, empty="None.")
    with c2:
        st.markdown("#### Missing evidence")
        st.caption("Not found in the resume. This is not proof the candidate lacks the skill.")
        _bullets(rec.missing_evidence, empty="None.")
        st.markdown("#### Uncertainties")
        _bullets(rec.uncertainties, empty="None.")
        st.markdown("#### Potential concerns")
        _bullets(rec.concerns, empty="None.")

    if result.warnings:
        with st.expander(f"Data quality notes ({len(result.warnings)})"):
            _bullets(result.warnings, empty="")


def render_profile(result: AssessmentResult) -> None:
    profile = result.resume_profile
    c1, c2, c3 = st.columns(3)
    c1.metric("Extraction confidence", vm.confidence_label(profile.extraction_confidence))
    c2.metric("Experience found", vm.format_months(profile.timeline.total_experience_months))
    c3.metric("Skills found", len(profile.skills))

    if profile.redaction_applied:
        st.success(
            "Personal details removed before analysis: "
            + ", ".join(c.replace("_", " ") for c in profile.redacted_categories),
            icon="🔒",
        )
    if profile.summary:
        st.markdown("**Summary**")
        st.write(profile.summary)

    st.markdown("#### Work experience")
    _table(vm.experience_rows(profile), empty="No dated work experience was found.")
    for exp in profile.experiences:
        if exp.responsibilities or exp.achievements:
            title = f"{exp.title or 'Role'} at {exp.organization or 'organisation not found'}"
            with st.expander(title):
                for line in [*exp.responsibilities, *exp.achievements]:
                    st.markdown(f"- {vm.escape_markdown(line)}")

    st.markdown("#### Education")
    _table(vm.education_rows(profile), empty="No education found.")
    st.markdown("#### Skills")
    _table(vm.skill_rows(profile), empty="No skills found.")
    st.markdown("#### Certifications")
    _table(vm.certification_rows(profile), empty="No certifications found.")

    st.markdown("#### Timeline")
    tl = profile.timeline
    if tl.gaps:
        st.caption(
            "Gaps are shown for context only. They are not scored and may have many "
            "ordinary explanations."
        )
        for gap in tl.gaps:
            st.markdown(f"- {gap.start:%b %Y} to {gap.end:%b %Y} ({vm.format_months(gap.months)})")
    else:
        st.caption("No notable gaps detected.")
    if tl.overlaps:
        _bullets(tl.overlaps, empty="")
    if profile.contradictions:
        st.warning("Contradictory information was detected. Please verify.")
        _bullets(profile.contradictions, empty="")
    if profile.missing_sections:
        st.caption(
            "Sections not found: "
            + ", ".join(s.value.replace("_", " ") for s in profile.missing_sections)
        )
    if profile.extraction_warnings:
        with st.expander("Extraction notes"):
            _bullets(profile.extraction_warnings, empty="")


def render_job(result: AssessmentResult) -> None:
    job = result.job_requirement
    c1, c2, c3 = st.columns(3)
    c1.metric("Role", job.title)
    c2.metric("Seniority", job.seniority.value.replace("_", " ").title())
    exp = job.experience_expectation
    c3.metric("Experience", exp.description or "Not stated")

    if job.domain_description:
        st.markdown("**Domain / problem area**")
        st.write(job.domain_description)
    st.markdown("#### Requirements")
    _table(vm.requirement_rows(result), empty="No requirements were extracted.")
    st.markdown("#### Responsibilities")
    _bullets(job.responsibilities, empty="No responsibilities were extracted.")
    if job.jd_warnings:
        st.warning("Job description notes")
        _bullets(job.jd_warnings, empty="")


def render_evidence(result: AssessmentResult) -> None:
    st.plotly_chart(evidence_counts_figure(result))
    st.caption(
        "Each requirement is compared with the resume. 'Not evidenced' means the "
        "resume does not show it, not that the candidate lacks it."
    )
    _table(vm.evidence_rows(result), empty="No requirements to compare.")
    flagged = [m for m in result.evidence_matches if m.stuffing_flag]
    if flagged:
        st.warning(
            "Repeated keywords without supporting context were detected for: "
            + ", ".join(m.requirement_id for m in flagged)
            + ". Credit was limited."
        )
    with st.expander("Evidence detail"):
        for m in result.evidence_matches:
            icon = vm.EVIDENCE_ICONS[m.classification]
            st.markdown(
                f"**{icon} {m.requirement_id}: {vm.escape_markdown(m.requirement_text)}**  \n"
                f"{m.classification.label}, confidence {vm.confidence_label(m.confidence)}"
            )
            st.caption(m.explanation)
            for snip in m.snippets:
                st.markdown(
                    f"> {vm.escape_markdown(snip.text)}  \n"
                    f"> *Section: {snip.source_section.value.replace('_', ' ')}*"
                )


def render_scores(result: AssessmentResult) -> None:
    card = result.score_card
    st.metric("Total match score", f"{card.total_score:.1f} / 100")
    st.plotly_chart(component_points_figure(result))
    _table(vm.component_rows(result), empty="")
    st.caption(
        "Weights: "
        + ", ".join(f"{c.label} {w:g}%" for c, w in SCORING_WEIGHTS.items())
        + "."
    )
    if card.confidence_note:
        st.info(card.confidence_note)
    for comp in card.components:
        with st.expander(f"{comp.component.label}: {comp.weighted_points:.1f} points"):
            st.write(comp.explanation)
            if comp.caps_applied:
                st.markdown("**Limits applied**")
                _bullets(comp.caps_applied, empty="")
            if comp.insufficient_information:
                st.caption("There was too little information to score this fully.")
            if comp.evidence_ids:
                st.caption("Evidence used: " + ", ".join(comp.evidence_ids))


def render_interview(result: AssessmentResult) -> None:
    questions = result.interview_questions
    if not questions:
        st.caption("No interview questions were generated.")
        return
    st.caption(
        "Questions are based on this candidate's resume and on requirements that "
        "need verification. They are not about personal characteristics."
    )
    for i, q in enumerate(questions, start=1):
        with st.container(border=True):
            st.markdown(f"**{i}. {vm.escape_markdown(q.question)}**")
            st.caption(f"Purpose: {_PURPOSE_LABELS.get(q.purpose, q.purpose.value)}")
            if q.linked_evidence_id:
                st.caption(f"Linked evidence: {q.linked_evidence_id}")
            st.markdown("A strong answer would show:")
            _bullets(q.strong_answer_indicators, empty="")


def render_export(result: AssessmentResult) -> None:
    st.markdown("#### Processing details")
    info = result.processing
    st.write(f"{info.label}" + (f" ({info.model_name})" if info.model_name else ""))
    _table(vm.stage_mode_rows(result), empty="")
    _table(vm.timing_rows(result), empty="")
    if result.assumptions:
        st.markdown("#### Assumptions")
        _bullets(result.assumptions, empty="")

    st.markdown("#### Download")
    docx_col, md_col, json_col = st.columns(3)
    docx_col.download_button(
        "Download report (Word)",
        data=build_docx_report(result),
        file_name=vm.assessment_filename(result, "docx"),
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        type="primary",
    )
    md_col.download_button(
        "Download report (Markdown)",
        data=build_markdown_report(result),
        file_name=vm.assessment_filename(result, "md"),
        mime="text/markdown",
    )
    json_col.download_button(
        "Download data (JSON)",
        data=vm.result_json_bytes(result),
        file_name=vm.assessment_filename(result, "json"),
        mime="application/json",
    )
    st.caption(
        "Reports contain the redacted analysis, not the original documents. "
        "Share them only with people involved in the hiring decision."
    )
    st.caption(result.disclaimer)


def render_results(result: AssessmentResult) -> None:
    render_processing_banner(result)
    tabs = st.tabs(
        [
            "Summary",
            "Candidate profile",
            "Job requirements",
            "Evidence",
            "Score breakdown",
            "Interview guide",
            "Export",
        ]
    )
    renderers = [
        render_summary,
        render_profile,
        render_job,
        render_evidence,
        render_scores,
        render_interview,
        render_export,
    ]
    for tab, renderer in zip(tabs, renderers, strict=True):
        with tab:
            renderer(result)
    st.caption(result.disclaimer)


__all__ = ["render_results", "render_sidebar"]