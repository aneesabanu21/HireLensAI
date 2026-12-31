"""HireLens AI - Streamlit application.

Run with:  python -m streamlit run app.py
"""

import streamlit as st

from hirelens.config import load_settings
from hirelens.core.pipeline import STAGE_LABELS, run_assessment
from hirelens.enums import PipelineStage, ProcessingMode
from hirelens.errors import ConfigurationError, HireLensError
from hirelens.schemas import AssessmentResult, DocumentText
from hirelens.ui.components import render_results, render_sidebar
from hirelens.ui.inputs import document_summary, load_document, resume_preview
from hirelens.ui.sample_data import SAMPLES, SAMPLES_BY_KEY

_STAGE_ORDER = list(PipelineStage)
_SAMPLE_NONE = "none"


def _init_state() -> None:
    for key, default in {
        "resume_text": "",
        "job_text": "",
        "result": None,
        "error": None,
        "resume_mode": "Paste text",
        "job_mode": "Paste text",
    }.items():
        st.session_state.setdefault(key, default)


def _apply_sample() -> None:
    key = st.session_state.get("sample_choice", _SAMPLE_NONE)
    if key == _SAMPLE_NONE:
        return
    sample = SAMPLES_BY_KEY[key]
    st.session_state.update(
        resume_text=sample.resume,
        job_text=sample.job,
        resume_mode="Paste text",
        job_mode="Paste text",
        result=None,
        error=None,
    )


def _clear() -> None:
    st.session_state.update(
        resume_text="", job_text="", result=None, error=None, sample_choice=_SAMPLE_NONE
    )


def _input_block(title: str, prefix: str):
    """Render one document input. Returns (pasted_text, upload)."""
    st.subheader(title)
    mode = st.radio(
        "Input method",
        ["Paste text", "Upload file"],
        key=f"{prefix}_mode",
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode == "Upload file":
        upload = st.file_uploader(
            f"{title} file",
            type=["pdf", "docx", "txt"],
            key=f"{prefix}_upload",
            help="PDF, DOCX or TXT, up to 10 MB. Scanned (image-only) files are not supported.",
            label_visibility="collapsed",
        )
        return "", upload
    text = st.text_area(
        f"{title} text",
        key=f"{prefix}_text",
        height=300,
        placeholder=f"Paste the {title.lower()} here",
        label_visibility="collapsed",
    )
    return text, None


def _run(
    resume_doc: DocumentText, job_doc: DocumentText, mode: ProcessingMode
) -> AssessmentResult:
    settings = load_settings().model_copy(update={"provider": mode})
    with st.status("Analysing...", expanded=True) as status:

        def progress(stage: PipelineStage, event: str) -> None:
            if event == "start":
                status.update(label=f"Running {STAGE_LABELS[stage]}...")
            else:
                st.write(f"✓ Finished {STAGE_LABELS[stage]}")

        try:
            result = run_assessment(resume_doc, job_doc, settings=settings, progress=progress)
        except HireLensError:
            status.update(label="Analysis stopped", state="error")
            raise
        status.update(label="Analysis complete", state="complete", expanded=False)
    return result


def _handle_run(resume_text, resume_upload, job_text, job_upload, mode: ProcessingMode) -> None:
    st.session_state.error = None
    st.session_state.result = None
    try:
        resume_doc = load_document(pasted_text=resume_text, upload=resume_upload)
        job_doc = load_document(pasted_text=job_text, upload=job_upload)
        st.session_state.result = _run(resume_doc, job_doc, mode)
    except ConfigurationError as exc:
        st.session_state.error = f"Configuration problem: {exc.user_message}"
    except HireLensError as exc:
        st.session_state.error = exc.user_message


def main() -> None:
    st.set_page_config(page_title="HireLens AI", page_icon="🔍", layout="wide")
    _init_state()
    mode = render_sidebar()

    st.title("HireLens AI")
    st.caption(
        "Compare a resume with a job description and get an explainable, "
        "evidence-based assessment. Works for any profession."
    )

    st.selectbox(
        "Try a fictional example",
        options=[_SAMPLE_NONE, *(s.key for s in SAMPLES)],
        format_func=lambda k: "Choose an example..."
        if k == _SAMPLE_NONE
        else f"{SAMPLES_BY_KEY[k].title}: {SAMPLES_BY_KEY[k].description}",
        key="sample_choice",
        on_change=_apply_sample,
    )

    left, right = st.columns(2)
    with left:
        resume_text, resume_upload = _input_block("Resume", "resume")
    with right:
        job_text, job_upload = _input_block("Job description", "job")

    run_col, clear_col, _ = st.columns([1, 1, 4])
    run = run_col.button("Analyse candidate", type="primary")
    clear_col.button("Clear", on_click=_clear)

    if run:
        _handle_run(resume_text, resume_upload, job_text, job_upload, mode)

    if st.session_state.error:
        st.error(st.session_state.error, icon="🚫")

    # Preview of what the analysis will read (redacted), for the resume only.
    try:
        if resume_text.strip() or resume_upload is not None:
            doc = load_document(pasted_text=resume_text, upload=resume_upload)
            with st.expander("Resume extraction preview (personal details removed)"):
                for label, value in document_summary(doc).items():
                    st.write(f"**{label}:** {value}")
                for warning in doc.warnings:
                    st.warning(warning)
                preview, categories = resume_preview(doc)
                if categories:
                    st.caption(
                        "Removed before analysis: " + ", ".join(c.replace("_", " ") for c in categories)
                    )
                st.text(preview)
    except HireLensError as exc:
        st.warning(exc.user_message)

    result = st.session_state.result
    if result is not None:
        st.divider()
        render_results(result)


main()