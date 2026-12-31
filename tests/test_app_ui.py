"""Smoke tests that drive the real Streamlit app with ``streamlit.testing``.

File upload widgets are not supported by AppTest, so these use the paste and sample
paths. Upload parsing is covered in ``test_ui_view_models.py``.
"""

from pathlib import Path

import pytest

from hirelens.enums import ProcessingMode

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

TIMEOUT = 90
APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _fresh() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [w.value for w in at.warning]
    parts += [i.value for i in at.info] + [s.value for s in at.success]
    return "\n".join(parts)


def test_initial_page_loads_with_guidance():
    at = _fresh()
    assert not at.exception
    assert at.title[0].value == "HireLens AI"
    assert len(at.text_area) == 2
    text = _all_text(at)
    assert "decision support" in text.lower()
    assert "Rule-based" in text
    assert "Local embedding" in text


def test_empty_input_shows_friendly_error_not_crash():
    at = _fresh()
    _button(at, "Analyse candidate").click().run()
    assert not at.exception
    assert at.error and "paste the text or upload a file" in at.error[0].value.lower()
    assert not at.tabs


def test_too_short_input_shows_error():
    at = _fresh()
    at.text_area(key="resume_text").set_value("hi")
    at.text_area(key="job_text").set_value("hi")
    _button(at, "Analyse candidate").click().run()
    assert not at.exception
    assert at.error


def test_sample_runs_end_to_end_and_shows_all_sections():
    at = _fresh()
    at.selectbox(key="sample_choice").select("analyst").run()
    assert len(at.text_area[0].value) > 100
    _button(at, "Analyse candidate").click().run()
    assert not at.exception
    assert not at.error
    assert [t.label for t in at.tabs] == [
        "Summary",
        "Candidate profile",
        "Job requirements",
        "Evidence",
        "Score breakdown",
        "Interview guide",
        "Export",
    ]
    text = _all_text(at)
    assert "not AI-generated" in text
    assert any(
        label in text for label in ("SHORTLIST", "HUMAN REVIEW", "HOLD", "REJECT")
    )
    metrics = {m.label: m.value for m in at.metric}
    assert "Match score" in metrics and "/ 100" in metrics["Match score"]
    # Personal details from the sample must not be echoed anywhere on the page.
    assert "casey.brooks@example.com" not in text
    assert "Casey Brooks" not in text


def test_clear_resets_inputs_and_results():
    at = _fresh()
    at.selectbox(key="sample_choice").select("clinic").run()
    _button(at, "Analyse candidate").click().run()
    assert at.tabs
    _button(at, "Clear").click().run()
    assert not at.exception
    assert not at.tabs
    assert at.text_area[0].value == ""


@pytest.mark.parametrize("key", ["clinic", "finance", "marketing", "analyst"])
def test_every_sample_renders_without_exception(key):
    at = _fresh()
    at.selectbox(key="sample_choice").select(key).run()
    _button(at, "Analyse candidate").click().run()
    assert not at.exception
    assert at.tabs


def test_selecting_embedding_without_its_package_falls_back_and_says_so(monkeypatch):
    from hirelens.providers import embedding_encoder

    monkeypatch.setattr(embedding_encoder, "sentence_transformers_installed", lambda: False)
    at = _fresh()
    at.radio(key="engine_mode").set_value(ProcessingMode.LOCAL_EMBEDDING).run()
    at.selectbox(key="sample_choice").select("analyst").run()
    next(b for b in at.button if b.label == "Analyse candidate").click().run()
    assert not at.exception
    assert not at.error
    text = _all_text(at)
    assert "fallback was used" in text
    assert "requirements-embeddings.txt" in text
    assert "not AI-generated" in text


def test_selecting_embedding_with_an_injected_encoder_labels_the_result(monkeypatch):
    from hirelens.providers import embedding_encoder, local_embedding

    class Tiny:
        model_name = "tiny-test-encoder"

        def encode(self, texts):
            return [[float(len(t) % 7 + 1), 1.0, float(t.count("a") % 5 + 1)] for t in texts]

    monkeypatch.setattr(embedding_encoder, "sentence_transformers_installed", lambda: True)
    monkeypatch.setattr(
        local_embedding, "SentenceTransformerEncoder", lambda name, cache=None: Tiny()
    )
    at = _fresh()
    at.radio(key="engine_mode").set_value(ProcessingMode.LOCAL_EMBEDDING).run()
    at.selectbox(key="sample_choice").select("analyst").run()
    next(b for b in at.button if b.label == "Analyse candidate").click().run()
    assert not at.exception
    text = _all_text(at)
    assert "Local embedding model" in text
    assert "not generative AI" in text
    assert "fallback was used" not in text