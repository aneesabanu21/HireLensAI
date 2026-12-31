"""Tests for the pure UI helpers (no Streamlit runtime needed)."""

import json
from datetime import date

import pytest

from hirelens.core.pipeline import assess_texts
from hirelens.enums import EvidenceClass, RecommendationLabel
from hirelens.errors import UnreadableDocumentError, UnsupportedFileTypeError
from hirelens.ui import view_models as vm
from hirelens.ui.charts import component_points_figure, evidence_counts_figure
from hirelens.ui.inputs import document_summary, load_document, resume_preview
from hirelens.ui.sample_data import SAMPLES, SAMPLES_BY_KEY

TODAY = date(2026, 12, 19)


@pytest.fixture(scope="module")
def result():
    s = SAMPLES_BY_KEY["analyst"]
    return assess_texts(s.resume, s.job, today=TODAY)


class FakeUpload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_escape_markdown_neutralises_specials():
    out = vm.escape_markdown("Saved $5M <b>x</b> *bold* `code` #1 [l](u)")
    for ch in "$<>*`#[]":
        assert f"\\{ch}" in out
    assert vm.escape_markdown(None) == ""


def test_every_recommendation_has_a_style():
    for label in RecommendationLabel:
        style = vm.recommendation_style(label)
        assert style["icon"] and style["color"].startswith("#") and style["summary"]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, "<1 ms"), (0.25, "250 ms"), (2.34, "2.3 s")],
)
def test_format_duration(seconds, expected):
    assert vm.format_duration(seconds) == expected


def test_confidence_and_months_labels():
    assert vm.confidence_label(0.9) == "High"
    assert vm.confidence_label(0.6) == "Medium"
    assert vm.confidence_label(0.2) == "Low"
    assert vm.format_months(0) == "0 mo"
    assert vm.format_months(30) == "2 yr 6 mo"
    assert vm.format_months(24) == "2 yr"


def test_component_rows_cover_six_weighted_dimensions(result):
    rows = vm.component_rows(result)
    assert len(rows) == 6
    assert sum(r["Weight (%)"] for r in rows) == pytest.approx(100.0)
    assert sum(r["Points"] for r in rows) == pytest.approx(result.score_card.total_score, abs=0.7)


def test_evidence_rows_match_every_requirement(result):
    rows = vm.evidence_rows(result)
    assert len(rows) == len(result.evidence_matches)
    assert all(r["Explanation"] for r in rows)
    positive = [r for r in rows if "Demonstrated" in r["Classification"]]
    assert positive and all(r["Resume evidence"] for r in positive)


def test_evidence_counts_include_every_class(result):
    counts = vm.evidence_counts(result.evidence_matches)
    assert set(counts) == {c.label for c in EvidenceClass}
    assert sum(counts.values()) == len(result.evidence_matches)


def test_profile_and_requirement_rows(result):
    assert vm.requirement_rows(result)
    assert vm.experience_rows(result.resume_profile)
    assert vm.education_rows(result.resume_profile)
    assert vm.skill_rows(result.resume_profile)
    assert vm.timing_rows(result)
    assert vm.stage_mode_rows(result)
    assert vm.certification_rows(result.resume_profile) == []


def test_assessment_filename_is_safe(result):
    name = vm.assessment_filename(result, ".json")
    assert name.startswith("hirelens-assessment-") and name.endswith(".json")
    assert not any(c in name for c in ' /\\:"')


def test_json_export_is_valid_and_redacted(result):
    data = json.loads(vm.result_json_bytes(result))
    assert data["recommendation"]["label"] in {l.value for l in RecommendationLabel}
    text = json.dumps(data)
    assert "casey.brooks@example.com" not in text
    assert "Casey Brooks" not in text
    assert "14 March 1994" not in text


def test_figures_build(result):
    fig = component_points_figure(result)
    assert len(fig.data) == 2 and len(fig.data[0].y) == 6
    assert len(evidence_counts_figure(result).data) == 1


def test_load_document_prefers_upload_and_rejects_empty():
    doc = load_document(
        pasted_text="ignored",
        upload=FakeUpload("cv.txt", b"Experience\nNurse at a clinic, 2019 - 2022.\n" * 5),
    )
    assert doc.filename == "cv.txt"
    assert "Nurse" in doc.text
    with pytest.raises(UnreadableDocumentError):
        load_document(pasted_text="   ")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(upload=FakeUpload("cv.doc", b"x"))
    with pytest.raises(UnreadableDocumentError):
        load_document(upload=FakeUpload("cv.pdf", b"not a pdf"))


def test_resume_preview_is_redacted_and_truncated():
    s = SAMPLES_BY_KEY["clinic"]
    doc = load_document(pasted_text=s.resume)
    text, categories = resume_preview(doc, limit=200)
    assert "example.com" not in text
    assert "email" in categories
    assert text.endswith("[preview truncated]")
    assert document_summary(doc)["Source"] == "PASTED"


def test_all_samples_run_and_are_labelled_rule_based():
    assert len(SAMPLES) == 4
    for sample in SAMPLES:
        res = assess_texts(sample.resume, sample.job, today=TODAY)
        assert not res.processing.is_ai_generated
        assert "not AI-generated" in res.processing.banner_text