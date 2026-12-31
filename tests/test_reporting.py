"""Tests for the downloadable assessment reports."""

import io
from datetime import date

import pytest
from docx import Document

from hirelens.core.pipeline import assess_texts
from hirelens.reporting import build_docx_report, build_markdown_report, build_report
from hirelens.ui.sample_data import SAMPLES, SAMPLES_BY_KEY

TODAY = date(2026, 12, 19)
SECTION_TITLES = [
    "Recruiter recommendation",
    "Demonstrated strengths",
    "Partial matches",
    "Missing evidence",
    "Uncertainties",
    "Potential concerns",
    "Score breakdown",
    "Evidence comparison",
    "Interview guide",
    "Candidate profile (personal details removed)",
    "Job requirement analysis",
    "Reliability, assumptions and limits",
    "Fairness and privacy",
]


@pytest.fixture(scope="module")
def results():
    return {
        s.key: assess_texts(s.resume, s.job, today=TODAY) for s in SAMPLES
    }


def test_report_has_all_sections_in_order(results):
    report = build_report(results["analyst"])
    assert [s.title for s in report.sections] == SECTION_TITLES


def test_markdown_contains_key_content(results):
    r = results["analyst"]
    md = build_markdown_report(r).decode()
    assert r.recommendation.label.value in md
    assert f"{r.score_card.total_score:.1f} / 100" in md
    for comp in r.score_card.components:
        assert comp.component.label in md
    assert "not proof" in md
    assert "not AI-generated" in md
    assert r.disclaimer in md
    assert "A strong answer would show" in md


def test_docx_opens_and_contains_headings_and_tables(results):
    r = results["clinic"]
    doc = Document(io.BytesIO(build_docx_report(r)))
    headings = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    for title in SECTION_TITLES:
        assert title in headings
    assert len(doc.tables) >= 3
    text = "\n".join(p.text for p in doc.paragraphs)
    assert r.recommendation.label.value in text


@pytest.mark.parametrize("key", [s.key for s in SAMPLES])
def test_reports_never_contain_personal_details(results, key):
    r = results[key]
    sample = SAMPLES_BY_KEY[key]
    md = build_markdown_report(r).decode()
    doc = Document(io.BytesIO(build_docx_report(r)))
    docx_text = "\n".join(p.text for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            docx_text += "\n".join(c.text for c in row.cells)
    first_line = sample.resume.strip().splitlines()[0]
    for text in (md, docx_text):
        assert "example.com" not in text
        assert first_line not in text
        assert "+1 555" not in text


def test_markdown_table_cells_escape_pipes(results):
    from hirelens.reporting.markdown_report import _cell

    assert _cell("a|b\nc") == "a\\|b c"


def test_rule_based_report_not_labelled_ai(results):
    md = build_markdown_report(results["finance"]).decode()
    assert "not AI-generated" in md
    assert "Model:" not in md


def test_app_renders_export_tab_without_error():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(path, default_timeout=90).run()
    at.selectbox(key="sample_choice").select("analyst").run()
    next(b for b in at.button if b.label == "Analyse candidate").click().run()
    assert not at.exception
    assert at.tabs[-1].label == "Export"