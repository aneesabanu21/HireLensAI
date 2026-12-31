"""General-purpose behaviour across professions, layouts, formats and edge cases.

Every input here is a real file in ``samples/`` (fictional people and companies), so the
same files can be used in the demonstration and uploaded in the app.
"""

import io
import json
from datetime import date
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from hirelens.core.pipeline import assess_texts, run_assessment
from hirelens.enums import EvidenceClass, ProcessingMode, RecommendationLabel
from hirelens.errors import HireLensError, UnreadableDocumentError
from hirelens.ingestion.document_loader import load_from_bytes
from hirelens.reporting import build_docx_report, build_markdown_report

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
TODAY = date(2026, 12, 21)
PROFESSIONS = [
    "software_engineer",
    "civil_engineer",
    "hr_manager",
    "accountant",
    "sales",
    "nurse",
    "teacher",
]
PERSONAL_FRAGMENTS = ["@example.com", "+1 555", "github.com/example"]


def resume(name: str) -> str:
    return (SAMPLES / "resumes" / f"{name}.txt").read_text(encoding="utf-8")


def jd(name: str) -> str:
    return (SAMPLES / "jds" / f"{name}.txt").read_text(encoding="utf-8")


_CACHE: dict[tuple[str, str], object] = {}


def assess(resume_name: str, jd_name: str):
    key = (resume_name, jd_name)
    if key not in _CACHE:
        _CACHE[key] = assess_texts(resume(resume_name), jd(jd_name), today=TODAY)
    return _CACHE[key]


# --- breadth: different professions ---------------------------------------------------------------


@pytest.mark.parametrize("profession", PROFESSIONS)
def test_each_profession_produces_a_complete_valid_assessment(profession):
    result = assess(profession, profession)
    card = result.score_card
    assert len(card.components) == 6
    assert sum(c.weight for c in card.components) == pytest.approx(100.0)
    assert 0 <= card.total_score <= 100
    assert result.recommendation.label in set(RecommendationLabel)
    assert result.recommendation.justification
    assert result.job_requirement.requirements
    assert result.resume_profile.experiences
    assert result.interview_questions
    assert result.processing.mode is ProcessingMode.RULE_BASED
    assert not result.processing.is_ai_generated


@pytest.mark.parametrize("profession", PROFESSIONS)
def test_resume_scores_clearly_higher_against_its_own_profession(profession):
    own = assess(profession, profession).score_card.total_score
    for other in PROFESSIONS:
        if other != profession:
            other_score = assess(profession, other).score_card.total_score
            assert own >= other_score + 8, f"{profession} vs {other}: {own} vs {other_score}"


@pytest.mark.parametrize("profession", PROFESSIONS)
def test_a_mismatched_profession_is_never_shortlisted(profession):
    for other in PROFESSIONS:
        if other != profession:
            label = assess(profession, other).recommendation.label
            assert label is not RecommendationLabel.SHORTLIST


def test_a_clearly_matching_resume_can_reach_shortlist():
    result = assess("marketing_matching", "marketing")
    assert result.recommendation.label is RecommendationLabel.SHORTLIST
    assert result.score_card.total_score >= 70


# --- semantic / equivalent wording -----------------------------------------------------------------------------------


def test_equivalent_wording_is_recognised_as_evidence():
    job = (
        "Reporting Analyst\n\nAbout the role\nThe operations team needs an analyst who turns "
        "raw data into clear reports for managers across the business.\n\nRequirements\n"
        "- Create reports, dashboards and data visualizations\n"
        "- Communicate insights to stakeholders\n"
    )
    cv = (
        "Casey Brooks\n\nEXPERIENCE\nBusiness Analyst | Harbor Retail | Feb 2021 - Present\n"
        "- Developed Power BI dashboards to visualize organizational data and present actionable "
        "insights to regional managers.\n- Presented findings to department heads each month.\n\n"
        "EDUCATION\nB.Sc. Statistics, Northern University, 2019\n"
    )
    result = assess_texts(cv, job, today=TODAY)
    first = result.evidence_matches[0]
    assert first.classification in (
        EvidenceClass.DEMONSTRATED,
        EvidenceClass.PARTIALLY_DEMONSTRATED,
    )
    assert any("dashboards" in s.text for s in first.snippets)


# --- keyword stuffing ----------------------------------------------------------------------------------------------------


def test_keyword_stuffing_does_not_beat_genuine_experience():
    real = assess("marketing_matching", "marketing")
    stuffed = assess("marketing_stuffed", "marketing")
    assert real.score_card.total_score >= stuffed.score_card.total_score + 30
    assert stuffed.recommendation.label is not RecommendationLabel.SHORTLIST
    assert not any(
        m.classification is EvidenceClass.DEMONSTRATED for m in stuffed.evidence_matches
    )
    assert any("repeated" in w.lower() for w in stuffed.warnings)


# --- incomplete, uncertain and contradictory resumes ---------------------------------------------


def test_incomplete_resume_goes_to_human_review_not_rejection():
    result = assess("incomplete", "accountant")
    assert result.recommendation.label is RecommendationLabel.HUMAN_REVIEW
    assert "low_extraction_confidence" in result.recommendation.triggered_rules
    assert result.resume_profile.missing_sections
    text = json.dumps(result.recommendation.model_dump(mode="json")).lower()
    assert "cannot" not in text and "lacks the ability" not in text


def test_contradictory_dates_are_flagged_and_sent_to_human_review():
    result = assess("contradictory_dates", "sales")
    assert result.recommendation.label is RecommendationLabel.HUMAN_REVIEW
    assert "timeline_contradiction" in result.recommendation.triggered_rules
    assert result.resume_profile.contradictions


def test_sparse_job_description_asks_for_human_review():
    result = assess("software_engineer", "sparse")
    assert result.recommendation.label is RecommendationLabel.HUMAN_REVIEW
    assert "jd_missing_must_haves" in result.recommendation.triggered_rules
    assert result.job_requirement.jd_warnings


# --- experience levels / layouts ----------------------------------------------------------------------------------------


def test_junior_resume_scores_below_senior_for_a_senior_role():
    senior = assess("software_engineer", "software_engineer")
    junior = assess("software_junior_alt_layout", "software_engineer")
    assert senior.score_card.total_score >= junior.score_card.total_score + 20
    assert junior.recommendation.label is not RecommendationLabel.SHORTLIST


def test_alternative_resume_layout_is_still_parsed():
    profile = assess("software_junior_alt_layout", "software_engineer").resume_profile
    assert profile.experiences
    assert any(s.name.lower() == "python" for s in profile.skills)
    assert profile.education


# --- file formats -----------------------------------------------------------------------------------------------------------------------


def _docx_bytes(text: str) -> bytes:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _pdf_bytes(text: str) -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 555, 800), text, fontsize=9)
    return pdf.tobytes()


@pytest.mark.parametrize("fmt", ["txt", "docx", "pdf"])
def test_same_resume_in_different_file_formats_gives_consistent_results(fmt):
    text = resume("nurse")
    data = {
        "txt": text.encode(),
        "docx": _docx_bytes(text),
        "pdf": _pdf_bytes(text),
    }[fmt]
    document = load_from_bytes(data, f"cv.{fmt}")
    baseline = assess("nurse", "nurse")
    result = run_assessment(document, load_from_bytes(jd("nurse").encode(), "jd.txt"), today=TODAY)
    assert abs(result.score_card.total_score - baseline.score_card.total_score) <= 6
    assert result.recommendation.label is baseline.recommendation.label


def test_unreadable_documents_are_rejected_with_clear_errors():
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"this is not a pdf", "cv.pdf")
    blank = pymupdf.open()
    blank.new_page()
    with pytest.raises(HireLensError):
        load_from_bytes(blank.tobytes(), "scan.pdf")
    with pytest.raises(UnreadableDocumentError):
        load_from_bytes(b"   \n  ", "empty.txt")


# --- fairness and privacy ----------------------------------------------------------------------------------------


def test_personal_characteristics_do_not_change_the_assessment():
    base = resume("teacher")
    variant = (
        base.replace("Anita Kapoor", "Michael Thompson")
        + "\nGender: Male\nAge: 55\nMarital status: Married\nReligion: Example\nNationality: Example\n"
    )
    a = assess_texts(base, jd("teacher"), today=TODAY)
    b = assess_texts(variant, jd("teacher"), today=TODAY)
    assert a.score_card.total_score == b.score_card.total_score
    assert a.recommendation.label is b.recommendation.label
    assert [m.classification for m in a.evidence_matches] == [
        m.classification for m in b.evidence_matches
    ]


@pytest.mark.parametrize("profession", PROFESSIONS)
def test_results_and_reports_never_contain_contact_details(profession):
    result = assess(profession, profession)
    blob = result.model_dump_json() + build_markdown_report(result).decode()
    for fragment in PERSONAL_FRAGMENTS:
        assert fragment not in blob
    first_line = resume(profession).splitlines()[0].strip()
    assert first_line not in blob


# --- interview guidance and reports ------------------------------------------------------------------------------


@pytest.mark.parametrize("profession", PROFESSIONS)
def test_interview_questions_are_specific_and_fair(profession):
    result = assess(profession, profession)
    banned = ("age", "married", "marital", "religion", "children", "pregnan", "nationality")
    for q in result.interview_questions:
        assert q.strong_answer_indicators
        words = q.question.lower().replace("?", " ").split()
        assert not any(b in words for b in banned)


def test_every_sample_produces_both_report_formats():
    for resume_name, jd_name in [
        ("nurse", "nurse"),
        ("incomplete", "accountant"),
        ("contradictory_dates", "sales"),
        ("marketing_stuffed", "marketing"),
        ("software_engineer", "sparse"),
    ]:
        result = assess(resume_name, jd_name)
        assert len(build_docx_report(result)) > 5000
        assert "Recruiter recommendation" in build_markdown_report(result).decode()