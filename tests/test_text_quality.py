"""Tests for hirelens.ingestion.text_quality (several professions, no IT bias)."""

import pytest

from hirelens.config import InputLimits
from hirelens.enums import DocumentSource, ResumeSection
from hirelens.errors import (
    InsufficientJobDescriptionError,
    InsufficientResumeError,
    UnreadableDocumentError,
)
from hirelens.ingestion.text_quality import (
    UNUSABLE_QUALITY_THRESHOLD,
    assess_resume_structure,
    assess_text_quality,
    classify_heading,
    require_sufficient_jd,
    require_sufficient_resume,
)
from hirelens.schemas import DocumentText

NURSE_RESUME = """Registered Nurse

PROFESSIONAL EXPERIENCE
Staff Nurse, City Hospital, 2018 - 2022
Provided bedside care to 12 patients per shift on a surgical ward. Trained five new
graduate nurses and reduced medication errors by introducing a double-check routine.

EDUCATION
Bachelor of Nursing, 2017

SKILLS
Patient assessment, wound care, medication administration, triage
"""

LONG_BODY = " ".join(["Coordinated daily operations and reported results to management."] * 6)


def doc(text: str, quality: float = 1.0) -> DocumentText:
    return DocumentText(text=text, source_type=DocumentSource.PASTED, quality_score=quality)


# --- assess_text_quality --------------------------------------------------------------


def test_clean_text_scores_high_with_no_warnings():
    report = assess_text_quality(NURSE_RESUME * 2)
    assert report.score >= 0.9
    assert report.warnings == ()


def test_empty_text_scores_zero():
    report = assess_text_quality("")
    assert report.score == 0.0
    assert report.warnings


def test_very_short_text_is_penalised_and_warned():
    report = assess_text_quality("Nurse. Ward care.")
    assert report.score < 0.7
    assert any("little text" in w for w in report.warnings)


def test_garbled_text_is_penalised():
    garbled = (LONG_BODY + " \ufffd\ufffd\ue001\ue002\x07\ufffd") * 1 + "\ufffd" * 60
    report = assess_text_quality(garbled)
    assert report.garbled_ratio > 0.02
    assert report.score < assess_text_quality(LONG_BODY).score
    assert any("corrupted" in w for w in report.warnings)


def test_letter_spaced_text_is_detected():
    spaced = " ".join("S a l e s  M a n a g e r  w i t h  t e n  y e a r s".split(" ") * 4)
    report = assess_text_quality(spaced)
    assert report.single_letter_ratio > 0.25
    assert any("letter-spaced" in w for w in report.warnings)


def test_symbol_heavy_text_is_flagged():
    report = assess_text_quality("#### //// ---- ++++ ==== " * 40 + "ok text here today now")
    assert report.alpha_ratio < 0.5
    assert report.score < 0.8


def test_empty_pdf_pages_lower_the_score_and_warn():
    clean = assess_text_quality(LONG_BODY, page_count=2, empty_pages=0)
    partial = assess_text_quality(LONG_BODY, page_count=2, empty_pages=1)
    assert partial.score < clean.score
    assert any("1 of 2 page(s)" in w for w in partial.warnings)


def test_no_line_breaks_in_long_text_is_flagged():
    report = assess_text_quality("word " * 200)
    assert any("line breaks" in w for w in report.warnings)


def test_non_latin_text_is_not_penalised_but_noted():
    text = ("Опыт работы бухгалтером более десяти лет в крупной компании. " * 8).strip()
    report = assess_text_quality(text)
    assert any("not in Latin script" in w for w in report.warnings)
    assert report.score >= 0.9


def test_score_is_bounded():
    for text in ("", "x", "\ufffd" * 500, LONG_BODY):
        assert 0.0 <= assess_text_quality(text).score <= 1.0


# --- headings and structure -------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "section"),
    [
        ("PROFESSIONAL EXPERIENCE", ResumeSection.EXPERIENCE),
        ("Work Experience", ResumeSection.EXPERIENCE),
        ("Employment History", ResumeSection.EXPERIENCE),
        ("Education & Training", ResumeSection.EDUCATION),
        ("Key Skills:", ResumeSection.SKILLS),
        ("Core Competencies", ResumeSection.SKILLS),
        ("Certifications and Licences", ResumeSection.CERTIFICATIONS),
        ("Awards", ResumeSection.ACHIEVEMENTS),
        ("Professional Summary", ResumeSection.SUMMARY),
        ("Projects", ResumeSection.PROJECTS),
        ("\u2022 Skills", ResumeSection.SKILLS),
    ],
)
def test_headings_recognised(line, section):
    assert classify_heading(line) is section


@pytest.mark.parametrize(
    "line",
    [
        "Experience with budgeting and forecasting for large teams",
        "Experience with SAP.",
        "Project Manager",
        "Managed the education budget for twelve schools.",
        "Staff Nurse, City Hospital",
        "",
    ],
)
def test_sentences_and_titles_are_not_headings(line):
    assert classify_heading(line) is None


def test_structure_finds_core_sections():
    report = assess_resume_structure(NURSE_RESUME)
    assert {ResumeSection.EXPERIENCE, ResumeSection.EDUCATION, ResumeSection.SKILLS} <= set(
        report.found_sections
    )
    assert report.missing_sections == ()
    assert report.has_dated_roles is True
    assert report.warnings == ()


def test_structure_reports_missing_sections():
    text = "Summary\nAn organised administrator with a friendly manner.\n"
    report = assess_resume_structure(text)
    assert ResumeSection.EXPERIENCE in report.missing_sections
    assert any("work-experience" in w for w in report.warnings)
    assert any("education" in w.lower() for w in report.warnings)


def test_dated_roles_count_as_experience_even_without_a_heading():
    text = "Site Engineer, North Build Ltd, 2016 - 2020. Supervised concrete works."
    report = assess_resume_structure(text)
    assert ResumeSection.EXPERIENCE in report.found_sections
    assert report.has_dated_roles is True


def test_present_style_date_ranges_are_detected():
    assert assess_resume_structure("Role 2021 - Present").has_dated_roles is True
    assert assess_resume_structure("Role 2021 to current").has_dated_roles is True
    assert assess_resume_structure("No dates here at all").has_dated_roles is False


# --- sufficiency gates -------------------------------------------------------------------


def test_sufficient_resume_passes():
    require_sufficient_resume(doc(NURSE_RESUME))


def test_short_resume_rejected_with_hint():
    with pytest.raises(InsufficientResumeError) as excinfo:
        require_sufficient_resume(doc("Nurse, 5 years."))
    assert "paste" in excinfo.value.user_message.lower()


def test_unusable_quality_rejected_even_if_long():
    with pytest.raises(UnreadableDocumentError):
        require_sufficient_resume(doc(NURSE_RESUME, quality=UNUSABLE_QUALITY_THRESHOLD - 0.01))


def test_borderline_quality_is_allowed_through_for_human_review():
    require_sufficient_resume(doc(NURSE_RESUME, quality=0.3))


def test_custom_limits_are_respected():
    limits = InputLimits(min_resume_chars=10, min_jd_chars=10)
    require_sufficient_resume(doc("Short but fine."), limits)
    require_sufficient_jd(doc("Short but fine."), limits)


def test_jd_sufficiency():
    require_sufficient_jd(doc("Looking for a clinic coordinator. " * 6))
    with pytest.raises(InsufficientJobDescriptionError):
        require_sufficient_jd(doc("Need a nurse."))
    with pytest.raises(UnreadableDocumentError):
        require_sufficient_jd(doc("Looking for a clinic coordinator. " * 6, quality=0.1))