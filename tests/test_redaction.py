"""Tests for hirelens.privacy.redaction, including fairness invariance."""

import pytest

from hirelens.enums import DocumentSource
from hirelens.privacy.redaction import (
    REDACTION_TOKEN_PATTERN,
    RedactionCategory,
    redact_document,
    redact_text,
)
from hirelens.schemas import DocumentText


def resume(name="Priya Sharma", gender="Female", dob="12 May 1990", extra_header="") -> str:
    return f"""{name}
{name.split()[0].lower()}.contact@example.com | +91 98765 43210
Gender: {gender} | Date of Birth: {dob} | Location: Pune
{extra_header}
PROFESSIONAL EXPERIENCE
Ward Nurse, City Hospital, 2018 - 2022
Provided bedside care for 12 patients per shift and trained five new nurses.
{name} received the ward excellence award in 2021.

EDUCATION
Bachelor of Nursing, 2017
"""


# --- Fairness invariance ------------------------------------------------------------


def test_redacted_text_is_identical_when_only_name_gender_and_dob_change():
    a = redact_text(resume("Priya Sharma", "Female", "12 May 1990"))
    b = redact_text(resume("Rahul Verma", "Male", "3 January 1978"))
    assert a.text == b.text
    assert a.categories == b.categories


def test_redaction_markers_can_be_stripped_by_later_stages():
    result = redact_text(resume())
    assert REDACTION_TOKEN_PATTERN.search(result.text)
    assert not REDACTION_TOKEN_PATTERN.sub("", result.text).count("[REDACTED")


def test_protected_values_do_not_survive_anywhere():
    result = redact_text(resume("Priya Sharma", "Female", "12 May 1990"))
    for leaked in ("Priya", "Sharma", "priya.contact", "98765", "12 May 1990", "Female"):
        assert leaked not in result.text


def test_result_never_stores_removed_values():
    result = redact_text(resume())
    blob = repr(result) + str(result.counts) + str(result.categories)
    assert "Priya" not in blob and "Sharma" not in blob and "98765" not in blob


# --- Labelled fields ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "category"),
    [
        ("Gender: Male", RedactionCategory.GENDER),
        ("Sex - Female", RedactionCategory.GENDER),
        ("Date of Birth: 01/02/1985", RedactionCategory.AGE_OR_BIRTH),
        ("D.O.B.: 1985-02-01", RedactionCategory.AGE_OR_BIRTH),
        ("Age: 41", RedactionCategory.AGE_OR_BIRTH),
        ("Marital Status: Single", RedactionCategory.FAMILY_DETAILS),
        ("Father's Name: Someone Else", RedactionCategory.FAMILY_DETAILS),
        ("Religion: Buddhist", RedactionCategory.RELIGION),
        ("Caste: General", RedactionCategory.CASTE),
        ("Nationality: Canadian", RedactionCategory.NATIONALITY),
        ("Ethnicity: Mixed", RedactionCategory.ETHNICITY),
        ("Passport No: X1234567", RedactionCategory.IDENTITY_NUMBER),
        ("Photo: attached", RedactionCategory.PHOTO),
    ],
)
def test_labelled_fields_are_removed(line, category):
    result = redact_text(f"Skills\nCareful work.\n{line}\nMore content follows here.")
    assert result.counts.get(category, 0) == 1
    assert line.split(":")[-1].strip() not in result.text or category is RedactionCategory.PHOTO
    assert "Careful work." in result.text and "More content follows here." in result.text


def test_pipe_separated_fields_keep_unrelated_fields():
    result = redact_text("Gender: Female | Location: Leeds | Nationality: British | Notice period: 1 month")
    assert "Location: Leeds" in result.text
    assert "Notice period: 1 month" in result.text
    assert "Female" not in result.text and "British" not in result.text


def test_comma_separated_labels_are_split_correctly():
    result = redact_text("Marital Status: Single, Location: Pune")
    assert "Location: Pune" in result.text
    assert "Single" not in result.text


def test_standalone_photo_lines_removed():
    for line in ("Photograph", "[Photo]", "(Passport size photo)", "Photo attached"):
        assert redact_text(f"Skills\n{line}\nSomething").counts.get(RedactionCategory.PHOTO) == 1


# --- Things that must NOT be redacted -------------------------------------------------------


def test_ordinary_content_words_are_kept():
    text = (
        "Cared for female patients and male patients on the ward.\n"
        "Studied at Christian Medical College.\n"
        "Photography club member; Image: editing skills.\n"
        "Average race times improved; faith-based charity volunteer.\n"
    )
    assert redact_text(text).text == text


def test_dates_locations_and_numbers_are_kept():
    text = (
        "Ward Nurse, 2018 - 2022\nMeasured outcomes across 2019 2020 2021.\n"
        "Budget of 1200000-1500000 managed.\nLocation: Pune\nSupervised 120 staff.\n"
        "Earned 85,000.50 per quarter in 2021.\n"
    )
    result = redact_text(text)
    assert result.text == text
    assert not result.redaction_applied


def test_work_authorisation_and_notice_period_are_not_removed():
    text = "Notice period: 30 days\nWork authorisation: valid until 2028\n"
    assert redact_text(text).text == text


def test_company_and_project_names_are_not_treated_as_name_fields():
    text = "Company name: Northwind Traders\nProject name: Ward Rota Redesign\n"
    assert redact_text(text).text == text


# --- Contact details ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phone",
    ["+1 (555) 123-4567", "+44 20 7946 0958", "98765 43210", "555-123-4567", "+919876543210"],
)
def test_phone_formats_are_redacted(phone):
    result = redact_text(f"Call {phone} any time.")
    assert result.counts.get(RedactionCategory.PHONE) == 1
    assert "Call [REDACTED-PHONE] any time." == result.text


def test_email_and_urls_are_redacted():
    text = "Mail a.b-c@mail.example.org; see https://example.com/me, www.example.org/p. linkedin.com/in/someone"
    result = redact_text(text)
    assert result.counts[RedactionCategory.EMAIL] == 1
    assert result.counts[RedactionCategory.URL] == 3
    assert "@" not in result.text and "example" not in result.text
    assert "[REDACTED-URL]," in result.text  # trailing punctuation preserved


# --- Name detection --------------------------------------------------------------------------------


def test_name_in_name_field_is_removed_everywhere():
    text = "Name: Maria Lopez\nSummary\nMaria Lopez managed a pharmacy team.\nReferee: maria lopez (self)\n"
    result = redact_text(text)
    assert "Maria" not in result.text and "Lopez" not in result.text
    assert result.name_detected is True


def test_header_name_with_contact_details_is_removed_everywhere():
    text = "JOHN A. SMITH\njohn@example.com\nExperience\nJohn A. Smith led the team.\n"
    result = redact_text(text)
    assert "SMITH" not in result.text.upper() and "JOHN" not in result.text.upper()


def test_resume_of_pattern():
    text = "Resume of Anita Desai\nanita@example.com\nSkills\nTeaching\n"
    result = redact_text(text)
    assert "Anita" not in result.text and "Desai" not in result.text
    assert result.text.splitlines()[0] == "Resume of [REDACTED-NAME]"


def test_job_title_on_first_line_is_not_removed_from_the_body():
    # No contact details nearby, so only that header line is replaced, never the body.
    text = "Operations Manager\nSummary\nWorked as Operations Manager at Acme for six years.\n"
    result = redact_text(text)
    assert "Worked as Operations Manager at Acme" in result.text


def test_known_names_are_removed_everywhere_case_insensitively():
    text = "Summary\nThe candidate, chen wei, built a tutoring programme. CHEN WEI taught maths.\n"
    result = redact_text(text, known_names=["Chen Wei"])
    assert "chen wei" not in result.text.lower()
    assert result.counts[RedactionCategory.NAME] == 2


def test_short_known_names_are_ignored():
    assert redact_text("Al went home. Al ate.", known_names=["Al"]).text == "Al went home. Al ate."


def test_honorific_names_are_removed():
    result = redact_text("Referee: Mrs. Kavita Rao, Head Teacher\n")
    assert "Kavita" not in result.text and "Rao" not in result.text


def test_missing_name_produces_a_warning():
    result = redact_text("summary\nlooked after the ward and trained staff.\n")
    assert result.name_detected is False
    assert any("No candidate name" in w for w in result.warnings)


def test_headings_are_never_mistaken_for_names():
    text = "Professional Summary\nContact Details\nPersonal Information\n"
    result = redact_text(text)
    assert result.counts.get(RedactionCategory.NAME, 0) == 0


# --- Age statements ------------------------------------------------------------------------------------


def test_age_statements_in_header_are_removed():
    for line in ("Aged 34, hardworking nurse.", "A 34 year old nurse.", "34-year-old nurse seeking work."):
        result = redact_text(f"{line}\nSkills\nWard care.\n")
        assert "34" not in result.text, line
        assert result.counts[RedactionCategory.AGE_OR_BIRTH] == 1


def test_equipment_age_outside_header_is_kept():
    body = "Skills\n" + "\n".join(f"Task line {i}." for i in range(20))
    text = body + "\nMaintained boilers that were 25 years old.\n"
    assert "25 years old" in redact_text(text).text


def test_implausible_ages_are_not_redacted():
    assert "5 years old" in redact_text("Taught 5 years old children.\nSkills\nTeaching.").text


# --- Behaviour guarantees ----------------------------------------------------------------------------------


def test_redaction_is_idempotent_and_deterministic():
    once = redact_text(resume())
    twice = redact_text(once.text)
    assert twice.text == once.text
    assert redact_text(resume()).text == once.text


def test_categories_are_reported_in_stable_order():
    result = redact_text(resume())
    assert result.categories == ["name", "email", "phone", "gender", "age_or_birth"]


def test_empty_text_is_handled():
    result = redact_text("")
    assert result.text == "" and not result.redaction_applied


def test_redact_document_returns_copy_and_merges_warnings():
    original = DocumentText(
        text="summary\nlooked after the ward and trained staff.\n",
        source_type=DocumentSource.PASTED,
        warnings=["existing"],
    )
    redacted, result = redact_document(original)
    assert original.text.startswith("summary")  # original untouched
    assert redacted.warnings[0] == "existing"
    assert any("No candidate name" in w for w in redacted.warnings)
    assert result.redaction_applied is False


def test_redact_document_applies_redaction():
    original = DocumentText(text=resume(), source_type=DocumentSource.PASTED)
    redacted, result = redact_document(original)
    assert "Priya" not in redacted.text
    assert result.redaction_applied is True