from datetime import date

import pytest

from hirelens.core.resume_extractor import (
    extract_resume_profile,
    parse_certifications,
    parse_education,
    parse_experience,
    parse_projects,
)
from hirelens.enums import DocumentSource, ResumeSection
from hirelens.privacy.redaction import redact_text
from hirelens.schemas import DocumentText, ResumeProfile

TODAY = date(2026, 12, 19)


def doc(text: str, **kw) -> DocumentText:
    return DocumentText(text=text, source_type=DocumentSource.PASTED, **kw)


def extract(text: str, **kw) -> ResumeProfile:
    return extract_resume_profile(doc(text, **kw), today=TODAY)


NURSE = """[REDACTED-NAME]
[REDACTED-EMAIL] | [REDACTED-PHONE]

PROFESSIONAL SUMMARY
Registered nurse with eight years of experience in acute care and patient education.

SKILLS
Clinical: Wound care, Triage, IV therapy, Patient education
Electronic health records, Team leadership

EXPERIENCE
Senior Staff Nurse | City General Hospital | Jan 2019 - Present
- Supervised a team of 12 nurses across two wards.
- Reduced medication errors by 25% through a double-check protocol.
- Triaged up to 60 patients per shift in the emergency department.

Staff Nurse, Riverside Clinic, Mar 2015 - Dec 2018
- Provided wound care and patient education for post-surgical patients.

EDUCATION
Bachelor of Science in Nursing, State University, 2014

CERTIFICATIONS
Basic Life Support (BLS) - American Heart Association, 2022; Advanced Cardiac Life Support
"""

ACCOUNTANT = """WORK HISTORY
Acme Textiles Pvt. Ltd.
Accounts Payable Lead
March 2018 to August 2022
Managed vendor payments of about $2M annually and reconciled ledgers monthly.
Introduced a three-way matching process that cut invoice disputes by 30%.

Bright Future School
Mathematics Teacher
Aug 2012 - Jun 2017
Taught algebra and geometry to classes of 30 students.

EDUCATION
MBA, Finance - Northern Business School (2011)
B.Com, Delhi University, 2009

Skills: budgeting, forecasting, SAP
"""


# --- A complete, well-formed resume ---------------------------------------------------------


def test_complete_resume_is_extracted_into_all_sections():
    profile = extract(NURSE)
    assert profile.summary.startswith("Registered nurse")
    assert [e.title for e in profile.experiences] == ["Senior Staff Nurse", "Staff Nurse"]
    assert [e.organization for e in profile.experiences] == ["City General Hospital", "Riverside Clinic"]
    assert profile.experiences[0].is_current is True
    assert profile.experiences[0].end_date is None
    assert profile.experiences[0].start_date == date(2019, 1, 1)
    assert profile.education[0].degree == "Bachelor of Science"
    assert profile.education[0].field_of_study == "Nursing"
    assert profile.education[0].institution == "State University"
    assert profile.education[0].year_completed == 2014
    assert [c.name for c in profile.certifications] == [
        "Basic Life Support (BLS)",
        "Advanced Cardiac Life Support",
    ]
    assert profile.certifications[0].issuer == "American Heart Association"
    assert profile.certifications[0].year == 2022
    assert profile.missing_sections == []
    assert profile.extraction_confidence >= 0.8


def test_quantified_lines_become_achievements_and_others_responsibilities():
    profile = extract(NURSE)
    first, second = profile.experiences
    assert any("25%" in a for a in first.achievements)
    assert second.responsibilities == ["Provided wound care and patient education for post-surgical patients."]
    assert all(a.has_quantification for a in profile.achievements)
    assert {a.source_section for a in profile.achievements} == {ResumeSection.EXPERIENCE}


def test_skills_record_how_they_are_evidenced():
    profile = extract(NURSE)
    by_name = {s.name: s for s in profile.skills}
    assert by_name["Wound care"].contextual_mentions >= 1
    assert by_name["Wound care"].is_listed_only is False
    assert by_name["IV therapy"].is_listed_only is True
    assert "Clinical" not in by_name  # a category label is not a skill


def test_timeline_facts_are_derived_from_dates():
    profile = extract(NURSE)
    assert profile.timeline.currently_employed is True
    assert 130 < profile.timeline.total_experience_months < 160
    assert profile.timeline.gaps == []


def test_redaction_markers_never_appear_in_extracted_values():
    profile = extract(NURSE)
    assert "REDACTED" not in profile.model_dump_json()


def test_profile_candidate_label_is_neutral():
    assert extract(NURSE).candidate_label == "Candidate"


# --- Different layouts and professions --------------------------------------------------------------


def test_non_standard_heading_and_stacked_role_layout():
    profile = extract(ACCOUNTANT)
    titles = {e.title: e.organization for e in profile.experiences}
    assert titles == {
        "Accounts Payable Lead": "Acme Textiles Pvt. Ltd.",
        "Mathematics Teacher": "Bright Future School",
    }
    assert profile.experiences[0].start_date == date(2018, 3, 1)
    assert profile.experiences[0].end_date == date(2022, 8, 31)


def test_education_variants():
    profile = extract(ACCOUNTANT)
    degrees = {e.degree: e for e in profile.education}
    assert degrees["MBA"].field_of_study == "Finance"
    assert degrees["MBA"].institution == "Northern Business School"
    assert degrees["MBA"].year_completed == 2011
    assert degrees["B.Com"].institution == "Delhi University"


def test_skills_label_line_outside_a_skills_section_is_read():
    profile = extract(ACCOUNTANT)
    assert {"budgeting", "forecasting", "SAP"} <= {s.name for s in profile.skills}


def test_resume_without_headings_still_finds_dated_roles():
    text = (
        "Site Supervisor, Northgate Builders, 2019 - 2023\n"
        "Supervised crews of up to 20 workers on residential projects.\n"
        "Foreman, Eastside Construction, 2014 - 2019\n"
        "Coordinated deliveries and inspected completed work.\n"
    )
    profile = extract(text)
    assert [e.title for e in profile.experiences] == ["Site Supervisor", "Foreman"]
    assert ResumeSection.EXPERIENCE not in profile.missing_sections


def test_reversed_organisation_then_title_order_is_corrected():
    entries = parse_experience(["Northgate Builders Ltd | Site Supervisor | 2019 - 2023"], TODAY)
    assert entries[0].title == "Site Supervisor"
    assert entries[0].organization == "Northgate Builders Ltd"


def test_date_only_line_uses_preceding_lines_as_header():
    entries = parse_experience(
        ["Lecturer", "State College", "2016 - 2020", "Taught undergraduate courses in economics."], TODAY
    )
    assert entries[0].title == "Lecturer"
    assert entries[0].organization == "State College"
    assert entries[0].responsibilities


def test_wrapped_bullet_lines_are_merged():
    entries = parse_experience(
        [
            "Analyst | Acme | 2020 - 2022",
            "- Prepared monthly reports for the finance team and presented the",
            "results to senior management every quarter.",
        ],
        TODAY,
    )
    detail = entries[0].responsibilities + entries[0].achievements
    assert len(detail) == 1 and "senior management" in detail[0]


# --- Incomplete, vague and contradictory resumes ------------------------------------------------------


def test_resume_without_dates_or_sections_is_reported_honestly():
    profile = extract(
        "Experienced warehouse supervisor. I ran a team of 15 and improved picking accuracy to 99%. "
        "Previously worked at several logistics firms across the region."
    )
    assert profile.experiences == []
    assert ResumeSection.EXPERIENCE in profile.missing_sections
    assert profile.extraction_confidence < 0.5
    assert any("No work experience" in w for w in profile.extraction_warnings)


def test_experience_section_without_dates_is_kept_as_unstructured_entry():
    profile = extract(
        "EXPERIENCE\nManaged a small pharmacy and trained two new assistants during busy periods.\n"
        "Handled stock ordering and customer queries every day.\n"
    )
    assert len(profile.experiences) == 1
    entry = profile.experiences[0]
    assert entry.title is None and entry.start_date is None
    assert entry.confidence <= 0.3
    assert any("could not be separated" in w for w in profile.extraction_warnings)


def test_contradictory_dates_are_reported_not_hidden():
    profile = extract("EXPERIENCE\nSenior Analyst - Contoso (2020-2019)\nBuilt dashboards for the finance team.\n")
    assert any("end date is before the start date" in c for c in profile.contradictions)
    assert profile.timeline.total_experience_months == 0


def test_future_start_date_is_a_contradiction():
    profile = extract("EXPERIENCE\nIntern, Fabrikam, Jun 2027 - present\nSorted incoming documents.\n")
    assert any("in the future" in c for c in profile.contradictions)


def test_year_only_dates_do_not_create_short_false_gaps():
    profile = extract(
        "EXPERIENCE\nNurse, Clinic A, 2015 - 2018\n- Provided patient care.\n"
        "Nurse, Clinic B, Jan 2019 - 2022\n- Provided patient care.\n"
    )
    assert profile.timeline.gaps == []
    assert any("years only" in w for w in profile.extraction_warnings)


def test_real_gap_is_reported_as_a_neutral_fact():
    profile = extract(
        "EXPERIENCE\nNurse, Clinic A, Jan 2015 - Dec 2016\n- Provided patient care.\n"
        "Nurse, Clinic B, Jan 2019 - Dec 2021\n- Provided patient care.\n"
    )
    assert len(profile.timeline.gaps) == 1
    assert profile.timeline.gaps[0].months >= 24


def test_missing_education_and_skills_sections_are_listed():
    profile = extract("EXPERIENCE\nClerk, Town Office, 2018 - 2020\n- Filed records and answered public queries.\n")
    assert set(profile.missing_sections) == {ResumeSection.EDUCATION, ResumeSection.SKILLS}


def test_document_quality_warnings_are_carried_over_and_lower_confidence():
    good = extract(NURSE)
    poor = extract(NURSE, quality_score=0.4, warnings=["Text quality is low."])
    assert "Text quality is low." in poor.extraction_warnings
    assert poor.extraction_confidence < good.extraction_confidence


# --- Keyword stuffing ------------------------------------------------------------------------------------


def test_stuffed_skills_list_is_flagged_without_accusation():
    skills = ", ".join(f"Skill{chr(97 + i % 26)}{i}" for i in range(60))
    profile = extract(
        f"SKILLS\nExcel, Excel, Excel, Excel, SQL, SQL, SQL\n{skills}\n\nEXPERIENCE\nAnalyst, Acme, 2020 - 2022\nWorked on things.\n"
    )
    assert any("repeated" in w.lower() or "skills" in w.lower() for w in profile.extraction_warnings)
    assert all("fraud" not in w.lower() and "cheat" not in w.lower() for w in profile.extraction_warnings)
    assert len(profile.skills) <= 80


def test_skill_cap_is_reported():
    skills = "\n".join(f"Alpha{i} Beta{i}" for i in range(120))
    profile = extract(f"SKILLS\n{skills}\n")
    assert len(profile.skills) == 80
    assert any("only the first 80" in w for w in profile.extraction_warnings)


# --- Fairness --------------------------------------------------------------------------------------------------


def test_profile_has_no_protected_attribute_fields():
    forbidden = {"name", "age", "gender", "photo", "religion", "caste", "marital_status", "nationality"}
    assert forbidden.isdisjoint(ResumeProfile.model_fields)


def test_profiles_are_identical_when_only_personal_details_differ():
    template = (
        "{header}\n\nEXPERIENCE\nNurse, Clinic A, Jan 2018 - Dec 2021\n"
        "- Cared for 30 patients per shift.\n\nEDUCATION\nBSc Nursing, State University, 2017\n"
    )
    headers = [
        "Priya Sharma\nFemale, 29 years old\npriya@example.com\n+91 98765 43210",
        "John Smith\nMale, 45 years old\njohn.smith@example.org\n+1 555 010 9999",
    ]
    profiles = []
    for header in headers:
        redacted = redact_text(template.format(header=header)).text
        profiles.append(extract(redacted).model_dump())
    assert profiles[0] == profiles[1]


# --- Helpers -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line,degree,field",
    [
        ("Bachelor of Science in Nursing, State University", "Bachelor of Science", "Nursing"),
        ("Master of Business Administration, City University", "Master of Business Administration", None),
        ("BSc Nursing, State University", "BSc", "Nursing"),
        ("Ph.D. in Education, Metro University, 2019", "Ph.D.", "Education"),
    ],
)
def test_parse_education_degree_and_field(line, degree, field):
    entry = parse_education([line], TODAY)[0]
    assert entry.degree == degree
    assert entry.field_of_study == field
    assert entry.institution and "University" in entry.institution


def test_education_degree_and_institution_on_separate_lines_form_one_entry():
    entries = parse_education(["Diploma in Hospitality Management", "Harbour Institute of Hospitality", "2013"], TODAY)
    assert len(entries) == 1
    assert entries[0].institution == "Harbour Institute of Hospitality"


def test_education_without_degree_or_institution_is_ignored():
    assert parse_education(["GPA 3.8", "Dean's list"], TODAY) == []


def test_certifications_split_on_semicolons_and_short_comma_lists():
    certs = parse_certifications(["CPR, First Aid, Food Safety", "Forklift Licence - Safety Council (2021)"], TODAY)
    assert [c.name for c in certs] == ["CPR", "First Aid", "Food Safety", "Forklift Licence"]
    assert certs[-1].issuer == "Safety Council" and certs[-1].year == 2021


def test_projects_have_names_descriptions_outcomes_and_tools():
    projects = parse_projects(
        [
            "Community Food Drive",
            "- Organised weekly collections across five neighbourhoods.",
            "- Collected 2,400 meals in three months.",
            "Tools: spreadsheets, volunteer scheduling app",
        ]
    )
    assert projects[0].name == "Community Food Drive"
    assert "Organised weekly collections" in projects[0].description
    assert any("2,400" in o for o in projects[0].outcomes)
    assert projects[0].skills_used == ["spreadsheets", "volunteer scheduling app"]


def test_output_always_validates_as_resume_profile():
    for text in (NURSE, ACCOUNTANT, "x " * 100, "SKILLS\n\nEXPERIENCE\n\nEDUCATION\n"):
        assert isinstance(extract(text), ResumeProfile)