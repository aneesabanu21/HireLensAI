import pytest

from hirelens.core.jd_analyzer import analyze_job_description
from hirelens.enums import DocumentSource, RequirementCategory, SeniorityLevel
from hirelens.schemas import DocumentText, JobRequirement


def analyze(text: str, **kw) -> JobRequirement:
    return analyze_job_description(DocumentText(text=text, source_type=DocumentSource.PASTED, **kw))


def texts(job: JobRequirement, category: RequirementCategory) -> list[str]:
    return [r.text for r in job.requirements if r.category is category]


NURSE_JD = """Senior Staff Nurse - Emergency Department
City General Hospital

About the role
We are a busy 400-bed hospital seeking an experienced nurse to join our emergency team. You will care for acutely ill patients.

Responsibilities
- Triage and assess patients arriving at the emergency department
- Administer medication and monitor patient response
- Mentor junior nurses and students

Requirements
- Valid registered nurse licence is required
- At least 5 years of nursing experience in acute care
- Proven ability to work under pressure
- Familiarity with electronic health records
- Willingness to work rotating night shifts
- Preferred: BLS and ACLS certification

Nice to have
- Experience with trauma teams
- Fluent in a second language

Benefits
- Health insurance and paid leave
"""

FINANCE_JD = """Job Title: Financial Controller
Location: Remote

Who you are
You are an experienced finance professional.

What you'll do
* Prepare monthly management accounts and board reports
* Lead the annual budgeting process
* Oversee a team of three accountants

What you'll need
1. 8+ years of accounting experience, including 2 years in a managerial role
2. Chartered accountant qualification is mandatory
3. Advanced Excel and ERP experience
4. Knowledge of IFRS reporting, ideally in a multi-entity setting
"""


# --- Structure --------------------------------------------------------------------------------------------


def test_sectioned_posting_is_classified_by_heading():
    job = analyze(NURSE_JD)
    assert job.title == "Senior Staff Nurse"
    assert texts(job, RequirementCategory.MUST_HAVE) == [
        "Valid registered nurse licence is required",
        "At least 5 years of nursing experience in acute care",
        "Proven ability to work under pressure",
        "Familiarity with electronic health records",
    ]
    assert "BLS and ACLS certification" in texts(job, RequirementCategory.NICE_TO_HAVE)
    assert "Experience with trauma teams" in texts(job, RequirementCategory.NICE_TO_HAVE)
    assert texts(job, RequirementCategory.CONSTRAINT) == ["Willingness to work rotating night shifts"]
    assert len(job.responsibilities) == 3
    assert not any("insurance" in r.text.lower() for r in job.requirements)  # benefits ignored


def test_domain_description_comes_from_about_section():
    assert "400-bed hospital" in analyze(NURSE_JD).domain_description


def test_different_profession_and_numbered_bullets():
    job = analyze(FINANCE_JD)
    assert job.title == "Financial Controller"
    assert len(texts(job, RequirementCategory.MUST_HAVE)) == 3  # the 'You are ...' descriptor is skipped
    assert job.experience_expectation.min_years == 8
    assert "Lead the annual budgeting process" in job.responsibilities


def test_inline_requirement_labels_and_semicolons():
    job = analyze(
        "Marketing Coordinator\nRequirements: 2 years of marketing experience; strong written communication; "
        "familiarity with social media scheduling.\nNice to have: video editing."
    )
    assert len(texts(job, RequirementCategory.MUST_HAVE)) == 3
    assert texts(job, RequirementCategory.NICE_TO_HAVE) == ["video editing"]


def test_posting_without_headings_is_classified_by_wording_and_flagged():
    job = analyze(
        "Warehouse operative needed. Must have forklift licence. Experience in picking and packing "
        "is required. Lifting up to 25kg. Night shifts. Experience with inventory systems is a plus."
    )
    assert "Must have forklift licence" in texts(job, RequirementCategory.MUST_HAVE)
    assert texts(job, RequirementCategory.NICE_TO_HAVE) == ["Experience with inventory systems is a plus"]
    assert {"Lifting up to 25kg", "Night shifts"} <= set(texts(job, RequirementCategory.CONSTRAINT))
    assert any("no recognisable requirement" in w for w in job.jd_warnings)
    assert job.title == "Untitled role"
    assert any("No job title" in w for w in job.jd_warnings)


def test_ids_are_unique_and_prefixed_by_category():
    job = analyze(NURSE_JD)
    ids = [r.id for r in job.requirements]
    assert len(ids) == len(set(ids))
    assert {r.id[0] for r in job.requirements if r.category is RequirementCategory.MUST_HAVE} == {"M"}
    assert any(r.id.startswith("RS") for r in job.requirements)


def test_duplicate_statements_are_collapsed():
    job = analyze("Analyst\nRequirements\n- Strong analytical skills\n- Strong analytical skills\n- Attention to detail")
    assert len(job.must_haves) == 2


# --- Must-have versus nice-to-have ----------------------------------------------------------------------------


def test_hedged_item_in_requirements_section_is_nice_to_have():
    job = analyze("Teacher\nRequirements\n- Teaching qualification\n- Experience with tablets in class is a plus")
    assert texts(job, RequirementCategory.NICE_TO_HAVE) == ["Experience with tablets in class is a plus"]


def test_preferred_label_inside_requirements_is_nice_to_have():
    job = analyze(NURSE_JD)
    nice = {r.text: r for r in job.requirements if r.category is RequirementCategory.NICE_TO_HAVE}
    assert nice["BLS and ACLS certification"].is_hard_constraint is False


def test_familiarity_lowers_importance_but_stays_must_have():
    job = analyze(NURSE_JD)
    ehr = next(r for r in job.requirements if "electronic health" in r.text)
    assert ehr.category is RequirementCategory.MUST_HAVE
    assert ehr.importance == 0.7


def test_nice_to_have_importance_is_lower_than_must_have():
    job = analyze(NURSE_JD)
    assert max(r.importance for r in job.nice_to_haves) < min(
        r.importance for r in job.must_haves if not r.text.startswith("Familiarity")
    )


# --- Hard constraints, ambiguity and evidence expectations ----------------------------------------------------------


def test_required_licence_is_a_hard_must_have():
    job = analyze(NURSE_JD)
    licence = next(r for r in job.requirements if "licence" in r.text)
    assert licence.is_hard_constraint is True
    assert licence.category is RequirementCategory.MUST_HAVE
    assert "licence" in licence.evidence_expected.lower() or "certification" in licence.evidence_expected.lower()


def test_mandatory_qualification_is_hard():
    job = analyze(FINANCE_JD)
    qualification = next(r for r in job.requirements if "Chartered" in r.text)
    assert qualification.is_hard_constraint is True
    assert job.hard_constraints == [qualification]


def test_degree_with_equivalent_experience_is_not_hard_and_is_noted():
    job = analyze("Coordinator\nRequirements\n- Bachelor's degree or equivalent experience\n- Clear communication")
    degree = job.must_haves[0]
    assert degree.is_hard_constraint is False
    assert "equivalent" in degree.ambiguity_note


def test_open_ended_and_short_requirements_get_ambiguity_notes():
    job = analyze("Analyst\nRequirements\n- Tools such as spreadsheets, databases etc.\n- Teamwork")
    notes = {r.text: r.ambiguity_note for r in job.must_haves}
    assert "open-ended" in notes["Tools such as spreadsheets, databases etc"]
    assert "Short, general" in notes["Teamwork"]


def test_constraint_requirements_ask_for_confirmation_not_assumption():
    job = analyze(NURSE_JD)
    shifts = job.constraints[0]
    assert "confirm" in shifts.evidence_expected
    assert shifts.is_hard_constraint is False


def test_obligatory_practical_constraint_is_hard():
    job = analyze("Driver\nRequirements\n- Must be eligible to work in the country\n- Clean record")
    assert any(r.is_hard_constraint and r.category is RequirementCategory.CONSTRAINT for r in job.requirements)


# --- Experience and seniority ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence,low,high",
    [
        ("5 years of experience in sales", 5, None),
        ("3-5 years of relevant experience", 3, 5),
        ("At least two years of experience supervising staff", 2, None),
        ("Minimum 10 years' experience", 10, None),
        ("7+ yrs experience", 7, None),
    ],
)
def test_experience_expectation_parsing(sentence, low, high):
    job = analyze(f"Role\nRequirements\n- {sentence}\n- Reliable and punctual")
    assert job.experience_expectation.min_years == low
    assert job.experience_expectation.max_years == high


def test_years_not_about_experience_are_ignored():
    job = analyze("Role\nRequirements\n- Must be able to work within 2 years of onboarding schedule\n- Be on time")
    assert job.experience_expectation.min_years is None
    assert any("does not state" in w for w in job.jd_warnings)


def test_multiple_durations_produce_a_warning():
    job = analyze(NURSE_JD.replace("Proven ability to work under pressure", "2 years of experience in triage"))
    assert job.experience_expectation.min_years == 5
    assert any("Several different" in w for w in job.jd_warnings)


@pytest.mark.parametrize(
    "title,level",
    [
        ("Senior Staff Nurse", SeniorityLevel.SENIOR),
        ("Lead Teacher", SeniorityLevel.LEAD),
        ("Director of Operations", SeniorityLevel.EXECUTIVE),
        ("Junior Accountant", SeniorityLevel.JUNIOR),
        ("Marketing Intern", SeniorityLevel.ENTRY),
    ],
)
def test_seniority_from_title(title, level):
    job = analyze(f"{title}\nRequirements\n- Good judgement\n- Reliable")
    assert job.seniority is level
    assert not any("inferred" in w for w in job.jd_warnings)


def test_seniority_is_inferred_from_years_with_a_note():
    job = analyze("Accountant\nRequirements\n- 4 years of accounting experience\n- Accuracy")
    assert job.seniority is SeniorityLevel.MID
    assert any("inferred" in w for w in job.jd_warnings)


def test_seniority_unspecified_when_nothing_indicates_it():
    assert analyze("Receptionist\nRequirements\n- Friendly manner\n- Punctuality").seniority is SeniorityLevel.UNSPECIFIED


# --- Fairness ---------------------------------------------------------------------------------------------------------------------------------


def test_protected_characteristic_requests_are_excluded_and_reported():
    job = analyze(
        "Sales Executive\nRequirements\n- 2 years of sales experience\n- Must be a female candidate aged 25-30\n"
        "- Excellent negotiation skills"
    )
    assert all("female" not in r.text.lower() and "aged" not in r.text.lower() for r in job.requirements)
    assert any("protected personal characteristics" in w for w in job.jd_warnings)


def test_protected_request_outside_a_requirements_section_is_still_reported():
    job = analyze(
        "Marketing Manager\nWe are looking for a Marketing Manager to lead our campaigns.\n"
        "Must be a female candidate aged 25-30.\nRequirements\n- 3 years of marketing experience\n- Writing skills"
    )
    assert any("protected personal characteristics" in w for w in job.jd_warnings)


def test_exclusionary_wording_is_flagged_but_not_a_requirement():
    job = analyze("Designer\nRequirements\n- Portfolio of design work\n- Collaboration\nWe want a young digital native.")
    assert any("may discourage" in w for w in job.jd_warnings)
    assert not any("young" in r.text.lower() for r in job.requirements)


def test_clinical_use_of_gender_words_is_not_treated_as_a_protected_request():
    job = analyze("Midwife\nRequirements\n- Experience supporting female patients during labour\n- Registered midwife licence")
    assert any("female patients" in r.text for r in job.requirements)
    assert not any("protected personal" in w for w in job.jd_warnings)


# --- Quality warnings and robustness --------------------------------------------------------------------------------------------


def test_sparse_posting_warns_about_low_detail():
    job = analyze("Cleaner wanted for offices. Must be reliable. Weekends required.")
    assert any("must-have" in w.lower() for w in job.jd_warnings)
    assert isinstance(job, JobRequirement)


def test_empty_requirements_yield_a_clear_warning():
    job = analyze("Community Manager\nA wonderful team awaits you in a lovely city with great coffee and views.")
    assert job.must_haves == []
    assert any("No must-have requirements" in w for w in job.jd_warnings)


def test_large_posting_is_capped_with_a_warning():
    items = "\n".join(f"- Knowledge of subject area number {i} and related practice" for i in range(80))
    job = analyze(f"Generalist\nRequirements\n{items}")
    assert len(job.must_haves) == 40
    assert any("only the first were analysed" in w for w in job.jd_warnings)


def test_wrapped_bullets_are_merged():
    job = analyze(
        "Analyst\nRequirements\n- Experience preparing monthly reports for the finance team and\n"
        "presenting them to senior leaders\n- Accuracy"
    )
    assert "presenting them to senior leaders" in job.must_haves[0].text


def test_requirement_text_never_empty_and_output_validates():
    for text in (NURSE_JD, FINANCE_JD, "x " * 80, "Requirements\n-\n- \n"):
        job = analyze(text)
        assert all(r.text.strip() for r in job.requirements)
        assert isinstance(job, JobRequirement)


def test_document_warnings_are_carried_over():
    job = analyze(NURSE_JD, warnings=["Text quality is low."])
    assert "Text quality is low." in job.jd_warnings


def test_general_descriptor_sentences_are_not_requirements():
    job = analyze("Controller\nWho you are\nYou are an experienced finance professional.\n\nRequirements\n- Chartered accountant qualification")
    assert [r.text for r in job.must_haves] == ["Chartered accountant qualification"]