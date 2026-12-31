"""Tests for hirelens.core.evidence_matcher."""

from datetime import date

from hirelens.core.evidence_matcher import match_requirements
from hirelens.core.jd_analyzer import analyze_job_description
from hirelens.core.resume_extractor import extract_resume_profile
from hirelens.enums import DocumentSource, EvidenceClass, RequirementCategory
from hirelens.providers.json_validation import normalise_for_grounding, snippet_is_grounded
from hirelens.providers.rule_based import RuleBasedProvider
from hirelens.schemas import DocumentText, JobRequirement, Requirement

TODAY = date(2026, 6, 1)


def _doc(text: str) -> DocumentText:
    return DocumentText(text=text, source_type=DocumentSource.PASTED)


def _run(jd_text: str, resume_text: str):
    jd_doc = _doc(jd_text)
    res_doc = _doc(resume_text)
    job = analyze_job_description(jd_doc)
    resume = extract_resume_profile(res_doc, today=TODAY)
    return job, resume, res_doc, match_requirements(job, resume, res_doc)


def test_distinguishes_demonstrated_partial_listed_and_not_found_in_nursing():
    resume_text = """Skills
Patient triage, Medication administration, Ventilator management

Experience
Registered Nurse | Mercy Hospital | Jan 2021 - Present
- Performed rapid patient triage and bedside monitoring for 20 emergency patients daily.
- Prepared discharge summaries and coordinated outpatient follow-ups.

Education
B.Sc. in Nursing, City University, 2020
"""
    job = JobRequirement(
        title="Emergency Nurse",
        requirements=[
            Requirement(id="R1", text="Patient triage", category=RequirementCategory.MUST_HAVE),
            Requirement(id="R2", text="Medication administration", category=RequirementCategory.MUST_HAVE),
            Requirement(
                id="R3",
                text="Coordinate discharge planning and family education",
                category=RequirementCategory.MUST_HAVE,
            ),
            Requirement(id="R4", text="Surgical theater instrument sterilization", category=RequirementCategory.MUST_HAVE),
        ],
    )
    res_doc = _doc(resume_text)
    resume = extract_resume_profile(res_doc, today=TODAY)
    matches = {m.requirement_id: m for m in match_requirements(job, resume, res_doc)}

    assert matches["R1"].classification is EvidenceClass.DEMONSTRATED
    assert matches["R1"].snippets

    # Only appears in the Skills section -> LISTED_WITHOUT_EVIDENCE, never DEMONSTRATED.
    assert matches["R2"].classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE
    assert matches["R2"].snippets

    # Partial overlap with discharge summaries.
    assert matches["R3"].classification in (
        EvidenceClass.PARTIALLY_DEMONSTRATED,
        EvidenceClass.UNCERTAIN,
    )
    assert matches["R3"].snippets

    # Not present -> NOT_FOUND with ZERO snippets and neutral explanation.
    assert matches["R4"].classification is EvidenceClass.NOT_FOUND
    assert matches["R4"].snippets == []
    assert "does not" in matches["R4"].explanation.casefold() or "not proof" in matches["R4"].explanation.casefold()


def test_every_snippet_is_verbatim_grounded_in_resume():
    jd = """Accountant
Requirements:
- Monthly financial close and ledger reconciliation.
- Audit preparation and tax filings.
Nice to Have:
- Experience with payroll administration.
"""
    resume = """Skills
Reconciliation, Tax filings, Financial close

Experience
Accountant | LedgerWorks | Jan 2020 - Dec 2024
- Managed monthly financial close and ledger reconciliation across 3 business units.
- Prepared quarterly tax filings and supported external audit preparation.
"""
    job, _, res_doc, matches = _run(jd, resume)
    normalised = normalise_for_grounding(res_doc.text)

    assert len(matches) == len(job.requirements)
    for match in matches:
        for snippet in match.snippets:
            assert snippet_is_grounded(snippet.text, normalised), f"Ungrounded snippet: {snippet.text!r}"


def test_keyword_stuffing_never_upgrades_to_demonstrated():
    stuffed_items = ", ".join(["Financial forecasting"] * 12)
    resume_text = f"""Summary
{stuffed_items}

Skills
Financial forecasting, Budgeting, Variance analysis, Treasury, Auditing

Experience
Clerk | Town Office | 2022 - 2023
- Filed incoming invoices and answered phone inquiries.
"""
    job = JobRequirement(
        title="Finance Manager",
        requirements=[
            Requirement(id="R1", text="Financial forecasting", category=RequirementCategory.MUST_HAVE),
        ],
    )
    res_doc = _doc(resume_text)
    resume = extract_resume_profile(res_doc, today=TODAY)
    match = match_requirements(job, resume, res_doc)[0]

    assert match.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE
    assert match.classification is not EvidenceClass.DEMONSTRATED
    assert match.stuffing_flag is True


def test_matches_practical_constraints_from_header_and_certifications():
    resume_text = """Location: Hybrid, Pune
Active License: Registered Civil Engineer

Experience
Civil Engineer | BridgeWorks | 2020 - 2025
- Supervised structural concrete inspections for 6 municipal bridges.
"""
    job = JobRequirement(
        title="Senior Civil Engineer",
        requirements=[
            Requirement(
                id="R1",
                text="Hybrid, Pune",
                category=RequirementCategory.CONSTRAINT,
                is_hard_constraint=True,
            ),
            Requirement(
                id="R2",
                text="Active License Registered Civil Engineer",
                category=RequirementCategory.CONSTRAINT,
                is_hard_constraint=True,
            ),
        ],
    )
    res_doc = _doc(resume_text)
    resume = extract_resume_profile(res_doc, today=TODAY)
    matches = {m.requirement_id: m for m in match_requirements(job, resume, res_doc)}

    assert matches["R1"].classification is EvidenceClass.DEMONSTRATED
    assert matches["R2"].classification is EvidenceClass.DEMONSTRATED


def test_ambiguous_requirement_caps_confidence():
    resume_text = """Experience
Teacher | Oakridge School | 2021 - 2025
- Demonstrated strong communication skills with parents and faculty.
"""
    job = JobRequirement(
        title="Educator",
        requirements=[
            Requirement(
                id="R1",
                text="Strong communication skills",
                category=RequirementCategory.MUST_HAVE,
                ambiguity_note="Phrasing is broad.",
            ),
        ],
    )
    res_doc = _doc(resume_text)
    resume = extract_resume_profile(res_doc, today=TODAY)
    match = match_requirements(job, resume, res_doc)[0]
    assert match.confidence <= 0.70


def test_handles_empty_requirements_and_redaction_only_resume():
    empty_job = JobRequirement(title="Empty Role", requirements=[])
    res_doc = _doc("[REDACTED-NAME]\n[REDACTED-EMAIL]")
    resume = extract_resume_profile(res_doc, today=TODAY)
    assert match_requirements(empty_job, resume, res_doc) == []

    job = JobRequirement(
        title="Analyst",
        requirements=[Requirement(id="R1", text="Budget tracking", category=RequirementCategory.MUST_HAVE)],
    )
    matches = match_requirements(job, resume, res_doc)
    assert len(matches) == 1
    assert matches[0].classification is EvidenceClass.NOT_FOUND
    assert matches[0].snippets == []


def test_rule_based_provider_end_to_end_check_available_and_match():
    provider = RuleBasedProvider()
    provider.check_available()

    jd_doc = _doc("""Data Analyst
Requirements:
- Build dashboards and run SQL queries.
Nice to Have:
- Experience with geospatial mapping.
""")
    res_doc = _doc("""Skills
SQL, Dashboards

Experience
Analyst | RetailCo | Jan 2022 - Dec 2024
- Built sales dashboards and wrote SQL queries to track weekly store inventory.
""")
    job = provider.analyze_job(jd_doc)
    resume = provider.extract_resume(res_doc)
    matches = provider.match_evidence(job, resume, res_doc)

    assert len(matches) == len(job.requirements)
    assert any(m.classification is EvidenceClass.DEMONSTRATED for m in matches)
    assert any(m.classification is EvidenceClass.NOT_FOUND for m in matches)
