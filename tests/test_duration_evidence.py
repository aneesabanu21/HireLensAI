"""Tests for evidence on "N years of experience" requirements."""

from datetime import date

from hirelens.core.duration_evidence import required_years
from hirelens.core.pipeline import assess_texts
from hirelens.enums import EvidenceClass

TODAY = date(2026, 12, 21)

JOB = """Warehouse Operations Supervisor

About the role
A distribution centre needs a supervisor to run daily warehouse operations safely and efficiently.

Requirements
- 4+ years of warehouse operations experience
- Experience supervising a team of loaders
- Ability to use a warehouse management system
"""


def _resume(years_block: str) -> str:
    return (
        "Pat Example\n\nEXPERIENCE\n" + years_block + "\nEDUCATION\nDiploma in Logistics, 2012\n"
    )


def _years_match(resume: str, job: str = JOB):
    result = assess_texts(resume, job, today=TODAY)
    return next(m for m in result.evidence_matches if "years" in m.requirement_text)


def test_required_years_parsing():
    assert required_years("4+ years of experience") == 4
    assert required_years("Minimum 2.5 years in nursing") == 2.5
    assert required_years("3-5 years of sales experience") == 3
    assert required_years("Strong communication skills") is None


def test_related_roles_meeting_the_minimum_are_demonstrated_from_dates():
    resume = _resume(
        "Warehouse Supervisor | Dockside Logistics | Jan 2016 - Present\n"
        "- Supervised a team of 14 loaders and improved picking accuracy to 99%.\n"
        "- Ran daily warehouse operations across two shifts.\n"
    )
    match = _years_match(resume)
    assert match.classification is EvidenceClass.DEMONSTRATED
    assert match.snippets and "years" in match.explanation
    assert match.confidence <= 0.7


def test_total_years_without_clear_relevance_are_only_partial():
    resume = _resume(
        "Customer Adviser | Bright Bank | Jan 2014 - Present\n"
        "- Helped customers with account questions and resolved complaints politely.\n"
    )
    match = _years_match(resume)
    assert match.classification is EvidenceClass.PARTIALLY_DEMONSTRATED
    assert "does not make clear" in match.explanation


def test_too_few_years_are_not_upgraded():
    resume = _resume(
        "Warehouse Operative | Dockside Logistics | Jan 2025 - Present\n"
        "- Loaded vehicles and scanned parcels into the warehouse system each day.\n"
    )
    match = _years_match(resume)
    assert match.classification not in (
        EvidenceClass.DEMONSTRATED,
        EvidenceClass.PARTIALLY_DEMONSTRATED,
    )


def test_no_dates_means_no_years_credit():
    resume = _resume(
        "Warehouse Supervisor | Dockside Logistics\n"
        "- Supervised a team of 14 loaders and improved picking accuracy to 99%.\n"
    )
    match = _years_match(resume)
    assert match.classification is not EvidenceClass.DEMONSTRATED


def test_nice_to_have_years_requirements_are_not_changed():
    job = JOB + "\nNice to have\n- 5+ years of experience with forklift operation\n"
    resume = _resume(
        "Warehouse Supervisor | Dockside Logistics | Jan 2010 - Present\n"
        "- Supervised a team of 14 loaders and improved picking accuracy to 99%.\n"
    )
    result = assess_texts(resume, job, today=TODAY)
    nice = next(m for m in result.evidence_matches if "forklift" in m.requirement_text)
    assert "stated dates" not in nice.explanation