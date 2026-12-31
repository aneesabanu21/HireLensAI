"""Tests for hirelens.nlp.stuffing_detector across several professions."""

import pytest

from hirelens.nlp.stuffing_detector import (
    StuffingSignal,
    build_skill_mention,
    detect_stuffing,
)
from hirelens.nlp.text_utils import segment_sections

NURSE = """Registered Nurse

PROFESSIONAL EXPERIENCE
Staff Nurse, City Hospital, 2018 - 2022
Provided bedside care to 12 patients per shift on a surgical ward.
Trained five new graduate nurses and reduced medication errors by 30% with a double-check routine.
Managed wound care plans and coordinated discharge with families.

EDUCATION
Bachelor of Nursing, 2017

SKILLS
Patient assessment, wound care, medication administration, triage, IV therapy
"""

ACCOUNTANT = """Senior Accountant

EXPERIENCE
Senior Accountant, Northwind Retail, 2016 - 2023
Prepared monthly financial statements for twelve branches and reconciled accounts payable.
Led year-end audit preparation and cut the closing process from ten days to six.
Supervised three accounts clerks and introduced a payment approval checklist.

EDUCATION
Bachelor of Commerce, 2012

SKILLS
Financial reporting, reconciliation, budgeting, payroll, audit support
"""

TEACHER = """Secondary Mathematics Teacher

EXPERIENCE
Mathematics Teacher, Hill School, 2015 - 2024
Taught mathematics to classes of 30 students and raised exam pass rates by 12%.
Designed revision programmes and mentored two newly qualified teachers.
Organised a school maths competition with 200 participants.

EDUCATION
BEd Mathematics, 2014

SKILLS
Lesson planning, classroom management, assessment design
"""

STUFFED = """Operations Analyst

SKILLS
Excel, Excel, Excel, Excel, SQL, SQL, SQL, Tableau, Power BI, Python
Excel, SQL, Tableau, Power BI, Python, R, Java, Agile, Scrum, Kanban
Six Sigma, Lean, SAP, Oracle, Salesforce, Jira, Confluence, AWS, Azure, GCP
Docker, Kubernetes, Git, Linux, Splunk, Hadoop, Spark, Airflow, Looker, Alteryx
Terraform, Ansible, Jenkins, Kafka, Redis, MongoDB, Postgres, MySQL, Snowflake, Databricks

EXPERIENCE
Analyst, Acme, 2020 - 2022
Worked on things.
"""


# --- Honest resumes are not flagged -----------------------------------------------------------


@pytest.mark.parametrize("resume", [NURSE, ACCOUNTANT, TEACHER], ids=["nurse", "accountant", "teacher"])
def test_honest_resumes_have_no_flags(resume):
    report = detect_stuffing(resume)
    assert report.has_flags is False
    assert report.risk == 0.0
    assert report.flagged_stems == frozenset()


def test_repeating_a_skill_in_described_work_is_not_stuffing():
    text = "EXPERIENCE\n" + "\n".join(
        f"Prepared month {i} financial statements and reconciled the ledger for the branch." for i in range(12)
    )
    assert not detect_stuffing(text).has_flags


# --- Stuffed resumes ------------------------------------------------------------------------------


def test_stuffed_resume_is_flagged_and_scores_higher_risk():
    report = detect_stuffing(STUFFED)
    signals = {flag.signal for flag in report.flags}
    assert StuffingSignal.REPEATED_ITEMS in signals
    assert StuffingSignal.SKILLS_BLOAT in signals
    assert report.risk > detect_stuffing(NURSE).risk
    assert 0 < report.risk <= 1.0
    assert report.skills_item_count > 40


def test_repeated_items_flag_the_repeated_terms_only():
    report = detect_stuffing(STUFFED)
    assert report.is_flagged("Excel")
    assert report.is_flagged("SQL expert") is False or "sql" in report.flagged_stems
    assert not report.is_flagged("Wound care")
    repeated = next(f for f in report.flags if f.signal is StuffingSignal.REPEATED_ITEMS)
    assert "excel" in repeated.terms


def test_thin_skills_evidence_when_long_list_but_little_described_work():
    skills = ", ".join(f"Skill{chr(97 + i % 26)}{i} tool" for i in range(30))
    text = f"SKILLS\n{skills}\n\nEXPERIENCE\nAnalyst, Acme, 2020 - 2022\nWorked on things.\n"
    report = detect_stuffing(text)
    assert StuffingSignal.THIN_SKILLS_EVIDENCE in {f.signal for f in report.flags}


def test_long_skills_list_with_real_experience_is_not_flagged_as_thin():
    skills = ", ".join(f"Skill{i} tool" for i in range(30))
    text = f"SKILLS\n{skills}\n\n{ACCOUNTANT}"
    assert StuffingSignal.THIN_SKILLS_EVIDENCE not in {f.signal for f in detect_stuffing(text).flags}


def test_keyword_dump_outside_the_skills_section():
    dump = ", ".join(["leadership", "communication", "teamwork", "analytics", "reporting", "forecasting",
                      "budgeting", "planning", "strategy", "innovation", "negotiation", "mentoring"])
    text = f"Summary\n{dump}, stakeholder engagement, risk management, process improvement\n\n{ACCOUNTANT}"
    assert StuffingSignal.KEYWORD_DUMP in {f.signal for f in detect_stuffing(text).flags}


def test_same_long_list_inside_the_skills_section_is_not_a_dump():
    dump = ", ".join(f"Competency{i}" for i in range(15))
    text = f"SKILLS\n{dump}\n\n{ACCOUNTANT}"
    assert StuffingSignal.KEYWORD_DUMP not in {f.signal for f in detect_stuffing(text).flags}


def test_duplicate_lines_are_flagged():
    line = "Responsible for client relationship management and delivery"
    text = f"EXPERIENCE\n{line}\n{line}\n{line}\nAnalyst, Acme, 2020 - 2022\n"
    assert StuffingSignal.DUPLICATE_LINES in {f.signal for f in detect_stuffing(text).flags}


def test_repeated_word_almost_never_in_described_work_is_flagged():
    padding = "\n".join(f"Marketing item {i}" for i in range(12))
    text = f"EXPERIENCE\n{padding}\n"
    report = detect_stuffing(text)
    assert StuffingSignal.REPEATED_TERMS in {f.signal for f in report.flags}
    assert report.is_flagged("marketing")


# --- Job description copying -----------------------------------------------------------------------

JD = (
    "Responsible for preparing monthly financial statements and reconciling accounts payable "
    "for twelve branches across the region while supervising a small team of accounts clerks."
)


def test_verbatim_copy_of_the_job_description_is_flagged():
    copied = f"Summary\nI am {JD[0].lower()}{JD[1:]}\n"
    report = detect_stuffing(copied, jd_text=JD)
    assert StuffingSignal.JD_COPY in {f.signal for f in report.flags}
    assert report.copied_jd_tokens >= 16


def test_paraphrase_of_the_job_description_is_not_flagged():
    assert not detect_stuffing(ACCOUNTANT, jd_text=JD).has_flags


def test_jd_copy_is_not_checked_without_a_jd():
    copied = f"Summary\n{JD}\n"
    assert StuffingSignal.JD_COPY not in {f.signal for f in detect_stuffing(copied).flags}


# --- Report properties ------------------------------------------------------------------------------


def test_flag_messages_are_neutral_and_never_accusatory():
    banned = ("fraud", "cheat", "lying", "lied", "dishonest", "fake", "deceiv")
    text = STUFFED + f"\n{JD}\n{JD}\n{JD}\n"
    report = detect_stuffing(text, jd_text=JD)
    assert report.messages
    for message in report.messages:
        assert not any(word in message.lower() for word in banned)


def test_detection_is_deterministic():
    assert detect_stuffing(STUFFED) == detect_stuffing(STUFFED)


def test_empty_text_yields_no_flags():
    assert detect_stuffing("").risk == 0.0


# --- Skill context profiling -------------------------------------------------------------------------


@pytest.fixture
def nurse_sections():
    return segment_sections(NURSE)


def test_skill_in_described_work_is_contextual(nurse_sections):
    mention = build_skill_mention("wound care", nurse_sections)
    assert mention.contextual_mentions == 1
    assert mention.listed_in_skills_section is True
    assert mention.is_listed_only is False
    assert "wound care" in mention.context_snippets[0].lower()
    assert mention.confidence == 0.9


def test_skill_only_in_skills_list_is_listed_only(nurse_sections):
    mention = build_skill_mention("triage", nurse_sections)
    assert mention.is_listed_only is True
    assert mention.contextual_mentions == 0 and mention.total_mentions == 1
    assert mention.context_snippets == []


def test_skill_absent_from_resume_is_not_found(nurse_sections):
    mention = build_skill_mention("welding", nurse_sections)
    assert mention.total_mentions == 0 and mention.confidence == 0.0
    assert mention.listed_in_skills_section is False
    assert mention.is_listed_only is False


def test_multiword_skill_matches_regardless_of_word_order(nurse_sections):
    assert build_skill_mention("care of wounds", nurse_sections).total_mentions >= 1
    assert build_skill_mention("medication errors", nurse_sections).contextual_mentions == 1


def test_inflected_forms_match(nurse_sections):
    assert build_skill_mention("train nurses", nurse_sections).contextual_mentions == 1
    assert build_skill_mention("coordinating discharge", nurse_sections).contextual_mentions == 1


def test_repetition_in_a_skills_list_adds_no_contextual_credit():
    stuffed = segment_sections("SKILLS\nExcel, Excel, Excel, Excel, Excel, Excel, SQL\n")
    honest = segment_sections(
        "SKILLS\nSQL\n\nEXPERIENCE\nBuilt Excel models to forecast monthly sales for 14 stores.\n"
    )
    stuffed_mention = build_skill_mention("Excel", stuffed)
    honest_mention = build_skill_mention("Excel", honest)
    assert stuffed_mention.contextual_mentions == 0 and stuffed_mention.is_listed_only is True
    assert honest_mention.contextual_mentions == 1 and honest_mention.is_listed_only is False


def test_identical_described_sentences_count_once():
    sentence = "Managed vendor contracts for the whole region."
    sections = segment_sections(f"EXPERIENCE\n{sentence}\n{sentence}\n{sentence}\n")
    mention = build_skill_mention("vendor contracts", sections)
    assert mention.total_mentions == 3
    assert mention.contextual_mentions == 1


def test_skill_in_untitled_list_line_counts_as_listed():
    sections = segment_sections("Summary\nBudgeting, payroll, audit support\n")
    mention = build_skill_mention("payroll", sections)
    assert mention.listed_in_skills_section is True and mention.is_listed_only is True


def test_snippets_are_limited_and_truncated():
    long_sentence = "Managed vendor contracts " + "and negotiated renewal terms with suppliers " * 12 + "."
    lines = "\n".join(f"{long_sentence[:-1]} variant {i}." for i in ("alpha", "beta", "gamma", "delta", "sigma"))
    mention = build_skill_mention("vendor contracts", segment_sections(f"EXPERIENCE\n{lines}\n"))
    assert len(mention.context_snippets) == 3
    assert all(len(s) <= 240 for s in mention.context_snippets)


def test_skill_name_with_only_filler_words_does_not_crash(nurse_sections):
    mention = build_skill_mention("strong ability", nurse_sections)
    assert mention.name == "strong ability"