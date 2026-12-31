"""Tests for hirelens.core.interview_generator."""

from datetime import date

from hirelens.core.decision_engine import recommend_decision
from hirelens.core.evidence_matcher import match_requirements
from hirelens.core.interview_generator import generate_interview_questions
from hirelens.core.jd_analyzer import analyze_job_description
from hirelens.core.resume_extractor import extract_resume_profile
from hirelens.core.scoring_engine import score_candidate
from hirelens.enums import (
    DocumentSource,
    EvidenceClass,
    ProcessingMode,
    QuestionPurpose,
    RequirementCategory,
    ResumeSection,
)
from hirelens.schemas import (
    AssessmentResult,
    DocumentText,
    EvidenceMatch,
    ExperienceEntry,
    JobRequirement,
    ProcessingInfo,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
    TimelineGap,
    TimelineSummary,
)


def test_generates_targeted_questions_for_contradictions_gaps_claims_and_outcomes():
    job = JobRequirement(
        title="Emergency Nurse",
        requirements=[
            Requirement(
                id="R1",
                text="Active nursing license",
                category=RequirementCategory.CONSTRAINT,
                is_hard_constraint=True,
            ),
            Requirement(id="R2", text="Patient triage", category=RequirementCategory.MUST_HAVE),
            Requirement(id="R3", text="Ventilator management", category=RequirementCategory.MUST_HAVE),
            Requirement(id="R4", text="Discharge coordination", category=RequirementCategory.MUST_HAVE),
        ],
    )
    resume = ResumeProfile(
        experiences=[ExperienceEntry(title="Registered Nurse")],
        timeline=TimelineSummary(
            gaps=[TimelineGap(start=date(2022, 1, 1), end=date(2022, 10, 1), months=9.0)],
            overlaps=["'Role A' and 'Role B' overlap by about 3 month(s)."],
        ),
        contradictions=["'Registered Nurse': the end date is before the start date."],
        extraction_confidence=0.80,
    )
    matches = [
        EvidenceMatch(
            id="E-R1",
            requirement_id="R1",
            requirement_text="Active nursing license",
            classification=EvidenceClass.NOT_FOUND,
            confidence=0.60,
            explanation="Not documented.",
        ),
        EvidenceMatch(
            id="E-R2",
            requirement_id="R2",
            requirement_text="Patient triage",
            snippets=[
                ResumeSnippet(
                    text="Reduced triage wait times by 25% across 40 emergency cases daily.",
                    source_section=ResumeSection.EXPERIENCE,
                )
            ],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.85,
            explanation="Quantified outcome.",
        ),
        EvidenceMatch(
            id="E-R3",
            requirement_id="R3",
            requirement_text="Ventilator management",
            snippets=[
                ResumeSnippet(
                    text="Ventilator management",
                    source_section=ResumeSection.SKILLS,
                )
            ],
            classification=EvidenceClass.LISTED_WITHOUT_EVIDENCE,
            confidence=0.60,
            stuffing_flag=True,
            explanation="Listed only.",
        ),
        EvidenceMatch(
            id="E-R4",
            requirement_id="R4",
            requirement_text="Discharge coordination",
            snippets=[
                ResumeSnippet(
                    text="Assisted with discharge paperwork during busy shifts.",
                    source_section=ResumeSection.EXPERIENCE,
                )
            ],
            classification=EvidenceClass.PARTIALLY_DEMONSTRATED,
            confidence=0.65,
            explanation="Partial.",
        ),
    ]

    questions = generate_interview_questions(job, resume, matches, max_questions=8)
    assert len(questions) >= 5
    purposes = {q.purpose for q in questions}
    assert QuestionPurpose.CLARIFY_INCONSISTENCY in purposes
    assert QuestionPurpose.MISSING_EVIDENCE in purposes
    assert QuestionPurpose.VERIFY_CLAIM in purposes
    assert QuestionPurpose.PROBE_DEPTH in purposes

    # Contradiction comes first; hard constraint is linked cleanly.
    assert questions[0].purpose is QuestionPurpose.CLARIFY_INCONSISTENCY
    assert questions[0].linked_evidence_id is None

    known_ids = {m.id for m in matches}
    for q in questions:
        assert len(q.strong_answer_indicators) >= 2
        if q.linked_evidence_id is not None:
            assert q.linked_evidence_id in known_ids
        # Never interrogate employment gaps or protected attributes.
        lowered = q.question.casefold()
        assert "gap" not in lowered
        assert "pregnant" not in lowered
        assert "marital" not in lowered
        assert "religion" not in lowered

    stuffed_q = next(q for q in questions if q.linked_evidence_id == "E-R3")
    assert "keyword" in stuffed_q.question.casefold()

    outcome_q = next(q for q in questions if q.linked_evidence_id == "E-R2")
    assert "25%" in outcome_q.question


def test_respects_max_questions_and_adds_impact_probe_when_unquantified():
    job = JobRequirement(
        title="Office Coordinator",
        requirements=[
            Requirement(id=f"R{i}", text=f"Requirement item {i}", category=RequirementCategory.MUST_HAVE)
            for i in range(1, 6)
        ],
    )
    resume = ResumeProfile(
        experiences=[
            ExperienceEntry(
                title="Administrative Assistant",
                responsibilities=["Maintained office calendars and ordered supplies."],
            )
        ],
        extraction_confidence=0.85,
    )
    matches = [
        EvidenceMatch(
            id=f"E-R{i}",
            requirement_id=f"R{i}",
            requirement_text=f"Requirement item {i}",
            classification=EvidenceClass.NOT_FOUND,
            confidence=0.60,
            explanation="Missing.",
        )
        for i in range(1, 6)
    ]

    limited = generate_interview_questions(job, resume, matches, max_questions=3)
    assert len(limited) == 3

    full = generate_interview_questions(job, resume, matches, max_questions=10)
    assert any(
        q.purpose is QuestionPurpose.PROBE_DEPTH and "concrete outcome" in q.question.casefold()
        for q in full
    )
    assert generate_interview_questions(job, resume, matches, max_questions=0) == []


def test_priority_1_and_2_produce_valid_assessment_result():
    jd_doc = DocumentText(
        text="""Senior Financial Analyst

About the Role
Lead budgeting, variance analysis, and executive reporting for retail operations.

Requirements:
- Build annual operating budgets and quarterly forecasts.
- Perform variance analysis and present findings to leadership.
Nice to Have:
- Experience with inventory optimization.
""",
        source_type=DocumentSource.PASTED,
    )
    res_doc = DocumentText(
        text="""Skills
Budgeting, Forecasting, Variance analysis

Experience
Financial Analyst | NorthMart | Jan 2021 - Present
- Built annual operating budgets and quarterly forecasts across 12 retail stores.
- Performed monthly variance analysis and cut reporting turnaround by 30%.

Education
B.Com. in Finance, Central University, 2019
""",
        source_type=DocumentSource.PASTED,
    )
    today = date(2026, 6, 1)
    job = analyze_job_description(jd_doc)
    resume = extract_resume_profile(res_doc, today=today)
    matches = match_requirements(job, resume, res_doc)
    score_card = score_candidate(job, resume, matches, today=today)
    recommendation = recommend_decision(job, resume, matches, score_card, document_quality=res_doc.quality_score)
    questions = generate_interview_questions(job, resume, matches)

    assessment = AssessmentResult(
        processing=ProcessingInfo(
            mode=ProcessingMode.RULE_BASED,
            provider_name="Rule-based provider",
        ),
        resume_profile=resume,
        job_requirement=job,
        evidence_matches=matches,
        score_card=score_card,
        recommendation=recommendation,
        interview_questions=questions,
    )
    assert assessment.score_card.total_score > 0
    assert assessment.interview_questions
