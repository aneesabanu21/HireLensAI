"""Reusable builders for valid schema objects used across the test suite.

The sample data here is synthetic and spans a non-technical profession on
purpose, to avoid baking IT assumptions into the shared fixtures.
"""

from hirelens.enums import (
    EvidenceClass,
    ProcessingMode,
    QuestionPurpose,
    RecommendationLabel,
    RequirementCategory,
    ResumeSection,
    ScoreComponent,
    SeniorityLevel,
)
from hirelens.schemas import (
    AssessmentResult,
    ComponentScore,
    EvidenceMatch,
    InterviewQuestion,
    JobRequirement,
    ProcessingInfo,
    Recommendation,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
    ScoreCard,
    SkillMention,
)


def build_requirement(
    req_id: str = "R1",
    text: str = "Manage patient intake and scheduling",
    category: RequirementCategory = RequirementCategory.MUST_HAVE,
    **kwargs,
) -> Requirement:
    return Requirement(id=req_id, text=text, category=category, **kwargs)


def build_job_requirement() -> JobRequirement:
    return JobRequirement(
        title="Clinic Operations Coordinator",
        seniority=SeniorityLevel.MID,
        responsibilities=["Coordinate daily clinic operations"],
        requirements=[
            build_requirement("R1", "Manage patient intake and scheduling"),
            build_requirement(
                "R2", "Maintain accurate medical records", RequirementCategory.MUST_HAVE
            ),
            build_requirement(
                "R3", "Experience with billing software", RequirementCategory.NICE_TO_HAVE
            ),
        ],
        domain_description="Outpatient clinic administration",
    )


def build_resume_profile(**overrides) -> ResumeProfile:
    data = {
        "skills": [
            SkillMention(
                name="Patient scheduling",
                listed_in_skills_section=True,
                contextual_mentions=2,
                total_mentions=3,
            )
        ],
        "extraction_confidence": 0.9,
    }
    data.update(overrides)
    return ResumeProfile(**data)


def build_evidence_matches() -> list[EvidenceMatch]:
    return [
        EvidenceMatch(
            id="E1",
            requirement_id="R1",
            requirement_text="Manage patient intake and scheduling",
            snippets=[
                ResumeSnippet(
                    text="Scheduled 40 patient appointments daily and handled front-desk intake.",
                    source_section=ResumeSection.EXPERIENCE,
                )
            ],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.9,
            explanation="Describes performing intake and scheduling at scale.",
        ),
        EvidenceMatch(
            id="E2",
            requirement_id="R2",
            requirement_text="Maintain accurate medical records",
            classification=EvidenceClass.NOT_FOUND,
            confidence=0.6,
            explanation="No description of records work found in the resume.",
        ),
    ]


def build_score_card(evidence_ids: list[str] | None = None) -> ScoreCard:
    ids = evidence_ids if evidence_ids is not None else ["E1", "E2"]
    raw_scores = {
        ScoreComponent.MUST_HAVE_SKILLS: 60.0,
        ScoreComponent.RELEVANT_EXPERIENCE: 70.0,
        ScoreComponent.DOMAIN_FIT: 80.0,
        ScoreComponent.EVIDENCE_OF_IMPACT: 50.0,
        ScoreComponent.NICE_TO_HAVE_SKILLS: 20.0,
        ScoreComponent.STABILITY_CONSTRAINTS: 100.0,
    }
    components = [
        ComponentScore.create(comp, raw, f"Explanation for {comp.label}.", evidence_ids=ids)
        for comp, raw in raw_scores.items()
    ]
    return ScoreCard.from_components(components, confidence_note="Synthetic test data.")


def build_recommendation(
    label: RecommendationLabel = RecommendationLabel.HUMAN_REVIEW, **overrides
) -> Recommendation:
    data = {
        "label": label,
        "justification": "Records evidence is unclear and should be verified.",
        "triggered_rules": ["must_have_evidence_unclear"],
    }
    data.update(overrides)
    return Recommendation(**data)


def build_processing_info(**overrides) -> ProcessingInfo:
    data = {"mode": ProcessingMode.RULE_BASED, "provider_name": "Rule-based provider"}
    data.update(overrides)
    return ProcessingInfo(**data)


def build_interview_question(**overrides) -> InterviewQuestion:
    data = {
        "question": "Describe how you kept patient records accurate during a busy period.",
        "purpose": QuestionPurpose.MISSING_EVIDENCE,
        "linked_evidence_id": "E2",
        "strong_answer_indicators": ["Names a concrete process", "Describes error checking"],
    }
    data.update(overrides)
    return InterviewQuestion(**data)


def build_assessment(**overrides) -> AssessmentResult:
    data = {
        "processing": build_processing_info(),
        "resume_profile": build_resume_profile(),
        "job_requirement": build_job_requirement(),
        "evidence_matches": build_evidence_matches(),
        "score_card": build_score_card(),
        "recommendation": build_recommendation(),
        "interview_questions": [build_interview_question()],
    }
    data.update(overrides)
    return AssessmentResult(**data)