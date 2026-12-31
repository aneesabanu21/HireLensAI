"""Tests for hirelens.core.scoring_engine."""

from datetime import date

from hirelens.config import SCORING_WEIGHTS
from hirelens.core.scoring_engine import must_have_coverage, score_candidate
from hirelens.enums import EvidenceClass, RequirementCategory, ResumeSection, ScoreComponent
from hirelens.schemas import (
    AchievementEntry,
    EvidenceMatch,
    ExperienceEntry,
    ExperienceExpectation,
    JobRequirement,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
    TimelineGap,
    TimelineSummary,
)

TODAY = date(2026, 6, 1)


def _job() -> JobRequirement:
    return JobRequirement(
        title="Clinic Operations Manager",
        domain_description="Outpatient clinic scheduling, medical records, and team supervision",
        experience_expectation=ExperienceExpectation(min_years=3.0),
        responsibilities=["Coordinate daily outpatient clinic workflows and staff rosters."],
        requirements=[
            Requirement(id="R1", text="Patient scheduling and intake", category=RequirementCategory.MUST_HAVE),
            Requirement(id="R2", text="Medical records compliance", category=RequirementCategory.MUST_HAVE),
            Requirement(
                id="R3",
                text="Coordinate daily outpatient clinic workflows",
                category=RequirementCategory.RESPONSIBILITY,
            ),
            Requirement(id="R4", text="Billing software administration", category=RequirementCategory.NICE_TO_HAVE),
            Requirement(
                id="R5",
                text="On-site clinic presence",
                category=RequirementCategory.CONSTRAINT,
                is_hard_constraint=True,
            ),
        ],
    )


def _strong_resume() -> ResumeProfile:
    return ResumeProfile(
        summary="Clinic operations manager leading outpatient scheduling and compliance teams.",
        experiences=[
            ExperienceEntry(
                title="Clinic Coordinator",
                organization="City Care Clinic",
                start_date=date(2021, 1, 1),
                is_current=True,
                responsibilities=["Coordinated daily outpatient clinic workflows and staff rosters."],
                achievements=[
                    "Scheduled 45 patient appointments daily while cutting wait times by 20%.",
                    "Audited 500 medical records quarterly with 99% compliance accuracy.",
                    "Reduced billing backlog by 35% through standardized intake checklists.",
                ],
            )
        ],
        achievements=[
            AchievementEntry(
                text="Scheduled 45 patient appointments daily while cutting wait times by 20%.",
                has_quantification=True,
                source_section=ResumeSection.EXPERIENCE,
            ),
            AchievementEntry(
                text="Audited 500 medical records quarterly with 99% compliance accuracy.",
                has_quantification=True,
                source_section=ResumeSection.EXPERIENCE,
            ),
            AchievementEntry(
                text="Reduced billing backlog by 35% through standardized intake checklists.",
                has_quantification=True,
                source_section=ResumeSection.EXPERIENCE,
            ),
        ],
        timeline=TimelineSummary(
            total_experience_months=65.0,
            earliest_start=date(2021, 1, 1),
            latest_end=TODAY,
            currently_employed=True,
        ),
        extraction_confidence=0.92,
    )


def _strong_matches() -> list[EvidenceMatch]:
    return [
        EvidenceMatch(
            id="E-R1",
            requirement_id="R1",
            requirement_text="Patient scheduling and intake",
            snippets=[ResumeSnippet(text="Scheduled 45 patient appointments daily while cutting wait times by 20%.", source_section=ResumeSection.EXPERIENCE)],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.88,
            explanation="Demonstrated.",
        ),
        EvidenceMatch(
            id="E-R2",
            requirement_id="R2",
            requirement_text="Medical records compliance",
            snippets=[ResumeSnippet(text="Audited 500 medical records quarterly with 99% compliance accuracy.", source_section=ResumeSection.EXPERIENCE)],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.86,
            explanation="Demonstrated.",
        ),
        EvidenceMatch(
            id="E-R3",
            requirement_id="R3",
            requirement_text="Coordinate daily outpatient clinic workflows",
            snippets=[ResumeSnippet(text="Coordinated daily outpatient clinic workflows and staff rosters.", source_section=ResumeSection.EXPERIENCE)],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.85,
            explanation="Demonstrated.",
        ),
        EvidenceMatch(
            id="E-R4",
            requirement_id="R4",
            requirement_text="Billing software administration",
            snippets=[ResumeSnippet(text="Reduced billing backlog by 35% through standardized intake checklists.", source_section=ResumeSection.EXPERIENCE)],
            classification=EvidenceClass.PARTIALLY_DEMONSTRATED,
            confidence=0.70,
            explanation="Partial.",
        ),
        EvidenceMatch(
            id="E-R5",
            requirement_id="R5",
            requirement_text="On-site clinic presence",
            snippets=[ResumeSnippet(text="On-site at City Care Clinic", source_section=ResumeSection.UNKNOWN)],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.85,
            explanation="Confirmed.",
        ),
    ]


def test_uses_exact_mandatory_weights_and_scores_strong_candidate_high():
    card = score_candidate(_job(), _strong_resume(), _strong_matches(), today=TODAY)

    assert len(card.components) == 6
    for comp in card.components:
        assert comp.weight == SCORING_WEIGHTS[comp.component]
    assert card.total_score >= 80.0
    assert card.get(ScoreComponent.MUST_HAVE_SKILLS).raw_score == 100.0
    assert card.get(ScoreComponent.EVIDENCE_OF_IMPACT).raw_score >= 80.0
    assert card.get(ScoreComponent.EVIDENCE_OF_IMPACT).evidence_ids
    assert card.confidence_note and "92%" in card.confidence_note


def test_keyword_stuffing_cannot_inflate_scores():
    stuffed_resume = ResumeProfile(
        summary="Patient scheduling, medical records, billing software, clinic workflows.",
        experiences=[],
        extraction_confidence=0.85,
    )
    stuffed_matches = [
        EvidenceMatch(
            id="E-R1",
            requirement_id="R1",
            requirement_text="Patient scheduling and intake",
            snippets=[ResumeSnippet(text="Patient scheduling", source_section=ResumeSection.SKILLS)],
            classification=EvidenceClass.LISTED_WITHOUT_EVIDENCE,
            confidence=0.60,
            stuffing_flag=True,
            explanation="Stuffed.",
        ),
        EvidenceMatch(
            id="E-R2",
            requirement_id="R2",
            requirement_text="Medical records compliance",
            snippets=[ResumeSnippet(text="Medical records", source_section=ResumeSection.SKILLS)],
            classification=EvidenceClass.LISTED_WITHOUT_EVIDENCE,
            confidence=0.60,
            stuffing_flag=True,
            explanation="Stuffed.",
        ),
        EvidenceMatch(
            id="E-R4",
            requirement_id="R4",
            requirement_text="Billing software administration",
            snippets=[ResumeSnippet(text="Billing software", source_section=ResumeSection.EXPERIENCE)],
            classification=EvidenceClass.DEMONSTRATED,
            confidence=0.80,
            explanation="Strong nice-to-have.",
        ),
    ]
    card = score_candidate(_job(), stuffed_resume, stuffed_matches, today=TODAY)
    strong_card = score_candidate(_job(), _strong_resume(), _strong_matches(), today=TODAY)

    assert card.total_score < 30.0
    assert card.total_score < strong_card.total_score - 50.0
    must_have = card.get(ScoreComponent.MUST_HAVE_SKILLS)
    assert must_have.raw_score <= 5.0
    assert any("stuffing" in c.casefold() for c in must_have.caps_applied)
    # With no described work, experience and domain fit stay at or below their caps and are
    # flagged as low-information. (A cap is only recorded when it actually reduces a score.)
    experience = card.get(ScoreComponent.RELEVANT_EXPERIENCE)
    assert experience.raw_score <= 25.0
    assert experience.insufficient_information
    domain = card.get(ScoreComponent.DOMAIN_FIT)
    assert domain.raw_score <= 35.0
    assert domain.insufficient_information
    # Nice-to-have gate cap must fire because must-have coverage < 50%.
    nice = card.get(ScoreComponent.NICE_TO_HAVE_SKILLS)
    assert nice.raw_score == 50.0
    assert any("nice-to-have gate" in c.casefold() for c in nice.caps_applied)


def test_employment_gaps_are_never_penalised():
    base_resume = _strong_resume()
    gapped_resume = base_resume.model_copy(
        update={
            "timeline": base_resume.timeline.model_copy(
                update={
                    "gaps": [
                        TimelineGap(start=date(2022, 1, 1), end=date(2023, 1, 1), months=12.0)
                    ]
                }
            )
        }
    )
    job = _job()
    matches = _strong_matches()

    base_card = score_candidate(job, base_resume, matches, today=TODAY)
    gapped_card = score_candidate(job, gapped_resume, matches, today=TODAY)

    assert (
        base_card.get(ScoreComponent.STABILITY_CONSTRAINTS).raw_score
        == gapped_card.get(ScoreComponent.STABILITY_CONSTRAINTS).raw_score
    )
    assert base_card.total_score == gapped_card.total_score
    assert "not penalised" in gapped_card.get(ScoreComponent.STABILITY_CONSTRAINTS).explanation.casefold()


def test_contradictions_and_unquantified_impact_are_explained_and_capped():
    resume = ResumeProfile(
        experiences=[
            ExperienceEntry(
                title="Clerk",
                organization="Office Ltd",
                start_date=date(2023, 1, 1),
                end_date=date(2022, 1, 1),
                responsibilities=["Filed documents and answered front-desk inquiries."],
                achievements=[],
            )
        ],
        contradictions=["'Clerk': the end date is before the start date."],
        extraction_confidence=0.75,
    )
    card = score_candidate(_job(), resume, _strong_matches(), today=TODAY)

    impact = card.get(ScoreComponent.EVIDENCE_OF_IMPACT)
    assert impact.raw_score <= 45.0
    assert any("no-quantification" in c.casefold() for c in impact.caps_applied)

    stability = card.get(ScoreComponent.STABILITY_CONSTRAINTS)
    assert any("contradiction" in c.casefold() for c in stability.caps_applied)
    assert stability.raw_score < 100.0


def test_must_have_coverage_and_determinism():
    job = _job()
    resume = _strong_resume()
    matches = _strong_matches()

    assert must_have_coverage(job, matches) == 1.0
    assert must_have_coverage(JobRequirement(title="No must haves"), []) == 1.0

    c1 = score_candidate(job, resume, matches, today=TODAY)
    c2 = score_candidate(job, resume, matches, today=TODAY)
    assert c1 == c2