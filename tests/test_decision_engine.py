"""Tests for hirelens.core.decision_engine."""

from hirelens.core.decision_engine import recommend_decision
from hirelens.enums import (
    EvidenceClass,
    RecommendationLabel,
    RequirementCategory,
    ResumeSection,
    ScoreComponent,
)
from hirelens.schemas import (
    ComponentScore,
    EvidenceMatch,
    ExperienceExpectation,
    JobRequirement,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
    ScoreCard,
)


def _score_card(total_raw: float) -> ScoreCard:
    return ScoreCard.from_components(
        [
            ComponentScore.create(comp, total_raw, f"Score for {comp.label}.")
            for comp in ScoreComponent
        ]
    )


def _job(*, with_hard_constraint: bool = False) -> JobRequirement:
    reqs = [
        Requirement(id="R1", text="Manage monthly accounting close", category=RequirementCategory.MUST_HAVE),
        Requirement(id="R2", text="Prepare tax compliance filings", category=RequirementCategory.MUST_HAVE),
    ]
    if with_hard_constraint:
        reqs.append(
            Requirement(
                id="R3",
                text="Active CPA license",
                category=RequirementCategory.CONSTRAINT,
                is_hard_constraint=True,
            )
        )
    return JobRequirement(
        title="Staff Accountant",
        experience_expectation=ExperienceExpectation(min_years=3.0),
        requirements=reqs,
    )


def _profile(**overrides) -> ResumeProfile:
    data = {"extraction_confidence": 0.90}
    data.update(overrides)
    return ResumeProfile(**data)


def _match(req_id: str, text: str, cls: EvidenceClass, *, stuffing: bool = False) -> EvidenceMatch:
    snippets = (
        []
        if cls is EvidenceClass.NOT_FOUND
        else [ResumeSnippet(text=f"Evidence for {text}.", source_section=ResumeSection.EXPERIENCE)]
    )
    return EvidenceMatch(
        id=f"E-{req_id}",
        requirement_id=req_id,
        requirement_text=text,
        snippets=snippets,
        classification=cls,
        confidence=0.80 if cls is not EvidenceClass.UNCERTAIN else 0.35,
        stuffing_flag=stuffing,
        explanation=f"Classified as {cls.value}.",
    )


def test_shortlist_when_strong_evidence_and_score_clear_threshold():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.DEMONSTRATED),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.DEMONSTRATED),
    ]
    rec = recommend_decision(_job(), _profile(), matches, _score_card(82.0), document_quality=0.95)

    assert rec.label is RecommendationLabel.SHORTLIST
    assert "shortlist_threshold_met" in rec.triggered_rules
    assert len(rec.strengths) == 2
    assert rec.documented_basis == []


def test_human_review_for_borderline_score():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.DEMONSTRATED),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.DEMONSTRATED),
    ]
    rec = recommend_decision(_job(), _profile(), matches, _score_card(72.0), document_quality=0.95)

    assert rec.label is RecommendationLabel.HUMAN_REVIEW
    assert "borderline_shortlist_score" in rec.triggered_rules


def test_human_review_for_low_quality_and_low_confidence():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.NOT_FOUND),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.NOT_FOUND),
    ]
    rec = recommend_decision(
        _job(),
        _profile(extraction_confidence=0.40),
        matches,
        _score_card(20.0),
        document_quality=0.30,
    )

    assert rec.label is RecommendationLabel.HUMAN_REVIEW
    assert "low_document_quality" in rec.triggered_rules
    assert "low_extraction_confidence" in rec.triggered_rules


def test_human_review_for_unverified_hard_constraint():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.DEMONSTRATED),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.DEMONSTRATED),
        _match("R3", "Active CPA license", EvidenceClass.NOT_FOUND),
    ]
    rec = recommend_decision(
        _job(with_hard_constraint=True),
        _profile(),
        matches,
        _score_card(88.0),
        document_quality=0.95,
    )

    assert rec.label is RecommendationLabel.HUMAN_REVIEW
    assert "unverified_hard_constraint" in rec.triggered_rules
    assert any("cpa license" in c.casefold() for c in rec.concerns)


def test_human_review_for_timeline_contradiction():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.DEMONSTRATED),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.DEMONSTRATED),
    ]
    rec = recommend_decision(
        _job(),
        _profile(contradictions=["'Accountant': end date is before start date."]),
        matches,
        _score_card(85.0),
    )

    assert rec.label is RecommendationLabel.HUMAN_REVIEW
    assert "timeline_contradiction" in rec.triggered_rules
    assert any("timeline inconsistency" in c.casefold() for c in rec.concerns)


def test_reject_requires_high_confidence_and_populates_documented_basis():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.NOT_FOUND),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.NOT_FOUND),
    ]
    rec = recommend_decision(_job(), _profile(extraction_confidence=0.90), matches, _score_card(22.0))

    assert rec.label is RecommendationLabel.REJECT
    assert "essential_requirements_absent" in rec.triggered_rules
    assert len(rec.documented_basis) == 2
    assert "cannot do" not in rec.justification.casefold()
    assert "not proof" in rec.justification.casefold()


def test_reject_blocked_when_extraction_confidence_below_reject_threshold():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.NOT_FOUND),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.NOT_FOUND),
    ]
    rec = recommend_decision(_job(), _profile(extraction_confidence=0.60), matches, _score_card(22.0))

    assert rec.label is RecommendationLabel.HUMAN_REVIEW
    assert "reject_blocked_low_confidence" in rec.triggered_rules


def test_hold_for_material_gaps_with_partial_fit():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.DEMONSTRATED),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.NOT_FOUND),
    ]
    rec = recommend_decision(_job(), _profile(), matches, _score_card(56.0), document_quality=0.95)

    assert rec.label is RecommendationLabel.HOLD
    assert "hold_material_gaps" in rec.triggered_rules
    assert any("does not demonstrate" in item.casefold() for item in rec.missing_evidence)
    assert "cannot do" not in " ".join(rec.missing_evidence).casefold()


def test_high_score_with_weak_must_haves_routes_to_human_review():
    matches = [
        _match("R1", "Manage monthly accounting close", EvidenceClass.NOT_FOUND),
        _match("R2", "Prepare tax compliance filings", EvidenceClass.NOT_FOUND),
    ]
    rec = recommend_decision(_job(), _profile(), matches, _score_card(78.0), document_quality=0.95)

    assert rec.label is RecommendationLabel.HUMAN_REVIEW
    assert "high_score_weak_must_haves" in rec.triggered_rules
