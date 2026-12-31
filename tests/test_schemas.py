"""Tests for hirelens.schemas and hirelens.enums."""

import json
from datetime import date

import pytest
from pydantic import ValidationError

from hirelens.config import DECISION_SUPPORT_DISCLAIMER, SCORING_WEIGHTS
from hirelens.enums import (
    EvidenceClass,
    PipelineStage,
    ProcessingMode,
    QuestionPurpose,
    RecommendationLabel,
    RequirementCategory,
    ResumeSection,
    ScoreComponent,
)
from hirelens.schemas import (
    AssessmentResult,
    ComponentScore,
    EvidenceMatch,
    ExperienceEntry,
    ExperienceExpectation,
    InterviewQuestion,
    JobRequirement,
    ProcessingInfo,
    ProviderDescriptor,
    Recommendation,
    Requirement,
    ResumeProfile,
    ResumeSnippet,
    ScoreCard,
    SkillMention,
)
from tests.factories import (
    build_assessment,
    build_evidence_matches,
    build_interview_question,
    build_job_requirement,
    build_processing_info,
    build_recommendation,
    build_requirement,
    build_resume_profile,
    build_score_card,
)

# =============================================================================
# Enums
# =============================================================================


def test_recommendation_labels_are_exactly_the_four_required():
    assert [label.value for label in RecommendationLabel] == [
        "SHORTLIST",
        "HUMAN REVIEW",
        "HOLD",
        "REJECT",
    ]


def test_six_score_components():
    assert len(list(ScoreComponent)) == 6
    assert set(ScoreComponent) == set(SCORING_WEIGHTS)


def test_five_evidence_classes_exist():
    assert {e.value for e in EvidenceClass} == {
        "demonstrated",
        "partially_demonstrated",
        "uncertain",
        "listed_without_evidence",
        "not_found",
    }


def test_not_found_label_does_not_claim_lack_of_ability():
    label = EvidenceClass.NOT_FOUND.label.lower()
    assert "not evidenced" in label
    assert "unable" not in label and "cannot" not in label and "lacks" not in label


def test_three_providers_are_modelled_and_only_thinkbridge_is_generative():
    assert {m.value for m in ProcessingMode} == {"rule_based", "local_embedding", "thinkbridge_ai"}
    assert ProcessingMode.THINKBRIDGE_AI.is_generative_ai is True
    assert ProcessingMode.LOCAL_EMBEDDING.is_generative_ai is False
    assert ProcessingMode.RULE_BASED.is_generative_ai is False


def test_every_mode_and_component_has_a_label():
    for mode in ProcessingMode:
        assert mode.label
    for component in ScoreComponent:
        assert component.label
    for evidence_class in EvidenceClass:
        assert evidence_class.label


def test_scoring_and_decision_stages_exist_as_deterministic_stages():
    assert PipelineStage.SCORING in set(PipelineStage)
    assert PipelineStage.DECISION in set(PipelineStage)


# =============================================================================
# Base model behaviour
# =============================================================================


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Requirement(id="R1", text="x", category=RequirementCategory.MUST_HAVE, bogus=1)


def test_strings_are_trimmed_and_blank_required_strings_rejected():
    assert build_requirement(text="  padded  ").text == "padded"
    with pytest.raises(ValidationError):
        build_requirement(text="   ")


# =============================================================================
# Resume profile and fairness
# =============================================================================

PROTECTED_FIELD_NAMES = {
    "name",
    "full_name",
    "first_name",
    "last_name",
    "photo",
    "photograph",
    "age",
    "date_of_birth",
    "dob",
    "gender",
    "sex",
    "religion",
    "caste",
    "marital_status",
    "nationality",
    "ethnicity",
    "race",
    "address",
    "email",
    "phone",
}


def test_resume_profile_has_no_protected_attribute_fields():
    assert PROTECTED_FIELD_NAMES.isdisjoint(ResumeProfile.model_fields)


def test_protected_attributes_cannot_be_smuggled_into_the_profile():
    with pytest.raises(ValidationError):
        ResumeProfile(extraction_confidence=0.5, gender="x")
    with pytest.raises(ValidationError):
        ResumeProfile(extraction_confidence=0.5, name="Someone")


def test_extraction_confidence_is_required_and_bounded():
    with pytest.raises(ValidationError):
        ResumeProfile()  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ResumeProfile(extraction_confidence=1.5)


def test_default_candidate_label_is_neutral():
    assert build_resume_profile().candidate_label == "Candidate"


def test_skill_listed_only_property():
    listed = SkillMention(name="Negotiation", listed_in_skills_section=True, contextual_mentions=0)
    used = SkillMention(name="Negotiation", listed_in_skills_section=True, contextual_mentions=2)
    assert listed.is_listed_only is True
    assert used.is_listed_only is False


def test_contradictory_dates_are_representable_not_rejected():
    entry = ExperienceEntry(start_date=date(2022, 1, 1), end_date=date(2020, 1, 1))
    assert entry.date_range_is_consistent is False
    assert ExperienceEntry(start_date=date(2020, 1, 1)).date_range_is_consistent is True


# =============================================================================
# Requirements
# =============================================================================


def test_importance_is_bounded():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValidationError):
            build_requirement(importance=bad)


def test_hard_constraint_only_allowed_for_must_have_or_constraint():
    build_requirement(is_hard_constraint=True)
    build_requirement(category=RequirementCategory.CONSTRAINT, is_hard_constraint=True)
    with pytest.raises(ValidationError):
        build_requirement(category=RequirementCategory.NICE_TO_HAVE, is_hard_constraint=True)
    with pytest.raises(ValidationError):
        build_requirement(category=RequirementCategory.RESPONSIBILITY, is_hard_constraint=True)


def test_experience_expectation_range_order():
    ExperienceExpectation(min_years=2, max_years=5)
    with pytest.raises(ValidationError):
        ExperienceExpectation(min_years=5, max_years=2)


def test_job_requirement_groupings():
    job = build_job_requirement()
    assert [r.id for r in job.must_haves] == ["R1", "R2"]
    assert [r.id for r in job.nice_to_haves] == ["R3"]
    assert job.constraints == []
    assert job.hard_constraints == []


def test_duplicate_requirement_ids_rejected():
    with pytest.raises(ValidationError):
        JobRequirement(
            title="Role",
            requirements=[build_requirement("R1"), build_requirement("R1", "Another")],
        )


# =============================================================================
# Evidence matches
# =============================================================================


def _match(classification, snippets=None):
    return EvidenceMatch(
        id="E1",
        requirement_id="R1",
        requirement_text="Manage budgets",
        snippets=snippets or [],
        classification=classification,
        confidence=0.8,
        explanation="Because.",
    )


@pytest.mark.parametrize(
    "classification",
    [
        EvidenceClass.DEMONSTRATED,
        EvidenceClass.PARTIALLY_DEMONSTRATED,
        EvidenceClass.LISTED_WITHOUT_EVIDENCE,
    ],
)
def test_supportive_classes_require_snippets(classification):
    with pytest.raises(ValidationError):
        _match(classification)
    assert _match(classification, [ResumeSnippet(text="Managed a 2M budget")]).snippets


def test_not_found_must_not_have_snippets():
    assert _match(EvidenceClass.NOT_FOUND).snippets == []
    with pytest.raises(ValidationError):
        _match(EvidenceClass.NOT_FOUND, [ResumeSnippet(text="Something")])


def test_uncertain_may_exist_with_or_without_snippets():
    _match(EvidenceClass.UNCERTAIN)
    _match(EvidenceClass.UNCERTAIN, [ResumeSnippet(text="Worked on budgets")])


def test_source_sections_are_unique_and_ordered():
    match = _match(
        EvidenceClass.DEMONSTRATED,
        [
            ResumeSnippet(text="a", source_section=ResumeSection.EXPERIENCE),
            ResumeSnippet(text="b", source_section=ResumeSection.PROJECTS),
            ResumeSnippet(text="c", source_section=ResumeSection.EXPERIENCE),
        ],
    )
    assert match.source_sections == [ResumeSection.EXPERIENCE, ResumeSection.PROJECTS]


def test_not_found_statement_describes_evidence_not_ability():
    statement = _match(EvidenceClass.NOT_FOUND).statement
    assert statement.startswith("The resume does not demonstrate")
    assert "cannot" not in statement.lower() and "unable" not in statement.lower()


def test_every_class_has_a_statement():
    snippet = [ResumeSnippet(text="evidence")]
    for classification in EvidenceClass:
        snippets = snippet if classification != EvidenceClass.NOT_FOUND else []
        assert _match(classification, snippets).statement


# =============================================================================
# Scoring
# =============================================================================


def test_component_score_create_fills_mandatory_weight_and_points():
    score = ComponentScore.create(ScoreComponent.MUST_HAVE_SKILLS, 50.0, "Half of must-haves.")
    assert score.weight == 30.0
    assert score.weighted_points == pytest.approx(15.0)


def test_component_score_rejects_wrong_weight():
    with pytest.raises(ValidationError):
        ComponentScore(
            component=ScoreComponent.MUST_HAVE_SKILLS,
            weight=40.0,
            raw_score=50.0,
            weighted_points=20.0,
            explanation="x",
        )


def test_component_score_rejects_inconsistent_points():
    with pytest.raises(ValidationError):
        ComponentScore(
            component=ScoreComponent.DOMAIN_FIT,
            weight=15.0,
            raw_score=50.0,
            weighted_points=14.0,
            explanation="x",
        )


def test_component_score_rejects_out_of_range_raw_score():
    with pytest.raises(ValidationError):
        ComponentScore.create(ScoreComponent.DOMAIN_FIT, 101.0, "x")
    with pytest.raises(ValidationError):
        ComponentScore.create(ScoreComponent.DOMAIN_FIT, -1.0, "x")


def test_component_score_requires_explanation():
    with pytest.raises(ValidationError):
        ComponentScore.create(ScoreComponent.DOMAIN_FIT, 50.0, "  ")


def test_perfect_scores_total_100():
    comps = [ComponentScore.create(c, 100.0, "full") for c in ScoreComponent]
    assert ScoreCard.from_components(comps).total_score == 100.0


def test_zero_scores_total_0():
    comps = [ComponentScore.create(c, 0.0, "none") for c in ScoreComponent]
    assert ScoreCard.from_components(comps).total_score == 0.0


def test_score_card_total_is_weighted_sum():
    # 60*.30 + 70*.25 + 80*.15 + 50*.15 + 20*.10 + 100*.05 = 18+17.5+12+7.5+2+5 = 62
    assert build_score_card().total_score == pytest.approx(62.0)


def test_score_card_requires_all_six_components():
    comps = [ComponentScore.create(c, 50.0, "x") for c in list(ScoreComponent)[:5]]
    with pytest.raises(ValidationError):
        ScoreCard(components=comps, total_score=47.5)


def test_score_card_rejects_duplicate_components():
    comps = [ComponentScore.create(c, 50.0, "x") for c in ScoreComponent]
    comps[5] = ComponentScore.create(ScoreComponent.MUST_HAVE_SKILLS, 50.0, "dup")
    with pytest.raises(ValidationError):
        ScoreCard.from_components(comps)


def test_score_card_rejects_wrong_total():
    comps = [ComponentScore.create(c, 50.0, "x") for c in ScoreComponent]
    with pytest.raises(ValidationError):
        ScoreCard(components=comps, total_score=90.0)


def test_score_card_lookup_helpers():
    card = build_score_card()
    assert card.get(ScoreComponent.DOMAIN_FIT).raw_score == 80.0
    assert set(card.by_component) == set(ScoreComponent)


# =============================================================================
# Recommendation
# =============================================================================


def test_recommendation_requires_a_triggered_rule():
    with pytest.raises(ValidationError):
        build_recommendation(triggered_rules=[])


@pytest.mark.parametrize(
    "label",
    [RecommendationLabel.SHORTLIST, RecommendationLabel.HUMAN_REVIEW, RecommendationLabel.HOLD],
)
def test_non_reject_labels_need_no_documented_basis(label):
    assert build_recommendation(label).label is label


def test_reject_requires_documented_basis():
    with pytest.raises(ValidationError):
        build_recommendation(RecommendationLabel.REJECT)
    rec = build_recommendation(
        RecommendationLabel.REJECT,
        documented_basis=["Role requires a valid nursing licence; resume states none and lists unrelated roles."],
    )
    assert rec.label is RecommendationLabel.REJECT


# =============================================================================
# Interview questions
# =============================================================================


def test_interview_question_needs_strong_answer_indicators():
    with pytest.raises(ValidationError):
        build_interview_question(strong_answer_indicators=[])
    assert build_interview_question().purpose is QuestionPurpose.MISSING_EVIDENCE


# =============================================================================
# Processing info and provider descriptor
# =============================================================================


def test_rule_based_info_is_labelled_not_ai():
    info = build_processing_info()
    assert info.is_ai_generated is False
    assert "not AI-generated" in info.banner_text


def test_rule_based_must_not_report_a_model_name():
    with pytest.raises(ValidationError):
        build_processing_info(model_name="some-model")


def test_thinkbridge_info_is_ai_and_names_the_model():
    info = build_processing_info(
        mode=ProcessingMode.THINKBRIDGE_AI, provider_name="Thinkbridge", model_name="m1"
    )
    assert info.is_ai_generated is True
    assert "m1" in info.banner_text
    assert "not AI-generated" not in info.banner_text


def test_local_embedding_is_not_described_as_generative_ai():
    info = build_processing_info(
        mode=ProcessingMode.LOCAL_EMBEDDING, provider_name="Local", model_name="st-model"
    )
    assert info.is_ai_generated is False
    assert "not generative AI" in info.label


def test_fallback_requires_reason_and_different_requested_mode():
    with pytest.raises(ValidationError):
        build_processing_info(fallback_used=True, requested_mode=ProcessingMode.THINKBRIDGE_AI)
    with pytest.raises(ValidationError):
        build_processing_info(fallback_used=True, fallback_reason="timeout")
    with pytest.raises(ValidationError):
        build_processing_info(
            fallback_used=True, fallback_reason="timeout", requested_mode=ProcessingMode.RULE_BASED
        )


def test_fallback_banner_states_reason_and_not_ai():
    info = build_processing_info(
        fallback_used=True,
        fallback_reason="The model did not respond in time.",
        requested_mode=ProcessingMode.THINKBRIDGE_AI,
    )
    assert "did not respond in time" in info.banner_text
    assert "not AI-generated" in info.banner_text


def test_stage_modes_accept_enum_keys():
    info = build_processing_info(
        stage_modes={PipelineStage.JD_ANALYSIS: ProcessingMode.RULE_BASED}
    )
    assert info.stage_modes[PipelineStage.JD_ANALYSIS] is ProcessingMode.RULE_BASED


def test_provider_descriptor_generative_flag_must_match_mode():
    ProviderDescriptor(
        mode=ProcessingMode.RULE_BASED,
        display_name="Rule-based",
        requires_network=False,
        requires_credentials=False,
        is_generative=False,
        supports_semantic_matching=False,
    )
    with pytest.raises(ValidationError):
        ProviderDescriptor(
            mode=ProcessingMode.RULE_BASED,
            display_name="Rule-based",
            requires_network=False,
            requires_credentials=False,
            is_generative=True,
            supports_semantic_matching=False,
        )


def test_local_embedding_descriptor_is_expressible_without_the_dependency():
    descriptor = ProviderDescriptor(
        mode=ProcessingMode.LOCAL_EMBEDDING,
        display_name="Local embedding matcher",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        requires_network=False,
        requires_credentials=False,
        is_generative=False,
        supports_semantic_matching=True,
    )
    assert descriptor.supports_semantic_matching is True


def test_schemas_import_without_sentence_transformers():
    import sys

    import hirelens.schemas  # noqa: F401

    assert "sentence_transformers" not in sys.modules


# =============================================================================
# Assessment result
# =============================================================================


def test_valid_assessment_builds_with_default_disclaimer():
    result = build_assessment()
    assert result.disclaimer == DECISION_SUPPORT_DISCLAIMER
    assert result.generated_at.tzinfo is not None


def test_assessment_json_round_trip():
    result = build_assessment()
    payload = json.loads(result.model_dump_json())
    restored = AssessmentResult.model_validate(payload)
    assert restored == result


def test_assessment_rejects_unknown_requirement_reference():
    bad = build_evidence_matches()
    bad[0] = bad[0].model_copy(update={"requirement_id": "R99"})
    with pytest.raises(ValidationError):
        build_assessment(evidence_matches=bad)


def test_assessment_rejects_duplicate_evidence_ids():
    matches = build_evidence_matches()
    matches[1] = matches[1].model_copy(update={"id": "E1"})
    with pytest.raises(ValidationError):
        build_assessment(evidence_matches=matches)


def test_assessment_rejects_score_citing_unknown_evidence():
    with pytest.raises(ValidationError):
        build_assessment(score_card=build_score_card(evidence_ids=["E1", "E404"]))


def test_assessment_rejects_interview_question_linked_to_unknown_evidence():
    with pytest.raises(ValidationError):
        build_assessment(interview_questions=[build_interview_question(linked_evidence_id="E404")])


def test_interview_question_without_link_is_allowed():
    result = build_assessment(
        interview_questions=[build_interview_question(linked_evidence_id=None)]
    )
    assert result.interview_questions[0].linked_evidence_id is None


def test_assessment_with_fallback_processing_info():
    info = ProcessingInfo(
        mode=ProcessingMode.RULE_BASED,
        provider_name="Rule-based provider",
        requested_mode=ProcessingMode.THINKBRIDGE_AI,
        fallback_used=True,
        fallback_reason="Credentials for the selected provider are not configured.",
    )
    result = build_assessment(processing=info)
    assert result.processing.fallback_used is True
    assert result.processing.is_ai_generated is False


def test_interview_question_model_direct_construction():
    question = InterviewQuestion(
        question="Walk me through a recent project.",
        purpose=QuestionPurpose.PROBE_DEPTH,
        strong_answer_indicators=["Specific scope"],
    )
    assert question.linked_evidence_id is None