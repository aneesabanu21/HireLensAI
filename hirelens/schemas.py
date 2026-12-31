"""Shared Pydantic data contracts for HireLens AI.

Every module, and every provider (rule-based, local embedding, Thinkbridge AI),
exchanges data using only the models defined here.

Design rules enforced by these schemas:

* ``ResumeProfile`` has no field for name, age, gender, photo, religion, caste,
  marital status or nationality. Protected attributes cannot reach scoring.
* Evidence cannot be invented: an ``EvidenceMatch`` that claims support must carry
  resume snippets, and ``NOT_FOUND`` must carry none.
* Weights are not free parameters: ``ComponentScore`` must use the weight from
  ``hirelens.config.SCORING_WEIGHTS`` and ``ScoreCard`` totals must match.
* A ``REJECT`` recommendation must state the documented basis for rejection.
* Results always state how they were produced (``ProcessingInfo``).
"""

from datetime import UTC, date, datetime
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hirelens.config import DECISION_SUPPORT_DISCLAIMER, SCORING_WEIGHTS
from hirelens.enums import (
    DocumentSource,
    EvidenceClass,
    PipelineStage,
    ProcessingMode,
    QuestionPurpose,
    RecommendationLabel,
    RequirementCategory,
    ResumeSection,
    ScoreComponent,
    SeniorityLevel,
)

Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Score100 = Annotated[float, Field(ge=0.0, le=100.0)]
NonEmptyStr = Annotated[str, Field(min_length=1)]

_SCORE_TOLERANCE = 0.05


class HireLensModel(BaseModel):
    """Base model: strict about unknown fields, trims surrounding whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# =============================================================================
# Documents
# =============================================================================


class DocumentText(HireLensModel):
    """Text extracted from an input document, plus quality signals."""

    text: str
    source_type: DocumentSource
    filename: str | None = None
    page_count: int | None = Field(default=None, ge=0)
    quality_score: Confidence = 1.0
    warnings: list[str] = Field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.text)


# =============================================================================
# Resume profile (Stage 1)
# =============================================================================


class SkillMention(HireLensModel):
    """A skill, tool, method or competency found in a resume.

    Tracking *where* it appears separates demonstrated skills from keywords that
    only sit in a list.
    """

    name: NonEmptyStr
    listed_in_skills_section: bool = False
    contextual_mentions: int = Field(default=0, ge=0)
    total_mentions: int = Field(default=1, ge=0)
    context_snippets: list[str] = Field(default_factory=list)
    confidence: Confidence = 1.0

    @property
    def is_listed_only(self) -> bool:
        return self.listed_in_skills_section and self.contextual_mentions == 0


class ExperienceEntry(HireLensModel):
    """One role or position. Dates may be missing; raw text is kept for audit."""

    title: str | None = None
    organization: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    is_current: bool = False
    raw_date_text: str | None = None
    responsibilities: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    confidence: Confidence = 1.0

    @property
    def date_range_is_consistent(self) -> bool:
        """False when both dates exist and the end is before the start."""
        if self.start_date and self.end_date:
            return self.end_date >= self.start_date
        return True


class EducationEntry(HireLensModel):
    degree: str | None = None
    field_of_study: str | None = None
    institution: str | None = None
    year_completed: int | None = Field(default=None, ge=1900, le=2100)
    confidence: Confidence = 1.0


class ProjectEntry(HireLensModel):
    name: str | None = None
    description: str | None = None
    outcomes: list[str] = Field(default_factory=list)
    skills_used: list[str] = Field(default_factory=list)
    confidence: Confidence = 1.0


class CertificationEntry(HireLensModel):
    name: NonEmptyStr
    issuer: str | None = None
    year: int | None = Field(default=None, ge=1900, le=2100)
    confidence: Confidence = 1.0


class AchievementEntry(HireLensModel):
    text: NonEmptyStr
    has_quantification: bool = False
    source_section: ResumeSection = ResumeSection.UNKNOWN
    confidence: Confidence = 1.0


class TimelineGap(HireLensModel):
    start: date
    end: date
    months: float = Field(ge=0)


class TimelineSummary(HireLensModel):
    """Employment timeline facts derived from parsed dates."""

    total_experience_months: float = Field(default=0.0, ge=0)
    earliest_start: date | None = None
    latest_end: date | None = None
    currently_employed: bool | None = None
    gaps: list[TimelineGap] = Field(default_factory=list)
    overlaps: list[str] = Field(default_factory=list)


class ResumeProfile(HireLensModel):
    """Structured, anonymised candidate profile.

    Deliberately contains no name, age, gender, photo, religion, caste, marital
    status or nationality field. ``candidate_label`` is a neutral display label.
    """

    candidate_label: NonEmptyStr = "Candidate"
    summary: str | None = None
    skills: list[SkillMention] = Field(default_factory=list)
    experiences: list[ExperienceEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    achievements: list[AchievementEntry] = Field(default_factory=list)
    timeline: TimelineSummary = Field(default_factory=TimelineSummary)
    missing_sections: list[ResumeSection] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    extraction_confidence: Confidence
    redaction_applied: bool = False
    redacted_categories: list[str] = Field(default_factory=list)  # categories only, never values


# =============================================================================
# Job requirements (Stage 2)
# =============================================================================


class Requirement(HireLensModel):
    """A single requirement extracted from a job description."""

    id: NonEmptyStr
    text: NonEmptyStr
    category: RequirementCategory
    importance: float = Field(default=1.0, gt=0.0, le=1.0)
    evidence_expected: str | None = None
    is_hard_constraint: bool = False
    ambiguity_note: str | None = None

    @model_validator(mode="after")
    def _hard_constraint_category(self) -> Self:
        if self.is_hard_constraint and self.category not in (
            RequirementCategory.MUST_HAVE,
            RequirementCategory.CONSTRAINT,
        ):
            raise ValueError("Only must-have or constraint requirements can be hard constraints.")
        return self


class ExperienceExpectation(HireLensModel):
    min_years: float | None = Field(default=None, ge=0)
    max_years: float | None = Field(default=None, ge=0)
    description: str | None = None

    @model_validator(mode="after")
    def _range_order(self) -> Self:
        if (
            self.min_years is not None
            and self.max_years is not None
            and self.max_years < self.min_years
        ):
            raise ValueError("max_years must not be less than min_years.")
        return self


class JobRequirement(HireLensModel):
    """Structured interpretation of a job description."""

    title: NonEmptyStr
    seniority: SeniorityLevel = SeniorityLevel.UNSPECIFIED
    experience_expectation: ExperienceExpectation = Field(default_factory=ExperienceExpectation)
    responsibilities: list[str] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)
    domain_description: str | None = None
    jd_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_requirement_ids(self) -> Self:
        ids = [r.id for r in self.requirements]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"Duplicate requirement ids: {', '.join(duplicates)}.")
        return self

    def _by_category(self, category: RequirementCategory) -> list[Requirement]:
        return [r for r in self.requirements if r.category == category]

    @property
    def must_haves(self) -> list[Requirement]:
        return self._by_category(RequirementCategory.MUST_HAVE)

    @property
    def nice_to_haves(self) -> list[Requirement]:
        return self._by_category(RequirementCategory.NICE_TO_HAVE)

    @property
    def constraints(self) -> list[Requirement]:
        return self._by_category(RequirementCategory.CONSTRAINT)

    @property
    def hard_constraints(self) -> list[Requirement]:
        return [r for r in self.requirements if r.is_hard_constraint]


# =============================================================================
# Evidence matching (Stage 3a)
# =============================================================================


class ResumeSnippet(HireLensModel):
    """A passage quoted from the resume, tagged with where it was found."""

    text: NonEmptyStr
    source_section: ResumeSection = ResumeSection.UNKNOWN


_CLASSES_REQUIRING_SNIPPETS = frozenset(
    {
        EvidenceClass.DEMONSTRATED,
        EvidenceClass.PARTIALLY_DEMONSTRATED,
        EvidenceClass.LISTED_WITHOUT_EVIDENCE,
    }
)


class EvidenceMatch(HireLensModel):
    """How the resume supports (or does not support) one requirement."""

    id: NonEmptyStr
    requirement_id: NonEmptyStr
    requirement_text: NonEmptyStr
    snippets: list[ResumeSnippet] = Field(default_factory=list)
    classification: EvidenceClass
    confidence: Confidence
    explanation: NonEmptyStr
    stuffing_flag: bool = False

    @model_validator(mode="after")
    def _evidence_not_invented(self) -> Self:
        if self.classification in _CLASSES_REQUIRING_SNIPPETS and not self.snippets:
            raise ValueError(
                f"Classification '{self.classification.value}' requires at least one resume snippet."
            )
        if self.classification is EvidenceClass.NOT_FOUND and self.snippets:
            raise ValueError("A NOT_FOUND match must not contain resume snippets.")
        return self

    @property
    def source_sections(self) -> list[ResumeSection]:
        seen: list[ResumeSection] = []
        for snippet in self.snippets:
            if snippet.source_section not in seen:
                seen.append(snippet.source_section)
        return seen

    @property
    def statement(self) -> str:
        """Neutral wording that never equates missing evidence with lack of ability."""
        if self.classification is EvidenceClass.NOT_FOUND:
            return f"The resume does not demonstrate: {self.requirement_text}"
        if self.classification is EvidenceClass.UNCERTAIN:
            return f"Evidence is unclear and should be verified: {self.requirement_text}"
        if self.classification is EvidenceClass.LISTED_WITHOUT_EVIDENCE:
            return f"Listed but not supported by described work: {self.requirement_text}"
        if self.classification is EvidenceClass.PARTIALLY_DEMONSTRATED:
            return f"Partially demonstrated: {self.requirement_text}"
        return f"Demonstrated: {self.requirement_text}"


# =============================================================================
# Scoring (Stage 3b)
# =============================================================================


class ComponentScore(HireLensModel):
    """Score for one of the six mandatory components.

    Use :meth:`create` to build instances; it fills ``weight`` and
    ``weighted_points`` from configuration. The validator rejects any instance whose
    weight differs from the mandatory weight or whose points do not match.
    """

    component: ScoreComponent
    weight: float
    raw_score: Score100
    weighted_points: float = Field(ge=0.0, le=100.0)
    explanation: NonEmptyStr
    evidence_ids: list[str] = Field(default_factory=list)
    caps_applied: list[str] = Field(default_factory=list)
    insufficient_information: bool = False

    @classmethod
    def create(
        cls,
        component: ScoreComponent,
        raw_score: float,
        explanation: str,
        *,
        evidence_ids: list[str] | None = None,
        caps_applied: list[str] | None = None,
        insufficient_information: bool = False,
    ) -> Self:
        weight = SCORING_WEIGHTS[component]
        return cls(
            component=component,
            weight=weight,
            raw_score=raw_score,
            weighted_points=round(raw_score * weight / 100.0, 4),
            explanation=explanation,
            evidence_ids=evidence_ids or [],
            caps_applied=caps_applied or [],
            insufficient_information=insufficient_information,
        )

    @model_validator(mode="after")
    def _weight_and_points_consistent(self) -> Self:
        expected_weight = SCORING_WEIGHTS[self.component]
        if self.weight != expected_weight:
            raise ValueError(
                f"Weight for {self.component.value} must be {expected_weight}, got {self.weight}."
            )
        expected_points = self.raw_score * self.weight / 100.0
        if abs(self.weighted_points - expected_points) > 0.01:
            raise ValueError("weighted_points does not equal raw_score x weight / 100.")
        return self


class ScoreCard(HireLensModel):
    """The six component scores and the weighted total (0-100)."""

    components: list[ComponentScore]
    total_score: Score100
    confidence_note: str | None = None

    @classmethod
    def from_components(
        cls, components: list[ComponentScore], confidence_note: str | None = None
    ) -> Self:
        total = round(sum(c.weighted_points for c in components), 2)
        return cls(
            components=components,
            total_score=min(total, 100.0),
            confidence_note=confidence_note,
        )

    @model_validator(mode="after")
    def _six_components_and_total(self) -> Self:
        present = [c.component for c in self.components]
        if len(present) != len(set(present)) or set(present) != set(ScoreComponent):
            raise ValueError("A ScoreCard must contain exactly one score for each of the six components.")
        expected = sum(c.weighted_points for c in self.components)
        if abs(self.total_score - expected) > _SCORE_TOLERANCE:
            raise ValueError("total_score does not equal the sum of weighted component points.")
        return self

    def get(self, component: ScoreComponent) -> ComponentScore:
        for item in self.components:
            if item.component == component:
                return item
        raise KeyError(component)  # unreachable for validated instances

    @property
    def by_component(self) -> dict[ScoreComponent, ComponentScore]:
        return {c.component: c for c in self.components}


# =============================================================================
# Recommendation (Stage 4)
# =============================================================================


class Recommendation(HireLensModel):
    """Recruiter recommendation with auditable reasoning."""

    label: RecommendationLabel
    justification: NonEmptyStr
    triggered_rules: list[NonEmptyStr] = Field(min_length=1)
    strengths: list[str] = Field(default_factory=list)
    partial_matches: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    documented_basis: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _reject_needs_documented_basis(self) -> Self:
        if self.label is RecommendationLabel.REJECT and not self.documented_basis:
            raise ValueError(
                "REJECT requires documented_basis: the essential requirement(s) that are "
                "clearly absent, with supporting evidence."
            )
        return self


# =============================================================================
# Interview guidance (Stage 5)
# =============================================================================


class InterviewQuestion(HireLensModel):
    question: NonEmptyStr
    purpose: QuestionPurpose
    linked_evidence_id: str | None = None
    strong_answer_indicators: list[NonEmptyStr] = Field(min_length=1)


# =============================================================================
# Provenance and final result
# =============================================================================


class ProviderDescriptor(HireLensModel):
    """What a provider is and needs. Used by the registry and the UI."""

    mode: ProcessingMode
    display_name: NonEmptyStr
    model_name: str | None = None
    requires_network: bool
    requires_credentials: bool
    is_generative: bool
    supports_semantic_matching: bool

    @model_validator(mode="after")
    def _generative_matches_mode(self) -> Self:
        if self.is_generative != self.mode.is_generative_ai:
            raise ValueError("is_generative must agree with the provider's processing mode.")
        return self


class ProcessingInfo(HireLensModel):
    """How a result was produced. Shown in the UI and every report."""

    mode: ProcessingMode
    provider_name: NonEmptyStr
    model_name: str | None = None
    requested_mode: ProcessingMode | None = None
    stage_modes: dict[PipelineStage, ProcessingMode] = Field(default_factory=dict)
    fallback_used: bool = False
    fallback_reason: str | None = None
    timings_seconds: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _honest_labelling(self) -> Self:
        if self.mode is ProcessingMode.RULE_BASED and self.model_name:
            raise ValueError("Rule-based processing must not report a model name.")
        if self.fallback_used:
            if not self.fallback_reason:
                raise ValueError("fallback_used requires a fallback_reason.")
            if self.requested_mode is None or self.requested_mode == self.mode:
                raise ValueError(
                    "fallback_used requires requested_mode to differ from the mode actually used."
                )
        return self

    @property
    def label(self) -> str:
        return self.mode.label

    @property
    def is_ai_generated(self) -> bool:
        return self.mode.is_generative_ai

    @property
    def banner_text(self) -> str:
        if self.fallback_used:
            return (
                f"{self.mode.label}. A fallback was used because: {self.fallback_reason} "
                "These results are not AI-generated."
            )
        if self.mode.is_generative_ai:
            model = f" ({self.model_name})" if self.model_name else ""
            return f"{self.mode.label}{model}."
        return f"{self.mode.label}. These results are not AI-generated."


class AssessmentResult(HireLensModel):
    """Complete output of one resume-versus-job-description assessment."""

    candidate_label: NonEmptyStr = "Candidate"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    processing: ProcessingInfo
    resume_profile: ResumeProfile
    job_requirement: JobRequirement
    evidence_matches: list[EvidenceMatch] = Field(default_factory=list)
    score_card: ScoreCard
    recommendation: Recommendation
    interview_questions: list[InterviewQuestion] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    disclaimer: NonEmptyStr = DECISION_SUPPORT_DISCLAIMER

    @model_validator(mode="after")
    def _cross_references(self) -> Self:
        evidence_ids = [m.id for m in self.evidence_matches]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Evidence match ids must be unique.")
        known_evidence = set(evidence_ids)
        known_requirements = {r.id for r in self.job_requirement.requirements}

        for match in self.evidence_matches:
            if match.requirement_id not in known_requirements:
                raise ValueError(
                    f"Evidence match '{match.id}' refers to unknown requirement '{match.requirement_id}'."
                )
        for component in self.score_card.components:
            unknown = set(component.evidence_ids) - known_evidence
            if unknown:
                raise ValueError(
                    f"Component '{component.component.value}' cites unknown evidence: "
                    f"{', '.join(sorted(unknown))}."
                )
        for question in self.interview_questions:
            if question.linked_evidence_id and question.linked_evidence_id not in known_evidence:
                raise ValueError(
                    f"Interview question links to unknown evidence '{question.linked_evidence_id}'."
                )
        return self