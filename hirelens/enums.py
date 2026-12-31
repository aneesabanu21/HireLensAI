"""Shared enumerations used across HireLens AI.

This module has no dependencies on other HireLens modules, which lets both
``hirelens.config`` and ``hirelens.schemas`` import it without circular imports.
"""

from enum import StrEnum


class ProcessingMode(StrEnum):
    """Which kind of analysis produced a result.

    The same enum selects a provider in configuration and labels results, so a
    result can never claim a different origin than the provider that made it.
    """

    RULE_BASED = "rule_based"
    LOCAL_EMBEDDING = "local_embedding"
    THINKBRIDGE_AI = "thinkbridge_ai"

    @property
    def label(self) -> str:
        """Human-readable label that is safe to show in the UI and reports."""
        return _PROCESSING_MODE_LABELS[self]

    @property
    def is_generative_ai(self) -> bool:
        """True only when a generative AI model produced the analysis."""
        return self is ProcessingMode.THINKBRIDGE_AI


_PROCESSING_MODE_LABELS: dict[ProcessingMode, str] = {
    ProcessingMode.RULE_BASED: "Rule-based fallback (no AI model used)",
    ProcessingMode.LOCAL_EMBEDDING: "Local embedding model (semantic similarity, not generative AI)",
    ProcessingMode.THINKBRIDGE_AI: "Thinkbridge AI model",
}


class DocumentSource(StrEnum):
    """Where a document's text came from."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    PASTED = "pasted"


class PipelineStage(StrEnum):
    """Pipeline stages. A provider may be involved in some; others are deterministic."""

    RESUME_EXTRACTION = "resume_extraction"
    JD_ANALYSIS = "jd_analysis"
    EVIDENCE_MATCHING = "evidence_matching"
    SCORING = "scoring"  # always deterministic Python
    DECISION = "decision"  # always deterministic Python
    INTERVIEW_GUIDANCE = "interview_guidance"


class ResumeSection(StrEnum):
    """Resume sections used to tag where evidence was found."""

    SUMMARY = "summary"
    SKILLS = "skills"
    EXPERIENCE = "experience"
    EDUCATION = "education"
    PROJECTS = "projects"
    CERTIFICATIONS = "certifications"
    ACHIEVEMENTS = "achievements"
    OTHER = "other"
    UNKNOWN = "unknown"


class RequirementCategory(StrEnum):
    """How a job requirement is classified."""

    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"
    CONSTRAINT = "constraint"  # practical constraints (location, schedule, licence...)
    RESPONSIBILITY = "responsibility"


class SeniorityLevel(StrEnum):
    """Seniority stated or implied by a job description."""

    ENTRY = "entry"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    EXECUTIVE = "executive"
    UNSPECIFIED = "unspecified"


class EvidenceClass(StrEnum):
    """How well a resume supports one job requirement.

    ``NOT_FOUND`` means *not evidenced in the document*. It is never proof that
    the candidate lacks the ability.
    """

    DEMONSTRATED = "demonstrated"
    PARTIALLY_DEMONSTRATED = "partially_demonstrated"
    UNCERTAIN = "uncertain"
    LISTED_WITHOUT_EVIDENCE = "listed_without_evidence"
    NOT_FOUND = "not_found"

    @property
    def label(self) -> str:
        return _EVIDENCE_LABELS[self]


_EVIDENCE_LABELS: dict[EvidenceClass, str] = {
    EvidenceClass.DEMONSTRATED: "Demonstrated",
    EvidenceClass.PARTIALLY_DEMONSTRATED: "Partially demonstrated",
    EvidenceClass.UNCERTAIN: "Uncertain",
    EvidenceClass.LISTED_WITHOUT_EVIDENCE: "Listed without supporting evidence",
    EvidenceClass.NOT_FOUND: "Not evidenced in resume",
}


class ScoreComponent(StrEnum):
    """The six mandatory scoring dimensions."""

    MUST_HAVE_SKILLS = "must_have_skills"
    RELEVANT_EXPERIENCE = "relevant_experience"
    DOMAIN_FIT = "domain_fit"
    EVIDENCE_OF_IMPACT = "evidence_of_impact"
    NICE_TO_HAVE_SKILLS = "nice_to_have_skills"
    STABILITY_CONSTRAINTS = "stability_constraints"

    @property
    def label(self) -> str:
        return _COMPONENT_LABELS[self]


_COMPONENT_LABELS: dict[ScoreComponent, str] = {
    ScoreComponent.MUST_HAVE_SKILLS: "Must-have skills",
    ScoreComponent.RELEVANT_EXPERIENCE: "Relevant experience",
    ScoreComponent.DOMAIN_FIT: "Domain / problem fit",
    ScoreComponent.EVIDENCE_OF_IMPACT: "Evidence of impact",
    ScoreComponent.NICE_TO_HAVE_SKILLS: "Nice-to-have skills",
    ScoreComponent.STABILITY_CONSTRAINTS: "Stability / practical constraints",
}


class RecommendationLabel(StrEnum):
    """The four recruiter recommendations required by the brief."""

    SHORTLIST = "SHORTLIST"
    HUMAN_REVIEW = "HUMAN REVIEW"
    HOLD = "HOLD"
    REJECT = "REJECT"


class QuestionPurpose(StrEnum):
    """Why an interview question is being asked."""

    MISSING_EVIDENCE = "missing_evidence"
    VERIFY_CLAIM = "verify_claim"
    CLARIFY_INCONSISTENCY = "clarify_inconsistency"
    PROBE_DEPTH = "probe_depth"