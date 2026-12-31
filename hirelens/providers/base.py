"""The interface every analysis provider implements.

Three providers share this interface and the schemas in ``hirelens.schemas``:

* rule-based fallback          (``ProcessingMode.RULE_BASED``)
* local embedding matching     (``ProcessingMode.LOCAL_EMBEDDING``)
* Thinkbridge AI model         (``ProcessingMode.THINKBRIDGE_AI``)

A provider only *extracts and classifies*. Scoring and the recruiter decision are
deterministic Python elsewhere, so a provider can never change the weights, the
recommendation gates or the fairness rules.

Contract for implementers
-------------------------
* Inputs are already redacted by the pipeline (names, contact details and similar are
  replaced by ``[REDACTED-...]`` markers). Providers must not try to recover them.
* The pipeline, not the provider, stamps ``redaction_applied`` and
  ``redacted_categories`` onto the returned ``ResumeProfile``.
* Output must validate against the shared schemas. A provider must never invent
  evidence: quoted snippets must come from the resume text.
* Provider problems are reported by raising a ``ProviderError`` subclass. Those
  errors let the pipeline switch to the clearly labelled rule-based fallback.
"""

from abc import ABC, abstractmethod

from hirelens.enums import PipelineStage, ProcessingMode
from hirelens.schemas import (
    DocumentText,
    EvidenceMatch,
    JobRequirement,
    ProviderDescriptor,
    ResumeProfile,
)


class AnalysisProvider(ABC):
    """Common interface for resume extraction, JD analysis and evidence matching."""

    @property
    @abstractmethod
    def descriptor(self) -> ProviderDescriptor:
        """Static description of the provider (mode, needs, capabilities)."""

    @property
    def mode(self) -> ProcessingMode:
        return self.descriptor.mode

    @property
    def display_name(self) -> str:
        return self.descriptor.display_name

    @property
    def model_name(self) -> str | None:
        return self.descriptor.model_name

    def stage_mode(self, stage: PipelineStage) -> ProcessingMode:
        """How this provider actually processes ``stage``.

        Defaults to the provider's own mode. A provider that reuses rule-based logic
        for some stages overrides this so each stage is labelled truthfully.
        """
        return self.mode

    def check_available(self) -> None:
        """Raise a ``ProviderError`` subclass if the provider cannot run right now.

        The default implementation assumes the provider is always available. Providers
        with optional dependencies, credentials or a network service override this.
        It must be cheap and must not send resume or job description content anywhere.
        """

    @abstractmethod
    def extract_resume(self, document: DocumentText) -> ResumeProfile:
        """Stage 1: build a structured, anonymised profile from resume text."""

    @abstractmethod
    def analyze_job(self, document: DocumentText) -> JobRequirement:
        """Stage 2: turn a job description into structured requirements."""

    @abstractmethod
    def match_evidence(
        self,
        job: JobRequirement,
        resume: ResumeProfile,
        resume_document: DocumentText,
    ) -> list[EvidenceMatch]:
        """Stage 3a: classify how the resume supports each job requirement.

        ``resume_document`` is the (redacted) resume text that snippets must be quoted
        from. The pipeline verifies snippets against it and checks that every
        requirement received an assessment (see ``json_validation``).
        """

    def __repr__(self) -> str:
        return f"<{type(self).__name__} mode={self.mode.value}>"