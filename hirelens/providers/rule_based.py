"""Rule-based provider: the always-available, clearly labelled fallback.

It is deterministic, needs no network, credentials or optional packages, and is never
described as AI-generated.

The provider is an adapter. The actual rule-based logic lives in three engine modules:

* ``hirelens.core.resume_extractor.extract_resume_profile(document)``
* ``hirelens.core.jd_analyzer.analyze_job_description(document)``
* ``hirelens.core.evidence_matcher.match_requirements(job, resume, resume_document)``

Engines are located lazily, and can be injected (``RuleBasedEngines``) for tests or for
providers that reuse the rule-based stages, such as the local embedding provider, which
replaces only the matching engine. An engine that is not installed raises
``ProviderUnavailableError`` instead of returning made-up results.
"""

import importlib
from collections.abc import Callable
from dataclasses import dataclass

from hirelens.enums import ProcessingMode
from hirelens.errors import ProviderUnavailableError
from hirelens.providers.base import AnalysisProvider
from hirelens.schemas import (
    DocumentText,
    EvidenceMatch,
    JobRequirement,
    ProviderDescriptor,
    ResumeProfile,
)

ResumeEngine = Callable[[DocumentText], ResumeProfile]
JobEngine = Callable[[DocumentText], JobRequirement]
MatchEngine = Callable[[JobRequirement, ResumeProfile, DocumentText], list[EvidenceMatch]]

_RESUME_ENGINE = ("hirelens.core.resume_extractor", "extract_resume_profile", "resume extractor")
_JOB_ENGINE = ("hirelens.core.jd_analyzer", "analyze_job_description", "job description analyzer")
_MATCH_ENGINE = ("hirelens.core.evidence_matcher", "match_requirements", "evidence matcher")


@dataclass(frozen=True)
class RuleBasedEngines:
    """Optional overrides for the three rule-based stage functions."""

    extract_resume: ResumeEngine | None = None
    analyze_job: JobEngine | None = None
    match_evidence: MatchEngine | None = None


def _load_engine(spec: tuple[str, str, str]) -> Callable:
    module_name, function_name, label = spec
    unavailable = ProviderUnavailableError(
        f"The rule-based {label} is not installed in this build.",
        hint="Update the application files and try again.",
    )
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or (exc.name and module_name.startswith(f"{exc.name}.")):
            raise unavailable from exc
        raise
    engine = getattr(module, function_name, None)
    if not callable(engine):
        raise unavailable
    return engine


class RuleBasedProvider(AnalysisProvider):
    """Deterministic fallback provider."""

    DESCRIPTOR = ProviderDescriptor(
        mode=ProcessingMode.RULE_BASED,
        display_name="Rule-based provider",
        model_name=None,
        requires_network=False,
        requires_credentials=False,
        is_generative=False,
        supports_semantic_matching=False,
    )

    def __init__(self, engines: RuleBasedEngines | None = None) -> None:
        self._engines = engines or RuleBasedEngines()

    @property
    def descriptor(self) -> ProviderDescriptor:
        return self.DESCRIPTOR

    def _resume_engine(self) -> ResumeEngine:
        return self._engines.extract_resume or _load_engine(_RESUME_ENGINE)

    def _job_engine(self) -> JobEngine:
        return self._engines.analyze_job or _load_engine(_JOB_ENGINE)

    def _match_engine(self) -> MatchEngine:
        return self._engines.match_evidence or _load_engine(_MATCH_ENGINE)

    def check_available(self) -> None:
        self._resume_engine()
        self._job_engine()
        self._match_engine()

    def extract_resume(self, document: DocumentText) -> ResumeProfile:
        return self._resume_engine()(document)

    def analyze_job(self, document: DocumentText) -> JobRequirement:
        return self._job_engine()(document)

    def match_evidence(
        self,
        job: JobRequirement,
        resume: ResumeProfile,
        resume_document: DocumentText,
    ) -> list[EvidenceMatch]:
        return self._match_engine()(job, resume, resume_document)