"""Local embedding provider (``ProcessingMode.LOCAL_EMBEDDING``).

Only evidence matching uses the embedding model. Resume extraction and job description
analysis reuse the rule-based engines, and ``stage_mode`` reports that honestly, so
results never claim more than was done. The embedding model measures similarity of
meaning. It is not generative AI.

The optional ``sentence-transformers`` package is checked lazily: the application
starts without it, and selecting this provider without it falls back to the labelled
rule-based provider with a clear reason.
"""

from hirelens.config import AppSettings, EmbeddingSettings
from hirelens.core.embedding_matcher import (
    DEFAULT_THRESHOLDS,
    EmbeddingThresholds,
    match_requirements_semantic,
)
from hirelens.enums import PipelineStage, ProcessingMode
from hirelens.providers.base import AnalysisProvider
from hirelens.providers.embedding_encoder import (
    SentenceTransformerEncoder,
    TextEncoder,
    require_sentence_transformers,
)
from hirelens.providers.rule_based import RuleBasedProvider
from hirelens.schemas import (
    DocumentText,
    EvidenceMatch,
    JobRequirement,
    ProviderDescriptor,
    ResumeProfile,
)


class LocalEmbeddingProvider(AnalysisProvider):
    """Semantic evidence matching with a local Sentence Transformers model."""

    def __init__(
        self,
        settings: EmbeddingSettings | None = None,
        *,
        encoder: TextEncoder | None = None,
        rule_provider: RuleBasedProvider | None = None,
        thresholds: EmbeddingThresholds = DEFAULT_THRESHOLDS,
    ) -> None:
        settings = settings or EmbeddingSettings()
        self._injected = encoder is not None
        self._encoder: TextEncoder = encoder or SentenceTransformerEncoder(
            settings.model_name, settings.cache_dir
        )
        self._rules = rule_provider or RuleBasedProvider()
        self._thresholds = thresholds

    @classmethod
    def from_app_settings(cls, settings: AppSettings) -> "LocalEmbeddingProvider":
        return cls(settings.embedding)

    @property
    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(
            mode=ProcessingMode.LOCAL_EMBEDDING,
            display_name="Local embedding provider",
            model_name=self._encoder.model_name,
            requires_network=False,
            requires_credentials=False,
            is_generative=False,
            supports_semantic_matching=True,
        )

    def stage_mode(self, stage: PipelineStage) -> ProcessingMode:
        if stage is PipelineStage.EVIDENCE_MATCHING:
            return ProcessingMode.LOCAL_EMBEDDING
        return ProcessingMode.RULE_BASED

    def check_available(self) -> None:
        """Cheap check: the package is installed and the rule-based engines exist.

        The model itself is loaded on first use. A failure at that point raises a
        provider error and the pipeline falls back to rule-based matching.
        """
        if not self._injected:
            require_sentence_transformers()
        self._rules.check_available()

    def extract_resume(self, document: DocumentText) -> ResumeProfile:
        return self._rules.extract_resume(document)

    def analyze_job(self, document: DocumentText) -> JobRequirement:
        return self._rules.analyze_job(document)

    def match_evidence(
        self,
        job: JobRequirement,
        resume: ResumeProfile,
        resume_document: DocumentText,
    ) -> list[EvidenceMatch]:
        return match_requirements_semantic(
            job, resume, resume_document, self._encoder, self._thresholds
        )