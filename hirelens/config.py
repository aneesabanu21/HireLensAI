"""Central configuration for HireLens AI.

Everything tunable lives here: the mandatory scoring weights, evidence credits,
decision thresholds, input limits and provider settings loaded from environment
variables.

Nothing in this module assumes anything about the Thinkbridge endpoint beyond
what the person configures: no default endpoint, no default model name and no
authentication scheme are defined. Credentials are held as ``SecretStr`` so they
do not appear in ``repr`` output or logs.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr

from hirelens.enums import EvidenceClass, ProcessingMode, ScoreComponent
from hirelens.errors import ConfigurationError

APP_NAME: Final[str] = "HireLens AI"

DECISION_SUPPORT_DISCLAIMER: Final[str] = (
    "HireLens AI is a decision-support tool. It highlights evidence found in the "
    "documents provided and does not verify claims. Missing evidence is not proof "
    "that a candidate lacks an ability. Final hiring decisions must be made by humans."
)

# --- Mandatory scoring weights (Thinkbridge Assignment 2) ----------------------

SCORING_WEIGHTS: Final[Mapping[ScoreComponent, float]] = MappingProxyType(
    {
        ScoreComponent.MUST_HAVE_SKILLS: 30.0,
        ScoreComponent.RELEVANT_EXPERIENCE: 25.0,
        ScoreComponent.DOMAIN_FIT: 15.0,
        ScoreComponent.EVIDENCE_OF_IMPACT: 15.0,
        ScoreComponent.NICE_TO_HAVE_SKILLS: 10.0,
        ScoreComponent.STABILITY_CONSTRAINTS: 5.0,
    }
)


def _validate_weights(weights: Mapping[ScoreComponent, float]) -> None:
    missing = set(ScoreComponent) - set(weights)
    if missing:
        names = ", ".join(sorted(c.value for c in missing))
        raise ConfigurationError(f"Scoring weights are missing components: {names}.")
    total = round(sum(weights.values()), 6)
    if total != 100.0:
        raise ConfigurationError(f"Scoring weights must sum to 100, got {total}.")


_validate_weights(SCORING_WEIGHTS)

# --- Evidence credit (share of a requirement's value earned per evidence class) --

EVIDENCE_CREDITS: Final[Mapping[EvidenceClass, float]] = MappingProxyType(
    {
        EvidenceClass.DEMONSTRATED: 1.0,
        EvidenceClass.PARTIALLY_DEMONSTRATED: 0.5,
        EvidenceClass.UNCERTAIN: 0.25,
        # A skill that only appears in a skills list earns very little, however
        # often it is repeated. This is the core keyword-stuffing defence.
        EvidenceClass.LISTED_WITHOUT_EVIDENCE: 0.15,
        EvidenceClass.NOT_FOUND: 0.0,
    }
)

# --- Decision thresholds ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DecisionThresholds:
    """Initial, documented defaults for recommendation gates.

    These are starting values. They are calibrated against the multi-profession
    test fixtures in Phase 7 and documented in the README. The total score is
    only ever a supporting signal; gates decide the recommendation.
    """

    shortlist_min_total: float = 70.0
    shortlist_min_must_have_coverage: float = 0.70
    review_boundary_margin: float = 5.0
    min_document_quality: float = 0.40
    min_extraction_confidence: float = 0.50
    reject_min_confidence: float = 0.70
    nice_to_have_gate_coverage: float = 0.50
    nice_to_have_gate_factor: float = 0.50

    def __post_init__(self) -> None:
        if not 0.0 <= self.shortlist_min_total <= 100.0:
            raise ConfigurationError("shortlist_min_total must be between 0 and 100.")
        if self.review_boundary_margin < 0:
            raise ConfigurationError("review_boundary_margin must not be negative.")
        for name in (
            "shortlist_min_must_have_coverage",
            "min_document_quality",
            "min_extraction_confidence",
            "reject_min_confidence",
            "nice_to_have_gate_coverage",
            "nice_to_have_gate_factor",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ConfigurationError(f"{name} must be between 0 and 1.")


DECISION_THRESHOLDS: Final[DecisionThresholds] = DecisionThresholds()

# --- Input limits -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InputLimits:
    """Validation limits for user-supplied documents."""

    min_resume_chars: int = 150
    min_jd_chars: int = 100
    max_file_size_mb: int = 10
    supported_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt")

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


INPUT_LIMITS: Final[InputLimits] = InputLimits()

# --- Environment variable names -------------------------------------------------

ENV_PROVIDER: Final[str] = "HIRELENS_PROVIDER"
ENV_ALLOW_FALLBACK: Final[str] = "HIRELENS_ALLOW_FALLBACK"
ENV_LOG_LEVEL: Final[str] = "HIRELENS_LOG_LEVEL"
ENV_TB_ENDPOINT: Final[str] = "HIRELENS_THINKBRIDGE_ENDPOINT"
ENV_TB_API_KEY: Final[str] = "HIRELENS_THINKBRIDGE_API_KEY"
ENV_TB_MODEL: Final[str] = "HIRELENS_THINKBRIDGE_MODEL"
ENV_TB_TIMEOUT: Final[str] = "HIRELENS_THINKBRIDGE_TIMEOUT_SECONDS"
ENV_TB_RETRIES: Final[str] = "HIRELENS_THINKBRIDGE_MAX_RETRIES"
ENV_EMB_MODEL: Final[str] = "HIRELENS_EMBEDDING_MODEL"
ENV_EMB_CACHE: Final[str] = "HIRELENS_EMBEDDING_CACHE_DIR"

DEFAULT_EMBEDDING_MODEL: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"
_VALID_LOG_LEVELS: Final[frozenset[str]] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)

# --- Settings models ------------------------------------------------------------


class ThinkbridgeSettings(BaseModel):
    """Thinkbridge AI connection settings. All values come from the environment.

    No default endpoint, model name or authentication scheme is assumed. How the
    credential is sent to the service is decided when the provider is built, after
    the request format has been confirmed.
    """

    model_config = ConfigDict(frozen=True)

    endpoint: str | None = None
    api_key: SecretStr | None = None
    model_name: str | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 1


class EmbeddingSettings(BaseModel):
    """Settings for the optional local Sentence Transformers provider."""

    model_config = ConfigDict(frozen=True)

    model_name: str = DEFAULT_EMBEDDING_MODEL
    cache_dir: str | None = None


class AppSettings(BaseModel):
    """All runtime settings, built from environment variables."""

    model_config = ConfigDict(frozen=True)

    provider: ProcessingMode = ProcessingMode.RULE_BASED
    allow_fallback: bool = True
    log_level: str = "INFO"
    thinkbridge: ThinkbridgeSettings = ThinkbridgeSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()

    @property
    def thinkbridge_configured(self) -> bool:
        """True when the minimum Thinkbridge settings (endpoint and credential) exist."""
        return not self.missing_thinkbridge_settings()

    def missing_thinkbridge_settings(self) -> list[str]:
        """Names of required Thinkbridge environment variables that are not set."""
        missing: list[str] = []
        if not self.thinkbridge.endpoint:
            missing.append(ENV_TB_ENDPOINT)
        if self.thinkbridge.api_key is None:
            missing.append(ENV_TB_API_KEY)
        return missing


# --- Loading ------------------------------------------------------------------


def _get(env: Mapping[str, str], name: str) -> str | None:
    raw = env.get(name)
    if raw is None:
        return None
    value = raw.strip()
    return value or None


def _parse_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _get(env, name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be true or false.", details=f"Got: {raw!r}")


def _parse_float(env: Mapping[str, str], name: str, default: float, low: float, high: float) -> float:
    raw = _get(env, name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.", details=f"Got: {raw!r}") from exc
    if not low < value <= high:
        raise ConfigurationError(f"{name} must be greater than {low} and at most {high}.")
    return value


def _parse_int(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = _get(env, name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a whole number.", details=f"Got: {raw!r}") from exc
    if not low <= value <= high:
        raise ConfigurationError(f"{name} must be between {low} and {high}.")
    return value


def _parse_provider(env: Mapping[str, str]) -> ProcessingMode:
    raw = _get(env, ENV_PROVIDER)
    if raw is None:
        return ProcessingMode.RULE_BASED
    try:
        return ProcessingMode(raw.lower())
    except ValueError as exc:
        options = ", ".join(mode.value for mode in ProcessingMode)
        raise ConfigurationError(
            f"{ENV_PROVIDER} must be one of: {options}.", details=f"Got: {raw!r}"
        ) from exc


def load_settings(
    env: Mapping[str, str] | None = None, *, use_dotenv: bool = True
) -> AppSettings:
    """Build :class:`AppSettings` from environment variables.

    Args:
        env: Mapping to read from. When ``None``, ``os.environ`` is used (after
            loading a local ``.env`` file if ``use_dotenv`` is true). Passing an
            explicit mapping never touches the real environment or ``.env``.
        use_dotenv: Whether to load ``.env`` when ``env`` is ``None``.

    Raises:
        ConfigurationError: If a value is malformed.
    """
    if env is None:
        if use_dotenv:
            load_dotenv(override=False)
        env = os.environ

    log_level = (_get(env, ENV_LOG_LEVEL) or "INFO").upper()
    if log_level not in _VALID_LOG_LEVELS:
        raise ConfigurationError(
            f"{ENV_LOG_LEVEL} must be one of: {', '.join(sorted(_VALID_LOG_LEVELS))}."
        )

    endpoint = _get(env, ENV_TB_ENDPOINT)
    if endpoint is not None and not endpoint.lower().startswith(("https://", "http://")):
        raise ConfigurationError(f"{ENV_TB_ENDPOINT} must start with https:// or http://.")

    api_key = _get(env, ENV_TB_API_KEY)

    return AppSettings(
        provider=_parse_provider(env),
        allow_fallback=_parse_bool(env, ENV_ALLOW_FALLBACK, True),
        log_level=log_level,
        thinkbridge=ThinkbridgeSettings(
            endpoint=endpoint,
            api_key=SecretStr(api_key) if api_key else None,
            model_name=_get(env, ENV_TB_MODEL),
            timeout_seconds=_parse_float(env, ENV_TB_TIMEOUT, 30.0, 0.0, 300.0),
            max_retries=_parse_int(env, ENV_TB_RETRIES, 1, 0, 5),
        ),
        embedding=EmbeddingSettings(
            model_name=_get(env, ENV_EMB_MODEL) or DEFAULT_EMBEDDING_MODEL,
            cache_dir=_get(env, ENV_EMB_CACHE),
        ),
    )