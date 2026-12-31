"""Tests for hirelens.config."""

import pytest

from hirelens import config
from hirelens.enums import EvidenceClass, ProcessingMode, ScoreComponent
from hirelens.errors import ConfigurationError


# --- Mandatory weights ----------------------------------------------------------


def test_scoring_weights_match_assignment_exactly():
    assert dict(config.SCORING_WEIGHTS) == {
        ScoreComponent.MUST_HAVE_SKILLS: 30.0,
        ScoreComponent.RELEVANT_EXPERIENCE: 25.0,
        ScoreComponent.DOMAIN_FIT: 15.0,
        ScoreComponent.EVIDENCE_OF_IMPACT: 15.0,
        ScoreComponent.NICE_TO_HAVE_SKILLS: 10.0,
        ScoreComponent.STABILITY_CONSTRAINTS: 5.0,
    }


def test_scoring_weights_sum_to_100():
    assert sum(config.SCORING_WEIGHTS.values()) == 100.0


def test_scoring_weights_are_read_only():
    with pytest.raises(TypeError):
        config.SCORING_WEIGHTS[ScoreComponent.DOMAIN_FIT] = 99.0  # type: ignore[index]


def test_weight_validation_rejects_bad_total():
    bad = {c: 10.0 for c in ScoreComponent}
    with pytest.raises(ConfigurationError):
        config._validate_weights(bad)


def test_weight_validation_rejects_missing_component():
    partial = {ScoreComponent.MUST_HAVE_SKILLS: 100.0}
    with pytest.raises(ConfigurationError):
        config._validate_weights(partial)


# --- Evidence credits ---------------------------------------------------------


def test_every_evidence_class_has_a_credit():
    assert set(config.EVIDENCE_CREDITS) == set(EvidenceClass)


def test_evidence_credits_are_ordered_sensibly():
    credits = config.EVIDENCE_CREDITS
    assert credits[EvidenceClass.DEMONSTRATED] == 1.0
    assert credits[EvidenceClass.NOT_FOUND] == 0.0
    # Directly demonstrated work must earn more than an isolated keyword.
    assert credits[EvidenceClass.DEMONSTRATED] > credits[EvidenceClass.PARTIALLY_DEMONSTRATED]
    assert credits[EvidenceClass.PARTIALLY_DEMONSTRATED] > credits[EvidenceClass.UNCERTAIN]
    assert credits[EvidenceClass.UNCERTAIN] > credits[EvidenceClass.LISTED_WITHOUT_EVIDENCE]
    assert credits[EvidenceClass.LISTED_WITHOUT_EVIDENCE] > credits[EvidenceClass.NOT_FOUND]


# --- Thresholds and limits ----------------------------------------------------


def test_default_thresholds_are_valid():
    thresholds = config.DECISION_THRESHOLDS
    assert 0 <= thresholds.shortlist_min_total <= 100
    assert 0 <= thresholds.shortlist_min_must_have_coverage <= 1


def test_threshold_validation():
    with pytest.raises(ConfigurationError):
        config.DecisionThresholds(shortlist_min_total=150.0)
    with pytest.raises(ConfigurationError):
        config.DecisionThresholds(reject_min_confidence=1.5)
    with pytest.raises(ConfigurationError):
        config.DecisionThresholds(review_boundary_margin=-1.0)


def test_input_limits():
    limits = config.INPUT_LIMITS
    assert limits.supported_extensions == (".pdf", ".docx", ".txt")
    assert limits.max_file_size_bytes == limits.max_file_size_mb * 1024 * 1024


# --- Settings loading ---------------------------------------------------------


def test_defaults_with_empty_environment():
    settings = config.load_settings({})
    assert settings.provider is ProcessingMode.RULE_BASED
    assert settings.allow_fallback is True
    assert settings.log_level == "INFO"
    assert settings.thinkbridge.endpoint is None
    assert settings.thinkbridge.api_key is None
    assert settings.thinkbridge.model_name is None
    assert settings.embedding.model_name == config.DEFAULT_EMBEDDING_MODEL


def test_no_default_thinkbridge_endpoint_is_assumed():
    settings = config.load_settings({})
    assert settings.thinkbridge_configured is False
    assert settings.missing_thinkbridge_settings() == [
        config.ENV_TB_ENDPOINT,
        config.ENV_TB_API_KEY,
    ]


def test_blank_values_are_treated_as_unset():
    settings = config.load_settings(
        {config.ENV_TB_ENDPOINT: "   ", config.ENV_TB_API_KEY: "", config.ENV_TB_MODEL: ""}
    )
    assert settings.thinkbridge.endpoint is None
    assert settings.thinkbridge.api_key is None
    assert settings.thinkbridge.model_name is None


def test_full_thinkbridge_configuration():
    settings = config.load_settings(
        {
            config.ENV_PROVIDER: "thinkbridge_ai",
            config.ENV_TB_ENDPOINT: "https://example.invalid/service",
            config.ENV_TB_API_KEY: "dummy-test-value",
            config.ENV_TB_MODEL: "some-model",
            config.ENV_TB_TIMEOUT: "12.5",
            config.ENV_TB_RETRIES: "2",
        }
    )
    assert settings.provider is ProcessingMode.THINKBRIDGE_AI
    assert settings.thinkbridge_configured is True
    assert settings.thinkbridge.timeout_seconds == 12.5
    assert settings.thinkbridge.max_retries == 2
    assert settings.thinkbridge.api_key.get_secret_value() == "dummy-test-value"


def test_api_key_never_appears_in_repr_or_dump():
    settings = config.load_settings({config.ENV_TB_API_KEY: "dummy-test-value"})
    assert "dummy-test-value" not in repr(settings)
    assert "dummy-test-value" not in str(settings)
    assert "dummy-test-value" not in settings.model_dump_json()


@pytest.mark.parametrize("value", ["rule_based", "RULE_BASED", " local_embedding ", "thinkbridge_ai"])
def test_all_three_providers_can_be_selected(value):
    settings = config.load_settings({config.ENV_PROVIDER: value})
    assert settings.provider is ProcessingMode(value.strip().lower())


def test_embedding_settings_loaded():
    settings = config.load_settings(
        {config.ENV_EMB_MODEL: "my/custom-model", config.ENV_EMB_CACHE: "/tmp/cache"}
    )
    assert settings.embedding.model_name == "my/custom-model"
    assert settings.embedding.cache_dir == "/tmp/cache"


@pytest.mark.parametrize(
    "env",
    [
        {config.ENV_PROVIDER: "gpt"},
        {config.ENV_ALLOW_FALLBACK: "maybe"},
        {config.ENV_LOG_LEVEL: "LOUD"},
        {config.ENV_TB_ENDPOINT: "ftp://example.invalid"},
        {config.ENV_TB_TIMEOUT: "abc"},
        {config.ENV_TB_TIMEOUT: "0"},
        {config.ENV_TB_TIMEOUT: "9999"},
        {config.ENV_TB_RETRIES: "x"},
        {config.ENV_TB_RETRIES: "99"},
    ],
)
def test_invalid_values_raise_configuration_error(env):
    with pytest.raises(ConfigurationError):
        config.load_settings(env)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("1", True), ("YES", True), ("false", False), ("0", False), ("off", False)],
)
def test_allow_fallback_parsing(raw, expected):
    assert config.load_settings({config.ENV_ALLOW_FALLBACK: raw}).allow_fallback is expected


def test_explicit_env_does_not_read_process_environment(monkeypatch):
    monkeypatch.setenv(config.ENV_PROVIDER, "thinkbridge_ai")
    assert config.load_settings({}).provider is ProcessingMode.RULE_BASED


def test_process_environment_is_used_when_no_mapping_given(monkeypatch):
    monkeypatch.setenv(config.ENV_PROVIDER, "local_embedding")
    settings = config.load_settings(use_dotenv=False)
    assert settings.provider is ProcessingMode.LOCAL_EMBEDDING