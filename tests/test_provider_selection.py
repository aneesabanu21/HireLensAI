import pytest

from hirelens.config import load_settings
from hirelens.enums import DocumentSource, PipelineStage, ProcessingMode
from hirelens.errors import (
    ConfigurationError,
    MalformedModelOutputError,
    MissingCredentialsError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnreadableDocumentError,
)
from hirelens.providers import (
    ProviderRegistry,
    RuleBasedEngines,
    RuleBasedProvider,
    build_default_registry,
    build_processing_info,
    run_with_fallback,
    select_provider,
)
from hirelens.providers.base import AnalysisProvider
from hirelens.schemas import DocumentText, ProviderDescriptor
from tests.factories import build_evidence_matches, build_job_requirement, build_resume_profile

DOC = DocumentText(text="Resume text.", source_type=DocumentSource.PASTED)


class FakeAIProvider(AnalysisProvider):
    """Stand-in for the Thinkbridge provider; behaviour is scripted per test."""

    def __init__(self, *, available_error=None, call_error=None):
        self.available_error = available_error
        self.call_error = call_error

    @property
    def descriptor(self):
        return ProviderDescriptor(
            mode=ProcessingMode.THINKBRIDGE_AI,
            display_name="Fake AI",
            model_name="fake-model-1",
            requires_network=True,
            requires_credentials=True,
            is_generative=True,
            supports_semantic_matching=True,
        )

    def check_available(self):
        if self.available_error:
            raise self.available_error

    def _maybe_fail(self):
        if self.call_error:
            raise self.call_error

    def extract_resume(self, document):
        self._maybe_fail()
        return build_resume_profile(candidate_label="from-ai")

    def analyze_job(self, document):
        self._maybe_fail()
        return build_job_requirement()

    def match_evidence(self, job, resume, resume_document):
        self._maybe_fail()
        return build_evidence_matches()


def _rule_based_with_engines():
    engines = RuleBasedEngines(
        extract_resume=lambda d: build_resume_profile(candidate_label="from-rules"),
        analyze_job=lambda d: build_job_requirement(),
        match_evidence=lambda j, r, d: build_evidence_matches(),
    )
    return RuleBasedProvider(engines)


def _registry(ai: FakeAIProvider | None = None, *, rule_based_available=True) -> ProviderRegistry:
    registry = ProviderRegistry()
    def rule_based_factory(settings):
        if not rule_based_available:
            raise ProviderUnavailableError("Rule-based engines are not installed.")
        return _rule_based_with_engines()

    registry.register(ProcessingMode.RULE_BASED, rule_based_factory)
    if ai is not None:
        registry.register(ProcessingMode.THINKBRIDGE_AI, lambda s: ai)
    return registry


def _settings(**env):
    return load_settings(env={f"HIRELENS_{k}": v for k, v in env.items()}, use_dotenv=False)


# --- registry ----------------------------------------------------------------------------------


def test_default_registry_has_rule_based_and_local_embedding_but_not_thinkbridge():
    registry = build_default_registry()
    assert registry.registered_modes() == [
        ProcessingMode.RULE_BASED,
        ProcessingMode.LOCAL_EMBEDDING,
    ]


def test_registering_twice_requires_replace():
    registry = _registry()
    with pytest.raises(ValueError):
        registry.register(ProcessingMode.RULE_BASED, lambda s: RuleBasedProvider())
    registry.register(ProcessingMode.RULE_BASED, lambda s: RuleBasedProvider(), replace=True)


def test_unregistered_mode_is_unavailable():
    with pytest.raises(ProviderUnavailableError) as info:
        _registry().create(ProcessingMode.LOCAL_EMBEDDING, _settings())
    assert "not available in this build" in info.value.message


def test_factory_crash_is_wrapped_without_leaking_its_message():
    registry = ProviderRegistry()

    def boom(settings):
        raise RuntimeError("api key sk-SECRET-123 rejected")

    registry.register(ProcessingMode.THINKBRIDGE_AI, boom)
    with pytest.raises(ProviderUnavailableError) as info:
        registry.create(ProcessingMode.THINKBRIDGE_AI, _settings())
    assert "SECRET" not in str(info.value) and "SECRET" not in (info.value.details or "")
    assert info.value.details == "RuntimeError"


def test_non_provider_hirelens_errors_become_provider_unavailable():
    registry = ProviderRegistry()

    def bad(settings):
        raise ConfigurationError("Bad config.", hint="Fix it.")

    registry.register(ProcessingMode.THINKBRIDGE_AI, bad)
    with pytest.raises(ProviderUnavailableError) as info:
        registry.create(ProcessingMode.THINKBRIDGE_AI, _settings())
    assert info.value.hint == "Fix it."


def test_factory_returning_wrong_mode_is_rejected():
    registry = ProviderRegistry()
    registry.register(ProcessingMode.THINKBRIDGE_AI, lambda s: RuleBasedProvider(_rule_based_with_engines()._engines))
    with pytest.raises(ProviderUnavailableError):
        registry.create(ProcessingMode.THINKBRIDGE_AI, _settings())


# --- select_provider ---------------------------------------------------------------------------


def test_default_selection_is_rule_based_without_fallback():
    selection = select_provider(_settings(), _registry())
    assert selection.active_mode is ProcessingMode.RULE_BASED
    assert selection.fallback_used is False
    assert selection.fallback_provider is None


def test_requested_ai_provider_is_used_when_available():
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(FakeAIProvider()))
    assert selection.active_mode is ProcessingMode.THINKBRIDGE_AI
    assert selection.fallback_used is False
    assert selection.fallback_provider is not None


def test_unavailable_ai_provider_falls_back_with_reason():
    ai = FakeAIProvider(available_error=MissingCredentialsError(hint="Set the key."))
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(ai))
    assert selection.active_mode is ProcessingMode.RULE_BASED
    assert selection.fallback_used is True
    assert "Credentials" in selection.fallback_reason
    assert selection.requested_mode is ProcessingMode.THINKBRIDGE_AI


def test_unregistered_requested_mode_falls_back():
    selection = select_provider(_settings(PROVIDER="local_embedding"), _registry())
    assert selection.fallback_used and selection.active_mode is ProcessingMode.RULE_BASED


def test_fallback_disabled_raises_instead():
    ai = FakeAIProvider(available_error=MissingCredentialsError())
    settings = _settings(PROVIDER="thinkbridge_ai", ALLOW_FALLBACK="false")
    with pytest.raises(MissingCredentialsError):
        select_provider(settings, _registry(ai))


def test_rule_based_failure_is_never_swallowed():
    with pytest.raises(ProviderUnavailableError):
        select_provider(_settings(), _registry(rule_based_available=False))


def test_requested_mode_overrides_settings():
    selection = select_provider(
        _settings(), _registry(FakeAIProvider()), requested_mode=ProcessingMode.THINKBRIDGE_AI
    )
    assert selection.active_mode is ProcessingMode.THINKBRIDGE_AI


# --- run_with_fallback ----------------------------------------------------------------------------


def test_successful_stage_reports_primary_provider():
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(FakeAIProvider()))
    outcome = run_with_fallback(selection, lambda p: p.extract_resume(DOC))
    assert outcome.mode is ProcessingMode.THINKBRIDGE_AI
    assert outcome.result.candidate_label == "from-ai"
    assert outcome.fallback_used is False


@pytest.mark.parametrize("error", [ProviderTimeoutError(), MalformedModelOutputError()])
def test_provider_failure_during_stage_falls_back_to_rule_based(error):
    ai = FakeAIProvider(call_error=error)
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(ai))
    outcome = run_with_fallback(selection, lambda p: p.extract_resume(DOC))
    assert outcome.mode is ProcessingMode.RULE_BASED
    assert outcome.result.candidate_label == "from-rules"
    assert outcome.fallback_used and outcome.fallback_reason


def test_non_provider_errors_propagate_without_fallback():
    ai = FakeAIProvider(call_error=UnreadableDocumentError())
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(ai))
    with pytest.raises(UnreadableDocumentError):
        run_with_fallback(selection, lambda p: p.extract_resume(DOC))


def test_failure_without_fallback_provider_propagates():
    ai = FakeAIProvider(call_error=ProviderTimeoutError())
    settings = _settings(PROVIDER="thinkbridge_ai", ALLOW_FALLBACK="false")
    selection = select_provider(settings, _registry(ai))
    with pytest.raises(ProviderTimeoutError):
        run_with_fallback(selection, lambda p: p.extract_resume(DOC))


def test_rule_based_provider_error_is_not_retried():
    selection = select_provider(_settings(), _registry())

    def fail(provider):
        raise ProviderTimeoutError()

    with pytest.raises(ProviderTimeoutError):
        run_with_fallback(selection, fail)


# --- processing info ---------------------------------------------------------------------------


def test_info_for_plain_rule_based_run():
    selection = select_provider(_settings(), _registry())
    info = build_processing_info(selection)
    assert info.mode is ProcessingMode.RULE_BASED
    assert info.fallback_used is False
    assert info.is_ai_generated is False
    assert info.model_name is None


def test_info_for_fully_ai_run_names_the_model():
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(FakeAIProvider()))
    outcome = run_with_fallback(selection, lambda p: p.extract_resume(DOC))
    info = build_processing_info(
        selection, {PipelineStage.RESUME_EXTRACTION: outcome}, {"resume_extraction": 0.5}
    )
    assert info.mode is ProcessingMode.THINKBRIDGE_AI
    assert info.model_name == "fake-model-1"
    assert info.is_ai_generated is True
    assert info.stage_modes == {PipelineStage.RESUME_EXTRACTION: ProcessingMode.THINKBRIDGE_AI}
    assert info.timings_seconds == {"resume_extraction": 0.5}


def test_info_after_startup_fallback_is_labelled_not_ai():
    ai = FakeAIProvider(available_error=MissingCredentialsError())
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(ai))
    info = build_processing_info(selection)
    assert info.mode is ProcessingMode.RULE_BASED
    assert info.fallback_used and info.requested_mode is ProcessingMode.THINKBRIDGE_AI
    assert info.is_ai_generated is False
    assert "not AI-generated" in info.banner_text


def test_mixed_run_is_never_labelled_as_ai_generated():
    ai = FakeAIProvider()
    selection = select_provider(_settings(PROVIDER="thinkbridge_ai"), _registry(ai))
    ok = run_with_fallback(selection, lambda p: p.extract_resume(DOC))
    ai.call_error = ProviderTimeoutError()
    fell_back = run_with_fallback(selection, lambda p: p.analyze_job(DOC))
    info = build_processing_info(
        selection,
        {PipelineStage.RESUME_EXTRACTION: ok, PipelineStage.JD_ANALYSIS: fell_back},
    )
    assert info.mode is ProcessingMode.RULE_BASED
    assert info.is_ai_generated is False
    assert info.fallback_used and info.fallback_reason
    assert info.stage_modes[PipelineStage.RESUME_EXTRACTION] is ProcessingMode.THINKBRIDGE_AI
    assert info.stage_modes[PipelineStage.JD_ANALYSIS] is ProcessingMode.RULE_BASED