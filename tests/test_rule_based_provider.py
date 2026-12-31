import pytest

from hirelens.enums import DocumentSource, ProcessingMode
from hirelens.errors import ProviderUnavailableError
from hirelens.providers import RuleBasedEngines, RuleBasedProvider
from hirelens.providers.base import AnalysisProvider
from hirelens.schemas import DocumentText
from tests.factories import build_evidence_matches, build_job_requirement, build_resume_profile

DOC = DocumentText(text="Some resume text.", source_type=DocumentSource.PASTED)


def _engines():
    calls = []

    def resume(document):
        calls.append(("resume", document))
        return build_resume_profile()

    def job(document):
        calls.append(("job", document))
        return build_job_requirement()

    def match(job_req, resume_profile, resume_doc):
        calls.append(("match", job_req, resume_profile, resume_doc))
        return build_evidence_matches()

    return RuleBasedEngines(resume, job, match), calls


def test_descriptor_is_honest():
    d = RuleBasedProvider().descriptor
    assert d.mode is ProcessingMode.RULE_BASED
    assert d.is_generative is False
    assert d.model_name is None
    assert d.requires_network is False and d.requires_credentials is False


def test_provider_is_an_analysis_provider():
    provider = RuleBasedProvider()
    assert isinstance(provider, AnalysisProvider)
    assert provider.mode is ProcessingMode.RULE_BASED
    assert provider.display_name == "Rule-based provider"
    assert provider.model_name is None
    assert "rule_based" in repr(provider)


def test_methods_delegate_to_engines():
    engines, calls = _engines()
    provider = RuleBasedProvider(engines)
    provider.check_available()
    profile = provider.extract_resume(DOC)
    job = provider.analyze_job(DOC)
    matches = provider.match_evidence(job, profile, DOC)
    assert [c[0] for c in calls] == ["resume", "job", "match"]
    assert len(matches) == 2


def test_missing_engine_raises_provider_unavailable_that_allows_fallback(monkeypatch):
    import hirelens.providers.rule_based as rb

    monkeypatch.setattr(rb, "_MATCH_ENGINE", ("hirelens.core.no_such_matcher", "f", "evidence matcher"))
    provider = RuleBasedProvider(
        RuleBasedEngines(
            extract_resume=lambda d: build_resume_profile(),
            analyze_job=lambda d: build_job_requirement(),
        )
    )
    provider.extract_resume(DOC)  # an injected engine still works
    with pytest.raises(ProviderUnavailableError) as info:
        provider.check_available()
    assert "evidence matcher is not installed" in info.value.message
    assert info.value.triggers_fallback is True


def test_unavailable_engine_error_is_raised_for_unknown_module(monkeypatch):
    import hirelens.providers.rule_based as rb

    monkeypatch.setattr(rb, "_JOB_ENGINE", ("hirelens.core.no_such_module", "f", "test engine"))
    with pytest.raises(ProviderUnavailableError):
        RuleBasedProvider().analyze_job(DOC)


def test_engine_with_missing_function_is_unavailable(monkeypatch):
    import hirelens.providers.rule_based as rb

    monkeypatch.setattr(rb, "_JOB_ENGINE", ("hirelens.errors", "no_such_function", "test engine"))
    with pytest.raises(ProviderUnavailableError):
        RuleBasedProvider().analyze_job(DOC)


def test_import_errors_inside_an_existing_engine_module_are_not_hidden(tmp_path, monkeypatch):
    import hirelens.providers.rule_based as rb

    (tmp_path / "broken_engine_mod.py").write_text("import definitely_not_installed_pkg\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(rb, "_JOB_ENGINE", ("broken_engine_mod", "f", "test engine"))
    with pytest.raises(ModuleNotFoundError):
        RuleBasedProvider().analyze_job(DOC)