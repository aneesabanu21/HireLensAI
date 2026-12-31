"""Stage 1 and 2 engines running through the rule-based provider (no injected fakes)."""

from hirelens.enums import DocumentSource, ProcessingMode
from hirelens.providers import RuleBasedEngines, RuleBasedProvider
from hirelens.schemas import DocumentText
from tests.factories import build_evidence_matches
from tests.test_jd_analyzer import FINANCE_JD, NURSE_JD
from tests.test_resume_extractor import ACCOUNTANT, NURSE


def _doc(text: str) -> DocumentText:
    return DocumentText(text=text, source_type=DocumentSource.PASTED)


def _provider() -> RuleBasedProvider:
    # Only the matching engine (a later phase) is faked; extraction engines are the real ones.
    return RuleBasedProvider(RuleBasedEngines(match_evidence=lambda j, r, d: build_evidence_matches()))


def test_real_engines_are_found_by_the_provider():
    provider = _provider()
    provider.check_available()
    assert provider.mode is ProcessingMode.RULE_BASED


def test_provider_extracts_resume_and_job_for_different_professions():
    provider = _provider()
    pairs = [(NURSE, NURSE_JD), (ACCOUNTANT, FINANCE_JD)]
    for resume_text, jd_text in pairs:
        profile = provider.extract_resume(_doc(resume_text))
        job = provider.analyze_job(_doc(jd_text))
        assert profile.experiences
        assert job.must_haves
        provider.match_evidence(job, profile, _doc(resume_text))


def test_extraction_is_deterministic():
    provider = _provider()
    assert provider.extract_resume(_doc(NURSE)) == provider.extract_resume(_doc(NURSE))
    assert provider.analyze_job(_doc(NURSE_JD)) == provider.analyze_job(_doc(NURSE_JD))