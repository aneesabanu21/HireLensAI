"""Tests for the local embedding provider.

Real Sentence Transformers models are not required: a small deterministic fake encoder
(concept groups plus hashed words) stands in for the model, so these tests run anywhere.
The fake only needs to behave like an encoder: similar meaning gives similar vectors.
"""

import importlib.machinery
import math
import sys
import types
import zlib
from datetime import date

import pytest

from hirelens.config import AppSettings, EmbeddingSettings, load_settings
from hirelens.core.embedding_matcher import (
    EmbeddingThresholds,
    match_requirements_semantic,
)
from hirelens.core.evidence_matcher import match_requirements
from hirelens.core.jd_analyzer import analyze_job_description
from hirelens.core.pipeline import assess_texts
from hirelens.core.resume_extractor import extract_resume_profile
from hirelens.enums import EvidenceClass, PipelineStage, ProcessingMode, RequirementCategory
from hirelens.errors import (
    MalformedModelOutputError,
    OptionalDependencyMissingError,
    ProviderUnavailableError,
)
from hirelens.ingestion.document_loader import load_pasted_text
from hirelens.privacy.redaction import redact_document
from hirelens.providers import embedding_encoder as enc
from hirelens.providers.embedding_encoder import cosine, encode_normalised, normalise
from hirelens.providers.local_embedding import LocalEmbeddingProvider
from hirelens.providers.registry import ProviderRegistry, build_default_registry
from hirelens.providers.rule_based import RuleBasedProvider
from hirelens.providers.selection import ProviderSelection, run_with_fallback, select_provider

TODAY = date(2026, 12, 19)

CONCEPTS = [
    ("menu", "meal", "dietary", "nutrition", "food"),
    ("dashboard", "visualiz", "chart"),
    ("licen", "registered", "certified"),
    ("lesson", "classroom", "teach"),
]
DIMS = len(CONCEPTS) + 24


class FakeEncoder:
    """Deterministic stand-in for an embedding model."""

    model_name = "fake-concept-encoder"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts):
        self.seen.extend(texts)
        return [self._vector(t) for t in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        low = text.lower()
        vec = [0.0] * DIMS
        for i, words in enumerate(CONCEPTS):
            vec[i] = 3.0 * sum(low.count(w) > 0 for w in words)
        for word in low.replace(",", " ").replace(".", " ").split():
            vec[len(CONCEPTS) + zlib.crc32(word.encode()) % 24] += 0.3
        return vec


RESUME = """Alex Doe
alex.doe@example.com | +1 555 010 2233

SUMMARY
Care-home coordinator with five years of experience.

EXPERIENCE
Care Coordinator | Willow Care Home | Jan 2020 - Present
- Designed weekly dietary schedules for residents with special needs and reviewed them with the kitchen team.
- Supervised a team of eight care assistants across two shifts and resolved rota conflicts.
- Reduced medication errors by 30% by introducing a double-check routine.

EDUCATION
Diploma in Health and Social Care, City College, 2018

SKILLS
Teamwork, Communication, Nutrition
"""

JOB = """Residential Care Manager

Responsibilities
- Prepare menus and meal plans that meet residents' needs

Requirements
- 3+ years of experience in residential care
- Experience leading a care team
- Experience reducing medication errors
- Experience with classroom teaching
- Current professional registration with the regulator

Nice to have
- Experience with nutrition planning
"""


def _prepared(resume_text=RESUME, job_text=JOB):
    resume_doc = load_pasted_text(resume_text)
    redacted, _ = redact_document(resume_doc)
    profile = extract_resume_profile(redacted, today=TODAY)
    job = analyze_job_description(load_pasted_text(job_text))
    return job, profile, redacted


def _by_text(matches, fragment):
    return next(m for m in matches if fragment.lower() in m.requirement_text.lower())


# --- matcher ---------------------------------------------------------------------------------------------------------


def test_semantic_matching_finds_paraphrased_work_the_rule_based_matcher_misses():
    job, profile, doc = _prepared()
    base = _by_text(match_requirements(job, profile, doc), "menus and meal plans")
    sem = _by_text(
        match_requirements_semantic(job, profile, doc, FakeEncoder()), "menus and meal plans"
    )
    assert base.classification in (EvidenceClass.NOT_FOUND, EvidenceClass.UNCERTAIN)
    assert sem.classification is EvidenceClass.DEMONSTRATED
    assert any("dietary schedules" in s.text for s in sem.snippets)
    assert "Semantic similarity" in sem.explanation and "not proof" in sem.explanation
    assert sem.confidence <= 0.80


def test_semantic_matching_never_lowers_a_classification():
    job, profile, doc = _prepared()
    rank = {c: i for i, c in enumerate(
        [EvidenceClass.NOT_FOUND, EvidenceClass.LISTED_WITHOUT_EVIDENCE, EvidenceClass.UNCERTAIN,
         EvidenceClass.PARTIALLY_DEMONSTRATED, EvidenceClass.DEMONSTRATED])}
    base = match_requirements(job, profile, doc)
    sem = match_requirements_semantic(job, profile, doc, FakeEncoder())
    assert [m.requirement_id for m in sem] == [m.requirement_id for m in base]
    for b, s in zip(base, sem, strict=True):
        assert rank[s.classification] >= rank[b.classification]


def test_constraints_are_never_upgraded_by_similarity():
    job, profile, doc = _prepared()
    reg = _by_text(match_requirements_semantic(job, profile, doc, FakeEncoder()), "registration")
    req = next(r for r in job.requirements if "registration" in r.text.lower())
    assert req.category is RequirementCategory.CONSTRAINT or reg.classification in (
        EvidenceClass.NOT_FOUND,
        EvidenceClass.UNCERTAIN,
    )
    base = _by_text(match_requirements(job, profile, doc), "registration")
    if req.category is RequirementCategory.CONSTRAINT:
        assert reg.classification is base.classification


def test_skills_list_alone_cannot_be_upgraded_to_demonstrated():
    resume = RESUME.replace(
        "- Designed weekly dietary schedules for residents with special needs and reviewed them with the kitchen team.\n",
        "",
    ).replace("Teamwork, Communication, Nutrition", "Menu design, Meal plans, Dietary schedules, Nutrition")
    job, profile, doc = _prepared(resume_text=resume)
    sem = match_requirements_semantic(job, profile, doc, FakeEncoder())
    nutrition = _by_text(sem, "nutrition planning")
    assert nutrition.classification is not EvidenceClass.DEMONSTRATED
    menus = _by_text(sem, "menus and meal plans")
    base_menus = _by_text(match_requirements(job, profile, doc), "menus and meal plans")
    assert menus.classification is base_menus.classification
    assert menus.classification in (
        EvidenceClass.NOT_FOUND,
        EvidenceClass.UNCERTAIN,
        EvidenceClass.LISTED_WITHOUT_EVIDENCE,
    )


def test_unrelated_requirement_is_still_not_found():
    job, profile, doc = _prepared()
    sem = _by_text(match_requirements_semantic(job, profile, doc, FakeEncoder()), "classroom")
    assert sem.classification in (EvidenceClass.NOT_FOUND, EvidenceClass.UNCERTAIN)
    assert not (sem.classification is EvidenceClass.NOT_FOUND and sem.snippets)


def test_all_snippets_are_verbatim_resume_text():
    job, profile, doc = _prepared()
    for m in match_requirements_semantic(job, profile, doc, FakeEncoder()):
        for snippet in m.snippets:
            assert snippet.text.split(" ")[0] in doc.text


def test_thresholds_are_validated():
    with pytest.raises(ValueError):
        EmbeddingThresholds(demonstrated=0.4, partial=0.5, uncertain=0.3)
    with pytest.raises(ValueError):
        EmbeddingThresholds(max_confidence=0.0)


def test_strict_thresholds_prevent_upgrades():
    job, profile, doc = _prepared()
    strict = EmbeddingThresholds(demonstrated=0.99, partial=0.98, uncertain=0.97)
    base = match_requirements(job, profile, doc)
    sem = match_requirements_semantic(job, profile, doc, FakeEncoder(), strict)
    assert [m.classification for m in sem] == [m.classification for m in base]


# --- encoder helpers ---------------------------------------------------------------------------------------


def test_vector_helpers():
    v = normalise([3.0, 4.0])
    assert math.isclose(sum(x * x for x in v), 1.0)
    assert math.isclose(cosine(v, v), 1.0)
    with pytest.raises(MalformedModelOutputError):
        normalise([0.0, 0.0])
    assert encode_normalised(FakeEncoder(), []) == []


class _Bad:
    model_name = "bad"

    def __init__(self, output):
        self.output = output

    def encode(self, texts):
        return self.output


@pytest.mark.parametrize(
    "output",
    [
        [[1.0, 0.0]],  # wrong count for two texts
        [[1.0, 0.0], [1.0]],  # ragged
        [[1.0, float("nan")], [1.0, 0.0]],
        [[], []],
    ],
)
def test_malformed_encoder_output_is_rejected(output):
    with pytest.raises(MalformedModelOutputError):
        encode_normalised(_Bad(output), ["a", "b"])


def test_sentence_transformer_encoder_with_a_fake_library(monkeypatch):
    class FakeModel:
        def __init__(self, name, cache_folder=None):
            self.name, self.cache = name, cache_folder

        def encode(self, texts, normalize_embeddings, show_progress_bar):
            assert normalize_embeddings and not show_progress_bar
            return [[1.0, 0.0] for _ in texts]

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    module.__spec__ = importlib.machinery.ModuleSpec("sentence_transformers", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(enc, "_MODEL_CACHE", {})
    e = enc.SentenceTransformerEncoder("some/model", "/tmp/cache")
    assert e.model_name == "some/model"
    assert e.encode(["x", "y"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert enc._MODEL_CACHE  # loaded once and reused


def test_model_load_failure_is_wrapped_without_leaking_the_message(monkeypatch):
    class Exploding:
        def __init__(self, *a, **k):
            raise OSError("secret-token-123 could not reach host")

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = Exploding
    module.__spec__ = importlib.machinery.ModuleSpec("sentence_transformers", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(enc, "_MODEL_CACHE", {})
    with pytest.raises(ProviderUnavailableError) as info:
        enc.SentenceTransformerEncoder("m").encode(["x"])
    assert "secret-token-123" not in info.value.user_message
    assert "secret-token-123" not in str(info.value.details)
    assert info.value.details == "OSError"
    assert info.value.triggers_fallback


# --- provider ----------------------------------------------------------------------------------------------------------


def test_descriptor_is_honest():
    p = LocalEmbeddingProvider(encoder=FakeEncoder())
    d = p.descriptor
    assert d.mode is ProcessingMode.LOCAL_EMBEDDING
    assert d.model_name == "fake-concept-encoder"
    assert not d.is_generative and d.supports_semantic_matching
    assert not d.requires_credentials


def test_stage_modes_report_what_was_actually_done():
    p = LocalEmbeddingProvider(encoder=FakeEncoder())
    assert p.stage_mode(PipelineStage.EVIDENCE_MATCHING) is ProcessingMode.LOCAL_EMBEDDING
    assert p.stage_mode(PipelineStage.RESUME_EXTRACTION) is ProcessingMode.RULE_BASED
    assert p.stage_mode(PipelineStage.JD_ANALYSIS) is ProcessingMode.RULE_BASED
    assert RuleBasedProvider().stage_mode(PipelineStage.EVIDENCE_MATCHING) is ProcessingMode.RULE_BASED


def test_missing_dependency_is_reported_with_install_hint(monkeypatch):
    monkeypatch.setattr(enc, "sentence_transformers_installed", lambda: False)
    with pytest.raises(OptionalDependencyMissingError) as info:
        LocalEmbeddingProvider().check_available()
    assert "requirements-embeddings.txt" in info.value.user_message


def test_default_registry_creates_provider_or_reports_missing_dependency(monkeypatch):
    registry = build_default_registry()
    settings = AppSettings(embedding=EmbeddingSettings(model_name="x/y"))
    monkeypatch.setattr(enc, "sentence_transformers_installed", lambda: False)
    with pytest.raises(OptionalDependencyMissingError):
        registry.create(ProcessingMode.LOCAL_EMBEDDING, settings)
    monkeypatch.setattr(enc, "sentence_transformers_installed", lambda: True)
    provider = registry.create(ProcessingMode.LOCAL_EMBEDDING, settings)
    assert provider.model_name == "x/y"  # no model is loaded until it is needed


def _registry_with(encoder):
    registry = ProviderRegistry()
    registry.register(ProcessingMode.RULE_BASED, lambda _s: RuleBasedProvider())
    registry.register(
        ProcessingMode.LOCAL_EMBEDDING, lambda _s: LocalEmbeddingProvider(encoder=encoder)
    )
    return registry


def _settings(**env):
    base = {"HIRELENS_PROVIDER": "local_embedding"}
    base.update(env)
    return load_settings(env=base, use_dotenv=False)


def test_full_pipeline_with_embedding_provider_is_labelled_honestly():
    encoder = FakeEncoder()
    result = assess_texts(
        RESUME, JOB, settings=_settings(), registry=_registry_with(encoder), today=TODAY
    )
    info = result.processing
    assert info.mode is ProcessingMode.LOCAL_EMBEDDING
    assert info.model_name == "fake-concept-encoder"
    assert not info.is_ai_generated and not info.fallback_used
    assert "not generative AI" in info.banner_text
    assert info.stage_modes[PipelineStage.EVIDENCE_MATCHING] is ProcessingMode.LOCAL_EMBEDDING
    assert info.stage_modes[PipelineStage.RESUME_EXTRACTION] is ProcessingMode.RULE_BASED
    assert info.stage_modes[PipelineStage.SCORING] is ProcessingMode.RULE_BASED
    assert any("local embedding model" in a for a in result.assumptions)
    assert not any("Rule-based matching compares wording" in a for a in result.assumptions)


def test_embedding_improves_the_paraphrase_without_inflating_the_decision_inputs():
    rule = assess_texts(RESUME, JOB, settings=load_settings(env={}, use_dotenv=False), today=TODAY)
    emb = assess_texts(
        RESUME, JOB, settings=_settings(), registry=_registry_with(FakeEncoder()), today=TODAY
    )
    assert emb.score_card.total_score >= rule.score_card.total_score
    assert emb.recommendation.label.value in {
        "SHORTLIST", "HUMAN REVIEW", "HOLD", "REJECT"
    }


def test_encoder_only_sees_redacted_text():
    encoder = FakeEncoder()
    assess_texts(RESUME, JOB, settings=_settings(), registry=_registry_with(encoder), today=TODAY)
    joined = "\n".join(encoder.seen)
    assert "alex.doe@example.com" not in joined
    assert "555 010 2233" not in joined
    assert "Alex Doe" not in joined


def test_missing_dependency_falls_back_with_a_clear_label(monkeypatch):
    monkeypatch.setattr(enc, "sentence_transformers_installed", lambda: False)
    result = assess_texts(
        RESUME, JOB, settings=_settings(), registry=build_default_registry(), today=TODAY
    )
    info = result.processing
    assert info.mode is ProcessingMode.RULE_BASED
    assert info.fallback_used and info.requested_mode is ProcessingMode.LOCAL_EMBEDDING
    assert "requirements-embeddings.txt" in info.fallback_reason
    assert "not AI-generated" in info.banner_text
    assert info.model_name is None


class _Exploding:
    model_name = "exploding"

    def encode(self, texts):
        raise ProviderUnavailableError("The local embedding model could not be loaded.")


def test_encoder_failure_during_matching_falls_back_to_rule_based_matching():
    result = assess_texts(
        RESUME, JOB, settings=_settings(), registry=_registry_with(_Exploding()), today=TODAY
    )
    info = result.processing
    assert info.mode is ProcessingMode.RULE_BASED
    assert info.fallback_used and "could not be loaded" in info.fallback_reason
    assert info.stage_modes[PipelineStage.EVIDENCE_MATCHING] is ProcessingMode.RULE_BASED


def test_malformed_encoder_output_falls_back():
    result = assess_texts(
        RESUME, JOB, settings=_settings(), registry=_registry_with(_Bad([[1.0]])), today=TODAY
    )
    assert result.processing.fallback_used
    assert result.processing.mode is ProcessingMode.RULE_BASED


def test_fallback_disabled_raises_instead_of_silently_switching():
    settings = _settings(HIRELENS_ALLOW_FALLBACK="false")
    with pytest.raises(ProviderUnavailableError):
        assess_texts(
            RESUME, JOB, settings=settings, registry=_registry_with(_Exploding()), today=TODAY
        )


def test_run_with_fallback_records_per_stage_mode():
    provider = LocalEmbeddingProvider(encoder=FakeEncoder())
    selection = ProviderSelection(provider=provider, requested_mode=ProcessingMode.LOCAL_EMBEDDING)
    outcome = run_with_fallback(selection, lambda p: 1, PipelineStage.RESUME_EXTRACTION)
    assert outcome.mode is ProcessingMode.RULE_BASED
    legacy = run_with_fallback(selection, lambda p: 1)
    assert legacy.mode is ProcessingMode.LOCAL_EMBEDDING


def test_select_provider_with_injected_registry():
    sel = select_provider(_settings(), _registry_with(FakeEncoder()))
    assert sel.active_mode is ProcessingMode.LOCAL_EMBEDDING
    assert sel.fallback_provider is not None