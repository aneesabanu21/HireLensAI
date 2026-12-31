import pytest

from hirelens.enums import EvidenceClass, RequirementCategory, ResumeSection
from hirelens.errors import MalformedModelOutputError
from hirelens.providers.json_validation import (
    ground_evidence_matches,
    normalise_for_grounding,
    parse_json,
    parse_model_list,
    parse_model_output,
    reconcile_matches,
    snippet_is_grounded,
    validate_evidence_output,
)
from hirelens.schemas import EvidenceMatch, JobRequirement, ResumeProfile, ResumeSnippet
from tests.factories import build_job_requirement

RESUME_TEXT = (
    "EXPERIENCE\nFront desk coordinator, Riverside Clinic\n"
    "Scheduled 40 patient appointments daily and handled front-desk intake.\n"
    "Reconciled the weekly supplies ledger."
)


def _match(req_id="R1", cls=EvidenceClass.DEMONSTRATED, snippets=None, match_id=None, **kw):
    if snippets is None:
        snippets = (
            []
            if cls in (EvidenceClass.NOT_FOUND, EvidenceClass.UNCERTAIN)
            else ["Scheduled 40 patient appointments daily"]
        )
    return EvidenceMatch(
        id=match_id or f"E-{req_id}",
        requirement_id=req_id,
        requirement_text="placeholder",
        snippets=[ResumeSnippet(text=t, source_section=ResumeSection.EXPERIENCE) for t in snippets],
        classification=cls,
        confidence=kw.pop("confidence", 0.9),
        explanation="Because.",
        **kw,
    )


# --- parse_json ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Here is the result:\n{"a": 1}\nHope this helps.',
        '   {"a": 1}   ',
    ],
)
def test_parse_json_tolerates_wrapping(raw):
    assert parse_json(raw) == {"a": 1}


@pytest.mark.parametrize("raw", ["", "   ", "no json here", "{broken", '{"a": NaN}', None, 42])
def test_parse_json_rejects_bad_input(raw):
    with pytest.raises(MalformedModelOutputError):
        parse_json(raw)


def test_parse_json_rejects_oversized_output():
    with pytest.raises(MalformedModelOutputError):
        parse_json("[" + "1," * 400_000 + "1]")


def test_parse_json_skips_broken_leading_brace_and_finds_valid_json():
    assert parse_json('note {oops} then [1, 2]') == [1, 2]


# --- schema validation -------------------------------------------------------------------------


def test_parse_model_output_validates_schema():
    raw = '{"extraction_confidence": 0.8}'
    assert isinstance(parse_model_output(raw, ResumeProfile), ResumeProfile)


def test_schema_failure_reports_paths_not_values():
    secret_text = "SENSITIVE-RESUME-TEXT"
    raw = f'{{"extraction_confidence": 7, "summary": "{secret_text}"}}'
    with pytest.raises(MalformedModelOutputError) as info:
        parse_model_output(raw, ResumeProfile)
    assert "extraction_confidence" in (info.value.details or "")
    assert secret_text not in str(info.value)
    assert secret_text not in (info.value.details or "")


@pytest.mark.parametrize("field", ["name", "age", "gender", "photo", "religion", "marital_status"])
def test_protected_attributes_cannot_enter_a_profile(field):
    raw = f'{{"extraction_confidence": 0.8, "{field}": "x"}}'
    with pytest.raises(MalformedModelOutputError):
        parse_model_output(raw, ResumeProfile)


def test_parse_model_list_accepts_list_or_keyed_object():
    item = (
        '{"id":"E1","requirement_id":"R1","requirement_text":"t",'
        '"classification":"not_found","confidence":0.5,"explanation":"x"}'
    )
    assert len(parse_model_list(f"[{item}]", EvidenceMatch)) == 1
    assert len(parse_model_list(f'{{"matches":[{item}]}}', EvidenceMatch, key="matches")) == 1


def test_parse_model_list_errors():
    with pytest.raises(MalformedModelOutputError):
        parse_model_list('{"other": []}', EvidenceMatch, key="matches")
    with pytest.raises(MalformedModelOutputError):
        parse_model_list('{"a": 1}', EvidenceMatch)
    with pytest.raises(MalformedModelOutputError):
        parse_model_list('[{"id": "E1"}]', EvidenceMatch)


# --- grounding ----------------------------------------------------------------------------------


def test_normalise_ignores_case_punctuation_and_spacing():
    assert normalise_for_grounding("  Front-desk   INTAKE. ") == "front desk intake"


@pytest.mark.parametrize(
    "snippet,expected",
    [
        ("Scheduled 40 patient appointments daily", True),
        ("scheduled 40 patient appointments daily and handled front desk intake", True),
        ("Scheduled 40 patient ... front-desk intake", True),
        ("Scheduled 400 patient appointments daily", False),
        ("Managed the pharmacy inventory", False),
        ("...", False),
        ("", False),
        ("ledger", True),
        ("edger", False),  # whole-word matching only
    ],
)
def test_snippet_grounding(snippet, expected):
    assert snippet_is_grounded(snippet, normalise_for_grounding(RESUME_TEXT)) is expected


def test_ellipsis_with_only_trivial_fragments_is_not_grounded():
    assert snippet_is_grounded("Scheduled ... ledger", normalise_for_grounding(RESUME_TEXT)) is False


def test_grounded_matches_are_unchanged():
    matches = [_match()]
    assert ground_evidence_matches(matches, RESUME_TEXT) == matches


def test_fully_ungrounded_positive_match_becomes_not_found():
    result = ground_evidence_matches(
        [_match(snippets=["Led a team of 12 surgeons"], stuffing_flag=True)], RESUME_TEXT
    )[0]
    assert result.classification is EvidenceClass.NOT_FOUND
    assert result.snippets == []
    assert result.confidence <= 0.5
    assert "could not be located" in result.explanation


def test_partly_ungrounded_match_keeps_only_verified_snippets():
    result = ground_evidence_matches(
        [_match(snippets=["Scheduled 40 patient appointments daily", "Invented sentence here"])],
        RESUME_TEXT,
    )[0]
    assert result.classification is EvidenceClass.DEMONSTRATED
    assert [s.text for s in result.snippets] == ["Scheduled 40 patient appointments daily"]
    assert result.confidence <= 0.5
    assert "could not be verified" in result.explanation


def test_uncertain_match_loses_unverifiable_snippets_but_stays_uncertain():
    result = ground_evidence_matches(
        [_match(cls=EvidenceClass.UNCERTAIN, snippets=["Totally invented"])], RESUME_TEXT
    )[0]
    assert result.classification is EvidenceClass.UNCERTAIN
    assert result.snippets == []


def test_not_found_matches_pass_through():
    matches = [_match(cls=EvidenceClass.NOT_FOUND)]
    assert ground_evidence_matches(matches, RESUME_TEXT) == matches


# --- completeness -------------------------------------------------------------------------------


def _job() -> JobRequirement:
    return build_job_requirement()  # requirements R1, R2, R3


def test_complete_matches_are_returned_in_job_order_with_job_text():
    matches = [_match("R3", cls=EvidenceClass.NOT_FOUND), _match("R1"), _match("R2", cls=EvidenceClass.NOT_FOUND)]
    result = reconcile_matches(_job(), matches)
    assert [m.requirement_id for m in result.matches] == ["R1", "R2", "R3"]
    assert result.matches[0].requirement_text == "Manage patient intake and scheduling"
    assert result.warnings == []


def test_missing_requirement_fails_when_completeness_required():
    with pytest.raises(MalformedModelOutputError) as info:
        reconcile_matches(_job(), [_match("R1")])
    assert "R2" in (info.value.details or "")


def test_missing_requirement_becomes_uncertain_placeholder_when_allowed():
    result = reconcile_matches(_job(), [_match("R1")], require_complete=False)
    placeholders = [m for m in result.matches if m.requirement_id in {"R2", "R3"}]
    assert len(placeholders) == 2
    assert all(m.classification is EvidenceClass.UNCERTAIN and m.confidence == 0.0 for m in placeholders)
    assert len(result.warnings) == 2


def test_unknown_and_duplicate_requirement_ids_are_dropped_with_warnings():
    matches = [
        _match("R1"),
        _match("R1", match_id="E-dup"),
        _match("R2", cls=EvidenceClass.NOT_FOUND),
        _match("R3", cls=EvidenceClass.NOT_FOUND),
        _match("R99", cls=EvidenceClass.NOT_FOUND),
    ]
    result = reconcile_matches(_job(), matches)
    assert [m.requirement_id for m in result.matches] == ["R1", "R2", "R3"]
    assert len(result.warnings) == 2


def test_duplicate_match_ids_are_made_unique():
    matches = [
        _match("R1", match_id="E1"),
        _match("R2", cls=EvidenceClass.NOT_FOUND, match_id="E1"),
        _match("R3", cls=EvidenceClass.NOT_FOUND, match_id="E1"),
    ]
    ids = [m.id for m in reconcile_matches(_job(), matches).matches]
    assert len(set(ids)) == 3


def test_validate_evidence_output_combines_grounding_and_completeness():
    matches = [
        _match("R1", snippets=["Never written in the resume"]),
        _match("R2", cls=EvidenceClass.NOT_FOUND),
        _match("R3", cls=EvidenceClass.NOT_FOUND),
    ]
    result = validate_evidence_output(_job(), matches, RESUME_TEXT)
    assert result.matches[0].classification is EvidenceClass.NOT_FOUND
    assert len(result.matches) == 3


def test_requirement_category_is_irrelevant_to_completeness():
    job = _job()
    assert any(r.category is RequirementCategory.NICE_TO_HAVE for r in job.requirements)
    with pytest.raises(MalformedModelOutputError):
        reconcile_matches(job, [_match("R1"), _match("R2", cls=EvidenceClass.NOT_FOUND)])