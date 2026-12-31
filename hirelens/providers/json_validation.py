"""Validation of provider output before it is used.

Model output is untrusted. These helpers

* parse JSON that may be wrapped in markdown fences or surrounding prose,
* validate it against the shared Pydantic schemas (which reject unknown fields, so a
  model cannot smuggle in a candidate name, age or similar attribute),
* verify that quoted resume snippets really occur in the resume text, and
* check that every job requirement received exactly one assessment.

Failures raise ``MalformedModelOutputError`` so the pipeline can switch to the labelled
rule-based fallback. Error details list field paths and error types only, never the
submitted values, because those may contain resume text.
"""

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from hirelens.enums import EvidenceClass
from hirelens.errors import MalformedModelOutputError
from hirelens.schemas import EvidenceMatch, JobRequirement

MAX_MODEL_OUTPUT_CHARS = 500_000
MAX_REPORTED_PROBLEMS = 10
UNVERIFIED_CONFIDENCE_CAP = 0.5

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)\r?\n?```\s*$", re.DOTALL)
_ELLIPSIS = re.compile(r"\[\s*\.\.\.\s*\]|\.{3}|\u2026")
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


# =============================================================================
# JSON parsing
# =============================================================================


def _reject_constant(name: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {name}")


def parse_json(raw: str) -> Any:
    """Parse JSON from model output, tolerating markdown fences and surrounding prose."""
    if not isinstance(raw, str) or not raw.strip():
        raise MalformedModelOutputError("The provider returned an empty response.")
    if len(raw) > MAX_MODEL_OUTPUT_CHARS:
        raise MalformedModelOutputError("The provider response was unexpectedly large.")

    text = raw.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        pass

    decoder = json.JSONDecoder(parse_constant=_reject_constant)
    for index, char in enumerate(text):
        if char in "{[":
            try:
                value, _ = decoder.raw_decode(text, index)
            except ValueError:
                continue
            return value
    raise MalformedModelOutputError("The provider response did not contain valid JSON.")


def _summarise_validation_error(error: ValidationError) -> str:
    problems = []
    for item in error.errors()[:MAX_REPORTED_PROBLEMS]:
        location = ".".join(str(part) for part in item["loc"]) or "(root)"
        problems.append(f"{location}: {item['type']}")
    extra = error.error_count() - len(problems)
    if extra > 0:
        problems.append(f"... and {extra} more")
    return "; ".join(problems)


def validate_payload(payload: Any, model_cls: type[T]) -> T:
    """Validate an already-parsed payload against a schema."""
    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        raise MalformedModelOutputError(
            f"The provider output did not match the expected {model_cls.__name__} format.",
            details=_summarise_validation_error(exc),
        ) from exc


def parse_model_output(raw: str, model_cls: type[T]) -> T:
    """Parse raw model text as JSON and validate it as ``model_cls``."""
    return validate_payload(parse_json(raw), model_cls)


def parse_model_list(raw: str, item_cls: type[T], *, key: str | None = None) -> list[T]:
    """Parse a JSON array (or an object holding the array under ``key``) of ``item_cls``."""
    payload = parse_json(raw)
    if key is not None and isinstance(payload, dict):
        if key not in payload:
            raise MalformedModelOutputError(
                f"The provider output is missing the expected '{key}' list."
            )
        payload = payload[key]
    if not isinstance(payload, list):
        raise MalformedModelOutputError("The provider output was expected to be a list.")
    return [validate_payload(item, item_cls) for item in payload]


# =============================================================================
# Evidence grounding
# =============================================================================


def normalise_for_grounding(text: str) -> str:
    """Lowercase, fold unicode and collapse punctuation/whitespace for comparisons."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _NON_WORD.sub(" ", folded).strip()


def snippet_is_grounded(snippet: str, normalised_resume: str) -> bool:
    """True when the snippet's text occurs in the resume (ellipses split it into parts).

    Whole-word matching on normalised text. When a snippet is split by ellipses, parts
    shorter than two words are ignored so that a trivial fragment cannot ground it.
    """
    parts = [normalise_for_grounding(p) for p in _ELLIPSIS.split(snippet)]
    parts = [p for p in parts if p]
    if not parts:
        return False
    if len(parts) > 1:
        parts = [p for p in parts if len(p.split()) >= 2]
        if not parts:
            return False
    padded = f" {normalised_resume} "
    return all(f" {part} " in padded for part in parts)


def _rebuild(match: EvidenceMatch, **changes: Any) -> EvidenceMatch:
    data = match.model_dump()
    data.update(changes)
    return EvidenceMatch.model_validate(data)


def ground_evidence_matches(
    matches: list[EvidenceMatch], resume_text: str
) -> list[EvidenceMatch]:
    """Remove snippets that do not occur in the resume and downgrade unsupported claims.

    * Some snippets unverifiable: they are removed, confidence is capped and the
      explanation says so.
    * All snippets unverifiable for a class that needs snippets: the match becomes
      ``NOT_FOUND`` ("not evidenced in the resume"), never a positive classification.
    """
    normalised_resume = normalise_for_grounding(resume_text)
    grounded_matches: list[EvidenceMatch] = []
    for match in matches:
        if not match.snippets:
            grounded_matches.append(match)
            continue

        kept = [
            s for s in match.snippets if snippet_is_grounded(s.text, normalised_resume)
        ]
        if len(kept) == len(match.snippets):
            grounded_matches.append(match)
            continue

        capped = min(match.confidence, UNVERIFIED_CONFIDENCE_CAP)
        if kept:
            grounded_matches.append(
                _rebuild(
                    match,
                    snippets=[s.model_dump() for s in kept],
                    confidence=capped,
                    explanation=(
                        f"{match.explanation} Some quoted evidence could not be verified "
                        "in the resume text and was removed."
                    ),
                )
            )
        elif match.classification is EvidenceClass.UNCERTAIN:
            grounded_matches.append(
                _rebuild(
                    match,
                    snippets=[],
                    confidence=capped,
                    explanation=(
                        f"{match.explanation} Quoted evidence could not be verified in the "
                        "resume text and was removed."
                    ),
                )
            )
        else:
            grounded_matches.append(
                _rebuild(
                    match,
                    snippets=[],
                    classification=EvidenceClass.NOT_FOUND.value,
                    confidence=capped,
                    stuffing_flag=False,
                    explanation=(
                        "The evidence quoted by the provider could not be located in the "
                        "resume text, so this requirement is treated as not evidenced."
                    ),
                )
            )
    return grounded_matches


# =============================================================================
# Completeness
# =============================================================================


@dataclass(frozen=True)
class ReconciledMatches:
    matches: list[EvidenceMatch]
    warnings: list[str] = field(default_factory=list)


def reconcile_matches(
    job: JobRequirement,
    matches: list[EvidenceMatch],
    *,
    require_complete: bool = True,
) -> ReconciledMatches:
    """Align provider matches with the job's requirements.

    * Matches for unknown requirement ids are dropped; duplicates keep the first.
    * ``requirement_text`` is always taken from the job, never from the provider.
    * Match ids are made unique.
    * A requirement with no assessment raises ``MalformedModelOutputError`` when
      ``require_complete`` is true (so the pipeline falls back), otherwise it receives
      an ``UNCERTAIN`` placeholder that says no assessment was returned.
    """
    requirements = {r.id: r for r in job.requirements}
    by_requirement: dict[str, EvidenceMatch] = {}
    warnings: list[str] = []

    for match in matches:
        if match.requirement_id not in requirements:
            warnings.append(
                f"Ignored an assessment for unknown requirement '{match.requirement_id}'."
            )
            continue
        if match.requirement_id in by_requirement:
            warnings.append(
                f"Ignored a duplicate assessment for requirement '{match.requirement_id}'."
            )
            continue
        by_requirement[match.requirement_id] = match

    missing = [rid for rid in requirements if rid not in by_requirement]
    if missing and require_complete:
        raise MalformedModelOutputError(
            "The provider did not assess every job requirement.",
            details=f"Missing requirement ids: {', '.join(missing)}",
        )

    used_ids: set[str] = set()
    ordered: list[EvidenceMatch] = []
    for requirement_id, requirement in requirements.items():
        match = by_requirement.get(requirement_id)
        if match is None:
            warnings.append(
                f"No assessment was returned for requirement '{requirement_id}'; "
                "it is marked uncertain."
            )
            match = EvidenceMatch(
                id=f"E-{requirement_id}",
                requirement_id=requirement_id,
                requirement_text=requirement.text,
                classification=EvidenceClass.UNCERTAIN,
                confidence=0.0,
                explanation=(
                    "No assessment was returned for this requirement. "
                    "It should be reviewed manually."
                ),
            )
        match_id = match.id
        counter = 2
        while match_id in used_ids:
            match_id = f"{match.id}-{counter}"
            counter += 1
        used_ids.add(match_id)
        changes: dict[str, Any] = {}
        if match_id != match.id:
            changes["id"] = match_id
        if match.requirement_text != requirement.text:
            changes["requirement_text"] = requirement.text
        ordered.append(_rebuild(match, **changes) if changes else match)

    return ReconciledMatches(matches=ordered, warnings=warnings)


def validate_evidence_output(
    job: JobRequirement,
    matches: list[EvidenceMatch],
    resume_text: str,
    *,
    require_complete: bool = True,
) -> ReconciledMatches:
    """Ground snippets in the resume, then align the matches with the job requirements."""
    grounded = ground_evidence_matches(matches, resume_text)
    return reconcile_matches(job, grounded, require_complete=require_complete)


__all__ = [
    "MAX_MODEL_OUTPUT_CHARS",
    "ReconciledMatches",
    "ground_evidence_matches",
    "normalise_for_grounding",
    "parse_json",
    "parse_model_list",
    "parse_model_output",
    "reconcile_matches",
    "snippet_is_grounded",
    "validate_evidence_output",
    "validate_payload",
]