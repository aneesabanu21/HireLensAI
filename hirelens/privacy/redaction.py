"""Privacy and fairness safeguards: remove protected attributes before analysis.

``redact_text`` runs on resume text *before* extraction, matching or any model call,
so name, gender, age, religion, caste, marital/family details, nationality and
similar attributes cannot influence scores or reach a provider.

What it does
------------
* Removes labelled personal fields ("Gender: Female", "Date of Birth: ...", "Marital
  Status: ...", "Religion: ...", "Nationality: ...", passport/ID numbers, photo lines).
* Removes contact details (email, phone, URLs, social profiles).
* Removes the candidate's name: from a "Name:" field, from ``known_names``, or from
  the header line of the resume, and every other occurrence of that name.
* Removes unlabelled age statements ("aged 34", "34 years old") in the header zone.

What it deliberately does NOT do
--------------------------------
* It never deletes ordinary words such as "female patients" or "Christian Medical
  College"; those are content, and removing them would destroy evidence.
* Employment and education dates are kept because timeline analysis needs them.
  Scoring never uses a candidate's age, and dates are used only to measure tenure.
* Location is kept: it can be a documented, job-relevant practical constraint.

This is pattern-based and therefore best-effort. It reports *categories* of what it
removed, never the removed values, and the original text is not retained.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from hirelens.ingestion.text_quality import classify_heading
from hirelens.schemas import DocumentText


class RedactionCategory(StrEnum):
    NAME = "name"
    EMAIL = "email"
    PHONE = "phone"
    URL = "url"
    GENDER = "gender"
    AGE_OR_BIRTH = "age_or_birth"
    FAMILY_DETAILS = "family_details"
    RELIGION = "religion"
    CASTE = "caste"
    NATIONALITY = "nationality"
    ETHNICITY = "ethnicity"
    IDENTITY_NUMBER = "identity_number"
    PHOTO = "photo"


REDACTION_TOKEN_PATTERN = re.compile(r"\[REDACTED-[A-Z_]+\]")
"""Matches any redaction marker. Later stages use it to ignore markers as words."""


def _token(category: RedactionCategory) -> str:
    return f"[REDACTED-{category.name}]"


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Redacted text plus a privacy-safe summary of what was removed."""

    text: str
    counts: dict[RedactionCategory, int] = field(default_factory=dict)
    name_detected: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def categories(self) -> list[str]:
        """Category names that were redacted (values are never stored)."""
        return [c.value for c in RedactionCategory if self.counts.get(c, 0) > 0]

    @property
    def redaction_applied(self) -> bool:
        return any(self.counts.values())


# --- Labelled personal fields -----------------------------------------------------

_LABELS: dict[RedactionCategory, tuple[str, ...]] = {
    RedactionCategory.GENDER: (r"gender", r"sex"),
    RedactionCategory.AGE_OR_BIRTH: (
        r"date[ \t]+of[ \t]+birth",
        r"place[ \t]+of[ \t]+birth",
        r"year[ \t]+of[ \t]+birth",
        r"birth[ \t]*date",
        r"birth[ \t]*place",
        r"birthday",
        r"d\.o\.b\.?",
        r"dob",
        r"born",
        r"age",
    ),
    RedactionCategory.FAMILY_DETAILS: (
        r"marital[ \t]+status",
        r"family[ \t]+status",
        r"number[ \t]+of[ \t]+children",
        r"children",
        r"spouse(?:['\u2019]s)?(?:[ \t]+name)?",
        r"husband(?:['\u2019]s)?[ \t]+name",
        r"wife(?:['\u2019]s)?[ \t]+name",
        r"father(?:['\u2019]s)?[ \t]+name",
        r"mother(?:['\u2019]s)?[ \t]+name",
    ),
    RedactionCategory.RELIGION: (r"religion", r"faith"),
    RedactionCategory.CASTE: (r"caste[ \t]*/[ \t]*community", r"sub-?caste", r"caste"),
    RedactionCategory.NATIONALITY: (r"nationality",),
    RedactionCategory.ETHNICITY: (r"ethnicity", r"ethnic[ \t]+origin", r"race"),
    RedactionCategory.IDENTITY_NUMBER: (
        r"passport(?:[ \t]+(?:no\.?|number))?",
        r"aadhaar(?:[ \t]+(?:no\.?|number))?",
        r"aadhar(?:[ \t]+(?:no\.?|number))?",
        r"social[ \t]+security(?:[ \t]+(?:no\.?|number))?",
        r"ssn",
        r"national[ \t]+id(?:[ \t]+(?:no\.?|number))?",
        r"pan(?:[ \t]+(?:no\.?|number|card))",
    ),
}

# "Label: value" up to the next delimiter. A comma ends the value only when another
# "Label:" follows, so "Gender: Male, Nationality: X" and "Status: Single, Pune" are handled.
_VALUE = r"(?:(?!,[ \t]*[A-Za-z][\w /.'\u2019-]{0,30}[ \t]*:)[^|;\u2022\n])*"
_SEPARATOR = r"[ \t]*(?:[:\u2013\u2014]|(?<=\s)-(?=\s))[ \t]*"


def _compile_label_pattern(labels: Iterable[str]) -> re.Pattern[str]:
    alternatives = "|".join(labels)
    return re.compile(rf"(?<!\w)(?:{alternatives}){_SEPARATOR}{_VALUE}", re.IGNORECASE)


_LABEL_PATTERNS: dict[RedactionCategory, re.Pattern[str]] = {
    category: _compile_label_pattern(labels) for category, labels in _LABELS.items()
}

_NAME_FIELD = re.compile(
    r"^[ \t]*(?:full[ \t]+|candidate[ \t]+|applicant[ \t]+)?name[ \t]*:[ \t]*(?P<value>[^\n|;\u2022]+)",
    re.IGNORECASE | re.MULTILINE,
)

_PHOTO_PATTERNS = (
    re.compile(
        r"^[ \t]*[\[(]?[ \t]*(?:passport[- ]size[ \t]+)?(?:photo(?:graph)?|picture)"
        r"(?:[ \t]+(?:attached|enclosed|here))?[ \t]*[\])]?[ \t]*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(r"^[ \t]*photo(?:graph)?[ \t]*[:\u2013\u2014-][ \t]*.*$", re.IGNORECASE | re.MULTILINE),
)

# --- Contact details -------------------------------------------------------------

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(
    r"(?:https?://|www\.)[^\s<>()\[\]]+"
    r"|\b(?:linkedin|github|gitlab|behance|dribbble|twitter|facebook|instagram|medium)\.com/[^\s<>()\[\]]*",
    re.IGNORECASE,
)
_PHONE_CANDIDATE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,}\d(?![\w])")
_HONORIFIC_NAME = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Mx)\.?[ \t]+[A-Z][\w'\u2019-]+(?:[ \t]+[A-Z][\w'\u2019-]+){0,2}"
)

# --- Age statements (header zone only) -----------------------------------------------

_HEADER_ZONE_LINES = 15
_AGE_PATTERNS = (
    re.compile(r"\b(\d{2})[ \t]*-?[ \t]*(?:years?|yrs?)[ \t-]*(?:old|of[ \t]+age)\b", re.IGNORECASE),
    re.compile(r"\baged?[ \t]+(\d{2})\b", re.IGNORECASE),
)

# --- Name detection -------------------------------------------------------------------

_NAME_PARTICLES = frozenset({"de", "da", "di", "du", "van", "von", "bin", "al", "el", "la", "le", "ibn"})
_NON_NAME_LINES = frozenset(
    {"resume", "curriculum vitae", "cv", "contact", "contact details", "contact information",
     "personal details", "personal information", "personal profile", "career objective"}
)
_RESUME_OF = re.compile(
    r"^(?:resume|cv|curriculum vitae)[ \t]*(?:of|[:\-\u2013|])[ \t]*(?P<name>.+)$", re.IGNORECASE
)
_NAME_WORD = re.compile(r"^[^\W\d_]+(?:['\u2019.-][^\W\d_]+)*\.?$")
_HEADER_CONTACT_LOOKAHEAD = 6


def _looks_like_name(line: str) -> bool:
    candidate = line.strip()
    if not candidate or len(candidate) > 40 or re.search(r"[\d@/\\:\[\]()]", candidate):
        return False
    if candidate.lower().rstrip(":") in _NON_NAME_LINES or classify_heading(candidate) is not None:
        return False
    words = candidate.split()
    if not 2 <= len(words) <= 4:
        return False
    for position, word in enumerate(words):
        if not _NAME_WORD.match(word):
            return False
        edge = position in (0, len(words) - 1)
        if not word[0].isupper() and (edge or word.lower() not in _NAME_PARTICLES):
            return False
    return True


def _has_contact(line: str) -> bool:
    return bool(_EMAIL.search(line) or _PHONE_CANDIDATE.search(line) or _URL.search(line))


def _detect_header_name(lines: list[str]) -> tuple[str | None, int | None, bool]:
    """Find a name in the first non-empty lines.

    Returns ``(name, line_index, confident)``. ``confident`` is true when contact
    details appear nearby, which makes it safe to remove the name everywhere. A less
    certain guess (for example a job title on the first line) is only removed from
    that one line, never from the rest of the document.
    """
    seen = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        seen += 1
        if seen > 3:
            break
        match = _RESUME_OF.match(line.strip())
        candidate = match.group("name") if match else line
        if _looks_like_name(candidate):
            window = lines[index + 1 : index + 1 + _HEADER_CONTACT_LOOKAHEAD]
            confident = any(_has_contact(w) for w in window) or _has_contact(line)
            return candidate.strip(), index, confident
    return None, None, False


def _name_pattern(name: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in name.split()]
    return re.compile(rf"(?<!\w){r'[ \t]+'.join(parts)}(?!\w)", re.IGNORECASE)


# --- Helpers ---------------------------------------------------------------------------


def _sub(
    pattern: re.Pattern[str], text: str, category: RedactionCategory, counts: Counter
) -> str:
    def replace(match: re.Match[str]) -> str:
        counts[category] += 1
        return _token(category)

    return pattern.sub(replace, text)


def _redact_phones(text: str, counts: Counter) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        groups = re.findall(r"\d+", raw)
        digits = sum(len(g) for g in groups)
        if not 9 <= digits <= 15:
            return raw
        if all(len(g) == 4 and g.startswith(("19", "20")) for g in groups):
            return raw  # a run of years, not a phone number
        if len(groups) == 2 and all(len(g) >= 6 for g in groups) and not raw.startswith("+"):
            return raw  # a numeric range such as 1200000-1500000
        if re.fullmatch(r"[\d.]+", raw) and (len(groups) < 3 or any(len(g) > 4 for g in groups)):
            return raw  # decimals and version-like numbers
        counts[RedactionCategory.PHONE] += 1
        return _token(RedactionCategory.PHONE)

    return _PHONE_CANDIDATE.sub(replace, text)


def _redact_urls(text: str, counts: Counter) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        stripped = raw.rstrip(".,;:!?")
        counts[RedactionCategory.URL] += 1
        return _token(RedactionCategory.URL) + raw[len(stripped) :]

    return _URL.sub(replace, text)


def _redact_header_age(text: str, counts: Counter) -> str:
    lines = text.split("\n")
    non_empty = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        non_empty += 1
        if non_empty > _HEADER_ZONE_LINES:
            break
        for pattern in _AGE_PATTERNS:

            def replace(match: re.Match[str]) -> str:
                if 16 <= int(match.group(1)) <= 80:
                    counts[RedactionCategory.AGE_OR_BIRTH] += 1
                    return _token(RedactionCategory.AGE_OR_BIRTH)
                return match.group(0)

            line = pattern.sub(replace, line)
        lines[index] = line
    return "\n".join(lines)


# --- Public API --------------------------------------------------------------------------


def redact_text(text: str, *, known_names: Iterable[str] = ()) -> RedactionResult:
    """Remove protected attributes and contact details from resume text.

    Args:
        text: Normalised resume text.
        known_names: Extra names to remove everywhere (for example a name entered in
            the UI or taken from a file name). Names shorter than three characters
            are ignored.

    Returns:
        A :class:`RedactionResult`. The original text is not kept.
    """
    counts: Counter[RedactionCategory] = Counter()
    warnings: list[str] = []
    names: set[str] = {n.strip() for n in known_names if n and len(n.strip()) >= 3}

    # 1. Header name (before other edits so contact lines can confirm it).
    lines = text.split("\n")
    header_name, header_index, confident = _detect_header_name(lines)
    name_found = bool(names)
    if header_name is not None and header_index is not None:
        name_found = True
        if confident:
            names.add(header_name)
        else:
            lines[header_index] = _token(RedactionCategory.NAME)
            counts[RedactionCategory.NAME] += 1
    text = "\n".join(lines)

    # 2. Photo references.
    for pattern in _PHOTO_PATTERNS:
        text = _sub(pattern, text, RedactionCategory.PHOTO, counts)

    # 3. "Name:" fields.
    def replace_name_field(match: re.Match[str]) -> str:
        value = match.group("value").strip()
        if len(value) >= 3:
            names.add(value)
        counts[RedactionCategory.NAME] += 1
        return _token(RedactionCategory.NAME)

    before = counts[RedactionCategory.NAME]
    text = _NAME_FIELD.sub(replace_name_field, text)
    name_found = name_found or counts[RedactionCategory.NAME] > before

    # 4. Other labelled personal fields.
    for category, pattern in _LABEL_PATTERNS.items():
        text = _sub(pattern, text, category, counts)

    # 5. Contact details.
    text = _sub(_EMAIL, text, RedactionCategory.EMAIL, counts)
    text = _redact_urls(text, counts)
    text = _redact_phones(text, counts)

    # 6. Honorific + name (also covers third-party names such as referees).
    text = _sub(_HONORIFIC_NAME, text, RedactionCategory.NAME, counts)

    # 7. Every remaining occurrence of the candidate's name (longest first).
    for name in sorted(names, key=len, reverse=True):
        text = _sub(_name_pattern(name), text, RedactionCategory.NAME, counts)

    # 8. Unlabelled age statements near the top of the document.
    text = _redact_header_age(text, counts)

    if not name_found and counts[RedactionCategory.NAME] == 0:
        warnings.append(
            "No candidate name was detected automatically. If the document contains a name, "
            "remove it or supply it so it can be redacted before analysis."
        )

    return RedactionResult(
        text=text,
        counts=dict(counts),
        name_detected=name_found,
        warnings=tuple(warnings),
    )


def redact_document(
    doc: DocumentText, *, known_names: Iterable[str] = ()
) -> tuple[DocumentText, RedactionResult]:
    """Return a redacted copy of ``doc`` together with the redaction summary."""
    result = redact_text(doc.text, known_names=known_names)
    redacted = doc.model_copy(
        update={"text": result.text, "warnings": [*doc.warnings, *result.warnings]}
    )
    return redacted, result


__all__ = [
    "REDACTION_TOKEN_PATTERN",
    "RedactionCategory",
    "RedactionResult",
    "redact_document",
    "redact_text",
]