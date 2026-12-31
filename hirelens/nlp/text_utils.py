"""Domain-agnostic text utilities for the rule-based provider.

Everything here works on language structure (tokens, sentences, verbs, numbers,
list-versus-sentence shape, section headings). None of it depends on industry
vocabulary, so it behaves the same for nursing, accounting, teaching or
engineering text.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from hirelens.enums import ResumeSection
from hirelens.ingestion.text_quality import classify_heading
from hirelens.nlp.lexicon import (
    ABBREVIATIONS,
    ACTION_VERB_STEMS,
    BOILERPLATE,
    IRREGULAR_PAST,
    IRREGULAR_PAST_BASE,
    NON_VERB_ED_WORDS,
    RESPONSIBILITY_PHRASES,
    STOPWORDS,
    canonical_token,
)
from hirelens.nlp.stemmer import stem
from hirelens.privacy.redaction import REDACTION_TOKEN_PATTERN

_TOKEN = re.compile(r"[^\W_]+[+#]*", re.UNICODE)
_BULLET = re.compile(r"^\s*(?:[\-*\u2022\u2023\u25aa\u25ab\u25cf\u25e6\u2043\u2219>]+\s*|\d{1,2}[.)]\s+)")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_ITEM_SPLIT = re.compile(r"\s*[,;|\u2022\u00b7\u25aa\u25cf/]\s*|\s{3,}")


# --- Cleaning and splitting ----------------------------------------------------------


def strip_redaction_markers(text: str) -> str:
    """Remove ``[REDACTED-...]`` markers so they are never treated as words."""
    return REDACTION_TOKEN_PATTERN.sub(" ", text)


def split_lines(text: str, *, merge_wrapped: bool = False) -> list[str]:
    """Split text into non-empty lines with bullet markers removed.

    Args:
        merge_wrapped: Join lines that were hard-wrapped mid-sentence (common in PDF
            extraction): a long line with no closing punctuation followed by a line
            that starts in lower case.
    """
    lines = [_BULLET.sub("", raw).strip() for raw in text.split("\n")]
    lines = [line for line in lines if line]
    if not merge_wrapped:
        return lines
    merged: list[str] = []
    for line in lines:
        if merged and len(merged[-1]) >= 40 and merged[-1][-1] not in ".!?:;" and line[0].islower():
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return merged


def _ends_with_abbreviation(fragment: str) -> bool:
    last = fragment.split()[-1].lower() if fragment.split() else ""
    return last in ABBREVIATIONS or (len(last) == 2 and last[0].isalpha() and last[1] == ".")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, treating every bullet or line as its own unit."""
    sentences: list[str] = []
    for line in split_lines(text, merge_wrapped=True):
        merged: list[str] = []
        for piece in _SENTENCE_BOUNDARY.split(line):
            if merged and _ends_with_abbreviation(merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        sentences.extend(p.strip() for p in merged if p.strip())
    return sentences


# --- Tokens ----------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens (keeps ``c++`` and ``c#``; no stopword removal)."""
    return [m.group().lower() for m in _TOKEN.finditer(strip_redaction_markers(text))]


def content_tokens(text: str, *, apply_stemming: bool = True, keep_numbers: bool = False) -> list[str]:
    """Meaningful tokens: no stopwords, boilerplate, bare numbers; optionally stemmed.

    Single upper-case letters (such as the language "R") are kept; other single
    letters are dropped.
    """
    tokens: list[str] = []
    for match in _TOKEN.finditer(strip_redaction_markers(text)):
        raw = match.group()
        lowered = raw.lower()
        if lowered.isdigit() and not keep_numbers:
            continue
        if len(lowered) == 1 and not (raw.isupper() and lowered not in {"a", "i"}):
            continue
        if lowered in STOPWORDS or lowered in BOILERPLATE:
            continue
        lowered = IRREGULAR_PAST_BASE.get(lowered, lowered)
        tokens.append(stem(lowered) if apply_stemming else lowered)
    return tokens


def semantic_tokens(text: str) -> list[str]:
    """Content tokens with near-synonymous action verbs mapped to a shared marker."""
    return [canonical_token(token) for token in content_tokens(text)]


def ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """All contiguous n-grams of ``tokens``."""
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


# --- Quantification --------------------------------------------------------------------

_NUMBER = re.compile(
    r"(?P<currency>[$\u20ac\u00a3\u20b9\u00a5]\s?)?(?P<number>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?P<unit>\s?(?:%|percent\b|per\s?cent\b|[kKmMbB]\b|x\b|million\b|billion\b|thousand\b|lakh\b|crore\b))?"
)
_DURATION_AFTER = re.compile(r"^\s?\+?\s?(?:years?|yrs?)\b", re.IGNORECASE)
_NUMBER_WORDS = re.compile(
    r"\b(?:hundreds?|thousands?|millions?|billions?|dozens?|doubled|tripled|quadrupled|halved)\b",
    re.IGNORECASE,
)


def find_quantities(text: str) -> list[str]:
    """Return quantity expressions (counts, percentages, money, scale words).

    Bare years, date fragments, durations in years and list numbering are ignored,
    because they describe *when* or *how long*, not *how much*.
    """
    text = strip_redaction_markers(text)
    found: list[str] = []
    for match in _NUMBER.finditer(text):
        currency, number, unit = match.group("currency"), match.group("number"), match.group("unit")
        start, end = match.start(), match.end()
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        if (before and before in "/:") or (after and after in "/:") or (before.isalpha() and not currency):
            continue
        if not currency and not unit:
            if re.fullmatch(r"(?:19|20)\d{2}", number):
                continue
            if _DURATION_AFTER.match(text[end:]):
                continue
            if start == 0 and after in ".)":
                continue
        found.append(match.group().strip())
    found.extend(m.group() for m in _NUMBER_WORDS.finditer(text))
    return found


def has_quantification(text: str) -> bool:
    """True if the text contains a measurable quantity (see :func:`find_quantities`)."""
    return bool(find_quantities(text))


# --- Verbs and list-versus-sentence shape -----------------------------------------------


def has_verb_form(text: str) -> bool:
    """True if the text contains a clearly verbal word form (past tense or responsibility phrase)."""
    if RESPONSIBILITY_PHRASES.search(text):
        return True
    for match in _TOKEN.finditer(text):
        word = match.group().lower()
        if word in IRREGULAR_PAST:
            return True
        if len(word) >= 5 and word.endswith("ed") and word not in NON_VERB_ED_WORDS:
            return True
    return False


def has_action_verb(text: str) -> bool:
    """True if the text describes an action: a verbal form, or a leading action verb."""
    if has_verb_form(text):
        return True
    cleaned = _BULLET.sub("", text).strip()
    words = _TOKEN.findall(cleaned)
    if len(words) >= 4 and stem(words[0].lower()) in ACTION_VERB_STEMS:
        return True
    return False


def is_list_like(line: str) -> bool:
    """True if a line looks like a list of terms rather than a descriptive sentence."""
    cleaned = _BULLET.sub("", line).strip()
    words = _TOKEN.findall(cleaned)
    if not words:
        return False
    items = [part for part in _ITEM_SPLIT.split(cleaned) if part.strip()]
    if len(items) >= 3:
        clause_items = sum(
            1 for part in items if len(_TOKEN.findall(part)) >= 2 and has_verb_form(part)
        )
        return clause_items * 2 < len(items) and len(words) / len(items) <= 4
    return len(words) <= 4 and not has_verb_form(cleaned)


def is_descriptive_sentence(text: str) -> bool:
    """True if the text reads as a described action (not a keyword list)."""
    words = _TOKEN.findall(text)
    return len(words) >= 5 and not is_list_like(text) and has_action_verb(text)


# --- Resume sections ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Section:
    """A block of resume lines under one heading."""

    section: ResumeSection
    heading: str | None
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def segment_sections(text: str) -> list[Section]:
    """Split a resume into sections using generic heading detection.

    Text before the first recognised heading is returned as ``UNKNOWN`` (typically
    the header and any untitled introduction).
    """
    sections: list[Section] = []
    current_kind = ResumeSection.UNKNOWN
    current_heading: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        if current_lines or current_heading is not None:
            sections.append(Section(current_kind, current_heading, tuple(current_lines)))

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        kind = classify_heading(line)
        if kind is not None:
            flush()
            current_kind, current_heading, current_lines = kind, line, []
        else:
            current_lines.append(line)
    flush()
    return sections