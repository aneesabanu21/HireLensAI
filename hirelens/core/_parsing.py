"""Small parsing helpers shared by the resume extractor and the job description analyzer.

Everything here is about document *shape* (bullets, wrapped lines, separators,
organisation-form words). There are no profession, industry or skill vocabularies.
"""

import re
from collections.abc import Iterable

from hirelens.nlp.text_utils import strip_redaction_markers

_BULLET = re.compile(
    r"^\s*(?:[\-*\u2022\u2023\u25aa\u25ab\u25cf\u25e6\u2043\u2219>]+\s*|\d{1,2}[.)]\s+|[\u2013\u2014]\s+)"
)
_SPACES = re.compile(r"\s+")
_EDGE_PUNCT = " \t-|,;:\u2013\u2014\u00b7\u2022"

# Words that signal that a phrase names an organisation (legal forms and institution
# types). They describe organisations in general, not any industry's job titles.
ORGANISATION_WORDS = frozenset(
    """inc llc ltd llp plc corp corporation company co group university college school institute
    hospital clinic bank agency foundation association department ministry council authority
    centre center laboratories labs services solutions partners trust society academy firm
    studio office pvt limited enterprises industries holdings associates gmbh pty
    polytechnic""".split()
)
LEGAL_SUFFIXES = frozenset("inc llc ltd llp plc corp co gmbh pvt limited pty".split())

_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?")


def is_bullet(line: str) -> bool:
    return bool(_BULLET.match(line))


def strip_bullet(line: str) -> str:
    return _BULLET.sub("", line, count=1).strip()


def clean_text(text: str) -> str:
    """Remove redaction markers, collapse whitespace and trim stray separators."""
    return _SPACES.sub(" ", strip_redaction_markers(text)).strip(_EDGE_PUNCT)


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def has_organisation_word(text: str) -> bool:
    return any(w.lower() in ORGANISATION_WORDS for w in _WORD.findall(text))


def merge_wrapped_lines(lines: Iterable[str]) -> list[str]:
    """Join hard-wrapped continuation lines (a long line without closing punctuation
    followed by a line that starts in lower case)."""
    merged: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if (
            merged
            and len(merged[-1]) >= 30
            and merged[-1][-1] not in ".!?:;"
            and line[0].islower()
            and not is_bullet(line)
        ):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return merged


def split_top_level(text: str, separators: str = ",;|\u2022\u00b7\u25aa\u25cf") -> list[str]:
    """Split on separators that are not inside brackets, so '(a, b)' stays together."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        if char in separators and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [p.strip(_EDGE_PUNCT) for p in parts if p.strip(_EDGE_PUNCT)]