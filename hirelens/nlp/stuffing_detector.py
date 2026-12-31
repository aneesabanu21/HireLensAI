"""Keyword-stuffing detection and skill context profiling.

Two jobs:

1. :func:`build_skill_mention` measures how a skill appears in a resume: only in a
   skills-style list, or inside described work. The evidence matcher uses this to
   give "listed without supporting evidence" far less credit than demonstrated skills.

2. :func:`detect_stuffing` looks for patterns that inflate keyword counts: the same
   item repeated, keyword dumps outside the skills section, very long skill lists
   with little described work, duplicated lines, and long verbatim copies of the
   job description.

The detector is deliberately careful in tone. Its flags mean "this resume's keywords
deserve less credit unless supported by described work". They are not accusations,
and they never reduce the credit of a skill that has contextual evidence.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from hirelens.enums import ResumeSection
from hirelens.nlp.text_utils import (
    Section,
    content_tokens,
    is_descriptive_sentence,
    is_list_like,
    segment_sections,
    split_sentences,
    tokenize,
)
from hirelens.schemas import SkillMention

# --- Tunable thresholds (documented defaults; calibrated on the test fixtures) -----------

DUPLICATE_ITEM_MIN = 3  # identical list item repeated this many times
REPEATED_TERM_MIN = 10  # same word this often, almost never inside described work
SKILLS_BLOAT_ITEMS = 40  # skills-section items considered excessive on their own
THIN_SKILLS_ITEMS = 25  # long skills list ...
THIN_DESCRIPTIVE_SENTENCES = 3  # ... with fewer than this many described actions
KEYWORD_DUMP_WORDS = 15  # list-like line outside the skills section this long ...
KEYWORD_DUMP_ITEMS = 10  # ... with at least this many comma-separated items
DUPLICATE_LINE_MIN = 3
JD_COPY_NGRAM = 8  # verbatim run length (words) counted as copying
JD_COPY_MIN_TOKENS = 20
JD_COPY_MIN_RATIO = 0.10

_ITEM_SPLIT = re.compile(r"\s*[,;|\u2022\u00b7\u25aa\u25cf/]\s*|\s{3,}")
_SNIPPET_LIMIT = 240
_MAX_SNIPPETS = 3


class StuffingSignal(StrEnum):
    REPEATED_ITEMS = "repeated_items"
    REPEATED_TERMS = "repeated_terms"
    SKILLS_BLOAT = "skills_bloat"
    THIN_SKILLS_EVIDENCE = "thin_skills_evidence"
    KEYWORD_DUMP = "keyword_dump"
    DUPLICATE_LINES = "duplicate_lines"
    JD_COPY = "jd_copy"


_SIGNAL_WEIGHTS: dict[StuffingSignal, float] = {
    StuffingSignal.REPEATED_ITEMS: 0.30,
    StuffingSignal.REPEATED_TERMS: 0.25,
    StuffingSignal.SKILLS_BLOAT: 0.20,
    StuffingSignal.THIN_SKILLS_EVIDENCE: 0.15,
    StuffingSignal.KEYWORD_DUMP: 0.30,
    StuffingSignal.DUPLICATE_LINES: 0.15,
    StuffingSignal.JD_COPY: 0.30,
}


@dataclass(frozen=True, slots=True)
class StuffingFlag:
    signal: StuffingSignal
    message: str
    weight: float
    terms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StuffingReport:
    """Result of :func:`detect_stuffing`."""

    risk: float
    flags: tuple[StuffingFlag, ...] = ()
    flagged_stems: frozenset[str] = frozenset()
    skills_item_count: int = 0
    descriptive_sentence_count: int = 0
    copied_jd_tokens: int = 0

    @property
    def has_flags(self) -> bool:
        return bool(self.flags)

    @property
    def messages(self) -> list[str]:
        return [flag.message for flag in self.flags]

    def is_flagged(self, skill: str) -> bool:
        """True if any meaningful word of ``skill`` was flagged as stuffed."""
        return any(token in self.flagged_stems for token in content_tokens(skill) if len(token) >= 3)


# --- Skill context profiling -----------------------------------------------------------------


def _phrase_in_tokens(skill_tokens: Sequence[str], tokens: Sequence[str]) -> bool:
    """All skill tokens occur within a short window (order-insensitive)."""
    if not skill_tokens or not tokens:
        return False
    needed = set(skill_tokens)
    if len(needed) == 1:
        return skill_tokens[0] in tokens
    window = len(needed) + 2
    for start in range(len(tokens)):
        if needed <= set(tokens[start : start + window]):
            return True
    return False


def _truncate(text: str) -> str:
    return text if len(text) <= _SNIPPET_LIMIT else text[: _SNIPPET_LIMIT - 1].rstrip() + "\u2026"


def build_skill_mention(
    skill: str, sections: Sequence[Section], *, max_snippets: int = _MAX_SNIPPETS
) -> SkillMention:
    """Measure how ``skill`` appears in a resume.

    ``listed_in_skills_section`` is true when the skill appears in a skills section
    or in a skills-style list elsewhere. ``contextual_mentions`` counts distinct
    described-action sentences that mention it. A skill that is only listed has
    ``is_listed_only == True`` and earns minimal credit.
    """
    name = skill.strip()
    skill_tokens = content_tokens(name) or tokenize(name)
    listed = False
    total = 0
    contextual_sentences: dict[str, str] = {}

    for section in sections:
        if not section.lines:
            continue
        for sentence in split_sentences(section.text):
            tokens = content_tokens(sentence) or tokenize(sentence)
            if not _phrase_in_tokens(skill_tokens, tokens):
                continue
            total += 1
            if is_descriptive_sentence(sentence):
                key = " ".join(tokens)
                contextual_sentences.setdefault(key, _truncate(sentence))
            elif section.section is ResumeSection.SKILLS or is_list_like(sentence):
                listed = True

    contextual = len(contextual_sentences)
    return SkillMention(
        name=name or skill,
        listed_in_skills_section=listed,
        contextual_mentions=contextual,
        total_mentions=total,
        context_snippets=list(contextual_sentences.values())[:max_snippets],
        confidence=0.0 if total == 0 else (0.9 if contextual else 0.7),
    )


# --- Stuffing detection --------------------------------------------------------------------------


def _split_items(line: str) -> list[str]:
    return [part.strip() for part in _ITEM_SPLIT.split(line) if part.strip()]


def _count_skill_items(sections: Sequence[Section]) -> int:
    count = 0
    for section in sections:
        if section.section is ResumeSection.SKILLS:
            for line in section.lines:
                count += max(1, len(_split_items(line)))
    return count


def _copied_jd_tokens(resume_text: str, jd_text: str) -> int:
    resume_tokens = tokenize(resume_text)
    jd_tokens = tokenize(jd_text)
    n = JD_COPY_NGRAM
    if len(resume_tokens) < n or len(jd_tokens) < n:
        return 0
    jd_grams = {tuple(jd_tokens[i : i + n]) for i in range(len(jd_tokens) - n + 1)}
    covered = [False] * len(resume_tokens)
    for i in range(len(resume_tokens) - n + 1):
        if tuple(resume_tokens[i : i + n]) in jd_grams:
            for j in range(i, i + n):
                covered[j] = True
    return sum(covered)


def detect_stuffing(text: str, *, jd_text: str | None = None) -> StuffingReport:
    """Look for keyword-stuffing patterns in resume text.

    Args:
        text: Resume text (redaction markers are ignored).
        jd_text: Optional job description, used to detect long verbatim copying.
    """
    sections = segment_sections(text)
    flags: list[StuffingFlag] = []
    flagged_stems: set[str] = set()

    sentences: list[tuple[ResumeSection, str]] = []
    for section in sections:
        for sentence in split_sentences(section.text):
            sentences.append((section.section, sentence))

    descriptive = sum(1 for _, s in sentences if is_descriptive_sentence(s))

    # 1. The same list item repeated.
    item_counts: Counter[str] = Counter()
    for _, sentence in sentences:
        if is_list_like(sentence):
            for item in _split_items(sentence):
                key = " ".join(content_tokens(item))
                if key:
                    item_counts[key] += 1
    repeated_items = sorted(k for k, c in item_counts.items() if c >= DUPLICATE_ITEM_MIN)
    if repeated_items:
        for key in repeated_items:
            flagged_stems.update(key.split())
        flags.append(
            StuffingFlag(
                StuffingSignal.REPEATED_ITEMS,
                "Some skills or keywords are repeated several times in list-style lines. "
                "Repetition adds no credit; they need supporting descriptions of real work.",
                _SIGNAL_WEIGHTS[StuffingSignal.REPEATED_ITEMS],
                tuple(repeated_items[:10]),
            )
        )

    # 2. The same word appearing very often but almost never inside described work.
    total: Counter[str] = Counter()
    contextual: Counter[str] = Counter()
    for _, sentence in sentences:
        tokens = [t for t in content_tokens(sentence) if len(t) >= 3]
        total.update(tokens)
        if is_descriptive_sentence(sentence):
            contextual.update(tokens)
    repeated_terms = sorted(
        t for t, c in total.items() if c >= REPEATED_TERM_MIN and contextual[t] <= 1
    )
    if repeated_terms:
        flagged_stems.update(repeated_terms)
        flags.append(
            StuffingFlag(
                StuffingSignal.REPEATED_TERMS,
                "Some words appear very often but almost never within a described task or result.",
                _SIGNAL_WEIGHTS[StuffingSignal.REPEATED_TERMS],
                tuple(repeated_terms[:10]),
            )
        )

    # 3. Skills section size.
    skill_items = _count_skill_items(sections)
    if skill_items > SKILLS_BLOAT_ITEMS:
        flags.append(
            StuffingFlag(
                StuffingSignal.SKILLS_BLOAT,
                f"The skills section lists {skill_items} items, which is unusually long.",
                _SIGNAL_WEIGHTS[StuffingSignal.SKILLS_BLOAT],
            )
        )
    elif skill_items > THIN_SKILLS_ITEMS and descriptive < THIN_DESCRIPTIVE_SENTENCES:
        flags.append(
            StuffingFlag(
                StuffingSignal.THIN_SKILLS_EVIDENCE,
                f"The resume lists {skill_items} skills but describes very little work that uses them.",
                _SIGNAL_WEIGHTS[StuffingSignal.THIN_SKILLS_EVIDENCE],
            )
        )

    # 4. Keyword dumps outside the skills section.
    dumps = [
        s
        for kind, s in sentences
        if kind is not ResumeSection.SKILLS
        and len(tokenize(s)) >= KEYWORD_DUMP_WORDS
        and len(_split_items(s)) >= KEYWORD_DUMP_ITEMS
        and is_list_like(s)
    ]
    if dumps:
        for dump in dumps:
            flagged_stems.update(t for t in content_tokens(dump) if len(t) >= 3)
        flags.append(
            StuffingFlag(
                StuffingSignal.KEYWORD_DUMP,
                f"{len(dumps)} long keyword list(s) appear outside the skills section.",
                _SIGNAL_WEIGHTS[StuffingSignal.KEYWORD_DUMP],
            )
        )

    # 5. Identical lines repeated.
    line_counts: Counter[str] = Counter(
        " ".join(tokenize(s)) for _, s in sentences if len(tokenize(s)) >= 4
    )
    duplicated = [line for line, count in line_counts.items() if count >= DUPLICATE_LINE_MIN]
    if duplicated:
        flags.append(
            StuffingFlag(
                StuffingSignal.DUPLICATE_LINES,
                f"{len(duplicated)} line(s) are repeated several times.",
                _SIGNAL_WEIGHTS[StuffingSignal.DUPLICATE_LINES],
            )
        )

    # 6. Long verbatim copies of the job description.
    copied = 0
    if jd_text:
        copied = _copied_jd_tokens(text, jd_text)
        resume_token_count = max(1, len(tokenize(text)))
        if copied >= JD_COPY_MIN_TOKENS or copied / resume_token_count >= JD_COPY_MIN_RATIO:
            flags.append(
                StuffingFlag(
                    StuffingSignal.JD_COPY,
                    f"About {copied} words match the job description word for word. "
                    "Copied phrases are not evidence of experience.",
                    _SIGNAL_WEIGHTS[StuffingSignal.JD_COPY],
                )
            )

    risk = round(min(1.0, sum(flag.weight for flag in flags)), 2)
    return StuffingReport(
        risk=risk,
        flags=tuple(flags),
        flagged_stems=frozenset(flagged_stems),
        skills_item_count=skill_items,
        descriptive_sentence_count=descriptive,
        copied_jd_tokens=copied,
    )


__all__ = [
    "StuffingFlag",
    "StuffingReport",
    "StuffingSignal",
    "build_skill_mention",
    "detect_stuffing",
]