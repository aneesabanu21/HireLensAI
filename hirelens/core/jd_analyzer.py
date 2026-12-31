"""Rule-based job description analysis (Stage 2).

Structure and wording cues, not role or industry lists, decide what is essential, what is
optional and what is a practical constraint. The analyzer therefore works for any
profession. Where the wording is unclear it says so (``ambiguity_note`` and
``jd_warnings``) instead of guessing silently.

Fairness: statements that ask for protected characteristics (gender, age, religion,
marital status, caste, nationality, photographs) are never turned into requirements. They
are reported in ``jd_warnings`` so that a recruiter can see them. Wording that may
discourage applicants (for example "young" or "digital native") is flagged too.
"""

import re
from dataclasses import dataclass, field
from enum import StrEnum

from hirelens.core._parsing import (
    clean_text,
    is_bullet,
    merge_wrapped_lines,
    split_top_level,
    strip_bullet,
    word_count,
)
from hirelens.enums import RequirementCategory, SeniorityLevel
from hirelens.nlp.text_utils import has_action_verb, split_sentences
from hirelens.schemas import (
    DocumentText,
    ExperienceExpectation,
    JobRequirement,
    Requirement,
)

MAX_REQUIREMENTS_PER_CATEGORY = 40
MAX_RESPONSIBILITY_REQUIREMENTS = 12
MAX_REQUIREMENT_CHARS = 400


class _Kind(StrEnum):
    MUST = "must"
    NICE = "nice"
    RESP = "resp"
    CONSTRAINT = "constraint"
    ABOUT = "about"
    IGNORE = "ignore"


# =============================================================================
# Headings
# =============================================================================

_APOS = r"['\u2019]?"
_HEADING_RULES: tuple[tuple[_Kind, re.Pattern[str]], ...] = (
    (
        _Kind.IGNORE,
        re.compile(
            r"\b(?:benefits?|perks|what we offer|compensation|salary|equal opportunit\w*|eeo|"
            r"how to apply|application process|diversity|inclusion|why join|our values|culture)\b",
            re.I,
        ),
    ),
    (
        _Kind.NICE,
        re.compile(
            r"\b(?:preferred|nice[- ]to[- ]have|bonus|desirable|desired|good to have|a plus|"
            r"extra credit|added advantage|advantages?|additional (?:skills|qualifications))\b",
            re.I,
        ),
    ),
    (
        _Kind.MUST,
        re.compile(
            rf"\b(?:about you|who you are|what you bring|what you{_APOS}?ll need|what you will need|"
            rf"what we{_APOS}?re looking for|looking for|your profile|you have|you bring)\b",
            re.I,
        ),
    ),
    (
        _Kind.ABOUT,
        re.compile(
            r"\b(?:about (?:us|the (?:role|team|company|organi[sz]ation|position|job))|who we are|"
            r"company overview|overview|our mission|introduction|summary)\b",
            re.I,
        ),
    ),
    (
        _Kind.RESP,
        re.compile(
            rf"\b(?:responsibilit\w*|duties|what you{_APOS}?ll do|what you will do|accountabilit\w*|"
            r"day[- ]to[- ]day|your role|the role|in this role|key tasks|main tasks|"
            r"what the job involves)\b",
            re.I,
        ),
    ),
    (
        _Kind.CONSTRAINT,
        re.compile(
            r"\b(?:working conditions|work environment|location|schedule|hours|travel|physical|"
            r"logistics|work arrangement|shift)\b",
            re.I,
        ),
    ),
    (
        _Kind.MUST,
        re.compile(
            r"\b(?:requirements?|qualifications?|must[- ]have|required|essential|minimum|skills|"
            r"competenc\w*|experience|education)\b",
            re.I,
        ),
    ),
)
_STRONG_PHRASES = re.compile(
    rf"^(?:what you{_APOS}?ll (?:do|need|bring)|what you will (?:do|need)|about (?:us|you|the "
    r"(?:role|team|company))|who you are|nice to have|must have|your role|the role|"
    r"what we offer|benefits|requirements|qualifications|responsibilities)$",
    re.I,
)
_SMALL_WORDS = frozenset("a an and or of the to for in on at with by from & &amp;".split())


def _heading_kind(line: str) -> _Kind | None:
    """Return the kind of section a line introduces, or ``None`` if it is not a heading."""
    cleaned = strip_bullet(line).strip()
    if is_bullet(line) or not cleaned or len(cleaned) > 70 or cleaned.endswith((".", "!", "?")):
        return None
    colon = cleaned.endswith(":")
    text = cleaned.rstrip(":").strip().replace("&", " and ")
    words = re.findall(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?", text)
    if not words or len(words) > 8 or (colon and len(words) > 6):
        return None
    significant = [w for w in words if w.lower() not in _SMALL_WORDS]
    title_shaped = all(w[0].isupper() for w in significant)
    sentence_strong = bool(_STRONG_PHRASES.match(re.sub(r"\s+", " ", text)))
    if not (colon or title_shaped or sentence_strong):
        return None
    for kind, pattern in _HEADING_RULES:
        if pattern.search(text):
            return kind
    return None


def _inline_heading(line: str) -> tuple[_Kind, str] | None:
    """'Requirements: 3 years of ...' -> (MUST, '3 years of ...')."""
    if is_bullet(line) or ":" not in line:
        return None
    label, _, rest = line.partition(":")
    if not rest.strip() or word_count(label) > 4:
        return None
    kind = _heading_kind(f"{label}:")
    return (kind, rest.strip()) if kind is not None else None


@dataclass
class _Block:
    kind: _Kind | None
    heading: str | None
    lines: list[str] = field(default_factory=list)


def _segment(lines: list[str]) -> list[_Block]:
    blocks: list[_Block] = [_Block(None, None)]
    for line in lines:
        kind = _heading_kind(line)
        if kind is not None:
            blocks.append(_Block(kind, line))
            continue
        inline = _inline_heading(line)
        if inline is not None:
            blocks.append(_Block(inline[0], line.partition(":")[0]))
            blocks[-1].lines.append(inline[1])
            continue
        blocks[-1].lines.append(line)
    return blocks


# =============================================================================
# Cues
# =============================================================================

_NICE_CUE = re.compile(
    r"\b(?:preferred|preferably|nice to have|a plus|an? (?:asset|advantage|bonus)|desirable|"
    r"desired|bonus|ideally|beneficial|would be (?:an? )?(?:asset|advantage|great|beneficial)|"
    r"added advantage|good to have)\b",
    re.I,
)
_MUST_CUE = re.compile(
    r"\b(?:required|requires?|must|essential|mandatory|minimum|need(?:s|ed)? to|proven|"
    r"demonstrated|ability to|proficien\w*|experience (?:in|with|of)|knowledge of|"
    r"at least|expertise|competen\w*)\b",
    re.I,
)
_OBLIGATION_CUE = re.compile(
    r"\b(?:must|required|requires?|mandatory|essential|valid|current|need(?:s|ed)? to|"
    r"legally|eligible|only candidates)\b",
    re.I,
)
_HEDGE_CUE = re.compile(
    r"\b(?:familiarity|familiar with|exposure to|basic|working knowledge|awareness|some experience)\b",
    re.I,
)
_CONSTRAINT_CUE = re.compile(
    r"\b(?:on-?site|in[- ]office|hybrid|fully remote|remote(?:ly)? (?:work|position|role|from)|"
    r"work(?:ing)? remotely|relocat\w+|commut\w+|willing(?:ness)? to travel|"
    r"(?:ability|able) to travel|travel (?:up to|required|\d)|extensive travel|overnight travel|"
    r"(?:rotating|night|evening|weekend|split|flexible|12-hour) shifts?|shift work|on[- ]call|"
    r"overtime|weekends?|(?:lift|carry)\w*\s+(?:up to\s+)?\d+\w*|work(?:ing)? (?:authori[sz]ation|permit|visa)|right to work|"
    r"eligible to work|authori[sz]ed to work|sponsorship|working hours|start time|"
    r"(?:based|located) in)\b",
    re.I,
)
_CREDENTIAL_CUE = re.compile(
    r"\b(?:licen[cs]e\w*|licensure|licensed|registered|registration|certified|certification|"
    r"chartered|accredit\w+|board[- ]certified|security clearance|clearance|permit)\b",
    re.I,
)
_EQUIVALENT_CUE = re.compile(r"\b(?:or equivalent|equivalent (?:experience|qualification)|or similar)\b", re.I)
_VAGUE_CUE = re.compile(r"\b(?:etc\.?|and/or|such as|e\.g\.|and so on|similar)\b", re.I)
_DESCRIPTOR = re.compile(r"^(?:you are|you(?:'|\u2019)re)\s+(?:an?|the)\b", re.I)
_LABEL_PREFIX = re.compile(
    r"^(?:required|requirements?|must[- ]haves?|essential|mandatory|preferred|nice[- ]to[- ]haves?|"
    r"bonus|desirable|plus)\s*[:\-\u2013]\s*",
    re.I,
)

_PROTECTED_REQUEST = re.compile(
    r"\b(?:(?:must|should|only|preferably|preferred)\s+be\s+(?:a\s+)?(?:male|female|man|woman|"
    r"unmarried|single|married|young)|(?:male|female)\s+(?:candidates?|applicants?)\s+"
    r"(?:only|preferred)|age\s*(?:limit|between|below|under|above)|aged?\s*\d{2}\b|"
    r"\d{2}\s*(?:-|to)\s*\d{2}\s*years?\s*(?:old|of age)|not\s+(?:older|more)\s+than\s+\d{2}|"
    r"(?:christian|muslim|hindu|sikh|jewish|buddhist)\s+(?:candidates?|applicants?)|"
    r"good[- ]looking|attractive appearance|marital status|\bcaste\b|photograph|nationality)\b",
    re.I,
)
_EXCLUSIONARY_WORDING = re.compile(
    r"\b(?:young|youthful|digital natives?|recent graduates?|native (?:english )?speakers?)\b",
    re.I,
)

_INTRO_DUTY = re.compile(
    r"^(?:you will|you(?:'|\u2019)ll|the successful candidate will|this role (?:will )?(?:involves?|includes?)|"
    r"the role (?:will )?(?:involves?|includes?))\s+(?P<duty>.{12,})$",
    re.I,
)
_NOT_DOMAIN = re.compile(r"\b(?:looking for|seeking|we are hiring|we(?:'|\u2019)re hiring|apply)\b", re.I)

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15,
}
_NUM = r"(\d{1,2}(?:\.\d)?|" + "|".join(_NUMBER_WORDS) + r")"
_YEARS = r"(?:years?|yrs?)"
_RANGE_YEARS = re.compile(rf"\b{_NUM}\s*\+?\s*(?:-|to|\u2013|\u2014)\s*{_NUM}\s*\+?\s*{_YEARS}\b", re.I)
_MIN_YEARS = re.compile(
    rf"\b(?:at least|minimum(?: of)?|min\.?|over|more than)\s*{_NUM}\s*\+?\s*{_YEARS}\b", re.I
)
_PLAIN_YEARS = re.compile(rf"\b{_NUM}\s*\+?\s*{_YEARS}\b(?!\s*old)", re.I)
_EXPERIENCE_WORD = re.compile(r"\b(?:experience|experienced|exp|worked|working|background|practice)\b", re.I)


def _to_number(token: str) -> float:
    lowered = token.lower()
    return float(_NUMBER_WORDS[lowered]) if lowered in _NUMBER_WORDS else float(lowered)


def _years_in(sentence: str) -> tuple[float, float | None] | None:
    if not _EXPERIENCE_WORD.search(sentence):
        return None
    match = _RANGE_YEARS.search(sentence)
    if match:
        low, high = _to_number(match.group(1)), _to_number(match.group(2))
        if high >= low:
            return low, high
    match = _MIN_YEARS.search(sentence)
    if match:
        return _to_number(match.group(1)), None
    match = _PLAIN_YEARS.search(sentence)
    if match:
        return _to_number(match.group(1)), None
    return None


# =============================================================================
# Title and seniority
# =============================================================================

_TITLE_LABEL = re.compile(
    r"^(?:job title|position(?: title)?|role|title|vacancy|opening)\s*[:\-\u2013]\s*(?P<t>.+)$",
    re.I,
)
_HIRING_SENTENCE = re.compile(
    r"(?:hiring|looking for|seeking|recruiting)\s+(?:an?|the)\s+"
    r"(?P<t>[A-Z][\w&/\- ]{2,60}?)(?=\s+to\b|\s+who\b|\s+with\b|\s+for\b|[.,]|$)"
)
_TITLE_TRIM = re.compile(r"\s+(?:\||\u2013|\u2014|-)\s+.*$")
_NOT_A_TITLE = re.compile(r"\b(?:we are|we're|looking for|join us|about us|apply)\b", re.I)

_SENIORITY_TITLE: tuple[tuple[SeniorityLevel, re.Pattern[str]], ...] = (
    (SeniorityLevel.EXECUTIVE, re.compile(r"\b(?:chief|director|vice president|vp|president|c[a-z]o)\b", re.I)),
    (SeniorityLevel.LEAD, re.compile(r"\b(?:lead|principal|head of|supervisor)\b", re.I)),
    (SeniorityLevel.SENIOR, re.compile(r"\b(?:senior|sr\.?)\b", re.I)),
    (SeniorityLevel.MID, re.compile(r"\b(?:mid[- ]level|intermediate)\b", re.I)),
    (SeniorityLevel.JUNIOR, re.compile(r"\b(?:junior|jr\.?|associate)\b", re.I)),
    (SeniorityLevel.ENTRY, re.compile(r"\b(?:intern|internship|trainee|apprentice|graduate|entry[- ]level|fresher)\b", re.I)),
)
_SENIORITY_BODY = re.compile(
    r"\b(?P<level>entry|junior|mid|senior|lead|executive)[- ]level\b", re.I
)


def _extract_title(lines: list[str]) -> str | None:
    for line in lines[:15]:
        labelled = _TITLE_LABEL.match(line)
        if labelled:
            return _tidy_title(labelled.group("t"))
    for line in lines[:15]:
        if _heading_kind(line) is not None or is_bullet(line):
            continue
        if word_count(line) <= 12 and not line.endswith((".", ":")) and not _NOT_A_TITLE.search(line):
            title = _tidy_title(line)
            if title:
                return title
    for line in lines[:25]:
        match = _HIRING_SENTENCE.search(line)
        if match:
            return _tidy_title(match.group("t"))
    return None


def _tidy_title(text: str) -> str | None:
    title = _TITLE_TRIM.sub("", text.strip())
    title = re.sub(r"\s*\([^)]*\)\s*", " ", title)
    title = clean_text(title)
    return title if title and word_count(title) <= 12 else None


def _seniority(title: str | None, text: str, min_years: float | None) -> tuple[SeniorityLevel, str | None]:
    if title:
        for level, pattern in _SENIORITY_TITLE:
            if pattern.search(title):
                return level, None
    body = _SENIORITY_BODY.search(text)
    if body:
        return SeniorityLevel(body.group("level").lower()), None
    if min_years is not None:
        if min_years < 1:
            level = SeniorityLevel.ENTRY
        elif min_years < 3:
            level = SeniorityLevel.JUNIOR
        elif min_years < 6:
            level = SeniorityLevel.MID
        else:
            level = SeniorityLevel.SENIOR
        return level, (
            f"Seniority was inferred from the stated {min_years:g}+ years of experience; "
            "the posting does not name a level."
        )
    return SeniorityLevel.UNSPECIFIED, None


# =============================================================================
# Items and requirements
# =============================================================================


def _items_of(block_lines: list[str]) -> list[str]:
    items: list[str] = []
    for line in merge_wrapped_lines(block_lines):
        text = strip_bullet(line)
        if not text:
            continue
        if text.endswith(":") and word_count(text) <= 6:
            continue  # sub-label
        pieces = split_top_level(text, ";")
        if len(pieces) > 1 and all(word_count(p) >= 2 for p in pieces):
            items.extend(pieces)
        elif is_bullet(line) and word_count(text) <= 45:
            items.append(text)
        else:
            items.extend(split_sentences(text))
    return [clean_text(t).rstrip(".;") for t in items if clean_text(t)]


def _strip_label(text: str) -> str:
    return _LABEL_PREFIX.sub("", text).strip()


def _importance(category: RequirementCategory, text: str, *, hard: bool) -> float:
    if hard:
        return 1.0
    hedged = bool(_HEDGE_CUE.search(text))
    if category is RequirementCategory.MUST_HAVE:
        return 0.7 if hedged else 1.0
    if category is RequirementCategory.NICE_TO_HAVE:
        return 0.35 if hedged else 0.5
    if category is RequirementCategory.CONSTRAINT:
        return 0.5
    return 0.6


def _evidence_expected(category: RequirementCategory, text: str, *, credential: bool) -> str:
    if credential:
        return "A documented licence, registration or certification, with issuer or date where available."
    if category is RequirementCategory.CONSTRAINT:
        return (
            "A detail stated in the resume (for example location or availability). If it is not "
            "stated, confirm it with the candidate instead of assuming."
        )
    if _years_in(text) is not None:
        return "Dated roles showing the stated length of relevant experience."
    if category is RequirementCategory.RESPONSIBILITY:
        return "Described work in a similar role, with scope or results."
    return "Described work or outcomes showing this was done, not only a keyword in a skills list."


def _ambiguity_note(text: str, category: RequirementCategory) -> str | None:
    notes: list[str] = []
    if _EQUIVALENT_CUE.search(text):
        notes.append("The posting accepts equivalent qualifications or experience.")
    if _VAGUE_CUE.search(text):
        notes.append("Wording is open-ended (for example 'etc.' or 'such as'); scope is unclear.")
    if category is not RequirementCategory.CONSTRAINT and word_count(text) <= 3:
        notes.append("Short, general requirement; its intended depth is not stated.")
    return " ".join(notes) or None


def _categorise(text: str, block_kind: _Kind | None) -> RequirementCategory | None:
    """Category of one item, from its section and its own wording."""
    if block_kind is _Kind.RESP:
        return RequirementCategory.RESPONSIBILITY
    if block_kind is _Kind.CONSTRAINT:
        return RequirementCategory.CONSTRAINT
    if _CONSTRAINT_CUE.search(text) and word_count(text) <= 30:
        return RequirementCategory.CONSTRAINT
    if block_kind is _Kind.NICE:
        return RequirementCategory.NICE_TO_HAVE
    nice = bool(_NICE_CUE.search(text))
    if block_kind is _Kind.MUST:
        return RequirementCategory.NICE_TO_HAVE if nice else RequirementCategory.MUST_HAVE
    # No section: decide from wording alone.
    if nice:
        return RequirementCategory.NICE_TO_HAVE
    if _MUST_CUE.search(text) or _years_in(text) is not None:
        return RequirementCategory.MUST_HAVE
    if has_action_verb(text) and word_count(text) >= 4:
        return RequirementCategory.RESPONSIBILITY
    return None


@dataclass
class _Draft:
    text: str
    category: RequirementCategory
    hard: bool
    credential: bool


def _draft(text: str, block_kind: _Kind | None) -> _Draft | None:
    original = text
    text = _strip_label(text)[:MAX_REQUIREMENT_CHARS].strip()
    if word_count(text) < 1 or len(text) < 3:
        return None
    if _DESCRIPTOR.match(text) and not _MUST_CUE.search(text) and _years_in(text) is None:
        return None  # a general description of the ideal person, not a checkable requirement
    category = _categorise(original, block_kind)  # the label ("Preferred: ...") is a cue
    if category is None:
        return None
    credential = bool(_CREDENTIAL_CUE.search(text)) and category is not RequirementCategory.RESPONSIBILITY
    obligation = bool(_OBLIGATION_CUE.search(text)) or block_kind is _Kind.MUST
    softened = bool(_NICE_CUE.search(original) or _EQUIVALENT_CUE.search(text))
    hard = False
    if credential and obligation and not softened and category in (
        RequirementCategory.MUST_HAVE,
        RequirementCategory.NICE_TO_HAVE,
    ):
        if category is RequirementCategory.MUST_HAVE:
            hard = True
    elif category is RequirementCategory.CONSTRAINT and bool(_OBLIGATION_CUE.search(text)) and not softened:
        hard = True
    return _Draft(text=text, category=category, hard=hard, credential=credential)


# =============================================================================
# Orchestration
# =============================================================================

_ID_PREFIX = {
    RequirementCategory.MUST_HAVE: "M",
    RequirementCategory.NICE_TO_HAVE: "N",
    RequirementCategory.CONSTRAINT: "C",
    RequirementCategory.RESPONSIBILITY: "RS",
}


def _domain_description(blocks: list[_Block], lines: list[str]) -> str | None:
    for block in blocks:
        if block.kind is _Kind.ABOUT:
            sentences = [s for line in merge_wrapped_lines(block.lines) for s in split_sentences(line)]
            text = clean_text(" ".join(sentences[:2]))
            if text:
                return text[:400]
    first = blocks[0]
    paragraph = [
        strip_bullet(l)
        for l in first.lines
        if word_count(l) >= 12 and not is_bullet(l) and not _NOT_DOMAIN.search(l)
        and not _INTRO_DUTY.match(l)
    ]
    if paragraph:
        return clean_text(" ".join(split_sentences(paragraph[0])[:2]))[:400] or None
    return None


def analyze_job_description(document: DocumentText) -> JobRequirement:
    """Turn job description text into a structured ``JobRequirement``."""
    raw_lines = [line.strip() for line in document.text.split("\n") if line.strip()]
    lines = merge_wrapped_lines(raw_lines)
    warnings: list[str] = list(document.warnings)
    blocks = _segment(lines)
    has_sections = any(b.kind in (_Kind.MUST, _Kind.NICE, _Kind.RESP, _Kind.CONSTRAINT) for b in blocks)

    title = _extract_title(lines)
    if title is None:
        title = "Untitled role"
        warnings.append("No job title could be identified; the role is labelled 'Untitled role'.")

    # --- Collect requirement drafts --------------------------------------------------------------
    drafts: list[_Draft] = []
    seen: set[str] = set()
    unclassified = 0
    responsibilities: list[str] = []

    for block in blocks:
        if block.kind in (_Kind.IGNORE, _Kind.ABOUT):
            continue
        intro = block.kind is None and has_sections and block is blocks[0]
        for item in _items_of(block.lines):
            if _PROTECTED_REQUEST.search(item) or _EXCLUSIONARY_WORDING.search(item):
                continue  # reported in the warnings below, never used as a requirement
            if intro:
                match = _INTRO_DUTY.match(item)
                if not match:
                    continue  # title, company line and introduction
                item = match.group("duty")
                draft = _draft(item, _Kind.RESP)
            else:
                draft = _draft(item, block.kind)
            if draft is None:
                if word_count(item) >= 6:
                    unclassified += 1
                continue
            key = " ".join(draft.text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            if draft.category is RequirementCategory.RESPONSIBILITY:
                responsibilities.append(draft.text)
            drafts.append(draft)

    protected_hits = sum(
        1
        for line in lines
        for sentence in split_sentences(strip_bullet(line))
        if _PROTECTED_REQUEST.search(sentence)
    )
    if protected_hits:
        warnings.append(
            f"{protected_hits} statement(s) in the posting refer to protected personal "
            "characteristics (such as gender, age, religion, marital status or nationality). "
            "They were not used as requirements, and HireLens AI does not score on them."
        )
    if _EXCLUSIONARY_WORDING.search(document.text):
        warnings.append(
            "The posting contains wording that may discourage some applicants or act as a proxy "
            "for age or background (for example 'young', 'digital native', 'recent graduate' or "
            "'native speaker'). Such statements are not used as requirements or scored; consider rewording."
        )
    if not has_sections:
        warnings.append(
            "The posting has no recognisable requirement or responsibility headings, so each "
            "statement was classified from its wording. Please review the classification."
        )
    if unclassified:
        warnings.append(
            f"{unclassified} statement(s) could not be classified as a requirement or "
            "responsibility and were ignored."
        )

    # --- Build requirements -------------------------------------------------------------------------
    counters = dict.fromkeys(_ID_PREFIX, 0)
    requirements: list[Requirement] = []
    truncated = False
    for category in (
        RequirementCategory.MUST_HAVE,
        RequirementCategory.NICE_TO_HAVE,
        RequirementCategory.CONSTRAINT,
        RequirementCategory.RESPONSIBILITY,
    ):
        limit = (
            MAX_RESPONSIBILITY_REQUIREMENTS
            if category is RequirementCategory.RESPONSIBILITY
            else MAX_REQUIREMENTS_PER_CATEGORY
        )
        chosen = [d for d in drafts if d.category is category]
        if len(chosen) > limit:
            truncated = truncated or category is not RequirementCategory.RESPONSIBILITY
            chosen = chosen[:limit]
        for draft in chosen:
            counters[category] += 1
            requirements.append(
                Requirement(
                    id=f"{_ID_PREFIX[category]}{counters[category]}",
                    text=draft.text,
                    category=category,
                    importance=_importance(category, draft.text, hard=draft.hard),
                    evidence_expected=_evidence_expected(category, draft.text, credential=draft.credential),
                    is_hard_constraint=draft.hard,
                    ambiguity_note=_ambiguity_note(draft.text, category),
                )
            )
    if truncated:
        warnings.append(
            f"The posting lists more than {MAX_REQUIREMENTS_PER_CATEGORY} items in a category; "
            "only the first were analysed."
        )

    # --- Experience expectation ----------------------------------------------------------------------------
    expectation = ExperienceExpectation()
    candidates: list[tuple[float, float | None, str]] = []
    ordered_texts = [d.text for d in drafts if d.category is RequirementCategory.MUST_HAVE]
    ordered_texts += [s for line in lines for s in split_sentences(line)]
    for sentence in ordered_texts:
        found = _years_in(sentence)
        if found is not None:
            candidates.append((found[0], found[1], sentence))
    if candidates:
        low, high, sentence = candidates[0]
        expectation = ExperienceExpectation(min_years=low, max_years=high, description=sentence[:300])
        if len({c[0] for c in candidates}) > 1:
            warnings.append(
                "Several different experience durations are mentioned (for example for different "
                "skills); the first listed in the must-have requirements was used as the overall "
                "expectation."
            )
    else:
        warnings.append("The posting does not state a required length of experience.")

    seniority, inferred_note = _seniority(title, document.text, expectation.min_years)
    if inferred_note:
        warnings.append(inferred_note)

    # --- Quality warnings ---------------------------------------------------------------------------------------
    must_count = counters[RequirementCategory.MUST_HAVE]
    if must_count == 0:
        warnings.append(
            "No must-have requirements could be identified. Scores for this role will have low "
            "confidence; consider adding a requirements section to the posting."
        )
    elif must_count < 3:
        warnings.append(
            f"Only {must_count} must-have requirement(s) were identified; the assessment may be "
            "less discriminating than usual."
        )
    if not responsibilities:
        warnings.append("No responsibilities could be identified in the posting.")

    return JobRequirement(
        title=title,
        seniority=seniority,
        experience_expectation=expectation,
        responsibilities=responsibilities,
        requirements=requirements,
        domain_description=_domain_description(blocks, lines),
        jd_warnings=list(dict.fromkeys(warnings)),
    )