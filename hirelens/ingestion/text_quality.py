"""Text quality and completeness checks for extracted documents.

These checks never change the text. They produce a quality score (0-1) and
human-readable warnings that flow into the decision engine's data-quality gate,
so a poorly extracted resume is routed to human review instead of being scored
as if it were complete.

The structure checks use only generic resume *section* vocabulary (experience,
education, skills...), never industry-specific skills or job titles.
"""

import re
import unicodedata
from dataclasses import dataclass

from hirelens.config import INPUT_LIMITS, InputLimits
from hirelens.enums import ResumeSection
from hirelens.errors import (
    InsufficientJobDescriptionError,
    InsufficientResumeError,
    UnreadableDocumentError,
)
from hirelens.schemas import DocumentText

# Below this score the extracted text is treated as unusable rather than scored.
UNUSABLE_QUALITY_THRESHOLD = 0.20

_PUA_RANGE = range(0xE000, 0xF900)
_SMALL_WORDS = frozenset({"and", "of", "the", "&", "for", "in", "to"})
_ALLOWED_SINGLE_LETTERS = frozenset({"a", "i"})


@dataclass(frozen=True, slots=True)
class TextQualityReport:
    """Result of :func:`assess_text_quality`."""

    score: float
    warnings: tuple[str, ...]
    char_count: int
    word_count: int
    alpha_ratio: float
    garbled_ratio: float
    single_letter_ratio: float


def _is_garbled(ch: str) -> bool:
    if ch == "\ufffd" or ord(ch) in _PUA_RANGE:
        return True
    return unicodedata.category(ch) in {"Cc", "Cn", "Co", "Cs"} and ch not in "\n\t"


def assess_text_quality(
    text: str, *, page_count: int | None = None, empty_pages: int = 0
) -> TextQualityReport:
    """Score how trustworthy extracted text looks.

    Args:
        text: Normalised extracted text.
        page_count: Number of pages (PDFs only).
        empty_pages: Pages that yielded no text (PDFs only).
    """
    warnings: list[str] = []
    non_space = [ch for ch in text if not ch.isspace()]
    total = len(non_space)
    words = re.findall(r"\w+", text)
    word_count = len(words)

    if total == 0:
        return TextQualityReport(0.0, ("No text was extracted.",), 0, 0, 0.0, 0.0, 0.0)

    alpha_ratio = sum(ch.isalpha() for ch in non_space) / total
    garbled_ratio = sum(_is_garbled(ch) for ch in non_space) / total
    single_letters = [
        w for w in words if len(w) == 1 and w.isalpha() and w.lower() not in _ALLOWED_SINGLE_LETTERS
    ]
    single_letter_ratio = len(single_letters) / word_count if word_count >= 20 else 0.0

    score = 1.0

    if word_count < 20:
        score -= 0.40
        warnings.append("Very little text was extracted; the document may be incomplete.")
    elif word_count < 60:
        score -= 0.15
        warnings.append("The extracted text is short; some content may be missing.")

    if garbled_ratio > 0.02:
        score -= min(0.70, garbled_ratio * 10)
        warnings.append(
            f"About {garbled_ratio:.0%} of the extracted characters look corrupted "
            "(unreadable symbols). Try a different file format."
        )

    if alpha_ratio < 0.50:
        score -= min(0.40, 0.50 - alpha_ratio)
        warnings.append("Less than half of the extracted characters are letters; the text may be garbled.")

    if single_letter_ratio > 0.25:
        score -= 0.30
        warnings.append(
            "The text appears letter-spaced (for example 'S a l e s'), a common PDF extraction "
            "problem. Words may not be recognised correctly."
        )

    if page_count and empty_pages:
        fraction = empty_pages / page_count
        score -= 0.30 * fraction
        warnings.append(
            f"{empty_pages} of {page_count} page(s) contained no extractable text "
            "(possibly scanned images). Content on those pages was not assessed."
        )

    line_count = len([ln for ln in text.splitlines() if ln.strip()])
    if line_count <= 1 and word_count > 150:
        score -= 0.15
        warnings.append("The text has no line breaks; document layout may have been lost.")

    letters = [ch for ch in non_space if ch.isalpha()]
    if letters:
        latin = sum(1 for ch in letters if ch.isascii() or "\u00c0" <= ch <= "\u024f")
        if latin / len(letters) < 0.60:
            warnings.append(
                "Most of the text is not in Latin script. The rule-based fallback is tuned "
                "for English, so results may be less reliable."
            )

    return TextQualityReport(
        score=round(max(0.0, min(1.0, score)), 2),
        warnings=tuple(warnings),
        char_count=len(text),
        word_count=word_count,
        alpha_ratio=round(alpha_ratio, 3),
        garbled_ratio=round(garbled_ratio, 3),
        single_letter_ratio=round(single_letter_ratio, 3),
    )


# --- Resume structure ---------------------------------------------------------

_HEADING_TOKENS: dict[ResumeSection, frozenset[str]] = {
    ResumeSection.SUMMARY: frozenset({"summary", "objective", "profile", "about"}),
    ResumeSection.SKILLS: frozenset({"skills", "competencies", "expertise"}),
    ResumeSection.EXPERIENCE: frozenset({"experience", "employment"}),
    ResumeSection.EDUCATION: frozenset({"education", "qualifications", "academics", "academic"}),
    ResumeSection.PROJECTS: frozenset({"projects"}),
    ResumeSection.CERTIFICATIONS: frozenset(
        {"certifications", "certification", "certificates", "licenses", "licences", "licensure"}
    ),
    ResumeSection.ACHIEVEMENTS: frozenset(
        {"achievements", "accomplishments", "awards", "honors", "honours"}
    ),
}

_DATE_RANGE = re.compile(
    r"\b(?:19|20)\d{2}\s*(?:-|\u2013|\u2014|to)\s*(?:(?:19|20)\d{2}|present|current|now|ongoing)\b",
    re.IGNORECASE,
)

CORE_SECTIONS: tuple[ResumeSection, ...] = (
    ResumeSection.EXPERIENCE,
    ResumeSection.EDUCATION,
    ResumeSection.SKILLS,
)


@dataclass(frozen=True, slots=True)
class ResumeStructureReport:
    """Which standard sections a resume appears to contain."""

    found_sections: tuple[ResumeSection, ...]
    missing_sections: tuple[ResumeSection, ...]
    has_dated_roles: bool
    warnings: tuple[str, ...]


def classify_heading(line: str) -> ResumeSection | None:
    """Return the section a line is a heading for, or ``None`` if it is not a heading.

    A heading is a short line (at most five words) that is title-cased or upper-case
    (or ends with a colon) and contains a section keyword. This avoids treating
    sentences such as "Experience with budgeting" as headings.
    """
    cleaned = line.strip().lstrip("-*\u2022\u25aa\u25cf>#| ").rstrip()
    if not cleaned or len(cleaned) > 60:
        return None
    ends_with_colon = cleaned.endswith(":")
    cleaned = cleaned.rstrip(":").strip()
    cleaned = cleaned.replace("&", " and ")
    words = re.findall(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*", cleaned)
    if not words or len(words) > 5 or re.search(r"[.!?]$", cleaned):
        return None
    significant = [w for w in words if w.lower() not in _SMALL_WORDS]
    shaped = ends_with_colon or all(w[0].isupper() for w in significant)
    if not shaped:
        return None
    lowered = {w.lower() for w in words}
    for section, tokens in _HEADING_TOKENS.items():
        if lowered & tokens:
            return section
    return None


def assess_resume_structure(text: str) -> ResumeStructureReport:
    """Detect which core resume sections are present and warn about gaps."""
    found: list[ResumeSection] = []
    for line in text.splitlines():
        section = classify_heading(line)
        if section is not None and section not in found:
            found.append(section)

    has_dated_roles = bool(_DATE_RANGE.search(text))
    warnings: list[str] = []

    if ResumeSection.EXPERIENCE not in found:
        if has_dated_roles:
            found.append(ResumeSection.EXPERIENCE)  # inferred from dated roles
        else:
            warnings.append(
                "No work-experience section or dated roles were found. The resume may be "
                "incomplete or use non-standard headings."
            )
    if ResumeSection.EDUCATION not in found:
        warnings.append("No education section was found.")
    if ResumeSection.SKILLS not in found:
        warnings.append("No dedicated skills section was found; skills will be inferred from described work.")

    missing = tuple(s for s in CORE_SECTIONS if s not in found)
    return ResumeStructureReport(
        found_sections=tuple(found),
        missing_sections=missing,
        has_dated_roles=has_dated_roles,
        warnings=tuple(warnings),
    )


# --- Sufficiency gates --------------------------------------------------------


def _require_readable(doc: DocumentText) -> None:
    if doc.quality_score < UNUSABLE_QUALITY_THRESHOLD:
        raise UnreadableDocumentError(
            "The extracted text is too corrupted or incomplete to assess reliably.",
            hint="Please upload a different version of the file (for example DOCX or TXT) "
            "or paste the text directly.",
        )


def require_sufficient_resume(doc: DocumentText, limits: InputLimits = INPUT_LIMITS) -> None:
    """Raise if a resume has too little usable text to assess."""
    _require_readable(doc)
    if len(doc.text.strip()) < limits.min_resume_chars:
        raise InsufficientResumeError(
            f"The resume contains fewer than {limits.min_resume_chars} characters of text.",
            hint="Please provide the full resume, or paste its text directly.",
        )


def require_sufficient_jd(doc: DocumentText, limits: InputLimits = INPUT_LIMITS) -> None:
    """Raise if a job description has too little text to analyse."""
    _require_readable(doc)
    if len(doc.text.strip()) < limits.min_jd_chars:
        raise InsufficientJobDescriptionError(
            f"The job description contains fewer than {limits.min_jd_chars} characters of text.",
            hint="Please add the responsibilities and requirements for the role.",
        )