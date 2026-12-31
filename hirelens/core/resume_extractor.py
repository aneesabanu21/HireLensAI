"""Rule-based resume profile extraction (Stage 1).

Works from document structure (headings, bullets, dates, separators), not from
profession-specific vocabularies, so it applies to any occupation. It is conservative:

* Fields that cannot be read with reasonable certainty stay empty and are reported in
  ``extraction_warnings``; nothing is invented.
* Skills are only those the resume states. Each carries a profile of *how* it appears
  (listed versus used in described work) so listed-only keywords can be discounted.
* The profile has no name, age, gender or similar field. Text passed in is expected to
  be redacted already; redaction markers are stripped from every extracted value.
* Gaps and overlaps in the employment timeline are reported as neutral facts.
"""

import re
from datetime import date

from hirelens.core._parsing import (
    clean_text,
    has_organisation_word,
    is_bullet,
    LEGAL_SUFFIXES,
    merge_wrapped_lines,
    split_top_level,
    strip_bullet,
    word_count,
)
from hirelens.enums import ResumeSection
from hirelens.ingestion.text_quality import assess_resume_structure
from hirelens.nlp.stuffing_detector import build_skill_mention, detect_stuffing
from hirelens.nlp.text_utils import (
    Section,
    content_tokens,
    has_quantification,
    is_descriptive_sentence,
    segment_sections,
)
from hirelens.nlp.timeline import ParsedDateRange, analyze_timeline, find_date_ranges
from hirelens.schemas import (
    AchievementEntry,
    CertificationEntry,
    DocumentText,
    EducationEntry,
    ExperienceEntry,
    ProjectEntry,
    ResumeProfile,
    SkillMention,
    TimelineSummary,
)

MAX_SKILLS = 80
MAX_ACHIEVEMENTS = 30
MAX_SUMMARY_CHARS = 600
MAX_HEADER_WORDS = 12

_OUTCOME = re.compile(
    r"\b(?:resulting in|resulted in|leading to|which led|achiev\w+|exceed\w+|surpass\w+|award\w*|"
    r"recogni[sz]ed|promoted|saved|reduc\w+|increas\w+|improv\w+|grew|boost\w+)\b",
    re.IGNORECASE,
)
_SKILL_LABEL_LINE = re.compile(
    r"^(?:key |core |technical |professional |soft )?(?:skills?|tools?|technologies|software|"
    r"languages|competenc\w+|proficienc\w+|expertise|systems)\s*[:\-\u2013]\s*(?P<items>.+)$",
    re.IGNORECASE,
)
_CATEGORY_LABEL = re.compile(r"^(?P<label>[A-Za-z][A-Za-z &/]{1,30}):\s*(?P<rest>\S.*)$")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_TITLE_SPLIT = re.compile(r"\s+(?:\||@|at|[\u2013\u2014-])\s+|\s*\|\s*|\s*[\u00b7\u2022]\s*", re.IGNORECASE)

_LONG_DEGREE = (
    r"bachelor(?:'?s)?|master(?:'?s)?|doctorate|doctor|diploma|associate(?:'?s)?|"
    r"postgraduate|undergraduate|certificate"
)
_SHORT_DEGREE = (
    r"[BM]\.\s?(?:Sc|A|S|E|Tech|Com|Ed|Eng|Des)\.?|Ph\.?\s?D\.?|"
    r"BS|MS|BA|MA|MD|JD|CPA|MBA|BSc|MSc|BBA|LLB|LLM|MBBS|BE|ME|BEd|MEd|BCom|MCom|BTech|MTech|PhD"
)
_DEGREE = re.compile(rf"(?:\b(?:{_LONG_DEGREE})\b|\b(?:{_SHORT_DEGREE})(?![A-Za-z]))", re.UNICODE)
_DEGREE_LONG_CI = re.compile(rf"\b(?:{_LONG_DEGREE})\b", re.IGNORECASE)
_INSTITUTION_WORDS = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic|universit\w+)\b", re.IGNORECASE
)


# =============================================================================
# Experience
# =============================================================================


def _split_header_parts(text: str) -> list[str]:
    parts = [p.strip(" ,;:()[]") for p in _TITLE_SPLIT.split(text)]
    expanded: list[str] = []
    for part in parts:
        expanded.extend(split_top_level(part, ","))
    merged: list[str] = []
    for part in expanded:
        part = clean_text(part)
        if not part:
            continue
        if merged and part.lower().strip(".") in LEGAL_SUFFIXES:
            merged[-1] = f"{merged[-1]}, {part}"
        else:
            merged.append(part)
    return merged


def _assign_title_and_org(parts: list[str]) -> tuple[str | None, str | None, float]:
    if not parts:
        return None, None, 0.4
    if len(parts) == 1:
        only = parts[0]
        if has_organisation_word(only):
            return None, only, 0.6
        return only, None, 0.6
    first, second = parts[0], parts[1]
    if has_organisation_word(first) and not has_organisation_word(second):
        first, second = second, first
    return first, second, 0.85


def _header_info(line: str, today: date) -> tuple[ParsedDateRange, str] | None:
    """Return (date range, remaining text) when the line is a role header."""
    if is_bullet(line):
        return None
    ranges = find_date_ranges(line, today)
    if not ranges:
        return None
    found = ranges[0]
    remainder = f"{line[: found.span[0]]} {line[found.span[1] :]}"
    remainder = clean_text(remainder.replace("()", " ").replace("[]", " "))
    if word_count(remainder) > MAX_HEADER_WORDS:
        return None
    if word_count(remainder) > 7 and is_descriptive_sentence(remainder):
        return None
    return found, remainder


def _is_achievement(text: str) -> bool:
    return has_quantification(text) or bool(_OUTCOME.search(text))


def _add_detail(entry: ExperienceEntry, text: str) -> None:
    cleaned = clean_text(strip_bullet(text))
    if not cleaned:
        return
    target = entry.achievements if _is_achievement(cleaned) else entry.responsibilities
    if cleaned not in target:
        target.append(cleaned)


def parse_experience(lines: list[str], today: date) -> list[ExperienceEntry]:
    """Split experience lines into role entries anchored on date ranges."""
    entries: list[ExperienceEntry] = []
    current: ExperienceEntry | None = None
    expect_extra_header_line = False
    seen_detail = False
    previous_short: list[str] = []

    for line in merge_wrapped_lines(lines):
        header = _header_info(line, today)
        if header is not None:
            date_range, remainder = header
            parts = _split_header_parts(remainder)
            if not parts and previous_short:
                parts = _split_header_parts(" | ".join(previous_short[-2:]))
            title, organisation, confidence = _assign_title_and_org(parts)
            current = ExperienceEntry(
                title=title,
                organization=organisation,
                start_date=date_range.start,
                end_date=None if date_range.is_current else date_range.end,
                is_current=date_range.is_current,
                raw_date_text=date_range.raw,
                confidence=confidence - (0.1 if date_range.is_approximate else 0.0),
            )
            entries.append(current)
            expect_extra_header_line = title is None or organisation is None
            seen_detail = False
            previous_short = []
            continue

        if line.endswith(":") and word_count(line) <= 4:
            continue  # a label such as "Key achievements:"

        is_detail = is_bullet(line) or word_count(line) > 8 or is_descriptive_sentence(line)
        if is_detail:
            if current is not None:
                _add_detail(current, line)
                seen_detail = True
            previous_short = []
            continue

        # A short, non-bullet line: either the missing title/organisation of the current
        # role, or the header text of the next role.
        cleaned = clean_text(line)
        if current is not None and expect_extra_header_line and not seen_detail:
            if current.title is None and not has_organisation_word(cleaned):
                current.title = cleaned
            elif current.organization is None:
                current.organization = cleaned
            elif current.title is None:
                current.title = cleaned
            current.confidence = min(0.85, current.confidence + 0.25)
            expect_extra_header_line = current.title is None or current.organization is None
        else:
            previous_short = [*previous_short, cleaned][-2:]

    return entries


def _unstructured_entry(lines: list[str]) -> ExperienceEntry:
    entry = ExperienceEntry(confidence=0.3)
    for line in merge_wrapped_lines(lines):
        _add_detail(entry, line)
    return entry


# =============================================================================
# Education
# =============================================================================


def _split_parts(text: str) -> list[str]:
    parts: list[str] = []
    for chunk in _TITLE_SPLIT.split(text):
        parts.extend(split_top_level(chunk, ",;"))
    return [clean_text(p) for p in parts if clean_text(p)]


def _year_in(text: str, today: date) -> int | None:
    years = [int(y) for y in _YEAR.findall(text)]
    years = [y for y in years if 1950 <= y <= today.year + 6]
    return years[-1] if years else None


def _degree_and_field(part: str) -> tuple[str, str | None] | None:
    match = _DEGREE.search(part) or _DEGREE_LONG_CI.search(part)
    if not match:
        return None
    head = match.group().strip()
    tail = part[match.end() :].strip(" .:-")
    lead = None
    lowered = tail.lower()
    if lowered.startswith("of "):
        lead, tail = "of", tail[3:].strip()
    elif lowered.startswith("in "):
        lead, tail = "in", tail[3:].strip()
    tail = re.sub(r"\(?(?:19|20)\d{2}\)?", "", tail).strip(" ,.-")
    if lead == "in":
        return head, tail or None
    if lead == "of":
        if " in " in f" {tail} ":
            before, _, after = tail.rpartition(" in ")
            return f"{head} of {before.strip()}", after.strip() or None
        return (f"{head} of {tail}" if tail else head), None
    if tail and word_count(tail) <= 6 and not _INSTITUTION_WORDS.search(tail):
        return head, tail
    return head, None


def parse_education(lines: list[str], today: date) -> list[EducationEntry]:
    entries: list[EducationEntry] = []
    cleaned_lines = [strip_bullet(line) for line in merge_wrapped_lines(lines)]
    index = 0
    while index < len(cleaned_lines):
        line = cleaned_lines[index]
        index += 1
        has_degree = bool(_DEGREE.search(line) or _DEGREE_LONG_CI.search(line))
        has_institution = bool(_INSTITUTION_WORDS.search(line))
        if not has_degree and not has_institution:
            continue
        # A degree line followed by an institution-only line describes one entry.
        if has_degree and not has_institution and index < len(cleaned_lines):
            following = cleaned_lines[index]
            if _INSTITUTION_WORDS.search(following) and not (
                _DEGREE.search(following) or _DEGREE_LONG_CI.search(following)
            ):
                line = f"{line} | {following}"
                index += 1
                has_institution = True
        parts = _split_parts(line)
        degree = field = institution = None
        for part in parts:
            result = _degree_and_field(part) if degree is None else None
            if result is not None:
                degree, field = result
                continue
            if institution is None and _INSTITUTION_WORDS.search(part):
                institution = part
        if institution is None and degree is not None:
            for part in parts:
                if (
                    part != degree
                    and degree not in part
                    and not _YEAR.fullmatch(part)
                    and word_count(part) >= 2
                    and (field is None or field not in part)
                ):
                    institution = part
                    break
        if degree is not None and field is None:
            for part in parts:
                if (
                    part != degree
                    and degree not in part
                    and part != institution
                    and not _YEAR.search(part)
                    and not _INSTITUTION_WORDS.search(part)
                    and 1 <= word_count(part) <= 5
                ):
                    field = part
                    break
        if institution:
            institution = clean_text(re.sub(r"\(\s*\)", "", _YEAR.sub("", institution))) or None
        entries.append(
            EducationEntry(
                degree=clean_text(degree) if degree else None,
                field_of_study=clean_text(field) if field else None,
                institution=institution,
                year_completed=_year_in(line, today),
                confidence=0.8 if degree and institution else 0.6,
            )
        )
    return entries


# =============================================================================
# Certifications, projects, achievements, summary
# =============================================================================

_CERT_SPLIT = re.compile(r"\s+(?:-|\u2013|\u2014|\||by|from)\s+", re.IGNORECASE)


def parse_certifications(lines: list[str], today: date) -> list[CertificationEntry]:
    items: list[str] = []
    for line in merge_wrapped_lines(lines):
        text = strip_bullet(line)
        pieces = split_top_level(text, ";")
        for piece in pieces:
            comma_parts = split_top_level(piece, ",")
            short = all(word_count(p) <= 6 and not _YEAR.fullmatch(p) for p in comma_parts)
            items.extend(comma_parts if len(comma_parts) > 1 and short else [piece])

    certifications: list[CertificationEntry] = []
    seen: set[str] = set()
    for item in items:
        year = _year_in(item, today)
        stripped = clean_text(re.sub(r"\(?\b(?:19|20)\d{2}\b\)?", "", item))
        parts = [p for p in _CERT_SPLIT.split(stripped) if clean_text(p)]
        name = clean_text(parts[0]) if parts else ""
        issuer = clean_text(parts[1]) if len(parts) > 1 else None
        if not name or word_count(name) == 0 or name.lower() in seen:
            continue
        seen.add(name.lower())
        certifications.append(
            CertificationEntry(name=name, issuer=issuer or None, year=year, confidence=0.8)
        )
    return certifications


_PROJECT_TOOLS = re.compile(
    r"^(?:tools?|technologies|tech stack|skills|methods|stack)\s*(?:used)?\s*:\s*(?P<items>.+)$",
    re.IGNORECASE,
)


def parse_projects(lines: list[str]) -> list[ProjectEntry]:
    projects: list[ProjectEntry] = []
    current: ProjectEntry | None = None
    descriptions: dict[int, list[str]] = {}

    def finish() -> None:
        if current is not None and id(current) in descriptions:
            text = " ".join(descriptions[id(current)])
            if text:
                current.description = text[:600]

    for line in merge_wrapped_lines(lines):
        tools = _PROJECT_TOOLS.match(strip_bullet(line))
        if tools and current is not None:
            current.skills_used.extend(split_top_level(clean_text(tools.group("items")), ",;|"))
            continue
        detail = is_bullet(line) or word_count(line) > 12 or is_descriptive_sentence(line)
        if not detail and not line.endswith(":") and not line.endswith("."):
            finish()
            name = clean_text(re.sub(r"\(?\b(?:19|20)\d{2}\b.*$", "", line)) or clean_text(line)
            current = ProjectEntry(name=name, confidence=0.7)
            projects.append(current)
            continue
        if line.endswith(":") and word_count(line) <= 4:
            continue
        text = clean_text(strip_bullet(line))
        if not text:
            continue
        if current is None:
            current = ProjectEntry(confidence=0.5)
            projects.append(current)
        if _is_achievement(text):
            current.outcomes.append(text)
        else:
            descriptions.setdefault(id(current), []).append(text)
    finish()
    return [p for p in projects if p.name or p.description or p.outcomes]


def parse_achievements(lines: list[str], section: ResumeSection) -> list[AchievementEntry]:
    achievements: list[AchievementEntry] = []
    for line in merge_wrapped_lines(lines):
        text = clean_text(strip_bullet(line))
        if text and not text.endswith(":"):
            achievements.append(
                AchievementEntry(
                    text=text,
                    has_quantification=has_quantification(text),
                    source_section=section,
                    confidence=0.9 if section is ResumeSection.ACHIEVEMENTS else 0.8,
                )
            )
    return achievements


def _summary_text(sections: list[Section]) -> str | None:
    lines: list[str] = []
    for section in sections:
        if section.section is ResumeSection.SUMMARY:
            lines.extend(strip_bullet(line) for line in merge_wrapped_lines(section.lines))
    text = clean_text(" ".join(lines))
    if not text:
        return None
    return text if len(text) <= MAX_SUMMARY_CHARS else text[: MAX_SUMMARY_CHARS - 1].rstrip() + "\u2026"


# =============================================================================
# Skills
# =============================================================================


def _skill_candidates(sections: list[Section]) -> list[str]:
    candidates: list[str] = []

    def add_from(text: str) -> None:
        for item in split_top_level(text, ",;|\u2022\u00b7\u25aa\u25cf"):
            item = clean_text(strip_bullet(item)).rstrip(".")
            item = re.sub(r"^(?:and|&)\s+", "", item, flags=re.IGNORECASE)
            if not item or not any(c.isalpha() for c in item):
                continue
            if word_count(item) > 6 or len(item) > 60 or is_descriptive_sentence(item):
                continue
            candidates.append(item)

    for section in sections:
        for line in merge_wrapped_lines(section.lines):
            text = strip_bullet(line)
            if section.section is ResumeSection.SKILLS:
                label = _CATEGORY_LABEL.match(text)
                if label and word_count(label.group("label")) <= 3:
                    text = label.group("rest")
                add_from(text)
            else:
                labelled = _SKILL_LABEL_LINE.match(text)
                if labelled:
                    add_from(labelled.group("items"))
    return candidates


def build_skills(
    sections: list[Section], extra_candidates: list[str] | None = None
) -> tuple[list[SkillMention], list[str]]:
    """Build skill mentions for items the resume states. Returns (skills, warnings)."""
    warnings: list[str] = []
    seen: set[str] = set()
    names: list[str] = []
    for item in [*_skill_candidates(sections), *(extra_candidates or [])]:
        key = " ".join(content_tokens(item)) or item.lower()
        if key in seen:
            continue
        seen.add(key)
        names.append(item)
    if len(names) > MAX_SKILLS:
        warnings.append(
            f"{len(names)} skills were listed; only the first {MAX_SKILLS} were analysed."
        )
        names = names[:MAX_SKILLS]

    skills: list[SkillMention] = []
    for name in names:
        mention = build_skill_mention(name, sections)
        if mention.total_mentions == 0:
            mention = mention.model_copy(
                update={"listed_in_skills_section": True, "total_mentions": 1, "confidence": 0.5}
            )
        skills.append(mention)
    return skills, warnings


# =============================================================================
# Orchestration
# =============================================================================


def _lines_of(sections: list[Section], kind: ResumeSection) -> list[str]:
    lines: list[str] = []
    for section in sections:
        if section.section is kind:
            lines.extend(section.lines)
    return lines


def _dedupe_achievements(items: list[AchievementEntry]) -> list[AchievementEntry]:
    seen: set[str] = set()
    unique: list[AchievementEntry] = []
    for item in items:
        key = " ".join(content_tokens(item.text)) or item.text.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:MAX_ACHIEVEMENTS]


def _without_imprecise_gaps(
    summary: TimelineSummary, experiences: list[ExperienceEntry], today: date
) -> tuple[TimelineSummary, str | None]:
    """Drop short gaps whose boundary comes from a year-only date.

    A year-only date such as "2018" is placed at mid-year, so a gap of a few months next to
    it may not exist at all. Gaps of more than a year are still reported.
    """
    approximate: set[date] = set()
    for entry in experiences:
        parsed = find_date_ranges(entry.raw_date_text or "", today)
        if parsed and parsed[0].start_precision == "year":
            approximate.add(parsed[0].start)
        if parsed and parsed[0].end_precision == "year":
            approximate.add(parsed[0].end)
    kept = [
        gap
        for gap in summary.gaps
        if gap.months > 12 or not ({gap.start, gap.end} & approximate)
    ]
    if len(kept) == len(summary.gaps):
        return summary, None
    return (
        summary.model_copy(update={"gaps": kept}),
        "Some employment dates are given as years only, so gaps shorter than a year "
        "next to them are not reported.",
    )


def extract_resume_profile(document: DocumentText, *, today: date | None = None) -> ResumeProfile:
    """Build a structured, anonymised profile from (already redacted) resume text."""
    today = today or date.today()
    text = document.text
    sections = segment_sections(text)
    structure = assess_resume_structure(text)
    warnings: list[str] = list(document.warnings)

    # --- Experience ---------------------------------------------------------------
    experience_lines = _lines_of(sections, ResumeSection.EXPERIENCE)
    if not experience_lines and find_date_ranges(text, today):
        for section in sections:
            if section.section in (ResumeSection.UNKNOWN, ResumeSection.OTHER):
                experience_lines.extend(section.lines)
    experiences = parse_experience(experience_lines, today) if experience_lines else []
    if experience_lines and not experiences:
        experiences = [_unstructured_entry(experience_lines)]
        warnings.append(
            "Work experience was found, but individual roles and dates could not be separated. "
            "The text is kept as one unstructured entry; please review it manually."
        )
    low_detail = [e for e in experiences if e.title is None or e.organization is None]
    if low_detail and experiences and experiences[0].confidence > 0.3:
        warnings.append(
            f"{len(low_detail)} role(s) have an unclear job title or organisation; "
            "please verify them against the original resume."
        )

    # --- Other sections -------------------------------------------------------------
    education = parse_education(_lines_of(sections, ResumeSection.EDUCATION), today)
    certifications = parse_certifications(_lines_of(sections, ResumeSection.CERTIFICATIONS), today)
    projects = parse_projects(_lines_of(sections, ResumeSection.PROJECTS))

    achievements = parse_achievements(
        _lines_of(sections, ResumeSection.ACHIEVEMENTS), ResumeSection.ACHIEVEMENTS
    )
    for entry in experiences:
        achievements.extend(
            AchievementEntry(
                text=text_,
                has_quantification=has_quantification(text_),
                source_section=ResumeSection.EXPERIENCE,
                confidence=0.8,
            )
            for text_ in entry.achievements
        )
    achievements = _dedupe_achievements(achievements)

    # --- Skills -----------------------------------------------------------------------
    project_tools = [tool for project in projects for tool in project.skills_used]
    skills, skill_warnings = build_skills(sections, project_tools)
    warnings.extend(skill_warnings)
    if not any(s.section is ResumeSection.SKILLS for s in sections) and not skills:
        warnings.append(
            "No skills section was found. Skills are only recognised when the resume lists them; "
            "work described elsewhere is still used as evidence during matching."
        )

    # --- Timeline -----------------------------------------------------------------------
    timeline = analyze_timeline(experiences, today=today)
    warnings.extend(timeline.warnings)
    timeline_summary, year_only_note = _without_imprecise_gaps(timeline.summary, experiences, today)
    if year_only_note:
        warnings.append(year_only_note)
    if experiences and all(e.start_date is None for e in experiences) and experiences[0].confidence > 0.3:
        warnings.append("No employment dates could be read, so tenure and recency are unknown.")

    # --- Keyword-stuffing signals (neutral wording) ---------------------------------------------
    stuffing = detect_stuffing(text)
    warnings.extend(stuffing.messages)

    # --- Missing sections ---------------------------------------------------------------------------
    missing: list[ResumeSection] = []
    if not experiences:
        missing.append(ResumeSection.EXPERIENCE)
    if not education and ResumeSection.EDUCATION not in structure.found_sections:
        missing.append(ResumeSection.EDUCATION)
    if not skills and ResumeSection.SKILLS not in structure.found_sections:
        missing.append(ResumeSection.SKILLS)
    if ResumeSection.EXPERIENCE in missing:
        warnings.append(
            "No work experience could be identified. The resume may be incomplete, use "
            "non-standard headings, or describe experience only in free text."
        )
    if ResumeSection.EDUCATION in missing:
        warnings.append("No education information was found.")

    # --- Confidence ------------------------------------------------------------------------------------
    core_found = 3 - len(missing)
    dated = [e for e in experiences if e.start_date is not None]
    dated_ratio = len(dated) / len(experiences) if experiences else 0.0
    average_entry = (
        sum(e.confidence for e in experiences) / len(experiences) if experiences else 0.0
    )
    confidence = (
        0.35 * document.quality_score
        + 0.25 * (core_found / 3)
        + 0.25 * dated_ratio
        + 0.15 * average_entry
    )
    if timeline.contradictions:
        confidence -= 0.1
    confidence = round(max(0.05, min(0.95, confidence)), 2)

    return ResumeProfile(
        summary=_summary_text(sections),
        skills=skills,
        experiences=experiences,
        education=education,
        projects=projects,
        certifications=certifications,
        achievements=achievements,
        timeline=timeline_summary,
        missing_sections=missing,
        extraction_warnings=list(dict.fromkeys(warnings)),
        contradictions=list(timeline.contradictions),
        extraction_confidence=confidence,
    )