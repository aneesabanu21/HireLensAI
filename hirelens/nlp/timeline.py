"""Date-range parsing and employment timeline analysis.

Principles:

* Facts, not judgements. Gaps, overlaps and short stints are reported as neutral
  facts for interview questions. The scoring engine must not penalise gaps: they
  can reflect caregiving, health, study or contract work.
* Honest precision. A year-only date ("2018") is placed at mid-year and marked as
  year precision, so "2018 - 2021" is about three years, not an invented exact span.
* Contradictions are surfaced, not hidden: an end date before a start date, or a
  role that starts in the future, is reported and excluded from totals.
* Deterministic. Callers pass ``today`` so results never depend on the clock.
"""

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from hirelens.schemas import ExperienceEntry, TimelineGap, TimelineSummary

Precision = Literal["month", "year", "present"]

DAYS_PER_MONTH = 30.4375
DEFAULT_GAP_THRESHOLD_MONTHS = 3.0
DEFAULT_RECENCY_HALF_LIFE_MONTHS = 48.0

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_NAME = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_YEAR = r"(?:19|20)\d{2}"
_PRESENT = (
    r"(?:present|currently|current|now|ongoing|till[ \t]+date|to[ \t]+date|"
    r"till[ \t]+now|till[ \t]+present|today|date)\b"
)
_DATE = (
    rf"(?:{_MONTH_NAME}\.?[ \t,'\u2019-]*{_YEAR}"
    rf"|(?:0?[1-9]|1[0-2])[/.-]{_YEAR}"
    rf"|{_YEAR}[/.-](?:0[1-9]|1[0-2])"
    rf"|{_YEAR})"
)
_SEPARATOR = r"(?:-|\u2013|\u2014|~|\bto\b|\buntil\b|\btill\b|\bthrough\b|\bthru\b)"
_RANGE = re.compile(
    rf"(?<![\d/])(?P<start>{_DATE})[ \t]*{_SEPARATOR}[ \t]*(?P<end>{_DATE}|{_PRESENT})(?![\d/])",
    re.IGNORECASE,
)
_PRESENT_ONLY = re.compile(_PRESENT, re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ParsedDateRange:
    """A date range found in text."""

    start: date
    end: date
    is_current: bool
    start_precision: Precision
    end_precision: Precision
    raw: str
    span: tuple[int, int]

    @property
    def is_consistent(self) -> bool:
        return self.end >= self.start

    @property
    def months(self) -> float:
        return months_between(self.start, self.end)

    @property
    def is_approximate(self) -> bool:
        return "year" in (self.start_precision, self.end_precision)


def months_between(start: date, end: date) -> float:
    """Months from ``start`` to ``end`` (never negative), to one decimal place."""
    return round(max(0.0, (end - start).days / DAYS_PER_MONTH), 1)


def _parse_single(text: str, *, is_end: bool, today: date) -> tuple[date, Precision]:
    cleaned = text.strip().lower()
    if _PRESENT_ONLY.fullmatch(cleaned):
        return today, "present"

    year_match = re.search(_YEAR, cleaned)
    assert year_match is not None  # guaranteed by the range regex
    year = int(year_match.group())

    month: int | None = None
    name = re.match(r"[a-z]+", cleaned)
    if name:
        month = _MONTHS[name.group()[:3]]
    else:
        numeric = re.fullmatch(r"(\d{1,2})[/.-](\d{4})", cleaned)
        iso = re.fullmatch(r"(\d{4})[/.-](\d{2})", cleaned)
        if numeric:
            month = int(numeric.group(1))
        elif iso:
            month = int(iso.group(2))

    if month is None:
        if is_end and year == today.year:
            return min(date(year, 7, 1), today), "year"
        return date(year, 7, 1), "year"
    if is_end:
        return date(year, month, calendar.monthrange(year, month)[1]), "month"
    return date(year, month, 1), "month"


def _to_range(match: re.Match[str], today: date) -> ParsedDateRange:
    start, start_precision = _parse_single(match.group("start"), is_end=False, today=today)
    end_text = match.group("end")
    end, end_precision = _parse_single(end_text, is_end=True, today=today)
    return ParsedDateRange(
        start=start,
        end=end,
        is_current=end_precision == "present",
        start_precision=start_precision,
        end_precision=end_precision,
        raw=match.group().strip(),
        span=match.span(),
    )


def find_date_ranges(text: str, today: date) -> list[ParsedDateRange]:
    """Find every date range in ``text`` (for example ``Jan 2020 - Mar 2022``)."""
    return [_to_range(m, today) for m in _RANGE.finditer(text)]


def parse_date_range(text: str, today: date) -> ParsedDateRange | None:
    """Parse the first date range in ``text``, or return ``None`` if there is none."""
    match = _RANGE.search(text)
    return _to_range(match, today) if match else None


def recency_factor(
    end: date, today: date, half_life_months: float = DEFAULT_RECENCY_HALF_LIFE_MONTHS
) -> float:
    """Weight (0-1) for how recent experience is: 1.0 now, 0.5 after one half-life."""
    if half_life_months <= 0:
        raise ValueError("half_life_months must be positive.")
    return round(0.5 ** (months_between(end, today) / half_life_months), 4)


# --- Timeline analysis ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TenureStats:
    """Durations of dated roles. Descriptive only; never a verdict on the candidate."""

    role_count: int
    average_months: float
    shortest_months: float
    longest_months: float


@dataclass(frozen=True, slots=True)
class TimelineAnalysis:
    summary: TimelineSummary
    contradictions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    months_since_last_role: float | None = None
    tenure: TenureStats | None = None
    roles_without_dates: int = 0
    intervals: tuple[tuple[date, date, str], ...] = field(default_factory=tuple)


def _label(entry: ExperienceEntry, index: int) -> str:
    return entry.title or entry.organization or f"Role {index + 1}"


def analyze_timeline(
    entries: Sequence[ExperienceEntry],
    *,
    today: date,
    gap_threshold_months: float = DEFAULT_GAP_THRESHOLD_MONTHS,
) -> TimelineAnalysis:
    """Compute total experience, gaps, overlaps and contradictions from dated roles."""
    contradictions: list[str] = []
    warnings: list[str] = []
    missing_dates = 0
    intervals: list[tuple[date, date, str]] = []

    for index, entry in enumerate(entries):
        label = _label(entry, index)
        start, end = entry.start_date, entry.end_date
        if entry.is_current and end is None:
            end = today
        if start is None or end is None:
            missing_dates += 1
            continue
        if start > today + timedelta(days=31):
            contradictions.append(f"'{label}': the start date ({start:%b %Y}) is in the future.")
            continue
        if end < start:
            contradictions.append(f"'{label}': the end date is before the start date.")
            continue
        if end > today and not entry.is_current:
            warnings.append(f"'{label}': the end date ({end:%b %Y}) is in the future; counted up to today.")
            end = today
        intervals.append((start, end, label))

    if missing_dates:
        warnings.append(f"{missing_dates} role(s) have no usable dates and were left out of the timeline.")

    if not intervals:
        return TimelineAnalysis(
            summary=TimelineSummary(),
            contradictions=tuple(contradictions),
            warnings=tuple(warnings),
            roles_without_dates=missing_dates,
        )

    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))

    overlaps: list[str] = []
    for i, (start_a, end_a, label_a) in enumerate(ordered):
        for start_b, end_b, label_b in ordered[i + 1 :]:
            if start_b >= end_a:
                break
            overlap = months_between(max(start_a, start_b), min(end_a, end_b))
            if overlap > 1.0:
                overlaps.append(f"'{label_a}' and '{label_b}' overlap by about {overlap:.0f} month(s).")

    merged: list[list[date]] = []
    for start, end, _ in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    total = sum(months_between(s, e) for s, e in merged)
    gaps = [
        TimelineGap(start=prev[1], end=nxt[0], months=months_between(prev[1], nxt[0]))
        for prev, nxt in zip(merged, merged[1:], strict=False)
        if months_between(prev[1], nxt[0]) > gap_threshold_months
    ]

    currently_employed = any(entry.is_current for entry in entries)
    latest_end = max(end for _, end, _ in ordered)
    durations = [months_between(s, e) for s, e, _ in ordered]

    return TimelineAnalysis(
        summary=TimelineSummary(
            total_experience_months=round(total, 1),
            earliest_start=ordered[0][0],
            latest_end=latest_end,
            currently_employed=currently_employed,
            gaps=gaps,
            overlaps=overlaps,
        ),
        contradictions=tuple(contradictions),
        warnings=tuple(warnings),
        months_since_last_role=0.0 if currently_employed else months_between(latest_end, today),
        tenure=TenureStats(
            role_count=len(durations),
            average_months=round(sum(durations) / len(durations), 1),
            shortest_months=min(durations),
            longest_months=max(durations),
        ),
        roles_without_dates=missing_dates,
        intervals=tuple(ordered),
    )