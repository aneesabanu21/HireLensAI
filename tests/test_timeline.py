"""Tests for hirelens.nlp.timeline."""

from datetime import date

import pytest

from hirelens.nlp.timeline import (
    analyze_timeline,
    find_date_ranges,
    months_between,
    parse_date_range,
    recency_factor,
)
from hirelens.schemas import ExperienceEntry

TODAY = date(2026, 12, 17)


def role(title, start, end=None, current=False):
    return ExperienceEntry(title=title, start_date=start, end_date=end, is_current=current)


# --- Parsing -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "months", "start_precision", "end_precision"),
    [
        ("Jan 2020 - Mar 2022", 27, "month", "month"),
        ("January 2020 \u2013 March 2022", 27, "month", "month"),
        ("2018-2021", 36, "year", "year"),
        ("2018 to 2021", 36, "year", "year"),
        ("03/2019 - 05/2021", 27, "month", "month"),
        ("2019-03 to 2020-06", 16, "month", "month"),
        ("Sept 2015 \u2014 Dec 2016", 16, "month", "month"),
        ("1/2019 - 3/2021", 27, "month", "month"),
        ("Jan. 2020 until Jun 2020", 6, "month", "month"),
        ("(2018 - 2021)", 36, "year", "year"),
        ("2018 - Mar 2020", 21, "year", "month"),
    ],
)
def test_formats_are_parsed(text, months, start_precision, end_precision):
    parsed = parse_date_range(text, TODAY)
    assert parsed is not None
    assert parsed.months == pytest.approx(months, abs=1.0)
    assert (parsed.start_precision, parsed.end_precision) == (start_precision, end_precision)
    assert parsed.is_current is False


@pytest.mark.parametrize("marker", ["Present", "present", "Current", "currently", "Now", "ongoing", "to date", "till date"])
def test_open_ended_ranges_end_today(marker):
    parsed = parse_date_range(f"Mar 2021 - {marker}", TODAY)
    assert parsed is not None and parsed.is_current is True
    assert parsed.end == TODAY and parsed.end_precision == "present"


def test_jan_to_date():
    parsed = parse_date_range("Jan. 2020 to date", TODAY)
    assert parsed is not None and parsed.is_current


@pytest.mark.parametrize(
    "text",
    ["Role 2010-11 only", "Summary 2020 not a range", "Called 555-123-4567", "Born 12/05/1990", "", "no dates"],
)
def test_non_ranges_are_ignored(text):
    assert parse_date_range(text, TODAY) is None


def test_year_precision_is_marked_approximate():
    assert parse_date_range("2018-2021", TODAY).is_approximate is True
    assert parse_date_range("Jan 2018 - Mar 2021", TODAY).is_approximate is False


def test_find_date_ranges_returns_all_with_spans():
    text = "Nurse, 2015 - 2018\nSenior Nurse, Jan 2019 - Present"
    ranges = find_date_ranges(text, TODAY)
    assert [r.raw for r in ranges] == ["2015 - 2018", "Jan 2019 - Present"]
    assert text[ranges[0].span[0] : ranges[0].span[1]].strip() == "2015 - 2018"


def test_reversed_range_is_flagged_inconsistent():
    parsed = parse_date_range("Jun 2022 - Jan 2020", TODAY)
    assert parsed is not None and parsed.is_consistent is False
    assert parsed.months == 0.0


def test_year_only_end_in_current_year_is_not_in_the_future():
    today = date(2026, 3, 1)
    parsed = parse_date_range("2025 - 2026", today)
    assert parsed is not None and parsed.end == today


def test_months_between():
    assert months_between(date(2020, 1, 1), date(2021, 1, 1)) == pytest.approx(12.0, abs=0.1)
    assert months_between(date(2021, 1, 1), date(2020, 1, 1)) == 0.0


# --- Recency -------------------------------------------------------------------------------


def test_recency_factor_decays_with_half_life():
    assert recency_factor(TODAY, TODAY) == 1.0
    assert recency_factor(date(2022, 12, 17), TODAY, half_life_months=48) == pytest.approx(0.5, abs=0.01)
    assert recency_factor(date(2018, 12, 17), TODAY, half_life_months=48) == pytest.approx(0.25, abs=0.01)
    assert recency_factor(date(2030, 1, 1), TODAY) == 1.0


def test_recency_factor_rejects_bad_half_life():
    with pytest.raises(ValueError):
        recency_factor(TODAY, TODAY, half_life_months=0)


# --- Timeline analysis -------------------------------------------------------------------------


def test_sequential_roles_total_without_gap():
    analysis = analyze_timeline(
        [
            role("Teaching Assistant", date(2015, 9, 1), date(2018, 8, 31)),
            role("Teacher", date(2018, 9, 1), date(2022, 6, 30)),
        ],
        today=TODAY,
    )
    summary = analysis.summary
    assert summary.total_experience_months == pytest.approx(82, abs=2)
    assert summary.gaps == []
    assert summary.earliest_start == date(2015, 9, 1)
    assert summary.latest_end == date(2022, 6, 30)
    assert summary.currently_employed is False
    assert analysis.contradictions == ()


def test_gap_longer_than_threshold_is_reported_neutrally():
    analysis = analyze_timeline(
        [
            role("Cashier", date(2016, 1, 1), date(2018, 12, 31)),
            role("Supervisor", date(2019, 8, 1), date(2022, 1, 31)),
        ],
        today=TODAY,
    )
    assert len(analysis.summary.gaps) == 1
    gap = analysis.summary.gaps[0]
    assert gap.start == date(2018, 12, 31) and gap.end == date(2019, 8, 1)
    assert gap.months == pytest.approx(7, abs=0.5)


def test_short_gap_is_not_reported():
    analysis = analyze_timeline(
        [
            role("A", date(2016, 1, 1), date(2018, 12, 31)),
            role("B", date(2019, 2, 1), date(2020, 1, 31)),
        ],
        today=TODAY,
    )
    assert analysis.summary.gaps == []


def test_gap_threshold_is_configurable():
    entries = [
        role("A", date(2016, 1, 1), date(2018, 12, 31)),
        role("B", date(2019, 2, 1), date(2020, 1, 31)),
    ]
    assert len(analyze_timeline(entries, today=TODAY, gap_threshold_months=1.0).summary.gaps) == 1


def test_overlapping_roles_are_not_double_counted():
    analysis = analyze_timeline(
        [
            role("Full-time", date(2019, 1, 1), date(2021, 12, 31)),
            role("Part-time evenings", date(2020, 1, 1), date(2020, 12, 31)),
        ],
        today=TODAY,
    )
    assert analysis.summary.total_experience_months == pytest.approx(36, abs=1)
    assert any("overlap" in o for o in analysis.summary.overlaps)
    assert analysis.contradictions == ()  # overlaps are facts, not contradictions


def test_current_role_runs_to_today():
    analysis = analyze_timeline([role("Manager", date(2024, 12, 17), current=True)], today=TODAY)
    assert analysis.summary.currently_employed is True
    assert analysis.summary.latest_end == TODAY
    assert analysis.summary.total_experience_months == pytest.approx(24, abs=0.5)
    assert analysis.months_since_last_role == 0.0


def test_months_since_last_role_when_not_employed():
    analysis = analyze_timeline([role("Clerk", date(2018, 1, 1), date(2024, 12, 17))], today=TODAY)
    assert analysis.months_since_last_role == pytest.approx(24, abs=0.5)
    assert analysis.summary.currently_employed is False


def test_roles_without_dates_are_counted_and_warned():
    analysis = analyze_timeline(
        [role("Dated", date(2020, 1, 1), date(2021, 1, 1)), ExperienceEntry(title="Undated")],
        today=TODAY,
    )
    assert analysis.roles_without_dates == 1
    assert any("no usable dates" in w for w in analysis.warnings)
    assert analysis.summary.total_experience_months == pytest.approx(12, abs=0.5)


def test_no_dates_at_all_returns_empty_summary():
    analysis = analyze_timeline([ExperienceEntry(title="Undated")], today=TODAY)
    assert analysis.summary.total_experience_months == 0.0
    assert analysis.summary.currently_employed is None
    assert analysis.tenure is None
    assert analyze_timeline([], today=TODAY).summary.currently_employed is None


def test_end_before_start_is_a_contradiction_and_excluded():
    analysis = analyze_timeline(
        [role("Impossible", date(2022, 1, 1), date(2020, 1, 1)), role("Fine", date(2019, 1, 1), date(2019, 12, 31))],
        today=TODAY,
    )
    assert any("Impossible" in c and "before" in c for c in analysis.contradictions)
    assert analysis.summary.total_experience_months == pytest.approx(12, abs=0.5)


def test_future_start_is_a_contradiction():
    analysis = analyze_timeline([role("Future", date(2028, 1, 1), date(2029, 1, 1))], today=TODAY)
    assert any("future" in c for c in analysis.contradictions)
    assert analysis.summary.total_experience_months == 0.0


def test_future_end_is_clamped_and_warned():
    analysis = analyze_timeline([role("Contract", date(2026, 6, 17), date(2027, 6, 17))], today=TODAY)
    assert any("future" in w for w in analysis.warnings)
    assert analysis.summary.latest_end == TODAY


def test_tenure_statistics_are_descriptive():
    analysis = analyze_timeline(
        [
            role("A", date(2015, 1, 1), date(2015, 12, 31)),
            role("B", date(2016, 1, 1), date(2019, 12, 31)),
        ],
        today=TODAY,
    )
    tenure = analysis.tenure
    assert tenure is not None and tenure.role_count == 2
    assert tenure.shortest_months == pytest.approx(12, abs=0.5)
    assert tenure.longest_months == pytest.approx(48, abs=0.5)
    assert tenure.average_months == pytest.approx(30, abs=0.5)


def test_input_order_does_not_change_the_result():
    a = role("A", date(2015, 1, 1), date(2016, 12, 31))
    b = role("B", date(2018, 1, 1), date(2019, 12, 31))
    assert analyze_timeline([a, b], today=TODAY).summary == analyze_timeline([b, a], today=TODAY).summary


def test_labels_fall_back_to_organisation_then_position():
    entry = ExperienceEntry(organization="Hill School", start_date=date(2022, 1, 1), end_date=date(2020, 1, 1))
    assert "Hill School" in analyze_timeline([entry], today=TODAY).contradictions[0]
    bare = ExperienceEntry(start_date=date(2022, 1, 1), end_date=date(2020, 1, 1))
    assert "Role 1" in analyze_timeline([bare], today=TODAY).contradictions[0]