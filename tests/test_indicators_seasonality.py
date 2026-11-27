from __future__ import annotations

import calendar as pycal
from datetime import UTC, date, timedelta

import pytest

from vietquant.features import seasonality as sea
from vietquant.markets.base import TradingCalendar
from vietquant.markets.vn_calendar import solar_to_lunar, tet_date


def weekdays(start, end):
    out, day = [], start
    while day <= end:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


DATES = weekdays(date(2021, 1, 1), date(2023, 12, 31))
CAL = TradingCalendar("TEST", UTC, ())  # Monday-Friday, no holidays


def test_month_and_weekday_buckets_recover_a_planted_calendar_effect():
    returns = [d.month * 0.001 + d.weekday() * 0.0001 for d in DATES]
    by_month = {s.bucket: s for s in sea.seasonality(DATES, returns, "month")}
    assert sorted(by_month) == list(range(1, 13))
    for month, stat in by_month.items():
        days = [d for d in DATES if d.month == month]
        expected = sum(month * 0.001 + d.weekday() * 0.0001 for d in days) / len(days)
        assert stat.count == len(days)
        assert stat.mean == pytest.approx(expected)
        assert stat.hit_rate == 1.0
    by_day = {s.bucket: s for s in sea.seasonality(DATES, returns, "weekday")}
    assert sorted(by_day) == [0, 1, 2, 3, 4]
    for weekday, stat in by_day.items():
        days = [d for d in DATES if d.weekday() == weekday]
        assert stat.mean == pytest.approx(
            sum(d.month * 0.001 + weekday * 0.0001 for d in days) / len(days)
        )


def test_statistics_of_a_bucket():
    dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3), date(2024, 2, 1)]
    stats = sea.seasonality(dates, [0.01, -0.01, 0.03, None], "month")
    assert [s.bucket for s in stats] == [1]
    s = stats[0]
    assert s.count == 3 and s.mean == pytest.approx(0.01) and s.median == 0.01
    assert s.hit_rate == pytest.approx(2 / 3)
    assert s.std == pytest.approx(0.02)
    assert s.t_stat == pytest.approx(0.01 / (0.02 / 3**0.5))


def brute_force_tom(days, before, after):
    flags = {}
    months = {}
    for d in days:
        months.setdefault((d.year, d.month), []).append(d)
    for ds in months.values():
        for k, d in enumerate(ds):
            flags[d] = k < after or len(ds) - k <= before
    return flags


@pytest.mark.parametrize("use_calendar", [True, False])
def test_turn_of_month_matches_a_brute_force_oracle(use_calendar):
    flags = brute_force_tom(DATES, 2, 3)
    returns = [0.01 if flags[d] else -0.002 for d in DATES]
    stats = {
        s.bucket: s
        for s in sea.seasonality(
            DATES,
            returns,
            "turn_of_month",
            calendar=CAL if use_calendar else None,
            tom_before=2,
            tom_after=3,
        )
    }
    assert stats["turn_of_month"].count == sum(flags.values())
    assert stats["turn_of_month"].mean == pytest.approx(0.01)
    assert stats["other"].mean == pytest.approx(-0.002)
    # 36 months x (3 first + 2 last) trading days
    assert stats["turn_of_month"].count == 36 * 5


def test_turn_of_month_uses_the_calendar_when_the_sample_is_truncated():
    # the sample stops mid-month; only the calendar knows the month's last days
    dates = [d for d in DATES if d <= date(2023, 6, 14)]
    returns = [0.0] * len(dates)
    stats = sea.seasonality(
        dates, returns, "turn_of_month", calendar=CAL, tom_before=1, tom_after=0
    )
    in_sample_last = [d for d in dates if d == date(2023, 6, 14)]
    assert in_sample_last and all(s.bucket != "turn_of_month" or s.count == 29 for s in stats)
    stats_no_cal = {
        s.bucket: s.count
        for s in sea.seasonality(dates, returns, "turn_of_month", tom_before=1, tom_after=0)
    }
    assert stats_no_cal["turn_of_month"] == 30  # sample-inferred: wrongly flags June 14th too
    assert pycal.monthrange(2023, 6)[1] == 30


def test_lunar_day_buckets_use_the_vietnamese_calendar():
    returns = [0.05 if solar_to_lunar(d).day in (1, 15) else 0.0 for d in DATES]
    by_day = {s.bucket: s.mean for s in sea.seasonality(DATES, returns, "lunar_day")}
    assert by_day[1] == pytest.approx(0.05) and by_day[15] == pytest.approx(0.05)
    assert by_day[7] == 0.0
    months = {s.bucket for s in sea.seasonality(DATES, returns, "lunar_month")}
    assert months <= set(range(1, 13))


def test_vn_event_dates():
    assert sea.vn_event_dates("tet", 2024, 2025) == [date(2024, 2, 10), date(2025, 1, 29)]
    assert date(2024, 4, 18) in sea.vn_event_dates("hung_kings", 2024, 2024)
    assert sea.vn_event_dates("mid_autumn", 2024, 2024) == [date(2024, 9, 17)]
    firsts = sea.vn_event_dates("lunar_1", 2024, 2024)
    fulls = sea.vn_event_dates("lunar_15", 2024, 2024)
    assert len(firsts) in (12, 13) and len(fulls) in (12, 13)
    assert all(solar_to_lunar(d).day == 1 for d in firsts)
    assert all(solar_to_lunar(d).day == 15 for d in fulls)
    with pytest.raises(ValueError):
        sea.vn_event_dates("christmas", 2024, 2024)
    with pytest.raises(ValueError):
        sea.vn_event_dates("tet", 2025, 2024)


def test_event_window_recovers_planted_offsets_around_tet():
    events = sea.vn_event_dates("tet", 2021, 2023)
    # closure blocks: Tet day +/- a few days are holidays -> drop them from the sample
    closed = {d for t in events for d in (t + timedelta(days=k) for k in range(-3, 4))}
    dates = [d for d in DATES if d not in closed]
    blocks = sea.holiday_blocks(closed)
    assert len(blocks) == 3
    index = {d: i for i, d in enumerate(dates)}
    returns = [0.0] * len(dates)
    for first, last in blocks:
        after = [d for d in dates if d > last][:3]
        before = [d for d in dates if d < first][-3:]
        for k, d in enumerate(after, 1):
            returns[index[d]] = 0.01 * k
        for k, d in enumerate(reversed(before), 1):
            returns[index[d]] = -0.001 * k
    stats = {
        s.bucket: s for s in sea.event_window_returns(dates, returns, blocks, before=3, after=3)
    }
    assert sorted(stats) == [-3, -2, -1, 1, 2, 3]
    for k in (1, 2, 3):
        assert stats[k].mean == pytest.approx(0.01 * k) and stats[k].count == 3
        assert stats[-k].mean == pytest.approx(-0.001 * k)
    # offsets are trading days: nothing at offset 0 because the closure has no sample dates
    assert 0 not in stats


def test_event_window_with_single_dates_and_overlap_resolution():
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(10)]
    returns = [float(i) for i in range(10)]
    stats = {s.bucket: s.mean for s in sea.event_window_returns(dates, returns, [dates[4]], 2, 2)}
    assert stats == {-2: 2.0, -1: 3.0, 0: 4.0, 1: 5.0, 2: 6.0}
    # two events two bars apart: bars take their nearest event (a tie keeps the earlier event)
    stats = {
        s.bucket: s.count
        for s in sea.event_window_returns(dates, returns, [dates[2], dates[4]], 2, 2)
    }
    assert stats[0] == 2 and stats[-1] == 1 and stats[1] == 2
    with pytest.raises(ValueError):
        sea.event_window_returns(dates, returns, [(dates[5], dates[3])])


def test_holiday_blocks_merge_across_weekends():
    holidays = [date(2024, 2, 8), date(2024, 2, 9), date(2024, 2, 12), date(2024, 4, 18)]
    assert sea.holiday_blocks(holidays) == [
        (date(2024, 2, 8), date(2024, 2, 12)),
        (date(2024, 4, 18), date(2024, 4, 18)),
    ]


def test_expanding_seasonal_mean_is_strictly_past():
    returns = [(d.month - 6) * 0.01 + (0.5 if d.year == 2022 else 0.0) for d in DATES]
    out = sea.expanding_seasonal_mean(DATES, returns, "month", min_obs=5)
    january = [i for i, d in enumerate(DATES) if d.month == 1]
    for i in january[:3]:
        past = [returns[j] for j, d in enumerate(DATES[:i]) if d.month == 1]
        if len(past) >= 5:
            assert out[i] == pytest.approx(sum(past) / len(past))
        else:
            assert out[i] is None
    # a later bar in the same bucket sees earlier ones, never itself
    first_with_value = next(i for i in january if out[i] is not None)
    assert first_with_value == january[5]
    # changing the future (or the bar itself) cannot move the feature
    tampered = list(returns)
    for j in range(first_with_value, len(tampered)):
        tampered[j] += 9.0
    again = sea.expanding_seasonal_mean(DATES, tampered, "month", min_obs=5)
    assert again[: first_with_value + 1] == out[: first_with_value + 1]


def test_expanding_turn_of_month_requires_a_calendar():
    returns = [0.0] * len(DATES)
    with pytest.raises(ValueError):
        sea.expanding_seasonal_mean(DATES, returns, "turn_of_month")
    out = sea.expanding_seasonal_mean(DATES, returns, "turn_of_month", calendar=CAL, min_obs=2)
    assert out[-1] == 0.0


def test_validation():
    with pytest.raises(ValueError):
        sea.seasonality(DATES[:3], [0.0, 0.0])
    with pytest.raises(ValueError):
        sea.seasonality([date(2024, 1, 2), date(2024, 1, 2)], [0.0, 0.0])
    with pytest.raises(ValueError):
        sea.seasonality(DATES[:3], [0.0, float("inf"), 0.0])
    with pytest.raises(ValueError):
        sea.seasonality(DATES[:3], [0.0] * 3, "quarter")
    with pytest.raises(ValueError):
        sea.seasonality(DATES[:3], [0.0] * 3, "turn_of_month", tom_before=-1)
    with pytest.raises(ValueError):
        sea.expanding_seasonal_mean(DATES[:3], [0.0] * 3, min_obs=0)
    with pytest.raises(ValueError):
        sea.event_window_returns(DATES[:3], [0.0] * 3, [], before=-1)
    assert tet_date(2024) == date(2024, 2, 10)
