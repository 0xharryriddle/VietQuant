"""Panels and alignment: visibility at decision time, transforms, no look-ahead from revisions."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroError, MacroPoint, SeriesMeta
from vietquant.macro.panel import align, aligned_table, panel
from vietquant.macro.store import MacroStore


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def ingest(
    store: MacroStore, code: str, frequency: str, points: list[MacroPoint], **meta: object
) -> None:
    citation = Citation("fake", "/x", {}, utc(2026, 1, 1), "0" * 64)
    result = FetchResult(SeriesMeta("fake", code, code, frequency, **meta), tuple(points), citation)  # type: ignore[arg-type]
    store.ingest(result, fetched_at=utc(2030, 1, 1))


def vint(period: str, value: str, at: datetime, pit: str = "vintage") -> MacroPoint:
    return MacroPoint(period, Decimal(value), at, pit)


@pytest.fixture
def store() -> MacroStore:
    with MacroStore(":memory:") as s:
        yield s


def quarterly(store: MacroStore) -> None:
    # 2023-Q1 = 100 known 2023-04-30; 2024-Q1 first 110 known 2024-04-30, revised to 121 on
    # 2024-08-01; 2024-Q2 = 130 known 2024-07-30.
    ingest(
        store,
        "GDP",
        "Q",
        [
            vint("2023-Q1", "100", utc(2023, 4, 30)),
            vint("2024-Q1", "110", utc(2024, 4, 30)),
            vint("2024-Q1", "121", utc(2024, 8, 1)),
            vint("2024-Q2", "130", utc(2024, 7, 30), "release"),
        ],
        area="VNM",
        concept="gdp",
    )


def test_level_picks_latest_visible_period(store: MacroStore) -> None:
    quarterly(store)
    instants = [
        utc(2023, 4, 29),
        utc(2023, 4, 30),
        utc(2024, 5, 1),
        utc(2024, 7, 30),
        utc(2024, 9, 1),
    ]
    got = align(store, "fake:GDP", instants)
    assert got == [None, Decimal(100), Decimal(110), Decimal(130), Decimal(130)]


def test_yoy_uses_only_visible_values_no_backward_leak(store: MacroStore) -> None:
    quarterly(store)
    # at 2024-05-01 the visible 2024-Q1 is the first print 110 (the revision to 121 is later)
    [early] = align(store, "fake:GDP", [utc(2024, 5, 1)], transform="yoy")
    assert early == Decimal(10)
    [late] = align(store, "fake:GDP", [utc(2024, 8, 2)], transform="level")
    assert late == Decimal(130)
    # 2024-Q2 yoy needs 2023-Q2, never stored
    assert align(store, "fake:GDP", [utc(2024, 8, 2)], transform="yoy") == [None]


def test_pop_and_diff_follow_previous_period(store: MacroStore) -> None:
    quarterly(store)
    at = [utc(2024, 7, 30), utc(2024, 8, 2)]
    assert align(store, "fake:GDP", at, transform="pop") == [
        (Decimal(130) - Decimal(110)) / Decimal(110) * 100,
        (Decimal(130) - Decimal(121)) / Decimal(121) * 100,
    ]
    assert align(store, "fake:GDP", at, transform="diff") == [Decimal(20), Decimal(9)]


def test_instants_may_be_unordered_and_repeated(store: MacroStore) -> None:
    quarterly(store)
    at = [utc(2024, 9, 1), utc(2023, 4, 30), utc(2024, 9, 1)]
    assert align(store, "fake:GDP", at) == [Decimal(130), Decimal(100), Decimal(130)]


def test_strict_ignores_estimated(store: MacroStore) -> None:
    citation = Citation("fake", "/x", {}, utc(2026, 1, 1), "0" * 64)
    result = FetchResult(
        SeriesMeta("fake", "E", "E", "M"), (MacroPoint("2024-01", Decimal(5)),), citation
    )
    store.ingest(result, fetched_at=utc(2025, 1, 1))
    at = [utc(2025, 1, 1)]
    assert align(store, "fake:E", at) == [Decimal(5)]
    assert align(store, "fake:E", at, strict=True) == [None]


def test_zero_base_and_validation(store: MacroStore) -> None:
    ingest(
        store,
        "Z",
        "A",
        [vint("2022", "0", utc(2023, 3, 1)), vint("2023", "5", utc(2024, 3, 1))],
    )
    assert align(store, "fake:Z", [utc(2024, 4, 1)], transform="pop") == [None]
    assert align(store, "fake:Z", [utc(2024, 4, 1)], transform="diff") == [Decimal(5)]
    with pytest.raises(MacroError, match="transform"):
        align(store, "fake:Z", [utc(2024, 4, 1)], transform="log")
    with pytest.raises(MacroError, match="timezone-aware"):
        align(store, "fake:Z", [datetime(2024, 4, 1)])


def test_daily_yoy_compares_with_the_last_business_day_before_the_anniversary(
    store: MacroStore,
) -> None:
    # Weekdays of 2024 and 2025, value 25000 + index, each released at 09:00 UTC that day.
    days = [date(2024, 1, 1) + timedelta(days=n) for n in range(731)]
    days = [d for d in days if d.weekday() < 5]
    values = {d: 25000 + i for i, d in enumerate(days)}
    points = [
        vint(d.isoformat(), str(v), datetime(d.year, d.month, d.day, 9, tzinfo=UTC), "release")
        for d, v in values.items()
    ]
    ingest(store, "FX", "D", points)
    bars = [d for d in days if d.year == 2025]
    got = align(store, "fake:FX", [utc(d.year, d.month, d.day, 12) for d in bars], transform="yoy")
    # brute force: the latest weekday on or before the same date of 2024
    for day, value in zip(bars, got, strict=True):
        base = max(d for d in days if d <= day.replace(year=2024))
        assert value is not None, day
        assert float(value) == pytest.approx((values[day] / values[base] - 1) * 100), day
    # Monday 2025-03-03: 2024-03-03 was a Sunday, so the base is Friday 2024-03-01
    monday = got[bars.index(date(2025, 3, 3))]
    expected = (values[date(2025, 3, 3)] / values[date(2024, 3, 1)] - 1) * 100
    assert monday is not None and float(monday) == pytest.approx(expected)


def test_daily_yoy_looks_back_at_most_seven_days(store: MacroStore) -> None:
    ingest(
        store,
        "GAP",
        "D",
        [
            vint("2024-01-01", "100", utc(2024, 1, 1, 9)),
            vint("2025-01-08", "110", utc(2025, 1, 8, 9)),
            vint("2025-01-09", "120", utc(2025, 1, 9, 9)),
        ],
    )
    got = align(store, "fake:GAP", [utc(2025, 1, 8, 12), utc(2025, 1, 9, 12)], transform="yoy")
    assert got == [Decimal(10), None]  # 2024-01-01 is 7 days before 2024-01-08, 8 before 01-09


def test_fiscal_day_periods_with_quarterly_meta(store: MacroStore) -> None:
    # filings: fiscal quarters end on 52/53-week days, not calendar quarter ends
    ingest(
        store,
        "AAPL.Revenue",
        "Q",
        [
            vint("2024-03-30", "90", utc(2024, 5, 3)),
            vint("2024-06-29", "85", utc(2024, 8, 2)),
            vint("2024-09-28", "95", utc(2024, 11, 1)),
            vint("2025-03-29", "100", utc(2025, 5, 2)),
            vint("2025-06-28", "100", utc(2025, 8, 1)),
        ],
    )
    sid = "fake:AAPL.Revenue"
    at = [utc(2025, 5, 3), utc(2025, 8, 2), utc(2024, 11, 2)]
    # 2025-03-29 vs 2024-03-30 (one year earlier, one day off): +11.11..%
    yoy = align(store, sid, at, transform="yoy")
    assert yoy[0] == (Decimal(100) - Decimal(90)) / Decimal(90) * 100
    assert yoy[1] == (Decimal(100) - Decimal(85)) / Decimal(85) * 100
    assert yoy[2] is None  # 2023 quarter not stored
    # quarter over quarter: 2025-06-28 vs the stored period ending ~3 months earlier
    pop = align(store, sid, [utc(2025, 8, 2), utc(2024, 8, 3)], transform="pop")
    assert pop[0] == 0  # 2025-06-28 vs 2025-03-29 (one day off the calendar step)
    assert pop[1] == (Decimal(85) - Decimal(90)) / Decimal(90) * 100


def test_panel_and_aligned_table(store: MacroStore) -> None:
    quarterly(store)
    ingest(
        store,
        "CPI",
        "M",
        [vint("2024-06", "3", utc(2024, 7, 15)), vint("2024-07", "4", utc(2024, 8, 14))],
        area="USA",
        concept="cpi",
    )
    latest = panel(store, ["fake:GDP", "fake:CPI"])
    assert latest.columns == (
        "series_id",
        "area",
        "concept",
        "period",
        "period_end",
        "value",
        "available_at",
        "pit",
    )
    assert len(latest) == 5 and latest["series_id"][0] == "fake:GDP"
    early = panel(store, ["fake:GDP", "fake:CPI"], as_of=utc(2024, 5, 1))
    assert len(early) == 2 and set(early["area"]) == {"VNM"}
    assert len(panel(store, ["fake:GDP"], start="2024-Q2")) == 1
    with pytest.raises(MacroError):
        panel(store, [])
    with pytest.raises(MacroError, match="duplicates"):
        panel(store, ["fake:GDP", "fake:GDP"])

    instants = [utc(2024, 7, 20), utc(2024, 9, 1)]
    table = aligned_table(
        store,
        [
            {"name": "gdp", "series": "fake:GDP"},
            {"name": "cpi_pop", "series": "fake:CPI", "transform": "pop"},
        ],
        instants,
    )
    assert table["gdp"] == (110.0, 130.0)
    assert table["cpi_pop"][0] is None and table["cpi_pop"][1] == pytest.approx(33.3333, abs=1e-3)
    assert table["gdp_period"] == ("2024-Q1", "2024-Q2")
    assert table.coverage["gdp"].available == 2 and table.coverage["cpi_pop"].missing == 1
    assert table.coverage["gdp"].estimated_share == 0.0
    with pytest.raises(MacroError, match="duplicated"):
        aligned_table(store, [{"name": "a", "series": "fake:GDP"}] * 2, instants)
    with pytest.raises(MacroError, match="unknown spec keys"):
        aligned_table(store, [{"name": "a", "series": "fake:GDP", "x": 1}], instants)


def test_estimated_share_reported(store: MacroStore) -> None:
    citation = Citation("fake", "/x", {}, utc(2026, 1, 1), "0" * 64)
    points = (MacroPoint("2024-01", Decimal(1)), MacroPoint("2024-02", Decimal(2)))
    store.ingest(
        FetchResult(SeriesMeta("fake", "M", "M", "M"), points, citation),
        fetched_at=utc(2025, 1, 1),
    )
    table = aligned_table(
        store, [{"name": "m", "series": "fake:M"}], [utc(2025, 1, 1), utc(2024, 1, 1)]
    )
    assert table["m_pit"] == ("estimated", None)
    cov = table.coverage["m"]
    assert (cov.available, cov.estimated, cov.estimated_share) == (1, 1, 1.0)
