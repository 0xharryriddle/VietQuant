"""Lake coverage is evidence, not "asked": empty answers, trading calendars, legacy logs.

An empty answer stores no bars and the coverage log is SQLite; pyarrow is only needed to look
for stored bars next to the range.  Calendar facts used as oracles (independent of the code under
test):

* HOSE was closed for Tet from Monday 16 to Friday 20 February 2026 (HOSE notice of the 2026
  trading calendar), so Saturday 14 to Sunday 22 February holds no session;
* the HOSE lunch break runs from 11:30 to 13:00 Hanoi time (UTC+7, no daylight saving);
* Monday 2 to Friday 6 February 2026 were ordinary trading days.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from vietquant.adapters.base import ProviderInfo
from vietquant.core.domain import to_ns
from vietquant.lake import Lake, LakeError, ingest_bars
from vietquant.lake.catalog import CoverageLog
from vietquant.tables import Table

HCM = ZoneInfo("Asia/Ho_Chi_Minh")
NOW = datetime(2026, 3, 1, tzinfo=UTC)
US = 1_000  # one microsecond in nanoseconds: the coverage log's join tolerance
COLUMNS = ("symbol", "ts", "open", "high", "low", "close", "volume")


def provider_info(name: str) -> ProviderInfo:
    return ProviderInfo(
        name=name,
        title="Silent",
        markets=("vn.hose",),
        data=True,
        streaming=False,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier="synthetic",
        terms_url="",
        docs_url="",
    )


class Silent:
    """Answers every request with an empty bar table, as an outage or a holiday would."""

    info = provider_info("silent")

    def __init__(self) -> None:
        self.calls: list[tuple[datetime, datetime]] = []

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        self.calls.append((start, end))
        return Table({c: [] for c in COLUMNS})


class SilentSsi(Silent):
    """A stand-in answering under the registry name of a catalogued vendor."""

    info = provider_info("ssi")


@pytest.fixture
def lake(tmp_path: Path) -> Lake:
    pytest.importorskip("pyarrow")
    return Lake(tmp_path / "lake")


def test_empty_answer_without_a_calendar_is_never_recorded(lake: Lake) -> None:
    # P10: a provider that answers with an empty table must be asked again next run
    provider = Silent()
    day = datetime(2025, 1, 2, tzinfo=UTC)
    for run in range(1, 4):
        report = ingest_bars(provider, ["Z:A"], "1d", day, day, lake, strict=True, now=NOW)
        (s,) = report.symbols
        assert (s.status, s.coverage, s.uncovered) == ("empty", "uncovered", [(day, day)])
        assert report.ok and len(provider.calls) == run
    assert not list(lake.coverage().rows())


def test_tet_is_recorded_closed_once_while_empty_trading_days_stay_open(lake: Lake) -> None:
    holiday, outage = Silent(), Silent()
    # from Saturday 09:00: the instant Saturday 00:00 itself may still hold Friday's bar (a
    # vendor stamping daily bars at the local midnight that ends the session)
    tet = (datetime(2026, 2, 14, 9, tzinfo=HCM), datetime(2026, 2, 22, 23, tzinfo=HCM))
    trading = (datetime(2026, 2, 2, tzinfo=HCM), datetime(2026, 2, 6, 23, tzinfo=HCM))
    for _ in range(4):
        closed = ingest_bars(holiday, ["HOSE:AAA"], "1d", *tet, lake, calendar="vn.hose", now=NOW)
        empty = ingest_bars(outage, ["HOSE:BBB"], "1d", *trading, lake, calendar="vn.hose", now=NOW)
    assert len(holiday.calls) == 1 and len(outage.calls) == 4  # two providers, four runs
    assert closed.symbols[0].coverage == "closed" and closed.symbols[0].status == "up_to_date"
    assert empty.symbols[0].status == "empty" and empty.symbols[0].coverage == "uncovered"
    (row,) = lake.coverage().rows()
    assert row["instrument"] == "HOSE:AAA" and row["status"] == "closed"
    assert row["basis"] == "calendar vn.hose" and row["source"] == "silent"
    assert (row["start"], row["end"]) == tet
    assert row["as_of"] == NOW == row["updated"]


def test_lunch_break_is_closed_and_an_empty_morning_is_not(lake: Lake) -> None:
    lunch = (datetime(2026, 1, 5, 11, 40, tzinfo=HCM), datetime(2026, 1, 5, 12, 50, tzinfo=HCM))
    morning = (datetime(2026, 1, 5, 10, 0, tzinfo=HCM), datetime(2026, 1, 5, 10, 30, tzinfo=HCM))
    provider = Silent()
    noon = ingest_bars(provider, ["HOSE:AAA"], "5m", *lunch, lake, calendar="vn.hose", now=NOW)
    open_ = ingest_bars(provider, ["HOSE:AAA"], "5m", *morning, lake, calendar="vn.hose", now=NOW)
    assert noon.symbols[0].coverage == "closed"
    assert open_.symbols[0].status == "empty" and open_.symbols[0].coverage == "uncovered"
    assert [(r["start"], r["end"]) for r in lake.coverage().rows()] == [lunch]


def test_weekend_before_an_unanswered_monday_is_closed_up_to_monday(lake: Lake) -> None:
    provider = Silent()
    saturday = datetime(2026, 2, 7, 9, tzinfo=HCM)
    monday_noon = datetime(2026, 2, 9, 12, tzinfo=HCM)
    # with no bar to show the convention, Monday's bar may be stamped at the midnight opening it
    monday = datetime(2026, 2, 9, tzinfo=HCM)
    first = ingest_bars(
        provider, ["HOSE:AAA"], "1d", saturday, monday_noon, lake, calendar="vn.hose", now=NOW
    )
    assert first.symbols[0].status == "fetched"  # the weekend is evidence; Monday is not
    assert first.symbols[0].uncovered == [(monday, monday_noon)]
    (row,) = lake.coverage().rows()
    sunday_end = monday - timedelta(microseconds=1)
    assert (row["start"], row["end"], row["status"]) == (saturday, sunday_end, "closed")
    ingest_bars(
        provider, ["HOSE:AAA"], "1d", saturday, monday_noon, lake, calendar="vn.hose", now=NOW
    )
    assert provider.calls[-1][0] == monday  # only Monday again, from its first instant


def test_calendar_is_checked_and_coverage_names_the_terms_of_its_source(lake: Lake) -> None:
    day = datetime(2026, 2, 15, tzinfo=HCM)  # a Sunday inside the Tet closure
    with pytest.raises(LakeError, match="calendar"):
        ingest_bars(Silent(), ["HOSE:A"], "1d", day, day, lake, calendar="nowhere", now=NOW)
    with pytest.raises(LakeError, match="intraday and 1d"):
        ingest_bars(Silent(), ["HOSE:A"], "1w", day, day, lake, calendar="vn.hose", now=NOW)
    ingest_bars(SilentSsi(), ["HOSE:A"], "1d", day, day, lake, calendar="vn.hose", now=NOW)
    (row,) = lake.coverage().rows()
    assert (row["source"], row["licence_ref"]) == ("ssi", "adapter:ssi")


def test_coverage_log_replaces_overlaps_and_keeps_different_evidence_apart(tmp_path: Path) -> None:
    log = CoverageLog(tmp_path)
    key = ("bars", "1d", "V:S")
    log.add(*key, 0, 100 * US, source="p", now_ns=1, status="unchecked")
    log.add(*key, 50 * US, 150 * US, source="p", now_ns=2, status="complete", basis="calendar x")
    assert log.ranges(*key) == [(0, 49 * US, "unchecked"), (50 * US, 150 * US, "complete")]
    # a closed stretch joins a touching complete range of the same source and basis
    log.add(*key, 151 * US, 200 * US, source="p", now_ns=3, status="closed", basis="calendar x")
    assert log.ranges(*key)[-1] == (50 * US, 200 * US, "complete")
    # another source's answer is kept apart
    log.add(*key, 201 * US, 210 * US, source="q", now_ns=4, status="complete", basis="calendar x")
    assert len(log.ranges(*key)) == 3
    # as-of is the oldest fetch still represented; a full refresh moves it
    as_of = {r["start_ns"]: r["as_of_ns"] for r in log.rows()}
    assert as_of[50 * US] == 2
    log.add(*key, 50 * US, 200 * US, source="p", now_ns=9, status="complete", basis="calendar x")
    assert {r["start_ns"]: r["as_of_ns"] for r in log.rows()}[50 * US] == 9
    assert log.covered(*key, fetched_since=5) == [(50 * US, 200 * US)]
    with pytest.raises(ValueError, match="basis"):
        log.add(*key, 300 * US, 400 * US, source="p", now_ns=1, status="closed")
    with pytest.raises(ValueError, match="status"):
        log.add(*key, 300 * US, 400 * US, source="p", now_ns=1, status="done")


def test_legacy_log_reads_unknown_and_is_refetched_only_on_request(lake: Lake) -> None:
    lake.root.mkdir(parents=True)
    start, end = datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 31, tzinfo=UTC)
    with sqlite3.connect(lake.root / "catalog.sqlite") as conn:  # the layout before statuses
        conn.execute(
            "CREATE TABLE coverage (dataset TEXT NOT NULL, interval TEXT NOT NULL, instrument "
            "TEXT NOT NULL, start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL, source TEXT NOT "
            "NULL, updated_ns INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO coverage VALUES ('bars', '1d', 'Z:A', ?, ?, 'old', ?)",
            (to_ns(start), to_ns(end), to_ns(end)),
        )
    conn.close()
    (row,) = lake.coverage().rows()
    assert (row["status"], row["source"], row["as_of"]) == ("unknown", "old", end)
    provider = Silent()
    kept = ingest_bars(provider, ["Z:A"], "1d", start, end, lake, now=NOW)
    assert not provider.calls and kept.symbols[0].coverage == "unknown"  # no implicit refetch
    ingest_bars(provider, ["Z:A"], "1d", start, end, lake, now=NOW, refresh_before=NOW)
    ingest_bars(provider, ["Z:A"], "1d", start, end, lake, now=NOW, refetch=True)
    assert len(provider.calls) == 2  # asked when requested; an empty answer replaces nothing
    assert [r["status"] for r in lake.coverage().rows()] == ["unknown"]
