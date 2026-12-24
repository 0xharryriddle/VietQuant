"""The point-in-time macro store: ingest decision table, revisions, asof boundaries, strict mode."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.core.identity import Observation, ResourceRef, latest_observations
from vietquant.data.provenance import Citation
from vietquant.macro.lags import default_lag, lag_for, validate_lag
from vietquant.macro.model import FetchResult, MacroError, MacroPoint, SeriesMeta
from vietquant.macro.providers.bea import BeaProvider
from vietquant.macro.providers.bis import BisProvider
from vietquant.macro.providers.bls import BlsProvider
from vietquant.macro.providers.eurostat import EurostatProvider
from vietquant.macro.providers.fed import FedProvider
from vietquant.macro.store import MacroStore


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def meta(code: str = "X", frequency: str = "M", **kw: object) -> SeriesMeta:
    return SeriesMeta("fake", code, f"Series {code}", frequency, **kw)  # type: ignore[arg-type]


def result(points: list[MacroPoint], *, code: str = "X", frequency: str = "M", **kw: object):
    citation = Citation("fake", f"/series/{code}", {}, utc(2026, 1, 1), "0" * 64)
    return FetchResult(meta(code, frequency, **kw), tuple(points), citation, ("note",))


def pt(period: str, value: str, **kw: object) -> MacroPoint:
    return MacroPoint(period, Decimal(value), **kw)  # type: ignore[arg-type]


def dated(period: str, value: str, at: datetime, pit: str = "vintage", revision: str = ""):
    return MacroPoint(period, Decimal(value), at, pit, revision)


@pytest.fixture
def store() -> MacroStore:
    with MacroStore(":memory:") as s:
        yield s


LAG = {"M": 30}


def test_estimated_when_lag_has_passed(store: MacroStore) -> None:
    report = store.ingest(result([pt("2024-01", "1.5")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    assert (report.new_periods, report.revisions, report.unchanged) == (1, 0, 0)
    assert report.by_pit == {"vintage": 0, "release": 0, "captured": 0, "estimated": 1}
    [row] = store.revisions("fake:X", "2024-01")
    # 2024-01-31 + 30 days = 2024-03-01; public from the start of the next UTC day
    assert row.pit == "estimated" and row.available_at == utc(2024, 3, 2)
    assert row.period_end == date(2024, 1, 31) and row.value == Decimal("1.5")


def test_captured_when_lag_not_yet_passed(store: MacroStore) -> None:
    fetched = utc(2024, 2, 10)
    report = store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=fetched)
    assert report.by_pit["captured"] == 1
    [row] = store.revisions("fake:X", "2024-01")
    assert row.pit == "captured" and row.available_at == fetched


def test_lag_boundary_is_inclusive(store: MacroStore) -> None:
    public = utc(2024, 3, 2)
    store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=public)
    [row] = store.revisions("fake:X", "2024-01")
    assert row.pit == "estimated"
    store.ingest(
        result([pt("2024-02", "2")]), lag=LAG, fetched_at=public - timedelta(microseconds=1)
    )
    assert store.revisions("fake:X", "2024-02")[0].pit == "captured"


def test_default_lag_used_without_mapping(store: MacroStore) -> None:
    store.ingest(result([pt("2020-01", "1")]), fetched_at=utc(2024, 1, 1))
    expected = utc(2020, 1, 31) + timedelta(days=default_lag("M") + 1)
    assert store.revisions("fake:X", "2020-01")[0].available_at == expected


def test_provider_instants_inserted_as_is(store: MacroStore) -> None:
    first = utc(2024, 4, 25, 12, 30)
    later = utc(2024, 5, 30, 12, 30)
    points = [
        dated("2024-Q1", "1.0", first, "release"),
        dated("2024-Q1", "1.2", later, "vintage", "2024-05"),
    ]
    report = store.ingest(result(points, frequency="Q"), fetched_at=utc(2024, 7, 1))
    assert (report.new_periods, report.revisions) == (1, 1)
    assert report.by_pit["release"] == 1 and report.by_pit["vintage"] == 1
    again = store.ingest(result(points, frequency="Q"), fetched_at=utc(2024, 8, 1))
    assert (again.new_periods, again.revisions, again.unchanged) == (0, 0, 2)
    rows = store.revisions("fake:X", "2024-Q1")
    assert [r.revision for r in rows] == ["", "2024-05"]


def test_same_instant_different_value_raises_and_rolls_back(store: MacroStore) -> None:
    at = utc(2024, 4, 25)
    store.ingest(result([dated("2024-03", "1", at)]), fetched_at=utc(2024, 5, 1))
    with pytest.raises(MacroError, match="share the instant"):
        store.ingest(
            result([pt("2024-02", "9"), dated("2024-03", "2", at)]), fetched_at=utc(2024, 5, 2)
        )
    assert [r.period for r in store.latest("fake:X")] == ["2024-03"]  # nothing of the failed fetch
    assert len(store.fetch_log("fake:X")) == 1


def test_unchanged_value_adds_no_row(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1.50")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    report = store.ingest(result([pt("2024-01", "1.5")]), lag=LAG, fetched_at=utc(2024, 7, 1))
    assert (report.new_periods, report.revisions, report.unchanged) == (0, 0, 1)
    assert len(store.revisions("fake:X", "2024-01")) == 1


def test_revision_captured_with_ordinal_label(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    report = store.ingest(result([pt("2024-01", "2")]), lag=LAG, fetched_at=utc(2024, 7, 1))
    assert (report.new_periods, report.revisions) == (0, 1)
    store.ingest(result([pt("2024-01", "3")]), lag=LAG, fetched_at=utc(2024, 8, 1))
    rows = store.revisions("fake:X", "2024-01")
    assert [(r.value, r.pit, r.revision) for r in rows] == [
        (Decimal(1), "estimated", ""),
        (Decimal(2), "captured", "captured-2"),
        (Decimal(3), "captured", "captured-3"),
    ]
    assert rows[1].available_at == utc(2024, 7, 1)


def test_provider_revision_label_wins_over_captured_label(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    store.ingest(
        result([pt("2024-01", "2", revision="WEO-2024-10")]), lag=LAG, fetched_at=utc(2024, 7, 1)
    )
    assert store.revisions("fake:X", "2024-01")[1].revision == "WEO-2024-10"


def test_revision_needs_a_later_fetch_time(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    store.ingest(result([pt("2024-01", "2")]), lag=LAG, fetched_at=utc(2024, 7, 1))
    with pytest.raises(MacroError, match="not after"):
        store.ingest(result([pt("2024-01", "3")]), lag=LAG, fetched_at=utc(2024, 7, 1))


def test_asof_boundaries_equal_instant_visible(store: MacroStore) -> None:
    t = utc(2024, 4, 25, 8)
    store.ingest(
        result([dated("2024-03", "1", t), dated("2024-03", "2", t + timedelta(days=30))]),
        fetched_at=utc(2024, 9, 1),
    )
    sid = "fake:X"
    assert store.asof(sid, t - timedelta(microseconds=1)) == []
    assert [r.value for r in store.asof(sid, t)] == [Decimal(1)]
    nxt = t + timedelta(days=30)
    assert [r.value for r in store.asof(sid, nxt - timedelta(microseconds=1))] == [Decimal(1)]
    assert [r.value for r in store.asof(sid, nxt)] == [Decimal(2)]
    assert [r.value for r in store.latest(sid)] == [Decimal(2)]


def test_asof_matches_core_identity_semantics(store: MacroStore) -> None:
    base = utc(2024, 1, 15)
    points = [
        dated("2024-01", "1", base),
        dated("2024-01", "1.1", base + timedelta(days=40)),
        dated("2024-02", "2", base + timedelta(days=30)),
        dated("2024-03", "3", base + timedelta(days=60)),
    ]
    store.ingest(result(points), fetched_at=utc(2025, 1, 1))
    ref = ResourceRef("macro", "fake", "X", "1")
    observations = [
        Observation(ref, r.period, f"r{i}", r.available_at, r.value)
        for i, r in enumerate(store.history("fake:X"))
    ]
    for days in (0, 29, 30, 39, 40, 59, 60, 100):
        at = base + timedelta(days=days)
        expected = {(o.period, o.value) for o in latest_observations(observations, ref, at)}
        got = {(r.period, r.value) for r in store.asof("fake:X", at)}
        assert got == expected


def test_strict_drops_estimated_rows(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    store.ingest(result([pt("2024-01", "2")]), lag=LAG, fetched_at=utc(2024, 7, 1))
    at = utc(2024, 6, 15)
    assert [r.value for r in store.asof("fake:X", at)] == [Decimal(1)]
    assert store.asof("fake:X", at, strict=True) == []
    assert [r.value for r in store.asof("fake:X", utc(2024, 8, 1), strict=True)] == [Decimal(2)]
    assert [r.pit for r in store.latest("fake:X", strict=True)] == ["captured"]


def test_period_bounds(store: MacroStore) -> None:
    pts = [pt(f"2024-{m:02d}", str(m)) for m in range(1, 7)]
    store.ingest(result(pts), lag=LAG, fetched_at=utc(2025, 1, 1))
    got = store.asof("fake:X", utc(2025, 1, 1), start="2024-Q1", end="2024-04")
    assert [r.period for r in got] == ["2024-01", "2024-02", "2024-03", "2024-04"]
    assert [r.period for r in store.latest("fake:X", start="2024-S2")] == []
    with pytest.raises(MacroError):
        store.latest("fake:X", start="2024-13")


def test_observations_and_fetches_are_immutable(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    with MacroStore(path) as s:
        s.ingest(result([pt("2024-01", "1")]), fetched_at=utc(2024, 6, 1))
    raw = sqlite3.connect(path)
    for sql in (
        "UPDATE observations SET value='9'",
        "DELETE FROM observations",
        "UPDATE fetches SET content_hash='x'",
        "DELETE FROM fetches",
    ):
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            raw.execute(sql)
    raw.close()


def test_validation(store: MacroStore) -> None:
    with pytest.raises(MacroError, match="timezone-aware"):
        store.ingest(result([pt("2024-01", "1")]), fetched_at=datetime(2024, 6, 1))
    with pytest.raises(MacroError, match="FetchResult"):
        store.ingest("nope")  # type: ignore[arg-type]
    with pytest.raises(MacroError, match="twice"):
        store.ingest(result([pt("2024-01", "1"), pt("2024-01", "2")]))
    with pytest.raises(MacroError):
        store.ingest(result([pt("2024-01", "1")]), lag={"X": 1})
    with pytest.raises(MacroError):
        store.ingest(result([pt("2024-01", "1")]), lag={"M": -1})
    with pytest.raises(MacroError, match="unknown series"):
        store.meta("fake:missing")
    with pytest.raises(MacroError):
        store.asof("nocolon", utc(2024, 1, 1))
    with pytest.raises(MacroError, match="aware"):
        store.asof("fake:X", datetime(2024, 1, 1)) if store.ingest(
            result([pt("2024-01", "1")]), fetched_at=utc(2024, 6, 1)
        ) else None
    with pytest.raises(MacroError):
        MacroStore("")


def test_frequency_cannot_change(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1")]), fetched_at=utc(2024, 6, 1))
    with pytest.raises(MacroError, match="frequency changed"):
        store.ingest(result([pt("2024", "1")], frequency="A"), fetched_at=utc(2025, 6, 1))


def test_meta_list_and_log(store: MacroStore) -> None:
    store.ingest(
        result(
            [pt("2024-01", "1")],
            code="GDP",
            area="VNM",
            concept="gdp",
            unit="USD",
            scale=9,
            notes=("a",),
        ),
        fetched_at=utc(2024, 6, 1),
    )
    store.ingest(result([pt("2024-01", "1")], code="CPI", area="USA", concept="cpi"))
    got = store.meta("fake:GDP")
    assert (got.area, got.scale, got.notes, got.unit) == ("VNM", 9, ("a",), "USD")
    assert [m.code for m in store.list_series()] == ["CPI", "GDP"]
    assert [m.code for m in store.list_series(area="VNM")] == ["GDP"]
    assert [m.code for m in store.list_series(concept="cpi")] == ["CPI"]
    assert [m.code for m in store.list_series(provider="fake", query="gd")] == ["GDP"]
    assert store.list_series(query="100%") == []
    log = store.fetch_log("fake:GDP")
    assert len(log) == 1 and log[0].warnings == ("note",) and log[0].points == 1
    assert log[0].citation["source"] == "fake" and log[0].new_periods == 1


def test_to_table_and_exact_csv(store: MacroStore, tmp_path: Path) -> None:
    store.ingest(
        result([pt("2024-01", "0.1000000000000000000001")]), lag=LAG, fetched_at=utc(2024, 6, 1)
    )
    table = store.to_table("fake:X", as_of=utc(2024, 6, 1))
    assert table.columns == ("period", "period_end", "value", "available_at", "pit", "revision")
    assert table["period"] == ("2024-01",) and table["pit"] == ("estimated",)
    out = store.export_csv(tmp_path / "x" / "o.csv", "fake:X")
    lines = out.read_text().splitlines()
    assert lines[0].startswith("series_id,period,period_end,value")
    assert "0.1000000000000000000001" in lines[1] and lines[1].endswith("estimated,")
    assert len(store.to_table("fake:X", as_of=utc(2024, 1, 1))) == 0


def test_all_revisions_view(store: MacroStore) -> None:
    store.ingest(result([pt("2024-01", "1")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    store.ingest(result([pt("2024-01", "2")]), lag=LAG, fetched_at=utc(2024, 7, 1))
    assert len(store.to_table("fake:X", all_revisions=True)) == 2
    assert len(store.to_table("fake:X", all_revisions=True, as_of=utc(2024, 6, 15))) == 1
    assert len(store.to_table("fake:X")) == 1


def test_concurrent_writers_do_not_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "shared.sqlite"
    MacroStore(path).close()
    errors: list[BaseException] = []

    def work(worker: int) -> None:
        try:
            with MacroStore(path) as s:
                for i in range(5):
                    month = f"2024-{(i % 12) + 1:02d}"
                    s.ingest(
                        result([pt(month, str(worker))], code="SHARED"),
                        lag=LAG,
                        fetched_at=utc(2025, 1, 1) + timedelta(days=worker * 10 + i),
                    )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # a MacroError for a non-later fetch time is acceptable; corruption or locks are not
    assert all(isinstance(e, MacroError) for e in errors), errors
    with MacroStore(path) as s:
        assert sqlite3.connect(path).execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert len(s.latest("fake:SHARED")) == 5
        for row in s.latest("fake:SHARED"):
            revisions = s.revisions("fake:SHARED", row.period)
            instants = [r.available_at for r in revisions]
            assert instants == sorted(set(instants))


def test_lags() -> None:
    class Provider:
        publication_lag = {"M": 10}

    assert lag_for(Provider, "M") == 10 and lag_for(Provider(), "M") == 10
    assert lag_for(Provider, "Q") == default_lag("Q")
    assert lag_for(None, "A") == default_lag("A") == 365
    assert default_lag("D") < default_lag("W") < default_lag("M") < default_lag("Q")
    with pytest.raises(MacroError):
        default_lag("X")
    with pytest.raises(MacroError):
        validate_lag({"M": True})  # type: ignore[dict-item]
    assert validate_lag({"M": 3}) == {"M": 3}


# Regular first releases, read 2026-12-23 from each agency's release list (cited next to the
# provider's publication_lag).  A date without a stated time counts as the end of that day.
_PROVIDERS = {
    "fed": FedProvider,
    "eurostat": EurostatProvider,
    "bis": BisProvider,
    "bls": BlsProvider,
    "bea": BeaProvider,
}
_RELEASES = [
    # H.10, week of 2010-02-01, released Friday 2010-02-12 at 4:15 p.m. EST
    ("fed", "D", "2010-02-01", utc(2010, 2, 12, 21, 15)),
    # H.10, week of 2026-08-03, released Wednesday 2026-08-12 at 4:15 p.m. EDT
    ("fed", "D", "2026-08-03", utc(2026, 8, 12, 20, 15)),
    # H.8, week ending Wednesday 2025-12-17, released Monday 2025-12-29 at 4:15 p.m. EST
    ("fed", "W", "2025-12-17", utc(2025, 12, 29, 21, 15)),
    # Eurostat industrial production, releases 4-15042025-AP and 4-15102025-AP at 11:00 CEST
    ("eurostat", "M", "2025-02", utc(2025, 4, 15, 9)),
    ("eurostat", "M", "2025-08", utc(2025, 10, 15, 9)),
    # Eurostat quarterly government debt: 2-21102025-BP at 11:00 CEST, then 2026-01-22
    ("eurostat", "Q", "2025-Q2", utc(2025, 10, 21, 9)),
    ("eurostat", "Q", "2025-Q3", utc(2026, 1, 23)),
    # BIS release calendar: total credit for 2023-Q1, property prices for May 2026
    ("bis", "Q", "2023-Q1", utc(2023, 9, 19)),
    ("bis", "M", "2026-05", utc(2026, 8, 1)),
    # BLS ECI for 2025-Q4 (moved by the 2026 lapse, still inside the lag), 8:30 a.m. EST
    ("bls", "Q", "2025-Q4", utc(2026, 2, 10, 13, 30)),
    # BEA advance GDP for 2026-Q3 and personal income for October 2026 at 8:30 a.m. EDT / EST
    ("bea", "Q", "2026-Q3", utc(2026, 10, 29, 12, 30)),
    ("bea", "M", "2026-10", utc(2026, 11, 25, 13, 30)),
]


@pytest.mark.parametrize(("name", "frequency", "period", "released"), _RELEASES)
def test_estimated_dates_are_not_before_the_first_release(
    store: MacroStore, name: str, frequency: str, period: str, released: datetime
) -> None:
    lag = _PROVIDERS[name].publication_lag
    store.ingest(
        result([pt(period, "1")], frequency=frequency), lag=lag, fetched_at=utc(2027, 1, 1)
    )
    [row] = store.revisions("fake:X", period)
    assert row.pit == "estimated" and row.available_at >= released


def test_open_readonly_reads_but_never_writes_or_creates(tmp_path: Path) -> None:
    path = tmp_path / "macro.sqlite"
    with pytest.raises(MacroError, match="does not exist"):
        MacroStore.open_readonly(path)
    assert not path.exists()
    with MacroStore(path) as writable:
        writable.ingest(result([pt("2024-01", "1.5")]), lag=LAG, fetched_at=utc(2024, 6, 1))
    with MacroStore.open_readonly(path) as reader:
        assert [r.value for r in reader.history("fake:X")] == [Decimal("1.5")]
        with pytest.raises(sqlite3.OperationalError):
            reader.ingest(result([pt("2024-02", "2")]), lag=LAG, fetched_at=utc(2024, 6, 1))
