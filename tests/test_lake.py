"""Data lake: exact round trips, upserts, pruning, ordering, incremental ingest, compaction."""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import subprocess
import sys
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from vietquant.adapters import register_provider
from vietquant.adapters.base import AdapterError, ProviderInfo
from vietquant.cli.lake import add_lake_parser, run_lake
from vietquant.core.domain import Bar, Side, to_ns
from vietquant.lake import Lake, LakeError, ParquetEventSink, declare_closed, ingest_bars
from vietquant.lake.catalog import missing_ranges
from vietquant.markets import get_market
from vietquant.markets.base import TradingCalendar
from vietquant.runtime.events import (
    WOULD_TAKE,
    AccountEvent,
    BarEvent,
    BookLevel,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
)
from vietquant.tables import Table

D = Decimal
T0 = to_ns(datetime(2025, 1, 6, 9, 0, tzinfo=UTC))  # a Monday
SEC = 1_000_000_000
JAN = datetime(2025, 1, 31, 23, tzinfo=UTC)
FEB = datetime(2025, 2, 14, 23, tzinfo=UTC)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def info(name: str = "fakeprov") -> ProviderInfo:
    return ProviderInfo(
        name=name,
        title="Fake",
        markets=("crypto.spot",),
        data=True,
        streaming=False,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier="synthetic",
        terms_url="",
        docs_url="",
    )


class FakeProvider:
    """Weekday daily bars with a deterministic price per calendar day; records every call."""

    info = info()

    def __init__(self, *, fail: bool = False, broken: bool = False) -> None:
        self.calls: list[tuple[str, str, datetime, datetime]] = []
        self.fail = fail
        self.broken = broken

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        self.calls.append((symbol, interval, start, end))
        if self.fail:
            raise AdapterError("upstream down")
        rows = []
        day = start.replace(hour=12, minute=0, second=0, microsecond=0)  # close at 12:00 UTC
        if day < start:
            day += timedelta(days=1)
        while day <= end:
            if day.weekday() < 5:
                k = (day - utc(2025, 1, 1, 12)).days
                p = round(100 + random.Random(k).uniform(-1, 1), 2)  # no trend, no outliers
                high = p - 2 if self.broken else p + 1  # high below low: an error-severity issue
                rows.append((symbol, day, p, high, p - 1, p + 0.5, 1000.0 + k))
            day += timedelta(days=1)
        cols = ("symbol", "ts", "open", "high", "low", "close", "volume")
        return Table({c: [r[i] for r in rows] for i, c in enumerate(cols)})

    async def close(self) -> None:
        return None


def bars_table(symbol: str, days: range, close_bump: float = 0.0, year: int = 2025) -> Table:
    rows = []
    for d in days:
        ts = utc(year, 1, 1) + timedelta(days=d)
        p = 50.0 + d
        rows.append((symbol, ts, p, p + 1, p - 1, p + close_bump, 10.0 + d))
    cols = ("symbol", "ts", "open", "high", "low", "close", "volume")
    return Table({c: [r[i] for r in rows] for i, c in enumerate(cols)})


@pytest.fixture
def lake(tmp_path):
    return Lake(tmp_path / "lake")


def trade(i: int, instrument: str = "BINANCE:BTCUSDT", step: int = SEC) -> TradeTick:
    return TradeTick(
        ts_event=T0 + i * step,
        ts_init=T0 + i * step + 5,
        instrument=instrument,
        price=D("30000.12345678") + i,
        size=D("0.00000001") * (i + 1),
        aggressor=Side.BUY if i % 2 else Side.SELL,
        trade_id=f"t{i}",
    )


def order(i: int, **more: object) -> OrderEvent:
    ts = T0 + i * SEC
    return OrderEvent(
        ts_event=ts, ts_init=ts + 5, client_order_id=f"o{i}", instrument="BINANCE:BTCUSDT",
        state=OrderState.REJECTED, side=Side.SELL, quantity=D("0.5"), order_type="stop", **more,
    )  # fmt: skip


def fill(i: int, **more: object) -> FillEvent:
    ts = T0 + i * SEC
    return FillEvent(
        ts_event=ts, ts_init=ts + 5, client_order_id=f"o{i}", instrument="BINANCE:BTCUSDT",
        side=Side.BUY, price=D("30000.5"), quantity=D("0.5"), fee=D("15.1"), **more,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("kind", "plain", "full", "added"),
    [
        ("trades", trade(1), dataclasses.replace(trade(2), off_book=True), ["off_book"]),
        (
            "orders",
            order(1),
            order(2, trigger_price=D("29000.5"), reason_code=WOULD_TAKE),
            ["trigger_price", "reason_code"],
        ),
        (
            "fills",
            fill(1),
            fill(2, fee_instrument="BINANCE:BNBUSDT", fee_quantity=D("0.0251")),
            ["fee_instrument", "fee_quantity"],
        ),
    ],
)
def test_added_columns_are_kept_and_older_files_read_their_default(
    tmp_path, kind, plain, full, added
):
    pq = pytest.importorskip("pyarrow.parquet")
    fresh = Lake(tmp_path / "new")
    fresh.write_events([full, plain])
    assert list(fresh.events(kinds=[kind])) == [plain, full]
    old = Lake(tmp_path / "old")
    old.write_events([plain])
    digest = old.content_hash(kind)
    [path] = old.root.rglob("part-*.parquet")
    pq.write_table(pq.ParquetFile(path).read().drop_columns(added), path)
    assert list(old.events(kinds=[kind])) == [plain]
    assert old.content_hash(kind) == digest  # the digest of the old rows stands
    query = f"SELECT {', '.join(added)} FROM {kind} ORDER BY ts_init"
    assert list(old.query(query)[added[0]]) == [getattr(plain, added[0])]  # only old files
    old.write_events([full])  # an old file and a new row in one partition
    assert list(old.events(kinds=[kind])) == [plain, full]
    assert old.content_hash(kind) == fresh.content_hash(kind) != digest
    rows = old.query(query)
    assert [list(rows[c]) for c in added] == [
        [getattr(e, c) if not isinstance(getattr(e, c), Decimal) else float(getattr(e, c))
         for e in (plain, full)]
        for c in added
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("full", "added"),
    [
        (dataclasses.replace(trade(2), off_book=True), {"off_book": False}),
        (
            order(2, trigger_price=D("29000.5"), reason_code=WOULD_TAKE),
            {"trigger_price": None, "reason_code": ""},
        ),
        (
            fill(2, fee_instrument="BINANCE:BNBUSDT", fee_quantity=D("0.0251")),
            {"fee_instrument": "", "fee_quantity": D(0)},
        ),
    ],
)
def test_ingesting_a_recording_again_completes_the_events_an_older_version_stored(
    tmp_path, full, added
):
    pq = pytest.importorskip("pyarrow.parquet")
    lake = Lake(tmp_path / "lake")
    kind = full.kind
    lake.write_events([dataclasses.replace(full, **added)])  # what the older version kept
    [path] = lake.root.rglob("part-*.parquet")
    pq.write_table(pq.ParquetFile(path).read().drop_columns(list(added)), path)
    assert lake.write_events([full]).added == 0  # the same event, now complete
    assert list(lake.events(kinds=[kind])) == [full]
    assert lake.write_events([dataclasses.replace(full, **added)]).added == 0
    assert list(lake.events(kinds=[kind])) == [full]


def test_the_lake_stores_every_field_of_every_runtime_event():
    from vietquant.lake.catalog import DATASETS
    from vietquant.runtime import events

    kinds = {
        cls.kind: {f.name for f in dataclasses.fields(cls)}
        for cls in vars(events).values()
        if isinstance(cls, type) and issubclass(cls, events.Event) and cls is not events.Event
    }
    stored = {ds.event: set(ds.names) | ({"interval"} if ds.interval else set())
              for ds in DATASETS.values()}  # fmt: skip
    assert {
        kind: names - stored[kind] for kind, names in kinds.items() if names - stored[kind]
    } == {}


# ------------------------------------------------------------------------------- bars
def test_bars_round_trip_is_exact(lake):
    bars = [
        Bar("HPG", to_ns(utc(2025, 1, 2)), D("25.55"), D("26.1"), D("25.2"), D("26"), D("1234567")),
        Bar(
            "HPG",
            to_ns(utc(2025, 1, 3)),
            D("0.00001234"),
            D("0.00001300"),
            D("0.00001"),
            D("0.0000125"),
            D("1E+3"),
        ),
        Bar(
            "HPG",
            to_ns(utc(2025, 1, 6)),
            D("9999999999999999999999.9999999999"),
            D("9999999999999999999999.9999999999"),
            D("1"),
            D("2"),
            D("0"),
        ),
    ]
    summary = lake.write_bars(bars, "HOSE", "1d", source="unit")
    assert (summary.rows, summary.added, summary.partitions) == (3, 3, 1)
    data = lake.read_bars("HOSE:HPG", "1d", as_="market_data")
    got = [data.bar("HPG", b.ts_ns) for b in bars]
    assert got == bars  # Decimal equality: nothing rounded
    assert [str(b.open) for b in got][:2] == ["25.55", "0.00001234"]
    table = lake.read_bars(["HPG"], "1d", venue="HOSE")
    assert table["open"][:2] == (25.55, 0.00001234)
    assert table["ts"][0] == utc(2025, 1, 2) and table["venue"][0] == "HOSE"
    assert lake.query(
        "SELECT source, close FROM bars WHERE close = 26", as_="arrow"
    ).to_pylist() == [{"source": "unit", "close": D("26")}]


def test_bars_reject_what_cannot_be_stored_exactly(lake):
    too_fine = [
        Bar("X", to_ns(utc(2025, 1, 2)), D("1.00000000001"), D("2"), D("1"), D("1"), D("1"))
    ]
    with pytest.raises(LakeError, match=r"bars\.open"):
        lake.write_bars(too_fine, "V", "1d")
    nan = Table({**bars_table("X", range(2)).to_dict(), "close": [1.0, float("nan")]})
    with pytest.raises(LakeError, match=r"bars\.close"):
        lake.write_bars(nan, "V", "1d")
    with pytest.raises(LakeError, match="missing columns"):
        lake.write_bars(Table({"symbol": ["X"]}), "V", "1d")
    with pytest.raises(LakeError, match="venue"):
        lake.write_bars(bars_table("X", range(2)), "A:B", "1d")
    with pytest.raises(LakeError, match="interval"):
        lake.write_bars(bars_table("X", range(2)), "V", "1/d")
    assert not lake.files()  # nothing half-written


def test_bar_upsert_dedups_and_newest_wins(lake):
    lake.write_bars(bars_table("A", range(10)), "V", "1d")
    again = lake.write_bars(bars_table("A", range(5, 15), close_bump=0.25), "V", "1d")
    assert (again.rows, again.added) == (10, 5)  # 5 replaced, 5 new
    assert again.changed == 5  # days 5-9 held other closes: superseded, and the write says so
    same = lake.write_bars(bars_table("A", range(5, 15), close_bump=0.25), "V", "1d")
    assert (same.added, same.changed) == (0, 0)  # identical rows replace nothing
    relabelled = lake.write_bars(bars_table("A", range(0, 2)), "V", "1d", source="other")
    assert (relabelled.added, relabelled.changed) == (0, 2)  # same prices, new lineage
    table = lake.read_bars("V:A", "1d")
    assert len(table) == 15
    closes = dict(zip((t.day for t in table["ts"]), table["close"], strict=True))
    assert (
        closes[1] == 50.0 and closes[6] == 55.0 + 0.25 and closes[15] == 64.25
    )  # day 14 -> Jan 15
    assert len(lake.files("bars")) == 1  # overlapping files were merged, not piled up
    dup = Table({c: v * 2 for c, v in bars_table("A", range(20, 22)).to_dict().items()})
    assert lake.write_bars(dup, "V", "1d").added == 2  # identical rows inside one write
    assert len(lake.read_bars("V:A", "1d")) == 17


def test_partition_pruning_touches_only_needed_files(lake):
    for venue, symbol in (("HOSE", "HPG"), ("HOSE", "VNM"), ("HNX", "SHB")):
        lake.write_bars(bars_table(symbol, range(0, 5)), venue, "1d")
        lake.write_bars(bars_table(symbol, range(0, 5), year=2024), venue, "1d")
    lake.write_bars(bars_table("HPG", range(0, 5)), "HOSE", "1w")
    assert len(lake.files("bars")) == 7
    lake.read_bars("HOSE:HPG", "1d", start=utc(2025, 1, 1), end=utc(2025, 12, 31))
    scanned = {p.relative_to(lake.root).parent.as_posix() for p in lake.last_scan}
    assert scanned == {"kind=bars/interval=1d/venue=HOSE/symbol=HPG/year=2025"}
    lake.read_bars(["HOSE:HPG", "HNX:SHB"], "1d")
    assert len(lake.last_scan) == 4
    assert len(lake.read_bars("HOSE:HPG", "1d", start=utc(2025, 1, 3), end=utc(2025, 1, 4))) == 2
    # SQL filters on partition columns prune as well: only the matching rows come back
    got = lake.query(
        "SELECT DISTINCT venue, symbol, year FROM bars WHERE symbol = 'SHB' AND year = 2024"
    )
    assert list(got.rows()) == [{"venue": "HNX", "symbol": "SHB", "year": 2024}]
    assert lake.partitions("bars", interval="1w")[0].symbol == "HPG"


def test_odd_symbols_are_path_safe(lake):
    lake.write_bars(bars_table("^VN/X 30", range(2)), "IDX", "1d")
    assert lake.read_bars("IDX:^VN/X 30", "1d")["symbol"] == ("^VN/X 30", "^VN/X 30")
    assert lake.query("SELECT DISTINCT symbol FROM bars").rows().__next__() == {
        "symbol": "^VN/X 30"
    }


# ----------------------------------------------------------------------------- events
def mixed_events() -> list:
    out: list = []
    for i in range(30):
        out.append(trade(i, "BINANCE:BTCUSDT", step=3 * SEC))
        out.append(trade(i, "BINANCE:ETHUSDT", step=7 * SEC))
    out.append(
        QuoteTick(
            ts_event=T0 + 1,
            ts_init=T0 + 2,
            instrument="BINANCE:BTCUSDT",
            bid=D("1.5"),
            bid_size=D("2"),
            ask=None,
            ask_size=D("0"),
        )
    )
    out.append(
        BookSnapshot(
            ts_event=T0 + 3,
            ts_init=T0 + 4,
            instrument="HOSE:HPG",
            sequence=7,
            bids=(BookLevel(price=D("25.5"), size=D("100")),),
            asks=(
                BookLevel(price=D("25.6"), size=D("200")),
                BookLevel(price=D("25.7"), size=D("1")),
            ),
        )
    )
    out.append(
        StatusEvent(
            ts_event=T0,
            ts_init=T0 + 6,
            instrument="HOSE:HPG",
            status=InstrumentStatus.AUCTION,
            reference=D("25.55"),
            floor=D("23.8"),
            ceiling=D("27.3"),
            detail="ATO",
        )
    )
    out.append(
        OrderEvent(
            ts_event=T0 + 8,
            ts_init=T0 + 9,
            client_order_id="c1",
            instrument="HOSE:HPG",
            state=OrderState.ACCEPTED,
            side=Side.BUY,
            quantity=D("100"),
            order_type="limit",
            price=D("25.5"),
        )
    )
    out.append(
        FillEvent(
            ts_event=T0 + 10,
            ts_init=T0 + 11,
            client_order_id="c1",
            instrument="HOSE:HPG",
            side=Side.BUY,
            price=D("25.5"),
            quantity=D("100"),
            fee=D("38.25"),
            liquidity="auction",
        )
    )
    out.append(
        AccountEvent(
            ts_event=T0 + 12,
            ts_init=T0 + 13,
            currency="VND",
            cash=D("1000000"),
            equity=D("1200000"),
            buying_power=D("900000"),
        )
    )
    out.append(
        LogEvent(
            ts_event=T0 + 14,
            ts_init=T0 + 15,
            level="warning",
            message="reconnect",
            source="ws",
            data={"b": "2", "a": "1"},
        )
    )
    out.append(
        BarEvent(
            ts_event=T0 + 20,
            ts_init=T0 + 21,
            instrument="BINANCE:BTCUSDT",
            interval="1m",
            open=D("1"),
            high=D("2"),
            low=D("1"),
            close=D("2"),
            volume=D("3"),
        )
    )
    return out


def test_events_round_trip_in_ts_init_order(lake):
    events = mixed_events()
    random.Random(7).shuffle(events)
    summary = lake.write_events(events, batch_size=17)
    assert summary.rows == len(events) and summary.added == len(events)
    got = list(lake.events())
    assert len(got) == len(events)
    assert [e.ts_init for e in got] == sorted(e.ts_init for e in events)
    remaining = list(got)
    for event in events:
        remaining.remove(event)  # equality: exact Decimals, enums, levels, dicts
    assert not remaining
    btc = list(lake.events(instruments=["BINANCE:BTCUSDT"], kinds=["trade", "quotes"]))
    assert {type(e) for e in btc} == {TradeTick, QuoteTick}
    assert all(e.instrument == "BINANCE:BTCUSDT" for e in btc)
    window = list(lake.events(kinds=["trades"], start=T0 + 30 * SEC, end=T0 + 60 * SEC))
    assert window and all(T0 + 30 * SEC <= e.ts_init <= T0 + 60 * SEC for e in window)
    assert len(list(lake.events(instruments=["HOSE:HPG"]))) == 4  # no instrument-less events
    with pytest.raises(LakeError, match="unknown kind"):
        lake.events(kinds=["nope"])


def test_events_prune_by_day_and_instrument(lake):
    day = 86_400 * SEC
    lake.write_events([trade(0), trade(1)])
    lake.write_events(
        [
            TradeTick(
                ts_event=T0 + 3 * day,
                ts_init=T0 + 3 * day,
                instrument="BINANCE:BTCUSDT",
                price=D(1),
                size=D(1),
            )
        ]
    )
    lake.write_events([trade(2, "KRAKEN:XBTUSD")])
    assert len(lake.files("trades")) == 3
    list(lake.events(instruments=["BINANCE:BTCUSDT"], start=T0 + 2 * day))
    assert len(lake.last_scan) == 1 and "date=2025-01-09" in str(lake.last_scan[0])
    list(lake.events(instruments=["KRAKEN:XBTUSD"]))
    assert "venue=KRAKEN" in str(lake.last_scan[0]) and len(lake.last_scan) == 1


def test_event_writes_are_idempotent_and_append_without_rewrite(lake):
    batch = [trade(i) for i in range(50)]
    assert lake.write_events(batch).added == 50
    assert lake.write_events(batch).added == 0
    assert lake.write_events(batch + [trade(50)]).added == 1
    assert len(list(lake.events())) == 51
    before = set(lake.files("trades"))
    lake.write_events([trade(i) for i in range(100, 110)])  # later than everything stored
    after = set(lake.files("trades"))
    assert before < after and len(after) == len(before) + 1  # appended, old file untouched
    with pytest.raises(LakeError, match=r"trades\.price"):
        lake.write_events(
            [
                TradeTick(
                    ts_event=1, ts_init=1, instrument="V:S", price=D("1.000000000001"), size=D(1)
                )
            ]
        )


def test_sql_is_exact_and_empty_kinds_are_queryable(lake):
    events = [trade(i) for i in range(20)]
    lake.write_events(events)
    got = lake.query("SELECT sum(price * size) AS notional FROM trades", as_="arrow")
    assert got.column("notional")[0].as_py() == sum(e.price * e.size for e in events)
    assert lake.query("SELECT count(*) AS n FROM quotes")["n"] == (0,)
    by = lake.query(
        "SELECT venue, symbol, count(*) AS n, min(ts) AS first FROM trades GROUP BY ALL"
    )
    assert list(by.rows())[0]["n"] == 20
    with pytest.raises(LakeError, match="query failed"):
        lake.query("SELECT nope FROM trades")


# ----------------------------------------------------------------------------- ingest
def test_ingest_is_incremental_and_audited(lake):
    provider = FakeProvider()
    now = utc(2025, 3, 1)
    first = ingest_bars(
        provider, ["HPG", "VNM"], "1d", utc(2025, 1, 1), JAN, lake, venue="HOSE", now=now
    )
    assert first.ok and len(provider.calls) == 2
    hpg = first.symbols[0]
    assert (hpg.status, hpg.fetched_rows, hpg.added_rows) == (
        "fetched",
        23,
        23,
    )  # Jan 2025 weekdays
    assert hpg.quality["ok"] and hpg.quality["score"] == 100.0
    again = ingest_bars(
        provider,
        ["HPG", "VNM"],
        "1d",
        utc(2025, 1, 5),
        utc(2025, 1, 20),
        lake,
        venue="HOSE",
        now=now,
    )
    assert len(provider.calls) == 2  # nothing requested: the range is covered
    assert [s.status for s in again.symbols] == ["up_to_date"] * 2
    ext = ingest_bars(provider, ["HOSE:HPG"], "1d", utc(2025, 1, 1), FEB, lake, now=now)
    assert len(provider.calls) == 3
    sym, _, a, b = provider.calls[-1]
    # the gap plus the last three stored bars (29-31 Jan), which are compared and not stored
    assert sym == "HPG" and a == utc(2025, 1, 29, 12)
    assert b == FEB
    assert (ext.symbols[0].added_rows, ext.symbols[0].readjusted_rows) == (10, 0)
    table = lake.read_bars("HOSE:HPG", "1d")
    assert len(table) == 33 and list(table["ts"]) == sorted(table["ts"])
    cov = list(lake.coverage().rows())
    assert len(cov) == 2 and {r["instrument"] for r in cov} == {"HOSE:HPG", "HOSE:VNM"}
    assert max(r["end"] for r in cov) == FEB
    # the end of a range is capped at "now": a later run completes it
    late = ingest_bars(
        provider, ["HOSE:HPG"], "1d", utc(2025, 2, 1), utc(2025, 4, 1), lake, now=utc(2025, 2, 20)
    )
    assert late.symbols[0].ranges[-1][1] == utc(2025, 2, 20)
    ingest_bars(
        provider, ["HOSE:HPG"], "1d", utc(2025, 2, 1), utc(2025, 4, 1), lake, now=utc(2025, 3, 5)
    )
    assert provider.calls[-1][3] == utc(2025, 3, 5)
    assert lake.read_bars("HOSE:HPG", "1d")["ts"][-1] == utc(2025, 3, 4, 12)


def test_ingest_failures_are_reported_and_not_marked_covered(lake):
    down = FakeProvider(fail=True)
    report = ingest_bars(down, ["HPG"], "1d", utc(2025, 1, 1), JAN, lake, now=utc(2025, 3, 1))
    assert not report.ok and report.symbols[0].status == "failed"
    assert "upstream down" in report.symbols[0].error
    assert not list(lake.coverage().rows())
    ok = FakeProvider()
    ingest_bars(ok, ["HPG"], "1d", utc(2025, 1, 1), JAN, lake, now=utc(2025, 3, 1))
    assert len(ok.calls) == 1  # still fetched: failure left no coverage
    with pytest.raises(LakeError, match="timezone-aware"):
        ingest_bars(ok, ["HPG"], "1d", datetime(2025, 1, 1), JAN, lake)


def test_ingest_strict_quality_gate(lake):
    bad = FakeProvider(broken=True)
    strict = ingest_bars(
        bad, ["HPG"], "1d", utc(2025, 1, 1), JAN, lake, strict=True, now=utc(2025, 3, 1)
    )
    s = strict.symbols[0]
    assert (
        s.status == "rejected" and not s.quality["ok"] and s.quality["issues"]["invalid_ohlc"] > 0
    )
    assert not lake.files() and not list(lake.coverage().rows())
    loose = ingest_bars(bad, ["HPG"], "1d", utc(2025, 1, 1), JAN, lake, now=utc(2025, 3, 1))
    assert loose.ok and loose.symbols[0].added_rows == 23 and not loose.symbols[0].quality["ok"]


def test_missing_ranges():
    assert missing_ranges(0, 100, []) == [(0, 100)]
    assert missing_ranges(0, 100, [(0, 100)]) == []
    gaps = missing_ranges(0, 10_000_000, [(2_000_000, 3_000_000), (6_000_000, 7_000_000)])
    assert gaps == [(0, 1_999_000), (3_001_000, 5_999_000), (7_001_000, 10_000_000)]
    assert missing_ranges(2_500_000, 2_800_000, [(2_000_000, 3_000_000)]) == []


# ------------------------------------------------------------------- coverage evidence
# Oracles: HOSE trading days around Tet 2026 (closed Mon 16 - Fri 20 Feb, HOSE notice of the
# 2026 calendar); HOSE sessions 09:00-11:30 and 13:00-14:45 Hanoi time (UTC+7).
HCM = ZoneInfo("Asia/Ho_Chi_Minh")
TET_SESSIONS = [date(2026, 2, d) for d in (9, 10, 11, 12, 13, 23, 24, 25, 26, 27)]
LATER = utc(2026, 3, 1)


class Scripted:
    """Serves bars at fixed close stamps; ``closes[i]`` is the close of every bar on call i+1."""

    info = info("scripted")

    def __init__(self, stamps: list[datetime], closes: list[float] | None = None) -> None:
        self.stamps = stamps
        self.closes = closes or [10.0]
        self.calls: list[tuple[datetime, datetime]] = []

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        self.calls.append((start, end))
        close = self.closes[min(len(self.calls), len(self.closes)) - 1]
        ts = [t for t in self.stamps if start <= t <= end]
        n = len(ts)
        return Table(
            {
                "symbol": [symbol] * n,
                "ts": ts,
                "open": [10.0] * n,
                "high": [12.0] * n,
                "low": [9.0] * n,
                "close": [close] * n,
                "volume": [100.0] * n,
            }
        )

    async def close(self) -> None:
        return None


class Silent(Scripted):
    """Answers every request with an empty table."""

    def __init__(self) -> None:
        super().__init__([])


def test_cli_calendar_coverage_and_declared_closure(cli, lake):
    try:
        register_provider("silentlake", Silent)
    except ValueError:
        pass
    root = str(lake.root)
    tet = ("--start", "2026-02-14T09:00:00+07:00", "--end", "2026-02-22T23:00:00+07:00")
    code, out, _ = cli(
        "ingest", "silentlake", "--symbols", "HOSE:HPG", *tet, "--calendar", "vn.hose",
        "--root", root, "--json",
    )  # fmt: skip
    assert code == 0 and json.loads(out)["symbols"][0]["coverage"] == "closed"
    week = ("--start", "2026-02-02", "--end", "2026-02-06")
    args = ("--symbols", "HOSE:VNM", *week, "--calendar", "vn.hose", "--root", root)
    code, out, _ = cli("ingest", "silentlake", *args)
    assert code == 0 and "empty" in out and "coverage uncovered" in out
    assert "asked again on the next run" in out
    blank = ("--symbols", "HOSE:VNM", *week, "--basis", " ", "--root", root)
    code, _, err = cli("declare-closed", *blank)
    assert code == 2 and "basis" in err
    code, out, _ = cli(
        "declare-closed", "--symbols", "HOSE:VNM", *week, "--basis", "HOSE notice 99",
        "--root", root,
    )  # fmt: skip
    assert code == 0 and "HOSE:VNM" in out
    code, out, _ = cli("ingest", "silentlake", *args, "--json")
    assert json.loads(out)["symbols"][0]["status"] == "up_to_date"
    code, out, _ = cli("info", "--coverage", "--root", root, "--json")
    rows = {r["instrument"]: r for r in json.loads(out)["rows"]}
    assert rows["HOSE:VNM"]["basis"] == "HOSE notice 99" and rows["HOSE:HPG"]["status"] == "closed"


def test_p10_empty_answer_is_asked_again_and_a_revision_is_reported(lake):
    day, now = utc(2025, 1, 2), utc(2025, 1, 6)
    # call 1 answers with an empty table (an outage); call 2 closes at 10; then revised to 11
    provider = Scripted([], closes=[10.0, 10.0, 11.0, 11.0])

    def run(**kwargs):
        report = ingest_bars(provider, ["Z:A"], "1d", day, day, lake, strict=True, **kwargs)
        return report.symbols[0]

    first = run(now=now)
    assert (first.status, first.coverage, len(provider.calls)) == ("empty", "uncovered", 1)
    provider.stamps = [day]
    second = run(now=now)
    assert len(provider.calls) == 2  # not "up_to_date": the empty answer proved nothing
    assert (second.status, second.added_rows, second.coverage) == ("fetched", 1, "unchecked")
    revised = run(now=LATER, refetch=True)  # the vendor revised the close from 10 to 11
    assert (revised.added_rows, revised.changed_rows) == (0, 1)
    assert lake.read_bars("Z:A", "1d")["close"] == (11.0,)
    (row,) = lake.coverage().rows()
    assert row["as_of"] == LATER  # the refetched answer superseded the first one
    same = run(now=LATER, refetch=True)
    assert (same.changed_rows, len(provider.calls)) == (0, 4)


@pytest.mark.parametrize("hour", [8, 17])  # 15:00 Hanoi, and the local midnight ending the day
def test_tet_is_no_gap_but_a_missing_trading_day_is(lake, hour):
    stamps = [datetime.combine(d, time(hour), UTC) for d in TET_SESSIONS]
    a, b = datetime(2026, 2, 9, tzinfo=HCM), datetime(2026, 2, 27, 23, tzinfo=HCM)
    whole = Scripted(stamps)
    full = ingest_bars(whole, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    assert (full.symbols[0].coverage, full.symbols[0].missing_sessions) == ("complete", 0)
    gappy = Scripted([t for t in stamps if t.day != 11])
    holed = ingest_bars(gappy, ["HOSE:BBB"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    assert (holed.symbols[0].coverage, holed.symbols[0].missing_sessions) == ("partial", 1)


def test_a_second_stamp_convention_for_the_same_session_is_flagged_and_kept(lake):
    days = [date(2026, 2, d) for d in (2, 3, 4, 5, 6)]  # Monday to Friday, all HOSE sessions
    a, b = datetime(2026, 2, 2, tzinfo=HCM), datetime(2026, 2, 7, 12, tzinfo=HCM)
    midnight = Scripted([datetime.combine(d, time(17), UTC) for d in days])  # 00:00 next day
    first = ingest_bars(midnight, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    assert (first.symbols[0].coverage, first.symbols[0].conflicting_sessions) == ("complete", 0)
    afternoon = Scripted([datetime.combine(d, time(8), UTC) for d in days])  # 15:00 that day
    with pytest.warns(UserWarning, match="more than one daily bar"):
        again = ingest_bars(
            afternoon, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER, refetch=True
        )
    s = again.symbols[0]
    assert (s.added_rows, s.conflicting_sessions, s.coverage) == (5, 5, "conflict")
    assert len(lake.read_bars("HOSE:AAA", "1d")) == 10  # nothing was dropped silently
    later = ingest_bars(afternoon, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    assert later.symbols[0].coverage == "conflict"  # the evidence stays until a rebuild
    # stamps 15 hours apart on consecutive sessions are not a conflict
    alternating = [datetime.combine(d, time(17 if d.day % 2 else 8), UTC) for d in days]
    mixed = ingest_bars(
        Scripted(alternating), ["HOSE:BBB"], "1d", a, b, lake, calendar="vn.hose", now=LATER
    )
    assert (mixed.symbols[0].coverage, mixed.symbols[0].conflicting_sessions) == ("complete", 0)


class Adjusted:
    """Daily bars at one flat ``price``; changing it re-adjusts the source's whole history."""

    info = info("adjusted")

    def __init__(self, stamps: list[datetime]) -> None:
        self.stamps, self.price = stamps, 100.0
        self.calls: list[tuple[datetime, datetime]] = []

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        self.calls.append((start, end))
        ts = [t for t in self.stamps if start <= t <= end]
        n, p = len(ts), self.price
        prices = {c: [p] * n for c in ("open", "high", "low", "close")}
        return Table({"symbol": [symbol] * n, "ts": ts, **prices, "volume": [100.0] * n})

    async def close(self) -> None:
        return None


def test_a_source_that_readjusted_its_history_is_reported(lake):
    days = (utc(2026, 1, 5, 8) + timedelta(days=k) for k in range(33))  # 5 Jan - 6 Feb 2026
    provider = Adjusted([t for t in days if t.weekday() < 5])  # HOSE sessions: no holiday
    start, january = datetime(2026, 1, 5, tzinfo=HCM), datetime(2026, 1, 30, 23, tzinfo=HCM)
    first = ingest_bars(provider, ["HOSE:AAA"], "1d", start, january, lake, calendar="vn.hose",
                        now=LATER)  # fmt: skip
    assert (first.symbols[0].added_rows, first.symbols[0].coverage) == (20, "complete")
    provider.price = 50.0  # a 2-for-1 split, applied by the source to every past bar
    week = datetime(2026, 2, 6, 23, tzinfo=HCM)
    with pytest.warns(UserWarning, match="history re-adjusted"):
        report = ingest_bars(
            provider, ["HOSE:AAA"], "1d", start, week, lake, calendar="vn.hose", now=LATER
        )
    s = report.symbols[0]
    # 28, 29 and 30 Jan were asked for again: all three now close at 50 at the source
    assert (s.readjusted_rows, s.added_rows, s.changed_rows) == (3, 5, 0)
    stored = lake.read_bars("HOSE:AAA", "1d")
    closes = dict(zip(stored["ts"], stored["close"], strict=True))
    assert (closes[utc(2026, 1, 30, 8)], closes[utc(2026, 2, 2, 8)]) == (100.0, 50.0)
    # a source that changed nothing raises no warning
    lake2 = Lake(lake.root.parent / "lake2")
    provider.price = 100.0
    ingest_bars(provider, ["HOSE:AAA"], "1d", start, january, lake2, calendar="vn.hose", now=LATER)
    same = ingest_bars(provider, ["HOSE:AAA"], "1d", start, week, lake2, calendar="vn.hose",
                       now=LATER)  # fmt: skip
    assert same.symbols[0].readjusted_rows == 0


def test_a_hole_the_source_fills_after_readjusting_is_not_stored(lake):
    days = (utc(2026, 1, 5, 8) + timedelta(days=k) for k in range(33))  # 5 Jan - 6 Feb 2026
    sessions = [t for t in days if t.weekday() < 5]
    hole = utc(2026, 1, 29, 8)
    provider = Adjusted([t for t in sessions if t != hole])
    start, january = datetime(2026, 1, 5, tzinfo=HCM), datetime(2026, 1, 30, 23, tzinfo=HCM)
    ingest_bars(provider, ["HOSE:AAA"], "1d", start, january, lake, calendar="vn.hose", now=LATER)
    provider.stamps, provider.price = sessions, 50.0  # the source now has 29 Jan, at 50
    week = datetime(2026, 2, 6, 23, tzinfo=HCM)
    with pytest.warns(UserWarning, match="history re-adjusted"):
        report = ingest_bars(
            provider, ["HOSE:AAA"], "1d", start, week, lake, calendar="vn.hose", now=LATER
        )
    s = report.symbols[0]
    assert (s.readjusted_rows, s.added_rows) == (3, 5)  # 27, 28 and 30 Jan; 2-6 Feb
    stored = lake.read_bars("HOSE:AAA", "1d")
    assert hole not in stored["ts"] and len(stored) == 19 + 5  # 100, 100, (hole), 100, then 50


def test_daily_bars_on_another_clock_are_refused_and_17z_bars_pass_the_gate(lake):
    days = [date(2026, 2, d) for d in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13)]  # two HOSE weeks
    a, friday = datetime(2026, 2, 2, tzinfo=HCM), datetime(2026, 2, 7, 12, tzinfo=HCM)
    midnight = Scripted([datetime.combine(d, time(17), UTC) for d in days])  # 00:00 next day
    first = ingest_bars(midnight, ["HOSE:AAA"], "1d", a, friday, lake, calendar="vn.hose",
                        now=LATER, strict=True)  # fmt: skip
    s = first.symbols[0]
    # a stamp at the midnight ending a session dates that session, so nothing is off calendar
    assert (s.status, s.added_rows, s.quality["missing_bars"]) == ("fetched", 5, 0)
    assert "off_calendar" not in s.quality["issues"]
    afternoon = Scripted([datetime.combine(d, time(8), UTC) for d in days])  # 15:00 that day
    b = datetime(2026, 2, 14, 12, tzinfo=HCM)
    again = ingest_bars(afternoon, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    s = again.symbols[0]
    assert (s.status, s.added_rows, again.ok) == ("rejected", 0, False)
    assert "(17:00:00 UTC stored, 08:00:00 UTC at the source now)" in s.error
    assert len(lake.read_bars("HOSE:AAA", "1d")) == 5


def test_intraday_bars_on_another_clock_warn_and_only_new_bars_are_stored(lake):
    hours = [utc(2026, 2, 2, h) for h in range(12)]
    ingest_bars(Scripted(hours), ["X:A"], "1h", utc(2026, 2, 2), utc(2026, 2, 2, 11, 30), lake,
                now=LATER)  # fmt: skip
    shifted = Scripted([utc(2026, 2, 2, h, 30) for h in range(18)])  # now stamped at :30
    with pytest.warns(UserWarning, match=r"another clock \(11:00:00 UTC stored, 11:30:00 UTC"):
        report = ingest_bars(shifted, ["X:A"], "1h", utc(2026, 2, 2), utc(2026, 2, 2, 18), lake,
                             now=LATER)  # fmt: skip
    assert report.symbols[0].added_rows == 6  # 12:30 to 17:30
    stored = lake.read_bars("X:A", "1h")["ts"]
    assert [t for t in stored if t.minute == 30] == [utc(2026, 2, 2, h, 30) for h in range(12, 18)]


def test_a_source_with_less_history_than_the_lake_is_no_clock_change(lake):
    stored = [datetime.combine(date(2026, 2, d), time(8), UTC) for d in (2, 3, 4, 5, 6)]
    a, friday = datetime(2026, 2, 2, tzinfo=HCM), datetime(2026, 2, 6, 23, tzinfo=HCM)
    ingest_bars(Scripted(stored), ["HOSE:AAA"], "1d", a, friday, lake, calendar="vn.hose",
                now=LATER)  # fmt: skip
    # the source now starts on 9 Feb, same clock; the request starts on 11 Feb, so it is asked
    # from the stored 4 Feb on and answers 9 and 10 Feb, on dates the lake does not hold
    later = Scripted([datetime.combine(date(2026, 2, d), time(8), UTC) for d in range(9, 14)])
    b = datetime(2026, 2, 13, 23, tzinfo=HCM)
    report = ingest_bars(later, ["HOSE:AAA"], "1d", datetime(2026, 2, 11, tzinfo=HCM), b, lake,
                         calendar="vn.hose", now=LATER)  # fmt: skip
    s = report.symbols[0]
    assert (s.status, s.added_rows, s.error) == ("fetched", 3, "")
    assert later.calls[-1][0] == stored[2]


def test_a_filled_hole_is_compared_on_both_sides_and_a_backfill_on_another_clock_refused(lake):
    days = (utc(2026, 1, 5, 8) + timedelta(days=k) for k in range(26))  # 5-30 Jan 2026
    provider = Adjusted([t for t in days if t.weekday() < 5])
    first, end = datetime(2026, 1, 5, tzinfo=HCM), datetime(2026, 1, 30, 23, tzinfo=HCM)
    friday, monday = datetime(2026, 1, 9, 23, tzinfo=HCM), datetime(2026, 1, 19, tzinfo=HCM)
    for a, b in ((first, friday), (monday, end)):  # 5-9 and 19-30 Jan stored
        ingest_bars(provider, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    provider.price = 50.0  # 12-16 Jan are missing; the source re-adjusted everything since
    with pytest.warns(UserWarning, match="history re-adjusted"):
        report = ingest_bars(provider, ["HOSE:AAA"], "1d", first, end, lake, calendar="vn.hose",
                             now=LATER)  # fmt: skip
    s = report.symbols[0]
    assert (s.readjusted_rows, s.added_rows) == (6, 5)  # 7-9 and 19-21 Jan; 12-16 Jan stored
    # a backfill before the stored range, from a source that now stamps 07:45 instead of 08:00
    lake2 = Lake(lake.root.parent / "lake2")
    sessions = [utc(2026, 1, d) for d in (5, 6, 7, 8, 9, 12, 13, 14, 15, 16)]
    old = Scripted([t.replace(hour=8) for t in sessions[5:]])
    ingest_bars(old, ["HOSE:AAA"], "1d", datetime(2026, 1, 12, tzinfo=HCM), end, lake2,
                calendar="vn.hose", now=LATER)  # fmt: skip
    moved = Scripted([t.replace(hour=7, minute=45) for t in sessions])
    back = ingest_bars(moved, ["HOSE:AAA"], "1d", first, end, lake2, calendar="vn.hose",
                       now=LATER).symbols[0]  # fmt: skip
    assert (back.status, back.added_rows) == ("rejected", 0)
    assert "(08:00:00 UTC stored, 07:45:00 UTC at the source now)" in back.error


class Early(Scripted):
    """``Scripted``, answering from a week before the requested start."""

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        return super().bars(symbol, interval, start - timedelta(days=7), end)


def test_rows_before_the_requested_range_are_never_stored(lake):
    stamps = [datetime.combine(date(2026, 2, d), time(8), UTC) for d in (2, 3, 4, 5, 6, 9, 10)]
    a, b = datetime(2026, 2, 9, tzinfo=HCM), datetime(2026, 2, 10, 23, tzinfo=HCM)
    report = ingest_bars(Early(stamps), ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose",
                         now=LATER)  # fmt: skip
    assert report.symbols[0].added_rows == 2
    assert lake.read_bars("HOSE:AAA", "1d")["ts"] == tuple(stamps[5:])


@pytest.mark.parametrize("market", ["us.equity", "vn.hose"])
@pytest.mark.parametrize("opens", [True, False], ids=["opening-midnight", "closing-midnight"])
def test_daily_bars_at_a_local_midnight_are_covered_by_their_own_convention(lake, market, opens):
    cal = get_market(market).calendar
    days = cal.trading_days(date(2026, 2, 2), date(2026, 3, 31))  # US summer time from 8 March
    after = timedelta(days=0 if opens else 1)  # the midnight opening the day, or ending it
    stamps = [datetime.combine(d + after, time(0), cal.tz) for d in days]
    provider = Scripted(stamps)
    a, b = stamps[0] - timedelta(hours=12), stamps[-1] + timedelta(hours=12)
    june = utc(2026, 6, 1)
    first = ingest_bars(provider, ["X:AAA"], "1d", a, b, lake, calendar=market, now=june,
                        strict=True)  # fmt: skip
    s = first.symbols[0]
    assert (s.status, s.coverage, s.missing_sessions, s.added_rows) == (
        "fetched", "complete", 0, len(days)
    )  # fmt: skip
    assert s.quality["missing_bars"] == 0 and "off_calendar" not in s.quality["issues"]
    again = ingest_bars(provider, ["X:AAA"], "1d", a, b, lake, calendar=market, now=june)
    assert (again.symbols[0].status, again.symbols[0].coverage) == ("up_to_date", "complete")
    assert len(provider.calls) == 1  # nothing was asked again


class Publishing(Scripted):
    """``Scripted`` bars, each served only from the instant it is published (``self.now`` is
    the time of the run)."""

    def __init__(self, stamps: list[datetime], published: list[datetime]) -> None:
        super().__init__(stamps)
        self.all, self.published = stamps, published
        self.now = published[0]

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        self.stamps = [t for t, p in zip(self.all, self.published, strict=True) if p <= self.now]
        return super().bars(symbol, interval, start, end)


#: Daily stamp conventions: the trading date and the venue's local close -> the stamp.
STAMPS = {
    "close": lambda day, close, tz: datetime.combine(day, close, tz),
    "closing-midnight": lambda day, close, tz: datetime.combine(day + timedelta(1), time(0), tz),
    "opening-midnight": lambda day, close, tz: datetime.combine(day, time(0), tz),
    "utc-date": lambda day, close, tz: datetime.combine(day, time(0), UTC),
}


def _calendar(name: str) -> TradingCalendar:
    """A registered venue's calendar, or ``london.7d``: every day, all day, London time."""
    if name == "london.7d":
        return TradingCalendar(name, ZoneInfo("Europe/London"), (), weekmask=range(7))
    return get_market(name).calendar


#: Venue, the local time its daily bars close, and a stretch of trade dates.
PERIODS = [
    ("us.equity", time(16), date(2026, 3, 2), date(2026, 3, 20)),  # summer time from 8 March
    ("us.equity", time(16), date(2026, 10, 19), date(2026, 11, 13)),  # winter time, 1 November
    ("fx.spot", time(17), date(2026, 3, 2), date(2026, 3, 20)),  # summer time from Sunday 8 March
    ("vn.hose", time(15), date(2026, 3, 2), date(2026, 3, 27)),
    ("london.7d", time(19), date(2026, 3, 16), date(2026, 4, 3)),  # summer time from 29 March
    ("london.7d", time(19), date(2026, 10, 12), date(2026, 10, 30)),  # winter time, 25 October
]


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("convention", list(STAMPS))
@pytest.mark.parametrize(("market", "close", "first", "last"), PERIODS)
def test_daily_ingest_at_random_times_ends_with_every_bar_and_full_coverage(
    tmp_path, market, close, first, last, convention, seed
):
    rng, cal = random.Random(f"{market}{first}{convention}{seed}"), _calendar(market)
    days, tz = cal.trade_dates(first, last), cal.tz
    stamps = [STAMPS[convention](d, close, tz) for d in days]
    closes = [datetime.combine(d, close, tz) for d in days]
    published = [t + timedelta(hours=rng.uniform(0, 5)) for t in closes]  # 0-5 h after the close
    provider, lake = Publishing(stamps, published), Lake(tmp_path / "lake")
    history = stamps[0]  # a trading day before it would hold a bar the provider never had
    runs, now = [], history + timedelta(hours=rng.uniform(0, 24))
    while now < published[-1]:  # random times, some days apart, many answers empty
        runs.append(now)
        now += timedelta(hours=rng.uniform(2, 40))
    for day in (first + timedelta(k) for k in range((last - first).days)):
        if (
            datetime.combine(day, time(0), tz).utcoffset()
            != datetime.combine(day + timedelta(1), time(0), tz).utcoffset()
        ):  # the clocks change on ``day``: just after its close, and at 00:30 next day
            forced = [datetime.combine(day, close, tz) + timedelta(seconds=1),
                      datetime.combine(day + timedelta(1), time(0, 30), tz)]  # fmt: skip
            # each is the first run to see the bar before it: no other run in the 30 h before
            runs = [t for t in runs if not any(f - timedelta(hours=30) <= t < f for f in forced)]
            runs += forced
    for now in sorted(t for t in runs if history < t < published[-1]):
        held = set(lake.read_bars("X:AAA", "1d")["ts"])
        due = min((t for t in stamps if t not in held), default=now)
        # a rolling window that never starts after a bar the lake does not hold yet
        start = max(history, min(due, now) - timedelta(hours=rng.uniform(0, 72)))
        provider.now = now
        ingest_bars(provider, ["X:AAA"], "1d", start, now, lake, calendar=cal, now=now)
    end = stamps[-1] + timedelta(hours=12)  # before the next bar could be due
    provider.now = now = max(end, published[-1]) + timedelta(minutes=1)
    final = ingest_bars(provider, ["X:AAA"], "1d", history, end, lake, calendar=cal,
                        now=now).symbols[0]  # fmt: skip
    assert lake.read_bars("X:AAA", "1d")["ts"] == tuple(sorted(stamps))
    assert (final.coverage, final.missing_sessions) == ("complete", 0)
    asked = len(provider.calls)
    again = ingest_bars(provider, ["X:AAA"], "1d", history, end, lake, calendar=cal,
                        now=now).symbols[0]  # fmt: skip
    assert (again.status, again.coverage, len(provider.calls)) == ("up_to_date", "complete", asked)


@pytest.mark.parametrize("hour", [12, 14, 15, 17])
def test_a_half_day_bar_not_published_yet_is_asked_for_again(lake, hour):
    """New York closes at 13:00 on 24 December 2025.  A source that stamps the real close has no
    bar yet when a run comes after 13:00; the day must not count as covered."""
    cal = get_market("us.equity").calendar
    days = cal.trading_days(date(2025, 12, 15), date(2026, 1, 2))
    half = date(2025, 12, 24)
    stamps = [datetime.combine(d, time(13 if d == half else 16), cal.tz) for d in days]
    provider = Scripted([t for t in stamps if t.date() < half])
    now = datetime.combine(half, time(hour), cal.tz)
    ingest_bars(provider, ["X:AAA"], "1d", stamps[0], now, lake, calendar=cal, now=now)
    provider.stamps, now = stamps, stamps[-1] + timedelta(hours=9)
    s = ingest_bars(provider, ["X:AAA"], "1d", stamps[0], now, lake, calendar=cal, now=now)
    assert lake.read_bars("X:AAA", "1d")["ts"] == tuple(stamps)
    assert (s.symbols[0].coverage, s.symbols[0].missing_sessions) == ("complete", 0)


class Readjusting(Adjusted):
    """``Adjusted`` on the HOSE sessions of 5 Jan - 13 Feb 2026, at the class's current price."""

    current = 100.0

    def __init__(self) -> None:
        days = (utc(2026, 1, 5, 8) + timedelta(days=k) for k in range(40))
        super().__init__([t for t in days if t.weekday() < 5])
        self.price = Readjusting.current


def test_cli_reports_readjusted_rows_in_text_and_json(cli, lake, monkeypatch):
    try:
        register_provider("readjustedlake", Readjusting)
    except ValueError:
        pass
    provider = Readjusting  # the CLI builds a new instance per run
    root = str(lake.root)
    january = ("--start", "2026-01-05", "--end", "2026-01-30", "--calendar", "vn.hose")
    code, out, _ = cli("ingest", "readjustedlake", "--symbols", "HOSE:AAA", *january,
                       "--root", root)  # fmt: skip
    assert code == 0 and "readjusted" not in out  # shown only when it is not zero
    monkeypatch.setattr(provider, "current", 50.0)  # a 2-for-1 split applied to every past bar
    week = ("--start", "2026-01-05", "--end", "2026-02-06", "--calendar", "vn.hose")
    with pytest.warns(UserWarning, match="history re-adjusted"):
        code, out, _ = cli("ingest", "readjustedlake", "--symbols", "HOSE:AAA", *week,
                           "--root", root)  # fmt: skip
    assert code == 0 and re.search(r"  coverage \w+.*  readjusted [1-9]", out)
    monkeypatch.setattr(provider, "current", 25.0)
    week_json = ("--start", "2026-01-05", "--end", "2026-02-13", "--calendar", "vn.hose")
    with pytest.warns(UserWarning, match="history re-adjusted"):
        code, out, _ = cli("ingest", "readjustedlake", "--symbols", "HOSE:AAA", *week_json,
                           "--root", root, "--json")  # fmt: skip
    assert code == 0 and json.loads(out)["symbols"][0]["readjusted_rows"] > 0


def test_quality_of_a_complete_series_counts_the_venue_sessions(lake):
    hose = get_market("vn.hose").calendar
    days = hose.trading_days(date(2026, 1, 5), date(2026, 3, 31))  # Tet 16-20 Feb is closed
    provider = Adjusted([datetime.combine(d, time(8), UTC) for d in days])
    a, b = datetime(2026, 1, 5, tzinfo=HCM), datetime(2026, 3, 31, 23, tzinfo=HCM)
    now = utc(2026, 4, 1)
    full = ingest_bars(provider, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=now)
    quality = full.symbols[0].quality
    assert (quality["missing_bars"], quality["ok"]) == (0, True) and "gap" not in quality["issues"]
    # without a calendar the five Tet weekdays read as missing bars
    blind = ingest_bars(provider, ["HOSE:BBB"], "1d", a, b, lake, now=now)
    assert blind.symbols[0].quality["missing_bars"] == 5
    assert blind.symbols[0].quality["score"] < quality["score"]


def test_vendor_lag_leaves_the_tail_uncovered_until_its_bars_arrive(lake):
    days = [utc(2026, 2, d, 8) for d in (2, 3, 4, 5, 6)]  # Monday to Friday, 15:00 Hanoi
    a, b = datetime(2026, 2, 2, tzinfo=HCM), datetime(2026, 2, 6, 23, tzinfo=HCM)
    lagging = Scripted(days[:3])  # Thursday and Friday not published yet
    s = ingest_bars(lagging, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    s = s.symbols[0]
    assert s.coverage == "uncovered" and s.uncovered[0][1] == b
    assert 0 < (s.uncovered[0][0] - days[2]).total_seconds() < 1e-3
    lagging.stamps = days
    s = ingest_bars(lagging, ["HOSE:AAA"], "1d", a, b, lake, calendar="vn.hose", now=LATER)
    # the tail plus the three stored bars before it, compared and not stored again
    assert lagging.calls[-1][0] == days[0]
    assert (s.symbols[0].added_rows, s.symbols[0].coverage) == (2, "complete")


def test_intraday_session_without_bars_is_counted_missing(lake):
    def at(h: int, m: int) -> datetime:
        return datetime.combine(date(2026, 1, 5), time(h, m), HCM)

    morning = [at(9, 20) + timedelta(minutes=5 * i) for i in range(27)]  # 09:20 .. 11:30
    afternoon = [at(13, 5) + timedelta(minutes=5 * i) for i in range(20)]  # 13:05 .. 14:40
    a, b = at(8, 0), at(14, 40)
    whole = Scripted(morning + afternoon)
    s = ingest_bars(whole, ["HOSE:AAA"], "5m", a, b, lake, calendar="vn.hose", now=LATER)
    assert (s.symbols[0].coverage, s.symbols[0].missing_sessions) == ("complete", 0)
    half = Scripted(afternoon)
    s = ingest_bars(half, ["HOSE:BBB"], "5m", a, b, lake, calendar="vn.hose", now=LATER)
    assert (s.symbols[0].coverage, s.symbols[0].missing_sessions) == ("partial", 1)


def test_refresh_before_asks_again_for_ranges_fetched_earlier(lake):
    provider = FakeProvider()
    jan = (utc(2025, 1, 1), JAN)
    ingest_bars(provider, ["HOSE:HPG"], "1d", *jan, lake, now=utc(2025, 3, 1))
    fresh = {"now": utc(2025, 3, 2), "refresh_before": utc(2025, 3, 1)}
    ingest_bars(provider, ["HOSE:HPG"], "1d", *jan, lake, **fresh)
    assert len(provider.calls) == 1  # fetched at the cut-off: fresh enough
    stale = {"now": utc(2025, 3, 9), "refresh_before": utc(2025, 3, 5)}
    again = ingest_bars(provider, ["HOSE:HPG"], "1d", *jan, lake, **stale)
    assert len(provider.calls) == 2
    assert (again.symbols[0].added_rows, again.symbols[0].changed_rows) == (0, 0)
    (row,) = lake.coverage().rows()
    assert row["as_of"] == utc(2025, 3, 9)
    with pytest.raises(LakeError, match="refresh_before"):
        ingest_bars(provider, ["HOSE:HPG"], "1d", *jan, lake, refresh_before=datetime(2025, 3, 5))


def test_declare_closed_needs_a_basis_and_a_range_without_bars(lake):
    a, b = utc(2025, 3, 3), utc(2025, 3, 7, 23)  # Monday to Friday: a suspension week
    with pytest.raises(LakeError, match="basis"):
        declare_closed(lake, ["HOSE:HPG"], "1d", a, b, basis="  ")
    notice = "HOSE decision 123/QD-SGDHCM: trading suspended"
    got = declare_closed(lake, ["HPG"], "1d", a, b, basis=notice, venue="HOSE", now=LATER)
    assert got == ["HOSE:HPG"]
    (row,) = lake.coverage().rows()
    assert (row["status"], row["source"], row["basis"]) == ("closed", "declared", notice)
    provider = FakeProvider()
    report = ingest_bars(provider, ["HOSE:HPG"], "1d", a, b, lake, now=LATER)
    assert not provider.calls and report.symbols[0].coverage == "closed"
    ingest_bars(provider, ["HOSE:VNM"], "1d", a, b, lake, now=LATER)
    with pytest.raises(LakeError, match="holds 5 bar"):
        declare_closed(lake, ["HOSE:VNM"], "1d", a, b, basis="a mistake")
    with pytest.raises(LakeError, match="VENUE:SYMBOL"):
        declare_closed(lake, ["VNM"], "1d", a, b, basis="no venue")


# --------------------------------------------------------------------------- compaction
def test_compaction_preserves_content_hash(lake):
    for i in range(6):  # six non-overlapping appends -> six files in one partition
        lake.write_events([trade(i * 10 + j) for j in range(10)])
    lake.write_events([trade(0, "KRAKEN:XBTUSD")])
    for i in range(4):
        lake.write_bars(bars_table("A", range(i * 3, i * 3 + 3)), "V", "1d")
    lake.write_bars(bars_table("A", range(0, 3), close_bump=1), "V", "1d")  # upsert, 1 file merged
    before_events = list(lake.events())
    before_bars = lake.read_bars("V:A", "1d")
    hashes = lake.content_hash()
    per_series = lake.catalog(hashes=True)
    assert len(lake.files("trades", venue="BINANCE")) == 6
    result = lake.compact()
    assert result.duplicates_removed == 0 and result.files_after == result.partitions
    assert len(lake.files("trades", venue="BINANCE")) == 1
    assert lake.content_hash() == hashes
    assert lake.catalog(hashes=True)["content_hash"] == per_series["content_hash"]
    assert list(lake.events()) == before_events
    assert lake.read_bars("V:A", "1d") == before_bars
    assert lake.compact().partitions == 0  # nothing left to merge
    lake.write_events([trade(999)])
    assert lake.content_hash() != hashes  # and the hash does notice a real change


def test_compaction_removes_crash_leftover_duplicates(lake):
    lake.write_events([trade(i) for i in range(5)])
    part = lake.partitions("trades")[0]
    leftover = part.path / "part-deadbeef-000000000000.parquet"
    leftover.write_bytes(part.files()[0].read_bytes())  # as if a merge died before cleanup
    assert len(list(lake.events())) == 10
    result = lake.compact()
    assert result.duplicates_removed == 5 and len(list(lake.events())) == 5


def test_catalog_and_info(lake):
    assert lake.info()["rows"] == 0 and len(lake.catalog()) == 0
    lake.write_bars(bars_table("A", range(10)), "V", "1d", source="s")
    lake.write_events([trade(i) for i in range(4)])
    cat = {(r["kind"], r["symbol"]): r for r in lake.catalog().rows()}
    bars = cat[("bars", "A")]
    assert (bars["rows"], bars["interval"], bars["venue"]) == (10, "1d", "V")
    assert (bars["first"], bars["last"]) == (utc(2025, 1, 1), utc(2025, 1, 10))
    assert cat[("trades", "BTCUSDT")]["rows"] == 4
    assert lake.info()["rows_by_kind"] == {"bars": 10, "trades": 4}


# -------------------------------------------------------------------------------- sink
def test_sink_flush_semantics(lake):
    sink = ParquetEventSink(lake, batch_size=3)
    sink.write(trade(0))
    sink.write(trade(1))
    assert sink.pending == 2 and not list(lake.events())  # buffered, not yet readable
    sink.write(trade(2))  # reaches batch_size
    assert sink.pending == 0 and len(list(lake.events())) == 3
    sink.write(trade(3))
    sink.flush()
    assert len(list(lake.events())) == 4 and sink.flushed == 4
    sink.flush()  # flushing nothing is fine

    real = lake.write_events
    state = {"fail": True}

    def flaky(events, **kw):
        if state["fail"]:
            state["fail"] = False
            raise OSError("disk full")
        return real(events, **kw)

    lake.write_events = flaky  # type: ignore[method-assign]
    sink.write(trade(4))
    with pytest.raises(OSError, match="disk full"):
        sink.flush()
    assert sink.pending == 1  # kept for retry, not lost
    sink.close()
    assert len(list(lake.events())) == 5
    sink.close()  # idempotent
    with pytest.raises(LakeError, match="closed"):
        sink.write(trade(5))


def test_sink_context_manager_and_replay_order(lake):
    with ParquetEventSink(str(lake.root), batch_size=1000) as sink:
        for event in reversed([trade(i) for i in range(20)]):
            sink.write(event)
    assert [e.trade_id for e in lake.events()] == [f"t{i}" for i in range(20)]


# --------------------------------------------------------------------------------- CLI
@pytest.fixture
def cli(lake, capsys):
    try:
        register_provider("fakelake", FakeProvider)
    except ValueError:
        pass
    parser = argparse.ArgumentParser(prog="vietquant")
    add_lake_parser(parser.add_subparsers(dest="command", required=True))

    def run(*argv: str) -> tuple[int, str, str]:
        capsys.readouterr()
        code = run_lake(parser.parse_args(["lake", *argv]))
        out = capsys.readouterr()
        return code, out.out, out.err

    return run


def test_cli_flow(cli, lake, tmp_path):
    root = str(lake.root)
    code, out, _ = cli(
        "ingest",
        "fakelake",
        "--symbols",
        "HOSE:HPG",
        "--interval",
        "1d",
        "--start",
        "2025-01-01",
        "--end",
        "2025-01-31",
        "--root",
        root,
        "--json",
    )
    report = json.loads(out)
    assert code == 0 and report["rows_added"] == 23 and report["symbols"][0]["status"] == "fetched"
    code, out, _ = cli("info", "--root", root, "--json")
    assert json.loads(out)["info"]["rows"] == 23
    code, out, _ = cli("query", "SELECT count(*) AS n FROM bars", "--root", root, "--format", "csv")
    assert out.splitlines() == ["n", "23"]
    target = tmp_path / "out.csv"
    code, out, _ = cli(
        "export",
        str(target),
        "--interval",
        "1d",
        "--symbols",
        "HOSE:HPG",
        "--start",
        "2025-01-01",
        "--end",
        "2025-01-03",
        "--root",
        root,
    )
    assert code == 0 and target.read_text().count("\n") == 4  # header + Jan 1-3 (Wed, Thu, Fri)
    code, out, _ = cli("compact", "--root", root, "--json")
    assert code == 0 and json.loads(out)["duplicates_removed"] == 0
    code, _, err = cli("query", "SELECT nope", "--root", root)
    assert code == 2 and err.startswith("vietquant: error:")
    code, _, err = cli("export", str(tmp_path / "x.txt"), "--sql", "SELECT 1", "--root", root)
    assert code == 2 and ".csv" in err


def test_import_does_not_pull_optional_dependencies():
    code = (
        "import sys, vietquant.lake, vietquant.cli.lake;"
        "assert 'pyarrow' not in sys.modules and 'duckdb' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
