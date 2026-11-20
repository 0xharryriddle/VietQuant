"""Data lake: exact round trips, upserts, pruning, ordering, incremental ingest, compaction."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from vietquant.adapters import register_provider  # noqa: E402
from vietquant.adapters.base import AdapterError, ProviderInfo  # noqa: E402
from vietquant.cli.lake import add_lake_parser, run_lake  # noqa: E402
from vietquant.core.domain import Bar, Side, to_ns  # noqa: E402
from vietquant.lake import Lake, LakeError, ParquetEventSink, ingest_bars  # noqa: E402
from vietquant.lake.catalog import missing_ranges  # noqa: E402
from vietquant.runtime.events import (  # noqa: E402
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
from vietquant.tables import Table  # noqa: E402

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
    assert sym == "HPG" and 0 < (a - JAN).total_seconds() < 1e-3  # asks only for the gap
    assert b == FEB
    assert ext.symbols[0].added_rows == 10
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
