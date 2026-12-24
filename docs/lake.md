# Data lake

`vietquant.lake` is a local store for bars and runtime events: Hive-partitioned Parquet files that you read through DuckDB. It fills itself incrementally from a data provider, answers SQL queries, and hands exact-Decimal `MarketData` to the backtest engine or ordered events to the runtime replay. Use it when a CSV per symbol stops scaling: when you want to fetch a history once, append to it daily and query across many instruments.

The lake needs the `data` extra (`pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`: pyarrow and duckdb). Importing the package does not.

Everything on this page runs on synthetic data. Set `VIETQUANT_LAKE` to point at a scratch directory while you try it; the default is `~/.vietquant/lake`.

## 1. Storage model

```text
<root>/kind=bars/interval=1d/venue=HOSE/symbol=HPG/year=2025/part-*.parquet
<root>/kind=trades/venue=BINANCE/symbol=BTCUSDT/date=2026-11-20/part-*.parquet
<root>/catalog.sqlite                      # coverage log: what each fetched range is evidence of
```

- **One partition per instrument and year** (bars) or **per instrument and UTC day** (events). Directory names are percent-encoded, so `BTC/USDT` is a safe path.
- **Exact numbers.** Prices, sizes and amounts are `decimal128(38, 10)`. A value that needs more than 10 fractional digits is rejected with the column named, never rounded. Timestamps are `int64` UTC nanoseconds, as in the runtime events; the SQL views add a `ts` column.
- **Upserts.** Bars are keyed by `(instrument, ts_event)`, and the newest write wins. The write reports how many stored bars it replaced with other values or another source (`changed`), so a revision is never silent, but the old values are not kept: the lake is not a vintage store. Events are de-duplicated by whole-row equality; a stored event that lacks a field added after version 0.4 is replaced by its complete copy. A write never edits a file in place. It merges the new rows with the files that overlap them, writes a new file and removes the old ones.
- **Deterministic order.** Rows are stored in a canonical order, so ties on the clock are broken by instrument, sequence and value, not by arrival.
- **Content hashes.** A partition's hash is an order-independent digest of its rows. It does not change when files are compacted or split differently.

Instruments are written `VENUE:SYMBOL`, for example `HOSE:HPG`. Bare symbols need a `venue=`.

## 2. Write and read bars

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.lake import Lake

lake = Lake()                                   # $VIETQUANT_LAKE or ~/.vietquant/lake
_, bars = vq.synthetic_universe(["AAA", "BBB"], start=datetime(2023, 1, 2, tzinfo=UTC), periods=600, seed=1)
data = vq.MarketData.from_bars(bars)
print(lake.write_bars(data, "DEMO", "1d", source="synthetic"))
print(lake.write_bars(data, "DEMO", "1d", source="synthetic"))   # the same rows again: an upsert
print(lake.catalog().select("kind", "venue", "symbol", "partitions", "files", "rows", "first", "last").to_pandas().to_string(index=False))
```

```text
WriteSummary(rows=1200, added=1200, partitions=4, files=4, changed=0)
WriteSummary(rows=1200, added=0, partitions=4, files=4, changed=0)
kind venue symbol  partitions  files  rows                     first                      last
bars  DEMO    AAA           2      2   600 2023-01-02 00:00:00+00:00 2024-08-23 00:00:00+00:00
bars  DEMO    BBB           2      2   600 2023-01-02 00:00:00+00:00 2024-08-23 00:00:00+00:00
```

`write_bars` accepts a `MarketData`, a `Table` in the provider layout (`symbol, ts, open, high, low, close, volume`) or an iterable of exact `Bar` objects. `source` records where the rows came from. The second write added nothing and changed nothing: the lake already had those bars with those values. The synthetic bars cover consecutive calendar days, so the 600 bars span two years.

`read_bars(symbols, interval, venue=None, start=None, end=None, as_="table")` returns bars with close time in `[start, end]`, oldest first. Only the partitions that can hold matching rows are opened:

```python
week = lake.read_bars("DEMO:AAA", "1d", start=datetime(2024, 6, 1, tzinfo=UTC), end=datetime(2024, 6, 7, tzinfo=UTC))
print(week.to_pandas().round(2).to_string(index=False))
print(len(lake.last_scan), "file scanned")
```

```text
venue symbol                        ts  open  high   low  close    volume
 DEMO    AAA 2024-06-01 00:00:00+00:00 93.96 94.03 91.36  91.72  473354.0
 DEMO    AAA 2024-06-02 00:00:00+00:00 92.10 93.09 88.93  89.53  871763.0
 DEMO    AAA 2024-06-03 00:00:00+00:00 90.43 91.21 84.07  84.82 1135171.0
 DEMO    AAA 2024-06-04 00:00:00+00:00 84.33 85.13 81.84  82.61 1093988.0
 DEMO    AAA 2024-06-05 00:00:00+00:00 83.39 84.15 82.29  82.97  468282.0
 DEMO    AAA 2024-06-06 00:00:00+00:00 82.92 85.73 82.34  83.71  470753.0
 DEMO    AAA 2024-06-07 00:00:00+00:00 83.44 83.91 82.50  83.12  769064.0
1 file scanned
```

`as_` chooses the result type:

| `as_` | Result |
|---|---|
| `"table"` | A `Table` with `venue, symbol, ts, open..volume`. Prices become `float`, like every `Table`. |
| `"market_data"` | Exact-Decimal `MarketData` for one venue, ready for the backtest engine. |
| `"arrow"` | The raw pyarrow table (decimal128, nanosecond integers). |

Feed a backtest straight from the lake:

```python
from decimal import Decimal
from vietquant.backtest.strategy import SmaCrossover

md = lake.read_bars(["DEMO:AAA", "DEMO:BBB"], "1d", as_="market_data")
instruments = {s: vq.Instrument(s) for s in md.symbols}
result = vq.run_backtest(md, instruments, SmaCrossover(fast=10, slow=30),
                         vq.BacktestConfig(initial_cash=Decimal("1000000")))
print(len(result.fills), "fills; final equity", result.equity[-1])
```

```text
34 fills; final equity 1132548.66
```

## 3. Query with SQL

`lake.query(sql)` runs DuckDB SQL over one view per kind: `bars`, `trades`, `quotes`, `book`, `book_delta`, `status`, `orders`, `fills`, `positions`, `accounts`, `timers` and `logs`. The views expose the stored columns, the partition columns (`kind`, `venue`, `symbol`, `interval`, `year` or `date`) and `ts`. Filters on partition columns prune directories. Decimals are exact in SQL and become `float` in the returned `Table`; use `as_="arrow"` to keep them.

```python
print(lake.query("""
    SELECT symbol, year, count(*) AS bars, round(avg(close), 2) AS mean_close
    FROM bars WHERE interval = '1d' GROUP BY symbol, year ORDER BY symbol, year
""").to_pandas().to_string(index=False))
```

```text
symbol  year  bars  mean_close
   AAA  2023   364       70.48
   AAA  2024   236       82.35
   BBB  2023   364       44.11
   BBB  2024   236       62.51
```

The SQL is trusted. It runs with full DuckDB file access, so do not pass text from an untrusted source.

## 4. Incremental ingestion

`ingest_bars(provider, symbols, interval, start, end, lake, venue=None, strict=False, refetch=False, calendar=None, refresh_before=None)` fetches only what the lake holds no evidence for yet. A missing bar is ambiguous: a weekend, a holiday, a lunch break or a halt looks the same as a bar that was never downloaded, and an outage, a rate limit or a vendor that has not published yet also answers with an empty table. The coverage log in the lake root (`catalog.sqlite`) therefore records what each answer *shows*, never just that a range was asked. Each fetch passes through the [data audit](data.md) before it is stored. A failed provider call is reported and records nothing, so the next run retries it. The end of the range is capped at the current time, so a later run picks up bars that had not closed yet.

A provider is any object with `info` and `bars(symbol, interval, start, end)` that returns a `Table` with `symbol, ts, open, high, low, close, volume`. The real adapters are described in the [providers guide](providers.md) and listed by `vietquant.adapters.list_providers()`. The example below uses an offline provider that serves synthetic bars, so that it runs without a network. `now` fixes the clock for a repeatable result:

```python
from vietquant.adapters.base import ProviderInfo
from vietquant.core.domain import from_ns
from vietquant.lake import ingest_bars
from vietquant.tables import Table

_, feed_bars = vq.synthetic_universe(["AAA", "BBB"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=200, seed=1)

class SyntheticFeed:
    """Offline stand-in for a provider: serves the synthetic bars above."""
    info = ProviderInfo(name="synthetic", title="Synthetic feed", markets=(), data=True, streaming=False,
                        trading=False, paper_trading=False, requires_key=False, free_tier="",
                        terms_url="", docs_url="")
    calls = []

    def bars(self, symbol, interval, start, end):
        self.calls.append((symbol, start.date().isoformat(), end.date().isoformat()))
        rows = [b for b in feed_bars if b.symbol == symbol and start <= from_ns(b.ts_ns) <= end]
        return Table({"symbol": [symbol] * len(rows), "ts": [from_ns(b.ts_ns) for b in rows],
                      **{f: [float(getattr(b, f)) for b in rows] for f in ("open", "high", "low", "close", "volume")}})

    async def close(self): ...

feed, now = SyntheticFeed(), datetime(2024, 8, 1, tzinfo=UTC)
for end in (datetime(2024, 3, 31, tzinfo=UTC), datetime(2024, 5, 31, tzinfo=UTC)):
    report = ingest_bars(feed, ["AAA", "BBB"], "1d", datetime(2024, 1, 1, tzinfo=UTC), end, lake,
                         venue="FEED", now=now)
    print(report.rows_added, [(s.instrument, s.status, s.fetched_rows, s.added_rows) for s in report.symbols])
print(feed.calls)
print(lake.coverage().to_pandas()[["instrument", "start", "end", "status", "source"]].to_string(index=False))
```

```text
182 [('FEED:AAA', 'fetched', 91, 91), ('FEED:BBB', 'fetched', 91, 91)]
122 [('FEED:AAA', 'fetched', 61, 61), ('FEED:BBB', 'fetched', 61, 61)]
[('AAA', '2024-01-01', '2024-03-31'), ('BBB', '2024-01-01', '2024-03-31'), ('AAA', '2024-03-29', '2024-05-31'), ('BBB', '2024-03-29', '2024-05-31')]
instrument                     start                       end    status    source
  FEED:AAA 2024-01-01 00:00:00+00:00 2024-05-31 00:00:00+00:00 unchecked synthetic
  FEED:BBB 2024-01-01 00:00:00+00:00 2024-05-31 00:00:00+00:00 unchecked synthetic
```

The second call asked the provider only for the part after the covered range and the last three stored bars. The provider's copy of those three is compared with the stored one, so that [re-adjusted history](data.md) is noticed. The coverage log merged the two ranges into one. Each `SymbolReport` has a `status`: `fetched` (an answer was recorded), `up_to_date` (nothing was asked), `empty` (the provider answered with no bars where a bar could exist, so nothing was stored or recorded and the range is asked again next run), `rejected` (strict mode found an error-severity quality issue and stored nothing) or `failed` (see `error`). `IngestReport.ok` is false only for `failed` and `rejected`.

### What a recorded range means

Each range in the log has a `status`:

| Status | Recorded when | Evidence |
|---|---|---|
| `complete` | an answer with bars, with a `calendar` | every session the calendar expects inside the range has at least one bar |
| `partial` | the same | some expected sessions have no bar: a halt, a vendor hole or days before a listing; `missing_sessions` in the report counts them |
| `unchecked` | an answer with bars, no calendar | the provider answered; completeness was not checked |
| `closed` | an empty answer over a stretch the calendar shows closed (for daily bars also the rest of a trading day whose bar is already stored), or `declare_closed` | no bar can exist there; `basis` is `calendar <market>` or the reason a person gave |
| `unknown` | ranges recorded before statuses existed | possibly an empty answer: refetch to verify |
| `conflict` | daily bars with a `calendar`, when a trading day now holds more than one stored bar | two timestamp conventions for one session; `conflicting_sessions` in the report counts the days |

**Two stamps for one session.** Bars are upserted by their timestamp, so the same trading day stamped two ways is two rows, not a replacement. This happens when a source or an adapter changes how it stamps a daily close, for example from the local midnight that ends a Vietnamese session (17:00Z) to the session close at 15:00 Hanoi time (08:00Z), and the range is refetched. With a `calendar`, ingest counts the trading days that now hold more than one stored bar, records the range `conflict`, warns, and deletes nothing: which row is right is your decision. The `conflict` status stays in the log, and in every later report, until the range is recorded again. To rebuild, delete the series' partitions (`kind=bars/interval=1d/venue=V/symbol=S` under the lake root) and ingest the range again with `refetch=True` (`--refetch`). Without a calendar the check cannot tell one session from the next and is not made; bars stamped 15 hours apart on consecutive trading days are not a conflict. A run next to stored daily bars refuses a source that now stamps another clock: a stored bar it asks for again comes back less than 20 hours from its stamp under another one, the symbol is `rejected` with both clock times in `error`, and nothing is stored (see [re-adjusted history](data.md)).

An answer is evidence only up to its last bar, and past it only until the next bar could be due (for daily bars, the same clock time one calendar day later: 23 or 25 hours across a clock change): until the calendar's next session opens, or, without a calendar, while less than one interval has passed. So a vendor that has published Monday to Wednesday by Saturday leaves Thursday and Friday uncovered, and the next run asks only for them. An empty answer is recorded only for the part a calendar shows closed and, for daily bars, the rest of a trading day whose bar is already stored. Without a calendar an empty answer records nothing at all.

`calendar` is a market id such as `"vn.hose"` (or a `TradingCalendar`) for intraday and `1d` bars. Daily bars are dated one way for a whole fetch, together with the stored bars next to it: by the local day holding the stamp, with a stamp at local midnight ending the day before (a close in the session, or the midnight ending the day: 17:00Z for Vietnam); by the local day with a midnight opening the day; or by the UTC date (a trading date stamped at 00:00 UTC, which in New York is the evening before). The reading that puts these bars on the most distinct trading days, with the fewest trading days skipped between them, wins; the quality check uses it (the first of that list on a tie). The coverage record of the fetch uses it too, and when the bars fit several readings equally (an empty answer, or bars that the readings date alike, as 00:00 UTC in London summer time) it is recorded only as far as all of them agree no bar is due, so a bar stamped at a midnight opening Monday, or at a midnight after a clock change, is still fetched. A series on any of these conventions ends `complete` and the next run asks only for newer bars; a trading day whose bar is already stored expects nothing more; intraday bars belong to a session, widened by one interval on both sides, and the lunch break between sessions is closed. A session is judged only when it lies wholly inside the recorded range, and `complete` means at least one bar per session, not every bar: use the [data audit](data.md) for bar counts.

```python
from vietquant.lake import declare_closed

class SilentFeed(SyntheticFeed):
    """Answers every request with no bars, as an outage or a closed market would."""
    def bars(self, symbol, interval, start, end):
        self.calls.append((symbol, start.date().isoformat(), end.date().isoformat()))
        return Table({c: [] for c in ("symbol", "ts", "open", "high", "low", "close", "volume")})

# Saturday 14 to Sunday 22 February 2026 is Tet for HOSE (09:00 to 23:00 Hanoi time);
# Monday 2 to Friday 6 February are trading days
silent, later = SilentFeed(), datetime(2026, 3, 1, tzinfo=UTC)
silent.calls = []
tet_days = (datetime(2026, 2, 14, 2, tzinfo=UTC), datetime(2026, 2, 22, 16, tzinfo=UTC))
week = (datetime(2026, 2, 2, tzinfo=UTC), datetime(2026, 2, 6, 16, tzinfo=UTC))
for _ in range(3):
    tet = ingest_bars(silent, ["HOSE:AAA"], "1d", *tet_days, lake, calendar="vn.hose", now=later)
    trading = ingest_bars(silent, ["HOSE:BBB"], "1d", *week, lake, calendar="vn.hose", now=later)
print(len(silent.calls), tet.symbols[0].coverage, trading.symbols[0].status, trading.symbols[0].coverage)
declare_closed(lake, ["HOSE:BBB"], "1d", *week, basis="example: a suspension notice", now=later)
print(lake.coverage().to_pandas()[["instrument", "status", "source", "basis"]].tail(2).to_string(index=False))
```

```text
4 closed empty uncovered
instrument status    source                        basis
  HOSE:AAA closed synthetic             calendar vn.hose
  HOSE:BBB closed  declared example: a suspension notice
```

Tet was asked once and recorded `closed`; the empty trading week was asked on every run and recorded nothing until a person declared it closed. `declare_closed` (and `vietquant lake declare-closed`) is the override for what no calendar knows, such as a suspension or the days after a delisting: it needs a `basis` and refuses a range in which the lake already holds a bar.

Revisions and staleness: a range is never fetched twice by accident, so a value the vendor revised later is not picked up on its own. `refetch=True` asks for the whole requested range again; `refresh_before=T` asks again only for recorded ranges whose earliest fetch (`as_of` in `lake.coverage()`) is older than `T`. The upsert replaces the old bars and the report counts them in `changed_rows`. `lake.coverage()` also shows `source`, `licence_ref` (the [data catalog](data-catalog.md) key of the provider's terms, such as `adapter:ssi`) and `updated`. A lake whose log was written by an older version opens with every range `unknown`; it is refetched only when you ask.

From the command line, the same step is `vietquant lake ingest PROVIDER --symbols ... --start ...` with `--calendar MARKET` and `--refresh-before T`, and `vietquant lake declare-closed --symbols ... --start ... --end ... --basis TEXT` records a closure ([reference](cli.md#vietquant-lake)). It needs a registered provider name. Real adapters talk to the network and may need credentials; the commands on this page were not run against any live service.

## 5. Compaction and content hashes

Writes that do not overlap existing files add a new file instead of rewriting the old one, so a partition fills with small files as you ingest. `compact()` merges every partition that has at least `min_files` files into one, checks that the partition's content hash did not change and removes any exact duplicate rows left by a crash.

```python
before = lake.content_hash("bars", venue="FEED")
print(lake.info()["files"], "files")
print(lake.compact())
after = lake.content_hash("bars", venue="FEED")
print(lake.info()["files"], "files; content hash unchanged:", before == after)
```

```text
8 files
CompactSummary(partitions=2, files_before=4, files_after=2, rows=304, duplicates_removed=0)
6 files; content hash unchanged: True
```

`content_hash(dataset, **filters)` is a digest of the partition hashes that match the filters. Record it with an experiment (see [experiments](experiments.md)) to show which exact bars a result used: unlike a file hash, it is the same after compaction. `lake.catalog(hashes=True)` and `vietquant lake info --hashes` give per-series hashes.

## 6. Events

The lake also stores the runtime's events: trades, quotes, order-book snapshots and deltas, instrument status, orders, fills, positions, accounts, timers and logs. `ParquetEventSink` is a recorder sink that buffers events, writes them in batches and makes them visible to `Lake.events` and `Lake.query` after `flush()`:

```python
from itertools import islice
from vietquant.core.domain import Side
from vietquant.lake import ParquetEventSink
from vietquant.runtime.events import TradeTick

base = 1_700_000_000_000_000_000                        # ns since the epoch
with ParquetEventSink(lake, batch_size=1000) as sink:
    for i in range(2500):
        sink.write(TradeTick(ts_event=base + i * 1_000_000, ts_init=base + i * 1_000_000 + 50_000,
                             instrument="DEMO:AAA", price=Decimal("100.10") + Decimal(i % 7) / 100,
                             size=Decimal(1 + i % 5), aggressor=Side.BUY if i % 2 else Side.SELL,
                             trade_id=str(i)))
print(sink.flushed, "events written,", sink.pending, "pending")
print(lake.query("SELECT aggressor, count(*) AS n, sum(size) AS volume FROM trades "
                 "GROUP BY aggressor ORDER BY aggressor").to_pandas().to_string(index=False))
for event in islice(lake.events(["DEMO:AAA"], kinds=["trades"]), 2):
    print(event)
```

```text
2500 events written, 0 pending
aggressor    n  volume
      buy 1250  3750.0
     sell 1250  3750.0
TradeTick(ts_event=1700000000000000000, ts_init=1700000000000050000, instrument='DEMO:AAA', price=Decimal('100.1'), size=Decimal('1'), aggressor=<Side.SELL: 'sell'>, trade_id='0', off_book=False)
TradeTick(ts_event=1700000000001000000, ts_init=1700000000001050000, instrument='DEMO:AAA', price=Decimal('100.11'), size=Decimal('2'), aggressor=<Side.BUY: 'buy'>, trade_id='1', off_book=False)
```

`Lake.events(instruments, kinds, start, end)` streams events in `ts_init` order, ready for runtime replay. Ties are broken by `ts_event`, then by dataset and row order, so a replay is deterministic. If a flush fails, the sink keeps its buffer and the error propagates; retrying is safe because exact repeats are dropped.

Files written by version 0.4 lack some event fields: `off_book` of trades, `trigger_price` and `reason_code` of orders, `fee_instrument` and `fee_quantity` of fills. They read as the default (false, empty, zero or none). Write the same recording again to complete the stored events; they are replaced, not doubled.

## 7. Exact values

A price that needs more than 10 fractional digits is rejected, not rounded:

```python
from vietquant.core.domain import Bar
from vietquant.lake import LakeError

def bar(ts_ns, open_):
    return Bar(symbol="X", ts_ns=ts_ns, open=Decimal(open_), high=Decimal("2"), low=Decimal("1"),
               close=Decimal("1.5"), volume=Decimal("10"))

lake.write_bars([bar(1_700_000_000_000_000_000, "1.1234567891")], "DEMO", "1d")
exact = lake.read_bars("DEMO:X", "1d", as_="market_data")
print(exact.bar("X", exact.timeline[0]).open)
try:
    lake.write_bars([bar(1_700_086_400_000_000_000, "1.12345678912")], "DEMO", "1d")
except LakeError as error:
    print("LakeError:", error)
```

```text
1.1234567891
LakeError: bars.open: value not storable as decimal(38,10) / expected type: Rescaling Decimal value would cause data loss
```

## Limits

- One writer at a time per lake. An advisory `flock` serialises processes on POSIX; on Windows, coordinate writers yourself.
- A crash between writing a merged file and deleting the files it replaces leaves duplicate rows, which the next write or `compact()` removes.
- `Table` results, `lake export` and the `--format csv|json` output of `lake query` pass through `float`. A price such as `70.85` can print as `70.85000000000001`. Use `as_="market_data"` or `as_="arrow"` when exactness matters.
- Bars are stored as given. The lake does not adjust for splits or dividends; see the corporate-action handling in the [configuration reference](configuration.md).
- The lake is not encrypted and is not a backup. The root path must not contain the glob characters `* ? [ ]`.
- The ingest step audits a fetch but does not repair it. A provider that returns wrong bars gives wrong bars in the lake, unless the audit reports an error-severity issue and you set `strict=True`.
- Coverage statuses are only as good as the calendar: the Vietnamese holiday list is official for 2023 to 2027 and computed for other years (see [markets](markets.md)). A provider that answers a closed day with bars, or a trading day with none, is reported, not corrected. Older VietQuant versions cannot write to a coverage log this version has upgraded.
