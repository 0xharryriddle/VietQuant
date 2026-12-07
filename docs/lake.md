# Data lake

`vietquant.lake` is a local store for bars and runtime events: Hive-partitioned Parquet files that you read through DuckDB. It fills itself incrementally from a data provider, answers SQL queries, and hands exact-Decimal `MarketData` to the backtest engine or ordered events to the runtime replay. Use it when a CSV per symbol stops scaling: when you want to fetch a history once, append to it daily and query across many instruments.

The lake needs the `data` extra (`pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`: pyarrow and duckdb). Importing the package does not.

Everything on this page runs on synthetic data. Set `VIETQUANT_LAKE` to point at a scratch directory while you try it; the default is `~/.vietquant/lake`.

## 1. Storage model

```text
<root>/kind=bars/interval=1d/venue=HOSE/symbol=HPG/year=2025/part-*.parquet
<root>/kind=trades/venue=BINANCE/symbol=BTCUSDT/date=2026-11-20/part-*.parquet
<root>/catalog.sqlite                      # coverage log written by ingest
```

- **One partition per instrument and year** (bars) or **per instrument and UTC day** (events). Directory names are percent-encoded, so `BTC/USDT` is a safe path.
- **Exact numbers.** Prices, sizes and amounts are `decimal128(38, 10)`. A value that needs more than 10 fractional digits is rejected with the column named, never rounded. Timestamps are `int64` UTC nanoseconds, as in the runtime events; the SQL views add a `ts` column.
- **Upserts.** Bars are keyed by `(instrument, ts_event)`, and the newest write wins. Events are de-duplicated by whole-row equality. A write never edits a file in place. It merges the new rows with the files that overlap them, writes a new file and removes the old ones.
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
WriteSummary(rows=1200, added=1200, partitions=4, files=4)
WriteSummary(rows=1200, added=0, partitions=4, files=4)
kind venue symbol  partitions  files  rows                     first                      last
bars  DEMO    AAA           2      2   600 2023-01-02 00:00:00+00:00 2024-08-23 00:00:00+00:00
bars  DEMO    BBB           2      2   600 2023-01-02 00:00:00+00:00 2024-08-23 00:00:00+00:00
```

`write_bars` accepts a `MarketData`, a `Table` in the provider layout (`symbol, ts, open, high, low, close, volume`) or an iterable of exact `Bar` objects. `source` records where the rows came from. The second write added nothing: the lake already had those bars. The synthetic bars cover consecutive calendar days, so the 600 bars span two years.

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

`ingest_bars(provider, symbols, interval, start, end, lake, venue=None, strict=False, refetch=False)` fetches only what the lake has not fetched before. A coverage log in the lake root (`catalog.sqlite`) remembers every answered range, because a missing bar is ambiguous: a weekend, a holiday or a halt looks the same as a bar that was never downloaded. Each fetch passes through the [data audit](data.md) before it is stored. A failed provider call is reported and its range is **not** marked covered, so the next run retries it. The end of the range is capped at the current time, so a later run picks up bars that had not closed yet.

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
print(lake.coverage().to_pandas().to_string(index=False))
```

```text
182 [('FEED:AAA', 'fetched', 91, 91), ('FEED:BBB', 'fetched', 91, 91)]
122 [('FEED:AAA', 'fetched', 61, 61), ('FEED:BBB', 'fetched', 61, 61)]
[('AAA', '2024-01-01', '2024-03-31'), ('BBB', '2024-01-01', '2024-03-31'), ('AAA', '2024-03-31', '2024-05-31'), ('BBB', '2024-03-31', '2024-05-31')]
kind interval instrument                     start                       end    source
bars       1d   FEED:AAA 2024-01-01 00:00:00+00:00 2024-05-31 00:00:00+00:00 synthetic
bars       1d   FEED:BBB 2024-01-01 00:00:00+00:00 2024-05-31 00:00:00+00:00 synthetic
```

The second call asked the provider only for the part after the covered range (the printed dates are truncated to the day) and the coverage log merged the two ranges into one. Each `SymbolReport` has a `status`: `fetched`, `up_to_date`, `rejected` (strict mode found an error-severity quality issue and stored nothing) or `failed` (see `error`).

From the command line, the same step is `vietquant lake ingest PROVIDER --symbols ... --start ...` ([reference](cli.md#vietquant-lake)). It needs a registered provider name. Real adapters talk to the network and may need credentials; the commands on this page were not run against any live service.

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
TradeTick(ts_event=1700000000000000000, ts_init=1700000000000050000, instrument='DEMO:AAA', price=Decimal('100.1'), size=Decimal('1'), aggressor=<Side.SELL: 'sell'>, trade_id='0')
TradeTick(ts_event=1700000000001000000, ts_init=1700000000001050000, instrument='DEMO:AAA', price=Decimal('100.11'), size=Decimal('2'), aggressor=<Side.BUY: 'buy'>, trade_id='1')
```

`Lake.events(instruments, kinds, start, end)` streams events in `ts_init` order, ready for runtime replay. Ties are broken by `ts_event`, then by dataset and row order, so a replay is deterministic. If a flush fails, the sink keeps its buffer and the error propagates; retrying is safe because exact repeats are dropped.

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
