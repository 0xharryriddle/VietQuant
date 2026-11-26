# Data engineering

This page shows how to move market data in and out of VietQuant, check its quality and export results. The core runs on the standard library. Parquet, SQL and DataFrame support needs the `data` extra:

```bash
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.1.0"   # pandas, polars, pyarrow, duckdb
```

## Tables

Every tabular input and output is a `vietquant.Table`: an immutable set of named columns holding plain values (`str`, `int`, `float`, `bool`, `None`, UTC `datetime`). Monetary values are exact `Decimal` inside the engine and become `float` in tables.

```python
import vietquant as vq

t = vq.bars_table(data)            # symbol, ts, open, high, low, close, volume
t.to_pandas(); t.to_polars(); t.to_arrow()
t.to_parquet("bars.parquet"); t.to_csv("bars.csv")
vq.Table.from_frame(df)            # pandas, polars, Arrow or a dict of lists
```

## Load bars

| Source | Python | Lab config `data` |
|---|---|---|
| CSV | `vq.read_bars("bars.csv")` | `{"csv": "bars.csv"}` |
| Parquet | `vq.read_bars("bars.parquet")` | `{"parquet": "bars.parquet"}` |
| DuckDB / SQL | `vq.read_bars_sql("SELECT ...", database="market.duckdb")` | `{"sql": {"query": "SELECT ...", "database": "market.duckdb"}}` |
| DataFrame | `vq.market_data_from_frame(df)` | Write the frame to Parquet first. |
| Anything else | A [data-source plugin](plugins.md) | `{"source": {"name": "...", "params": {}}}` |

Bars need the columns `symbol`, `ts` (or `timestamp`), `open`, `high`, `low`, `close` and, optionally, `volume`. A timestamp marks the bar's **close** and must carry a UTC offset. For a frame with naive timestamps, pass `market_data_from_frame(df, tz="Asia/Ho_Chi_Minh")`. Invalid rows raise `vq.DataError`, which names the row and the column.

SQL queries must be a single `SELECT`. A `database` file is opened read-only. Without one, the query runs in memory and can read files directly:

```sql
SELECT symbol, ts, open, high, low, close, volume
FROM read_parquet('lake/bars/*.parquet')
WHERE ts >= TIMESTAMPTZ '2020-01-01'
```

`vq.query_table(sql)` returns any query result as a `Table`.

## Resample

```python
weekly = vq.resample_bars(daily, "1w")    # 5min, 15min, 1h, 1d, 1w, 1mo, …
```

Each output bar is labeled with its bucket's close time. A bar closing exactly on a bucket edge belongs to the bucket that ends there. Weeks end on Monday 00:00 UTC, and months are UTC calendar months.

## Check quality

```python
report = vq.inspect_bars(df)             # MarketData, Table, pandas, polars or Arrow
report.ok, report.summary["score"]       # False, 69.17
report.issues.to_pandas()                # symbol, ts, kind, severity, detail
```

`inspect_bars` reads raw rows, so a broken row becomes an issue instead of an exception. It infers the bar frequency per symbol unless you pass `frequency=`.

| Issue kind | Detected when |
|---|---|
| `duplicate`, `unsorted` | A `(symbol, ts)` pair repeats, or timestamps go backwards. |
| `invalid_ohlc`, `nonpositive_price`, `negative_volume` | High/low do not bound open/close, a price is ≤ 0, or volume is negative. |
| `gap` | Bars are missing. Daily data assumes a Monday–Friday calendar unless the symbol trades on weekends. |
| `outlier_return` | A log return is extreme against the symbol's own median absolute deviation, or exceeds 50%. |
| `stale_price`, `zero_volume` | A price repeats with no trading, or a bar has zero volume. |

`report.symbols` and `report.coverage` give per-symbol and per-month summaries. The `dataset` dashboard (`--html`, or **Data → Inspect** in the app) puts them all on one page.

## CLI

```bash
vietquant data inspect bars.csv --html quality.html   # exit 1 if error-severity issues exist
vietquant data convert bars.csv bars.parquet
vietquant data resample bars.parquet weekly.parquet --rule 1w
vietquant data query "SELECT symbol, count(*) n FROM read_parquet('bars.parquet') GROUP BY 1"
vietquant data export-backtest examples/lab/backtest_trend.json --out results --format parquet
```

Use `inspect` as a pipeline gate: it exits `1` when it finds error-severity issues and `2` on unreadable input.

## Point-in-time universe and fundamentals

Two biases make most backtests look better than the strategy was:

- **Survivorship.** Picking symbols from today's listings or today's index members means the strategy never held a stock that later failed, was delisted or dropped out of the index. `vietquant.data.universe.Universe` answers "who was listed (or in the index) on this date?"; spells are half-open, `[start, end)`.
- **Announcement lag.** A quarter's earnings are known weeks after the period ends, and are sometimes restated later. Joining by period end hands the strategy numbers nobody had yet. `vietquant.data.fundamentals.FundamentalStore` returns only what had been announced by the decision time.

Listings CSV, `symbol,market,start[,end[,delist_value[,reason]]]`. `end` is the first day the symbol is *not* listed; `delist_value` is the per-share cash paid at the final `end` (empty = last close, `0` = total loss). A venue transfer is two rows, and only the final row may carry `delist_value`:

```csv
symbol,market,start,end,delist_value,reason
AAA,vn.hose,2020-01-01,,,
BBB,vn.hose,2020-01-01,2024-02-01,0,bankrupt
CCC,vn.hnx,2020-01-01,2024-01-20,,transfer
CCC,vn.hose,2024-01-20,,,
```

Memberships CSV, `index,symbol,start[,end]`, same half-open spells. Load both with `universe_from_csv(listings, memberships)` (or `load_listings_csv` / `load_memberships_csv`). Dates are ISO `YYYY-MM-DD`, values are `Decimal`, and a malformed row raises `ValueError` naming its line.

Fundamentals CSV, `symbol,field,period,value,available_at[,revision]`: `period` is the fiscal period end, `available_at` the announcement instant as an ISO timestamp **with** a UTC offset, `value` an exact `Decimal`. A restatement is another row for the same period with a later `available_at`:

```csv
symbol,field,period,value,available_at,revision
AAA,eps,2024-03-31,1.50,2024-04-20T09:00:00+07:00,orig
AAA,eps,2024-03-31,1.10,2024-08-01T09:00:00+07:00,r1
```

```python
from vietquant.data.fundamentals import load_fundamentals_csv, audit_lookahead

store = load_fundamentals_csv("fundamentals.csv")
store.asof("AAA", "eps", at)      # record of the latest period announced at or before `at`, else None
store.history("AAA", "eps")        # every announcement, restatements included (hindsight view)
```

Semantics follow `vietquant.core.identity.latest_observations`: a record is visible when `available_at <= at`; per period the latest visible announcement wins, so a restatement replaces the original only from its own `available_at`. `asof` returns the newest *period* among visible records, so a late restatement of an old quarter never displaces a newer quarter. Two records of one period cannot share a `revision` or an `available_at`.

`audit_lookahead(rows, store=None)` checks decision rows `(symbol, ts, field, value, available_at)` after the fact and returns a `LookaheadViolation` for each value used before its source `available_at`. With `store=` it also flags `"unsourced"` rows whose value and `available_at` match no stored record.

Limits: the store trusts the `available_at` you supply; it cannot know whether a vendor back-filled announcement dates. Calendar dates in the universe are venue-local; pass `tz=` where timestamps are UTC. Feature-panel use is in [Features](features.md#point-in-time-inputs).

## Export backtest results

```python
run = vq.run_backtest_config(config)
tables = run.tables()          # equity, weights, orders, fills, trades, positions
tables["equity"].to_parquet("equity.parquet")
```

| Table | Columns |
|---|---|
| `equity` | ts, equity, cash, benchmark, gross_exposure, net_exposure, returns, drawdown |
| `weights` | ts, symbol, weight (long format) |
| `orders`, `fills` | One row per order or fill, with status, prices, quantities and fees. |
| `trades` | Round trips: entry, exit, holding period, P&L. |
| `positions` | Open positions at the end of the run. |

`vietquant data export-backtest` writes the same tables from the command line.
