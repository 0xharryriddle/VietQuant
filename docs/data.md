# Data engineering

This page shows how to move market data in and out of VietQuant, check its quality and export results. The core runs on the standard library. Parquet, SQL and DataFrame support needs the `data` extra:

```bash
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git"   # pandas, polars, pyarrow, duckdb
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
