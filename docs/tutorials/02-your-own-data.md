---
description: "Audit a bar file for quality problems, convert it, resample it, backtest it and export the results with VietQuant."
---

# Tutorial 2: Your own data

You produce a bar file, audit it for quality problems, convert it to Parquet, resample it, backtest it with realistic instrument settings, export the result tables and read the same bars through DuckDB SQL.

**Prerequisites:** `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (the `data` extra adds pandas, polars, pyarrow and duckdb; CSV-only work needs none of them). You should have finished [Tutorial 1](01-first-backtest.md). About 20 minutes. The "your own" file is generated synthetic data, so you can follow along without a data vendor; the repository's `examples/data/` folder supplies a deliberately broken file.

```bash
mkdir vq-data && cd vq-data
```

## 1. Create a CSV

```bash
vietquant lab synth --symbols VNM,HPG,FPT --periods 500 --seed 11 --start 2022-01-03T08:00:00Z --out bars.csv
```

```json
{"bars": 1500, "path": "bars.csv", "symbols": ["FPT", "HPG", "VNM"]}
```

Look at the first lines of the file:

```bash
head -4 bars.csv
```

```
symbol,timestamp,open,high,low,close,volume
FPT,2022-01-03T08:00:00+00:00,126.31,129.39,126.31,128.31,981633
FPT,2022-01-04T08:00:00+00:00,128.75,131.07,127.82,130.98,2155672
FPT,2022-01-05T08:00:00+00:00,130.80,132.06,130.23,131.93,1695791
```

This is the format VietQuant expects from any bar file:

- One row per symbol and bar, with the columns `symbol`, `timestamp` (or `ts`), `open`, `high`, `low`, `close` and, optionally, `volume`.
- `timestamp` is ISO-8601 **with a UTC offset** and marks the bar's **close**. Naive timestamps are rejected. If your vendor exports local time, add the offset (for example `+07:00` for Vietnam) before loading it.
- Prices are positive and `high`/`low` bound `open` and `close`.

## 2. Audit the file

```bash
vietquant data inspect bars.csv --html quality.html
echo "exit $?"
```

```
1500 rows, 3 symbols, 2022-01-03T08:00:00Z .. 2023-05-17T08:00:00Z, frequency 1d, score 100/100
issues: none
  FPT          rows=500 coverage=1.000 missing=0 duplicates=0 invalid=0 outliers=0 stale=0
  HPG          rows=500 coverage=1.000 missing=0 duplicates=0 invalid=0 outliers=0 stale=0
  VNM          rows=500 coverage=1.000 missing=0 duplicates=0 invalid=0 outliers=0 stale=0
exit 0
```

The command prints a one-line summary, the issue counts and one line per symbol. Now run it on the broken example from the repository (run this from the repository root, or adjust the path):

```bash
vietquant data inspect examples/data/bars_dirty.csv --html dirty.html
echo "exit $?"
```

```
30 rows, 2 symbols, 2024-01-02T21:00:00Z .. 2024-01-22T21:00:00Z, frequency 1d, score 69.17/100
issues: duplicate=1, invalid_ohlc=1, zero_volume=1, gap=1
  AAA          rows=15 coverage=0.933 missing=1 duplicates=1 invalid=0 outliers=0 stale=0
  BBB          rows=15 coverage=1.000 missing=0 duplicates=0 invalid=1 outliers=0 stale=0
exit 1
```

The exit code is `1` because the file has error-severity issues, so `inspect` works as a gate in a data pipeline (`2` means the file could not be read). Add `--json` to see each issue with its severity and a description:

| symbol | ts | kind | severity | detail |
|---|---|---|---|---|
| AAA | 2024-01-11T21:00:00Z | gap | warning | 1 missing bar(s) between 2024-01-09T21:00:00Z and 2024-01-11T21:00:00Z |
| AAA | 2024-01-12T21:00:00Z | duplicate | error | timestamp already present; first row kept |
| BBB | 2024-01-09T21:00:00Z | invalid_ohlc | error | inconsistent OHLC o=19.11 h=18.0 l=18.86 c=19.01 |
| BBB | 2024-01-11T21:00:00Z | zero_volume | info | volume is zero |

`inspect` reads raw rows, so a broken row becomes an issue instead of aborting the run. Loading the same file for a backtest would raise `DataError` naming the row. Fix the source data, or drop the rows, before you backtest. The full list of checks is in the [data guide](../data.md).

Open `dirty.html` for the dashboard view:

![The data-quality dashboard](../assets/viz-dataset.webp)

It shows the score, per-symbol coverage by month and every issue in context.

## 3. Convert to Parquet and resample

Parquet is smaller and faster to read than CSV, and it keeps column types.

```bash
vietquant data convert bars.csv bars.parquet
vietquant data resample bars.parquet weekly.parquet --rule 1w
vietquant data inspect weekly.parquet --frequency 1w
```

```
216 rows, 3 symbols, 2022-01-10T00:00:00Z .. 2023-05-22T00:00:00Z, frequency 1w, score 100/100
issues: none
  FPT          rows=72 coverage=1.000 missing=0 duplicates=0 invalid=0 outliers=0 stale=0
  …
```

`resample` aggregates open (first), high (max), low (min), close (last) and volume (sum). Each weekly bar is labeled with the close of its bucket: weeks end on Monday 00:00 UTC. The rules `5min`, `15min`, `1h`, `1d`, `1w` and `1mo` are supported.

Query the result with SQL:

```bash
vietquant data query "SELECT symbol, count(*) AS bars, min(ts) AS first, max(ts) AS last FROM read_parquet('weekly.parquet') GROUP BY 1 ORDER BY 1"
```

```
symbol,bars,first,last
FPT,72,2022-01-10T00:00:00Z,2023-05-22T00:00:00Z
HPG,72,2022-01-10T00:00:00Z,2023-05-22T00:00:00Z
VNM,72,2022-01-10T00:00:00Z,2023-05-22T00:00:00Z
```

The same steps in Python:

```python
import vietquant as vq

bars = vq.read_bars("bars.parquet")
print(vq.inspect_bars(bars).ok)          # True
weekly = vq.resample_bars(bars, "1w")
```

## 4. Backtest your file

Point a config at the CSV and describe the instruments. Save `bt.json`:

```json
{
  "title": "SMA crossover on my CSV",
  "data": {
    "csv": "bars.csv",
    "instruments": {
      "VNM": {"currency": "VND", "tick_size": "10", "lot_size": "100"},
      "HPG": {"currency": "VND", "tick_size": "10", "lot_size": "100"},
      "FPT": {"currency": "VND", "tick_size": "10", "lot_size": "100"}
    }
  },
  "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
  "account": {"initial_cash": "1000000000", "currency": "VND"},
  "costs": {"commission_bps": "15", "sell_tax_bps": "10"}
}
```

`csv` paths resolve against the config file's directory. `instruments` is keyed by symbol and sets `currency`, `tick_size`, `lot_size`, `multiplier` and `asset_class` (default `equity`). A `lot_size` of `"100"` makes the engine trade in multiples of 100 shares, as the Vietnamese equity market does, and `tick_size` rounds prices to the tick. Symbols without an entry use the defaults (USD, tick `0.01`, lot `1`), so the account `currency` should match the instruments you list. `instruments` does not apply to the `synthetic` source.

```bash
vietquant lab backtest bt.json --html bt.html > bt_summary.json
```

An excerpt of `bt_summary.json`:

```json
"performance": {"cagr": 0.0152, "max_drawdown": -0.1260, "sharpe": 0.1921, "total_return": 0.0209, …},
"trading": {"fees": 18372726.77, "trades": 14, …}
```

The fills use whole lots, for example `1532700` shares of HPG, and fees are in VND. As in Tutorial 1, read `warnings` and the `significance` section before drawing any conclusion. One warning is new here: the simulated fills exceeded the volume of some bars (set `max_participation` to cap them). The file has a bar for every calendar day, because `lab synth` writes one per day, so the year is counted as 365 bars (`"periods_per_year": 365` in `significance`); a file with weekdays only gets 252. These results are a simulation on synthetic data and do not indicate tradable performance.

## 5. Export the result tables

```bash
vietquant data export-backtest bt.json --out results --format parquet
```

```json
{"files": {"equity": {"path": "results/equity.parquet", "rows": 500}, "fills": {"path": "results/fills.parquet", "rows": 29}, "orders": {"path": "results/orders.parquet", "rows": 31}, "positions": {"path": "results/positions.parquet", "rows": 1}, "trades": {"path": "results/trades.parquet", "rows": 14}, "weights": {"path": "results/weights.parquet", "rows": 641}}}
```

Use `--format csv` for plain files:

```bash
vietquant data export-backtest bt.json --out results_csv --format csv
head -3 results_csv/fills.csv
```

```
{"files": {"equity": {"path": "results_csv/equity.csv", "rows": 500}, …}}
order_id,ts,symbol,side,quantity,price,fee,liquidity,notional
1,2022-02-12T08:00:00Z,HPG,buy,1532700.0,210.0,482800.5,taker,321867000.0
2,2022-02-25T08:00:00Z,FPT,buy,2285000.0,139.34,477587.85,taker,318391900.0
```

The six tables are `equity`, `weights`, `orders`, `fills`, `trades` and `positions`; their columns are listed in the [data guide](../data.md). From Python, `vq.run_backtest_config(config).tables()` returns the same tables.

## 6. Read bars with a DuckDB SQL source

When your data lives in a Parquet lake or a DuckDB file, let SQL select the bars instead of converting them first. The query must be a single `SELECT` that returns the bar columns. Save `bt_sql.json`:

```json
{
  "title": "SMA crossover from DuckDB SQL",
  "data": {
    "sql": {"query": "SELECT symbol, ts, open, high, low, close, volume FROM read_parquet('weekly.parquet') WHERE ts >= TIMESTAMPTZ '2022-06-01'"},
    "instruments": {
      "VNM": {"currency": "VND", "lot_size": "100"},
      "HPG": {"currency": "VND", "lot_size": "100"},
      "FPT": {"currency": "VND", "lot_size": "100"}
    }
  },
  "strategy": {"name": "sma_crossover", "params": {"fast": 4, "slow": 12}},
  "account": {"initial_cash": "1000000000", "currency": "VND"},
  "analysis": {"periods_per_year": 52}
}
```

```bash
vietquant lab backtest bt_sql.json > sql_summary.json
```

This run covers 51 weekly bars (50 weekly returns) and makes 3 trades. `periods_per_year: 52` states the clock that annualises the Sharpe ratio, volatility and CAGR. Without it, VietQuant infers the clock from the bar spacing (52 for weekly bars, 252 for daily bars on weekdays, 365 for daily bars on every day of the week) and marks it with `"periods_per_year_inferred": true` in `significance`. Add `"database": "market.duckdb"` inside `sql` to query a DuckDB file, which is opened read-only. Paths inside the SQL text are relative to the working directory, not to the config file.

## Next steps

- [Tutorial 3: Write a strategy](03-write-a-strategy.md): trade on your data with your own logic.
- [Tutorial 4: Feature research](04-feature-research.md): test signals on the bars you just loaded.
- [Data guide](../data.md): every source, quality check and table.
- [Data-source plugins](../plugins.md): load bars from a vendor API or a proprietary store.
