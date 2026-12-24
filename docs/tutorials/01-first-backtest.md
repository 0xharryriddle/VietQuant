---
description: "Write a JSON config for a synthetic three-stock universe, run a backtest, read the summary and dashboard, add costs and a parameter sweep."
---

# Tutorial 1: Your first backtest

You write a JSON config for a synthetic three-stock universe, run an SMA crossover strategy, read the summary, open the dashboard, add trading costs, sweep parameters and reproduce the run from Python.

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (see [Getting started](../getting-started.md)). About 15 minutes. All data in this tutorial is synthetic.

Create a scratch directory and work in it:

```bash
mkdir vq-first && cd vq-first
```

## 1. Check the available strategies

```bash
vietquant lab strategies
```

The command prints a JSON object keyed by strategy name, with each strategy's description and default parameters. `sma_crossover` is long while the fast simple moving average is above the slow one and is flat otherwise:

```json
"sma_crossover": {"description": "Long while the fast SMA exceeds the slow SMA, otherwise flat; equal capital per symbol.", "params": {"fast": 20, "gross": 0.95, "slow": 50, "symbols": null}}
```

## 2. Write a config

Save this as `cfg.json`:

```json
{
  "title": "SMA crossover on synthetic equities",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 50}},
  "account": {"initial_cash": "1000000"},
  "benchmark": "AAA"
}
```

Only `data` and `strategy` are required. The `synthetic` source generates 756 daily bars per symbol from a seeded model, so the same `seed` always gives the same prices. Cash is a string (`"1000000"`) so it stays an exact decimal. `benchmark` names a data symbol that the summary compares against. The full field list is in the [configuration reference](../configuration.md).

## 3. Run it

```bash
vietquant lab backtest cfg.json --html report.html > summary.json
```

The summary JSON goes to standard output, and `--html` writes a self-contained dashboard. The command exits `0` on success and writes nothing to the terminal here because of the redirect.

## 4. Read the summary

`summary.json` has these top-level keys:

```
annual_returns, diagnostics, drawdowns, fills, orders, performance, significance, strategy, trading, warnings
```

`performance` holds return and risk metrics. An excerpt from this run:

```json
"performance": {"alpha": 0.0783, "beta": 0.2479, "cagr": 0.1260, "calmar": 0.5890,
                "max_drawdown": -0.2139, "max_drawdown_duration": 426,
                "sharpe": 0.8453, "sortino": 1.3103, "total_return": 0.4269, "periods": 755, …}
```

`trading` summarizes round trips:

```json
"trading": {"trades": 21, "win_rate": 0.3810, "profit_factor": 2.3150, "avg_win": 84475.74,
            "avg_loss": -22455.99, "total_pnl": 383877.99, "fees": 0.0, "turnover": 13.43, …}
```

`significance` asks how much to trust the Sharpe ratio:

```json
"significance": {"periods_per_year": 252, "periods_per_year_inferred": true, "probabilistic_sharpe": 0.9300,
                 "return_basis": "raw", "risk_free": 0.0, "sharpe_ci": [-0.4790, 2.0457]}
```

The probabilistic Sharpe ratio is the probability that the true Sharpe ratio is above zero, given the sample length, skew and kurtosis. The confidence interval here runs from negative to above 2: three years of daily data from a single strategy cannot pin the Sharpe ratio down. The ratios are annualised with `periods_per_year`: 252 here, inferred from the daily bars because the config does not set it.

`warnings` lists things you should know about. This run has six: the results are simulated, two orders were rejected because they would have exceeded the leverage limit (`"leverage limit exceeded"`), no fees and no slippage were charged, there is no dated universe to check for survivorship bias, and no venue rules apply to the three synthetic symbols. Check this list on every run. `diagnostics` reads the run for common problems. Here its findings say that the top 3 trades make 113% of the total profit and that 21 round trips are too few for a reliable Sharpe ratio.

The metric definitions are in the [methodology](../methodology.md).

## 5. Open the dashboard

Open `report.html` in a browser. It needs no server and no network.

![The backtest dashboard](../assets/viz-backtest.webp)

It shows the equity curve against the benchmark, drawdowns, annual and rolling statistics, and the order and fill history. The [visualization guide](../visualization.md) describes every panel.

## 6. Add costs and slippage

A backtest without costs overstates what a strategy earns. Copy `cfg.json` to `cfg_costs.json` and add three keys:

```json
{
  "title": "SMA crossover with costs",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 50}},
  "account": {"initial_cash": "1000000"},
  "costs": {"commission_bps": "10", "sell_tax_bps": "10"},
  "slippage": {"model": "fixed_bps", "bps": "5"},
  "benchmark": "AAA"
}
```

`commission_bps` charges on every fill, `sell_tax_bps` on sells only, and `fixed_bps` slippage moves each fill price against you by 5 basis points. Run it:

```bash
vietquant lab backtest cfg_costs.json > costs.json
```

Compare the two runs (same data, same seed):

| Metric | No costs | With costs |
|---|---|---|
| `total_return` | 0.4269 | 0.3882 |
| `cagr` | 0.1260 | 0.1157 |
| `sharpe` | 0.8453 | 0.7847 |
| `max_drawdown` | -0.2139 | -0.2214 |
| `trading.fees` | 0.0 | 22045.37 |

Both runs make 21 trades. The difference comes from fees and worse fill prices only. Other slippage models (`sqrt_impact`) and per-unit or minimum commissions are in the [configuration reference](../configuration.md).

## 7. Sweep parameters

A `sweep` re-runs the strategy over a grid of parameter values. Save `cfg_sweep.json`, which is `cfg_costs.json` plus a `sweep` key:

```json
{
  "title": "SMA crossover sweep",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 50}},
  "account": {"initial_cash": "1000000"},
  "costs": {"commission_bps": "10", "sell_tax_bps": "10"},
  "slippage": {"model": "fixed_bps", "bps": "5"},
  "benchmark": "AAA",
  "sweep": {
    "x": {"param": "fast", "values": [5, 10, 20, 30]},
    "y": {"param": "slow", "values": [50, 100, 150, 200]},
    "metric": "sharpe"
  }
}
```

```bash
vietquant lab backtest cfg_sweep.json --html sweep.html > sweep.json
```

The summary gains a `sweep` section:

```json
"sweep": {"best": {"params": {"fast": 20, "slow": 100}, "score": 1.1136},
          "deflated_sharpe": 0.8752, "metric": "sharpe", "periods_per_year": 252,
          "return_basis": "raw", "trials": 16,
          "x_param": "fast", "x_values": [5.0, 10.0, 20.0, 30.0],
          "y_param": "slow", "y_values": [50.0, 100.0, 150.0, 200.0]}
```

The best of 16 trials has a Sharpe ratio of 1.11 at `fast=20, slow=100`. The top-level `performance` still describes the strategy as configured in `strategy.params` (`20/50`), and `sweep.html` adds a heatmap of the grid.

Do not read 1.11 as the strategy's Sharpe ratio. When you try 16 variants and keep the best, the winner is partly luck. The **deflated Sharpe ratio** corrects for this: it is the probability that the best trial's true Sharpe ratio is above what the best of this many random trials would reach by chance, given the number of `trials`, the spread of their scores and the sample's skew and kurtosis. Here it is 0.8752. A value near 1 supports the result, and a value near or below 0.5 says the best score is what you would expect from searching. More trials with the same data push it down, so keep your grid small and decided in advance. See the [methodology](../methodology.md) for the formula.

## 8. Do the same in Python

The CLI is a thin wrapper over `vq.run_backtest_config`. Save this as `run.py`:

```python
import json
from pathlib import Path

import vietquant as vq

config = json.loads(Path("cfg_costs.json").read_text())
run = vq.run_backtest_config(config)

perf = run.summary["performance"]
print(round(perf["sharpe"], 4), round(perf["max_drawdown"], 4), run.summary["trading"]["trades"])

tables = run.tables()
print(list(tables))
print(tables["equity"])

vq.write_dashboard(run.payload, "report_py.html")
```

```bash
python run.py
```

```
0.7847 -0.2214 21
['equity', 'weights', 'orders', 'fills', 'trades', 'positions']
<Table 'equity' 756 rows x 8 columns>
```

The Sharpe ratio and drawdown match the CLI run of `cfg_costs.json`. `run.summary` is the same JSON the CLI prints, `run.payload` feeds the dashboard and `run.tables()` returns result tables you can convert with `.to_pandas()`, `.to_polars()` or `.to_parquet(...)`. These conversions need the `data` extra: `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`:

```python
tables["trades"].to_pandas().head(3)
```

```
  symbol entry_symbol direction  ...          pnl    return holding_seconds
0    CCC          CCC      long  ... -34659.49566 -0.107448       2160000.0
1    CCC          CCC      long  ...  15150.54114  0.047393        518400.0
2    BBB          BBB      long  ... -25364.68447 -0.080327       5184000.0

[3 rows x 12 columns]
```

In an interactive session pandas fits the table to the width of the terminal (80 characters here) and hides the middle columns; a wider terminal shows more of them.

An invalid config raises `vq.LabConfigError`, so a typo such as `"slipage"` fails immediately (`config has unknown keys ['slipage']`) instead of being ignored.

These results are simulations on synthetic data. They show how the tools work and say nothing about tradable performance.

## Next steps

- [Tutorial 2: Your own data](02-your-own-data.md): run the same kind of backtest on a CSV you supply.
- [Tutorial 3: Write a strategy](03-write-a-strategy.md): replace `sma_crossover` with your own logic.
- [Configuration reference](../configuration.md) and [Python API](../python-api.md).
