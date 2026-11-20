# Performance

VietQuant has two backtest engines with different jobs.

| | Event engine (`run_backtest`) | Fast engine (`vietquant.fast`) |
|---|---|---|
| Arithmetic | Exact `Decimal` | `float64` numpy |
| Strategies | Any `Strategy` subclass; market and limit orders; participation caps; lot and tick rounding; leverage and short checks; market rules; corporate actions; regime gating | Target-weight matrices only: the four built-in signals or any `(time, symbol)` array you compute |
| Use it for | Final results, anything that depends on order handling | Parameter sweeps, screening, Monte-Carlo style repetition |
| Needs | nothing | the `fast` extra (`pip install "vietquant[fast]"`, numpy) |

The fast engine is a research accelerator. Screen thousands of parameter sets with it, then re-run the few that survive in the event engine. This page states what the two engines agree on, how to use the fast engine and its sweeps, and what the benchmarks measure.

## 1. Same timing, same accounting

For a target-weight strategy the fast engine uses the event engine's timing and cost accounting:

- The target weights in row `t` are decided at the close of bar `t`. The target share count is `w × equity_t / close_t`, with equity marked at the closes and fractional shares.
- The difference to the shares held is traded at the **open of bar `t + 1`** at `open × (1 ± slippage_bps / 10⁴)`, on the adverse side. When the panel has high and low, the price is clamped into `[low, high]`, as in the event engine.
- Fees are `costs_bps` of traded notional plus `sell_tax_bps` on sales. The overnight gap is earned on the old shares and the open-to-close move on the new ones. Between rebalances, shares are constant, so weights drift.
- `NaN` in a weight row means *no order*: the shares are held. A row without `NaN` rebalances on every bar. The built-in signals use `NaN` the same way as the event strategies, which order only on a signal change or a rebalance date.

```python
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
import numpy as np
import vietquant as vq
from vietquant.backtest.engine import BacktestConfig, run_backtest
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
from vietquant.backtest.strategy import SmaCrossover
from vietquant.fast import Panel, backtest, signal

symbols = [f"S{i}" for i in range(6)]
instruments, bars = vq.synthetic_universe(symbols, start=datetime(2019, 1, 1, tzinfo=UTC), periods=300, seed=7)
data = vq.MarketData.from_bars(bars)
panel = Panel.from_market_data(data)            # float64 (time x symbol) matrices

weights = signal("sma_crossover", panel, fast=5, slow=20)       # (T, N); NaN = no order
result = backtest(panel, weights, costs_bps=5, slippage_bps=3)
print(weights.shape, "weights;", int((~np.isnan(weights)).sum()), "non-NaN entries")
print({k: round(result.stats[k], 4) for k in ("total_return", "sharpe", "max_drawdown", "annual_turnover")})

def parity(lot, tick):
    inst = {s: replace(i, lot_size=Decimal(lot), tick_size=Decimal(tick)) for s, i in instruments.items()}
    config = BacktestConfig(initial_cash=Decimal(1_000_000), max_leverage=Decimal(3),
                            cost=BpsCommission(Decimal(5)), slippage=FixedBpsSlippage(Decimal(3)))
    event = run_backtest(data, inst, SmaCrossover(fast=5, slow=20), config)
    gap = np.abs(result.equity / np.array([float(x) for x in event.equity]) - 1).max()
    return len(event.fills), gap

for label, lot, tick in (("fractional lots", "0.000001", "0.0000001"), ("whole shares", "1", "0.01")):
    fills, gap = parity(lot, tick)
    print(f"{label:16s} {fills} fills, max relative equity gap {gap:.1e}")
```

```text
(300, 6) weights; 107 non-NaN entries
{'total_return': 0.2242, 'sharpe': 1.3896, 'max_drawdown': -0.1096, 'annual_turnover': 14.2345}
fractional lots  107 fills, max relative equity gap 8.3e-11
whole shares     107 fills, max relative equity gap 6.6e-04
```

### Parity statement

- **With fractional lots, a fine tick, no participation cap and the same costs, the equity curves agree to rounding error.** The test suite (`tests/test_fast.py`) asserts a maximum relative gap below `1e-8` for all four built-in signals, with and without costs. The run above gives `8.3e-11`.
- **With whole-share lots and a 0.01 tick, the event engine rounds quantities to lots and slipped prices to the tick, and the fast engine does not.** The curves stay close but are not identical: the gap above is `6.6e-04`, and the test suite bounds a momentum portfolio below `2e-3`.
- **Rolling means use cumulative sums**, so an SMA tie between the fast and slow average can resolve differently from the exact-Decimal comparison by one unit in the last place.

The fast engine does **not** model: lot and tick rounding, participation caps, the leverage and short-selling risk checks (weights are taken as given), venue [market rules](markets.md) and price bands, settlement and short-sale restrictions, corporate actions, regime gating, limit orders and account ruin (a non-positive equity raises an error). If your result depends on one of these, the fast engine is the wrong tool for the final number; use it to narrow the search.

## 2. Using the fast engine

`Panel.from_market_data(data)` converts exact bars to float64 `(time, symbol)` matrices. Every symbol must have a bar at every timestamp; ragged input is rejected, not filled. `Panel.from_arrays(open, close, symbols=, ts_ns=, high=, low=)` builds one from arrays, and `backtest` and `sweep` also take a `MarketData` or a mapping with `open` and `close` arrays directly.

`backtest(prices, weights, initial_cash=1_000_000, costs_bps=0, slippage_bps=0, sell_tax_bps=0, periods_per_year=252)` returns a `FastResult`:

| Field | Content |
|---|---|
| `equity`, `turnover` | Length `T`. `turnover[t]` is the notional traded at the open of bar `t` over the previous close's equity. |
| `returns` | Length `T - 1`; `returns[k]` spans bar `k` to `k + 1`. |
| `weights` | `(T, N)` realised end-of-bar weights. |
| `stats` | The `performance_summary` of the [analytics](python-api.md) module plus `turnover_per_bar` and `annual_turnover`. |
| `to_table()` | A `Table` with `ts`, `equity`, `return` and `turnover`. |

The built-in signals return weights with the event strategies' names: `sma_crossover`, `xs_momentum`, `zscore_reversion` and `inverse_volatility`. Rolling statistics are cached on the panel, so a sweep computes each window once. Any other weights work as well, for example the output of the [portfolio optimisers](portfolio.md) or the [ML predictions](experiments.md#3-machine-learning-on-a-feature-panel) turned into positions, as long as row `t` uses only information up to bar `t`.

## 3. Sweeps

`sweep(prices, signal, param_grid, ...)` evaluates every parameter set of a grid in one batch. It stacks the weights of the sets on a leading axis and runs the engine loop once per memory-bounded chunk, so the Python loop over time is shared by all sets. `param_grid` is a `{name: values}` grid (Cartesian product, first key varies slowest) or an explicit list of parameter dicts.

```python
from vietquant.fast import sweep

symbols = [f"S{i}" for i in range(10)]
_, bars = vq.synthetic_universe(symbols, start=datetime(2018, 1, 1, tzinfo=UTC), periods=1260, seed=3)
panel = Panel.from_market_data(vq.MarketData.from_bars(bars))

grid = {"fast": [5, 10, 15, 20, 30], "slow": [40, 60, 80, 100, 150, 200]}
res = sweep(panel, "sma_crossover", grid, costs_bps=5, slippage_bps=3)
print(res.n_trials, round(res.sr_variance, 6), round(res.expected_max_sharpe, 4))
table = res.table.to_pandas()
print(table.sort_values("sharpe", ascending=False).head(5)[["fast", "slow", "sharpe", "max_drawdown", "annual_turnover", "dsr"]].round(3).to_string(index=False))
```

```text
30 2.4e-05 0.0101
 fast  slow  sharpe  max_drawdown  annual_turnover   dsr
    5    40   0.067        -0.215            9.363 0.417
   10    40   0.060        -0.163            7.480 0.411
    5   150   0.052        -0.134            4.092 0.404
    5    80   0.045        -0.136            6.766 0.397
    5    60   0.037        -0.150            7.496 0.391
```

The result's `table` has one row per parameter set: the parameters, then `final_equity`, `total_return`, `cagr`, `volatility`, `sharpe`, `max_drawdown`, `annual_turnover`, `ruined` and `dsr`. `res.best("sharpe")` returns the best row as a dict.

**The best of 30 trials is not an estimate of performance.** `dsr` is the Bailey–López de Prado deflated Sharpe ratio: the probabilistic Sharpe ratio of a set, tested against `expected_max_sharpe`, the Sharpe ratio that the best of `n_trials` zero-skill sets would be expected to reach given the variance of the Sharpe ratios across the sweep (`sr_variance`). It also uses the skew and kurtosis of each set. Here the best set scores 0.42, below 0.5, so it does not beat what selection alone would produce. The DSR treats the evaluated sets as independent trials. Neighbouring sets are highly correlated, so it is conservative for a dense grid.

Other options:

- `batched=True` calls the signal once per chunk with each parameter as a length-`P` array. The built-in `zscore_reversion` supports it and is then much faster, because the sets share the rolling z-scores. A custom signal must return `(P, T, N)`.
- `fixed={...}` passes parameters to every call. `skip_invalid=True` lists parameter sets that the signal rejects in `res.skipped` instead of raising; it is not available with `batched`.
- `max_chunk_mb` bounds the memory of one chunk. The signal can be any function `fn(panel, **params)` that returns `(T, N)` weights.

```python
z = sweep(panel, "zscore_reversion", {"window": [10, 20, 40], "entry": [1.5, 2.0, 2.5], "exit": [0.0, 0.5]},
          batched=True, fixed={"long_only": True})
print(z.n_trials, len(z.table))

bad = sweep(panel, "sma_crossover", {"fast": [5, 50], "slow": [20, 40]}, skip_invalid=True)
print(len(bad.sets), bad.skipped)
```

```text
18 18
2 ({'fast': 50, 'slow': 20}, {'fast': 50, 'slow': 40})
```

For the grid above, one sweep of 30 sets took about 0.02 s on the fast engine. Running the same 30 parameter sets one by one through the event engine took about 2 to 3 s, roughly 100 times longer. Three runs on one machine gave ratios between 112 and 125. The panel was already built; building it is a separate cost (see the next section).

The `vietquant lab backtest` sweep (the `sweep` block of a [backtest config](configuration.md)) uses the event engine. The fast engine is available from Python only.

## 4. Benchmarks

`vietquant bench` and `tools/bench/run.py` run one suite. It is deterministic (fixed seeds), times only the measured call (data generation is outside the clock) and reports the best of several runs.

```bash
vietquant bench --quick                         # small sizes, one repeat: a few seconds
vietquant bench --only fast --only sweep        # selected suites
vietquant bench --json --out reports/           # JSON on stdout, and bench-<mode>.json/.md in reports/
uv run --locked --no-sync python tools/bench/run.py     # full run, writes tools/bench/results/
```

The suites are `event`, `fast`, `sweep`, `book`, `rl` and `runtime`. The full run takes about 10 to 20 seconds. `--repeats N` changes the number of runs; the full mode uses 3 and the quick mode 1. A benchmark whose dependency is missing is reported as skipped with the reason: without numpy, `fast` and `sweep` skip.

### Results

Measured on an Apple M4 (10 logical CPUs), macOS 26.5.1, Python 3.11.15, numpy 2.4.6, with `tools/bench/run.py` (best of 3):

| benchmark | work | seconds | rate | notes |
|---|---:|---:|---:|---|
| event engine, 10 symbols | 5,000 bars | 0.020 | 250,664 bars/s | 500 bars/symbol, 208 fills |
| event engine, 50 symbols | 25,000 bars | 0.115 | 217,546 bars/s | 500 bars/symbol, 938 fills |
| event engine, 100 symbols | 50,000 bars | 0.275 | 181,656 bars/s | 500 bars/symbol, 1729 fills |
| event engine, 500 symbols | 60,000 bars | 0.568 | 105,583 bars/s | 120 bars/symbol, 1666 fills |
| fast engine, 10 symbols | 5,000 bars | 0.006 | 881,744 bars/s | 4x event engine |
| fast engine, 50 symbols | 25,000 bars | 0.006 | 4,261,424 bars/s | 20x event engine |
| fast engine, 100 symbols | 50,000 bars | 0.006 | 8,107,889 bars/s | 45x event engine |
| fast engine, 500 symbols | 60,000 bars | 0.002 | 24,705,765 bars/s | 234x event engine |
| sweep sma_crossover (per-set signals) | 1,000 sets | 0.174 | 5,732 sets/s | |
| sweep zscore_reversion (batched) | 1,008 sets | 0.218 | 4,629 sets/s | |
| order book (limit+market+cancel mix) | 300,000 ops | 0.390 | 768,534 ops/s | 575,852 orders/s, 111845 fills |
| rl env vietquant/Trading-v0 | 10,000 steps | 0.017 | 602,339 steps/s | 6 episodes |
| rl env vietquant/Portfolio-v0 | 10,000 steps | 0.071 | 140,054 steps/s | 6 episodes |
| runtime event JSON round trip | 100,000 events | 0.810 | 123,455 events/s | |
| runtime bus publish (2 subscribers) | 100,000 events | 0.022 | 4,517,358 events/s | |

And with `vietquant bench --quick` (one repeat, small sizes):

| benchmark | work | seconds | rate | notes |
|---|---:|---:|---:|---|
| event engine, 10 symbols | 1,200 bars | 0.005 | 256,474 bars/s | 120 bars/symbol, 52 fills |
| event engine, 50 symbols | 6,000 bars | 0.022 | 269,412 bars/s | 120 bars/symbol, 188 fills |
| fast engine, 10 symbols | 1,200 bars | 0.002 | 791,274 bars/s | 3x event engine |
| fast engine, 50 symbols | 6,000 bars | 0.002 | 3,963,774 bars/s | 15x event engine |
| sweep sma_crossover (per-set signals) | 200 sets | 0.047 | 4,283 sets/s | |
| sweep zscore_reversion (batched) | 200 sets | 0.068 | 2,957 sets/s | |
| order book (limit+market+cancel mix) | 50,000 ops | 0.034 | 1,488,283 ops/s | 1,112,938 orders/s, 18552 fills |
| rl env vietquant/Trading-v0 | 2,000 steps | 0.004 | 460,436 steps/s | 1 episodes |
| rl env vietquant/Portfolio-v0 | 2,000 steps | 0.016 | 122,985 steps/s | 1 episodes |
| runtime event JSON round trip | 20,000 events | 0.153 | 130,636 events/s | |
| runtime bus publish (2 subscribers) | 20,000 events | 0.005 | 4,415,498 events/s | |

These numbers describe one machine on one day, which was shared with other running jobs (the load average was between 5 and 10 during the runs). Two earlier runs on the same machine under a load average of about 17 gave event-engine and sweep rates about 25 to 35% lower. Compare numbers within one machine, not across machines, and repeat a run before you conclude that anything changed.

### What each benchmark measures

| Benchmark | Measures | Caveats |
|---|---|---|
| `event engine, N symbols` | Bars per second through `run_backtest` with `SmaCrossover(10, 30)`, 5 bps commission and 3 bps slippage. One bar is one symbol at one timestamp. | Synthetic daily bars. The time per bar depends on the strategy and the number of fills. The 500-symbol row uses 120 bars per symbol and one repeat, so it is shorter and noisier than the others. |
| `fast engine, N symbols` | The same strategy and costs through `sma_crossover` plus `backtest`, on the same universes. The rolling-mean cache is cleared before every timing, so the signal computation is included. | The conversion from exact `Decimal` bars to the float panel is **not** timed; it is recorded as `panel_conversion_seconds` in the JSON report. The `Nx event engine` note divides event time by fast time without it. See below. |
| `sweep sma_crossover` | Parameter sets per second on 10 symbols × 1,260 bars, with the signal computed set by set. | The count of sets is 1,000 in the full run and 200 in the quick run. Rolling means are shared across sets, which flatters the rate for grids with many repeated windows. |
| `sweep zscore_reversion (batched)` | The same with `batched=True`: weights for a whole chunk in one call. | A different strategy from the row above, so the two rates are not comparable. |
| `order book` | Limit orders, market orders and cancels through `OrderBook.submit_ticks`, in a fixed random mix. | Operations per second include cancels. The mix is not a model of any real market. |
| `rl env ...` | Steps per second with uniformly random actions, resets included, construction excluded. | Random actions say nothing about agent training speed, which also includes the learning algorithm. |
| `runtime event JSON round trip` | Encode a trade event to JSON and decode it back. | One event type with fixed values. |
| `runtime bus publish` | `Bus.publish` of a trade to two subscribers. | In-process delivery only: no network, no serialisation. |

### Reading the fast-engine speedup

The speedup grows with the number of symbols (4× to 234× in the full run) for a structural reason: the fast engine loops over time, and each step is one numpy operation over all symbols. In this run its time stayed at about 6 ms for 10, 50 and 100 symbols with 500 bars each, while the event engine's cost grows with the number of bars. A larger universe is therefore better for the fast engine, and the 234× at 500 symbols (only 120 bars per symbol) does not carry over to other shapes.

The timed region leaves out the conversion from `Decimal` bars to the float panel. In the same run, that conversion took 0.002 s for 10 symbols and 0.024 s for 500 symbols, which puts the end-to-end speedup, conversion included, at about 3× for 10 symbols and 21× for 500. The conversion time is the less stable figure: an earlier run under heavy load measured 0.25 s for 500 symbols. Convert once and reuse the panel across sweeps, as the sweeps above do. A one-off backtest from `MarketData` gains much less than the headline number.

Finally, the fast engine does less per bar: no lot rounding, no limit checks, no risk checks. Part of the speedup is simply that work is not done. That is why the [parity statement](#parity-statement) matters: for strategies inside its scope the two engines agree, and outside it only the event engine is right.
