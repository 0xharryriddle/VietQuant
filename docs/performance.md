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

- `batched=True` calls the signal once per chunk with each parameter as a length-`P` array. The built-in `zscore_reversion` supports it and is then much faster, because the sets share the rolling z-scores. A custom signal must return `(P, T, N)`. The built-in `sma_crossover` needs no flag: when the sets differ only in `fast` and `slow`, the sweep computes each rolling mean once and compares all pairs as 2-D array operations (the weights are element-for-element those of the per-set signal).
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

For the grid above, one sweep of 30 sets took about 0.011 s on the fast engine. Running the same 30 parameter sets one by one through the event engine took about 0.73 s, roughly 68 times longer (three runs gave 68 to 69). The same comparison took 0.016 s against 1.9 s (about 115 times) before the event engine was tuned: the event engine's built-in `SmaCrossover` now keeps running sums, so the gap to the fast engine shrank although the fast engine got faster too. The panel was already built; building it is a separate cost (see the next section).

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
| event engine, 10 symbols | 5,000 bars | 0.012 | 424,642 bars/s | 500 bars/symbol, 208 fills |
| event engine, 50 symbols | 25,000 bars | 0.061 | 411,566 bars/s | 500 bars/symbol, 938 fills |
| event engine, 100 symbols | 50,000 bars | 0.139 | 359,781 bars/s | 500 bars/symbol, 1729 fills |
| event engine, 500 symbols | 60,000 bars | 0.239 | 250,921 bars/s | 120 bars/symbol, 1666 fills |
| fast engine, 10 symbols | 5,000 bars | 0.005 | 921,992 bars/s | 2x event engine |
| fast engine, 50 symbols | 25,000 bars | 0.006 | 4,485,176 bars/s | 11x event engine |
| fast engine, 100 symbols | 50,000 bars | 0.006 | 8,476,911 bars/s | 24x event engine |
| fast engine, 500 symbols | 60,000 bars | 0.002 | 28,430,965 bars/s | 113x event engine |
| sweep sma_crossover (window grid) | 1,000 sets | 0.145 | 6,884 sets/s | |
| sweep zscore_reversion (batched) | 1,008 sets | 0.206 | 4,897 sets/s | |
| order book (limit+market+cancel mix) | 300,000 ops | 0.391 | 766,898 ops/s | 574,626 orders/s, 111845 fills |
| rl env vietquant/Trading-v0 | 10,000 steps | 0.014 | 708,100 steps/s | 6 episodes |
| rl env vietquant/Portfolio-v0 | 10,000 steps | 0.070 | 143,679 steps/s | 6 episodes |
| runtime event JSON round trip | 100,000 events | 0.767 | 130,373 events/s | |
| runtime bus publish (2 subscribers) | 100,000 events | 0.022 | 4,528,746 events/s | |

And with `vietquant bench --quick` (one repeat, small sizes):

| benchmark | work | seconds | rate | notes |
|---|---:|---:|---:|---|
| event engine, 10 symbols | 1,200 bars | 0.003 | 412,885 bars/s | 120 bars/symbol, 52 fills |
| event engine, 50 symbols | 6,000 bars | 0.012 | 487,562 bars/s | 120 bars/symbol, 188 fills |
| fast engine, 10 symbols | 1,200 bars | 0.001 | 816,211 bars/s | 2x event engine |
| fast engine, 50 symbols | 6,000 bars | 0.001 | 4,133,538 bars/s | 8x event engine |
| sweep sma_crossover (window grid) | 200 sets | 0.046 | 4,380 sets/s | |
| sweep zscore_reversion (batched) | 200 sets | 0.058 | 3,464 sets/s | |
| order book (limit+market+cancel mix) | 50,000 ops | 0.034 | 1,470,691 ops/s | 1,099,783 orders/s, 18552 fills |
| rl env vietquant/Trading-v0 | 2,000 steps | 0.004 | 461,166 steps/s | 1 episodes |
| rl env vietquant/Portfolio-v0 | 2,000 steps | 0.016 | 122,907 steps/s | 1 episodes |
| runtime event JSON round trip | 20,000 events | 0.166 | 120,208 events/s | |
| runtime bus publish (2 subscribers) | 20,000 events | 0.004 | 4,484,765 events/s | |

These numbers describe one machine on one day, which was shared with other running jobs: the load average was between 2.0 and 2.1 at the start and end of the final runs. Earlier runs on the same machine under a load average of 3 to 10, and about 17, gave rates 25 to 35% lower, so the comparison with earlier versions of this table (event engine about 250,000 bars/s at 10 symbols, 105,000 bars/s at 500) mixes code changes with a quieter machine. Same-load comparisons of old and new code are in [section 5](#5-versus-other-frameworks). Compare numbers within one machine, not across machines, and repeat a run before you conclude that anything changed.

### What each benchmark measures

| Benchmark | Measures | Caveats |
|---|---|---|
| `event engine, N symbols` | Bars per second through `run_backtest` with `SmaCrossover(10, 30)`, 5 bps commission and 3 bps slippage. One bar is one symbol at one timestamp. | Synthetic daily bars. The time per bar depends on the strategy and the number of fills. The 500-symbol row uses 120 bars per symbol and one repeat, so it is shorter and noisier than the others. |
| `fast engine, N symbols` | The same strategy and costs through `sma_crossover` plus `backtest`, on the same universes. The rolling-mean cache is cleared before every timing, so the signal computation is included. | The conversion from exact `Decimal` bars to the float panel is **not** timed; it is recorded as `panel_conversion_seconds` in the JSON report. The `Nx event engine` note divides event time by fast time without it. See below. |
| `sweep sma_crossover` | Parameter sets per second on 10 symbols × 1,260 bars through the window-grid path: every rolling mean is computed once, and the sets are compared as 2-D array operations. | The count of sets is 1,000 in the full run and 200 in the quick run. Rolling means are shared across sets, which flatters the rate for grids with many repeated windows. |
| `sweep zscore_reversion (batched)` | The same with `batched=True`: weights for a whole chunk in one call. | A different strategy from the row above, so the two rates are not comparable. |
| `order book` | Limit orders, market orders and cancels through `OrderBook.submit_ticks`, in a fixed random mix. | Operations per second include cancels. The mix is not a model of any real market. |
| `rl env ...` | Steps per second with uniformly random actions, resets included, construction excluded. | Random actions say nothing about agent training speed, which also includes the learning algorithm. |
| `runtime event JSON round trip` | Encode a trade event to JSON and decode it back. | One event type with fixed values. |
| `runtime bus publish` | `Bus.publish` of a trade to two subscribers. | In-process delivery only: no network, no serialisation. |

### Reading the fast-engine speedup

The speedup grows with the number of symbols (2× to 113× in the full run) for a structural reason: the fast engine loops over time, and each step is one numpy operation over all symbols. In this run its time stayed at about 5 to 6 ms for 10, 50 and 100 symbols with 500 bars each, while the event engine's cost grows with the number of bars. A larger universe is therefore better for the fast engine, and the 113× at 500 symbols (only 120 bars per symbol) does not carry over to other shapes. The event engine got faster in recent releases (see section 5), so these ratios are lower than in earlier runs of the same benchmark (4× to 234×) although the fast engine did not get slower.

The timed region leaves out the conversion from `Decimal` bars to the float panel. In the same run, that conversion took 0.002 s for 10 symbols and 0.022 s for 500 symbols, which puts the end-to-end speedup, conversion included, at about 1.5× for 10 symbols and 10× for 500. The conversion time is the less stable figure: an earlier run under heavy load measured 0.25 s for 500 symbols. Convert once and reuse the panel across sweeps, as the sweeps above do. A one-off backtest from `MarketData` gains much less than the headline number.

Finally, the fast engine does less per bar: no lot rounding, no limit checks, no risk checks. Part of the speedup is simply that work is not done. That is why the [parity statement](#parity-statement) matters: for strategies inside its scope the two engines agree, and outside it only the event engine is right.

## 5. Versus other frameworks

The numbers above compare VietQuant with itself. This section compares it with four other frameworks on one workload, measured on one machine on 2026-11-26. The scripts, data generator and raw results are in `benchmarks/speed/` (not part of the wheel); `benchmarks/speed/results/2026-11-26.json` and `.md` are the source of every figure below. The same day's first run, before the performance work described below, is kept as `pre-tuning-2026-11-26.json` and `.md`.

Machine: Apple M4, 10 cores, macOS 26.5.1. VietQuant ran from the repo environment (Python 3.11.15, numpy 2.5.5); the others ran from a separate environment (Python 3.12): backtrader 1.9.78.123, backtesting.py 0.6.6, NautilusTrader 1.231.0, vectorbt 1.2.1, pandas 3.1.1. The load average (1, 5, 15 minutes) was 2.5, 2.3, 3.1 at the start of the VietQuant run and 3.0, 2.4, 3.1 at the end of the external run, because other jobs shared the machine (see Limits).

### Method

- **Data.** Seeded synthetic daily OHLCV from `vietquant.data.bars.synthetic_universe`, exported once to CSV by `make_data.py`. Every framework reads the same files.
- **(a) Event-driven, one run.** SMA(10)/SMA(50) of the close; long 100 shares while the fast average is above the slow one, flat otherwise; decided at the close, market order filled at the next bar's open; zero commission and slippage; 100,000,000 starting cash so cash never binds. Two shapes: 1 symbol × 10,000 bars and 50 symbols × 2,520 bars. VietQuant runs `run_backtest` with a fixed-size strategy written for this test (the built-in `SmaCrossover` sizes by 95% of equity, so its trades differ; it is timed separately below).
- **(b) Vectorised sweep.** The same crossover over 120 (fast, slow) pairs on 1 symbol × 5,000 bars: `vietquant.fast.sweep` against vectorbt `MA.run` plus `Portfolio.from_signals`. The signal computation is inside the timed region for both.
- **Timing.** One warm-up, then 5 timed runs. The table shows the best of the first 3 and the median of all 5. Only the run is timed. Loading the CSV and converting it for a framework are recorded separately and are not in the table.

### Results

Time is wall seconds for the run. `×` is the framework's best time divided by VietQuant's best time: above 1 the framework is slower than VietQuant, below 1 it is faster. Bars are symbol-timestamps; for the sweep a "bar" is one bar of one parameter set (120 × 5,000).

| workload | framework | best of 3 (s) | median of 5 (s) | bars/s (best) | × VietQuant |
|---|---|---:|---:|---:|---:|
| (a) 1 × 10,000 | **VietQuant** | 0.0327 | 0.0346 | 305,794 | 1.00 |
| (a) 1 × 10,000 | backtesting.py | 0.0255 | 0.0258 | 392,236 | **0.78** (faster) |
| (a) 1 × 10,000 | backtrader | 0.2582 | 0.2625 | 38,737 | 7.89 |
| (a) 1 × 10,000 | NautilusTrader | 0.2523 | 0.2649 | 39,642 | 7.71 |
| (a) 50 × 2,520 | **VietQuant** | 0.2431 | 0.2447 | 518,313 | 1.00 |
| (a) 50 × 2,520 | backtesting.py | 0.4407 | 0.4458 | 285,926 | 1.81 |
| (a) 50 × 2,520 | backtrader | 2.8699 | 2.8767 | 43,903 | 11.81 |
| (a) 50 × 2,520 | NautilusTrader | 3.9284 | 3.9284 | 32,074 | 16.16 |
| (b) sweep, 120 pairs × 5,000 | **VietQuant** `fast.sweep` | 0.0142 | 0.0143 | 42,212,150 | 1.00 |
| (b) sweep, 120 pairs × 5,000 | vectorbt | 0.0230 | 0.0230 | 26,054,530 | 1.62 |

VietQuant's built-in `SmaCrossover` (95% sizing, timing only) took 0.0353 s on 1 × 10,000 and 0.2954 s on 50 × 2,520; the same fixed-size rule recomputed from `ctx.history` on every bar took 0.0434 s and 0.3963 s (rows "ctx.history each bar" in the JSON).

**The benchmark strategy keeps running sums.** The VietQuant strategy in this comparison keeps running sums of the last 10 and 50 closes and updates them in O(1) per bar, the way a user who cares about speed would write it with `Context.view`. The trades and equity are identical to the `ctx.history` version (same 143 / 142 and 1,699 / 1,685 entries and exits, same final equity), so the cross-check holds. This is a comparison of what each framework's idiomatic fast path costs: VietQuant strategies keep running sums, backtesting.py precomputes the indicators with pandas, backtrader and NautilusTrader use their own incremental indicators. It is not a comparison of identical code.

**What changed.** *First pass:* the event engine marks and records each bar in one pass (one cursor per symbol instead of a bisect per lookup, one traversal of the positions for equity, gross, net and weights, no price re-validation of bars that were validated on construction) and `fast.sweep` evaluates the SMA grid with shared rolling means, an order-driven simulation loop and cheaper metrics. *This release:* the built-in `SmaCrossover` keeps exact running sums of the last `fast` and `slow` closes per symbol (updated in O(1) per bar through the new `Context.view`, which returns the shared column and the bar count without copying; any update that would round falls back to the old formula, so results never differ), `CrossSectionalMomentum` reads its two closes directly, and `ZScoreMeanReversion` and `InverseVolatility` convert each close to a float (or log) once per symbol instead of per window; their sums stay exact `fsum`s over the window, so they remain O(window) at rebalance time. Results are unchanged: a golden comparison of fills, orders, equity series, weights and warnings over 840 configurations (VN rules and rulebooks, corporate actions, a universe with a delisting, ragged series with missing bars, 27-digit prices that force the exact-sum fallback, benchmark, leverage and participation limits, ten strategies, six seeds) is byte-identical before and after, and sweep tables agree to 1e-16.

| workload | original code (load ≈ 3.5) | tuned engine and sweep, history-based strategy (load ≈ 1.7) | built-in strategies and strategy in this release (load ≈ 2.5) |
|---|---:|---:|---:|
| (a) 1 × 10,000, benchmark strategy | 0.0640 | 0.0424 | 0.0327 |
| (a) 50 × 2,520, benchmark strategy | 0.5509 | 0.3904 | 0.2431 |
| (a) 1 × 10,000, built-in `SmaCrossover` | 0.0638 | 0.0430 | 0.0353 |
| (a) 50 × 2,520, built-in `SmaCrossover` | 0.5932 | 0.4046 | 0.2954 |
| (b) sweep, 120 pairs × 5,000 | 0.0520 | 0.0136 | 0.0142 |

The first column is the code before any of this work, measured back to back with the code of the second column's first rewrite at a load of about 3.5; the second column was measured at about 1.7 back to back with an intermediate run, the third at about 2.5 (the second is the same code with the built-in strategies and `Decimal` sums not yet incremental, the benchmark strategy hand-rolled from `ctx.history`). Loads differ between the columns, so small differences (such as the sweep, 0.0136 s against 0.0142 s, whose code did not change) are noise.

**Where VietQuant is slower.** On one symbol × 10,000 bars backtesting.py is still faster: 0.0255 s against 0.0327 s (VietQuant 1.28× slower). About half of VietQuant's time is the engine itself (a strategy that does nothing takes about 0.017 s on this data: per bar it marks, books exact `Decimal` equity, exposure and weights, and records a benchmark curve); backtesting.py precomputes both averages with pandas and does not do that work. On 50 symbols VietQuant is faster than backtesting.py (1.81×), but backtesting.py has no multi-asset mode, so that row is 50 independent single-asset runs whose profits are summed, and it keeps its indicators as vectorised pandas arrays. It also does not model what VietQuant's event engine does per order (lot rounding, risk checks, a `Decimal` ledger); the work is not equal, only the answer is. VietQuant is faster than backtrader (8 to 12×) and NautilusTrader (8 to 16×). On the sweep VietQuant is faster than vectorbt (1.62×).

### Cross-check

Every framework had to produce the same trades and the same equity on workload (a) before its time counted. The result is in the JSON for each row.

| workload | framework | entries / exits | final equity | difference to VietQuant |
|---|---|---:|---:|---:|
| 1 × 10,000 | VietQuant | 143 / 142 | 99,981,522 | reference |
| 1 × 10,000 | backtrader, backtesting.py, NautilusTrader | 143 / 142 each | 99,981,522 each | 0.00 |
| 50 × 2,520 | VietQuant | 1,699 / 1,685 | 100,124,089 | reference |
| 50 × 2,520 | backtrader, backtesting.py, NautilusTrader | 1,699 / 1,685 each | 100,124,089 each | 0.00 |

The tolerance is 1.0 on 100,000,000 (float rounding); all differences were 0.00. Getting there needed three adjustments, all documented in `bench_external.py`:

- **backtesting.py** compares exact integer sums of closes in cents. Prices on the 0.01 grid make the two averages tie exactly on some bars (symbol `S023`, bar 1044), and pandas' rolling mean rounds a tie either way, which gave one extra round trip. Its warm-up values are also zero-filled, because it otherwise starts calling `next()` one bar after the first complete average and delays an entry that is already due.
- **NautilusTrader** fills a market order at the close of the bar that triggered it, which is a different fill rule (equity differed by 11,602 on the first workload). To fill at the next open, each bar's open is also published as a quote and the venue gets a 2 hour order latency so the order lands after that quote. The data is the same, but the engine processes two events per bar, and that is in the timing.
- **backtrader** needed nothing: default broker, next-open fills.

For the sweep, the two frameworks do not match to rounding by construction. Entry counts are equal on all 120 pairs, but the final equity differs by a median of 0.51% and at most 2.95% (pair 5/150). The cause is sizing: VietQuant's fast engine sizes an entry from the equity at the signal bar's close (`w × equity / close`), vectorbt from the cash at the fill bar's open. A float64 reference loop for each rule reproduces the framework that uses it: VietQuant to 0 relative difference and vectorbt to 1e-15, on all 120 pairs. The speed ratio compares two correct answers to slightly different models.

### Reading the comparison

- Event-driven speed is mostly Python overhead per bar and per order. VietQuant's event engine uses exact `Decimal` arithmetic and the others use floats; this probably accounts for part of the gap to the faster frameworks, but no benchmark here isolates it.
- The sweep is a win for VietQuant (14.2 ms against vectorbt's 23.0 ms for 120 sets, 8,450 against 5,200 sets/s), but not for the reason vectorbt is fast elsewhere: vectorbt compiles its simulation with numba, VietQuant steps over order events in numpy and computes the signals as 2-D array operations. The margin depends on the grid shape and the order density: when a set orders on more than a third of the bars VietQuant falls back to its bar-by-bar loop, and a sweep of 1,000 sets × 10 symbols × 1,260 bars takes 0.145 s.
- Loading and conversion differ a lot and are not in the table: for 50 × 2,520, VietQuant's CSV parse took 0.276 s plus 0.057 s to build `MarketData`; building the pandas frames took 0.17 to 0.34 s for the others, plus framework object construction inside the timed runs for backtrader and NautilusTrader.

### Limits

- One machine, one day, one seed per dataset, and a machine that was not idle: the load average was 2.5 at the start of the final VietQuant run and 3.0 at the end of the external run (10 cores; other jobs shared the machine, so this is not an idle-machine measurement). Earlier runs the same day at load averages of 3.4 to 6.8, and about 15 before that, gave different numbers: for example NautilusTrader's 1 × 10,000 run took 0.52 s at a load of 3.8 to 6.8 and 0.25 s in the final run. Treat every ratio as "about", and repeat on an idle machine before quoting one.
- Two Python versions: VietQuant ran on 3.11 and the others on 3.12, because they live in separate environments.
- One strategy, one asset class, daily bars, zero costs. The ranking can change with a heavier strategy, with costs and slippage, with limit orders, or with tick data. Nothing here measures live trading.
- Defaults are used for every framework except the changes listed above (cash, size, zero commission, logging bypassed for NautilusTrader, `trade_on_close=False` for backtesting.py). No framework was tuned beyond that; an expert could probably find some speed in each, including in VietQuant's own strategy code.
- The built-in `SmaCrossover` and the benchmark strategy keep running sums; the previous way, recomputing both sums from `ctx.history` on every bar, took 0.0434 s and 0.3963 s here (row "ctx.history each bar" in the JSON). With a strategy that does nothing the engine alone takes about 0.017 s on 1 × 10,000 and about 0.042 s on 50 × 2,520 (separate runs on the same machine), so on one symbol roughly half of the remaining time is the engine's per-bar bookkeeping. Whether a strategy can keep exact running sums depends on the indicator: the built-in z-score and inverse-volatility strategies still sum their window at each rebalance or bar because their `fsum` results must not change.

To reproduce, see `benchmarks/speed/README.md`.
