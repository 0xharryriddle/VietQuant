# Performance

VietQuant has two backtest engines with different jobs.

| | Event engine (`run_backtest`) | Fast engine (`vietquant.fast`) |
|---|---|---|
| Arithmetic | Exact `Decimal` | `float64` numpy |
| Strategies | Any `Strategy` subclass; market and limit orders; participation caps; lot and tick rounding; leverage and short checks; market rules; corporate actions; regime gating | Target-weight matrices only: the four built-in signals or any `(time, symbol)` array you compute |
| Use it for | Final results, anything that depends on order handling | Parameter sweeps, screening, Monte-Carlo style repetition |
| Needs | nothing | the `fast` extra (`pip install "vietquant[fast] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`, numpy) |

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
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
from vietquant.backtest.strategy import SmaCrossover
from vietquant.fast import Panel, backtest, signal

symbols = [f"S{i}" for i in range(6)]
instruments, bars = vq.synthetic_universe(symbols, start=datetime(2019, 1, 1, tzinfo=UTC), periods=300, seed=7)
data = vq.MarketData.from_bars(bars)
panel = Panel.from_market_data(data)            # float64 (time x symbol) matrices

weights = signal("sma_crossover", panel, fast=5, slow=20)       # (T, N); NaN = no order
# synthetic bars fall on every calendar day but model a 252-day year: say so, or get a warning
result = backtest(panel, weights, costs_bps=5, slippage_bps=3, periods_per_year=252)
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

`backtest(prices, weights, initial_cash=1_000_000, costs_bps=0, slippage_bps=0, sell_tax_bps=0, periods_per_year=None)` returns a `FastResult`. `periods_per_year=None` infers the periods per year from the panel's timestamps (`Panel.periods_per_year()`: 52 for weekly bars, 12 for monthly, 252 for daily bars and for a panel without timestamps), as `FastEvaluator` and the lab do; a number you pass wins. A panel does not say whether its bars are real, so daily bars on every day of the week also get 252 here, with a `UserWarning` (the lab, which knows the source, gives real ones 365): pass `periods_per_year=365` for a market that trades every day, or `periods_per_year=252` for the calendar-day bars of `synthetic_universe`, as the examples on this page do. `sweep` takes the same argument.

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
res = sweep(panel, "sma_crossover", grid, costs_bps=5, slippage_bps=3, periods_per_year=252)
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

The result's `table` has one row per parameter set: the parameters, then `final_equity`, `total_return`, `cagr`, `volatility`, `sharpe`, `max_drawdown`, `annual_turnover`, `ruined` and `dsr`. `res.best("sharpe")` returns the best row as a dict. The statistics follow the [analytics](analytics.md) conventions: `sharpe` and `dsr` are `None` for a flat curve and for a practically constant one (standard deviation at most 1/1000 of the mean return, such as idle cash earning interest).

**The best of 30 trials is not an estimate of performance.** `dsr` is the Bailey–López de Prado deflated Sharpe ratio: the probabilistic Sharpe ratio of a set, tested against `expected_max_sharpe`, the Sharpe ratio that the best of `n_trials` zero-skill sets would be expected to reach given the variance of the Sharpe ratios across the sweep (`sr_variance`). It also uses the skew and kurtosis of each set. Here the best set scores 0.42, below 0.5, so it does not beat what selection alone would produce. The DSR counts every evaluated set as a trial. Neighbouring sets of a dense grid are highly correlated, but their Sharpe ratios then also differ little, which lowers the luck benchmark, so the DSR is not conservative there: in a simulation of 50 zero-skill sets with pairwise return correlation 0.9 over 252 periods, the best set reached a DSR of 0.95 in about 4.5% of 2,000 runs, close to the nominal 5%. With 50 independent sets the rate was 0.05%.

Other options:

- `batched=True` calls the signal once per chunk with each parameter as a length-`P` array. The built-in `zscore_reversion` supports it and is then much faster, because the sets share the rolling z-scores. A custom signal must return `(P, T, N)`. The built-in `sma_crossover` needs no flag: when the sets differ only in `fast` and `slow`, the sweep computes each rolling mean once and compares all pairs as 2-D array operations (the weights are element-for-element those of the per-set signal).
- `fixed={...}` passes parameters to every call. `skip_invalid=True` lists parameter sets that the signal rejects in `res.skipped` instead of raising; it is not available with `batched`.
- `max_chunk_mb` bounds the memory of one chunk. The signal can be any function `fn(panel, **params)` that returns `(T, N)` weights.

```python
z = sweep(panel, "zscore_reversion", {"window": [10, 20, 40], "entry": [1.5, 2.0, 2.5], "exit": [0.0, 0.5]},
          batched=True, fixed={"long_only": True}, periods_per_year=252)
print(z.n_trials, len(z.table))

bad = sweep(panel, "sma_crossover", {"fast": [5, 50], "slow": [20, 40]}, skip_invalid=True,
            periods_per_year=252)
print(len(bad.sets), bad.skipped)
```

```text
18 18
2 ({'fast': 50, 'slow': 20}, {'fast': 50, 'slow': 40})
```

For the grid above, one sweep of 30 sets took about 0.011 s on the fast engine. Running the same 30 parameter sets one by one through the event engine took about 0.73 s, roughly 68 times longer (three runs gave 68 to 69). The same comparison took 0.016 s against 1.9 s (about 115 times) before the event engine was tuned: the event engine's built-in `SmaCrossover` now keeps running sums, so the gap to the fast engine shrank although the fast engine got faster too. The panel was already built; building it is a separate cost (see the next section).

The `vietquant lab backtest` sweep (the `sweep` block of a [backtest config](configuration.md)) uses the event engine. The fast engine is available from Python only.

## 3b. Signals, orders, stops and indicators

`backtest` takes target weights. For entry/exit signals, long/short positions, stops and trade logs, `from_signals` and `from_orders` run the same timing and accounting (decide at a close, fill at the next open, `open * (1 ± slippage)` clamped into `[low, high]`) through an order-driven core. Parameter sets form a leading axis, so a grid of stop distances, costs or signal sets is one call.

```python
import numpy as np
from vietquant.fast import (
    Panel, StopSpec, crossed_above, crossed_below, from_signals, indicator,
)

rng = np.random.default_rng(1)
T, N = 300, 4
close = 50 * np.exp(np.cumsum(rng.normal(0, 0.012, (T, N)), axis=0))
open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.004, (T, N)))
panel = Panel.from_arrays(
    open_, close, high=np.maximum(open_, close) * 1.004, low=np.minimum(open_, close) * 0.996
)

@indicator(inputs=("close",), params={"window": 20}, outputs=("ma",))
def doc_sma(close, window):
    out = np.full(close.shape, np.nan)
    for t in range(window - 1, len(close)):
        out[t] = close[t - window + 1 : t + 1].mean(axis=0)
    return out

fast_ma = doc_sma.run(panel, window=[5, 10])  # two parameter sets: (2, T, N)
slow_ma = doc_sma.run(panel, window=[30, 40])
entries = crossed_above(fast_ma.ma, slow_ma.ma)
exits = crossed_below(fast_ma.ma, slow_ma.ma)

res = from_signals(
    panel, entries, exits, size=0.2, stops=StopSpec(sl=0.05, tp=0.12, tsl=0.08),
    fees=5e-4, slippage=3e-4, sell_tax=1e-3,
)
print(res.equity.shape, len(res.trades))
print(res.trades.to_table().columns)
one = res.fast(0)  # the engine's FastResult for set 0, with its trade records
print(type(one).__name__)
```

```text
(2, 300) 45
('set', 'symbol', 'direction', 'entry_ts', 'exit_ts', 'size', 'entry_price', 'exit_price', 'pnl', 'return', 'fees', 'reason')
FastResult
```

### `from_signals`

`from_signals(prices, entries, exits=None, *, short_entries=None, short_exits=None, size=1.0, size_type="percent", direction="long", accumulate=False, stops=None, fees=0, slippage=0, sell_tax=0, tradable=None, cash_flows=None, init_cash=1_000_000, leverage=1.0, freq=None, keep_weights=None, max_chunk_mb=256)` returns a `PortfolioResult`.

| Argument | Meaning |
|---|---|
| `entries`, `exits` | Boolean `(T, N)` arrays, or `(P, T, N)` for `P` signal sets. A signal at bar `t` is decided at the close and filled at the open of bar `t + 1`. `exits=None` leaves exits to the stops. |
| `direction` | `"long"`: entries open longs, exits close them. `"short"`: entries open shorts, exits cover them. `"both"`: `entries`/`exits` drive longs and `short_entries`/`short_exits` the shorts; if those are omitted the reverse signals are used (`short_entries = exits`, `short_exits = entries`), so every signal flips the position in one trade. |
| `accumulate` | An entry on an open position is ignored unless `True`, which adds to it (the entry price becomes the volume-weighted average). |
| `size`, `size_type` | `"percent"`: fraction of equity at the decision close; `"value"`: notional; `"amount"`: shares; `"target_percent"`: target weight (re-sized by every entry when `accumulate`). `NaN` means no order. |
| `fees`, `slippage`, `sell_tax` | **Fractions**, not basis points (`5e-4` is 5 bps): commission on traded notional, adverse slippage on market-type fills, tax on sales. |
| `leverage` | Cap on gross exposure over equity for order increases, measured on notional before fees (`None` disables it). Long positions therefore cannot be bought with cash that is not there. |
| `tradable` | See below. |
| `cash_flows` | See below. |
| `init_cash` | A number, a length-`P` array, or `"auto"`. |
| `freq` | `"D"`, `"W"`, `"M"`, `"Q"`, `"Y"` or periods per year; `None` (the default) infers it from the panel's timestamps, as `backtest` does. |

An entry and an exit on the same bar, or a long and a short entry, cancel (vectorbt's default). The result keeps the realised weights only for a single set unless `keep_weights=True`.

### `from_orders`

`from_orders(prices, size, price="open", fees=0, slippage=0, size_type="amount", *, ...)` takes explicit orders: `size` is `(T, N)` or `(P, T, N)` with `NaN` for no order. `size_type` is `"amount"`, `"value"` or `"percent"` (signed changes: shares, notional, fraction of equity) or `"target_amount"`, `"target_value"`, `"target_percent"` (the position to hold afterwards). `price="open"` fills at the next bar's open, `"close"` fills at this bar's close (a closing-auction style fill), an array `(T, N)` fills at that price within the bar (it must be known at the decision time; `NaN` means no order). The remaining arguments are those of `from_signals`.

### Broadcasting

Every parameter is broadcast against `(P, T, N)`: a scalar applies everywhere, a 1-D array of length `P` gives one value per parameter set, a 2-D array is `(T, N)` (use `(1, N)` for one value per symbol, `(T, 1)` per bar), and a 3-D array is `(P, T, N)` with size-1 axes allowed. A scalar fee gives exactly the result of a constant fee matrix, and `fees=[0, 1e-3, 5e-3]` equals three separate calls (the tests assert both). `max_chunk_mb` bounds the memory of the stored per-bar output; sets are processed in chunks of that size and the result does not depend on it.

### Stops

`StopSpec(sl=None, tp=None, tsl=None, tsl_activation=None, time_bars=None, delta="percent")` sets distances from the entry price (`delta="percent"`: fractions such as `0.05`; `"absolute"`: price units). Each field is a scalar, a length-`P` array (a grid axis: `StopSpec(sl=[0.02, 0.05, 0.1])` runs three sets), or an array broadcastable to `(P, T, N)` (read at the decision bar and frozen for the position, so an ATR-based stop works); `NaN` disables a cell. Stops need `high`/`low` in the `Panel` (a time stop alone does not). The rules are the repository's conditional-order contract, shared with the event engine:

- A stop is first eligible on the bar after the entry fills.
- A sell stop triggers when `low <= level` (cover stop: `high >= level`); a take-profit when `high >= level` (short: `low <= level`).
- **Gap rule**: if the bar opens already beyond the level, the exit fills at the open, otherwise at the level. Stop-type exits then pay `slippage` (clamped into `[low, high]`); the take-profit is a resting limit and pays none.
- **Trailing stop**: `level = best - offset`, where `best` is the highest high (short: lowest low) of the bars *completed* before the one being checked, starting from the entry bar and the entry price. A bar never raises its own stop. With `tsl_activation` the trail starts once a completed bar has moved that far in the position's favour. If both `sl` and `tsl` are set, the level nearer the price is the stop.
- **Both hit in one bar**: pessimistic. The stop wins, unless the open already crossed the take-profit, then the take-profit fills at the open.
- `time_bars=n` closes the position at the next open after `n` completed bars.

Tests compare stop-loss, take-profit, both together and trailing stops, long and short, against the event engine's stop orders (equity gap below `1e-8` with fractional lots), and against a plain scalar loop on random OHLC paths, and check gap, entry-bar and both-hit bars by hand.

`backtest(prices, weights, ..., stops=StopSpec(...), cash_flows=..., tradable=...)` applies the same rules to target weights: a stop-out leaves the position flat until the next non-`NaN` weight row.

### Engines: NumPy and Numba

`from_signals`, `from_orders` and `run_weights` take `engine="numpy"` (default), `"numba"` or `"auto"`. The NumPy engine runs one loop over bars with array operations over the parameter-set and symbol axes, and its loop skips bars with no open position, no pending order and no signal. The Numba engine compiles the same model as a scalar loop per parameter set (`vietquant.fast._kernel`) and runs the sets on threads, which removes the per-bar interpreter cost that dominates a single run or a few sets. `"auto"` picks Numba when it is importable and NumPy otherwise. Install it with the `jit` extra (`pip install "vietquant[jit] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`, or `pip install numba`); `engine="numba"` without numba raises an error naming `vietquant[jit]`. The first call compiles (several seconds) and the compiled code is cached on disk. Both engines give the same results: the parity tests (`tests/test_fast_numba.py`, run with the `jit` extra installed) compare equity, turnover, weights and every trade record to a relative `1e-12` over stops, signals in all three directions, accumulation, every size type, order price modes, tradability masks, cash flows, `init_cash="auto"` and parameter batches. Numba is an optional accelerator, not a dependency of `import vietquant`.

### Trade records

`result.trades` (`TradeRecords`) has one row per position episode, flat to flat: `set`, `symbol` (column index), `direction`, `entry_idx`, `exit_idx`, `size`, `entry_price`, `exit_price` (volume-weighted), `pnl` (after fees), `ret` (`pnl` over the entry notional), `fees` and `reason` (index into `vietquant.fast.stops.REASONS`: `signal`, `sl`, `tp`, `tsl`, `time`, `open`). A trade still open at the last bar is reported with reason `open`, valued at the last close. `.select(set=, symbol=)` filters and `.to_table()` gives a readable `Table`. `result.metrics()` returns per-set arrays (`total_return`, `sharpe`, `max_drawdown`, `n_trades`, `win_rate`); `result.fast(i)` and `result.stats(i)` give set `i` as a `FastResult` and its `performance_summary`.

### Tradability (price-band locks)

`tradable` is a boolean `(T, N)` mask (`False` blocks both sides) or a `(can_buy, can_sell)` pair. Where a side is blocked the order is not filled: it stays pending and is retried at every later bar until it fills or a new order replaces it. A stop that triggers while its exit side is blocked leaves the position open and exits at the next executable open (the trigger is not forgotten).

`limit_lock_mask(panel, rules=None, *, band=None, tol=0.005, wide=None)` builds the pair from the venue's sourced price limits, with the bar engine's own computation. `rules` is a `MarketRules`, a `Rulebook` (dated versions, resolved per bar date; on a date whose version is `suspended`, such as `vn.hnx` from 2026-12-24, neither side trades and the bar does not move the reference) or a `{symbol: rules}` mapping (symbols without an entry are never locked). Bars are daily and dated at their close in the rules' calendar time zone. The reference of a trading day is the previous trading day's close; the ceiling is `reference * (1 + band)` rounded down and the floor `reference * (1 - band)` rounded up to the venue's tick ladder, using the wide band after the rules' `wide_band_after_days` missed trading days (`wide` is an optional `(T, N)` boolean mask for first listing days). A bar is locked when `open == high == low == close` sits at or beyond the ceiling (no buys) or at or beyond the floor (no sells). Closed days never lock and do not move the reference. A numeric `band` overrides the rules' band but keeps their ticks and calendar. Without `rules`, `band` alone gives a float approximation (a bar whose range lies within `tol` of the previous close times `1 ± band`, no tick grid). Corporate-action rescales of the reference price are not modelled.

The tests run a two-symbol HOSE panel with a ceiling-lock bar and a floor-lock bar through both the bar engine and `from_orders(..., tradable=limit_lock_mask(panel, rules))`: the buy into the ceiling lock and the sell into the floor lock are refused by both, filled at the next open, and the fills and equity agree.

```python
from datetime import UTC, datetime, timedelta

import numpy as np
from vietquant.fast import Panel, limit_lock_mask
from vietquant.markets import vn

days = [datetime(2026, 11, 9, tzinfo=UTC) + timedelta(days=d) for d in range(3)]
ts = np.array([int(d.timestamp()) * 10**9 for d in days], dtype=np.int64)
close = np.array([[25000.0], [26750.0], [26000.0]])  # day 1 sits on the ceiling 25,000 * 1.07
hose = Panel.from_arrays(close, close, ts_ns=ts)
can_buy, can_sell = limit_lock_mask(hose, vn.hose())
print(can_buy[:, 0].tolist(), can_sell[:, 0].tolist())
```

```text
[True, False, True] [True, True, True]
```

The next example uses a plain `band`:

```python
from vietquant.fast import from_orders, from_signals, limit_lock_mask

can_buy, can_sell = limit_lock_mask(panel, band=0.07)  # float approximation, no rules
locked = from_signals(panel, entries[0], size=0.2, tradable=(can_buy, can_sell))

deposits = np.zeros(T)
deposits[20::21] = 5_000_000.0           # a monthly contribution, credited at the close
size = np.zeros((T, N))
size[20::21, 0] = 100                    # buy 100 shares of S0 each month
dca = from_orders(panel, size, init_cash=10_000_000.0, cash_flows=deposits)
print(round(float(dca.stats(0)["total_return"]), 4))

need = from_orders(panel, size, init_cash="auto")  # the least cash that pays every order
print(need.init_cash.shape)
```

```text
-0.0001
(1,)
```

### Cash flows and `init_cash="auto"`

`cash_flows` are deposits (positive) or withdrawals credited at the close of each bar, `(T,)` or `(P, T)`. `equity` is the account value including them; `returns` are time-weighted, `(equity[t] - flow[t]) / equity[t-1] - 1`, and `stats` use the flow-neutral curve, so a deposit raises equity without raising the return. `init_cash="auto"` solves the smallest starting cash that makes every order payable (the largest cumulative net cash outflow, fees included); it needs `amount`/`value` sizes and disables the `leverage` cap.

### Indicator factory

`@indicator(name=None, *, inputs=("close",), params={...}, outputs=("out",), static=(), batch=None, cache=True)` (or `IndicatorFactory(...).from_function(func)`) lifts a function of `(T, N)` input matrices and scalar parameters. Calling the result is calling the function. `.run(panel, **params)` evaluates a grid: list-valued parameters of equal length are paired, `product=True` forms the Cartesian grid (first parameter slowest), and `static` parameters (a symbol list, a flag) are never expanded. The `IndicatorResult` holds `(P, T, N)` read-only arrays by output name (`result.ma`), the parameter dict of each set and `n_sets`. Inputs are panel fields (`"open"`, `"high"`, `"low"`, `"close"`) or keys of a mapping source; `"panel"` passes the `Panel` itself.

Results are cached per parameter set, keyed by a content fingerprint of the input arrays plus the parameter values, so overlapping grids and repeated runs evaluate each distinct set once (`indicator.cache_info()`, `cache_clear()`; `cache_mb` bounds memory). A `batch(*inputs, **param_arrays)` hook may evaluate many sets at once; the built-in SMA grid uses it to share rolling means. Indicators register by name in `vietquant.fast.INDICATORS`; `signal(name, panel, **params)` returns the weights of an indicator whose only output is `weights`, or its `IndicatorResult` otherwise. The four built-in strategies are factory indicators now (`sma_crossover`, `xs_momentum`, `zscore_reversion`, `inverse_volatility`); calling them directly gives the same arrays as before, and the sweep code is unchanged. `crossed_above(a, b)` and `crossed_below(a, b)` turn two indicator outputs into signals.

### Limits / not modelled

Lot and tick rounding, participation caps, settlement (T+n) and short-sale restrictions, corporate actions and venue order-type restrictions (HOSE/HNX have no native stop order: a stop here is the idealised bar trigger, not the broker's client-side emulation or its latency) are not modelled; neither is the intrabar order of an unconstrained stop and target beyond the pessimistic rule, and account ruin is only flagged (`result.ruined`), not halted. `sweep` takes stops as grid keys (`sl`, `tp`, `tsl`, `tsl_activation`, `time_bars`) or through `stops=`, and runs those sets through the order-driven core. Fills are fractional, so parity with the event engine holds with fractional lots and a fine tick only.

## 4. Benchmarks

`vietquant bench` and `tools/bench/run.py` run one suite. It is deterministic (fixed seeds), times only the measured call (data generation is outside the clock), runs every benchmark once untimed to warm up and reports the best of the timed runs; the event and fast engines get the same number of runs at every size, including 500 symbols. The report records what changes the numbers next to them: `machine.code_version` (the package version plus `+g<sha12>[.dirty]` in a git checkout), `machine.native` (the loaded native core or why none was loaded), the load average at the start and the end, and the garbage collector settings (`gc`, including whether `VIETQUANT_GC_FREEZE=0` was set).

```bash
vietquant bench --quick                         # small sizes, one repeat: a few seconds
vietquant bench --only fast --only sweep        # selected suites
vietquant bench --json --out reports/           # JSON on stdout, and bench-<mode>.json/.md in reports/
uv run --locked --no-sync python tools/bench/run.py     # full run, writes tools/bench/results/
```

The suites are `event`, `fast`, `sweep`, `book`, `rl` and `runtime`; the engine suites run 1, 10, 50, 100 and 500 symbols (1, 10 and 50 in the quick mode). `--repeats N` changes the number of timed runs; the full mode uses 3 and the quick mode 1. A benchmark whose dependency is missing is reported as skipped with the reason: without numpy, `fast` and `sweep` skip.

### Results

Measured on an Apple M4 (10 logical CPUs), macOS 26.5.1, Python 3.11.15, numpy 2.4.6, with `tools/bench/run.py` (best of 3). These two tables come from an earlier version of the suite that had no warm-up and timed the 500-symbol event row once against the best of three fast runs, so the 500-symbol ratio compares unequal measurements; they have no 1-symbol row:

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
| `event engine, N symbols` | Bars per second through `run_backtest` with `SmaCrossover(10, 30)`, 5 bps commission and 3 bps slippage. One bar is one symbol at one timestamp. | Synthetic daily bars. The time per bar depends on the strategy and the number of fills. The 500-symbol row uses 120 bars per symbol, so it is shorter and noisier than the others. |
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

**One symbol.** With few orders the fast engine steps over the order bars instead of every bar, and it does so also when it keeps the end-of-bar weights, as `backtest` does; the result is the same to the bit. On `SmaCrossover(10, 30)` with 5 bps costs and 3 bps slippage, measured in the review sandbox on the Apple M4 at a load average of about 4 (best CPU time of 7 after a warm-up), `backtest` took 8.4 ms on 1 symbol × 5,000 bars and 35 ms on 1 × 20,000, against 49 ms and 197 ms when it stepped over every bar; the full results of the two paths were byte-identical on those runs and on 400 random panels.

**Memory.** Measured with `tracemalloc` in the same sandbox (CPython 3.11, synthetic daily bars): a `Bar` object takes about 617 to 621 bytes, `MarketData.from_bars` adds about 57 to 60 bytes per bar for its index, and the result of a `SmaCrossover(10, 30)` run keeps 74 bytes per bar on 100 × 500 and 133 bytes per bar on 10 × 500 (fills and per-bar records). The bars dominate: 126,000 bars take about 78 MB before a run starts.

Finally, the fast engine does less per bar: no lot rounding, no limit checks, no risk checks. Part of the speedup is simply that work is not done. That is why the [parity statement](#parity-statement) matters: for strategies inside its scope the two engines agree, and outside it only the event engine is right.

## 5. Versus other frameworks

The numbers above compare VietQuant with itself. This section compares it with four other frameworks on one workload, measured on one machine on 2026-11-26. The scripts, data generator and raw results are in `benchmarks/speed/` (not part of the wheel); `benchmarks/speed/results/2026-11-26.json` and `.md` are the source of every figure below. The same day's first run, before the performance work described below, is kept as `pre-tuning-2026-11-26.json` and `.md`.

Machine: Apple M4, 10 cores, macOS 26.5.1. VietQuant ran from the repo environment (Python 3.11.15, numpy 2.4.6); the others ran from a separate environment (Python 3.12, numpy 2.5.5): backtrader 1.9.78.123, backtesting.py 0.6.6, NautilusTrader 1.231.0, vectorbt 1.2.1, pandas 3.1.1. The load average (1, 5, 15 minutes) was 2.5, 2.3, 3.1 at the start of the VietQuant run and 3.0, 2.4, 3.1 at the end of the external run, because other jobs shared the machine (see Limits).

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

### Stops, brackets, stop grids and optimisation (2026-11-27)

A second measurement set covers the conditional-order work: the fast engine's stops, a stop-loss × take-profit grid, the event engine's bracket orders and the optimiser. Source of every number below: `benchmarks/speed/results/stops-2026-11-27.json` / `.md` and `stops-optimize-2026-11-27.json` / `.md` (raw VietQuant timings in `stops-raw-2026-11-27-vietquant.json`). The method is the one above: same machine, one warm-up then five timed runs, best of the first three and median of five, identical signals for every framework (computed once by `benchmarks/speed/stops_common.py`, outside every timed region), fixed 100-share orders, zero costs, 1,000,000,000 cash, each result checked against VietQuant's.

Machine: Apple M4, 10 cores, macOS 26.5.1. VietQuant (fast engine and event engine) ran on Python 3.11.15 with numpy 2.4.6. The competitors ran from a throw-away environment (`uv venv --python 3.12`, nothing added to the project): vectorbt 1.2.1, backtrader 1.9.78.123, backtesting.py 0.6.6, numba 0.68.1, pandas 3.1.1, Optuna 5.1.0, numpy 2.5.5. The optimiser comparison ran both sides in that one Python 3.12 interpreter (VietQuant from `src` on `PYTHONPATH`). Load average (1, 5, 15 minutes): 4.1, 4.4, 5.2 at the start of the VietQuant run, 5.1, 4.7, 5.3 at the end of the external run, 5.1, 4.7, 5.3 at the start and 4.7, 4.7, 5.2 at the end of the optimiser run: other jobs shared the machine, so none of this is an idle-machine measurement. Commands:

```bash
uv run --locked --no-sync python benchmarks/speed/bench_stops_vietquant.py --date 2026-11-27
/tmp/vq-ext2/bin/python benchmarks/speed/bench_stops_external.py --date 2026-11-27
PYTHONPATH=src /tmp/vq-ext2/bin/python benchmarks/speed/bench_stops_optimize.py --date 2026-11-27
PYTHONPATH=src /tmp/vq-ext2/bin/python benchmarks/speed/check_stops_parity.py
# engine re-run (same day): NumPy engine, then the compiled engine
uv run --locked --no-sync --with numba python benchmarks/speed/bench_stops_vietquant.py --date 2026-11-27 --engine numpy
uv run --locked --no-sync --with numba python benchmarks/speed/bench_stops_vietquant.py --date 2026-11-27 --engine numba --only fs --only sweep
PYTHONPATH=src /tmp/vq-ext2/bin/python benchmarks/speed/check_stops_parity.py numba
```

`×` is the row's best time divided by the VietQuant row's best time of the same scenario: above 1 the framework is slower than VietQuant, below 1 it is faster. "bars/s" is symbol-bars × parameter sets per best second.

#### `from_signals` with stops against vectorbt

SMA(10) > SMA(50) entries and exits, long 100 shares. Stop-loss 3% and take-profit 5% from the fill price; "stops only" drops the signal exits; the trailing case is a 4% trailing stop and the 5% take-profit. VietQuant `fast.from_signals(..., size_type="amount", stops=StopSpec(...), engine="numpy" | "numba")`; vectorbt `Portfolio.from_signals(open, high, low, price=open, sl_stop, tp_stop, sl_trail, stop_entry_price="fillprice")`.

The fast engine now has two engines: the NumPy engine (default, no extra dependencies) and an opt-in compiled engine, `engine="numba"` (extra `jit`, numba 0.68.1 here; the benchmark ran with `uv run --with numba`). Both were re-run on 2026-11-27 after the engine work, back to back with a fresh vectorbt run in the same run sequence (the earlier vectorbt run of the same day, load average 4 to 6, is in `stops-2026-11-27.json`; the two vectorbt runs agree within 25%: for example 0.0016 s and 0.0015 s on 1 × 5,000 sl + tp, 0.0048 s and 0.0053 s on 50 × 2,520). Load average (1, 5, 15 minutes) during these runs: 11.6, 15.7, 14.5 at the start of the NumPy run, 7.8, 14.1, 13.9 at the end of the numba run; the machine was shared with other jobs and busier than during the first set, so absolute times are noisy. Raw files: `stops-raw-2026-11-27-vietquant.json` (NumPy engine) and `stops-raw-2026-11-27-vietquant-numba.json`.

| shape | case | framework | best (s) | median (s) | bars/s | × VietQuant NumPy |
|---|---|---|---:|---:|---:|---:|
| 1 × 5,000 | sl + tp | **VietQuant** NumPy engine | 0.0189 | 0.0213 | 264,736 | 1.00 |
| 1 × 5,000 | sl + tp | **VietQuant** numba engine | 0.00025 | 0.00025 | 19,792,184 | 0.01 |
| 1 × 5,000 | sl + tp | vectorbt | 0.0015 | 0.0019 | 3,333,333 | 0.08 |
| 1 × 5,000 | sl + tp, stops only | **VietQuant** NumPy engine | 0.0191 | 0.0191 | 262,400 | 1.00 |
| 1 × 5,000 | sl + tp, stops only | **VietQuant** numba engine | 0.00023 | 0.00024 | 22,038,561 | 0.01 |
| 1 × 5,000 | sl + tp, stops only | vectorbt | 0.0014 | 0.0015 | 3,571,429 | 0.07 |
| 1 × 5,000 | trailing + tp | **VietQuant** NumPy engine | 0.0192 | 0.0192 | 260,723 | 1.00 |
| 1 × 5,000 | trailing + tp | **VietQuant** numba engine | 0.00023 | 0.00026 | 22,042,644 | 0.01 |
| 1 × 5,000 | trailing + tp | vectorbt | 0.0014 | 0.0015 | 3,571,429 | 0.07 |
| 50 × 2,520 | sl + tp | **VietQuant** NumPy engine | 0.1853 | 0.1928 | 679,804 | 1.00 |
| 50 × 2,520 | sl + tp | **VietQuant** numba engine | 0.0022 | 0.0022 | 58,197,483 | 0.01 |
| 50 × 2,520 | sl + tp | vectorbt | 0.0053 | 0.0071 | 23,773,585 | 0.03 |
| 50 × 2,520 | sl + tp, stops only | **VietQuant** NumPy engine | 0.1643 | 0.1643 | 766,965 | 1.00 |
| 50 × 2,520 | sl + tp, stops only | **VietQuant** numba engine | 0.0022 | 0.0022 | 58,417,850 | 0.01 |
| 50 × 2,520 | sl + tp, stops only | vectorbt | 0.0053 | 0.0054 | 23,773,585 | 0.03 |
| 50 × 2,520 | trailing + tp | **VietQuant** NumPy engine | 0.1764 | 0.1825 | 714,367 | 1.00 |
| 50 × 2,520 | trailing + tp | **VietQuant** numba engine | 0.0022 | 0.0023 | 57,694,501 | 0.01 |
| 50 × 2,520 | trailing + tp | vectorbt | 0.0048 | 0.0050 | 26,250,000 | 0.03 |

**Verdict.** On a single stop run:

- **NumPy engine: still a loss to vectorbt**, 12.6× to 13.7× slower on 1 × 5,000 (0.019 s against 0.0014 to 0.0015 s) and 31× to 37× on 50 × 2,520. It is faster than in the first set (0.031 s and 0.18 s before), but vectorbt compiles its simulation and the NumPy engine does not.
- **numba engine: a win over vectorbt**, 6.0× to 6.1× faster on 1 × 5,000 (0.00023 to 0.00025 s) and 2.2× to 2.4× on 50 × 2,520 (0.0022 s against 0.0048 to 0.0053 s), and 76× to 85× faster than VietQuant's own NumPy engine.
- **Compilation.** The first numba call in the process took 1.79 s in the first run and 0.54 s in the final run (same code; the difference was not investigated). vectorbt's first call took 1.7 s. For one run on 5,000 bars the compile time exceeds the run; it is paid once per process, so it matters for short scripts and not for sweeps or repeated runs.
- The numba engine returned the same trades (every entry/exit bar and price) and the same PnL as the NumPy engine in every case (`matches_numpy` in the JSON: `same_trades` true, PnL difference 0.0), so its parity with vectorbt is the one below. `check_stops_parity.py numba` printed the same classification as the NumPy engine: 1, 2 and 58 trades of the gap-through-target kind and no other disagreement.

Parity with vectorbt (`pnl_difference_unexplained` is the PnL gap left after adding up `100 × (exit price difference)` over the trades that exited on the same bars; all values are float rounding, below 2e-6 on 1e9):

| shape | case | trades (VietQuant / vectorbt) | same entry and exit bar | different exit price on the same bars | PnL difference |
|---|---|---:|---:|---:|---|
| 1 × 5,000 | sl + tp | 62 / 62 | 62 | 2 | 7,174.77, all explained by the 2 prices |
| 1 × 5,000 | sl + tp, stops only | 62 / 62 | 62 | 0 | -2.4e-7 |
| 1 × 5,000 | trailing + tp | 62 / 62 | 49 | 15 | 18,827.90 (different exit bars, not reconciled) |
| 50 × 2,520 | sl + tp | 1,700 / 1,700 | 1,700 | 27 | -5,854.05, all explained by the 27 prices |
| 50 × 2,520 | sl + tp, stops only | 1,656 / 1,656 | 1,656 | 0 | -1.4e-6 |
| 50 × 2,520 | trailing + tp | 1,700 / 1,700 | 1,476 | 302 | -10,328.88 (224 trades exit on different bars) |

The two engines agree exactly on stop-loss and take-profit when the signal exits are removed. The differences are semantic, not errors:

- **Signal exit and stop on the same bar.** The signal exit is a market order at the open and fills there in VietQuant (reason `signal` in the trade records); vectorbt applies the stop price on that bar. These are the 2 and 27 price differences in the "sl + tp" rows.
- **Trailing stop reference.** VietQuant's trailing stop includes the high of the entry bar (the repository's contract: the highest high of the bars completed before the checked bar, starting from the entry bar); vectorbt starts from the fill price and uses the bars after the entry bar. A NumPy replay of vectorbt's rule (trailing stop alone) reproduced all 62 of its exit bars on 1 × 5,000 (checked once while preparing this benchmark, not part of the committed scripts). The open-source vectorbt also has no stop-loss together with a trailing stop in one `from_signals` call, so the trailing case pairs the trail with the take-profit.
- **Gap through the take-profit with the stop also in range.** If a bar opens at or beyond the take-profit and its low also reaches the stop, VietQuant fills the target at the open (the contract's pessimistic rule has this exception); vectorbt fills the stop. `check_stops_parity.py` classified every disagreeing trade of the stop grids below: 1, 2 and 58 trades (of 6,095, 58,257 and 74,056) are this case and none is anything else.

#### Stop-loss × take-profit grid

The same signals on a grid of (sl, tp) pairs, fixed 100 shares: 100 pairs (10 × 10) and 1,000 pairs (25 × 40) on 1 × 5,000 bars, and 48 pairs (6 × 8) on 50 symbols × 2,520 bars. VietQuant: one `from_signals` call with `StopSpec(sl=[P], tp=[P])` on each engine, and `fast.sweep("sma_crossover", {"sl": ..., "tp": ...})` with `workers=1`, 4 and 10 processes, 4 threads and `workers=4` with the default `engine="auto"`. vectorbt: one `from_signals` call with one column per pair and symbol (`sl_stop`, `tp_stop` arrays); tiling the signals into those columns is inside its timed region, tiling the price frames (3 ms, 31 ms and 87 ms for the three grids) is not. A "bar" is one bar of one set. Same session and loads as above.

**`fast.sweep` rows use the NumPy simulator.** `sweep` picks its simulator with `sim_engine` (`"numpy"`, the default, `"numba"` or `"auto"`); its `engine` argument only selects how sets are spread over workers (`auto`, `serial`, `thread`, `process`). The `sweep` rows below ran with the default, so the numba rows are `from_signals` calls with a stop axis, not `sweep`; `sweep` also sizes entries by equity (`gross=1.0`) and computes its own signals, so its rows are timing only.

| grid | row | best (s) | median (s) | bars/s | × VietQuant NumPy `from_signals` |
|---|---|---:|---:|---:|---:|
| 100 × 1 × 5,000 | **VietQuant** `from_signals`, NumPy engine | 0.0476 | 0.0477 | 10,501,701 | 1.00 |
| 100 × 1 × 5,000 | **VietQuant** `from_signals`, numba engine | 0.0077 | 0.0077 | 65,204,631 | 0.16 |
| 100 × 1 × 5,000 | vectorbt | 0.0160 | 0.0163 | 31,250,000 | 0.34 |
| 100 × 1 × 5,000 | VietQuant `sweep`, workers=1 | 0.0507 | 0.0512 | 9,858,150 | 1.07 |
| 100 × 1 × 5,000 | VietQuant `sweep`, workers=4 processes | 0.0879 | 0.0887 | 5,685,687 | 1.85 |
| 100 × 1 × 5,000 | VietQuant `sweep`, workers=10 processes | 0.0881 | 0.0896 | 5,676,628 | 1.85 |
| 100 × 1 × 5,000 | VietQuant `sweep`, workers=4 threads | 0.0878 | 0.0878 | 5,692,276 | 1.84 |
| 100 × 1 × 5,000 | VietQuant `sweep`, workers=4 auto | 0.0513 | 0.0523 | 9,738,062 | 1.08 |
| 1,000 × 1 × 5,000 | **VietQuant** `from_signals`, NumPy engine | 0.0972 | 0.1002 | 51,444,563 | 1.00 |
| 1,000 × 1 × 5,000 | **VietQuant** `from_signals`, numba engine | 0.0765 | 0.0860 | 65,381,876 | 0.79 |
| 1,000 × 1 × 5,000 | vectorbt | 0.1438 | 0.1498 | 34,770,515 | 1.48 |
| 1,000 × 1 × 5,000 | VietQuant `sweep`, workers=1 | 0.1558 | 0.1558 | 32,095,946 | 1.60 |
| 1,000 × 1 × 5,000 | VietQuant `sweep`, workers=4 processes | 0.1393 | 0.1703 | 35,905,859 | 1.43 |
| 1,000 × 1 × 5,000 | VietQuant `sweep`, workers=10 processes | 0.1968 | 0.2099 | 25,404,519 | 2.03 |
| 1,000 × 1 × 5,000 | VietQuant `sweep`, workers=4 threads | 0.2504 | 0.2853 | 19,964,453 | 2.58 |
| 1,000 × 1 × 5,000 | VietQuant `sweep`, workers=4 auto | 0.1731 | 0.1731 | 28,881,193 | 1.78 |
| 48 × 50 × 2,520 | **VietQuant** `from_signals`, NumPy engine | 0.5991 | 0.5991 | 10,095,826 | 1.00 |
| 48 × 50 × 2,520 | **VietQuant** `from_signals`, numba engine | 0.0410 | 0.0424 | 147,434,130 | 0.07 |
| 48 × 50 × 2,520 | vectorbt | 0.1773 | 0.1798 | 34,111,675 | 0.30 |
| 48 × 50 × 2,520 | VietQuant `sweep`, workers=1 | 0.5085 | 0.5179 | 11,894,807 | 0.85 |
| 48 × 50 × 2,520 | VietQuant `sweep`, workers=4 processes | 0.8028 | 0.8069 | 7,534,024 | 1.34 |
| 48 × 50 × 2,520 | VietQuant `sweep`, workers=10 processes | 0.8065 | 0.8321 | 7,499,078 | 1.35 |
| 48 × 50 × 2,520 | VietQuant `sweep`, workers=4 threads | 1.1277 | 1.1708 | 5,363,052 | 1.88 |
| 48 × 50 × 2,520 | VietQuant `sweep`, workers=4 auto | 0.5397 | 0.5438 | 11,205,550 | 0.90 |

Reading it:

- **numba engine against vectorbt: faster on all three grids**, 2.1× on 100 sets (0.0077 s against 0.0160 s), 1.9× on 1,000 sets (0.0765 s against 0.1438 s) and 4.3× on 48 sets × 50 symbols (0.0410 s against 0.1773 s).
- **NumPy engine against vectorbt: mixed.** Slower on 100 sets (3.0×) and on 48 × 50 symbols (3.4×), faster on 1,000 sets (1.48×, 0.0972 s against 0.1438 s). vectorbt's time grows almost in proportion to the number of columns (0.0160 s for 100, 0.1438 s for 1,000), the NumPy engine's has a fixed part (a single set costs 0.019 s), so it gains as the grid grows.
- **numba against NumPy engine:** 6.2× on 100 sets, 14.6× on 48 × 50 symbols, but only 1.27× on 1,000 sets (0.0765 s against 0.0972 s). The reason was not investigated; with 1,000 sets the cost is probably no longer the per-bar loop (an inference, not measured).
- **`fast.sweep` workers.** On 100 sets and 48 × 50 symbols serial is the fastest (0.0507 s and 0.5085 s; 4 processes 0.0879 s and 0.8028 s, 10 processes 0.0881 s and 0.8065 s, 4 threads 0.0878 s and 1.1277 s). On 1,000 sets 4 processes were 0.1393 s against 0.1558 s serial (median 0.1703 s against 0.1558 s: no clear gain). `engine="auto"` with `workers=4` stayed within 1.01× to 1.11× of serial (0.0513 s, 0.1731 s, 0.5397 s). Threads on 48 × 50 symbols cost 2.2× the serial time here, against 9.8× in the first set of the day; the difference was not investigated. Grids larger than these were not measured, so a speedup from workers there is not excluded.

Parity of the `from_signals` call with vectorbt, per set: trade counts equal on all sets of all three grids (100 / 100, 1,000 / 1,000, 48 / 48). With signal exits, PnL agrees within 0.01 on 15 of 100, 168 of 1,000 and 0 of 48 sets, the rest differing by the semantic differences above (largest gap 7,250.65, 8,091.57 and 14,388.14). Without signal exits ("stops only") PnL agrees within 0.01 on 99 of 100, 998 of 1,000 and 39 of 48 sets; the remaining ones are the gap-through-take-profit trades listed above (largest gap 250.43, 250.43 and 11,985.12).

#### Event engine: bracket orders against backtrader and backtesting.py

Long 100 shares at the open after each SMA up-cross while flat, with a stop at `round(close × 0.97, 2)` and a target at `round(close × 1.05, 2)` of the decision bar (absolute levels, the same numbers for all three), no signal exit. VietQuant `run_backtest` with `ctx.bracket(stop=, target=)` and exact `Decimal` accounting; backtrader `buy_bracket(exectype=Market, stopprice=, limitprice=)`; backtesting.py `buy(size=100, sl=, tp=)` (50 independent single-asset runs for the 50-symbol shape, PnL summed).

| shape | framework | best (s) | median (s) | bars/s | × VietQuant |
|---|---|---:|---:|---:|---:|
| 1 × 10,000 | **VietQuant** | 0.0322 | 0.0328 | 310,559 | 1.00 |
| 1 × 10,000 | backtesting.py | 0.0178 | 0.0179 | 562,232 | **0.55** (faster) |
| 1 × 10,000 | backtrader | 0.2226 | 0.2263 | 44,927 | 6.91 |
| 50 × 2,520 | **VietQuant** | 0.2361 | 0.2412 | 533,672 | 1.00 |
| 50 × 2,520 | backtesting.py | 0.3724 | 0.4366 | 338,327 | 1.58 |
| 50 × 2,520 | backtrader | 2.5977 | 2.7126 | 48,504 | 11.00 |

**The VietQuant rows were re-measured after the EngineSpeed work; the competitor rows are from the original 2026-11-27 run and were not re-run**, so the × column mixes two runs. The VietQuant rows are the best and median of three runs of `benchmarks/speed/profile_event.py` (same data and strategy as `bench_stops_vietquant.py`) on the Apple M4, load average 2.6 at the start; the original run's load average was 4 to 5. Before the work the same script gave 0.0453 s (1 × 10,000) and 0.2956 s (50 × 2,520) at load 2.9, and the original table 0.0533 s and 0.3374 s. Fills and results are bit-identical (a golden test over 224 configurations and the 840-case `golden_engine.py` digests are unchanged).

VietQuant is faster than backtrader (6.9× and 11×) and, on 50 symbols, faster than backtesting.py (1.58×; backtesting.py has no multi-asset mode, so that row is 50 independent runs). It is still slower than backtesting.py on one symbol (1.8×, down from 3.0×; backtesting.py's engine is numpy/pandas-based and does no `Decimal` accounting, which probably accounts for part of the gap and which no benchmark here isolates). With a strategy that does nothing the engine itself takes 0.0125 s for 10,000 bars (1.25 µs per bar: Decimal equity, exposure, benchmark and weight records on every bar); the remaining 0.02 s of the bracket case is the strategy and the order lifecycle (423 orders, 282 fills).

What changed in the engine: the per-bar loop binds its invariants once and builds the bar and close maps in one pass over per-symbol cursors; the equity, exposure and weight records skip the work when nothing is held; the buy-and-hold benchmark keeps each symbol's term instead of recomputing all of them; the time-feature hook and warm-up check do nothing while no schedule, frame, consolidator or warm-up is declared; a single order or none is not ranked; enum members hash at C speed; the run releases its reference cycles, so that its objects are freed at once rather than by a later full garbage collection; and the heap that exists when a run starts (the bars) is frozen out of the collector for the run (`gc.freeze` / `gc.unfreeze`, reference counted across threads; nothing is disabled). The last two account for about 0.06 s of the 0.3 s on 50 × 2,520. `vietquant bench --quick --only event` moved by less than its noise: 10 symbols 285,000 to 344,000 bars/s over three alternating runs (0.004 s), 50 symbols 409,000 to 435,000 (0.014 s); those runs are too short to show the larger shapes' gain.

**Heap freeze (process-global, so guarded).** `run_backtest` calls `gc.freeze()` when the first of any concurrent runs starts and `gc.unfreeze()` when the last one ends, but only if `gc.get_freeze_count() == 0` at that moment: a heap that something else froze is never touched, frozen again or thawed. Set the environment variable `VIETQUANT_GC_FREEZE=0` (read at the start of each run, independent of `BacktestConfig`) to leave the collector alone. The difference is small: in the review sandbox on the Apple M4 (load average 7 to 8, CPU time, best of 7 alternating runs, 50 × 2,520) `SmaCrossover(10, 50)` took 0.330 s frozen and 0.337 s not, the bracket strategy above 0.392 s and 0.403 s, and with numpy and pandas imported first 0.380 s frozen and 0.365 s not; the collector itself ran for about 4 ms per run either way, so the freeze saves at most about 0.01 s here. Tests: `tests/test_enginespeed_gcfreeze.py`.

Parity (fills compared one by one as `(symbol, bar, signed quantity, price)`):

| shape | framework | fills | identical | only in VietQuant / only in other | final equity difference |
|---|---|---:|---:|---:|---:|
| 1 × 10,000 | backtrader | 282 / 282 | 282 | 0 / 0 | 0.00 |
| 1 × 10,000 | backtesting.py | 282 / 282 | 255 | 27 / 27 | +1,478.00 |
| 50 × 2,520 | backtrader | 3,322 / 3,322 | 3,322 | 0 / 0 | 0.00 |
| 50 × 2,520 | backtesting.py | 3,322 / 3,324 | 3,054 | 268 / 270 | -21,932.00 |

backtrader reproduces every VietQuant fill exactly. backtesting.py does not: it checks a new trade's stop and target against the entry bar itself, VietQuant and backtrader from the next bar (the contract in `docs/orders.md`). In 25 of the 27 and 213 of the 268 differing exits the exit is in backtesting.py one bar before VietQuant's; the other 2 and 55 were not classified (in the 1 × 10,000 shape the two are exits 2 and 3 bars earlier in backtesting.py). Because the trades differ, the backtesting.py time is the time of a slightly different simulation.

#### Optimiser: `research.optimize` TPE against Optuna TPE

Serial, one trial at a time, no cache, `n_startup=10` random trials for both, the same search space and the same objective function in the same interpreter. Timing uses seed 0 (one warm-up, five timed runs, best of the first three); the objective's own time is measured inside a wrapper and subtracted to give the optimiser's overhead per trial. The "analytic" objective is a closed-form function of five parameters (two floats, a log-float, an int, a categorical) and costs microseconds; the "backtest" objective is `fast.from_signals` of the SMA crossover with stops on 1 × 5,000 bars (four parameters: both windows, stop-loss, take-profit), the Sharpe ratio of the result.

| objective | framework | trials | best total (s) | median total (s) | ms per trial | objective time (s) | optimiser overhead (ms/trial) |
|---|---|---:|---:|---:|---:|---:|---:|
| analytic | VietQuant `optimize` (tpe) | 200 | 0.248 | 0.250 | 1.24 | 0.000 | 1.24 |
| analytic | Optuna `TPESampler` | 200 | 0.242 | 0.242 | 1.21 | 0.000 | 1.21 |
| backtest | VietQuant `optimize` (tpe) | 100 | 2.401 | 2.447 | 24.01 | 2.333 | 0.68 |
| backtest | Optuna `TPESampler` | 100 | 2.676 | 2.743 | 26.76 | 2.562 | 1.14 |

On the closed-form objective the two are within 3% of each other (1.24 against 1.21 ms per trial, Optuna slightly ahead). On the backtest objective VietQuant's overhead is 0.68 ms per trial against Optuna's 1.14 ms. The total time per trial (24.0 against 26.8 ms) is dominated by the objective, and the objective time differs between the rows (2.333 s against 2.562 s) because the two samplers propose different parameter points (an inference: the cost of one backtest depends on the sampled windows and stops, which was not measured per trial); compare the overhead column, not the totals. The samplers are not the same algorithm: VietQuant's TPE is independent per dimension with `gamma=0.25` and 24 candidates, Optuna's default `TPESampler` also samples each dimension independently with 24 candidates, but, as documented by Optuna, with its own rule for the good/bad split and its own prior weighting; neither was tuned or aligned further. Best objective value after the same number of trials, seeds 0 to 4, recorded without a quality claim: analytic (maximum 0.5) VietQuant 0.493, 0.489, -0.008, -0.677, -0.515 and Optuna -0.521, 0.474, 0.482, 0.489, -0.023; backtest (Sharpe) VietQuant 0.729, 0.943, 0.556, 0.907, 0.739 and Optuna 0.497, 0.946, 0.712, 0.476, 0.671. Five seeds on two objectives say nothing about which sampler finds better parameters.

#### Limits of this set

- One machine, one day, a machine that was busy (load average 4 to 6 on 10 cores); repeat on an idle machine before quoting a ratio. The median of VietQuant's event 1 × 10,000 row is 26% above its best, so that ratio is the least stable of the set.
- VietQuant's fast engine and event engine ran on Python 3.11, the competitors and the optimiser comparison on 3.12.
- Fixed 100-share orders and zero costs make the results exactly comparable; they say nothing about equity-based sizing, fees, slippage or the VN rules (price bands, T+n), which are outside this comparison. One signal rule, one dataset per shape, daily bars.
- vectorbt's numba compilation (1.7 s here) and VietQuant's numba engine compilation (0.54 to 1.79 s here) are excluded from the tables; vectorbt's open-source `from_signals` stop options differ from VietQuant's (listed above), so "same stops" means the closest equivalent setting, with the differences measured, not removed.
- `fast.sweep` and `from_signals` batches were only measured on 1 symbol × 5,000 bars (100 and 1,000 sets) and 50 symbols × 2,520 bars (48 sets); `workers > 1` may pay off on grids or data larger than these, which were not run.

To reproduce, see `benchmarks/speed/README.md`.

## 6. Native core (optional)

`rust/vietquant-core` is an optional Rust extension (`vietquant_core`, PyO3) that is never imported
by `import vietquant`. Install it with `maturin develop --release -m rust/vietquant-core/Cargo.toml`
(needs a Rust toolchain); `VIETQUANT_NATIVE=0` disables it. Every native path has a pure-Python
equivalent that stays the reference, and tests compare the two on identical inputs.

The module exports an interface number, `PROTOCOL`, that must equal `vietquant._native.PROTOCOL`;
a build of another number is refused with the build command (an `ImportError`, and a
`RuntimeWarning` where the backend is chosen automatically), so a stale build never runs. A Rust
panic raises `PanicException` in Python instead of ending the process. Both books refuse a price
above 2^40 ticks or a quantity above 2^40 lots with `ValueError`, so no level total can overflow
the native 64-bit integers.

* L3 order book and call auction (`vietquant._native.make_book`, `run_ops`, `uncross`): integer
  ticks and lots, output identical to `vietquant.market.book` and `vietquant.market.auction`
  (`tests/test_native.py`).
* HFT replay loop (`HftBacktest(native=None)`, see the "Optional native core" section of
  [hft.md](hft.md)): feed processing, queue models and matching of resting orders for
  market-by-price tapes with constant latency. `vietquant._native.hft_available()` reports whether
  it can be used. Output is identical to the Python engine (`tests/test_hft_native.py`); on the
  benchmark tape it ran the Python-driven market maker about 3-9x faster than the Python engine
  and within roughly 1-2x of hftbacktest's time (measured on a loaded laptop, see hft.md for the
  table and caveats).
* Quoting hot path (`vietquant.hft.hotpath.make_hotpath`, see [hot-path.md](hot-path.md)): an L2
  book, order-flow and micro-price signals, a GLFT-style quote and order throttles, producing the
  same intents as the Python reference (`tests/test_hft_hotpath.py`).
  `vietquant._native.hotpath_available()` reports whether it can be used.

Without the module everything above runs in Python, only slower; the native tests skip when it is
not built. The release gate (`VIETQUANT_VERIFY_NATIVE=1 ./verify.sh`) runs `cargo test`,
`cargo fmt --check`, `cargo clippy` and `tests/test_native.py` against the built wheel.
