# Labels, bars, weights and sizing

Event sampling, information-driven bars, labels, sample weights, fractional differentiation and
bet sizing from López de Prado, *Advances in Financial Machine Learning* (AFML), plus streaming
consolidators. Everything is standard-library Python; outputs are `Table`s or lists.
Labels look forward by construction, so every label table carries `t1` (= `label_end`), the time
the label is resolved, which `vietquant.ml.cv` uses to purge overlapping training rows.

All examples share this setup:

```python
import math, random
from datetime import UTC, datetime, timedelta

rng = random.Random(1)
close = [100.0]
for _ in range(399):
    close.append(close[-1] * math.exp(rng.gauss(0, 0.01)))
ts = [datetime(2026, 1, 5, tzinfo=UTC) + timedelta(days=i) for i in range(400)]
```

## Streaming consolidators (`vietquant.data.consolidate`)

A consolidator turns ticks (or finer bars) into `Bar`s one input at a time:
`update(x) -> Bar | None`, `update_all(x) -> list[Bar]` (one input can finish several bars),
`peek()`, `flush()`, `reset()`, `feed(inputs)`. `update` returns the oldest finished bar and
queues the rest for `drain()`; use `update_all` when no bar may be lost. After a bar finishes,
`info` (a `BarInfo`) holds tick count, buy/sell volume, dollar volume, first/last tick time and,
for imbalance/run bars, the threshold that closed it.

A tick is `Tick(ts_ns, price, volume, side=0, auction=False)`, a `(ts_ns, price, volume[, side[,
auction]])` tuple, a mapping, or an object such as `market.book.Trade`. `side` is `+1`/`-1`;
without it the **tick rule** signs the trade (price change sign, an unchanged price repeats the
previous sign, the first trade is a buy). A `Bar` input is aggregated by time bars and counts as
one trade at its close for every other consolidator.

| Class | Closes when |
|---|---|
| `TimeBars(rule, calendar=None, auctions="separate")` | the time bucket ends (`5min`, `1h`, `1d`; `w`/`mo` without calendar) |
| `CountBars(n)` | `n` ticks (tick bars) |
| `VolumeBars(threshold)` | cumulative volume reaches the threshold |
| `DollarBars(threshold, multiplier=1)` | `sum price * volume * multiplier` reaches it |
| `ImbalanceBars(kind, expected_ticks, expected_imbalance, span, min_ticks)` | `abs(sum b_t w_t) >= E[T] * abs(E[b w])` |
| `RunBars(kind, ...)` | `max(buy run, sell run) >= E[T] * max(E[w+], E[w-])` |
| `RenkoBars(brick)` | the price moves a brick from the last close (a reversal needs two bricks) |
| `RangeBars(range_)` | `high - low >= range_` |

`kind` is `"tick"`, `"volume"` or `"dollar"` (`w` = 1, volume, price x volume x `multiplier`).
Volume, dollar and count bars close on the tick that reaches the threshold and never split a
trade, so each bar is at or above the threshold and minimal, and total volume is conserved
(`flush()` returns the partial last bar). Imbalance and run bars use AFML ch. 2: `E[T]` and the
expected per-tick weights are EWMAs (`alpha = 2/(span+1)`) of the closed bars' tick counts and
per-tick means; the first bar uses `expected_ticks` / `expected_imbalance`.

**Time bars equal `resample_bars`.** With no calendar, streaming `TimeBars` produces exactly the
bars of `vietquant.data.io.resample_bars` (bucket close edges, empty buckets omitted).
**Session awareness.** With `calendar=` (a `MarketRules` or `TradingCalendar`) buckets align to each
session start in local time and never cross a session end, so nothing spans the Vietnamese lunch
break (a 30-minute HOSE bar closes at 11:30 and the 13:00 bar starts fresh). Inputs outside any
session are skipped (`skipped`). `auctions` is `"separate"` (each auction session is one bar),
`"exclude"` or `"merge"`. `1d` with a calendar is one bar per trading day. `on_time(ts_ns)` closes a
bar without new data.

**Auction prints.** Tick-driven consolidators take `calendar=` and `auctions="include"|"exclude"`;
a tick inside an opening/closing auction (or flagged `auction=True`) is dropped when excluded
(counted in `excluded`), so it neither forms bars nor feeds the tick rule.

```python
from decimal import Decimal
from vietquant.data.consolidate import ImbalanceBars, RenkoBars, TimeBars, VolumeBars
from vietquant.markets import get_market

ticks = [(i, f"{100 + 0.1 * (i % 7):.1f}", str(1 + i % 5)) for i in range(1, 200)]
bars = VolumeBars(50, symbol="VN30F1M").feed(ticks)
assert sum(b.volume for b in bars) == sum(Decimal(t[2]) for t in ticks)

tib = ImbalanceBars("tick", expected_ticks=10, expected_imbalance=0.5, span=5, symbol="X")
n_bars = len(tib.feed(ticks))

renko = RenkoBars(2, symbol="X")
bricks = renko.update_all((1, "100", "1")) + renko.update_all((2, "107", "1"))
assert [b.close for b in bricks] == [Decimal(102), Decimal(104), Decimal(106)]

hose = get_market("vn.hose")  # 5-minute bars that stop at the lunch break
t5 = TimeBars("5min", symbol="HPG", calendar=hose)
```

Batch helper: `information_bars(trades, kind, threshold=None, *, symbol=None, flush=True,
**options) -> Table` with `kind` in `time, tick, volume, dollar, tick_imbalance, volume_imbalance,
dollar_imbalance, tick_run, volume_run, dollar_run, renko, range`. `trades` is a `Table` (columns
`ts`/`ts_ns`, `price`, `volume`/`quantity`, optional `side`, `auction`) or an iterable of ticks. For
imbalance/run kinds `threshold` is the first bar's expected threshold (with `expected_ticks=`).
Columns: `symbol, ts, open, high, low, close, volume, n_ticks, buy_volume, sell_volume,
dollar_volume, t_start, t_end, threshold`.

```python
from vietquant.data.consolidate import information_bars
table = information_bars(ticks, "dollar", 5_000, symbol="X")
```

Also public: `Tick`, `BarInfo`, `Consolidator` (protocol), `as_tick`, `make_consolidator`.

**Limits / not modelled.** Information bars span sessions and days; cut them yourself with `flush()`.
An imbalance estimate near zero closes bars after one tick (`min_ticks` mitigates). HOSE feeds do not
publish the aggressor side (not verified against the source), so the tick rule is a heuristic. Renko volume sits on the
first brick an input completes; the unfinished brick is never emitted.

## Event sampling (`vietquant.features.events`)

* `cusum_events(values, threshold, *, log=False) -> list[int]` - symmetric CUSUM filter (AFML
  snippet 2.4). `threshold` is a scalar or one value per bar (adaptive). Bar 0 is never an event.
* `ewm_std(values, span) -> list[float]` - pandas-compatible exponentially weighted std
  (`adjust=True`, unbiased).
* `daily_vol(close, ts=None, span=100, *, days=1) -> list[float]` - EWM std of `days`-day returns
  (AFML 3.1); with `ts` the look-back is calendar days, so intraday bars get true 1-day returns.

```python
from vietquant.features.events import cusum_events, daily_vol

vol = daily_vol(close, ts, span=50)
events = cusum_events(close, 0.03, log=True)
```

## Labels (`vietquant.features.labels`)

`triple_barrier(close, ts, events=None, *, target, pt_sl=(1, 1), vertical_bars=None,
vertical_sessions=None, min_ret=0.0, side=None, open=None, high=None, low=None, rules=None,
min_hold_bars=0, min_hold_sessions=0, intrabar="pessimistic", entry="close",
vertical_label="sign", incomplete="drop", symbol=None) -> Table`.

An event at bar `i` (observed at its close) with entry price `p` and target `h` gets a take-profit
at `p(1 + pt*h)` and a stop at `p(1 - sl*h)` (mirrored for `side=-1`), and an optional vertical
barrier after `vertical_bars` bars or `vertical_sessions` sessions, trade dates of the rules' calendar (the earlier applies).
The label is the first barrier touched, with the contract shared by the execution engines:

* scanning starts at the bar **after** the event; `entry="close"` enters at the event close,
  `"next_open"` at the next open;
* a barrier is touched when `high >= upper` / `low <= lower`; if the **open** is already beyond a
  barrier the exit fills at the open (gap rule, `gap=True`), else at the barrier;
* both barriers inside one bar: `"pessimistic"` takes the one adverse to the position (the lower for
  a long or an unsided label, the upper for a short); `"ohlc"`/`"olhc"` take the high/low first;
  `"nearest"` the extreme nearer the open;
* `min_hold_bars` / `min_hold_sessions` model T+n: no exit earlier than that after the event;
* `rules=MarketRules` snaps barrier prices to the tick ladder against the position, clips them to the
  day's price band (reference = previous session close in the series) and skips bars locked at the
  floor (long exits) or ceiling (short exits); prices must be in VND, not thousands.

Without `side` the label is `+1` upper / `-1` lower / `sign(ret)` at the vertical barrier
(`vertical_label="zero"` gives 0). With `side` (meta-labelling) `ret` is side-adjusted and the label
is 1 for a profit, else 0. Events with `target <= min_ret` or `nan` are skipped; events whose
barriers lie beyond the data are dropped (`incomplete="keep"` closes them at the last bar with
`touch="end"`). Columns: `ts, t1, label_end, entry_price, exit_price, ret, label, touch
("tp","sl","vertical","end"), bars_held, target, side, gap, both_touched, band_clipped,
locked_bars`.

```python
from vietquant.features.labels import triple_barrier

labels = triple_barrier(close, ts, events, target=vol, vertical_bars=10)
```

Other functions:

* `fixed_horizon(close, ts, horizon, *, threshold=None, events=None)` - sign of the forward return.
* `meta_labels(table, primary_side=None)` - `1` when the primary side was right; accepts a table built
  with or without `side=`.
* `trend_scanning(close, ts, spans, *, events=None)` - regress price on time for each span, keep the
  largest `|t|`; columns `tvalue, slope, span, ret, label`.

```python
from vietquant.features.labels import fixed_horizon, meta_labels, trend_scanning

fh = fixed_horizon(close, ts, 5, threshold=0.01)
meta = meta_labels(labels, primary_side=1)
trend = trend_scanning(close, ts, range(5, 21), events=[0, 50])
```

Purging: `purged_kfold(labels, 5, label_end="label_end")` removes training rows whose label window
overlaps the test block.

**Limits.** Close-only input checks barriers at closes; no queue position, slippage or fees; a
vertical exit is assumed fillable even on a locked bar; band reference is the series' previous
close, not the exchange's published reference.

## Sample weights (`vietquant.ml.sampling`)

Windows are inclusive bar ranges on the bar timeline (`SampleWindows`). Build them from a label
table with `windows_on_bars(bar_ts, t0, t1)`.

* `concurrency(windows)` - labels alive at each bar.
* `average_uniqueness(windows)` - mean of `1/c_t` over each window.
* `sequential_bootstrap(windows, n=None, *, seed)` - draws proportional to the uniqueness a candidate
  would add (AFML 4.5); `sequential_bootstrap_probabilities(windows, drawn)` is the brute-force
  definition.
* `time_decay_factors(windows, decay=1.0)` - AFML 4.11 linear decay by cumulative uniqueness.
* `sample_weights(windows, returns=None, *, scheme="return"|"uniqueness", decay=None)` - return
  attribution `|sum r_t / c_t|` (per-bar log returns required) or uniqueness, scaled to sum to `N`;
  `decay` multiplies by the time-decay factor.

```python
from vietquant.ml.sampling import sample_weights, sequential_bootstrap, windows_on_bars

w = windows_on_bars(ts, list(labels["ts"]), list(labels["t1"]))
rets = [0.0] + [math.log(close[i] / close[i - 1]) for i in range(1, len(close))]
weights = sample_weights(w, rets, decay=0.5)
sample = sequential_bootstrap(w, seed=7)
```

## Fractional differentiation (`vietquant.features.fracdiff`)

* `frac_diff_weights(d, size)`, `ffd_weights(d, thres=1e-5)` - `w_k = -w_{k-1}(d-k+1)/k`.
* `frac_diff_ffd(x, d, thres=1e-5)` - fixed-width window; `d=1` is the first difference. Leading
  entries without a full window are `nan`.
* `frac_diff(x, d, thres=0.01)` - expanding window with AFML 5.2's weight-loss cut-off.
* `min_ffd(x, d_grid=None, *, adf_alpha=0.05, thres=1e-5, regression="c", maxlag=1) -> MinFFD` -
  smallest `d` whose FFD series rejects a unit root; `.table` lists `d, width, adf_stat, pvalue,
  critical_5pct, corr, stationary`.

```python
from vietquant.features.fracdiff import frac_diff_ffd, min_ffd

logp = [math.log(c) for c in close]
best = min_ffd(logp, [0.0, 0.25, 0.5, 0.75, 1.0], thres=1e-3)
stationary = frac_diff_ffd(logp, best.d or 1.0, 1e-3)
```

## ADF test (`vietquant.stats.adf`)

`adf_test(x, *, regression="c"|"n"|"ct", maxlag=None, lags=None, autolag="aic"|"bic"|"t-stat"|None,
alpha=0.05) -> ADFResult` (`statistic, pvalue, used_lag, nobs, critical_values, reject_unit_root`);
`mackinnon_pvalue(statistic, regression)`; `mackinnon_critical_values(nobs, regression)`. OLS is
solved in pure Python. p-values: MacKinnon (1994), *J. Business & Economic Statistics* 12(2);
critical values: MacKinnon (2010), Queen's Economics Dept. WP 1227. Whole-sample diagnostic.

```python
from vietquant.stats.adf import adf_test
result = adf_test(logp)
print(result.statistic, result.pvalue, result.reject_unit_root)
```

## Bet sizing (`vietquant.ml.sizing`)

* `bet_size_probability(prob, side=1, n_classes=2)` - `side * (2 Phi(z) - 1)`, `z = (p - 1/K) /
  sqrt(p(1-p))`; `bet_sizes_probability(probs, sides, n_classes)`; `class_bet_size(probabilities)`.
* `avg_active_signals(starts, ends, signals) -> Table` - average the bets open at each time.
* `discretize_signal(signal, step)` - round to `step`, clip to `[-1, 1]`.
* Dynamic sizing from forecast `f` and price `p` (`x = f - p`): `bet_size_sigmoid(x, w)`,
  `bet_size_power(x, w)`, `calibrate_sigmoid_width(x, m)`, `inverse_price_sigmoid(f, w, m)`,
  `inverse_price_power(f, w, m)`, `target_position(size, max_position)`,
  `limit_price(target, position, forecast, w, max_position)` (the unit at `|size| = 1` is priced at the
  previous step).
* Budgets: `apply_budget(sizes, *, per_position=1, max_gross=None, max_net=None)` clips each size,
  scales to the gross cap, then shrinks the dominant side to the net cap; `size_to_quantity(size,
  equity, price, lot_size=1)` converts to whole lots (HOSE lots are 100 shares).

```python
from vietquant.ml.sizing import apply_budget, bet_size_probability, size_to_quantity

size = bet_size_probability(0.8)                      # about 0.55
book = apply_budget({"HPG": size, "VCB": -0.9}, max_gross=1.0)
shares = size_to_quantity(book["HPG"], 1_000_000_000, 25_000, 100)
```

**Limits.** Sizes are fractions of a maximum position; no transaction-cost-aware sizing, no margin
model.
