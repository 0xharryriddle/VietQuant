# Rebalancing: calendar schedules, weight transforms, the `pipeline` strategy and composition

Four pieces: calendar rules (`vietquant.core.schedule`), weight transforms
(`vietquant.portfolio.schedule`), the bt-style algo-stack strategy (`vietquant.backtest.pipeline`)
and multi-strategy composition (`vietquant.backtest.compose`). Estimators and hierarchical allocators
are in [portfolio-estimators.md](portfolio-estimators.md).

## Calendar scheduling (`core/schedule.py`)

A `DateRule` picks trading days from a `TradingCalendar`, so on `vn.hose` Tet and the national holidays
are real closures. `resolve_calendar(spec)` accepts `None`/`"weekdays"` (Monday-Friday, UTC), `"always"`,
a market id such as `"vn.hose"` or a calendar object (anything with `is_trading_day` and `trading_days`).
The days are the calendar's trade dates (`trade_dates`, the days of its daily bars) when it has them: a CME
Globex Sunday evening or holiday session belongs to the next business day, so `month_end()` of April 2023
is Friday the 28th, not Sunday the 30th. A calendar object without trade dates uses its trading days.

| Factory | Selects |
|---|---|
| `every_day()` | every trading day |
| `week_start(n=0)`, `week_end(n=0)` | the n-th trading day from the start / end of each ISO week |
| `month_start(n)`, `month_end(n)`, `quarter_start(n)`, `quarter_end(n)`, `year_start(n)`, `year_end(n)` | same for months, quarters, years (a period with too few trading days yields nothing) |
| `weekdays(*days, carry="next")` | given weekdays (`"mon"` or 0..6) |
| `on(*dates, carry="next")` | explicit dates |
| `day_of_month(day, carry="next")` | calendar day each month (clipped to the month's end) |
| `date_rule_from(spec)` | JSON spec: `"M"`, `"month_end"`, `{"every": "M", "anchor": "first", "offset": 1}`, `{"on": [...]}` |

`carry` is `"next"`, `"previous"` or `"skip"` for a closed nominal day. Rules combine with `|`, `&`, `~`.
`rule.dates(start, end, calendar)` returns sorted dates.

Time rules: `at("14:00")`, `after_open(minutes)`, `before_close(minutes)`, `every(minutes)`; open and
close are the first start and last end of the continuous sessions (HOSE 09:15-11:30, 13:00-14:30; the call
auctions are excluded unless `phases=` says otherwise). `every` runs on a grid anchored at the open and
skips the lunch break. Events are instants: minutes are elapsed time, so on a clock change `every(60)`
gives one event an hour and `after_open(m)` comes `m` minutes after the open; `at("01:30")` fires once on
the autumn day (at the first 01:30), and a time the spring change skips (02:30 in Chicago) fires at the
change (03:00 summer time).

`Schedule(date_rule, time_rule=None, calendar=None, tz=None)`: `dates(start, end)`, `events(start, end)`,
`fires(prev_ns, now_ns)` and `bar_indices(timestamps_ns)`. An event is due on the first bar whose local
date (or, with a time rule, close time) reaches it, so a rule date missing from the data fires on the
next bar, and the first bar fires only for its own date.

```python
from datetime import date

from vietquant.core.schedule import Schedule, after_open, month_end, resolve_calendar

hose = resolve_calendar("vn.hose")
print(month_end().dates(date(2025, 1, 1), date(2025, 3, 31), hose))
# [2025-01-24, 2025-02-28, 2025-03-31]: Tet closes the market 27-31 January 2025
print(Schedule(month_end(), after_open(30), "vn.hose").events(date(2025, 3, 1), date(2025, 3, 31)))
```

Limits / not modelled: the calendars' own limits (`markets.md`: holidays announced after the official
lists, ex-rights days); half-day closes only through the calendar's `special` sessions.

## Weight transforms (`portfolio/schedule.py`)

* `limit_weights(weights, cap)`: caps every `|w|`, redistributing the excess to the uncapped weights in
  proportion; long and short legs separately, sum and ordering preserved; `ValueError` if the cap times the
  count is below the total.
* `limit_deltas(target, current, max_change=None, *, max_turnover=None)`: per-name and total `Σ|Δ|` limits.
* `scale_to_vol(weights, rows, target, *, names=None, periods_per_year=252, max_leverage=None) ->
  (scaled, factor)`: the in-sample annualised volatility of the scaled series equals `target`. The
  columns of `rows` follow `names` when given, else the order of the weights as given (a mapping's
  own order, never a sorted one); a mapping that does not name every column needs `names`.
* `rebalance_over(current, target, n_bars)`, `RebalanceOver(n)`: linear glide; the last step is the target.
* `drift(current, target, metric)`, `drifted_weights(weights, returns)`, `DriftTrigger(threshold,
  metric="max_abs"|"l1")`, `drift_rebalance_bars(target, returns, trigger)`.

```python
from vietquant.portfolio.schedule import DriftTrigger, drift_rebalance_bars, limit_weights

print(limit_weights({"a": 0.7, "b": 0.2, "c": 0.1}, 0.4))   # a and b at 0.4, c at 0.2
print(drift_rebalance_bars({"a": 0.5, "b": 0.5}, [{"a": 0.02, "b": 0.0}] * 40, DriftTrigger(0.05)))
```

Limits / not modelled: `rebalance_over` does not know which shares are unsettled (T+2 on HOSE), so a glide
path may ask for sales the venue rejects; costs and tax are not part of the transforms.

## `pipeline` strategy (`backtest/pipeline.py`)

A bt-style algo stack: each bar runs **schedule -> select -> weigh -> transform -> rebalance** as small
callables on one shared `State` (`selected`, `weights`, `perm`, `temp`, `data`). A step returning `False`
stops the stack; steps are committed only when the whole stack succeeded, so a rule that fires without
enough history stays due until weights can be computed.

Config (`PipelineStrategy(**config)`, strategy name `pipeline`):

| Key | Meaning |
|---|---|
| `schedule` | `{"every": 21}` (bars) or a calendar rule (`{"every": "M", "anchor": "last", "offset": 0}`, `{"on": [...]}`, `{"weekdays": [...]}`, `{"day_of_month": 15}`); `time` (`{"at": "14:00"}`, `{"after_open": 30}`, `{"before_close": 15}`, `{"every": 30}`), `calendar` (market id, default weekdays), `drift` (`{"threshold": 0.05, "metric": "max_abs"}`), `combine` (`or` default, `and`), `first` (default true) |
| `select` | `{"top": 20, "by": "momentum"|"reversal"|"low_volatility"|"high_volatility", "lookback": n, "skip": k}`; omitted = whole universe |
| `weigh` | `equal`, `inverse_volatility`, any of `portfolio.OPTIMIZERS`, `herc`, `nco`, `schur`; or `{"method", "lookback", "covariance", "covariance_options", "mu": "mean"|"ew_mean"|"james_stein", "options"}` |
| `limits` | applied in order: `gross`, `target_vol` (+ `vol_lookback`, `max_leverage` default 1, `periods_per_year`), `cap`, `partial`, `delta`, `turnover`, `over` |
| `gross`, `lookback`, `symbols`, `calendar` | defaults 0.95, 60, whole universe, weekdays |

`inverse_volatility` uses the same arithmetic as the built-in strategy, so
`{"schedule": {"every": 21}, "weigh": "inverse_volatility", "lookback": 60}` reproduces
`inverse_volatility(window=60, rebalance_every=21)` fill for fill (tested). During an `over` glide the
schedule keeps counting bars, and calendar events falling inside the glide are skipped.

`pipeline_to_weights(closes, ts_ns, symbols, **config)` runs the same stack over a `(T, N)` close array
and returns the `NaN`-row weight matrix for `vietquant.fast.backtest` (needs numpy). Its drift tracking
assumes fills at the decision bar's close.

```python
from datetime import UTC, datetime
from decimal import Decimal

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.pipeline import PipelineStrategy
from vietquant.data.bars import MarketData, synthetic_universe

instruments, bars = synthetic_universe(
    [f"S{i}" for i in range(6)], start=datetime(2024, 1, 1, tzinfo=UTC), periods=200, seed=1
)
strategy = PipelineStrategy(
    schedule={"every": "M"},
    select={"top": 4, "by": "momentum", "lookback": 40},
    weigh={"method": "hrp", "lookback": 60},
    limits={"cap": 0.4, "delta": 0.2},
)
result = run_backtest(
    MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=Decimal(1_000_000))
)
print(len(result.fills) > 0)
```

Limits / not modelled: decisions use closes only (no volume or fundamentals step); orders go through the
engine like any strategy, so lots, bands, settlement and costs are the engine's.

## Partial adjustment (`limits.partial`)

`limits.partial` moves a fraction of the way from the held weights to the target at each rebalance: `w = held + r (target − held)`, `0 < r ≤ 1` (`portfolio.dynamic.partial_adjust`). It is the scalar-rate form of the Gârleanu–Pedersen policy ([portfolio](portfolio.md#12-dynamic-trading-with-costs-garleanupedersen)): with costs the right move is not all the way to the target, and the rate falls as trading gets dearer. Give a number, or `{"risk_aversion": γ, "cost": λ, "rho": ρ}` to use the closed-form rate `gp_trade_rate(γ, λ, ρ)` for a cost proportional to risk (`Λ = λΣ`). The rate is per rebalance, so `γ`, `λ`, `ρ` must be on the rebalance clock (a monthly pipeline needs monthly values). The step runs after `cap` and before `delta`, `turnover` and `over`, which then limit the already partial move; the weights it remembers as the last target (the reference of a drift trigger) are the partial ones.

```python
from datetime import UTC, datetime
from decimal import Decimal

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.pipeline import PipelineStrategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.portfolio.dynamic import gp_trade_rate

instruments, bars = synthetic_universe(
    [f"S{i}" for i in range(6)], start=datetime(2024, 1, 1, tzinfo=UTC), periods=250, seed=1
)
rate = gp_trade_rate(risk_aversion=2.0, cost=5.0, rho=0.02)
print("GP trading rate per rebalance:", round(rate, 4))
for label, limits in (("full", {}), ("partial 0.5", {"partial": 0.5}), ("GP rate", {"partial": {"risk_aversion": 2.0, "cost": 5.0, "rho": 0.02}})):
    strategy = PipelineStrategy(schedule={"every": 10}, weigh={"method": "hrp", "lookback": 60}, limits=limits)
    result = run_backtest(MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=Decimal(1_000_000)))
    traded = sum(f.quantity * f.price for f in result.fills)
    print(f"{label:12s} fills {len(result.fills):3d}  traded {float(traded):12,.0f}")
```

```text
GP trading rate per rebalance: 0.4563
full         fills 114  traded    4,391,054
partial 0.5  fills 113  traded    2,326,886
GP rate      fills 114  traded    2,172,865
```

(Run on 2026-12-11 with `uv run --no-sync python`.) On this synthetic universe and an HRP target recomputed every 10 bars, trading half the way cuts the traded notional from 4.4 million to 2.3 million, and the Gârleanu–Pedersen rate (0.456) to 2.2 million, with about as many orders (114, 113 and 114): the partial moves are smaller, not rarer. Whether that saves more in costs than it loses in tracking the target depends on your cost model; this run measures turnover only, not performance.

## Composition (`backtest/compose.py`)

* `stack(results, align="inner"|"outer") -> MultiResult`: equity and returns per strategy on one
  timeline plus a `trades` list with a `strategy` key (`to_table()`, `trades_table()`).
* `apply_weights(multi, weights, *, schedule=None, drift=None, costs_bps=0, initial_cash=1,
  lookback=60, covariance="sample", options=None, calendar=None, execution="same_close",
  periods_per_year=None) -> ComposedResult`: strategies are assets priced by their equity curves.
  `periods_per_year=None` infers the annualization of `stats` from the timeline's bar spacing.
  `weights` is a mapping, `"equal"`, `"inverse_vol"`, an optimiser name (incl. `herc`, `nco`, `schur`)
  or a callable `(rows, names) -> weights`. `schedule` is `None` (allocate once), an int (bars), a
  `Schedule`, a rule name or a rule spec. A rebalance moves the dollar amounts to `w_i V'` where
  `V' = V - costs_bps · Σ|trade|` (solved exactly, the first allocation is charged too).
  `execution="next_close"` trades one bar later. Result: `equity`, `returns`, `weights`, `turnover`,
  `fees`, `rebalances`, `stats`.
* `strategy_correlation(multi, kind="returns"|"equity")` returns `(names, matrix)`.

```python
from datetime import UTC, datetime
from decimal import Decimal

from vietquant.backtest.compose import apply_weights, stack, strategy_correlation
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import BuyAndHold, SmaCrossover
from vietquant.data.bars import MarketData, synthetic_universe

instruments, bars = synthetic_universe(
    ["A", "B", "C"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=200, seed=2
)
config = BacktestConfig(initial_cash=Decimal(1_000_000))
data = MarketData.from_bars(bars)
multi = stack({
    "hold": run_backtest(data, instruments, BuyAndHold(), config),
    "sma": run_backtest(data, instruments, SmaCrossover(fast=5, slow=20), config),
})
# synthetic bars fall on every calendar day but model a 252-day year
combined = apply_weights(
    multi, "inverse_vol", schedule="M", lookback=30, costs_bps=10, periods_per_year=252
)
print(strategy_correlation(multi)[0], round(combined.stats["total_fees"], 6) >= 0)
```

Limits / not modelled: each sleeve's capital limits, margin interplay, financing of leveraged weights and
liquidity when moving money between strategies; the sleeves' fills are not re-simulated; rebalances execute
at closes (no opens).
