# Strategy time features

This page covers what a strategy can do with time: read higher timeframes, run code on a calendar,
wait for indicators to warm up, consolidate bars, and react to position changes. Everything works
the same in the bar engine (`run_backtest`) and in the runtime (`BarStrategyAdapter`), and nothing
reads data after the current bar.

All examples below run as written (they use the synthetic universe).

```python
from datetime import UTC, datetime
from decimal import Decimal

import vietquant as vq

instruments, bars = vq.synthetic_universe(
    ["AAA"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=120, seed=7
)
data = vq.MarketData.from_bars(bars)
config = vq.BacktestConfig(initial_cash=Decimal(1_000_000))
```

## Context accessors

| Accessor | Meaning |
| --- | --- |
| `ctx.now` | Close time of the current bar (aware UTC `datetime`). |
| `ctx.data` | Read-only view of the data up to now: `symbols`, `bar(symbol[, ts])`, `last_bar`, `history`, `view`, `bars(symbol, n)`, `rows(symbol)`. Asking for a time after now raises `ValueError`. |
| `ctx.bar(symbol)` / `ctx.bars(symbol, n)` | Latest bar / latest `n` bars at or before now. |
| `ctx.position(symbol)` | The `Position` (quantity, average price, realised P&L); `is_long`, `is_short`, `is_flat` are shortcuts. |
| `ctx.sink`, `ctx.with_sink(sink)` | The order channel, and a context over another one. Wrappers such as `ProtectedStrategy` use these instead of private attributes. |

## Higher timeframes

Declare the timeframes you need with `Strategy.informative`, in `__init__` or `on_start`, then read
them with the `timeframe=` argument. Only **completed** bars are returned: the bar that is still
forming is never visible (`partial=True` returns what the base bars so far make of it, which uses
nothing beyond now).

```python
class WeeklyTrend(vq.Strategy):
    name = "weekly_trend"

    def __init__(self) -> None:
        super().__init__()
        self.informative("1w")

    def on_bar(self, ctx: vq.Context) -> None:
        week = ctx.bar("AAA", "1w")                      # last completed weekly bar, or None
        closes = ctx.history("AAA", 3, "close", timeframe="1w")
        if week is not None and len(closes) == 3 and closes[-1] > closes[0]:
            ctx.order_target_percent("AAA", 0.5)
        else:
            ctx.order_target_percent("AAA", 0.0)


result = vq.run_backtest(data, instruments, WeeklyTrend(), config)
```

Timeframes are `<n><unit>` with units `s`, `min`, `h`, `d`, `w`, `mo`. Without a calendar the buckets
are those of `vietquant.data.io.resample_bars` (UTC grid, buckets stamped at their close edge). A
bar is published when the base bar that closes it arrives (a base bar closing exactly on the edge
completes it at once) or at the first step at or after the edge; with daily base data a weekly bar
therefore appears on the first bar of the next period at the latest.

For intraday data pass `calendar="vn.hose"` (a market id, `MarketRules`, a `TradingCalendar`, or a
`{symbol: calendar}` mapping). Buckets then follow the exchange's sessions through
`vietquant.data.consolidate.TimeBars`: a 1h bar starts at its session's start and never spans the lunch
break; a 1d bar closes at the last session end. `auctions` is `"merge"` (default: auction sessions
are bucketed like continuous trading), `"separate"` or `"exclude"`. Calendar-aware timeframes support
`s`, `min`, `h` and `1d`.

```python
class HourlyFilter(vq.Strategy):
    name = "hourly_filter"

    def __init__(self) -> None:
        super().__init__()
        self.informative("1h", calendar="vn.hose")

    def on_bar(self, ctx: vq.Context) -> None:
        hour = ctx.bar("AAA", "1h")
        ...
```

A class attribute `timeframes = ("1h", "1d")` declares plain UTC-grid timeframes without code.

## Scheduling

`Strategy.schedule(date_rule, time_rule, fn, calendar=None)` calls `fn(ctx)` before `on_bar` of the bar
that reaches the rule time. Rules come from `vietquant.core.schedule` (`month_end()`, `week_start()`,
`day_of_month(15)`, `at("14:30")`, `after_open(30)`, `before_close(15)`, `every(60)`, ...). A rule
fires on the **first bar at or after** the rule time (LEAN's backtest semantics); a date rule without a
time rule fires on the first bar of that date. With a market id as `calendar` the rules use that
exchange's holidays (Tet closes `vn.hose`) and local time; the default calendar is Monday to Friday in UTC.

```python
from vietquant.core.schedule import month_end


class MonthlyRebalance(vq.Strategy):
    name = "monthly_rebalance"

    def __init__(self) -> None:
        super().__init__()
        self.schedule(month_end(), None, self.rebalance)

    def rebalance(self, ctx: vq.Context) -> None:
        ctx.order_target_percent("AAA", 0.9)

    def on_bar(self, ctx: vq.Context) -> None:
        pass


result = vq.run_backtest(data, instruments, MonthlyRebalance(), config)
```

Orders placed by `fn` follow the usual rule (first eligible at the next bar). The runtime adapter
runs the same schedules on the same bars, so fire times agree between backtest and live paper runs.

## Warm-up

`set_warmup(n)` (or the class attribute `warmup_bars = n`) withholds `on_bar` for the first `n`
timestamps; `on_warmup(ctx)` is called instead, so indicators can be primed from `ctx.history`.
`set_warmup(n, timeframe="1w")` waits until every tracked symbol has `n` completed bars of that
(declared) timeframe. While warming up, `ctx.warming_up` is true, schedules do not fire (a fire inside
the warm-up is dropped) and `ctx.order` raises `RuntimeError`. Informative frames and consolidators
keep updating.

```python
class Primed(vq.Strategy):
    name = "primed"
    warmup_bars = 20

    def __init__(self) -> None:
        super().__init__()
        self.mean = None

    def on_warmup(self, ctx: vq.Context) -> None:
        self.mean = sum(ctx.history("AAA", 20)) / len(ctx.history("AAA", 20))

    def on_bar(self, ctx: vq.Context) -> None:
        ctx.order_target_percent("AAA", 0.5)


result = vq.run_backtest(data, instruments, Primed(), config)
```

## Consolidators

`ctx.consolidate(symbol, consolidator, handler)` (in `on_start`) or `Strategy.consolidate(...)` (in
`__init__`) feeds the symbol's bars to any `vietquant.data.consolidate` consolidator. `handler(ctx, bar)` runs
before `on_bar` at the step a consolidated bar completes. The output equals the batch result of
`consolidator.feed(bars, flush=False)` on the same bars. Consolidators registered in `__init__` are reset
at the start of every run; non-bar consolidators (count, volume, dollar, Renko, range) treat each base bar as one
trade at its close.

```python
from vietquant.data.consolidate import CountBars


class Every5(vq.Strategy):
    name = "every5"

    def on_start(self, ctx: vq.Context) -> None:
        ctx.consolidate("AAA", CountBars(5, symbol="AAA"), self.on_five)

    def on_five(self, ctx: vq.Context, bar: vq.Bar) -> None:
        ctx.record(five_close=float(bar.close))

    def on_bar(self, ctx: vq.Context) -> None:
        pass


result = vq.run_backtest(data, instruments, Every5(), config)
```

## Position lifecycle events

Override any of `on_open_position(ctx, fill)`, `on_close_position`, `on_increased` and `on_reduced`.
They run before `on_fill` and see the position after the fill. A fill that flips a position through zero
reports `on_close_position` and then `on_open_position`.

## Wrapped strategies

`ProtectedStrategy`, the lookahead audit recorder and wrappers that keep the inner strategy in an
`inner` / `_inner` attribute (`ExitStrategy`, `RegimeGatedStrategy`) support all of the above on the inner
strategy: its warm-up gates only its own `on_bar`, and its schedule and consolidator callbacks receive the
context the wrapper builds for it. Orders placed from those callbacks go through the wrapper's rules:
`ProtectedStrategy` checks its locks, `RegimeGatedStrategy` applies the regime gate, and `ExitStrategy`
attaches its exits when the entry fills, whichever callback placed it. Reduce-only orders and bracket exit
legs are never blocked by a protection or a regime gate, because their entry was already checked.

## Statistical-arbitrage strategies

Two registered strategies trade mean-reverting residuals and spreads. They keep their own streaming state, so a bar costs the same however long the run is, and they run in the runtime as `bar:stat_arb_pca` and `bar:pairs_trading`. The models are in `vietquant.portfolio.statarb` (models layer) and the strategies in `vietquant.backtest.statarb` (engines layer). Maths, parameters, the measured results and the limits are in [Statistical arbitrage](statistical-arbitrage.md#strategies-stat_arb_pca-and-pairs_trading).

| Name | What it trades | Main parameters |
| --- | --- | --- |
| `stat_arb_pca` | Avellaneda–Lee: residuals of each stock against PCA eigenportfolios (or ETF factors) with out-of-sample loadings, s-score entries and exits, hedged and dollar neutral | `n_factors` or `factor_symbols`, `window`, `lookback`, `buy_open`, `sell_open`, `close_short`, `close_long`, `kappa_min`, `cost_bps`, `gross` |
| `pairs_trading` | Formation window picks pairs (`ssd` distance or Engle–Granger under a Benjamini–Hochberg guard), the trading window trades the spread with z-score, Bertram or Leung–Li bands, a static or Kalman hedge, a divergence stop and a maximum holding time | `formation`, `trading`, `method`, `top`, `fdr`, `bands`, `hedge`, `entry_z`, `exit_z`, `stop_z`, `max_holding`, `cost_bps` |

```python
import vietquant as vq

vq.plugins.strategies.get("pairs_trading")(formation=250, trading=125, top=3, bands="bertram", cost_bps=5)
```

In a lab config: `"strategy": {"name": "stat_arb_pca", "params": {"n_factors": 3, "lookback": 60}}`. Both need `allow_short` (the engine's default) and bars that are synchronous across symbols (forward-fill gaps first).

## Limits / not modelled

- Declare features in `__init__` or `on_start`. Declarations made after the run started apply from that
  step on; declarations after a run has finished are not carried to the next run.
- A calendar-aware 1d bar closes at the last included session end (14:45 on HOSE with `auctions="merge"`);
  with data that has no auction bars it completes on the next day's first bar. Use `auctions="exclude"`
  for such data.
- Higher-timeframe bars are built from the base bars only; there is no separate intrabar detail feed.
- Schedule rules need the exchange calendar for holidays; a calendar's own limits apply
  (see [markets](markets.md)).
- Warm-up counts timestamps of the whole run, not per symbol; `set_warmup(n, timeframe)` waits for all
  tracked symbols.
