# Algorithm framework, sizers and nested execution

Three building blocks for strategies that are decided in layers.

- **Algorithm framework** (LEAN style): an *alpha* model emits insights, a *portfolio construction* model turns them into target weights, *risk* models adjust the targets and an *execution* model sends the orders. `FrameworkStrategy` composes the four. Code: `vietquant.backtest.framework`.
- **Sizers** (backtrader style): how many shares for one position. Code: `vietquant.backtest.sizers`.
- **Nested decision execution** (Qlib style): an outer daily strategy decides, an inner executor works each day's orders on finer bars and is judged by its implementation shortfall. Code: `vietquant.backtest.nested`.

All three are ordinary bar-engine strategies and helpers. They use only the public `Context` (`history`, `price`, `position`, `order*`), so orders fill no earlier than the next bar, and every cost, lot, price-limit and settlement rule of the engine applies. Examples use synthetic data.

## Quick start

```python
from datetime import datetime, timezone
from decimal import Decimal as D

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.framework import (
    EqualWeighting, FrameworkStrategy, MaxDrawdownPerSecurity, MomentumAlpha, TrailingStop,
)
from vietquant.data.bars import MarketData, synthetic_universe

instruments, bars = synthetic_universe(
    ["AAA", "BBB", "CCC"], start=datetime(2025, 1, 1, tzinfo=timezone.utc), periods=250, seed=7
)
strategy = FrameworkStrategy(
    alpha=MomentumAlpha(lookback=20, period=5),
    portfolio=EqualWeighting(gross=0.9),
    risk=[MaxDrawdownPerSecurity(0.10), TrailingStop(0.08)],
    rebalance_every=5,
)
result = run_backtest(
    MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=D(1_000_000))
)
summary = strategy.summary()
print(summary["count"], round(summary["hit_rate"], 3), len(result.fills))
print(result.records["insight_hit_rate"][-1])
```

## Insights

`Insight(symbol, direction, magnitude=None, confidence=None, period=1, weight=None, source="")`.

| field | meaning |
| --- | --- |
| `direction` | `Direction.UP` (1), `FLAT` (0) or `DOWN` (-1). |
| `magnitude` | Expected absolute move over `period` as a fraction (0.02 = 2%). Used by `MeanVariance` and `BlackLitterman` as `direction * magnitude / period` per step. |
| `confidence` | 0 to 1. `InsightWeighting` uses it when there is no `weight`; `BlackLitterman` turns it into the view variance. |
| `period` | Steps (an `int`, the framework's bars) or a `timedelta`. The insight expires when the period has passed. |
| `weight` | Relative weight for `InsightWeighting`. |
| `source` | Name of the alpha; the latest unexpired insight of each `(symbol, source)` is *active*. |

Invalid values raise `ValueError` naming the field. The framework stamps `generated_ns`, `generated_step` and `price` when it receives an insight.

**Scoring.** Every insight is scored when it expires: `realized` is the return from the price at generation to the price at expiry, `hit` is whether its sign matches `direction` (a flat insight hits when `|realized| <= flat_tolerance`) and `magnitude_error = realized - direction * magnitude`. `strategy.scores()` lists `InsightScore` objects, `strategy.summary()` gives `count`, `hit_rate`, `mean_directional_return`, `mean_magnitude_error`, `mean_abs_magnitude_error`, the same per source under `by_source`, plus `generated` and `open` (insights not yet expired, never scored). The run records the series `insight_hit_rate` and `insight_abs_error` in `BacktestResult.records`.

```python
from vietquant.backtest.framework import summarize_insights

print(summarize_insights([])["hit_rate"])  # None: nothing scored is not a zero hit rate
```

## Alpha models

An alpha is any `AlphaModel` with `update(ctx, symbols) -> list[Insight]`, called every `alpha_every` steps. It must read the context only. Built in:

| name | class | rule |
| --- | --- | --- |
| `momentum` | `MomentumAlpha(lookback=20, period=5, threshold=0.0)` | Trailing return over `lookback`: up above `+threshold`, down below `-threshold`, flat between. `magnitude = abs(return) * period / lookback`. |
| `ema_cross` | `EmaCrossAlpha(fast=10, slow=30, period=5)` | Up while the fast EMA is above the slow EMA. `magnitude` is the relative gap. |
| `mean_reversion` | `MeanReversionAlpha(window=20, entry_z=1.0, period=5)` | Down when the z-score is above `entry_z`, up below `-entry_z`, flat otherwise. `magnitude` is the distance back to the mean. |
| `composite` | `CompositeAlpha(alphas)` | Concatenates the insights of several alphas (each keeps its `source`). |

```python
from datetime import timedelta
from decimal import Decimal as D
from vietquant.backtest.framework import AlphaModel, Direction, Insight


class BuyTheDip(AlphaModel):
    """Custom alpha: up for 3 steps after a drop of more than 3% in one bar."""

    name = "buy_the_dip"

    def update(self, ctx, symbols):
        out = []
        for symbol in symbols:
            closes = ctx.history(symbol, 2)
            if len(closes) == 2 and closes[-1] / closes[0] - 1 < D("-0.03"):
                out.append(Insight(symbol, Direction.UP, 0.02, period=3, source=self.name))
        return out


print(Insight("AAA", Direction.UP, 0.02, period=timedelta(days=5)).direction.name)
```

## Portfolio construction

`targets(ctx, insights)` returns `{symbol: weight}` (weights are fractions of equity; a missing symbol is flat) or `None` when it cannot decide yet (the previous targets stay). `gross` is the target `sum |w|`, `max_weight` caps one weight, `allow_short=False` drops down insights (long-only; VN equities cannot be shorted).

| name | class | weights |
| --- | --- | --- |
| `equal` | `EqualWeighting` | `direction * gross / n` for the `n` symbols with a net direction. Insights of one symbol from different sources are netted; a tie is flat. |
| `insight_weighted` | `InsightWeighting` | Proportional to `direction * weight` (weight, else confidence, else 1), scaled so that `sum |w| = gross`, then clipped to `max_weight`. |
| `mean_variance` | `MeanVariance(lookback, risk_aversion, covariance, default_magnitude, min_obs)` | `vietquant.portfolio.mean_variance` on `mu = direction * magnitude / period` and the covariance (`sample`, `ewma`, `ledoit_wolf`, `ledoit_wolf_identity`) of the last `lookback` returns. Long-only keeps `sum w <= gross` (cash is the rest). |
| `black_litterman` | `BlackLitterman(lookback, risk_aversion, tau, market_weights, posterior_covariance, ...)` | Equilibrium `pi = risk_aversion * Sigma * w_mkt` (equal market weights by default), one absolute view per non-flat insight with variance `(1 - c) / c * tau * Sigma_ii` (`c` the confidence, 0.5 without one, which is the He-Litterman default), then mean-variance on the posterior mean. |

Insights without a magnitude need `default_magnitude` for the last two (else `ValueError`). A `timedelta` period is read as one step there. The optimiser step alone is available as `MeanVariance.solve(symbols, mu, cov)` and `BlackLitterman.posterior(symbols, views, cov)`.

```python
from vietquant.backtest.framework import Direction, EqualWeighting, Insight, InsightWeighting

insights = [
    Insight("AAA", Direction.UP, period=5, weight=3.0),
    Insight("BBB", Direction.UP, period=5, weight=1.0),
]
print(EqualWeighting(gross=0.8).targets(None, insights))        # {'AAA': 0.4, 'BBB': 0.4}
print(InsightWeighting(gross=0.8).targets(None, insights))      # about {'AAA': 0.6, 'BBB': 0.2}
```

## Risk management

`manage(ctx, targets, step)` is called every step with the current targets and returns adjusted targets; weight 0 for a held symbol liquidates it. Models are applied in the order given.

- `MaxDrawdownPerSecurity(max_drawdown=0.1, cooldown=0)`: liquidate when the loss against the average entry price reaches the limit, at the close; stay flat for `cooldown` steps.
- `TrailingStop(trail=0.1, cooldown=0)`: liquidate when the close is `trail` below the highest close since the position was first seen (shorts mirror). A close-to-close check, not an intrabar stop; use `Context.trailing_stop` for that.
- `SectorExposureCap(sectors, max_exposure)`: scale down the weights of a sector whose `sum |w|` exceeds the cap (`sectors = {"banks": ["VCB", "BID"]}`); the excess stays in cash.

## Execution

`ImmediateExecution` sends one market order per changed symbol. The others work each order through `AlgoStrategy` and the algorithms of `vietquant.backtest.algos`: `VwapExecution(horizon, profile, lookback)` (volume profile), `PovExecution(rate)` (share of the last bar's volume) and `SpreadGatedExecution(max_spread_bps, max_wait, inner)` (waits while the Corwin-Schultz spread estimate is above the limit). When a target changes while an order is still being worked, the old order is cancelled and the new one starts from the position held. `algo_options` (`max_child_qty`, `min_quantity`, `band`) is passed to the wrapper.

```python
from vietquant.backtest.framework import FrameworkStrategy, PovExecution

strategy = FrameworkStrategy(
    "momentum", "equal", execution=PovExecution(rate=0.1), algo_options={"max_child_qty": "5000"}
)
print(strategy.params["execution"])
```

## `FrameworkStrategy`

```
FrameworkStrategy(alpha, portfolio="equal", risk=None, execution="immediate", symbols=None,
                  alpha_every=1, rebalance_every=1, flat_tolerance=0.0, min_change=0.0,
                  algo_options=None)
```

Every step: expired insights are scored, the alpha runs on its schedule, targets are rebuilt every `rebalance_every` steps, risk models adjust them, and orders go out for the symbols whose adjusted target moved by more than `min_change`. Results: `scores()`, `summary()`, `active_insights()`, `targets_log()`.

**Lab / JSON form.** Each component is an instance, a name, or `{"name": ..., **params}`; `risk` is one component or a list. `strategy.params` is the JSON-safe normalised form and `FrameworkStrategy(**params)` rebuilds it:

```python
import json
from vietquant.backtest.framework import FrameworkStrategy

config = {
    "alpha": {"name": "momentum", "lookback": 20, "period": 5},
    "portfolio": {"name": "mean_variance", "risk_aversion": 5.0, "default_magnitude": 0.02},
    "risk": [{"name": "max_drawdown", "max_drawdown": 0.1}, {"name": "trailing_stop", "trail": 0.08}],
    "execution": {"name": "spread_gated", "max_spread_bps": 30, "inner": "pov"},
    "rebalance_every": 5,
}
strategy = FrameworkStrategy(**config)
assert FrameworkStrategy(**json.loads(json.dumps(strategy.params))).params == strategy.params
```

Registries for the names: `ALPHAS`, `PORTFOLIOS`, `RISKS`, `EXECUTIONS`; `spec_of(component)` gives a component's JSON form. A custom component is passed as an instance in Python.

## Sizers

A sizer answers "how many shares". `sizer.quantity(ctx, symbol, price=None, stop=None)` returns an unsigned quantity floored to the instrument's lot (0 below one lot); `sizer.order(ctx, symbol, "long" | "short", stop=None, **order)` sizes and submits (returns 0 when nothing is sent). `max_fraction` on any sizer caps the notional at that fraction of equity.

| name | class | shares |
| --- | --- | --- |
| `fixed` | `FixedSize(size)` | `size`, floored to lots. |
| `percent` | `PercentOfEquity(percent)` | `equity * percent / 100 / price`. Above 100 means leverage. |
| `all_in` | `AllIn(fraction=1.0)` | `fraction` of available cash (fees are not reserved). |
| `fixed_risk` | `FixedRisk(risk, stop_distance \| stop_pct)` | `equity * risk / (distance * multiplier)`, the distance being `abs(price - stop)` when a `stop` is given. |
| `kelly` | `KellyCapped(win_prob, payoff \| mu, variance, scale, cap)` | `min(cap, scale * f*)` of equity, with `f* = p - (1 - p) / payoff` or `mu / variance`; 0 for a non-positive edge. |
| `vol_target` | `VolatilityTarget(target, window, periods_per_year, max_leverage)` | Weight `min(max_leverage, target / vol)` of equity; `vol` is the annualised sample stdev of the last `window` returns; 0 with fewer than `window + 1` closes. |

```python
from datetime import datetime, timezone
from decimal import Decimal as D

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.sizers import FixedRisk, PercentOfEquity
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Instrument
from vietquant.data.bars import MarketData, synthetic_universe


class RiskyEntry(Strategy):
    name = "risky_entry"

    def on_bar(self, ctx):
        if ctx.is_flat("AAA") and ctx.price("AAA") is not None:
            price = ctx.price("AAA")
            FixedRisk(risk=0.005, stop_pct=0.05).order(ctx, "AAA", "long", stop=price * D("0.95"))


instruments, bars = synthetic_universe(
    ["AAA"], start=datetime(2025, 1, 1, tzinfo=timezone.utc), periods=60, seed=2
)
instruments = {"AAA": Instrument("AAA", lot_size=D(100))}
result = run_backtest(
    MarketData.from_bars(bars), instruments, RiskyEntry(), BacktestConfig(initial_cash=D(1_000_000))
)
print(result.fills[0].quantity % 100, PercentOfEquity(10).percent)
```

`sizer_from_spec("percent" | {"name": "percent", "percent": 10} | sizer)` builds one from JSON. Sizers do not reserve fees or check buying power; the engine rejects an order the account cannot take.

## Nested decision execution

`NestedStrategy(outer, algo, timeframe="1d", calendar=None, tz="UTC", carry=False, ...)` runs an outer daily strategy and an inner executor on finer bars (the Qlib nested executor).

- The engine's main bars are the **finer bars** (for example 6-hour or 30-minute bars).
- Once per day, on the first finer bar, the outer strategy runs with a context whose `history`, `bar`, `bars` and `price` read the *completed* daily bars (built from the finer bars, so nothing from today leaks). Any ordinary daily strategy works as the outer one, including a `FrameworkStrategy`.
- Each market or limit order the outer submits becomes a parent order worked by `algo` (`Twap`, `Vwap`, `Pov`, `SpreadGated` or your own object with `children(parent, view)`; names and JSON specs via `algo_from_spec`) over the **remaining finer bars of that day**. Children are ordinary engine orders. Unfinished parents are cancelled at the next day's first bar (`carry=True` keeps them).
- `nested_reports()` gives one `NestedReport` per outer order and `daily_shortfall()` per-day totals: `shortfall = side * (avg_fill - decision_price) * filled` (positive is a cost, fees apart), where the decision price is the close of the last completed daily bar; `opportunity` marks the unfilled part at the last close.

```python
from datetime import datetime, timezone
from decimal import Decimal as D

from vietquant.backtest.algos import Twap
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.nested import NestedStrategy
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import NS_PER_DAY
from vietquant.data.bars import MarketData, synthetic_universe


class DailyBuyer(Strategy):
    """Outer strategy: every day move to 30% of equity in AAA (daily bars via the nested context)."""

    name = "daily_buyer"

    def on_bar(self, ctx):
        if ctx.price("AAA") is not None:
            ctx.order_target_percent("AAA", 0.3)


quarter = NS_PER_DAY // 4  # four finer bars a day
instruments, bars = synthetic_universe(
    ["AAA"], start=datetime(2025, 1, 1, tzinfo=timezone.utc), periods=4 * 20, seed=4,
    period_ns=quarter,
)
nested = NestedStrategy(DailyBuyer(), Twap(slices=3))
result = run_backtest(
    MarketData.from_bars(bars), instruments, nested, BacktestConfig(initial_cash=D(1_000_000))
)
for day in nested.daily_shortfall()[:2]:
    print(day.day, day.orders, day.shortfall_bps)
```

On a constant-price day the inner fills equal the outer fill and the shortfall is zero; on a rising day a buy shows a positive shortfall and a sell a negative one (a gain). The `execution.detail` finer bars of [orders.md](orders.md) resolve *one* order inside a main bar; nested execution instead lets a strategy place several child orders through the day, so it needs the finer bars as the engine's main data.

## Limits / not modelled

- Insights are scored on closes at expiry; there is no path-dependent score (no intrabar excursions) and no benchmark adjustment.
- `MeanVariance` and `BlackLitterman` use per-step covariances of simple returns from `ctx.history`; bars must be synchronous across symbols (shorter histories are aligned from the end). `mu` is the insight's magnitude spread evenly over its period.
- Risk models see closing prices once per step; a stop is not an intrabar order and exits on the next bar. They do not know T+n settlement: a sale of unsettled shares stays pending in the engine.
- `FrameworkStrategy` sizes with `order_target_percent` (last close, lot-rounded) and nets the quantity of its own still-resting plain orders (a target re-issued while an order works adds nothing); with an execution algorithm a changed target cancels the working parent first.
- Nested execution trades from the second finer bar of the day (the decision uses the first bar's close); the day is the calendar date in `tz`, so set it to the exchange zone. A custom `calendar` changes how the daily bars are cut, not the decision times.
- Nothing here is a source for Vietnamese market rules; lot sizes, price bands and short-selling bans come from the instrument and the `markets` of the `BacktestConfig`.
