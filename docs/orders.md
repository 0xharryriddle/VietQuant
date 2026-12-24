# Conditional, contingent and Vietnamese order types

The bar engine, the strategy `Context`, the lab JSON configs and the runtime's simulated venue share one implementation of stop, trailing, bracket and venue-specific orders (`vietquant.backtest.orders`), so a strategy that uses them gives the same fills in a backtest and in a replay through the runtime. This page lists every type, the exact fill rules, the `Context` methods, the config keys and what is not modelled.

All prices and quantities are `Decimal`. Examples use a daily series; timestamps are bar-close times.

## Order types

| `type=` | `OrderType` | Needs | Behaviour |
|---|---|---|---|
| `"market"`, `"limit"` | `MARKET`, `LIMIT` | `limit` for limit | As before. |
| `"ato"`, `"atc"` (`moo`, `moc`) | `AT_OPEN`, `AT_CLOSE` | nothing | Auction orders, as before. |
| `"stop"` | `STOP` | `trigger` | Market order once the market trades through `trigger` *against* the order: a sell stop when `low <= trigger`, a buy stop when `high >= trigger`. |
| `"stop_limit"` | `STOP_LIMIT` | `trigger`, `limit` | A limit order at `limit` once triggered. |
| `"mit"` | `MIT` | `trigger` | Market-if-touched, the mirror of a stop: a sell triggers when `high >= trigger`, a buy when `low <= trigger`. |
| `"lit"` | `LIT` | `trigger`, `limit` | Limit-if-touched. |
| `"trailing_stop"` | `TRAILING_STOP` | `trail` | A stop whose level follows the best completed price. |
| `"trailing_stop_limit"` | `TRAILING_STOP_LIMIT` | `trail` with `limit_offset` | A trailing stop that becomes a limit `limit_offset` beyond the level. |
| `"mtl"` | `MTL` | nothing | Market-to-limit: fills at the first bar's open, the remainder rests as a limit at that fill price. On HOSE, HNX and VN30F since the KRX go-live (2025-05-05) it rests one price step past the fill, above it for a buy and below it for a sell, but never outside the day's band (`MarketRules.mtl_rest_ticks`). A ruled symbol must list `MTL` in `MarketRules.order_types` (HOSE, HNX do). |
| `"mok"`, `"mak"` | `MARKET` + `FOK` / `IOC` | nothing | Vietnamese market-or-kill and market-and-cancel orders, mapped onto fill-or-kill and immediate-or-cancel semantics. A ruled symbol must list `MOK` / `MAK` (HNX does; HOSE and UPCoM reject them with the venue's reason). |

Other order fields: `tif` accepts `"gtc"`, `"day"`, `"ioc"`, `"fok"` and `"gtd"` (good till date; `expire=` is an aware `datetime` or UTC nanoseconds, and giving `expire` alone implies GTD); `post_only=True` refuses a limit order that would take liquidity instead of filling it; `reduce_only=True` never lets an order grow or flip a position (it is capped to the position and cancelled when there is none).

`Trail(kind, offset, activation=None, limit_offset=0)` with `kind` `"price"` (absolute), `"bps"` (basis points of the running extreme) or `"ticks"` (price steps of the venue's tick ladder: on HOSE three ticks are 150 VND at 25,000 and 300 VND at 60,000). `ctx.order(trail=...)` and `ctx.trailing_stop` also take text: `"2%"` (= 200 bps), `"50bps"`, `"3 ticks"`, or a plain price offset.

## Fill rules on bars

An order, or a child released by a parent fill, is first eligible at the **next bar** of its symbol after the bar in which it was created or released.

1. **Gap rule.** If the bar's open is already beyond the trigger (sell stop: `open <= stop`; buy stop: `open >= stop`; mirrored for MIT) the triggered market order fills at the **open**, otherwise at the trigger price. The slippage model then applies and the price is clamped to `[low, high]` and snapped adversely to the tick ladder. A stop level between two price steps is rounded up for a sell and down for a buy, unless that puts it on the price it protects; it is then one step further. On HNX, where a step is 100 VND, a 3% stop of shares bought at 2,900 is 2,800.
2. **Stop-limit and LIT.** On the trigger bar the order fills only if it is marketable at the *trigger point* (the open on a gap, else the trigger): a sell fills at that point when it is at or above the limit, a buy when at or below. Otherwise it rests as an ordinary limit from the next bar (a stop-limit that gaps below its limit rests).
3. **Trailing stop.** For a sell: `level = max(previous level, highest completed high - offset)`, offset absolute, in bps of the extreme or in ticks (for a symbol with market rules, steps of the venue's tick ladder, each of the tick in force where it is taken: 3 ticks below 50,100 on HOSE is 49,900), rounded to a price step as in rule 1. Only completed bars are used and the level is checked against the next bar with the gap rule, so the trigger bar's own high never lifts the level it is checked against. The extreme starts at the last close known when the stop was created (or at the parent's fill price for a bracket child, folding in the release bar's high). With `activation`, trailing starts once a completed bar's high (a buy: low) reaches it. `execution.trail_update = "intrabar"` also ratchets with the current bar's high after the first check.
4. **Intrabar policy** (`execution.intrabar`) decides which of several linked exits (a bracket's stop and target) acts first when more than one could act in one bar:

   | Policy | Rule |
   |---|---|
   | `pessimistic` (default) | The outcome worse for the position, the stop, unless the open already crossed the target, in which case the target fills at the open. |
   | `ohlc` | Walk open, high, low, close. |
   | `olhc` | Walk open, low, high, close. |
   | `nearest` | Visit the extreme nearer to the open first (ties go to the high), then the other. |

   A level the open already crossed always acts first, at the open. Unlinked orders do not interact, so the policy matters only inside OCO/OUO groups.
5. **Contingency.** OCO cancels the siblings when any member fills, even partially. OUO reduces each sibling by the filled quantity and cancels it at zero. An OTO child (every bracket exit) is *held* until its parent is fully filled, then released sized to the parent's filled quantity; `release="on_partial"` sizes children to the filled quantity after every parent fill. A parent that ends partly filled releases its children for the filled quantity; one that ends unfilled (cancelled, rejected, expired) cancels them. Exit children are reduce-only: they never exceed the position. With the default `on_fill` policy a partial entry can remain unprotected while the parent works. The bar backtest warns with the largest such partial quantity. With `on_partial`, the first reduce-only exit fill cancels the remaining entry so that an exit cannot leave a working entry to reopen the trade.
6. **Amendments.** `ctx.modify` re-checks the venue's lot and tick rules at once and its band and cap check again at the next bar. The amended order loses its queue priority (it runs after every order already working) and acts from the next bar.
7. **GTD.** A GTD order trades in every bar that closes at or before `expire`, and ends `EXPIRED` at the first bar after it; the order history is stamped with the exact expiry timestamp.
8. **DAY.** On daily bars a DAY order lives for one bar: it ends `EXPIRED` (`day order expired`) after the first bar in which it is eligible, whether or not its symbol has a bar there. On intraday bars it lives for one trading day of its own venue, and bars of other symbols never end it. For a symbol with venue sessions (market rules whose calendar has sessions) that day is the venue-local date the order was sent or released on. It is the next trading day when the order was sent on a closed day or after the day's last session in which it trades: opening auction, continuous and closing auction, plus post-close for PLO. The order trades in every bar of its symbol inside that day and ends `EXPIRED` with the bar that closes the session. If its symbol has no bar then, it ends at the first later bar, and the history is stamped with the session end. A symbol that prints rarely keeps the order to the close, and no DAY order carries into the next day. For a symbol without sessions (no market rules, or an always-open calendar) the day is the venue-local date (UTC without rules) of the first bar of its symbol in which the order could trade, and the order ends at the next local midnight. A partly filled DAY order keeps its remainder working until then. IOC and FOK lapse after the first eligible bar on any bars. The runtime's bar path applies the same rules.

## Vietnamese realities

HOSE and HNX have no exchange-resident stop, so a conditional order the venue does not list in `MarketRules.order_types` is **emulated** client-side (`execution.emulate_conditional`, default `true`): the engine holds it (`EMULATED`), triggers it locally, and **releases** (`RELEASED`) the venue's native order: a limit order at the limit price for limit-type orders, a market-to-limit order where the venue lists `MTL`, else a market order. `execution.stop_latency_bars` (default 0) delays the release: a stop triggered on bar *t* fills at the open of bar *t* + *N*. With `emulate_conditional` false such an order is rejected with `order type 'STOP' is not supported by vn.hose`. Symbols without market rules are native: nothing is emulated.

- **Price band.** The trigger and the limit price are checked once, at the first bar the order could trade, against the day's band: `trigger price 27000 is outside the daily band [23250, 26750]` or `price ... is outside the daily band ...`; the order is `REJECTED` with that reason.
- **T+n settlement.** A triggered sell of shares that are not yet settled **stays pending** (it is not rejected) until they are sellable, then fills as a market-type order at that bar's open, partly if only part is settled. The run's `warnings` report how many exit/conditional orders waited. The same holds for reduce-only orders and bracket children.
- **Locks.** A bar locked at the floor (all four prices equal and at the floor) fills no sells, at the ceiling no buys. The trigger is still recorded; the order waits and fills when the lock lifts.
- **Fills at the limit.** On a bar that touched the ceiling but was not locked there, a buy at the ceiling fills, and so does a sell at the floor of a bar that touched it. On the exchange such an order waits behind a queue that bars do not show, so these fills are optimistic. They are not changed; the run counts them per symbol in one warning (`1 fill(s) at the day's price limit (AAA: 1)`). `max_participation` caps their size.
- **Corporate actions.** A share-changing ex-date cancels resting limit and conditional orders (their prices are stale), as it already did for limit orders.

## Strategy API

```python
from decimal import Decimal as D
import vietquant as vq

class Breakout(vq.Strategy):
    name = "breakout"

    def __init__(self) -> None:
        super().__init__()
        self.done = False

    def on_bar(self, ctx: vq.Context) -> None:
        if self.done or ctx.price("AAA") is None:
            return
        price = ctx.price("AAA")
        # entry at market, protective stop 3% below, take-profit 5% above, flat after 20 bars
        ids = ctx.bracket(
            "AAA", D(100),
            stop=price * D("0.97"), target=price * D("1.05"), time_stop_bars=20,
        )
        print(ids)  # Bracket(entry=1, stop=2, target=3, trail=None, time_stop=4)
        self.done = True
```

| Method | Meaning |
|---|---|
| `ctx.order(symbol, qty, *, limit, tif, tag, type, trigger, trail, expire, post_only, reduce_only)` | The general order. `type` is inferred from `limit` / `trigger` / `trail` when omitted. Returns the id (0 if the quantity rounds to nothing). |
| `ctx.stop(symbol, qty, trigger, *, limit=None, tif, tag, expire, reduce_only=False)` | A stop (stop-limit with `limit`). A buy stop above the market is a breakout entry; pass `reduce_only=True` for a protective exit. |
| `ctx.trailing_stop(symbol, qty, trail, *, activation=None, limit_offset=None, tif, tag, expire, reduce_only=False)` | A trailing stop or trailing stop-limit. |
| `ctx.bracket(symbol, qty, *, entry=None, stop=None, target=None, trail=None, time_stop_bars=None, tif, tag, release="on_fill", exit_group="ouo")` | An entry (market, or limit at `entry`) with reduce-only exits released on its fill. `stop` and `target` are absolute prices (a long needs `stop < entry < target`; `ValueError` otherwise), `trail` a trailing stop, `time_stop_bars` a market exit that many bars after the entry fills. `exit_group` is `"ouo"` (partial fills reduce the other exits) or `"oco"`. Returns `Bracket(entry, stop, target, trail, time_stop)`; absent legs are `None`; `.ids` lists the placed ones. |
| `ctx.exit_after(symbol, qty, bars, *, tag="")` | A reduce-only market order that trades `bars` bars later (the time stop used by brackets). |
| `ctx.oco(*ids)`, `ctx.ouo(*ids)` | Link open orders into an OCO / OUO group; returns the group id. |
| `ctx.priced(symbol)` | The instrument on the tick ladder and lot in force on the bar's date: `tick_at(price)`, `shift_price(price, ticks)`, `round_price(price, side)`. Without market rules it is the instrument itself. |
| `ctx.modify(order_id, *, price=None, quantity=None, trigger=None)` | Amend an open order (`quantity` is the new total). `False` if refused; the reason is in the order history. |
| `ctx.order_target_risk(symbol, risk_fraction, stop_distance)` | Move to the position that loses `risk_fraction` of equity if the price moves `stop_distance` (price units per share) against it; a negative fraction goes short. |
| `ctx.order_exclusive(symbol, target, **order_kwargs)` | Cancel every open order of the symbol and move to the signed `target` position (backtesting.py's exclusive orders). |

Orders created inside `on_fill` (for example to protect a fill) follow the same eligibility rule. A tiny worked example with a trailing stop and its running level:

```python
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import vietquant as vq
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.core.domain import Bar, Instrument, to_ns

rows = [(100, 101, 99, 100), (100, 102, 99, 101), (101, 105, 100, 104),
        (104, 108, 103.5, 107), (107, 107.5, 105, 106)]
t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
bars = [Bar("A", to_ns(t0 + timedelta(days=i + 1)), *(D(str(x)) for x in row), D(10**6))
        for i, row in enumerate(rows)]

class Trail2(vq.Strategy):
    name = "trail2"

    def __init__(self) -> None:
        super().__init__()
        self.i = -1

    def on_start(self, ctx):
        self.i = -1

    def on_bar(self, ctx):
        self.i += 1
        if self.i == 0:
            ctx.order("A", D(10))
        elif self.i == 1:
            ctx.trailing_stop("A", D(-10), D(2), reduce_only=True)

result = run_backtest(vq.MarketData.from_bars(bars), {"A": Instrument("A")}, Trail2(),
                      BacktestConfig(initial_cash=D(100_000)))
print([(f.side.value, f.price) for f in result.fills])  # [('buy', Decimal('100')), ('sell', Decimal('106'))]
```

The highest completed high before the last bar is 108, so the level is 108 - 2 = 106 and the open (107) is above it: the stop fills at 106.

## Order records and tables

`BacktestResult.orders` holds one `OrderRecord` per order: `order` (with `trigger_price`, `trail`, `post_only`, `reduce_only`, `expire_ts_ns`, `contingency`), `status`, `filled_quantity`, `avg_price`, `reason`, `history` (every state transition as an `OrderUpdate(order_id, status, ts_ns, filled_quantity, reason)`), `emulated` and `level` (the last trailing level). States beyond the classic ones: `EMULATED`, `HELD` (a child waiting for its parent), `TRIGGERED`, `RELEASED`. Every reject or cancel carries its reason (`reduce-only order cancelled: no position to reduce`, `OCO sibling 2 filled`, `parent 1 rejected before any fill`, `gtd order expired at 1735862400000000000`, the venue's band message, ...).

`result.to_dict()["orders"]` keeps the historical keys exactly for plain orders; orders that use any of the new features add `trigger_price`, `trail`, `level`, `post_only`, `reduce_only`, `expire_ts_ns`, `contingency`, `emulated` and `history`. `result_tables(...)["orders"]` always has the columns `trigger_price`, `trail_kind`, `trail_offset`, `trail_activation`, `level`, `post_only`, `reduce_only`, `expire`, `group_id`, `parent_id`, `contingency`, `emulated` and `history` (`"<time> <status>: <reason> | ..."`).

## Lab JSON

```json
{
  "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 5}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
  "execution": {"intrabar": "pessimistic", "emulate_conditional": true, "stop_latency_bars": 0},
  "exits": {"stop_loss_pct": "0.03", "take_profit_pct": "0.05", "time_stop_bars": 20}
}
```

`execution` adds `intrabar` (`pessimistic` | `ohlc` | `olhc` | `nearest`), `emulate_conditional` (boolean), `stop_latency_bars` (integer 0-1000) and `trail_update` (`completed` | `intrabar`). `exits` wraps **any** configured strategy: every fill that increases the position gets reduce-only exits for the added quantity, linked as an OUO group, exactly as a hand-written `ctx.stop` / `ctx.order(limit=...)` / `ctx.ouo` in `on_fill` would, and exits still open when the position returns to zero are cancelled. The keys are fractions of the entry fill price:

| Key | Meaning |
|---|---|
| `stop_loss_pct` | Stop at `price * (1 - pct)` (a short: `1 + pct`); in (0, 1). |
| `take_profit_pct` | Limit exit at `price * (1 + pct)`; positive. |
| `trailing_pct` | Trailing stop of `pct` of the running extreme; in (0, 1). |
| `trailing_activation_pct` | Trailing starts once price is `pct` in profit; needs `trailing_pct`. |
| `time_stop_bars` | Market exit that many bars after the entry fill; positive integer. |
| `breakeven_after_pct` | Moves the stop to the entry price once the close is `pct` in profit; needs `stop_loss_pct`. |

At least one of `stop_loss_pct`, `take_profit_pct`, `trailing_pct`, `time_stop_bars` is required. Unknown keys and bad values raise `LabConfigError` (for example `exits: stop_loss_pct must be in (0, 1)`). The `exits` block also applies inside parameter sweeps and regime-gated runs. The strategy's `params` in the result report the block under `exits`.

## Runtime

The runtime's simulated venue (`SimulatedVenue`, and the paper venue) runs the same bar logic for instruments fed by bars, so an engine/runtime parity run of a strategy that uses stops, brackets and trailing stops gives identical fills, fees and equity (`tests/test_orders_parity.py`, including HOSE settlement waits and a floor-locked bar). A `BarStrategyAdapter` supports every `Context` order method above.

Event strategies send the types by name through `Strategy.submit(instrument, side, qty, order_type, price, tif, *, spec=OrderSpec(...))` with `order_type` `"STOP"`, `"STOP_LIMIT"`, `"MIT"`, `"LIT"`, `"TRAILING_STOP"`, `"TRAILING_STOP_LIMIT"`, `"MTL"`, `"MOK"`, `"MAK"`, and `Strategy.modify(client_order_id, price=, quantity=, trigger=)`. [`OrderSpec`](#order-records-and-tables) carries `trigger_price`, `trail`, `post_only`, `reduce_only`, `expire_ts_ns` (with `tif="gtd"`) and `contingency`; `host.link_orders(...)` builds OCO / OUO groups.

**Tick feeds.** Triggers are judged against a reference price on every trade, quote or book event (`venue.trigger_source`: `last`, the default, falling back to the quote mid; `bid_ask`: a sell uses the bid, a buy the ask; `mid`). A triggered stop becomes a market order, a stop-limit a limit order, an MTL order takes the best opposing level and turns the remainder into a limit at that price. Where the venue sets the limit one step further (HOSE, HNX and VN30F since 2025-05-05), the limit first takes what is offered at that step and then rests there. A trailing stop tracks the running extreme of the reference price. GTD orders expire on a clock alarm at their expiry; post-only orders that would cross on arrival are rejected.

**OMS states.** `OrderState` adds `EMULATED`, `TRIGGERED`, `RELEASED` and `PENDING_UPDATE`. A working order may move among `ACCEPTED`, `EMULATED`, `TRIGGERED`, `RELEASED`, `PENDING_UPDATE` and into any terminal state; an amendment is reported as `PENDING_UPDATE` and then the working state again, and the OMS takes the new price, quantity and trigger from the venue's report. `OrderEvent.trigger_price` carries the trigger.

**Risk checks.** The risk engine rejects a conditional order without its trigger / limit / trail, a `gtd` order without an expiry, a trigger outside the instrument's floor and ceiling or the daily band, and a conditional type the market lacks when `risk.emulate_conditional` is false (default true: accepted and emulated). Reduce-only orders and bracket children skip the settled-quantity, short-sale and position-limit checks (the venue enforces them at fill time); a modify is re-checked with the new values. A broker that does not enforce reduce-only itself (`ProviderInfo.reduce_only` false) would let such an order open a position, so there a reduce-only order larger than the position it closes, less the working reduce-only orders of its side, is refused ([live trading](live.md#risk-engine-and-kill-switch)). Node config: `venue` accepts `intrabar`, `trail_update`, `stop_latency_bars`, `emulate_conditional` and `trigger_source`; `risk` accepts `emulate_conditional`.

## Fill models

A resting limit order fills according to `BacktestConfig.fill` (lab: `execution.fill`), a `TouchFill`. The default is the historical rule, `touch`, so results do not change unless you ask.

| `policy` | A buy limit `L` fills when | Price |
|---|---|---|
| `touch` (default) | `low <= L` | `open` as a taker if `open <= L`, else `L` as a maker |
| `through` | the bar traded `through_ticks` ticks (default 1) below `L`: `low <= L - through_ticks * tick` | `open` (taker) if the open is already that far through, else `L` (maker) |
| `prob` | `low <= L`, then with probability `p` | same as `touch`; a marketable open always fills |
| `queue` | volume traded at or through `L` exceeds the estimated queue ahead | `L` (maker), partial |

Sells mirror. `prob` draws one number from `(seed, order id, bar timestamp)`, so a run is reproducible and the outcome does not depend on other orders or the processing order. `through` counts steps of the venue's tick ladder when the symbol has market rules and of `instrument.tick_size` otherwise; `tick=` (a function of price) overrides both.

`queue` is a volume-at-price estimate, not an observed queue. A `VolumeProfile` spreads each bar's volume over the tick levels of `[low, high]` (`uniform`, `triangular` around the typical price, or `path`, which walks open, low, high, close for an up bar and open, high, low, close for a down bar); the parts sum to the bar volume exactly. The levels are those of the venue's ladder when the symbol has market rules. When a bar first reaches the order's level, the queue ahead is `queue_ratio` times the volume at that level (or the absolute `queue_ahead`). Volume at the level consumes the queue; the order fills with the volume strictly through its level plus what is left at the level after the queue, at most `perc` of it per bar. Queue progress is kept per order, so a resting order accumulates it over bars.

```python
from decimal import Decimal as D

from vietquant.backtest.execution import BarExecutionModel, TouchFill
from vietquant.core.domain import Bar, Instrument, Order, OrderType, Side

inst = Instrument("A", tick_size=D(1))
bar = Bar("A", 1, D(105), D(105), D(101), D(103), D(500))  # five levels, 100 shares each
buy = Order(1, "A", Side.BUY, D(1000), OrderType.LIMIT, D(103))

for fill in (TouchFill("touch"), TouchFill("through"), TouchFill("queue")):
    got = BarExecutionModel(fill=fill).execute(buy, D(1000), bar, inst)
    print(fill.policy, got.quantity, got.price)
# touch 1000 103 / through 1000 103 / queue 200 103 (the 100 at 103 is queued ahead; 101-102 trade through)
```

`type_participation` (lab: `execution.type_participation`) caps the filled quantity per order type as a fraction of bar volume, overriding `max_participation` for that type: `{"market": "0.1", "limit": "0.25"}`. The cap is shared by all fills of a symbol in the bar.

**Zero-volume bars.** A bar with volume 0 is a halted or suspended ticker that a vendor carries forward, so it fills nothing: orders wait for a traded bar, IOC and FOK orders lapse, and so do day orders on daily bars (on intraday bars a day order waits until its trading day ends). The rule applies only to an instrument that has shown positive volume in the data seen so far, because `Bar` cannot tell "no volume data" from "zero volume": an instrument whose bars never showed volume (a CSV without a volume column, bars built without one) keeps filling, as in earlier versions. Both cases are reported, never silent: `BacktestResult.zero_volume_refused` counts the refused fill attempts per symbol (an order that waits through three halted bars counts three) and `BacktestResult.volume_unknown` lists the symbols filled without volume data; `warnings` carries one line for each case that names the symbols and `fill_zero_volume`; `lab.summarize` adds a `zero_volume` entry and the node summary a `zero_volume` entry (the runtime venue also logs one `warning` event per case and run). `BacktestConfig(fill_zero_volume=True)` (lab: `execution.fill_zero_volume`, runtime venue: `venue.fill_zero_volume`) fills zero-volume bars of every instrument and silences both reports. `docs/data.md` flags such bars as a data issue.

Lab JSON:

```json
"execution": {
  "fill": {"policy": "queue", "queue_ratio": "0.5", "perc": "0.8", "profile": "path"},
  "type_participation": {"market": "0.1", "limit": "0.25"}
}
```

`fill` keys: `policy`, `p`, `seed`, `through_ticks`, `queue_ratio`, `queue_ahead`, `perc`, `profile` (a shape name or `{"shape": ..., "max_levels": ...}`).

Limits: the queue estimate uses only bar volume, so it ignores cancellations, hidden size and order flow; auction orders (ATO/ATC) and market orders never use these policies. A policy object keeps per-order state: use a fresh one per run.

## Slippage and impact

Market-type orders (market, ATO, ATC, MTL and the market orders that stops release) fill at a reference price (the open, or the close for ATC) moved against the order by the slippage model, then clamped to `[low, high]` and snapped adversely to the tick grid. Limit orders never slip. `slippage.model` in the lab and `BacktestConfig.slippage` take:

| Model | Parameters | Price |
|---|---|---|
| `none` | | reference |
| `fixed_bps` | `bps` | `ref * (1 +/- bps/10000)` |
| `sqrt_impact` | `coefficient` | `ref * (1 +/- c * sigma * sqrt(q/V))`, sigma the bar's Parkinson volatility |
| `fixed_spread` | `spread`, `spread_bps` | `ref +/- half the spread` (zipline `FixedSlippage`) |
| `volume_share` | `volume_limit` 0.025, `price_impact` 0.1 | `ref * (1 +/- price_impact * min(q/V, volume_limit)^2)` (zipline `VolumeShareSlippage`) |
| `almgren_chriss` | `gamma`, `eta`, `alpha`, `beta`, `delta`, `shares_out`, `impact_time`, `sigma`, `permanent_fraction`, `noise_bps`, `seed` | see below (LEAN's `MarketImpactSlippageModel`) |
| `transient` | `kappa`, `resilience`, `unit_ns` | Obizhaeva-Wang impact with exponential decay, carried across bars |

`q` is the order quantity, `V` the bar volume; participation is capped at 1 (a zero-volume bar counts as 1). `volume_share` only prices; add `max_participation` to cap the size like zipline's `volume_limit` does.

**Almgren-Chriss** (Almgren, Thum, Hauptmann and Li, 2005), deterministic when `noise_bps` is 0:

```
temporary = eta   * sigma * (q / (V * impact_time)) ** beta
permanent = gamma * sigma * (q / V) ** alpha * (shares_out / V) ** delta
price     = ref * (1 +/- (temporary + permanent_fraction * permanent + noise))
```

The defaults are the paper's US large-cap fit (gamma 0.314, eta 0.142, alpha 1, beta 0.6, delta 0.25, permanent_fraction 1/2): they are **not** calibrated to Vietnam; run `vietquant calibrate impact` on your own fills first. `sigma` defaults to the fill bar's Parkinson volatility; `shares_out=None` drops the turnover factor. The permanent part is paid on that fill only.

**Transient impact.** A fill of `x` shares in a bar of volume `V` displaces the price by `kappa * min(x / V, 1)`; the displacement decays as `exp(-resilience * dt)` (`dt` in `unit_ns`, default one day) between the bars the symbol trades in. A fill pays `ref * (1 + D + side * kappa * share / 2)`: the displacement `D` left by earlier trades (signed, so a buy after a sell can fill better than the reference) plus the half-impact of a block of this size. `resilience = 0` is permanent impact (displacement accumulates), a very large one is purely temporary impact. The bar engines isolate the built-in impact state per run or simulated venue. A refused fill or an all-or-none basket preview does not move the next quote. Calling `adjust()` directly does change state; use `reset()` between independent simulations. Custom cost and slippage models remain the caller's responsibility. The Python bar backtest uses a local 28-digit, half-even Decimal context including strategy callbacks. This does not set a process-wide numerical policy.

```python
from decimal import Decimal as D

from vietquant.backtest.execution import TransientImpact, VolumeShareSlippage
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, Side

inst = Instrument("A", tick_size=D("0.0001"))
day = lambda n: Bar("A", n * NS_PER_DAY, D(100), D(200), D(50), D(100), D(10_000))

model = TransientImpact(kappa=D("0.1"), resilience=D("0.6931"))  # half-life one day
print(model.adjust(inst, Side.BUY, D(100), D(100), day(1)))  # 100.0500: half of 0.1 * 1%
print(model.adjust(inst, Side.BUY, D(100), D(100), day(2)))  # 100.1001: 0.05% left over + 0.05% (one tick of rounding from exp)

print(VolumeShareSlippage().adjust(inst, Side.BUY, D(200), D(100), day(1)))  # 100.0040
```

`BacktestConfig.slip_types` (lab: `execution.slip_types`) lists the order types the model touches, from `market`, `at_open`, `at_close`, `mtl` (default all); the others fill at the reference price. `BacktestConfig.auction_bps` (lab: `execution.auction_bps`) adds an adverse auction-imbalance term to ATO and ATC fills on top of the model: a placeholder for the real imbalance, which bars do not carry.

Calibration: `vietquant calibrate impact --fills fills.csv --bars bars.csv [--model sqrt_impact|almgren_chriss] [--reference open|prev_close] [--shares-out N] [--json]` joins a run's fills (the `fills` table export, or JSON) to the bars they traded in and fits by least squares the realised slippage `side * (price / reference - 1)` against `sigma * sqrt(q/V)` (`coefficient`) or against the two Almgren-Chriss terms (`eta`, `gamma`, and `beta` over a grid). The output includes standard errors, r-squared and a `slippage` object to paste into the config. The fit is consistent when the fills follow the model plus zero-mean noise (tested on synthetic fills); real fills also carry tick rounding, band clamps and the spread, so read the standard errors. In Python: `vietquant.backtest.calibrate.calibrate_impact(fills, bars, model=...)`.

Limits: all models price from the bar's own volume and range; none sees the book. Impact from your own trades is not fed back into the data the strategy sees. Defaults are not Vietnam-calibrated.

## Execution algorithms

`vietquant.backtest.algos.AlgoStrategy` wraps any bar-engine strategy (no change to the strategy). An order the strategy submits through `ctx.order` (a plain market or limit order) becomes a **parent**: the wrapper returns a negative parent id and works it as **child** orders over the following bars. Children are ordinary day orders, so venue rules, costs, slippage and `max_participation` still apply; the strategy's `on_fill` receives the children's fills under the parent id. Children sent while bar `t` is processed trade in bar `t + 1` or later. On daily bars an unfilled child lapses after its bar. On intraday bars it keeps working until its trading day ends (rule 8 above), and its unfilled quantity counts as open, so later slices do not send it again.

| Algorithm | Behaviour |
|---|---|
| `Twap(slices, every=1)` | `slices` equal slices in lots (the first `L mod n` carry one extra lot); a slice that did not fill is carried into the next, and what remains after the last keeps being sent. |
| `Vwap(profile, horizon, period, lookback)` | cumulative target `Q * cumulative profile`; `profile` is a list of weights or `"historical"` (mean volume at the same phase `period` bars earlier, `lookback` times). |
| `Pov(rate, max_slice)` | each bar sends `rate * volume of the bar that just closed`; finishes in `ceil(Q / (rate V))` bars on constant volume. |
| `Iceberg(display, refresh, offset_ticks, reprice)` | one resting limit child of `display` shares at a time at the parent's limit (else the close shifted passively by `offset_ticks` steps of the venue's tick ladder); `refresh` bars between displays. |
| `SpreadGated(inner, max_spread_bps, max_wait, estimator)` | runs `inner` only while the estimated spread is within the limit; default estimate is Corwin-Schultz from the last two bars. |

`AlgoStrategy(inner, algo=None, by_tag=None, min_quantity=0, max_child_qty=None, rules=None, band=None)`: `algo` handles every market or limit order of at least `min_quantity`; `by_tag` maps an order tag to an algorithm; other orders pass through. Child types are `market`, `at_open`, `at_close` (`child_type`; auctions are never used unless asked) or `limit` (Iceberg). Vietnam: children are lot multiples (100 on HOSE), `max_child_qty` caps one child order (HOSE's per-order cap, check your rulebook), and `rules` (a `MarketRules`, a `Rulebook` or a mapping from symbol to either, for example `{"HPG": get_rulebook("vn.hose")}`) pauses slicing while the bar is locked against the parent's side: all four prices equal at the ceiling (buys) or floor (sells) of the day's band, computed as the engine does (`rules.limits(previous close)` of the rule version in force on the bar's venue date, tick-rounded; the wide first-day band is not applied). Symbols without rules are never locked; `band` (a fraction) is an explicit numeric override. A skipped slice is caught up by the next bar's cumulative target.

```python
from decimal import Decimal as D

from vietquant.backtest.algos import AlgoStrategy, Pov
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData


class BuyOnce(Strategy):
    name = "buy_once"

    def on_bar(self, ctx: Context) -> None:
        if ctx.ts_ns == NS_PER_DAY:
            ctx.order("A", D(3500))  # 3,500 shares, worked at 10% of volume


bars = [
    Bar("A", (i + 1) * NS_PER_DAY, D(100 + i), D(101 + i), D(99 + i), D(100 + i), D(10_000))
    for i in range(8)
]
algo = AlgoStrategy(BuyOnce(), Pov(D("0.1")))
config = BacktestConfig(initial_cash=D(10_000_000), max_participation=D("0.1"))
result = run_backtest(MarketData.from_bars(bars), {"A": Instrument("A", lot_size=D(100))}, algo, config)
print([f.quantity for f in result.fills])  # [1000, 1000, 1000, 500]: ceil(3500 / 1000) = 4 bars
report = algo.reports()[0]
print(report.status, report.avg_price, report.shortfall)
```

`algo.reports()` returns one `ParentReport` per parent: filled quantity, average price, status (`done`, `working`, `cancelled`, `unfilled`), the **implementation shortfall** against the decision price (the last close when the parent was submitted: `side * (avg fill - decision) * filled`, in cash, and in bps), the opportunity cost of the unfilled remainder marked at the last close, the children's fees and child ids. Cancelling a parent (`ctx.cancel(parent_id)`) cancels its open children.

Limits: POV's slice is a forecast (the previous bar's volume), so on varying volume a child can exceed `rate` of the bar it trades in; set `max_participation` to `rate` for a hard cap. The historical VWAP profile is fixed when the parent arrives. Spread gating on bars uses an estimate, not a quote. The wrapper has no runtime-venue counterpart yet (the runtime keeps its `twap_executor`). The wrapper hands its inner strategy a context over its own order channel (`Context.with_sink`), so it composes with schedules and other wrappers.

## Intrabar detail

With finer bars supplied for a symbol (`BacktestConfig.detail = IntrabarData(fine_bars)`; lab: `execution.detail`), strategies still run on the main bars but orders that are eligible in a main bar are resolved by walking that bar's finer bars in time order (freqtrade's `timeframe_detail`). Stops, take-profits and limits then fill at the sub-bar in which they are first reached, with the gap rule applied per sub-bar, so the order of events inside the bar comes from data instead of an `intrabar` policy. The result stays causal: the strategy sees only completed main bars, and a main bar's finer bars are exactly those that closed inside it. Fill timestamps are the sub-bar's close. A symbol without finer bars is resolved on its main bars.

Lab JSON: `"detail": {"bars": <a data spec, as for "data", holding the finer bars>}` at the top level or inside `execution`. The lab checks the finer bars against the main bars (`IntrabarData.validate`) and refuses a run whose bars disagree.

`IntrabarData(bars)` holds the finer bars; `steps(main, previous)` gives the sub-bar steps of a main bar; `validate(main_bars, tolerance=...)` lists disagreements between each main bar and the finer bars inside it (open of the first, close of the last, high, low, summed volume). With one finer bar equal to each main bar the run equals the run without detail.

Limits: main and finer bars must come from the same adjusted source; the engine does not rebuild main bars from the detail. Resolution is only as good as the finer bars (a stop between two 5-minute bars' extremes is still unknown). The participation cap and the volume it uses are applied per sub-bar. A DAY order works through every sub-bar of its first eligible main bar on daily main bars; on intraday main bars its trading day is checked at main bars.

## Order boards, hedging, venue faults and baskets

Everything in this section is opt-in and identical in the bar engine and the runtime simulated venue (`tests/test_boards_parity.py` pins it); with nothing configured a run is exactly as before. The shared logic lives in `vietquant.backtest.boards`.

```python
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

from vietquant import markets
from vietquant.backtest.boards import BlockFill, Boards, NegotiatedBoard, OddLotBoard, PloBoard
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData


class Demo(Strategy):
    name = "demo"

    def on_bar(self, ctx):
        if ctx.now.date() == date(2026, 11, 9):
            ctx.order("AAA", D(200), type="plo")  # HNX post-close order
            ctx.order("AAA", D(50), limit=D(10_000))  # odd lot -> odd-lot board
            ctx.order("AAA", D(5_000), limit=D(10_050), type="negotiated")  # put-through


rows = [(10_000, 10_000, 10_000, 10_000), (10_000, 10_200, 9_900, 10_100)]
bars = [
    Bar("AAA", to_ns(datetime(2026, 11, 9 + i, tzinfo=UTC)), *map(D, row), D(1_000_000))
    for i, row in enumerate(rows)
]
boards = Boards(
    plo=PloBoard(),
    negotiated=NegotiatedBoard(block=BlockFill(discount_bps=D(20), cap_adv=D("0.05"))),
    odd_lot=OddLotBoard(discount_bps=D(10), participation=D("0.01")),
)
result = run_backtest(
    MarketData.from_bars(bars),
    {"AAA": Instrument("AAA", currency="VND", tick_size=D(1), lot_size=D(1))},
    Demo(),
    BacktestConfig(
        initial_cash=D(10**9),
        base_currency="VND",
        markets={"AAA": markets.get_market("vn.hnx")},  # HNX shares traded until 2026-12-23
        boards=boards,
    ),
)
print([(f.quantity, f.price) for f in result.fills])
# [(Decimal('200'), Decimal('10100')), (Decimal('50'), Decimal('10000')), (Decimal('5000'), Decimal('10050'))]
```

### HNX PLO (post-close limit order)

`OrderType.PLO` (`ctx.order(symbol, qty, type="plo")`) is a priceless order for HNX board lots. It is first eligible at the next bar like any order and fills only in the post-close session (intraday bars) or on the day's bar (daily bars), at the day's closing price (the last tradable close of the day), with no slippage and the board's fee and tax. Only a venue whose profile lists `PLO` accepts it (HNX, up to its last share session on 2026-12-23: `markets.get_rulebook("vn.hnx")` refuses every order from 2026-12-24; HOSE and UPCoM reject it as an unsupported type); the board must be on (`Boards(plo=PloBoard(participation=None))`), board lots only. `participation` caps a bar's PLO fills at that fraction of the bar's volume. A day that closed locked at the ceiling gives buys no counter-order (floor: sells). On the venue a PLO order is a day order: give it `tif="day"` to reproduce the 15:00 cancellation. Sources: SSI trading rules (retrieved 2026-11) and Vietnam Exchange Decision 22/QD-HDTV (2025-04-18), annex III 2.1: after-hours matching 14:45-14:55 periodic then 14:55-15:00 continuous, "limit order without price", round lots only, not entered when there was no round-lot match. The real session allocates the closing price pro rata among entered orders; the simulation fills against `participation` of the bar's volume instead. The runtime risk engine (`check_sessions`) accepts PLO only in the post-close session. Lab: `execution.plo` (`true` or `{"participation": "0.5"}`).

### Negotiated (put-through) orders

`OrderType.NEGOTIATED` (`type="negotiated"`, `limit=` the agreed price, not rounded to the board's tick) trades off the board. Rules, from `vietquant.markets.vn`: minimum size HOSE 20,000, HNX 5,000 shares, UPCoM no minimum (`NEGOTIATED_MIN_QUANTITY`, override with `NegotiatedBoard(min_quantity={"vn.hose": D(100)})`); a price inside the day's band quoted in 1 VND steps (`NegotiatedBoard.tick`); refused on a stock's first listing day and on its first day back after a 25+ day suspension; the same commission and sale tax as a board trade; no effect on the board: it does not use `max_participation`, does not lock, and does not set the closing price. The counterparty is a `BlockFill(discount_bps, cap_adv)`: it wants `discount_bps` of the bar's open as compensation, so a buy fills only if its price is at least `open * (1 + discount)` and a sell only if it is at most `open * (1 - discount)`; the fill is at the agreed price for at most `cap_adv` times the bar's volume (daily bars: that day's volume stands in for the average daily volume; the remainder rests). An order of the wrong size, outside the band or on a listing day is rejected with the reason when it first meets a bar. Lab: `execution.negotiated` (`{"min_quantity": {"vn.hose": 30000}, "discount_bps": "40", "cap_adv": "0.02", "tick": "1"}`).

### Odd-lot board

With `Boards(odd_lot=OddLotBoard(discount_bps, participation))`, a limit order below the board lot on a venue that allows odd lots goes to a separate board with its own liquidity: the board's tape is shifted against the order by `discount_bps` (buys see higher prices, sells lower, snapped to the venue's tick ladder against the order) and fills never pass the order's limit; `participation` caps the odd lots of a bar at that fraction of the bar's volume, separately from `max_participation`. Odd lots are limit orders only (Decision 22/QD-HDTV art. 32): a market, ATO or ATC order below the lot is rejected. A venue without odd lots (`odd_lot_allowed=False`) rejects them as before ("below one lot"). The runtime tick path does not model the odd-lot board (it matches against the shown book as before). Lab: `execution.odd_lot` (`{"discount_bps": "25", "participation": "0.01"}`).

### Hedging OMS

`BacktestConfig(oms="hedging")` (lab `account.oms`; default `"netting"`) keeps a long and a short leg per symbol, as MetaTrader's hedging accounts and futures brokers with separate long/short positions do. A plain buy adds to the long leg and a plain sell to the short leg; a `reduce_only` sell closes the long leg and a `reduce_only` buy the short leg, never more than the leg holds. Leverage checks, margin (`margin` policy items, one per leg) and `gross_exposure` use both legs; the cash and equity ledger stays the netted one (equity is the same either way). `ctx.legs(symbol)` returns `(long, short)`; `BacktestResult.hedge_legs` lists the legs left at the end. Expiry, delisting and rolls close every leg (a roll closes each leg with a reduce-only order and reopens it on the next contract). A plain sell on a venue that forbids shorts is rejected: close longs with `reduce_only`. Target helpers (`order_target_quantity` / `_value` / `_percent` / `_risk`, `rebalance`, `order_exclusive`) change the *net* position: under hedging they first close the opposite leg with a `reduce_only` order and only then add the rest on the order's side, so getting flat never opens a short leg (a strategy such as `sma_crossover` gives the same fills and equity as under netting); a plain `ctx.order(...)` keeps the leg semantics above. The runtime `BarStrategyAdapter` follows the same rule when its venue is `SimulatedVenue(oms="hedging")`. In the runtime, `OrderManager(prefix, oms="hedging")` builds the legs from fills (`legs(instrument)`), the risk engine then counts the gross of both legs for `max_position` and `max_gross_exposure`, and `SimulatedVenue(oms="hedging")` applies the same rules as the engine. The runtime `Accounting` stays netted (its own margin status does not see hedged legs).

```python
from datetime import UTC, date, datetime
from decimal import Decimal as D

from vietquant import markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData


class Pair(Strategy):
    name = "pair"

    def __init__(self):
        super().__init__()
        self.i = -1

    def on_start(self, ctx):
        self.i = -1

    def on_bar(self, ctx):
        self.i += 1
        if self.i == 0:
            ctx.order("F", D(3))  # long leg
        if self.i == 1:
            ctx.order("F", D(-2))  # a plain sell opens a short leg
        if self.i == 3:
            print(ctx.legs("F"))
            ctx.order("F", D(-3), reduce_only=True)  # closes the long leg only


bars = [
    Bar("F", to_ns(datetime(2026, 11, 9 + i, tzinfo=UTC)), D(1300), D(1305), D(1295), D(1300), D(10_000))
    for i in range(6)
]
inst = Instrument("F", currency="VND", tick_size=D("0.1"), multiplier=D(100_000))
result = run_backtest(
    MarketData.from_bars(bars),
    {"F": inst},
    Pair(),
    BacktestConfig(
        initial_cash=D(300_000_000),
        base_currency="VND",
        markets={"F": markets.get_market("vn.vn30f")},
        oms="hedging",
    ),
)
print(result.hedge_legs)
# (Decimal('3'), Decimal('2'))
# (('F', Decimal('0'), Decimal('2')),)
```

### reject_prob and request latency

`BacktestConfig(reject_prob=0.05, reject_seed=7)` (lab `execution.reject_prob`, `execution.reject_seed`; `SimulatedVenue(reject_prob=, reject_seed=)`) makes the venue refuse each order with that probability, status `REJECTED`, reason `rejected by the venue (reject_prob)`. The draw is a hash of `(seed, order id, creation timestamp)`, so a run is reproducible, independent of the order in which orders are processed, and the engine and the venue draw the same numbers. Per-order request latency already exists: `OrderSpec.wait_bars` delays an order's first eligibility by that many bars (bar engine and venue), and the venue's `latency` models (entry latency per order) delay arrival in time.

### Combo and basket orders

`ctx.basket(legs, all_or_none=True)` places several legs as one group: `legs` are `Leg(symbol, quantity, limit=None)` or tuples with signed quantities like `ctx.order`. It returns `Basket(group, ids)` (empty ids if a wrapper refused a leg: the legs already placed are cancelled). Legs are plain market or limit orders (no stops, no reduce-only). With `all_or_none` every leg must be fillable in full on the same bar, otherwise none fills and the group waits (GTC) or all legs lapse together (IOC/FOK, and DAY on daily bars; on intraday bars DAY legs wait until their trading day ends, and the first leg to end ends the basket). The engine first quotes the legs against a trial ledger (earlier legs applied, shared volume tallies, the leverage, short, settlement and position-limit rules), and only if each leg can fill does it make the real fills; a leg the venue rejects, or a risk rule refuses, ends the whole basket (the others are cancelled with the reason). `BacktestResult.baskets` (`SimulatedVenue.baskets()`) holds one `BasketReport` per group: status (`filled`, `partial`, `open`, `rejected`, `cancelled`), net cost, fees and the combined mark-to-market P&L of the group's own fills at the final marks, net of fees.

Limits: the all-or-none dry run does not reserve foreign-room (FOL) for the legs; baskets are not combined with conditional or reduce-only legs; the group P&L ignores what other orders do to the same positions.

## Limits / not modelled

- Bar data cannot tell the order of events inside a bar; the intrabar policy is an assumption, and `pessimistic` is the conservative one. Use finer bars to narrow it.
- A trailing stop created by a strategy starts from the last close it could see; a bracket child starts from the parent's fill price.
- The runtime's tick path does not model `stop_latency_bars` (an emulated order is released at once), T+n settlement waits (the risk engine and ledger handle settlement there) or latency between trigger and release. Amendments are not supported by `BrokerVenue`.
- Exchange-side priority rules for amended orders (KRX keeps or loses time priority depending on the change) are reduced to "an amendment loses priority".
- PLO and negotiated orders, the odd-lot board and baskets are modelled on bars only (the runtime tick path rejects PLO / negotiated orders); the PLO price allocation is a volume cap, not the exchange's pro-rata allocation. The mappings of `MOK`/`MAK` to FOK/IOC follow the venue names, not a measured exchange behaviour, and are not verified against the source.
- Intraday DAY orders follow the venue calendar's sessions, not an exchange status feed. A limit order on intraday bars still trades only in continuous phases (a restricted stock's limit orders in its call auctions) and otherwise never joins the opening or closing call auction. On HOSE a DAY limit still working at 14:30 therefore expires at the 14:45 close with no ATC fill, although the exchange would carry it into ATC. An order's trading day is taken from the calendar of the rules in force when the order is first eligible, so a session change on a later rulebook date is not seen for an order sent the day before. Vietnamese venues have no GTC order: a `gtc` order is the engine's resting order, checked against the band once and not re-entered each day.
- Emulated orders assume the broker releases at the trigger with the configured delay; real brokers add their own latency and may reject.
