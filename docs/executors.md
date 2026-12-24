# Executors: position, DCA, grid, TWAP and arbitrage

A **controller** decides *what* to do (enter here, run a grid in this range, stop that trade). An **executor** owns *how* the orders are managed until the position is closed. Executors follow Hummingbot's Strategy V2 (position, DCA, grid, TWAP, arbitrage and XEMM executors, an orchestrator that aggregates PnL and close types) and freqtrade's position adjustment, and they are built on the order types of [orders.md](orders.md): every executor sends ordinary stop, limit, trailing-stop and at-close orders, so lots, the tick ladder, the daily price band, T+n settlement, locked bars, emulated stops and the short-sale ban still apply, and the exit rules are exactly those of the bar engine and of the triple-barrier labels.

The same state machines run in two places:

- `vietquant.backtest.executors`: the bar engine (`ExecutorStrategy`, a normal bar strategy).
- `vietquant.runtime.executors`: the runtime (`RuntimeExecutorStrategy`, a runtime strategy) on the simulated, paper and live venues, plus the runtime-only TWAP wrapper, arbitrage and XEMM executors.

All prices and quantities are `Decimal` (strings and ints are accepted in configs, floats are rejected). Examples use synthetic data.

## Quick start

```python
from decimal import Decimal as D
import vietquant as vq
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.executors import (
    Barriers, CreateExecutor, ExecutorStrategy, PositionConfig, executor_report,
)
from vietquant.data.bars import MarketData, synthetic_universe
from datetime import datetime, timezone

instruments, bars = synthetic_universe(
    ["AAA"], start=datetime(2025, 1, 1, tzinfo=timezone.utc), periods=120, seed=3
)
barriers = Barriers(stop_loss=D("0.03"), take_profit=D("0.05"), time_limit=10)

bar = {"i": -1}

def controller(view):
    """Every 15 bars, if nothing is running, buy 100 shares with a triple barrier."""
    bar["i"] += 1
    if not view.active and bar["i"] % 15 == 0:
        return [CreateExecutor(PositionConfig("AAA", "buy", D(100), barriers=barriers))]
    return []

strategy = ExecutorStrategy(controller)
result = run_backtest(
    MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=D(1_000_000))
)
print(executor_report(strategy.orchestrator).select("id", "close_type", "avg_entry", "net_pnl").head(3))
print(strategy.orchestrator.summary()["close_types"])
```

Each bar the executors update first, then every controller sees a `ControllerView` (`ts_ns`, `price(symbol)`, `history(symbol, n, field)`, `position(symbol)`, `active` and `executors`: its own) and returns actions: `CreateExecutor(config)` or `StopExecutor(executor_id, close_type)`. A controller is an object with `id` and `update(view)`, or a plain function (its name is the id). Orders created in a bar are first eligible at the next bar, as everywhere else.

## Position executor (triple barrier)

`PositionConfig(symbol, side, quantity, entry="market", entry_price=None, entry_offset=None, entry_timeout=None, barriers=None)`

| Field | Meaning |
|---|---|
| `side` | `"buy"`/`"long"` or `"sell"`/`"short"`. |
| `quantity` | Shares (rounded down to board lots; below one lot the executor fails). |
| `entry` | `"market"`, `"limit"` (needs `entry_price` or `entry_offset`: a fraction below the last price for a buy, above for a sell) or `"limit_maker"` (post-only). |
| `entry_timeout` | Bars after which an unfilled entry is cancelled; ends `entry_timeout` if nothing filled, otherwise the partial position runs on. |
| `barriers` | A `Barriers` object or a mapping (below). |

`Barriers(stop_loss, take_profit, time_limit, trailing_activation, trailing_delta, max_loss, stop_loss_order, stop_limit_offset, take_profit_order, time_limit_order)`

| Field | Meaning |
|---|---|
| `stop_loss`, `take_profit` | Fractions of the anchor price (the entry fill price for a position, the average price for DCA); `stop_loss` in (0, 1). |
| `trailing_delta`, `trailing_activation` | Trailing stop of `delta` (fraction of the running extreme); trailing starts once price is `activation` in profit (default: at once). In a mapping: `"trailing": {"activation": ..., "delta": ...}`. |
| `max_loss` | Absolute loss in quote currency for the whole position, turned into a stop at `avg -/+ max_loss / (quantity * multiplier)`. |
| `time_limit` | Bars held (int) or a `timedelta` (wall clock; checked on every update; exits by market order). |
| `stop_loss_order` | `"stop"` (market once triggered, default) or `"stop_limit"` (a limit `stop_limit_offset` of the trigger away). |
| `take_profit_order` | `"limit"` (resting limit, default) or `"market"` (market-if-touched). |
| `time_limit_order` | `"close"` (default): an at-close (ATC) order trades at the **close** of the last holding bar, the label's vertical barrier; needs `time_limit >= 2`. `"open"`: a market order at the next open. If the venue refuses the ATC order the executor falls back to one market order; if that is refused too, it closes like `stop()` (cancels its other orders, then market closes, tried up to five times). |

The barriers are exactly the shared conditional-order semantics: levels from the **entry fill price**, snapped to the tick ladder against the position, exits first eligible at the bar after the entry fill, the gap rule (an open beyond a level fills at the open), `intrabar="pessimistic"` (the stop wins when both levels fall inside one bar unless the open already crossed the target), trailing from completed bars only. A time limit of `V` bars means the entry fills at the open of bar `k` and the exit at the close of bar `k + V - 1` (`"close"`) or the open of bar `k + V` (`"open"`). The exits are sized to the filled quantity, amended if the entry fills over several bars, and linked as an OUO group.

**Equal to the triple-barrier labels.** For an event at bar `i`, an executor created on that bar with `stop_loss=h`, `take_profit=h` and `time_limit=V` closes with the same outcome as
`triple_barrier(close, ts, events=[i], target=h, pt_sl=(1, 1), vertical_bars=V, open=..., high=..., low=..., entry="next_open", min_hold_bars=2)`:
the same touch (`tp` / `sl` / `vertical`), exit price and exit time, including gaps and the pessimistic tie-break (`tests/test_executors_position.py` checks this on random paths). `min_hold_bars=2` is needed because the engine only releases exits at the bar after the entry fill, whereas a label also scans the entry bar.

```python
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.executors import Barriers, CreateExecutor, ExecutorStrategy, PositionConfig
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData

rows = [(100, 100, 100, 100), (100, 101, 99, 100), (100, 104, 100, 103),
        (103, 108, 103, 107), (107, 107.5, 105, 106), (106, 106, 105, 105)]
t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
bars = [Bar("A", to_ns(t0 + timedelta(days=i + 1)), *(D(str(x)) for x in r), D(10**6))
        for i, r in enumerate(rows)]
barriers = Barriers(stop_loss=D("0.05"), trailing_activation=D("0.03"), trailing_delta=D("0.02"))
state = {"i": -1}

def controller(view):
    state["i"] += 1
    return [CreateExecutor(PositionConfig("A", "buy", D(10), barriers=barriers))] if state["i"] == 0 else []

strategy = ExecutorStrategy(controller)
result = run_backtest(MarketData.from_bars(bars), {"A": Instrument("A")}, strategy,
                      BacktestConfig(initial_cash=D(100_000)))
executor = strategy.orchestrator.get("position-1")
print(executor.close_type.value, executor.avg_entry, executor.avg_exit)  # trailing_stop 100 105.84
```

The trailing stop activates when a completed bar's high reaches 103; the extreme 108 puts the level at `108 * 0.98 = 105.84`; the next bar opens above it and trades through it, so the stop fills at the level.

## DCA executor

`DcaConfig(symbol, side, levels, mode="maker", amount_unit="quantity", activation_bounds=None, reference_price=None, barriers=None)` with `DcaLevel(amount, price=None, offset=None)` (exactly one of `price`, `offset`; an offset is a fraction of the reference price, below it for a buy ladder; the reference is `reference_price` or the last price at start).

- `mode="maker"` rests a limit order per level (only while the price is within `activation_bounds`, a fraction, of the level when given); `mode="taker"` sends a market order when the last close crosses a level (a buy ladder: `close <= level`), so it fills at the next open.
- `amount_unit="quote"` turns each amount into `amount / level price` shares, rounded to lots.
- `barriers` hang off the **average price** of the filled levels: after every level fill the take profit, stop and `max_loss` levels are re-computed and the exit orders amended to the new size. `barriers.time_limit` counts from the first fill. Without any barrier the executor ends `completed` once every level has filled.
- Closed form: with all levels filled, `average = sum(amount_i) / sum(amount_i / price_i)` for quote amounts, and the take profit sits at `average * (1 + take_profit)` snapped up to the tick.

```python
from decimal import Decimal as D
from vietquant.backtest.executors import Barriers, DcaConfig, DcaLevel

levels = [DcaLevel(D(10_000), price=D(p)) for p in (100, 50, 25)]  # 100 + 200 + 400 shares
config = DcaConfig("AAA", "buy", levels, amount_unit="quote", barriers=Barriers(take_profit=D("0.1")))
print(D(30_000) / (D(10_000) / 100 + D(10_000) / 50 + D(10_000) / 25))  # 42.85714285714285714285714286
```

## Grid executor

`GridConfig(symbol, side, start_price, end_price, levels=None, min_spread=None, quantity_per_level=None, total_amount=None, amount_unit="quantity", take_profit=None, max_open_orders=5, activation_bounds=None, stop_price=None, time_limit=None, recycle=True, post_only=False)`

- `levels` prices are spread evenly from `start_price` to `end_price` (or as many as fit with `min_spread`, a fraction of the price, between neighbours), snapped to the tick ladder; levels that collapse on the ladder fail the executor with a reason.
- A buy grid rests a buy limit on each level below the last price, nearest first, at most `max_open_orders` at once, only within `activation_bounds` of the price when given. A filled level gets a take-profit limit at `take_profit` (fraction of the level price) or, by default, the next level up; a short grid mirrors this.
- Level states (`GridExecutor.levels[i].state`, `LevelState`): `not_active` -> `open_order_placed` -> `open_order_filled` -> `close_order_placed` -> `complete`; with `recycle` a complete level re-arms. `round_trips` counts completed levels.
- Sizing: `quantity_per_level`, or `total_amount` split over the levels (shares, or quote currency with `amount_unit="quote"`), rounded to lots.
- `stop_price` closes everything at market once a bar closes through it (`stop_loss`); `time_limit` (bars from the start) does the same (`time_limit`).
- Closed form: on a path where every limit fills at its own price, realised PnL is `round_trips * spacing * quantity` minus fees (`tests/test_executors_dca_grid.py` checks a hand-counted oscillating path). A limit whose bar opens beyond it fills at the open (price improvement), as for every limit order.

```python
from decimal import Decimal as D
from vietquant.backtest.executors import GridConfig

grid = GridConfig("AAA", "buy", D(96), D(100), levels=5, quantity_per_level=D(10), max_open_orders=2)
```

## Reports and aggregation

`executor_report(orchestrator_or_executors)` is a table with one row per executor: `id, controller, kind, symbol, side, status, close_type, reason, quantity, avg_entry, avg_exit, realized_pnl, fees, net_pnl, unrealized_pnl, return, bars, opened_ts, closed_ts, settlement_blocked_until, detail, warnings`. `status` is `not_started`, `running`, `shutting_down` or `terminated`; `close_type` is why it ended: `take_profit`, `stop_loss`, `trailing_stop`, `time_limit`, `max_loss`, `early_stop` (a controller's stop), `entry_timeout`, `completed` or `failed` (with `reason`: for example `short selling not allowed on vn.hose`). `warnings` lists orders the venue refused or dropped.

`orchestrator.summary(controller=None)` gives executors, active, closed, failed, net and unrealised PnL, fees, volume, win rate, profit factor and the close-type counts; `orchestrator.close_types()` just the counts; `orchestrator.report(controller)` filters. Run several executors and several controllers in one strategy: `ExecutorStrategy([c1, c2])`; every executor carries the id of the controller that created it.

`net_pnl` is realised PnL net of fees and equals the equity change once the executor is flat (`tests` compare it with the engine's equity).

## Config-driven use

```python
from vietquant.backtest.executors import ExecutorControllerStrategy, executor_config

strategy = ExecutorControllerStrategy(
    executor={
        "type": "position", "side": "buy", "quantity": "100",
        "barriers": {"stop_loss": "0.02", "take_profit": "0.05", "time_limit": 10,
                     "trailing": {"activation": "0.02", "delta": "0.01"}},
    },
    every=5,
)
print(executor_config({"type": "grid", "start_price": "96", "end_price": "100", "levels": 5,
                       "quantity_per_level": "10"}, "AAA"))
```

`executor_config(spec, symbol)` builds `PositionConfig` / `DcaConfig` / `GridConfig` from a mapping (`type` `position`, `dca` or `grid`; a DCA mapping has `levels: [{"offset": ..., "amount": ...}]`). `ExecutorControllerStrategy` (`name="executor_controller"`) starts one executor per symbol every `every` bars while none of its own runs. It is registered as a lab strategy, and JSON numbers are accepted in the executor mapping (floats become exact decimals at this boundary; the Python dataclasses stay strict):

```json
{
  "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 250, "seed": 4}},
  "strategy": {"name": "executor_controller", "params": {
    "executor": {"type": "position", "quantity": 100,
                 "barriers": {"stop_loss": 0.03, "take_profit": 0.05, "time_limit": 10,
                              "trailing": {"activation": 0.02, "delta": 0.01}}},
    "every": 5}}
}
```

`vietquant lab backtest exec.json` runs it; on this config the run produced 188 fills and 377 orders (two symbols, 250 daily bars).

## On the runtime

```python
from decimal import Decimal as D
from datetime import datetime, timezone
from vietquant.backtest.executors import Barriers, CreateExecutor, PositionConfig
from vietquant.data.bars import synthetic_universe
from vietquant.runtime.executors import RuntimeExecutorStrategy
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.replay import bar_events
from vietquant.runtime.venues.sim import SimulatedVenue

instruments, bars = synthetic_universe(
    ["AAA"], start=datetime(2025, 1, 1, tzinfo=timezone.utc), periods=60, seed=3
)
rules = {"SIM:AAA": rules_from_instrument("SIM", instruments["AAA"], currency="USD")}
runtime = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__, max_leverage=D(1)),
                  initial_cash=D(1_000_000), currency="USD")

def controller(view):
    if view.executors:
        return []
    config = PositionConfig("SIM:AAA", "buy", D(100), barriers=Barriers(stop_loss=D("0.03"), time_limit=5))
    return [CreateExecutor(config)]

strategy = RuntimeExecutorStrategy(instruments=["SIM:AAA"], controllers=controller)
runtime.add_strategy(strategy)
runtime.run(bar_events(bars))
print(strategy.orchestrator.summary()["close_types"])
```

`RuntimeExecutorStrategy(strategy_id=None, instruments=(), controllers=None, history_limit=1000)` sends orders with `Strategy.submit(..., spec=OrderSpec(...))`, so the risk engine and the venue judge them like any other order. Instruments are the runtime's `VENUE:SYMBOL` ids. Executors update on every bar, trade, quote and order-book event; controllers run once per timestamp. On bars the position, DCA and grid executors produce the same orders and fills as in the bar engine (`tests/test_executors_parity.py` compares fills, fees, equity and executor outcomes on random bar series, including limit-entry shorts, DCA ladders, grids and a controller stop). A venue may fill or reject an order inside `submit`; the strategy buffers those events until the executor knows the order id, and the rejection reason reaches `executor.warnings`.

Executors use the bars of one interval per instrument: the shortest one seen. A shorter interval replaces a longer one and starts the history again; bars of a longer interval are left out, with one `warning` per instrument and interval, so a daily bar's morning low never judges a level set at 14:00 beside minute bars. A broker may report an order's end with more filled than the fills that reached the node (SSI and Hyperliquid send order states and fills on separate channels). The executor then gets that end only once those fills have arrived, so a close, a resized take profit or a day entry sent again is sized from the full quantity. If they have not arrived 5 seconds later, the runtime asks for a reconcile pass (when `reconcile` is configured) and logs one `error` naming the order, both quantities and the instrument. The executor keeps waiting until a reconcile check has run after that request, or 60 seconds after the end came when none runs. Only a check of the broker that holds the order counts, and only once its mismatch of that instrument is confirmed (`reconcile.confirmations`). Then the executor gets the end, and the fills that never came count as filled for what the venue reported: a market order (also one sent as a limit at the band) at the last price when it went out, a limit order at its limit price (the worst it can have paid), any other at the last price. A `warning` says which. So nothing is ordered again (a day entry of 1,000 reported expired with 600 filled goes again for 400), the exits cover them, and a close is sized by the smaller of that and what the ledger holds. Where the ledger then holds less than the executor counts (reconcile `log`, or none), one `error` names both. A fill of that order that still comes later is not counted twice.

**Brokers that do not enforce reduce-only.** On a broker whose `ProviderInfo.reduce_only` is false, a working take profit and a closing order could both fill and flip the position, so the risk engine refuses a reduce-only order larger than what is left to close ([live](live.md#risk-engine-and-kill-switch)). There a time limit or `stop()` first cancels the executor's other orders and sends the closing market order as soon as the broker has confirmed every cancel, one round trip later, sized by what is still held: the part of the take profit that filled meanwhile is not sold again, and a take profit that filled before its cancel ends the executor as `take_profit`. A time limit on such a broker exits at market, not at the close. A cancel the broker has not confirmed is asked again 1, 2, 4, ... seconds apart, at most 60 seconds apart. After five requests the runtime logs one `error` and keeps asking; the close waits. A take profit that must change size (a DCA level filled) on a broker without amendments is cancelled, and its replacement goes out as soon as the broker confirms the cancel. A broker that keeps stop orders but does not enforce reduce-only cannot hold a stop loss and a take profit together: the second is refused, its reason naming the order to cancel first, and the executor keeps the first. On a broker without OCO/OUO orders the exit orders stay unlinked, with a warning.

**Brokers that do not keep stop orders.** A broker declares the conditional orders and links it keeps in `ProviderInfo.conditional_orders`. Every shipped broker leaves it empty: none takes stop, trailing or market-if-touched orders. There the position and DCA executors do not send the stop loss (`stop` or `stop_limit`), the max loss, the trailing stop or a `take_profit_order="market"` take profit; they keep each level and watch it themselves (`ExecutorPort.holds_conditional`), while a limit take profit rests at the broker. Only a trade, quote, order-book or bar event of the executor's own instrument is checked, and only market data made (by the exchange's time) at or after the moment the level was set and received after it: a trade printed before the fill, or a bar that closed before it, counts for nothing. A tick uses the newest of the last trade, the quote and the top of the order book, by the exchange's time and then by arrival; a trade event is judged at its own price, whatever book came before it. A trade at no positive price and a crossed book are no price. What fires a watched level:
  - a trade at or past it, always (the opening and closing match of an auction is a trade);
  - in continuous trading (the venue calendar's phase at the quote's time; a venue without phases always is, and the US closing phase, 15:50–16:00 or 12:50–13:00 on a half day, counts because the book trades on through it), a quote or book whose ask is at most 10% above its bid, at its mid;
  - in continuous trading, a one-sided or wider book only when the last trade, made after the level was set (a trade with the same exchange time as the fill only if it arrived after it), is at or past the level, or, for a stop or a max loss, when the market is locked limit-down: the venue has a price band, there is no bid at all and the best offer is at the floor (for a short: no offer, the best bid at the ceiling). A trailing stop is not judged on such a book;
  - in an auction, the lunch break or outside the session no quote or book fires anything.

A stray quote such as 1 / 101 or 91 / 101 after a trade at 100, a lone bid at the floor in the opening auction or a stale bid at lunch closes nothing, however often it repeats. On a broker a grid's `stop_price` is a watched stop like these, set when the grid starts, so the same events judge it and the warning below of no usable price covers it.

A stop loss or a max loss sits on the price grid: rounded up for a long (down for a short) as before, but never on or past the entry price; where one tick is wider than the stop asked for (a 5% stop on a share at 1,000 with a tick of 100), it sits one tick beyond the entry. When rounding moves a stop by more than a fifth of the distance asked for, the executor logs one `warning`, for example `executor position-1: a stop of 5% is at 2,900, 3.3% below the entry: one price step is 100` (a share bought at 3,000 on UPCoM). A bar is checked from the first one that closes after the level was set. That bar counts only at its close, because its high and low may come from before the fill; later bars count at their low and high, so the exit goes out after the bar. A trailing stop starts from the entry fill price and uses the trailing order's arithmetic, shared with the simulated venue: activation, an offset in basis points of the extreme, rounding against the position, and a level that never loosens. A DCA moves its watched stop, max loss and market take profit to the new average price; a level that moves is judged afresh from then on, one that stays keeps its age. A level that is reached closes the executor like `stop()`, with that exit's close type and a reason such as `stop level 95.00 reached (price 94.99)`: the take profit is cancelled (on a broker without reduce-only the close waits for that cancel), then a market order closes what is still held. A fired level does not un-fire. When one tick or bar reaches a stop and a market take profit together, the executor closes as a stop. The bar engine and the simulated and paper venues keep or emulate every conditional order, so their orders and fills do not change.

**Brokers that refuse what they cannot fill yet.** A simulated venue keeps a sell of unsettled shares, or a market order outside continuous trading, until it can fill it. A broker refuses both. So on a broker every exit asks the risk engine first how much it may send now (`ExecutorPort.exit_room`, a check that counts nothing):

- A take profit goes out when the shares are sellable: for HOSE stocks bought on Monday, on Wednesday at 13:00 (T+2). A DCA take profit grows as each level's shares settle. Sells already working on the instrument count against the settled shares.
- A close waits for the same thing, and for a session that takes market orders: not in the opening auction (09:00–09:15 on HOSE), the lunch break, the closing auction or overnight. A 24/7 calendar never waits. A DCA whose levels settle on different days closes the settled part first and the rest when it settles.
- A limit take profit whose target is outside today's price band (`RiskEngine.price_band`: above the ceiling on the day the shares settle, for example) is not sent: it waits for the first session of the next trading day and is checked against that day's band. A status that brings a new band lets it go at once.
- While the kill switch is armed nothing is sent: no close, no take profit, no entry, no DCA or grid level, no XEMM quote or hedge. What it held back goes out at the first event after the re-arm. A take profit the kill switch cancelled goes out again the same way, for what is still held; a cancel that arrives while the switch is armed counts as the kill's.
- An exit order of a position still held that the broker refuses or cancels otherwise (a late exchange reject, a cancel at the broker, a re-arm before the kill's cancel was confirmed) goes again at the first session of the next trading day, on a 24/7 venue after 1, 2, 4, ... seconds, at most 60 seconds apart. The first such end in a row is logged as a `warning`, the fifth as an `error`; an exit that had worked at the broker for a minute or more before it ended starts a new row. An exit is never given up while the position is held.
- Such a wait sends nothing and is not a rejection. The runtime logs it once: a `warning` (an `error` for the kill switch) with the level reached, the quantity still held and the reason, for example `stop level 19000 reached (price 18950): 100 HOSE:AAA still held; the close waits: 0 of 100 HOSE:AAA can be sold now: 100 settle at 2026-03-11 13:00 (T+2)`.
- A close that the risk engine or the broker refuses is sent again after 1, 2, 4, ... seconds, at most 60 seconds apart. After the fifth refusal in a row the runtime logs one `error`, and the executor keeps trying. A fill of the close resets the count. Nothing that wakes the executor earlier (a status that repeats the day's band) sends it before its pause is over.
- The next attempt comes from an alarm of the strategy at the time the wait ends, not from market data, so a node fed by daily bars closes at the next open, not after the next bar.
- When the account no longer holds the position in the executor's direction (closed by hand, by `killswitch.flatten`, or netted by another strategy), a closing executor closes what is left; with nothing left it ends, and its reason says so. A running position, DCA or grid executor whose side the account no longer holds ends at the next event with a `warning` and sends no exit, so its stop never sells what another strategy bought since.
- Until then it stays active (`shutting_down`), so a controller does not open a second one on top. Its alarm goes when it ends.
- An exit larger than one order may carry (`risk.max_order_notional`, the venue's `max_order_quantity`) goes in pieces, the next as soon as one fills ([live](live.md#risk-engine-and-kill-switch)).
- A broker that takes day orders only (`ProviderInfo.time_in_force`: SSI and DNSE) gets every order as a `day` order. What expires at the close goes again by alarm when the next session takes orders (09:00 on HOSE): a take profit for what is still held, the rest of a limit entry while `entry_timeout` allows, and the DCA and grid levels. A partly filled order goes again for its rest only. An expiry is no refusal: it disables no grid level and logs no warning. A day order that expires while its session still takes orders (an early expiry, or a node whose clock is behind the venue's 14:45 close) waits 1, 2, 4, ... seconds, at most 60, before it goes again, so it reaches the next session instead of a closed market. Only an order that went out as `day` comes back this way. Any other expiry (an immediate-or-cancel order, self-trade prevention, a liquidation) ends the order like a refusal: a close is tried again after the pause, an exit order goes again as above, and an entry or a DCA level does not come back by itself.
- A grid's take profits ask the same question as a close: a level whose shares have not settled, a kill switch, a session without orders or a target outside today's band sends nothing until it may. A refused grid take profit goes again after 1, 2, 4, ... seconds, at most 60 apart; the fifth refusal in a row is logged as an `error`. A grid level's entry is given up after three refusals in a row, logged once as a `warning`. A would-cross refusal of a post-only order (`OrderEvent.reason_code` `would_take`, set by the broker adapter), an expiry and a cancel by the kill switch do not count, and a level order the broker took starts the count again.
- DCA and grid levels, and an entry sent again, wait likewise for a session that takes them (`ExecutorPort.opens_at`). A DCA or grid level whose price is outside today's price band is not sent: it waits for the first session of the next trading day, whose band may contain it, and is not counted as a refusal.
- A DCA level cancelled because the price left its `activation_bounds` goes again only once the broker confirmed that cancel, for what its order did not fill; a level that filled across its cancel is not bought again.
- A fee the broker takes in the bought coin (Binance spot) leaves less than was bought; the executor counts what it holds after that fee. After an exit of the executor fills, less than one lot left of what the executor holds counts as flat: a take profit ends as `take_profit`, a close with its close type, and a grid level completes its round trip and goes again. A remainder of one lot or more while the account holds less than one lot of the executor's side (another strategy traded against it) is no remainder of fees: it is logged once as a `warning`, and the executor ends as for a position closed outside it.
- Where the broker has no market order for the instrument (`ProviderInfo.limit_only`: UPCoM through SSI and DNSE), an executor's market order (a close, a market entry, a DCA level crossed in taker mode) goes out as a day limit at the far end of today's price band: the floor for a sell, the ceiling for a buy. The band comes from the instrument's latest status with prices on the same venue-local trading date (its floor and ceiling, else the rules' band around its reference). The runtime logs each such order as a `warning`, for example `position-1:close: market sell of 100 UPCOM:BBB sent as a day limit at the floor 16600 (its broker takes no market orders there); a limit at the band can rest unfilled in a locked market`. That is a real risk: a stock locked at its floor fills no sell at the floor until buyers come. Without today's band a close waits and says so once. A market entry is not sent, and the executor fails with that reason.
- A post-only entry or grid level (`entry="limit_maker"`, `GridConfig.post_only`) needs a broker that sends post-only orders (`ProviderInfo.post_only`: Binance spot, Binance USD-M, Hyperliquid). Any other broker gets none: the runtime refuses the order with the reason, and the executor fails with it.

The bar engine, simulated and paper venues keep such exits themselves, so there a refused close is given up after five tries.

**When an executor ends on a broker.** A cancel is a request: until the broker reports the order's end (cancelled, expired, rejected or filled) the order can still fill. So on a broker an executor ends only once every order it cancelled has ended and it holds nothing; until then it stays `shutting_down`. While it runs as while it ends, a cancel the broker has not confirmed (an XEMM quote being re-priced, a DCA or grid level that left its `activation_bounds`) is asked again 1, 2, 4, ... seconds apart, at most 60 seconds apart, with one `error` after five requests. An entry or a DCA or grid level that fills across its cancel (an `entry_timeout`, `stop()`, a stop loss while a level fills) is closed at market with the rest, and the executor ends with the close type it was ending with. A fill that still reaches an executor after it ended (the broker reported it after the order's end) takes the executor up again to close that fill, logged as an `error` such as `executor position-1 had ended (early_stop) when 4 HYPERLIQUID:BTC filled on its entry order; it closes them`. No position is left without an executor that knows of it. On an account that holds one net position per symbol (the runtime's default `oms="netting"`), a position, DCA or grid executor is refused at start when the account holds the other side of its symbol, or when a running executor trades that side (an XEMM or an arbitrage with either leg): it ends `FAILED`, its reason names the position or the running executor, and a `warning` says so. Its exits would trade the other's position. The same goes the other way round: no TWAP, XEMM or arbitrage starts against a running position, DCA or grid executor. These three close no position of their own, so they run on an account that already holds the symbol, and beside each other: a TWAP can sell shares you hold, and two XEMMs can quote both sides.

**What a watched level needs.** It exists only inside a running node that receives prices. Without a price there is no check: after a feed gap the first price decides, and if the market moved through the level meanwhile the close fills wherever the broker fills it. On a feed of ticks, a position whose levels are watched and that got no usable price for 300 seconds while its venue's session takes orders is logged once as a `warning`, for example `executor position-1: 1 HYPERLIQUID:BTC held and no usable price of it for 300 s, so its watched levels (stop at 95.00) are not checked; check the market data`. It is logged again if a price comes back and then stops again. Lunch breaks and nights do not count. A live node also needs `killswitch.stale_data_ms`. Stale data arms the kill switch, which cancels the resting take profit and refuses every new order; a level reached during the kill waits, as above. During a kill only `killswitch.flatten`, on a broker that enforces reduce-only, closes positions. When the node stops, each executor that still holds a position at a broker is logged as a `warning` with the quantity and the levels it no longer watches; one whose close is not done is logged as an `error` and sent as a `blocked` `exit_waits` (a `notify` event and an urgent bot alert, see [live.md](live.md)). Executors are not restored after a restart: their watched levels are gone, and a take profit left at the broker keeps resting. At start `RuntimeExecutorStrategy` logs a `warning` for each of its instruments that holds a position, with the symbol and the quantity (`0.5 HYPERLIQUID:BTC is held at start and no executor manages it ...`); close that position or protect it by hand.

Paper trading emulates the stop in the simulated venue, which differs from a watched stop on a broker. The emulated stop triggers inside the venue on the tick that reaches it and fills against the book at once (on bars: inside the bar, at the trigger or at the open on a gap), delayed only by `stop_latency_ns` / `stop_latency_bars`. The watched stop sends a market order after that tick, or after the bar completes, plus one cancel round trip on a broker without reduce-only, and fills at the broker's price then. A stop-limit is a limit order in paper trading and a market close when watched. Paper trading keeps a sell of unsettled shares pending at the venue; on a broker the executor holds it back until the shares settle.

### TWAP, arbitrage and XEMM (runtime only)

- `TwapExecutorWrapper(TwapConfig(symbol, side, quantity, duration_s=60, slices=10, order_type="market", limit_offset_bps=0, tif="day"))` runs the existing `runtime.strategy.TwapExecutor` as a child strategy of the same runtime (it keeps its timers and slicing) and reports its fills as an executor: average price, `realized_pnl` = execution cost against the arrival price (the price when it started), `detail` = `sent / filled / arrival`. Once all it sent has filled, or one slice interval after the last slice was due (by an alarm, so it needs no market data), it cancels what still rests and ends `completed` when the whole lots of the quantity are filled or what is left is too small an order for the venue, otherwise `time_limit` with one `warning`, for example `twap twap-1: filled 600 of the 1200 HOSE:AAA asked when its time was up; it ends time_limit`. On a broker it decides only once the broker has confirmed the end of every slice it cancelled, asking again 1, 2, 4, ... seconds apart, at most 60, with one `error` after five requests, so a slice that fills across that cancel counts; a fill reported after its end is still booked in its report. On a broker a slice due in a break, an auction or outside the session waits for the next continuous trading, so a TWAP across the lunch break takes longer than `duration_s` (24/7 venues never wait). It goes on the next day only while `duration_s` lasts: a TWAP of one hour started at 13:45 on HOSE ends at the 14:30 auction with what it has sent. Where the broker takes no market order (UPCoM through SSI and DNSE) a market slice goes as a limit at the far end of today's band, as an executor's close does. Slices are whole lots (below one lot, one odd lot where the venue takes it): of 1,237 HOSE shares it works 1,200 and logs the 37 it leaves out. What a refused slice did not fill (a busy broker, the kill switch) is spread over the slices still due, each at most twice the planned size, so a long refusal does not end in one large order; a slice that was cancelled or expired is not sent again. No slice carries more than one order may (the venue's `max_order_quantity`, `risk.max_order_notional`): the first one cut is logged as a `warning`, and what is left at the end is named. A sell is rejected on a venue that bans short selling unless the inventory is held, and a quantity that rounds to zero lots fails at the start.
- `ArbitrageExecutor(ArbitrageConfig(buy_symbol, sell_symbol, quantity, min_profitability="0.001"))` waits for quotes on both instruments and trades when `(bid_sell (1 - sell cost) - ask_buy (1 + buy cost)) / (ask_buy (1 + buy cost)) >= min_profitability` (costs from each instrument's `rules.fees`: commission, plus sell tax on the sell). It sends immediate-or-cancel limit orders at the touch on both legs, sized to the quoted depth and lots, then hedges any imbalance with a market order on the lagging leg. Its PnL is the same whichever leg's fill arrives first.
- `XemmExecutor(XemmConfig(maker_symbol, taker_symbol, side, quantity, target_profitability="0.003", min_profitability="0.001", max_profitability="0.006"))` quotes a post-only maker order at the price that leaves `target_profitability` after fees when hedged at the taker's touch (`bid (1 - sell cost) / ((1 + buy cost)(1 + target))` for a maker buy, rounded down, kept below the maker's ask), re-prices it when its profitability leaves the band, and hedges every fill at once with a market order.
- On a broker both keep their legs equal. One hedge works at a time, for what the legs differ by, rounded down to the hedge instrument's lot and at most what one order carries (its `max_order_quantity`, and 90% of `risk.max_order_notional` at the last price, or one lot where that 90% is less than a lot and one lot fits the whole cap); the next piece goes when one has ended. Less than one lot left counts as hedged and is logged once as a `warning`; an XEMM checks for its end after each maker fill as after each hedge fill, so a last maker fill that leaves less than one hedge lot ends it `completed`. A hedge the broker refuses, cancels or expires goes again after 1, 2, 4, ... seconds, at most 60 apart, for as long as the legs differ: the first such end in a row is logged as a `warning` (`xemm xemm-1: its hedge of 1 HYPERLIQUID:ETH was rejected (margin); its legs differ by that much and the hedge goes again after a pause`), the fifth as an `error`. While the kill switch is armed no hedge, quote or leg goes; a hedge goes at the re-arm. An arbitrage never ends `completed` with unequal legs. `stop()` cancels the arbitrage's legs or the XEMM's quote and ends once the legs are equal, keeping the hedges that work. An XEMM maker quote the broker refuses, expires or cancels on its own (a would-cross refusal included) is sent again after the same pauses; the fifth in a row is logged as a `warning`. A re-priced quote goes out only once the broker has confirmed the end of the one it replaces, for what that one did not fill, so the XEMM never buys more than its `quantity`. An arbitrage whose two legs were both refused ends `failed` with their reasons. A node that stops while an arbitrage's or XEMM's legs differ logs one `warning` naming the difference.

```python
from decimal import Decimal as D
from vietquant.backtest.executors import CreateExecutor
from vietquant.core.domain import Instrument
from vietquant.runtime.events import QuoteTick
from vietquant.runtime.executors import ArbitrageConfig, ArbitrageExecutor, RuntimeExecutorStrategy
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.venues.sim import SimulatedVenue

inst = Instrument("X", tick_size=D("0.01"))
rules = {f"V{i}:X": rules_from_instrument(f"V{i}", inst, currency="USD", commission_bps=D(10)) for i in (1, 2)}
runtime = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__, max_leverage=D(1)),
                  initial_cash=D(1_000_000), currency="USD")
config = ArbitrageConfig("V1:X", "V2:X", D(100), min_profitability=D("0.002"))
strategy = RuntimeExecutorStrategy(
    instruments=["V1:X", "V2:X"],
    controllers=lambda view: [] if view.executors else [CreateExecutor(ArbitrageExecutor(config))],
)
runtime.add_strategy(strategy)

def quote(ts, instrument, bid, ask):
    return QuoteTick(ts_event=ts, ts_init=ts, instrument=instrument,
                     bid=D(bid), bid_size=D(1000), ask=D(ask), ask_size=D(1000))

runtime.run(iter([
    quote(1, "V1:X", "99.9", "100.0"), quote(1, "V2:X", "100.1", "100.2"),
    quote(2, "V1:X", "99.9", "100.0"), quote(2, "V2:X", "100.5", "100.6"),
]))
executor = strategy.orchestrator.get("arbitrage-1")
print(executor.close_type.value, executor.realized, executor.fees)  # completed 50.0 20.05
```

**Two venues.** The two instruments can live on two venues (`BINANCE:BTCUSDT` and `OKX:BTCUSDT`) when one simulated venue is given the rules of both, which is how backtests and paper sessions run. The runtime has a single `Venue` per node and `BrokerVenue` forwards to one broker, so live cross-broker arbitrage would need a routing venue that does not exist yet; the executors only need `instrument -> rules`, orders and quotes, so nothing else changes when one does. The PnL of a two-leg executor is the locked spread (sell proceeds minus buy cost minus fees), not the mark-to-market of two open positions, which also depends on how the broker nets inventory.

## Vietnam

- **Lots.** Sizes round down to board lots of 100 (`MarketRules.lot_size`); below one lot the order is an odd lot where the venue allows it. A DCA level or grid level that rounds to zero lots fails the executor with a reason. Grid levels and DCA prices snap to the tick ladder against the order (a buy down, a sell up).
- **T+2.** In backtests and paper trading, exits are reduce-only orders the venue keeps **pending** until the shares are sellable: a stop triggered on the day after the buy waits and fills at the open of the first sellable bar (market-type) with the run warning, and a take-profit waits likewise. The executor stays `running`; `settlement_blocked_until` holds the first sellable date (computed with the venue calendar) and `executor.settlement_blocked(port)` says whether it still applies. A time-limit exit created before settlement waits the same way. A broker refuses such a sell, so on a broker the executor sends nothing until the shares are released (13:00 on T+2): the take profit goes out then, and a stop reached on T+1 closes at 13:00 on T+2 ([on the runtime](#on-the-runtime)).
- **Day orders.** SSI and DNSE take only `time_in_force="day"` orders. Executors send theirs as day orders there and send again at the next session what expires at the close ([on the runtime](#on-the-runtime)). Neither broker has a market order on UPCoM: there an executor's market orders go out as day limits at the day's floor or ceiling ([on the runtime](#on-the-runtime)), and they can rest unfilled in a locked market.
- **Price band.** In the bar engine and on the simulated and paper venues, a level, stop or target outside the day's band is rejected by the venue with its reason (`price ... is outside the daily band ...`); the executor records a warning (`take_profit order rejected: ...` on the runtime, `... closed` in the bar engine, whose reason is in `BacktestResult.orders`) and the remaining exits keep protecting the position. On a broker a limit take profit and a DCA or grid level outside the band wait for the next trading day's band instead.
- **No shorting.** A `sell` position, DCA or grid on a venue whose rules forbid short selling (`vn.hose`) is rejected before any order is sent: `close_type="failed"`, `reason="short selling not allowed on vn.hose"`. Pass `rules={"AAA": rules}` to `ExecutorStrategy` (the `BacktestConfig.markets` mapping) for the up-front check and tick/lot rounding; without it the engine refuses the fill with the same wording and the executor fails when it notices. The runtime always knows the rules.
- **HOSE has no stop order.** In backtests and paper trading, stops, trailing stops and market-if-touched exits are emulated client-side and released as native orders, as described in [orders.md](orders.md). Through the SSI and DNSE brokers, which take no stop orders, the executor watches those levels itself ([on the runtime](#on-the-runtime)).
- **At-close exits.** `time_limit_order="close"` uses an ATC order; ATC is a real HOSE session. VN30F positions can be short and use the same executors.

## Limits / not modelled

- Bar data cannot order events inside a bar; the executors inherit the engine's intrabar policy. The exit of a position is anchored at its first fill price; a DCA re-anchors at the average price.
- The bar engine's `Context` does not report why an order was refused, so an engine executor sees "closed" while the runtime sees the venue's reason (the engine's reason is in `BacktestResult.orders`). The engine counts new bars per symbol with `Context.view`, so a symbol that skips bars counts only its own.
- An executor whose protective exit is refused keeps running and does not re-price the exit. On a broker the exit goes again at the next trading day's first session (after a pause on a 24/7 venue), and a take profit outside today's band waits for a band it fits; the bar engine and the simulated venues report the refusal in `executor.warnings` only. A grid level whose entry keeps being refused is disabled after three refusals in a row.
- On a broker, a close that keeps being refused is tried again every 60 seconds for as long as the account holds the position; it ends when the position is closed, by the executor or outside it. The runtime logs an `error` after five refusals in a row.
- `stop_price` of a grid is checked against the last price (the close, on bars) in the bar engine and on simulated and paper venues; on a broker it is a watched stop (above). The max loss of a DCA is a stop order, or on a broker that keeps none a level watched at each bar's low and high or each tick; nothing models intrabar monitoring between those.
- `time_limit` in bars counts the executor's own symbol's bars; on tick feeds use a `timedelta`.
- Arbitrage and XEMM trade against the simulated quote at the instant of the event; queue position, latency and the exchange's own cross-venue transfer constraints are not modelled. Real cross-venue execution is not available (single venue per runtime node).
- Executors are not a sandbox and simulation results are not live execution. Vietnamese rule details (settlement days, price bands) come from the rules in `vietquant.markets` and stay configurable there; they are not verified against the source.
