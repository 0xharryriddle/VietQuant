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
| `time_limit_order` | `"close"` (default): an at-close (ATC) order trades at the **close** of the last holding bar, the label's vertical barrier; needs `time_limit >= 2`. `"open"`: a market order at the next open. If the venue refuses the ATC order the executor falls back to one market order. |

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

`RuntimeExecutorStrategy(strategy_id=None, instruments=(), controllers=None, history_limit=1000)` sends orders with `Strategy.submit(..., spec=OrderSpec(...))`, so the risk engine and the venue judge them like any other order. Instruments are the runtime's `VENUE:SYMBOL` ids. Executors update on every bar, trade and quote event; controllers run once per timestamp. On bars the position, DCA and grid executors produce the same orders and fills as in the bar engine (`tests/test_executors_parity.py` compares fills, fees, equity and executor outcomes on random bar series, including limit-entry shorts, DCA ladders, grids and a controller stop). A venue may fill or reject an order inside `submit`; the strategy buffers those events until the executor knows the order id, and the rejection reason reaches `executor.warnings`.

### TWAP, arbitrage and XEMM (runtime only)

- `TwapExecutorWrapper(TwapConfig(symbol, side, quantity, duration_s=60, slices=10, order_type="market", limit_offset_bps=0, tif="day"))` runs the existing `runtime.strategy.TwapExecutor` as a child strategy of the same runtime (it keeps its timers and slicing) and reports its fills as an executor: average price, `realized_pnl` = execution cost against the arrival price (the price when it started), `detail` = `sent / filled / arrival`. It ends `completed` one slice interval after the last slice, cancelling what still rests. A sell is rejected on a venue that bans short selling unless the inventory is held.
- `ArbitrageExecutor(ArbitrageConfig(buy_symbol, sell_symbol, quantity, min_profitability="0.001"))` waits for quotes on both instruments and trades when `(bid_sell (1 - sell cost) - ask_buy (1 + buy cost)) / (ask_buy (1 + buy cost)) >= min_profitability` (costs from each instrument's `rules.fees`: commission, plus sell tax on the sell). It sends immediate-or-cancel limit orders at the touch on both legs, sized to the quoted depth and lots, then hedges any imbalance with a market order on the lagging leg.
- `XemmExecutor(XemmConfig(maker_symbol, taker_symbol, side, quantity, target_profitability="0.003", min_profitability="0.001", max_profitability="0.006"))` quotes a post-only maker order at the price that leaves `target_profitability` after fees when hedged at the taker's touch (`bid (1 - sell cost) / ((1 + buy cost)(1 + target))` for a maker buy, rounded down, kept below the maker's ask), re-prices it when its profitability leaves the band, and hedges every fill at once with a market order.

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

**Two venues.** The two instruments can live on two venues (`HOSE:AAA` and `HNX:AAA`, `BINANCE:BTCUSDT` and `OKX:BTCUSDT`) when one simulated venue is given the rules of both, which is how backtests and paper sessions run. The runtime has a single `Venue` per node and `BrokerVenue` forwards to one broker, so live cross-broker arbitrage would need a routing venue that does not exist yet; the executors only need `instrument -> rules`, orders and quotes, so nothing else changes when one does. The PnL of a two-leg executor is the locked spread (sell proceeds minus buy cost minus fees), not the mark-to-market of two open positions, which also depends on how the broker nets inventory.

## Vietnam

- **Lots.** Sizes round down to board lots of 100 (`MarketRules.lot_size`); below one lot the order is an odd lot where the venue allows it. A DCA level or grid level that rounds to zero lots fails the executor with a reason. Grid levels and DCA prices snap to the tick ladder against the order (a buy down, a sell up).
- **T+2.** Exits are reduce-only orders the venue keeps **pending** until the shares are sellable: a stop triggered on the day after the buy waits and fills at the open of the first sellable bar (market-type) with the run warning, and a take-profit waits likewise. The executor stays `running`; `settlement_blocked_until` holds the first sellable date (computed with the venue calendar) and `executor.settlement_blocked(port)` says whether it still applies. A time-limit exit created before settlement waits the same way.
- **Price band.** A level, stop or target outside the day's band is rejected by the venue with its reason (`price ... is outside the daily band ...`); the executor records a warning (`take_profit order rejected: ...` on the runtime, `... closed` in the bar engine, whose reason is in `BacktestResult.orders`) and the remaining exits keep protecting the position.
- **No shorting.** A `sell` position, DCA or grid on a venue whose rules forbid short selling (`vn.hose`) is rejected before any order is sent: `close_type="failed"`, `reason="short selling not allowed on vn.hose"`. Pass `rules={"AAA": rules}` to `ExecutorStrategy` (the `BacktestConfig.markets` mapping) for the up-front check and tick/lot rounding; without it the engine refuses the fill with the same wording and the executor fails when it notices. The runtime always knows the rules.
- **HOSE has no stop order.** Stops, trailing stops and market-if-touched exits are emulated client-side and released as native orders, as described in [orders.md](orders.md).
- **At-close exits.** `time_limit_order="close"` uses an ATC order; ATC is a real HOSE session. VN30F positions can be short and use the same executors.

## Limits / not modelled

- Bar data cannot order events inside a bar; the executors inherit the engine's intrabar policy. The exit of a position is anchored at its first fill price; a DCA re-anchors at the average price.
- The bar engine's `Context` does not report why an order was refused, so an engine executor sees "closed" while the runtime sees the venue's reason (the engine's reason is in `BacktestResult.orders`). The engine counts new bars per symbol with `Context.view`, so a symbol that skips bars counts only its own.
- An executor whose protective exit is refused (for example by the price band) keeps running with a warning; it does not re-price the exit. A grid level whose orders keep being refused is disabled after three refusals.
- `stop_price` of a grid and the max-loss of a DCA are evaluated on completed bars (stop at close) or as a stop order; nothing models intrabar monitoring of a client-side barrier.
- `time_limit` in bars counts the executor's own symbol's bars; on tick feeds use a `timedelta`. A TWAP's status refreshes on market events and at the end of the run.
- Arbitrage and XEMM trade against the simulated quote at the instant of the event; queue position, latency and the exchange's own cross-venue transfer constraints are not modelled. Real cross-venue execution is not available (single venue per runtime node).
- Executors are not a sandbox and simulation results are not live execution. Vietnamese rule details (settlement days, price bands) come from the rules in `vietquant.markets` and stay configurable there; they are not verified against the source.
