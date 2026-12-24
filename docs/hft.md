# Tick-level (HFT) backtesting

`vietquant.hft` replays tick, level-2 (market-by-price) and level-3 (market-by-order) data with
**two clocks**, **queue-position models**, **latency models** and **exchange fill models**. It is
modelled on [hftbacktest](https://github.com/nkaz001/hftbacktest) (formulas cited below) and is
pure Python, stdlib only; NumPy is needed only for `vietquant.hft.accel`.

Money is `Decimal` at the edges (strategy calls, fees, cash). Inside, prices are integer **ticks** and
sizes integer **lots**. Every stochastic component takes an explicit seed.

## Event format and the two clocks

An `Event` is `(kind, exch_ts, local_ts, side, price, qty, order_id)` in integers.

| kind | meaning |
|---|---|
| `DEPTH` / `SNAPSHOT` | one price level; `qty` is the new absolute size, 0 deletes it |
| `CLEAR` | drop a side (`1` bids, `-1` asks, `0` both) |
| `TRADE` | a print; `side` is the aggressor (`1` buyer lifts asks, `-1` seller hits bids) |
| `ADD` `CANCEL` `MODIFY` `FILL` | market-by-order (L3); for `FILL`, `side` is the resting side |

`exch_ts` is when the exchange processed the event; `local_ts` is when your machine received it
(negative = seen by one side only). The exchange processor consumes events in `exch_ts` order and
matches your orders against *that* book; the strategy sees the book in `local_ts` order. The
difference is the feed latency.

```python
from decimal import Decimal
from vietquant.hft import Event, HftAsset, correct_event_order, depth_event, validate_event_order

tape = [
    depth_event(100, 110, 1, 10, 5),   # exchange 100, received 110
    depth_event(90, 120, 1, 10, 4),    # exchange clock goes backwards
    depth_event(130, 125, 1, 10, 3),   # received before it happened: clock skew
]
report = validate_event_order(tape)
print(report.exch_out_of_order, report.negative_latency)   # 1 1
fixed = correct_event_order(tape)                            # sorted by exchange time, local clock repaired
print(validate_event_order(fixed).ok)                        # True
```

`validate_event_order` only counts problems. `correct_event_order` sorts by exchange time and, with
`fix_negative_latency` / `monotone_local` (both default on), changes `local_ts`: look at the report
first and prefer fixing clock synchronisation at the source. `HftBacktest` itself sorts each clock
stably (`on_disorder="sort"`) or refuses disordered input (`on_disorder="raise"`).

A `local_ts` below its `exch_ts` (the local clock runs behind the venue's) would show the strategy
an event before it happened: a bid-sweeping print stamped 200 ns early lets the strategy cancel
ahead of it. `HftBacktest` therefore counts such events (`bt.disorder["negative_latency"]`,
`bt.negative_latency`), and with `on_disorder="sort"` raises their local stamp to the exchange stamp
(the `fix_negative_latency` repair of `correct_event_order`, without its sort; the count is in
`result.stats["negative_latency_events"]`). With `on_disorder="raise"` it refuses the tape. A
local clock stepping back between two events *of one exchange stamp* is not counted as disorder
(see the order of a block below). `vietquant hft calibrate` reports the minimum feed lag and flags a
negative one ([calibration](hft-calibration.md)).

### Loading data

| function | source |
|---|---|
| `events_from_runtime(events, asset, instrument=None)` | runtime `BookSnapshot`, `BookDelta`, `QuoteTick`, `TradeTick` (`ts_event` = exchange, `ts_init` = local) |
| `load_jsonl(path, asset, instrument=None)` | recorder files (`JsonlSink`) |
| `load_lake(lake, instrument, asset, start=None, end=None)` | a VietQuant `Lake` |
| `events_from_snapshots(snapshots, trades, asset, feed_latency_ns=0, feed_jitter_ns=0, seed=0)` | `market.book` snapshots plus trades |
| `load_csv(path, asset)` / `save_csv(events, path, asset)` | columns `kind,exch_ts,local_ts,side,price,qty,order_id` |
| `synthetic_events(asset=None, seed=0, duration_s=60.0, initial_price="100.00", depth=10, snapshot_interval_ms=10, feed_latency_ns=1_000_000, feed_jitter_ns=0, params=None)` | seeded L2 tape from the Hawkes flow of `vietquant.market.flow`; returns `(asset, events)` |
| `synthetic_l3_ops(seed, n_ops, ...)` + `l3_events_from_ops(ops, asset, ...)` | seeded market-by-order tape from `market.book.OrderBook` |

Snapshots become *differences* against the previous snapshot, so a periodic snapshot never looks
like a mass cancellation to a queue model. Trades without an aggressor get one inferred from the
shadow book (above mid buy, below sell, at mid the previous direction). Off-grid prices or sizes
raise `ValueError`.

`events_from_runtime` follows the runtime venue's book rules, so both engines see one book:

* **Block order.** A print and the depth change it caused carry one exchange stamp (a block time)
  but arrive as separate messages with different local stamps. Whichever arrived first, a print
  goes before the first change of its price and stamp that its volume can explain: the level the
  tape showed before, less this print and the ones placed before it, is still at least the size
  the change reports. A feed that sends the level after each match then keeps each print in front
  of its own change, and the end state of a block (one snapshot, or a snapshot and a best bid and
  offer with the same size) takes all prints of the block; if that end state raised the level, the
  prints go before the last change that lowered it (an iceberg showing a new part). Without a
  known level all prints of the stamp go first; a print at a price without a change in its stamp
  goes first, once. So a print that empties the queue ahead of an order is not counted twice (once
  by the clamp to the new size, once as a trade), also when a block has several prints at one
  price. A print that arrives after a change of a later block is first moved back to its own
  stamp. The runtime venue matches all prints of a block before its held changes, which is the
  same order for the feeds the adapters record; it cannot move a late print back.
* **Old news.** A snapshot or delta stamped *before* the last quote is clipped to the touch the
  runtime venue holds (`quote_onto_depth`): it cannot put a level through that touch, and the
  touch keeps its size. A late delta no longer leaves a better-than-touch level on the book.
* **Empty side.** A `QuoteTick` without a bid (or ask) clears that side.

Converting 120 000 runtime events (20-level snapshots, quotes, deltas and prints; 1.35 million tape
events) takes 0.82 s instead of 1.38 s, and `Order.copy` takes 0.18 µs instead of 0.70 µs (best of
four runs on one synthetic tape, same machine).

`HftAsset(symbol, tick_size, lot_size, multiplier, ladder=None)` defines the grid
(`HftAsset.from_instrument(instrument)`, `HftAsset.from_rules(rules)` for a market profile).

### Variable tick ladders

With a `ladder` (a `markets.base.TickLadder`, e.g. HOSE 10 / 50 / 100 VND by price band;
`HftAsset.from_rules(get_market("vn.hose"))` builds it) the integer unit is the **base tick**, the
greatest common divisor of the ladder steps (10 VND for HOSE; `asset.tick_size` holds it), and a price
is valid only if it is a multiple of the step of its own band. `asset.to_ticks(price)` and
`Depth.to_ticks` raise on prices that are on the base grid but off the ladder (10,010 VND is off:
the 10,000-49,950 band steps by 50), the loaders and every order entry (`submit_*`, `modify`,
including the integer `*_ticks` calls) validate the same way. `asset.tick_at(ticks)` gives the band's
step, `asset.step(ticks, n)` moves `n` valid prices up or down across band boundaries,
`asset.snap(ticks, buy)` rounds passively onto the ladder, `asset.is_valid(ticks)` tests a price.
`from_rules(rules, reference_price)` still freezes a run to the single tick of that price.
`MarketMaker` snaps its quotes with these. Plain integer arithmetic on ticks stays exact but may
produce an invalid price, which order entry rejects. The Hawkes generator `synthetic_events` quotes
on the base tick, so with a ladder asset keep its `initial_price` where the whole book stays in one
band (it raises otherwise); real feeds and scripted tapes may cross bands freely.

```python
from decimal import Decimal
from vietquant.hft import HftAsset
from vietquant.markets import get_market

hose = HftAsset.from_rules(get_market("vn.hose"))
t = hose.to_ticks(Decimal(10_000))                       # 1000 base ticks of 10 VND
print(hose.price(hose.step(t, 1)), hose.price(hose.step(t, -1)))   # 10050 9990
try:
    hose.to_ticks(Decimal(10_010))
except ValueError as exc:
    print("off ladder:", exc)
```

## Running a backtest

```python
from decimal import Decimal
from vietquant.hft import (
    ConstantLatency, FeeModel, HftBacktest, OrderType, ProbQueue, TimeInForce,
)
from vietquant.hft.data import synthetic_events

asset, tape = synthetic_events(seed=7, duration_s=30)
bt = HftBacktest(
    tape, asset,
    latency=ConstantLatency(entry_ns=2_000_000, response_ns=2_000_000),
    queue=ProbQueue.power(2.0),
    exchange="partial",
    fees=FeeModel(maker_bps="-1", taker_bps="3"),
    record_interval_ns=1_000_000_000,
)
bt.elapse(1_000_000_000)                                   # let the book fill
bid = bt.depth.best_bid_price
bt.submit_buy_order(1, bid, Decimal(1), TimeInForce.GTX)   # post-only
bt.wait_order_response(1)
print(bt.orders[1].status.name, bt.depth.best_bid_price)
while bt.elapse(100_000_000):                              # False once the tape is exhausted
    pass
result = bt.finish()
print(result.stats["num_fills"], result.stats["orders_by_status"])
```

`HftBacktest(events, asset, *, latency, queue, exchange, fees, initial_cash, record_interval_ns,
on_disorder)`

| member | meaning |
|---|---|
| `elapse(ns)` | advance the local clock; returns `False` when data and in-flight messages are exhausted |
| `wait_order_response(order_id, timeout_ns=-1)` | run until any response for the order reaches you; `True` if it did |
| `wait_next_feed(include_order_resp=False, timeout_ns=-1)` | run to the next local feed event |
| `submit_buy_order` / `submit_sell_order(order_id, price, qty, tif, otype, wait)` | `Decimal` price/size (floats are refused); `*_ticks` variants take integers |
| `cancel(order_id, wait=False)` | request cancel; rejected if the order already filled. `order.req` stays `CANCEL` until the cancel is answered (`CANCELED` or a reject): the ack of the NEW it overtook, or of an expiry, does not clear it |
| `modify(order_id, price, qty, wait=False)` | `qty` is the new total size; same price and smaller size keeps priority, otherwise priority is lost |
| `depth` | the book **as you currently see it** (`best_bid_tick`, `best_bid_price`, `bid_qty_at_tick`, `bid_levels(n)`, `mid_price`, ...) |
| `last_trades`, `clear_last_trades()` | local trade prints `(ts, aggressor, tick, lots)` |
| `orders`, `clear_inactive_orders()` | your view of orders; statuses lag the exchange by the response latency |
| `position`, `state` | position (lots) and cash as *received*; `exchange_state` is the exchange truth |
| `equity()`, `mid_price` | exchange-truth mark |
| `finish()` | an `HftResult` |

Order types: `OrderType.LIMIT` / `MARKET`; time in force `GTC` (rests), `GTX` (post-only: expires
if it would cross on arrival), `IOC`, `FOK`.

**Timeline of an order.** Sent at local `t`, processed by the exchange at `t + entry(t)` (the queue
is initialised from the *exchange* book at that instant), response received at
`t_exch + response(t_exch)`. Ties at one nanosecond: exchange feed, then arriving order, then local
feed, then response. A cancel that arrives after the order filled is rejected
(`counters["cancel_races_lost"]` counts these).

## Latency models

`LatencyModel` has `entry(ts, order)` and `response(ts, order)` in nanoseconds. A **negative entry
latency means the exchange rejects the request; you learn of it `|entry|` ns after sending.**

| class | behaviour |
|---|---|
| `ConstantLatency(entry_ns, response_ns)` | fixed |
| `IntpOrderLatency(rows, latency_offset_ns=0)` / `.from_csv` | rows `(req_ts, exch_ts, resp_ts)`; `entry` interpolates `exch-req` over `req`, `response` interpolates `resp-exch` over `exch`, clamped at the ends; a row with `exch_ts <= 0` is a rejection, giving `-interp(resp-req)`; the offset adds `o` to both latencies |
| `FeedLatency.from_events(events, mul_entry, offset_entry_ns, mul_resp, offset_resp_ns, window_ns)` | artificial order latency from the feed latency (one sample per window), as in hftbacktest's "Order Latency Data" tutorial; a negative feed latency (local clock behind the venue's) counts as 0, so on such a tape it is a lower bound |
| `CubicLatency(min_entry_ns, min_response_ns=None, jitter=0.5, jitter_clip=0.1, jitter_unit=10.0, seed=0)` | ABIDES: `min + (jitter / x**3) * (min / jitter_unit)`, `x ~ U(clip, 1)`; `quantile(q)` gives the closed-form quantile |

```python
from vietquant.hft import IntpOrderLatency, Order

model = IntpOrderLatency([(1000, 1100, 1150), (2000, 2300, 2400)])
order = Order(1, 1, 100, 1)
print(model.entry(1500, order), model.response(1700, order))   # 200 75
```

## Queue models

A resting order tracks `front`, the lots queued ahead. `new_order` starts it at the displayed size
of its price on the exchange book; trades at the price reduce it; a trade strictly through the price
fills outright.

* `RiskAverseQueue`: only trades move you forward, depth decreases merely clamp `front` to the new
  size (hftbacktest `RiskAdverseQueueModel`). It never fills on a shrinking level.
* `ProbQueue(prob)` (hftbacktest `ProbQueueModel`): a depth decrease not explained by trades,
  `chg = prev - new - cum_trade`, is split by `p = prob(front, back)`:
  `front = min(front - (1-p)*chg + min(back - p*chg, 0), new)`. With `f` lots in front and `b` behind:
  `power(n)`: `b^n/(b^n+f^n)`; `power2(n)`: `b^n/(b+f)^n`; `power3(n)`: `1-(f/(f+b))^n`;
  `log`: `ln(1+b)/(ln(1+b)+ln(1+f))`; `log2`: `ln(1+b)/ln(1+b+f)`. Evaluated with IEEE-754 semantics
  exactly as the Rust code (`p=1` at `f=0` and `p=0` at `b=0` follow from the formulas, `0/0` is
  NaN and absorbed by the NaN-aware `min`, a negative `front` goes through the formulas unchanged). Constructors: `ProbQueue.power(n)`, `.power2`, `.power3`,
  `.log()`, `.log2()`, or any `prob(front, back) -> float`.
* `FrontQueue` (optimistic: nothing ahead) and `StrictCrossQueue` (infinite queue: fills only on a
  strict trade-through or a crossed book; the accelerated-backtest rule).
* `L3FifoQueue`: exact FIFO on market-by-order data. Your order joins behind every feed order at its
  level; when a feed order is filled, your orders **ahead of it in the FIFO and at better prices**
  are filled; a feed modify that raises size or changes price goes to the back.

`make_queue("risk_averse" | "front" | "strict" | "l3" | {"model": "prob", "fn": "power2", "n": 2})`
builds one from config. Custom models implement `new_order`, `on_trade`, `on_depth`, `filled_lots`.

## Exchange models and fees

* `NoPartialFill`: orders fill whole. A resting order fills when a trade prints through it, when the
  queue at its price is exhausted, or when the opposite book crosses it; a marketable order fills in
  full at the best opposite price regardless of displayed size (hftbacktest's acknowledged simplification).
* `PartialFill`: at a trade at the order's price the fill is the executable queue excess
  (`round(-front)` lots) capped by the remaining size; marketable orders walk the displayed levels
  (IOC to its limit then expires, FOK only if the whole size is there, a marketable GTC sweeps the
  strictly better levels and trades the rest at its limit price, a market order sweeps up to 100
  ticks from the touch).
* `PartialFill(liquidity_cap=True)` (config `"partial_capped"`) is a VietQuant extension: a trade's
  size is a budget shared by the orders it reaches and a crossing fills at most the crossed displayed
  size.

Resting orders fill at their own price as makers; marketable orders at the touched price as takers.
A resting order fills (a) when a trade prints strictly through its price (whole remainder),
(b) when a trade at its price exhausts the queue ahead, (c) when the opposite *best* moves through
it (a better best bid at or above a resting ask, a better best ask at or below a resting bid).
Depth changes alone never fill an order, as in hftbacktest.
`FeeModel(maker_bps, taker_bps, sell_tax_bps, per_lot, min_fee)`: negative bps is a rebate;
`FeeModel.from_rules(rules)` takes commission and sell tax from a `MarketRules` profile.

## Market-impact overlay

A replayed feed ignores your orders: without the overlay the same displayed liquidity fills every
crossing order you send. `HftBacktest(..., impact=ImpactModel(...))` (config key `"impact"`, dict or
`null`) is opt-in; with `impact=None` (default) results are identical to before.

```python
from vietquant.hft import ImpactModel, PartialFill
bt = HftBacktest(tape, asset, exchange=PartialFill(),
                 impact=ImpactModel(recovery_ns=1_000_000_000,
                                    shift_ticks_per_lot=0.5, decay_ns=5_000_000_000))
```

* **Depletion** (`consume=True`, default). Every lot a *taker* fill of yours (market, marketable
  limit, IOC/FOK) takes from a level is removed from that level of the exchange book, so the next
  order sweeps a thinner book (`NoPartialFill` removes at most the displayed size of the touched
  level). `recovery_ns` returns the lots that many ns after the fill; `None` returns them only when
  the feed updates that level. A `DEPTH`/`SNAPSHOT` for the level (or a `CLEAR` of its side) replaces
  the book with the feed's value and cancels the pending return; a return that would cross the
  book (the feed moved the other side through the level meanwhile) is dropped. Passive fills are
  not depleted: the feed's own size changes already contain the trades that filled them.
* **Queue positions.** Your resting orders at a depleted or restored level see the change as an
  ordinary depth change in their queue model (a decrease clamps or moves `front` as a feed cancel
  would; a return behind the queue never moves it).
* **Visible depletion** (`visible=True`, default `False`). The strategy's `depth` shows each
  depletion and each return one feed latency after it happens on the exchange (the `local_ts -
  exch_ts` of the latest exchange-feed event). A local feed update of a level stamped with exchange
  time `tx` drops the adjustments made before `tx` (the exchange book voided them then) and keeps
  later ones on top of the feed value. Needs `consume=True`.
* **Transient price impact** (Obizhaeva-Wang, exponential kernel). With `S` the signed price
  displacement in ticks, a taker fill of `n` lots at book price `p` and time `t` executes at
  `p + side * floor(side * S(t-) + g * n / 2 + 0.5)` ticks (`g = shift_ticks_per_lot`; half a
  tick rounds away from the touch, so a sell mirrors a buy), never beyond its limit price and
  never below 1 tick; afterwards `S += side * g * n`, and
  `S(t) = S(t0) * exp(-(t - t0) / decay_ns)`. A buy after a sell therefore pays less. Fees use the
  shifted price.
* `consume=False` with `shift_ticks_per_lot > 0` gives price impact alone. Each key is validated
  (`impact.recovery_ns`, `impact.consume`, `impact.shift_ticks_per_lot`, `impact.decay_ns`).
* Scope: the exchange book only (the strategy's `depth` still shows the feed, you know your own
  fills); market-by-price feeds and non-L3 queue models (market-by-order tapes and `L3FifoQueue`
  raise `ValueError`). The equity mid is marked on the depleted book. Calibrate `g` and the decay
  time against your own fills; they are model parameters, not market facts.

## Statistics

`HftResult.stats` (also `result.to_dict()`): `pnl`, `final_equity`, `fees`, `sharpe`, `sortino`,
`max_drawdown`, fills (`num_fills`, `maker_fills`, `taker_fills`, `traded_lots`), `fill_ratio` (orders
that executed anything), `qty_fill_ratio`, `orders_by_status`, queue stats (`resting_orders`,
`queue_fill_ratio`, `mean_queue_ahead_lots`, `median_wait_to_fill_ns`), `cancel_rejects`,
`cancel_races_lost`, mean entry/response latency. Sharpe/Sortino use equity *increments* per
`record_interval_ns` bucket annualised with `sqrt(365 days / interval)`; the default assumes
continuous time, so for a venue open a few hours a day pass your own `periods_per_year` to
`vietquant.hft.stats.build_result`. They are `vietquant.analytics.sharpe_ratio` and `sortino_ratio` of
the increments (sample standard deviation, `None` for fewer than two increments or a flat series);
`max_drawdown` is in currency units (`analytics.max_drawdown_amount`), not a fraction.

## Accelerated screening (needs NumPy)

`precompute_fills(events, asset, interval_ns, entry_latency_ns)` reduces an L2 tape to per-window
thresholds (hftbacktest's "Accelerated Backtesting" rule): a bid at `p` fills iff
`p >= min(lowest best ask, lowest sell-trade price + 1 tick)`, an ask iff
`p <= max(highest best bid, highest buy-trade price - 1 tick)`. `sweep_market_maker(grid, half_spreads,
qty_lots, max_position)` then evaluates thousands of symmetric quoters at once. No queue, no partial
fills, no response latency: screen here, confirm with `HftBacktest`.

## CLI

`vietquant hft run CONFIG [--json] [--out FILE]`, `vietquant hft synth OUT.csv`,
`vietquant hft validate TAPE.csv`, `vietquant hft fees` (what fees do to a touch-joining maker; see
[Market-making fees and the spread](market-making-fees.md)) (the module is `vietquant.cli.hft`). Config keys: `data` (`source`
synthetic/lead_lag/csv/jsonl; `local_latency_ns` re-stamps a recording's local clock), `asset` (grid or `market` +
`reference_price`), `latency` (`constant`, `intp`, `feed`, `cubic`), `queue`, `exchange`, `fees`
(object or `"market"`), `funding`, `impact`, `refs` (reference feeds of other venues the strategy reads but does not
trade; see [Cross-venue market making](cross-venue.md)), `initial_cash`, `record_interval_ns`, `strategy`
(`{"name": "market_maker", ...}`, `{"name": "touch_maker", "qty_lots": 1, "max_position": 5}` (post-only,
joins the best bid and ask), `{"name": "cross_maker", "ref": ..., ...}` or
`{"callable": "pkg.mod:fn", "params": {...}}`; see `vietquant.hft.strategies`;
`cross_maker_params(params, asset)` turns the parameters of the runtime `cross_venue_maker` (seconds,
`Decimal` sizes) into those of the tick maker (nanoseconds, lots), so a config runs in both engines
with every control, and `max_feed_lag_ns` (default 2 s) pulls both quotes at a wake-up while the
latest depth event of the traded book or of the reference is older than that on the local clock
(`bt.current_timestamp` minus its exchange stamp), counted in `lag_pulls`; `bt.feed_ts_ns` and
`bt.ref_feed_ts_ns(name)` are those stamps). The
synthetic generator makes the example run offline:

```python
from vietquant.hft.config import run_config

result = run_config({
    "data": {"seed": 4, "duration_s": 20, "flow": {"limit_rate": 40.0, "market_rate": 30.0}},
    "latency": {"model": "cubic", "min_entry_ns": 500_000, "seed": 2},
    "queue": {"model": "prob", "fn": "log2"},
    "exchange": "partial",
    "strategy": {"name": "market_maker", "half_spread_ticks": 1},
})
print(result.stats["num_fills"], result.stats["resting_orders"])
```

## Performance

Reproduce with `uv run --no-sync --with hftbacktest python benchmarks/hft/bench.py` (without
`--with hftbacktest` the hftbacktest rows are omitted; see `benchmarks/hft/README.md`). Measured on
macOS 26.5.1, Apple silicon (arm64), CPython 3.11.15, hftbacktest 2.4.4, seed 1, best of 3, a
680,405-event L2 tape (86,646 trades) from the Hawkes flow generator; "tape events/s" is tape length
over wall time (each event is applied once per clock, so the engine does about twice that many book
updates):

| scenario | seconds | tape events/s |
|---|---|---|
| vietquant feed only (no orders) | 0.46-0.76 | 0.9-1.5 M |
| vietquant market maker, RiskAverse + NoPartial (1,441 fills) | 0.56-0.61 | 1.1-1.2 M |
| vietquant market maker, Prob power(2) + Partial (1,643 fills) | 0.59-0.64 | 1.1-1.2 M |
| vietquant L3 feed replay, `L3FifoQueue` (200k ops, 209k events) | 0.37-0.42 | 0.5-0.56 M |
| vietquant `precompute_fills` (100 ms windows) | 0.38-0.40 | 1.7-1.8 M |
| vietquant `sweep_market_maker`, 1,000 parameter sets x 1,201 windows | 0.018 | - |
| hftbacktest feed only | 0.036 | 18.9 M |
| hftbacktest risk_adverse + no_partial, same strategy | 0.098 | 6.9 M |
| hftbacktest power_prob(2) + partial, same strategy | 0.107 | 6.3 M |

The ranges are two full runs on a busy laptop (the feed-only row varied most); the hftbacktest
numbers are from the same run as the slower VietQuant ones. Both engines produce the same number of
filled orders on this strategy (1,441 and 1,643). hftbacktest's core is compiled and much faster:
on this tape about 14x on the feed alone and about 6x with the strategy (where the Python-driven
strategy loop is a large share of its time). The tape is dominated by cheap depth updates with two
resting orders; a strategy holding many orders or a busier book will be slower, and your numbers will
differ.

### Optional native core

`HftBacktest(..., native=None)` runs the whole replay loop (both feeds, resting-order matching,
queue updates, in-flight messages, equity probes) in the optional Rust core `vietquant_core` when it
is installed. The strategy API is unchanged: your Python code still calls `elapse()`, `submit_*`,
`cancel` and reads `depth`, `orders` and `position`; the core only takes over what happens between
those calls. Build it with `maturin develop --release -m rust/vietquant-core/Cargo.toml`.

* `native=None` (default) uses the core when it is built, `VIETQUANT_NATIVE` is not `0` and the
  run is supported; otherwise the Python engine runs. `native=False` forces the Python engine (the
  reference); `native=True` raises `ValueError` instead of falling back. `bt.native` tells which
  one ran and `bt.native_reason` why the Python engine runs (`None` when the core runs): the
  configuration the core does not implement, a core that is not installed or is disabled, or
  `"native=False"`.
* The core carries an interface number (`vietquant_core.PROTOCOL`), raised whenever a binding or
  a result of the core changes; a build of another number (for example one made from older
  sources) is refused with the build command. With `native=None`
  the Python engine then runs and a `RuntimeWarning` says so; with `native=True` you get the
  `ValueError`. Rebuild after updating VietQuant.
* A Rust panic, which would mean a bug in the core, raises `PanicException` in Python (a
  `BaseException`) instead of ending the process.
* Supported natively: market-by-price events (depth, snapshot, clear, trade), `RiskAverseQueue`,
  `FrontQueue`, `StrictCrossQueue`, `ProbQueue` with the stock `power`/`power2`/`power3`/`log`/`log2`
  functions, `NoPartialFill`, `PartialFill` (also `liquidity_cap=True`) and `ConstantLatency`
  (including negative entry latency). Market-by-order tapes, `L3FifoQueue`, custom queue or
  probability functions, `IntpOrderLatency`/`FeedLatency`/`CubicLatency` and custom exchange models
  run in Python.
* The market-impact overlay (above) runs natively too (`ImpactModel` is passed to the core); the
  decay uses `vietquant.hft.impact.exp_neg`, built from IEEE `+ - * /` only, so the Rust and Python
  prices are bit-identical. `tests/test_hft_impact.py` repeats the native comparison for every
  overlay setting.
* Results are identical, not just close: `tests/test_hft_native.py` replays the same tapes and a
  seeded random order flow (limit, market, IOC, FOK, post-only, cancel, modify, rejected-on-entry,
  disordered tapes) through both engines for every queue family and exchange model and compares
  fills, order logs, local order states, positions, cash, fees, equity samples, last trades, depth
  and the resting orders' queue positions (floats bit for bit), `bt.feed_ts_ns` (so a feed-age
  guard such as `max_feed_lag_ns` behaves the same), plus the result statistics.
  The float queue formulas run the same operations in the same order as the Python code; they
  call the platform `pow`/`log`, as Python does.
* Differences you can see: `bt.depth.bids` / `.asks` return copies, `bt.x_orders` is a snapshot
  built on access, and the exchange book is not a `Depth` object (it has the same read methods).
  The fee/cash arithmetic stays in `Decimal` in Python, so a run with very many fills spends part
  of its time there.

Measured on the machine above while it was busy (load average about 19, so absolute numbers are
pessimistic and noisy; two full runs, best of 3 and best of 5), same tape, same strategy, same
`native=False`/`True` runs of the code in `benchmarks/hft/bench.py`:

| scenario | Python engine | native core | speedup | hftbacktest 2.4.4 |
|---|---|---|---|---|
| feed only (no orders) | 0.76-0.84 s | 0.13-0.18 s | 4.3-6.7x | 0.04-0.07 s |
| market maker, RiskAverse + NoPartial | 0.93-1.57 s | 0.28-0.34 s | 2.7-5.6x | 0.16-0.18 s |
| market maker, Prob power(2) + Partial | 1.38-1.98 s | 0.21-0.23 s | 6.0-9.4x | 0.12-0.21 s |

So the native path closes much of the gap but not all of it: against hftbacktest it is about 1.1x to
2.2x slower on the market-maker rows and about 2.5-4x slower on the feed alone. The feed-only
native time includes building the core, which reads the 680k Python `Event` tuples into Rust (the
engine takes a list of Python objects, hftbacktest a NumPy array); how it splits between building
and replaying was not measured on this tape. In the strategy rows the remaining time is mostly the
Python strategy loop and per-fill `Decimal` fee accounting.

A later run of the same script in the review sandbox (same machine, best of 3, without hftbacktest,
load average rising from 7 to 22 during the run, so slower than the table) gave: feed only 1.186 s
Python and 0.323 s native, RiskAverse + NoPartial 2.462 s and 0.498 s, Prob power(2) + Partial
2.670 s and 0.428 s, with the same 1,441 and 1,643 fills in both engines. Speedups depend heavily on the strategy: a loop that touches the
book or orders on every step is bound by Python call overhead, not by the core. The rows are not
statistically controlled (single laptop, concurrent load); rerun the benchmark on a quiet machine
before quoting them.

## Cross-check against hftbacktest

`tests/test_hft_vs_hftbacktest.py` runs one requoting strategy (a post at the best bid and ask,
replaced when the touch moves, position cap) on one deterministic synthetic L2 tape in
`vietquant.hft` and in hftbacktest 2.4.4 (`HashMapMarketDepthBacktest`), and compares the strategy's
position at every step, every order's final status and executed size, and the final position and
cash. It is skipped when hftbacktest is not installed; run it with
`uv run --no-sync --with hftbacktest pytest tests/test_hft_vs_hftbacktest.py`. Covered and
identical: `RiskAverseQueue` vs `risk_adverse_queue_model`; `ProbQueue.power(1..3)`, `.power2(2, 3)`,
`.power3(2, 3)`, `.log()`, `.log2()` vs the matching `*_prob_queue_model*`; `NoPartialFill` vs
`no_partial_fill_exchange`; `PartialFill` vs `partial_fill_exchange` (1-lot and 3-lot orders, the
latter with genuine partial fills); constant order latency (0/0, 0.3 ms/2 ms, 5 ms/1 ms, 1 ms/1 ms)
with and without a 0.5 ms feed latency.

Where the two intentionally differ (the cross-check works around each):

* hftbacktest's `PartialFillExchange` removes an order from its book only when a fill is *strictly*
  larger than the remaining size, so a fill of exactly the remaining size leaves a `FILLED` order
  resting and the next trade at that price makes `elapse` fail with `InvalidOrderStatus`. VietQuant
  removes the order. The test sends 1e-9-lot-smaller orders to hftbacktest to avoid its bug; cash then
  agrees to 1e-6 relative.
* hftbacktest's strategy-side state (`position()`, `state_values()`) applies only the *last* fill of an
  order and only when it is `FILLED`, so partial fills never reach it. VietQuant's `position` and
  `state` apply every fill when its response arrives. The test rebuilds hftbacktest's position from each
  order's `qty - leaves_qty` and skips the cash comparison for multi-lot orders.
* hftbacktest forces the response/request bus to stay in order (`timestamp = max(timestamp, latest)`);
  VietQuant lets requests overtake each other under variable latency (a cancel can arrive before its
  order). With constant latency they behave identically.
* `modify(qty)`: hftbacktest treats the new quantity as the new remaining size; VietQuant as the new
  total size (equal for an order with no fills).
* Not checked against hftbacktest: IOC/FOK/market orders, `IntpOrderLatency` tables, L3 queue and
  fees (the L3 queue is checked against `market.book.OrderBook` instead).
* VietQuant's `PartialFill(liquidity_cap=True)` has no hftbacktest counterpart.

## Limits / not modelled

* No market impact by default: your orders never change the replayed book, and the same displayed
  liquidity can fill repeated crossing orders. Switch on `impact=ImpactModel(...)` (above) for
  depletion and transient price impact; it is a stylised model (own taker flow only, one
  displacement for all levels, no permanent impact, no effect on other participants).
* Queue models are statistical approximations; calibrate against your own fills (hftbacktest's
  "backtest vs live discrepancy" checklist: latency first, then queue model, then size).
* `L3FifoQueue` assumes the feed's executions are the counterfactual's; after our fill the feed's
  later fills are not reduced by our size. HOSE/HNX do not publish public market-by-order data
  (not verified against the source); L3 is for futures/crypto vendor feeds.
* Order requests may overtake each other under variable latency (a cancel can arrive before its
  order and then be rejected). That is intentional.
* One traded instrument and one lot grid per run (the tick grid may be a band ladder); other
  venues enter only as read-only reference feeds (`refs=`). Session phases (ATO/ATC auctions,
  daily price limits, T+n) are not modelled here: use `vietquant.market` and the bar engine for those.
* Simulation results are not live execution.
