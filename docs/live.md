# Live trading: the event runtime

`vietquant.runtime` runs a strategy against a stream of events and keeps the machinery around it — clock, order management, pre-trade risk, accounting, a venue and a recorder — identical whether the events come from a file, a synthetic generator, a public WebSocket feed or a broker. A **trading node** builds all of it from one JSON config and runs it in one of four modes:

| Mode | Events | Clock | Orders go to |
|---|---|---|---|
| `backtest` | Replayed: synthetic or CSV bars, recorded JSONL files, or events you pass in | Simulated; time moves with the data | The simulated venue |
| `paper` | Real feeds from [providers](providers.md) | Wall clock | The same simulator (`venue.type: "paper"`), or a paper/practice broker (`"broker"`) |
| `testnet` | Real feeds | Wall clock | A broker's test network (`venue.type: "broker"` with a paper-trading provider); see [crypto perpetuals](live-crypto.md) |
| `live` | Real feeds | Wall clock | A real broker, behind an explicit guard (see [Live mode](#live-mode-and-its-guard)) |

Simulation and paper trading are not live trading: paper fills come from a model of the book, not from an exchange (see [Limits](#limits-and-what-is-not-modelled)). No real brokerage account was exercised while writing this guide.

For a guided run, follow [Tutorial 12](tutorials/12-paper-trading.md).

## Architecture

```mermaid
flowchart LR
  feed[feeds<br/>provider streams] --> bus
  replay[replay<br/>files · bars · events] --> bus
  bus((bus)) --> strat[strategies]
  strat -- order --> risk[risk engine]
  risk -- accepted --> oms[OMS<br/>order state machine]
  risk -. rejected .-> oms
  oms --> venue[venue<br/>sim · paper · broker]
  venue -- order and fill reports --> oms
  oms --> acct[accounting<br/>cash · positions · PnL]
  acct --> bus
  bus --> rec[recorder<br/>JSONL · Parquet lake]
  cache[cache<br/>latest state] --- bus
```

Per timestamp the runtime does, in this order:

1. Ends the previous instant (`Strategy.on_instant`), advances the clock (timers due at or before the new time fire first) and releases due T+n settlements.
2. Lets the venue match the new market data. Fills reach the OMS and the ledger before any strategy sees the data.
3. Updates the cache and the ledger's marks.
4. Publishes the events to the strategies.

So an order created while handling data at time `t` can first execute against data at a later time: no strategy trades on information it could not have had. Handlers are synchronous. Events published from inside a handler are queued and delivered after the current event has reached all its handlers; delivery order is fixed (ascending priority, then subscription order), so the same input always gives the same call sequence. One event and the events its handlers cause may come to at most 1,000,000 deliveries (`Bus.max_cascade`); past that the run stops with an error naming the event, as a strategy that re-sends an order a venue with no latency rejects at once would otherwise loop forever.

When a backtest runs out of data it runs the clock on to the last order or fill report still on its way, so a fill made at the last events reaches the strategy, the ledger and the result; timers due before it fire too.

The recorder subscribes last, after every strategy handler.

## One code path, and where it stops

The same `Runtime` object runs a backtest (`run(events)` with a simulated clock) and a paper or live session (`process(events)` fed from feeds with a wall clock). A strategy written against `vietquant.runtime.strategy.Strategy` does not change between them.

**Parity with the bar engine.** A bar strategy (the `vq.Strategy` used by `vietquant lab backtest`) wrapped in `BarStrategyAdapter` and run on the simulated venue reproduces `run_backtest`: the same fills (symbol, side, quantity, price, timestamp, fee), the same equity curve, cash and final positions. `tests/test_runtime_parity.py` pins this for `sma_crossover`, `zscore_reversion`, `xs_momentum`, `inverse_volatility` and `buy_and_hold`, and for a run with fixed-bps slippage and a participation cap. [Tutorial 12](tutorials/12-paper-trading.md) shows the comparison from the command line.

What differs from the bar engine, deliberately:

- The engine's opt-in `markets` rules (fill windows, price bands, locked limits, T+n) are not applied inside the venue. Lot, tick, band, session and settlement checks happen before the order is sent, in the risk engine.
- When equity reaches zero the engine cancels everything and stops. The runtime keeps running and only stops calling the bar strategy.
- `on_fill` of a bar strategy runs before the current bar is appended to the history it sees, because fills are produced before the bar is delivered.
- `Context.order*` rounds with the finest tick of the venue's ladder and its lot size.
- The node supports fixed-bps slippage (`venue.slippage_bps`) and a participation cap; other slippage models (for example `sqrt_impact`) are lab-config only. Costs come from the market rules, or from `venue.commission_bps` / `sell_tax_bps` for synthetic and CSV replays.

Event strategies that trade ticks or books have no bar-engine counterpart; backtests of them are as good as the tick matching model below. Paper trading additionally differs from a replay of its own recording: timers and venue latency run on the wall clock, so the same quotes can produce different orders (see the tutorial).

## Events

Every feed, venue and recorder speaks one schema, `vietquant.runtime.events`. Events are frozen dataclasses with two nanosecond UTC timestamps: `ts_event` (when it happened at the source) and `ts_init` (when VietQuant created it: receive time for live feeds, simulated time in replay). Engines order by `ts_init`, which makes it the causal clock. Prices and sizes are exact `Decimal`. `instrument` is `"VENUE:SYMBOL"`, for example `BINANCE:BTCUSDT`, `HOSE:HPG`, `OANDA:EUR_USD`.

| Kind | Fields (besides `ts_event`, `ts_init`) |
|---|---|
| `trade` | `instrument`, `price`, `size`, `aggressor`, `trade_id` |
| `quote` | `instrument`, `bid`, `bid_size`, `ask`, `ask_size` |
| `book` | `instrument`, `bids`, `asks` (levels as `[price, size]`), `sequence` |
| `book_delta` | `instrument`, `side`, `price`, `size` (0 removes the level), `sequence` |
| `bar` | `instrument`, `interval`, `open`, `high`, `low`, `close`, `volume`; closed bar stamped at its close |
| `status` | `instrument`, `status` (`trading`, `halted`, `pre_open`, `auction`, `closed`), `reference`, `floor`, `ceiling`, `detail` |
| `order` | `client_order_id`, `instrument`, `state`, `side`, `quantity`, `order_type`, `price`, `filled`, `venue_order_id`, `reason` |
| `fill` | `client_order_id`, `instrument`, `side`, `price`, `quantity`, `fee`, `liquidity`, `trade_id` |
| `position` | `instrument`, `quantity`, `average_price`, `settled`, `realized_pnl` |
| `account` | `currency`, `cash`, `equity`, `buying_power`, `margin_used` |
| `timer` | `name` |
| `log` | `level`, `message`, `source`, `data` |

The first six are market data; the recorder keeps them by default. `to_dict()` and `event_from_dict()` round-trip an event through JSON without loss (decimals as strings). Order states: `submitted`, `accepted`, `partially_filled` and the terminal `rejected`, `filled`, `canceled`, `expired`. The OMS refuses transitions the state machine does not allow, and ignores exact repeats and duplicate fills.

## Writing an event strategy

Subclass `vietquant.runtime.strategy.Strategy`. Override the hooks you need; only overridden hooks are wired to the bus.

| Hook | Called |
|---|---|
| `on_start()` / `on_stop()` | Once, before the first event / after the last |
| `on_trade`, `on_quote`, `on_book`, `on_bar`, `on_status` | Market data for the strategy's `instruments` (or anything it `subscribe`s to) |
| `on_order(event)` / `on_fill(event)` | State changes and fills of the strategy's own orders, including risk rejections |
| `on_timer(event)` | A timer set with `set_timer` or `set_alarm`; `event.name` is the name you gave |
| `on_instant(ts_ns)` | After all events stamped `ts_ns` were delivered |

Actions: `submit(instrument, side, quantity, order_type="market", price=None, tif="day")` returns the client order id (a rejected order still has an id; its `REJECTED` event carries the reason, and passing the same `client_order_id` again is idempotent), `cancel(id)`, `cancel_all(instrument=None)`, `subscribe(instrument, kinds)`, `set_timer(name, interval_ns, start_ns=None, stop_ns=None)`, `set_alarm(name, at_ns)`, `cancel_timer(name)`, `log(message, level="info", **data)`. State: `self.cache` (latest quote, trade, book, status, bars, orders, positions, fills), `self.portfolio` (the ledger: `quantity`, `equity`, `buying_power`, …) and `self.clock.now_ns`. Quantities and prices are `Decimal`, `int` or numeric strings; floats are rejected.

```python
from decimal import Decimal

from vietquant.markets import get_market
from vietquant.runtime.events import QuoteTick
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.rules import RulesRegistry
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues.sim import SimulatedVenue


class BuyTheDip(Strategy):
    """Buy 1 unit when the mid falls 0.5% below its running high; sell it back above the high."""

    name = "buy_the_dip"

    def on_start(self):
        self.high = None

    def on_quote(self, event: QuoteTick):
        mid = (event.bid + event.ask) / 2
        self.high = mid if self.high is None else max(self.high, mid)
        held = self.portfolio.quantity(event.instrument)
        if held == 0 and mid < self.high * Decimal("0.995"):
            self.submit(event.instrument, "buy", 1)
        elif held > 0 and mid >= self.high:
            self.submit(event.instrument, "sell", held)


def quote(i, mid):
    ts = 1_800_000_000_000_000_000 + i * 1_000_000_000
    mid = Decimal(mid)
    return QuoteTick(ts_event=ts, ts_init=ts, instrument="SIM:XYZ", bid=mid - Decimal("0.01"),
                     bid_size=Decimal(5), ask=mid + Decimal("0.01"), ask_size=Decimal(5))


rules = RulesRegistry({"*": get_market("crypto.spot")})
runtime = Runtime(rules=rules, venue=SimulatedVenue(rules), initial_cash=Decimal(10_000))
runtime.add_strategy(BuyTheDip(instruments=["SIM:XYZ"]))
mids = ["100", "101", "100.2", "100.1", "100.6", "101.2", "101.5"]
runtime.run(quote(i, m) for i, m in enumerate(mids))
for fill in runtime.cache.fills():
    print(fill.side.value, fill.quantity, fill.price, fill.fee)
print(runtime.accounting.equity)
```

```text
buy 1 100.21 0.10021
sell 1 101.19 0.10119
10000.77860
```

Each order was sent on the quote that triggered it and filled against the next one; the fee is 10 bps of the notional from the `crypto.spot` rules.

To use a strategy from a config, register it under a name before building the node: `vietquant.runtime.strategy.register_strategy("my_strategy", MyStrategy)`, then reference `{"name": "my_strategy", "params": {...}}`. Params become constructor keyword arguments. Registration lives in the process, so a custom strategy runs from your own script (see the tutorial), not from the bare CLI.

### Built-in strategies

| Name | What it does |
|---|---|
| `bar:<name>` | Any bar strategy from `vietquant lab strategies` (or a plugin) through `BarStrategyAdapter`, on `bar` events |
| `market_maker` | Quotes a bid and an ask around the mid every `refresh_s` seconds, snapped to the tick ladder and skewed by `skew_bps_per_unit` per unit of inventory; params `instrument`, `half_spread_bps`, `quote_size`, `max_position`, `skew_bps_per_unit`, `refresh_s` |
| `twap_executor` | Works a parent order evenly over `duration_s` in `slices` child orders, market or limit at the touch; params `instrument`, `side`, `quantity`, `duration_s`, `slices`, `order_type`, `limit_offset_bps`, `tif` |
| `algo_executor` | Works parent orders with the bar engine's execution algorithms (VWAP, POV, iceberg, spread-gated, TWAP) on bar events; params `algo` (a spec, see [Execution algos](#execution-algos)), `by_tag`, `max_child_qty`, `band`, `min_quantity`, `parents` (list of `{"instrument", "side", "quantity", "limit"?, "tag"?}` started at the first instant with a price) |
| `cross_venue_maker` | Quotes `instrument` post-only around the mid of `reference` (another venue) times a slow average of the price ratio, skewed against inventory; replaces a quote once its target moves `requote_ticks` ticks, pulls both quotes while the reference mid is unchanged for `max_ref_age_s` or while the latest traded-instrument quote or book event or the latest reference quote is more than `max_feed_lag_s` (default 2, 0 = off) old on the node clock, `now - ts_event`, which covers late, queued and silent feeds (counted as `lag_pulls` in the status line), holds a side for `retry_s` after a rejection, and logs a status line every `report_s`; params `instrument`, `reference`, `half_spread_bps`, `quote_size`, `max_position`, `skew_bps`, `basis_halflife_s`, `warmup_s`, `requote_ticks`, `max_ref_age_s`, `max_feed_lag_s`, `timer_ms`, `report_s`, `retry_s`; see [cross-venue](cross-venue.md#paper-trading-on-live-feeds) |
| `webhook` | Turns authenticated TradingView-style JSON alerts into orders through the risk engine; params `secret` or `secret_env`, `mode`, `allow_symbols`, `max_qty`, `max_target_percent`, `rate_limit`, `window_s`, `require_timestamp`, `venue`; see [operations](operations.md#4-webhook-intake) |

`market_maker` and `twap_executor` are examples of the strategy API, not production algorithms.

## Node config reference

A node config is one JSON object. Unknown keys are errors that name the field. Money values are strings or integers; floats are rejected.

| Key | Meaning |
|---|---|
| `description`, `name` | Free text; `name` labels the node on the API server |
| `mode` | `backtest`, `paper` (default), `testnet` or `live` |
| `market` | Market-rules id used for every instrument (see [markets](markets.md)), for example `crypto.spot` |
| `markets` | Rules per venue prefix, for example `{"HOSE": "vn.hose"}`; an exact instrument id also works as key |
| `account` | `currency` (default: the rules' currency, else `USD`), `initial_cash` (default `"100000"`), `sync_from_broker` (default `true`; broker venues only), `oms` (`netting`, the default, or `hedging`: separate long and short legs per instrument; simulated and paper venues only) |
| `venue` (simulation-only keys) | `reject_prob` / `reject_seed` (a seeded share of orders refused when they reach the venue), `plo`, `negotiated`, `odd_lot` (the extra order boards): the lab's `execution.*` keys and parsing, placed under `venue`; a broker venue rejects them and `account.oms` with an error, because the broker decides |
| `financing` | Interest, cash interest, borrow fees and perpetual funding booked by the ledger, with the lab's keys (`margin_apr`, `cash_apr`, `day_count`, `borrow`, `default_borrow`, `funding`); `borrow` and `funding` are keyed by bare symbol (every known instrument with that symbol) or by instrument id. `locate` and `cash_settlement` are rejected; see [Financing, funding and margin](#financing-funding-and-margin) |
| `margin` | Margin model and margin-call policy with the lab's keys (`initial`, `maintenance`, `futures_maintenance_ratio`, `warn`, `buffer`, `order`, `liquidation_fee_rate`); a call sends reduce-only market orders through the risk engine |
| `feeds` | Paper/testnet/live: list of `{"provider", "symbols", "channels", "options"}`; `channels` from `trades`, `quotes`, `book`, `bars`, `status`, `funding` (default `["trades"]`); `options` go to the provider constructor, for example `{"base_url": "https://data-api.binance.vision"}` |
| `replay` | Backtest data, one or more of `synthetic`, `csv`, `files`, plus `start` / `end` (ISO-8601 with offset) |
| `venue` | See [Venues](#venues) |
| `strategies` | List of `{"name", "params", "instruments", "id"}`; `instruments` default to the replayed instruments |
| `risk` | See [Risk engine](#risk-engine-and-kill-switch) |
| `protections` | Trading locks after a bad run: a list of `{"method": "CooldownPeriod" \| "StoplossGuard" \| "MaxDrawdown" \| "LowProfitPairs" \| "ConsecutiveLimitDownGuard", ...}` specs, or `{"protections": [...], "bar_ns": n}`; see [Protections and notifications](#protections-and-notifications) and [operations](operations.md) |
| `notify` | Webhook / Telegram notifications for fills, rejections, protection locks and the kill switch; see [Protections and notifications](#protections-and-notifications) |
| `record` | `{"dir": "...", "gzip": false, "kinds": [...]}` for JSONL or `{"lake": "...", "kinds": [...]}` for Parquet; exactly one of `dir` and `lake`; `kinds` are event kinds or `"all"` (default: market data); relative paths resolve against the config's directory |
| `run` | `duration_s` (stop a session after N seconds), `cancel_on_shutdown` (default `true`), `on_strategy_error` (`kill`, the default, arms the kill switch when a handler raises; any other value only logs), `max_events` (limit a replay), `dead_man_s` (the exchange-side dead man's switch, see [Broker venue](#broker-venue): seconds after which the exchange cancels the node's resting orders unless the node keeps re-arming it; default 60 for a broker venue in `live` and `testnet`, off elsewhere, `0` turns it off, otherwise at least 10), `conflate_quotes` (default `true`; when the feed queue holds 64 items or more, keep only the newest `QuoteTick` and the newest full `BookSnapshot` of each instrument; depth deltas, trades, bars, status, order and account events are never dropped. The drops are counted per kind in `TradingNode.events_conflated` and in the `conflated` entry of the run summary, and a recorder still writes every event. `false` keeps every event; backtests and replays have no feed queue, so the setting does not touch them), `retain_orders` (how many finished orders the node keeps in memory: the OMS, the cache, the simulated venue and the result's `orders`, `fills` and `logs` keep that many, oldest forgotten first, while `summary()` still counts every one; default 10,000 in `paper`, `testnet` and `live` and unlimited in `backtest`; `null` keeps everything) |
| `killswitch` | Automatic triggers (stale data: the latest market event of a watched instrument is older than `stale_data_ms` on the node clock, `now - ts_event`, so it trips on silence and on lagged or queued data; silent feed; reject rate), flatten, state and trigger files; see [crypto perpetuals](live-crypto.md#kill-switch) |
| `reconcile` | Periodic and on-reconnect comparison of a broker's orders and positions with the OMS and ledger; see [crypto perpetuals](live-crypto.md#reconciliation) |
| `i_understand_this_sends_real_orders` | Must be `true` for `mode: "live"` and is rejected in any other mode |

`replay` sources:

| Source | Keys |
|---|---|
| `synthetic` | `symbols`, `periods`, `seed`, `start` (required); `venue` (default `SIM`), `interval` (default `1d`), `period_ns`, `annual_drift`, `annual_vol`, `market_beta`, `n_sectors`. Generates seeded daily bars |
| `csv` | `path`, `venue` (default `SIM`), `interval` |
| `files` | List of JSONL(.gz) files or directories written by the recorder |

Synthetic and CSV replays derive continuous, always-open rules from each instrument (flat tick, lot, flat fees from `venue.commission_bps` and `sell_tax_bps`) unless `market` or `markets` is set; they also default `venue.max_leverage` to 1. With `files` you must name a market, because recorded events carry no rules.

`vietquant live run` reads the config from a file; relative paths resolve against that file's directory. `--mode` overrides `mode`, `--duration` sets `run.duration_s`.

## Risk engine and kill switch

Every order passes the risk engine before any venue sees it. `check` returns the reason for the first failed rule; the runtime turns it into a `REJECTED` order event plus a `LogEvent` (level `warning`). In order:

1. The kill switch is armed, or a protection lock blocks the entry (`protection: ...`).
2. The daily loss limit is reached (reduce-only orders pass, so a strategy can still close what it holds).
3. The order is malformed (quantity, order type allowed by the market, time in force, limit price).
4. Market rules: lot size, tick, order caps and the daily price band from the instrument's latest `status` event (floor and ceiling, else the reference price), then `price_collar_bps`.
5. Trading session and instrument status (only when `check_sessions` is on; the default is on for `paper` and `live`, off for `backtest`).
6. Selling: unsettled quantity under T+n, and short selling where the market forbids it (counting open sell orders).
7. `max_order_notional`.
8. `max_position` (quantity) and `max_position_notional`, projected with open orders on each side's worst case: a buy is checked as position + every working buy + the order, a sell as position - every working sell - the order. Working orders of opposite sides never offset each other, because a one-sided move can fill every resting bid while the asks stay unfilled (10 alternating 1-lot orders do not get past `max_position: 1`).
9. `max_gross_exposure` and `max_leverage` (projected gross exposure over equity, with the same per-side worst case); then, for perpetuals, `max_margin_ratio` (margin used over equity, from the venue's own account report when a broker gave one) refuses new exposure at or above it. Reduce-only orders pass both.
10. `require_buying_power` for cash accounts.
11. `max_open_orders` and `max_open_orders_per_instrument`: orders already working, not counting the one being checked.
12. `max_orders_per_second`.

| `risk` key | Meaning |
|---|---|
| `max_order_notional`, `max_position`, `max_position_notional`, `max_gross_exposure` | Positive decimals; omitted means no limit. Limits that need a price use the order price, else the latest price; with no price available the order is rejected, not waved through |
| `max_orders_per_second` | Positive integer |
| `max_open_orders`, `max_open_orders_per_instrument` | Positive integers: caps on working orders in total and per instrument; reduce-only exits are never blocked by them |
| `price_collar_bps` | Positive decimal: a limit or trigger price must lie within this many basis points of the latest price (else the status reference price); with no reference price the order is rejected |
| `max_position_by_instrument` | `{"HOSE:FPT": "500"}`: overrides `max_position` for those instruments |
| `max_leverage` | Positive decimal: an order that is not reduce-only is refused when projected gross exposure over equity would exceed it |
| `max_margin_ratio` | Positive decimal: no new exposure while `margin_used / equity` is at or above it; uses the venue's `AccountEvent.margin_used` and equity once a broker reported them, else the ledger's |
| `daily_loss_limit` | Positive decimal; compares equity with equity at the first check of the `timezone` day |
| `auto_kill_on_daily_loss` | Default `true`: a breach arms the kill switch |
| `max_consecutive_rejects` | Arms the kill switch after N consecutive risk rejections |
| `check_sessions`, `require_buying_power` | Booleans |
| `timezone` | IANA zone that defines the loss-limit day (default `UTC`) |

**Kill switch.** Arming it blocks every new order and cancels the open ones: `cancel_all` at every broker that has it (all brokers at once, within one event-loop turn), per-order cancels for the rest. An order already queued at a broker venue is refused just before it would reach the broker, and once the submits already inside a broker finished the cancels run a second time. It is idempotent, logs one `error` event, writes a state file and, only when `killswitch.flatten` is on, sends reduce-only IOC market orders against every position (cut into pieces under the per-order notional cap, sent one after the other); by default it does **not** flatten, because closing exposure is a human decision. It arms itself on a daily-loss breach (with `auto_kill_on_daily_loss`), after `max_consecutive_rejects`, when a handler raises (`run.on_strategy_error`), when a feed fails, when event processing fails, when a broker stream dies, and on the triggers of the [crypto guide](live-crypto.md#kill-switch) (stale data, a feed that stays away, a venue reject rate, a reconciliation mismatch, a venue position over its limit, a kill request file, SIGUSR1). `Runtime.kill_switch(reason)` arms it by hand and `Runtime.rearm()` clears it; a node's `kill()` and `reset_kill_switch()` also handle the state file. A killed `live run` exits with status 3.

## Accounting

The ledger is single-currency and exact: every instrument's rules must quote the account currency, and an order on an instrument quoted in another currency is rejected.

- **Cash products** (`rules.margin` unset): a fill moves `quantity × price × multiplier` of cash immediately; equity is cash plus the marked value of positions.
- **Margined products** (futures, perpetuals): fills move no notional cash; realized PnL is credited when a position is reduced, unrealized PnL is part of equity, and `margin_used` follows the rules' margin. `settle_variation` can book daily mark-to-market into cash.
- Positions use average cost; a flip through zero resets the average price to the fill price.
- **T+n settlement.** Bought quantity is unsettled until the start of the n-th trading day after the fill, per the market's calendar; sale proceeds are unsettled cash until then. `buying_power` excludes unsettled proceeds and the risk engine blocks sells of unsettled shares.
- Marks are the last trade, bar close or fill price; before any trade or bar, the quote mid.

Identities checked by the tests: `equity == cash + market value` for cash products and `equity == initial_cash + realized_pnl + unrealized_pnl − fees` for every product. With a broker venue and `sync_from_broker` (default), the ledger starts from the broker's cash and positions and the account currency must match; otherwise start-up position mismatches are logged.

### Financing, funding and margin

With a `financing` and/or `margin` block the node runs the bar engine's account rules (`vietquant.runtime.accounting.AccountOps`; both blocks use the same keys and semantics as the lab's, see [financing](financing.md)). Nothing changes without them: results are identical.

- **Accrual.** When the venue-local date rolls, interest on negative cash (`margin_apr`), interest on positive cash (`cash_apr`) and borrow fees on shorts (`|market value| × borrow rate`) accrue for the calendar days since the last date, on the balances carried over (before the new instant's fills), as `amount × apr × days / day_count`. The date of an instant is its timestamp for daily bars and the timestamp less one nanosecond for finer data, in the single calendar timezone of the known instruments (else UTC).
- **Funding.** A `funding` schedule per instrument settles `-quantity × mark × multiplier × rate` for every settlement time in `(previous instant, now]` on the position carried into the instant; the mark is the close of that instant's bar when the settlement falls on it, else the last mark.
- **Margin.** After the marks of an instant are updated the book is assessed (`ok`, `warning`, `call`). A call plans liquidation orders (`order`: `largest_loss`, `largest_position` or `pro_rata`, restoring `equity >= (1 + buffer) × maintenance requirement`) and sends them as reduce-only market orders tagged `exit_reason=margin_call` through `submit_order`, so the risk engine and the venue still apply. Quantity already requested by forced orders that are still open is not requested twice. `liquidation_fee_rate` of each forced fill's notional is charged to cash. Warnings and calls are logged (`margin` source) and sent as `margin` notifications.
- **Report.** `NodeResult.ledger` lists every booked flow, `NodeResult.margin_events` every margin state change, and `summary()` gains `financing_net` and `margin_events`. `equity == initial_cash + realized_pnl + unrealized_pnl − fees + financing_net` holds.

```python
from vietquant.runtime.node import TradingNode

config = {
    "mode": "backtest",
    "account": {"currency": "USD", "initial_cash": "100000"},
    "replay": {
        "synthetic": {
            "symbols": ["AAA"], "periods": 30, "seed": 3,
            "start": "2026-01-05T00:00:00+00:00", "period_ns": 604_800_000_000_000,
        }
    },
    "venue": {"type": "sim", "max_leverage": "3"},
    "strategies": [{"name": "bar:buy_and_hold", "instruments": ["SIM:AAA"]}],
    "financing": {"cash_apr": "0.02", "margin_apr": "0.12", "borrow": {"AAA": "0.05"}},
    "margin": {"initial": "0.5", "maintenance": "0.3"},
}
result = TradingNode(config).run()
summary = result.summary()
print(summary["financing_net"], summary["margin_events"])
```

```text
93.08100163586128257446349912 0
```

A replayed node and the bar engine book the same cash, equity, fills and margin events on the same bars (`tests/test_runtimeops_financing.py`: margin interest checked against a hand computation, borrow fees, cash interest, funding and a margin call with its liquidation fee).

**Limits.** The node has no `locate` (borrow availability) check and no `cash_settlement` option: T+n follows the rules' `settlement_days`. Futures daily variation and expiry (`futures_lifecycle`) are not driven by the node. A margin call does not pause strategy callbacks while the forced orders are pending, unlike the bar engine when equity is not positive. The strategy hooks `on_margin_warning` / `on_margin_call` of the bar engine do not exist on runtime strategies.

### Execution algos

`vietquant.runtime.executors.AlgoExecutor` is the runtime counterpart of the bar engine's execution algorithms. It wraps a real `vietquant.backtest.algos.AlgoStrategy` and gives it a runtime-backed `Context`, so the slicing code is the engine's own: a child schedule equals the engine's on the same bars (`tests/test_runtimeops_executors.py` compares fills and shortfall reports for explicit and historical VWAP, POV, TWAP, iceberg and spread-gated). Children are ordinary orders, so the risk engine, venue rules and kill switch apply. Parents are advanced once per instant that delivered a bar of their instrument, in `on_instant`, so a child sent at the end of bar `t` trades on later data.

`algo` and `by_tag` take an algorithm object or a spec (`algo_from_config`): `{"type": "twap", "slices", "every"}`, `{"type": "vwap", "profile": [..] | "historical", "horizon", "period", "lookback"}`, `{"type": "pov", "rate", "max_slice"}`, `{"type": "iceberg", "display", "refresh", "offset_ticks", "reprice"}`, `{"type": "spread_gated", "inner": {...}, "max_spread_bps", "max_wait"}`; bad specs raise `ValueError` naming the key. While the bar of a parent's instrument is locked at the ceiling (buys) or floor (sells) of the price band of its `MarketRules` (the rule version of the bar's date; `band` overrides with a fraction), no child is sent.

```python
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.runtime.executors import AlgoExecutor
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.replay import bar_events
from vietquant.runtime.venues.sim import SimulatedVenue

def ts(i):
    return to_ns(datetime.combine(date(2026, 1, 5) + timedelta(days=i), time(0), tzinfo=UTC))

bars = [Bar("AAA", ts(i), D(100), D(101), D(99), D(100), D(10_000)) for i in range(10)]
instrument = Instrument("AAA", tick_size=D("0.01"), lot_size=D(100))
rules = {"SIM:AAA": rules_from_instrument("SIM", instrument, currency="USD")}
rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(10**8))
executor = AlgoExecutor(
    None,
    ["SIM:AAA"],
    algo={"type": "pov", "rate": "0.1"},
    parents=[{"instrument": "SIM:AAA", "side": "buy", "quantity": "3000"}],
)
rt.add_strategy(executor)
rt.run(bar_events(bars))
print([str(f.quantity) for f in rt.cache.fills()])
report = executor.reports()[0]
print(report.status, report.filled, report.avg_price, report.shortfall)
```

```text
['1000', '1000', '1000']
done 3000 100 0
```

Start parents from code with `executor.execute(instrument, side, quantity, limit=None, tag="", algo=None)` (returns a negative parent id), stop one with `cancel_parent(id)`, read `reports()` (one row per parent: average price, shortfall against the decision price, opportunity cost, fees, status). It is also available to configs as the strategy name `algo_executor`.

**Limits.** Algorithms decide on bar events only (no tick-driven slicing); `AlgoExecutor` is not an `Executor` of the executor orchestrator and has no executor report row. A POV or VWAP slice is a target; a hard participation cap needs the venue's `max_participation`.

## Venues

`venue.type` is `sim` (default for backtests), `paper` (default for paper) or `broker`.

| `venue` key | Meaning |
|---|---|
| `latency_ns` | Constant delay between submission and the order reaching the market, in nanoseconds (default 0); also applies to cancels and amendments |
| `response_latency_ns` | Constant delay between the market answering (acknowledgement, fill, cancel) and the runtime hearing of it (default 0) |
| `latency` | Instead of the two keys above: `{"model": "constant", "entry_ns", "response_ns"}`, `{"model": "intp", "table": "latency.csv", "offset_ns"}` (recorded order latency, interpolated) or `{"model": "cubic", "min_entry_ns", "min_response_ns", "jitter", "seed"}` (seeded heavy-tailed). A negative entry latency rejects the request after that long |
| `queue` | `back` / `risk_averse` (default): everything displayed at your price is ahead of you and only trades move you forward; `front`: nothing is; `strict`: fills only on a trade through the price; `prob`: `{"model": "prob", "fn": "power" \| "power2" \| "power3" \| "log" \| "log2", "n": 2}` splits unexplained size drops between the front and the back of the queue (hftbacktest formulas) |
| `queue_unit` | Size unit of the queue models. Default: per instrument `min(1, lot_size)`, so a crypto lot of `0.00001` counts the queue in lots and share markets keep `1`; finer sizes round to the unit |
| `match_clock` | Tick path: `exchange` (default) matches orders, cancels and amendments on the exchange's clock; `arrival` matches on the local arrival clock like older versions (for reproducing old results). See [matching clock](#venues) |
| `clock_offset_ns` | Exchange clock minus local clock in nanoseconds (default 0): `140000000` when the host clock runs 140 ms behind the exchange |
| `fill_zero_volume` | Bar path: default `false`, a bar with volume 0 (a suspended or halted ticker carried forward by a vendor) fills nothing once the instrument has shown positive volume; `true` fills it as before. See [orders](orders.md) |
| `consume_liquidity` | Default `false`: with `true` the venue's own taker fills reduce the displayed size until the next book update |
| `stop_latency_ns` | Tick path: delay before an emulated stop is released to the market after it triggers (default 0) |
| `respect_top_size` | Default `true`: a market order on quotes fills at most the displayed top size and waits for the next update for the rest |
| `slippage_bps`, `max_participation` | Fixed-bps slippage and a volume cap for bar fills |
| `commission_bps`, `sell_tax_bps` | Fees for rules derived from synthetic and CSV replays. With `market`/`markets` or provider rules the fee schedule comes from the market profile, and setting these keys is an error |
| `max_leverage`, `allow_short` | Per-fill leverage and short-selling guards, as in the bar engine (on top of the market profile's own short-selling rule) |
| `provider`, `options` | Broker venue only: the provider name (for example `oanda-practice`) and its constructor options |
| `brokers` | Broker venue only, instead of `provider` / `options`: several brokers in one node, `[{"provider", "options", "venues": ["HYPERLIQUID"]}, ...]`; an order goes to the broker whose `venues` list holds the venue code of its instrument id (`HYPERLIQUID:BTC` → `HYPERLIQUID`), and one ledger and one risk engine see all of them |

### Simulated and paper venue

`paper` is the `sim` venue running on a wall clock with real feeds; its orders never leave the process. It picks a matching model per instrument from the data it has:

- **Bars.** Exactly the bar engine's model: an order is first eligible on the next bar; market orders fill at the open plus slippage, limit orders when the bar's range reaches the limit, with participation caps, and day/IOC/FOK orders lapse after the bar that could have filled them. A bar with volume 0 fills nothing unless `fill_zero_volume` is `true`, but only for an instrument that has shown positive volume before; bars that never showed volume keep filling. Each case is counted (`NodeResult.summary()["zero_volume"]`) and logged once as a `warning`. `ATO` fills at the open and `ATC` at the close (a daily-bar approximation of the auctions).
- **Ticks** (trades, quotes, books). An order reaches the market `latency_ns` after submission and is acknowledged then. A *market* order takes liquidity at the best opposing prices: it walks levels with book depth, takes the top level with quotes, and fills at the last trade on a trade-only feed. A *limit* order that is marketable on arrival takes liquidity up to its limit; otherwise it rests with a queue position (`back` or `front`). A trade strictly through the limit fills the remainder at the limit as maker; a trade at the limit first consumes the queue ahead of you; a quote showing a smaller size at your price shrinks the queue; a crossing quote fills you. IOC cancels what is left after the arrival match, FOK needs the displayed liquidity to cover the whole order, day orders expire on a `CLOSED` status, and matching pauses while an instrument is `HALTED`.
- **Matching clock** (`match_clock`, default `exchange`). Market events carry the exchange time in `ts_event` and the local receive time in `ts_init`; a feed that lags (Hyperliquid's measured 0.2 to 0.9 s, see [hyperliquid](hyperliquid.md)) delivers events after the exchange state they describe has moved on. An order sent at local time `t` with entry latency `e` reaches the exchange at `X = t + e + clock_offset_ns`. It joins the book, with its queue position and post-only check, when the venue handles the first event of its instrument with `ts_event >= X`, before applying that event, and an event with `ts_event < X` never fills it, even if it is delivered later. A cancel or amendment takes effect the same way at its own exchange time: until then the order stays fillable by earlier events, and a fill that happened first wins the race (`cancel ignored`). If no such event arrives (a quiet market) the request takes effect at `t + e + lag`, where `lag` is the largest receive delay of the instrument's last 1,000 events, so acknowledgements keep flowing. A report carries the exchange time of the change in `ts_event` and is delivered at `max(now, ts_event - clock_offset_ns + response latency)`: never before the venue could know it, and a fill never follows a `CANCELED` of the same order. When the response latency is shorter than the feed lag, a report therefore reaches the strategy later than the venue would send it, since the simulated venue learns of a print from the event the node receives; the [tick simulator](hft.md), which reads the exchange timeline, delivers it at its exchange time plus the response latency. On the old `arrival` clock an order is live `e` after submission on the local clock, so a lagging feed lets a strategy whose reference feed leads fill against exchange events from before its order could have arrived. With `ts_event == ts_init` (bars, replays that stamp receive time) both clocks give identical results. `NodeResult.summary()["feed_lag"]` and `SimulatedVenue.feed_lag()` report each instrument's receive delay (`ts_init - ts_event + clock_offset_ns`): `count`, `min_ns`, `median_ns`, `p99_ns` (estimated from up to 4,096 sampled events) and `negative`, the events with a negative lag, which means the local clock is behind the exchange's by more than the true delay: set `clock_offset_ns`. A lag above 10 s logs a warning (a wrong host clock). Docker VMs and laptops drift: measure the offset before trusting a paper session.
- **Quotes and depth together** (for example Hyperliquid's best bid/offer every block beside its depth about every half second). The venue keeps one book, and the newer feed by `ts_event` holds the touch. A quote removes the depth levels through its prices and sets the touch sizes, and a depth update older than the last quote goes behind that quote. Matching, queue sizes and the post-only check read the same prices, so an order never fills against a level the latest quote no longer shows.

### Order types in the simulated venue

`SimulatedVenue` also runs stop, stop-limit, MIT, LIT, trailing, MTL, MOK/MAK, post-only, reduce-only, GTD and OCO/OUO/OTO orders, emulating those a ruled market does not list (`venue` keys `intrabar`, `trail_update`, `stop_latency_bars`, `emulate_conditional`, `trigger_source`; `risk.emulate_conditional`). Bar-fed instruments use the bar engine's logic, tick-fed ones trigger on each trade or quote. `OrderState` adds `EMULATED`, `TRIGGERED`, `RELEASED`, `PENDING_UPDATE`. Details and limits: [orders](orders.md#runtime).

### Queue, latency and liquidity models (ticks)

The tick path reuses the queue and latency models of [`vietquant.hft`](hft.md): a resting limit order gets a queue position from `queue` and moves forward on trades at its price and on displayed-size changes; `latency` separates the *entry* delay (new, cancel and amend requests reaching the matching engine) from the *response* delay (reports reaching the runtime). A response keeps the exchange time in `ts_event` and the delivery time in `ts_init`, and one order's reports are never reordered. A cancel that reaches the engine after the fill finds the order done: the runtime may still see it working, and the venue logs `cancel ignored` (delivered after the response latency, behind the order's own reports). A print and the book change it caused share one exchange stamp but arrive as separate messages: the venue matches the print first, as the tick simulator does, by holding back a change of the displayed size at a price where one of its orders queues until the block ends (a later stamp, a request reaching the exchange, the end of the data, or 50 ms of local time), so a queue that a print exactly emptied does not fill the order whichever message arrives first.

```python
from decimal import Decimal
from datetime import UTC
from vietquant.core.domain import Side
from vietquant.hft.latency import ConstantLatency
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.events import QuoteTick, TradeTick
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues.sim import SimulatedVenue

rules = MarketRules(
    id="demo.sim", name="demo", currency="USD", calendar=TradingCalendar("always", UTC, ()),
    ticks=TickLadder.flat("0.01"), fees=FeeSchedule(),
)
venue = SimulatedVenue(
    lambda _instrument: rules,
    queue={"model": "prob", "fn": "power", "n": 1},
    latency=ConstantLatency(entry_ns=1_000, response_ns=500),
    consume_liquidity=True,
)
rt = Runtime(rules=lambda _instrument: rules, venue=venue, initial_cash=Decimal(100_000))
rt.add_strategy(Strategy("demo", ["X:A"]))
rt.start(0)
book = dict(instrument="X:A", bid=Decimal(10), ask=Decimal("10.1"), bid_size=Decimal(100), ask_size=Decimal(100))
rt.process([QuoteTick(ts_event=1, ts_init=1, **book)])
cid = rt.submit_order("demo", "X:A", Side.BUY, Decimal(5), "limit", Decimal(10), "gtc")
rt.process([QuoteTick(ts_event=2_000, ts_init=2_000, **book)])  # the order has reached the market
rt.process([TradeTick(ts_event=3_000, ts_init=3_000, instrument="X:A", price=Decimal(10), size=Decimal(120))])
rt.process([QuoteTick(ts_event=9_000, ts_init=9_000, **book)])  # lets the response arrive
print(rt.oms.get(cid).state.value)  # filled: 100 ahead, 20 of the trade reach us
```

A zero-latency `risk_averse` queue reproduces the older `back` behaviour exactly; `front` the older `front`. Each model's fill rule is documented in [hft](hft.md).

**Conditional exits on ticks.** `stop_latency_ns` delays the release of an emulated stop (the `RELEASED` report comes at release time). Under T+n a sell that is a stop, take-profit, reduce-only order or contingent child and finds only part of the position settled is trimmed to the settled quantity and stays pending until the rest settles (a `warning` log names the first deferral); a plain sell of unsettled shares is rejected by the venue as the bar engine does.

### Protections and notifications

`protections` feeds a [`ProtectionHook`](operations.md): every fill goes to its trade tracker (a fill of a `STOP`, `STOP_LIMIT` or trailing order closes with exit reason `stop_loss` / `trailing_stop_loss`, otherwise the order tag `exit_reason`), every bar to the bar-driven guards, and the risk engine asks it after the kill switch whether an entry is allowed; a blocked order is rejected with `protection: <guard>: <reason>`. Orders that only reduce the position always pass. Symbols are the bare symbol (`FPT` for `HOSE:FPT`); `N sessions` durations use the first named market's calendar.

`notify` takes the object of `NotificationManager.from_config` (`channels`, `settings`, `templates`, `rate_limit`, `bypass_rate_limit`, `background`; secrets come from environment variables named in the channel). The node sends `fill`, `reject`, `lock` (a new protection lock) and `kill_switch` events; the manager is flushed and closed when the run ends. Example: `"notify": {"channels": [{"type": "webhook", "url_env": "VQ_HOOK"}], "settings": {"fill": "silent"}}`.

### Broker venue

`BrokerVenue` forwards orders to a `Broker` from [providers](providers.md) and routes its events back through the same OMS and ledger. Strategy code is synchronous, so submits and cancels are scheduled on the asyncio loop; a refused send becomes a `REJECTED` event, never a silent drop. A send whose outcome is unknown (a timeout, a connection reset or an HTTP 5xx; the broker raises `UnknownOutcome`) is not a refusal: the order stays `SUBMITTED`, the broker keeps tracking it, and the venue asks the broker's `order_status(order)` (Hyperliquid `orderStatus` by `cloid`, Binance `GET /fapi/v1/order` by `origClientOrderId`) after 0.5, 1, 2 and 4 seconds. A report is applied as if the stream had sent it; an order the venue still does not know after the last query (4 s later than Binance's `recvWindow`) is rejected; a venue that cannot be asked leaves it to reconciliation. A fill that arrives after the order's cancel report is booked while it fits the order's quantity (venues send order updates and executions on separate channels): the order keeps its terminal state and the OMS logs a warning. Amendments and OCO/OUO links map to optional broker capabilities, `async modify(client_order_id, *, price, quantity, trigger_price)` and `async link_orders(kind, client_order_ids, group_id)`; a broker without them makes `Runtime.modify_order` refuse (it returns `False` and logs) and `Runtime.link_orders` raise `NotImplementedError` (none of the shipped adapters has either, so cancel and resubmit). A broker whose event stream dies, or ends before the node stopped it, arms the kill switch and stops the node; a reconnect marker of a broker's user stream requests a reconcile pass, as a feed's does. **Dead man's switch.** At start, before the first order, the node arms every broker's dead man's switch `run.dead_man_s` seconds ahead (Hyperliquid `scheduleCancel`, Binance `countdownCancelAll` per traded symbol; a broker without `dead_man()` has none) and the supervisor re-arms it three times per countdown, so a crash, an out-of-memory kill or a lost VM leaves no quote resting for longer than `dead_man_s`. It is not re-armed once the kill switch is armed (the exchange then cancels what the kill's own cancels missed) and is cleared at a clean stop. In `live` mode a failure to arm stops the start; on `testnet` it is logged. `SIGINT` and `SIGTERM` stop a session gracefully. In `paper` mode the node refuses a provider that sends real orders. The shipped adapters for Alpaca and OANDA only reach their paper and practice endpoints; the Binance testnet adapter reaches the testnet. **None of the broker adapters was exercised against a real order here:** the offline tests use payloads that mirror the documented wire formats.

## Replay and recording

The recorder subscribes to the bus and writes events of the chosen kinds to an `EventSink`. Two sinks ship:

**JSONL** (`record.dir`): one file per UTC day (of `ts_init`), run, event kind and instrument; `gzip` writes `.jsonl.gz`. Every process writes into its own `run-<HHMMSS>-<id>` folder, so a restarted node never appends to a file that a crashed one left unfinished. Readers walk the directory and merge every run by time.

```text
runs/binance/2026-11-20/run-143015-a3f9/quote__BINANCE_BTCUSDT.jsonl.gz
runs/binance/2026-11-20/run-143015-a3f9/trade__BINANCE_BTCUSDT.jsonl.gz
```

*Crash safety.* While the node runs, its supervisor ends every open gzip member (with its checksum) and `fsync`s the files about every 5 seconds, so a crash, a `SIGKILL` or a host reset costs the last few seconds of events, not the file. A file's handles are closed when the first event of the next UTC day arrives, so a finished day is complete on disk. The `fsync` runs on the event-loop thread. Recordings made by older versions (one file per day, appended to across restarts) are still read.

*Damaged files.* `read_jsonl` (and so `merge_events`, replay, `live audit`, the calibration and divergence tools) does not stop at damage: for a truncated or corrupt gzip member it warns once per file (`RuntimeWarning`, with the file and the number of events kept), skips to the next gzip member header, which also recovers a member appended after an unfinished one or after a zero-filled region, and goes on with the other files. A malformed last line (a write cut in the middle) is dropped with the same warning. A malformed line in the middle of an undamaged file still raises `ValueError` naming the file and line. Plain `.jsonl` files have no member headers to find, so only their last line is forgiven.

**Parquet** (`record.lake`): the events go into a [data lake](lake.md) through `vietquant.lake.ParquetEventSink`, partitioned by kind, venue, symbol and day, queryable with DuckDB. It needs `vietquant[data]`; a config that asks for it without `pyarrow` fails at start-up with an error naming the extra. The Parquet writer stores exact decimals but not their trailing zeros (`75.00` is read back as `75`), and the lake returns events of one timestamp in its canonical order rather than emission order.

```bash
vietquant live run node_lake.json     # "record": {"lake": "lake", "kinds": ["bar", "fill"]}
vietquant lake query --root lake "SELECT symbol, side, count(*) AS fills, sum(quantity * price) AS notional FROM fills GROUP BY ALL ORDER BY symbol, side"
```

```text
symbol  side  fills  notional
AAA     buy   3      102490.85
AAA     sell  2      71726.62
BBB     buy   3      103955.52
BBB     sell  3      113744.58
CCC     buy   4      139372.37
CCC     sell  3      104143.01
```

**Replay.** A recording is a replay source: `replay.files` takes JSONL files or directories, merges them by `ts_init` (ties break by source position, then order within the source), and raises if a source goes backwards in time. Replaying the same files with the same config is deterministic. Lake contents replay by passing `TradingNode(config, events=lake.events(instruments, kinds=[...]))`; the tutorial does this and gets the same fills as the JSONL replay. Record only market data in a directory you replay (the default): order, fill and log events are outputs of a run, not inputs.

**Audit.** `vietquant.runtime.audit.audit_recording(paths, ...)` reads a recording made with `kinds: "all"` in one pass and checks every order, fill, position and account event: order lifecycles, fills of acknowledged orders only and never after a cancel, fills inside the limit and backed by a trade or touch at their venue time, maker liquidity (`expect_maker`), fees equal to the rules' schedule, positions equal to the running sum of fills and inside `max_position`, the order rate, the reference age of each order (`references`), and the final cash. `AuditReport.format_text()` prints each check with how many events it looked at and how many broke it, plus statistics (fills, turnover, fees, realized and marked P&L, markouts at 1, 10 and 60 s). A paper venue stamps a fill with the wall clock when it handled the market event, so give that delay as `fill_window_s` (a backtest stamps it with the event's own time). `examples/live/verify_paper_session.py` runs the audit, replays the recorded market data through the same config in backtest mode and audits that, and runs the tick simulator on the same recording. `options_from_config(config)` returns the options a node config implies (initial cash, position and order-rate limits, the references of `cross_venue_maker` strategies and `expect_maker`), and `vietquant live audit` does all of it from the command line:

```bash
vietquant live audit runs/recordings/paper_cross_venue --config examples/live/paper_cross_venue_maker.json \
    --provider-rules --fill-window 0.25
```

`vietquant feed record PROVIDER --symbols … --out DIR` records a provider's stream without running strategies (`--gzip`, `--kinds`, `--duration`); it writes the same run-folder layout, ends gzip members and `fsync`s every 5 seconds also while the feed is quiet, and `SIGINT`/`SIGTERM` stop it and close the files cleanly; `vietquant feed tail PROVIDER --symbols … --limit N` prints events as JSON lines.

## Live mode and its guard

`mode: "live"` needs **both**:

1. `"i_understand_this_sends_real_orders": true` in the config, and
2. `--live` on the command line.

Either alone is refused at construction, before any connection is made, and the flag is rejected in any other mode so a config cannot carry a stale acknowledgement. Live mode also requires `venue.type: "broker"`, `VIETQUANT_ALLOW_MAINNET=1` in the environment and explicit risk limits (an entry of `risk.max_position_by_instrument` for every traded instrument, `max_order_notional`, `max_gross_exposure` and a `daily_loss_limit` that arms the kill switch, and `killswitch.stale_data_ms`); a node that lacks any of them refuses to start and lists what is missing (see [crypto perpetuals](live-crypto.md#modes-and-the-live-guard)). Credentials come from environment variables only (see [providers](providers.md#credentials)) and are never written to events, logs or files. `paper` and `testnet` modes with a broker venue refuse providers that send real orders.

With a config `live.json` that sets `"mode": "live"` and a broker venue (`live2.json` is the same file plus the acknowledgement), nothing connects until both are present:

```text
$ vietquant live run live.json
vietquant: error: mode 'live' sends real orders: set "i_understand_this_sends_real_orders": true in the config
$ vietquant live run live2.json
vietquant: error: mode 'live' also needs the --live flag (allow_live=True)
```

## CLI

| Command | Meaning |
|---|---|
| `vietquant live run CONFIG [--mode M] [--live] [--duration S] [--json]` | Run a node; exit 0 on a clean run, 3 if the kill switch is armed, 2 on invalid input |
| `vietquant live kill CONFIG [--reason TEXT] [--mode MODE] [--status] [--reset]` | Trip the kill switch of the node that runs this config (creates its trigger file; pass the `--mode` the node was started with), show its state file, or reset it after a human decision; see [crypto perpetuals](live-crypto.md#kill-switch) |
| `vietquant live replay CONFIG [--json]` | Run the config's `replay` section as a backtest, whatever its `mode` |
| `vietquant live audit RECORDING… [--config CONFIG] [--provider-rules] [--fill-window S] [--json]` | Audit a recording made with `kinds: "all"` (see [Replay and recording](#replay-and-recording)); `--config` reads the account cash, position and order-rate limits and the maker references from the node config that made it, `--provider-rules` reads each instrument's tick, lot and fees from the venue. Exit 0 when every check passes, 1 otherwise |
| `vietquant feed record PROVIDER --symbols S [--channels C] [--duration S] [--out DIR] [--gzip] [--kinds K] [--option KEY=VALUE]` | Record a stream to JSONL |
| `vietquant feed tail PROVIDER --symbols S [--channels C] [--limit N] [--duration S] [--option KEY=VALUE]` | Print events as JSON lines |

`Ctrl-C` (`SIGINT`) and `SIGTERM` (`docker stop`, `kill`) stop a paper or live session gracefully: the node stops strategy timers, cancels open orders (`run.cancel_on_shutdown`), runs `on_stop`, closes the venue, recorder and providers, and prints the summary. A failing feed arms the kill switch and ends the session. The summary reports mode, event count, orders by final state, fills, cash, equity, fees, positions, warning and error counts and the kill-switch state; `--json` prints the same as one JSON object. The API server can host nodes too (`vietquant serve --node CONFIG`, see [deployment](deployment.md)).

The configs in `examples/live/` are ready to run: `backtest_sma.json` (the bar strategy through the runtime), `backtest_momentum_risk.json` (momentum with a daily loss limit), `paper_binance_market_maker.json` (keyless public feed) and `paper_oanda_twap.json` (needs OANDA practice credentials in `OANDA_PRACTICE_TOKEN` and `OANDA_PRACTICE_ACCOUNT_ID`; not run against the real service).

## Limits and what is not modelled

- **Fills are a model.** Paper and tick backtests remove liquidity consumed by your own taker fills only with `consume_liquidity` (and only until the next book update), ignore the market impact on the rest of the book and your queue priority among your own orders, and cannot see hidden liquidity. Queue models see only the displayed size at your price (no per-order feed); `queue_unit` rounds finer sizes. A paper fill is evidence the strategy's logic runs, not that the venue would have filled it.
- **Single currency.** One account currency; every instrument must quote it. Crypto pairs quoted in USDT run under the `crypto.spot` rules, which quote USD, so the account is configured as `USD` and USDT is treated as USD.
- **Cancels take time.** Cancel and amend requests reach the venue after the entry latency (`latency_ns` or the `latency` model) like any order, and the answer takes the response latency to come back. A strategy that cancels and re-quotes in one step (the built-in `market_maker` does) has the old order still open when the new one is checked, and the risk engine counts both; with short selling forbidden, the replacement ask is rejected until the cancel is acknowledged.
- **Shutdown does not flatten.** A session ends with whatever position it holds; so does the kill switch.
- **Paper time is wall time.** A recording of a paper session replays deterministically, but not to the same orders: timers and latency alarms that ran on the wall clock run on the data's clock in a replay.
- **Fees and sessions come from market rules**, which are generic profiles, not your broker's schedule (see [markets](markets.md)).
- **No real broker has been exercised.** Vietnamese broker adapters (SSI, DNSE) need credentials that were not available, and OANDA, Alpaca and the Binance testnet adapters were not used to place orders.
- **Node financing and margin are the bar engine's rules on events.** Accrual runs only on market-data instants, futures variation and expiry are not driven, `locate` is not enforced and a margin call does not suspend strategy handlers (see [Financing, funding and margin](#financing-funding-and-margin)).
