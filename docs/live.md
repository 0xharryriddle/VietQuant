# Live trading: the event runtime

**Do not rely on this runtime for real-money trading.** Live startup remains available for existing operators. Testnet and live nodes keep an [order journal](#order-journal-and-restart): a send whose outcome is unknown survives a restart and is never sent again, but the broker's own order, execution and position records remain the authority. Check them directly. Prefer replay, paper or testnet.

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

**Parity with the bar engine.** A bar strategy (the `vq.Strategy` used by `vietquant lab backtest`) wrapped in `BarStrategyAdapter` and run on the simulated venue reproduces `run_backtest`: the same fills (symbol, side, quantity, price, timestamp, fee), the same equity curve, cash and final positions. `tests/test_runtime_parity.py` pins this for `sma_crossover`, `zscore_reversion`, `xs_momentum`, `inverse_volatility` and `buy_and_hold`, and for a run with fixed-bps slippage and a participation cap. If you pass `specs=` to the adapter, give each instrument the venue's board lot: the bar engine cuts an order for 1,948 shares on HOSE to 1,900, while the simulated venue refuses it, as the exchange does. [Tutorial 12](tutorials/12-paper-trading.md) shows the comparison from the command line.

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
| `trade` | `instrument`, `price`, `size`, `aggressor`, `trade_id`, `off_book` (a put-through or odd-lot trade: strategies get it, but it is no price or flow of the book, so it fills no simulated order, moves no mark, fires no watched level, is not in the hft tape or the price panel, does not keep the stale-data trigger quiet, explains no fill in the audit and is no decision point of a policy that decides on trades) |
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

Actions: `submit(instrument, side, quantity, order_type="market", price=None, tif="day")` (on Binance and Hyperliquid, which have no day orders, pass `tif="gtc"` for a limit order) returns the client order id (a rejected order still has an id; its `REJECTED` event carries the reason, and passing the same `client_order_id` again is idempotent), `cancel(id)`, `cancel_all(instrument=None)`, `subscribe(instrument, kinds)`, `set_timer(name, interval_ns, start_ns=None, stop_ns=None)`, `set_alarm(name, at_ns)`, `cancel_timer(name)`, `log(message, level="info", **data)`. State: `self.cache` (latest quote, trade, book, status, bars, orders, positions, fills), `self.portfolio` (the ledger: `quantity`, `equity`, `buying_power`, …) and `self.clock.now_ns`. Quantities and prices are `Decimal`, `int` or numeric strings; floats are rejected.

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
| `run` | `duration_s` (stop a session after N seconds), `cancel_on_shutdown` (default `true`), `on_strategy_error` (`kill`, the default, arms the kill switch when a handler raises; any other value only logs), `max_events` (limit a replay), `dead_man_s` (the exchange-side dead man's switch, see [Broker venue](#broker-venue): seconds after which the exchange cancels the node's resting orders unless the node keeps re-arming it; default 60 for a broker venue in `live` and `testnet`, off elsewhere, `0` turns it off, otherwise at least 10), `conflate_quotes` (default `true`; when the feed queue holds 64 items or more, keep only the newest `QuoteTick` and the newest full `BookSnapshot` of each instrument; depth deltas, trades, bars, status, order and account events are never dropped. The drops are counted per kind in `TradingNode.events_conflated` and in the `conflated` entry of the run summary, and a recorder still writes every event. `false` keeps every event; backtests and replays have no feed queue, so the setting does not touch them), `retain_orders` (how many finished orders the node keeps in memory: the OMS, the cache, the simulated venue and the result's `orders`, `fills` and `logs` keep that many, oldest forgotten first, while `summary()` still counts every one; the OMS keeps another `retain_orders` finished orders only to answer a late fill or report; default 10,000 in `paper`, `testnet` and `live` and unlimited in `backtest`; `null` keeps everything) |
| `killswitch` | Automatic triggers (stale data: the latest market event of a watched instrument is older than `stale_data_ms` on the node clock, `now - min(ts_event, ts_init)`, so it trips on silence and on lagged or queued data, also when the exchange stamps run ahead of the node clock; silent feed; reject rate), flatten, state and trigger files; see [crypto perpetuals](live-crypto.md#kill-switch) |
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

1. The kill switch is armed, or a protection lock blocks the entry (`protection: ...`). On a broker that does not enforce reduce-only itself (`ProviderInfo.reduce_only` false; simulated and paper venues enforce it), a reduce-only order larger than the opposite position in the ledger, less the working reduce-only orders on its side, is refused here: the limits below are skipped for reduce-only orders, and that broker would open a position with the rest. The reason names the working reduce-only orders to cancel first; send the exit once the broker confirms those cancels (the [executors](executors.md#on-the-runtime) do this themselves for a time limit and `stop()`). A conditional order (`STOP`, `STOP_LIMIT`, `MIT`, `LIT`, `TRAILING_STOP`, `TRAILING_STOP_LIMIT`) or an OCO/OUO/OTO link that the broker does not keep itself (`ProviderInfo.conditional_orders`, empty for every shipped broker; simulated and paper venues keep or emulate them all) is refused here too, before it reaches the broker, so it never counts toward `killswitch.reject_rate`. A node does not emulate such an order on a broker: watch the price in the strategy and send a market or limit order when it crosses the level, send an exit only once its entry has filled, or let an [executor](executors.md#on-the-runtime) watch its stop, trailing stop and market take profit. A time in force the broker does not take for an order that can rest (`ProviderInfo.time_in_force`; a market order's is not checked), a market order where the broker has none (`ProviderInfo.limit_only`: UPCoM through SSI and DNSE), and a post-only order to a broker that cannot send one as such (`ProviderInfo.post_only`: Binance spot, Binance USD-M and Hyperliquid can) are refused here the same way. SSI and DNSE take `"day"` only (the reason ends `use tif='day'`). Binance spot and USD-M take `gtc`, `ioc` and `fok`, Hyperliquid `gtc` and `ioc` (the reason ends `use tif='gtc'`). OANDA and Alpaca take `day`, `gtc`, `ioc` and `fok`.
2. The daily loss limit is reached (reduce-only orders pass, so a strategy can still close what it holds).
3. The order is malformed (quantity, order type allowed by the market, time in force, limit price).
4. Market rules: lot size, tick, order caps and the daily price band, then `price_collar_bps`. The band is the instrument's latest `status` event that carried prices (floor and ceiling, else the reference price with the rules' band), if it is dated on the current venue-local trading date. A status without prices (a session flag, an auction) leaves it in force; a band of an earlier day is no band, so until the day's arrives no order is checked against one. The price collar falls back on that band's reference, and so does the mark of a position that has no trade, bar or quote. The collar does not judge the limit price of a reduce-only order or exit leg at the far end of today's band (the floor for a sell, the ceiling for a buy): that is where an exit goes on a broker without market orders, such as an UPCoM close below a collar.
5. Trading session and instrument status (only when `check_sessions` is on; the default is on for `paper` and `live`, off for `backtest`). Every order is refused while the venue's status of today says closed or halted, and a market order also while it says auction or break (see [Vietnamese brokers](#broker-venue)); `exit_room` holds an exit's market close back the same way, even with `check_sessions` off.
6. Selling: unsettled quantity under T+n, and short selling where the market forbids it (counting open sell orders).
7. `max_order_notional`, reduce-only orders included.
8. `max_position` (quantity) and `max_position_notional`, projected with open orders on each side's worst case: a buy is checked as position + every working buy + the order, a sell as position - every working sell - the order. Working orders of opposite sides never offset each other, because a one-sided move can fill every resting bid while the asks stay unfilled (10 alternating 1-lot orders do not get past `max_position: 1`).
9. `max_gross_exposure` and `max_leverage` (projected gross exposure over equity, with the same per-side worst case); then, for perpetuals, `max_margin_ratio` (margin used over equity, from the venue's own account report when a broker gave one) refuses new exposure at or above it. Reduce-only orders pass both.
10. `require_buying_power` for cash accounts.
11. `max_open_orders` and `max_open_orders_per_instrument`: orders already working, not counting the one being checked.
12. `max_orders_per_second`, reduce-only orders included.

Reduce-only orders and exit legs meet the kill switch and the reduce-only check of rule 1, rules 3 to 7 and the order rate (rule 12); they skip the protection locks, the daily loss limit (rule 2) and rules 8 to 11, so a limit meant for new risk never holds back an order that can only shrink a position. Of the limits valued at a price they meet only `max_order_notional`, so without it an exit needs no price.

Rule 6 lets exits through: a simulated venue keeps a sell of unsettled shares until it can fill it. A broker refuses it, and a market order outside continuous trading too. For an instrument a broker serves, `RiskEngine.exit_room(instrument, side, quantity, order_type, replacing, price)` tells an exit how much it may send now in one order and why not all of it: nothing while the kill switch is armed, nothing while the calendar phase takes no such order (market orders need continuous trading, or the US closing phase, whose book trades on; checked even with `check_sessions` off), nothing while today's band is unknown for a market exit that goes as a limit at the band, nothing while `max_orders_per_second` orders went out in the last second, and for a sell under T+n only the released shares less the other working sells. One order carries at most the venue's `max_order_quantity` and what is worth at most `max_order_notional` at the price the risk check values it (`price`, the exit's limit or trigger; the band edge for a market exit sent at the band; else the latest price), rounded down to the lot; the rest goes once that order fills. When not even one lot fits, nothing goes and the reason says what `max_order_notional` it takes (`max_order_notional 1000 is below one lot of ...: raise max_order_notional to at least ...`). It also says when a wait ends; `RiskEngine.opens_at(instrument, order_type)` says only that, for any order. Both are checks only: they count no rejection and no order. [Executors](executors.md#on-the-runtime) use them to wait instead of being refused.

| `risk` key | Meaning |
|---|---|
| `max_order_notional`, `max_position`, `max_position_notional`, `max_gross_exposure` | Positive decimals; omitted means no limit. Limits that need a price use the order price, else the latest price; with no price available the order is rejected, not waved through. `max_order_notional` caps reduce-only orders too: an exit worth more goes in pieces (`exit_room`) |
| `max_orders_per_second` | Positive integer |
| `max_open_orders`, `max_open_orders_per_instrument` | Positive integers: caps on working orders in total and per instrument; reduce-only exits are never blocked by them |
| `price_collar_bps` | Positive decimal: a limit or trigger price must lie within this many basis points of the latest price (else the status reference price); with no reference price the order is rejected. The limit price of a reduce-only order or exit leg at the far end of today's band is exempt |
| `max_position_by_instrument` | `{"HOSE:FPT": "500"}`: overrides `max_position` for those instruments |
| `max_leverage` | Positive decimal: an order that is not reduce-only is refused when projected gross exposure over equity would exceed it |
| `max_margin_ratio` | Positive decimal: no new exposure while `margin_used / equity` is at or above it; uses the venue's `AccountEvent.margin_used` and equity once a broker reported them, else the ledger's |
| `daily_loss_limit` | Positive decimal; compares equity with equity at the first check of the `timezone` day. A node whose ledger starts from a broker's positions values them at their average price until each gets its first market price (a trade, a bar close, what a quote or a whole depth message shows as described under [Accounting](#accounting), else the reference price of the instrument's status, or a fill); until then the day's profit leaves out the jump of each first price, so a loss on priced positions counts and a first price never does. While a position on an instrument a strategy trades has no price at all, every order except reduce-only orders and exit legs is refused, naming the instruments |
| `auto_kill_on_daily_loss` | Default `true`: a breach arms the kill switch |
| `max_consecutive_rejects` | Arms the kill switch after N consecutive risk rejections (a refusal while seeded positions wait for their first price does not count), and after N orders in a row that a broker venue held back before the broker call (an unresolved send on the instrument, an instrument on hold, an order journal that cannot be written) without the broker taking one in between |
| `check_sessions`, `require_buying_power` | Booleans |
| `timezone` | IANA zone that defines the loss-limit day (default `UTC`) |

**Kill switch.** Arming it blocks every new order and cancels the open ones: `cancel_all` at every broker that has it (all brokers at once, within one event-loop turn), per-order cancels for the rest. An order already queued at a broker venue is refused just before it would reach the broker, and once the submits already inside a broker finished the cancels run a second time; an order the venue reports working after the trip (a late acknowledgement) is cancelled on its own. It is idempotent, logs one `error` event, writes a state file and, only when `killswitch.flatten` is on, sends reduce-only IOC market orders against every position (cut into pieces under the per-order notional cap, sent one after the other); by default it does **not** flatten, because closing exposure is a human decision. It arms itself on a daily-loss breach (with `auto_kill_on_daily_loss`), after `max_consecutive_rejects`, when a handler raises (`run.on_strategy_error`), when a feed fails, when event processing fails, when a broker stream dies, and on the triggers of the [crypto guide](live-crypto.md#kill-switch) (stale data, a feed that stays away, a venue reject rate, a reconciliation mismatch, a venue position over its limit, a kill request file, SIGUSR1). `Runtime.kill_switch(reason)` arms it by hand and `Runtime.rearm()` clears it; a node's `kill()` and `reset_kill_switch()` also handle the state file. A killed `live run` exits with status 3.

**Before upgrading a node.** Use a stable, distinct name and persistent state storage for
each account. Named nodes use `vietquant-killswitch-<name>.json` and `vietquant-kill-<name>`
by default; a legacy shared stop still matters. Inspect orders and positions at the broker
before any reset. A missing state file is not evidence that an unattended restart is safe.
Keep the order journal, `.risk.json` and `.audit.jsonl` with the node and its backups.

The API `trader` role can halt, but only a `risk` token can authorise an audited rearm.
Resetting is a separate decision from cancelling or recovering orders. A broker must declare
venue-enforced reduce-only support for automated flatten or margin liquidation. If it does
not, **halt without flattening** and manage outstanding exposure at the broker. No offline
simulation proves that a broker enforces its declared capability.

## Accounting

The ledger is single-currency and exact: every instrument's rules must quote the account currency, and an order on an instrument quoted in another currency is rejected.

- **Cash products** (`rules.margin` unset): a fill moves `quantity × price × multiplier` of cash immediately; equity is cash plus the marked value of positions.
- **Margined products** (futures, perpetuals): fills move no notional cash; realized PnL is credited when a position is reduced, unrealized PnL is part of equity, and `margin_used` follows the rules' margin. `settle_variation` can book daily mark-to-market into cash.
- Positions use average cost; a flip through zero resets the average price to the fill price.
- **T+n settlement.** Bought quantity is unsettled until the release the market's rule fixes for the fill's trade date: the n-th trading day after it per the market's calendar, at the rule's release time (13:00 Vietnam time for HOSE, HNX and UPCoM shares bought from 2022-08-25, so a buy of Monday 2 November 2026 is sellable from 13:00 on Wednesday 4 November), else at the start of that day. Sale proceeds are unsettled cash until the start of the release date. `buying_power` excludes unsettled proceeds and the risk engine blocks sells of unsettled shares: on ticks it checks what is settled now; on bars it counts a lot released during the next trading day as settled, as the bar engine does, and the venue's bar clock refuses an intraday bar before the release time.
- Marks are the last trade, bar close or fill price; before any trade or bar, what the quote (else the order book) shows: the mid of a two-sided market at most 10% wide. A one-sided, crossed or wider market is doubtful: its quoted side (or its mid) marks only within 10% of the last mark (the average price of a position read from the broker) or of the reference of today's band, or at the floor or ceiling of today's band (a market locked at a price limit). Otherwise the mark stays where it is (a position read from the broker stays without a market price) and one `warning` names the quote; a trade, a bar or a sound two-sided quote marks a real gap at once, while a lone stub bid far below the price books no loss.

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

`notify` takes the object of `NotificationManager.from_config` (`channels`, `settings`, `templates`, `rate_limit`, `bypass_rate_limit`, `background`; secrets come from environment variables named in the channel). The node sends `fill`, `reject`, `lock` (a new protection lock), `kill_switch` and `exit_waits` events (an executor's market close that waits, goes after a wait or cannot be sent: fields `symbol`, `state` `waiting`/`gone`/`blocked`, `reason`, `executor`; `blocked` passes the rate limit through the default `bypass_rate_limit` entry `exit_waits.blocked`). Each channel sends on its own thread (`background`, default `true`), so a channel that is slow or does not answer delays neither an order nor another channel, and a message that is never rate limited (`kill_switch`, `exit_waits` `blocked`) goes before the ones queued earlier; `"background": false` sends them on the node's event loop, where each one holds up what follows by up to its channel's timeout. When the run ends each channel gets at most 10 s, side by side and off the event loop (other sessions of the same bot or server keep running), for what it has queued; what has not gone out by then is not sent, and one warning gives its number and kinds per channel, for example `notifications not delivered within 10 s of the stop, not sent: webhook: 3 (1 exit_waits.blocked, 2 fill)`. Example: `"notify": {"channels": [{"type": "webhook", "url_env": "VQ_HOOK"}], "settings": {"fill": "silent"}}`.

### Broker venue

`BrokerVenue` forwards orders to a `Broker` from [providers](providers.md). A local pre-send refusal or a definite broker rejection is `REJECTED`. After a lost acknowledgement the runtime never resubmits the order. If `order_status` is available, it makes read-only queries after successive delays of 0.5, 1, 2 and 4 seconds. Even repeated “not found” answers are inconclusive. If no report arrives, the node logs `submit_unresolved` and requests a snapshot when reconciliation is enabled; `BrokerVenue.unresolved` lists those sends. While a send's outcome is still being looked up (the send is in transit or its status queries are running), reconciliation leaves a position difference on its instrument alone: it logs it once at `warning` level (`… is still being resolved`) and applies the `position_drift` policy once the queries gave up, or once the send resolved and the difference remains.

An unresolved order stays `SUBMITTED` rather than being canceled because it is missing from an open-orders list. `Outcome.unresolved` lists pending client IDs; `clean` is false until they are resolved. A matching open-order snapshot, a status report or a streamed acknowledgement can confirm an order. Fills require execution reports: a status is not a price or a trade. **Check the broker's order and trade records before retrying or restarting.** DNSE cannot map a lost placement response to a client ID; reconcile at the broker rather than guessing which execution belongs to the order.

While a send is unresolved, the venue refuses every new order on the same instrument that is not reduce-only, with a `REJECTED` reason that names the pending client ID. The unresolved order may already be working at the venue, so a strategy that sends a replacement could double the position. Kill-switch flatten orders and margin liquidations are reduce-only and still go out. On a broker that does not enforce reduce-only (`ProviderInfo.reduce_only` false) reduce-only orders are held too. The hold ends when the broker confirms the order (a status report, a streamed report or a listed open order) or refuses it.

**Execution identity.** Every fill from a broker needs a trade ID. The OMS books a repeated trade ID only once, so a replayed execution is harmless. A fill without a trade ID is quarantined: it is not booked, it stays in `BrokerVenue.quarantined`, the node logs `fill_quarantined` at `error` level and requests a reconciliation snapshot. The venue's positions then decide (`position_drift` policy: `kill` by default, `adopt` books the difference). If the broker refused a send outright and the venue later reports that order, the node logs `refusal_contradicted` at `error` level and requests a snapshot; the report is applied.

**Instrument hold.** A quarantined fill or a contradicted refusal also puts its instrument on hold. Until the hold ends, the venue refuses every order on that instrument that is not reduce-only, with a `REJECTED` reason that says the instrument is on hold. Reduce-only orders, kill-switch flatten orders and other instruments are not affected, except that on a broker that does not enforce reduce-only the hold refuses reduce-only orders too. `BrokerVenue.holds` lists the held instruments with the reason. The hold does not depend on reconciliation: it applies with `reconcile.enabled: false` too. On a node with an order journal (below) it also survives restarts, and the node logs `hold_restored` at start; without a journal it lasts as long as the process. A hold ends in one of two ways:

- Two reconciliation passes in a row each list the instrument in the broker's positions, with a quantity that matches the ledger within the position tolerance once the `position_drift` policy has run, while no send on it is unresolved. After the first such pass the node requests the second one. A disagreeing pass starts the count again, and so does a pass that read nothing from that broker: a snapshot that failed or got no answer within `reconcile.timeout_s`, or a pass that was cancelled or stopped by an error before it checked the holds. The count is not kept across a restart. The node logs `hold_released`.
- An operator releases it offline with `resolve_journal_hold` (below).

A snapshot that omits the instrument, an empty position list and a broker that cannot report positions prove nothing, so the hold stays and the count starts again. `Outcome.held` lists the instruments a pass left on hold, and `Outcome.clean` is false while one remains.

A broker snapshot that cannot be read is logged at `error` level (`reconcile: snapshot from <provider> failed`, followed by the instruments still on hold) and is not retried by itself: the next periodic or requested pass reads the broker again. It releases no hold, sends no order, adopts nothing, does not flatten and does not re-arm the kill switch. Each broker of a node counts on its own: a failure at one broker does not reset the holds of another, and a broker's snapshot counts only for the instruments that broker serves. `await node.reconcile_now()` returns one outcome per broker in the order of the configuration; a broker whose snapshot could not be read gives an outcome whose `failed` names the error and lists that broker's `held` and `unresolved`, and that outcome is never `clean`.

**Out-of-order reports.** An acknowledgement or other working-state report that arrives after the order was filled, canceled or expired is superseded. It is ignored without an error, so a fast stream status that trails a fill does not raise alerts. A report whose venue timestamp is older than the newest one applied does not change the order's quantity, price or trigger price; its state still goes through the state machine. `OrderManager.stale_reports` counts both cases. A fill with a new trade ID is booked after the order's cancel, expiry or venue rejection while it fits the order's quantity. The order keeps its terminal state and the OMS logs a warning. An order the risk engine refused never left the process and never takes a fill. Past `run.retain_orders`, a finished order moves to a second tier of the same size. That tier only answers a late fill or report, which brings the order back, so the fill is booked once; past both tiers the report is logged as not applied.

**Vietnamese brokers (DNSE, SSI).** Neither adapter has sent an order to the real service. What they do where the documentation is unclear:

- A market order of a share with continuous trading follows one rule, checked by the risk engine (`check`, and `exit_room` for an executor's market close):
  - It waits while the venue's own word of today says auction, break (`pre_open`), closed or halted, even when the calendar says continuous trading. A word of an earlier day is ignored, and the calendar decides.
  - A later word of the venue ends that. So does a print of the main order book after an auction, break or close: a trade in continuous trading, or a bar with volume that opened after the word (never after a halt heard all along, never for a restricted share; DNSE put-through and odd-lot boards do not count).
  - The calendar alone ends an auction, break or close only 10 minutes after its continuous session began (a lost message, not an overrun), and only once the node has market data of that exchange stamped by the exchange since the session began: a main-board trade or a bar with volume of any instrument and, for a break or close, also a quote or a book change. Quotes and book changes move during an auction, so a node that subscribes to neither `trades` nor `bars` goes on waiting on an auction word whose end was lost, and says so (`exit_waits`). Without data the venue has not shown that it is open and the close goes on waiting: on 2021-06-01 HOSE traded its morning and never opened the afternoon. A halt never ends by the calendar.
  - A reconnect forgets an auction (the DNSE stream reads the current session again beside the messages, the SSI stream drops the flag; without a newer word the instrument is reported as trading, a restricted share as auction). A break, a close and a halt stay until a later word or the rules above. A halt kept through a reconnect (its end may be in the gap) ends with a main-board print (a trade or a bar with volume) stamped after the reconnect: of the instrument at DNSE, of any share of the exchange at SSI, whose halt flag covers the board.

  The risk engine looks again every minute, and a status that says the instrument trades sends the close at once. A share in a suspension that ends (a move from HNX to HOSE on `hnx_to_hose()`) sends nothing to a broker until the first session after it: `check` refuses with the reason and the date, and `exit_room` and `opens_at` give the wait. The executor logs a warning once when the close starts to wait, with the instrument, the reason and the venue's time, for example `stop level 19000 reached (price 18900): 100 HOSE:AAA still held; the close waits: the venue announced a call auction for HOSE:AAA since 09:00 (auction: session AA1 …); market orders wait for continuous trading`. It logs another warning when the close goes: `stop level 19000 reached (price 18900): the close of 100 HOSE:AAA goes now; it waited since 2026-03-12 09:16`. This applies to every wait of an executor's market close (stop, take profit, time or trailing exit), whatever its reason.
- A restricted share (DNSE admin status RES or CR) has no continuous trading, so its market close never goes. The executor logs an error at once: `stop level 19000 reached (price 18900): 100 HOSE:AAA still held; the close waits: there is no continuous trading for HOSE:AAA (venue status since 08:30: …; restricted share: call auctions only): this close cannot be sent as a market order; close it with a limit order in the next auction`. Place that limit order yourself.
- Each of these three moments is sent once, never per retry: as a log event (the node's log, the bot's recent warnings and errors), as a `notify` event `exit_waits` with `state` `waiting`, `gone` or `blocked` (template `Exit close {state} {symbol} (executor {executor}): {reason}`; `"settings": {"exit_waits": "off"}` turns it off; `blocked` is never rate limited), and as a bot alert (urgent for `blocked`; `alerts.exits: false` turns it off). This covers every wait of an executor's market close: auction, restricted share, settlement, halt, and a close that goes one order at a time (`max_order_notional` or the venue's largest order: one `waiting`, then one `gone` when its last part goes). A venue status of today that says the instrument is halted holds the close back as `blocked` (`the venue reports HOSE:AAA halted since 12:59 (…); nothing can be sent until it trades again`), one that says it is closed as `waiting`; the close goes when a status says it trades again, and no order goes to the broker meanwhile, so none counts toward `max_consecutive_rejects`. `gone` is sent only for a close the risk engine did not refuse as it was sent; a refused one is tried again and the wait stays told. After `blocked`, a wait that is not a block is not sent (a restricted share between its auctions, the lunch break after a halt): the next message is `gone`, or another block. A wait that ends within a second (`max_orders_per_second`) is not sent at all.
- A node that stops while an executor's close is not done (it waits, or its order is still working) sends that close as `blocked`, with the reason `its close is not done and executors are not restored after a restart; …; close the position at the broker`, and logs it as an `error`: nothing sends that close later. The bot sends this alert with the session's end message. A node process that is killed (power loss, `kill -9`) sends nothing; at its next start it logs a `warning` for the position, which no executor manages any more.
- SSI: HTTP 400 and 422, and HTTP 409 with code 409102 (insufficient buying power) or 409103 (insufficient account balance), are rejections. Any other 409, including 409100 (duplicate request), is an unknown outcome. `order_status` searches today's SSI order book by client ID.
- SSI fills without a `notifyId`, or with `notifyId` 0, are quarantined.
- SSI reports under the old (`VN30F2612`) or KRX (`41I1GC000`) futures code map to the instrument the node subscribed to or trades: the broker is told the node's instruments before it reads positions, and the first name a contract gets stays for the run.
- SSI raises when a subscription is accepted with some topics refused.
- DNSE: an amendment whose reply names a new order ID moves the client order to that ID; the old ID's state reports are logged and dropped, and its fills still count. The journal keeps the old ID, so after a restart check the new order at DNSE.

Questions to ask DNSE before trading:

1. Which `orderType` does the market order take on HOSE, HNX and VN30F, and is the price 0?
2. Does an amendment always create a new order ID, and does the new order report the old one's fills?
3. Which field holds the rejection reason: `error` or `errorMessage`?
4. Is the size in quote levels `quantity` or `qtty`, and the token field `tradingToken` or `trading-token`?
5. Which foreign-room field is the total and which the remaining room?
6. Does `lastPrice` always belong to `lastQuantity` in an order event?
7. Which `session` events does a restricted share get, and is the time field `time` or `sendingTime`?
8. Are STOP and OCO events sent on the order channel of an account that never placed one?

Questions to ask SSI before trading:

1. Is the market order MTL or MP on HOSE, HNX and VN30F?
2. Which error codes in a 409 reply prove that no order exists?
3. Which date format does `orderBook` take for `from` and `to`?
4. Is `notifyId` unique per account and day, and can it be 0?
5. Does a match event repeat after a reconnect?
6. Which flags does `market.FLAG` send besides ATO, LO, ATC, PT, C, BREAK and HALT?
7. Does a HALT flag apply to the whole board or to some symbols?
8. Which futures code do the streams use after the KRX switch?
9. What does an `fcoEvent` frame look like, and which channel carries it?

Amendments and OCO/OUO links map to optional broker capabilities, `async modify(client_order_id, *, price, quantity, trigger_price)` and `async link_orders(kind, client_order_ids, group_id)`; a broker without them makes `Runtime.modify_order` refuse (it returns `False` and logs) and `Runtime.link_orders` raise `NotImplementedError` (none of the shipped adapters has either, so cancel and resubmit). Conditional order types and links sent with an order need the broker to declare them in `ProviderInfo.conditional_orders`, for example `("STOP", "OCO")`; the risk engine refuses the others (rule 1). A broker whose event stream dies, or ends before the node stopped it, arms the kill switch and stops the node; a reconnect marker of a broker's user stream requests a reconcile pass, as a feed's does. **Dead man's switch.** At start, before the first order, the node arms every broker's dead man's switch `run.dead_man_s` seconds ahead (Hyperliquid `scheduleCancel`, Binance `countdownCancelAll` per traded symbol; a broker without `dead_man()` has none) and the supervisor re-arms it three times per countdown, so a crash, an out-of-memory kill or a lost VM leaves no quote resting for longer than `dead_man_s`. It is not re-armed once the kill switch is armed (the exchange then cancels what the kill's own cancels missed) and is cleared at a clean stop. In `live` mode a failure to arm stops the start; on `testnet` it is logged. `SIGINT` and `SIGTERM` stop a session gracefully. In `paper` mode the node refuses a provider that sends real orders. The shipped adapters for Alpaca and OANDA only reach their paper and practice endpoints; the Binance testnet adapter reaches the testnet. **None of the broker adapters was exercised against a real order here:** the offline tests use payloads that mirror the documented wire formats.

#### Order journal and restart

A testnet or live node that has a kill-switch state file keeps one order journal per broker next to it: `<state file stem>.orders.<provider>.jsonl`, for example `vietquant-killswitch.orders.hyperliquid.jsonl`. It follows the kill switch's per-node scope (see [crypto perpetuals](live-crypto.md#kill-switch)). Two brokers of the same provider in one node add their venue codes (`….orders.hyperliquid.HL2+HYPERLIQUID.jsonl`); keep those codes when you restart, or the node starts with an empty journal and the old file stays on disk. Before an order leaves the process, the venue writes it to the journal and calls `fsync`. If that write fails, the order is `REJECTED` and nothing is sent; later sends are refused as well. The journal then records whether the send went through or its answer was lost, plus every order report and fill the OMS applied. A checkpoint rewrites it every 10,000 records and at shutdown, keeping unresolved and open orders, instrument holds and the newest 1,000 finished ones. The client IDs of trimmed orders stay in the checkpoint as retired IDs (counter ranges per prefix for the OMS's `<prefix>-<counter>` IDs, the exact ID otherwise): the journal refuses to send a retired ID again, and on restart the OMS numbers new orders past the highest counter of its prefix that the journal holds, kept or retired.

On the next start the node reads the journal back before the venue starts:

| Journal says | After the restart |
|---|---|
| the send never finished, or its answer was lost | restored as `SUBMITTED` under the strategy ID `recovered` and never sent again; the venue queries `order_status` (read-only), requests a reconciliation snapshot at once and holds new exposure on its instrument as above |
| acknowledged and still working | restored as an open order under `recovered`, so its late fills are booked; a snapshot is requested and reconciliation closes it if the venue no longer lists it |
| finished | kept only to answer late reports: a late fill is booked once, a repeated trade ID is ignored |

The journal keeps each order's venue order ID. DNSE and SSI name the order in the reply to the send, before their stream reports it: the venue writes that ID to the journal as soon as it handles the reply. If the process dies after the send and before the reply is handled, the journal has no venue ID for the order; it is restored as an unresolved send (first row above), queried read-only and reconciled, and you should check it at the broker.

Before it connects, the venue passes every restored order that is not finished to the broker's optional `restore_orders` hook. Each order is a `RestoredOrder` from `vietquant.adapters.base`: client ID, instrument, side, quantity, order type, price, venue order ID, and the quantity and notional already booked. The hook lets the broker match the order's reports and fills and cancel it:

| Broker | What `restore_orders` uses |
|---|---|
| Hyperliquid | the `cloid` derived from the client ID, and the venue's `oid`: fills and updates resolve to the client ID, and `cancel` addresses the order |
| DNSE | the venue order ID, because DNSE reports carry no client ID; fill tracking starts at the booked quantity and notional, and the order's update history is read once at start (see below). An order restored without a venue ID is skipped: its reports cannot be matched to it and `cancel` refuses it |
| OANDA | the size and filled quantity |
| Binance spot | the symbol, which `cancel` needs |
| Binance USD-M | the symbol and venue order ID: `cancel` needs no lookup, and missed-fill recovery and the dead man's switch cover the symbol |
| Alpaca, SSI | no hook: their reports carry the client ID, and `cancel` addresses the order by it |

A strategy that submits a restored client ID again gets the existing order back; nothing is sent. No strategy manages a restored order, but the kill switch and `run.cancel_on_shutdown` cancel it with the rest. Executors are not restored either: the exit levels they watched on a broker that keeps no stop orders are gone, and the position they opened is unprotected until someone acts. At start `RuntimeExecutorStrategy` logs a `warning` for each of its instruments that holds a position, with the symbol and the quantity ([executors](executors.md#on-the-runtime)). The node seeds cash and positions from the broker at start (`account.sync_from_broker`), so fills that happened while the node was down come from that snapshot, not from the journal. Hyperliquid, Binance spot and USD-M, OANDA, Alpaca and SSI report each execution on its own and do not send again what filled while no node listened (Hyperliquid's first fill snapshot of a connection is dropped), so only later executions reach the ledger. DNSE reports an order's cumulative filled quantity and average price instead. Right after the DNSE broker reads the positions at start, it reads the update history of each restored order (`GET /accounts/{no}/executions/{orderId}`) and reports one fill per update, stamped with the time DNSE recorded it; the rule below then books only the fills after the snapshot. If an order's first stream report comes before that read, the read happens then. If the read fails, the node does not start (or, when a stream report started the read, the broker's stream fails); check the order at DNSE. A fill that arrives before the seed, or a fill of an order created before the seed and stamped (`ts_event`) at or before the instant just before the node requested the positions, updates the order and the journal but not the ledger, because the snapshot already holds it; the node logs it at `warning` level (`… the ledger is not`) and requests a reconciliation pass. Later fills are booked. This assumes the broker stamps an execution with the time it happened, on a UTC clock that agrees with the node's: a skew between the two clocks, or an execution between the request and the broker's answer, shows up as a position difference that reconciliation reports. In a node with several brokers, the DNSE history read can reach the runtime before the ledger is seeded from the other brokers; a DNSE fill between its positions read and its history read is then not booked, and reconciliation reports the difference.

A second process that opens the same journal is refused at start (a POSIX lock on `<journal>.lock`). A record that cannot be read, or that lacks a client order ID the journal can trust, makes the node refuse to start as well. A torn last line from a crash during a write is dropped, because its order had not been sent. With the node stopped, `repair_journal(path)` from `vietquant.runtime.orderjournal` moves untrusted records to `<journal>.quarantine.jsonl` and keeps the rest. An order among them may still be at the venue, so check the broker's orders and trades before the next start.

A send that the broker never confirms stays unresolved across restarts, and so does its exposure hold. After checking the broker's order and trade records, stop the node and close it:

```python
from vietquant.runtime.orderjournal import resolve_journal_order

resolve_journal_order(
    "vietquant-killswitch.orders.hyperliquid.jsonl",
    "VQ67a1b2c3-00000004",
    "rejected",  # never reached the venue; or "canceled" / "expired"
    "not in the broker's order history for 2026-12-18",
)
```

A late execution of a resolved order is still booked once. An instrument hold that no broker snapshot can end (for example a flat position that the broker does not list, or reconciliation that is turned off) is released the same way, with the node stopped, after checking the broker's positions and trades:

```python
from vietquant.runtime.orderjournal import resolve_journal_hold

resolve_journal_hold(
    "vietquant-killswitch.orders.hyperliquid.jsonl",
    "HYPERLIQUID:BTC",
    "broker statement: one 0.1 fill on 2026-12-18, booked by hand",
)
```

The journal records what this process sent and heard. It is not the broker's statement and does not replace reconciliation.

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

**Replay.** A recording is a replay source: `replay.files` takes JSONL files or directories, merges them by `ts_init` (ties break by source position, then order within the source), and raises if a source goes backwards in time. A trade or fill whose kind, instrument and trade ID (for a fill also the client order ID, because every paper run numbers its fills from 1) another source already supplied (two recordings of one feed, or one run folder given twice) is dropped, and one `RuntimeWarning` counts the drops; events without a trade ID are kept, and so are repeats inside one source. IDs are remembered for at least one hour of arrival time. Replaying the same files with the same config is deterministic. Lake contents replay by passing `TradingNode(config, events=lake.events(instruments, kinds=[...]))`; the tutorial does this and gets the same fills as the JSONL replay. Record only market data in a directory you replay (the default): order, fill and log events are outputs of a run, not inputs.

**Audit.** `vietquant.runtime.audit.audit_recording(paths, ...)` reads a recording made with `kinds: "all"` in one pass and checks every order, fill, position and account event: order lifecycles, fills of acknowledged orders only (on the order's side and instrument, stamped no earlier than the acknowledgement, each execution once) and never after a cancel, fills inside the limit and backed by a trade or touch at their venue time (a taker fill may take the touch standing then), maker liquidity (`expect_maker`), fees equal to the rules' schedule, one position per fill equal to the running sum of fills and inside `max_position`, the order rate, the reference age of each order (`references`), and the final cash. `AuditReport.format_text()` prints each check with how many events it looked at and how many broke it, plus statistics (fills, turnover, fees, realized and marked P&L, markouts at 1, 10 and 60 s). A fill is judged on the clock the venue matched on: the exchange's (`ts_event` of the market data, for a broker and for the simulated venue by default) or the local arrival clock (`ts_init`, `match_clock="arrival"` and older recordings). The audit takes `match_clock` (or `venue.match_clock` of the config) when it is given and otherwise the clock on which more fills have a market event behind them, and reports it. So a recording in which every fill fits only the other clock passes unless the clock is named: name it when you know it. Stamps are compared with the acknowledgement only as finely as they are given (whole seconds or milliseconds), a market order or a fill of unstated liquidity may take any quote standing at its time, and the audit cannot tell whether a real exchange would have filled the order. A paper session recorded by a version that stamped fills with the wall clock needs that delay as `fill_window_s`. `examples/live/verify_paper_session.py` runs the audit, replays the recorded market data through the same config in backtest mode and audits that, and runs the tick simulator on the same recording. `options_from_config(config)` returns the options a node config implies (initial cash, position and order-rate limits, the references of `cross_venue_maker` strategies, `expect_maker` and `match_clock`), and `vietquant live audit` does all of it from the command line:

```bash
vietquant live audit runs/recordings/paper_cross_venue --config examples/live/paper_cross_venue_maker.json \
    --provider-rules --fill-window 0.25
```

`vietquant feed record PROVIDER --symbols … --out DIR` records a provider's stream without running strategies (`--gzip`, `--kinds`, `--duration`); it writes the same run-folder layout, ends gzip members and `fsync`s every 5 seconds also while the feed is quiet, and `SIGINT`/`SIGTERM` stop it and close the files cleanly; `vietquant feed tail PROVIDER --symbols … --limit N` prints events as JSON lines.

## Live mode and its guard

`mode: "live"` needs **both**:

1. `"i_understand_this_sends_real_orders": true` in the config, and
2. `--live` on the command line.

Either alone is refused at construction, before any connection is made, and the flag is rejected in any other mode so a config cannot carry a stale acknowledgement. Live mode also requires `venue.type: "broker"`, `VIETQUANT_ALLOW_MAINNET=1` in the environment and explicit risk limits (an entry of `risk.max_position_by_instrument` for every traded instrument, `max_order_notional`, `max_gross_exposure` and a `daily_loss_limit` that arms the kill switch, and `killswitch.stale_data_ms`); a node that lacks any of them refuses to start and lists what is missing (see [crypto perpetuals](live-crypto.md#modes-and-the-live-guard)). A live node also logs one `warning` naming the optional limits it runs without: `risk.max_orders_per_second`, `risk.max_open_orders` (or `max_open_orders_per_instrument`), `risk.price_collar_bps`, `risk.max_consecutive_rejects` and `killswitch.reject_rate`; they do not block the start. Credentials come from environment variables only (see [providers](providers.md#credentials)) and are never written to events, logs or files. `paper` and `testnet` modes with a broker venue refuse providers that send real orders.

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
| `vietquant live audit RECORDING… [--config CONFIG] [--provider-rules] [--fill-window S] [--match-clock exchange\|arrival] [--json]` | Audit a recording made with `kinds: "all"` (see [Replay and recording](#replay-and-recording)); `--config` reads the account cash, position and order-rate limits and the maker references from the node config that made it, `--provider-rules` reads each instrument's tick, lot and fees from the venue. Exit 0 when every check passes, 1 otherwise |
| `vietquant feed record PROVIDER --symbols S [--channels C] [--duration S] [--out DIR] [--gzip] [--kinds K] [--option KEY=VALUE]` | Record a stream to JSONL |
| `vietquant feed tail PROVIDER --symbols S [--channels C] [--limit N] [--duration S] [--option KEY=VALUE]` | Print events as JSON lines |

`Ctrl-C` (`SIGINT`) and `SIGTERM` (`docker stop`, `kill`) stop a paper or live session gracefully: the node stops strategy timers and refuses every new order from then on (reason `the node is shutting down: no new orders`, so a strategy that answers a cancel with a requote, or sends from `on_stop`, sends nothing; kill-switch flatten orders and margin liquidations still go out), cancels open orders (`run.cancel_on_shutdown`), waits for the submits still inside a broker (at most `killswitch.cancel_timeout_s`) and, if there were any, cancels again the orders that were not yet acknowledged at the first cancel, since that cancel can reach the venue before the order does. While orders of the node stay open it sends their cancels again (after 0.25 s, then each gap twice the last) until `killswitch.cancel_timeout_s` has passed, so a broker that refuses cancels for a moment still gets them. It then clears the dead man's switch unless the kill switch is armed or an order is still open: the switch then stays armed at each broker that armed one (its exchange cancels what is left), and an order left open at a broker without one is logged as an `error` that names it (client and venue order id, instrument, side, quantity remaining) so you can cancel it at the broker. Then it runs `on_stop`, closes the venue, recorder and providers, and prints the summary. A stop after a kill whose state file could not be written waits until it is written (see [crypto perpetuals](live-crypto.md#kill-switch)). A failing feed arms the kill switch and ends the session. The summary reports mode, event count, orders by final state, fills, cash, equity, fees, positions, warning and error counts and the kill-switch state; `--json` prints the same as one JSON object. The API server can host nodes too (`vietquant serve --node CONFIG`, see [deployment](deployment.md)).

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
