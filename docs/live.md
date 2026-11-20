# Live trading: the event runtime

`vietquant.runtime` runs a strategy against a stream of events and keeps the machinery around it — clock, order management, pre-trade risk, accounting, a venue and a recorder — identical whether the events come from a file, a synthetic generator, a public WebSocket feed or a broker. A **trading node** builds all of it from one JSON config and runs it in one of three modes:

| Mode | Events | Clock | Orders go to |
|---|---|---|---|
| `backtest` | Replayed: synthetic or CSV bars, recorded JSONL files, or events you pass in | Simulated; time moves with the data | The simulated venue |
| `paper` | Real feeds from [providers](providers.md) | Wall clock | The same simulator (`venue.type: "paper"`), or a paper/practice broker (`"broker"`) |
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

So an order created while handling data at time `t` can first execute against data at a later time: no strategy trades on information it could not have had. Handlers are synchronous. Events published from inside a handler are queued and delivered after the current event has reached all its handlers; delivery order is fixed (ascending priority, then subscription order), so the same input always gives the same call sequence.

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
from vietquant.runtime.node import RulesRegistry, Runtime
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

`market_maker` and `twap_executor` are examples of the strategy API, not production algorithms.

## Node config reference

A node config is one JSON object. Unknown keys are errors that name the field. Money values are strings or integers; floats are rejected.

| Key | Meaning |
|---|---|
| `description`, `name` | Free text; `name` labels the node on the API server |
| `mode` | `backtest`, `paper` (default) or `live` |
| `market` | Market-rules id used for every instrument (see [markets](markets.md)), for example `crypto.spot` |
| `markets` | Rules per venue prefix, for example `{"HOSE": "vn.hose"}`; an exact instrument id also works as key |
| `account` | `currency` (default: the rules' currency, else `USD`), `initial_cash` (default `"100000"`), `sync_from_broker` (default `true`; broker venues only) |
| `feeds` | Paper/live: list of `{"provider", "symbols", "channels", "options"}`; `channels` from `trades`, `quotes`, `book`, `bars`, `status` (default `["trades"]`); `options` go to the provider constructor, for example `{"base_url": "https://data-api.binance.vision"}` |
| `replay` | Backtest data, one or more of `synthetic`, `csv`, `files`, plus `start` / `end` (ISO-8601 with offset) |
| `venue` | See [Venues](#venues) |
| `strategies` | List of `{"name", "params", "instruments", "id"}`; `instruments` default to the replayed instruments |
| `risk` | See [Risk engine](#risk-engine-and-kill-switch) |
| `record` | `{"dir": "...", "gzip": false, "kinds": [...]}` for JSONL or `{"lake": "...", "kinds": [...]}` for Parquet; exactly one of `dir` and `lake`; `kinds` are event kinds or `"all"` (default: market data); relative paths resolve against the config's directory |
| `run` | `duration_s` (stop a session after N seconds), `cancel_on_shutdown` (default `true`), `on_strategy_error` (`kill`, the default, arms the kill switch when a handler raises; any other value only logs), `max_events` (limit a replay) |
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

1. The kill switch is armed.
2. The daily loss limit is reached.
3. The order is malformed (quantity, order type allowed by the market, time in force, limit price).
4. Market rules: lot size, tick, order caps and the daily price band from the instrument's latest `status` event (floor and ceiling, else the reference price).
5. Trading session and instrument status (only when `check_sessions` is on; the default is on for `paper` and `live`, off for `backtest`).
6. Selling: unsettled quantity under T+n, and short selling where the market forbids it (counting open sell orders).
7. `max_order_notional`.
8. `max_position` (quantity) and `max_position_notional`, projected with open orders.
9. `max_gross_exposure`.
10. `require_buying_power` for cash accounts.
11. `max_orders_per_second`.

| `risk` key | Meaning |
|---|---|
| `max_order_notional`, `max_position`, `max_position_notional`, `max_gross_exposure` | Positive decimals; omitted means no limit. Limits that need a price use the order price, else the latest price; with no price available the order is rejected, not waved through |
| `max_orders_per_second` | Positive integer |
| `daily_loss_limit` | Positive decimal; compares equity with equity at the first check of the `timezone` day |
| `auto_kill_on_daily_loss` | Default `true`: a breach arms the kill switch |
| `max_consecutive_rejects` | Arms the kill switch after N consecutive risk rejections |
| `check_sessions`, `require_buying_power` | Booleans |
| `timezone` | IANA zone that defines the loss-limit day (default `UTC`) |

**Kill switch.** Arming it blocks every new order and asks the venue to cancel all open ones. It is idempotent and logs one `error` event. It does **not** flatten positions: closing exposure is a human decision, and the ledger keeps marking what is held. It arms itself on a daily-loss breach (with `auto_kill_on_daily_loss`), after `max_consecutive_rejects`, when a handler raises (`run.on_strategy_error`), when a feed fails, when event processing fails and when a broker stream dies. `Runtime.kill_switch(reason)` arms it by hand and `Runtime.rearm()` clears it. A killed `live run` exits with status 3.

## Accounting

The ledger is single-currency and exact: every instrument's rules must quote the account currency, and an order on an instrument quoted in another currency is rejected.

- **Cash products** (`rules.margin` unset): a fill moves `quantity × price × multiplier` of cash immediately; equity is cash plus the marked value of positions.
- **Margined products** (futures, perpetuals): fills move no notional cash; realized PnL is credited when a position is reduced, unrealized PnL is part of equity, and `margin_used` follows the rules' margin. `settle_variation` can book daily mark-to-market into cash.
- Positions use average cost; a flip through zero resets the average price to the fill price.
- **T+n settlement.** Bought quantity is unsettled until the start of the n-th trading day after the fill, per the market's calendar; sale proceeds are unsettled cash until then. `buying_power` excludes unsettled proceeds and the risk engine blocks sells of unsettled shares.
- Marks are the last trade, bar close or fill price; before any trade or bar, the quote mid.

Identities checked by the tests: `equity == cash + market value` for cash products and `equity == initial_cash + realized_pnl + unrealized_pnl − fees` for every product. With a broker venue and `sync_from_broker` (default), the ledger starts from the broker's cash and positions and the account currency must match; otherwise start-up position mismatches are logged.

## Venues

`venue.type` is `sim` (default for backtests), `paper` (default for paper) or `broker`.

| `venue` key | Meaning |
|---|---|
| `latency_ns` | Delay between submission and the order reaching the market (default 0) |
| `queue` | `back` (default): everything displayed at your limit price is ahead of you; `front`: nothing is |
| `respect_top_size` | Default `true`: a market order on quotes fills at most the displayed top size and waits for the next update for the rest |
| `slippage_bps`, `max_participation` | Fixed-bps slippage and a volume cap for bar fills |
| `commission_bps`, `sell_tax_bps` | Fees for rules derived from synthetic and CSV replays. With `market`/`markets` or provider rules the fee schedule comes from the market profile, and setting these keys is an error |
| `max_leverage`, `allow_short` | Per-fill leverage and short-selling guards, as in the bar engine (on top of the market profile's own short-selling rule) |
| `provider`, `options` | Broker venue only: the provider name (for example `oanda-practice`) and its constructor options |

### Simulated and paper venue

`paper` is the `sim` venue running on a wall clock with real feeds; its orders never leave the process. It picks a matching model per instrument from the data it has:

- **Bars.** Exactly the bar engine's model: an order is first eligible on the next bar; market orders fill at the open plus slippage, limit orders when the bar's range reaches the limit, with participation caps, and day/IOC/FOK orders lapse after the bar that could have filled them. `ATO` fills at the open and `ATC` at the close (a daily-bar approximation of the auctions).
- **Ticks** (trades, quotes, books). An order reaches the market `latency_ns` after submission and is acknowledged then. A *market* order takes liquidity at the best opposing prices: it walks levels with book depth, takes the top level with quotes, and fills at the last trade on a trade-only feed. A *limit* order that is marketable on arrival takes liquidity up to its limit; otherwise it rests with a queue position (`back` or `front`). A trade strictly through the limit fills the remainder at the limit as maker; a trade at the limit first consumes the queue ahead of you; a quote showing a smaller size at your price shrinks the queue; a crossing quote fills you. IOC cancels what is left after the arrival match, FOK needs the displayed liquidity to cover the whole order, day orders expire on a `CLOSED` status, and matching pauses while an instrument is `HALTED`.

### Broker venue

`BrokerVenue` forwards orders to a `Broker` from [providers](providers.md) and routes its events back through the same OMS and ledger. Strategy code is synchronous, so submits and cancels are scheduled on the asyncio loop; a failed send becomes a `REJECTED` event, never a silent drop. A broker whose event stream dies arms the kill switch and stops the node. In `paper` mode the node refuses a provider that sends real orders. The shipped adapters for Alpaca and OANDA only reach their paper and practice endpoints; the Binance testnet adapter reaches the testnet. **None of the broker adapters was exercised against a real order here:** the offline tests use payloads that mirror the documented wire formats.

## Replay and recording

The recorder subscribes to the bus and writes events of the chosen kinds to an `EventSink`. Two sinks ship:

**JSONL** (`record.dir`): one file per UTC day (of `ts_init`), event kind and instrument, appended to so a restart continues the day's files; `gzip` writes `.jsonl.gz`.

```text
runs/binance/2026-11-20/quote__BINANCE_BTCUSDT.jsonl.gz
runs/binance/2026-11-20/trade__BINANCE_BTCUSDT.jsonl.gz
```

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

`vietquant feed record PROVIDER --symbols … --out DIR` records a provider's stream without running strategies (`--gzip`, `--kinds`, `--duration`); `vietquant feed tail PROVIDER --symbols … --limit N` prints events as JSON lines.

## Live mode and its guard

`mode: "live"` needs **both**:

1. `"i_understand_this_sends_real_orders": true` in the config, and
2. `--live` on the command line.

Either alone is refused at construction, before any connection is made, and the flag is rejected in any other mode so a config cannot carry a stale acknowledgement. Live mode also requires `venue.type: "broker"`; credentials come from environment variables only (see [providers](providers.md#credentials)) and are never written to events, logs or files. `paper` mode with a broker venue refuses providers that send real orders.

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
| `vietquant live replay CONFIG [--json]` | Run the config's `replay` section as a backtest, whatever its `mode` |
| `vietquant feed record PROVIDER --symbols S [--channels C] [--duration S] [--out DIR] [--gzip] [--kinds K] [--option KEY=VALUE]` | Record a stream to JSONL |
| `vietquant feed tail PROVIDER --symbols S [--channels C] [--limit N] [--duration S] [--option KEY=VALUE]` | Print events as JSON lines |

`Ctrl-C` stops a paper or live session gracefully: the node cancels open orders (`run.cancel_on_shutdown`), runs `on_stop`, closes the venue, recorder and providers, and prints the summary. A failing feed arms the kill switch and ends the session. The summary reports mode, event count, orders by final state, fills, cash, equity, fees, positions, warning and error counts and the kill-switch state; `--json` prints the same as one JSON object. The API server can host nodes too (`vietquant serve --node CONFIG`, see [deployment](deployment.md)).

The configs in `examples/live/` are ready to run: `backtest_sma.json` (the bar strategy through the runtime), `backtest_momentum_risk.json` (momentum with a daily loss limit), `paper_binance_market_maker.json` (keyless public feed) and `paper_oanda_twap.json` (needs OANDA practice credentials in `OANDA_PRACTICE_TOKEN` and `OANDA_PRACTICE_ACCOUNT_ID`; not run against the real service).

## Limits and what is not modelled

- **Fills are a model.** Paper and tick backtests do not remove consumed liquidity from the book, ignore the market impact of your own orders and your queue priority among your own orders, and cannot see hidden liquidity. A paper fill is evidence the strategy's logic runs, not that the venue would have filled it.
- **Single currency.** One account currency; every instrument must quote it. Crypto pairs quoted in USDT run under the `crypto.spot` rules, which quote USD, so the account is configured as `USD` and USDT is treated as USD.
- **Cancels take time.** Cancel requests reach the venue after `latency_ns` like any order. A strategy that cancels and re-quotes in one step (the built-in `market_maker` does) has the old order still open when the new one is checked, and the risk engine counts both; with short selling forbidden, the replacement ask is rejected until the cancel is acknowledged.
- **Shutdown does not flatten.** A session ends with whatever position it holds; so does the kill switch.
- **Paper time is wall time.** A recording of a paper session replays deterministically, but not to the same orders: timers and latency alarms that ran on the wall clock run on the data's clock in a replay.
- **Fees and sessions come from market rules**, which are generic profiles, not your broker's schedule (see [markets](markets.md)).
- **No real broker has been exercised.** Vietnamese broker adapters (SSI, DNSE) need credentials that were not available, and OANDA, Alpaca and the Binance testnet adapters were not used to place orders.
