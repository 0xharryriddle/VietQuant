# Operations: protections, universe filters and notifications

Three pieces that keep a strategy out of trouble and tell you when something happens. All are pure Python (standard library only), deterministic, and usable in backtests and in the live runtime.

| Piece | Module | Borrowed from |
|---|---|---|
| Protections and trading locks | `vietquant.runtime.protections`, `vietquant.backtest.protect` | freqtrade `CooldownPeriod`, `StoplossGuard`, `MaxDrawdown`, `LowProfitPairs` |
| Point-in-time universe filter chains | `vietquant.data.universe_filters` | freqtrade pairlist handlers |
| Webhook and Telegram notifications | `vietquant.runtime.notify` | freqtrade webhook / Telegram |

To check a strategy for look-ahead bias, see [Strategy audits](strategy-audit.md).

## 1. Protections

A protection reads the trades a strategy has *closed* and, when a pattern looks bad, records a **lock**: no new entries for a symbol (or for everything) until a time. Locks stop entries only. Orders that reduce a position always pass.

### Durations

Durations are strings with a unit: `"30m"`, `"4h"`, `"2d"`, `"1w"` (calendar time), `"3 bars"` (needs `bar_ns`) and `"2 sessions"` (needs a trading calendar). A lock ends at the closing time of the trade that triggered it plus the duration, and on bar data it lifts at the first bar at or after that time (freqtrade's "round up to the next candle"). Sessions count from the session of the base time: `"1 session"` after a stop-out on Friday blocks the rest of Friday, `"2 sessions"` also blocks the next trading day. Sessions are trade dates of the calendar (`TradingCalendar.trade_dates`), so a CME Sunday evening or holiday does not count as one. Locks use the calendar's local time zone.

### Built-in protections

Each is built from a config object with a `method` key, for example `{"method": "StoplossGuard", "lookback": "2d", "trade_limit": 3, "stop_duration": "1d"}`.

| `method` | Keys | Locks when |
|---|---|---|
| `CooldownPeriod` (alias `Cooldown`) | `stop_duration` | a trade in the symbol closed less than `stop_duration` ago (that symbol only) |
| `StoplossGuard` | `lookback`, `trade_limit`, `stop_duration`, `only_per_symbol=false`, `only_per_side=false`, `required_profit=0.0`, `reasons=[stop_loss, stoploss, stoploss_on_exchange, trailing_stop_loss, liquidation]` | at least `trade_limit` trades in the lookback closed with an exit reason in `reasons` and `profit_ratio < required_profit`. Global by default. An empty `reasons` list counts every trade. |
| `MaxDrawdown` | `lookback`, `trade_limit`, `stop_duration`, `max_allowed_drawdown`, `mode="ratios"`, `starting_equity=1.0` | the closed-trade drawdown inside the lookback exceeds `max_allowed_drawdown` and there are at least `trade_limit` trades. Global. |
| `LowProfitPairs` (alias `LowProfitSymbols`) | `lookback`, `trade_limit`, `stop_duration`, `required_profit=0.0`, `only_per_side=false` | the symbol has at least `trade_limit` trades in the lookback and their summed `profit_ratio` is below `required_profit`. |
| `ConsecutiveLimitDownGuard` (Vietnam) | `days`, `stop_duration`, `band=None`, `require_locked=true` | a symbol closed at its price floor `days` sessions in a row. |

`MaxDrawdown` measures the largest peak-to-trough fall of the running sum of trade profits. In `"ratios"` mode it sums `profit_ratio` starting from 0; in `"equity"` mode it adds `profit_abs` to `starting_equity` and measures the relative fall. Freqtrade measures the drawdown of the cumulative `close_profit`, and its normalisation differs between versions (not verified against the source), so this formulation is VietQuant's own.

`ConsecutiveLimitDownGuard` takes its floor from the symbol's market rules, the same source and definition the bar engine uses: `rules.limits(previous_close)` of the `Rulebook` version in force on the bar's venue date (dated price band, floor rounded up to the tick). A session counts when the bar is *locked* at the floor (`open == high == low == close <= floor`, the engine's `locked_down`), so nobody could sell. Give the manager the rules per symbol: `ProtectionManager(..., rules={"HPG": get_rulebook("vn.hose")})`, or `ProtectedStrategy(..., rules=config.markets)`. `require_locked=false` accepts any close at or below the floor. A symbol without rules is never limit-down. `band` (a fraction such as `0.07`) is an explicit override used instead of the rules, with the floor rounded up to the instrument tick; the wide first-day band is not applied. The guard is a risk heuristic, not an exchange or broker rule.

### `ProtectionManager`

```python
from vietquant.runtime.protections import ClosedTrade, ProtectionManager

HOUR = 3600 * 10**9
manager = ProtectionManager(
    [{"method": "StoplossGuard", "lookback": "1d", "trade_limit": 2, "stop_duration": "6h"}]
)
for hour, symbol in ((1, "AAA"), (3, "BBB")):
    close = hour * HOUR
    manager.record_trade(ClosedTrade(symbol, "long", close - HOUR, close, -0.02, -200.0, "stop_loss"))

ok, reason = manager.allows("CCC", 4 * HOUR)       # (False, "StoplossGuard: 2 stop-outs ...")
assert not ok
assert manager.allows("CCC", 9 * HOUR)[0]          # 3h + 6h: the lock end is exclusive
print(manager.locks[0].until_ns // HOUR)           # 9
```

- `allows(symbol, ts_ns, side=None) -> (bool, reason)`: whether a new entry is allowed. `side` is `"long"` or `"short"`; with `only_per_side` rules only that side is checked, and `None` means a side lock blocks. The answer at `ts_ns` depends only on trades closed at or before it and on bars observed so far, so replays are deterministic.
- `record_trade(trade)`: add a closed trade. Closing times must not decrease.
- `observe_bar(symbol, ts_ns, bar, prev_close, tick)`: feed a finished bar to bar-driven rules (`ConsecutiveLimitDownGuard`).
- `locks`, `trades`, `active_locks(ts_ns)`: lock records (`Lock(protection, symbol, side, start_ns, until_ns, reason)`, `symbol=None` is global) and the trades seen. A lock is recorded once; it is only added again when it extends an existing lock for the same protection and scope.
- `reset()`: clear trades, locks and guard state.
- Constructor: `ProtectionManager(protections, bar_ns=None, calendar=None, tz=None, rules=None)`. `bar_ns` resolves `"N bars"`; `calendar` (a `TradingCalendar`) resolves `"N sessions"`; `rules` maps symbols to `MarketRules`/`Rulebook` for `ConsecutiveLimitDownGuard`.

`TradeTracker` turns fills into `ClosedTrade` records with average-cost accounting: a trade opens on the first fill from flat and closes when the position returns to zero; a fill that flips through zero closes the old trade (with the closing share of its fee) and opens the new one. `profit_ratio` is net profit over entry notional and `exit_reason` is the tag of the closing order. `build_protection(spec)` turns one config object into a protection object.

### `ProtectedStrategy` (bar engine)

`ProtectedStrategy(inner, protections, **env)` wraps any bar-engine strategy; the engine is unchanged. An entry (an order that opens or adds to a position) submitted while a lock covers its symbol and side is dropped and `Context.order` returns `0`; an order that crosses through zero is clipped to the closing quantity. The wrapper keeps `blocked` (what it stopped), `locks` and `closed_trades`. A strategy marks stop exits with `ctx.order(..., tag="stop_loss")`; that tag is the exit reason `StoplossGuard` looks for.

Fills happen before `on_bar` at the same timestamp, so a lock created by a fill at bar `t` is already in force for the decisions of bar `t`.

```python
from datetime import UTC, datetime
from decimal import Decimal

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.protect import ProtectedStrategy
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import NS_PER_DAY
from vietquant.data.bars import MarketData, synthetic_universe

instruments, bars = synthetic_universe(
    ["AAA", "BBB"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=250, seed=1
)
strategy = ProtectedStrategy(
    build_strategy("sma_crossover", {"fast": 5, "slow": 20}),
    [
        {"method": "CooldownPeriod", "stop_duration": "3 bars"},
        {"method": "LowProfitPairs", "lookback": "60 bars", "trade_limit": 3,
         "stop_duration": "20 bars"},
    ],
    bar_ns=NS_PER_DAY,
)
result = run_backtest(
    MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=Decimal(1_000_000))
)
print(result.strategy_name, len(strategy.locks), "locks,", len(strategy.blocked), "entries blocked")
```

`result.strategy_name` is `protected_<inner name>` and `result.strategy_params` lists the inner parameters and the protection configs, so a protected run is distinguishable from an unprotected one in studies.

### `ProtectionHook` (live runtime)

`ProtectionHook(protections, **env)` bundles a `ProtectionManager` and a `TradeTracker` behind the three calls a node needs:

- `on_fill(symbol, signed_qty, price, ts_ns, fee=0, tag="", multiplier=1)`: feed every fill; returns the trades that closed.
- `observe_bar(symbol, ts_ns, bar, prev_close, tick)`: feed finished bars.
- `check_order(symbol, signed_qty, held, ts_ns) -> str | None`: a rejection reason (`None` means allowed), suitable for `OrderEvent(REJECTED, reason=...)`. Reducing orders always pass.

`ProtectedStrategy` is built on the same hook, so the engine and a node produce identical locks from the same fills.

```python
from decimal import Decimal

from vietquant.runtime.protections import ProtectionHook

HOUR = 3600 * 10**9
hook = ProtectionHook([{"method": "CooldownPeriod", "stop_duration": "5h"}])
hook.on_fill("FPT", Decimal(100), Decimal("98"), 1 * HOUR)
hook.on_fill("FPT", Decimal(-100), Decimal("95"), 2 * HOUR, tag="stop_loss")
print(hook.check_order("FPT", Decimal(100), Decimal(0), 3 * HOUR))   # CooldownPeriod: cooldown after FPT trade closed ...
print(hook.check_order("VCB", Decimal(100), Decimal(0), 3 * HOUR))   # None
```

**Limits / not modelled.** Exit reasons come from order tags, so an untagged stop is not counted as a stop-out by `StoplossGuard` (give `reasons=[]` to count any losing trade). Locks are not persisted across restarts. Partial reductions are folded into one round trip; there is no per-partial-exit trade. On T+n markets a stop exit can fill days after the decision; the guard uses the fill time consistently (the trade closes when the shares are sold, not when the stop was decided).

## 2. Universe filter chains

`UniverseFilterChain` produces *which symbols to trade on each date*. It starts from the symbols listed on the date (a `Universe`, optionally narrowed to an index and a market) or from an explicit list, then applies filters in order. Every filter reads bars up to the evaluation date only, so a list for date `D` is what you could have computed on `D`. (Freqtrade's volume and percent-change pairlists use live tickers and cannot be backtested; these recompute from bars.)

Order matters: `VolumeFilter(top_n=30)` then `PriceFilter(min_price=15)` keeps the 30 most traded names and drops the cheap ones from them; the reverse keeps the 30 most traded among those above 15.

```python
from datetime import UTC, date, datetime
from decimal import Decimal

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.universe_filters import (
    PriceFilter,
    UniverseFilterChain,
    VolumeFilter,
)

def bars(symbol, close, volume, days=10):
    return [
        Bar(symbol, to_ns(datetime(2026, 1, 5 + i, tzinfo=UTC)),
            Decimal(close), Decimal(close), Decimal(close), Decimal(close), Decimal(volume))
        for i in range(days)
    ]

data = MarketData.from_bars(
    bars("AAA", 10, 1000) + bars("BBB", 50, 300) + bars("CCC", 20, 400) + bars("DDD", 100, 50)
)
chain = UniverseFilterChain(
    data, [VolumeFilter(top_n=2, lookback=5), PriceFilter(min_price=15)]
)
print(chain.select(date(2026, 1, 9)))     # ['BBB']: top 2 by traded value are BBB, AAA; AAA < 15
result = chain.run()                      # one evaluation per date of the data
print(result.symbols(date(2026, 1, 12)))
print(chain.fingerprint()[:12])           # hash of the whole spec
```

### Chain

`UniverseFilterChain(data, filters=(), *, universe=None, index=None, market=None, symbols=None, lag=0, tz=UTC, ticks=None, quotes=None)`

- `universe`, `index`, `market`: the base set is `universe.listed(day, market)`, intersected with `universe.members(index, day)` when `index` is given. Without a universe the base is `symbols` (sorted) or every symbol in `data`.
- `lag`: drop this many of the newest bars from every history read. Use `lag=1` to build the list at the open from the previous close.
- `tz`: the venue time zone that dates bars. A bar belongs to the date of its close timestamp in this zone.
- `ticks`: `{symbol: MarketRules | Rulebook | Decimal}`, for `PriceFilter(max_tick_ratio=...)`. A `Rulebook` gives the tick ladder in force on that date.
- `quotes`: `{symbol: [(ts_ns, bid, ask), ...]}` sorted by time, for `SpreadFilter`. Only quotes at or before the date are read.
- `select(day) -> list[str]`: the filtered symbols in the order the last filter left them.
- `run(days=None) -> FilteredUniverse`: evaluate every date in `days` (default: the dates of the data).
- `spec()` and `fingerprint()`: the JSON-safe description (base, `lag`, `tz` and every filter config) and its SHA-256. Record the fingerprint in a study so the universe rule is part of the result's identity.
- Filters can also be given as config objects: `{"method": "VolumeFilter", "top_n": 30, "lookback": 20}` (`build_filter`). `StatusFilter` takes a callable and needs code.

### Filters

| Filter | Keys | Keeps |
|---|---|---|
| `VolumeFilter` | `top_n=None`, `lookback=20`, `min_value=None`, `statistic="mean"`, `min_obs=lookback`, `value_multiplier=1` | the `top_n` symbols by traded value (`close × volume × value_multiplier`; the mean or median over the last `lookback` bars), and at least `min_value` if given. Symbols with fewer than `min_obs` bars are dropped. Output is sorted by value, highest first. Set `value_multiplier=1000` when prices are quoted in thousand VND. |
| `PriceFilter` | `min_price`, `max_price`, `max_tick_ratio`, `on_missing="drop"` | symbols whose last close is within the range and whose tick / price is at most `max_tick_ratio` (freqtrade `low_price_ratio`). On HOSE the ladder makes this a first-order screen: 10 VND on a 9,990 VND stock is 0.1%, 50 VND on a 10,000 VND stock is 0.5%. |
| `SpreadFilter` | `max_bps`, `lookback=20`, `source="auto"`, `on_missing="drop"` | symbols whose average relative spread is at most `max_bps`. `"quotes"` averages `(ask − bid) / mid` of the last `lookback` quotes; `"corwin_schultz"` averages the Corwin–Schultz (2012) high-low estimate over the last `lookback` bars (needs `lookback + 1` bars); `"auto"` uses quotes when the symbol has them. |
| `VolatilityFilter` | `min_vol`, `max_vol`, `lookback=20`, `periods_per_year=252`, `on_missing="drop"` | symbols whose volatility (sample standard deviation of `lookback` log returns × √`periods_per_year`) is within `[min_vol, max_vol]`. |
| `AgeFilter` | `min_days=0`, `max_days=None`, `from_bars=true` | symbols listed for `min_days` to `max_days` calendar days, from `Universe.first_listed` (the first bar date when the universe does not know the symbol and `from_bars` is true). |
| `ShuffleFilter` | `seed`, `frequency="daily"` | everything, in a seeded order. `"daily"` reseeds with the date; `"fixed"` uses the seed alone. The input is sorted first, so the order depends only on the seed, the date and the set. |
| `LimitFilter` | `count`, `offset=0` | `count` symbols of the current order starting at `offset`. |
| `StatusFilter` | `is_tradable(symbol, day)`, `label` | symbols for which the hook returns true. `StatusFilter.from_halts({"AAA": [(start, end)]})` drops a symbol inside half-open halt spells. Use it for halts, suspensions and warning or control lists from a data feed. |

`corwin_schultz_spread(highs, lows)` returns the two-day estimates `S = 2(e^α − 1)/(1 + e^α)`, floored at zero, as fractions.

### Result

`FilteredUniverse` holds the membership per evaluated date.

- `symbols(day)`: the ordered output in force on `day`: the latest evaluation at or before it, so a coarse schedule (`chain.run([first_of_each_month])`) works. Empty before the first evaluation.
- `is_listed(symbol, day)`, `listed(day)`, `ever_members()`.
- `to_universe(base=None, index="filtered") -> Universe`: runs of consecutive evaluated dates become membership spells of `index`; listings are copied from `base`. Pass it as `BacktestConfig.universe` and use `ctx.members("filtered")` in the strategy. A spell ends at the next evaluated date and the last one the day after the last evaluated date.

```python
universe = result.to_universe()
print(universe.members("filtered", date(2026, 1, 12)))
```

**Limits / not modelled.** No exchange warning or control lists ship with VietQuant; supply them through `StatusFilter`. `VolumeFilter` uses traded value from bars, not order-book depth. Spreads from Corwin–Schultz are estimates and can be noisy on illiquid names. Lot-size minimum turnover (100-share lots) is expressed with `min_value`.

## 3. Notifications

`vietquant.runtime.notify` sends events (fills, protection locks, errors, kill switch) to a webhook or a Telegram chat. Nothing is sent unless a channel is configured and its secrets are present in the environment.

**Secrets never appear in config or logs.** A channel config names environment variables (`url_env`, `secret_env`, `token_env`, `chat_id_env`); values are read when the notifier is built. Every log line and error text passes through `redact`, which replaces each secret value, including a bot token embedded in a URL, with `***`. Cleartext `http://` is accepted only for loopback hosts; everything else must be `https://`. A failing channel logs a warning and returns `False`; it never raises into trading code.

```python
import os
from decimal import Decimal

from vietquant.core.domain import Fill, Side
from vietquant.runtime.notify import NotificationManager, NotifyEvent

os.environ["VQ_WEBHOOK_URL"] = "https://example.invalid/hook"   # normally set outside the program
manager = NotificationManager.from_config(
    {
        "channels": [{"type": "webhook", "url_env": "VQ_WEBHOOK_URL"}],
        "settings": {"fill": "silent", "fill.stop_loss": "on", "lock": "on"},
        "rate_limit": {"limit": 20, "window_s": 60},
    }
)
fill = Fill(1, "FPT", Side.BUY, Decimal(100), Decimal("98.5"), 1_700_000_000_000_000_000)
print(manager.enabled, manager.render(NotifyEvent.from_fill(fill)))
# manager.notify(NotifyEvent.from_fill(fill, reason="stop_loss")) would POST to the webhook
```

### Channels

- `WebhookNotifier(url_env, *, secret_env=None, name="webhook", timeout=5.0, environ=None)`: POSTs `{"event", "text", "time", "silent", "data"}` as JSON. With `secret_env` the body is signed: header `X-VQ-Signature: sha256=<hex HMAC-SHA256 of the exact body>`. Slack-style and local chat gateways (Zalo and others have not been verified against the source) that accept a JSON webhook can reuse it.
- `TelegramNotifier(token_env="VQ_TELEGRAM_TOKEN", chat_id_env="VQ_TELEGRAM_CHAT_ID", *, api_base="https://api.telegram.org", name="telegram", timeout=5.0, environ=None)`: Bot API `sendMessage`; `silent` becomes `disable_notification`. Outbound only: for a bot that takes commands (status, pause, tune, A/B tests) see the [Telegram bot](bot.md).
- A channel whose environment variables are missing reports `enabled=False` and is skipped.

### `NotificationManager`

`NotificationManager(channels=(), *, settings=None, templates=None, rate_limiter=None, bypass_rate_limit=("kill_switch", "exit_waits.blocked"), background=False)`

- `notify(event_or_kind, **fields) -> int`: deliver; returns how many channels accepted. `notify("error", component="feed", message="stale")` builds the event for you.
- `settings`: a noise matrix. Keys are an event kind (`fill`, `lock`, `error`, `reject`, `kill_switch`, or your own) or `"<kind>.<reason>"` for events that carry a `reason` field. Values: `"on"`, `"silent"`, `"off"`. The most specific key wins; the default is `"on"`.
- `templates`: `str.format` templates per kind; missing fields render as `?`. Defaults: `fill`, `lock`, `error`, `reject`, `kill_switch`. An unknown kind without a template renders `kind: field=value, ...`.
- `RateLimiter(limit=20, window_s=60.0, clock=time.monotonic)`: sliding window. Suppressed messages are counted and reported on the next message that gets through. Kinds in `bypass_rate_limit`, or `<kind>.<state>` entries for events with a `state` field (default `exit_waits.blocked`), are never suppressed.
- `background=True`: each channel delivers on its own daemon thread, so a slow or hanging channel holds up neither the caller nor another channel; messages of the kinds in `bypass_rate_limit` go before the ones queued earlier. `flush(timeout=10.0)` waits for the queues at most that long in all (`None`: no limit) and returns `False`, with a warning, when messages are still queued. `close(timeout=10.0)` gives every channel up to `timeout` seconds side by side for what it has queued, then stops the threads; what has not gone out is not sent, and one warning gives its number and kinds per channel. `close` blocks: call it off an event loop (a node does).
- `NotificationManager.from_config(config, environ=None, clock=...)`: from a node config's `"notify"` object (keys `channels`, `settings`, `templates`, `rate_limit`, `bypass_rate_limit`, `background`). `background` defaults to `true` here: a node's event loop never waits for a channel (a webhook that does not answer would otherwise hold up the orders behind it by its timeout, 5 s per channel). `"background": false` delivers in the caller, on the event loop. `None` or `{}` gives a disabled manager; unknown keys raise `ValueError`.
- Event builders: `NotifyEvent.from_fill(fill, reason="")` and `NotifyEvent.from_lock(lock)`.

**Limits / not modelled.** Delivery is best effort with no retry or persistence. Commands from a chat are the [Telegram bot](bot.md)'s job, not this module's; a chat channel must never be the only key that lets a real order out. Inbound alerts are a separate feature: [webhook intake](#4-webhook-intake).

## 4. Webhook intake

`vietquant.runtime.webhook` accepts TradingView-style JSON alerts and turns them into orders (or signals) on a node. It never bypasses the risk engine: an accepted alert is only a `Strategy.submit` call, so order limits, sessions, protection locks and the kill switch decide whether it reaches the venue.

An alert is a JSON object:

| Field | Meaning |
|---|---|
| `symbol` | Symbol (`AAA`, resolved with the strategy's `venue`) or instrument id (`HOSE:AAA`); required |
| `side` | `buy` / `sell`; required with `qty`, optional with `target_percent` (it then fixes the sign) |
| `qty` or `target_percent` | Exactly one. `qty` is an order size; `target_percent` is the wanted position value as a percent of equity (negative = short), sized at `price` or the last price and rounded down to the board lot |
| `type`, `price` | `market` (default) or `limit` (needs `price`) |
| `id` | Idempotency key (`[A-Za-z0-9_.:-]{1,64}`); default: SHA-256 of the body |
| `ts` | When the alert was made: epoch seconds, ms, µs or ns, or ISO-8601 with an offset (`{{timenow}}`); required unless `require_timestamp=False` |
| `tif`, `tag` | Optional time in force and label (kept in the order's tags) |
| `secret` | The shared secret, in `mode="secret"` only |

**Authentication.** `mode="hmac"` (default) expects `hex(HMAC-SHA256(secret, raw body))` in a signature header (`sign(secret, body)` produces it; a leading `sha256=` is accepted). `mode="secret"` expects the secret in the body, for senders that cannot sign (TradingView cannot): it travels with every alert, so use HTTPS only. Both compare in constant time, secrets must be at least 16 characters, and no error text contains the secret. `WebhookStrategy(secret_env="NAME")` reads the secret from an environment variable so it stays out of config files.

**Gates, in order:** body size (`max_body_bytes`, 413), JSON (400), authentication (401), rate limit (`rate_limit=(count, seconds)` over authenticated requests, 429), field validation (422), timestamp window (`window_s`, default 300 s, both directions: stale or future alerts are refused with 409 `stale_timestamp`), `allow_symbols` (403), `max_qty` / `max_target_percent` (422), idempotency (a key already accepted inside the window is refused with 409 `duplicate`). A refused alert does not consume its key, and the idempotency store refuses new alerts (503 `store_full`) rather than forget a live key. `intake.stats` counts outcomes by code.

```python
import json
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.replay import bar_events
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.venues.sim import SimulatedVenue
from vietquant.runtime.webhook import WebhookStrategy, sign

SECRET = "a-long-shared-secret-123"

def ts(i):
    return to_ns(datetime.combine(date(2026, 1, 5) + timedelta(days=i), time(0), tzinfo=UTC))

bars = [Bar("AAA", ts(i), D(100), D(101), D(99), D(100), D(10_000)) for i in range(4)]
instrument = Instrument("AAA", tick_size=D("0.01"), lot_size=D(100))
rules = {"SIM:AAA": rules_from_instrument("SIM", instrument, currency="USD")}
rt = Runtime(
    rules=rules,
    venue=SimulatedVenue(rules.__getitem__),
    initial_cash=D(100_000),
    risk=RiskConfig(max_order_notional=D(60_000)),
)
hook = WebhookStrategy(
    None, ["SIM:AAA"], secret=SECRET, venue="SIM", allow_symbols=["AAA"], max_qty=1000
)
rt.add_strategy(hook)

events = list(bar_events(bars))
rt.start(events[0].ts_init)
for i, event in enumerate(events):
    rt.process([event])
    if i == 0:
        now = event.ts_init
        for alert in (
            {"symbol": "AAA", "side": "buy", "qty": "300", "id": "a1", "ts": now // 10**9},
            {"symbol": "AAA", "side": "buy", "qty": "300", "id": "a1", "ts": now // 10**9},
            {"symbol": "AAA", "side": "buy", "qty": "700", "id": "a2", "ts": now // 10**9},
            {"symbol": "AAA", "side": "buy", "qty": "100", "id": "a3", "ts": now // 10**9 - 3600},
        ):
            raw = json.dumps(alert).encode()
            print(alert["id"], hook.ingest(raw, sign(SECRET, raw), now_ns=now).to_dict()["code"])
rt.stop()
print([(r.outcome, rt.oms.get(r.order_id).state.value) for r in hook.records])
print(rt.accounting.quantity("SIM:AAA"))
```

```text
a1 accepted
a1 duplicate
a2 accepted
a3 stale_timestamp
[('order', 'filled'), ('order', 'rejected')]
300
```

The 700-share alert passed the intake (it is under `max_qty`) and was then rejected by the risk engine (`max_order_notional`), which is the point: the intake adds gates, it does not replace the risk checks.

**Serving it.** `WebhookStrategy.ingest(body, signature, now_ns=None)` is thread-safe, never raises and returns a `WebhookResponse` (`status`, `code`, `message`, `key`; `to_dict()`); status 200 means the alert was queued. The node's own thread dispatches queued alerts at the end of every instant and, in paper and live sessions, every `poll_ms` (default 100 ms); `drain()` does it by hand. An HTTP route only has to pass the raw request body and the signature header to `ingest` and return the response's `status` and `to_dict()`; the route is not part of this module. With `on_alert(alert, instrument)` set, accepted alerts are handed to your callback as signals instead of becoming orders.

As a node strategy: `{"name": "webhook", "params": {"secret_env": "VQ_WEBHOOK_SECRET", "venue": "HOSE", "allow_symbols": ["FPT", "VNM"], "max_qty": "5000", "rate_limit": [30, 60]}}`.

**Limits / not modelled.** The idempotency store is in memory: a restart forgets it, so an alert already accepted but younger than the window can be accepted again after a restart. Without timestamps (`require_timestamp=False`) a key only blocks replays for `window_s` after it was first seen. There is one shared secret, no per-sender keys or key rotation. `status 200` means queued; the order's fate is in its `OrderEvent`s and `strategy.records`. Alerts are not persisted.
