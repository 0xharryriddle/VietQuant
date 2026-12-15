---
description: "Running crypto perpetuals on the event runtime: paper, testnet and live modes, the live-mode refusal list, reconciliation against the broker, the kill switch with its triggers and state file, perpetual margin limits and the diagnostics a node reports."
---

# Crypto perpetuals: modes, reconciliation and the kill switch

The [event runtime](live.md) trades perpetual swaps on any broker that implements the broker contract below. This page covers what the node adds around such a broker: three ways to run it (paper, testnet, live), a refusal to start live without limits, a comparison of the broker's state with the node's own every few seconds, and a kill switch that cancels at every broker.

None of it was exercised against a real exchange: every example runs against in-memory fake brokers, and the tests do the same (`tests/test_runtime_reconcile.py`, `test_runtime_killswitch.py`, `test_runtime_modes.py`). Paper results and testnet fills are not live results, and a passing offline test does not tell you how a venue behaves under load. For the venue adapters see [Binance USD-M](binance-usdm.md); this page does not repeat venue facts.

## The broker contract the node uses

A broker is an object with the methods of `vietquant.adapters.base.Broker` (`connect`, `submit`, `cancel`, `account`, `positions`, `events`, `close`) plus two optional ones the node uses when they exist:

| Method | Used for |
|---|---|
| `open_orders() -> list[OrderEvent]` | Reconciliation: the orders open at the venue. Without it the order half of the comparison is skipped and only positions are checked |
| `cancel_all(instrument=None)` | The kill switch: one call cancels everything at that broker. Without it the node cancels the orders it knows one by one |
| `positions()` / `account()` | Reconciliation and the ledger at start; `AccountEvent.margin_used` feeds the margin limit |
| `order_status(order) -> OrderEvent \| None` | A submit whose outcome is unknown (the broker raised `UnknownOutcome`): the venue's report of the order, `None` when it has none. Without it the order stays `SUBMITTED` for reconciliation to decide |
| `dead_man(seconds, instruments=())` | The exchange-side dead man's switch: cancel this account's open orders `seconds` from now unless called again; `None` clears it. `run.dead_man_s` drives it |

A broker that cannot deliver reports any more raises from `events()` (or lets it end): the node then arms the kill switch and stops. A user-stream reconnect is a `LogEvent` whose data has `state` = `reconnected`; the node answers it with a reconcile pass, like a feed's.

A reduce-only order carries `tags={"reduce_only": "1"}`, and `time_in_force` is `"gtc"`, `"ioc"` or `"post_only"`.

## Modes and the live guard

| Mode | Events | Orders go to | Needs |
|---|---|---|---|
| `paper` | Live feeds | The simulator (`venue.type: "paper"`), or a paper-trading broker | nothing |
| `testnet` | Live feeds | A broker's test network; `venue.type` is `"broker"` | A provider whose `ProviderInfo.paper_trading` is true |
| `live` | Live feeds | A real broker | The acknowledgement, `--live`, `VIETQUANT_ALLOW_MAINNET=1` and the limits below |

`testnet` and `paper` refuse a broker that sends real orders ("sends real orders; use mode 'live'"), and a broker option `"network": "mainnet"` outside `live` is an error at construction. A `testnet` node has a kill-switch state file and a trigger file by default (see [Kill switch](#kill-switch)); a `paper` node only when you name them.

`live` refuses to start until all of these hold, and lists every one that does not:

- `VIETQUANT_ALLOW_MAINNET` is exactly `1` in the environment (`true` or `yes` do not count);
- `risk.max_position_by_instrument` has an entry for every instrument the strategies trade (a global `max_position` does not replace it, and with no strategy instruments the mapping must still be non-empty);
- `risk.max_order_notional`, `risk.max_gross_exposure` and `risk.daily_loss_limit` are set, and `auto_kill_on_daily_loss` is not `false`;
- `killswitch.stale_data_ms` is set: the stale-data trigger trips when the latest market event of a watched instrument is older than that on the node clock (`now - ts_event`: silence, lagged data and data that waited in the node's queue all count);
- for a broker option `"network": "mainnet"`, the broker's own `max_order_notional` (the broker enforces its cap before signing);
- the venue does not already hold a position beyond the limit (checked after connecting, before any strategy runs).

```python
import os

from vietquant.runtime.node import TradingNode

from vietquant.runtime.nodeconfig import NodeConfigError

os.environ.pop("VIETQUANT_ALLOW_MAINNET", None)
config = {
    "mode": "live",
    "i_understand_this_sends_real_orders": True,
    "market": "crypto.perp",
    "venue": {"type": "broker", "provider": "hyperliquid-testnet",
              "options": {"network": "mainnet"}},
    "feeds": [{"provider": "hyperliquid", "symbols": ["BTC"], "channels": ["quotes"]}],
    "strategies": [{"name": "market_maker",
                    "params": {"instrument": "HYPERLIQUID:BTC"},
                    "instruments": ["HYPERLIQUID:BTC"]}],
    "risk": {"max_order_notional": "2000"},
}
try:
    TradingNode(config, allow_live=True)
except NodeConfigError as exc:
    for item in str(exc).split("; "):
        print(item)
```

```text
mode 'live' refuses to start
missing: environment variable VIETQUANT_ALLOW_MAINNET=1
risk.max_position_by_instrument['HYPERLIQUID:BTC']
risk.max_gross_exposure
risk.daily_loss_limit
killswitch.stale_data_ms (the stale or lagging market-data trigger)
venue options.max_order_notional for 'hyperliquid-testnet' (the broker's own cap, required on mainnet)
```

## Perpetual margin and leverage

Two risk limits look at exposure relative to equity. Both apply to orders that add exposure; reduce-only orders always pass.

| `risk` key | Meaning |
|---|---|
| `max_leverage` | Projected gross exposure (the ledger's, plus this order) over equity must not exceed it |
| `max_margin_ratio` | No new exposure while `margin_used / equity` is at or above it |

`max_margin_ratio` uses the venue's own `AccountEvent` (`margin_used`, `equity`) once a broker has reported one, at start and on every reconciliation pass, because the exchange knows margin after funding, fees and cross-margin effects that the ledger does not model. Before that it uses the ledger's `margin_used`, which follows the `margin` of the market rules (`crypto.perp`: `perpetual_for(..., margin=...)`). Margin on non-positive equity counts as an infinite ratio. With several brokers the accounts are summed.

## Several brokers in one node

```json
"venue": {"type": "broker", "brokers": [
  {"provider": "hyperliquid-testnet", "venues": ["HYPERLIQUID"]},
  {"provider": "binance-usdm-testnet", "venues": ["BINANCE_USDM"]}
]}
```

An order goes to the broker whose `venues` list contains the venue code of its instrument id; an instrument for a venue no broker serves is rejected with the list of venues that are configured. One ledger, one OMS and one risk engine see all brokers, so `max_gross_exposure` and `daily_loss_limit` are account-wide. Amendments and OCO links are not routed. Reconciliation and the kill switch work per broker.

## Reconciliation

The OMS and the ledger are rebuilt from the events the node heard. A lost report, a restart or a hand-placed order makes them differ from the venue. The node therefore compares, every `interval_s` seconds and whenever a feed reports that its websocket reconnected, what each broker says (`open_orders()`, `positions()`, `account()`) with what it believes. A reconnect of a broker's own user stream (Hyperliquid, Binance USD-M) also asks for a pass; the Binance broker, whose stream does not replay, first fetches the fills of the gap with `GET /fapi/v1/userTrades` (from the last trade id it saw, per traded symbol) and emits them, so the ledger is usually right before the pass compares it (the OMS drops a trade it already booked).

| Mismatch | Meaning | Default policy |
|---|---|---|
| `unknown_order` | An order is open at the venue that the OMS never created | `adopt` |
| `missing_order` | The OMS has an open order the venue does not list (and it is older than `missing_grace_s`) | `adopt` |
| `order_state` | The venue shows open an order the OMS considers finished | `kill` |
| `position_drift` | Venue and ledger quantity differ by more than the tolerance | `kill` |
| `position_limit` | A venue position is larger than the risk limit for that instrument | `kill` |

The policy per kind is `log` (a warning), `adopt` (take the venue's state) or `kill` (arm the kill switch). `adopt` means: an unknown order is tracked as `external` and never re-sent (an order with no client id of ours is named `EXT-<venue order id>`); a missing order is closed as canceled; a position difference is booked as one synthetic fill at the venue's average price, so the ledger agrees with the venue. `order_state` and `position_limit` accept only `log` and `kill`.

A snapshot is taken while orders and fills are in flight, so one disagreement is not yet a fault. A mismatch must be seen on `confirmations` consecutive checks (default 2, the second `recheck_s` after the first) before it is reported; a `position_limit` breach is never delayed. A mismatch is classified by instrument, so a venue's broker is only compared with the instruments it serves.

```json
"reconcile": {"interval_s": 30, "on_reconnect": true, "confirmations": 2, "recheck_s": 1,
              "missing_grace_s": 5, "position_tolerance": "0",
              "tolerance_by_instrument": {"HYPERLIQUID:BTC": "0.0001"},
              "timeout_s": 10,
              "policy": {"position_drift": "kill", "unknown_order": "adopt"}}
```

Reconciliation is on by default in `testnet` and `live` nodes (`"enabled": false` turns it off) and in `paper` nodes that have a `reconcile` section, so a paper session on an existing broker keeps running as before; a `reconcile` section on a venue that is not a broker is an error. A snapshot that cannot be read (timeout, HTTP error) is logged as an error and counted; it never arms the kill switch by itself. With `account.sync_from_broker: false` the ledger starts flat, so a venue that holds a position shows up as a `position_drift` at the first check; set that policy to `log` if that is intended.

The core is `vietquant.runtime.reconcile` (no network, no asyncio, no clock): give it a `LocalView` of your OMS and the venue's snapshots, get the mismatches.

```python
from decimal import Decimal

from vietquant.core.domain import Side
from vietquant.runtime.events import OrderEvent, OrderState, PositionEvent
from vietquant.runtime.reconcile import LocalOrder, LocalView, ReconcileConfig, Reconciler

NS = 1_000_000_000
mine = LocalOrder("VQ-1", "HYPERLIQUID:BTC", "A1", True, "accepted", 0)
local = LocalView(
    open_orders=(mine,),
    find={"VQ-1": mine}.get,
    positions={"HYPERLIQUID:BTC": Decimal("0.5")},
)
venue_orders = [
    OrderEvent(ts_event=0, ts_init=0, client_order_id="", instrument="HYPERLIQUID:BTC",
               state=OrderState.ACCEPTED, side=Side.BUY, quantity=Decimal("0.2"),
               order_type="limit", price=Decimal("60000"), venue_order_id="B7"),
]
venue_positions = [
    PositionEvent(ts_event=0, ts_init=0, instrument="HYPERLIQUID:BTC", quantity=Decimal("0.8"),
                  average_price=Decimal("60100"), settled=Decimal("0.8")),
]
config = ReconcileConfig.from_dict({"confirmations": 2, "policy": {"position_drift": "log"}})
reconciler = Reconciler(config, limit_of=lambda instrument: Decimal(1))
for pass_number in (1, 2):
    outcome = reconciler.check("hyperliquid", 60 * NS, local, venue_orders, venue_positions)
    print(f"pass {pass_number}: confirmed={[m.kind.value for m in outcome.mismatches]} "
          f"pending={[m.kind.value for m in outcome.pending]}")
for m in outcome.mismatches:
    print(f"  {m.action:5} {m.kind.value}: {m.detail}")
```

```text
pass 1: confirmed=[] pending=['unknown_order', 'missing_order', 'position_drift']
pass 2: confirmed=['unknown_order', 'missing_order', 'position_drift'] pending=[]
  adopt unknown_order: hyperliquid reports open order B7 on HYPERLIQUID:BTC (buy 0.2 @ 60000) that the OMS never created
  adopt missing_order: the OMS has order VQ-1 on HYPERLIQUID:BTC accepted but hyperliquid does not list it
  log   position_drift: HYPERLIQUID:BTC: hyperliquid position 0.8, ledger position 0.5 (tolerance 0)
```

`await node.reconcile_now()` runs one pass over every broker on demand and returns the outcomes; `Runtime.reconcile(venue, orders, positions, scope=...)` is the same step for a snapshot you fetched yourself.

## Kill switch

Tripping the switch does these things, in this order; steps 1 to 3 start within the event-loop turn of the trigger:

0. **Before any trigger: the exchange-side backstop.** `run.dead_man_s` (default 60 in `live` and `testnet`) makes the exchange cancel the resting orders by itself when the node stops re-arming it (a crash, an out-of-memory kill, a lost VM); it is not re-armed once the switch is armed. `SIGTERM` stops `live run` like `Ctrl-C`: orders are cancelled and the dead man's switch cleared.
1. **No strategy can send.** The risk engine rejects every order with `kill switch active: <reason>`; cancels still work. A broker venue checks the switch again immediately before it hands an order to the broker, so an order that was created before the trip (queued, or waiting behind a slow broker) is refused with a `REJECTED` event whose reason starts with `kill switch active`.
2. **Writes a state file** (`armed`, `code`, `reason`, time) and logs one `error` event.
3. **Cancels.** `cancel_all` runs on every broker that has it, one task per broker, started at once, so a slow or failing broker does not delay the others; a broker whose `cancel_all` fails (or times out after `cancel_timeout_s`) falls back to per-order cancels, and a broker without `cancel_all` gets per-order cancels from the start.
4. **Waits for the submits that were already inside a broker** (at most `cancel_timeout_s`) and, if there were any, runs the cancels a second time: an order that reached the venue after the first `cancel_all` listed its open orders would otherwise survive the kill.
5. **Flattens, only with `"flatten": true`.** After the cancels finished, reduce-only IOC market orders against every nonzero position (the venue's own figures when the broker answers, else the ledger's). Flattening bypasses the risk engine on purpose: such orders can only shrink exposure, and so do the forced reductions of a margin call, which go out while the switch is armed. A refused amendment (`modify_order`) that arms the switch runs the whole procedure as a refused order does; the daily loss rule never blocks a reduce-only order. A position worth more than one order may carry (`risk.max_order_notional`, and the broker's own `max_order_notional`, which `live` mode requires) is cut into lot-rounded pieces, each worth at most 90% of the smaller cap at the last mark (the margin is for the slippage an IOC market order is priced with). The pieces go out one after the other, each after the previous one finished. A piece the venue rejects, or that does not finish within `cancel_timeout_s`, stops that instrument and logs an `error` (`flatten of <instrument> stopped at <quantity>: <reason>`); other instruments go on. The venue may still refuse or partly fill an IOC order; check the positions afterwards. With no price or no cap known the position is one order and the venue decides.

| Trigger | Code | Config |
|---|---|---|
| `node.kill(reason)` (any thread), `Runtime.kill_switch(reason)` | `manual` | |
| A file appears at `trigger_file` (`vietquant live kill`) | `file` | `killswitch.trigger_file` |
| `SIGUSR1` where the platform has it | `signal` | `killswitch.handle_signal` (default `true`) |
| Daily loss limit | `daily_loss` | `risk.daily_loss_limit` |
| Consecutive risk rejections | `consecutive_rejects` | `risk.max_consecutive_rejects` |
| The latest market event of a watched instrument is more than X ms old on the node clock (`now - ts_event`; an instrument that never delivered counts from the start) | `stale_data` | `killswitch.stale_data_ms` |
| The venue rejected at least a share of the orders sent in a window | `reject_rate` | `killswitch.reject_rate`, `reject_window_s`, `reject_min_orders` |
| A feed was silent, or away before it reconnected, for more than X s | `disconnected` | `killswitch.disconnect_s` |
| Reconciliation mismatch with policy `kill` | `reconcile` | `reconcile.policy` |
| A venue position beyond its limit (reconciliation, or a `PositionEvent` from the broker) | `position_limit` | `risk.max_position`, `max_position_by_instrument` |
| A feed raised, event processing raised, a broker stream died, a handler raised | `feed_failed`, `processing_error`, `broker_failed`, `handler_error` | `run.on_strategy_error` |

The reject rate counts what the **venue** refused, against orders that reached it; refusals by the risk engine never leave the node and do not count (`max_consecutive_rejects` covers those). Stale data watches the instruments the strategies name. The age is measured against the exchange's own stamp, so it includes the feed's normal lag and any offset of the host clock from the exchange (Hyperliquid's feed lags 0.2 to 0.9 s, see [hyperliquid](hyperliquid.md)): set `stale_data_ms` well above both, and keep the maker's `max_feed_lag_s` (default 2 s) below it, so the strategy pulls its quotes before the node stops. A feed's reconnect is the `LogEvent` an adapter emits after its websocket came back (its message says "reconnected", or its data has `state` = `reconnected`); the gap since the feed's last event is the time it was away.

```json
"killswitch": {
  "state_file": "run/killswitch.json", "trigger_file": "run/KILL", "poll_s": 0.5,
  "stale_data_ms": 5000, "reject_rate": 0.5, "reject_window_s": 60, "reject_min_orders": 5,
  "disconnect_s": 30, "flatten": false, "handle_signal": true, "cancel_timeout_s": 10
}
```

Relative paths resolve against the config's directory. `testnet` and `live` nodes default `state_file` to `vietquant-killswitch.json` and `trigger_file` to `vietquant-kill` there; every automatic trigger is off until configured.

**Re-arming is a decision.** A node never clears the switch by itself. A node whose state file says `armed`, or whose trigger file exists, refuses to start (`kill switch is armed (...); check the account, then reset it with: vietquant live kill CONFIG --reset`). `node.reset_kill_switch()` (or the CLI) removes the trigger file, records `armed: false` in the state file (the old reason stays in it) and lets strategies send again. A state file that cannot be parsed is not treated as clear: the node refuses to start until you look at it. The API server's rearm route clears the in-memory switch only.

```text
vietquant live kill CONFIG [--reason TEXT] [--mode MODE]   create the trigger file of the running node
vietquant live kill CONFIG --status [--mode MODE]          print the state file (exit 3 when armed)
vietquant live kill CONFIG --reset [--mode MODE]           clear trigger and state after a human decision
```

`live kill` reads the config for the two paths and does not need the node's process id; a running node notices the file within `poll_s`. A killed `live run` exits with status 3.

**`--mode` must be the mode the node was started in.** The default files depend on the mode (`testnet` and `live` have them, `paper` and `backtest` do not), and `live run --mode testnet` overrides the config. Without `--mode`, `live kill` uses the config's own `mode` (`paper` when it has none), so for a node started with `--mode testnet|live` pass the same `--mode` to the request, `--status` and `--reset` alike; they resolve the files in the same way. When the mode names no files, `--status` says so (`kill switch: unknown, ...`) and `--reset` does nothing, and the request fails with a message that names `--mode`. Files set explicitly in `killswitch` apply in every mode.

The example runs two fake brokers behind one node, trips the switch and shows that both `cancel_all` calls run one event-loop turn later, the state file, and the refusal to restart. (The path and the time differ per run.)

```python
import asyncio
import tempfile
from decimal import Decimal
from pathlib import Path

from vietquant.adapters.base import ProviderInfo
from vietquant.markets import get_market
from vietquant.runtime.events import AccountEvent
from vietquant.runtime.node import TradingNode


def info(name):
    return ProviderInfo(name=name, title=name, markets=("crypto.perp",), data=True,
                        streaming=True, trading=True, paper_trading=True, requires_key=False,
                        free_tier="", terms_url="", docs_url="")


class Broker:
    """Just enough of the broker contract to watch what the node asks of it."""

    def __init__(self, name):
        self.info = info(name)
        self.calls = []

    async def connect(self): ...
    async def submit(self, order): self.calls.append(f"submit {order.instrument}")
    async def cancel(self, client_order_id): self.calls.append("cancel")
    async def cancel_all(self, instrument=None): self.calls.append("cancel_all")
    async def open_orders(self): return []
    async def positions(self): return []
    async def account(self):
        cash = Decimal(5000)
        return AccountEvent(ts_event=0, ts_init=0, currency="USD", cash=cash, equity=cash,
                            buying_power=cash)
    async def events(self):
        await asyncio.sleep(3600)
        yield
    async def close(self): ...


class Feed:
    info = info("feed")

    async def stream(self, symbols, channels):
        await asyncio.sleep(3600)
        yield
    async def close(self): ...


async def main(folder):
    brokers = {"hl": Broker("hl"), "bn": Broker("bn")}
    config = {
        "mode": "testnet",
        "venue": {"type": "broker", "brokers": [
            {"provider": "hl", "venues": ["HYPERLIQUID"]},
            {"provider": "bn", "venues": ["BINANCE_USDM"]},
        ]},
        "feeds": [{"provider": "feed", "symbols": ["BTC"], "channels": ["quotes"]}],
        "strategies": [],
        "killswitch": {"flatten": False},
    }
    node = TradingNode(config, base_dir=folder, rules={"*": get_market("crypto.perp")},
                       provider_factory=lambda name, **options: brokers.get(name) or Feed())
    task = asyncio.create_task(node.run_live(install_signal_handlers=False))
    await asyncio.sleep(0.2)  # let it start
    node.kill("operator pressed the button")
    print("right after kill():", {n: b.calls for n, b in brokers.items()})
    await asyncio.sleep(0)  # one turn of the event loop
    print("one loop turn later:", {n: b.calls for n, b in brokers.items()})
    node.request_stop()
    result = await task
    print("killed:", result.killed, "| code:", result.kill_code, "| reason:", result.kill_reason)
    print((folder / "vietquant-killswitch.json").read_text())
    try:
        await TradingNode(config, base_dir=folder, rules={"*": get_market("crypto.perp")},
                          provider_factory=lambda name, **options: Feed()).run_live(
            install_signal_handlers=False)
    except Exception as exc:
        print(type(exc).__name__ + ":", exc)


with tempfile.TemporaryDirectory() as folder:
    asyncio.run(main(Path(folder)))
```

```text
right after kill(): {'hl': [], 'bn': []}
one loop turn later: {'hl': ['cancel_all'], 'bn': ['cancel_all']}
killed: True | code: manual | reason: operator pressed the button
{
  "armed": true,
  "code": "manual",
  "details": {
    "mode": "testnet"
  },
  "reason": "operator pressed the button",
  "schema": "vietquant.killswitch/1",
  "ts_ns": 1796703766307165000
}

NodeConfigError: kill switch is armed (manual: operator pressed the button; /var/folders/bm/rpwm2l3j7y1002bl0qjwpy6c0000gn/T/tmp33ijjxza/vietquant-killswitch.json); check the account, then reset it with: vietquant live kill CONFIG --reset
```

An order is not safe from the switch just because the strategy sent it before the trip. The next example gives the broker a 0.2 s submit: one order is already inside `broker.submit` when the switch trips, a second one is still queued. The first `cancel_all` finds nothing (the order is still on the wire), the queued order is refused, and the second `cancel_all`, run after the in-flight submit finished, cancels the order that landed.

```python
import asyncio
import tempfile
from decimal import Decimal
from pathlib import Path

from vietquant.adapters.base import ProviderInfo
from vietquant.core.domain import Side
from vietquant.markets import get_market
from vietquant.runtime.events import AccountEvent
from vietquant.runtime.node import TradingNode

HL = "HYPERLIQUID:BTC"


def info(name):
    return ProviderInfo(name=name, title=name, markets=("crypto.perp",), data=True,
                        streaming=True, trading=True, paper_trading=True, requires_key=False,
                        free_tier="", terms_url="", docs_url="")


class SlowBroker:
    """A venue that takes 0.2 s to accept an order; what rests is what cancel_all can cancel."""

    def __init__(self):
        self.info = info("slow")
        self.resting, self.log = [], []

    async def connect(self): ...
    async def submit(self, order):
        await asyncio.sleep(0.2)  # the order is on the wire
        self.resting.append(order.client_order_id)
        self.log.append(f"{order.client_order_id[-1]} rests")
    async def cancel(self, client_order_id): ...
    async def cancel_all(self, instrument=None):
        self.log.append(f"cancel_all cancels {len(self.resting)}")
        self.resting.clear()
    async def open_orders(self): return []
    async def positions(self): return []
    async def account(self):
        cash = Decimal(5000)
        return AccountEvent(ts_event=0, ts_init=0, currency="USD", cash=cash, equity=cash,
                            buying_power=cash)
    async def events(self):
        await asyncio.sleep(3600)
        yield
    async def close(self): ...


class Feed:
    info = info("feed")

    async def stream(self, symbols, channels):
        await asyncio.sleep(3600)
        yield
    async def close(self): ...


async def main(folder):
    broker = SlowBroker()
    config = {
        "mode": "testnet",
        "venue": {"type": "broker", "provider": "slow"},
        "feeds": [{"provider": "feed", "symbols": ["BTC"], "channels": ["quotes"]}],
        "strategies": [],
    }
    node = TradingNode(config, base_dir=folder, rules={"*": get_market("crypto.perp")},
                       provider_factory=lambda name, **options: broker if name == "slow" else Feed())
    task = asyncio.create_task(node.run_live(install_signal_handlers=False))
    await asyncio.sleep(0.2)
    rt = node.runtime
    inside = rt.submit_order("s", HL, Side.BUY, Decimal("0.1"), "limit", Decimal(90), "gtc")
    await asyncio.sleep(0.05)  # it is inside broker.submit
    queued = rt.submit_order("s", HL, Side.BUY, Decimal("0.1"), "limit", Decimal(90), "gtc")
    node.kill("operator pressed the button")
    await asyncio.sleep(0.6)
    print("broker log:", broker.log)
    order = rt.oms.get(queued)
    print("queued order:", order.state.value, "-", order.reason)
    node.request_stop()
    await task


with tempfile.TemporaryDirectory() as folder:
    asyncio.run(main(Path(folder)))
```

```text
broker log: ['cancel_all cancels 0', '1 rests', 'cancel_all cancels 1']
queued order: rejected - kill switch active: operator pressed the button
```

The sans-IO part is `vietquant.runtime.killswitch`: `KillConfig`, `KillMonitor` (stale data, silent feed, reject rate: feed it what happens, ask `check(now_ns)` on a timer), the state and request file helpers (`write_state`, `read_state`, `request_kill`, `reset`) and `Code`.

## Diagnostics

With [diagnostics](diagnostics.md) on (`VIETQUANT_DIAG=1` or `diag.enable()` before the node is built), the node reports under the component `vietquant.runtime.node` (layer `engines`):

| Name | Kind | Meaning |
|---|---|---|
| `step` | timing | One `Runtime.process` call: the engine step for one instant |
| `strategy:<id>` | timing | Every callback of that strategy (market data, orders, fills, timers); attached when the strategy subscribes, so enable diagnostics before building the node |
| `submit_ack:<VENUE>` | timing | Time from `venue.submit` to the first report of that order (accepted, rejected or filled), per venue code |
| `cancel_all:<provider>` | timing | One broker's `cancel_all` during a kill |
| `reconcile_snapshot:<provider>` | timing | Fetching one broker's orders, positions and account |
| `reject:risk`, `reject:venue` | counter | Orders refused by the risk engine / by the venue |
| `feed_reconnect` | counter | Reconnect markers seen on feeds |
| `margin_used`, `venue_equity` | gauge | The venue account's figures |

`vietquant.runtime.reconcile` reports `check` (timing) and `mismatch:<kind>` (counters); `vietquant.runtime.killswitch` reports `trigger:<code>` (counters). A failed cancel, snapshot or background task is counted as a handled error.

```python
from vietquant import diagnostics as diag
from vietquant.runtime.node import TradingNode

diag.enable()  # before the node is built: strategy timing is attached when strategies subscribe
config = {
    "mode": "backtest",
    "account": {"currency": "USD", "initial_cash": "100000"},
    "replay": {"synthetic": {"symbols": ["AAA"], "periods": 60, "seed": 3,
                             "start": "2026-01-05T00:00:00+00:00"}},
    "venue": {"type": "sim"},
    "strategies": [{"name": "bar:sma_crossover", "id": "sma", "params": {"fast": 3, "slow": 8}}],
    "killswitch": {"reject_rate": 0.5},
}
result = TradingNode(config).run()
snapshot = diag.snapshot()
for row in snapshot["timings"]:
    if row["component"] == "vietquant.runtime.node":
        print(f"{row['operation']:<18} calls={row['calls']:<4} errors={row['errors']}")
```

```text
step               calls=60   errors=0
strategy:sma       calls=104  errors=0
submit_ack:SIM     calls=11   errors=0
```

`diag.report()` adds the mean, p50, p99 and maximum of each row.

## Pulling the pieces out

`vietquant.runtime.reconcile` and `vietquant.runtime.killswitch` import only the standard library, `vietquant.diagnostics`, `vietquant.core` and `vietquant.runtime.events`; `vietquant layers deps vietquant.runtime.reconcile` lists four modules (`core.domain`, `diagnostics`, `runtime.events` and itself) and no third-party package. Both define `selftest()` (offline, returns the list of problems): `vietquant.runtime.reconcile.selftest()` and `vietquant.runtime.killswitch.selftest()`. The node (`vietquant.runtime.node`, built from `vietquant.runtime.kernel`, `vietquant.runtime.nodebuild` and `vietquant.runtime.nodekill`), the router (`vietquant.runtime.venues.multi`) and `RiskConfig` are the shell that connects them to a broker.

## Limits

- **Fake brokers and local servers only.** No order, cancel or signed request was sent to any exchange or testnet for this work; the dead man's switch heartbeat, the unknown-outcome query and the Binance missed-fill recovery were run against fakes, so check them on a testnet before relying on them. The brokers' behaviour under `cancel_all`, IOC reduce-only orders and rate limits is that of the adapter you use.
- **Reconciliation is eventual.** It compares snapshots, needs two sightings by default and runs every `interval_s`; a fill that the websocket lost is found at the next pass, not at once. An adopted venue position is a synthetic fill: its PnL starts at the venue's average price.
- **An adopted order with no client id of ours cannot be cancelled one by one**; only a broker-level `cancel_all` cancels it. A normal shutdown cancels the orders of this run only, never `cancel_all`.
- **Several brokers share one ledger** and one currency; amendments and OCO links are not routed.
- **Transport.** REST calls reuse an idle HTTPS connection per host (up to 4, dropped after 10 s idle or when the server closed it), so an order does not pay a new TCP and TLS handshake; calls through a proxy use `urllib` without reuse. A websocket that connects and delivers nothing (the server closes it at once) is retried with a growing, jittered delay (0.5 s doubling to 30 s) instead of at once; the delay restarts after a connection that carried a message or lived 30 s.
- **A stalled event loop.** A live timer that missed intervals fires once and then continues on its grid, not once per missed interval; the feed consumer yields to the loop every 256 events; with `run.conflate_quotes` (on by default) a backlog of 64 items or more keeps only the newest quote and the newest book snapshot per instrument (the summary's `conflated` entry counts the drops per kind; recordings keep every event).
- **The trigger file and the state file are local files.** A node on another machine needs its own, or a shared path.
- **A killed node keeps running** (feeds, reconciliation, marks) until stopped; it only stops sending. Positions stay open unless `flatten` is on.
- **Flatten is best effort**: IOC orders can fail to fill, and a position that changes while the cancels run is flattened at the size read after them.
