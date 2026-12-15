"""The runtime kernel and the trading node.

:class:`Runtime` wires clock, bus, cache, OMS, risk engine, ledger and a venue around any
number of strategies.  The *same* object runs a deterministic backtest (``run(events)`` with a
:class:`SimClock`), a paper session or a live session (``process(events)`` fed from feeds with
a :class:`LiveClock`).

Per timestamp ``process`` does, in this order:

1. end of the previous instant (``Strategy.on_instant``), then advance the clock (timers due at
   or before the new time fire first) and release due T+n settlements;
2. let the venue match the new market data (fills reach OMS and ledger before any strategy
   sees the data);
3. update the cache and the ledger's marks for every event of the instant;
4. publish the events to strategies.

So an order created while handling data at ``t`` can first execute against data at ``t' > t``:
no strategy trades on information it could not have had.  Order submission goes
strategy -> risk engine -> OMS -> venue; venue reports go venue -> OMS (state machine) ->
ledger -> bus.  Use ``portfolio`` (the ledger) for authoritative state inside a handler; the
cache catches up when the bus delivers the corresponding events.

:class:`TradingNode` builds a Runtime from a JSON config (see ``docs/live.md``)::

    {"mode": "backtest" | "paper" | "testnet" | "live",
     "market": "crypto.spot", "markets": {"HOSE": "vn.hose"},
     "account": {"currency": "USD", "initial_cash": "100000"},
     "feeds": [{"provider": "binance", "symbols": ["BTCUSDT"], "channels": ["trades"]}],
     "replay": {"synthetic": {...} | "csv": {...} | "files": [...], "start": ..., "end": ...},
     "venue": {"type": "sim" | "paper" | "broker", "latency_ns": 0, ...},
     "strategies": [{"name": "bar:sma_crossover", "params": {...}, "instruments": [...]}],
     "risk": {...}, "protections": [...], "notify": {...},
     "killswitch": {...}, "reconcile": {...},
     "record": {"dir": "..." | "lake": "..."}, "run": {...},
     "i_understand_this_sends_real_orders": false}

``run()`` executes backtests and replays; ``await run_live()`` paper/testnet/live sessions with
graceful SIGINT shutdown.  ``mode: "live"`` needs the explicit config flag, ``allow_live=True``
(the CLI's ``--live``), ``VIETQUANT_ALLOW_MAINNET=1`` and explicit risk limits; a node that
lacks any of them refuses to start and lists what is missing.  ``testnet`` runs on a
paper-trading broker.  A broker venue is reconciled with the OMS and the ledger
(:mod:`vietquant.runtime.reconcile`) and has a kill switch with automatic and manual triggers
(:mod:`vietquant.runtime.killswitch`); see ``docs/live-crypto.md``.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections import deque
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    MutableSequence,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, tzinfo
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any

from vietquant import diagnostics as diag
from vietquant.adapters.base import OrderRequest
from vietquant.backtest.execution import (
    BarExecutionModel,
    FixedBpsSlippage,
    NoSlippage,
)
from vietquant.backtest.financing import Financing
from vietquant.backtest.margin import MarginEvent, MarginPolicy, MarginRequest
from vietquant.backtest.orders import BarPolicy, OrderSpec
from vietquant.core.domain import (
    NS_PER_DAY,
    Bar,
    ContingencyKind,
    Instrument,
    Side,
    from_ns,
    to_ns,
)
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    TickLadder,
    TradingCalendar,
)
from vietquant.markets.rulebook import Rulebook, latest_rules, rules_on
from vietquant.runtime.accounting import Accounting, AccountOps
from vietquant.runtime.bus import Bus, Subscription
from vietquant.runtime.cache import Cache
from vietquant.runtime.clock import Clock, LiveClock, SimClock
from vietquant.runtime.events import (
    AccountEvent,
    BarEvent,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TimerEvent,
    TradeTick,
    instrument_id,
    split_instrument,
)
from vietquant.runtime.killswitch import (
    Code,
    KillConfig,
    KillMonitor,
    KillState,
    KillStateError,
    note_trigger,
    read_request,
    read_state,
    write_state,
)
from vietquant.runtime.killswitch import reset as reset_killswitch_files
from vietquant.runtime.notify import NotificationManager, NotifyEvent
from vietquant.runtime.oms import OmsError, OrderManager
from vietquant.runtime.protections import ProtectionHook
from vietquant.runtime.reconcile import (
    Kind,
    LocalOrder,
    LocalView,
    Mismatch,
    Outcome,
    ReconcileConfig,
    Reconciler,
)
from vietquant.runtime.recorder import EventSink, JsonlSink, Recorder
from vietquant.runtime.replay import bar_events, merge_events, window
from vietquant.runtime.risk import RiskConfig, RiskEngine
from vietquant.runtime.strategy import Strategy, make_strategy
from vietquant.runtime.venues import BrokerVenue, Venue, is_reconnect
from vietquant.runtime.venues.multi import MultiBrokerVenue
from vietquant.runtime.venues.paper import PaperVenue
from vietquant.runtime.venues.sim import RulesCost, SimulatedVenue

_ZERO = Decimal(0)
_MARKET_TYPES = frozenset({"trade", "quote", "book", "book_delta", "bar", "status"})
_CHANNELS = frozenset({"trades", "quotes", "book", "bars", "status", "funding"})
_STEP = diag.probe(__name__, "step")
_KILL_OWNER = "killswitch"
# A flatten piece is worth at most this share of the smallest per-order cap: IOC market orders
# are priced with slippage, which a broker's own notional check counts.
_FLATTEN_CAP_SHARE = Decimal("0.9")
_RECONCILE_OWNER = "reconcile"
ADOPTED_PREFIX = "EXT-"  # client order id given to a venue order that has none of ours


class NodeConfigError(ValueError):
    """Invalid node configuration; the message names the offending field."""


class UnknownMarket(NodeConfigError, KeyError):
    """No market rules configured for an instrument."""

    def __str__(self) -> str:
        return str(self.args[0])


# -- rules registry ---------------------------------------------------------------------


class RulesRegistry:
    """Resolve an instrument id to its :class:`MarketRules` or effective-dated
    :class:`~vietquant.markets.rulebook.Rulebook`: exact id, then venue prefix, then the ``"*"``
    default.  Consumers resolve a rulebook by the date of the event they handle."""

    def __init__(self, rules: Mapping[str, MarketRules | Rulebook] | None = None) -> None:
        self._rules = dict(rules or {})

    def add(self, key: str, rules: MarketRules | Rulebook) -> None:
        self._rules[key] = rules

    def __call__(self, instrument: str) -> MarketRules | Rulebook:
        rules = self._rules.get(instrument)
        if rules is None:
            venue = instrument.partition(":")[0]
            rules = self._rules.get(venue) or self._rules.get("*")
        if rules is None:
            raise UnknownMarket(
                f"no market rules for {instrument!r}: configure 'market' or 'markets' "
                f"(known keys: {sorted(self._rules)})"
            )
        return rules


def rules_from_instrument(
    venue: str,
    instrument: Instrument,
    *,
    currency: str,
    commission_bps: Decimal = _ZERO,
    sell_tax_bps: Decimal = _ZERO,
    allow_short: bool = True,
) -> MarketRules:
    """Continuous, always-open rules mirroring a bar-engine ``Instrument`` (flat tick, lot,
    multiplier, flat fees): what the parity tests and synthetic configs trade under."""
    return MarketRules(
        id=f"sim.{venue.lower()}-{instrument.symbol.lower()}",
        name=f"{venue}:{instrument.symbol} (derived from Instrument)",
        currency=currency,
        calendar=TradingCalendar("always-open", UTC, ()),
        ticks=TickLadder.flat(instrument.tick_size),
        lot_size=instrument.lot_size,
        odd_lot_allowed=False,
        band=None,
        fees=FeeSchedule(commission_bps=commission_bps, sell_tax_bps=sell_tax_bps),
        multiplier=instrument.multiplier,
        allow_short=allow_short,
        order_types=("ATO", "ATC"),
    )


def _timed(handler: Callable[[Event], None], probe: diag.Probe) -> Callable[[Event], None]:
    def run(event: Event) -> None:
        with probe:
            handler(event)

    return run


class _TimedBus(Bus):
    """A :class:`Bus` that times every strategy callback under ``strategy:<id>`` when
    diagnostics are on at subscription time (off: handlers are registered untouched, so the
    hot path pays nothing)."""

    def subscribe(  # type: ignore[override]
        self,
        event_types: type[Event] | Iterable[type[Event]],
        handler: Callable[[Event], None],
        *,
        instrument: str | None = None,
        priority: int = 0,
    ) -> Subscription:
        owner = getattr(handler, "__self__", None)
        if isinstance(owner, Strategy) and diag.enabled():
            handler = _timed(handler, diag.probe(__name__, f"strategy:{owner.id}"))
        return super().subscribe(event_types, handler, instrument=instrument, priority=priority)


# -- runtime kernel ---------------------------------------------------------------------


class Runtime:
    """Clock + bus + cache + OMS + risk + ledger + venue; see the module docstring."""

    def __init__(
        self,
        *,
        rules: Callable[[str], MarketRules | Rulebook] | Mapping[str, MarketRules | Rulebook],
        venue: Venue,
        clock: Clock | None = None,
        initial_cash: Decimal = Decimal(100_000),
        currency: str = "USD",
        risk: RiskConfig | None = None,
        order_prefix: str = "VQ",
        bar_history: int = 1000,
        strict: bool = True,
        on_handler_error: Callable[[Exception, Subscription, Event], None] | None = None,
        protections: ProtectionHook | None = None,
        notifier: NotificationManager | None = None,
        financing: Financing | None = None,
        margin: MarginPolicy | None = None,
        account_tz: tzinfo | None = None,
        oms: str = "netting",
        killswitch: KillConfig | None = None,
        reconcile: ReconcileConfig | None = None,
        retain_orders: int | None = None,
    ) -> None:
        self.rules_of = RulesRegistry(rules) if isinstance(rules, Mapping) else rules
        self.clock: Clock = clock or SimClock()
        self.bus = _TimedBus(on_error=on_handler_error)
        self.cache = Cache(bar_history=bar_history, retain_orders=retain_orders)
        self.oms = OrderManager(
            order_prefix,
            oms=oms,
            retain=retain_orders,
            on_warning=lambda text: self.log("warning", text, "oms"),
        )
        self.accounting = Accounting(initial_cash, currency, self.rules_of)
        self.account_ops: AccountOps | None = (
            None
            if financing is None and margin is None
            else AccountOps(self.accounting, financing=financing, margin=margin, tz=account_tz)
        )
        self.risk = RiskEngine(
            risk or RiskConfig(),
            rules_of=self.rules_of,
            cache=self.cache,
            accounting=self.accounting,
            oms=self.oms,
            now_ns=lambda: self.clock.now_ns,
            protection=protections,
        )
        self.venue = venue
        self.strict = strict
        self.strategies: list[Strategy] = []
        self.equity_curve: list[tuple[int, Decimal]] = []
        self.events_processed = 0
        self.venue_account: AccountEvent | None = None
        self.venue_positions: dict[str, PositionEvent] = {}
        self._sim = isinstance(self.clock, SimClock)
        self._instant: int | None = None
        self._instant_hooks: list[Strategy] = []
        self._currency_ok: set[str] = set()
        self._started = False
        self._kill_logged = False
        self.protections = protections
        self.notifier = notifier
        self._locks_seen = 0
        self._prev_close: dict[str, Decimal] = {}
        self._stopped = False
        self._timers_closed = False
        self._check_loss = self.risk.config.daily_loss_limit is not None
        self.on_kill: Callable[[str, str], None] | None = None
        self.killswitch_config = killswitch or KillConfig()
        self._monitor = (
            KillMonitor(killswitch) if killswitch is not None and killswitch.monitors else None
        )
        self.reconciler = (
            Reconciler(reconcile, limit_of=self.risk.position_limit)
            if reconcile is not None and reconcile.enabled
            else None
        )
        self._sent_at: dict[str, int] = {}
        # The cache learns order/position/account/fill state before any strategy hears of it.
        self.bus.subscribe(
            (OrderEvent, FillEvent, PositionEvent, AccountEvent),
            self.cache.update,
            priority=-1_000_000,
        )
        venue.connect(self._on_venue_event, self.clock, self.accounting)

    # -- StrategyHost -----------------------------------------------------------------

    def rules(self, instrument: str) -> MarketRules:
        """Rules in force now: the version of a rulebook on the event clock's venue-local date
        (the latest while the clock has not started)."""
        source = self.rules_of(instrument)
        rules = latest_rules(source)
        if isinstance(source, Rulebook) and self.clock.now_ns > 0:
            day = from_ns(self.clock.now_ns).astimezone(rules.calendar.tz).date()
            rules = rules_on(source, day)
        if instrument not in self._currency_ok:
            if rules.currency != self.accounting.currency:
                raise ValueError(
                    f"{instrument} is quoted in {rules.currency}, the account currency is "
                    f"{self.accounting.currency}"
                )
            self._currency_ok.add(instrument)
        return rules

    def owner_of(self, client_order_id: str) -> str | None:
        return self.oms.owner(client_order_id)

    def log(
        self,
        level: str,
        message: str,
        source: str = "runtime",
        data: Mapping[str, str] | None = None,
    ) -> None:
        now = self.clock.now_ns
        self.bus.publish(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level=level,
                message=message,
                source=source,
                data=dict(data or {}),
            )
        )

    def add_strategy(self, strategy: Strategy) -> Strategy:
        if self._started:
            raise RuntimeError("add strategies before start()")
        if any(s.id == strategy.id for s in self.strategies):
            raise ValueError(f"duplicate strategy id {strategy.id!r}")
        strategy._attach(self)
        self.strategies.append(strategy)
        if type(strategy).on_instant is not Strategy.on_instant:
            self._instant_hooks.append(strategy)
        return strategy

    # -- orders -----------------------------------------------------------------------

    def submit_order(
        self,
        strategy_id: str,
        instrument: str,
        side: Side,
        quantity: Decimal,
        order_type: str = "market",
        price: Decimal | None = None,
        time_in_force: str = "day",
        client_order_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        spec: OrderSpec | None = None,
    ) -> str:
        """Risk-check, record and route one order; returns the client order id.  ``spec`` carries
        the conditional / contingent fields (trigger, trail, expiry, flags, links)."""
        ts = self.clock.now_ns
        order, created = self.oms.create(
            instrument=instrument,
            side=side,
            quantity=quantity,
            order_type=order_type,
            price=price,
            time_in_force=time_in_force,
            strategy_id=strategy_id,
            ts=ts,
            client_order_id=client_order_id,
            tags=tags,
            spec=spec,
        )
        if not created:
            return order.client_order_id
        self.bus.publish(order.event(ts, ts))
        request = order.request()
        try:
            self.rules(instrument)
        except (KeyError, ValueError) as exc:
            self._reject(order, f"no market rules for {instrument}: {exc}", source="risk")
            return order.client_order_id
        reason = self.risk.check(request)
        self._announce_locks()
        if reason is not None:
            self._reject(order, reason, source="risk")
            if self.risk.killed:
                self.kill_switch(self.risk.kill_reason, self.risk.kill_code)
            return order.client_order_id
        if self._monitor is not None:
            self._monitor.on_order(ts)
        try:
            self.venue.submit(request)
        except Exception as exc:
            self._reject(order, f"venue error: {type(exc).__name__}: {exc}", source="venue")
        else:
            if diag.enabled():
                self._sent_at[order.client_order_id] = time.perf_counter_ns()
        return order.client_order_id

    def _reject(self, order: Any, reason: str, *, source: str) -> None:
        ts = self.clock.now_ns
        event = self.oms.reject(order, reason, ts)
        self.log(
            "warning" if source == "risk" else "error",
            f"order {order.client_order_id} rejected: {reason}",
            source,
            {"client_order_id": order.client_order_id, "instrument": order.instrument},
        )
        self.bus.publish(event)
        self._notify(
            "reject", symbol=order.instrument, reason=reason, order_id=order.client_order_id
        )
        if source == "venue":
            self._venue_rejected()
        else:
            diag.count(__name__, f"reject:{source}")

    def _venue_rejected(self) -> None:
        """The venue refused an order: count it, and let the reject-rate trigger decide."""
        diag.count(__name__, "reject:venue")
        monitor = self._monitor
        if monitor is None:
            return
        trigger = monitor.on_reject(self.clock.now_ns)
        if trigger is not None:
            self.kill_switch(trigger.reason, trigger.code)

    def cancel_order(self, client_order_id: str, strategy_id: str | None = None) -> None:
        """Ask the venue to cancel an open order (no-op for orders already finished)."""
        order = self.oms.get(client_order_id)
        if strategy_id is not None and order.strategy_id != strategy_id:
            raise ValueError(f"order {client_order_id} belongs to another strategy")
        if order.is_open:
            self.venue.cancel(client_order_id)

    def modify_order(
        self,
        client_order_id: str,
        strategy_id: str | None = None,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> bool:
        """Amend an open order after the risk engine re-checks the new values; returns whether
        the amendment was sent to the venue.  The venue's report updates the OMS."""
        order = self.oms.get(client_order_id)
        if strategy_id is not None and order.strategy_id != strategy_id:
            raise ValueError(f"order {client_order_id} belongs to another strategy")
        modify = getattr(self.venue, "modify", None)
        reason = None
        if not order.is_open:
            reason = f"order is {order.state.value}"
        elif modify is None or not getattr(self.venue, "supports_modify", True):
            reason = f"venue {self.venue.name!r} does not support amendments"
        else:
            spec = order.spec
            if trigger_price is not None:
                if spec is None or spec.trigger_price is None:
                    reason = "the order has no trigger price"
                else:
                    spec = replace(spec, trigger_price=trigger_price)
            if reason is None and price is not None and order.price is None:
                reason = "the order has no limit price"
            if reason is None:
                new = replace(
                    order,
                    price=order.price if price is None else price,
                    quantity=order.quantity if quantity is None else quantity,
                    spec=spec,
                )
                reason = self.risk.check(new.request())
        if reason is not None:
            self.log(
                "warning",
                f"modify of {client_order_id} refused: {reason}",
                "risk",
                {"client_order_id": client_order_id},
            )
            if self.risk.killed:  # the refusals themselves may have armed the switch
                self.kill_switch(self.risk.kill_reason, self.risk.kill_code)
            return False
        assert modify is not None
        modify(client_order_id, price=price, quantity=quantity, trigger_price=trigger_price)
        return True

    def link_orders(
        self,
        strategy_id: str,
        kind: ContingencyKind,
        client_order_ids: Sequence[str],
        group_id: str,
    ) -> None:
        """Make open orders of one strategy an OCO / OUO group at the venue."""
        link = getattr(self.venue, "link", None)
        if link is None or not getattr(self.venue, "supports_link", True):
            raise NotImplementedError(
                f"venue {self.venue.name!r} does not support contingent orders"
            )
        for cid in client_order_ids:
            if self.oms.get(cid).strategy_id != strategy_id:
                raise ValueError(f"order {cid} belongs to another strategy")
        link(kind, list(client_order_ids), group_id)

    def deliver_timer(self, event: TimerEvent) -> None:
        """Publish a strategy timer.  After :meth:`close_timers` the timer is cancelled instead."""
        if self._timers_closed:
            self.clock.cancel_timer(event.name)
            return
        self.bus.publish(event)

    def close_timers(self) -> None:
        """Stop delivering strategy timers; :meth:`stop` does it too.  A live clock keeps firing
        on the event loop, so without this a strategy would act on a timer while its orders are
        being cancelled at shutdown, or after ``on_stop``.  Venue alarms are not affected."""
        self._timers_closed = True

    def cancel_all(self) -> int:
        """Ask the venue to cancel every open order; returns how many requests were sent."""
        return self.cancel_orders()

    def cancel_orders(self, wanted: Callable[[Any], bool] | None = None) -> int:
        """Ask the venue to cancel the open orders ``wanted`` selects (all by default); returns
        how many requests were sent.  An order the venue cannot route is logged and skipped,
        never allowed to stop the sweep; an adopted venue order without a client order id of
        ours cannot be addressed one by one (a broker-level ``cancel_all`` cancels it)."""
        sent = 0
        unaddressable = 0
        for order in self.oms.open_orders():
            if wanted is not None and not wanted(order):
                continue
            if order.client_order_id.startswith(ADOPTED_PREFIX):
                unaddressable += 1
                continue
            try:
                self.venue.cancel(order.client_order_id)
                sent += 1
            except Exception as exc:
                self.log(
                    "error",
                    f"cancel of {order.client_order_id} not sent: {type(exc).__name__}: {exc}",
                    "risk",
                    {"client_order_id": order.client_order_id},
                )
        if unaddressable:
            self.log(
                "warning",
                f"{unaddressable} adopted venue order(s) have no client order id of ours and "
                "were not cancelled one by one",
                "risk",
            )
        return sent

    def kill_switch(self, reason: str = "manual", code: str = Code.MANUAL) -> None:
        """Stop trading: block every new order and cancel all open ones.  Idempotent.

        ``code`` (a :class:`~vietquant.runtime.killswitch.Code`) names the trigger family for the
        log, the diagnostics and the state file.  A node installs ``on_kill`` to cancel at every
        broker, flatten and write the state file; without it the open orders are cancelled
        through the venue."""
        if self._kill_logged:
            return
        self._kill_logged = True
        self.risk.kill(reason, code)
        code = self.risk.kill_code
        note_trigger(code)
        self.log("error", f"KILL SWITCH: {self.risk.kill_reason}", "risk", {"code": code})
        self._notify("kill_switch", reason=self.risk.kill_reason)
        hook = self.on_kill
        if hook is None:
            self.cancel_all()
            return
        try:
            hook(self.risk.kill_reason, code)
        except Exception as exc:
            self.log("error", f"kill-switch action failed: {type(exc).__name__}: {exc}", "risk", {})
            self.cancel_all()

    @property
    def kill_code(self) -> str:
        """The trigger family of the armed kill switch (``""`` when not armed)."""
        return self.risk.kill_code

    def rearm(self) -> None:
        """Clear the kill switch after a human decision."""
        self.risk.rearm()
        self._kill_logged = False
        if self._monitor is not None:
            self._monitor.rearm(self.clock.now_ns)

    def check_kill_triggers(self) -> None:
        """Evaluate the time-based triggers (stale data, silent feed, reject rate); a node calls
        this on a timer."""
        monitor = self._monitor
        if monitor is None or self.risk.killed:
            return
        trigger = monitor.check(self.clock.now_ns)
        if trigger is not None:
            self.kill_switch(trigger.reason, trigger.code)

    def watch_feed(self, feed: str) -> None:
        """Expect events from ``feed``: its silence counts from now."""
        if self._monitor is not None:
            self._monitor.watch_feed(feed, self.clock.now_ns)

    def observe_feed(self, feed: str, event: Event) -> bool:
        """Note that ``event`` arrived from ``feed``; returns whether it is a reconnect marker
        (the feed's websocket came back), which also feeds the ``disconnect_s`` trigger."""
        reconnected = is_reconnect(event)
        monitor = self._monitor
        if reconnected:
            diag.count(__name__, "feed_reconnect")
            if monitor is not None:
                trigger = monitor.on_reconnect(feed, self.clock.now_ns)
                if trigger is not None:
                    self.kill_switch(trigger.reason, trigger.code)
        elif monitor is not None:
            monitor.on_feed(feed, self.clock.now_ns)
        return reconnected

    def submit_blocked(self, request: OrderRequest) -> str | None:
        """The reason a venue must not take ``request``, or ``None``.  A broker venue asks this
        immediately before it hands an order to the broker, so an order created before a kill
        switch (still queued, or waiting on a slow broker) is refused after it.  Flatten orders
        of the kill switch itself pass."""
        if not self.risk.killed:
            return None
        order = self.oms.find(request.client_order_id)
        if order is not None and order.strategy_id in (_KILL_OWNER, _MARGIN_OWNER):
            return None
        return f"kill switch active: {self.risk.kill_reason}"

    def flatten_plan(
        self,
        quantities: Mapping[str, Decimal] | None = None,
        caps: Mapping[str, Decimal] | None = None,
    ) -> list[tuple[str, Side, Decimal]]:
        """``(instrument, side, quantity)`` reduce-only pieces that close ``quantities`` (the
        ledger's positions by default; instrument -> signed quantity).  A position worth more
        than one order may carry is cut into lot-rounded pieces: each is worth at most 90% of
        the smallest cap that applies (``risk.max_order_notional`` and ``caps[instrument]``, the
        broker's own per-order cap; an IOC market order is priced with slippage, hence the margin)
        at the last mark.  With no cap or no price the position is one piece."""
        held = (
            dict(quantities)
            if quantities is not None
            else {p.instrument: p.quantity for p in self.accounting.positions()}
        )
        plan: list[tuple[str, Side, Decimal]] = []
        for instrument, quantity in sorted(held.items()):
            if quantity == 0:
                continue
            side = Side.SELL if quantity > 0 else Side.BUY
            remaining = abs(quantity)
            found = [
                c
                for c in ((caps or {}).get(instrument), self.risk.config.max_order_notional)
                if c is not None
            ]
            price = self.accounting.mark_of(instrument) or self.cache.price(instrument)
            piece = None
            if found and price:
                try:
                    rules = self.rules(instrument)
                except (KeyError, ValueError):
                    rules = None
                multiplier = rules.multiplier if rules is not None else Decimal(1)
                piece = min(found) * _FLATTEN_CAP_SHARE / (price * multiplier)
                if rules is not None and rules.lot_size:
                    piece = (piece // rules.lot_size) * rules.lot_size
            if piece is None or piece <= 0:
                plan.append((instrument, side, remaining))  # no way to cut it: the venue decides
                continue
            while remaining > piece:
                plan.append((instrument, side, piece))
                remaining -= piece
            plan.append((instrument, side, remaining))
        return plan

    def flatten_order(
        self,
        instrument: str,
        side: Side,
        quantity: Decimal,
        *,
        owner: str = _KILL_OWNER,
        exit_reason: str = "kill_switch",
    ) -> str:
        """Send one reduce-only IOC market order that bypasses the risk engine (it can only
        shrink exposure); returns its client order id."""
        ts = self.clock.now_ns
        order, _ = self.oms.create(
            instrument=instrument,
            side=side,
            quantity=quantity,
            order_type="market",
            time_in_force="ioc",
            strategy_id=owner,
            ts=ts,
            tags={"reduce_only": "1", "exit_reason": exit_reason},
            spec=OrderSpec(reduce_only=True),
        )
        self.bus.publish(order.event(ts, ts))
        try:
            self.venue.submit(order.request())
        except Exception as exc:
            self._reject(order, f"venue error: {type(exc).__name__}: {exc}", source="venue")
        return order.client_order_id

    def flatten(
        self,
        quantities: Mapping[str, Decimal] | None = None,
        caps: Mapping[str, Decimal] | None = None,
    ) -> list[str]:
        """Send every piece of :meth:`flatten_plan` at once (no waiting between pieces: a node
        with an event loop sends them one after the other instead).  Works while the kill
        switch is armed.  Returns the client order ids."""
        return [self.flatten_order(*piece) for piece in self.flatten_plan(quantities, caps)]

    # -- reconciliation ---------------------------------------------------------------

    def reconcile(
        self,
        venue: str,
        orders: Sequence[OrderEvent] | None,
        positions: Sequence[PositionEvent] | None,
        *,
        scope: Callable[[str], bool] | None = None,
        pending: Collection[str] = (),
    ) -> Outcome:
        """Compare a venue's open orders and positions with the OMS and the ledger and apply
        the configured policy to every confirmed mismatch (log, adopt the venue's state, or arm
        the kill switch; see :mod:`vietquant.runtime.reconcile`).  ``orders`` / ``positions``
        are ``None`` when the broker cannot report them; ``scope`` limits the comparison to the
        instruments this venue serves.  ``pending`` names orders whose submit outcome is still
        being resolved (``BrokerVenue.unknown_outcome``): they are in flight, so they are never
        "missing", and a position difference on their instruments is not acted on until the
        resolution finished."""
        rec = self.reconciler
        if rec is None:
            raise RuntimeError("reconciliation is not configured (reconcile.enabled)")
        inside = scope or (lambda _instrument: True)
        if orders is not None:
            orders = [o for o in orders if inside(o.instrument)]
        if positions is not None:
            positions = [p for p in positions if inside(p.instrument)]
        waiting = {o.instrument for o in map(self.oms.find, pending) if o is not None}
        view = self._local_view(inside, pending)
        outcome = rec.check(venue, self.clock.now_ns, view, orders, positions)
        for mismatch in outcome.mismatches:
            if mismatch.kind is Kind.POSITION_DRIFT and mismatch.instrument in waiting:
                continue
            self._apply_mismatch(mismatch, orders or ())
        return outcome

    def _local_view(
        self, inside: Callable[[str], bool], pending: Collection[str] = ()
    ) -> LocalView:
        oms = self.oms

        def local(order: Any) -> LocalOrder:
            return LocalOrder(
                order.client_order_id,
                order.instrument,
                order.venue_order_id,
                order.is_open,
                order.state.value,
                order.ts_updated,
            )

        def find(client_order_id: str) -> LocalOrder | None:
            order = oms.find(client_order_id)
            return None if order is None else local(order)

        return LocalView(
            tuple(
                local(o)
                for o in oms.open_orders()
                if inside(o.instrument) and o.client_order_id not in pending
            ),
            find,
            {p.instrument: p.quantity for p in self.accounting.positions() if inside(p.instrument)},
        )

    def _apply_mismatch(self, mismatch: Mismatch, reports: Sequence[OrderEvent]) -> None:
        self.log(
            "error" if mismatch.action == "kill" else "warning",
            f"reconcile {mismatch.kind.value}: {mismatch.detail} (policy: {mismatch.action})",
            "reconcile",
            {
                "kind": mismatch.kind.value,
                "venue": mismatch.venue,
                "action": mismatch.action,
                "instrument": mismatch.instrument,
            },
        )
        if mismatch.action == "kill":
            code = Code.POSITION_LIMIT if mismatch.kind is Kind.POSITION_LIMIT else Code.RECONCILE
            self.kill_switch(f"reconciliation: {mismatch.detail}", code)
        elif mismatch.action == "adopt":
            if mismatch.kind is Kind.UNKNOWN_ORDER:
                self._adopt_order(mismatch, reports)
            elif mismatch.kind is Kind.MISSING_ORDER:
                self._adopt_missing(mismatch)
            elif mismatch.kind is Kind.POSITION_DRIFT:
                self._adopt_position(mismatch)

    def _adopt_order(self, mismatch: Mismatch, reports: Sequence[OrderEvent]) -> None:
        """Track an order found at the venue as ``external`` (never re-sent; the kill switch and
        shutdown cancel it with the rest)."""
        report = next(
            (
                r
                for r in reports
                if (mismatch.client_order_id and r.client_order_id == mismatch.client_order_id)
                or (mismatch.venue_order_id and r.venue_order_id == mismatch.venue_order_id)
            ),
            None,
        )
        if report is None:
            return
        if not report.client_order_id:
            report = replace(report, client_order_id=f"{ADOPTED_PREFIX}{report.venue_order_id}")
        now = self.clock.now_ns
        self.oms.reconcile([report], ts=now)
        adopt = getattr(self.venue, "adopt", None)
        if adopt is not None:
            adopt(report.client_order_id, report.instrument)
        self.bus.publish(self.oms.get(report.client_order_id).event(now, now, "adopted from venue"))

    def _adopt_missing(self, mismatch: Mismatch) -> None:
        """The venue has no such order: the OMS closes it as canceled (a fill it never heard
        of shows up as a position difference, the next check)."""
        order = self.oms.find(mismatch.client_order_id)
        if order is None or not order.is_open:
            return
        now = self.clock.now_ns
        out = self.oms.on_order_event(
            OrderEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                state=OrderState.CANCELED,
                side=order.side,
                quantity=order.quantity,
                order_type=order.order_type,
                price=order.price,
                filled=order.filled,
                reason="reconcile: not open at the venue",
            )
        )
        if out is not None:
            self.bus.publish(out)

    def _adopt_position(self, mismatch: Mismatch) -> None:
        """Book the difference to the venue's quantity as one synthetic fill (price: the
        venue's average price, else the last mark; no fee), so the ledger agrees with the venue."""
        assert mismatch.local is not None and mismatch.remote is not None
        delta = mismatch.remote - mismatch.local
        price = mismatch.price_hint or self.accounting.mark_of(mismatch.instrument)
        if delta == 0 or not price:
            self.log(
                "warning",
                f"cannot adopt the {mismatch.instrument} position: no price for the difference",
                "reconcile",
                {"instrument": mismatch.instrument},
            )
            return
        now = self.clock.now_ns
        fill = FillEvent(
            ts_event=now,
            ts_init=now,
            client_order_id=f"{_RECONCILE_OWNER}-{now}",
            instrument=mismatch.instrument,
            side=Side.BUY if delta > 0 else Side.SELL,
            price=price,
            quantity=abs(delta),
            trade_id=f"{_RECONCILE_OWNER}-{now}",
        )
        for event in self.accounting.apply_fill(fill):
            self.bus.publish(event)

    # -- venue reports ----------------------------------------------------------------

    def _on_venue_event(self, event: Event) -> None:
        kind = type(event)
        try:
            if kind is FillEvent:
                self._acked(event)  # type: ignore[arg-type]
                self._apply_fill(event)  # type: ignore[arg-type]
            elif kind is OrderEvent:
                self._acked(event)  # type: ignore[arg-type]
                out = self.oms.on_order_event(event)  # type: ignore[arg-type]
                if out is not None:
                    self.bus.publish(out)
                    if out.state is OrderState.REJECTED:
                        self._venue_rejected()
            elif kind is AccountEvent:
                self.venue_account = event  # type: ignore[assignment]
                self.risk.on_venue_account(event)  # type: ignore[arg-type]
                if diag.enabled():
                    diag.gauge(__name__, "margin_used", float(event.margin_used))  # type: ignore[attr-defined]
                    diag.gauge(__name__, "venue_equity", float(event.equity))  # type: ignore[attr-defined]
            elif kind is PositionEvent:
                self.venue_positions[event.instrument] = event  # type: ignore[attr-defined]
                self._check_venue_position(event)  # type: ignore[arg-type]
            else:
                self.bus.publish(event)
        except OmsError as exc:
            if self.strict:
                raise
            self.log("error", f"venue report not applied: {exc}", "oms", {"event": event.kind})

    def _acked(self, event: OrderEvent | FillEvent) -> None:
        """First report of an order after its submit: the submit -> ack latency of its venue."""
        if self._sent_at:
            started = self._sent_at.pop(event.client_order_id, None)
            if started is not None:
                venue = split_instrument(event.instrument)[0]
                diag.observe(__name__, f"submit_ack:{venue}", time.perf_counter_ns() - started)

    def _check_venue_position(self, event: PositionEvent) -> None:
        limit = self.risk.position_limit(event.instrument)
        if limit is not None and abs(event.quantity) > limit:
            self.kill_switch(
                f"venue position {event.quantity} of {event.instrument} exceeds the limit {limit}",
                Code.POSITION_LIMIT,
            )

    def _apply_fill(self, fill: FillEvent) -> None:
        out = self.oms.on_fill(fill)
        if out is None:
            return  # duplicate execution report
        follow = self.accounting.apply_fill(fill)
        self.bus.publish(fill)
        if out.state not in _LATE_FILL_STATES:  # else: the order's terminal event is out already
            self.bus.publish(out)
        for event in follow:
            self.bus.publish(event)
        self.on_fill(fill)
        if self._check_loss:
            self._check_risk()

    def _check_risk(self) -> None:
        reason = self.risk.on_account()
        if reason is not None:
            self.kill_switch(reason, self.risk.kill_code)

    # -- ops hooks: protections and notifications ---------------------------------------

    def _notify(self, kind: str, **fields: str) -> None:
        if self.notifier is not None:
            self.notifier.notify(NotifyEvent(kind, self.clock.now_ns, fields))

    def _announce_locks(self) -> None:
        """Log and notify the protection locks created since the last call."""
        hook = self.protections
        if hook is None:
            return
        locks = hook.manager.locks
        for lock in locks[self._locks_seen :]:
            self.log(
                "warning",
                f"protection lock [{lock.protection}] {lock.symbol or '*'}: {lock.reason}",
                "protections",
                {},
            )
            if self.notifier is not None:
                self.notifier.notify(NotifyEvent.from_lock(lock))
        self._locks_seen = len(locks)

    def on_fill(self, fill: FillEvent) -> None:
        """Node hook for every applied execution: feeds the protections' trade tracker (a stop
        or trailing-stop order closes with the exit reason ``stop_loss``, else the order tag
        ``exit_reason``) and sends the ``fill`` notification."""
        order = self.oms.get(fill.client_order_id)
        reason = order.tags.get("exit_reason") or _EXIT_REASON.get(order.order_type, "")
        if self.account_ops is not None and order.tags.get("exit_reason") == _MARGIN_CALL:
            for event in self.account_ops.liquidation_fee(fill):
                self.bus.publish(event)
        hook = self.protections
        if hook is not None:
            hook.on_fill(
                split_instrument(fill.instrument)[1],
                fill.side.sign * fill.quantity,
                fill.price,
                self.clock.now_ns,
                fee=fill.fee,
                tag=reason,
                multiplier=self.rules(fill.instrument).multiplier,
            )
            self._announce_locks()
        self._notify(
            "fill",
            symbol=fill.instrument,
            side=fill.side.value,
            quantity=str(fill.quantity),
            price=str(fill.price),
            fee=str(fill.fee),
            order_id=fill.client_order_id,
            reason=reason,
        )

    def observe_bar(self, event: BarEvent) -> None:
        """Node hook for every bar: feeds the bar-driven protections (limit-down guards)."""
        previous = self._prev_close.get(event.instrument)
        self._prev_close[event.instrument] = event.close
        hook = self.protections
        if hook is None:
            return
        symbol = split_instrument(event.instrument)[1]
        bar = Bar(
            symbol, event.ts_init, event.open, event.high, event.low, event.close, event.volume
        )
        tick = self.rules(event.instrument).ticks.tick(event.close)
        hook.observe_bar(symbol, event.ts_init, bar, previous, tick)
        self._announce_locks()

    # -- event processing -------------------------------------------------------------

    def start(self, first_ts: int | None = None) -> None:
        """Run ``on_start`` of every strategy.  ``first_ts`` positions a simulated clock."""
        if self._started:
            raise RuntimeError("runtime already started")
        if first_ts is not None and isinstance(self.clock, SimClock):
            self.clock.set_time(first_ts)
        self._started = True
        if self._monitor is not None:
            held = sorted({i for s in self.strategies for i in s.instruments})
            self._monitor.start(self.clock.now_ns, held)
        for strategy in self.strategies:
            strategy.on_start()

    def process(self, events: Sequence[Event]) -> None:
        """Deliver the events of one instant (all with the same ``ts_init``, time ordered)."""
        with _STEP:
            self._process(events)

    def _process(self, events: Sequence[Event]) -> None:
        ts = events[0].ts_init
        if self._instant is not None and ts > self._instant:
            self._end_instant()
        if self._sim:
            self.clock.advance_to(ts)  # type: ignore[attr-defined]
        acct = self.accounting
        due = acct.next_settlement_ns
        if due is not None and ts >= due:
            for event in acct.on_time(ts):
                self.bus.publish(event)
        market = [e for e in events if e.kind in _MARKET_TYPES]
        ops = self.account_ops
        if ops is not None and market:
            closes = {e.instrument: e.close for e in market if type(e) is BarEvent}  # type: ignore[attr-defined]
            daily = any(
                type(e) is BarEvent and e.interval[-1:] in _DAILY_UNITS  # type: ignore[attr-defined]
                for e in market
            )
            for event in ops.begin(
                ts,
                closes,
                daily=daily,
                instruments=[e.instrument for e in market],  # type: ignore[attr-defined]
            ):
                self.bus.publish(event)
        if market:
            self.venue.on_market_events(market)
        cache = self.cache
        has_bar = False
        monitor = self._monitor
        for event in market:
            cache.update(event)
            if monitor is not None:
                monitor.on_market(
                    event.instrument,  # type: ignore[attr-defined]
                    self.clock.now_ns,  # type: ignore[attr-defined]
                    event.ts_init - event.ts_event,
                )
            kind = type(event)
            if kind is TradeTick:
                acct.mark(event.instrument, event.price)  # type: ignore[attr-defined]
            elif kind is BarEvent:
                acct.mark(event.instrument, event.close)  # type: ignore[attr-defined]
                has_bar = True
                self.observe_bar(event)  # type: ignore[arg-type]
            elif kind is QuoteTick:
                instrument = event.instrument  # type: ignore[attr-defined]
                if cache.trade(instrument) is None and cache.bar(instrument) is None:
                    mid = cache.mid(instrument)
                    if mid is not None:
                        acct.mark(instrument, mid)
        if has_bar:
            self.equity_curve.append((ts, acct.equity))
        if self._check_loss and market:
            self._check_risk()
        if ops is not None and ops.margin is not None and market:
            self._margin_check(ts)
        publish = self.bus.publish
        for event in events:
            publish(event)
        self._instant = ts
        self.events_processed += len(events)

    def _margin_check(self, ts: int) -> None:
        """Margin state of the book at the instant's marks; a call sends reduce-only market orders
        (tag ``exit_reason=margin_call``) through the normal risk checks and venue."""
        ops = self.account_ops
        assert ops is not None
        pending: dict[str, Decimal] = {}
        for order in self.oms.open_orders():
            if order.tags.get("exit_reason") == _MARGIN_CALL:
                pending[order.instrument] = pending.get(order.instrument, _ZERO) + order.remaining
        seen = len(ops.margin_events)
        ops.margin_step(ts, pending, self._send_liquidation)
        for event in ops.margin_events[seen:]:
            self._log_margin(event)

    def _send_liquidation(self, request: MarginRequest) -> None:
        if self.risk.killed:  # a forced reduction must go out like a flatten order
            self.flatten_order(
                request.symbol,
                request.side,
                request.quantity,
                owner=_MARGIN_OWNER,
                exit_reason=_MARGIN_CALL,
            )
            return
        self.submit_order(
            _MARGIN_OWNER,
            request.symbol,
            request.side,
            request.quantity,
            "market",
            None,
            "gtc",
            tags={"exit_reason": _MARGIN_CALL},
            spec=OrderSpec(reduce_only=True),
        )

    def _log_margin(self, event: MarginEvent) -> None:
        level = "info" if event.kind == "warning" else "warning"
        self.log(level, f"margin {event.kind}: {event.detail}", "margin", {"kind": event.kind})
        self._notify(
            "margin",
            state=event.kind,
            equity=str(event.equity),
            requirement=str(event.requirement),
            detail=event.detail,
        )

    def _end_instant(self) -> None:
        ts = self._instant
        self._instant = None
        if ts is not None:
            for strategy in self._instant_hooks:
                strategy.on_instant(ts)

    def stop(self) -> None:
        """End the last instant and call ``on_stop`` on every strategy (idempotent)."""
        if self._stopped or not self._started:
            return
        self._stopped = True
        self._end_instant()
        self.close_timers()
        for strategy in self.strategies:
            strategy.on_stop()

    def run(self, events: Iterable[Event]) -> int:
        """Replay a time-ordered event stream to completion (deterministic backtests)."""
        iterator = iter(events)
        first = next(iterator, None)
        self.start(None if first is None else first.ts_init)
        if first is not None:
            batch = [first]
            ts = first.ts_init
            for event in iterator:
                if event.ts_init == ts:
                    batch.append(event)
                else:
                    self.process(batch)
                    batch = [event]
                    ts = event.ts_init
            self.process(batch)
            self._deliver_due_reports()
        self.stop()
        return self.events_processed

    def _deliver_due_reports(self) -> None:
        """At the end of the data, run the simulated clock on to the last order or fill report
        already on its way (timers due before it fire too), so a fill the exchange made at the
        last events reaches the strategies, the account and the result."""
        reports_due = getattr(self.venue, "reports_due", None)
        if not self._sim or reports_due is None:
            return
        due = reports_due()
        if due is not None and due > self.clock.now_ns:
            self._end_instant()
            self.clock.advance_to(due)  # type: ignore[attr-defined]


_VENUE_FAULT_KEYS = ("plo", "negotiated", "odd_lot", "reject_prob", "reject_seed")

# -- config -----------------------------------------------------------------------------

_MARGIN_CALL = "margin_call"
_MARGIN_OWNER = "margin"
_LATE_FILL_STATES = frozenset({OrderState.CANCELED, OrderState.EXPIRED, OrderState.REJECTED})
_DAILY_UNITS = "dwM"

_EXIT_REASON = {
    "STOP": "stop_loss",
    "STOP_LIMIT": "stop_loss",
    "TRAILING_STOP": "trailing_stop_loss",
    "TRAILING_STOP_LIMIT": "trailing_stop_loss",
}


_TOP_KEYS = {
    "description",
    "name",
    "mode",
    "market",
    "markets",
    "account",
    "financing",
    "margin",
    "feeds",
    "replay",
    "venue",
    "strategies",
    "risk",
    "record",
    "protections",
    "notify",
    "run",
    "killswitch",
    "reconcile",
    "i_understand_this_sends_real_orders",
}


def _obj(value: Any, path: str, allowed: Iterable[str], required: Iterable[str] = ()) -> dict:
    if not isinstance(value, dict):
        raise NodeConfigError(f"{path} must be an object")
    allowed = set(allowed)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise NodeConfigError(f"{path}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    missing = sorted(set(required) - set(value))
    if missing:
        raise NodeConfigError(f"{path}: missing keys {missing}")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise NodeConfigError(f"{path} must be a nonempty string")
    return value


def _strings(value: Any, path: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise NodeConfigError(f"{path} must be a nonempty list of strings")
    return value


def _int(value: Any, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise NodeConfigError(f"{path} must be an integer >= {minimum}")
    return value


def _signed_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise NodeConfigError(f"{path} must be an integer")
    return value


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise NodeConfigError(f"{path} must be true or false")
    return value


def _dec(value: Any, path: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise NodeConfigError(f"{path} must be a decimal string or integer, not {value!r}")
    try:
        out = Decimal(value)
    except Exception:
        raise NodeConfigError(f"{path} must be numeric, got {value!r}") from None
    if not out.is_finite() or out < 0 or (positive and out == 0):
        raise NodeConfigError(f"{path} must be {'positive' if positive else 'nonnegative'}")
    return out


def _time(value: Any, path: str) -> int:
    try:
        moment = datetime.fromisoformat(_text(value, path))
        return to_ns(moment)
    except ValueError:
        raise NodeConfigError(f"{path} must be an ISO-8601 timestamp with a UTC offset") from None


class _Tally:
    """Running counts behind :meth:`NodeResult.summary`, exact however few events are kept.

    An order's terminal event is its last one (the OMS accepts nothing after it), so only the
    orders still open need their state remembered."""

    __slots__ = ("errors", "fees", "fills", "finished", "open", "orders", "warnings")

    def __init__(self) -> None:
        self.orders = 0
        self.open: dict[str, OrderState] = {}
        self.finished: dict[str, int] = {}
        self.fills = 0
        self.fees = _ZERO
        self.warnings = 0
        self.errors = 0

    def order(self, event: OrderEvent) -> None:
        cid = event.client_order_id
        if self.open.pop(cid, None) is None:
            self.orders += 1
        if event.state.is_terminal:
            key = event.state.value
            self.finished[key] = self.finished.get(key, 0) + 1
        else:
            self.open[cid] = event.state

    def fill(self, event: FillEvent) -> None:
        self.fills += 1
        self.fees += event.fee

    def log(self, event: LogEvent) -> None:
        if event.level == "warning":
            self.warnings += 1
        elif event.level == "error":
            self.errors += 1

    def states(self) -> dict[str, int]:
        out = dict(self.finished)
        for state in self.open.values():
            out[state.value] = out.get(state.value, 0) + 1
        return dict(sorted(out.items()))


@dataclass(slots=True)
class NodeResult:
    """What a run leaves behind; ``summary()`` is JSON-ready.

    ``orders``, ``fills`` and ``logs`` hold every event of the run, or with ``retain`` only the
    last ``retain`` of each (a long paper or live session); ``summary()`` counts every event
    either way.  Record events with :meth:`record_order`, :meth:`record_fill` and
    :meth:`record_log`, which keep the counts."""

    mode: str
    events: int
    orders: MutableSequence[OrderEvent] = field(default_factory=list)
    fills: MutableSequence[FillEvent] = field(default_factory=list)
    logs: MutableSequence[LogEvent] = field(default_factory=list)
    equity_curve: list[tuple[int, Decimal]] = field(default_factory=list)
    account: AccountEvent | None = None
    positions: list[PositionEvent] = field(default_factory=list)
    killed: bool = False
    kill_reason: str = ""
    kill_code: str = ""
    financing_net: Decimal | None = None
    ledger: list[Any] = field(default_factory=list)
    margin_events: list[MarginEvent] = field(default_factory=list)
    retain: int | None = None
    feed_lag: dict[str, dict[str, Any]] = field(default_factory=dict)
    zero_volume: dict[str, Any] = field(default_factory=dict)
    _tally: _Tally = field(default_factory=_Tally, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tally = self._tally
        for event in self.orders:
            tally.order(event)
        for fill in self.fills:
            tally.fill(fill)
        for log in self.logs:
            tally.log(log)
        if self.retain is not None:
            if isinstance(self.retain, bool) or not isinstance(self.retain, int) or self.retain < 1:
                raise ValueError("retain must be a positive integer or None")
            self.orders = deque(self.orders, maxlen=self.retain)
            self.fills = deque(self.fills, maxlen=self.retain)
            self.logs = deque(self.logs, maxlen=self.retain)

    def record_order(self, event: OrderEvent) -> None:
        self._tally.order(event)
        self.orders.append(event)

    def record_fill(self, event: FillEvent) -> None:
        self._tally.fill(event)
        self.fills.append(event)

    def record_log(self, event: LogEvent) -> None:
        self._tally.log(event)
        self.logs.append(event)

    def summary(self) -> dict[str, Any]:
        tally = self._tally
        out: dict[str, Any] = {
            "mode": self.mode,
            "events": self.events,
            "orders": tally.orders,
            "order_states": tally.states(),
            "fills": tally.fills,
            "fees": str(tally.fees),
            "cash": None if self.account is None else str(self.account.cash),
            "equity": None if self.account is None else str(self.account.equity),
            "positions": {p.instrument: str(p.quantity) for p in self.positions},
            "warnings": tally.warnings,
            "errors": tally.errors,
            "killed": self.killed,
            "kill_reason": self.kill_reason,
        }
        if self.financing_net is not None:
            out["financing_net"] = str(self.financing_net)
            out["margin_events"] = len(self.margin_events)
        if self.feed_lag:
            out["feed_lag"] = self.feed_lag
        if self.zero_volume:
            out["zero_volume"] = self.zero_volume
        return out


_STATE_DEFAULT = "vietquant-killswitch.json"
_TRIGGER_DEFAULT = "vietquant-kill"
_MODES = ("backtest", "paper", "testnet", "live")
# finished orders a paper, testnet or live node keeps in memory (``run.retain_orders``)
_RETAIN_ORDERS = 10_000


def killswitch_paths(
    config: Mapping[str, Any], *, base_dir: Path | None = None, mode: str | None = None
) -> tuple[Path | None, Path | None]:
    """``(state file, trigger file)`` of a node config: the ``killswitch.state_file`` and
    ``trigger_file`` (relative paths resolve against ``base_dir``, the config's directory), and
    for ``testnet`` and ``live`` nodes ``vietquant-killswitch.json`` / ``vietquant-kill`` there
    when not given.  ``vietquant live kill`` uses it to reach a running node's switch."""
    base = base_dir or Path.cwd()
    try:
        section = KillConfig.from_dict(config.get("killswitch"))
    except (ValueError, TypeError) as exc:
        raise NodeConfigError(str(exc)) from None
    chosen = mode or config.get("mode", "paper")

    def resolve(value: str | None, default: str) -> Path | None:
        if value is None:
            return base / default if chosen in ("testnet", "live") else None
        path = Path(value)
        return path if path.is_absolute() else base / path

    return resolve(section.state_file, _STATE_DEFAULT), resolve(
        section.trigger_file, _TRIGGER_DEFAULT
    )


@dataclass(eq=False)
class _BrokerSlot:
    """One broker of a node: its venue adapter, how to build it, and the venue codes it serves
    (``None``: every instrument)."""

    venue: BrokerVenue
    provider: str
    options: dict[str, Any]
    codes: frozenset[str] | None = None

    def serves(self, instrument: str) -> bool:
        return self.codes is None or split_instrument(instrument)[0] in self.codes


class TradingNode:
    """Config-driven composition of feeds, venue, strategies, risk and recording."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        allow_live: bool = False,
        mode: str | None = None,
        rules: Mapping[str, MarketRules | Rulebook] | None = None,
        events: Iterable[Event] | None = None,
        provider_factory: Callable[..., Any] | None = None,
        sinks: Sequence[EventSink] = (),
    ) -> None:
        cfg = _obj(dict(config), "config", _TOP_KEYS)
        self.config = cfg
        self.base_dir = base_dir or Path.cwd()
        self.mode = mode or cfg.get("mode", "paper")
        if self.mode not in _MODES:
            raise NodeConfigError("mode must be backtest, paper, testnet or live")
        if self.mode == "live":
            if cfg.get("i_understand_this_sends_real_orders") is not True:
                raise NodeConfigError(
                    "mode 'live' sends real orders: set "
                    '"i_understand_this_sends_real_orders": true in the config'
                )
            if not allow_live:
                raise NodeConfigError("mode 'live' also needs the --live flag (allow_live=True)")
        elif cfg.get("i_understand_this_sends_real_orders") is True:
            raise NodeConfigError(
                'config sets "i_understand_this_sends_real_orders" but mode is '
                f"{self.mode!r}; set mode to 'live' or remove the flag"
            )
        self._provider_factory = provider_factory
        self._injected = events
        self._extra_sinks = tuple(sinks)
        self._providers: list[Any] = []
        self._queue: asyncio.Queue[Any] | None = None
        self._stop_early = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._background: set[asyncio.Task[Any]] = set()
        self._reconcile_task: asyncio.Task[None] | None = None
        self._dead_man_task: asyncio.Task[None] | None = None
        self._dead_man_due = 0.0
        self._slots: list[_BrokerSlot] = []
        self._state_path, self._trigger_path = killswitch_paths(
            cfg, base_dir=self.base_dir, mode=self.mode
        )
        self._accounts: dict[int, AccountEvent] = {}
        self._build(rules)

    # -- construction -----------------------------------------------------------------

    def _path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.base_dir / path

    def _build(self, explicit_rules: Mapping[str, MarketRules | Rulebook] | None) -> None:
        cfg = self.config
        run = _obj(
            cfg.get("run", {}),
            "run",
            {
                "duration_s",
                "cancel_on_shutdown",
                "on_strategy_error",
                "max_events",
                "retain_orders",
                "dead_man_s",
                "conflate_quotes",
            },
        )
        self._run_cfg = run
        self._conflate_quotes = _bool(run.get("conflate_quotes", False), "run.conflate_quotes")
        self.quotes_conflated = 0
        retain = run.get("retain_orders", None if self.mode == "backtest" else _RETAIN_ORDERS)
        self._retain = None if retain is None else _int(retain, "run.retain_orders", 1)
        self.result = NodeResult(self.mode, 0, retain=self._retain)
        account = _obj(
            cfg.get("account", {}),
            "account",
            {"currency", "initial_cash", "sync_from_broker", "oms"},
        )
        self._account_cfg = account
        self._oms_mode = self._parse_oms(account)
        replay = self._parse_replay(cfg.get("replay"))
        self._replay = replay
        if self.mode == "backtest" and self._injected is None and replay is None:
            raise NodeConfigError("mode 'backtest' needs a 'replay' section")
        venue_cfg = _obj(
            cfg.get("venue", {}),
            "venue",
            {
                "type",
                "latency_ns",
                "queue",
                "respect_top_size",
                "commission_bps",
                "sell_tax_bps",
                "max_leverage",
                "allow_short",
                "slippage_bps",
                "max_participation",
                "provider",
                "options",
                "brokers",
                "intrabar",
                "trail_update",
                "stop_latency_bars",
                "emulate_conditional",
                "trigger_source",
                "latency",
                "response_latency_ns",
                "queue_unit",
                "consume_liquidity",
                "stop_latency_ns",
                "match_clock",
                "clock_offset_ns",
                "fill_zero_volume",
                *_VENUE_FAULT_KEYS,
            },
        )
        default_type = {"backtest": "sim", "testnet": "broker"}.get(self.mode, "paper")
        vtype = venue_cfg.get("type", default_type)
        if vtype not in ("sim", "paper", "broker"):
            raise NodeConfigError("venue.type must be sim, paper or broker")
        if self.mode in ("testnet", "live") and vtype != "broker":
            raise NodeConfigError(f"mode '{self.mode}' needs venue.type 'broker'")
        if self.mode == "backtest" and vtype == "broker":
            raise NodeConfigError("a backtest cannot use venue.type 'broker'")
        self._venue_type = vtype
        self._dead_man_s = self._parse_dead_man(run.get("dead_man_s"), vtype)

        registry = RulesRegistry()
        currency = account.get("currency")
        named = self._named_markets(cfg)
        for key, rules in named.items():
            registry.add(key, rules)
        for key, rules in (explicit_rules or {}).items():
            registry.add(key, rules)
        derived = bool(replay and replay["instruments"]) and not named and not explicit_rules
        commission = _dec(venue_cfg.get("commission_bps", 0), "venue.commission_bps")
        sell_tax = _dec(venue_cfg.get("sell_tax_bps", 0), "venue.sell_tax_bps")
        allow_short = _bool(venue_cfg.get("allow_short", True), "venue.allow_short")
        ignored = sorted({"commission_bps", "sell_tax_bps"} & set(venue_cfg))
        if ignored and not derived:
            raise NodeConfigError(
                f"venue.{', venue.'.join(ignored)} only apply to rules derived from replay "
                "instruments; with market/markets or provider rules the fees come from the "
                "market profile"
            )
        self._instruments: list[str] = []
        if replay:
            for instrument, spec in replay["instruments"].items():
                self._instruments.append(instrument)
                if derived:
                    venue_name, _ = split_instrument(instrument)
                    registry.add(
                        instrument,
                        rules_from_instrument(
                            venue_name,
                            spec,
                            currency=currency or "USD",
                            commission_bps=commission,
                            sell_tax_bps=sell_tax,
                            allow_short=allow_short,
                        ),
                    )
        if currency is None:
            known = [latest_rules(r) for r in (*named.values(), *(explicit_rules or {}).values())]
            currency = known[0].currency if known else "USD"
        cash = _dec(account.get("initial_cash", "100000"), "account.initial_cash")

        risk_cfg = dict(cfg.get("risk", {}))
        risk_cfg.setdefault("check_sessions", self.mode != "backtest")
        try:
            risk = RiskConfig.from_dict(risk_cfg)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(str(exc)) from None
        if self.mode == "live":
            missing = self._live_missing(risk, venue_cfg)
            if missing:
                raise NodeConfigError(
                    "mode 'live' refuses to start; missing: " + "; ".join(missing)
                )
        self._kill_cfg = self._parse_killswitch()
        self._recon_cfg = self._parse_reconcile()

        clock: Clock = SimClock() if self.mode == "backtest" else LiveClock()
        venue = self._make_venue(venue_cfg, registry, derived)
        on_error = None if self.mode == "backtest" else self._handler_error
        financing, margin, account_tz = self._parse_account_rules(registry)
        self.runtime = Runtime(
            rules=registry,
            venue=venue,
            clock=clock,
            initial_cash=cash,
            currency=currency,
            risk=risk,
            order_prefix="VQ"
            if self.mode == "backtest"
            else f"VQ{to_ns(datetime.now(UTC)) // 1_000_000_000:x}",
            strict=self.mode == "backtest",
            on_handler_error=on_error,
            protections=self._make_protections(named),
            notifier=self._make_notifier(),
            financing=financing,
            margin=margin,
            account_tz=account_tz,
            oms=self._oms_mode,
            killswitch=self._kill_cfg,
            reconcile=self._recon_cfg,
            retain_orders=self._retain,
        )
        self.runtime.on_kill = self._on_kill
        for slot in self._slots:
            slot.venue.gate = self.runtime.submit_blocked
        self._capture()
        for spec in self._parse_strategies(cfg.get("strategies", [])):
            self.runtime.add_strategy(spec)
        rec = cfg.get("record")
        self._recorder: Recorder | None = None
        if rec is not None:
            rec = _obj(rec, "record", {"dir", "lake", "gzip", "kinds"})
            kinds = rec.get("kinds")
            if ("dir" in rec) == ("lake" in rec):
                raise NodeConfigError(
                    "record needs exactly one of 'dir' (JSONL) or 'lake' (Parquet)"
                )
            if "lake" in rec:
                if "gzip" in rec:
                    raise NodeConfigError("record.gzip applies to JSONL ('dir'), not to 'lake'")
                sink: EventSink = self._lake_sink(self._path(_text(rec["lake"], "record.lake")))
            else:
                sink = JsonlSink(
                    self._path(_text(rec["dir"], "record.dir")),
                    compress=_bool(rec.get("gzip", False), "record.gzip"),
                )
            try:
                from vietquant.runtime.events import EVENT_TYPES

                self._recorder = Recorder(sink, list(EVENT_TYPES) if kinds == "all" else kinds)
            except ValueError as exc:
                raise NodeConfigError(f"record.kinds: {exc}") from None
            self._recorder.attach(self.runtime.bus)
        for sink in self._extra_sinks:
            Recorder(sink).attach(self.runtime.bus)

    def _live_missing(self, risk: RiskConfig, venue_cfg: Mapping[str, Any]) -> list[str]:
        """What ``mode: "live"`` still needs before it may start: the mainnet switch in the
        environment, an explicit position limit for every traded instrument, an order notional
        cap, a gross exposure cap and a daily loss limit that arms the kill switch."""
        missing: list[str] = []
        if os.environ.get("VIETQUANT_ALLOW_MAINNET") != "1":
            missing.append("environment variable VIETQUANT_ALLOW_MAINNET=1")
        per = risk.max_position_by_instrument or {}
        known = self._known_instruments()
        if not known and not per:
            missing.append("risk.max_position_by_instrument (one limit per traded instrument)")
        missing += [f"risk.max_position_by_instrument[{i!r}]" for i in known if i not in per]
        if risk.max_order_notional is None:
            missing.append("risk.max_order_notional")
        if risk.max_gross_exposure is None:
            missing.append("risk.max_gross_exposure")
        if risk.daily_loss_limit is None:
            missing.append("risk.daily_loss_limit")
        elif not risk.auto_kill_on_daily_loss:
            missing.append("risk.auto_kill_on_daily_loss must not be false")
        if self._parse_killswitch().stale_data_ms is None:
            missing.append("killswitch.stale_data_ms (the stale or lagging market-data trigger)")
        brokers = venue_cfg.get("brokers")
        for entry in brokers if isinstance(brokers, list) else [venue_cfg]:
            options = entry.get("options") if isinstance(entry, dict) else None
            if isinstance(options, dict) and options.get("network") == "mainnet":
                if not options.get("max_order_notional"):
                    missing.append(
                        f"venue options.max_order_notional for {entry.get('provider')!r} "
                        "(the broker's own cap, required on mainnet)"
                    )
        return missing

    def _parse_killswitch(self) -> KillConfig:
        try:
            return KillConfig.from_dict(self.config.get("killswitch"))
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(str(exc)) from None

    def _parse_reconcile(self) -> ReconcileConfig | None:
        raw = self.config.get("reconcile")
        try:
            cfg = ReconcileConfig.from_dict(raw)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(str(exc)) from None
        if self._venue_type != "broker":
            if raw is not None and cfg.enabled:
                raise NodeConfigError(
                    "reconcile compares a broker's state with the OMS and needs "
                    'venue.type "broker" (or "enabled": false)'
                )
            return None
        if raw is None and self.mode == "paper":
            return None  # a paper node reconciles only when asked: existing brokers keep running
        return cfg if cfg.enabled else None

    @staticmethod
    def _broker_entries(
        cfg: Mapping[str, Any],
    ) -> list[tuple[str, dict[str, Any], list[str] | None]]:
        """``(provider, options, venue codes)`` of the venue's broker or ``brokers`` list."""
        brokers = cfg.get("brokers")
        if brokers is None:
            spec = _obj(
                {"provider": cfg.get("provider"), "options": cfg.get("options", {})},
                "venue",
                {"provider", "options"},
                {"provider"},
            )
            _text(spec["provider"], "venue.provider")
            if not isinstance(spec["options"], dict):
                raise NodeConfigError("venue.options must be an object")
            return [(spec["provider"], spec["options"], None)]
        if "provider" in cfg or "options" in cfg:
            raise NodeConfigError("venue: give either provider/options or brokers, not both")
        if not isinstance(brokers, list) or not brokers:
            raise NodeConfigError("venue.brokers must be a nonempty list")
        out: list[tuple[str, dict[str, Any], list[str] | None]] = []
        seen: set[str] = set()
        for i, entry in enumerate(brokers):
            path = f"venue.brokers[{i}]"
            spec = _obj(entry, path, {"provider", "options", "venues"}, {"provider", "venues"})
            options = spec.get("options", {})
            if not isinstance(options, dict):
                raise NodeConfigError(f"{path}.options must be an object")
            venues = _strings(spec["venues"], f"{path}.venues")
            clash = sorted(seen & set(venues))
            if clash:
                raise NodeConfigError(f"{path}.venues: {clash} already served by another broker")
            seen |= set(venues)
            out.append((_text(spec["provider"], f"{path}.provider"), options, venues))
        return out

    @staticmethod
    def _lake_sink(root: Path) -> EventSink:
        try:
            import pyarrow  # noqa: F401
        except ModuleNotFoundError:
            raise NodeConfigError(
                "record.lake writes Parquet and needs pyarrow: install vietquant[data]"
            ) from None
        from vietquant.lake import ParquetEventSink

        return ParquetEventSink(root)

    def _named_markets(self, cfg: Mapping[str, Any]) -> dict[str, Rulebook]:
        from vietquant.markets import get_rulebook

        out: dict[str, Rulebook] = {}
        try:
            if "market" in cfg:
                out["*"] = get_rulebook(_text(cfg["market"], "market"))
            markets = cfg.get("markets", {})
            if not isinstance(markets, dict):
                raise NodeConfigError("markets must map venue names to market ids")
            for venue, market_id in markets.items():
                out[_text(venue, "markets key")] = get_rulebook(
                    _text(market_id, f"markets.{venue}")
                )
        except ValueError as exc:
            if isinstance(exc, NodeConfigError):
                raise
            raise NodeConfigError(str(exc)) from None
        return out

    def _known_instruments(self) -> list[str]:
        """Instruments the config names: replay instruments and those of the strategies."""
        known = list(self._instruments)
        entries = self.config.get("strategies", [])
        for entry in entries if isinstance(entries, list) else []:
            names = entry.get("instruments") if isinstance(entry, dict) else None
            if isinstance(names, list):
                known += [n for n in names if isinstance(n, str) and n not in known]
        return known

    def _parse_account_rules(
        self, registry: RulesRegistry
    ) -> tuple[Financing | None, MarginPolicy | None, tzinfo | None]:
        """The ``financing`` and ``margin`` blocks (the lab's keys; ``financing.borrow`` /
        ``funding`` are keyed by instrument id or by bare symbol, a bare symbol meaning every
        known instrument with that symbol) and the account timezone (the single calendar timezone
        of the known instruments, else UTC, as in the bar engine)."""
        cfg = self.config
        if "financing" not in cfg and "margin" not in cfg:
            return None, None, None
        from vietquant.backtest.spec import _financing, _margin_policy
        from vietquant.core.spec import LabConfigError

        known = self._known_instruments()
        by_symbol: dict[str, list[str]] = {}
        for instrument in known:
            by_symbol.setdefault(split_instrument(instrument)[1], []).append(instrument)
        try:
            financing, settlement = _financing(cfg.get("financing"), [*known, *by_symbol])
            margin = _margin_policy(cfg.get("margin"))
        except LabConfigError as exc:
            raise NodeConfigError(str(exc)) from None
        if settlement is not None:
            raise NodeConfigError(
                "financing.cash_settlement is not a node option: T+n settlement follows the "
                "market rules' settlement_days"
            )
        if financing is not None:
            if financing.locate:
                raise NodeConfigError(
                    "financing.locate is not enforced by the node's risk engine; remove it"
                )

            def expand(table: Mapping[str, Any]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for key, value in table.items():
                    for instrument in by_symbol.get(key, [key]):
                        out[instrument] = value
                return out

            financing = replace(
                financing, borrow=expand(financing.borrow), funding=expand(financing.funding)
            )
        zones = set()
        for instrument in known:
            try:
                zones.add(latest_rules(registry(instrument)).calendar.tz)
            except (KeyError, ValueError):
                continue
        return financing, margin, (zones.pop() if len(zones) == 1 else UTC)

    def _make_protections(self, named: Mapping[str, Rulebook]) -> ProtectionHook | None:
        """``protections``: a list of ``{"method": ...}`` specs, or ``{"protections": [...],
        "bar_ns": n}``.  ``"N sessions"`` durations use the first named market's calendar."""
        spec = self.config.get("protections")
        if spec is None:
            return None
        env: dict[str, Any] = {}
        if isinstance(spec, Mapping):
            spec = _obj(spec, "protections", {"protections", "bar_ns"}, {"protections"})
            if "bar_ns" in spec:
                env["bar_ns"] = _int(spec["bar_ns"], "protections.bar_ns", 1)
            spec = spec["protections"]
        if not isinstance(spec, list) or not spec:
            raise NodeConfigError("protections must be a nonempty list of protection specs")
        if named:
            env["calendar"] = latest_rules(next(iter(named.values()))).calendar
        try:
            return ProtectionHook(spec, **env)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(f"protections: {exc}") from None

    def _make_notifier(self) -> NotificationManager | None:
        spec = self.config.get("notify")
        if not spec:
            return None
        try:
            return NotificationManager.from_config(spec)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(f"notify: {exc}") from None

    def _parse_oms(self, account: Mapping[str, Any]) -> str:
        """``account.oms`` (``netting`` default or ``hedging``), validated like the lab's."""
        if "oms" not in account:
            return "netting"
        from vietquant.backtest.spec import _oms
        from vietquant.core.spec import LabConfigError

        try:
            return _oms(account["oms"])
        except LabConfigError as exc:
            raise NodeConfigError(str(exc)) from None

    def _fault_options(self, cfg: Mapping[str, Any]) -> dict[str, Any]:
        """Venue keyword arguments for ``oms``, the extra order boards (``plo``, ``negotiated``,
        ``odd_lot``), ``reject_prob`` and ``reject_seed``, with the lab's names and parsing
        (the lab's ``execution.*`` keys sit under ``venue`` here).  Empty when none is set."""
        out: dict[str, Any] = {}
        if self._oms_mode != "netting":
            out["oms"] = self._oms_mode
        if not ({*_VENUE_FAULT_KEYS} & set(cfg)):
            return out
        from vietquant.backtest.spec import _boards
        from vietquant.core.spec import LabConfigError, _number
        from vietquant.core.spec import _int as lab_int

        try:
            if "reject_prob" in cfg:
                out["reject_prob"] = _number(cfg["reject_prob"], "venue.reject_prob", 0.0, 1.0)
            if "reject_seed" in cfg:
                out["reject_seed"] = lab_int(cfg["reject_seed"], "venue.reject_seed", 0, 2**63 - 1)
            boards = _boards(cfg)
        except LabConfigError as exc:
            raise NodeConfigError(str(exc).replace("execution.", "venue.")) from None
        if boards is not None:
            out["boards"] = boards
        return out

    def _make_venue(self, cfg: dict, registry: RulesRegistry, derived: bool) -> Venue:
        if self._venue_type == "broker":
            wrong = sorted(({*_VENUE_FAULT_KEYS} & set(cfg)) | ({"oms"} & set(self._account_cfg)))
            if wrong:
                raise NodeConfigError(
                    f"{', '.join(wrong)}: only simulated and paper venues model these; with a "
                    "broker venue the broker decides"
                )
            slots = []
            for provider, options, codes in self._broker_entries(cfg):
                if options.get("network") == "mainnet" and self.mode != "live":
                    raise NodeConfigError(
                        f"venue: network 'mainnet' is only allowed in mode 'live' (mode is "
                        f"{self.mode!r}); use the testnet"
                    )
                broker_venue = BrokerVenue(
                    None,
                    name=provider,
                    on_failure=self._broker_failed,
                    on_reconnect=self._on_reconnect,
                )
                slots.append(
                    _BrokerSlot(
                        broker_venue,
                        provider,
                        dict(options),
                        None if codes is None else frozenset(codes),
                    )
                )
            self._slots = slots
            if len(slots) == 1 and slots[0].codes is None:
                return slots[0].venue
            return MultiBrokerVenue(
                {code: slot.venue for slot in slots for code in slot.codes or ()}
            )
        latency = _int(cfg.get("latency_ns", 0), "venue.latency_ns")
        slippage_bps = cfg.get("slippage_bps")
        slippage = (
            NoSlippage()
            if slippage_bps is None
            else FixedBpsSlippage(_dec(slippage_bps, "venue.slippage_bps"))
        )
        participation = cfg.get("max_participation")
        model = BarExecutionModel(
            cost=RulesCost(registry),
            slippage=slippage,
            max_participation=None
            if participation is None
            else _dec(participation, "venue.max_participation", positive=True),
            fill_zero_volume=_bool(cfg.get("fill_zero_volume", False), "venue.fill_zero_volume"),
        )
        leverage = cfg.get("max_leverage", "1" if derived else None)
        cls = SimulatedVenue if self._venue_type == "sim" else PaperVenue
        try:
            return cls(
                registry,
                latency_ns=latency,
                queue=cfg.get("queue", "back"),
                respect_top_size=_bool(cfg.get("respect_top_size", True), "venue.respect_top_size"),
                bar_model=model,
                max_leverage=None
                if leverage is None
                else _dec(leverage, "venue.max_leverage", positive=True),
                allow_short=_bool(cfg.get("allow_short", True), "venue.allow_short"),
                emulate_conditional=_bool(
                    cfg.get("emulate_conditional", True), "venue.emulate_conditional"
                ),
                policy=BarPolicy(
                    cfg.get("intrabar", "pessimistic"),
                    cfg.get("trail_update", "completed"),
                    _int(cfg.get("stop_latency_bars", 0), "venue.stop_latency_bars"),
                ),
                trigger_source=cfg.get("trigger_source", "last"),
                latency=cfg.get("latency"),
                response_latency_ns=_int(
                    cfg.get("response_latency_ns", 0), "venue.response_latency_ns"
                ),
                queue_unit=None
                if cfg.get("queue_unit") is None
                else _dec(cfg["queue_unit"], "venue.queue_unit", positive=True),
                match_clock=cfg.get("match_clock", "exchange"),
                clock_offset_ns=_signed_int(cfg.get("clock_offset_ns", 0), "venue.clock_offset_ns"),
                consume_liquidity=_bool(
                    cfg.get("consume_liquidity", False), "venue.consume_liquidity"
                ),
                stop_latency_ns=_int(cfg.get("stop_latency_ns", 0), "venue.stop_latency_ns"),
                **self._fault_options(cfg),
                retain_orders=self._retain,
            )
        except ValueError as exc:
            raise NodeConfigError(f"venue: {exc}") from None

    def _parse_replay(self, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        spec = _obj(value, "replay", {"synthetic", "csv", "files", "start", "end"})
        out: dict[str, Any] = {"instruments": {}, "sources": []}
        out["start"] = _time(spec["start"], "replay.start") if "start" in spec else None
        out["end"] = _time(spec["end"], "replay.end") if "end" in spec else None
        if "synthetic" in spec:
            syn = _obj(
                spec["synthetic"],
                "replay.synthetic",
                {
                    "symbols",
                    "periods",
                    "seed",
                    "start",
                    "interval",
                    "venue",
                    "period_ns",
                    "annual_drift",
                    "annual_vol",
                    "market_beta",
                    "n_sectors",
                },
                {"symbols", "periods", "seed", "start"},
            )
            venue = syn.get("venue", "SIM")
            symbols = _strings(syn["symbols"], "replay.synthetic.symbols")
            extra = {
                k: syn[k]
                for k in ("annual_drift", "annual_vol", "market_beta", "n_sectors")
                if k in syn
            }
            from vietquant.data.bars import synthetic_universe

            try:
                instruments, bars = synthetic_universe(
                    symbols,
                    start=datetime.fromisoformat(_text(syn["start"], "replay.synthetic.start")),
                    periods=_int(syn["periods"], "replay.synthetic.periods", 1),
                    seed=_int(syn["seed"], "replay.synthetic.seed"),
                    period_ns=_int(
                        syn.get("period_ns", NS_PER_DAY), "replay.synthetic.period_ns", 1
                    ),
                    **extra,
                )
            except ValueError as exc:
                raise NodeConfigError(f"replay.synthetic: {exc}") from None
            for symbol, instrument in instruments.items():
                out["instruments"][instrument_id(venue, symbol)] = instrument
            out["sources"].append(
                partial(bar_events, bars, venue=venue, interval=syn.get("interval", "1d"))
            )
        if "csv" in spec:
            csv_cfg = _obj(spec["csv"], "replay.csv", {"path", "venue", "interval"}, {"path"})
            from vietquant.data.bars import load_bars_csv

            path = self._path(_text(csv_cfg["path"], "replay.csv.path"))
            venue = csv_cfg.get("venue", "SIM")
            try:
                with path.open(newline="", encoding="utf-8") as handle:
                    bars = load_bars_csv(handle)
            except (OSError, ValueError) as exc:
                raise NodeConfigError(f"replay.csv: {exc}") from None
            for symbol in sorted({b.symbol for b in bars}):
                out["instruments"][instrument_id(venue, symbol)] = Instrument(symbol, venue=venue)
            out["sources"].append(
                partial(bar_events, bars, venue=venue, interval=csv_cfg.get("interval", "1d"))
            )
        if "files" in spec:
            for i, name in enumerate(_strings(spec["files"], "replay.files")):
                path = self._path(name)
                if not path.exists():
                    raise NodeConfigError(f"replay.files[{i}]: {path} does not exist")
                out["sources"].append(path)
        if not out["sources"]:
            raise NodeConfigError("replay needs one of synthetic, csv or files")
        return out

    def _parse_strategies(self, value: Any) -> list[Strategy]:
        if not isinstance(value, list):
            raise NodeConfigError("strategies must be a list")
        known = list(self._instruments)
        strategies: list[Strategy] = []
        for i, entry in enumerate(value):
            path = f"strategies[{i}]"
            spec = _obj(entry, path, {"name", "params", "instruments", "id"}, {"name"})
            name = _text(spec["name"], f"{path}.name")
            params = spec.get("params", {})
            if not isinstance(params, dict):
                raise NodeConfigError(f"{path}.params must be an object")
            instruments = (
                _strings(spec["instruments"], f"{path}.instruments")
                if "instruments" in spec
                else known
            )
            try:
                for instrument in instruments:
                    split_instrument(instrument)
                strategies.append(
                    make_strategy(name, params, strategy_id=spec.get("id"), instruments=instruments)
                )
            except (ValueError, TypeError) as exc:
                raise NodeConfigError(f"{path}: {exc}") from None
        return strategies

    def _capture(self) -> None:
        result = self.result
        bus = self.runtime.bus
        bus.subscribe(OrderEvent, result.record_order, priority=1_000_000)
        bus.subscribe(FillEvent, result.record_fill, priority=1_000_000)
        bus.subscribe(LogEvent, result.record_log, priority=1_000_000)

    # -- backtest / replay ------------------------------------------------------------

    def _event_stream(self) -> Iterator[Event]:
        if self._injected is not None:
            sources: list[Any] = [self._injected]
        else:
            assert self._replay is not None
            sources = [s() if callable(s) else s for s in self._replay["sources"]]
        start = None if self._replay is None else self._replay["start"]
        stream = merge_events(*sources, start_ns=start)
        if self._replay is not None and (self._replay["start"] or self._replay["end"]):
            stream = window(stream, self._replay["start"], self._replay["end"])
        limit = self._run_cfg.get("max_events")
        if limit is not None:
            import itertools

            stream = itertools.islice(stream, _int(limit, "run.max_events", 1))
        return stream

    def run(self) -> NodeResult:
        """Run a backtest/replay to the end of the data (deterministic, synchronous)."""
        if self.mode != "backtest":
            raise NodeConfigError(f"run() is for backtests; mode {self.mode!r} needs run_live()")
        rt = self.runtime
        try:
            rt.run(self._event_stream())
        finally:
            if self._recorder is not None:
                self._recorder.close()
        return self._finish()

    def _finish(self) -> NodeResult:
        rt = self.runtime
        result = self.result
        result.events = rt.events_processed
        result.equity_curve = list(rt.equity_curve)
        result.account = rt.accounting.account_event(rt.clock.now_ns)
        result.positions = rt.accounting.position_events(rt.clock.now_ns)
        if rt.account_ops is not None:
            result.financing_net = rt.accounting.financing_net
            result.ledger = list(rt.account_ops.entries)
            result.margin_events = list(rt.account_ops.margin_events)
        lag = getattr(rt.venue, "feed_lag", None)
        result.feed_lag = lag() if lag is not None else {}
        zero = getattr(rt.venue, "zero_volume", None)
        result.zero_volume = zero() if zero is not None else {}
        result.killed = rt.risk.killed
        result.kill_reason = rt.risk.kill_reason
        result.kill_code = rt.kill_code
        if rt.notifier is not None:
            rt.notifier.flush()
            rt.notifier.close()
        return result

    # -- paper / live -----------------------------------------------------------------

    def _handler_error(self, exc: Exception, sub: Subscription, event: Event) -> None:
        rt = self.runtime
        rt.log("error", f"handler failed on {event.kind}: {type(exc).__name__}: {exc}", "runtime")
        if self._run_cfg.get("on_strategy_error", "kill") == "kill":
            rt.kill_switch(f"handler error: {type(exc).__name__}", Code.HANDLER_ERROR)

    def _parse_dead_man(self, value: Any, venue_type: str) -> float | None:
        """``run.dead_man_s``: seconds after which the exchange cancels this node's resting
        orders unless the node keeps re-arming it.  Default 60 for a broker venue in modes
        ``live`` and ``testnet``, off elsewhere; ``0`` turns it off."""
        if value is None:
            return (
                _DEAD_MAN_DEFAULT_S
                if venue_type == "broker" and self.mode in _DEAD_MAN_MODES
                else None
            )
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise NodeConfigError("run.dead_man_s must be a number of seconds (0 turns it off)")
        if value == 0:
            return None
        if value < _DEAD_MAN_MIN_S:
            raise NodeConfigError(f"run.dead_man_s must be 0 or at least {_DEAD_MAN_MIN_S:g}")
        if venue_type != "broker":
            raise NodeConfigError("run.dead_man_s needs venue.type 'broker'")
        return float(value)

    def _broker_failed(self, message: str) -> None:
        self.runtime.kill_switch(message, Code.BROKER_FAILED)
        self.request_stop()

    def request_stop(self) -> None:
        """Ask ``run_live`` to shut down gracefully (event-loop thread only).  A request made
        while ``run_live`` is still starting (connecting its venue, before it reads events) is
        kept and honoured as soon as it does."""
        if self._queue is not None:
            self._queue.put_nowait(_STOP)
        else:
            self._stop_early = True

    # -- kill switch: operator interface ----------------------------------------------

    def kill(self, reason: str = "manual") -> None:
        """Arm the kill switch now (the API call): no strategy can send, every broker's
        ``cancel_all`` runs, positions are flattened if ``killswitch.flatten`` is on and the
        state file is written.  Safe to call from any thread."""
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                current: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not loop:
                loop.call_soon_threadsafe(self.runtime.kill_switch, reason, Code.MANUAL)
                return
        self.runtime.kill_switch(reason, Code.MANUAL)

    def reset_kill_switch(self) -> bool:
        """The explicit re-arm, a human decision: strategies may send again, the trigger file
        is removed and the state file records ``armed: false``.  Returns whether the switch was
        armed (in memory or on disk)."""
        rt = self.runtime
        was = rt.risk.killed
        rt.rearm()
        previous = reset_killswitch_files(self._state_path, self._trigger_path, rt.clock.now_ns)
        if was or previous is not None:
            rt.log("warning", "kill switch reset by the operator", "killswitch", {})
        return was or previous is not None

    def _check_kill_state(self) -> None:
        """Refuse to start while the state file says the switch is armed, or a kill request is
        waiting: re-arming is a decision, never a side effect of a restart."""
        reset_hint = "reset it with: vietquant live kill CONFIG --reset"
        if self._state_path is not None:
            try:
                state = read_state(self._state_path)
            except KillStateError as exc:
                raise NodeConfigError(
                    f"kill-switch state file {self._state_path} cannot be read ({exc}); check "
                    "the account, then delete it"
                ) from None
            if state is not None and state.armed:
                raise NodeConfigError(
                    f"kill switch is armed ({state.code}: {state.reason}; {self._state_path}); "
                    f"check the account, then {reset_hint}"
                )
        if self._trigger_path is not None and self._trigger_path.exists():
            raise NodeConfigError(f"kill request file {self._trigger_path} exists; {reset_hint}")

    def _on_kill(self, reason: str, code: str) -> None:
        """What a trip does besides blocking orders: write the state file, cancel at every
        broker (tasks start within this event-loop turn), flatten when configured."""
        rt = self.runtime
        if self._state_path is not None:
            state = KillState(True, code, reason, rt.clock.now_ns, {"mode": self.mode})
            try:
                write_state(self._state_path, state)
            except OSError as exc:
                rt.log(
                    "error",
                    f"cannot write the kill-switch state file {self._state_path}: "
                    f"{exc.strerror or type(exc).__name__}",
                    "killswitch",
                )
        tasks = self._cancel_everywhere()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if self._kill_cfg.flatten:
                rt.flatten()
            return
        if self._kill_cfg.flatten or any(s.venue.in_flight for s in self._slots):
            self._spawn(self._after_kill(tasks))

    def _on_sigusr1(self) -> None:
        self.runtime.kill_switch("SIGUSR1 received", Code.SIGNAL)

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.get_running_loop().create_task(self._guarded(coro))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _guarded(self, coro: Any) -> Any:
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.runtime.log(
                "error", f"background task failed: {type(exc).__name__}: {exc}", "node"
            )
            diag.record_error(__name__, "background", exc)
            return None

    def _cancel_everywhere(self) -> list[asyncio.Task[Any]]:
        """``cancel_all`` on every broker that has it (one task each, started now and run
        concurrently), per-order cancels through the venue for the rest."""
        rt = self.runtime
        bound = [s for s in self._slots if s.venue.bound_broker is not None]
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            bound = []  # no event loop to run the broker calls on
        if not bound:
            rt.cancel_all()
            return []
        tasks: list[asyncio.Task[Any]] = []
        covered: list[_BrokerSlot] = []
        for slot in bound:
            if callable(getattr(slot.venue.bound_broker, "cancel_all", None)):
                tasks.append(self._spawn(self._broker_cancel_all(slot)))
                covered.append(slot)
        self.runtime.cancel_orders(lambda o: not any(s.serves(o.instrument) for s in covered))
        return tasks

    async def _broker_cancel_all(self, slot: _BrokerSlot) -> None:
        rt = self.runtime
        broker = slot.venue.bound_broker
        assert broker is not None
        started = time.perf_counter_ns()
        try:
            # no wait_for: it would run cancel_all in a second task, one loop turn later
            async with asyncio.timeout(self._kill_cfg.cancel_timeout_s):
                await broker.cancel_all()  # type: ignore[attr-defined]
        except Exception as exc:
            diag.record_error(__name__, "cancel_all", exc)
            rt.log(
                "error",
                f"cancel_all at {slot.provider} failed: {type(exc).__name__}: {exc}",
                "killswitch",
                {"provider": slot.provider},
            )
            rt.cancel_orders(lambda o: slot.serves(o.instrument))
        else:
            diag.observe(__name__, f"cancel_all:{slot.provider}", time.perf_counter_ns() - started)

    async def _after_kill(self, first: list[asyncio.Task[Any]]) -> None:
        """After the first ``cancel_all`` pass: wait (bounded) for the submits that were already
        inside a broker, which may have rested an order the first pass could not see, cancel
        again, and only then flatten when configured."""
        cfg = self._kill_cfg
        if first:
            await asyncio.gather(*first, return_exceptions=True)
        bound = [s for s in self._slots if s.venue.bound_broker is not None]
        settled = sum(await asyncio.gather(*(s.venue.settle(cfg.cancel_timeout_s) for s in bound)))
        if settled:
            self.runtime.log(
                "warning",
                f"kill switch: {settled} submit(s) were in flight; cancelling again",
                "killswitch",
            )
            await asyncio.gather(*self._cancel_everywhere(), return_exceptions=True)
        if cfg.flatten:
            await self._flatten()

    async def _flatten(self) -> None:
        """Reduce-only IOC market orders against every position, one piece at a time (a
        position bigger than one order's cap is cut, see :meth:`Runtime.flatten_plan`), after
        the cancels finished so no resting order can add to it.  The venue's own position figures
        are used when the broker answers, else the ledger's.  A rejected piece stops that
        instrument and is logged."""
        rt = self.runtime
        ledger = {p.instrument: p.quantity for p in rt.accounting.positions()}
        slots = [s for s in self._slots if s.venue.bound_broker is not None]
        held: dict[str, Decimal] = {} if slots else ledger
        caps: dict[str, Decimal] = {}
        for slot in slots:
            cap = getattr(slot.venue.bound_broker, "max_order_notional", None)
            try:
                reported = await asyncio.wait_for(
                    slot.venue.broker.positions(), self._kill_cfg.cancel_timeout_s
                )
            except Exception as exc:
                rt.log(
                    "error",
                    f"flatten: positions of {slot.provider} unavailable "
                    f"({type(exc).__name__}: {exc}); using the ledger",
                    "killswitch",
                )
                found = {i: q for i, q in ledger.items() if slot.serves(i)}
            else:
                found = {p.instrument: p.quantity for p in reported}
            held.update(found)
            if cap is not None:
                caps.update(dict.fromkeys(found, Decimal(str(cap))))
        sent: list[str] = []
        stopped: set[str] = set()
        for instrument, side, quantity in rt.flatten_plan(held, caps):
            if instrument in stopped:
                continue
            cid = rt.flatten_order(instrument, side, quantity)
            sent.append(cid)
            if not await self._wait_closed(cid, self._kill_cfg.cancel_timeout_s):
                stopped.add(instrument)
                order = rt.oms.get(cid)
                why = order.reason or f"no answer in {self._kill_cfg.cancel_timeout_s:g} s"
                rt.log(
                    "error",
                    f"flatten of {instrument} stopped at {quantity}: {why}",
                    "killswitch",
                    {"instrument": instrument, "client_order_id": cid},
                )
        rt.log(
            "warning",
            f"kill switch flatten: {len(sent)} reduce-only IOC orders sent",
            "killswitch",
            {"orders": ",".join(sent)},
        )

    async def _wait_closed(
        self,
        client_order_id: str,
        timeout: float,  # noqa: ASYNC109 - the deadline is part of the call contract
    ) -> bool:
        """Wait until the order is finished; false if it was rejected or did not finish."""
        order = self.runtime.oms.get(client_order_id)
        deadline = time.monotonic() + timeout
        while order.is_open:
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(0.005)
        return order.state is not OrderState.REJECTED

    # -- supervision: trigger file, monitors, reconciliation ----------------------------

    async def _supervise(self) -> None:
        rt = self.runtime
        wake = self._wake
        assert wake is not None
        if rt.reconciler is not None:
            rt.reconciler.start(rt.clock.now_ns)
        poll = self._kill_cfg.poll_s
        while True:
            try:
                await asyncio.wait_for(wake.wait(), poll)
            except TimeoutError:
                pass
            wake.clear()
            try:
                self._poll_trigger_file()
                rt.check_kill_triggers()
                self._maybe_reconcile()
                self._maybe_dead_man()
            except Exception as exc:
                rt.log("error", f"supervision failed: {type(exc).__name__}: {exc}", "node")
                diag.record_error(__name__, "supervise", exc)
            if self._recorder is not None:
                try:
                    self._recorder.tick()  # bounded loss on a crash: finish gzip members, fsync
                except Exception as exc:
                    rt.log("error", f"recorder sync failed: {type(exc).__name__}: {exc}", "node")
                    diag.record_error(__name__, "recorder_sync", exc)

    def _poll_trigger_file(self) -> None:
        path = self._trigger_path
        if path is None or self.runtime.risk.killed or not path.exists():
            return
        reason = read_request(path)
        text = f"trigger file {path.name}" + (f": {reason}" if reason else "")
        self.runtime.kill_switch(text, Code.FILE)

    def _on_reconnect(self) -> None:
        rec = self.runtime.reconciler
        if rec is not None and rec.config.on_reconnect:
            rec.request()
            if self._wake is not None:
                self._wake.set()

    # -- dead man's switch ------------------------------------------------------------

    async def _arm_dead_man(self, seconds: float | None) -> int:
        """Arm every broker's dead man's switch ``seconds`` ahead (``None`` clears it); returns
        how many brokers have one.  A broker that fails is raised after the others were tried."""
        rt = self.runtime
        armed = 0
        failures: list[str] = []
        for slot in self._slots:
            arm = getattr(slot.venue.bound_broker, "dead_man", None)
            if arm is None:
                continue
            instruments = sorted(
                {i for s in rt.strategies for i in s.instruments if slot.serves(i)}
            )
            try:
                await arm(seconds, instruments)
                armed += 1
            except Exception as exc:
                failures.append(f"{slot.provider}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError("; ".join(failures))
        return armed

    async def _start_dead_man(self) -> None:
        """Arm the dead man's switch before the first order.  In mode ``live`` a failure stops
        the start (trading without the safety net is a decision for ``run.dead_man_s: 0``)."""
        seconds = self._dead_man_s
        if seconds is None or not self._slots:
            return
        rt = self.runtime
        try:
            armed = await self._arm_dead_man(seconds)
        except Exception as exc:
            if self.mode == "live":
                raise NodeConfigError(
                    f"the dead man's switch could not be armed ({exc}); fix it or set "
                    "run.dead_man_s to 0 to trade without one"
                ) from None
            rt.log("error", f"dead man's switch not armed: {exc}", "node")
            armed = 0
        if armed < len(self._slots):
            rt.log(
                "warning" if self.mode == "live" else "info",
                f"dead man's switch: {armed} of {len(self._slots)} broker(s) have one",
                "node",
            )
        self._dead_man_due = time.monotonic() + seconds / _DEAD_MAN_BEATS

    def _maybe_dead_man(self) -> None:
        """Re-arm the switch ``_DEAD_MAN_BEATS`` times per countdown.  It stays untouched once the
        kill switch is armed: the exchange then cancels whatever the kill's own cancels missed."""
        seconds = self._dead_man_s
        if seconds is None or self.runtime.risk.killed or not self._slots:
            return
        if time.monotonic() < self._dead_man_due:
            return
        if self._dead_man_task is not None and not self._dead_man_task.done():
            return
        self._dead_man_due = time.monotonic() + seconds / _DEAD_MAN_BEATS
        self._dead_man_task = self._spawn(self._beat(seconds))

    async def _beat(self, seconds: float) -> None:
        try:
            await self._arm_dead_man(seconds)
        except Exception as exc:
            diag.record_error(__name__, "dead_man", exc)
            self.runtime.log("error", f"dead man's switch not re-armed: {exc}", "node")
            self._dead_man_due = time.monotonic() + seconds / (2 * _DEAD_MAN_BEATS)  # retry sooner

    async def _clear_dead_man(self) -> None:
        if self._dead_man_s is None or not self._slots:
            return
        try:
            await asyncio.wait_for(self._arm_dead_man(None), 10.0)
        except Exception as exc:
            self.runtime.log("warning", f"dead man's switch not cleared: {exc}", "node")

    def _maybe_reconcile(self) -> None:
        rt = self.runtime
        rec = rt.reconciler
        if rec is None or (self._reconcile_task is not None and not self._reconcile_task.done()):
            return
        if rec.due(rt.clock.now_ns):
            self._reconcile_task = self._spawn(self.reconcile_now())

    async def reconcile_now(self) -> list[Outcome]:
        """Compare every broker's open orders and positions with the OMS and the ledger now and
        apply the policy (see :mod:`vietquant.runtime.reconcile`).  Returns one outcome per
        broker whose snapshot could be read."""
        rt = self.runtime
        rec = rt.reconciler
        if rec is None:
            raise NodeConfigError("reconciliation needs a broker venue and reconcile.enabled")
        rec.begin()
        outcomes: list[Outcome] = []
        try:
            for index, slot in enumerate(self._slots):
                outcome = await self._reconcile_slot(index, slot)
                if outcome is not None:
                    outcomes.append(outcome)
        finally:
            rec.finish(rt.clock.now_ns)
        return outcomes

    async def _reconcile_slot(self, index: int, slot: _BrokerSlot) -> Outcome | None:
        rt = self.runtime
        rec = rt.reconciler
        broker = slot.venue.bound_broker
        if rec is None or broker is None:
            return None

        async def snapshot() -> tuple[list[OrderEvent] | None, list[PositionEvent], AccountEvent]:
            lister = getattr(broker, "open_orders", None)
            orders = list(await lister()) if callable(lister) else None
            return orders, list(await broker.positions()), await broker.account()

        started = time.perf_counter_ns()
        try:
            orders, positions, account = await asyncio.wait_for(snapshot(), rec.config.timeout_s)
        except Exception as exc:
            diag.record_error(__name__, "reconcile_snapshot", exc)
            rt.log(
                "error",
                f"reconcile: snapshot from {slot.provider} failed: {type(exc).__name__}: {exc}",
                "reconcile",
                {"provider": slot.provider},
            )
            return None
        diag.observe(
            __name__, f"reconcile_snapshot:{slot.provider}", time.perf_counter_ns() - started
        )
        self._accounts[index] = account
        self._publish_account()
        return rt.reconcile(
            slot.provider,
            orders,
            positions,
            scope=slot.serves,
            pending=slot.venue.unknown_outcome,
        )

    def _publish_account(self) -> None:
        """Hand the runtime the venue account: one broker's as reported, several brokers' summed."""
        accounts = list(self._accounts.values())
        if not accounts:
            return
        total = accounts[0]
        if len(accounts) > 1:
            total = AccountEvent(
                ts_event=max(a.ts_event for a in accounts),
                ts_init=max(a.ts_init for a in accounts),
                currency=accounts[0].currency,
                cash=sum((a.cash for a in accounts), _ZERO),
                equity=sum((a.equity for a in accounts), _ZERO),
                buying_power=sum((a.buying_power for a in accounts), _ZERO),
                margin_used=sum((a.margin_used for a in accounts), _ZERO),
            )
        self.runtime._on_venue_event(total)

    def _make_provider(self, name: str, options: Mapping[str, Any]) -> Any:
        factory = self._provider_factory
        if factory is None:
            from vietquant.adapters import get_provider

            factory = get_provider
        return factory(name, **dict(options))

    async def run_live(self, *, install_signal_handlers: bool = True) -> NodeResult:
        """Run a paper or live session until feeds end, ``run.duration_s`` elapses, SIGINT or
        ``request_stop()``; then cancel open orders (``run.cancel_on_shutdown``, default
        true), stop strategies, close the venue, recorder and providers."""
        if self.mode == "backtest":
            raise NodeConfigError("mode 'backtest' uses run(); run_live() is for paper/live")
        feeds = self._feed_specs()
        self._check_kill_state()
        rt = self.runtime
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._wake = asyncio.Event()
        clock = rt.clock
        assert isinstance(clock, LiveClock)
        clock.attach(loop)
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self._queue = queue
        if self._stop_early:
            queue.put_nowait(_STOP)
        handlers_installed: list[int] = []
        if install_signal_handlers:
            for stop_signal in (signal.SIGINT, signal.SIGTERM):  # SIGTERM: docker stop, kill
                try:
                    loop.add_signal_handler(stop_signal, self.request_stop)
                    handlers_installed.append(stop_signal)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
        usr1 = getattr(signal, "SIGUSR1", None)
        if install_signal_handlers and usr1 is not None and self._kill_cfg.handle_signal:
            try:
                loop.add_signal_handler(usr1, self._on_sigusr1)
                handlers_installed.append(usr1)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        tasks: list[asyncio.Task[None]] = []
        timer: asyncio.TimerHandle | None = None
        supervisor: asyncio.Task[None] | None = None
        try:
            await self._start_venue()
            await self._start_dead_man()
            rt.start()
            for spec in feeds:
                provider = self._make_provider(spec["provider"], spec["options"])
                self._providers.append(provider)
                rt.watch_feed(spec["provider"])
                tasks.append(asyncio.create_task(self._pump(provider, spec, queue)))
            supervisor = loop.create_task(self._supervise())
            duration = self._run_cfg.get("duration_s")
            if duration is not None:
                timer = loop.call_later(float(duration), self.request_stop)
            await self._consume(queue, len(tasks))
        finally:
            if supervisor is not None:
                supervisor.cancel()
                await asyncio.gather(supervisor, return_exceptions=True)
            if self._reconcile_task is not None:
                self._reconcile_task.cancel()
                await asyncio.gather(self._reconcile_task, return_exceptions=True)
            if timer is not None:
                timer.cancel()
            for sig in handlers_installed:
                loop.remove_signal_handler(sig)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._shutdown()
            self._queue = None
            self._stop_early = False
        return self._finish()

    def _feed_specs(self) -> list[dict[str, Any]]:
        raw = self.config.get("feeds", [])
        if not isinstance(raw, list) or not raw:
            raise NodeConfigError(f"mode {self.mode!r} needs a non-empty 'feeds' list")
        feeds = []
        for i, entry in enumerate(raw):
            path = f"feeds[{i}]"
            spec = _obj(
                entry, path, {"provider", "options", "symbols", "channels"}, {"provider", "symbols"}
            )
            channels = _strings(spec.get("channels", ["trades"]), f"{path}.channels")
            bad = sorted(set(channels) - _CHANNELS)
            if bad:
                raise NodeConfigError(
                    f"{path}.channels: unknown {bad}; choose from {sorted(_CHANNELS)}"
                )
            options = spec.get("options", {})
            if not isinstance(options, dict):
                raise NodeConfigError(f"{path}.options must be an object")
            feeds.append(
                {
                    "provider": _text(spec["provider"], f"{path}.provider"),
                    "options": options,
                    "symbols": _strings(spec["symbols"], f"{path}.symbols"),
                    "channels": channels,
                }
            )
        return feeds

    async def _start_venue(self) -> None:
        rt = self.runtime
        for slot in self._slots:
            broker = self._make_provider(slot.provider, slot.options)
            info = broker.info
            if not info.trading:
                raise NodeConfigError(f"provider {info.name!r} does not support trading")
            if self.mode in ("paper", "testnet") and not info.paper_trading:
                raise NodeConfigError(
                    f"provider {info.name!r} sends real orders; use mode 'live' (with --live) "
                    "or a paper-trading provider"
                )
            slot.venue.bind(broker)
            self._providers.append(broker)
        await rt.venue.start()
        if self._slots:
            await self._sync_brokers()

    async def _sync_brokers(self) -> None:
        """Seed (or compare) the ledger with every broker's account and positions, and refuse
        to start with a venue position already beyond the risk limit."""
        rt = self.runtime
        accounts: list[AccountEvent] = []
        positions: list[PositionEvent] = []
        for slot in self._slots:
            accounts.append(await slot.venue.broker.account())
            positions += await slot.venue.broker.positions()
        for position in positions:
            limit = rt.risk.position_limit(position.instrument)
            if limit is not None and abs(position.quantity) > limit:
                raise NodeConfigError(
                    f"the venue already holds {position.quantity} of {position.instrument}, "
                    f"beyond the risk limit {limit}: reduce the position or raise the limit"
                )
        if self._account_cfg.get("sync_from_broker", True):
            for account in accounts:
                if account.currency != rt.accounting.currency:
                    raise NodeConfigError(
                        f"broker account currency {account.currency} differs from the "
                        f"configured {rt.accounting.currency}; set account.currency"
                    )
            cash = sum((a.cash for a in accounts), _ZERO)
            rt.accounting.seed(cash, positions)
            rt.log(
                "info",
                f"ledger seeded from broker: cash {cash}, {len(positions)} positions",
                "node",
            )
        else:
            for issue in rt.accounting.reconcile_positions(positions):
                rt.log("warning", f"position mismatch at start: {issue}", "node")
        self._accounts = dict(enumerate(accounts))
        self._publish_account()

    async def _pump(self, provider: Any, spec: dict[str, Any], queue: asyncio.Queue[Any]) -> None:
        rt = self.runtime
        name = spec["provider"]
        try:
            async for event in provider.stream(spec["symbols"], spec["channels"]):
                if rt.observe_feed(name, event):
                    self._on_reconnect()
                queue.put_nowait(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            queue.put_nowait(_FeedError(spec["provider"], exc))
            return
        queue.put_nowait(_FEED_DONE)

    async def _consume(self, queue: asyncio.Queue[Any], feeds: int) -> None:
        """Process the feed queue until a stop, the last feed's end or a failure.

        ``queue.get`` does not suspend while items are queued, so every ``_YIELD_EVERY`` events
        the loop yields: timers, the supervisor and the websockets keep running through a
        backlog.  With ``run.conflate_quotes`` a backlog of ``_CONFLATE_BACKLOG`` items or more
        is first reduced to the newest quote of each instrument."""
        rt = self.runtime
        remaining = feeds
        handled = 0
        while True:
            items = [await queue.get()]
            if self._conflate_quotes and queue.qsize() >= _CONFLATE_BACKLOG:
                while not queue.empty():
                    items.append(queue.get_nowait())
                items = self._conflate(items)
            for item in items:
                if item is _STOP:
                    return
                if item is _FEED_DONE:
                    remaining -= 1
                    if remaining <= 0:
                        return
                    continue
                if isinstance(item, _FeedError):
                    rt.log(
                        "error",
                        f"feed {item.provider} failed: {type(item.exc).__name__}: {item.exc}",
                        "node",
                    )
                    rt.kill_switch(f"feed {item.provider} failed", Code.FEED_FAILED)
                    return
                try:
                    rt.process([item])
                except Exception as exc:
                    rt.log("error", f"event processing failed: {type(exc).__name__}: {exc}", "node")
                    rt.kill_switch(f"processing error: {type(exc).__name__}", Code.PROCESSING_ERROR)
                    return
                handled += 1
                if handled >= _YIELD_EVERY:
                    handled = 0
                    await asyncio.sleep(0)

    def _conflate(self, items: list[Any]) -> list[Any]:
        """``items`` without the ``QuoteTick`` that a later quote of the same instrument
        supersedes (everything else keeps its order); the drops are counted."""
        newest: dict[str, int] = {}
        for index, item in enumerate(items):
            if type(item) is QuoteTick:
                newest[item.instrument] = index
        if not newest:
            return items
        kept = [
            item
            for index, item in enumerate(items)
            if type(item) is not QuoteTick or newest[item.instrument] == index
        ]
        dropped = len(items) - len(kept)
        if dropped:
            self.quotes_conflated += dropped
            diag.count(__name__, "quotes_conflated", dropped)
        return kept

    async def _shutdown(self) -> None:
        rt = self.runtime
        try:
            rt.close_timers()  # no strategy timer may requote while the orders are cancelled
            if self._dead_man_task is not None:
                self._dead_man_task.cancel()
                await asyncio.gather(self._dead_man_task, return_exceptions=True)
            if self._run_cfg.get("cancel_on_shutdown", True):
                rt.cancel_all()
                for _ in range(200):  # let cancel acknowledgements arrive (<= ~2 s)
                    if not any(
                        not o.client_order_id.startswith(ADOPTED_PREFIX)
                        for o in rt.oms.open_orders()
                    ):
                        break
                    await asyncio.sleep(0.01)
            if self._background:
                await asyncio.gather(*list(self._background), return_exceptions=True)
            await self._clear_dead_man()
            rt.stop()
        finally:
            await rt.venue.stop()
            if self._recorder is not None:
                self._recorder.close()
            bound = [s.venue.bound_broker for s in self._slots]
            for provider in self._providers:
                if not any(provider is b for b in bound):
                    try:
                        await provider.close()
                    except Exception as exc:
                        rt.log("warning", f"closing provider failed: {exc}", "node")


class _FeedError:
    __slots__ = ("exc", "provider")

    def __init__(self, provider: str, exc: Exception) -> None:
        self.provider = provider
        self.exc = exc


_STOP = object()
_FEED_DONE = object()
_YIELD_EVERY = 256  # events processed between two yields to the event loop
_CONFLATE_BACKLOG = 64  # queued items from which ``run.conflate_quotes`` starts dropping quotes
_DEAD_MAN_DEFAULT_S = 60.0
_DEAD_MAN_MIN_S = 10.0  # Hyperliquid needs 5 s of lead, Binance checks its countdown coarsely
_DEAD_MAN_BEATS = 3.0  # re-arms per countdown: two heartbeats may fail before it fires
_DEAD_MAN_MODES = ("live", "testnet")

__all__ = [
    "NodeConfigError",
    "NodeResult",
    "RulesRegistry",
    "Runtime",
    "TradingNode",
    "UnknownMarket",
    "rules_from_instrument",
]
