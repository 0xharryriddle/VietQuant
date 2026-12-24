"""The runtime kernel.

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
"""

from __future__ import annotations

import time
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import replace
from datetime import tzinfo
from decimal import Decimal
from typing import Any

from vietquant import diagnostics as diag
from vietquant.adapters.base import OrderRequest
from vietquant.backtest.financing import Financing
from vietquant.backtest.margin import MarginEvent, MarginPolicy, MarginRequest
from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import (
    Bar,
    ContingencyKind,
    Side,
    from_ns,
)
from vietquant.markets.base import (
    MarketRules,
)
from vietquant.markets.rulebook import Rulebook, latest_rules, rules_on
from vietquant.runtime.accounting import Accounting, AccountOps
from vietquant.runtime.bus import Bus, Subscription
from vietquant.runtime.cache import Cache
from vietquant.runtime.clock import Clock, SimClock
from vietquant.runtime.events import (
    ORDER_ANSWERS,
    AccountEvent,
    BarEvent,
    BookDelta,
    BookSnapshot,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    StatusEvent,
    TimerEvent,
    TradeTick,
    split_instrument,
)
from vietquant.runtime.killswitch import (
    Code,
    KillConfig,
    KillMonitor,
    note_trigger,
)
from vietquant.runtime.notify import NotificationManager, NotifyEvent
from vietquant.runtime.oms import ManagedOrder, OmsError, OrderManager
from vietquant.runtime.protections import ProtectionHook
from vietquant.runtime.reconcile import (
    Outcome,
    ReconcileConfig,
    Reconciler,
)
from vietquant.runtime.recovery import _KILL_OWNER, ADOPTED_PREFIX, RuntimeRecovery
from vietquant.runtime.risk import RiskConfig, RiskEngine
from vietquant.runtime.rules import RulesRegistry
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues import Venue, is_reconnect

# Diagnostics are reported under the node's historical component name.
COMPONENT = "vietquant.runtime.node"
_ZERO = Decimal(0)
_MARKET_TYPES = frozenset({"trade", "quote", "book", "book_delta", "bar", "status"})
_HELD_REASONS = 256  # distinct hold reasons remembered for the log (see Runtime._held_back)
# a quote with one side, crossed, or wider than this share of its mid is doubtful, and its
# price marks the ledger only within this share of a known price (see Runtime._quoted_price)
_DOUBT = Decimal("0.1")
_STEP = diag.probe(COMPONENT, "step")
_MARGIN_CALL = "margin_call"
_MARGIN_OWNER = "margin"
_LATE_FILL_STATES = frozenset({OrderState.CANCELED, OrderState.EXPIRED, OrderState.REJECTED})
_SENDS_CLOSED = "the node is shutting down: no new orders"
_DAILY_UNITS = "dwM"

_EXIT_REASON = {
    "STOP": "stop_loss",
    "STOP_LIMIT": "stop_loss",
    "TRAILING_STOP": "trailing_stop_loss",
    "TRAILING_STOP_LIMIT": "trailing_stop_loss",
}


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
            handler = _timed(handler, diag.probe(COMPONENT, f"strategy:{owner.id}"))
        return super().subscribe(event_types, handler, instrument=instrument, priority=priority)


# -- runtime kernel ---------------------------------------------------------------------


def _every_instrument(_instrument: str) -> bool:
    return True


class Runtime(RuntimeRecovery):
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
        self.bus: Bus = _TimedBus(on_error=on_handler_error)
        self.cache = Cache(bar_history=bar_history, retain_orders=retain_orders)
        self.oms = OrderManager(
            order_prefix,
            oms=oms,
            retain=retain_orders,
            on_warning=lambda text: self.log("warning", text, "oms"),
        )
        self.accounting = Accounting(
            initial_cash, currency, self.rules_of, now_ns=lambda: self.clock.now_ns
        )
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
        self._sends_closed = False
        # the last reconcile check of each broker that compared positions: (when, the
        # instruments it covers, those with a mismatch still awaiting confirmation)
        self._reconciled: dict[str, tuple[int, Callable[[str], bool], frozenset[str]]] = {}
        # orders cancelled because a report said they work while the kill switch is armed
        self._kill_cancels: set[str] = set()
        self._check_loss = self.risk.config.daily_loss_limit is not None
        # the ``sequence`` of the last depth message seen per instrument (see _process)
        self._book_sequences: dict[str, int] = {}
        # held instruments whose doubtful quote was refused as a mark, warned once (_quoted_price)
        self._doubted: set[str] = set()
        # (instrument, reason) -> orders held back for it in the current streak (_held_back)
        self._held_logged: dict[tuple[str, str], int] = {}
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
        if data and "exit_waits" in data:
            # an executor's held-back market close (``RuntimeExecutorStrategy`` logs it once)
            fields = {k: data.get(k, "") for k in ("symbol", "reason", "executor")}
            self._notify("exit_waits", **fields, state=data["exit_waits"])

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
        the conditional / contingent fields (trigger, trail, expiry, flags, links).  After
        :meth:`close_sends` only margin liquidations pass; any other order is rejected."""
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
        if self._sends_closed and strategy_id != _MARGIN_OWNER:
            self._reject(order, _SENDS_CLOSED, source="risk")
            return order.client_order_id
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
            diag.count(COMPONENT, f"reject:{source}")

    def _reported_rejected(self, event: OrderEvent) -> None:
        """A venue report rejected an order.  When the venue object refused it itself without
        handing it to the broker (its pre-send gate, an exposure hold, the order journal; see
        ``BrokerVenue.held_back``) the refusal is the node's own: the order leaves the
        reject-rate window instead of counting as refused by the venue, and a hold counts in
        its own streak (:meth:`_held_back`).  A refusal the adapter marks as the venue's normal
        answer to the order's own conditions (``OrderEvent.reason_code`` in ``ORDER_ANSWERS``,
        for example a post-only order that would have taken liquidity) is no failure: it stays
        a sent order of the window and is not counted as refused."""
        if event.reason_code in ORDER_ANSWERS:
            diag.count(COMPONENT, "reject:answer")
            return
        held_back = getattr(self.venue, "held_back", None)
        streak = None if held_back is None else held_back(event.client_order_id)
        if streak is None:
            self._venue_rejected()
            return
        diag.count(COMPONENT, "reject:withheld")
        order = self.oms.get(event.client_order_id)
        if self._monitor is not None:
            self._monitor.on_withheld(order.ts_created)
        if streak:
            self._held_back(order.instrument, event.reason, streak)

    def _held_back(self, instrument: str, reason: str, streak: int) -> None:
        """A broker venue held an order on ``instrument`` back for ``reason`` (an unresolved
        send, an instrument on hold, an order journal that cannot be written), the ``streak``-th
        in a row since its broker last took an order.  Each reason on each instrument is logged
        the 1st, 2nd, 4th, 8th... time it repeats within a streak, so an outage shows in the log;
        at ``risk.max_consecutive_rejects`` in a row the kill switch trips with the reason."""
        logged = self._held_logged
        if streak == 1 or len(logged) >= _HELD_REASONS:
            logged.clear()
        key = (instrument, reason)
        seen = logged.get(key, 0) + 1
        logged[key] = seen
        if seen & (seen - 1) == 0:
            self.log(
                "warning",
                f"{seen} order(s) on {instrument} held back before the broker: {reason}",
                "venue",
                {"instrument": instrument, "held_back": str(seen), "in_a_row": str(streak)},
            )
        cap = self.risk.config.max_consecutive_rejects
        if cap is not None and streak >= cap and not self.risk.killed:
            self.kill_switch(
                f"{streak} orders in a row held back before the broker: {reason}",
                Code.CONSECUTIVE_REJECTS,
            )

    def _venue_rejected(self) -> None:
        """The venue refused an order: count it, and let the reject-rate trigger decide."""
        diag.count(COMPONENT, "reject:venue")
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

    def close_sends(self) -> None:
        """Refuse every new order from now on (a node calls this as it shuts down, before its
        cancels): :meth:`submit_order` rejects it, and a broker venue's gate refuses an order
        that was created earlier but not yet handed to the broker.  The kill switch's flatten
        orders and margin liquidations still go out."""
        self._sends_closed = True

    @property
    def sends_closed(self) -> bool:
        """Whether :meth:`close_sends` was called: the node is shutting down."""
        return self._sends_closed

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

    def reconcile(
        self,
        venue: str,
        orders: Sequence[OrderEvent] | None,
        positions: Sequence[PositionEvent] | None,
        *,
        scope: Callable[[str], bool] | None = None,
        pending: Collection[str] = (),
    ) -> Outcome:
        """:meth:`RuntimeRecovery.reconcile`, remembering a check that compared positions for
        :meth:`reconciled_since`."""
        outcome = super().reconcile(venue, orders, positions, scope=scope, pending=pending)
        if outcome.checked_positions:
            waiting = frozenset(m.instrument for m in outcome.pending)
            self._reconciled[venue] = (self.clock.now_ns, scope or _every_instrument, waiting)
        return outcome

    def reconciled_since(self, instrument: str, since_ns: int) -> bool:
        """Whether the broker that holds ``instrument`` compared its positions with the ledger
        at or after ``since_ns`` and left no mismatch of it awaiting confirmation: the ledger
        of ``instrument`` agrees with the broker, or was corrected by the reconcile policy."""
        return any(
            at >= since_ns and inside(instrument) and instrument not in waiting
            for at, inside, waiting in self._reconciled.values()
        )

    def rearm(self) -> None:
        """Clear the kill switch after a human decision."""
        self.risk.rearm()
        self._kill_logged = False
        self._kill_cancels.clear()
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
            diag.count(COMPONENT, "feed_reconnect")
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
        switch or a shutdown (:meth:`close_sends`; still queued, or waiting on a slow broker) is
        refused after it.  Flatten orders of the kill switch itself and margin liquidations
        pass."""
        if not self.risk.killed and not self._sends_closed:
            return None
        order = self.oms.find(request.client_order_id)
        if order is not None and order.strategy_id in (_KILL_OWNER, _MARGIN_OWNER):
            return None
        if self.risk.killed:
            return f"kill switch active: {self.risk.kill_reason}"
        return _SENDS_CLOSED

    # -- venue reports ----------------------------------------------------------------

    def _on_venue_event(self, event: Event) -> None:
        """Apply one report of the venue.  An order or fill report that the OMS cannot apply
        (an order it never created, a contradiction) is logged in a live runtime and asks the
        reconciler for a pass at its next turn; a backtest (``strict``) raises."""
        kind = type(event)
        try:
            if kind is FillEvent:
                self._acked(event)  # type: ignore[arg-type]
                self._apply_fill(event)  # type: ignore[arg-type]
                if self.risk.killed:
                    self._cancel_working(event.client_order_id)  # type: ignore[attr-defined]
            elif kind is OrderEvent:
                self._acked(event)  # type: ignore[arg-type]
                out = self.oms.on_order_event(event)  # type: ignore[arg-type]
                if out is not None:
                    self.bus.publish(out)
                    if out.state is OrderState.REJECTED:
                        self._reported_rejected(event)  # type: ignore[arg-type]
                if self.risk.killed:
                    self._cancel_working(event.client_order_id)  # type: ignore[attr-defined]
            elif kind is AccountEvent:
                self.venue_account = event  # type: ignore[assignment]
                self.risk.on_venue_account(event)  # type: ignore[arg-type]
                if diag.enabled():
                    diag.gauge(COMPONENT, "margin_used", float(event.margin_used))  # type: ignore[attr-defined]
                    diag.gauge(COMPONENT, "venue_equity", float(event.equity))  # type: ignore[attr-defined]
            elif kind is PositionEvent:
                self.venue_positions[event.instrument] = event  # type: ignore[attr-defined]
                self._log_venue_position(event)  # type: ignore[arg-type]
                self._check_venue_position(event)  # type: ignore[arg-type]
            else:
                self.bus.publish(event)
        except OmsError as exc:
            if self.strict:
                raise
            rec = self.reconciler
            if rec is not None:
                rec.request()
            asked = "; reconcile pass requested" if rec is not None else ""
            self.log(
                "error", f"venue report not applied: {exc}{asked}", "oms", {"event": event.kind}
            )

    @staticmethod
    def _kill_cancels_it(order: ManagedOrder) -> bool:
        """Whether a cancel of the armed kill switch goes to ``order`` one by one: an open order
        of this node the venue has acknowledged.  Orders of the kill switch itself (flatten) and
        margin liquidations are left alone, and so is an order the venue has not acknowledged
        and one this node never sent (``external``: adopted by reconciliation, see
        :meth:`_adopt_order`)."""
        return (
            order.is_open
            and not order.external
            and order.state is not OrderState.SUBMITTED
            and order.strategy_id not in (_KILL_OWNER, _MARGIN_OWNER)
        )

    def recancel_working(self) -> int:
        """While the kill switch is armed, send the cancel again for every order it cancels one
        by one (see :meth:`_kill_cancels_it`) that is still open, so that a cancel that failed
        is retried; returns how many were sent (``0`` when the switch is not armed)."""
        if not self.risk.killed:
            return 0
        return self.cancel_orders(self._kill_cancels_it)

    def _cancel_working(self, client_order_id: str) -> None:
        """While the kill switch is armed, a report says ``client_order_id`` is working at the
        venue (its send raced the kill's cancels, or its acknowledgement came late): cancel it,
        once, when :meth:`_kill_cancels_it` allows."""
        order = self.oms.find(client_order_id)
        if (
            order is None
            or not self._kill_cancels_it(order)
            or client_order_id in self._kill_cancels
        ):
            return
        self._kill_cancels.add(client_order_id)
        data = {"client_order_id": client_order_id, "instrument": order.instrument}
        self.log(
            "warning",
            f"order {client_order_id} is working at the venue while the kill switch is armed: "
            "cancelling it",
            "risk",
            data,
        )
        try:
            self.venue.cancel(client_order_id)
        except Exception as exc:
            self.log(
                "error",
                f"cancel of {client_order_id} not sent: {type(exc).__name__}: {exc}",
                "risk",
                data,
            )

    def _log_venue_position(self, event: PositionEvent) -> None:
        """Put a position the venue reported into the event log (recorders write it with the
        ``log`` kind), next to the ledger's quantity of the instrument; the position event
        itself stays off the bus, so the cache and the strategies keep the ledger's view."""
        ledger = self.accounting.quantity(event.instrument)
        self.log(
            "info",
            f"venue position {event.instrument}: {event.quantity} @ {event.average_price} "
            f"(ledger {ledger})",
            "venue",
            {
                "instrument": event.instrument,
                "quantity": str(event.quantity),
                "average_price": str(event.average_price),
                "ledger": str(ledger),
                "state": "venue_position",
            },
        )

    def _acked(self, event: OrderEvent | FillEvent) -> None:
        """First report of an order after its submit: the submit -> ack latency of its venue."""
        if self._sent_at:
            started = self._sent_at.pop(event.client_order_id, None)
            if started is not None:
                venue = split_instrument(event.instrument)[0]
                diag.observe(COMPONENT, f"submit_ack:{venue}", time.perf_counter_ns() - started)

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
        if self._seed_ns is not None and self._held_by_seed(fill):
            self.bus.publish(fill)  # order state and journal only: the seeded position holds it
            if out.state not in _LATE_FILL_STATES:
                self.bus.publish(out)
            return
        self._mark_before_fill(fill.instrument, fill.price)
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
        """Run ``on_start`` of every strategy.  ``first_ts`` positions a simulated clock.

        With a daily loss limit, positions already in the ledger (seeded from a broker, valued
        at their average price) wait for their first market mark: until each has one, the day's
        profit is an estimate that leaves out the jump of each first mark
        (:meth:`RiskEngine.await_marks`), and while one on an instrument a strategy trades has
        none, only reduce-only orders and exit legs pass (:attr:`RiskEngine.unpriced`).  Valued
        at average prices, a restored window's baseline would hold the open gain or loss while
        the ledger does not, and a fresh window would open on the average prices."""
        if self._started:
            raise RuntimeError("runtime already started")
        if first_ts is not None and isinstance(self.clock, SimClock):
            self.clock.set_time(first_ts)
        self._started = True
        watched = {i for s in self.strategies for i in s.instruments}
        if self._monitor is not None:
            self._monitor.start(self.clock.now_ns, sorted(watched))
        if self._check_loss:
            seeded = {p.instrument for p in self.accounting.positions() if p.quantity}
            risk = self.risk
            risk.await_marks(seeded, watched)
            if seeded:
                self.log(
                    "info",
                    "daily-loss check waits for a market price of "
                    f"{', '.join(sorted(seeded))}: positions read from the broker are valued at "
                    "their average price until then, and the day's profit leaves out the jump "
                    "of each first price",
                    "risk",
                )
            if risk.unpriced:
                names = ", ".join(sorted(risk.unpriced))
                self.log(
                    "info",
                    f"only reduce-only orders and exit legs pass until {names} has a market price",
                    "risk",
                )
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
        unmarked = self.risk.unmarked
        # The ledger's marks: the last trade or bar close, else what the quote or the book shows
        # (see _quoted_price; a book only while the ledger holds the instrument, as reading it
        # scans its levels), else the reference price of the instrument's status.
        for event in market:
            kind = type(event)
            instrument = event.instrument  # type: ignore[attr-defined]
            mark = None
            if kind is BookDelta:
                # The deltas of one depth message share its ``sequence``; the book is marked
                # only whole: as the last message left it, when the first delta of the next
                # one comes.
                sequence = event.sequence  # type: ignore[attr-defined]
                if self._book_sequences.get(instrument) != sequence:
                    self._book_sequences[instrument] = sequence
                    if (
                        acct.quantity(instrument)
                        and cache.trade(instrument) is None
                        and cache.bar(instrument) is None
                    ):
                        mark = self._quoted_price(instrument)
            cache.update(event)
            # an exchange stamp in the future counts as the arrival; an off-book trade does not
            # show that the book's data is alive
            if monitor is not None and not (kind is TradeTick and event.off_book):  # type: ignore[attr-defined]
                ts_init = event.ts_init
                monitor.on_market(instrument, min(event.ts_event or ts_init, ts_init))
            if kind is TradeTick:
                if cache.trade(instrument) is event:  # neither off the book nor a late one
                    mark = event.price  # type: ignore[attr-defined]
            elif kind is BarEvent:
                mark = event.close  # type: ignore[attr-defined]
            elif kind is QuoteTick or kind is BookSnapshot:
                if (
                    (kind is QuoteTick or acct.quantity(instrument))
                    and cache.trade(instrument) is None
                    and cache.bar(instrument) is None
                ):
                    mark = self._quoted_price(instrument)
            elif (
                kind is StatusEvent
                and acct.quantity(instrument)
                and cache.trade(instrument) is None
                and cache.bar(instrument) is None
                and self._quoted_price(instrument, warn=False) is None
            ):
                band = self.risk.price_band(instrument)  # today's: no earlier day's reference
                mark = None if band is None else band.reference
            if mark is not None:
                if unmarked and instrument in unmarked:
                    self._first_mark(instrument, mark)
                else:
                    acct.mark(instrument, mark)
            if kind is BarEvent:
                has_bar = True
                self.observe_bar(event)  # type: ignore[arg-type]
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

    def _quoted_price(self, instrument: str, *, warn: bool = True) -> Decimal | None:
        """The price the instrument's latest quote, else its book, gives the ledger: the mid of
        a two-sided market at most 10% wide (``_DOUBT`` of its mid).  A doubtful market (one
        side only, crossed, or wider) gives its one side or its mid only when that price is
        within 10% of the ledger's last mark (a position read from the broker: its average
        price) or of the reference of today's band, or at the floor or ceiling of today's band
        (a market locked at a price limit).  Else ``None``: the instrument keeps its last mark
        (a position read from the broker stays without a market price) until a trade, a bar,
        a sound quote or a believable one comes, and ``warn`` logs this once for a held
        instrument."""
        bid, ask = self._touch(instrument)
        if bid is not None and ask is not None:
            price = (bid + ask) / 2
            if bid <= ask and ask - bid <= price * _DOUBT:
                if self._doubted:
                    self._doubted.discard(instrument)
                return price
            what = f"bid {bid}, ask {ask}"
        elif bid is not None:
            price, what = bid, f"only a bid of {bid}"
        elif ask is not None:
            price, what = ask, f"only an ask of {ask}"
        else:
            return None
        band = self.risk.price_band(instrument)
        known = (self.accounting.mark_of(instrument), None if band is None else band.reference)
        edges = (
            self.risk.band_edge(instrument, Side.SELL),
            self.risk.band_edge(instrument, Side.BUY),
        )
        if price in edges or any(
            ref is not None and abs(price - ref) <= ref * _DOUBT for ref in known
        ):
            self._doubted.discard(instrument)
            return price
        if warn and instrument not in self._doubted and self.accounting.quantity(instrument):
            self._doubted.add(instrument)
            self.log(
                "warning",
                f"{instrument} is not marked at its quote ({what}): one-sided, crossed or more "
                f"than 10% wide, and more than 10% from its last price {known[0]} and from "
                "today's band; a trade, a bar or a two-sided quote at most 10% wide marks it",
                "risk",
            )
        return None

    def _touch(self, instrument: str) -> tuple[Decimal | None, Decimal | None]:
        """Best bid and ask of the instrument's latest quote when it shows both, else of its
        book when that shows both, else whichever side either shows."""
        cache = self.cache
        quote = cache.quote(instrument)
        bid = ask = None
        if quote is not None:
            bid, ask = quote.bid, quote.ask
            if bid is not None and ask is not None:
                return bid, ask
        book = cache.book(instrument)
        if book is not None:
            best_bid, best_ask = book.best_bid(), book.best_ask()
            if best_bid is not None and best_ask is not None:
                return best_bid.price, best_ask.price
            if bid is None and ask is None:
                bid = None if best_bid is None else best_bid.price
                ask = None if best_ask is None else best_ask.price
        return bid, ask

    def _first_mark(self, instrument: str, price: Decimal) -> None:
        """The first market price of a position read from the broker (a quote, a trade, or a
        fill that changes the position): the ledger marks it there, and the daily-loss check
        leaves the jump from the average price out of the day's profit
        (:meth:`RiskEngine.first_mark`)."""
        acct = self.accounting
        risk = self.risk
        before = acct.equity
        acct.mark(instrument, price)
        held_back = bool(risk.unpriced)
        risk.first_mark(instrument, acct.equity - before)
        if held_back and not risk.unpriced:
            self.log("info", "entries pass again: every traded position has a market price", "risk")
        if not risk.unmarked:
            self.log(
                "info", "daily-loss check starts: every seeded position has a market price", "risk"
            )

    def _mark_before_fill(self, instrument: str, price: Decimal) -> None:
        """A fill of a seeded position that has no market mark yet marks it at the fill price
        first, so the fill ends the wait for its price (also a fill that closes it)."""
        unmarked = self.risk.unmarked
        if unmarked and instrument in unmarked:
            self._first_mark(instrument, price)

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


__all__ = ["Runtime"]
