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

    {"mode": "backtest" | "paper" | "live",
     "market": "crypto.spot", "markets": {"HOSE": "vn.hose"},
     "account": {"currency": "USD", "initial_cash": "100000"},
     "feeds": [{"provider": "binance", "symbols": ["BTCUSDT"], "channels": ["trades"]}],
     "replay": {"synthetic": {...} | "csv": {...} | "files": [...], "start": ..., "end": ...},
     "venue": {"type": "sim" | "paper" | "broker", "latency_ns": 0, ...},
     "strategies": [{"name": "bar:sma_crossover", "params": {...}, "instruments": [...]}],
     "risk": {...}, "protections": [...], "notify": {...},
     "record": {"dir": "..." | "lake": "..."}, "run": {...},
     "i_understand_this_sends_real_orders": false}

``run()`` executes backtests and replays; ``await run_live()`` paper/live sessions with
graceful SIGINT shutdown.  ``mode: "live"`` needs both the explicit config flag and
``allow_live=True`` (the CLI's ``--live``).
"""

from __future__ import annotations

import asyncio
import signal
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, tzinfo
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any

from vietquant.adapters.base import Broker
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
    PositionEvent,
    QuoteTick,
    TimerEvent,
    TradeTick,
    instrument_id,
    split_instrument,
)
from vietquant.runtime.notify import NotificationManager, NotifyEvent
from vietquant.runtime.oms import OmsError, OrderManager
from vietquant.runtime.protections import ProtectionHook
from vietquant.runtime.recorder import EventSink, JsonlSink, Recorder
from vietquant.runtime.replay import bar_events, merge_events, window
from vietquant.runtime.risk import RiskConfig, RiskEngine
from vietquant.runtime.strategy import Strategy, make_strategy
from vietquant.runtime.venues import BrokerVenue, Venue
from vietquant.runtime.venues.paper import PaperVenue
from vietquant.runtime.venues.sim import RulesCost, SimulatedVenue

_ZERO = Decimal(0)
_MARKET_TYPES = frozenset({"trade", "quote", "book", "book_delta", "bar", "status"})
_CHANNELS = frozenset({"trades", "quotes", "book", "bars", "status"})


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
    ) -> None:
        self.rules_of = RulesRegistry(rules) if isinstance(rules, Mapping) else rules
        self.clock: Clock = clock or SimClock()
        self.bus = Bus(on_error=on_handler_error)
        self.cache = Cache(bar_history=bar_history)
        self.oms = OrderManager(order_prefix, oms=oms)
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
                self.kill_switch(self.risk.kill_reason)
            return order.client_order_id
        try:
            self.venue.submit(request)
        except Exception as exc:
            self._reject(order, f"venue error: {type(exc).__name__}: {exc}", source="venue")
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
        open_orders = self.oms.open_orders()
        for order in open_orders:
            self.venue.cancel(order.client_order_id)
        return len(open_orders)

    def kill_switch(self, reason: str = "manual") -> None:
        """Stop trading: block every new order and cancel all open ones.  Idempotent."""
        if self._kill_logged:
            return
        self._kill_logged = True
        self.risk.kill(reason)
        self.log("error", f"KILL SWITCH: {self.risk.kill_reason}", "risk", {})
        self._notify("kill_switch", reason=self.risk.kill_reason)
        self.cancel_all()

    def rearm(self) -> None:
        """Clear the kill switch after a human decision."""
        self.risk.rearm()
        self._kill_logged = False

    # -- venue reports ----------------------------------------------------------------

    def _on_venue_event(self, event: Event) -> None:
        kind = type(event)
        try:
            if kind is FillEvent:
                self._apply_fill(event)  # type: ignore[arg-type]
            elif kind is OrderEvent:
                out = self.oms.on_order_event(event)  # type: ignore[arg-type]
                if out is not None:
                    self.bus.publish(out)
            elif kind is AccountEvent:
                self.venue_account = event  # type: ignore[assignment]
            elif kind is PositionEvent:
                self.venue_positions[event.instrument] = event  # type: ignore[attr-defined]
            else:
                self.bus.publish(event)
        except OmsError as exc:
            if self.strict:
                raise
            self.log("error", f"venue report not applied: {exc}", "oms", {"event": event.kind})

    def _apply_fill(self, fill: FillEvent) -> None:
        out = self.oms.on_fill(fill)
        if out is None:
            return  # duplicate execution report
        follow = self.accounting.apply_fill(fill)
        self.bus.publish(fill)
        self.bus.publish(out)
        for event in follow:
            self.bus.publish(event)
        self.on_fill(fill)
        if self._check_loss:
            self._check_risk()

    def _check_risk(self) -> None:
        reason = self.risk.on_account()
        if reason is not None:
            self.kill_switch(reason)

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
        for strategy in self.strategies:
            strategy.on_start()

    def process(self, events: Sequence[Event]) -> None:
        """Deliver the events of one instant (all with the same ``ts_init``, time ordered)."""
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
        for event in market:
            cache.update(event)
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
        self.stop()
        return self.events_processed


_VENUE_FAULT_KEYS = ("plo", "negotiated", "odd_lot", "reject_prob", "reject_seed")

# -- config -----------------------------------------------------------------------------

_MARGIN_CALL = "margin_call"
_MARGIN_OWNER = "margin"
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


@dataclass(slots=True)
class NodeResult:
    """What a run leaves behind; ``summary()`` is JSON-ready."""

    mode: str
    events: int
    orders: list[OrderEvent] = field(default_factory=list)
    fills: list[FillEvent] = field(default_factory=list)
    logs: list[LogEvent] = field(default_factory=list)
    equity_curve: list[tuple[int, Decimal]] = field(default_factory=list)
    account: AccountEvent | None = None
    positions: list[PositionEvent] = field(default_factory=list)
    killed: bool = False
    kill_reason: str = ""
    financing_net: Decimal | None = None
    ledger: list[Any] = field(default_factory=list)
    margin_events: list[MarginEvent] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        final: dict[str, OrderEvent] = {}
        for event in self.orders:
            final[event.client_order_id] = event
        states: dict[str, int] = {}
        for event in final.values():
            states[event.state.value] = states.get(event.state.value, 0) + 1
        out: dict[str, Any] = {
            "mode": self.mode,
            "events": self.events,
            "orders": len(final),
            "order_states": dict(sorted(states.items())),
            "fills": len(self.fills),
            "fees": str(sum((f.fee for f in self.fills), _ZERO)),
            "cash": None if self.account is None else str(self.account.cash),
            "equity": None if self.account is None else str(self.account.equity),
            "positions": {p.instrument: str(p.quantity) for p in self.positions},
            "warnings": sum(1 for log in self.logs if log.level == "warning"),
            "errors": sum(1 for log in self.logs if log.level == "error"),
            "killed": self.killed,
            "kill_reason": self.kill_reason,
        }
        if self.financing_net is not None:
            out["financing_net"] = str(self.financing_net)
            out["margin_events"] = len(self.margin_events)
        return out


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
        if self.mode not in ("backtest", "paper", "live"):
            raise NodeConfigError("mode must be backtest, paper or live")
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
        self.result = NodeResult(self.mode, 0)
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
            {"duration_s", "cancel_on_shutdown", "on_strategy_error", "max_events"},
        )
        self._run_cfg = run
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
                *_VENUE_FAULT_KEYS,
            },
        )
        default_type = "sim" if self.mode == "backtest" else "paper"
        vtype = venue_cfg.get("type", default_type)
        if vtype not in ("sim", "paper", "broker"):
            raise NodeConfigError("venue.type must be sim, paper or broker")
        if self.mode == "live" and vtype != "broker":
            raise NodeConfigError("mode 'live' needs venue.type 'broker'")
        if self.mode == "backtest" and vtype == "broker":
            raise NodeConfigError("a backtest cannot use venue.type 'broker'")
        self._venue_type = vtype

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
        )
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
        from vietquant.lab import LabConfigError, _financing, _margin_policy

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
        from vietquant.lab import LabConfigError, _oms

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
        from vietquant.lab import LabConfigError, _boards, _number
        from vietquant.lab import _int as lab_int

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
            self._broker_cfg = _obj(
                {"provider": cfg.get("provider"), "options": cfg.get("options", {})},
                "venue",
                {"provider", "options"},
                {"provider"},
            )
            _text(self._broker_cfg["provider"], "venue.provider")
            return BrokerVenue(
                None, name=self._broker_cfg["provider"], on_failure=self._broker_failed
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
                queue_unit=_dec(cfg.get("queue_unit", 1), "venue.queue_unit", positive=True),
                consume_liquidity=_bool(
                    cfg.get("consume_liquidity", False), "venue.consume_liquidity"
                ),
                stop_latency_ns=_int(cfg.get("stop_latency_ns", 0), "venue.stop_latency_ns"),
                **self._fault_options(cfg),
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
        bus.subscribe(OrderEvent, result.orders.append, priority=1_000_000)
        bus.subscribe(FillEvent, result.fills.append, priority=1_000_000)
        bus.subscribe(LogEvent, result.logs.append, priority=1_000_000)

    # -- backtest / replay ------------------------------------------------------------

    def _event_stream(self) -> Iterator[Event]:
        if self._injected is not None:
            sources: list[Any] = [self._injected]
        else:
            assert self._replay is not None
            sources = [s() if callable(s) else s for s in self._replay["sources"]]
        stream = merge_events(*sources)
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
        result.killed = rt.risk.killed
        result.kill_reason = rt.risk.kill_reason
        if rt.notifier is not None:
            rt.notifier.flush()
            rt.notifier.close()
        return result

    # -- paper / live -----------------------------------------------------------------

    def _handler_error(self, exc: Exception, sub: Subscription, event: Event) -> None:
        rt = self.runtime
        rt.log("error", f"handler failed on {event.kind}: {type(exc).__name__}: {exc}", "runtime")
        if self._run_cfg.get("on_strategy_error", "kill") == "kill":
            rt.kill_switch(f"handler error: {type(exc).__name__}")

    def _broker_failed(self, message: str) -> None:
        self.runtime.kill_switch(message)
        self.request_stop()

    def request_stop(self) -> None:
        """Ask a running ``run_live`` to shut down gracefully (event-loop thread only)."""
        if self._queue is not None:
            self._queue.put_nowait(_STOP)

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
        rt = self.runtime
        loop = asyncio.get_running_loop()
        clock = rt.clock
        assert isinstance(clock, LiveClock)
        clock.attach(loop)
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self._queue = queue
        handlers_installed: list[int] = []
        if install_signal_handlers:
            try:
                loop.add_signal_handler(signal.SIGINT, self.request_stop)
                handlers_installed.append(signal.SIGINT)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        tasks: list[asyncio.Task[None]] = []
        timer: asyncio.TimerHandle | None = None
        try:
            await self._start_venue()
            rt.start()
            for spec in feeds:
                provider = self._make_provider(spec["provider"], spec["options"])
                self._providers.append(provider)
                tasks.append(asyncio.create_task(self._pump(provider, spec, queue)))
            duration = self._run_cfg.get("duration_s")
            if duration is not None:
                timer = loop.call_later(float(duration), self.request_stop)
            await self._consume(queue, len(tasks))
        finally:
            if timer is not None:
                timer.cancel()
            for sig in handlers_installed:
                loop.remove_signal_handler(sig)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._shutdown()
            self._queue = None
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
        venue = rt.venue
        if isinstance(venue, BrokerVenue):
            broker = self._make_provider(self._broker_cfg["provider"], self._broker_cfg["options"])
            info = broker.info
            if not info.trading:
                raise NodeConfigError(f"provider {info.name!r} does not support trading")
            if self.mode == "paper" and not info.paper_trading:
                raise NodeConfigError(
                    f"provider {info.name!r} sends real orders; use mode 'live' (with --live) "
                    "or a paper-trading provider"
                )
            venue.bind(broker)
            self._providers.append(broker)
        await venue.start()
        if isinstance(venue, BrokerVenue):
            await self._sync_broker(venue.broker)

    async def _sync_broker(self, broker: Broker) -> None:
        rt = self.runtime
        account = await broker.account()
        positions = await broker.positions()
        sync = self._account_cfg.get("sync_from_broker", True)
        if sync:
            if account.currency != rt.accounting.currency:
                raise NodeConfigError(
                    f"broker account currency {account.currency} differs from the configured "
                    f"{rt.accounting.currency}; set account.currency"
                )
            rt.accounting.seed(account.cash, positions)
            rt.log(
                "info",
                f"ledger seeded from broker: cash {account.cash}, {len(positions)} positions",
                "node",
            )
        else:
            for issue in rt.accounting.reconcile_positions(positions):
                rt.log("warning", f"position mismatch at start: {issue}", "node")

    async def _pump(self, provider: Any, spec: dict[str, Any], queue: asyncio.Queue[Any]) -> None:
        try:
            async for event in provider.stream(spec["symbols"], spec["channels"]):
                queue.put_nowait(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            queue.put_nowait(_FeedError(spec["provider"], exc))
            return
        queue.put_nowait(_FEED_DONE)

    async def _consume(self, queue: asyncio.Queue[Any], feeds: int) -> None:
        rt = self.runtime
        remaining = feeds
        while True:
            item = await queue.get()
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
                rt.kill_switch(f"feed {item.provider} failed")
                return
            try:
                rt.process([item])
            except Exception as exc:
                rt.log("error", f"event processing failed: {type(exc).__name__}: {exc}", "node")
                rt.kill_switch(f"processing error: {type(exc).__name__}")
                return

    async def _shutdown(self) -> None:
        rt = self.runtime
        try:
            rt.close_timers()  # no strategy timer may requote while the orders are cancelled
            if self._run_cfg.get("cancel_on_shutdown", True):
                rt.cancel_all()
                for _ in range(200):  # let cancel acknowledgements arrive (<= ~2 s)
                    if not rt.oms.open_orders():
                        break
                    await asyncio.sleep(0.01)
            rt.stop()
        finally:
            await rt.venue.stop()
            if self._recorder is not None:
                self._recorder.close()
            for provider in self._providers:
                if provider is not getattr(rt.venue, "bound_broker", None):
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

__all__ = [
    "NodeConfigError",
    "NodeResult",
    "RulesRegistry",
    "Runtime",
    "TradingNode",
    "UnknownMarket",
    "rules_from_instrument",
]
