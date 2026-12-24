"""Flatten and reconcile operations of the :class:`~vietquant.runtime.kernel.Runtime`: the
plan and orders that close positions on a kill, the adoption of what a reconciliation finds at
a broker, the orders a previous run left behind (:meth:`RuntimeRecovery.attach_journal`) and a
ledger seeded from a broker's positions (:meth:`RuntimeRecovery.seed_ledger`).
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import replace
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import (
    Side,
)
from vietquant.runtime.events import (
    FillEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
)
from vietquant.runtime.killswitch import (
    Code,
)
from vietquant.runtime.oms import ManagedOrder
from vietquant.runtime.reconcile import (
    Kind,
    LocalOrder,
    LocalView,
    Mismatch,
    Outcome,
)
from vietquant.runtime.risk import CAP_SHARE

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.runtime.accounting import Accounting
    from vietquant.runtime.bus import Bus
    from vietquant.runtime.cache import Cache
    from vietquant.runtime.clock import Clock
    from vietquant.runtime.oms import OrderManager
    from vietquant.runtime.orderjournal import JournalOrder, OrderJournal
    from vietquant.runtime.reconcile import Reconciler
    from vietquant.runtime.risk import RiskEngine
    from vietquant.runtime.venues import BrokerVenue

_ZERO = Decimal(0)
_KILL_OWNER = "killswitch"
_RECONCILE_OWNER = "reconcile"
ADOPTED_PREFIX = "EXT-"  # client order id given to a venue order that has none of ours
RECOVERED_OWNER = "recovered"  # strategy id of an order a previous run sent (order journal)
# The journal hears an applied report right after the cache, before any strategy.
_JOURNAL_PRIORITY = -999_999
# ``_seed_ns`` while a seed is still to come: every fill and every order precede it.
_SEED_EXPECTED = 2**63 - 1


class RuntimeRecovery:
    """Flatten and reconcile methods of :class:`~vietquant.runtime.kernel.Runtime`."""

    # what they use of the runtime
    accounting: Accounting
    bus: Bus
    cache: Cache
    clock: Clock
    oms: OrderManager
    reconciler: Reconciler | None
    risk: RiskEngine
    venue: Any
    if TYPE_CHECKING:

        def _mark_before_fill(self, instrument: str, price: Decimal) -> None: ...

        def _reject(self, order: Any, reason: str, *, source: str) -> None: ...

        def kill_switch(self, reason: str = "manual", code: str = Code.MANUAL) -> None: ...

        def log(
            self,
            level: str,
            message: str,
            source: str = "runtime",
            data: Mapping[str, str] | None = None,
        ) -> None: ...

        def rules(self, instrument: str) -> MarketRules: ...

    #: The instant just before the broker positions the ledger was seeded from were requested
    #: (:meth:`seed_ledger`); ``_SEED_EXPECTED`` after :meth:`expect_seed`; ``None`` when the
    #: ledger is not seeded from a broker.
    _seed_ns: int | None = None
    #: ``(venue, instrument)`` position drifts already reported while a send on the instrument
    #: was still being resolved (:meth:`reconcile`).
    _drift_noted: frozenset[tuple[str, str]] = frozenset()

    # -- ledger seeded from a broker --------------------------------------------------

    def expect_seed(self) -> None:
        """Announce :meth:`seed_ledger`.  Until it runs, a fill updates its order and the order
        journal but not the ledger: the broker positions the seed reads already hold it (a node
        that seeds from its brokers calls this before the brokers start)."""
        if self._seed_ns is not None:
            raise RuntimeError("the ledger is already seeded or expects a seed")
        self._seed_ns = _SEED_EXPECTED

    def seed_ledger(self, cash: Decimal, positions: Iterable[PositionEvent], as_of_ns: int) -> None:
        """Start the ledger from a broker's ``cash`` and ``positions``
        (:meth:`~vietquant.runtime.accounting.Accounting.seed`); ``as_of_ns`` is the instant
        just before the positions were requested.

        The positions hold every execution up to that instant, so a fill of an order created at
        or before ``as_of_ns`` and stamped (``ts_event``) at or before it updates the order and
        the journal but is not booked again; a reconciliation pass is requested.  Later fills
        are booked.  This assumes the broker stamps an execution with its time on the node's
        UTC clock; a skew shows up as a position difference that reconciliation reports."""
        self.accounting.seed(cash, positions)
        self._seed_ns = as_of_ns

    def _held_by_seed(self, fill: FillEvent) -> bool:
        """Whether the broker positions the ledger was (or is about to be) seeded from already
        hold ``fill``; if so it is logged and a reconciliation pass is requested."""
        seed = self._seed_ns
        assert seed is not None
        if fill.ts_event > seed:
            return False
        order = self.oms.find(fill.client_order_id)
        if order is None or order.ts_created > seed:
            return False
        why = (
            "arrived before the ledger was seeded from the broker's positions"
            if seed == _SEED_EXPECTED
            else "is stamped at or before the broker position snapshot the ledger was seeded from"
        )
        self.log(
            "warning",
            f"fill {fill.trade_id} of {fill.client_order_id} ({fill.side.value} {fill.quantity} "
            f"{fill.instrument} @ {fill.price}) {why}: the order and the journal are updated, "
            "the ledger is not (the seeded position holds it)",
            "runtime",
            {"client_order_id": fill.client_order_id, "instrument": fill.instrument},
        )
        rec = self.reconciler
        if rec is not None:
            rec.request()
        return True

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
                piece = min(found) * CAP_SHARE / (price * multiplier)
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
        """Send one IOC market order tagged reduce-only that bypasses the risk engine; returns
        its client order id.  It can only shrink exposure where the broker enforces reduce-only
        (``ProviderInfo.reduce_only``); the node refuses to flatten through a broker that does
        not."""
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

    # -- order journal ----------------------------------------------------------------

    def attach_journal(self, journal: OrderJournal, venue: BrokerVenue) -> tuple[str, ...]:
        """Bind ``venue``'s order journal (:mod:`vietquant.runtime.orderjournal`).  The orders
        a previous run left unresolved or open come back into the OMS under the owner
        ``recovered`` and are never sent again; finished ones answer late fills and repeated
        executions; every order report and fill the OMS applies to a journaled order is
        written from now on.  The OMS never hands out an id the journal holds or retired.  Call it
        before the venue starts.  Returns the client order ids whose send is still unresolved
        (the venue holds new exposure on their instruments and asks the broker about them when
        it starts); instruments on hold stay on hold (:meth:`reconcile`)."""
        oms = self.oms
        for prefix, counter in journal.id_marks.items():
            oms.reserve_through(prefix, counter)
        # a multi-broker venue routes a cancel to the broker that took the order
        adopt = getattr(self.venue, "adopt", None)
        for entry in journal.orders():
            oms.restore(_recovered(entry))
            if adopt is not None and not entry.state.is_terminal:
                adopt(entry.client_order_id, entry.instrument)
        unresolved = venue.use_journal(journal)
        log = self.log
        journal.on_error = lambda text: log("error", text, "journal")
        self.bus.subscribe((OrderEvent, FillEvent), journal.record, priority=_JOURNAL_PRIORITY)
        return unresolved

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
        being resolved (``BrokerVenue.unknown_outcome``): do not infer a cancellation or
        synthesize a fill from the same snapshot. Position limits remain in force.  A position
        drift on an instrument with such a send waits while the venue may still learn its
        outcome (the send is in transit or its status queries are running): it is logged once,
        and the policy applies once the queries gave up (``BrokerVenue.unresolved``) or the
        send resolved and the drift remains.

        An instrument the venue holds (an execution it could not book, a refusal the venue
        contradicted) is confirmed by this snapshot only when ``positions`` lists it, its
        quantity matches the ledger after the policy ran, and no send on it is pending; two
        such snapshots in a row end the hold, and after the first one another check is
        requested.  A snapshot that leaves the instrument out, or has no ``positions``, proves
        nothing: the count starts again.  ``Outcome.held`` lists the instruments still on hold."""
        rec = self.reconciler
        if rec is None:
            raise RuntimeError("reconciliation is not configured (reconcile.enabled)")
        inside = scope or (lambda _instrument: True)
        if orders is not None:
            orders = [o for o in orders if inside(o.instrument)]
        if positions is not None:
            positions = [p for p in positions if inside(p.instrument)]
        sends = [o for o in map(self.oms.find, pending) if o is not None]
        gave_up = {cid for v in _broker_venues(self.venue, venue) for cid in v.unresolved}
        settling = {o.instrument for o in sends if o.client_order_id not in gave_up}
        view = self._local_view(inside, pending)
        outcome = rec.check(venue, self.clock.now_ns, view, orders, positions)
        noted = {key for key in self._drift_noted if key[0] != venue}
        for mismatch in outcome.mismatches:
            if mismatch.kind is Kind.POSITION_DRIFT and mismatch.instrument in settling:
                key = (venue, mismatch.instrument)
                if key not in self._drift_noted:
                    self.log(
                        "warning",
                        f"reconcile {mismatch.kind.value}: {mismatch.detail}; a send on "
                        f"{mismatch.instrument} is still being resolved, so the "
                        f"{mismatch.action} policy waits until the broker answers or its status "
                        "queries give up",
                        "reconcile",
                        {
                            "kind": mismatch.kind.value,
                            "venue": venue,
                            "action": "deferred",
                            "instrument": mismatch.instrument,
                        },
                    )
                noted.add(key)
                continue
            self._apply_mismatch(mismatch, orders or ())
        self._drift_noted = frozenset(noted)
        held = self._confirm_holds(venue, positions, inside, {o.instrument for o in sends})
        if pending or held:
            outcome = replace(outcome, unresolved=tuple(sorted(pending)), held=held)
        return outcome

    def _confirm_holds(
        self,
        venue: str,
        positions: Sequence[PositionEvent] | None,
        inside: Callable[[str], bool],
        waiting: Collection[str],
    ) -> tuple[str, ...]:
        """Show the broker venues named ``venue`` this snapshot of their held instruments;
        returns the instruments still on hold.  Without ``positions`` nothing agrees, so a run of
        agreeing snapshots never spans a snapshot that could not show the instrument."""
        rec = self.reconciler
        assert rec is not None
        cfg = rec.config
        reported: dict[str, Decimal] = (
            {} if positions is None else {p.instrument: p.quantity for p in positions}
        )
        ledger = self.accounting
        held: list[str] = []
        for broker_venue in _broker_venues(self.venue, venue):
            for instrument in broker_venue.holds:
                if not inside(instrument):
                    continue
                there = reported.get(instrument)
                tolerance = cfg.tolerance_by_instrument.get(instrument, cfg.position_tolerance)
                agrees = (
                    there is not None
                    and instrument not in waiting
                    and abs(there - ledger.quantity(instrument)) <= tolerance
                )
                if broker_venue.confirm_hold(instrument, agrees):
                    continue
                if agrees:
                    rec.request()  # a second snapshot, read after this one
                held.append(instrument)
        return tuple(sorted(held))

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
        """Track an order found at the venue that the OMS never created (by client order id or
        venue order id) as ``external``: never re-sent.  A later kill cancels it with the rest,
        and so does a stop with ``run.cancel_on_shutdown`` when it has a client order id.  One
        adopted while the kill switch is armed is not cancelled by the kill switch (neither now
        nor on a later report of it) and is logged once at ``warning``: the killed node did not
        place it, so the operator decides.  The node's own sends never come here: the OMS knows
        them, and the listing of one whose outcome was lost confirms it
        (``BrokerVenue.confirm_open_orders``), after which a killed node cancels it like any
        order reported working."""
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
        if self.risk.killed:
            vid = report.venue_order_id
            name = f"venue order {vid}" if vid else f"order {report.client_order_id}"
            self.log(
                "warning",
                f"{mismatch.venue} lists {name} on {report.instrument} ({report.side.value} "
                f"{report.quantity} @ {report.price}) that the OMS never created: the killed node "
                "did not place it and the kill switch does not cancel it; check it at the broker",
                "reconcile",
                {
                    "venue": mismatch.venue,
                    "venue_order_id": vid,
                    "client_order_id": report.client_order_id,
                    "instrument": report.instrument,
                    "state": "adopted_while_killed",
                },
            )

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
        self._mark_before_fill(mismatch.instrument, price)
        for event in self.accounting.apply_fill(fill):
            self.bus.publish(event)


def _broker_venues(venue: Any, name: str) -> list[BrokerVenue]:
    """The broker venues called ``name`` behind the runtime's venue (one, or a multi-broker
    venue's)."""
    found = getattr(venue, "broker_venues", (venue,))
    return [v for v in found if getattr(v, "name", None) == name and hasattr(v, "confirm_hold")]


def _recovered(entry: JournalOrder) -> ManagedOrder:
    """The OMS order of a journaled one (its strategy is gone: the owner is ``recovered``)."""
    reduce_only = entry.reduce_only
    return ManagedOrder(
        client_order_id=entry.client_order_id,
        instrument=entry.instrument,
        side=entry.side,
        quantity=entry.quantity,
        order_type=entry.order_type,
        price=entry.price,
        time_in_force=entry.time_in_force,
        strategy_id=RECOVERED_OWNER,
        ts_created=entry.ts,
        state=entry.state,
        filled=entry.filled,
        notional=entry.notional,
        venue_order_id=entry.venue_order_id,
        reason=entry.reason,
        ts_updated=entry.ts,
        trade_ids=set(entry.trade_ids),
        spec=OrderSpec(reduce_only=True) if reduce_only else None,
        accepted=entry.accepted,
    )


__all__ = ["RECOVERED_OWNER", "RuntimeRecovery"]
