"""Flatten and reconcile operations of the :class:`~vietquant.runtime.kernel.Runtime`: the
plan and orders that close positions on a kill, and the adoption of what a reconciliation
finds at a broker.
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from dataclasses import replace
from decimal import Decimal
from typing import Any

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
from vietquant.runtime.reconcile import (
    Kind,
    LocalOrder,
    LocalView,
    Mismatch,
    Outcome,
)

_ZERO = Decimal(0)
_KILL_OWNER = "killswitch"
# A flatten piece is worth at most this share of the smallest per-order cap: IOC market orders
# are priced with slippage, which a broker's own notional check counts.
_FLATTEN_CAP_SHARE = Decimal("0.9")
_RECONCILE_OWNER = "reconcile"
ADOPTED_PREFIX = "EXT-"  # client order id given to a venue order that has none of ours


class RuntimeRecovery:
    """Flatten and reconcile methods of :class:`~vietquant.runtime.kernel.Runtime`."""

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


__all__ = ["RuntimeRecovery"]
