"""Order management: client order ids, the order state machine and broker reconciliation.

State machine (``OrderState``)::

    SUBMITTED -> ACCEPTED | REJECTED | PARTIALLY_FILLED | FILLED | CANCELED | EXPIRED
    ACCEPTED  -> PARTIALLY_FILLED | FILLED | CANCELED | EXPIRED | REJECTED
    PARTIALLY_FILLED -> PARTIALLY_FILLED | FILLED | CANCELED | EXPIRED | REJECTED

Conditional orders add the working states EMULATED (held by the venue's emulator), TRIGGERED
(trigger met), RELEASED (sent on as a native order, or released by a parent fill) and
PENDING_UPDATE (an amendment in flight); a working order may move between them freely and
into any terminal state.

(REJECTED after acceptance is a venue refusing to match, for example a leverage or margin
check at fill time; the filled quantity so far stays booked.)

Terminal states (``REJECTED``, ``FILLED``, ``CANCELED``, ``EXPIRED``) accept no new state.
Anything else raises :class:`InvalidTransition`; an exact repeat of what was already applied
(same state and nothing new, or a fill with a ``trade_id`` seen before) is ignored, which makes
replayed or duplicated venue reports harmless.  A working-state report (``ACCEPTED`` and the
other working states) is *superseded* and ignored, without an error, when it arrives after the
order progressed past it: after a fill, after a cancel or expiry, or after a rejection of an
accepted order (order updates and executions travel on separate channels, so an
acknowledgement may trail the first fill).  A report whose venue ``ts_event`` is older than the
newest one applied to the order is stale: its quantity, price and trigger price are out of date
and not applied (its state still goes through the state machine).
:attr:`OrderManager.stale_reports` counts both.  A working report for an order that the venue
rejected before accepting it is a contradiction and still raises.

Fills drive the filled quantity and the PARTIALLY_FILLED / FILLED states.  A venue's own
``OrderEvent`` only records its ``filled`` as ``reported_filled`` (whatever its state); if it
exceeds what fills explain, :meth:`OrderManager.unexplained_fills` lists the order so it can be
reconciled.  A fill with a new trade id that arrives after the order's CANCELED / EXPIRED report,
or after a venue's REJECTED report, is still booked while it fits the order's quantity: venues
send order updates and executions on separate channels, so a fill may trail the cancel, and an
execution the venue reports is a fact the ledger must hold.  The order keeps its terminal state
and ``on_warning`` is told.  Only an order the runtime itself refused before sending it
(:meth:`OrderManager.reject`) never takes a fill.
Client order ids are ``<prefix>-<counter>``: deterministic for a given run, unique per run
through the prefix (the live node includes a run stamp).  :meth:`OrderManager.new_id` skips an id
the manager already tracks, including orders restored from an order journal.

Open orders are indexed apart from finished ones, so :meth:`OrderManager.open_orders` costs
the number of open orders, not of every order of the run.  ``retain`` bounds the finished
orders kept in memory: past it the oldest finished order moves to a second tier of the same
size that only answers late reports (a fill or report for it brings it back), and past that it
is forgotten (a long paper or live session places hundreds of thousands); open orders are always
kept.  :meth:`OrderManager.orders` and ``len()`` count the first tier only.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal

from vietquant.adapters.base import OrderRequest
from vietquant.backtest.boards import OMS_MODES, HedgeBook
from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side
from vietquant.runtime.events import FillEvent, OrderEvent, OrderState

_ZERO = Decimal(0)
_S = OrderState
_TERMINAL_MOVES = frozenset({_S.PARTIALLY_FILLED, _S.FILLED, _S.CANCELED, _S.EXPIRED, _S.REJECTED})
_WORKING = frozenset({_S.ACCEPTED, _S.EMULATED, _S.TRIGGERED, _S.RELEASED, _S.PENDING_UPDATE})
_ALLOWED: dict[OrderState, frozenset[OrderState]] = {
    _S.SUBMITTED: _TERMINAL_MOVES | _WORKING,
    # a working order may move between the working states (a parent releases a child that a
    # trigger then fires; an amendment goes through PENDING_UPDATE and back)
    **{w: _TERMINAL_MOVES | (_WORKING - {w}) for w in _WORKING},
    _S.PARTIALLY_FILLED: _TERMINAL_MOVES | {_S.PENDING_UPDATE},
}
_FILL_STATES = frozenset({_S.PARTIALLY_FILLED, _S.FILLED})


class OmsError(Exception):
    """Base class of order-management errors."""


class InvalidTransition(OmsError, ValueError):
    """An order event or fill that the state machine does not allow."""


@dataclass(frozen=True, slots=True)
class ExtendedOrderRequest(OrderRequest):
    """An :class:`OrderRequest` that also carries the conditional / contingent fields of an
    :class:`~vietquant.backtest.orders.OrderSpec` (trigger, trail, expiry, post-only, reduce-only,
    contingency links).  Plain orders stay plain ``OrderRequest`` objects."""

    spec: OrderSpec | None = None


class UnknownOrder(OmsError, KeyError):
    """An event for a client order id the OMS never created."""

    def __str__(self) -> str:
        return f"unknown client order id {self.args[0]!r}"


@dataclass(slots=True)
class ManagedOrder:
    client_order_id: str
    instrument: str
    side: Side
    quantity: Decimal
    order_type: str
    price: Decimal | None
    time_in_force: str
    strategy_id: str
    ts_created: int
    tags: dict[str, str] = field(default_factory=dict)
    state: OrderState = OrderState.SUBMITTED
    filled: Decimal = _ZERO
    notional: Decimal = _ZERO  # sum of fill price * quantity
    venue_order_id: str = ""
    reason: str = ""
    ts_updated: int = 0
    reported_filled: Decimal = _ZERO
    external: bool = False
    trade_ids: set[str] = field(default_factory=set)
    spec: OrderSpec | None = None
    accepted: bool = False  # the venue took the order at some point (it left SUBMITTED)
    ts_reported: int = 0  # venue ts_event of the newest report applied
    refused_locally: bool = False  # rejected by the runtime before it was sent
    reason_code: str = ""  # OrderEvent.reason_code of the report that ended the order

    @property
    def trigger_price(self) -> Decimal | None:
        return None if self.spec is None else self.spec.trigger_price

    @property
    def remaining(self) -> Decimal:
        return self.quantity - self.filled

    @property
    def is_open(self) -> bool:
        return not self.state.is_terminal

    @property
    def average_price(self) -> Decimal | None:
        return self.notional / self.filled if self.filled else None

    def request(self) -> OrderRequest:
        tags = dict(self.tags)
        if self.spec is not None and self.spec.reduce_only:
            # brokers read reduce-only from the tag (adapters.base.is_reduce_only)
            tags["reduce_only"] = "1"
        if self.spec is not None and self.spec.post_only:
            tags["post_only"] = "1"  # adapters.base.is_post_only
        if self.spec is not None:
            return ExtendedOrderRequest(
                client_order_id=self.client_order_id,
                instrument=self.instrument,
                side=self.side,
                quantity=self.quantity,
                order_type=self.order_type,
                price=self.price,
                time_in_force=self.time_in_force,
                tags=tags,
                spec=self.spec,
            )
        return OrderRequest(
            client_order_id=self.client_order_id,
            instrument=self.instrument,
            side=self.side,
            quantity=self.quantity,
            order_type=self.order_type,
            price=self.price,
            time_in_force=self.time_in_force,
            tags=tags,
        )

    def event(self, ts_event: int, ts_init: int, reason: str = "") -> OrderEvent:
        return OrderEvent(
            ts_event=ts_event,
            ts_init=ts_init,
            client_order_id=self.client_order_id,
            instrument=self.instrument,
            state=self.state,
            side=self.side,
            quantity=self.quantity,
            order_type=self.order_type,
            price=self.price,
            filled=self.filled,
            venue_order_id=self.venue_order_id,
            reason=reason or self.reason,
            trigger_price=self.trigger_price,
            reason_code=self.reason_code,
        )

    def _same_as(self, request: OrderRequest) -> bool:
        return (
            self.instrument == request.instrument
            and self.side is request.side
            and self.quantity == request.quantity
            and self.order_type == request.order_type
            and self.price == request.price
            and self.time_in_force == request.time_in_force
            and self.spec == getattr(request, "spec", None)
        )


@dataclass(frozen=True, slots=True)
class ReconcileReport:
    """Outcome of comparing broker order reports with the local book.

    ``adopted``: broker orders unknown locally (now tracked as ``external``);
    ``advanced``: local orders moved forward to the broker's state;
    ``missing``: local open orders the broker did not report;
    ``mismatches``: human-readable disagreements the OMS could not or should not resolve.
    """

    adopted: tuple[str, ...] = ()
    advanced: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    mismatches: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not (self.adopted or self.advanced or self.missing or self.mismatches)


class OrderManager:
    """Owns every order of a run; the single writer of order state."""

    def __init__(
        self,
        prefix: str = "VQ",
        *,
        oms: str = "netting",
        retain: int | None = None,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        if not prefix or "/" in prefix:
            raise ValueError("order id prefix must be nonempty and contain no '/'")
        if oms not in OMS_MODES:
            raise ValueError(f"oms must be one of {list(OMS_MODES)}")
        if retain is not None and (
            isinstance(retain, bool) or not isinstance(retain, int) or retain < 1
        ):
            raise ValueError("retain must be a positive integer or None")
        self._prefix = prefix
        self._counter = 0
        self._orders: dict[str, ManagedOrder] = {}
        self._open: dict[str, ManagedOrder] = {}
        self._retain = retain
        self._done: deque[str] | None = None if retain is None else deque()
        # finished orders past ``retain``, oldest first: kept only to answer late reports
        self._evicted: dict[str, ManagedOrder] = {}
        self.oms = oms
        self._hedge = HedgeBook() if oms == "hedging" else None
        # called with a text for anomalies the OMS repairs (a fill after a cancel report)
        self.on_warning = on_warning
        self.late_fills = 0
        self.stale_reports = 0

    # -- hedging legs -----------------------------------------------------------------

    @property
    def hedging(self) -> bool:
        """Whether positions are kept as separate long and short legs (``oms="hedging"``)."""
        return self._hedge is not None

    def legs(self, instrument: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` sizes of ``instrument`` built from the fills this OMS applied (only
        under ``oms="hedging"``; a plain buy adds to the long leg, a plain sell to the short leg,
        a reduce-only order closes the matching leg)."""
        if self._hedge is None:
            raise OmsError("legs are only tracked with oms='hedging'")
        return self._hedge.legs(instrument)

    def hedged_instruments(self) -> tuple[str, ...]:
        """Instruments with an open leg."""
        return () if self._hedge is None else self._hedge.symbols()

    # -- creation ---------------------------------------------------------------------

    def reserve_through(self, prefix: str, counter: int) -> None:
        """Never hand out ``<prefix>-<n>`` for ``n <= counter`` (ids an earlier run sent, read
        back from an order journal); another prefix changes nothing."""
        if prefix == self._prefix and counter > self._counter:
            self._counter = counter

    def new_id(self) -> str:
        while True:
            self._counter += 1
            cid = f"{self._prefix}-{self._counter:08d}"
            if cid not in self._orders and cid not in self._evicted:
                return cid

    def create(
        self,
        *,
        instrument: str,
        side: Side,
        quantity: Decimal,
        order_type: str = "market",
        price: Decimal | None = None,
        time_in_force: str = "day",
        strategy_id: str = "",
        ts: int = 0,
        client_order_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        spec: OrderSpec | None = None,
    ) -> tuple[ManagedOrder, bool]:
        """Create a SUBMITTED order; returns ``(order, created)``.

        Idempotent: an existing ``client_order_id`` with identical parameters returns the
        existing order and ``created=False`` (so a retried submit cannot double-send);
        different parameters raise ``ValueError``.
        """
        cid = client_order_id or self.new_id()
        order = ManagedOrder(
            client_order_id=cid,
            instrument=instrument,
            side=side,
            quantity=quantity,
            order_type=order_type,
            price=price,
            time_in_force=time_in_force,
            strategy_id=strategy_id,
            ts_created=ts,
            tags=dict(tags or {}),
            ts_updated=ts,
            spec=None if spec is None or spec.is_default else spec,
        )
        existing = self.find(cid)
        if existing is not None:
            if not existing._same_as(order.request()):
                raise ValueError(f"client order id {cid!r} already used for a different order")
            return existing, False
        self._orders[cid] = order
        self._open[cid] = order
        return order, True

    def restore(self, order: ManagedOrder) -> None:
        """Track an order that a previous run sent (read back from an order journal).  It is
        never sent again: :meth:`create` with its client order id returns it.  An open order
        joins the open orders; a finished one only answers late reports."""
        cid = order.client_order_id
        if self.find(cid) is not None:
            raise ValueError(f"client order id {cid!r} is already tracked")
        if order.state.is_terminal:
            self._evict(order)
        else:
            self._orders[cid] = order
            self._open[cid] = order

    # -- queries ----------------------------------------------------------------------

    def get(self, client_order_id: str) -> ManagedOrder:
        """The order with ``client_order_id``; a finished order of the second tier comes back
        to the first (a late report is about to change it)."""
        order = self._orders.get(client_order_id)
        if order is None:
            order = self._evicted.pop(client_order_id, None)
            if order is None:
                raise UnknownOrder(client_order_id)
            self._orders[client_order_id] = order
            self._finished(client_order_id)
        return order

    def find(self, client_order_id: str) -> ManagedOrder | None:
        order = self._orders.get(client_order_id)
        return self._evicted.get(client_order_id) if order is None else order

    def owner(self, client_order_id: str) -> str | None:
        order = self.find(client_order_id)
        return None if order is None else order.strategy_id

    def orders(self) -> list[ManagedOrder]:
        return list(self._orders.values())

    def open_orders(
        self, instrument: str | None = None, strategy_id: str | None = None
    ) -> list[ManagedOrder]:
        return [
            o
            for o in self._open.values()
            if (instrument is None or o.instrument == instrument)
            and (strategy_id is None or o.strategy_id == strategy_id)
        ]

    def __len__(self) -> int:
        return len(self._orders)

    # -- transitions ------------------------------------------------------------------

    def reject(self, order: ManagedOrder, reason: str, ts: int) -> OrderEvent:
        """Reject locally (risk engine, a venue that raised before sending): the order never
        left the process, so it can never take a fill."""
        self._move(order, _S.REJECTED, ts)
        order.reason = reason
        order.refused_locally = True
        return order.event(ts, ts, reason)

    def on_order_event(self, event: OrderEvent) -> OrderEvent | None:
        """Apply a venue's order report.  Returns the event to publish, or ``None`` if the
        report adds nothing (duplicate, stale or superseded, or a fill-state report that fills
        will confirm)."""
        order = self.get(event.client_order_id)
        if event.venue_order_id and not order.venue_order_id:
            order.venue_order_id = event.venue_order_id
        state = event.state
        order.reported_filled = max(order.reported_filled, event.filled)
        if self._superseded(order, state):
            self.stale_reports += 1
            return None
        if 0 < event.ts_event < order.ts_reported:  # older than a report already applied
            self.stale_reports += 1  # its quantity and prices are out of date
        else:
            order.ts_reported = max(order.ts_reported, event.ts_event)
            if order.is_open and not order.external:  # amendments, parent sizing, OUO reductions
                if event.quantity >= order.filled:
                    order.quantity = event.quantity
                if event.price is not None and order.price is not None:
                    order.price = event.price
                if (
                    event.trigger_price is not None
                    and order.spec is not None
                    and order.spec.trigger_price != event.trigger_price
                ):
                    order.spec = replace(order.spec, trigger_price=event.trigger_price)
        if state in _FILL_STATES:
            if state is _S.FILLED and event.filled > order.quantity:
                raise InvalidTransition(f"{order.client_order_id}: reported fill exceeds quantity")
            return None
        if state is order.state:
            return None  # duplicate report
        if state is _S.SUBMITTED:
            raise InvalidTransition(f"{order.client_order_id}: cannot return to submitted")
        self._move(order, state, event.ts_init)
        order.reason = event.reason or order.reason
        order.reason_code = event.reason_code or order.reason_code
        return order.event(event.ts_event, event.ts_init, event.reason)

    @staticmethod
    def _superseded(order: ManagedOrder, state: OrderState) -> bool:
        """A working-state report for an order that already moved past every working state."""
        current = order.state
        return (
            state in _WORKING
            and state not in _ALLOWED.get(current, frozenset())
            and (
                current in _FILL_STATES
                or current is _S.CANCELED
                or current is _S.EXPIRED
                or (current is _S.REJECTED and order.accepted)
            )
        )

    def on_fill(self, fill: FillEvent) -> OrderEvent | None:
        """Apply one execution; returns the resulting order event, or ``None`` for a
        duplicate ``trade_id``."""
        order = self.get(fill.client_order_id)
        if fill.trade_id and fill.trade_id in order.trade_ids:
            return None
        late = order.state.is_terminal
        if late and not self._late_fill_allowed(order):
            raise InvalidTransition(f"{order.client_order_id}: fill on {order.state.value} order")
        if not fill.quantity > 0:
            raise InvalidTransition(f"{order.client_order_id}: fill quantity must be positive")
        if fill.side is not order.side or fill.instrument != order.instrument:
            raise InvalidTransition(f"{order.client_order_id}: fill does not match the order")
        if fill.quantity > order.remaining:
            raise InvalidTransition(
                f"{order.client_order_id}: fill {fill.quantity} exceeds remaining {order.remaining}"
            )
        if late:
            order.ts_updated = fill.ts_init
            self.late_fills += 1
            if self.on_warning is not None:
                self.on_warning(
                    f"{order.client_order_id}: fill {fill.quantity} (trade {fill.trade_id or '-'}) "
                    f"after the {order.state.value} report was booked; the order stays "
                    f"{order.state.value}"
                )
        else:
            new_state = _S.FILLED if fill.quantity == order.remaining else _S.PARTIALLY_FILLED
            self._move(order, new_state, fill.ts_init)
        order.filled += fill.quantity
        order.notional += fill.quantity * fill.price
        if self._hedge is not None:
            reduce = order.spec is not None and order.spec.reduce_only
            self._hedge.apply(
                order.instrument,
                fill.side,
                fill.quantity,
                fill.price,
                Decimal(1),
                reduce_only=reduce,
            )
        if fill.trade_id:
            order.trade_ids.add(fill.trade_id)
        return order.event(fill.ts_event, fill.ts_init)

    @staticmethod
    def _late_fill_allowed(order: ManagedOrder) -> bool:
        """Whether a fill may still be booked on a finished order: canceled and expired orders
        always, a rejected one unless the runtime refused it before sending (the venue's own
        rejection does not undo an execution it reports)."""
        state = order.state
        return (
            state is _S.CANCELED
            or state is _S.EXPIRED
            or (state is _S.REJECTED and not order.refused_locally)
        )

    def _move(self, order: ManagedOrder, state: OrderState, ts: int) -> None:
        if state not in _ALLOWED.get(order.state, frozenset()):
            raise InvalidTransition(
                f"{order.client_order_id}: {order.state.value} -> {state.value} is not allowed"
            )
        if order.state is not _S.SUBMITTED:
            order.accepted = True
        order.state = state
        order.ts_updated = ts
        if state.is_terminal:
            self._finished(order.client_order_id)

    def _finished(self, cid: str) -> None:
        """``cid`` reached a terminal state: drop it from the open index and, past ``retain``,
        move the oldest finished order to the second tier."""
        self._open.pop(cid, None)
        done = self._done
        if done is not None:
            done.append(cid)
            while len(done) > self._retain:  # type: ignore[operator]
                old = self._orders.pop(done.popleft(), None)
                if old is not None:
                    self._evict(old)

    def _evict(self, order: ManagedOrder) -> None:
        evicted = self._evicted
        evicted[order.client_order_id] = order
        if self._retain is not None:
            while len(evicted) > self._retain:
                del evicted[next(iter(evicted))]

    # -- reconciliation ---------------------------------------------------------------

    def unexplained_fills(self) -> list[ManagedOrder]:
        """Orders whose venue-reported fill quantity exceeds the fills received."""
        return [o for o in self._orders.values() if o.reported_filled > o.filled]

    def reconcile(self, reports: Iterable[OrderEvent], *, ts: int = 0) -> ReconcileReport:
        """Align local orders with a broker's snapshot of its orders.

        Unknown broker orders are adopted as ``external`` (tracked, never re-sent).  A local
        order behind the broker is advanced along the legal transitions.  A broker report
        that is *behind* the local state is stale and ignored.  Disagreements that cannot be
        merged (terminal local state vs a different broker state, fill quantity differences)
        are reported, never silently overwritten; position differences are for
        ``Accounting.reconcile_positions``.
        """
        adopted: list[str] = []
        advanced: list[str] = []
        mismatches: list[str] = []
        seen: set[str] = set()
        for report in reports:
            cid = report.client_order_id
            seen.add(cid)
            order = self.find(cid)
            if order is None:
                order = ManagedOrder(
                    client_order_id=cid,
                    instrument=report.instrument,
                    side=report.side,
                    quantity=report.quantity,
                    order_type=report.order_type,
                    price=report.price,
                    time_in_force="gtc",
                    strategy_id="",
                    ts_created=ts or report.ts_init,
                    state=report.state,
                    filled=report.filled,
                    notional=(report.price or _ZERO) * report.filled,
                    venue_order_id=report.venue_order_id,
                    reason=report.reason,
                    ts_updated=ts or report.ts_init,
                    reported_filled=report.filled,
                    external=True,
                    accepted=True,
                )
                self._orders[cid] = order
                if order.is_open:
                    self._open[cid] = order
                else:
                    self._finished(cid)
                adopted.append(cid)
                continue
            if report.filled != order.filled:
                mismatches.append(
                    f"{cid}: broker filled {report.filled}, local filled {order.filled}"
                )
                order.reported_filled = max(order.reported_filled, report.filled)
            if report.state is order.state:
                continue
            if report.state in _ALLOWED.get(order.state, frozenset()) and (
                report.state not in _FILL_STATES or report.filled >= order.filled
            ):
                self._move(order, report.state, ts or report.ts_init)
                order.reason = report.reason or order.reason
                if report.venue_order_id and not order.venue_order_id:
                    order.venue_order_id = report.venue_order_id
                advanced.append(cid)
            elif order.state.is_terminal:
                mismatches.append(f"{cid}: local {order.state.value}, broker {report.state.value}")
        missing = tuple(
            o.client_order_id for o in self.open_orders() if o.client_order_id not in seen
        )
        return ReconcileReport(tuple(adopted), tuple(advanced), missing, tuple(mismatches))
