"""Order entry and bookkeeping of a run: submit, amend, cancel, link, ticket history."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import replace
from decimal import ROUND_FLOOR, Decimal

from vietquant.backtest import orders as ord_
from vietquant.backtest.boards import (
    SPECIAL_TYPES,
    rejected,
)
from vietquant.backtest.orders import (
    CONDITIONAL_TYPES,
    PLAIN_TYPES,
    BarOrder,
    BasketLink,
    Cancel,
    OrderSpec,
    Reduce,
    Release,
)
from vietquant.backtest.simstate import RunState, Ticket
from vietquant.backtest.venue import SymbolClock
from vietquant.core.domain import (
    Contingency,
    ContingencyKind,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from vietquant.data.sessions import next_trade_date_span
from vietquant.markets.base import MarketRules

_ZERO = Decimal(0)
_NO_SPEC = OrderSpec()


class OrderEntry(RunState):
    """The order channel of a run (the strategy context's ``OrderSink``) and ticket bookkeeping."""

    def _ready_ts(self, symbol: str) -> int:
        """The timestamp after which an order of ``symbol`` sent (or changed) now may fill: now,
        except for a symbol with daily (or coarser) bars in a run with intraday bars.  Its bars
        fill only orders sent before they began (``vietquant.data.sessions.daily_bar_starts``),
        so the order waits for the first bar that began at or after it."""
        ts = self._ts
        daily = self._daily_bars.get(symbol)
        if daily is None:
            return ts
        j = bisect_left(daily.began, ts)
        if j == len(daily.began):  # no bar begins after the order: it never fills
            return max(ts, daily.stamps[-1])
        return max(ts, daily.stamps[j] - 1)

    def _daily_day_end(self, symbol: str) -> int | None:
        """When a DAY order of daily symbol ``symbol`` sent now ends.  It is for the first trade
        date that opens at or after now and ends with that date's bar, or at that date's close
        when the symbol has none (a halt), as on daily bars; without a calendar it ends with the
        first bar that began at or after it."""
        daily = self._daily_bars[symbol]
        ts = self._ts
        j = bisect_left(daily.began, ts)
        bar = daily.stamps[j] if j < len(daily.stamps) else None
        found = (
            None
            if daily.calendar is None
            else next_trade_date_span(daily.calendar, ts, by="opening")
        )
        if found is None:
            return bar
        _, opening, close = found
        return bar if bar is not None and daily.began[j] == opening else close

    # -- OrderSink -----------------------------------------------------------------

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
        spec: OrderSpec | None = None,
    ) -> int:
        if limit_price is not None and order_type in (OrderType.MARKET, OrderType.LIMIT):
            order_type = OrderType.LIMIT
        spec = spec or _NO_SPEC
        trigger = spec.trigger_price
        reason, emulated = "", False
        clock = self._clocks.get(symbol)
        rules = None if clock is None else clock.rules
        if rules is not None:
            if trigger is not None and order_type in ord_.STOP_TYPES:
                trigger = self._stop_trigger(symbol, side, trigger, clock, spec.contingency)
            quantity, limit_price, trigger, reason = self._conform(
                rules, side, quantity, limit_price, trigger, order_type
            )
            if not reason:
                reason, emulated = self._venue_type(rules, order_type, spec)
        if not reason and (order_type in SPECIAL_TYPES or self._boards.active):
            reason = self._boards.entry_issue(order_type, quantity, rules)
        if not reason and spec.basket is not None:
            reason = self._basket_issue(order_type, spec)
        order = Order(
            self._next_id,
            symbol,
            side,
            quantity,
            order_type,
            limit_price,
            tif,
            self._ts,
            tag,
            trigger,
            spec.trail,
            spec.post_only,
            spec.reduce_only,
            spec.expire_ts_ns,
            spec.contingency,
        )
        if not reason and self._config.reject_prob:
            if rejected(self._config.reject_prob, self._config.reject_seed, order.id, self._ts):
                reason = "rejected by the venue (reject_prob)"
        self._prio += 1
        ticket = Ticket(
            order,
            quantity,
            prio=self._prio,
            ready_ts=(ready := self._ready_ts(symbol)),
            trail_since=ready + 1,
            nominal=quantity,
            basket=spec.basket,
        )
        if order.tif is TimeInForce.DAY and symbol in self._daily_bars:
            ticket.day_end = self._daily_day_end(symbol)
        ticket.history.append((self._ts, OrderStatus.SUBMITTED, "", _ZERO))
        self._tickets[order.id] = ticket
        self._next_id += 1
        if spec.basket is not None:
            self._join_basket(order.id, spec.basket)
        if reason:
            ticket.status, ticket.reason = OrderStatus.REJECTED, reason
            ticket.history.append((self._ts, OrderStatus.REJECTED, reason, _ZERO))
            return order.id

        self._pending[order.id] = ticket
        c = order.contingency
        if (
            order_type in CONDITIONAL_TYPES
            or order_type is OrderType.MTL
            or order.post_only
            or order.reduce_only
            or spec.wait_bars
            or (c is not None and c.parent_id is not None)
        ):
            ticket.bo = BarOrder(order, emulated, wait_bars=spec.wait_bars)
        if emulated:
            assert rules is not None
            self._log(
                ticket,
                OrderStatus.EMULATED,
                f"held client-side: {rules.id} has no native {order_type.value} order",
            )
        if tif is TimeInForce.GTD:
            self._gtd.add(order.id)
        if c is not None:
            self._linked = True
            self._contingency.register(order.id, c)
            if c.parent_id is not None:
                self._hold(ticket, c.parent_id)
        if order_type in ord_.TRAILING_TYPES:
            self._trailing[order.id] = ticket
            if not ticket.held:
                last = self._data.last_bar(symbol, self._ts)
                assert ticket.bo is not None
                ord_.init_trail(
                    order,
                    ticket.bo.cond,
                    self._priced(self._instruments[symbol], clock),
                    None if last is None else last.close,
                )
        return order.id

    def _hold(self, ticket: Ticket, parent_id: int | str) -> None:
        """Make a contingent child wait for its parent (or end it if the parent already ended)."""
        parent = self._tickets.get(parent_id) if isinstance(parent_id, int) else None
        if parent is None:
            self._finish(ticket, OrderStatus.REJECTED, f"unknown parent order {parent_id}")
            return
        if parent.status.is_terminal:
            filled = parent.order.quantity - parent.remaining
            if filled > 0:
                self._apply(self._contingency.on_terminal(parent.order.id, "ended", filled))
            else:
                self._finish(
                    ticket,
                    OrderStatus.CANCELLED,
                    f"parent {parent_id} {parent.status.value} before any fill",
                )
            return
        ticket.held = True
        self._log(ticket, OrderStatus.HELD, f"waiting for parent {parent_id} to fill")

    def _venue_type(self, rules: MarketRules, kind: OrderType, spec: OrderSpec) -> tuple[str, bool]:
        """``(reject reason, emulated)`` for an order type the venue may not list."""
        name = spec.venue_type or ord_.venue_name(kind)
        if name is None:
            return "", False
        conditional = kind in CONDITIONAL_TYPES
        reason = rules.check_order_type(
            name, emulate=conditional and self._config.emulate_conditional
        )
        if reason:
            return reason, False
        return "", conditional and not rules.supports_order_type(name)

    def _stop_trigger(
        self,
        symbol: str,
        side: Side,
        raw: Decimal,
        clock: SymbolClock | None,
        link: Contingency | None = None,
    ) -> Decimal:
        """A stop's trigger on the venue's tick ladder, not rounded onto the last price or the
        limit of the entry it waits for (:func:`~vietquant.backtest.orders.stop_level`)."""
        if self._config.rounding == "reject":
            return raw
        last = self._data.last_bar(symbol, self._ts)
        parent_id = None if link is None else link.parent_id
        parent = self._tickets.get(parent_id) if isinstance(parent_id, int) else None
        return ord_.stop_level(
            side,
            raw,
            self._priced(self._instruments[symbol], clock),
            None if last is None else last.close,
            None if parent is None else parent.order.limit_price,
        )

    def _conform(
        self,
        rules: MarketRules,
        side: Side,
        quantity: Decimal,
        limit: Decimal | None,
        trigger: Decimal | None = None,
        kind: OrderType = OrderType.MARKET,
    ) -> tuple[Decimal, Decimal | None, Decimal | None, str]:
        """Round quantity down to lots and snap limit and trigger to the ladder
        (``rounding="round"``).  A negotiated order keeps single-share sizes and snaps its agreed
        price to the negotiated step instead of the board's ladder."""
        if self._config.rounding == "reject":
            return quantity, limit, trigger, ""
        lot = rules.lot_size
        if kind is OrderType.NEGOTIATED and self._boards.boards.negotiated is not None:
            if limit is not None:
                limit = self._boards.snap_negotiated(limit)
                if limit <= 0:
                    return quantity, limit, trigger, "price rounds to zero on the negotiated step"
            return quantity, limit, trigger, ""
        if quantity >= lot:  # board lots: round down; odd lots (below one lot) pass if allowed
            quantity = (quantity / lot).to_integral_value(rounding=ROUND_FLOOR) * lot
        elif not rules.odd_lot_allowed:
            return quantity, limit, trigger, f"quantity {quantity} is below one lot ({lot})"
        if limit is not None:
            snapped = rules.ticks.round(limit, side)
            if snapped <= 0:
                return (
                    quantity,
                    limit,
                    trigger,
                    f"limit price {limit} rounds to zero on the tick ladder",
                )
            limit = snapped
        if trigger is not None:
            snapped = rules.ticks.round(trigger, side)
            if snapped <= 0:
                return (
                    quantity,
                    limit,
                    trigger,
                    f"trigger price {trigger} rounds to zero on the tick ladder",
                )
            trigger = snapped
        return quantity, limit, trigger, ""

    def cancel(self, order_id: int) -> bool:
        ticket = self._pending.get(order_id)
        if ticket is None:
            return False
        self._finish(ticket, OrderStatus.CANCELLED, "cancelled by strategy")
        return True

    def link(self, kind: ContingencyKind, order_ids: tuple[int, ...]) -> str:
        """Make open orders an OCO / OUO group; returns the group id."""
        tickets = []
        for order_id in order_ids:
            ticket = self._pending.get(order_id)
            if ticket is None:
                raise ValueError(f"order {order_id} is not open")
            tickets.append(ticket)
        self._groups += 1
        group = f"G{self._groups}"
        self._contingency.link(kind, list(order_ids), group)
        self._linked = True
        for ticket in tickets:
            c = ticket.order.contingency
            parent = None if c is None else c.parent_id
            release = "on_fill" if c is None else c.release
            self._set_order(
                ticket,
                replace(ticket.order, contingency=Contingency(kind, group, parent, release)),
            )
            self._log(ticket, ticket.status, f"linked into {kind.value} group {group}", False)
        return group

    def modify(
        self,
        order_id: int,
        *,
        limit_price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> bool:
        """Amend an open order.  The venue's lot and tick conformity applies immediately and its
        band / cap check runs again at the next bar; the order loses its queue priority (it runs
        after every order already working) and is next eligible at the next bar."""
        ticket = self._pending.get(order_id)
        if ticket is None:
            return False
        order = ticket.order
        bo = ticket.bo
        work = bo.work if bo is not None else None

        def refuse(why: str) -> bool:
            self._log(ticket, ticket.status, f"modify rejected: {why}", False)
            return False

        if limit_price is not None and not (
            order.type in (OrderType.LIMIT, OrderType.STOP_LIMIT, OrderType.LIT)
            or (work is not None and work.limit_price is not None)
        ):
            return refuse(f"a {order.type.value} order has no limit price")
        if trigger_price is not None:
            if order.type not in ord_.STOP_TYPES | ord_.TOUCH_TYPES:
                return refuse(f"a {order.type.value} order has no trigger price")
            if bo is not None and bo.triggered:
                return refuse("the order is already triggered")
        filled = order.quantity - ticket.remaining
        new_quantity = order.quantity if quantity is None else quantity
        if new_quantity <= filled:
            return refuse(f"quantity {new_quantity} does not exceed the filled quantity {filled}")
        new_limit = order.limit_price if limit_price is None else limit_price
        new_trigger = order.trigger_price if trigger_price is None else trigger_price
        clock = self._clocks.get(order.symbol)
        rules = None if clock is None else clock.rules
        if rules is not None:
            if trigger_price is not None and order.type in ord_.STOP_TYPES:
                new_trigger = self._stop_trigger(order.symbol, order.side, trigger_price, clock)
            new_quantity, new_limit, new_trigger, why = self._conform(
                rules, order.side, new_quantity, new_limit, new_trigger
            )
            if why:
                return refuse(why)
        try:
            amended = replace(
                order, quantity=new_quantity, limit_price=new_limit, trigger_price=new_trigger
            )
        except ValueError as exc:
            return refuse(str(exc))
        if new_quantity != order.quantity and self._acct is not None and self._acct.rooms:
            why = self._acct.amend_room(order.id, order.symbol, new_quantity)
            if why:
                return refuse(why)
        parts = []
        if new_quantity != order.quantity:
            parts.append(f"quantity {order.quantity} -> {new_quantity}")
        if new_limit != order.limit_price:
            parts.append(f"limit {order.limit_price} -> {new_limit}")
        if new_trigger != order.trigger_price:
            parts.append(f"trigger {order.trigger_price} -> {new_trigger}")
        if work is not None and work.limit_price is not None and limit_price is not None:
            assert bo is not None
            bo.work = replace(work, quantity=new_quantity, limit_price=new_limit)
            parts.append(f"working limit -> {new_limit}")
        elif work is not None and quantity is not None:
            assert bo is not None
            bo.work = replace(work, quantity=new_quantity)
        ticket.remaining = new_quantity - filled
        ticket.nominal = new_quantity
        self._set_order(ticket, amended)
        self._prio += 1
        ticket.prio = self._prio
        ticket.ready_ts = max(ticket.ready_ts, self._ready_ts(ticket.order.symbol))
        ticket.checked = False
        self._log(
            ticket,
            ticket.status,
            "modified: " + (", ".join(parts) or "no change") + "; queue priority lost",
            False,
        )
        return True

    def open_orders(self, symbol: str | None) -> tuple[Order, ...]:
        return tuple(
            t.order for t in self._pending.values() if symbol is None or t.order.symbol == symbol
        )

    def working_quantity(self, symbol: str) -> Decimal:
        """Signed remaining quantity of resting plain entry orders (market, limit and auction
        orders that are neither reduce-only, contingent nor engine-generated)."""
        total = _ZERO
        for t in self._pending.values():
            o = t.order
            if (
                o.symbol == symbol
                and o.type in PLAIN_TYPES
                and not o.reduce_only
                and o.contingency is None
                and o.tag not in ("margin_call", "roll")
            ):
                total += o.side.sign * t.remaining
        return total

    # -- order bookkeeping ---------------------------------------------------------

    def _set_order(self, ticket: Ticket, order: Order) -> None:
        ticket.order = order
        if ticket.bo is not None:
            ticket.bo.order = order

    def _log(
        self,
        ticket: Ticket,
        status: OrderStatus,
        reason: str = "",
        set_status: bool = True,
        at: int | None = None,
    ) -> None:
        """Append a transition to the order's history (and make it the status if asked)."""
        filled = ticket.order.quantity - ticket.remaining
        ticket.history.append((self._ts if at is None else at, status, reason, filled))
        if set_status:
            ticket.status = status

    def _notes(self, ticket: Ticket, notes: tuple[ord_.Note, ...]) -> None:
        for status, reason in notes:
            self._log(ticket, status, reason, status is not OrderStatus.ACCEPTED)

    def _apply(self, actions: list, reference: Decimal | None = None) -> None:
        """Carry out the cancels, reductions and releases the contingency manager asked for."""
        for action in actions:
            ticket = self._pending.get(action.id)
            if ticket is None:
                continue
            if isinstance(action, Cancel):
                self._finish(ticket, OrderStatus.CANCELLED, action.reason)
            elif isinstance(action, Reduce):
                self._reduce(ticket, action)
            elif isinstance(action, Release):
                self._release(ticket, action, reference)

    def _resize(self, ticket: Ticket, total: Decimal) -> None:
        filled = ticket.order.quantity - ticket.remaining
        self._set_order(ticket, replace(ticket.order, quantity=total))
        ticket.remaining = total - filled

    def _reduce(self, ticket: Ticket, action: Reduce) -> None:
        if action.by >= ticket.remaining:
            self._finish(ticket, OrderStatus.CANCELLED, f"{action.reason}: reduced to zero")
            return
        self._resize(ticket, ticket.order.quantity - action.by)
        ticket.reduced += action.by
        ticket.nominal -= action.by
        self._log(ticket, ticket.status, f"{action.reason}: reduced by {action.by}", False)

    def _release(self, ticket: Ticket, action: Release, reference: Decimal | None) -> None:
        target = min(ticket.nominal, action.cap)
        filled = ticket.order.quantity - ticket.remaining
        if not ticket.held:  # an already released child follows its parent's partial fills
            total = max(target, filled)
            if total > filled and total != ticket.order.quantity:
                self._resize(ticket, total)
                self._log(ticket, ticket.status, f"{action.reason}: sized to {total}", False)
            return
        ticket.held = False
        if target <= 0:
            self._finish(ticket, OrderStatus.CANCELLED, f"{action.reason}: nothing to protect")
            return
        if target != ticket.order.quantity:
            self._resize(ticket, target)
        symbol = ticket.order.symbol
        ticket.ready_ts = ready = self._ready_ts(symbol)
        ticket.trail_since = self._ts if ready == self._ts else ready + 1
        if ticket.order.tif is TimeInForce.DAY and symbol in self._daily_bars:
            ticket.day_end = self._daily_day_end(symbol)
        self._log(ticket, OrderStatus.RELEASED, f"{action.reason}: sized to {target}")
        bo = ticket.bo
        if bo is not None and bo.order.type in ord_.TRAILING_TYPES:
            if reference is None:
                last = self._data.last_bar(ticket.order.symbol, self._ts)
                reference = None if last is None else last.close
            instrument = self._instruments[ticket.order.symbol]
            ord_.init_trail(
                bo.order,
                bo.cond,
                self._priced(instrument, self._clocks.get(ticket.order.symbol)),
                reference,
            )

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self._records.setdefault(name, []).append((ts_ns, value))

    def _basket_issue(self, kind: OrderType, spec: OrderSpec) -> str:
        if kind not in PLAIN_TYPES or not spec.is_plain_leg:
            return "basket legs must be plain market, limit, at_open or at_close orders"
        return ""

    def _join_basket(self, order_id: int, link: BasketLink) -> None:
        members = self._baskets.setdefault(link.group_id, [])
        if len(members) >= link.size:
            raise ValueError(f"basket {link.group_id} already has its {link.size} legs")
        members.append(order_id)
        self._basket_links[link.group_id] = link

    @staticmethod
    def _lapse(ticket: Ticket) -> tuple[OrderStatus, str]:
        if ticket.order.tif is TimeInForce.DAY:
            return OrderStatus.EXPIRED, "day order expired"
        return OrderStatus.CANCELLED, f"{ticket.order.tif.value} remainder cancelled"

    def _finish(
        self, ticket: Ticket, status: OrderStatus, reason: str, at: int | None = None
    ) -> None:
        order_id = ticket.order.id
        ticket.status = status
        ticket.reason = reason
        del self._pending[order_id]
        self._log(ticket, status, reason, at=at)
        if self._gtd:
            self._gtd.discard(order_id)
        if self._acct is not None and self._acct.rooms:
            self._acct.room_release(order_id, ticket.order.symbol)
        if self._linked:
            filled = ticket.order.quantity - ticket.remaining
            self._apply(self._contingency.on_terminal(order_id, status.value, filled))
