"""Order walk of a run: eligible orders per bar, fills, risk rules, baskets, trailing stops."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from vietquant.backtest import orders as ord_
from vietquant.backtest.boards import (
    SPECIAL_TYPES,
    BasketLeg,
    BasketReport,
    HedgeBook,
    basket_report,
)
from vietquant.backtest.execution import BarExecutionModel, TransientImpact
from vietquant.backtest.order_entry import OrderEntry
from vietquant.backtest.orders import (
    BarOrder,
    BasketLink,
)
from vietquant.backtest.portfolio import Portfolio
from vietquant.backtest.simstate import Ticket
from vietquant.backtest.venue import SymbolClock, day_order_end
from vietquant.core.domain import (
    Bar,
    Fill,
    Instrument,
    Liquidity,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)

_ZERO = Decimal(0)
_RESTING = (TimeInForce.GTC, TimeInForce.GTD)


class OrderWalk(OrderEntry):
    """Executes the pending orders of each bar."""

    # -- execution -----------------------------------------------------------------

    def _execute_pending(self) -> None:
        ts = self._ts
        if self._gtd:
            self._expire_gtd()
        if not self._daily:
            self._expire_day()
        detail = self._config.detail
        if detail is None:
            steps = [self._bars]
        else:
            data = self._data
            steps = detail.steps(
                self._bars,
                lambda s: None if (b := data.last_bar(s, ts - 1)) is None else b.ts_ns,
            )
        closing_step: dict[str, int] = {}  # with detail: the step an at-close order trades in
        if detail is not None:
            for k, step in enumerate(steps):
                closing_step.update(dict.fromkeys(step, k))
        for k, step in enumerate(steps):
            last = k == len(steps) - 1
            eligible = [t for t in self._pending.values() if t.ready_ts < ts and not t.held]
            eligible = self._ranked(eligible, step)
            volume_used: dict[str, Decimal] = {}  # a finer bar's volume cap restarts per step
            baskets: set[str] = set()
            for ticket in eligible:
                if ticket.order.id not in self._pending or ticket.ready_ts >= ts:
                    continue  # cancelled or amended by a callback earlier in this bar
                link = ticket.basket
                if link is not None and link.all_or_none:
                    if link.group_id not in baskets:  # the group runs once, at its first leg
                        baskets.add(link.group_id)
                        self._run_basket(link, step, volume_used, ts)
                else:
                    bar = step.get(ticket.order.symbol)
                    if bar is not None and (
                        ticket.order.type is not OrderType.AT_CLOSE
                        or detail is None
                        or closing_step[ticket.order.symbol] == k
                    ):
                        self._attempt(ticket, bar, volume_used)
                if (
                    last
                    and ticket.order.id in self._pending
                    and ticket.order.tif not in _RESTING
                    and self._lapses(ticket)
                ):
                    self._finish(ticket, *self._lapse(ticket))

    def _lapses(self, ticket: Ticket) -> bool:
        """Whether a non-resting order ends with the current bar: IOC / FOK always, a DAY order on
        daily bars too, on intraday bars only in the bar that closes its trading day."""
        if self._daily or ticket.order.tif is not TimeInForce.DAY:
            return True
        end = ticket.day_end
        return end is not None and self._ts >= end

    def _expire_day(self) -> None:
        """Intraday bars: fix the trading day of each DAY order when it is first eligible
        (:func:`~vietquant.backtest.venue.day_order_end`) and end the orders whose day closed
        before the current bar (the history records the end of the day).  The day of an order of
        a daily symbol is fixed when it is sent and can close before the order is eligible (the
        symbol has no bar for it)."""
        ts, bars, pending, daily = self._ts, self._bars, self._pending, self._daily_bars
        day = TimeInForce.DAY
        for ticket in [
            t
            for t in pending.values()
            if t.order.tif is day and (t.ready_ts < ts or t.order.symbol in daily) and not t.held
        ]:
            order = ticket.order
            if order.id not in pending:  # ended by a linked order earlier in this pass
                continue
            end = ticket.day_end
            if end is None and order.symbol not in daily:  # set when sent for those
                end = ticket.day_end = day_order_end(
                    self._clocks.get(order.symbol),
                    order.type,
                    ticket.ready_ts,
                    ts if order.symbol in bars else None,
                )
            if end is not None and ts > end:
                self._finish(ticket, OrderStatus.EXPIRED, "day order expired", end)

    def _ranked(self, eligible: list[Ticket], step: Mapping[str, Bar]) -> list[Ticket]:
        """Position-reducing orders first, then by priority; the members of a contingency group
        share their slots but act in the intrabar policy's order."""
        if len(eligible) < 2:  # nothing to order (the key functions have no side effects)
            return eligible
        if not self._linked:
            eligible.sort(key=lambda t: (self._adds_risk(t), t.prio))
            return eligible
        policy = self._policy.intrabar

        def rank(ticket: Ticket) -> tuple:
            bar = step.get(ticket.order.symbol)
            if bar is None:
                return (9, 0, 9, ticket.prio)
            bo = ticket.bo
            work = ticket.order if bo is None else bo.effective
            return (
                *ord_.intrabar_rank(work, None if bo is None else bo.cond, bar, policy),
                ticket.prio,
            )

        return ord_.sequence(
            eligible,
            lambda t: (self._adds_risk(t), t.prio),
            lambda t: ord_.group_id(t.order),
            rank,
        )

    def _expire_gtd(self) -> None:
        """End good-till-date orders whose expiry time has passed (a bar closing exactly at the
        expiry still trades; the history records the exact expiry timestamp)."""
        for order_id in sorted(self._gtd):
            ticket = self._pending.get(order_id)
            if ticket is None:
                self._gtd.discard(order_id)
                continue
            expiry = ticket.order.expire_ts_ns
            assert expiry is not None
            if self._ts > expiry:
                self._finish(ticket, OrderStatus.EXPIRED, f"gtd order expired at {expiry}", expiry)

    def _adds_risk(self, ticket: Ticket) -> bool:
        """True if filling the order in full would enlarge the symbol's absolute position (under
        ``oms="hedging"``: if it is not a ``reduce_only`` order)."""
        if self._hedge is not None:
            return not ticket.order.reduce_only
        held = self._portfolio.position(ticket.order.symbol).quantity
        sign = ticket.order.side.sign
        return abs(held + sign * ticket.remaining) > abs(held)

    def _execute(
        self,
        order: Order,
        quantity: Decimal,
        bar: Bar,
        instrument: Instrument,
        used: Decimal,
        clock: SymbolClock | None,
        *,
        reference: Decimal | None = None,
        fixed: tuple[Decimal, Liquidity] | None = None,
        trial: BarExecutionModel | None = None,
    ) -> Fill | None:
        """Quote a plain order on the main board, or on its own board (PLO, negotiated, odd lot)."""
        boards = self._boards
        rules = None if clock is None else clock.rules
        instrument = self._priced(instrument, clock)
        if order.type in SPECIAL_TYPES or (
            boards.active and reference is None and fixed is None and boards.is_odd(order, rules)
        ):
            assert clock is not None
            return boards.fill(order, quantity, bar, instrument, clock, used)
        return (trial or self._exchange).execute(
            order, quantity, bar, instrument, used, reference=reference, fixed=fixed
        )

    def _kill_basket(self, legs: list[Ticket], reason: str) -> None:
        for ticket in legs:
            if ticket.order.id in self._pending:
                self._finish(ticket, OrderStatus.CANCELLED, reason)

    def _run_basket(
        self, link: BasketLink, step: Mapping[str, Bar], volume_used: dict[str, Decimal], ts: int
    ) -> None:
        """All-or-none basket on one bar: every leg fills in full or none does.  The legs are first
        quoted against a trial ledger (earlier legs applied, volume tallies shared); only when each
        can fill in full are the real fills made, so the real run repeats the trial.  A leg the
        venue rejects (or a risk rule refuses) ends the whole basket."""
        group = link.group_id
        members = [self._tickets[i] for i in self._baskets[group]]
        live = [t for t in members if t.order.id in self._pending]
        dead = next(
            (t for t in members if t.status.is_terminal and t.remaining == t.order.quantity), None
        )
        if dead is not None:
            self._kill_basket(live, f"basket {group}: leg {dead.order.id} {dead.status.value}")
            return
        if len(members) < link.size or any(
            t.ready_ts >= ts or t.held or t.order.symbol not in step for t in live
        ):
            return
        live.sort(key=lambda t: (self._adds_risk(t), t.prio))
        trial = self._portfolio.copy()
        hedge = None if self._hedge is None else self._hedge.copy()
        tally = dict(volume_used)
        model = self._exchange.basket_trial()
        acct = self._acct
        for ticket in live:
            order = ticket.order
            clock = self._clocks.get(order.symbol)
            ruled = clock if clock is not None and clock.rules is not None else None
            ended = f"basket {group}: leg {order.id} rejected"
            if ruled is not None and not self._venue_open(ticket, ruled):
                if order.id not in self._pending:  # the one-time venue check refused the leg
                    self._kill_basket(live, ended)
                return
            if acct is not None and order.symbol in acct.expired:
                self._finish(
                    ticket,
                    OrderStatus.REJECTED,
                    f"{order.symbol} contract expired on {acct.expired[order.symbol]}",
                )
                self._kill_basket(live, ended)
                return
            if (
                ruled is not None
                and order.type is not OrderType.NEGOTIATED
                and (ruled.locked_up if order.side is Side.BUY else ruled.locked_down)
            ):
                return
            instrument = self._instruments[order.symbol]
            key = self._boards.volume_key(order, None if ruled is None else ruled.rules)
            used = tally.get(key, _ZERO)
            fill = self._execute(
                order, ticket.remaining, step[order.symbol], instrument, used, ruled, trial=model
            )
            if fill is None or fill.quantity < ticket.remaining:
                return
            why = self._violation(fill, trial, hedge)
            if why:
                self._finish(ticket, OrderStatus.REJECTED, why)
                self._kill_basket(live, ended)
                return
            trial.apply(fill)
            if hedge is not None:
                hedge.apply(
                    order.symbol,
                    fill.side,
                    fill.quantity,
                    fill.price,
                    instrument.multiplier,
                    reduce_only=order.reduce_only,
                )
            tally[key] = used + fill.quantity
        for ticket in live:
            self._attempt(ticket, step[ticket.order.symbol], volume_used)

    def _basket_reports(self) -> tuple[BasketReport, ...]:
        if not self._baskets:
            return ()
        by_order: dict[int, list[Fill]] = {}
        for fill in self._fills:
            by_order.setdefault(fill.order_id, []).append(fill)
        out = []
        for group, ids in self._baskets.items():
            legs = []
            for order_id in ids:
                ticket = self._tickets[order_id]
                symbol = ticket.order.symbol
                legs.append(
                    BasketLeg(
                        order_id,
                        symbol,
                        ticket.status.value,
                        tuple(
                            (f.signed_quantity, f.price, f.fee) for f in by_order.get(order_id, ())
                        ),
                        self._instruments[symbol].multiplier,
                        self._portfolio.mark_of(symbol),
                    )
                )
            out.append(basket_report(group, self._basket_links[group].all_or_none, legs))
        return tuple(out)

    def _fold_trailing(self) -> None:
        """Fold each completed bar into the trailing stops of its symbol (after the bar's checks:
        a stop only ever uses bars that were already complete when it was checked)."""
        for order_id in list(self._trailing):
            ticket = self._trailing[order_id]
            bo = ticket.bo
            if order_id not in self._pending or bo is None or bo.triggered:
                del self._trailing[order_id]
                continue
            bar = self._bars.get(ticket.order.symbol)
            if bar is None or ticket.held or self._ts < ticket.trail_since:
                continue
            instrument = self._instruments[ticket.order.symbol]
            clock = self._clocks.get(ticket.order.symbol)
            ord_.update_trail(bo.order, bo.cond, bar, self._priced(instrument, clock))

    def _attempt(self, ticket: Ticket, bar: Bar, volume_used: dict[str, Decimal]) -> None:
        order = ticket.order
        clock = self._clocks.get(order.symbol)
        universe = self._config.universe
        if (
            universe is not None
            and clock is not None
            and clock.date is not None
            and not universe.is_listed(order.symbol, clock.date)
        ):
            self._finish(ticket, OrderStatus.REJECTED, f"{order.symbol} not listed on {clock.date}")
            return
        ruled = clock if clock is not None and clock.rules is not None else None
        if ruled is not None and not self._venue_open(ticket, ruled):
            return
        acct = self._acct
        if acct is not None:
            if order.symbol in acct.expired:
                self._finish(
                    ticket,
                    OrderStatus.REJECTED,
                    f"{order.symbol} contract expired on {acct.expired[order.symbol]}",
                )
                return
            if acct.rooms and order.side is Side.BUY and not ticket.room:
                ticket.room = True
                reason = acct.reserve_room(order.id, order.symbol, ticket.remaining)
                if reason:
                    self._finish(ticket, OrderStatus.REJECTED, reason)
                    return
        locked = (  # a put-through trade does not need the board's liquidity
            ruled is not None
            and order.type is not OrderType.NEGOTIATED
            and (ruled.locked_up if order.side is Side.BUY else ruled.locked_down)
        )
        instrument = self._instruments[order.symbol]
        key = self._boards.volume_key(order, None if ruled is None else ruled.rules)
        used = volume_used.get(key, _ZERO)
        slip = self._exchange.slippage
        previous = slip.checkpoint(bar.symbol) if isinstance(slip, TransientImpact) else None
        bo = ticket.bo
        if bo is None:
            if locked:
                return
            fill = self._execute(order, ticket.remaining, bar, instrument, used, ruled)
        else:
            fill = self._plan_fill(ticket, bo, bar, instrument, used, ruled, locked)
        if fill is None:
            if isinstance(slip, TransientImpact):
                slip.restore(bar.symbol, previous)
            return
        reason = self._violation(fill)
        if reason:
            if isinstance(slip, TransientImpact):
                slip.restore(bar.symbol, previous)
            self._finish(ticket, OrderStatus.REJECTED, reason)
            return
        before = self._portfolio.position(order.symbol).quantity
        self._portfolio.apply(fill)
        if self._hedge is not None:
            self._hedge.apply(
                order.symbol,
                fill.side,
                fill.quantity,
                fill.price,
                instrument.multiplier,
                reduce_only=order.reduce_only,
            )
        if clock is not None and fill.side is Side.BUY:
            covered = min(fill.quantity, -before) if before < 0 else _ZERO
            clock.record_buy(fill.quantity - covered)
        self._fills.append(fill)
        if self._acct is not None:
            self._after_fill(fill, before, order.tag)
        volume_used[key] = used + fill.quantity
        if key == order.symbol:
            guard = self._exchange.guard
            guard.booked(key, used, volume_used[key], bar.volume)
            if ruled is not None:
                guard.limit_fill(fill, ruled.day_limits())
        ticket.remaining -= fill.quantity
        ticket.notional += fill.quantity * fill.price
        if bo is not None:
            rest = None if clock is None else clock.mtl_rest_price
            self._notes(ticket, ord_.after_fill(bo, fill.price, ticket.remaining, rest))
        full = ticket.remaining == 0
        actions = None
        if self._linked:
            actions = self._contingency.on_fill(
                order.id,
                fill.quantity,
                order.quantity - ticket.remaining,
                full,
                reduce_only=order.reduce_only,
            )
        if full:
            self._finish(ticket, OrderStatus.FILLED, "")
        else:
            self._log(ticket, OrderStatus.PARTIALLY_FILLED, f"{fill.quantity} at {fill.price}")
        if actions:
            self._apply(actions, fill.price)
        self.time_state.on_fill(self._ctx, fill)
        self._strategy.on_fill(self._ctx, fill)

    def _plan_fill(
        self,
        ticket: Ticket,
        bo: BarOrder,
        bar: Bar,
        instrument: Instrument,
        used: Decimal,
        clock: SymbolClock | None,
        locked: bool,
    ) -> Fill | None:
        """Run the conditional / extended order logic for this bar; the fill it asks for."""
        order = ticket.order
        held = self._portfolio.position(order.symbol).quantity
        if self._hedge is not None:  # a reduce-only order sees the leg it would close
            reducible = self._hedge.reducible(order.symbol, order.side)
            held = reducible if order.side is Side.SELL else -reducible
        sellable = None
        if clock is not None and held > 0 and order.side is Side.SELL and clock.has_locks:
            sellable = clock.sellable(held)
        rules = None if clock is None else clock.rules
        plan = ord_.plan_bar(
            bo,
            bar,
            self._priced(instrument, clock),
            ticket.remaining,
            self._policy,
            position=held,
            sellable=sellable,
            locked=locked,
            release_mtl=rules is not None and rules.supports_order_type("MTL"),
        )
        self._notes(ticket, plan.notes)
        if plan.action == "cancel":
            self._finish(ticket, plan.terminal, plan.reason)
            return None
        if plan.action == "skip":
            return None
        assert plan.order is not None
        if rules is not None and any(s is OrderStatus.TRIGGERED for s, _ in plan.notes):
            released = plan.order
            if released.limit_price is not None and clock is not None:  # re-check what was sent
                why = rules.check_order(
                    released.side,
                    ticket.remaining,
                    released.limit_price,
                    clock.reference,
                    wide=clock.wide,
                )
                if why:
                    self._finish(ticket, OrderStatus.REJECTED, f"released order: {why}")
                    return None
        return self._execute(
            plan.order,
            plan.quantity,
            bar,
            instrument,
            used,
            clock,
            reference=plan.reference,
            fixed=plan.fixed,
        )

    def _venue_open(self, ticket: Ticket, clock: SymbolClock) -> bool:
        """Whether the venue is open for the order in the current bar; the first time it is, the
        order (limit and trigger prices included) is checked and may be rejected.  On a date the
        rulebook suspends for good (``clock.halt``) the order is rejected with that reason, also
        one that was already waiting; through a suspension that ends it waits."""
        order = ticket.order
        rules = clock.rules
        assert rules is not None
        if not clock.accepts(order.type):
            if clock.halt is not None:
                self._finish(ticket, OrderStatus.REJECTED, clock.halt)
            return False
        if ticket.checked and rules is not ticket.checked_rules:
            # a waiting order meets new rules (a mover's first HOSE session takes board lots only)
            ticket.checked_rules = rules
            if not rules.odd_lot_allowed and ticket.remaining % rules.lot_size != 0:
                self._finish(
                    ticket,
                    OrderStatus.REJECTED,
                    f"quantity {ticket.remaining} is not a multiple of the lot size "
                    f"{rules.lot_size} under the rules in force on {clock.date}",
                )
                return False
        if not ticket.checked:
            ticket.checked = True
            ticket.checked_rules = rules
            self._exchange.guard.ordered(order.symbol, rules)
            if order.type is OrderType.NEGOTIATED:
                assert order.limit_price is not None
                reason = self._boards.negotiated_issue(
                    order.quantity, order.limit_price, rules, clock
                )
            else:
                reason = rules.check_order(
                    order.side, order.quantity, order.limit_price, clock.reference, wide=clock.wide
                )
            if not reason and order.trigger_price is not None:
                why = rules.check_order(
                    order.side,
                    order.quantity,
                    order.trigger_price,
                    clock.reference,
                    wide=clock.wide,
                )
                reason = f"trigger {why}" if why else None
            if reason:
                self._finish(ticket, OrderStatus.REJECTED, reason)
                return False
        return True

    def _leverage_cap(self) -> Decimal:
        """Largest ``notional / equity`` the risk rules allow (``max_leverage`` over the initial
        margin fraction when a margin model is on)."""
        acct = self._acct
        if acct is not None and acct.margin is not None:
            return self._config.max_leverage / acct.margin.initial
        return self._config.max_leverage

    def _violation(
        self, fill: Fill, portfolio: Portfolio | None = None, hedge: HedgeBook | None = None
    ) -> str:
        """Reason the fill breaks a risk rule, or an empty string.  A basket's dry run passes a
        trial ``portfolio`` / ``hedge`` book with its earlier legs applied."""
        portfolio = self._portfolio if portfolio is None else portfolio
        hedge = self._hedge if hedge is None else hedge
        symbol = fill.symbol
        clock = self._clocks.get(symbol)
        rules = clock.rules if clock is not None else None
        sell = fill.side is Side.SELL
        if hedge is None:
            before = portfolio.position(symbol).quantity
            after = before + fill.signed_quantity
            grows = abs(after) > abs(before)
            opens_short, short_size, held_long, leg_after = after < 0, -after, before, after
            sells_long = sell
        else:  # hedging: a reduce-only fill closes a leg, anything else opens or adds to one
            reduce = self._tickets[fill.order_id].order.reduce_only
            long, short = hedge.legs(symbol)
            grows = not reduce
            opens_short = sell and not reduce
            short_size = short + fill.quantity if opens_short else short
            held_long = long
            leg_after = -short_size if opens_short else long + fill.quantity
            sells_long = sell and reduce
        if opens_short and rules is not None and not rules.allow_short:
            return f"short selling not allowed on {rules.id}"
        if opens_short and not self._config.allow_short:
            return "short selling disabled"
        acct = self._acct
        if acct is not None:
            fin = acct.financing
            if opens_short and sell and fin is not None:
                available = fin.shortable(symbol, self._today)
                if available is not None and short_size > available:
                    return (
                        f"no borrow available for {symbol}: short {short_size} exceeds the "
                        f"{available} shares located"
                    )
            if acct.futures is not None and symbol in acct.futures_symbols and grows:
                why = acct.futures.position_issue(leg_after)
                if why:
                    return f"position limit: {why}"
        if sells_long and held_long > 0 and clock is not None and clock.has_locks:
            sold = min(fill.quantity, held_long)
            sellable = clock.sellable(held_long)
            if sold > sellable:
                return clock.lock_reason(sold, sellable)
        if not grows:
            return ""
        trial = portfolio.copy()
        trial.apply(fill)
        trial_hedge = None
        if hedge is not None:
            trial_hedge = hedge.copy()
            multiplier = self._instruments[symbol].multiplier
            trial_hedge.apply(symbol, fill.side, fill.quantity, fill.price, multiplier)
        equity, _, _, values = trial.exposures()  # one valuation for equity and requirement
        # a dividend not paid yet is equity but funds nothing before its payment date
        usable = equity - max(trial.dividends_receivable, _ZERO)
        cap = self._config.max_leverage * usable
        if equity <= 0 or self._requirement(trial, trial_hedge, values) > cap:
            return "leverage limit exceeded"
        if acct is not None and acct.settlement is not None and fill.side is Side.BUY:
            return acct.settlement_issue(fill, rules, self._today, self._leverage_cap())
        return ""

    def _requirement(
        self, portfolio: Portfolio, hedge: HedgeBook | None, values: list[tuple[str, Decimal]]
    ) -> Decimal:
        """Collateral the book needs: full notional, ``margin`` x notional for margined rules, or
        the margin model's initial fraction of notional.  ``values`` are the book's ``(symbol,
        market value)`` pairs (:meth:`Portfolio.exposures`); under hedging the notional is the
        gross of both legs instead."""
        total = _ZERO
        acct = self._acct
        modelled = acct is not None and acct.margin is not None
        if hedge is None:
            rows = [(symbol, abs(value)) for symbol, value in values]
        else:
            rows = []
            for symbol in hedge.symbols():
                mark = portfolio.mark_of(symbol)
                if mark is not None:
                    value = hedge.gross(symbol) * mark * self._instruments[symbol].multiplier
                    rows.append((symbol, value))
        for symbol, value in rows:
            if modelled:
                assert acct is not None
                total += acct.initial_rate(symbol) * value
                continue
            clock = self._clocks.get(symbol)
            margin = None if clock is None or clock.rules is None else clock.rules.margin
            total += value if margin is None else margin * value
        return total
