"""Account events of a run: corporate actions, delistings, expiry, rolls, rights, margin calls."""

from __future__ import annotations

from dataclasses import replace
from decimal import ROUND_DOWN, Decimal

from vietquant.backtest.account import BarAccount
from vietquant.backtest.execution import (
    SyntheticFill,
)
from vietquant.backtest.margin import (
    MarginEvent,
    MarginItem,
    MarginRequest,
    plan_liquidation,
)
from vietquant.backtest.orders import (
    CONDITIONAL_TYPES,
    OrderSpec,
)
from vietquant.backtest.simstate import Ticket
from vietquant.backtest.venue import SymbolClock
from vietquant.core.domain import (
    Fill,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from vietquant.data.corporate import (
    ActionType,
    CorporateAction,
    price_factor,
)

_ZERO = Decimal(0)


class AccountEvents:
    """Venue-imposed and account-driven events that change positions or cash."""

    def _plan_rolls(self) -> None:
        """Trigger timestamp of each roll: the last timeline bar before the roll date."""
        futures = self._config.futures
        assert futures is not None
        timeline = self._data.timeline
        tz = self._tz_all
        for spec in futures.roll:
            for symbol in (spec.from_symbol, spec.to_symbol):
                if symbol not in self._data.symbols:
                    raise ValueError(f"roll {spec.day}: no data for {symbol}")
            previous = None
            for ts in timeline:
                if self._local_date(ts, tz) >= spec.day:
                    break
                previous = ts
            else:
                continue  # the roll date is after the data: nothing to do
            if previous is None:
                self._futures_warnings.append(
                    f"roll {spec.from_symbol} -> {spec.to_symbol} on {spec.day} precedes the data"
                )
                continue
            self._roll_at.setdefault(previous, []).append(spec)

    def _plan_delistings(self) -> None:
        """First timeline bar dated on or after each final spell's end, else the end of data."""
        universe = self._config.universe
        if universe is None:
            return
        timeline = self._data.timeline
        for symbol in self._data.symbols:
            spell = universe.delisting(symbol)
            if spell is None:
                continue
            assert spell.end is not None
            tz = self._tz_of(symbol)
            for ts in timeline:
                if self._local_date(ts, tz) >= spell.end:
                    self._delist_at.setdefault(ts, []).append(symbol)
                    break
            else:
                self._delist_end.append(symbol)

    @property
    def hedging(self) -> bool:
        """Whether positions are kept as separate long and short legs (``oms="hedging"``)."""
        return self._hedge is not None

    def legs(self, symbol: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` of ``symbol``: the hedge book's legs under ``oms="hedging"``, else
        the net position split by sign."""
        if self._hedge is not None:
            return self._hedge.legs(symbol)
        held = self._portfolio.position(symbol).quantity
        return max(held, _ZERO), max(-held, _ZERO)

    def _hedge_legs(self) -> tuple[tuple[str, Decimal, Decimal], ...]:
        hedge = self._hedge
        if hedge is None:
            return ()
        return tuple((s, *hedge.legs(s)) for s in hedge.symbols())

    def _margin_items(self, acct: BarAccount) -> list[MarginItem]:
        """Positions as the margin check sees them: the net positions, or each leg of the hedge
        book separately (so a hedged pair carries the margin of both legs)."""
        hedge = self._hedge
        if hedge is None:
            return acct.margin_items()
        policy = acct.margin
        assert policy is not None
        items: list[MarginItem] = []
        for symbol in hedge.symbols():
            mark = self._portfolio.mark_of(symbol)
            assert mark is not None
            rules = self._rules_of(symbol)
            instrument = self._instruments[symbol]
            _, maintenance = policy.rates(None if rules is None else rules.margin)
            long, short = hedge.legs(symbol)
            gain_long, gain_short = hedge.unrealized(symbol, mark, instrument.multiplier)
            for size, gain in ((long, gain_long), (-short, gain_short)):
                if size:
                    items.append(
                        MarginItem(
                            symbol,
                            size,
                            mark,
                            instrument.multiplier,
                            gain,
                            maintenance,
                            acct.lot_of(symbol),
                        )
                    )
        return items

    def _overlap_value(self) -> Decimal:
        """Notional held on both sides, which the net exposure hides (added to the gross)."""
        hedge = self._hedge
        assert hedge is not None
        total = _ZERO
        for symbol in hedge.symbols():
            mark = self._portfolio.mark_of(symbol)
            if mark is not None:
                total += hedge.overlap(symbol) * mark * self._instruments[symbol].multiplier
        return total

    def _ex_dates(self, symbol: str, clock: SymbolClock) -> None:
        """Apply every action whose ex-date has arrived (needs an earlier bar for a reference)."""
        todo = self._actions.get(symbol, [])
        while todo and clock.date is not None and todo[0].ex_date <= clock.date:
            action = todo.pop(0)
            if clock.reference is not None:
                self._apply_action(action, clock, clock.reference)

    def _apply_action(self, action: CorporateAction, clock: SymbolClock, previous: Decimal) -> None:
        symbol = action.symbol
        factor = price_factor(action, previous)
        clock.reference = reference = previous * factor
        portfolio = self._portfolio
        portfolio.rescale_mark(symbol, factor)
        self._benchmark.rescale(symbol, factor)
        quantity = portfolio.position(symbol).quantity
        if action.type is ActionType.CASH_DIVIDEND:
            if quantity > 0:
                net = quantity * action.value * (1 - self._config.dividend_tax)
                portfolio.credit_dividend(net)
                if self._config.reinvest_dividends:
                    portfolio.reinvest(symbol, net / reference, reference)
            elif quantity < 0:
                portfolio.credit_dividend(quantity * action.value)
            return
        if action.type is ActionType.RIGHTS:
            self._register_rights(action, quantity)
        elif quantity != 0:
            portfolio.scale_position(symbol, action.share_ratio, reference)
            if action.listing_date is not None:
                added = portfolio.position(symbol).quantity - quantity
                clock.lock_until_listed(action.listing_date, added)
        for ticket in list(self._pending.values()):
            if ticket.order.symbol != symbol:
                continue
            working = ticket.bo.effective if ticket.bo is not None else ticket.order
            if working.type is OrderType.LIMIT:  # also the resting remainder of a stop-limit / MTL
                what = "limit order"
            elif ticket.order.type in CONDITIONAL_TYPES and not (
                ticket.bo is not None and ticket.bo.triggered
            ):
                what = f"{ticket.order.type.value} order"
            else:
                continue
            self._finish(
                ticket,
                OrderStatus.CANCELLED,
                f"{what} cancelled at {action.type.value} ex-date",
            )

    def _synthetic_close(
        self, symbol: str, held: Decimal, price: Decimal, tag: str, reason: str
    ) -> SyntheticFill:
        """Close ``held`` at ``price`` by a venue-imposed fill (no fee), recorded as a fill and as
        a filled order carrying ``tag``; the strategy is notified."""
        side = Side.SELL if held > 0 else Side.BUY
        order = Order(
            self._next_id,
            symbol,
            side,
            abs(held),
            OrderType.MARKET,
            None,
            TimeInForce.GTC,
            self._ts,
            tag,
        )
        self._next_id += 1
        fill = SyntheticFill(order.id, symbol, side, abs(held), price, self._ts)
        self._portfolio.apply(fill)
        self._fills.append(fill)
        self._tickets[order.id] = Ticket(
            order, _ZERO, abs(held) * price, OrderStatus.FILLED, reason
        )
        self.time_state.on_fill(self._ctx, fill)
        self._strategy.on_fill(self._ctx, fill)
        return fill

    def _liquidate(self, symbol: str, *, at_end: bool = False) -> bool:
        """Close a delisted symbol's position by a synthetic fill; ``False`` if nothing was held.

        Resting orders of the symbol are cancelled either way."""
        universe = self._config.universe
        assert universe is not None
        spell = universe.delisting(symbol)
        assert spell is not None and spell.end is not None
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, "delisted")
        if self._hedge is not None:
            self._hedge.flatten(symbol)
        held = self._portfolio.position(symbol).quantity
        if held == 0:
            return False
        price = spell.delist_value
        basis = "delist value"
        if price is None:
            last = self._data.last_bar(symbol, self._ts if at_end else self._ts - 1)
            if last is None:
                return False
            price, basis = last.close, "last close"
        self._delist_warnings.append(
            f"{symbol} delisted on {spell.end}: closed {held} at {price} ({basis})"
        )
        self._synthetic_close(symbol, held, price, "delisting", "delisted")
        return True

    # -- account: futures, rights, margin, rolls ---------------------------------------

    def _day_ends(self, index: int) -> bool:
        timeline = self._data.timeline
        if self._daily or index + 1 >= len(timeline):
            return True
        return self._local_date(timeline[index + 1], self._tz_all) != self._today

    def _close_of_day(self, index: int, ts: int) -> None:
        """After the bar's marks: futures variation / expiry, unsettled cash series, cash flows."""
        acct = self._acct
        assert acct is not None
        if acct.futures is not None and self._day_ends(index):
            closes = {s: b.close for s, b in self._bars.items()}
            for symbol, price, basis in acct.futures_eod(ts, self._today, closes):
                self._expire(symbol, price, basis)
        if self._portfolio.settlement is not None:
            acct.unsettled.append(self._portfolio.settlement.unsettled)
        acct.apply_flows(ts, self._today)

    def _expire(self, symbol: str, price: Decimal, basis: str) -> None:
        """Contract expiry: working orders end and the position closes at the final settlement
        price (already booked as the day's variation)."""
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, "contract expired")
        if self._hedge is not None:
            self._hedge.flatten(symbol)
        held = self._portfolio.position(symbol).quantity
        if held == 0:
            return
        self._futures_warnings.append(
            f"{symbol} expired on {self._today}: closed {held} at {price} ({basis})"
        )
        self._synthetic_close(symbol, held, price, "expiry", "expired")

    def _roll(self, ts: int) -> None:
        """Send the close / open pair of every roll due after this bar (tag ``roll``); under
        hedging each leg is closed by a reduce-only order and reopened on the next contract."""
        for spec in self._roll_at.get(ts, ()):
            if self._hedge is None:
                held = self._portfolio.position(spec.from_symbol).quantity
                if held == 0:
                    continue
                closing = Side.SELL if held > 0 else Side.BUY
                opening = Side.BUY if held > 0 else Side.SELL
                self.submit(spec.from_symbol, closing, abs(held), None, TimeInForce.GTC, "roll")
                self.submit(spec.to_symbol, opening, abs(held), None, TimeInForce.GTC, "roll")
                continue
            long, short = self._hedge.legs(spec.from_symbol)
            for size, closing, opening in (
                (long, Side.SELL, Side.BUY),
                (short, Side.BUY, Side.SELL),
            ):
                if size == 0:
                    continue
                close = OrderSpec(reduce_only=True)
                self.submit(
                    spec.from_symbol,
                    closing,
                    size,
                    None,
                    TimeInForce.GTC,
                    "roll",
                    OrderType.MARKET,
                    close,
                )
                self.submit(spec.to_symbol, opening, size, None, TimeInForce.GTC, "roll")

    def _register_rights(self, action: CorporateAction, quantity: Decimal) -> None:
        """Entitle a long holder at the ex-date: ``floor(quantity * value)`` new shares at the
        subscription price (shorts and fractions get nothing)."""
        if quantity <= 0:
            return
        shares = (quantity * action.value).to_integral_value(rounding=ROUND_DOWN)
        policy = action.policy or self._config.rights_policy
        if shares <= 0 or policy == "lapse":
            return
        assert action.price is not None
        self._portfolio.add_right(action.symbol, shares, action.price)
        self._rights_due.append((action, shares, policy))

    def _pay_rights(self) -> None:
        keep = []
        for entry in self._rights_due:
            action, shares, policy = entry
            if self._today < action.pays_on:
                keep.append(entry)
                continue
            self._settle_right(action, shares, policy)
        self._rights_due = keep

    def _settle_right(self, action: CorporateAction, shares: Decimal, policy: str) -> None:
        """Payment date: subscribe (pay the price, new shares locked until listing) or sell the
        rights at their theoretical value ``shares * max(mark - price, 0)``."""
        portfolio = self._portfolio
        symbol = action.symbol
        price = action.price
        assert price is not None
        multiplier = self._instruments[symbol].multiplier
        portfolio.drop_right(symbol, shares, price)
        if policy == "sell":
            mark = portfolio.mark_of(symbol)
            if mark is not None and mark > price:
                portfolio.credit_rights_sale(shares * (mark - price) * multiplier)
            return
        acct = self._acct
        borrowing = self._config.max_leverage > 1 or (acct is not None and acct.margin is not None)
        affordable = shares
        if not borrowing:
            unit = price * multiplier
            affordable = min(
                shares, (max(portfolio.cash, _ZERO) / unit).to_integral_value(rounding=ROUND_DOWN)
            )
        if affordable < shares:
            self._rights_warnings.append(
                f"{symbol} rights {action.ex_date}: cash covers {affordable} of {shares} new "
                "shares; the rest lapsed"
            )
        if affordable <= 0:
            return
        portfolio.reinvest(symbol, affordable, price)
        clock = self._clocks.get(symbol)
        if clock is not None and clock.date is not None and action.listing_date is not None:
            clock.lock_until_listed(action.listing_date, affordable)

    def _forced_pending(self) -> dict[tuple[str, Side], Decimal]:
        """Quantity per ``(symbol, closing side)`` that working ``margin_call`` orders are still
        closing."""
        out: dict[tuple[str, Side], Decimal] = {}
        for ticket in self._pending.values():
            if ticket.order.tag == "margin_call":
                key = (ticket.order.symbol, ticket.order.side)
                out[key] = out.get(key, _ZERO) + ticket.remaining
        return out

    def _margin_step(self, ts: int, equity: Decimal) -> None:
        """Margin check at the bar's marks: warning hook, call hook and forced liquidation orders
        (market orders tagged ``margin_call``, so every venue rule still applies)."""
        acct = self._acct
        assert acct is not None and acct.margin is not None
        items = self._margin_items(acct)
        status = acct.assess(equity, items)
        requirement = status.maintenance_requirement
        if status.state == "ok":
            self._margin_state = "ok"
            return
        ratio = status.ratio
        shown = "n/a" if ratio is None else f"{ratio:.4f}"
        if status.state == "warning":
            if self._margin_state != "warning":
                acct.margin_events.append(
                    MarginEvent(ts, "warning", equity, requirement, f"equity/requirement {shown}")
                )
            self._margin_state = "warning"
            hook = getattr(self._strategy, "on_margin_warning", None)
            if hook is not None:
                hook(self._ctx)
            return
        if self._margin_state != "call":
            acct.margin_events.append(
                MarginEvent(ts, "call", equity, requirement, f"equity/requirement {shown}")
            )
        self._margin_state = "call"
        pending = self._forced_pending()
        virtual: list[MarginItem] = []
        for item in items:
            closing = Side.SELL if item.quantity > 0 else Side.BUY
            left = abs(item.quantity) - pending.get((item.symbol, closing), _ZERO)
            if left > 0:
                virtual.append(replace(item, quantity=left if item.quantity > 0 else -left))
        requests: list[MarginRequest] = plan_liquidation(acct.margin, equity, virtual)
        hook = getattr(self._strategy, "on_margin_call", None)
        if hook is not None:
            answer = hook(self._ctx, list(requests))
            if answer is not None:
                requests = list(answer)
        if not requests:
            if not pending:
                acct.margin_events.append(
                    MarginEvent(ts, "unmet", equity, requirement, "no liquidation order sent")
                )
            return
        sent = []
        for request in requests:
            order_id = self.submit(
                request.symbol,
                request.side,
                request.quantity,
                None,
                TimeInForce.GTC,
                "margin_call",
                OrderType.MARKET,
                OrderSpec(reduce_only=True) if self._hedge is not None else None,
            )
            self._fprio -= 1
            self._tickets[order_id].prio = self._fprio
            sent.append(f"{request.side.value} {request.quantity} {request.symbol}")
        acct.margin_events.append(
            MarginEvent(ts, "liquidation", equity, requirement, "; ".join(sent))
        )

    def _after_fill(self, fill: Fill, before: Decimal, tag: str) -> None:
        """Account effects of an executed fill: settlement ledger, FOL room, liquidation fee."""
        acct = self._acct
        assert acct is not None
        rules = self._rules_of(fill.symbol)
        acct.after_fill(fill, before, rules, self._today, self._ts)
        if acct.rooms:
            if fill.side is Side.BUY:
                acct.room_filled(fill.order_id, fill.symbol, fill.quantity)
            else:
                acct.room_sold(fill, before, rules, self._today)
        policy = acct.margin
        if tag == "margin_call" and policy is not None and policy.liquidation_fee_rate > 0:
            multiplier = self._instruments[fill.symbol].multiplier
            fee = fill.quantity * fill.price * multiplier * policy.liquidation_fee_rate
            self._portfolio.charge(-fee)
            acct.entry(self._ts, "liquidation_fee", -fee, fill.symbol)
