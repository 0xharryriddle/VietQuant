"""Account events of a run: corporate actions, delistings, expiry, rolls, rights, margin calls."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal
from typing import TYPE_CHECKING

from vietquant.backtest.account import BarAccount
from vietquant.backtest.execution import (
    SyntheticFill,
)
from vietquant.backtest.futures_lifecycle import expiry_tax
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
from vietquant.backtest.result import PositionEvent
from vietquant.backtest.simstate import RunState, Ticket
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

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import tzinfo

    from vietquant.backtest.portfolio import Position
    from vietquant.backtest.venue import Lot
    from vietquant.core.domain import Bar
    from vietquant.data.universe import Listing

_ZERO = Decimal(0)


@dataclass(slots=True)
class _Move:
    """What left ``symbol`` at the end of ``spell`` (:meth:`AccountEvents._leave`), on its way to
    the successor (:meth:`AccountEvents._arrive`)."""

    symbol: str
    spell: Listing
    held: Decimal  # the net position
    position: Position | None  # its portfolio record; ``None`` when nothing was held
    legs: list[tuple[Side, Decimal, Decimal]]  # hedge legs: side, quantity, entry price
    mark: Decimal | None  # the last mark of ``symbol``
    last_date: date | None  # ``symbol``'s clock: the date and close of its last bar
    last_close: Decimal | None
    lots: list[Lot]  # settlement locks
    listing_lots: list[tuple[date, Decimal]]
    rights: list[tuple[CorporateAction, Decimal, str]]  # unpaid subscription rights
    slices: list[str]  # benchmark slices


def _end_date(item: tuple[str, Listing]) -> date:
    end = item[1].end
    assert end is not None
    return end


class AccountEvents(RunState):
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
        """When each spell that ends a security held under a data symbol takes effect: the first
        timeline bar dated on or after its end, else the end of data (a change to a successor
        after the data is not planned: the shares still trade then).  Spells are planned in the
        order of their end dates, so the events of one bar run in date order.

        A spell followed by another that ended before anything could be held under the symbol is
        history, not planned: before its first date in the run, the later of the timeline's first
        date and the symbol's own first bar (the first date for a seeded position, the end of the
        predecessor's spell for shares converted into it).  Bars dated before a symbol's first
        listing or after its final one ended (no successor), and unexplained listing gaps the
        symbol's bars span, are reported once per symbol."""
        universe = self._config.universe
        if universe is None:
            return
        timeline = self._data.timeline
        held_from: dict[str, date] = {}
        ending: list[tuple[date, int, str, Listing]] = []
        for order, symbol in enumerate(self._data.symbols):
            tz = self._tz_of(symbol)
            start = self._local_date(timeline[0], tz)
            rows = self._data.rows(symbol)
            if symbol in self._config.initial_positions:
                held_from[symbol] = start
            elif rows:
                held_from[symbol] = max(start, self._local_date(rows[0].ts_ns, tz))
            spells = universe.listings(symbol)
            ending.extend(
                (s.end, order, symbol, s) for s in universe.ends(symbol) if s.end is not None
            )
            if not rows or not spells:
                continue
            seen = (
                self._local_date(rows[0].ts_ns, tz),
                self._local_date(rows[-1].ts_ns, tz),
            )
            self._outside_listings(symbol, spells, rows, seen, tz)
            for before, again in universe.gaps(symbol):
                assert before.end is not None
                if seen[0] < before.end and seen[1] >= again.start:
                    self._delist_warnings.append(
                        f"{symbol}: listed on {before.market} until {before.end} and again from "
                        f"{again.start}, with no delist_value or successor in between; a position "
                        "is carried across as the same security (give the earlier listing a "
                        "delist_value if it ended)"
                    )
        ending.sort(key=lambda item: item[:2])
        for end, _, symbol, spell in ending:
            first = held_from.get(symbol)
            if spell is not universe.listings(symbol)[-1] and (first is None or end <= first):
                continue
            tz = self._tz_of(symbol)
            for ts in timeline:
                if self._local_date(ts, tz) >= end:
                    self._delist_at.setdefault(ts, []).append((symbol, spell))
                    new = spell.successor
                    if new is not None:
                        converted = max(end, self._local_date(timeline[0], tz))
                        held_from[new] = min(held_from.get(new, converted), converted)
                    break
            else:
                if spell.successor is None:
                    self._delist_end.append((symbol, spell))

    def _outside_listings(
        self,
        symbol: str,
        spells: tuple[Listing, ...],
        rows: Sequence[Bar],
        seen: tuple[date, date],
        tz: tzinfo,
    ) -> None:
        """Report, once per symbol, the bars dated before its first listing or on or after the
        end of its final one (without a successor): nothing trades on them, yet strategies and
        (before the listing) the benchmark use their prices."""

        def day(bar: Bar) -> date:
            return self._local_date(bar.ts_ns, tz)

        start, final = spells[0].start, spells[-1]
        notes = []
        if seen[0] < start:
            early = bisect_left(rows, start, key=day)
            notes.append(
                f"{early} bar(s) before its first listing on {start}, which strategies and the "
                "benchmark still use"
            )
        if final.end is not None and final.successor is None and seen[1] >= final.end:
            late = len(rows) - bisect_left(rows, final.end, key=day)
            notes.append(
                f"{late} bar(s) on or after its listing ended on {final.end}, which strategies "
                "still see"
            )
        if notes:
            self._delist_warnings.append(
                f"{symbol}: the data has {' and '.join(notes)}; orders on those days are rejected"
            )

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

    def _ex_dates(self, symbol: str, clock: SymbolClock, previous: date | None) -> None:
        """Apply every action whose ex-date has arrived (needs an earlier bar for a reference).

        ``previous`` is the date of the symbol's bar before this one.  When a session lies
        between it and the ex-date (of the venue calendar; of the run's timeline for an unruled
        symbol), the reference close is not the previous session's and the run warns, once per
        symbol."""
        todo = self._actions.get(symbol, [])
        while todo and clock.date is not None and todo[0].ex_date <= clock.date:
            action = todo.pop(0)
            if clock.reference is not None:
                if previous is not None and symbol not in self._stale_references:
                    self._check_reference(action, clock, previous)
                self._apply_action(action, clock, clock.reference)

    def _check_reference(self, action: CorporateAction, clock: SymbolClock, previous: date) -> None:
        """Warn when a session without a bar lies between ``previous`` and ``action.ex_date``."""
        rules = clock.rules
        if rules is not None:
            missed = rules.calendar.trading_days(
                previous + timedelta(days=1), action.ex_date - timedelta(days=1)
            )
        else:
            timeline = self._data.timeline
            missed = []
            for i in range(bisect_left(timeline, self._ts) - 1, -1, -1):
                day = self._local_date(timeline[i], clock.tz)
                if day <= previous:
                    break
                if day < action.ex_date:
                    missed.append(day)
        if not missed:
            return
        symbol = action.symbol
        self._stale_references.add(symbol)
        self._action_warnings.append(
            f"{symbol} {action.type.value} {action.ex_date}: the reference close is from "
            f"{previous}, not from the previous session {max(missed)} (no bar; a missing bar or a "
            "suspension), so the adjustment factor uses a stale close"
        )

    def _apply_action(self, action: CorporateAction, clock: SymbolClock, previous: Decimal) -> None:
        symbol = action.symbol
        factor = price_factor(action, previous)
        clock.reference = reference = previous * factor
        portfolio = self._portfolio
        portfolio.rescale_mark(symbol, factor)
        self._benchmark.rescale(symbol, factor)
        quantity = portfolio.position(symbol).quantity
        if action.type is ActionType.CASH_DIVIDEND:
            self._cash_dividend(action, clock, quantity, reference)
            return
        if action.type is ActionType.RIGHTS:
            self._register_rights(action, quantity)
        else:
            self._scale_shares(action, clock, quantity, reference)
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

    def _cash_dividend(
        self, action: CorporateAction, clock: SymbolClock, quantity: Decimal, reference: Decimal
    ) -> None:
        """Ex-date of a cash dividend: the holding at the previous close earns it per share, so
        times the contract multiplier per unit held (net of ``dividend_tax``; a short pays it
        gross).  With a later ``payment_date`` it is a receivable (equity, not cash) until then,
        paid and reinvested by :meth:`_pay_dividend`.
        Without one the cash is credited at once and ``reinvest_dividends`` buys at the ex-date
        reference: the payment lag is not modelled (stated in a warning under
        ``cash_settlement``)."""
        if quantity == 0:
            return
        multiplier = self._instruments[action.symbol].multiplier
        amount = quantity * action.value * multiplier
        if quantity > 0:
            amount *= 1 - self._config.dividend_tax
        assert clock.date is not None
        if action.payment_date is not None and action.payment_date > clock.date:
            self._portfolio.accrue_dividend(amount)
            self._payments_due.append((action, amount, "dividend"))
            return
        self._portfolio.credit_dividend(amount)
        if action.payment_date is None and self._config.cash_settlement is not None:
            self._action_warnings.append(
                f"{action.symbol} cash dividend {action.ex_date}: no payment_date, so it is "
                "credited as cash on the ex-date"
            )
        if quantity > 0 and self._config.reinvest_dividends:
            self._reinvest(action.symbol, amount / (reference * multiplier), reference, "reinvest")

    def _pay_dividend(self, symbol: str, amount: Decimal) -> None:
        """Payment date of a deferred dividend: the receivable becomes cash.  With
        ``reinvest_dividends`` a long position still held buys at the symbol's mark at the start
        of the date (the last close, rescaled by the date's ex-dates), so nothing later is used."""
        portfolio = self._portfolio
        portfolio.collect_dividend(amount)
        if amount <= 0 or not self._config.reinvest_dividends or self.legs(symbol)[0] <= 0:
            return
        price = portfolio.mark_of(symbol)
        if price is not None:
            multiplier = self._instruments[symbol].multiplier
            self._reinvest(symbol, amount / (price * multiplier), price, "reinvest")

    def _scale_shares(
        self, action: CorporateAction, clock: SymbolClock, quantity: Decimal, price: Decimal
    ) -> None:
        """Bonus / split: the position, the hedge legs and the settlement and listing locks scale
        together, so the settled and the locked shares still add up to the long shares held."""
        symbol = action.symbol
        hedge = self._hedge
        long_before = max(quantity, _ZERO) if hedge is None else hedge.legs(symbol)[0]
        after = quantity
        if quantity != 0:
            cash = self._portfolio.scale_position(symbol, action.share_ratio, price)
            after = self._portfolio.position(symbol).quantity
            self._record(action.type.value, symbol, symbol, quantity, after, price, cash)
        if hedge is not None:
            self._scale_legs(action, after, price)
        long_after = max(after, _ZERO) if hedge is None else hedge.legs(symbol)[0]
        if long_before > 0:
            clock.scale_locks(action.share_ratio, long_before, long_after, action.listing_date)

    def _scale_legs(self, action: CorporateAction, net: Decimal, price: Decimal) -> None:
        """Scale both hedge legs by the share ratio, each to whole shares with its fraction
        realized at ``price`` (as the net position's is).  When the rounded legs would not net to
        the rounded position ``net`` the run stops: ``oms="hedging"`` cannot keep both."""
        hedge = self._hedge
        assert hedge is not None
        symbol = action.symbol
        ratio = action.share_ratio
        long, short = hedge.legs(symbol)
        if not long and not short:
            return
        whole = [(q * ratio).to_integral_value(rounding=ROUND_DOWN) for q in (long, short)]
        if whole[0] - whole[1] != net:
            raise ValueError(
                f"{symbol} {action.type.value} on {action.ex_date}: the hedge legs {long} long / "
                f"{short} short scale by {ratio} to {whole[0]} / {whole[1]} whole shares, which "
                f"do not net to the position's {net}; oms='hedging' does not support this action"
            )
        multiplier = self._instruments[symbol].multiplier
        for side, kept in zip((Side.BUY, Side.SELL), whole, strict=True):
            leg = hedge.leg(symbol, side)
            if not leg.quantity:
                continue
            entry = leg.price / ratio
            direction = 1 if side is Side.BUY else -1
            leg.realized += (leg.quantity * ratio - kept) * (price - entry) * direction * multiplier
            leg.quantity = kept
            leg.price = entry if kept else _ZERO

    def _reinvest(self, symbol: str, quantity: Decimal, price: Decimal, kind: str) -> None:
        """Buy ``quantity`` from cash without an order (``kind`` ``"reinvest"``: a dividend
        reinvested, ``"rights"``: rights subscribed); under hedging the shares join the long leg.
        Locks are untouched: the new shares are not a trade on the venue."""
        self._portfolio.reinvest(symbol, quantity, price)
        multiplier = self._instruments[symbol].multiplier
        if self._hedge is not None:
            self._hedge.apply(symbol, Side.BUY, quantity, price, multiplier)
        self._record(kind, symbol, symbol, _ZERO, quantity, price, -quantity * price * multiplier)

    def _record(
        self,
        kind: str,
        symbol: str,
        successor: str,
        before: Decimal,
        after: Decimal,
        price: Decimal,
        cash: Decimal,
    ) -> None:
        """Note a change made to a position without a fill (``BacktestResult.position_events``)."""
        self._position_events.append(
            PositionEvent(self._ts, kind, symbol, successor, before, after, price, cash)
        )

    def _synthetic_close(
        self,
        symbol: str,
        held: Decimal,
        price: Decimal,
        tag: str,
        reason: str,
        fee: Decimal = _ZERO,
    ) -> SyntheticFill:
        """Close ``held`` at ``price`` by a venue-imposed fill (no commission; ``fee`` is a tax
        due on it), recorded as a fill and as a filled order carrying ``tag``; the strategy is
        notified."""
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
        fill = SyntheticFill(order.id, symbol, side, abs(held), price, self._ts, fee)
        self._portfolio.apply(fill)
        self._fills.append(fill)
        self._tickets[order.id] = Ticket(
            order, _ZERO, abs(held) * price, OrderStatus.FILLED, reason
        )
        self.time_state.on_fill(self._ctx, fill)
        self._strategy.on_fill(self._ctx, fill)
        return fill

    def _end_spells(self, ends: list[tuple[str, Listing]]) -> None:
        """The listings ``(symbol, spell)`` ending at this bar (a list :meth:`_follow` may extend)
        end date by date, each paid out or converted into its successor.  On one date every
        ending ticker is paid out or emptied before any converted shares arrive, so a ticker's
        own end comes before the shares that take it over, and tickers that swap swap at once."""
        done = 0
        while done < len(ends):
            day: date | None = None
            moves: list[_Move] = []
            while done < len(ends):
                ends[done:] = sorted(ends[done:], key=_end_date)
                symbol, spell = ends[done]
                if day is not None and spell.end != day:
                    break
                day = spell.end
                done += 1
                if spell.successor is None:
                    self._liquidate(symbol, spell)
                    continue
                move = self._leave(symbol, spell)
                if move is not None:
                    moves.append(move)
            for move in moves:
                self._arrive(move)

    def _settle_actions(self, symbol: str, end: date) -> Decimal:
        """The listing of ``symbol`` ends on ``end``: apply its actions dated after its last bar
        and before ``end`` (its holders are entitled to them), in date order, each against the
        last close rescaled by the earlier ones.  Returns the product of their price factors."""
        clock = self._clocks.get(symbol)
        todo = self._actions.get(symbol, [])
        product = Decimal(1)
        if clock is None or clock.last_close is None or not todo or todo[0].ex_date >= end:
            return product
        clock.reference = clock.last_close
        while todo and todo[0].ex_date < end:
            action = todo.pop(0)
            product *= price_factor(action, clock.reference)
            self._apply_action(action, clock, clock.reference)
        clock.last_close = clock.reference
        return product

    def _liquidate(
        self, symbol: str, spell: Listing, *, at_end: bool = False, basis: str = "delist value"
    ) -> bool:
        """Close the position held when ``spell`` ended by a synthetic fill at its
        ``delist_value`` (``basis`` in the warning; else the last close, rescaled by the actions
        applied after it); ``False`` if nothing was held.

        Actions dated before the end are applied first (:meth:`_settle_actions`, when they are
        the holders' :meth:`_own_history`) and open rights are settled (:meth:`_close_rights`).
        Resting orders of the symbol are cancelled and the benchmark slice settles either way."""
        assert spell.end is not None
        factor = Decimal(1)
        if self._own_history(symbol, spell):
            factor = self._settle_actions(symbol, spell.end)
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, "delisted")
        price = spell.delist_value
        if price is None:
            last = self._data.last_bar(symbol, self._ts if at_end else self._ts - 1)
            if last is not None:
                price = last.close * factor
                basis = "last close; no delisting payoff supplied, assumed 0% return"
        self._close_rights(symbol, spell.end, price)
        if self._hedge is not None:
            self._hedge.flatten(symbol)
        self._benchmark.settle(symbol, price)
        held = self._portfolio.position(symbol).quantity
        if held == 0 or price is None:
            return False
        self._delist_warnings.append(
            f"{symbol} delisted on {spell.end}: closed {held} at {price} ({basis})"
        )
        self._synthetic_close(symbol, held, price, "delisting", "delisted")
        return True

    def _close_rights(self, symbol: str, end: date, payoff: Decimal | None) -> None:
        """The listing of ``symbol`` ended on ``end`` paying ``payoff`` per share.  Its rights
        due by today are paid as on their payment date (subscribed shares are paid out with the
        others); later ones are sold for ``payoff - price`` per share under the ``sell`` policy
        and lapse, with a warning, under ``subscribe``: no shares of an ended listing are
        bought."""
        portfolio = self._portfolio
        kept = []
        for entry in self._payments_due:
            action, shares, how = entry
            if action.symbol != symbol or action.type is not ActionType.RIGHTS:
                kept.append(entry)
                continue
            if action.pays_on <= self._today:
                self._settle_right(action, shares, how)
                continue
            assert action.price is not None
            portfolio.drop_right(symbol, shares, action.price)
            if how == "sell":
                if payoff is not None and payoff > action.price:
                    value = shares * (payoff - action.price) * self._instruments[symbol].multiplier
                    portfolio.credit_rights_sale(value)
            else:
                self._action_warnings.append(
                    f"{symbol} rights {action.ex_date}: {shares} new shares lapsed, the listing "
                    f"ended on {end} before their payment on {action.pays_on}"
                )
        self._payments_due = kept

    def _leave(self, symbol: str, spell: Listing) -> _Move | None:
        """``spell`` ended by turning each share of ``symbol`` into ``spell.share_ratio`` shares of
        its successor (a ticker change or share exchange).  This first half of the change takes
        everything out of ``symbol``; :meth:`_arrive` hands it to the successor.

        Actions of ``symbol`` dated before the change are applied first
        (:meth:`_settle_actions`) and its resting orders are cancelled.  The position, its cost
        basis, the hedge legs (scaled by the ratio), the settlement and listing locks, the unpaid
        subscription rights and the benchmark slices leave ``symbol``; cash dividends not paid
        yet stay cash.  A successor without data in the run (a data cut before its first bar) is
        not converted into: :meth:`_follow` keeps the position as ``symbol``'s, and ``None`` is
        returned."""
        new = spell.successor
        assert new is not None and spell.end is not None
        ratio = spell.share_ratio
        if self._own_history(symbol, spell):
            self._settle_actions(symbol, spell.end)
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, f"{symbol} became {new}")
        portfolio = self._portfolio
        held = portfolio.position(symbol).quantity
        long, short = self.legs(symbol)
        if new not in self._data.symbols:
            self._follow(symbol, spell, held if held or long or short else None)
            return None
        clock = self._clocks[symbol]
        mark = portfolio.mark_of(symbol)
        hedge = self._hedge
        move = _Move(
            symbol, spell, held, None, [], mark, clock.date, clock.last_close, [], [], [], []
        )
        if held or long or short:
            assert mark is not None  # a held or seeded position has a mark
            if ratio != 1:
                whole = (held * ratio).to_integral_value(rounding=ROUND_DOWN)
                if hedge is not None:
                    split = CorporateAction(symbol, spell.end, ActionType.SPLIT, ratio)
                    self._scale_legs(split, whole, mark / ratio)
                if long > 0 and clock.has_locks:
                    after = max(whole, _ZERO) if hedge is None else hedge.legs(symbol)[0]
                    clock.scale_locks(ratio, long, after, None)
            move.position = portfolio.detach(symbol)
            if hedge is not None:
                for side in (Side.BUY, Side.SELL):
                    leg = hedge.leg(symbol, side)
                    if leg.quantity:
                        move.legs.append((side, leg.quantity, leg.price))
                hedge.flatten(symbol)
            move.lots, move.listing_lots = clock.lots, clock.listing_lots
            clock.lots, clock.listing_lots = [], []
        move.rights = self._take_rights(symbol)
        move.slices = self._benchmark.leave(symbol, ratio)
        return move

    def _own_history(self, symbol: str, spell: Listing) -> bool:
        """Whether the actions of ``symbol`` dated before the end of ``spell`` are its holders':
        always for a listing of ``symbol`` itself.  For the listing of a successor without data
        that the position of ``symbol`` follows (:meth:`_follow`; from ``spell.start`` on) they
        are, unless another security is listed under ``symbol`` from then on and the shares do
        not come back to ``symbol``: the actions filed under the ticker are then that security's
        history (which its own holders receive under its earlier ticker)."""
        if spell.symbol == symbol or spell.successor == symbol:
            return True
        universe = self._config.universe
        assert universe is not None
        return not any(s.start >= spell.start for s in universe.listings(symbol))

    def _arrive(self, move: _Move) -> None:
        """Second half of a ticker change (:meth:`_leave`): what left ``move.symbol`` joins its
        successor, without a fill, fee or tax; a fraction of a share is paid in cash at the last
        mark, as in a split, and unpaid subscription rights become rights to the successor's
        shares (:meth:`_give_rights`).

        A successor that already trades applies its own actions dated before the change first
        (its holders' entitlements; the converted shares join after them).  A successor with
        nothing of its current security yet (:meth:`_fresh`: a new ticker, or one an earlier
        security used) continues the old ticker's last close (divided by the ratio) and its date,
        so its first bar has a price band and its ex-dates a reference, and it starts from the
        old ticker's mark; its own actions dated before the change are history and never reach
        the converted shares (:meth:`_drop_history`).  Actions of the old ticker dated on or
        after the change are not applied; a warning names those the successor has no copy of
        (:meth:`_unapplied`)."""
        symbol, spell = move.symbol, move.spell
        new = spell.successor
        assert new is not None and spell.end is not None
        end, ratio = spell.end, spell.share_ratio
        portfolio = self._portfolio
        clock = self._clocks[new]
        fresh = self._fresh(new, end)
        dropped: list[CorporateAction] = []
        if fresh:
            dropped = self._drop_history(new, end)
            clock.date = move.last_date
            clock.reference = None
            clock.last_close = None if move.last_close is None else move.last_close / ratio
        else:
            self._settle_actions(new, end)
        self._joined[new] = end
        self._unapplied(symbol, new, end, dropped)
        self._benchmark.join(new, move.slices)
        mark = move.mark
        if mark is not None and (fresh or portfolio.mark_of(new) is None):
            portfolio.mark_bar_closes({new: mark / ratio})
        self._give_rights(new, ratio, move.rights)
        if move.position is None:
            return
        assert mark is not None
        price = mark / ratio  # the last mark per successor share
        held = move.held
        whole = (held * ratio).to_integral_value(rounding=ROUND_DOWN)
        paid = portfolio.attach(move.position, new, ratio, price)
        if held:
            self._record("successor", symbol, new, held, whole, price, paid)
        if self._hedge is not None:
            multiplier = self._instruments[new].multiplier
            for side, quantity, entry in move.legs:
                self._hedge.apply(new, side, quantity, entry, multiplier)
        clock.lots.extend(move.lots)
        clock.listing_lots.extend(move.listing_lots)
        fraction = f"; {paid} paid for a fraction of a share" if paid else ""
        name = symbol if spell.symbol == symbol else f"{symbol} (as {spell.symbol})"
        self._delist_warnings.append(
            f"{name} became {new} on {end}: {held} shares are now {whole} {new}{fraction}"
        )

    def _fresh(self, new: str, end: date) -> bool:
        """Whether ``new`` has nothing of its current security when shares convert into it on
        ``end``: neither a bar nor shares converted into it since the end of an earlier listing
        under the ticker (or none at all)."""
        seen = [d for d in (self._clocks[new].date, self._joined.get(new)) if d is not None]
        return not seen or self._reused(new, max(seen), end)

    def _reused(self, new: str, last: date, end: date) -> bool:
        """Whether what ``new`` had up to ``last`` (a bar, or shares converted into it) belongs to
        an earlier security under the same ticker: one of its listings ended (paid out or
        converted) after that and by ``end``."""
        universe = self._config.universe
        assert universe is not None
        return any(s.end is not None and last < s.end <= end for s in universe.ends(new))

    def _drop_history(self, new: str, end: date) -> list[CorporateAction]:
        """``new`` continues another ticker from ``end`` with no bar of its own security yet: its
        pending actions dated before ``end`` happened before the shares were ``new``'s (vendors
        file a renamed company's history under its current ticker; the old ticker's actions are
        what its holders received).  They are dropped and returned."""
        todo = self._actions.get(new, [])
        dropped = []
        while todo and todo[0].ex_date < end:
            dropped.append(todo.pop(0))
        return dropped

    def _unapplied(
        self, symbol: str, new: str, end: date, dropped: Sequence[CorporateAction]
    ) -> None:
        """Warn about the actions that reach no shares at the change of ``symbol`` into ``new``
        on ``end``: ``dropped`` actions of ``new`` dated inside the run that ``symbol`` has no
        action of the same type and date for, and ``symbol``'s actions dated on or after
        ``end`` (and before another security takes the ticker) that ``new`` has no copy of."""
        universe = self._config.universe
        assert universe is not None
        start = self._local_date(self._data.timeline[0], self._clocks[new].tz)
        again = next((s.start for s in universe.listings(symbol) if s.start >= end), None)
        actions = self._config.corporate_actions
        old_kinds = {(a.type, a.ex_date) for a in actions if a.symbol == symbol}
        new_kinds = {(a.type, a.ex_date) for a in actions if a.symbol == new}
        missed = [
            f"{new} {a.type.value} {a.ex_date}"
            for a in dropped
            if a.ex_date >= start and (a.type, a.ex_date) not in old_kinds
        ]
        missed += [
            f"{symbol} {a.type.value} {a.ex_date}"
            for a in self._actions.get(symbol, [])
            if (a.type, a.ex_date) not in new_kinds and (again is None or a.ex_date < again)
        ]
        if missed:
            self._action_warnings.append(
                f"{symbol} became {new} on {end}: {', '.join(missed)} not applied (actions "
                f"dated before the change belong under {symbol}, later ones under {new})"
            )

    def _follow(self, symbol: str, spell: Listing, held: Decimal | None) -> None:
        """``spell`` turned ``symbol`` into a successor without data in the run, so the position
        (``held``; ``None`` when nothing is held) stays ``symbol``'s, valued at its last price,
        until the successor's own listing ends: then the shares follow it, the ratios
        multiplied, into a further successor (``symbol`` itself included) or to its payout.  That
        end is planned as an end of ``symbol`` at the first bar dated on or after it (a payout
        after the data settles at the end of the data; a further change after the data is not
        applied).  When another security takes the ticker ``symbol`` before that, the position
        is paid out now at its last price, which would not price it then.  A held position is
        named in a warning."""
        new = spell.successor
        universe = self._config.universe
        assert new is not None and spell.end is not None and universe is not None
        end, ratio = spell.end, spell.share_ratio
        since = end if spell.symbol == symbol else spell.start  # the shares left ``symbol``
        onward = next((s for s in universe.ends(new) if s.end is not None and s.end > end), None)
        stop = None if onward is None else onward.end
        again = next((s.start for s in universe.listings(symbol) if s.start >= end), None)
        if again is not None and (stop is None or again < stop):
            mark = self._portfolio.mark_of(symbol)
            pay = replace(spell, successor=None, ratio=None, delist_value=mark)
            self._liquidate(
                symbol,
                pay,
                basis=f"its last price: it became {new}, which has no data in this run, and "
                f"{symbol} is listed again on {again}",
            )
            return
        until = ""
        if onward is not None and stop is not None:
            # the successor's own listing from the day the shares left ``symbol``, its ratio and
            # payoff per share of ``symbol``
            through = replace(
                onward,
                start=since,
                ratio=None if onward.successor is None else ratio * onward.share_ratio,
                delist_value=None if onward.delist_value is None else onward.delist_value * ratio,
            )
            timeline = self._data.timeline
            tz = self._tz_of(symbol)
            for ts in timeline[bisect_left(timeline, self._ts) :]:
                if self._local_date(ts, tz) >= stop:
                    self._delist_at.setdefault(ts, []).append((symbol, through))
                    break
            else:
                if through.successor is None:
                    self._delist_end.append((symbol, through))
            until = (
                f" until {new}'s listing ended on {stop}"
                if onward.successor is None
                else f" until {new} became {onward.successor} on {stop}"
            )
        if held is not None:
            name = symbol if spell.symbol == symbol else f"{symbol} (as {spell.symbol})"
            self._delist_warnings.append(
                f"{name} became {new} on {end}, but {new} has no data in this run: "
                f"the position ({held}) stays {symbol}{until}, valued at its last price"
            )

    def _take_rights(self, symbol: str) -> list[tuple[CorporateAction, Decimal, str]]:
        """Take the unpaid subscription rights of ``symbol`` out of the account (its ticker
        changes; :meth:`_give_rights` hands them on)."""
        portfolio = self._portfolio
        taken, kept = [], []
        for entry in self._payments_due:
            action, amount, _ = entry
            if action.symbol != symbol or action.type is not ActionType.RIGHTS:
                kept.append(entry)
                continue
            assert action.price is not None
            portfolio.drop_right(symbol, amount, action.price)
            taken.append(entry)
        self._payments_due = kept
        return taken

    def _give_rights(
        self, new: str, ratio: Decimal, rights: Sequence[tuple[CorporateAction, Decimal, str]]
    ) -> None:
        """Unpaid subscription ``rights`` of a ticker that became ``new`` become rights to
        ``ratio`` times as many shares of ``new`` (whole shares; a fraction of a share lapses)
        at the subscription price divided by ``ratio``, paid on the same date."""
        for action, amount, how in rights:
            assert action.price is not None
            shares = (amount * ratio).to_integral_value(rounding=ROUND_DOWN)
            if shares > 0:
                moved = replace(action, symbol=new, price=action.price / ratio)
                assert moved.price is not None
                self._portfolio.add_right(new, shares, moved.price)
                self._payments_due.append((moved, shares, how))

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
        price (already booked as the day's variation).  Under ``oms="hedging"`` each leg closes
        by its own fill (long first), so the expiry tax is due on the contracts of both legs."""
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, "contract expired")
        if self._hedge is None:
            closes = [self._portfolio.position(symbol).quantity]
        else:
            long, short = self._hedge.legs(symbol)
            closes = [long, -short]
            self._hedge.flatten(symbol)
        for held in closes:
            if held == 0:
                continue
            tax = _ZERO
            if self._config.cost is None:  # the venue fee schedule is in use
                multiplier = self._instruments[symbol].multiplier
                tax = expiry_tax(self._rules_of(symbol), held, price, multiplier)
            shown = f"; income tax {tax}" if tax else ""
            self._futures_warnings.append(
                f"{symbol} expired on {self._today}: closed {held} at {price} ({basis}){shown}"
            )
            self._synthetic_close(symbol, held, price, "expiry", "expired", tax)

    def _unsettled_contracts(self) -> dict[str, str]:
        """Futures contracts still held at the end of the run although their bars ended before
        the run did, each with its warning.  (A known expiry inside the run always settles: at
        the end of its date, or of the first later date with a bar.)"""
        acct = self._acct
        if acct is None or acct.futures is None:
            return {}
        out: dict[str, str] = {}
        for symbol in acct.futures_symbols:
            held = self._portfolio.position(symbol).quantity
            if held == 0:
                continue
            zone = self._tz_of(symbol)
            end = self._local_date(self._ts, zone)
            last = self._data.last_bar(symbol, self._ts)
            if last is None or self._local_date(last.ts_ns, zone) >= end:
                continue
            expiry = acct.futures.expiry_of(symbol)
            known = "no expiry is known" if expiry is None else f"its expiry is {expiry}"
            out[symbol] = (
                f"{symbol}: futures position {held} was never settled: its last bar is from "
                f"{self._local_date(last.ts_ns, zone)}, the run ends on {end} and {known}; it is "
                "marked at its last close (give futures.expiries and final_prices)"
            )
        return out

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
        self._payments_due.append((action, shares, policy))

    def _pay_due(self) -> None:
        """Book every payment whose date has arrived: rights (subscribe / sell) and deferred
        cash dividends."""
        keep = []
        for entry in self._payments_due:
            action, amount, how = entry
            if self._today < action.pays_on:
                keep.append(entry)
            elif action.type is ActionType.CASH_DIVIDEND:
                self._pay_dividend(action.symbol, amount)
            else:
                self._settle_right(action, amount, how)
        self._payments_due = keep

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
            self._action_warnings.append(
                f"{symbol} rights {action.ex_date}: cash covers {affordable} of {shares} new "
                "shares; the rest lapsed"
            )
        if affordable <= 0:
            return
        self._reinvest(symbol, affordable, price, "rights")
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
        (reduce-only market orders tagged ``margin_call``, so every venue rule still applies: of
        unsettled shares the settled part is sold and the rest waits)."""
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
                OrderSpec(reduce_only=True),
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
