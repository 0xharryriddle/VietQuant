"""Account-level cash flows of the bar engine: financing, T+n cash settlement, FOL room, futures
settlement, external cash flows and the margin check.

:class:`BarAccount` is created by the engine only when a related option is on; it owns the
records (:attr:`ledger`, :attr:`margin_events`, :attr:`warnings`) and every rule here is
documented in ``docs/financing.md``.  It never submits orders: the engine turns its margin
requests and roll triggers into ordinary orders so that venue rules still apply.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.backtest.financing import LedgerEntry, SettlementLedger, accrual
from vietquant.backtest.margin import MarginEvent, MarginItem, MarginPolicy, assess
from vietquant.core.domain import Fill, Instrument, Side
from vietquant.data.fol import ForeignRoomRecord, RoomLedger, RoomRejected
from vietquant.markets.base import MarketRules
from vietquant.markets.vn_history import share_release

if TYPE_CHECKING:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.portfolio import Portfolio

_ZERO = Decimal(0)
_ONE = Decimal(1)


@dataclass(frozen=True, slots=True)
class ForeignAccount:
    """The account is a foreign investor: buys of the listed symbols need FOL room.

    ``rooms`` maps a symbol to its starting room in shares (an ``int``, a
    :class:`~vietquant.data.fol.RoomLedger` whose current room and cap are copied, or a
    :class:`~vietquant.data.fol.ForeignRoomRecord`).  Room follows the KRX rules of
    :class:`RoomLedger`: it is taken when a buy order is first accepted by a bar, returned when
    the order ends unfilled and released when a sale settles.  Symbols not listed are
    unconstrained."""

    rooms: Mapping[str, int | RoomLedger | ForeignRoomRecord]

    def ledgers(self) -> dict[str, RoomLedger]:
        out: dict[str, RoomLedger] = {}
        for symbol, room in self.rooms.items():
            if isinstance(room, RoomLedger):
                out[symbol] = RoomLedger(room.room, cap=room.cap)
            elif isinstance(room, ForeignRoomRecord):
                out[symbol] = RoomLedger.from_record(room)
            else:
                out[symbol] = RoomLedger(room)
        return out


class BarAccount:
    """Cash-flow bookkeeping around a :class:`Portfolio` (see the module docstring)."""

    def __init__(
        self,
        config: BacktestConfig,
        portfolio: Portfolio,
        instruments: Mapping[str, Instrument],
        rules_of: Callable[[str], MarketRules | None],
        futures_symbols: frozenset[str],
    ) -> None:
        self.config = config
        self.portfolio = portfolio
        self._instruments = instruments
        self._rules_of = rules_of
        self.financing = config.financing
        self.settlement = config.cash_settlement
        self.margin: MarginPolicy | None = config.margin
        self.futures = config.futures
        self.futures_symbols = tuple(sorted(futures_symbols))
        self.ledger: list[LedgerEntry] = []
        self.margin_events: list[MarginEvent] = []
        self.warnings: list[str] = []
        self.flows: list[Decimal] = []
        self.unsettled: list[Decimal] = []
        self.expired: dict[str, date] = {}
        self.rooms: dict[str, RoomLedger] = (
            {} if config.foreign is None else config.foreign.ledgers()
        )
        self._reserved: set[int] = set()
        self._last_date: date | None = None
        self._prev_ts: int | None = None
        self._flow_plan = sorted(config.cash_flows.items())
        self._flow_next = 0
        self._advance: list[tuple[int, Decimal, Decimal]] | None = None
        if self.settlement is not None:
            portfolio.settlement = SettlementLedger()

    # -- records -------------------------------------------------------------------------

    def entry(
        self, ts: int, kind: str, amount: Decimal, symbol: str = "", detail: str = ""
    ) -> None:
        self.ledger.append(LedgerEntry(ts, kind, amount, symbol, detail))

    # -- start of bar ----------------------------------------------------------------------

    def begin_bar(self, ts: int, today: date, closes: Mapping[str, Decimal]) -> None:
        """Release settled cash and FOL room, accrue interest / borrow fees for the calendar days
        since the previous bar date, and book perpetual funding falling in ``(previous, now]``."""
        p = self.portfolio
        if p.settlement is not None:
            p.settlement.release(today)
        for ledger in self.rooms.values():
            ledger.settle(today)
        last = self._last_date
        if self.financing is not None:
            if last is not None and today > last:
                self._accrue(ts, last, (today - last).days)
            if self._prev_ts is not None:
                self._funding(ts, closes)
        if last is None or today > last:
            self._last_date = today
        self._prev_ts = ts

    def _accrue(self, ts: int, last: date, days: int) -> None:
        fin = self.financing
        assert fin is not None
        p = self.portfolio
        cash = p.cash
        if cash < 0:
            fee = accrual(-cash, fin.margin_apr.at(last), days, fin.day_count)
            if fee:
                p.charge(-fee)
                self.entry(ts, "margin_interest", -fee, detail=f"{-cash} for {days} d")
        elif cash > 0:
            earned = accrual(cash, fin.cash_apr.at(last), days, fin.day_count)
            if earned:
                p.charge(earned)
                self.entry(ts, "cash_interest", earned, detail=f"{cash} for {days} d")
        for position in p.positions:
            if position.quantity >= 0:
                continue
            rate = fin.borrow_rate(position.symbol, last)
            if rate == 0:
                continue
            value = abs(p.market_value(position.symbol))
            fee = accrual(value, rate, days, fin.day_count)
            p.charge(-fee)
            self.entry(ts, "borrow_fee", -fee, position.symbol, f"{value} for {days} d")

    def _funding(self, ts: int, closes: Mapping[str, Decimal]) -> None:
        fin = self.financing
        assert fin is not None and self._prev_ts is not None
        p = self.portfolio
        for symbol, schedule in sorted(fin.funding.items()):
            quantity = p.position(symbol).quantity  # carried into this bar
            if quantity == 0:
                continue
            mult = self._instruments[symbol].multiplier
            for at, rate in schedule.events(self._prev_ts, ts):
                mark = closes.get(symbol) if at == ts else None
                if mark is None:
                    mark = p.mark_of(symbol)
                if mark is None or rate == 0:
                    continue
                payment = -quantity * mark * mult * rate  # longs pay a positive rate
                p.charge(payment)
                self.entry(at, "funding", payment, symbol, f"rate {rate} on {quantity}")

    # -- cash settlement ------------------------------------------------------------------

    def _settle_days(self, rules: MarketRules | None) -> int:
        if self.settlement is None or rules is None or rules.margin is not None:
            return 0
        days = self.settlement.days
        return rules.settlement_days if days is None else days

    def _proceeds_due(self, rules: MarketRules, today: date) -> date:
        """Date the proceeds of a sale on ``today`` settle: ``CashSettlement.days`` trading days
        on, else the cycle the venue applied to that trade date
        (:func:`~vietquant.markets.vn_history.share_release`, so the sales of 2022-08-25 and
        2022-08-26 on the Vietnamese stock venues settle T+2, not T+3)."""
        assert self.settlement is not None
        days = self.settlement.days
        if days is None:
            return share_release(rules, today).day
        return rules.calendar.add_trading_days(today, days)

    def settlement_issue(
        self, fill: Fill, rules: MarketRules | None, today: date, leverage: Decimal
    ) -> str:
        """Reason a buy cannot be funded by settled cash (and the advance), else ``""``.

        ``leverage`` is the largest ``requirement / equity`` the risk rules allow; the part above
        one is the borrowing allowance (``(leverage - 1) * equity`` before the fill)."""
        self._advance = None
        n = self._settle_days(rules)
        if n <= 0 or fill.side is not Side.BUY:
            return ""
        p = self.portfolio
        ledger = p.settlement
        assert ledger is not None and self.settlement is not None
        mult = self._instruments[fill.symbol].multiplier
        cost = fill.quantity * fill.price * mult + fill.fee
        settled = p.cash - ledger.unsettled
        # a dividend not paid yet is neither settled cash nor collateral for the allowance
        usable = p.equity - max(p.dividends_receivable, _ZERO)
        allowance = max(usable, _ZERO) * max(leverage - _ONE, _ZERO)
        short = cost - settled - allowance
        if short <= 0:
            return ""
        apr = self.settlement.advance_fee_apr
        reason = f"insufficient settled cash (T+{n} sale proceeds are not yet available)"
        if apr is None:
            return reason
        basis = self.settlement.day_count
        draws, left = ledger.plan(short, lambda due: apr * (due - today).days / basis)
        if left > 0:
            return reason + " even with a cash advance"
        self._advance = draws
        return ""

    def after_fill(
        self, fill: Fill, before: Decimal, rules: MarketRules | None, today: date, ts: int
    ) -> None:
        """Book the advance a checked buy used and record the proceeds of a sale as unsettled."""
        p = self.portfolio
        ledger = p.settlement
        if ledger is None:
            return
        if self._advance:
            fee = sum((f for _, _, f in self._advance), _ZERO)
            drawn = sum((d for _, d, _ in self._advance), _ZERO)
            ledger.apply(self._advance)
            if fee:
                p.charge(-fee)
                self.entry(ts, "advance_fee", -fee, fill.symbol, f"advanced {drawn}")
            self._advance = None
        n = self._settle_days(rules)
        if n > 0 and fill.side is Side.SELL and before > 0 and rules is not None:
            closed = min(fill.quantity, before)
            mult = self._instruments[fill.symbol].multiplier
            proceeds = closed * fill.price * mult - fill.fee * closed / fill.quantity
            ledger.add(self._proceeds_due(rules, today), proceeds)

    # -- foreign room ---------------------------------------------------------------------

    def reserve_room(self, order_id: int, symbol: str, quantity: Decimal) -> str:
        """Take FOL room for a buy order; the rejection reason or ``""``."""
        ledger = self.rooms.get(symbol)
        if ledger is None:
            return ""
        if quantity != quantity.to_integral_value():
            return "foreign room needs whole-share quantities"
        try:
            ledger.buy_order(str(order_id), int(quantity))
        except RoomRejected as exc:
            return str(exc)
        self._reserved.add(order_id)
        return ""

    def amend_room(self, order_id: int, symbol: str, quantity: Decimal) -> str:
        ledger = self.rooms.get(symbol)
        if ledger is None or order_id not in self._reserved:
            return ""
        try:
            ledger.amend_order(str(order_id), int(quantity))
        except (RoomRejected, ValueError) as exc:
            return str(exc)
        return ""

    def room_filled(self, order_id: int, symbol: str, quantity: Decimal) -> None:
        if order_id in self._reserved:
            self.rooms[symbol].fill(str(order_id), int(quantity))

    def room_release(self, order_id: int, symbol: str) -> None:
        """The order ended: its unfilled remainder returns to the room."""
        if order_id in self._reserved:
            self._reserved.discard(order_id)
            self.rooms[symbol].cancel_order(str(order_id))

    def room_sold(
        self, fill: Fill, before: Decimal, rules: MarketRules | None, today: date
    ) -> None:
        ledger = self.rooms.get(fill.symbol)
        if ledger is None or fill.side is not Side.SELL or before <= 0:
            return
        closed = min(fill.quantity, before)
        if closed != closed.to_integral_value():
            return
        n = 0 if rules is None else rules.settlement_days
        due = today if rules is None or n == 0 else share_release(rules, today).day
        ledger.sell(int(closed), due)

    # -- futures --------------------------------------------------------------------------

    def futures_eod(
        self, ts: int, today: date, closes: Mapping[str, Decimal]
    ) -> list[tuple[str, Decimal, str]]:
        """Daily variation at the end of ``today``; returns the contracts expiring now as
        ``(symbol, final settlement price, basis)`` (their position is already settled at it)."""
        cfg = self.futures
        assert cfg is not None
        p = self.portfolio
        expiring: list[tuple[str, Decimal, str]] = []
        for symbol in self.futures_symbols:
            if symbol in self.expired:
                continue
            quantity = p.position(symbol).quantity
            close = closes.get(symbol)
            if close is None:
                close = p.mark_of(symbol)
            expiry = cfg.expiry_of(symbol)
            if expiry is not None and today >= expiry:
                self.expired[symbol] = today
                if close is None:
                    continue
                price, basis = cfg.final_price(symbol, expiry, close)
                if quantity != 0:
                    variation = p.settle_variation(symbol, price)
                    self.entry(ts, "variation", variation, symbol, f"final settlement {price}")
                    expiring.append((symbol, price, basis))
                continue
            if quantity != 0 and close is not None:
                price = cfg.settle_price(symbol, today, close)
                variation = p.settle_variation(symbol, price)
                self.entry(ts, "variation", variation, symbol, f"settlement {price}")
        return expiring

    # -- external flows -------------------------------------------------------------------

    def apply_flows(self, ts: int, today: date) -> Decimal:
        """Deposit / withdraw every flow dated on or before ``today`` (once); returns the net."""
        net = _ZERO
        while (
            self._flow_next < len(self._flow_plan) and self._flow_plan[self._flow_next][0] <= today
        ):
            day, amount = self._flow_plan[self._flow_next]
            self._flow_next += 1
            self.portfolio.deposit(amount)
            self.entry(ts, "deposit" if amount > 0 else "withdrawal", amount, detail=str(day))
            net += amount
        self.flows.append(net)
        return net

    # -- margin ---------------------------------------------------------------------------

    def margin_items(self) -> list[MarginItem]:
        policy = self.margin
        assert policy is not None
        p = self.portfolio
        items = []
        for position in p.positions:
            symbol = position.symbol
            rules = self._rules_of(symbol)
            instrument = self._instruments[symbol]
            mark = p.mark_of(symbol)
            assert mark is not None
            _, maintenance = policy.rates(None if rules is None else rules.margin)
            items.append(
                MarginItem(
                    symbol,
                    position.quantity,
                    mark,
                    instrument.multiplier,
                    position.quantity * (mark - position.avg_price) * instrument.multiplier,
                    maintenance,
                    self.lot_of(symbol),
                )
            )
        return items

    def lot_of(self, symbol: str) -> Decimal:
        """Smallest forced-order step: the instrument's lot, or the venue's board lot if larger
        (the engine rounds a ruled order down to board lots, so a plan in smaller steps would
        under-liquidate)."""
        lot = self._instruments[symbol].lot_size
        rules = self._rules_of(symbol)
        return lot if rules is None else max(lot, rules.lot_size)

    def initial_rate(self, symbol: str) -> Decimal:
        policy = self.margin
        assert policy is not None
        rules = self._rules_of(symbol)
        return policy.rates(None if rules is None else rules.margin)[0]

    def assess(self, equity: Decimal, items: list[MarginItem]) -> Any:
        assert self.margin is not None
        return assess(self.margin, equity, items)
