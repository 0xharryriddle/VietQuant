"""Single-currency account: positions, realized/unrealized PnL, cash, fees, settlement, margin.

Model (exact ``Decimal``, one account currency; multi-currency is not modelled, so every
instrument's rules must quote the account currency):

* **Cash products** (``rules.margin is None``): a fill moves ``quantity * price * multiplier``
  of cash immediately; equity is ``cash + sum(quantity * mark * multiplier)``.
* **Margined products** (futures, perpetuals; ``rules.margin`` set): a fill moves no notional
  cash.  Realized PnL is credited to cash when a position is reduced; unrealized PnL is part of
  equity.  ``margin_used = sum(|quantity| * mark * multiplier * margin)``.
  :meth:`Accounting.settle_variation` optionally books daily mark-to-market into cash and
  resets average prices to the settlement price.
* Average-cost positions; a flip through zero resets the average price to the fill price.
* **T+n settlement** (``rules.settlement_days > 0``): bought quantity is *unsettled* until the
  start (venue-local midnight) of the ``n``-th trading day after the fill, per the calendar;
  sale proceeds are *unsettled cash* until then.  ``sellable`` / ``settled`` quantity is what the
  risk engine uses to block sells of shares not yet delivered; ``buying_power`` excludes
  unsettled proceeds.  A sell consumes settled quantity first.

Identities (checked by the tests): ``equity == cash + market value`` for cash products and
``equity == initial_cash + realized_pnl + unrealized_pnl - fees_paid + financing_net`` for every
product (``financing_net``: interest, borrow fees, funding and advance fees booked through
:meth:`Accounting.accrue_financing`, :meth:`~Accounting.settle_funding` and
:meth:`~Accounting.advance_cash`, which follow :mod:`vietquant.backtest.financing`; margin state
comes from :meth:`~Accounting.margin_status` and :meth:`~Accounting.liquidation_requests`).
Marks are the last trade/bar/fill price pushed through :meth:`mark`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal

from vietquant.backtest.financing import Financing, SettlementLedger, accrual
from vietquant.backtest.margin import (
    MarginItem,
    MarginPolicy,
    MarginRequest,
    MarginStatus,
    assess,
    plan_liquidation,
)
from vietquant.core.domain import Side, from_ns, to_ns
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, latest_rules, rules_on
from vietquant.runtime.events import AccountEvent, Event, FillEvent, PositionEvent

_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    instrument: str
    quantity: Decimal
    average_price: Decimal
    realized_pnl: Decimal
    settled: Decimal
    mark: Decimal | None
    multiplier: Decimal

    @property
    def unrealized_pnl(self) -> Decimal:
        if self.mark is None or self.quantity == 0:
            return _ZERO
        return self.quantity * (self.mark - self.average_price) * self.multiplier

    @property
    def market_value(self) -> Decimal:
        if self.mark is None:
            return _ZERO
        return self.quantity * self.mark * self.multiplier


class _Position:
    __slots__ = ("average_price", "lots", "quantity", "realized_pnl")

    def __init__(self) -> None:
        self.quantity = _ZERO
        self.average_price = _ZERO
        self.realized_pnl = _ZERO
        self.lots: list[list] = []  # [due_ns, quantity] of unsettled bought quantity


class Accounting:
    """The ledger of one trading account."""

    def __init__(
        self,
        initial_cash: Decimal,
        currency: str,
        rules_of: Callable[[str], MarketRules | Rulebook],
    ) -> None:
        if (
            not isinstance(initial_cash, Decimal)
            or not initial_cash.is_finite()
            or initial_cash < 0
        ):
            raise ValueError("initial_cash must be a nonnegative finite Decimal")
        if not currency:
            raise ValueError("currency must be nonempty")
        self.initial_cash = initial_cash
        self.currency = currency
        self.cash = initial_cash
        self.fees_paid = _ZERO
        # Marks, margin and currency use the latest version (they are one value per rulebook);
        # a fill is booked under the version in force on its venue-local date.
        self._source_of = rules_of
        self._rules_of = lambda instrument: latest_rules(rules_of(instrument))
        self._positions: dict[str, _Position] = {}
        self._marks: dict[str, Decimal] = {}
        self._ledger = SettlementLedger()  # unsettled sale proceeds by due timestamp (ns)
        self._next_due: int | None = None
        self.financing_net = _ZERO  # interest, borrow fees, funding and advance fees (credits +)
        self.advance_fees = _ZERO

    # -- fills and marks --------------------------------------------------------------

    def rules(self, instrument: str) -> MarketRules:
        rules = self._rules_of(instrument)
        if rules.currency != self.currency:
            raise ValueError(
                f"{instrument} is quoted in {rules.currency} but the account currency is "
                f"{self.currency} (multi-currency accounts are not supported)"
            )
        return rules

    def apply_fill(self, fill: FillEvent) -> list[Event]:
        """Book one execution; returns the resulting ``PositionEvent`` and ``AccountEvent``."""
        rules = self.rules(fill.instrument)
        source = self._source_of(fill.instrument)
        if isinstance(source, Rulebook):
            day = from_ns(fill.ts_init).astimezone(rules.calendar.tz).date()
            rules = rules_on(source, day)
        mult = rules.multiplier
        pos = self._positions.get(fill.instrument)
        if pos is None:
            pos = self._positions[fill.instrument] = _Position()
        delta = fill.quantity * fill.side.sign
        old, price = pos.quantity, fill.price
        new = old + delta
        realized = _ZERO
        if old == 0 or (old > 0) == (delta > 0):
            pos.average_price = (abs(old) * pos.average_price + abs(delta) * price) / abs(new)
        else:
            closed = min(abs(old), abs(delta))
            realized = closed * (price - pos.average_price) * (1 if old > 0 else -1) * mult
            if new == 0:
                pos.average_price = _ZERO
            elif (new > 0) != (old > 0):
                pos.average_price = price
        pos.quantity = new
        pos.realized_pnl += realized
        margined = rules.margin is not None
        if margined:
            self.cash += realized - fill.fee
        else:
            self.cash -= delta * price * mult + fill.fee
        self.fees_paid += fill.fee
        self._marks[fill.instrument] = price
        if rules.settlement_days > 0 and not margined:
            self._settlement_ledger(rules, fill, pos, old, new)
        return [
            self._position_event(fill.instrument, fill.ts_init),
            self.account_event(fill.ts_init),
        ]

    def _settlement_ledger(
        self, rules: MarketRules, fill: FillEvent, pos: _Position, old: Decimal, new: Decimal
    ) -> None:
        due = _due_ns(rules, fill.ts_init)
        if fill.side is Side.BUY:
            added = new - max(old, _ZERO)  # shares bought on top of any long already held
            if added > 0 and new > 0:
                pos.lots.append([due, min(added, fill.quantity)])
                self._arm(due)
        else:
            proceeds = fill.quantity * fill.price * rules.multiplier - fill.fee
            self._ledger.add(due, proceeds)
            self._arm(due)
            keep = max(new, _ZERO)
            excess = sum((lot[1] for lot in pos.lots), _ZERO) - keep
            while excess > 0 and pos.lots:  # sells consume settled shares first, then newest
                lot = pos.lots[-1]
                cut = min(lot[1], excess)
                lot[1] -= cut
                excess -= cut
                if lot[1] == 0:
                    pos.lots.pop()

    def _arm(self, due: int) -> None:
        if self._next_due is None or due < self._next_due:
            self._next_due = due

    def mark(self, instrument: str, price: Decimal) -> None:
        """Set the mark used for unrealized PnL and exposure."""
        self._marks[instrument] = price

    @property
    def next_settlement_ns(self) -> int | None:
        """When the next lot or cash proceeds settle (``None`` if nothing is pending)."""
        return self._next_due

    def seed(self, cash: Decimal, positions: Iterable[PositionEvent] = ()) -> None:
        """Start from an existing account (a broker's cash and positions) instead of flat.

        Positions are taken as fully settled and marked at their average price;
        ``initial_cash`` becomes the seeded equity so the PnL identities keep holding.
        Only legal before any fill."""
        if self._positions or self.fees_paid != 0:
            raise RuntimeError("seed is only allowed on a fresh ledger")
        self.cash = cash
        for report in positions:
            if report.quantity == 0:
                continue
            pos = _Position()
            pos.quantity = report.quantity
            pos.average_price = report.average_price
            self._positions[report.instrument] = pos
            self._marks[report.instrument] = report.average_price
        self.initial_cash = self.equity

    def on_time(self, now_ns: int) -> list[Event]:
        """Release lots and proceeds that settle at or before ``now_ns``."""
        if self._next_due is None or now_ns < self._next_due:
            return []
        touched: list[str] = []
        for instrument, pos in self._positions.items():
            kept = [lot for lot in pos.lots if lot[0] > now_ns]
            if len(kept) != len(pos.lots):
                pos.lots = kept
                touched.append(instrument)
        self._ledger.release(now_ns)
        self._next_due = self._recompute_due()
        events: list[Event] = [self._position_event(i, now_ns) for i in touched]
        events.append(self.account_event(now_ns))
        return events

    def settle_variation(self, prices: Mapping[str, Decimal], ts_ns: int) -> list[Event]:
        """Daily mark-to-market of margined positions at ``prices``: variation margin is
        credited to cash and realized PnL, and average prices reset to the settlement price."""
        events: list[Event] = []
        for instrument, price in sorted(prices.items()):
            pos = self._positions.get(instrument)
            rules = self.rules(instrument)
            if rules.margin is None:
                raise ValueError(f"{instrument} is not a margined product")
            self._marks[instrument] = price
            if pos is None or pos.quantity == 0:
                continue
            variation = pos.quantity * (price - pos.average_price) * rules.multiplier
            self.cash += variation
            pos.realized_pnl += variation
            pos.average_price = price
            events.append(self._position_event(instrument, ts_ns))
        if events:
            events.append(self.account_event(ts_ns))
        return events

    # -- financing, cash advance and margin (same rules as the bar engine) ----------------

    def accrue_financing(
        self, financing: Financing, last_day: date, today: date, ts_ns: int
    ) -> list[Event]:
        """Interest, cash interest and borrow fees for the calendar days ``last_day`` ->
        ``today`` on the balances now held (call it when the date rolls, before the new day's
        fills): ``-cash * margin_apr`` on negative cash, ``cash * cash_apr`` on positive cash and
        ``|market value| * borrow rate`` on shorts, each ``* days / day_count``.  The flows are
        booked to cash and :attr:`financing_net`."""
        days = (today - last_day).days
        if days <= 0:
            return []
        flows = _ZERO
        if self.cash < 0:
            flows -= accrual(
                -self.cash, financing.margin_apr.at(last_day), days, financing.day_count
            )
        elif self.cash > 0:
            flows += accrual(self.cash, financing.cash_apr.at(last_day), days, financing.day_count)
        for instrument, pos in sorted(self._live()):
            if pos.quantity >= 0:
                continue
            rate = financing.borrow_rate(instrument, last_day)
            flows -= accrual(abs(self._value(instrument, pos)), rate, days, financing.day_count)
        return self._book_financing(flows, ts_ns)

    def settle_funding(self, instrument: str, rate: Decimal, ts_ns: int) -> list[Event]:
        """Perpetual funding at ``rate``: ``-quantity * mark * multiplier * rate`` (longs pay a
        positive rate)."""
        pos = self._positions.get(instrument)
        if pos is None or pos.quantity == 0:
            return []
        return self._book_financing(-self._value(instrument, pos) * rate, ts_ns)

    def _book_financing(self, amount: Decimal, ts_ns: int) -> list[Event]:
        if amount == 0:
            return []
        self.cash += amount
        self.financing_net += amount
        return [self.account_event(ts_ns)]

    def advance_cash(
        self, instrument: str, need: Decimal, apr: Decimal, now_ns: int, day_count: int = 365
    ) -> tuple[Decimal, Decimal]:
        """Draw usable cash from unsettled sale proceeds for a fee: advancing ``d`` that settles
        in ``k`` calendar days costs ``d * apr * k / day_count`` and yields ``d`` less that fee.
        Lots are used earliest-due first until ``need`` is covered.  Returns ``(advanced, fee)``
        and books the fee to cash; the part of ``need`` no lot can cover stays unfunded (check
        ``advanced`` against it)."""
        calendar = self.rules(instrument).calendar
        today = from_ns(now_ns).astimezone(calendar.tz).date()

        def factor(due_ns: int) -> Decimal:
            due_day = from_ns(due_ns).astimezone(calendar.tz).date()
            return apr * (due_day - today).days / day_count

        draws, _ = self._ledger.plan(need, factor)
        self._ledger.apply(draws)
        advanced = sum((d for _, d, _ in draws), _ZERO)
        fee = sum((f for _, _, f in draws), _ZERO)
        if fee:
            self._book_financing(-fee, now_ns)
            self.advance_fees += fee
        self._next_due = self._recompute_due()
        return advanced, fee

    def _recompute_due(self) -> int | None:
        dues = [lot[0] for pos in self._positions.values() for lot in pos.lots]
        nd = self._ledger.next_due
        if nd is not None:
            dues.append(nd)
        return min(dues) if dues else None

    def margin_items(self, policy: MarginPolicy) -> list[MarginItem]:
        """Open positions as :class:`~vietquant.backtest.margin.MarginItem` (maintenance
        fractions from ``policy``)."""
        items = []
        for instrument, pos in sorted(self._live()):
            rules = self._rules_of(instrument)
            mark = self._marks[instrument]
            _, maintenance = policy.rates(rules.margin)
            items.append(
                MarginItem(
                    instrument,
                    pos.quantity,
                    mark,
                    rules.multiplier,
                    pos.quantity * (mark - pos.average_price) * rules.multiplier,
                    maintenance,
                    rules.lot_size,
                )
            )
        return items

    def margin_status(self, policy: MarginPolicy) -> MarginStatus:
        """``ok`` / ``warning`` / ``call`` of the book at the current marks."""
        return assess(policy, self.equity, self.margin_items(policy))

    def liquidation_requests(self, policy: MarginPolicy) -> list[MarginRequest]:
        """Forced orders that restore ``equity >= (1 + buffer) * maintenance requirement``."""
        return plan_liquidation(policy, self.equity, self.margin_items(policy))

    # -- queries ----------------------------------------------------------------------

    def position(self, instrument: str) -> PositionSnapshot:
        pos = self._positions.get(instrument)
        rules = self._rules_of(instrument)
        if pos is None:
            return PositionSnapshot(
                instrument,
                _ZERO,
                _ZERO,
                _ZERO,
                _ZERO,
                self._marks.get(instrument),
                rules.multiplier,
            )
        return PositionSnapshot(
            instrument,
            pos.quantity,
            pos.average_price,
            pos.realized_pnl,
            self._settled(pos),
            self._marks.get(instrument),
            rules.multiplier,
        )

    def positions(self) -> list[PositionSnapshot]:
        """Nonzero positions ordered by instrument."""
        return [self.position(i) for i, p in sorted(self._positions.items()) if p.quantity != 0]

    def quantity(self, instrument: str) -> Decimal:
        pos = self._positions.get(instrument)
        return _ZERO if pos is None else pos.quantity

    def settled_quantity(self, instrument: str) -> Decimal:
        """Long quantity that may be sold now (``0`` for flat or short positions)."""
        pos = self._positions.get(instrument)
        return _ZERO if pos is None or pos.quantity <= 0 else self._settled(pos)

    @staticmethod
    def _settled(pos: _Position) -> Decimal:
        if pos.quantity <= 0:
            return pos.quantity
        return pos.quantity - sum((lot[1] for lot in pos.lots), _ZERO)

    def mark_of(self, instrument: str) -> Decimal | None:
        return self._marks.get(instrument)

    def _is_margined(self, instrument: str) -> bool:
        return self._rules_of(instrument).margin is not None

    def _live(self) -> Iterable[tuple[str, _Position]]:
        return ((i, p) for i, p in self._positions.items() if p.quantity != 0)

    def _value(self, instrument: str, pos: _Position) -> Decimal:
        return pos.quantity * self._marks[instrument] * self._rules_of(instrument).multiplier

    @property
    def net_exposure(self) -> Decimal:
        return sum((self._value(i, p) for i, p in self._live()), _ZERO)

    @property
    def gross_exposure(self) -> Decimal:
        return sum((abs(self._value(i, p)) for i, p in self._live()), _ZERO)

    @property
    def unrealized_pnl(self) -> Decimal:
        total = _ZERO
        for i, p in self._live():
            total += p.quantity * (self._marks[i] - p.average_price) * self._rules_of(i).multiplier
        return total

    @property
    def realized_pnl(self) -> Decimal:
        return sum((p.realized_pnl for p in self._positions.values()), _ZERO)

    @property
    def equity(self) -> Decimal:
        total = self.cash
        for i, p in self._live():
            rules = self._rules_of(i)
            mark = self._marks[i]
            if rules.margin is None:
                total += p.quantity * mark * rules.multiplier
            else:
                total += p.quantity * (mark - p.average_price) * rules.multiplier
        return total

    @property
    def margin_used(self) -> Decimal:
        total = _ZERO
        for i, p in self._live():
            rules = self._rules_of(i)
            if rules.margin is not None:
                total += abs(self._value(i, p)) * rules.margin
        return total

    @property
    def unsettled_cash(self) -> Decimal:
        return self._ledger.unsettled

    @property
    def buying_power(self) -> Decimal:
        """Settled cash plus margined unrealized PnL, less margin in use."""
        unrealized_margined = _ZERO
        for i, p in self._live():
            rules = self._rules_of(i)
            if rules.margin is not None:
                unrealized_margined += (
                    p.quantity * (self._marks[i] - p.average_price) * rules.multiplier
                )
        return self.cash - self._ledger.unsettled + unrealized_margined - self.margin_used

    def trial_fill(
        self, instrument: str, side: Side, quantity: Decimal, price: Decimal, fee: Decimal
    ) -> tuple[Decimal, Decimal]:
        """``(equity, gross_exposure)`` if this fill were applied (the mark moves to ``price``);
        nothing is changed.  Used for leverage checks."""
        rules = self._rules_of(instrument)
        mult = rules.multiplier
        pos = self._positions.get(instrument)
        old = _ZERO if pos is None else pos.quantity
        avg = _ZERO if pos is None else pos.average_price
        delta = quantity * side.sign
        new = old + delta
        old_mark = self._marks.get(instrument, price)
        if old == 0 or (old > 0) == (delta > 0):
            new_avg = (abs(old) * avg + abs(delta) * price) / abs(new)
            realized = _ZERO
        else:
            closed = min(abs(old), abs(delta))
            realized = closed * (price - avg) * (1 if old > 0 else -1) * mult
            new_avg = _ZERO if new == 0 else (avg if (new > 0) == (old > 0) else price)
        if rules.margin is None:
            cash = self.cash - delta * price * mult - fee
            old_value = old * old_mark * mult
            new_value = new * price * mult
        else:
            cash = self.cash + realized - fee
            old_value = old * (old_mark - avg) * mult
            new_value = new * (price - new_avg) * mult
        equity = self.equity - self.cash + cash - old_value + new_value
        gross = self.gross_exposure - abs(old * old_mark * mult) + abs(new * price * mult)
        return equity, gross

    # -- events -----------------------------------------------------------------------

    def _position_event(self, instrument: str, ts: int) -> PositionEvent:
        snap = self.position(instrument)
        return PositionEvent(
            ts_event=ts,
            ts_init=ts,
            instrument=instrument,
            quantity=snap.quantity,
            average_price=snap.average_price,
            settled=snap.settled,
            realized_pnl=snap.realized_pnl,
        )

    def position_events(self, ts: int) -> list[PositionEvent]:
        return [self._position_event(i, ts) for i, _ in sorted(self._live())]

    def account_event(self, ts: int) -> AccountEvent:
        return AccountEvent(
            ts_event=ts,
            ts_init=ts,
            currency=self.currency,
            cash=self.cash,
            equity=self.equity,
            buying_power=self.buying_power,
            margin_used=self.margin_used,
        )

    def reconcile_positions(self, broker_positions: Iterable[PositionEvent]) -> list[str]:
        """Differences between a broker's positions and the local ledger (never auto-fixed)."""
        issues: list[str] = []
        reported: dict[str, Decimal] = {}
        for report in broker_positions:
            reported[report.instrument] = report.quantity
        for instrument in sorted(reported.keys() | {i for i, _ in self._live()}):
            local, remote = self.quantity(instrument), reported.get(instrument, _ZERO)
            if local != remote:
                issues.append(f"{instrument}: broker position {remote}, local position {local}")
        return issues


def _due_ns(rules: MarketRules, ts_ns: int) -> int:
    """Start of the settlement day: venue-local midnight ``settlement_days`` trading days on."""
    calendar = rules.calendar
    day = from_ns(ts_ns).astimezone(calendar.tz).date()
    due_day = calendar.add_trading_days(day, rules.settlement_days)
    return to_ns(datetime.combine(due_day, time(0), tzinfo=calendar.tz))
