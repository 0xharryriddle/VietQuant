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
  release the venue's policy fixes for the fill's trade date
  (:func:`vietquant.markets.vn_history.share_release`: the ``n``-th trading day after it by the
  calendar, with the documented Vietnamese cut-over of 2022-08-25), at that rule's release time
  of day (13:00 venue-local for Vietnamese stocks, the time intraday bars of the bar engine
  use), or at the start (venue-local midnight) of the release date when the rule has none.
  Sale proceeds are *unsettled cash* until the start of the release date: cash settles by date,
  as in the bar engine.
  ``sellable`` / ``settled`` quantity is what the risk engine uses to block sells of shares not
  yet delivered; ``buying_power`` excludes unsettled proceeds.  A sell consumes settled quantity
  first.
* **Dated rules**: an instrument whose rules are a :class:`~vietquant.markets.rulebook.Rulebook`
  is valued with the version in force on the venue-local date of *now*: the ``now_ns`` clock when
  one is given (the runtime's event clock), else the latest instant the ledger was told about (a
  fill, a settlement or a financing step); before any instant, the latest version.  Margin rate,
  lot and calendar therefore follow the date, as in the bar engine; a fill is booked under the
  version of its own date.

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
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, tzinfo
from decimal import Decimal

from vietquant.backtest.financing import Financing, LedgerEntry, SettlementLedger, accrual
from vietquant.backtest.margin import (
    MarginEvent,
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
        *,
        now_ns: Callable[[], int] | None = None,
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
        # A rulebook resolves to the version of the venue-local date of now (see the module
        # docstring); a fill is booked under the version in force on its own date.
        self._source_of = rules_of
        self._clock = now_ns
        self._seen_ns = 0  # latest instant the ledger was told about
        self._dated: dict[str, tuple[int, object, MarketRules]] = {}  # instrument -> last lookup
        self._positions: dict[str, _Position] = {}
        self._marks: dict[str, Decimal] = {}
        self._ledger = SettlementLedger()  # unsettled sale proceeds by due timestamp (ns)
        self._next_due: int | None = None
        self.financing_net = _ZERO  # interest, borrow fees, funding and advance fees (credits +)
        self.advance_fees = _ZERO

    def copy(self) -> Accounting:
        """An independent ledger in the same state, for what-if fills (``copy().apply_fill``);
        the rules callables are shared, everything mutable is copied."""
        other = Accounting(self.initial_cash, self.currency, self._source_of, now_ns=self._clock)
        other._seen_ns = self._seen_ns
        other.cash = self.cash
        other.fees_paid = self.fees_paid
        other.financing_net = self.financing_net
        other.advance_fees = self.advance_fees
        other._next_due = self._next_due
        for instrument, pos in self._positions.items():
            clone = _Position()
            clone.quantity = pos.quantity
            clone.average_price = pos.average_price
            clone.realized_pnl = pos.realized_pnl
            clone.lots = [list(lot) for lot in pos.lots]
            other._positions[instrument] = clone
        other._marks = dict(self._marks)
        other._ledger._lots = [list(lot) for lot in self._ledger._lots]
        return other

    # -- dated rules ------------------------------------------------------------------

    def _observe(self, ts_ns: int) -> None:
        """Record an instant the ledger was told about (time only moves forward)."""
        if ts_ns > self._seen_ns:
            self._seen_ns = ts_ns

    def _rules_at(self, instrument: str, ts_ns: int) -> MarketRules:
        """Rules of ``instrument`` in force on the venue-local date of ``ts_ns``."""
        source = self._source_of(instrument)
        if not isinstance(source, Rulebook):
            return source
        hit = self._dated.get(instrument)
        if hit is not None and hit[0] == ts_ns and hit[1] is source:
            return hit[2]
        tz = source.latest.rules.calendar.tz
        rules = rules_on(source, from_ns(ts_ns).astimezone(tz).date())
        self._dated[instrument] = (ts_ns, source, rules)
        return rules

    def _rules_of(self, instrument: str) -> MarketRules:
        """Rules of ``instrument`` now: the clock's instant, else the latest instant seen, else
        (nothing seen yet) the latest version."""
        now = self._clock() if self._clock is not None else 0
        if now <= 0:
            now = self._seen_ns
        if now <= 0:
            return latest_rules(self._source_of(instrument))
        return self._rules_at(instrument, now)

    # -- fills and marks --------------------------------------------------------------

    def rules(self, instrument: str) -> MarketRules:
        """Rules of ``instrument`` in force now (see the module docstring)."""
        rules = self._rules_of(instrument)
        if rules.currency != self.currency:
            raise ValueError(
                f"{instrument} is quoted in {rules.currency} but the account currency is "
                f"{self.currency} (multi-currency accounts are not supported)"
            )
        return rules

    def apply_fill(self, fill: FillEvent) -> list[Event]:
        """Book one execution; returns the resulting ``PositionEvent`` (one per instrument it
        changed) and ``AccountEvent``.

        A fee paid out of a holding (``fill.fee_quantity`` of ``fill.fee_instrument``) costs no
        cash: the holding gives up ``fee_quantity`` as if sold at ``fill.fee / fee_quantity``
        with the whole proceeds paid as the fee.  When the venue gave no value (``fee`` 0) the
        ledger's mark of the holding prices it, and without a mark it is booked at 0.  Only a
        cash product without T+n settlement can pay a fee this way."""
        if fill.fee_quantity:
            return self._apply_fill_paid_in_kind(fill)
        self._observe(fill.ts_init)
        self.rules(fill.instrument)  # currency check
        rules = self._rules_at(fill.instrument, fill.ts_init)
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

    def _apply_fill_paid_in_kind(self, fill: FillEvent) -> list[Event]:
        """:meth:`apply_fill` of a fill whose fee the venue took out of a holding."""
        holding, amount = fill.fee_instrument, fill.fee_quantity
        if not holding or not amount > 0 or fill.fee < 0:
            raise ValueError(
                f"fill {fill.trade_id or fill.client_order_id}: a fee paid in kind needs a "
                f"fee_instrument, a positive fee_quantity and a fee of 0 or more, got "
                f"{holding!r}, {amount}, {fill.fee}"
            )
        self.rules(holding)  # currency check, before anything is booked
        rules = self._rules_at(holding, fill.ts_init)
        if rules.margin is not None or rules.settlement_days > 0:
            raise ValueError(
                f"fill {fill.trade_id or fill.client_order_id}: {holding} cannot pay a fee in "
                "kind (only a cash product without T+n settlement can)"
            )
        self.apply_fill(replace(fill, fee=_ZERO, fee_instrument="", fee_quantity=_ZERO))
        mult = rules.multiplier
        unit = fill.fee / (amount * mult) if fill.fee else self._marks.get(holding, _ZERO)
        payment = FillEvent(
            ts_event=fill.ts_event,
            ts_init=fill.ts_init,
            client_order_id=fill.client_order_id,
            instrument=holding,
            side=Side.SELL,
            price=unit,
            quantity=amount,
            fee=amount * unit * mult,  # the whole proceeds: no cash moves
            trade_id=fill.trade_id,
        )
        self.apply_fill(payment)
        touched = dict.fromkeys((fill.instrument, holding))
        return [
            *(self._position_event(i, fill.ts_init) for i in touched),
            self.account_event(fill.ts_init),
        ]

    def _settlement_ledger(
        self, rules: MarketRules, fill: FillEvent, pos: _Position, old: Decimal, new: Decimal
    ) -> None:
        # ``rules``: the fill's trade-date version
        due = _due_ns(rules, fill.ts_init, shares=fill.side is Side.BUY)
        if fill.side is Side.BUY:
            added = new - max(old, _ZERO)  # shares bought on top of any long already held
            if added > 0 and new > 0:
                pos.lots.append([due, min(added, fill.quantity)])
                self._arm(due)
        else:
            proceeds = fill.quantity * fill.price * rules.multiplier - fill.fee
            self._ledger.add(due, proceeds)
            self._arm(due)
            # lots released by the fill's time are settled even before on_time has run
            pos.lots = [lot for lot in pos.lots if lot[0] > fill.ts_init]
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
        self._observe(now_ns)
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
        self._observe(ts_ns)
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
        ``|market value| * borrow rate`` on shorts, each ``* days / day_count``.  Each flow is
        booked to cash and :attr:`financing_net` in the bar engine's order (cash interest first,
        then the shorts by instrument), so the cash balances agree to the last digit."""
        self._observe(ts_ns)
        days = (today - last_day).days
        if days <= 0:
            return []
        flows: list[Decimal] = []
        if self.cash < 0:
            flows.append(
                -accrual(-self.cash, financing.margin_apr.at(last_day), days, financing.day_count)
            )
        elif self.cash > 0:
            flows.append(
                accrual(self.cash, financing.cash_apr.at(last_day), days, financing.day_count)
            )
        for instrument, pos in sorted(self._live()):
            if pos.quantity >= 0:
                continue
            rate = financing.borrow_rate(instrument, last_day)
            flows.append(
                -accrual(abs(self._value(instrument, pos)), rate, days, financing.day_count)
            )
        booked = False
        for flow in flows:
            if flow:
                self.cash += flow
                self.financing_net += flow
                booked = True
        return [self.account_event(ts_ns)] if booked else []

    def settle_funding(
        self, instrument: str, rate: Decimal, ts_ns: int, mark: Decimal | None = None
    ) -> list[Event]:
        """Perpetual funding at ``rate``: ``-quantity * mark * multiplier * rate`` (longs pay a
        positive rate).  ``mark`` overrides the ledger's last mark (the settlement bar's close)."""
        self._observe(ts_ns)
        pos = self._positions.get(instrument)
        if pos is None or pos.quantity == 0:
            return []
        value = (
            self._value(instrument, pos)
            if mark is None
            else pos.quantity * mark * self._rules_of(instrument).multiplier
        )
        return self._book_financing(-value * rate, ts_ns)

    def charge(self, amount: Decimal, ts_ns: int) -> list[Event]:
        """Debit a non-trade charge (a liquidation fee) from cash; it is part of
        :attr:`financing_net` so the equity identity keeps holding."""
        return self._book_financing(-amount, ts_ns)

    def _book_financing(self, amount: Decimal, ts_ns: int) -> list[Event]:
        self._observe(ts_ns)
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
        self._observe(now_ns)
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


class AccountOps:
    """Runs the bar engine's account rules on the event stream of a runtime.

    * ``financing`` (:class:`~vietquant.backtest.financing.Financing`): when the venue-local date
      rolls, interest on negative cash, cash interest and borrow fees accrue for the calendar days
      since the last date (before the new instant's fills, on the balances carried over), and
      perpetual funding settlements falling in ``(previous instant, now]`` are booked on the
      carried position.  Rate and borrow keys are instrument ids (``"SIM:AAA"``).
    * ``margin`` (:class:`~vietquant.backtest.margin.MarginPolicy`): after the marks of an instant
      are updated :meth:`margin_step` assesses the book (``ok`` / ``warning`` / ``call``) and, on a
      call, plans the liquidation orders and hands them to ``send``; quantity already sent by
      forced orders that are still open is not requested twice.  The liquidation fee of the policy
      is charged by :meth:`liquidation_fee` on each executed forced order.

    The date of an instant is ``ts`` for daily bars and ``ts - 1 ns`` for finer data (a bar that
    ends at midnight belongs to the day it covers), in ``tz`` (default: the single calendar
    timezone of the instruments seen first, else UTC), as in the bar engine.  ``entries`` lists
    every booked flow, ``margin_events`` every margin state change.
    """

    def __init__(
        self,
        accounting: Accounting,
        *,
        financing: Financing | None = None,
        margin: MarginPolicy | None = None,
        tz: tzinfo | None = None,
    ) -> None:
        self.accounting = accounting
        self.financing = financing
        self.margin = margin
        self.tz = tz
        self.entries: list[LedgerEntry] = []
        self.margin_events: list[MarginEvent] = []
        self.margin_state = "ok"
        self._last_date: date | None = None
        self._prev_ts: int | None = None

    def _zone(self, instruments: Iterable[str]) -> tzinfo:
        if self.tz is None:
            zones = set()
            for instrument in instruments:
                try:
                    zones.add(self.accounting.rules(instrument).calendar.tz)
                except (KeyError, ValueError):
                    continue
            self.tz = zones.pop() if len(zones) == 1 else UTC
        return self.tz

    def begin(
        self,
        ts: int,
        closes: Mapping[str, Decimal],
        *,
        daily: bool,
        instruments: Iterable[str] = (),
    ) -> list[Event]:
        """Start of an instant (before the venue matches its data): accrue and settle funding.
        ``closes`` are the closes of the bars of this instant by instrument."""
        self.accounting._observe(ts)
        today = from_ns(ts if daily else ts - 1).astimezone(self._zone(instruments)).date()
        events: list[Event] = []
        fin = self.financing
        last = self._last_date
        acct = self.accounting
        if fin is not None:
            if last is not None and today > last:
                before = acct.financing_net
                events += acct.accrue_financing(fin, last, today, ts)
                booked = acct.financing_net - before
                if booked:
                    self.entries.append(
                        LedgerEntry(ts, "financing", booked, detail=f"{last} -> {today}")
                    )
            if self._prev_ts is not None:
                events += self._funding(ts, closes)
        if last is None or today > last:
            self._last_date = today
        self._prev_ts = ts
        return events

    def _funding(self, ts: int, closes: Mapping[str, Decimal]) -> list[Event]:
        fin = self.financing
        assert fin is not None and self._prev_ts is not None
        acct = self.accounting
        out: list[Event] = []
        for instrument, schedule in sorted(fin.funding.items()):
            quantity = acct.quantity(instrument)  # carried into this instant
            if quantity == 0:
                continue
            for at, rate in schedule.events(self._prev_ts, ts):
                mark = closes.get(instrument) if at == ts else None
                if mark is None:
                    mark = acct.mark_of(instrument)
                if mark is None or rate == 0:
                    continue
                before = acct.financing_net
                out += acct.settle_funding(instrument, rate, ts, mark=mark)
                self.entries.append(
                    LedgerEntry(
                        at,
                        "funding",
                        acct.financing_net - before,
                        instrument,
                        f"rate {rate} on {quantity}",
                    )
                )
        return out

    def margin_step(
        self,
        ts: int,
        pending: Mapping[str, Decimal],
        send: Callable[[MarginRequest], None],
    ) -> MarginStatus:
        """Margin check at the current marks.  ``pending`` is the unfilled quantity of forced
        orders still open, by instrument; ``send`` is called for each liquidation request."""
        policy = self.margin
        assert policy is not None
        acct = self.accounting
        acct._observe(ts)
        equity = acct.equity
        items = acct.margin_items(policy)
        status = assess(policy, equity, items)
        requirement = status.maintenance_requirement
        if status.state == "ok":
            self.margin_state = "ok"
            return status
        ratio = status.ratio
        shown = "n/a" if ratio is None else f"{ratio:.4f}"
        if status.state == "warning":
            if self.margin_state != "warning":
                self.margin_events.append(
                    MarginEvent(ts, "warning", equity, requirement, f"equity/requirement {shown}")
                )
            self.margin_state = "warning"
            return status
        if self.margin_state != "call":
            self.margin_events.append(
                MarginEvent(ts, "call", equity, requirement, f"equity/requirement {shown}")
            )
        self.margin_state = "call"
        virtual: list[MarginItem] = []
        for item in items:
            left = abs(item.quantity) - pending.get(item.symbol, _ZERO)
            if left > 0:
                virtual.append(replace(item, quantity=left if item.quantity > 0 else -left))
        requests = plan_liquidation(policy, equity, virtual)
        if not requests:
            if not pending:
                self.margin_events.append(
                    MarginEvent(ts, "unmet", equity, requirement, "no liquidation order sent")
                )
            return status
        sent = []
        for request in requests:
            send(request)
            sent.append(f"{request.side.value} {request.quantity} {request.symbol}")
        self.margin_events.append(
            MarginEvent(ts, "liquidation", equity, requirement, "; ".join(sent))
        )
        return status

    def liquidation_fee(self, fill: FillEvent) -> list[Event]:
        """Charge ``liquidation_fee_rate`` of the notional of an executed forced order."""
        policy = self.margin
        if policy is None or policy.liquidation_fee_rate == 0:
            return []
        acct = self.accounting
        fee = (
            fill.quantity
            * fill.price
            * acct.rules(fill.instrument).multiplier
            * policy.liquidation_fee_rate
        )
        self.entries.append(LedgerEntry(fill.ts_init, "liquidation_fee", -fee, fill.instrument))
        return acct.charge(fee, fill.ts_init)


def _due_ns(rules: MarketRules, ts_ns: int, *, shares: bool) -> int:
    """When a fill at ``ts_ns`` under ``rules`` (its trade date's version) settles, on the
    release date of :func:`~vietquant.markets.vn_history.share_release`: bought ``shares`` at
    the release's venue-local time of day (midnight when it has none), sale proceeds at
    venue-local midnight."""
    from vietquant.markets.vn_history import share_release

    calendar = rules.calendar
    release = share_release(rules, from_ns(ts_ns).astimezone(calendar.tz).date())
    at = release.at if shares and release.at is not None else time(0)
    return to_ns(datetime.combine(release.day, at, tzinfo=calendar.tz))
