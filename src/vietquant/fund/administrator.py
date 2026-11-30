"""Fund administrator: NAV calendar, capital accounts, fee ledger and investor statements.

``FundAdministrator.run`` walks a list of valuation dates, applies gross portfolio returns,
management fee and pass-through expenses, crystallises the performance fee on the terms'
schedule, and processes dated subscription / redemption orders through one of the equalisation
methods of ``vietquant.fund.equalization`` (series of shares, equalisation share adjustment,
equalisation factor). Investor terms come from ``vietquant.fund.terms``: fund-level gate
(``apply_fund_gate``), investor-level gate (``investor_gate``), lock-up (``lockup_redemption``),
notice (``notice_ok``) and pass-through expenses (``PassThroughExpenses``).

Per valuation date the order of operations is: (1) apply the gross return and deduct management
fee (GAV or NAV base, ``FeeTerms.day_count``, ``accrual_frequency``) and expenses, (2) crystallise
the performance fee if the date closes a crystallisation period, (3) value the fund, (4) process
redemptions (priced after step 2), then credit retained lock-up fees to the remaining holders,
(5) process subscriptions. A fund NAV per date is therefore the *dealing* NAV; ``NavPoint`` also
carries the post-transaction state.

Conventions:

* Returns are simple periodic gross returns of the portfolio; ``returns[i]`` is earned over
  ``(dates[i-1], dates[i]]``; ``returns[0]`` is ignored. Alternatively pass ``gross_index``
  (positive levels; return = ``index[i] / index[i-1] - 1``). Floats are converted with ``repr``.
* Management fee is ``rate * year_fraction`` of the opening base. With ``accrual_frequency ==
  "monthly"`` (allowed only with at most one valuation date per calendar month) it is
  recognised at every such date on the opening base of the step.
* Pass-through expenses (``PassThroughExpenses.total`` is an ANNUAL amount) accrue ACT/365 and are
  borne pro rata to opening GAV before the performance fee.
* Orders are dated by *request* date. Subscriptions deal on the first dealing date on or after
  it; redemptions on the first dealing date meeting ``notice_days`` (``notice_ok``). Redemption
  orders are an ``amount`` (currency, converted to a fraction of the investor's value) or a
  ``fraction`` of the holding; gated remainders are carried to the next dealing date (pooled
  pro rata with new requests). Investor gate is applied first, then the fund gate (a fraction of
  dealing NAV). A redemption refused by a hard lock-up is rejected, not carried.
  Soft lock-up fees are retained by the fund and credited to remaining holders pro rata to GAV;
  when nobody remains after the dealing date the fee is waived. The lock-up clock runs from the
  investor's most recent subscription (a top-up re-locks the whole holding).
* Money is ``Decimal`` at 50-digit precision inside ``run`` and never rounded (use
  ``round_money`` for display); shares round to 3 dp as the method documents. Every number in a
  ``NavPoint`` is therefore exact to the working precision (invariants ~1e-20 on 1e6 funds).

Invariants, returned by ``FundRun.invariants()`` (all should be ~0): ``capital_vs_nav`` (sum of
investor capital minus fund NAV, computed by independent paths), ``pnl_identity`` (gross P&L minus
net P&L minus management fee, expenses and performance fee paid plus change in accrued),
``assets_vs_gav`` (independent cash ledger vs portfolio value plus deposits) and
``statements`` (opening + subscriptions - redemptions + net P&L = closing per investor).

Limits: equalisation methods reject hurdles and disabled HWM (published examples have neither);
the series method supports both. ``shares`` in a series-method run add units of different
series: read ``capital``. No side pockets, holdbacks or suspension.
"""

from __future__ import annotations

import decimal
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from vietquant.fund.accounting import (
    FeeTerms,
    accrual_due,
    as_decimal,
    crystallisation_due,
    year_fraction,
)
from vietquant.fund.equalization import (
    EqualisationFactor,
    EqualisationShareAdjustment,
    EqualizationMethod,
    SeriesAccounting,
)
from vietquant.fund.terms import (
    LockupTerms,
    PassThroughExpenses,
    apply_fund_gate,
    investor_gate,
    lockup_redemption,
    notice_ok,
)

ZERO = Decimal(0)
ONE = Decimal(1)
_PREC = 50
_EPS = Decimal("1e-30")

METHODS = ("series", "equalisation_shares", "equalisation_factor")

__all__ = [
    "METHODS",
    "FeeEntry",
    "FundAdministrator",
    "FundRun",
    "InvestorStatement",
    "NavPoint",
    "Order",
    "Transaction",
]


@dataclass(frozen=True)
class Order:
    """A dated investor order. ``date`` is the request date.

    ``kind='subscribe'``: ``amount`` (currency) > 0. ``kind='redeem'``: exactly one of
    ``amount`` (currency) or ``fraction`` in (0, 1] of the investor's holding.
    """

    investor: str
    date: date
    kind: str
    amount: Decimal | None = None
    fraction: Decimal | None = None

    def __post_init__(self) -> None:
        if not self.investor:
            raise ValueError("investor must be non-empty")
        if self.kind not in ("subscribe", "redeem"):
            raise ValueError(f"kind must be 'subscribe' or 'redeem', got {self.kind!r}")
        if self.amount is not None and (not isinstance(self.amount, Decimal) or self.amount <= 0):
            raise ValueError(f"amount must be a positive Decimal, got {self.amount!r}")
        if self.fraction is not None and (
            not isinstance(self.fraction, Decimal) or not ZERO < self.fraction <= ONE
        ):
            raise ValueError(f"fraction must be a Decimal in (0, 1], got {self.fraction!r}")
        if self.kind == "subscribe" and (self.amount is None or self.fraction is not None):
            raise ValueError("a subscription needs amount (and no fraction)")
        if self.kind == "redeem" and (self.amount is None) == (self.fraction is None):
            raise ValueError("a redemption needs exactly one of amount or fraction")


@dataclass(frozen=True)
class Transaction:
    """Executed (or refused / carried) dealing. ``cash`` is paid in (+) or paid out net of any
    lock-up fee (-); ``fee_paid`` the performance fee crystallised on redeemed shares."""

    on: date
    investor: str
    kind: str
    status: str  # filled | carried | rejected
    requested: Decimal
    cash: Decimal
    shares: Decimal
    fee_paid: Decimal
    lockup_fee: Decimal
    note: str = ""


@dataclass(frozen=True)
class FeeEntry:
    """Fee ledger line. ``kind``: management | expenses | performance_crystallised |
    performance_redemption | performance_accrual (signed change of the accrued liability)."""

    on: date
    kind: str
    amount: Decimal


@dataclass(frozen=True)
class NavPoint:
    """Fund state at a valuation date (post-transaction unless stated ``dealing``)."""

    on: date
    gross_return: Decimal
    gross_pnl: Decimal
    mgmt_fee: Decimal
    expenses: Decimal
    perf_paid: Decimal
    perf_accrual_change: Decimal
    net_pnl: Decimal
    subscriptions: Decimal
    redemptions: Decimal
    lockup_fee: Decimal
    dealing_nav: Decimal
    dealing_nav_per_share: Decimal
    nav: Decimal
    nav_per_share: Decimal
    portfolio_gav: Decimal
    deposits: Decimal
    fee_accrued: Decimal
    assets: Decimal
    shares: Decimal
    capital: dict[str, Decimal]
    gross_by_investor: dict[str, Decimal]
    mgmt_by_investor: dict[str, Decimal]
    expenses_by_investor: dict[str, Decimal]
    income_by_investor: dict[str, Decimal]
    subscribed: dict[str, Decimal]
    redeemed: dict[str, Decimal]
    lockup_by_investor: dict[str, Decimal]
    share_counts: dict[str, Decimal]


@dataclass(frozen=True)
class InvestorStatement:
    """Capital account of one investor over a window.

    ``closing = opening + subscriptions - redemptions + net_pnl`` and
    ``net_pnl = gross_pnl + income - management_fee - expenses - performance_fee - redemption_fee``
    (``performance_fee`` is the residual: fee borne incl. equalisation and rounding effects;
    ``income`` is retained lock-up fees credited to this holder).
    """

    investor: str
    start: date
    end: date
    opening: Decimal
    subscriptions: Decimal
    redemptions: Decimal
    gross_pnl: Decimal
    income: Decimal
    management_fee: Decimal
    expenses: Decimal
    performance_fee: Decimal
    redemption_fee: Decimal
    net_pnl: Decimal
    closing: Decimal
    closing_shares: Decimal


@dataclass(frozen=True)
class FundRun:
    """Complete record of a run."""

    method: str
    terms: FeeTerms
    points: tuple[NavPoint, ...]
    fee_ledger: tuple[FeeEntry, ...]
    transactions: tuple[Transaction, ...]
    unprocessed: tuple[Order, ...]
    carried: dict[str, Decimal]

    @property
    def investors(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for p in self.points:
            for k in p.capital:
                seen.setdefault(k)
            for k in p.redeemed:
                seen.setdefault(k)
        return tuple(seen)

    def fees_by_kind(self) -> dict[str, Decimal]:
        out: dict[str, Decimal] = {}
        for e in self.fee_ledger:
            out[e.kind] = out.get(e.kind, ZERO) + e.amount
        return out

    def statement(
        self, investor: str, start: date | None = None, end: date | None = None
    ) -> InvestorStatement:
        """Capital account over ``(start, end]`` (default: whole run, opening = 0)."""
        pts = self.points
        end = end or pts[-1].on
        if start is None:
            opening = ZERO
            win = [p for p in pts if p.on <= end]
            start = pts[0].on
        else:
            if end < start:
                raise ValueError("end is before start")
            before = [p for p in pts if p.on <= start]
            opening = before[-1].capital.get(investor, ZERO) if before else ZERO
            win = [p for p in pts if start < p.on <= end]
        subs = sum((p.subscribed.get(investor, ZERO) for p in win), ZERO)
        reds = sum((p.redeemed.get(investor, ZERO) for p in win), ZERO)
        gross = sum((p.gross_by_investor.get(investor, ZERO) for p in win), ZERO)
        income = sum((p.income_by_investor.get(investor, ZERO) for p in win), ZERO)
        mgmt = sum((p.mgmt_by_investor.get(investor, ZERO) for p in win), ZERO)
        exp = sum((p.expenses_by_investor.get(investor, ZERO) for p in win), ZERO)
        lock = sum((p.lockup_by_investor.get(investor, ZERO) for p in win), ZERO)
        closing = win[-1].capital.get(investor, ZERO) if win else opening
        shares = win[-1].share_counts.get(investor, ZERO) if win else ZERO
        net = closing - opening - subs + reds
        perf = gross + income - mgmt - exp - lock - net
        return InvestorStatement(
            investor,
            start,
            end,
            opening,
            subs,
            reds,
            gross,
            income,
            mgmt,
            exp,
            perf,
            lock,
            net,
            closing,
            shares,
        )

    def invariants(self) -> dict[str, Decimal]:
        """Maximum absolute violation of each accounting identity (see module docstring)."""
        cap = pnl = ast = ZERO
        for p in self.points:
            cap = max(cap, abs(sum(p.capital.values(), ZERO) - p.nav))
            perf = p.perf_paid + p.perf_accrual_change
            pnl = max(pnl, abs(p.gross_pnl - (p.net_pnl + p.mgmt_fee + p.expenses + perf)))
            ast = max(ast, abs(p.assets - (p.portfolio_gav + p.deposits)))
        stm = ZERO
        for inv in self.investors:
            s = self.statement(inv)
            stm = max(
                stm, abs(s.closing - (s.opening + s.subscriptions - s.redemptions + s.net_pnl))
            )
            last = self.points[-1]
            stm = max(stm, abs(s.closing - last.capital.get(inv, ZERO)))
        return {"capital_vs_nav": cap, "pnl_identity": pnl, "assets_vs_gav": ast, "statements": stm}


def _months_between(start: date, end: date) -> int:
    """Whole calendar months from ``start`` to ``end``; a month-end ``end`` completes the month.

    Jan 31 -> Jun 30 is 5 months by day-of-month but 6 by calendar, the intended reading for
    month-end dealing calendars, so ``end`` being the last day of its month is never short.
    """
    m = (end.year - start.year) * 12 + end.month - start.month
    end_is_month_end = (end + timedelta(days=1)).month != end.month
    return m - (1 if end.day < start.day and not end_is_month_end else 0)


class FundAdministrator:
    """Run a fund NAV calendar. See the module docstring for the operating sequence.

    ``method`` is one of ``METHODS`` or a fresh ``EqualizationMethod`` instance (single use);
    ``convention`` (``crowe`` / ``trinity``) selects the share-adjustment convention.
    ``dealing`` is ``"daily"`` (every valuation date), ``"monthly"`` (last valuation date of each
    calendar month) or an explicit collection of dates. ``fund_gate`` is a fraction of dealing
    NAV per dealing date; ``investor_gate_fraction`` a fraction of each holding. ``lockup`` is a
    ``LockupTerms``; ``notice_days`` the redemption notice. ``pass_through`` carries annual
    expense amounts. ``crystallise_at_end`` forces a final crystallisation at the last date.
    """

    def __init__(
        self,
        terms: FeeTerms,
        method: str | EqualizationMethod = "series",
        *,
        convention: str = "trinity",
        initial_price: Decimal = Decimal(100),
        dealing: str | Collection[date] = "daily",
        fund_gate: Decimal | None = None,
        investor_gate_fraction: Decimal | None = None,
        lockup: LockupTerms | None = None,
        notice_days: int = 0,
        pass_through: PassThroughExpenses | None = None,
        crystallise_at_end: bool = False,
        holidays: frozenset[date] = frozenset(),
    ) -> None:
        if isinstance(dealing, str) and dealing not in ("daily", "monthly"):
            raise ValueError(f"dealing must be 'daily', 'monthly' or dates, got {dealing!r}")
        if notice_days < 0:
            raise ValueError("notice_days must be >= 0")
        if fund_gate is not None and not ZERO < fund_gate <= ONE:
            raise ValueError(f"fund_gate must be in (0, 1], got {fund_gate}")
        if investor_gate_fraction is not None and not ZERO < investor_gate_fraction <= ONE:
            raise ValueError(
                f"investor_gate_fraction must be in (0, 1], got {investor_gate_fraction}"
            )
        self.terms = terms
        self.dealing = dealing
        self.fund_gate = fund_gate
        self.investor_gate_fraction = investor_gate_fraction
        self.lockup = lockup
        self.notice_days = notice_days
        self.pass_through = pass_through
        self.crystallise_at_end = crystallise_at_end
        self.holidays = holidays
        if isinstance(method, str):
            if method not in METHODS:
                raise ValueError(f"method must be one of {METHODS}, got {method!r}")
            if method != "series" and (terms.hurdle_kind != "none" or not terms.high_water_mark):
                raise ValueError(
                    "equalisation methods need hurdle_kind='none' and high_water_mark=True; "
                    "use method='series' for hurdles or no HWM"
                )
            if method != "series" and not terms.crystallise_on_redemption:
                raise ValueError(
                    "crystallise_on_redemption=False is only supported by method='series'"
                )
            if method == "series":
                self.method: EqualizationMethod = SeriesAccounting(
                    terms, initial_price, holidays=holidays
                )
            elif method == "equalisation_shares":
                self.method = EqualisationShareAdjustment(
                    terms.performance_rate, convention, initial_price
                )
            else:
                self.method = EqualisationFactor(terms.performance_rate, initial_price)
        else:
            self.method = method
        self._used = False

    # ------------------------------------------------------------------ helpers
    def _is_dealing(self, dates: list[date], i: int, dealing_set: set[date] | None) -> bool:
        if dealing_set is not None:
            return dates[i] in dealing_set
        if self.dealing == "daily":
            return True
        if i == len(dates) - 1:
            return False
        return (dates[i + 1].year, dates[i + 1].month) != (dates[i].year, dates[i].month)

    def run(
        self,
        dates: Sequence[date],
        returns: Sequence[Decimal | float | int | None] | None = None,
        orders: Sequence[Order] = (),
        gross_index: Sequence[Decimal | float | int] | None = None,
    ) -> FundRun:
        """Run the calendar. Give ``returns`` or ``gross_index``, aligned with ``dates``."""
        if self._used:
            raise ValueError("a FundAdministrator runs once; build a new one")
        self._used = True
        dl = list(dates)
        if len(dl) < 1:
            raise ValueError("dates must be non-empty")
        if any(b <= a for a, b in zip(dl, dl[1:], strict=False)):
            raise ValueError("dates must be strictly increasing")
        if (returns is None) == (gross_index is None):
            raise ValueError("give exactly one of returns or gross_index")
        n = len(dl)
        rets: list[Decimal] = [ZERO]
        if returns is not None:
            if len(returns) != n:
                raise ValueError(f"returns has {len(returns)} entries for {n} dates")
            for i in range(1, n):
                rets.append(as_decimal(f"returns[{i}]", returns[i]))
        else:
            assert gross_index is not None
            if len(gross_index) != n:
                raise ValueError(f"gross_index has {len(gross_index)} entries for {n} dates")
            lv = [as_decimal(f"gross_index[{i}]", v) for i, v in enumerate(gross_index)]
            if any(v <= 0 for v in lv):
                raise ValueError("gross_index levels must be positive")
            rets += [lv[i] / lv[i - 1] - ONE for i in range(1, n)]
        for i, r in enumerate(rets):
            if r <= Decimal(-1):
                raise ValueError(f"returns[{i}] must be > -1, got {r}")
        if self.terms.accrual_frequency == "monthly":
            months = [(d.year, d.month) for d in dl]
            if len(set(months)) != len(months):
                raise ValueError(
                    "accrual_frequency='monthly' needs at most one valuation date per calendar "
                    "month; use accrual_frequency='daily' with daily valuation"
                )
        dealing_set = None if isinstance(self.dealing, str) else set(self.dealing)
        sorted_orders = sorted(orders, key=lambda o: o.date)
        with decimal.localcontext() as ctx:
            ctx.prec = _PREC
            return self._run(dl, rets, sorted_orders, dealing_set)

    # ------------------------------------------------------------------ engine
    def _run(
        self,
        dl: list[date],
        rets: list[Decimal],
        orders: list[Order],
        dealing_set: set[date] | None,
    ) -> FundRun:
        m = self.method
        terms = self.terms
        points: list[NavPoint] = []
        ledger: list[FeeEntry] = []
        txs: list[Transaction] = []
        pending: list[Order] = []
        carried: dict[str, Decimal] = {}
        next_order = 0
        assets = ZERO
        prev_nav = ZERO
        prev_accrued = ZERO
        last_accrual = dl[0]
        prev_val = m.valuation(dl[0])
        expense_total = self.pass_through.total if self.pass_through else ZERO

        for i, on in enumerate(dl):
            while next_order < len(orders) and orders[next_order].date <= on:
                pending.append(orders[next_order])
                next_order += 1
            gross_pnl = mgmt = exp = perf_paid = ZERO
            g_i: dict[str, Decimal] = {}
            m_i: dict[str, Decimal] = {}
            e_i: dict[str, Decimal] = {}
            r = rets[i]
            if i > 0 and prev_val.shares:
                mgmt_fraction = ZERO
                if accrual_due(dl, i, terms):
                    mgmt_fraction = terms.management_rate * year_fraction(
                        last_accrual, on, terms.day_count, self.holidays
                    )
                    last_accrual = on
                exp_fraction = ZERO
                if expense_total > 0 and prev_val.portfolio_value > 0:
                    exp_fraction = (
                        expense_total
                        * year_fraction(dl[i - 1], on, "ACT/365")
                        / prev_val.portfolio_value
                    )
                adv = m.advance(on, r, mgmt_fraction, exp_fraction, terms.management_base)
                gross_pnl, mgmt, exp = adv.gross_pnl, adv.mgmt_fee, adv.expenses
                g_i, m_i, e_i = (
                    adv.gross_by_investor,
                    adv.mgmt_by_investor,
                    adv.expenses_by_investor,
                )
                assets += gross_pnl - mgmt - exp
                if mgmt:
                    ledger.append(FeeEntry(on, "management", mgmt))
                if exp:
                    ledger.append(FeeEntry(on, "expenses", exp))
            elif i > 0 and accrual_due(dl, i, terms):
                last_accrual = on
            if (
                crystallisation_due(dl, i, terms, self.crystallise_at_end)
                and m.valuation(on).shares
            ):
                st = m.settle(on)
                perf_paid += st.fee_paid
                assets -= st.fee_paid
                if st.fee_paid:
                    ledger.append(FeeEntry(on, "performance_crystallised", st.fee_paid))
            val = m.valuation(on)
            dealing_nav, dealing_ps = val.nav, val.nav_per_share
            sub_i: dict[str, Decimal] = {}
            red_i: dict[str, Decimal] = {}
            lock_i: dict[str, Decimal] = {}
            inc_i: dict[str, Decimal] = {}
            sub_cash = red_cash = lock_total = ZERO

            if self._is_dealing(dl, i, dealing_set):
                subs = [o for o in pending if o.kind == "subscribe"]
                reds = [
                    o
                    for o in pending
                    if o.kind == "redeem" and notice_ok(o.date, on, self.notice_days)
                ]
                pending = [o for o in pending if o not in subs and o not in reds]
                # --- redemptions
                demand: dict[str, Decimal] = dict(carried)
                for o in reds:
                    v = val.capital.get(o.investor, ZERO)
                    if v <= 0:
                        txs.append(
                            Transaction(
                                on,
                                o.investor,
                                "redeem",
                                "rejected",
                                o.amount or ZERO,
                                ZERO,
                                ZERO,
                                ZERO,
                                ZERO,
                                "no holding",
                            )
                        )
                        continue
                    amt = o.amount if o.amount is not None else (o.fraction or ZERO) * v
                    demand[o.investor] = demand.get(o.investor, ZERO) + amt
                if self.lockup is not None:
                    for inv in sorted(demand):
                        since = m.holding_since(inv)
                        months = _months_between(since, on) if since else 0
                        if not lockup_redemption(ONE, months, self.lockup).allowed:
                            txs.append(
                                Transaction(
                                    on,
                                    inv,
                                    "redeem",
                                    "rejected",
                                    demand[inv],
                                    ZERO,
                                    ZERO,
                                    ZERO,
                                    ZERO,
                                    "hard lock-up",
                                )
                            )
                            del demand[inv]
                carried = {}
                allowed: dict[str, Decimal] = {}
                for inv, amt in demand.items():
                    v = val.capital.get(inv, ZERO)
                    amt = min(amt, v)
                    if amt <= 0:
                        continue
                    if self.investor_gate_fraction is not None:
                        a = investor_gate(v, amt, self.investor_gate_fraction)
                    else:
                        a = amt
                    allowed[inv] = a
                    if amt - a > 0:
                        carried[inv] = carried.get(inv, ZERO) + (amt - a)
                filled = dict(allowed)
                if self.fund_gate is not None and allowed:
                    gr = apply_fund_gate(allowed, val.nav, self.fund_gate)
                    filled = gr.filled
                    for k, v in gr.carried.items():
                        carried[k] = carried.get(k, ZERO) + v
                lock_fee_total = ZERO
                full = {
                    inv
                    for inv, amt in filled.items()
                    if inv in val.capital and amt >= val.capital[inv] * (ONE - _EPS)
                }
                waive_lock_fee = not (set(val.capital) - full)  # nobody left to receive it
                for inv in sorted(filled):
                    amt = filled[inv]
                    v = val.capital[inv]
                    if amt <= 0:
                        continue
                    frac = ONE if amt >= v * (ONE - _EPS) else amt / v
                    fee_l = ZERO
                    if self.lockup is not None and not waive_lock_fee:
                        pre = m.redeem(inv, frac, on, dry_run=True)
                        since = m.holding_since(inv)
                        months = _months_between(since, on) if since else 0
                        fee_l = lockup_redemption(pre.proceeds, months, self.lockup).fee
                    res = m.redeem(inv, frac, on)
                    paid = res.proceeds - fee_l
                    assets -= res.cash_out - fee_l
                    perf_paid += res.fee_paid
                    red_cash += paid
                    red_i[inv] = red_i.get(inv, ZERO) + paid
                    if fee_l:
                        lock_i[inv] = lock_i.get(inv, ZERO) + fee_l
                        lock_fee_total += fee_l
                    if res.fee_paid:
                        ledger.append(FeeEntry(on, "performance_redemption", res.fee_paid))
                    partial = inv in carried
                    txs.append(
                        Transaction(
                            on,
                            inv,
                            "redeem",
                            "carried" if partial else "filled",
                            amt,
                            -paid,
                            res.shares,
                            res.fee_paid,
                            fee_l,
                            "partially filled, remainder carried" if partial else "",
                        )
                    )
                lock_total = lock_fee_total
                if lock_fee_total:
                    inc_i = m.credit_income(lock_fee_total)
                # --- subscriptions
                for o in subs:
                    assert o.amount is not None
                    try:
                        sr = m.subscribe(o.investor, o.amount, on)
                    except ValueError as exc:
                        txs.append(
                            Transaction(
                                on,
                                o.investor,
                                "subscribe",
                                "rejected",
                                o.amount,
                                ZERO,
                                ZERO,
                                ZERO,
                                ZERO,
                                str(exc),
                            )
                        )
                        continue
                    assets += sr.cash
                    sub_cash += sr.cash
                    sub_i[o.investor] = sub_i.get(o.investor, ZERO) + sr.cash
                    txs.append(
                        Transaction(
                            on,
                            o.investor,
                            "subscribe",
                            "filled",
                            o.amount,
                            sr.cash,
                            sr.shares,
                            ZERO,
                            ZERO,
                        )
                    )
            post = m.valuation(on)
            accrual_change = post.fee_accrued - prev_accrued
            if accrual_change:
                ledger.append(FeeEntry(on, "performance_accrual", accrual_change))
            net_pnl = post.nav - prev_nav - (sub_cash - red_cash)
            points.append(
                NavPoint(
                    on,
                    r,
                    gross_pnl,
                    mgmt,
                    exp,
                    perf_paid,
                    accrual_change,
                    net_pnl,
                    sub_cash,
                    red_cash,
                    lock_total,
                    dealing_nav,
                    dealing_ps,
                    post.nav,
                    post.nav_per_share,
                    post.portfolio_value,
                    post.deposits,
                    post.fee_accrued,
                    assets,
                    sum(post.shares.values(), ZERO),
                    dict(post.capital),
                    g_i,
                    m_i,
                    e_i,
                    inc_i,
                    sub_i,
                    red_i,
                    lock_i,
                    dict(post.shares),
                )
            )
            prev_nav, prev_accrued, prev_val = post.nav, post.fee_accrued, post
        return FundRun(
            m.name,
            terms,
            tuple(points),
            tuple(ledger),
            tuple(txs),
            (*pending, *orders[next_order:]),
            dict(carried),
        )
