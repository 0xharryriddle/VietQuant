"""Investor terms: gates, lock-ups, notice/dealing calendar, holdbacks, side pockets, pass-through.

Offering-document practice, not a published standard: subscriptions/redemptions at a dealing
day, notice periods, hard/soft lock-ups (soft = redemption with a fee kept by the fund), fund-
and investor-level gates with carry-forward, audit holdbacks, side pockets (existing holders
participate pro rata, later subscribers do not) and multi-manager pass-through expenses
(Millennium/Citadel-style platform costs charged to investors with the performance fee on
profit after expenses). Exact mechanics are document-dependent; every such choice is a
parameter or is stated in the docstring. ``holdback`` and ``designate_side_pocket`` are
standalone calculators: ``FundAdministrator`` and the fund spec apply gates, lock-ups, notice and
pass-through expenses, but no holdback, side pocket or suspension.

All money is ``Decimal``. Computed amounts are rounded toward zero to ``MONEY_QUANT`` (1e-8)
so that sums never exceed the amount being split; allocations of a total are exact (the
rounding remainder goes to the largest weight, ties broken by key).
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal

MONEY_QUANT = Decimal("1E-8")
ZERO = Decimal(0)
ONE = Decimal(1)

__all__ = [
    "MONEY_QUANT",
    "GateResult",
    "LockupResult",
    "LockupTerms",
    "PassThroughExpenses",
    "PassThroughResult",
    "SidePocket",
    "apply_fund_gate",
    "cutoff_date",
    "dealing_dates",
    "designate_side_pocket",
    "earliest_dealing_date",
    "holdback",
    "investor_gate",
    "lockup_redemption",
    "notice_ok",
    "pass_through_economics",
]


def _q(x: Decimal) -> Decimal:
    return x.quantize(MONEY_QUANT, rounding=ROUND_DOWN)


def _check_dec(name: str, x: Decimal, *, lo: Decimal | None = ZERO, hi: Decimal | None = None):
    if not isinstance(x, Decimal) or not x.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    if lo is not None and x < lo:
        raise ValueError(f"{name} must be >= {lo}, got {x}")
    if hi is not None and x > hi:
        raise ValueError(f"{name} must be <= {hi}, got {x}")


def _allocate(total: Decimal, weights: Mapping[str, Decimal]) -> dict[str, Decimal]:
    """Split ``total`` pro rata to ``weights`` exactly (remainder to the largest weight)."""
    wsum = sum(weights.values(), ZERO)
    if not weights:
        raise ValueError("weights must be non-empty")
    if wsum <= 0:
        raise ValueError("weights must have a positive sum")
    out = {k: _q(total * w / wsum) for k, w in weights.items()}
    rem = total - sum(out.values(), ZERO)
    top = max(weights, key=lambda k: (weights[k], k))
    out[top] += rem
    return out


# ---------------------------------------------------------------- gates


@dataclass(frozen=True)
class GateResult:
    """Outcome of a fund-level gate: paid now, carried to the next dealing day, fill ratio."""

    filled: dict[str, Decimal]
    carried: dict[str, Decimal]
    fill_ratio: Decimal


def apply_fund_gate(
    requests: dict[str, Decimal],
    nav: Decimal,
    gate: Decimal,
    carried: dict[str, Decimal] | None = None,
    priority: str = "pro_rata",
) -> GateResult:
    """Fund-level gate: total redemptions on a dealing day <= ``gate`` x ``nav`` (currency units).

    ``requests`` are new redemption amounts, ``carried`` the unfilled remainders from earlier
    gated days. ``priority``:

    * ``"pro_rata"`` (default, the usual document wording): new and carried requests are pooled
      and filled with one common ratio ``cap / total``.
    * ``"carried_first"``: carried requests fill first (pro rata among themselves up to the cap),
      new requests share what is left pro rata.

    ``fill_ratio`` = total filled / total demand (1 when nothing is gated or demand is zero).
    The unfilled remainder is returned in ``carried`` (only positive entries) and must be fed
    back in on the next dealing day together with that day's NAV (compounding drain).
    Amounts are rounded down to ``MONEY_QUANT`` so filled never exceeds the cap.
    """
    _check_dec("nav", nav)
    _check_dec("gate", gate, hi=ONE)
    if priority not in ("pro_rata", "carried_first"):
        raise ValueError(f"priority must be 'pro_rata' or 'carried_first', got {priority!r}")
    carried_in = dict(carried or {})
    for k, v in requests.items():
        _check_dec(f"requests[{k}]", v)
    for k, v in carried_in.items():
        _check_dec(f"carried[{k}]", v)
    cap = nav * gate
    demand_c = {k: v for k, v in carried_in.items()}
    demand_n = dict(requests)
    keys = sorted(set(demand_c) | set(demand_n))
    demand = {k: demand_c.get(k, ZERO) + demand_n.get(k, ZERO) for k in keys}
    total = sum(demand.values(), ZERO)
    if total <= cap:
        return GateResult(dict(demand), {}, ONE)

    def share(amounts: dict[str, Decimal], room: Decimal) -> dict[str, Decimal]:
        tot = sum(amounts.values(), ZERO)
        if tot <= room:
            return dict(amounts)
        return {k: _q(v * room / tot) for k, v in amounts.items()}

    if priority == "pro_rata":
        filled = share(demand, cap)
    else:
        f_c = share(demand_c, cap)
        left = cap - sum(f_c.values(), ZERO)
        f_n = share(demand_n, left)
        filled = {k: f_c.get(k, ZERO) + f_n.get(k, ZERO) for k in keys}
    new_carry = {k: demand[k] - filled[k] for k in keys if demand[k] - filled[k] > 0}
    ratio = sum(filled.values(), ZERO) / total
    return GateResult(filled, new_carry, ratio)


def investor_gate(holding: Decimal, requested: Decimal, fraction: Decimal) -> Decimal:
    """Investor-level gate: pay at most ``fraction`` x ``holding`` per period.

    Returns ``min(requested, holding * fraction)``; the excess is the caller's to carry.
    """
    _check_dec("holding", holding)
    _check_dec("requested", requested)
    _check_dec("fraction", fraction, hi=ONE)
    return min(requested, _q(holding * fraction))


# ---------------------------------------------------------------- lock-ups


@dataclass(frozen=True)
class LockupTerms:
    """Lock-up: ``hard_months`` no redemption, then ``soft_months`` with fee ``soft_fee``.

    ``soft_fee`` is a fraction of the redemption fee base. ``rolling=True`` renews the lock
    from each anniversary of ``hard_months + soft_months`` (redemption is free only on the
    anniversary itself); ``False`` is an initial lock-up, free once it has elapsed once.
    """

    hard_months: int
    soft_months: int
    soft_fee: Decimal
    rolling: bool = False

    def __post_init__(self) -> None:
        if self.hard_months < 0:
            raise ValueError("hard_months must be >= 0")
        if self.soft_months < 0:
            raise ValueError("soft_months must be >= 0")
        _check_dec("soft_fee", self.soft_fee, hi=ONE)


@dataclass(frozen=True)
class LockupResult:
    """Redemption under lock-up: ``paid`` to the investor, ``fee`` kept by the fund."""

    paid: Decimal
    fee: Decimal
    allowed: bool


def lockup_redemption(
    amount: Decimal,
    months_held: int,
    terms: LockupTerms,
    equalisation_credit: Decimal = ZERO,
    fee_base: str = "after_credit",
) -> LockupResult:
    """Apply a lock-up to a redemption of ``amount`` (share value at dealing-day NAV).

    ``months_held`` is whole months since the subscription. Inside the hard period the
    redemption is refused (``paid = fee = 0``). Inside the soft period
    ``fee = soft_fee * base`` and ``paid = amount + equalisation_credit - fee``.
    ``fee_base`` (document-dependent): ``"after_credit"`` (proceeds including the equalisation
    credit, i.e. ``amount + credit``) or ``"before_credit"`` (``amount`` only).
    """
    _check_dec("amount", amount)
    _check_dec("equalisation_credit", equalisation_credit)
    if months_held < 0:
        raise ValueError("months_held must be >= 0")
    if fee_base not in ("after_credit", "before_credit"):
        raise ValueError(f"fee_base must be 'after_credit' or 'before_credit', got {fee_base!r}")
    period = terms.hard_months + terms.soft_months
    elapsed = months_held
    if terms.rolling and period > 0 and months_held >= period:
        elapsed = period if months_held % period == 0 else months_held % period
    if elapsed < terms.hard_months:
        return LockupResult(ZERO, ZERO, False)
    gross = amount + equalisation_credit
    if elapsed < period:
        base = gross if fee_base == "after_credit" else amount
        fee = _q(base * terms.soft_fee)
        return LockupResult(gross - fee, fee, True)
    return LockupResult(gross, ZERO, True)


# ---------------------------------------------------------------- notice and dealing calendar


def notice_ok(request_date: date, dealing_date: date, notice_days: int) -> bool:
    """True when the request is at least ``notice_days`` calendar days before the dealing date."""
    if notice_days < 0:
        raise ValueError("notice_days must be >= 0")
    return (dealing_date - request_date).days >= notice_days


def cutoff_date(dealing_date: date, notice_days: int) -> date:
    """Last request date meeting ``notice_days`` for ``dealing_date``."""
    if notice_days < 0:
        raise ValueError("notice_days must be >= 0")
    return dealing_date - timedelta(days=notice_days)


def _dealing_day(year: int, month: int, rule: str | int, holidays: frozenset[date]) -> date:
    last = calendar.monthrange(year, month)[1]
    if isinstance(rule, int) and not isinstance(rule, bool):
        if not 1 <= rule <= 28:
            raise ValueError("rule day must be in 1..28")
        d = date(year, month, rule)
        step = 1
    elif rule == "last_calendar_day":
        return date(year, month, last)
    elif rule == "last_business_day":
        d = date(year, month, last)
        step = -1
    else:
        raise ValueError(
            "rule must be 'last_business_day', 'last_calendar_day' or a day of month 1..28"
        )
    while d.weekday() >= 5 or d in holidays:
        d += timedelta(days=step)
    return d


def dealing_dates(
    start: date,
    end: date,
    frequency: str = "monthly",
    rule: str | int = "last_business_day",
    holidays: frozenset[date] = frozenset(),
) -> list[date]:
    """Dealing days in ``[start, end]``.

    ``frequency``: ``"monthly"`` or ``"quarterly"`` (Mar/Jun/Sep/Dec). ``rule``:
    ``"last_business_day"`` (Mon-Fri not in ``holidays``, rolling back), ``"last_calendar_day"``
    or a day of month 1..28 (rolling forward past weekends/holidays; may spill into next month).
    """
    if frequency not in ("monthly", "quarterly"):
        raise ValueError(f"frequency must be 'monthly' or 'quarterly', got {frequency!r}")
    if end < start:
        raise ValueError("end must be >= start")
    out: list[date] = []
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        if frequency == "monthly" or m % 3 == 0:
            d = _dealing_day(y, m, rule, holidays)
            if start <= d <= end:
                out.append(d)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return sorted(out)


def earliest_dealing_date(
    request_date: date,
    notice_days: int,
    frequency: str = "monthly",
    rule: str | int = "last_business_day",
    holidays: frozenset[date] = frozenset(),
) -> date:
    """First dealing day satisfying the notice period for a request on ``request_date``."""
    horizon = request_date + timedelta(days=notice_days + 400)
    for d in dealing_dates(request_date, horizon, frequency, rule, holidays):
        if notice_ok(request_date, d, notice_days):
            return d
    raise ValueError("no dealing date found within horizon")  # pragma: no cover


# ---------------------------------------------------------------- holdback


def holdback(amount: Decimal, fraction: Decimal) -> tuple[Decimal, Decimal]:
    """Split redemption proceeds into ``(paid_now, held)``; ``held`` is released after audit.

    ``held = amount * fraction`` (rounded down), ``paid_now = amount - held``.
    """
    _check_dec("amount", amount)
    _check_dec("fraction", fraction, hi=ONE)
    held = _q(amount * fraction)
    return amount - held, held


# ---------------------------------------------------------------- side pocket


@dataclass(frozen=True)
class SidePocket:
    """Side pocket: ``participation`` fractions (sum 1) fixed at designation; ``value`` is the
    current mark of the segregated assets. Investors not in ``participation`` (later
    subscribers) have 0. Redemption rights over the pocket are suspended until
    ``distribute``; fees only apply on realisation/mark (the caller's choice).
    """

    value: Decimal
    participation: dict[str, Decimal] = field(default_factory=dict)

    def share_of(self, investor: str) -> Decimal:
        return self.participation.get(investor, ZERO)

    def distribute(self, amount: Decimal | None = None) -> dict[str, Decimal]:
        """Pro-rata split of ``amount`` (realisation proceeds; default the current mark).

        Sums exactly to ``amount``; later subscribers are absent.
        """
        total = self.value if amount is None else amount
        _check_dec("amount", total, lo=None)
        return _allocate(total, self.participation)

    def with_mark(self, value: Decimal) -> SidePocket:
        """New pocket with a re-marked ``value``; participation unchanged."""
        _check_dec("value", value)
        return SidePocket(value, dict(self.participation))


def designate_side_pocket(holdings: Mapping[str, Decimal], pocket_value: Decimal) -> SidePocket:
    """Designate a side pocket; ``holdings`` are existing investors' shares or capital at the
    designation date (any common unit); participation = holding / total holdings.
    """
    _check_dec("pocket_value", pocket_value)
    for k, v in holdings.items():
        _check_dec(f"holdings[{k}]", v)
    tot = sum(holdings.values(), ZERO)
    if tot <= 0:
        raise ValueError("holdings must have a positive total")
    part = {k: v / tot for k, v in holdings.items() if v > 0}
    return SidePocket(pocket_value, part)


# ---------------------------------------------------------------- pass-through expenses


@dataclass(frozen=True)
class PassThroughExpenses:
    """Itemised expenses charged to investors at cost (PM compensation, data, technology...)."""

    items: dict[str, Decimal]

    def __post_init__(self) -> None:
        for k, v in self.items.items():
            _check_dec(f"items[{k}]", v)

    @property
    def total(self) -> Decimal:
        return sum(self.items.values(), ZERO)

    def allocate(self, navs: Mapping[str, Decimal]) -> dict[str, Decimal]:
        """Allocate total pro rata to ``navs`` (opening NAV per investor); sums exactly."""
        for k, v in navs.items():
            _check_dec(f"navs[{k}]", v)
        return _allocate(self.total, navs)


@dataclass(frozen=True)
class PassThroughResult:
    """Per-investor pass-through economics (currency) and fund-level gross/net returns."""

    gross_pnl: dict[str, Decimal]
    expenses: dict[str, Decimal]
    performance_fee: dict[str, Decimal]
    net_pnl: dict[str, Decimal]
    fund_gross_return: Decimal
    investor_net_return: Decimal


def pass_through_economics(
    navs: Mapping[str, Decimal],
    gross_pnl: Decimal,
    expenses: PassThroughExpenses,
    perf_rate: Decimal,
) -> PassThroughResult:
    """Allocate gross P&L and pass-through expenses pro rata to opening NAV; charge the
    performance fee on each investor's profit AFTER expenses.

    ``perf_fee_i = perf_rate * max(gross_i - expenses_i, 0)``; ``net_i = gross_i - expenses_i -
    perf_fee_i``. No hurdle, high-water mark or loss carry-forward (single period; combine with
    ``vietquant.fund`` crystallisation logic). Both fund-level gross return and investor net
    return (net / opening NAV) are reported because they diverge under pass-through.
    """
    _check_dec("gross_pnl", gross_pnl, lo=None)
    _check_dec("perf_rate", perf_rate, hi=ONE)
    exp = expenses.allocate(navs)
    gross = _allocate(gross_pnl, navs)
    fee = {k: _q(perf_rate * max(gross[k] - exp[k], ZERO)) for k in navs}
    net = {k: gross[k] - exp[k] - fee[k] for k in navs}
    aum = sum(navs.values(), ZERO)
    return PassThroughResult(
        gross,
        exp,
        fee,
        net,
        gross_pnl / aum,
        sum(net.values(), ZERO) / aum,
    )
