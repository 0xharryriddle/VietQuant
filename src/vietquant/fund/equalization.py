"""Performance-fee equalisation: series of shares, equalisation share adjustment, factor/deposit.

Three separate methods share one protocol (``EqualizationMethod``) so that a fund administrator
can run any of them on the same dealing calendar:

* ``SeriesAccounting``: one share series per subscription date, fees accrued per series against
  the series' own high-water mark (its issue price), series rolled into the lead series only when
  both have reached a new HWM and paid a fee (Trinity, *Series of Shares Method*).
* ``EqualisationShareAdjustment``: single NAV per share; subscribers above the peak pay an
  *equalisation credit* (EC) that is converted into extra shares at fee dates; subscribers below
  it suffer a *contingent redemption* (performance fee redemption) of shares for no
  consideration. Two published conventions are supported through ``convention``:

  - ``"crowe"`` (Crowe Horwath, Oct 2017 worked example): the EC is never reduced for
    declines; at a fee date ``min(EC, phi * (GAV - peak) * shares)`` is crystallised into shares
    and the rest is retained until the next HWM; ``performance fee payable`` per tranche is
    ``phi * (GAV - peak) * shares`` unless the premium tranche's GAV is not above its own
    subscription price (then 0).
  - ``"trinity"`` (Trinity Fund Administration, *Equalisation* v1.0): the EC is reduced by
    ``phi * shares * (subscription GAV - GAV)`` when the GAV falls below the subscription GAV and
    recaptured on recovery (up to the maximum EC); ``performance fee payable`` for a premium
    tranche is the part its own gain pays, ``phi * max(0, GAV - max(peak, sub GAV)) * shares``.
    The paper states the rule for one fee period. Across fee dates the tranche's subscription
    GAV is restated to its current share count (EC shares included) and the reset GAV: at a fee
    date that leaves an EC, ``sub GAV = NAV + EC / (phi * shares)``, so the EC is 0 at the new
    peak and whole again where the tranche is back at its entry money. An investor who only
    recovers a loss below its own entry price therefore pays no fee, the paper's stated aim
    that investors pay only on their own uplift (the share rounding of each conversion aside).

* ``EqualisationFactor``: same single-NAV bookkeeping, but a deficit subscriber pays a
  *depreciation deposit* in cash on top of the share price instead of suffering a share
  redemption; the deposit is paid to the manager as the fund recovers and the unused part is
  refunded on redemption. Premium subscribers pay the equalisation factor (= EC, Trinity rules).

Conventions shared by the single-NAV methods (``_PeakBook``):

* ``G`` is the class gross value per share (GAV, before performance-fee accrual) and ``P`` the
  peak, a high-water mark on the post-fee NAV basis. Published ``NAV = G - phi * max(0, G - P)``.
* Subscription price is ``G`` per share (NAV + EC); ``shares = round_down(amount / G, 3 dp)`` and
  only ``shares * G`` is accepted (the rest of the order is left unallocated, never booked).
* At a fee date with ``G > P``: ``fee/share = phi * (G - P)``, ``G`` and ``P`` both reset to the
  post-fee NAV. Fee to the manager is the sum of what the tranches pay (not a plug), including
  the rounding of share adjustments (``rounding``: ROUND_DOWN reproduces Crowe's 18.518 and
  Trinity's 0.018 / 0.057 / 0.034; Trinity prints 0.061 for 8/132, a half-up rounding).
* A *tranche* is one subscription; EC cap, recapture, deficit reference level and deposit are per
  tranche. Redemptions are pro rata over the investor's tranches.
* Accrued fee (a liability, signed: negative = EC owed by the manager's future fees) is
  ``sum_t (f_ps * shares_t - EC_t + CR_t)``; the invariant
  ``sum(capital) == portfolio value + deposits - accrued fee`` is enforced by tests. The accrued
  fee is *hypothetical* until a fee date or a redemption books it; ``Valuation`` reports it per
  investor (``fee_accrued_by_investor``) and every ``SettlementLine`` carries the money its
  tranche pays the manager (``manager_fee``), so an administrator can post fees per investor
  instead of deriving them as a balancing figure.

Series accounting uses ``accounting.FeeTerms`` (hurdle, HWM, day count); the two equalisation
methods take the performance rate only and, like the published examples, have no hurdle.

Limits: no hurdle with the equalisation methods; ``crystallise_on_redemption=False`` waives the
performance fee on redeemed series shares; the series roll-up of an empty lead series is allowed
(lead keeps its HWM).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Protocol, runtime_checkable

from vietquant.fund.accounting import (
    FeeState,
    FeeTerms,
    crystallise,
    hurdle_level,
    performance_fee,
    round_shares,
)

ZERO = Decimal(0)
ONE = Decimal(1)

__all__ = [
    "Advance",
    "EqualisationFactor",
    "EqualisationShareAdjustment",
    "EqualizationMethod",
    "RedemptionResult",
    "SeriesAccounting",
    "Settlement",
    "SettlementLine",
    "SubscriptionResult",
    "Valuation",
]


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class SubscriptionResult:
    """Shares issued and cash received (``shares * price + deposit``).

    ``price`` is the GAV per share paid (NAV + equalisation credit); ``credit`` the credit
    included in it (money); ``deposit`` the depreciation deposit paid on top (factor method).
    """

    investor: str
    tranche: str
    shares: Decimal
    price: Decimal
    nav_per_share: Decimal
    credit: Decimal
    deposit: Decimal
    cash: Decimal


@dataclass(frozen=True)
class SettlementLine:
    """One tranche (or series holding) at a fee date; the columns of the Crowe/Trinity tables.

    ``fee_payable``: performance fee borne by the tranche (convention-dependent, see module
    docstring). ``credit``: equalisation credit available (positive) or contingent redemption /
    deposit charge (negative). ``crystallised``: the part applied now (EC positive, CR negative).
    ``remaining``: EC still at risk after crystallisation. ``recapturable``: EC lost to declines
    that a recovery would restore. ``shares_delta``: shares issued (+) or redeemed (-).
    ``manager_fee``: money this line pays the manager now (the booked fee: tranche fee less the
    EC converted into shares, plus contingent redemption or deposit charge, plus the value of
    any share rounding); the lines of a settlement sum to ``Settlement.fee_paid``.
    """

    investor: str
    tranche: str
    shares_before: Decimal
    fee_payable: Decimal
    credit: Decimal
    crystallised: Decimal
    remaining: Decimal
    recapturable: Decimal
    shares_delta: Decimal
    manager_fee: Decimal = ZERO


@dataclass(frozen=True)
class Settlement:
    """Result of a fee-date settlement. ``fee_paid`` is the money the manager receives;
    ``fee_by_investor()`` splits it by the ``manager_fee`` of the lines."""

    on: date
    gav_per_share: Decimal
    nav_per_share: Decimal
    peak_before: Decimal
    peak_after: Decimal
    lines: tuple[SettlementLine, ...]
    fee_paid: Decimal
    shares_before: Decimal
    shares_after: Decimal

    def fee_by_investor(self) -> dict[str, Decimal]:
        """Booked fee per investor: the sum of each investor's ``manager_fee`` lines."""
        out: dict[str, Decimal] = {}
        for line in self.lines:
            if line.manager_fee:
                out[line.investor] = out.get(line.investor, ZERO) + line.manager_fee
        return out


@dataclass(frozen=True)
class RedemptionResult:
    """A redemption: ``proceeds`` paid to the investor, ``fee_paid`` to the manager.

    ``cash_out = proceeds + fee_paid`` is what leaves the fund's assets (before any lock-up
    fee the administrator retains). ``credit_paid`` is the EC (or refunded deposit) included in
    ``proceeds``; ``adjustment`` the contingent redemption / deposit charge deducted.
    """

    investor: str
    shares: Decimal
    gross_value: Decimal
    proceeds: Decimal
    fee_paid: Decimal
    credit_paid: Decimal
    adjustment: Decimal

    @property
    def cash_out(self) -> Decimal:
        return self.proceeds + self.fee_paid


@dataclass(frozen=True)
class Advance:
    """One valuation step: gross P&L, management fee, expenses, and their per-investor split."""

    gross_pnl: Decimal
    mgmt_fee: Decimal
    expenses: Decimal
    gross_by_investor: dict[str, Decimal]
    mgmt_by_investor: dict[str, Decimal]
    expenses_by_investor: dict[str, Decimal]


@dataclass(frozen=True)
class Valuation:
    """Fund state at a valuation date (money unrounded).

    ``nav = portfolio_value + deposits - fee_accrued``; ``capital[i]`` is investor ``i``'s value
    computed tranche by tranche, so ``sum(capital) == nav`` is a real consistency check.
    ``nav_per_share`` is the published (lead / single-class) NAV per share.
    ``fee_accrued_by_investor[i]`` is the part of ``fee_accrued`` borne by investor ``i``'s
    tranches: the hypothetical fee if crystallised now (negative while an equalisation credit
    exceeds it). It is not booked until a fee date or a redemption.
    """

    portfolio_value: Decimal
    deposits: Decimal
    fee_accrued: Decimal
    nav: Decimal
    nav_per_share: Decimal
    shares: dict[str, Decimal]
    capital: dict[str, Decimal]
    gav_by_investor: dict[str, Decimal]
    fee_accrued_by_investor: dict[str, Decimal] = field(default_factory=dict)


@runtime_checkable
class EqualizationMethod(Protocol):
    """What the fund administrator needs from an equalisation method."""

    name: str

    def subscribe(self, investor: str, amount: Decimal, on: date) -> SubscriptionResult: ...

    def redeem(
        self, investor: str, fraction: Decimal, on: date, dry_run: bool = False
    ) -> RedemptionResult: ...

    def advance(
        self,
        on: date,
        gross_return: Decimal,
        mgmt_fraction: Decimal = ZERO,
        expense_fraction: Decimal = ZERO,
        base: str = "GAV",
    ) -> Advance: ...

    def settle(self, on: date) -> Settlement: ...

    def credit_income(self, amount: Decimal) -> dict[str, Decimal]: ...

    def valuation(self, on: date | None = None) -> Valuation: ...

    def holding_since(self, investor: str) -> date | None: ...


def _check_rate(phi: Decimal) -> None:
    if not isinstance(phi, Decimal) or not ZERO <= phi < ONE:
        raise ValueError(f"performance_rate must be a Decimal in [0, 1), got {phi!r}")


def _check_fraction(fraction: Decimal) -> None:
    if not isinstance(fraction, Decimal) or not ZERO < fraction <= ONE:
        raise ValueError(f"fraction must be a Decimal in (0, 1], got {fraction!r}")


# ---------------------------------------------------------------- single-NAV methods


@dataclass
class _Tranche:
    id: str
    investor: str
    on: date | None
    shares: Decimal
    # GAV per share paid; a premium tranche restates it at each fee date to the level at which
    # its remaining credit is whole again on its current share count (see ``_PeakBook.settle``)
    sub_gav: Decimal
    ref: Decimal  # level up to which contingent redemption has been charged
    credit_cap: Decimal = ZERO  # maximum remaining equalisation credit (money)
    deposit: Decimal = ZERO  # depreciation deposit held (money, factor method)


class _PeakBook:
    """Shared engine of the share-adjustment and factor methods (see module docstring)."""

    name = "peak_book"
    _convention = "trinity"
    _deposit_mode = False

    def __init__(
        self,
        performance_rate: Decimal,
        initial_price: Decimal = Decimal(100),
        share_places: int = 3,
        rounding: str = ROUND_DOWN,
    ) -> None:
        _check_rate(performance_rate)
        if not isinstance(initial_price, Decimal) or initial_price <= ZERO:
            raise ValueError(f"initial_price must be a positive Decimal, got {initial_price!r}")
        if share_places < 0:
            raise ValueError("share_places must be >= 0")
        self.phi = performance_rate
        self.gav = initial_price
        self.peak = initial_price
        self.share_places = share_places
        self.rounding = rounding
        self.tranches: list[_Tranche] = []
        self._n = 0

    # -- helpers
    def _levels(self, gav: Decimal) -> tuple[Decimal, Decimal]:
        f_ps = self.phi * max(ZERO, gav - self.peak)
        return f_ps, gav - f_ps

    def _credit_now(self, t: _Tranche, gav: Decimal) -> Decimal:
        if t.credit_cap <= ZERO:
            return ZERO
        if self._convention == "crowe":
            return t.credit_cap
        red = self.phi * t.shares * max(ZERO, t.sub_gav - gav)
        return max(ZERO, t.credit_cap - red)

    def _is_deficit(self, t: _Tranche) -> bool:
        return t.credit_cap <= ZERO and t.ref < self.peak

    def _cr(self, t: _Tranche, gav: Decimal, shares: Decimal | None = None) -> Decimal:
        sh = t.shares if shares is None else shares
        return self.phi * sh * max(ZERO, min(gav, self.peak) - t.ref)

    @property
    def total_shares(self) -> Decimal:
        return sum((t.shares for t in self.tranches), ZERO)

    def mark(self, on: date | None, gav_per_share: Decimal) -> None:
        """Set the class GAV per share directly (used for worked examples and index paths)."""
        if gav_per_share <= ZERO:
            raise ValueError("gav_per_share must be > 0")
        self.gav = gav_per_share

    def nav_per_share(self) -> Decimal:
        return self._levels(self.gav)[1]

    # -- protocol
    def subscribe(self, investor: str, amount: Decimal, on: date) -> SubscriptionResult:
        if not isinstance(amount, Decimal) or amount <= ZERO:
            raise ValueError(f"amount must be a positive Decimal, got {amount!r}")
        gav, peak = self.gav, self.peak
        dd = self.phi * (peak - gav) if (self._deposit_mode and gav < peak) else ZERO
        shares = round_shares(amount / (gav + dd), self.share_places, ROUND_DOWN)
        if shares <= ZERO:
            raise ValueError(f"amount {amount} is too small to issue a share at {gav + dd}")
        self._n += 1
        tid = f"{investor}#{self._n}"
        cap = self.phi * (gav - peak) * shares if gav > peak else ZERO
        t = _Tranche(tid, investor, on, shares, gav, gav, cap, dd * shares)
        self.tranches.append(t)
        _, nav_ps = self._levels(gav)
        return SubscriptionResult(
            investor, tid, shares, gav, nav_ps, cap, t.deposit, shares * gav + t.deposit
        )

    def advance(
        self,
        on: date,
        gross_return: Decimal,
        mgmt_fraction: Decimal = ZERO,
        expense_fraction: Decimal = ZERO,
        base: str = "GAV",
    ) -> Advance:
        """Apply ``gross_return`` then deduct fees: ``G' = G (1 + r) - base_ps * m - G * e``.

        ``mgmt_fraction`` is ``rate * year_fraction`` for the step; ``base`` selects GAV or the
        published NAV per share as the fee base (opening values); ``expense_fraction`` is
        pass-through expense over opening GAV. The fund's gross P&L is ``shares * G * r``.
        """
        if base not in ("GAV", "NAV"):
            raise ValueError(f"base must be 'GAV' or 'NAV', got {base!r}")
        gav = self.gav
        base_ps = gav if base == "GAV" else self.nav_per_share()
        gross_ps = gav * gross_return
        mgmt_ps = base_ps * mgmt_fraction
        exp_ps = gav * expense_fraction
        new = gav + gross_ps - mgmt_ps - exp_ps
        if new <= ZERO:
            raise ValueError("gross return and fees would wipe out the fund")
        by_inv: dict[str, Decimal] = {}
        for t in self.tranches:
            by_inv[t.investor] = by_inv.get(t.investor, ZERO) + t.shares
        self.gav = new
        return Advance(
            self.total_shares * gross_ps,
            self.total_shares * mgmt_ps,
            self.total_shares * exp_ps,
            {k: v * gross_ps for k, v in by_inv.items()},
            {k: v * mgmt_ps for k, v in by_inv.items()},
            {k: v * exp_ps for k, v in by_inv.items()},
        )

    def credit_income(self, amount: Decimal) -> dict[str, Decimal]:
        """Credit cash the fund retained (e.g. a lock-up fee) to holders pro rata to GAV."""
        n = self.total_shares
        if amount == ZERO or n == ZERO:
            return {}
        pv = n * self.gav
        out: dict[str, Decimal] = {}
        for t in self.tranches:
            out[t.investor] = out.get(t.investor, ZERO) + amount * t.shares * self.gav / pv
        self.gav = self.gav * (ONE + amount / pv)
        return out

    def holding_since(self, investor: str) -> date | None:
        dates = [t.on for t in self.tranches if t.investor == investor and t.on is not None]
        return max(dates) if dates else None

    # -- valuation
    def _tranche_value(self, t: _Tranche, gav: Decimal) -> tuple[Decimal, Decimal]:
        """(investor value, manager accrual) of one tranche at ``gav`` if settled now."""
        f_ps, nav_ps = self._levels(gav)
        sh = t.shares
        if t.credit_cap > ZERO:
            ec = self._credit_now(t, gav)
            return sh * nav_ps + ec, f_ps * sh - ec
        if self._is_deficit(t):
            cr = self._cr(t, gav)
            if self._deposit_mode:
                pay = min(t.deposit, cr)
                return sh * nav_ps + t.deposit - pay, f_ps * sh + pay
            return sh * nav_ps - cr, f_ps * sh + cr
        return sh * nav_ps, f_ps * sh

    def valuation(self, on: date | None = None) -> Valuation:
        gav = self.gav
        shares: dict[str, Decimal] = {}
        capital: dict[str, Decimal] = {}
        gav_i: dict[str, Decimal] = {}
        fee_i: dict[str, Decimal] = {}
        fee = ZERO
        deposits = ZERO
        for t in self.tranches:
            v, f = self._tranche_value(t, gav)
            shares[t.investor] = shares.get(t.investor, ZERO) + t.shares
            capital[t.investor] = capital.get(t.investor, ZERO) + v
            gav_i[t.investor] = gav_i.get(t.investor, ZERO) + t.shares * gav
            fee_i[t.investor] = fee_i.get(t.investor, ZERO) + f
            fee += f
            deposits += t.deposit
        pv = self.total_shares * gav
        return Valuation(
            pv,
            deposits,
            fee,
            pv + deposits - fee,
            self.nav_per_share(),
            shares,
            capital,
            gav_i,
            fee_i,
        )

    # -- settlement
    def _plan(self, gav: Decimal):
        f_ps, nav = self._levels(gav)
        plan = []
        for t in self.tranches:
            sh = t.shares
            kind = "normal"
            credit = crystallised = remaining = recapt = delta = payable = ZERO
            mgr = f_ps * sh
            payable = f_ps * sh
            if t.credit_cap > ZERO:
                kind = "premium"
                credit = self._credit_now(t, gav)
                applied = min(credit, f_ps * sh) if f_ps > ZERO else ZERO
                delta = round_shares(applied / nav, self.share_places, self.rounding)
                crystallised = applied
                remaining = credit - applied
                recapt = t.credit_cap - credit
                mgr = f_ps * sh - delta * nav
                if self._convention == "crowe":
                    payable = f_ps * sh if gav > t.sub_gav else ZERO
                else:
                    payable = self.phi * max(ZERO, gav - max(self.peak, t.sub_gav)) * sh
            elif self._is_deficit(t):
                kind = "deficit"
                cr = self._cr(t, gav)
                credit = -cr
                if self._deposit_mode:
                    pay = min(t.deposit, cr)
                    crystallised = -pay
                    mgr = f_ps * sh + pay
                else:
                    red = min(sh, round_shares(cr / nav, self.share_places, self.rounding))
                    delta = -red
                    crystallised = -cr
                    mgr = f_ps * sh + red * nav
            plan.append((t, kind, credit, crystallised, remaining, recapt, delta, payable, mgr))
        return f_ps, nav, plan

    def settle(self, on: date) -> Settlement:
        """Crystallise at a fee date: fees, EC / contingent redemption conversion, new peak."""
        gav = self.gav
        f_ps, nav, plan = self._plan(gav)
        lines = []
        fee_paid = ZERO
        before = self.total_shares
        peak_before = self.peak
        raising = gav > self.peak
        for t, kind, credit, crystallised, remaining, recapt, delta, payable, mgr in plan:
            lines.append(
                SettlementLine(
                    t.investor,
                    t.id,
                    t.shares,
                    payable,
                    credit,
                    crystallised,
                    remaining,
                    recapt,
                    delta,
                    mgr,
                )
            )
            fee_paid += mgr
            t.shares += delta
            if kind == "premium":
                t.credit_cap -= max(ZERO, crystallised)
            elif kind == "deficit" and self._deposit_mode:
                t.deposit -= -crystallised
            if raising:
                if t.credit_cap > ZERO:
                    # the credit kept is phi * shares * (sub GAV - G) on the share count before
                    # this date; the tranche now holds more shares at the reset level nav, so
                    # restate sub GAV where that credit is whole again: the credit is 0 at the
                    # new peak and the investor pays no fee while recovering its own entry price
                    t.sub_gav = nav + t.credit_cap / (self.phi * t.shares)
                else:
                    t.sub_gav = t.ref = nav
            elif kind == "deficit":
                t.ref = max(t.ref, gav)
        if raising:
            self.gav = nav
            self.peak = nav
        self.tranches = [t for t in self.tranches if t.shares > ZERO]
        return Settlement(
            on, gav, nav, peak_before, self.peak, tuple(lines), fee_paid, before, self.total_shares
        )

    def redeem(
        self, investor: str, fraction: Decimal, on: date, dry_run: bool = False
    ) -> RedemptionResult:
        """Redeem ``fraction`` of every tranche of ``investor`` at the current GAV.

        Per tranche (``s`` shares redeemed of ``S`` held, ``f = s / S``): premium pays
        ``s * NAV + f * EC``; deficit pays ``s * NAV - CR`` (share adjustment) or
        ``s * NAV + f * (deposit - charge)`` (factor); the performance fee on the redeemed shares
        goes to the manager and the peak is unchanged. Redeemed share counts round half up to
        ``share_places`` (exactly all shares when ``fraction == 1``).
        """
        _check_fraction(fraction)
        gav = self.gav
        f_ps, nav = self._levels(gav)
        mine = [t for t in self.tranches if t.investor == investor]
        if not mine:
            raise ValueError(f"investor {investor!r} holds no shares")
        tot_sh = proceeds = fee = credit_paid = adj = ZERO
        for t in mine:
            s = (
                t.shares
                if fraction == ONE
                else min(
                    t.shares, round_shares(t.shares * fraction, self.share_places, ROUND_HALF_UP)
                )
            )
            if s <= ZERO:
                continue
            f = s / t.shares
            gross = s * nav
            if t.credit_cap > ZERO:
                ec = f * self._credit_now(t, gav)
                p, m = gross + ec, f_ps * s - ec
                credit_paid += ec
            elif self._is_deficit(t):
                cr = self._cr(t, gav)
                if self._deposit_mode:
                    pay = min(t.deposit, cr)
                    refund = f * (t.deposit - pay)
                    p, m = gross + refund, f_ps * s + f * pay
                    credit_paid += refund
                    adj += f * pay
                else:
                    c = self._cr(t, gav, s)
                    p, m = gross - c, f_ps * s + c
                    adj += c
            else:
                p, m = gross, f_ps * s
            proceeds += p
            fee += m
            tot_sh += s
            if not dry_run:
                t.credit_cap -= t.credit_cap * f
                t.deposit -= t.deposit * f
                t.shares -= s
        if not dry_run:
            self.tranches = [t for t in self.tranches if t.shares > ZERO]
        return RedemptionResult(investor, tot_sh, tot_sh * gav, proceeds, fee, credit_paid, adj)


class EqualisationShareAdjustment(_PeakBook):
    """Equalisation share adjustment: equalisation credit / contingent redemption.

    ``convention`` is ``"crowe"`` or ``"trinity"`` (module docstring). ``rounding`` applies to
    shares issued / redeemed at fee dates (default ROUND_DOWN, 3 dp). Tracks a per-tranche
    ledger: subscription GAV, EC cap (maximum EC), recapturable EC, deficit reference level.
    """

    name = "equalisation_shares"

    def __init__(
        self,
        performance_rate: Decimal,
        convention: str = "trinity",
        initial_price: Decimal = Decimal(100),
        share_places: int = 3,
        rounding: str = ROUND_DOWN,
    ) -> None:
        if convention not in ("crowe", "trinity"):
            raise ValueError(f"convention must be 'crowe' or 'trinity', got {convention!r}")
        super().__init__(performance_rate, initial_price, share_places, rounding)
        self._convention = convention
        self.convention = convention


class EqualisationFactor(_PeakBook):
    """Equalisation factor / depreciation deposit (Trinity)."""

    name = "equalisation_factor"
    _deposit_mode = True


# ---------------------------------------------------------------- series of shares


@dataclass
class _Series:
    id: str
    on: date
    gav: Decimal
    hwm: Decimal
    hwm_date: date
    holders: dict[str, Decimal] = field(default_factory=dict)


class SeriesAccounting:
    """Series of shares: new series per subscription date, roll-up into the lead series.

    ``issue_price`` is the price of every new series (Trinity: 1,000 for each). Each series
    carries its own gross value per share and HWM (initially the issue price); performance fee
    is accrued per series (``fee_ps`` via ``accounting.performance_fee``, so hurdles, HWM and
    catch-up apply), and crystallised at ``settle``. After crystallising, a non-lead series is
    exchanged into the lead series at post-fee NAVs iff it paid a fee and so did the lead; the
    lead shares issued are rounded to ``share_places`` with ``rounding`` (ROUND_HALF_UP
    reproduces Trinity's 923.466 / 853.890) and the rounding difference in value goes to the
    manager's fee line. Share counts of different series are different units: use ``capital``.
    ``holding_since`` is the investor's latest subscription date (kept through roll-ups).
    """

    name = "series"

    def __init__(
        self,
        terms: FeeTerms,
        issue_price: Decimal = Decimal(100),
        share_places: int = 3,
        rounding: str = ROUND_HALF_UP,
        rollup: bool = True,
        holidays: frozenset[date] = frozenset(),
    ) -> None:
        if not isinstance(issue_price, Decimal) or issue_price <= ZERO:
            raise ValueError(f"issue_price must be a positive Decimal, got {issue_price!r}")
        self.terms = terms
        self.issue_price = issue_price
        self.share_places = share_places
        self.rounding = rounding
        self.rollup = rollup
        self.holidays = holidays
        self.series: list[_Series] = []
        self._first: dict[str, date] = {}
        self._on: date | None = None
        self._n = 0

    # -- helpers
    def _fee_ps(self, s: _Series, on: date | None) -> Decimal:
        t = self.terms
        if t.hurdle_kind != "none" and on is not None:
            level = hurdle_level(s.hwm, t, s.hwm_date, on, self.holidays)
        else:
            level = s.hwm if t.hurdle_kind != "none" else None
        return performance_fee(s.gav, s.hwm, t, level)

    def _shares(self, s: _Series) -> Decimal:
        return sum(s.holders.values(), ZERO)

    def mark(self, on: date | None, lead_gav_per_share: Decimal) -> None:
        """Scale every series so the lead GAV per share equals ``lead_gav_per_share``."""
        if not self.series:
            raise ValueError("no series")
        k = lead_gav_per_share / self.series[0].gav
        for s in self.series:
            s.gav *= k

    # -- protocol
    def subscribe(self, investor: str, amount: Decimal, on: date) -> SubscriptionResult:
        if not isinstance(amount, Decimal) or amount <= ZERO:
            raise ValueError(f"amount must be a positive Decimal, got {amount!r}")
        shares = round_shares(amount / self.issue_price, self.share_places, ROUND_DOWN)
        if shares <= ZERO:
            raise ValueError(f"amount {amount} is too small to issue a share")
        target = next((s for s in self.series if s.on == on), None)
        if target is None:
            target = _Series(f"S{self._n + 1}", on, self.issue_price, self.issue_price, on)
            self._n += 1
            self.series.append(target)
        target.holders[investor] = target.holders.get(investor, ZERO) + shares
        self._first[investor] = on
        cash = shares * self.issue_price
        return SubscriptionResult(
            investor, target.id, shares, self.issue_price, self.issue_price, ZERO, ZERO, cash
        )

    def advance(
        self,
        on: date,
        gross_return: Decimal,
        mgmt_fraction: Decimal = ZERO,
        expense_fraction: Decimal = ZERO,
        base: str = "GAV",
    ) -> Advance:
        """Per series: ``g' = g (1 + r) - base_ps * m - g * e`` (base GAV or series NAV)."""
        if base not in ("GAV", "NAV"):
            raise ValueError(f"base must be 'GAV' or 'NAV', got {base!r}")
        gross = mgmt = exp = ZERO
        g_i: dict[str, Decimal] = {}
        m_i: dict[str, Decimal] = {}
        e_i: dict[str, Decimal] = {}
        for s in self.series:
            base_ps = s.gav if base == "GAV" else s.gav - self._fee_ps(s, self._on)
            gps = s.gav * gross_return
            mps = base_ps * mgmt_fraction
            eps = s.gav * expense_fraction
            new = s.gav + gps - mps - eps
            if new <= ZERO:
                raise ValueError("gross return and fees would wipe out a series")
            for inv, sh in s.holders.items():
                g_i[inv] = g_i.get(inv, ZERO) + sh * gps
                m_i[inv] = m_i.get(inv, ZERO) + sh * mps
                e_i[inv] = e_i.get(inv, ZERO) + sh * eps
            n = self._shares(s)
            gross += n * gps
            mgmt += n * mps
            exp += n * eps
            s.gav = new
        self._on = on
        return Advance(gross, mgmt, exp, g_i, m_i, e_i)

    def credit_income(self, amount: Decimal) -> dict[str, Decimal]:
        pv = sum((self._shares(s) * s.gav for s in self.series), ZERO)
        if amount == ZERO or pv == ZERO:
            return {}
        out: dict[str, Decimal] = {}
        for s in self.series:
            for inv, sh in s.holders.items():
                out[inv] = out.get(inv, ZERO) + amount * sh * s.gav / pv
        k = ONE + amount / pv
        for s in self.series:
            s.gav *= k
        return out

    def holding_since(self, investor: str) -> date | None:
        return self._first.get(investor)

    def valuation(self, on: date | None = None) -> Valuation:
        on = on or self._on
        shares: dict[str, Decimal] = {}
        capital: dict[str, Decimal] = {}
        gav_i: dict[str, Decimal] = {}
        fee_i: dict[str, Decimal] = {}
        fee = pv = ZERO
        nav_ps = ZERO
        for k, s in enumerate(self.series):
            f_ps = self._fee_ps(s, on)
            if k == 0:
                nav_ps = s.gav - f_ps
            for inv, sh in s.holders.items():
                shares[inv] = shares.get(inv, ZERO) + sh
                capital[inv] = capital.get(inv, ZERO) + sh * (s.gav - f_ps)
                gav_i[inv] = gav_i.get(inv, ZERO) + sh * s.gav
                fee_i[inv] = fee_i.get(inv, ZERO) + sh * f_ps
            n = self._shares(s)
            fee += n * f_ps
            pv += n * s.gav
        return Valuation(pv, ZERO, fee, pv - fee, nav_ps, shares, capital, gav_i, fee_i)

    def settle(self, on: date) -> Settlement:
        """Crystallise every series; roll paid-up series into the lead series."""
        lines: list[SettlementLine] = []
        fee_paid = ZERO
        before = ZERO
        paid: dict[str, bool] = {}
        lead = self.series[0] if self.series else None
        nav_pub = lead.gav if lead else ZERO
        for s in self.series:
            n = self._shares(s)
            before += n
            res = crystallise(s.gav, FeeState(s.hwm, s.hwm_date), self.terms, on, self.holidays)
            paid[s.id] = res.fee > ZERO
            fee_paid += n * res.fee
            for inv, sh in s.holders.items():
                lines.append(
                    SettlementLine(
                        inv, s.id, sh, sh * res.fee, ZERO, ZERO, ZERO, ZERO, ZERO, sh * res.fee
                    )
                )
            s.gav = res.nav
            s.hwm, s.hwm_date = res.after.hwm, res.after.hwm_date
        if lead is not None:
            nav_pub = lead.gav
        if self.rollup and lead is not None and paid.get(lead.id, False):
            for s in self.series[1:]:
                if not paid[s.id]:
                    continue
                for inv, sh in s.holders.items():
                    new = round_shares(sh * s.gav / lead.gav, self.share_places, self.rounding)
                    dust = sh * s.gav - new * lead.gav  # share rounding, kept by the manager
                    fee_paid += dust
                    lead.holders[inv] = lead.holders.get(inv, ZERO) + new
                    lines.append(
                        SettlementLine(inv, s.id, sh, ZERO, ZERO, ZERO, ZERO, ZERO, new - sh, dust)
                    )
                s.holders = {}
        self.series = [s for s in self.series if s.holders]
        after = sum((self._shares(s) for s in self.series), ZERO)
        return Settlement(
            on,
            lead.gav if lead else ZERO,
            nav_pub,
            ZERO,
            lead.hwm if lead else ZERO,
            tuple(lines),
            fee_paid,
            before,
            after,
        )

    def redeem(
        self, investor: str, fraction: Decimal, on: date, dry_run: bool = False
    ) -> RedemptionResult:
        """Redeem ``fraction`` of the investor's holding in every series at series NAV.

        The performance fee accrued on the redeemed shares is crystallised (paid to the manager)
        when ``terms.crystallise_on_redemption`` is true, otherwise waived.
        """
        _check_fraction(fraction)
        mine = [s for s in self.series if investor in s.holders]
        if not mine:
            raise ValueError(f"investor {investor!r} holds no shares")
        tot = proceeds = fee = gross = ZERO
        for s in mine:
            held = s.holders[investor]
            sh = (
                held
                if fraction == ONE
                else min(held, round_shares(held * fraction, self.share_places, ROUND_HALF_UP))
            )
            if sh <= ZERO:
                continue
            f_ps = self._fee_ps(s, on) if self.terms.crystallise_on_redemption else ZERO
            proceeds += sh * (s.gav - f_ps)
            fee += sh * f_ps
            gross += sh * s.gav
            tot += sh
            if not dry_run:
                if sh == held:
                    del s.holders[investor]
                else:
                    s.holders[investor] = held - sh
        if not dry_run:
            self.series = [s for s in self.series if s.holders]
            if not any(investor in s.holders for s in self.series):
                self._first.pop(investor, None)
        return RedemptionResult(investor, tot, gross, proceeds, fee, ZERO, ZERO)
