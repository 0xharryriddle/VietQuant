"""Cost-of-carry forward and futures prices, implied carry rates and arbitrage bounds.

Model: no arbitrage with a constant, continuously compounded rate ``r``.  Buying the asset
today and carrying it to ``t`` must cost the same as buying it forward::

    continuous yield q, storage rate u, convenience yield y:   F = S e^((r - q + u - y) t)
    known cash income with present value I, storage cost PV U: F = (S - I + U) e^(r t)
    value of a long forward struck at K:                       f = (F - K) e^(-r t)

* :func:`forward_price` -- fair forward or futures price with continuous yield, storage rate
  and convenience yield.
* :func:`forward_price_discrete` -- fair price with dated cash dividends and storage costs.
* :func:`index_futures_fair_value` -- index-futures fair value from a dividend schedule in
  index points (:class:`IndexFairValue`).
* :func:`implied_repo_rate` -- the financing rate at which a futures price is fair.
* :func:`implied_dividend_yield` -- the continuous yield at which a futures price is fair.
* :func:`basis` -- futures price minus spot price.
* :func:`annualised_carry` -- the basis as an annual rate (simple, compound or continuous).
* :func:`forward_value` -- value today of a forward contract agreed earlier.
* :func:`arbitrage_bounds` -- the no-arbitrage band for a futures price with transaction costs
  and different borrowing and lending rates (:class:`ArbitrageBounds`).

Units and conventions: ``t`` and dividend times are years from today; rates and yields are
annual decimals, continuously compounded; prices and cash amounts are in the currency (or index
points) of the spot price.  The basis is ``futures - spot``: positive in contango, negative in
backwardation.  This is the sign of :func:`vietquant.fund.relative_value.annualised_basis`;
some texts define the basis the other way round.

Forward and futures prices: with a constant (or deterministic) interest rate the two are
equal (Cox, Ingersoll and Ross 1981), so every function here applies to both.  When rates are
random and correlated with the underlying, daily settlement makes them differ.  This module has
no convexity adjustment for that.

References:
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson (textbook source of the
    cost-of-carry formulas; edition and chapter numbers not checked).
    Cox, J. C., Ingersoll, J. E. and Ross, S. A. (1981), "The relation between forward prices
    and futures prices", Journal of Financial Economics 9(4), 321-346,
    doi:10.1016/0304-405X(81)90002-7.
    Cornell, B. and French, K. R. (1983), "The pricing of stock index futures", Journal of
    Futures Markets 3(1), 1-14, doi:10.1002/fut.3990030102.
    MacKinlay, A. C. and Ramaswamy, K. (1988), "Index-futures arbitrage and the behavior of
    stock index futures prices", Review of Financial Studies 1(2), 137-158,
    doi:10.1093/rfs/1.2.137.

What this module does not do: day counts, settlement lags, margin financing, taxes, a term
structure of rates beyond one zero rate per cash flow, the futures convexity adjustment,
delivery options of bond futures, and any statement about what a market price should be.  It
contains no market data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics.roots import RootError, bracket_root, brentq

__all__ = [
    "ArbitrageBounds",
    "IndexFairValue",
    "annualised_carry",
    "arbitrage_bounds",
    "basis",
    "forward_price",
    "forward_price_discrete",
    "forward_value",
    "implied_dividend_yield",
    "implied_repo_rate",
    "index_futures_fair_value",
]

CashFlows = Sequence[tuple[float, float]]


# ------------------------------------------------------------------------------- validation
def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")


def _check_positive(**values: float) -> None:
    _check_finite(**values)
    for name, value in values.items():
        if value <= 0.0:
            raise ValueError(f"{name} must be positive")


def _check_cashflows(name: str, flows: CashFlows, t: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for flow in flows:
        if len(flow) != 2:
            raise ValueError(f"{name} must contain (time, amount) pairs")
        when, amount = flow
        _check_finite(**{f"{name} time": when, f"{name} amount": amount})
        if not 0.0 <= when <= t:
            raise ValueError(f"{name} time must lie in [0, t]")
        if amount < 0.0:
            raise ValueError(f"{name} amount must be non-negative")
        out.append((float(when), float(amount)))
    return out


def _present_value(
    name: str, flows: list[tuple[float, float]], r: float, rates: Sequence[float] | None
) -> float:
    if rates is None:
        return math.fsum(amount * math.exp(-r * when) for when, amount in flows)
    if len(rates) != len(flows):
        raise ValueError(f"{name} must have one rate per cash flow")
    for rate in rates:
        _check_finite(**{name: rate})
    return math.fsum(
        amount * math.exp(-rate * when) for (when, amount), rate in zip(flows, rates, strict=True)
    )


# ---------------------------------------------------------------------------- forward prices
def forward_price(
    spot: float,
    t: float,
    r: float,
    q: float = 0.0,
    *,
    storage: float = 0.0,
    convenience: float = 0.0,
) -> float:
    """Fair forward (or futures) price with continuous carry: ``S e^((r - q + u - y) t)``.

    Args:
        spot: price today.  t: years to delivery (``t = 0`` returns ``spot``).
        r: risk-free (financing) rate.  q: income yield of the asset (dividend yield, or the
            foreign interest rate for a currency).
        storage: storage cost ``u`` as a continuous rate, a proportion of the price per year.
        convenience: convenience yield ``y`` of a consumption commodity.

    Returns:
        The delivery price that makes the contract worth zero today.
    """
    _check_positive(spot=spot)
    _check_finite(t=t, r=r, q=q, storage=storage, convenience=convenience)
    if t < 0.0:
        raise ValueError("t must be non-negative")
    return spot * math.exp((r - q + storage - convenience) * t)


def forward_price_discrete(
    spot: float,
    t: float,
    r: float,
    dividends: CashFlows = (),
    *,
    storage_costs: CashFlows = (),
    dividend_rates: Sequence[float] | None = None,
) -> float:
    """Fair forward (or futures) price with dated cash flows: ``(S - I + U) e^(r t)``.

    ``I`` is the present value of the income the holder of the asset receives before delivery
    and ``U`` the present value of the storage costs the holder pays.

    Args:
        spot: price today.  t: years to delivery.  r: zero rate for maturity ``t``.
        dividends: ``(time, amount)`` pairs, ``0 <= time <= t``, amounts in price units.  An
            amount dated exactly ``t`` is counted as received by the holder of the asset.
        storage_costs: ``(time, amount)`` pairs paid by the holder, discounted at ``r``.
        dividend_rates: optional zero rate for each dividend date (same order as ``dividends``);
            ``None`` discounts every dividend at ``r``.

    Raises:
        ValueError: the present value of the dividends is not below ``spot + U``.
    """
    _check_positive(spot=spot, t=t)
    _check_finite(r=r)
    divs = _check_cashflows("dividends", dividends, t)
    costs = _check_cashflows("storage_costs", storage_costs, t)
    income = _present_value("dividend_rates", divs, r, dividend_rates)
    carried = spot - income + _present_value("storage_costs", costs, r, None)
    if carried <= 0.0:
        raise ValueError("dividends must have a present value below the spot price")
    return carried * math.exp(r * t)


@dataclass(frozen=True, slots=True)
class IndexFairValue:
    """Fair value of an index future (see :func:`index_futures_fair_value`).

    Attributes:
        fair_value: ``(index - dividend_pv) e^(r t)``, index points.
        dividend_pv: present value of the dividends paid before expiry, index points.
        implied_yield: the continuous dividend yield ``q`` with ``index e^((r - q) t) =
            fair_value``.
        basis: ``fair_value - index``, index points.
        carry: ``basis / index / t``, the fair basis as a simple annual rate.
    """

    fair_value: float
    dividend_pv: float
    implied_yield: float
    basis: float
    carry: float


def index_futures_fair_value(
    index: float, t: float, r: float, dividends: CashFlows = ()
) -> IndexFairValue:
    """Fair value of an index future from a schedule of dividends in index points.

    ``dividends`` holds ``(time, points)`` pairs: the index points that go ex-dividend at each
    date (cash dividend times index weight, summed over constituents) for a price-return
    index.  Dividends are discounted at ``r`` from their dates, which treats the ex-date as the
    cash date.  A total-return index has no dividend drop; pass no dividends.

    Returns:
        :class:`IndexFairValue`.
    """
    _check_positive(index=index)
    fair = forward_price_discrete(index, t, r, dividends)
    pv = index - fair * math.exp(-r * t)
    return IndexFairValue(
        fair_value=fair,
        dividend_pv=pv,
        implied_yield=r - math.log(fair / index) / t,
        basis=fair - index,
        carry=(fair / index - 1.0) / t,
    )


# ----------------------------------------------------------------------------- implied rates
def implied_repo_rate(
    spot: float, futures: float, t: float, q: float = 0.0, *, dividends: CashFlows = ()
) -> float:
    """Financing rate at which ``futures`` is the fair price (continuously compounded).

    Without cash dividends ``r = ln(F / S) / t + q``.  With ``dividends`` (``(time, amount)``
    pairs) the rate solves ``(S - sum_i D_i e^(-r t_i)) e^((r - q) t) = F`` by Brent's method.
    It is the return earned by buying the asset and selling the future (cash and carry).

    Raises:
        ValueError: no rate between -100% and +1000% a year reproduces ``futures``.
    """
    _check_positive(spot=spot, futures=futures, t=t)
    _check_finite(q=q)
    divs = _check_cashflows("dividends", dividends, t)
    if not divs:
        return math.log(futures / spot) / t + q

    def gap(r: float) -> float:
        carried = spot - math.fsum(amount * math.exp(-r * when) for when, amount in divs)
        return carried * math.exp((r - q) * t) - futures

    try:
        lo, hi = bracket_root(gap, -0.05, 0.25, lower=-1.0, upper=10.0)
        return brentq(gap, lo, hi, xtol=1e-15)
    except RootError:
        raise ValueError("futures has no implied repo rate for these dividends") from None


def implied_dividend_yield(spot: float, futures: float, t: float, r: float) -> float:
    """Continuous yield ``q = r - ln(F / S) / t`` at which ``futures`` is the fair price.

    For a commodity the same number is the convenience yield net of storage costs.  It is
    negative when the future trades above ``S e^(r t)``.
    """
    _check_positive(spot=spot, futures=futures, t=t)
    _check_finite(r=r)
    return r - math.log(futures / spot) / t


# ----------------------------------------------------------------------------- basis, carry
def basis(spot: float, futures: float) -> float:
    """Basis ``futures - spot`` in price units (positive in contango)."""
    _check_positive(spot=spot, futures=futures)
    return futures - spot


def annualised_carry(
    spot: float,
    futures: float,
    t: float,
    *,
    compounding: Literal["simple", "compound", "continuous"] = "simple",
) -> float:
    """The basis as an annual rate over ``t`` years.

    ``"simple"``: ``(F/S - 1) / t``; ``"compound"``: ``(F/S)^(1/t) - 1``; ``"continuous"``:
    ``ln(F/S) / t``, which equals ``r - q`` for a fairly priced future.  The first two equal
    ``fund.relative_value.annualised_basis(spot, futures, days)`` with ``t = days / 365``.
    Positive in contango: a long-spot, short-future position earns it before financing costs.
    """
    _check_positive(spot=spot, futures=futures, t=t)
    ratio = futures / spot
    if compounding == "simple":
        return (ratio - 1.0) / t
    if compounding == "compound":
        return ratio ** (1.0 / t) - 1.0
    if compounding == "continuous":
        return math.log(ratio) / t
    raise ValueError("compounding must be 'simple', 'compound' or 'continuous'")


def forward_value(
    forward: float,
    delivery: float,
    t: float,
    r: float,
    *,
    position: Literal["long", "short"] = "long",
) -> float:
    """Value today of a forward contract agreed earlier: ``(F - K) e^(-r t)`` for the long side.

    Args:
        forward: today's fair forward price ``F`` for the contract's delivery date.
        delivery: the delivery price ``K`` written in the contract.
        t: years to delivery (``t = 0`` gives ``F - K``).  r: zero rate for ``t``.
        position: ``"long"`` (buys at ``K``) or ``"short"``.

    Returns:
        Value per unit of the underlying.  A futures position marked to market daily has value
        zero after each settlement; this function is for forwards.
    """
    _check_positive(forward=forward, delivery=delivery)
    _check_finite(t=t, r=r)
    if t < 0.0:
        raise ValueError("t must be non-negative")
    if position not in ("long", "short"):
        raise ValueError("position must be 'long' or 'short'")
    value = (forward - delivery) * math.exp(-r * t)
    return value if position == "long" else -value


# -------------------------------------------------------------------------- arbitrage bounds
@dataclass(frozen=True, slots=True)
class ArbitrageBounds:
    """No-arbitrage band for a futures price (see :func:`arbitrage_bounds`).

    Attributes:
        lower: below this price a reverse cash-and-carry (short the asset, lend the proceeds,
            buy the future) locks in a profit after costs.
        upper: above this price a cash-and-carry (borrow, buy the asset, sell the future) locks
            in a profit after costs.
        mid_fair: frictionless fair price at the average of the two rates, for reference.
    """

    lower: float
    upper: float
    mid_fair: float


def arbitrage_bounds(
    spot: float,
    t: float,
    borrow_rate: float,
    lend_rate: float,
    q: float = 0.0,
    *,
    spot_cost: float = 0.0,
    futures_cost: float = 0.0,
    short_fee: float = 0.0,
) -> ArbitrageBounds:
    """Band of futures prices that leave no cash-and-carry or reverse cash-and-carry profit.

    Cash and carry: borrow ``S (1 + c_s)`` at ``borrow_rate``, buy the asset, reinvest its
    yield ``q``, sell the future and pay ``c_f F`` on it.  Reverse: short the asset for
    ``S (1 - c_s)``, lend at ``lend_rate``, pay the yield ``q`` and a stock-borrow fee, buy the
    future and pay ``c_f F``::

        upper = S (1 + c_s) e^((borrow_rate - q) t) / (1 - c_f)
        lower = S (1 - c_s) e^((lend_rate - q - short_fee) t) / (1 + c_f)

    Costs are counted once, at the trade date for the asset and at delivery for the future.  A
    position closed before delivery by trading both legs again pays them twice.

    Args:
        borrow_rate, lend_rate: continuously compounded rates, ``lend_rate <= borrow_rate``.
        q: continuous income yield of the asset.
        spot_cost: one-way cost of trading the asset, as a fraction of its price, in [0, 1).
        futures_cost: one-way cost of the future, as a fraction of its price, in [0, 1).
        short_fee: continuous fee for borrowing the asset to short it (``>= 0``).  If the
            asset cannot be shorted, ignore ``lower``: only holders of the asset can enforce it.

    Returns:
        :class:`ArbitrageBounds` with ``lower <= upper``.
    """
    _check_positive(spot=spot, t=t)
    _check_finite(
        borrow_rate=borrow_rate,
        lend_rate=lend_rate,
        q=q,
        spot_cost=spot_cost,
        futures_cost=futures_cost,
        short_fee=short_fee,
    )
    if lend_rate > borrow_rate:
        raise ValueError("lend_rate must not exceed borrow_rate")
    if not 0.0 <= spot_cost < 1.0:
        raise ValueError("spot_cost must lie in [0, 1)")
    if not 0.0 <= futures_cost < 1.0:
        raise ValueError("futures_cost must lie in [0, 1)")
    if short_fee < 0.0:
        raise ValueError("short_fee must be non-negative")
    upper = spot * (1.0 + spot_cost) * math.exp((borrow_rate - q) * t) / (1.0 - futures_cost)
    lower = (
        spot * (1.0 - spot_cost) * math.exp((lend_rate - q - short_fee) * t) / (1.0 + futures_cost)
    )
    mid = spot * math.exp((0.5 * (borrow_rate + lend_rate) - q) * t)
    return ArbitrageBounds(lower=lower, upper=upper, mid_fair=mid)
