"""Relative-value and event strategies: variance swaps, merger arbitrage, crypto carry.

Three independent toolkits, all pure Python (stdlib only):

* **Variance swaps / volatility risk premium** -- market-convention realised variance, swap
  payoff, fair strike by static replication of the log contract from a strike grid (VIX-style
  discretisation of Demeterfi et al.), mark-to-market of a seasoned swap, and a causally
  labelled volatility-risk-premium series.
* **Merger arbitrage** -- gross / annualised spread, market-implied completion probability,
  cash and stock deals with a hedge ratio, deal-break scenario P&L, and a portfolio of deals
  with an exact independent-outcome P&L distribution.
* **Crypto carry** -- perpetual funding rate (Binance USD-M form with parameterised interest,
  clamp, interval and venue caps), funding cash flows over a
  :class:`~vietquant.backtest.financing.FundingSchedule`, cash-and-carry basis and the P&L of
  a delta-neutral basis trade including funding and fees.

References
----------
* K. Demeterfi, E. Derman, M. Kamal, J. Zou, "More than you ever wanted to know about
  volatility swaps", Goldman Sachs Quantitative Strategies Research Notes (1999).
* P. Carr, D. Madan, "Towards a theory of volatility trading" (1998).
* CBOE, "VIX White Paper" (the strike-grid discretisation with ``K0`` and the
  ``(F/K0 - 1)^2 / T`` correction).
* T. Bollerslev, G. Tauchen, H. Zhou, "Expected stock returns and variance risk premia",
  Rev. Financ. Stud. 22(11), 4463-4492 (2009).
* M. Mitchell, T. Pulvino, "Characteristics of risk and return in risk arbitrage",
  J. Finance 56(6), 2135-2175 (2001).
* Binance, "Important Updates on Funding Rate Formula and Mark Price Calculation of Futures
  Contracts" (announcement of 2025-09-18) and the Binance Futures funding-rate FAQ.  The
  venue formula, defaults and caps change over time: every venue number here is a parameter.
* S. Schmeling, A. Schrimpf, K. Todorov, "Crypto carry", BIS Working Paper 1087 (April 2023).

Conventions
-----------
Variances are annualised decimals (0.04 = 20% vol); the swap payoff and strike quoting use
*vol points* (20 = 20%) as the market does.  Funding rates are decimals per funding interval;
a positive rate means longs pay shorts.  Money in the crypto-carry cash flows is
:class:`~decimal.Decimal`; analytics are floats.  Every series function at index ``t`` uses
data through ``t`` only unless its docstring says otherwise.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from vietquant.backtest.financing import FundingSchedule

__all__ = [
    "BasisTradePnL",
    "DealPortfolioResult",
    "DealPosition",
    "FundingPayment",
    "FundingPnL",
    "MergerDeal",
    "PnLDistribution",
    "VarianceStrike",
    "annualised_basis",
    "annualised_spread",
    "average_premium_index",
    "basis_trade_pnl",
    "deal_break_pnl",
    "deal_scenario_pnl",
    "deal_portfolio",
    "expected_deal_value",
    "funding_pnl",
    "funding_rate",
    "gross_spread",
    "implied_completion_probability",
    "premium_index",
    "realised_variance",
    "variance_risk_premium",
    "variance_swap_fair_strike",
    "variance_swap_mtm",
    "variance_swap_payoff",
]


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _positive(name: str, value: float) -> float:
    v = _finite(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


def _nonneg(name: str, value: float) -> float:
    v = _finite(name, value)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return v


def _dec(name: str, value: object) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        out = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number") from None
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


# --------------------------------------------------------------------------------------
# Variance swaps
# --------------------------------------------------------------------------------------


def realised_variance(
    prices: Sequence[float], periods_per_year: float = 252.0, *, demean: bool = False
) -> float:
    """Annualised realised variance of a price path, market (variance-swap) convention.

    ``RV = periods_per_year / N * sum(ln(S_i / S_{i-1})^2)`` over the ``N = len(prices) - 1``
    log returns, **no mean subtraction** (``demean=True`` subtracts the sample mean and still
    divides by ``N``).  Returns an annualised variance as a decimal (0.04 = 20% vol).
    Uses the whole path given: it is a settlement quantity, not a forecast.
    """
    ppy = _positive("periods_per_year", periods_per_year)
    if len(prices) < 2:
        raise ValueError("prices needs at least 2 observations")
    px = [_positive("prices", p) for p in prices]
    rets = [math.log(px[i] / px[i - 1]) for i in range(1, len(px))]
    mean = sum(rets) / len(rets) if demean else 0.0
    return ppy * sum((r - mean) ** 2 for r in rets) / len(rets)


def variance_swap_payoff(
    realised_var: float,
    strike_vol: float,
    *,
    vega_notional: float | None = None,
    variance_notional: float | None = None,
) -> float:
    """Long-variance payoff ``N_var * (RV_vol_points^2 - K^2)`` in currency.

    ``strike_vol`` is quoted in vol points (20 = 20%); ``realised_var`` is the annualised
    decimal variance (0.0625 = 25% vol), converted via ``10_000 * RV``.  Give exactly one of
    ``vega_notional`` (currency per vol point; ``N_var = vega / (2 K)``) or
    ``variance_notional`` (currency per variance point, i.e. per vol-point squared).
    """
    rv = _nonneg("realised_var", realised_var)
    k = _positive("strike_vol", strike_vol)
    if (vega_notional is None) == (variance_notional is None):
        raise ValueError("give exactly one of vega_notional and variance_notional")
    n_var = (
        _finite("vega_notional", vega_notional) / (2.0 * k)
        if vega_notional is not None
        else _finite("variance_notional", variance_notional)  # type: ignore[arg-type]
    )
    return n_var * (10_000.0 * rv - k * k)


@dataclass(frozen=True)
class VarianceStrike:
    """Fair variance strike from a strike grid.

    ``variance`` is the annualised fair variance (decimal), ``vol = sqrt(variance)``,
    ``vol_points = 100 * vol``.  ``k0`` is the first strike at or below the forward;
    ``n_strikes`` the grid size; ``strike_lo`` / ``strike_hi`` the wing strikes (truncation of
    the wings understates the variance).
    """

    variance: float
    vol: float
    vol_points: float
    forward: float
    k0: float
    n_strikes: int
    strike_lo: float
    strike_hi: float


def variance_swap_fair_strike(
    strikes: Sequence[float],
    calls: Sequence[float],
    puts: Sequence[float],
    forward: float,
    t: float,
    r: float = 0.0,
) -> VarianceStrike:
    """Fair variance strike by static replication (VIX-style discretisation).

    ``K_var = (2 / T) * sum_i (dK_i / K_i^2) e^{rT} Q(K_i) - (1 / T) (F / K0 - 1)^2`` where
    ``Q`` is the out-of-the-money option price (put below ``K0``, call above, the average of
    both at ``K0``), ``K0`` the first strike ``<= F`` and ``dK_i = (K_{i+1} - K_{i-1}) / 2``
    (one-sided at the wings).  This is the Demeterfi-Derman-Kamal-Zou log-contract replication
    with the forward as the cut-off; it is exact for continuous diffusions in the limit of a
    dense, infinitely wide grid.  Errors: strike spacing (shrinks with density) and wing
    truncation (understates the strike).  ``calls`` / ``puts`` are undiscounted-to-today
    market prices of European options per ``strikes``, ``forward`` the forward for expiry
    ``t`` (years) and ``r`` the continuous discount rate.  Returns annualised variance.
    """
    n = len(strikes)
    if n < 3:
        raise ValueError("strikes needs at least 3 strikes")
    if len(calls) != n or len(puts) != n:
        raise ValueError("calls and puts must have the same length as strikes")
    fwd = _positive("forward", forward)
    tt = _positive("t", t)
    rr = _finite("r", r)
    ks = [_positive("strikes", k) for k in strikes]
    if any(b <= a for a, b in itertools.pairwise(ks)):
        raise ValueError("strikes must be strictly increasing")
    cs = [_nonneg("calls", c) for c in calls]
    ps = [_nonneg("puts", p) for p in puts]
    below = [i for i, k in enumerate(ks) if k <= fwd]
    if not below or below[-1] == n - 1:
        raise ValueError("strikes must bracket the forward")
    i0 = below[-1]
    k0 = ks[i0]
    total = 0.0
    for i, k in enumerate(ks):
        if i == 0:
            dk = ks[1] - ks[0]
        elif i == n - 1:
            dk = ks[-1] - ks[-2]
        else:
            dk = 0.5 * (ks[i + 1] - ks[i - 1])
        q = ps[i] if i < i0 else cs[i] if i > i0 else 0.5 * (ps[i] + cs[i])
        total += dk / (k * k) * q
    var = 2.0 / tt * math.exp(rr * tt) * total - (fwd / k0 - 1.0) ** 2 / tt
    var = max(var, 0.0)
    vol = math.sqrt(var)
    return VarianceStrike(var, vol, 100.0 * vol, fwd, k0, n, ks[0], ks[-1])


def variance_swap_mtm(
    *,
    variance_notional: float,
    strike_vol: float,
    realised_var_to_date: float,
    elapsed_days: float,
    total_days: float,
    remaining_fair_variance: float,
    discount_factor: float = 1.0,
) -> float:
    """Mark-to-market of a seasoned long variance swap, in currency.

    ``value = DF * N_var * (w RV_elapsed + (1 - w) K_remaining - K^2)`` in vol-points squared,
    with ``w = elapsed_days / total_days`` (observation-day weights; ``RV_elapsed`` is the
    annualised realised variance over the elapsed days and ``K_remaining`` the annualised fair
    variance of the remaining life, e.g. from :func:`variance_swap_fair_strike` on the
    remaining expiry).  ``strike_vol`` is in vol points, variances are decimals, and
    ``discount_factor`` discounts the settlement from expiry to today.
    """
    n_var = _finite("variance_notional", variance_notional)
    k = _positive("strike_vol", strike_vol)
    rv = _nonneg("realised_var_to_date", realised_var_to_date)
    rem = _nonneg("remaining_fair_variance", remaining_fair_variance)
    el = _nonneg("elapsed_days", elapsed_days)
    tot = _positive("total_days", total_days)
    df = _positive("discount_factor", discount_factor)
    if el > tot:
        raise ValueError("elapsed_days must not exceed total_days")
    w = el / tot
    return df * n_var * (10_000.0 * (w * rv + (1.0 - w) * rem) - k * k)


def variance_risk_premium(
    implied_vol: Sequence[float | None],
    prices: Sequence[float],
    horizon: int,
    periods_per_year: float = 252.0,
    *,
    mode: Literal["realised", "trailing"] = "trailing",
) -> list[float | None]:
    """Volatility risk premium series ``implied variance - realised variance`` (decimals).

    ``implied_vol[t]`` is the annualised implied vol (decimal) observed at ``t`` for a
    ``horizon``-period tenor; ``prices[t]`` the underlying price.

    * ``mode="trailing"`` (default; the Bollerslev-Tauchen-Zhou 2009 definition
      ``VRP_t = IV_t^2 - RV_t`` with RV over the observed window ``[t - h, t]``): the value
      at ``t`` is ``IV[t]^2 - RV(prices[t-h..t])``.  Known at ``t`` (causal), usable as a
      signal; ``None`` for ``t < horizon``.
    * ``mode="realised"`` (ex-post variant, **look-ahead if used as a signal**): the value at
      index ``j`` is ``IV[j-h]^2 - RV(prices[j-h..j])``, the premium *earned* by selling the
      swap struck at ``j - h``.  It is dated at the date it becomes known (``j``), so the
      series itself never uses data after ``j``, but it must not be attributed to
      ``j - h``.  ``None`` for ``j < horizon``.

    Realised variance is market convention (no mean).  ``None`` where an input is ``None``.
    """
    n = len(prices)
    if len(implied_vol) != n:
        raise ValueError("implied_vol and prices must have the same length")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if mode not in ("realised", "trailing"):
        raise ValueError("mode must be 'realised' or 'trailing'")
    out: list[float | None] = [None] * n
    for j in range(horizon, n):
        iv = implied_vol[j - horizon if mode == "realised" else j]
        if iv is None:
            continue
        window = prices[j - horizon : j + 1]
        if any(p is None for p in window):
            continue
        out[j] = _nonneg("implied_vol", iv) ** 2 - realised_variance(window, periods_per_year)
    return out


# --------------------------------------------------------------------------------------
# Merger arbitrage
# --------------------------------------------------------------------------------------


def gross_spread(price: float, offer_value: float) -> float:
    """Gross spread ``offer / price - 1`` per target share (decimal, not annualised)."""
    return _positive("offer_value", offer_value) / _positive("price", price) - 1.0


def annualised_spread(
    price: float,
    offer_value: float,
    years_to_close: float,
    *,
    compounding: Literal["simple", "compound"] = "simple",
) -> float:
    """Annualised gross spread: simple ``s / T`` or compound ``(1 + s)^(1/T) - 1``."""
    s = gross_spread(price, offer_value)
    yrs = _positive("years_to_close", years_to_close)
    if compounding == "simple":
        return s / yrs
    if compounding == "compound":
        return (1.0 + s) ** (1.0 / yrs) - 1.0
    raise ValueError("compounding must be 'simple' or 'compound'")


def implied_completion_probability(
    price: float,
    offer_value: float,
    downside_price: float,
    *,
    rate: float = 0.0,
    years_to_close: float = 0.0,
    interim_dividends: float = 0.0,
) -> float:
    """Market-implied completion probability ``p = (P - D) / (U - D)``.

    ``P`` target price, ``U`` value received at completion, ``D`` the price if the deal
    breaks.  With ``rate`` (continuous) and ``years_to_close`` the outcomes are discounted,
    ``P = DF (p U + (1 - p) D) + interim_dividends``, so
    ``p = ((P - div) / DF - D) / (U - D)``.  The default (rate 0) is the textbook risk-neutral
    identity; it ignores risk aversion (the probability is risk-neutral, not physical) and
    stock-deal hedge ratios.  Not clipped: a result outside [0, 1] flags an arbitrage or a
    bad downside estimate.
    """
    p0 = _positive("price", price)
    u = _positive("offer_value", offer_value)
    d = _nonneg("downside_price", downside_price)
    if u <= d:
        raise ValueError("offer_value must exceed downside_price")
    df = math.exp(-_finite("rate", rate) * _nonneg("years_to_close", years_to_close))
    div = _nonneg("interim_dividends", interim_dividends)
    return ((p0 - div) / df - d) / (u - d)


def expected_deal_value(
    probability: float,
    offer_value: float,
    downside_price: float,
    *,
    rate: float = 0.0,
    years_to_close: float = 0.0,
    interim_dividends: float = 0.0,
) -> float:
    """Inverse of :func:`implied_completion_probability`: the price ``P`` for a probability."""
    p = _finite("probability", probability)
    if not 0.0 <= p <= 1.0:
        raise ValueError("probability must lie in [0, 1]")
    df = math.exp(-_finite("rate", rate) * _nonneg("years_to_close", years_to_close))
    u = _positive("offer_value", offer_value)
    d = _nonneg("downside_price", downside_price)
    return df * (p * u + (1.0 - p) * d) + _nonneg("interim_dividends", interim_dividends)


@dataclass(frozen=True)
class MergerDeal:
    """One announced deal, per target share.

    Consideration is ``cash_per_share + exchange_ratio * acquirer_price`` (cash deal:
    ``exchange_ratio = 0``; stock deal: ``cash_per_share = 0``; mixed: both).  The
    arbitrageur is long 1 target share and short ``hedge_ratio = exchange_ratio`` acquirer
    shares, so the position is insensitive to the acquirer price if the deal completes.
    ``downside_price`` is the standalone target price if the deal breaks;
    ``acquirer_break_price`` the acquirer price at a break (default: unchanged).  Collars,
    dividends, short rebate and financing are ignored (document-level inputs, not modelled).
    """

    name: str
    target_price: float
    downside_price: float
    years_to_close: float
    cash_per_share: float = 0.0
    exchange_ratio: float = 0.0
    acquirer_price: float = 0.0
    acquirer_break_price: float | None = None

    def __post_init__(self) -> None:
        _positive("target_price", self.target_price)
        _nonneg("downside_price", self.downside_price)
        _positive("years_to_close", self.years_to_close)
        _nonneg("cash_per_share", self.cash_per_share)
        _nonneg("exchange_ratio", self.exchange_ratio)
        _nonneg("acquirer_price", self.acquirer_price)
        if self.exchange_ratio > 0.0 and self.acquirer_price <= 0.0:
            raise ValueError("acquirer_price must be positive for a stock deal")
        if self.acquirer_break_price is not None:
            _nonneg("acquirer_break_price", self.acquirer_break_price)
        if self.cash_per_share + self.exchange_ratio * self.acquirer_price <= 0.0:
            raise ValueError("deal consideration must be positive")

    @property
    def offer_value(self) -> float:
        """Consideration per target share at the current acquirer price."""
        return self.cash_per_share + self.exchange_ratio * self.acquirer_price

    @property
    def hedge_ratio(self) -> float:
        """Acquirer shares to short per target share held."""
        return self.exchange_ratio

    @property
    def gross_spread(self) -> float:
        return gross_spread(self.target_price, self.offer_value)

    @property
    def annualised_spread(self) -> float:
        return annualised_spread(self.target_price, self.offer_value, self.years_to_close)

    @property
    def implied_probability(self) -> float:
        """Implied completion probability on the hedged position (see module notes)."""
        return implied_completion_probability(
            self.target_price, self.offer_value, self.downside_price
        )


def deal_scenario_pnl(deal: MergerDeal, shares: float = 1.0, *, completed: bool = True) -> float:
    """Hedged P&L for ``shares`` target shares long (and ``hedge_ratio`` short acquirer each).

    Completed: ``shares * (cash + ratio * A0 - P)`` -- the acquirer leg cancels the stock
    consideration's price move.  Broken: ``shares * ((D - P) + ratio * (A0 - A_break))``.
    """
    n = _finite("shares", shares)
    if completed:
        return n * (deal.offer_value - deal.target_price)
    a_break = (
        deal.acquirer_price if deal.acquirer_break_price is None else deal.acquirer_break_price
    )
    return n * (
        deal.downside_price
        - deal.target_price
        + deal.exchange_ratio * (deal.acquirer_price - a_break)
    )


def deal_break_pnl(deal: MergerDeal, shares: float = 1.0) -> float:
    """Deal-break scenario P&L (shorthand for ``deal_scenario_pnl(..., completed=False)``)."""
    return deal_scenario_pnl(deal, shares, completed=False)


@dataclass(frozen=True)
class DealPosition:
    """``shares`` of a :class:`MergerDeal` with an optional own completion probability.

    ``probability`` is the user's (physical) completion probability; ``None`` uses the
    market-implied one.
    """

    deal: MergerDeal
    shares: float
    probability: float | None = None

    def __post_init__(self) -> None:
        _positive("shares", self.shares)
        if (
            self.probability is not None
            and not 0.0 <= _finite("probability", self.probability) <= 1.0
        ):
            raise ValueError("probability must lie in [0, 1]")

    @property
    def completion_probability(self) -> float:
        return self.deal.implied_probability if self.probability is None else self.probability


@dataclass(frozen=True)
class PnLDistribution:
    """Exact distribution of portfolio P&L over independent deal outcomes."""

    mean: float
    stdev: float
    prob_loss: float
    cvar: float  # mean P&L over the worst ``alpha`` probability mass (negative = loss)
    alpha: float
    worst: float
    best: float


@dataclass(frozen=True)
class DealPortfolioResult:
    """Merger-arb book summary (currency units; capital = long target cost)."""

    capital: float
    pnl_all_complete: float
    pnl_all_break: float
    worst_single_break: float  # worst loss with exactly one deal breaking, others completing
    worst_single_break_name: str
    expected_pnl: float
    expected_return: float
    distribution: PnLDistribution | None


def deal_portfolio(
    positions: Sequence[DealPosition], *, alpha: float = 0.05, max_enumerate: int = 16
) -> DealPortfolioResult:
    """Aggregate a book of deals: scenario P&L and (for ``<= max_enumerate`` deals) the exact
    P&L distribution assuming independent outcomes.

    Capital is the cost of the long target legs (short proceeds are ignored).  Outcomes are
    independent: real breaks cluster in market sell-offs (Mitchell-Pulvino), so the
    distribution understates tail risk -- use ``pnl_all_break`` and ``worst_single_break`` as
    the stress figures.  ``expected_pnl`` uses each position's completion probability.
    """
    if not positions:
        raise ValueError("positions must be non-empty")
    a = _finite("alpha", alpha)
    if not 0.0 < a < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    ok = [deal_scenario_pnl(p.deal, p.shares, completed=True) for p in positions]
    bad = [deal_scenario_pnl(p.deal, p.shares, completed=False) for p in positions]
    probs = [p.completion_probability for p in positions]
    capital = sum(p.deal.target_price * p.shares for p in positions)
    all_ok = sum(ok)
    singles = [all_ok - ok[i] + bad[i] for i in range(len(positions))]
    iw = min(range(len(positions)), key=lambda i: singles[i])
    expected = sum(pr * o + (1.0 - pr) * b for pr, o, b in zip(probs, ok, bad, strict=True))
    dist: PnLDistribution | None = None
    if len(positions) <= max_enumerate:
        outcomes: list[tuple[float, float]] = []
        for mask in itertools.product((True, False), repeat=len(positions)):
            pr = 1.0
            pnl = 0.0
            for done, p_i, o_i, b_i in zip(mask, probs, ok, bad, strict=True):
                pr *= p_i if done else 1.0 - p_i
                pnl += o_i if done else b_i
            outcomes.append((pnl, pr))
        outcomes.sort()
        mean = sum(x * w for x, w in outcomes)
        var = sum(w * (x - mean) ** 2 for x, w in outcomes)
        p_loss = sum(w for x, w in outcomes if x < 0.0)
        tail, mass = 0.0, 0.0
        for x, w in outcomes:
            take = min(w, a - mass)
            if take <= 0.0:
                break
            tail += x * take
            mass += take
        dist = PnLDistribution(
            mean, math.sqrt(max(var, 0.0)), p_loss, tail / mass, a, outcomes[0][0], outcomes[-1][0]
        )
    return DealPortfolioResult(
        capital=capital,
        pnl_all_complete=all_ok,
        pnl_all_break=sum(bad),
        worst_single_break=singles[iw],
        worst_single_break_name=positions[iw].deal.name,
        expected_pnl=expected,
        expected_return=expected / capital,
        distribution=dist,
    )


# --------------------------------------------------------------------------------------
# Crypto carry
# --------------------------------------------------------------------------------------


def premium_index(impact_bid: float, impact_ask: float, index_price: float) -> float:
    """Perpetual premium index ``(max(0, bid - I) - max(0, I - ask)) / I``.

    ``impact_bid`` / ``impact_ask`` are the average fill prices of the venue's impact margin
    notional on each side of the perp book, ``index_price`` the spot index.  Zero when the
    index lies inside the impact spread.
    """
    bid = _positive("impact_bid", impact_bid)
    ask = _positive("impact_ask", impact_ask)
    idx = _positive("index_price", index_price)
    if ask < bid:
        raise ValueError("impact_ask must not be below impact_bid")
    return (max(0.0, bid - idx) - max(0.0, idx - ask)) / idx


def average_premium_index(samples: Sequence[float]) -> float:
    """Time-weighted average premium: ``sum(i * P_i) / sum(i)``, ``i = 1..n`` (oldest first).

    The Binance help-centre form weights the latest samples of the funding window more.
    """
    n = len(samples)
    if n == 0:
        raise ValueError("samples must be non-empty")
    return sum((i + 1) * _finite("samples", s) for i, s in enumerate(samples)) / (n * (n + 1) / 2)


def funding_rate(
    premium: float,
    *,
    interest_rate: float = 0.0001,
    clamp: float = 0.0005,
    interval_hours: float = 8.0,
    rate_cap: float | None = None,
    rate_floor: float | None = None,
) -> float:
    """Perpetual funding rate per funding interval (decimal; positive = longs pay shorts).

    Binance USD-M form (formula of the 2025-09-18 update):
    ``F = (P + clamp(I - P, -c, +c)) / (8 / N)`` with ``P`` the average premium index,
    ``I`` the interest rate **per 8 hours** (default 0.01% = 0.03% per day), ``c`` the clamp
    half-width (default 0.05%) and ``N`` the funding interval in hours; the result is then
    bounded by the venue's per-contract ``rate_floor`` / ``rate_cap`` if given (these are
    per-symbol and change; they are inputs, not defaults).  ``interest_rate = 0`` for the
    few contracts with no interest component.  Other venues use the same skeleton with
    different constants -- check the venue documentation before relying on a default.
    """
    p = _finite("premium", premium)
    i = _finite("interest_rate", interest_rate)
    c = _nonneg("clamp", clamp)
    n = _positive("interval_hours", interval_hours)
    f = (p + max(-c, min(c, i - p))) / (8.0 / n)
    if rate_cap is not None and rate_floor is not None and rate_floor > rate_cap:
        raise ValueError("rate_floor must not exceed rate_cap")
    if rate_cap is not None:
        f = min(f, _finite("rate_cap", rate_cap))
    if rate_floor is not None:
        f = max(f, _finite("rate_floor", rate_floor))
    return f


@dataclass(frozen=True)
class FundingPayment:
    """One settlement: ``payment`` is the cash received by the position (negative = paid)."""

    timestamp: int
    rate: Decimal
    notional: Decimal  # signed: positive long, negative short
    payment: Decimal


@dataclass(frozen=True)
class FundingPnL:
    """Funding cash flows over a window; ``total`` is received minus paid."""

    total: Decimal
    payments: tuple[FundingPayment, ...]


def funding_pnl(
    quantity: Decimal | str | float | int,
    mark_price: Decimal | str | float | int | Mapping[int, Decimal],
    schedule: FundingSchedule,
    after_ns: int,
    until_ns: int,
) -> FundingPnL:
    """Funding cash flow of a perp position over ``(after_ns, until_ns]``.

    ``quantity`` is signed (positive long).  Each settlement of ``schedule`` pays
    ``-quantity * mark * rate`` to the position: longs pay when the rate is positive and shorts
    receive (same sign convention as :class:`~vietquant.backtest.financing.FundingSchedule`).
    ``mark_price`` is a constant or a mapping from exact settlement timestamp (ns) to the mark
    at that settlement.  Funding is charged on notional at the settlement instant, only if the
    position is held then.
    """
    q = _dec("quantity", quantity)
    if after_ns > until_ns:
        raise ValueError("after_ns must not exceed until_ns")
    payments: list[FundingPayment] = []
    total = Decimal(0)
    for ts, rate in schedule.events(after_ns, until_ns):
        if isinstance(mark_price, Mapping):
            if ts not in mark_price:
                raise ValueError(f"mark_price missing for settlement {ts}")
            mark = _dec("mark_price", mark_price[ts])
        else:
            mark = _dec("mark_price", mark_price)
        notional = q * mark
        pay = -notional * rate
        total += pay
        payments.append(FundingPayment(ts, rate, notional, pay))
    return FundingPnL(total, tuple(payments))


def annualised_basis(
    spot: float,
    future: float,
    days_to_expiry: float,
    *,
    day_count: float = 365.0,
    compounding: Literal["simple", "compound"] = "simple",
) -> float:
    """Cash-and-carry basis annualised: simple ``(F / S - 1) * day_count / days``.

    ``compound`` gives ``(F / S)^(day_count / days) - 1``.  Positive = contango (long spot,
    short future earns the basis).  Ignores funding of the spot leg and fees.
    """
    s = _positive("spot", spot)
    f = _positive("future", future)
    d = _positive("days_to_expiry", days_to_expiry)
    dc = _positive("day_count", day_count)
    if compounding == "simple":
        return (f / s - 1.0) * dc / d
    if compounding == "compound":
        return (f / s) ** (dc / d) - 1.0
    raise ValueError("compounding must be 'simple' or 'compound'")


@dataclass(frozen=True)
class BasisTradePnL:
    """Delta-neutral basis trade P&L (Decimal currency, quote units).

    ``spot`` and ``derivative`` are the leg P&Ls (sign-correct for ``long_basis``), ``funding``
    the perp funding cash flow received, ``fees`` the (positive) total trading cost and
    ``net = spot + derivative + funding - fees``.  ``return_on_notional = net / entry spot
    notional``.
    """

    spot: Decimal
    derivative: Decimal
    funding: Decimal
    fees: Decimal
    net: Decimal
    entry_notional: Decimal
    return_on_notional: Decimal


def basis_trade_pnl(
    quantity: Decimal | str | float | int,
    spot_entry: Decimal | str | float | int,
    spot_exit: Decimal | str | float | int,
    derivative_entry: Decimal | str | float | int,
    derivative_exit: Decimal | str | float | int,
    *,
    funding: FundingPnL | Decimal | str | float | int = Decimal(0),
    spot_fee_rate: Decimal | str | float | int = Decimal(0),
    derivative_fee_rate: Decimal | str | float | int = Decimal(0),
    side: Literal["long_basis", "short_basis"] = "long_basis",
) -> BasisTradePnL:
    """P&L of a delta-neutral spot / perpetual-or-future basis trade, including funding, fees.

    ``long_basis`` (cash-and-carry): long ``quantity`` spot, short ``quantity`` derivative.
    ``short_basis`` is the reverse.  Leg P&Ls: spot ``q (S1 - S0)`` and derivative
    ``-q (D1 - D0)`` (signs flipped for ``short_basis``).  ``funding`` is the cash flow
    **received by the derivative leg** -- pass the :class:`FundingPnL` from
    :func:`funding_pnl` called with the derivative leg's signed quantity (negative for the
    short perp of a ``long_basis``), or a Decimal amount.  Fees are
    ``rate * quantity * price`` on each leg at entry and at exit (taker rates as decimals,
    e.g. 0.0005 = 5 bp).  For a dated future that converges, pass ``derivative_exit =
    spot_exit``.  Borrow costs, margin interest and spot-leg financing are not modelled.
    """
    q = _dec("quantity", quantity)
    if q <= 0:
        raise ValueError("quantity must be positive")
    if side not in ("long_basis", "short_basis"):
        raise ValueError("side must be 'long_basis' or 'short_basis'")
    s0, s1 = _dec("spot_entry", spot_entry), _dec("spot_exit", spot_exit)
    d0, d1 = _dec("derivative_entry", derivative_entry), _dec("derivative_exit", derivative_exit)
    for name, v in (
        ("spot_entry", s0),
        ("spot_exit", s1),
        ("derivative_entry", d0),
        ("derivative_exit", d1),
    ):
        if v <= 0:
            raise ValueError(f"{name} must be positive")
    fs, fd = _dec("spot_fee_rate", spot_fee_rate), _dec("derivative_fee_rate", derivative_fee_rate)
    if fs < 0 or fd < 0:
        raise ValueError("fee rates must be non-negative")
    sign = Decimal(1) if side == "long_basis" else Decimal(-1)
    spot = sign * q * (s1 - s0)
    deriv = -sign * q * (d1 - d0)
    fund = funding.total if isinstance(funding, FundingPnL) else _dec("funding", funding)
    fees = q * (fs * (s0 + s1) + fd * (d0 + d1))
    net = spot + deriv + fund - fees
    entry = q * s0
    return BasisTradePnL(spot, deriv, fund, fees, net, entry, net / entry)
