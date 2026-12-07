"""Liquidity-adjusted value-at-risk: spread cost, liquidation horizon and price impact.

Conventions: ``var`` is a positive loss number for a one-day horizon unless stated, in currency
units; ``position_value`` is a signed market value in the same currency (the sign is ignored,
costs are computed on the absolute value); spreads are relative, ``(ask - bid) / mid``, as
decimals; ``daily_vol`` is the daily return volatility as a decimal; ``adv`` is the average
daily traded volume in the units of the position (shares with shares, currency with currency).
Every add-on is a positive loss number.

* Exogenous spread cost, Bangia, Diebold, Schuermann and Stroughair (their eq. 4):
  ``cost = 0.5 * |position_value| * (mean_spread + a * vol_spread)`` and
  ``LVaR = VaR + cost``.  ``a`` is the scaling factor chosen so that ``mean + a * vol`` covers
  roughly 99% of the spreads.  The authors write that spread distributions are very far from
  normal and that in their data ``a`` "ranges from 2.0 to 4.5 depending on the instrument and
  market in question" (p. 3).  The empirical variant replaces
  ``mean + a * vol`` by an empirical percentile of the observed spreads.  Adding the cost to
  VaR assumes that the worst spread and the worst price move happen together.
* Liquidation horizon.  A position sold in equal parts at the end of each of ``n`` days holds
  the fraction ``(n - i + 1) / n`` during day ``i``.  With independent, identically distributed
  zero-mean daily returns the loss variance is
  ``sigma^2 * sum_(i=1..n) ((n - i + 1) / n)^2 = sigma^2 * n (n + 1) (2n + 1) / (6 n^2)``,
  so the one-day VaR is multiplied by ``sqrt((1 + n) (1 + 2n) / (6n))``.  The factor is 1 for
  ``n = 1`` and behaves like ``sqrt(n / 3)`` for large ``n``.  Holding the whole position for
  ``h`` days instead gives the square-root-of-time factor ``sqrt(h)`` under the same assumption.
* Days to liquidate: ``|position| / (participation * adv)``.
* Endogenous price impact, an approximation: the square-root law
  ``impact = Y * daily_vol * sqrt(|position| / adv)`` (as a return) applied to the whole
  position, through :func:`vietquant.optimal.impact.sqrt_impact`.  The law is an empirical
  regularity for orders that are a small to moderate share of daily volume; it is not a
  forecast for one trade, and ``Y`` (order 1) must be calibrated per market.
* :func:`lvar_table` combines the three: per position,
  ``LVaR = var * horizon_factor + spread_cost + impact_cost``.

Public functions:

* :func:`relative_spreads` -- relative spreads from bid and ask series.
* :func:`bangia_spread_cost` -- the spread add-on from a mean and a volatility.
* :func:`bangia_spread_cost_from_spreads` -- the same from observed spreads, parametric or
  empirical-quantile.
* :func:`liquidation_horizon_factor` -- the linear-liquidation factor.
* :func:`liquidation_adjusted_var` -- one-day VaR times that factor.
* :func:`sqrt_time_var` -- one-day VaR times ``sqrt(horizon)``.
* :func:`days_to_liquidate` -- position size over the daily volume that can be traded.
* :func:`sqrt_impact_cost` -- the square-root-law impact add-on.
* :func:`lvar_table` -- per-position and portfolio table.

References:
    Bangia, A., Diebold, F., Schuermann, T. and Stroughair, J., "Modeling liquidity risk, with
    implications for traditional market risk measurement and management", working paper, draft
    of 21 December 1998.  Read from https://archive.nyu.edu/bitstream/2451/27135/2/wpa99062.pdf
    (the paper is also listed as Wharton Financial Institutions Center working paper 99-06,
    https://ideas.repec.org/p/wop/pennin/99-06.html).
    Toth, B., Lemperiere, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud,
    J.-P. (2011), "Anomalous price impact and the critical nature of liquidity in financial
    markets", Physical Review X 1, 021006, doi:10.1103/PhysRevX.1.021006.

What this module does not do: it does not compute VaR, does not model the correlation between
spreads and returns, does not optimise the liquidation schedule (see
:mod:`vietquant.optimal.execution`) and does not handle days on which no trade is possible, for
example a price-limit lock.  :func:`vietquant.fund.risk.liquidity_profile` gives days to
liquidate, the share liquidated by day and the impact cost for a ``PositionBook``; this module
works on plain numbers and adds the VaR adjustments.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.optimal.impact import sqrt_impact
from vietquant.stats._validate import finite_series, int_at_least, same_length

__all__ = [
    "LVaRLine",
    "LVaRTable",
    "LiquidityPosition",
    "SpreadCost",
    "bangia_spread_cost",
    "bangia_spread_cost_from_spreads",
    "days_to_liquidate",
    "liquidation_adjusted_var",
    "liquidation_horizon_factor",
    "lvar_table",
    "relative_spreads",
    "sqrt_impact_cost",
    "sqrt_time_var",
]


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _non_negative(value: object, name: str) -> float:
    x = _number(value, name)
    if x < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return x


def _positive(value: object, name: str) -> float:
    x = _number(value, name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return x


def _participation(value: object) -> float:
    x = _number(value, "participation")
    if not 0.0 < x <= 1.0:
        raise ValueError(f"participation must be in (0, 1], got {value!r}")
    return x


# --------------------------------------------------------------------------------------
# Exogenous spread cost
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SpreadCost:
    """Spread statistics and the resulting add-on.

    ``mean`` and ``vol`` of the relative spread (sample standard deviation, ``n - 1``),
    ``stressed_spread`` the spread used for the cost (``mean + scaling * vol`` or the empirical
    percentile), ``scaling`` the factor ``a`` (for the empirical variant, the implied
    ``(percentile - mean) / vol``, or ``None`` when ``vol`` is 0) and ``cost`` the add-on
    ``0.5 * |position_value| * stressed_spread`` in currency.
    """

    mean: float
    vol: float
    scaling: float | None
    stressed_spread: float
    cost: float
    method: str


def relative_spreads(bids: Sequence[float], asks: Sequence[float]) -> list[float]:
    """Relative spreads ``(ask - bid) / ((ask + bid) / 2)`` of aligned quote series.

    Quotes must be positive with ``ask >= bid``; a crossed quote raises ``ValueError``.
    """
    b = finite_series(bids, "bids")
    a = finite_series(asks, "asks")
    same_length(bids=b, asks=a)
    out: list[float] = []
    for bid, ask in zip(b, a, strict=True):
        if bid <= 0.0:
            raise ValueError("bids must be positive")
        if ask < bid:
            raise ValueError("asks must be at least as large as bids")
        out.append((ask - bid) / (0.5 * (ask + bid)))
    return out


def bangia_spread_cost(
    position_value: float, spread_mean: float, spread_vol: float, *, scaling: float = 3.0
) -> float:
    """Bangia et al. exogenous cost of liquidity (their eq. 4), in currency.

    ``0.5 * |position_value| * (spread_mean + scaling * spread_vol)``: half the stressed
    relative spread is paid when the position is closed at the bid (or the ask for a short).
    ``scaling = 3.0`` is a placeholder inside the 2.0 to 4.5 range the authors report for their
    data, not a calibrated value; estimate it from your own spread data
    (:func:`bangia_spread_cost_from_spreads` with ``method="empirical"`` reports the implied
    value).  Add the result to a VaR over the same horizon to obtain the LVaR.
    """
    value = abs(_number(position_value, "position_value"))
    mean = _non_negative(spread_mean, "spread_mean")
    vol = _non_negative(spread_vol, "spread_vol")
    a = _non_negative(scaling, "scaling")
    return 0.5 * value * (mean + a * vol)


def _empirical_quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def bangia_spread_cost_from_spreads(
    position_value: float,
    spreads: Sequence[float],
    *,
    method: Literal["parametric", "empirical"] = "parametric",
    scaling: float = 3.0,
    quantile: float = 0.99,
) -> SpreadCost:
    """Spread add-on estimated from a sample of relative spreads (at least 2).

    ``method="parametric"`` uses ``mean + scaling * vol`` with the sample mean and the sample
    standard deviation (divisor ``n - 1``).  ``method="empirical"`` uses the ``quantile``
    percentile of the sample (linear interpolation between order statistics, the default of
    numpy and R type 7) and reports the scaling factor it implies; ``scaling`` is then ignored.
    The empirical percentile cannot exceed the largest observed spread.
    """
    value = abs(_number(position_value, "position_value"))
    s = finite_series(spreads, "spreads", minimum=2)
    if any(x < 0.0 for x in s):
        raise ValueError("spreads must be non-negative")
    n = len(s)
    mean = math.fsum(s) / n
    vol = math.sqrt(math.fsum((x - mean) ** 2 for x in s) / (n - 1))
    if method == "parametric":
        a: float | None = _non_negative(scaling, "scaling")
        stressed = mean + a * vol
    elif method == "empirical":
        q = _number(quantile, "quantile")
        if not 0.0 < q < 1.0:
            raise ValueError(f"quantile must be strictly between 0 and 1, got {quantile!r}")
        stressed = _empirical_quantile(sorted(s), q)
        a = (stressed - mean) / vol if vol > 0.0 else None
    else:
        raise ValueError("method must be 'parametric' or 'empirical'")
    return SpreadCost(mean, vol, a, stressed, 0.5 * value * stressed, method)


# --------------------------------------------------------------------------------------
# Horizon scaling
# --------------------------------------------------------------------------------------
def liquidation_horizon_factor(days: int) -> float:
    """``sqrt((1 + n) (1 + 2n) / (6n))`` for an orderly liquidation over ``n = days`` days.

    The position is sold in ``n`` equal parts, one at the end of each day, so the fraction
    ``(n - i + 1) / n`` is exposed to the return of day ``i``.  With iid zero-mean daily returns
    of variance ``sigma^2`` the loss variance is
    ``sigma^2 / n^2 * (1^2 + 2^2 + ... + n^2) = sigma^2 (n + 1) (2n + 1) / (6n)``.
    The factor is 1 for one day and approaches ``sqrt(n / 3)`` as ``n`` grows: less than the
    ``sqrt(n)`` of holding everything until day ``n``.
    """
    n = int_at_least(days, "days", 1)
    return math.sqrt((1 + n) * (1 + 2 * n) / (6 * n))


def liquidation_adjusted_var(var: float, days: int) -> float:
    """One-day ``var`` scaled by :func:`liquidation_horizon_factor` for ``days`` days.

    Assumes iid zero-mean daily returns, a VaR proportional to volatility and equal daily sales.
    """
    return _non_negative(var, "var") * liquidation_horizon_factor(days)


def sqrt_time_var(var: float, horizon: float) -> float:
    """One-day ``var`` times ``sqrt(horizon)`` for a position held unchanged for ``horizon`` days.

    Assumption: daily returns are independent and identically distributed with zero mean, and
    VaR is proportional to volatility.  Volatility clustering, autocorrelation and a non-zero
    mean all break the rule; it is a convention, not a forecast.
    """
    return _non_negative(var, "var") * math.sqrt(_positive(horizon, "horizon"))


# --------------------------------------------------------------------------------------
# Volume-based measures
# --------------------------------------------------------------------------------------
def days_to_liquidate(position: float, adv: float, *, participation: float = 0.2) -> float:
    """``|position| / (participation * adv)`` in days (not rounded).

    ``position`` and ``adv`` must use the same unit.  ``participation`` in ``(0, 1]`` is the
    share of the average daily volume traded per day; 0.2 is a common desk convention, not a
    market rule.  The same formula is used by :func:`vietquant.fund.risk.liquidity_profile`.
    """
    size = abs(_number(position, "position"))
    volume = _positive(adv, "adv")
    return size / (_participation(participation) * volume)


def sqrt_impact_cost(
    position_value: float, adv_value: float, daily_vol: float, *, impact_y: float = 1.0
) -> float:
    """Approximate price-impact cost of selling the whole position, in currency.

    ``|position_value| * impact_y * daily_vol * sqrt(|position_value| / adv_value)``.  This is
    the square-root impact law, an approximation: it gives the expected price move of the
    whole order and applies it to the full position, which overstates the average execution
    cost (about two thirds of the peak move under the same law).  It is unreliable for orders
    that are a tiny or a very large share of daily volume and ``impact_y`` is market specific.
    """
    value = abs(_number(position_value, "position_value"))
    volume = _positive(adv_value, "adv_value")
    vol = _non_negative(daily_vol, "daily_vol")
    y = _non_negative(impact_y, "impact_y")
    return value * sqrt_impact(value, volume, vol, y)


# --------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LiquidityPosition:
    """Inputs for one line of :func:`lvar_table`.

    ``market_value`` signed, in currency; ``var`` the one-day stand-alone VaR in currency;
    ``adv_value`` the average daily traded value in currency; ``daily_vol`` the daily return
    volatility; ``spread_mean`` and ``spread_vol`` of the relative spread.
    """

    symbol: str
    market_value: float
    var: float
    adv_value: float
    daily_vol: float
    spread_mean: float
    spread_vol: float = 0.0


@dataclass(frozen=True, slots=True)
class LVaRLine:
    """One position of the table.

    ``days_to_liquidate`` (fractional), ``horizon_days = max(1, ceil(days_to_liquidate))``,
    ``horizon_factor`` the linear-liquidation factor, ``scaled_var = var * horizon_factor``,
    ``spread_cost``, ``impact_cost`` and ``lvar = scaled_var + spread_cost + impact_cost``, all
    in currency.
    """

    symbol: str
    market_value: float
    var: float
    days_to_liquidate: float
    horizon_days: int
    horizon_factor: float
    scaled_var: float
    spread_cost: float
    impact_cost: float
    lvar: float


@dataclass(frozen=True, slots=True)
class LVaRTable:
    """Per-position lines and portfolio totals.

    ``var``, ``scaled_var``, ``spread_cost``, ``impact_cost`` and ``lvar`` are sums over the
    lines.  Summing stand-alone VaR ignores diversification, so ``lvar`` is an upper bound for
    a long-only book.  ``portfolio_var`` is the diversified one-day VaR passed in (or ``None``).

    ``diversified_lvar`` is this library's own approximation, not a standard measure and not
    taken from the literature:
    ``portfolio_var * (scaled_var / var) + spread_cost + impact_cost``, that is the diversified
    VaR scaled by the VaR-weighted average horizon factor.  It assumes that the one-day
    diversification ratio holds for the whole liquidation.
    """

    lines: tuple[LVaRLine, ...]
    participation: float
    scaling: float
    impact_y: float
    var: float
    scaled_var: float
    spread_cost: float
    impact_cost: float
    lvar: float
    portfolio_var: float | None
    diversified_lvar: float | None

    def rows(self) -> list[tuple[str, float, float, float, int, float, float, float, float]]:
        """Rows ``(symbol, market_value, var, days_to_liquidate, horizon_days, scaled_var,
        spread_cost, impact_cost, lvar)``; the last row is the ``"TOTAL"`` of the sums, with
        the largest days to liquidate and horizon."""
        out = [
            (
                ln.symbol,
                ln.market_value,
                ln.var,
                ln.days_to_liquidate,
                ln.horizon_days,
                ln.scaled_var,
                ln.spread_cost,
                ln.impact_cost,
                ln.lvar,
            )
            for ln in self.lines
        ]
        out.append(
            (
                "TOTAL",
                math.fsum(ln.market_value for ln in self.lines),
                self.var,
                max(ln.days_to_liquidate for ln in self.lines),
                max(ln.horizon_days for ln in self.lines),
                self.scaled_var,
                self.spread_cost,
                self.impact_cost,
                self.lvar,
            )
        )
        return out


def lvar_table(
    positions: Sequence[LiquidityPosition],
    *,
    participation: float = 0.2,
    scaling: float = 3.0,
    impact_y: float = 1.0,
    portfolio_var: float | None = None,
) -> LVaRTable:
    """Liquidity-adjusted VaR per position and for the portfolio.

    For each position: days to liquidate at ``participation`` of the daily traded value, the
    horizon rounded up to whole days, the one-day VaR scaled by the linear-liquidation factor,
    the Bangia spread cost with ``scaling`` and the square-root impact cost with ``impact_y``.
    The three parts are added, which assumes that the worst price move, the worst spread and
    the full impact occur together; the result is a conservative convention.  Set
    ``impact_y=0`` to leave the endogenous part out.  See :class:`LVaRTable` for the totals.
    """
    part = _participation(participation)
    a = _non_negative(scaling, "scaling")
    y = _non_negative(impact_y, "impact_y")
    if len(positions) == 0:
        raise ValueError("positions must not be empty")
    symbols = [p.symbol for p in positions]
    if len(set(symbols)) != len(symbols):
        raise ValueError("positions must have unique symbols")
    lines: list[LVaRLine] = []
    for p in positions:
        var = _non_negative(p.var, f"{p.symbol}: var")
        dtl = days_to_liquidate(p.market_value, p.adv_value, participation=part)
        days = max(1, math.ceil(dtl - 1e-12))
        factor = liquidation_horizon_factor(days)
        spread = bangia_spread_cost(p.market_value, p.spread_mean, p.spread_vol, scaling=a)
        impact = sqrt_impact_cost(p.market_value, p.adv_value, p.daily_vol, impact_y=y)
        scaled = var * factor
        lines.append(
            LVaRLine(
                p.symbol,
                float(p.market_value),
                var,
                dtl,
                days,
                factor,
                scaled,
                spread,
                impact,
                scaled + spread + impact,
            )
        )
    total_var = math.fsum(ln.var for ln in lines)
    total_scaled = math.fsum(ln.scaled_var for ln in lines)
    total_spread = math.fsum(ln.spread_cost for ln in lines)
    total_impact = math.fsum(ln.impact_cost for ln in lines)
    diversified: float | None = None
    pv: float | None = None
    if portfolio_var is not None:
        pv = _non_negative(portfolio_var, "portfolio_var")
        if total_var <= 0.0:
            raise ValueError("portfolio_var needs positions with a positive total var")
        diversified = pv * total_scaled / total_var + total_spread + total_impact
    return LVaRTable(
        tuple(lines),
        part,
        a,
        y,
        total_var,
        total_scaled,
        total_spread,
        total_impact,
        total_scaled + total_spread + total_impact,
        pv,
        diversified,
    )
