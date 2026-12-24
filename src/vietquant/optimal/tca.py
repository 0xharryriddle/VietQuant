"""Pre- and post-trade transaction cost analysis (TCA) as pure functions over fills and prices.

**Post-trade: implementation shortfall (Perold).**  Perold, "The implementation shortfall: paper
versus reality", *Journal of Portfolio Management* 14(3), 4-9, 1988, measures an order against the
*paper portfolio* that trades the whole quantity ``X`` at the decision price ``P_d``.  With
``s = +1`` for a buy and ``-1`` for a sell, ``q`` shares filled at prices ``p_i``, the price when
the order reached the market ``P_a`` (arrival), the price ``P_T`` at the end of the horizon and
fees ``f``::

    IS = s sum_i q_i (p_i - P_d)  +  s (X - q) (P_T - P_d)  +  f

(positive = cost, in cash).  :func:`implementation_shortfall` splits it exactly (the pieces sum to
``IS``) into

* **delay** ``s q (P_a - P_d)``: the market moved between the decision and the order reaching
  the market, charged on the shares that were filled;
* **timing** ``s sum_i q_i (M_i - P_a)``: the drift of the market (``M_i`` the market price when
  fill ``i`` happened) from arrival to each fill: what waiting to trade cost, or earned;
* **impact** ``s sum_i q_i (p_i - M_i)``: the fill price against the market price at that moment:
  half-spread plus temporary impact.  The market price ``M_i`` already contains whatever the order
  itself did to the market before fill ``i`` (permanent impact), so that part is booked as timing:
  from fills and prices alone the two cannot be told apart.  ``trading = timing + impact =
  s sum_i q_i (p_i - P_a)``;
* **opportunity** ``s (X - q) (P_T - P_d)``: what the unfilled part would have cost, or saved;
* **fees**.

Without the market price at each fill only ``trading`` is known and ``timing`` / ``impact`` are
``None``.  The decomposition is a bookkeeping identity of the observed prices, not a causal
estimate of impact: the market price of a fill is a mid or last price from market data you pass
in, so its quality is the quality of ``M_i``.

**Benchmarks.**  :func:`benchmark_costs` compares the average fill with the arrival price, the
interval VWAP and TWAP of the market (and optionally the close), in basis points of the benchmark
(positive = worse than the benchmark).  VWAP is a moving target that an order which is a large part
of the volume drags along (the interval volume includes the order's own), so a small VWAP
slippage is not proof of a cheap execution; the arrival price and the shortfall are the benchmarks
that measure cost.

**Pre-trade: square-root law.**  :func:`pre_trade_cost` estimates the cost of trading ``Q``
shares in a stock with daily volume ``V`` and daily volatility ``sigma`` (a fraction) from the
square-root law of impact, :func:`vietquant.optimal.impact.sqrt_impact`: the price has moved by
``I = Y sigma (Q / V)^delta`` (``Y`` of order one, ``delta`` about one half) by the end of the
metaorder (Torre 1997; Toth et al. 2011; Bouchaud et al. 2018).  An order that trades at a
constant rate along the concave path ``I sqrt(u)`` (``u`` the fraction done) pays on average
``int_0^1 I sqrt(u) du = 2 I / 3`` per share, so the expected execution cost is
``cost_factor * I`` with ``cost_factor = 2/3`` (``delta = 1/2``; pass another factor if the
coefficients were fitted on the average slippage of orders rather than on their end-of-order
move), plus the half-spread and fees.  The law is an average: a single order's impact scatters
widely around it (``fit.residual_std`` of the log-regression of
:func:`~vietquant.optimal.impact.fit_square_root_impact` is reported as a one-standard-deviation
band), it fails for tiny orders and for very high participation, and ``Y`` fitted on the same
fills it is later compared with is an in-sample fit.  The timing risk of a uniform execution over
``D`` days is ``sigma sqrt(D / 3)`` (the standard deviation of the average of a Brownian path).

Units: prices in price units, sizes and volumes in shares, volatility a fraction of price per
day, ``*_bps`` in basis points of the price (or of the paper notional ``X P_d`` for shortfall
components).  Nothing here looks ahead: every function uses only its arguments.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.optimal.impact import SqrtImpactFit, sqrt_impact

__all__ = [
    "BenchmarkCosts",
    "CostSummary",
    "PreTradeEstimate",
    "ShortfallDecomposition",
    "TcaFill",
    "average_price",
    "benchmark_costs",
    "cost_curve",
    "implementation_shortfall",
    "interval_twap",
    "interval_vwap",
    "max_size_for_cost",
    "pre_trade_cost",
    "summarize_costs",
    "tca_fills",
]

_BPS = 10_000.0


def _num(name: str, value: object, low: float = -math.inf, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < low or (open_low and out <= low):
        bound = f"> {low:g}" if open_low else f">= {low:g}"
        raise ValueError(f"{name} must be a finite number {bound}")
    return out


def _sign(side: object) -> int:
    """``+1`` for a buy, ``-1`` for a sell: ``"buy"``/``"sell"``, ``1``/``-1`` or a
    :class:`~vietquant.core.domain.Side`."""
    sign = getattr(side, "sign", side)
    if isinstance(sign, str):
        key = sign.lower()
        if key in ("buy", "long"):
            return 1
        if key in ("sell", "short"):
            return -1
    elif isinstance(sign, int) and not isinstance(sign, bool) and sign in (1, -1):
        return sign
    raise ValueError("side must be 'buy', 'sell', 1 or -1")


def _tolerance(quantity: float) -> float:
    return 1e-9 * max(1.0, quantity)


# ------------------------------------------------------------------------------- fills
@dataclass(frozen=True, slots=True)
class TcaFill:
    """One execution: ``quantity`` shares (positive) at ``price``.  ``mid`` is the market price
    (mid, or last trade) when it happened, from market data; ``fee`` is a cash cost."""

    quantity: float
    price: float
    mid: float | None = None
    fee: float = 0.0

    def __post_init__(self) -> None:
        _num("quantity", self.quantity, 0.0, open_low=True)
        _num("price", self.price, 0.0, open_low=True)
        if self.mid is not None:
            _num("mid", self.mid, 0.0, open_low=True)
        _num("fee", self.fee, 0.0)


def tca_fills(fills: Iterable[Any], mids: Sequence[float | None] | None = None) -> list[TcaFill]:
    """:class:`TcaFill` rows from engine or runtime fills (objects with ``quantity``, ``price``
    and ``fee``, as :class:`~vietquant.core.domain.Fill`).  ``mids`` gives the market price at
    each fill, in the same order (``None`` entries or no ``mids``: unknown)."""
    rows = list(fills)
    if mids is not None and len(mids) != len(rows):
        raise ValueError("mids must have one entry per fill")
    return [
        TcaFill(
            float(f.quantity),
            float(f.price),
            None if mids is None or mids[i] is None else float(mids[i]),  # type: ignore[arg-type]
            float(getattr(f, "fee", 0.0)),
        )
        for i, f in enumerate(rows)
    ]


def _rows(fills: Iterable[TcaFill | Mapping[str, Any]]) -> list[TcaFill]:
    out = []
    for f in fills:
        out.append(f if isinstance(f, TcaFill) else TcaFill(**f))
    return out


def average_price(fills: Iterable[TcaFill | Mapping[str, Any]]) -> float:
    """Quantity-weighted average fill price."""
    rows = _rows(fills)
    if not rows:
        raise ValueError("fills must not be empty")
    return math.fsum(f.quantity * f.price for f in rows) / math.fsum(f.quantity for f in rows)


# ---------------------------------------------------------------- implementation shortfall
@dataclass(frozen=True, slots=True)
class ShortfallDecomposition:
    """Perold implementation shortfall of one parent order, in cash (positive = cost); see the
    module docstring.  ``delay + trading + opportunity + fees == total`` and, when the market
    price of every fill is known, ``trading == timing + impact``.  ``paper_notional`` is
    ``quantity * decision_price`` (the base of the basis-point views); ``avg_price`` is ``None``
    when nothing was filled."""

    side: str
    quantity: float
    filled: float
    decision_price: float
    arrival_price: float
    end_price: float | None
    avg_price: float | None
    delay: float
    trading: float
    timing: float | None
    impact: float | None
    opportunity: float
    fees: float
    total: float

    @property
    def paper_notional(self) -> float:
        return self.quantity * self.decision_price

    @property
    def fill_rate(self) -> float:
        return self.filled / self.quantity

    def bps(self, name: str) -> float | None:
        """A component (``delay``, ``trading``, ``timing``, ``impact``, ``opportunity``,
        ``fees`` or ``total``) in basis points of the paper notional."""
        if name not in ("delay", "trading", "timing", "impact", "opportunity", "fees", "total"):
            raise ValueError(f"unknown component {name!r}")
        value = getattr(self, name)
        return None if value is None else value / self.paper_notional * _BPS

    def as_dict(self) -> dict[str, float | str | None]:
        """JSON-safe: the fields, the fill rate and every component in basis points."""
        out: dict[str, float | str | None] = {
            "side": self.side,
            "quantity": self.quantity,
            "filled": self.filled,
            "fill_rate": self.fill_rate,
            "decision_price": self.decision_price,
            "arrival_price": self.arrival_price,
            "end_price": self.end_price,
            "avg_price": self.avg_price,
        }
        for name in ("delay", "trading", "timing", "impact", "opportunity", "fees", "total"):
            out[name] = getattr(self, name)
            out[f"{name}_bps"] = self.bps(name)
        return out


def implementation_shortfall(
    side: object,
    quantity: float,
    decision_price: float,
    fills: Iterable[TcaFill | Mapping[str, Any]],
    *,
    arrival_price: float | None = None,
    end_price: float | None = None,
) -> ShortfallDecomposition:
    """Perold's implementation shortfall of a parent order of ``quantity`` shares decided at
    ``decision_price``, split into delay, timing, impact, opportunity cost and fees.

    ``arrival_price`` is the market price when the order reached the market (omit it when the
    order was sent at the decision: no delay).  ``end_price`` marks the unfilled part and is
    required when the order is not filled completely.  ``fills`` are :class:`TcaFill` rows (or
    mappings with their fields; see :func:`tca_fills`); ``timing`` and ``impact`` need the market
    price ``mid`` on every fill and are ``None`` otherwise.  Raises ``ValueError`` when the fills
    exceed the order.
    """
    sign = _sign(side)
    big_x = _num("quantity", quantity, 0.0, open_low=True)
    p_d = _num("decision_price", decision_price, 0.0, open_low=True)
    p_a = p_d if arrival_price is None else _num("arrival_price", arrival_price, 0.0, open_low=True)
    rows = _rows(fills)
    filled = math.fsum(f.quantity for f in rows)
    if filled > big_x + _tolerance(big_x):
        raise ValueError("the fills exceed the order quantity")
    filled = min(filled, big_x)
    unfilled = big_x - filled
    if unfilled <= _tolerance(big_x):
        unfilled = 0.0
    if unfilled > 0 and end_price is None:
        raise ValueError("end_price is required to value the unfilled part of the order")
    p_t = None if end_price is None else _num("end_price", end_price, 0.0, open_low=True)
    delay = sign * (p_a - p_d) * filled
    trading = math.fsum(sign * f.quantity * (f.price - p_a) for f in rows)
    timing: float | None = None
    impact: float | None = None
    if rows and all(f.mid is not None for f in rows):
        timing = math.fsum(sign * f.quantity * (f.mid - p_a) for f in rows)  # type: ignore[operator]
        impact = math.fsum(sign * f.quantity * (f.price - f.mid) for f in rows)  # type: ignore[operator]
    opportunity = sign * (p_t - p_d) * unfilled if unfilled > 0 else 0.0  # type: ignore[operator]
    fees = math.fsum(f.fee for f in rows)
    return ShortfallDecomposition(
        side="buy" if sign > 0 else "sell",
        quantity=big_x,
        filled=filled,
        decision_price=p_d,
        arrival_price=p_a,
        end_price=p_t,
        avg_price=average_price(rows) if rows else None,
        delay=delay,
        trading=trading,
        timing=timing,
        impact=impact,
        opportunity=opportunity,
        fees=fees,
        total=delay + trading + opportunity + fees,
    )


# -------------------------------------------------------------------------- benchmarks
def interval_vwap(prices: Sequence[float], volumes: Sequence[float]) -> float:
    """Market VWAP ``sum p_k v_k / sum v_k`` of an interval (``prices`` the price of each
    sub-interval, typically a bar's typical price or close; ``volumes`` non-negative)."""
    if len(prices) != len(volumes) or not prices:
        raise ValueError("prices and volumes must be non-empty and of equal length")
    p = [_num("price", x, 0.0, open_low=True) for x in prices]
    v = [_num("volume", x, 0.0) for x in volumes]
    total = math.fsum(v)
    if total <= 0.0:
        raise ValueError("the interval has no volume")
    return math.fsum(a * b for a, b in zip(p, v, strict=True)) / total


def interval_twap(prices: Sequence[float]) -> float:
    """Market TWAP: the arithmetic mean of an interval's equally spaced prices."""
    if not prices:
        raise ValueError("prices must not be empty")
    return math.fsum(_num("price", x, 0.0, open_low=True) for x in prices) / len(prices)


@dataclass(frozen=True, slots=True)
class BenchmarkCosts:
    """The average fill against each benchmark price; ``*_bps`` is ``side * (avg - benchmark) /
    benchmark`` in basis points (positive = worse than the benchmark).  ``close`` fields are
    ``None`` without a close price."""

    avg_price: float
    arrival: float
    vwap: float
    twap: float
    close: float | None
    arrival_bps: float
    vwap_bps: float
    twap_bps: float
    close_bps: float | None


def benchmark_costs(
    side: object,
    avg_price: float,
    *,
    arrival_price: float,
    interval_prices: Sequence[float],
    interval_volumes: Sequence[float],
    close_price: float | None = None,
) -> BenchmarkCosts:
    """Compare ``avg_price`` (see :func:`average_price`) with the arrival price, the VWAP and
    the TWAP of the market over the execution interval (``interval_prices`` and
    ``interval_volumes`` of its sub-intervals) and, if given, the close."""
    sign = _sign(side)
    avg = _num("avg_price", avg_price, 0.0, open_low=True)
    arrival = _num("arrival_price", arrival_price, 0.0, open_low=True)
    vwap = interval_vwap(interval_prices, interval_volumes)
    twap = interval_twap(interval_prices)
    close = None if close_price is None else _num("close_price", close_price, 0.0, open_low=True)

    def slip(benchmark: float) -> float:
        return sign * (avg - benchmark) / benchmark * _BPS

    return BenchmarkCosts(
        avg,
        arrival,
        vwap,
        twap,
        close,
        slip(arrival),
        slip(vwap),
        slip(twap),
        None if close is None else slip(close),
    )


@dataclass(frozen=True, slots=True)
class CostSummary:
    """Notional-weighted cost of a group of orders (an algorithm, a venue): ``orders``,
    ``notional`` (sum of paper notionals), and each component in basis points of ``notional``."""

    orders: int
    notional: float
    fill_rate: float
    total_bps: float
    delay_bps: float
    trading_bps: float
    opportunity_bps: float
    fees_bps: float
    timing_bps: float | None
    impact_bps: float | None


def _bps(costs: Iterable[float], notional: float) -> float:
    return math.fsum(costs) / notional * _BPS


def summarize_costs(
    results: Sequence[ShortfallDecomposition], labels: Sequence[str]
) -> dict[str, CostSummary]:
    """Group :class:`ShortfallDecomposition` results by ``labels`` (one per result: the
    algorithm, the venue, a size bucket) and report the cost of each group in basis points of its
    paper notional.  ``timing_bps`` / ``impact_bps`` are ``None`` unless every order of the group
    has them.  Order of first appearance is kept."""
    if len(results) != len(labels):
        raise ValueError("labels must have one entry per result")
    groups: dict[str, list[ShortfallDecomposition]] = {}
    for result, label in zip(results, labels, strict=True):
        groups.setdefault(label, []).append(result)
    out: dict[str, CostSummary] = {}
    for label, rows in groups.items():
        notional = math.fsum(r.paper_notional for r in rows)
        timing = [r.timing for r in rows if r.timing is not None]
        impact = [r.impact for r in rows if r.impact is not None]
        out[label] = CostSummary(
            orders=len(rows),
            notional=notional,
            fill_rate=math.fsum(r.filled * r.decision_price for r in rows) / notional,
            total_bps=_bps((r.total for r in rows), notional),
            delay_bps=_bps((r.delay for r in rows), notional),
            trading_bps=_bps((r.trading for r in rows), notional),
            opportunity_bps=_bps((r.opportunity for r in rows), notional),
            fees_bps=_bps((r.fees for r in rows), notional),
            timing_bps=_bps(timing, notional) if len(timing) == len(rows) else None,
            impact_bps=_bps(impact, notional) if len(impact) == len(rows) else None,
        )
    return out


# ----------------------------------------------------------------------------- pre-trade
@dataclass(frozen=True, slots=True)
class PreTradeEstimate:
    """Expected cost of trading ``shares`` (see :func:`pre_trade_cost`).

    ``participation`` is ``Q / V``; ``terminal_impact_bps`` the price move ``I`` by the end of
    the order; ``impact_cost_bps`` the average execution cost ``cost_factor * I``;
    ``expected_cost_bps`` adds the half-spread and fees; ``expected_cost`` is that in cash.
    ``impact_cost_low_bps`` / ``impact_cost_high_bps`` are ``impact_cost_bps`` times
    ``exp(-/+ residual_std)`` (one standard deviation of a single order around the fit; ``None``
    without a fit).  ``timing_risk_bps`` is the one-standard-deviation price risk of a uniform
    execution over ``horizon_days`` (``None`` without a horizon)."""

    shares: float
    participation: float
    terminal_impact_bps: float
    impact_cost_bps: float
    half_spread_bps: float
    fee_bps: float
    expected_cost_bps: float
    expected_cost: float
    impact_cost_low_bps: float | None
    impact_cost_high_bps: float | None
    timing_risk_bps: float | None


def _fixed_costs(half_spread_bps: float, fee_bps: float) -> tuple[float, float]:
    return _num("half_spread_bps", half_spread_bps, 0.0), _num("fee_bps", fee_bps, 0.0)


def _impact_parameters(
    y: float | None, delta: float | None, fit: SqrtImpactFit | None
) -> tuple[float, float]:
    if fit is not None:
        if y is not None or delta is not None:
            raise ValueError("give y and delta, or fit, not both")
        return fit.y, fit.delta
    return (1.0 if y is None else y), (0.5 if delta is None else delta)


def pre_trade_cost(
    shares: float,
    price: float,
    daily_volume: float,
    daily_vol: float,
    *,
    y: float | None = None,
    delta: float | None = None,
    fit: SqrtImpactFit | None = None,
    half_spread_bps: float = 0.0,
    fee_bps: float = 0.0,
    cost_factor: float = 2.0 / 3.0,
    horizon_days: float | None = None,
) -> PreTradeEstimate:
    """Expected cost of trading ``shares`` at about ``price`` from the square-root law.

    ``daily_volume`` is in shares, ``daily_vol`` the daily volatility as a fraction of price.  The
    impact coefficients are ``y`` and ``delta`` (defaults 1 and 1/2: an order-of-magnitude
    prior, not a calibration) or a :class:`~vietquant.optimal.impact.SqrtImpactFit` of your own
    orders (``fit``).  ``cost_factor`` converts the end-of-order move into the average execution
    cost (``2/3`` for a constant-rate execution along the square-root path; ``1`` if ``y`` was
    fitted on average slippage).  ``half_spread_bps`` and ``fee_bps`` are added; ``horizon_days``
    adds the timing risk of a uniform execution.  An average, not a guarantee: see the module
    docstring.
    """
    q = _num("shares", shares, 0.0)
    px = _num("price", price, 0.0, open_low=True)
    v = _num("daily_volume", daily_volume, 0.0, open_low=True)
    sigma = _num("daily_vol", daily_vol, 0.0)
    factor = _num("cost_factor", cost_factor, 0.0, open_low=True)
    spread, fee = _fixed_costs(half_spread_bps, fee_bps)
    y_, d_ = _impact_parameters(y, delta, fit)
    terminal = sqrt_impact(q, v, sigma, y_, d_) * _BPS
    impact = factor * terminal
    total = impact + spread + fee
    low = high = None
    if fit is not None:
        scatter = math.exp(fit.residual_std)
        low, high = impact / scatter, impact * scatter
    risk = None
    if horizon_days is not None:
        risk = (
            sigma * math.sqrt(_num("horizon_days", horizon_days, 0.0, open_low=True) / 3.0) * _BPS
        )
    return PreTradeEstimate(
        shares=q,
        participation=q / v,
        terminal_impact_bps=terminal,
        impact_cost_bps=impact,
        half_spread_bps=spread,
        fee_bps=fee,
        expected_cost_bps=total,
        expected_cost=total / _BPS * q * px,
        impact_cost_low_bps=low,
        impact_cost_high_bps=high,
        timing_risk_bps=risk,
    )


def cost_curve(
    sizes: Sequence[float], price: float, daily_volume: float, daily_vol: float, **options: Any
) -> list[PreTradeEstimate]:
    """:func:`pre_trade_cost` for each size of a ladder (``options`` as there)."""
    if not sizes:
        raise ValueError("sizes must not be empty")
    return [pre_trade_cost(q, price, daily_volume, daily_vol, **options) for q in sizes]


def max_size_for_cost(
    budget_bps: float,
    daily_volume: float,
    daily_vol: float,
    *,
    y: float | None = None,
    delta: float | None = None,
    fit: SqrtImpactFit | None = None,
    half_spread_bps: float = 0.0,
    fee_bps: float = 0.0,
    cost_factor: float = 2.0 / 3.0,
) -> float:
    """Largest order (shares) whose expected cost :func:`pre_trade_cost` stays within
    ``budget_bps``: ``V ((budget - spread - fees) / (cost_factor Y sigma))^(1/delta)``.

    Raises ``ValueError`` when the budget does not cover the half-spread and fees, or the
    volatility or ``y`` is zero (the cost is then flat and every size fits)."""
    budget = _num("budget_bps", budget_bps, 0.0, open_low=True)
    v = _num("daily_volume", daily_volume, 0.0, open_low=True)
    sigma = _num("daily_vol", daily_vol, 0.0)
    factor = _num("cost_factor", cost_factor, 0.0, open_low=True)
    spread, fee = _fixed_costs(half_spread_bps, fee_bps)
    y_, d_ = _impact_parameters(y, delta, fit)
    if d_ <= 0.0:
        raise ValueError("delta must be positive")
    room = budget - spread - fee
    if room <= 0.0:
        raise ValueError("the budget does not cover the half-spread and fees")
    slope = factor * y_ * sigma * _BPS
    if slope <= 0.0:
        raise ValueError("daily_vol and y must be positive for the cost to grow with size")
    return v * (room / slope) ** (1.0 / d_)
