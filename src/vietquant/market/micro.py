"""Market-microstructure analytics over ``BookSnapshot``/``Trade`` sequences.

All outputs are plain floats.  Snapshot-based measures require two-sided books and raise
``ValueError`` otherwise rather than silently dropping observations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vietquant.core.domain import Side
from vietquant.market.book import BookSnapshot, Trade


def _two_sided(snapshot: BookSnapshot) -> None:
    if not snapshot.bids or not snapshot.asks:
        raise ValueError("snapshot must have both a bid and an ask")


def _diff(values: Sequence[float]) -> list[float]:
    return [b - a for a, b in zip(values, values[1:], strict=False)]


def mid_prices(snapshots: Sequence[BookSnapshot]) -> list[float]:
    out = []
    for snapshot in snapshots:
        _two_sided(snapshot)
        out.append((float(snapshot.bids[0].price) + float(snapshot.asks[0].price)) / 2)
    return out


def microprices(snapshots: Sequence[BookSnapshot]) -> list[float]:
    """Size-weighted mid ``(Pb*Qa + Pa*Qb) / (Qb + Qa)`` at the touch."""
    out = []
    for snapshot in snapshots:
        _two_sided(snapshot)
        bid, ask = snapshot.bids[0], snapshot.asks[0]
        bid_qty, ask_qty = float(bid.quantity), float(ask.quantity)
        out.append((float(bid.price) * ask_qty + float(ask.price) * bid_qty) / (bid_qty + ask_qty))
    return out


def spreads(snapshots: Sequence[BookSnapshot]) -> list[float]:
    out = []
    for snapshot in snapshots:
        _two_sided(snapshot)
        out.append(float(snapshot.asks[0].price) - float(snapshot.bids[0].price))
    return out


def mid_changes(snapshots: Sequence[BookSnapshot]) -> list[float]:
    """Mid-price differences between consecutive snapshots (length ``n - 1``)."""
    return _diff(mid_prices(snapshots))


def depth_imbalance(snapshot: BookSnapshot, levels: int) -> float:
    """``(bid - ask) / (bid + ask)`` quantity over the top ``levels``, in ``[-1, 1]``."""
    return snapshot.imbalance(levels)


def order_flow_imbalance(snapshots: Sequence[BookSnapshot]) -> list[float]:
    """Best-level order-flow imbalance of Cont-Kukanov-Stoikov (2014).

    ``e_n = 1[Pb_n >= Pb_{n-1}] qb_n - 1[Pb_n <= Pb_{n-1}] qb_{n-1}
            - 1[Pa_n <= Pa_{n-1}] qa_n + 1[Pa_n >= Pa_{n-1}] qa_{n-1}``;
    the first element is 0.0 because there is no previous snapshot.
    """
    out = [0.0] * len(snapshots)
    for n in range(1, len(snapshots)):
        previous, current = snapshots[n - 1], snapshots[n]
        _two_sided(previous)
        _two_sided(current)
        pb0, qb0 = previous.bids[0].price, float(previous.bids[0].quantity)
        pb1, qb1 = current.bids[0].price, float(current.bids[0].quantity)
        pa0, qa0 = previous.asks[0].price, float(previous.asks[0].quantity)
        pa1, qa1 = current.asks[0].price, float(current.asks[0].quantity)
        flow = 0.0
        if pb1 >= pb0:
            flow += qb1
        if pb1 <= pb0:
            flow -= qb0
        if pa1 <= pa0:
            flow -= qa1
        if pa1 >= pa0:
            flow += qa0
        out[n] = flow
    return out


def realized_volatility(prices: Sequence[float], *, periods_per_year: float | None = None) -> float:
    """Square root of summed squared log returns; annualised from the mean when requested."""
    if len(prices) < 2:
        raise ValueError("realized volatility needs at least two prices")
    if any(price <= 0 for price in prices):
        raise ValueError("prices must be positive")
    squares = [math.log(b / a) ** 2 for a, b in zip(prices, prices[1:], strict=False)]
    if periods_per_year is None:
        return math.sqrt(sum(squares))
    return math.sqrt(sum(squares) / len(squares) * periods_per_year)


def vwap(trades: Sequence[Trade]) -> float:
    volume = sum(float(trade.quantity) for trade in trades)
    if volume <= 0:
        raise ValueError("vwap needs at least one trade")
    return sum(float(trade.price) * float(trade.quantity) for trade in trades) / volume


def trade_sign_autocorrelation(trades: Sequence[Trade], lags: Sequence[int]) -> list[float | None]:
    """Sample autocorrelation of aggressor signs; ``None`` where it is undefined."""
    signs = [1.0 if trade.aggressor is Side.BUY else -1.0 for trade in trades]
    n = len(signs)
    mean = sum(signs) / n if n else 0.0
    centred = [s - mean for s in signs]
    variance = sum(c * c for c in centred)
    out: list[float | None] = []
    for lag in lags:
        if lag < 1:
            raise ValueError("lags must be at least 1")
        if lag >= n or variance == 0:
            out.append(None)
            continue
        covariance = sum(a * b for a, b in zip(centred, centred[lag:], strict=False))
        out.append(covariance / variance)
    return out


def kyle_lambda(ofi: Sequence[float], mid_changes: Sequence[float]) -> tuple[float, float, float]:
    """OLS of mid changes on order flow: ``(slope, intercept, r_squared)``."""
    if len(ofi) != len(mid_changes):
        raise ValueError("ofi and mid_changes must have equal length")
    n = len(ofi)
    if n < 2:
        raise ValueError("kyle_lambda needs at least two observations")
    mean_x = sum(ofi) / n
    mean_y = sum(mid_changes) / n
    sxx = sum((x - mean_x) ** 2 for x in ofi)
    if sxx == 0:
        raise ValueError("order flow has zero variance")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(ofi, mid_changes, strict=True))
    syy = sum((y - mean_y) ** 2 for y in mid_changes)
    slope = sxy / sxx
    r2 = 1.0 if syy == 0 else sxy * sxy / (sxx * syy)
    return slope, mean_y - slope * mean_x, r2


def price_impact_curve(
    ofi: Sequence[float], mid_changes: Sequence[float], bins: int = 10
) -> list[tuple[float, float]]:
    """Mean ``(order flow, mid change)`` per equal-count order-flow bin, ascending in flow."""
    if len(ofi) != len(mid_changes):
        raise ValueError("ofi and mid_changes must have equal length")
    if bins < 1 or len(ofi) < bins:
        raise ValueError("need at least one observation per bin")
    order = sorted(range(len(ofi)), key=ofi.__getitem__)
    curve = []
    for b in range(bins):
        chunk = order[b * len(order) // bins : (b + 1) * len(order) // bins]
        curve.append(
            (
                sum(ofi[i] for i in chunk) / len(chunk),
                sum(mid_changes[i] for i in chunk) / len(chunk),
            )
        )
    return curve


def microstructure_summary(
    snapshots: Sequence[BookSnapshot], trades: Sequence[Trade]
) -> dict[str, float | None]:
    """Headline statistics of a simulated or recorded session."""
    mids = mid_prices(snapshots)
    spread = spreads(snapshots)
    ofi = order_flow_imbalance(snapshots)
    changes = _diff(mids)
    summary: dict[str, float | None] = {
        "snapshots": float(len(snapshots)),
        "trades": float(len(trades)),
        "volume": sum(float(t.quantity) for t in trades),
        "mean_spread": sum(spread) / len(spread),
        "mean_spread_bps": sum(s / m for s, m in zip(spread, mids, strict=True))
        / len(spread)
        * 1e4,
        "mean_depth_imbalance": sum(depth_imbalance(s, 5) for s in snapshots) / len(snapshots),
        "realized_volatility": realized_volatility(mids) if len(mids) > 1 else None,
        "vwap": vwap(trades) if trades else None,
        "trade_sign_autocorrelation_lag1": trade_sign_autocorrelation(trades, [1])[0],
        "kyle_lambda": None,
        "kyle_r2": None,
    }
    if len(changes) >= 2 and len(set(ofi[1:])) > 1:
        slope, _, r2 = kyle_lambda(ofi[1:], changes)
        summary["kyle_lambda"] = slope
        summary["kyle_r2"] = r2
    return summary
