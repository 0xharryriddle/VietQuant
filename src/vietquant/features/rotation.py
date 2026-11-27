"""Relative Rotation Graph (RRG): RS-Ratio and RS-Momentum of assets against a benchmark.

The original JdK RS-Ratio / RS-Momentum formulas are proprietary; this module implements the
two common open approximations, both causal (value at bar ``t`` uses prices ``<= t``):

``method="pct"``
    ``rs = 100 * SMA(asset / benchmark, smooth)``; ``RS-Ratio = 100 * rs / SMA(rs, window)`` (100
    means "relative strength equals its ``window``-bar average") and
    ``RS-Momentum = 100 * RS-Ratio[t] / RS-Ratio[t - momentum_window]``.

``method="zscore"``
    ``RS-Ratio = 100 + z(SMA(rs, smooth), window)`` with ``z`` the trailing z-score (sample std)
    and ``RS-Momentum = 100 + z(RS-Ratio[t] - RS-Ratio[t - momentum_window], window)``.

Quadrants: *leading* (ratio >= 100, momentum >= 100), *weakening* (ratio >= 100, momentum < 100),
*lagging* (both < 100) and *improving* (ratio < 100, momentum >= 100).  Because the exact
normalisation differs from the commercial charts, compare the *direction and quadrant* of
assets, not the numeric values, with StockCharts/Bloomberg.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vietquant.features.indicators import Out

__all__ = ["RRGSeries", "quadrant", "relative_strength", "rrg", "rrg_tail"]

METHODS = ("pct", "zscore")


def relative_strength(asset: Sequence[float], benchmark: Sequence[float]) -> list[float]:
    """Price ratio ``100 * asset / benchmark`` (both must be positive and equal length)."""
    if len(asset) != len(benchmark):
        raise ValueError("asset and benchmark must have equal length")
    for name, values in (("asset", asset), ("benchmark", benchmark)):
        if any(v is None or not math.isfinite(v) or v <= 0.0 for v in values):
            raise ValueError(f"{name} must contain only positive finite prices")
    return [100.0 * a / b for a, b in zip(asset, benchmark, strict=True)]


def quadrant(ratio: float | None, momentum: float | None) -> str | None:
    """``leading`` / ``weakening`` / ``lagging`` / ``improving``, or ``None`` if undefined."""
    if ratio is None or momentum is None:
        return None
    if ratio >= 100.0:
        return "leading" if momentum >= 100.0 else "weakening"
    return "improving" if momentum >= 100.0 else "lagging"


@dataclass(frozen=True, slots=True)
class RRGSeries:
    """RS-Ratio, RS-Momentum and the quadrant per bar (``None`` during warm-up)."""

    ratio: Out
    momentum: Out
    quadrant: list[str | None]


def _sma(values: Sequence[float | None], window: int) -> Out:
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        if None not in chunk:
            out[i] = math.fsum(chunk) / window
    return out


def _zscore(values: Sequence[float | None], window: int) -> Out:
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        if None in chunk:
            continue
        mean = math.fsum(chunk) / window
        var = math.fsum((x - mean) ** 2 for x in chunk) / (window - 1)
        if var > 0.0:
            out[i] = (values[i] - mean) / math.sqrt(var)
    return out


def _positive(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def rrg(
    prices: Mapping[str, Sequence[float]],
    benchmark: Sequence[float],
    window: int = 14,
    momentum_window: int = 5,
    smooth: int = 1,
    method: str = "pct",
) -> dict[str, RRGSeries]:
    """RRG series for each asset in ``prices`` against ``benchmark`` (see the module docstring).

    ``window`` is the normalisation window of RS-Ratio (``>= 2``), ``momentum_window`` the lag of
    the momentum difference and ``smooth`` an SMA applied to the raw relative strength first.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    _positive(window, "window", 2)
    _positive(momentum_window, "momentum_window")
    _positive(smooth, "smooth")
    out: dict[str, RRGSeries] = {}
    for symbol, series in prices.items():
        rs = _sma(relative_strength(series, benchmark), smooth)
        if method == "pct":
            base = _sma(rs, window)
            ratio: Out = [
                None if r is None or b is None else 100.0 * r / b
                for r, b in zip(rs, base, strict=True)
            ]
            mom: Out = [
                None
                if i < momentum_window
                or ratio[i] is None
                or ratio[i - momentum_window] in (None, 0.0)
                else 100.0 * ratio[i] / ratio[i - momentum_window]
                for i in range(len(ratio))
            ]
        else:
            z = _zscore(rs, window)
            ratio = [None if v is None else 100.0 + v for v in z]
            diff: Out = [
                None
                if i < momentum_window or ratio[i] is None or ratio[i - momentum_window] is None
                else ratio[i] - ratio[i - momentum_window]
                for i in range(len(ratio))
            ]
            mom = [None if v is None else 100.0 + v for v in _zscore(diff, window)]
        out[symbol] = RRGSeries(
            ratio, mom, [quadrant(r, m) for r, m in zip(ratio, mom, strict=True)]
        )
    return out


def rrg_tail(series: RRGSeries, length: int = 5) -> list[tuple[float, float]]:
    """The last ``length`` defined ``(ratio, momentum)`` points, oldest first (the RRG "tail")."""
    _positive(length, "length")
    points = [
        (r, m)
        for r, m in zip(series.ratio, series.momentum, strict=True)
        if r is not None and m is not None
    ]
    return points[-length:]
