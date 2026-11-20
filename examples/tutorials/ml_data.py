"""Synthetic bars for tutorial 11, with an optional planted predictable component.

Random-walk prices contain nothing a model can learn, so a pipeline run on them should find
nothing. To check that the pipeline can also find something, ``universe(signal=...)`` adds a
slowly varying drift ``a_t`` to every symbol's daily log return (an AR(1) with coefficient 0.95
and stationary standard deviation ``signal``). The drift is independent across symbols and
unobserved; only its effect on past prices is visible to a momentum-type feature.
"""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import vietquant as vq

SYMBOLS = [f"EQ{i:02d}" for i in range(20)]
PHI = 0.95


def universe(signal: float = 0.0, *, periods: int = 1260, seed: int = 11) -> vq.MarketData:
    """Twenty correlated synthetic equities as market data (see :func:`bars`)."""
    return vq.MarketData.from_bars(bars(signal, periods=periods, seed=seed))


def bars(signal: float = 0.0, *, periods: int = 1260, seed: int = 11) -> list[vq.Bar]:
    """Daily bars of twenty correlated synthetic equities; ``signal = 0`` leaves the random
    walk untouched."""
    _, raw = vq.synthetic_universe(
        SYMBOLS, start=datetime(2018, 1, 1, tzinfo=UTC), periods=periods, seed=seed
    )
    if signal == 0:
        return raw
    rng = random.Random(seed)
    shock = signal * math.sqrt(1 - PHI**2)
    drift_by_symbol: dict[str, list[float]] = {}
    for symbol in SYMBOLS:
        a, path = rng.gauss(0, signal), []
        for _ in range(periods):
            a = PHI * a + rng.gauss(0, shock)
            path.append(a)
        drift_by_symbol[symbol] = path
    out, level, seen = [], {s: 0.0 for s in SYMBOLS}, {s: 0 for s in SYMBOLS}
    cent = Decimal("0.01")
    for bar in raw:
        i = seen[bar.symbol]
        seen[bar.symbol] += 1
        level[bar.symbol] += drift_by_symbol[bar.symbol][i]
        k = Decimal(repr(round(math.exp(level[bar.symbol]), 12)))
        open_, close = (bar.open * k).quantize(cent), (bar.close * k).quantize(cent)
        high = max((bar.high * k).quantize(cent), open_, close)
        low = min((bar.low * k).quantize(cent), open_, close)
        out.append(vq.Bar(bar.symbol, bar.ts_ns, open_, high, low, close, bar.volume))
    return out
