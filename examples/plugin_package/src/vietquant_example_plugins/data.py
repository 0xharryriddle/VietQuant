"""A seeded random-walk bar source standing in for a vendor or database adapter."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData


def random_walk(params: Mapping[str, object]) -> MarketData:
    """``{"symbols": ["AAA"], "periods": 500, "seed": 1, "daily_vol": 0.02}``."""
    symbols = params.get("symbols", ["AAA", "BBB"])
    periods = params.get("periods", 500)
    seed = params.get("seed", 1)
    vol = float(params.get("daily_vol", 0.02))
    if not (isinstance(symbols, list) and symbols and all(isinstance(s, str) for s in symbols)):
        raise ValueError("symbols must be a non-empty list of strings")
    if not (isinstance(periods, int) and 30 <= periods <= 10_000 and isinstance(seed, int)):
        raise ValueError("periods must be an integer in [30, 10000] and seed an integer")
    if not 0 < vol < 0.5:
        raise ValueError("daily_vol must be in (0, 0.5)")
    rng = random.Random(seed)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    bars = []
    for symbol in symbols:
        price = 100.0
        for day in range(periods):
            close = price * math.exp(rng.gauss(0.0, vol))
            high, low = max(price, close) * 1.002, min(price, close) * 0.998
            bars.append(
                Bar(
                    symbol=symbol,
                    ts_ns=to_ns(start + timedelta(days=day + 1)),
                    open=Decimal(f"{price:.2f}"),
                    high=Decimal(f"{high:.2f}"),
                    low=Decimal(f"{low:.2f}"),
                    close=Decimal(f"{close:.2f}"),
                    volume=Decimal(rng.randint(10_000, 50_000)),
                )
            )
            price = close
    return MarketData.from_bars(bars)
