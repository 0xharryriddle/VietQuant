"""Helpers for the news and event-study tests: synthetic bars with a known injected effect."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.news.events import Event

START = datetime(2023, 1, 2, 21, 0, tzinfo=UTC)  # first bar close; one bar per calendar day


def bar_day(index: int) -> datetime:
    return START + timedelta(days=index)


def make_market(
    effect: float = 0.0,
    *,
    seed: int = 1,
    symbols: int = 12,
    days: int = 420,
    per_symbol: int = 3,
    hours_before_close: int = 9,
) -> tuple[MarketData, list[Event]]:
    """Symbols S00.. follow a market factor plus noise.  Each has ``per_symbol`` events, 60 bars
    apart; ``effect`` is added to the return of the bar that closes right after the event's
    ``published_at`` (published ``hours_before_close`` before that close)."""
    rnd = random.Random(seed)
    market = [rnd.gauss(0.0, 0.008) for _ in range(days)]
    events: list[Event] = []
    injected: set[tuple[str, int]] = set()
    for s in range(symbols):
        symbol = f"S{s:02d}"
        for k in range(per_symbol):
            day = 200 + k * 60 + s * 2
            injected.add((symbol, day))
            events.append(
                Event(
                    f"{symbol}-{k}",
                    symbol,
                    bar_day(day) - timedelta(hours=hours_before_close),
                    f"headline {symbol} {k}",
                )
            )
    bars: list[Bar] = []
    for s in range(symbols):
        symbol = f"S{s:02d}"
        price, beta = 100.0, 0.8 + 0.05 * s
        for d in range(days):
            ret = beta * market[d] + rnd.gauss(0.0, 0.01)
            if (symbol, d) in injected:
                ret += effect
            opened, price = price, price * (1.0 + ret)
            high, low = max(opened, price) * 1.001, min(opened, price) * 0.999
            bars.append(
                Bar(
                    symbol,
                    to_ns(bar_day(d)),
                    Decimal(repr(round(opened, 4))),
                    Decimal(repr(round(high, 4))),
                    Decimal(repr(round(low, 4))),
                    Decimal(repr(round(price, 4))),
                    Decimal(1000),
                )
            )
    return MarketData.from_bars(bars), events


def write_bars_csv(data: MarketData, path: Path, symbols: tuple[str, ...] | None = None) -> Path:
    from vietquant.data.io import write_bars

    if symbols is not None:
        bars = [b for s in symbols for b in data.rows(s)]
        data = MarketData.from_bars(bars)
    return write_bars(data, path)
