"""Per-symbol arrays, the vectorised signal rules and the built-in myths."""

# ruff: noqa: E501  (bilingual post/article templates and fact labels read best unwrapped)
from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from vietquant.studio.panel import MarketDataset, above, adjusted_closes


@dataclass(slots=True)
class _Stock:
    """Per-symbol arrays, oldest first (built once per run)."""

    symbol: str
    dates: list[date]
    open: list[float]
    close: list[float]
    ceiling: list[float | None]
    floor: list[float | None]
    adj: list[float]
    volume: list[float]
    foreign_net: list[float | None]
    chain: list[float]  # close_k / reference_k (previous close when the ref is missing); [0] = 1
    cum: list[float]  # cumulative log of chain

    @property
    def n(self) -> int:
        return len(self.dates)


@dataclass(slots=True)
class _Universe:
    stocks: dict[str, _Stock]
    dates: list[date]
    universe_daily: dict[date, float]  # equal-weight mean of chain - 1 over all symbols


def _build(dataset: MarketDataset) -> _Universe:
    panel = dataset.panel
    adj = adjusted_closes(panel)
    rows: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for item in zip(
        panel["date"],
        panel["symbol"],
        panel["open"],
        panel["close"],
        panel["ref"],
        panel["ceiling"],
        panel["floor"],
        panel["volume"],
        panel["foreign_buy_value"],
        panel["foreign_sell_value"],
        strict=True,
    ):
        rows[item[1]].append(item)  # type: ignore[index]
    sums: dict[date, float] = defaultdict(float)
    counts: dict[date, int] = defaultdict(int)
    stocks: dict[str, _Stock] = {}
    for symbol, items in rows.items():
        items.sort(key=lambda t: t[0])
        closes = [float(t[3]) for t in items]
        chain = [1.0] * len(items)
        cum = [0.0] * len(items)
        for k in range(1, len(items)):
            ref = items[k][4]
            base = float(ref) if ref is not None and ref > 0 else closes[k - 1]
            chain[k] = closes[k] / base
            cum[k] = cum[k - 1] + math.log(chain[k])
            sums[items[k][0]] += chain[k] - 1.0
            counts[items[k][0]] += 1
        levels = [level for _, level in adj[symbol]]
        stocks[symbol] = _Stock(
            symbol=symbol,
            dates=[t[0] for t in items],
            open=[float(t[2]) for t in items],
            close=closes,
            ceiling=[None if t[5] is None else float(t[5]) for t in items],
            floor=[None if t[6] is None else float(t[6]) for t in items],
            adj=levels,
            volume=[float(t[7]) for t in items],
            foreign_net=[
                None if t[8] is None or t[9] is None else float(t[8]) - float(t[9]) for t in items
            ],
            chain=chain,
            cum=cum,
        )
    return _Universe(
        stocks=stocks,
        dates=dataset.dates(),
        universe_daily={d: sums[d] / counts[d] for d in counts},
    )


FlagFn = Callable[[_Universe], dict[str, list[bool]]]


def _per_stock(rule: Callable[[_Stock], list[bool]]) -> FlagFn:
    def flags(universe: _Universe) -> dict[str, list[bool]]:
        return {symbol: rule(stock) for symbol, stock in universe.stocks.items()}

    return flags


def _ceiling_close(s: _Stock) -> list[bool]:
    return [c is not None and px >= c for px, c in zip(s.close, s.ceiling, strict=True)]


def _floor_close(s: _Stock) -> list[bool]:
    return [f is not None and px <= f for px, f in zip(s.close, s.floor, strict=True)]


def _sma(prefix: list[float], i: int, window: int) -> float:
    return (prefix[i + 1] - prefix[i + 1 - window]) / window


def _golden_cross(s: _Stock) -> list[bool]:
    out = [False] * s.n
    if s.n < 201:
        return out
    prefix = [0.0]
    for px in s.adj:
        prefix.append(prefix[-1] + px)
    for i in range(200, s.n):
        out[i] = above(_sma(prefix, i, 50), _sma(prefix, i, 200)) and not above(
            _sma(prefix, i - 1, 50), _sma(prefix, i - 1, 200)
        )
    return out


def _rsi_oversold(s: _Stock, period: int = 14, level: float = 30.0) -> list[bool]:
    out = [False] * s.n
    if s.n <= period:
        return out
    gain = loss = 0.0
    for k in range(1, period + 1):
        change = s.adj[k] - s.adj[k - 1]
        gain += max(change, 0.0)
        loss += max(-change, 0.0)
    gain /= period
    loss /= period
    for k in range(period, s.n):
        if k > period:
            change = s.adj[k] - s.adj[k - 1]
            gain = (gain * (period - 1) + max(change, 0.0)) / period
            loss = (loss * (period - 1) + max(-change, 0.0)) / period
        rsi = 100.0 if loss == 0.0 else 100.0 - 100.0 / (1.0 + gain / loss)
        out[k] = rsi < level
    return out


def _foreign_streak(s: _Stock, length: int = 3) -> list[bool]:
    out = [False] * s.n
    run = 0
    for i, net in enumerate(s.foreign_net):
        run = run + 1 if net is not None and net > 0 else 0
        out[i] = run >= length
    return out


def _volume_breakout(s: _Stock, window: int = 20, multiple: float = 2.0) -> list[bool]:
    out = [False] * s.n
    prefix = [0.0]
    for v in s.volume:
        prefix.append(prefix[-1] + v)
    peak: deque[int] = deque()  # the previous window - 1 sessions, decreasing adjusted closes
    for i, px in enumerate(s.adj):
        while peak and peak[0] <= i - window:
            peak.popleft()
        if i >= window:  # a new high: above every close of the previous window - 1 sessions
            average = (prefix[i] - prefix[i - window]) / window  # previous sessions only
            out[i] = above(px, s.adj[peak[0]]) and s.volume[i] > multiple * average > 0.0
        while peak and s.adj[peak[-1]] <= px:
            peak.pop()
        peak.append(i)
    return out


@dataclass(frozen=True)
class Myth:
    """A named belief: ``signal(history)`` returns the symbols flagged at the last day of ``history``.

    ``flags`` is an optional vectorised form (per-symbol booleans over the symbol's rows) that
    :func:`run_myth` prefers; it must be causal (flag at row ``i`` uses rows ``<= i`` only).
    """

    name: str
    claim_vi: str
    claim_en: str
    signal: Callable[[MarketDataset], list[str]]
    flags: FlagFn | None = None


def _builtin(name: str, claim_vi: str, claim_en: str, rule: Callable[[_Stock], list[bool]]) -> Myth:
    flags = _per_stock(rule)

    def signal(history: MarketDataset) -> list[str]:
        last = history.dates()[-1]
        universe = _build(history)
        return sorted(
            symbol
            for symbol, marks in flags(universe).items()
            if marks and universe.stocks[symbol].dates[-1] == last and marks[-1]
        )

    return Myth(name, claim_vi, claim_en, signal, flags)


MYTHS: dict[str, Myth] = {
    m.name: m
    for m in (
        _builtin(
            "ceiling_follow_through",
            "Đóng cửa tím trần thì phiên sau tăng tiếp",
            "A stock that closes at the ceiling keeps rising the next session",
            _ceiling_close,
        ),
        _builtin(
            "floor_rebound",
            "Mã nằm sàn sẽ bật lại",
            "A stock that closes at the floor will rebound",
            _floor_close,
        ),
        _builtin(
            "golden_cross",
            "Giao cắt vàng (MA50 cắt lên MA200) báo hiệu xu hướng tăng",
            "A golden cross (MA50 crossing above MA200) signals an uptrend",
            _golden_cross,
        ),
        _builtin(
            "rsi_oversold",
            "RSI14 dưới 30 (quá bán) thì giá sẽ hồi phục",
            "RSI14 below 30 (oversold) means the price will rebound",
            _rsi_oversold,
        ),
        _builtin(
            "foreign_buy_streak",
            "Khối ngoại mua ròng từ 3 phiên liên tiếp thì giá sẽ tăng",
            "Foreign net buying for 3 sessions in a row lifts the price",
            _foreign_streak,
        ),
        _builtin(
            "volume_breakout",
            "Vượt đỉnh 20 phiên với khối lượng gấp đôi trung bình thì giá chạy tiếp",
            "Breaking a 20-session high on double the average volume runs further",
            _volume_breakout,
        ),
    )
}


def _signal_marks(
    universe: _Universe, dataset: MarketDataset, myth: Myth, lo: date | None, hi: date | None
) -> dict[str, list[bool]]:
    if myth.flags is not None:
        return myth.flags(universe)
    marks = {symbol: [False] * stock.n for symbol, stock in universe.stocks.items()}
    index = {symbol: {d: i for i, d in enumerate(s.dates)} for symbol, s in universe.stocks.items()}
    for day in universe.dates:
        if (lo is not None and day < lo) or (hi is not None and day > hi):
            continue
        for symbol in myth.signal(dataset.until(day)):
            position = index.get(symbol, {}).get(day)
            if position is not None:
                marks[symbol][position] = True
    return marks
