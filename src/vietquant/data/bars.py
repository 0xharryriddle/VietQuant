"""Columnar bar storage, OHLCV CSV I/O and a seeded synthetic multi-asset universe.

Invariants: per symbol the bar timestamps are strictly increasing and unique;
``Bar.ts_ns`` is the *close* time, so any query "at or before ``ts_ns``" is
point-in-time safe for a strategy that observes bars as they close.
"""

from __future__ import annotations

import csv
import math
import random
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import TextIO

from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, from_ns, to_ns

FIELDS = ("open", "high", "low", "close", "volume")
_CSV_HEADER = ["symbol", "timestamp", *FIELDS]
_TRADING_DAYS_PER_YEAR = 252


class MarketData:
    """Immutable bars indexed by symbol and close timestamp, stored column-wise."""

    __slots__ = ("_bars", "_columns", "_symbols", "_timeline", "_ts")

    def __init__(self, bars_by_symbol: dict[str, list[Bar]]) -> None:
        self._bars = {s: tuple(bars) for s, bars in sorted(bars_by_symbol.items())}
        self._ts = {s: [b.ts_ns for b in bars] for s, bars in self._bars.items()}
        self._columns = {
            s: {f: [getattr(b, f) for b in bars] for f in FIELDS} for s, bars in self._bars.items()
        }
        self._timeline = tuple(sorted({t for ts in self._ts.values() for t in ts}))
        self._symbols = tuple(self._bars)

    @classmethod
    def from_bars(cls, bars: Iterable[Bar]) -> MarketData:
        grouped: dict[str, list[Bar]] = defaultdict(list)
        for bar in bars:
            grouped[bar.symbol].append(bar)
        if not grouped:
            raise ValueError("bars must not be empty")
        for series in grouped.values():
            series.sort(key=lambda b: b.ts_ns)
            if any(a.ts_ns == b.ts_ns for a, b in zip(series, series[1:], strict=False)):
                raise ValueError(f"duplicate timestamp for {series[0].symbol}")
        return cls(grouped)

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def timeline(self) -> tuple[int, ...]:
        """Sorted union of all bar timestamps."""
        return self._timeline

    def bar(self, symbol: str, ts_ns: int) -> Bar | None:
        """The bar closing exactly at ``ts_ns``."""
        try:
            ts = self._ts[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None
        i = bisect_right(ts, ts_ns)
        return self._bars[symbol][i - 1] if i and ts[i - 1] == ts_ns else None

    def rows(self, symbol: str) -> tuple[Bar, ...]:
        """All bars of ``symbol`` in time order (for engines that walk the timeline in step)."""
        try:
            return self._bars[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None

    def last_bar(self, symbol: str, ts_ns: int) -> Bar | None:
        """Latest bar closing at or before ``ts_ns``."""
        i = bisect_right(self._ts_of(symbol), ts_ns)
        return self._bars[symbol][i - 1] if i else None

    def history(self, symbol: str, end_ts_ns: int, n: int, field: str = "close") -> list[Decimal]:
        """Up to ``n`` most recent ``field`` values with bar close <= ``end_ts_ns`` (inclusive)."""
        if n < 1:
            raise ValueError("n must be positive")
        try:
            column = self._columns[symbol][field]
        except KeyError:
            column = self._column(symbol, field)  # raises the precise error
        hi = bisect_right(self._ts[symbol], end_ts_ns)
        return column[max(0, hi - n) : hi]

    def view(self, symbol: str, end_ts_ns: int, field: str = "close") -> tuple[list[Decimal], int]:
        """``(column, hi)``: the symbol's whole ``field`` column and the number of bars closing at
        or before ``end_ts_ns``, so ``column[:hi]`` is what :meth:`history` slices from.

        No copy is made: the list is shared storage and must not be modified.  Strategies use it
        to read single values or to update running statistics in O(1) per bar."""
        try:
            column = self._columns[symbol][field]
        except KeyError:
            column = self._column(symbol, field)  # raises the precise error
        return column, bisect_right(self._ts[symbol], end_ts_ns)

    def series(self, symbol: str, field: str) -> tuple[list[int], list[Decimal]]:
        column = self._column(symbol, field)
        return list(self._ts[symbol]), list(column)

    def between(self, start_ns: int, end_ns: int) -> MarketData:
        """Bars with ``start_ns <= ts_ns <= end_ns``."""
        subset = [b for bars in self._bars.values() for b in bars if start_ns <= b.ts_ns <= end_ns]
        return MarketData.from_bars(subset)

    def _ts_of(self, symbol: str) -> list[int]:
        try:
            return self._ts[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None

    def _column(self, symbol: str, field: str) -> list[Decimal]:
        self._ts_of(symbol)
        if field not in FIELDS:
            raise ValueError(f"unknown field {field!r}")
        return self._columns[symbol][field]


def load_bars_csv(stream: TextIO) -> list[Bar]:
    """Parse ``symbol,timestamp,open,high,low,close,volume`` (ISO-8601 timestamps with offset)."""
    reader = csv.reader(stream)
    if next(reader, None) != _CSV_HEADER:
        raise ValueError(f"csv header must be {','.join(_CSV_HEADER)}")
    bars = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(_CSV_HEADER):
            raise ValueError(f"line {reader.line_num}: expected {len(_CSV_HEADER)} columns")
        bars.append(_parse_row(row, reader.line_num))
    return bars


def _parse_row(row: list[str], line: int) -> Bar:
    try:
        moment = datetime.fromisoformat(row[1])
    except ValueError:
        raise ValueError(f"line {line}: timestamp{_cell(row[1])} is not ISO-8601") from None
    if moment.tzinfo is None:
        raise ValueError(f"line {line}: timestamp needs a UTC offset")
    numbers = []
    for name, text in zip(FIELDS, row[2:], strict=True):
        try:
            numbers.append(Decimal(text))
        except InvalidOperation:
            raise ValueError(f"line {line}: {name}{_cell(text)} is not a number") from None
    try:
        return Bar(row[0], to_ns(moment), *numbers)
    except ValueError as exc:
        raise ValueError(f"line {line}: invalid bar ({exc})") from None


def _cell(text: str) -> str:
    """A bad cell for an error message: quoted when short, left out when long."""
    return f" {text!r}" if len(text) <= 32 else ""


def write_bars_csv(bars: Iterable[Bar], stream: TextIO) -> None:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(_CSV_HEADER)
    for b in bars:
        writer.writerow(
            [b.symbol, from_ns(b.ts_ns).isoformat(), b.open, b.high, b.low, b.close, b.volume]
        )


@dataclass(frozen=True, slots=True)
class RegimeParams:
    """Two-state market volatility regime; per-bar switching probabilities."""

    stress_multiplier: float = 2.0
    p_enter: float = 0.01
    p_exit: float = 0.08

    def __post_init__(self) -> None:
        if self.stress_multiplier <= 0:
            raise ValueError("stress_multiplier must be positive")
        if not (0 <= self.p_enter <= 1 and 0 <= self.p_exit <= 1):
            raise ValueError("regime probabilities must lie in [0, 1]")


@dataclass(slots=True)
class _Asset:
    instrument: Instrument
    sector: int
    beta: float
    vol: float
    base_volume: float
    log_price: float


def synthetic_universe(
    symbols: Sequence[str],
    *,
    start: datetime,
    periods: int,
    seed: int,
    period_ns: int = NS_PER_DAY,
    annual_drift: float = 0.07,
    annual_vol: float = 0.25,
    market_beta: float = 1.0,
    n_sectors: int = 3,
    jump_intensity: float = 1.0,
    jump_mean: float = -0.03,
    jump_vol: float = 0.06,
    regime: RegimeParams | None = RegimeParams(),
) -> tuple[dict[str, Instrument], list[Bar]]:
    """Correlated factor-model universe: market + sector + idiosyncratic GBM shocks.

    Each shock is a unit-variance combination ``a_m z_m + a_s z_s + a_i z_i`` with
    ``a_m = beta / 2``, ``a_s = 0.4`` and ``a_i`` completing unit variance, scaled by
    the asset volatility and a market-wide stress regime.  Bernoulli-per-bar
    Merton jumps are idiosyncratic.  The first bar closes at ``start`` and bars are
    spaced ``period_ns`` apart (calendar spacing; no weekend gaps).  ``annual_*``
    are per 252 trading days of ``NS_PER_DAY``.  Prices sit on the 0.01 tick grid.
    """
    names = list(symbols)
    if not names or len(set(names)) != len(names):
        raise ValueError("symbols must be nonempty and unique")
    if periods < 1 or period_ns < 1 or n_sectors < 1:
        raise ValueError("periods, period_ns and n_sectors must be positive")
    if annual_vol <= 0 or jump_intensity < 0 or jump_vol < 0:
        raise ValueError("annual_vol must be positive; jump parameters nonnegative")
    if start.tzinfo is None:
        raise ValueError("start must be timezone-aware")

    rng = random.Random(seed)
    dt = period_ns / (_TRADING_DAYS_PER_YEAR * NS_PER_DAY)
    assets = [
        _new_asset(rng, i, name, n_sectors, annual_vol, market_beta) for i, name in enumerate(names)
    ]
    regime = regime or RegimeParams(1.0, 0.0, 1.0)
    first_ts = to_ns(start)
    bars: list[Bar] = []
    stressed = False
    for i in range(periods):
        ts = first_ts + i * period_ns
        flip = regime.p_exit if stressed else regime.p_enter
        stressed ^= rng.random() < flip
        scale = regime.stress_multiplier if stressed else 1.0
        market = rng.gauss(0, 1)
        sectors = [rng.gauss(0, 1) for _ in range(n_sectors)]
        for asset in assets:
            shock = (
                0.5 * asset.beta * market
                + _SECTOR_LOADING * sectors[asset.sector]
                + _idio_loading(asset.beta) * rng.gauss(0, 1)
            )
            jump = rng.gauss(jump_mean, jump_vol) if rng.random() < jump_intensity * dt else 0.0
            sigma = asset.vol * math.sqrt(dt) * scale
            drift = (annual_drift - 0.5 * asset.vol**2) * dt
            bars.append(_next_bar(rng, asset, ts, drift + sigma * shock + jump, sigma))
    return {a.instrument.symbol: a.instrument for a in assets}, bars


_SECTOR_LOADING = 0.4


def _idio_loading(beta: float) -> float:
    return math.sqrt(1.0 - (0.5 * beta) ** 2 - _SECTOR_LOADING**2)


def _new_asset(
    rng: random.Random, index: int, symbol: str, n_sectors: int, annual_vol: float, mean_beta: float
) -> _Asset:
    return _Asset(
        instrument=Instrument(symbol),
        sector=index % n_sectors,
        beta=min(1.5, max(0.2, mean_beta + 0.25 * rng.gauss(0, 1))),
        vol=annual_vol * math.exp(0.25 * rng.gauss(0, 1)),
        base_volume=math.exp(13.0 + 0.7 * rng.gauss(0, 1)),
        log_price=math.log(100.0) + 0.5 * rng.gauss(0, 1),
    )


def _next_bar(rng: random.Random, asset: _Asset, ts: int, log_return: float, sigma: float) -> Bar:
    """Advance one bar: open gaps from the previous close, the intraday path fills the rest."""
    gap = _GAP_FRACTION * sigma * rng.gauss(0, 1)
    open_log = asset.log_price + gap
    close_log = asset.log_price + log_return
    up = abs(rng.gauss(0, 1)) * _WICK_FRACTION * sigma
    down = abs(rng.gauss(0, 1)) * _WICK_FRACTION * sigma
    activity = abs(log_return) / sigma if sigma else 0.0
    volume = asset.base_volume * math.exp(0.3 * rng.gauss(0, 1) + 0.5 * min(activity, 6.0))
    asset.log_price = close_log

    inst = asset.instrument
    o, c = (_ticks(inst, x) for x in (open_log, close_log))
    high = max(o, c, _ticks(inst, max(open_log, close_log) + up))
    low = max(1, min(o, c, _ticks(inst, min(open_log, close_log) - down)))
    return Bar(
        inst.symbol,
        ts,
        inst.from_ticks(o),
        inst.from_ticks(high),
        inst.from_ticks(low),
        inst.from_ticks(c),
        Decimal(max(1, round(volume))),
    )


_GAP_FRACTION = 0.3
_WICK_FRACTION = 0.5


def _ticks(instrument: Instrument, log_price: float) -> int:
    return max(1, round(math.exp(log_price) / float(instrument.tick_size)))
