"""Point-in-time universe filter chains (freqtrade "pairlist" style).

A :class:`UniverseFilterChain` starts from the symbols that are *listed* on a date (a
:class:`~vietquant.data.universe.Universe`, optionally narrowed to an index and a market), or from
an explicit list, and applies filters in order.  Every filter sees only bars up to the evaluation
date, so the result for date ``D`` is what a trader could have computed that day.  Order matters:
a ``VolumeFilter(top_n=30)`` before a ``PriceFilter`` keeps the 30 most traded names and then drops
the expensive ones; the reverse keeps the 30 most traded among the cheap ones.

Filters: :class:`VolumeFilter`, :class:`PriceFilter`, :class:`SpreadFilter`,
:class:`VolatilityFilter`, :class:`AgeFilter`, :class:`ShuffleFilter`, :class:`LimitFilter`,
:class:`StatusFilter`.  Freqtrade's own volume and percent-change pairlists read live exchange
tickers and cannot be backtested; these recompute from bars and are as-of by construction
(https://www.freqtrade.io/en/stable/plugins/#pairlists-and-pairlist-handlers).

``chain.run(days)`` returns a :class:`FilteredUniverse` (membership per date) that converts to a
:class:`~vietquant.data.universe.Universe` for ``BacktestConfig.universe``.  ``chain.fingerprint()``
hashes the full spec so a study can record which universe rule produced a result.

Stdlib only; traded value is ``Decimal`` (close x volume x ``value_multiplier``), statistics are
floats.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import Decimal
from typing import Any, ClassVar

from vietquant.core.domain import from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.universe import Listing, Membership, Universe
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, rules_on
from vietquant.plugins import Registry

_ZERO = Decimal(0)
_CS_K = 3 - 2 * math.sqrt(2)
Quote = tuple[int, Decimal, Decimal]


# ---------------------------------------------------------------------------- spread estimator


def corwin_schultz_spread(highs: Sequence[float], lows: Sequence[float]) -> list[float]:
    """Corwin-Schultz (2012, J. Finance) two-day high-low spread estimates.

    For consecutive days ``t, t+1``: ``beta = sum_j ln(H_j/L_j)^2``,
    ``gamma = ln(max(H)/min(L))^2``,
    ``alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2))`` and
    ``S = 2 (e^alpha - 1) / (1 + e^alpha)``.  Negative estimates are set to 0, as in the paper.
    Returns ``len(highs) - 1`` fractional spreads (0.01 = 1%)."""
    if len(highs) != len(lows):
        raise ValueError("highs and lows must have the same length")
    out = []
    for i in range(len(highs) - 1):
        h0, h1, l0, l1 = highs[i], highs[i + 1], lows[i], lows[i + 1]
        if not (h0 >= l0 > 0 and h1 >= l1 > 0):
            raise ValueError("highs and lows must be positive with high >= low")
        beta = math.log(h0 / l0) ** 2 + math.log(h1 / l1) ** 2
        gamma = math.log(max(h0, h1) / min(l0, l1)) ** 2
        alpha = (math.sqrt(2 * beta) - math.sqrt(beta)) / _CS_K - math.sqrt(gamma / _CS_K)
        spread = 2 * (math.exp(alpha) - 1) / (1 + math.exp(alpha))
        out.append(max(spread, 0.0))
    return out


# ---------------------------------------------------------------------------- environment


class FilterEnv:
    """What a filter may read for one date: bars up to the cutoff, listings, ticks, quotes."""

    def __init__(
        self,
        day: date,
        data: MarketData,
        *,
        universe: Universe | None,
        lag: int,
        tz: tzinfo,
        ticks: Mapping[str, MarketRules | Rulebook | Decimal] | None,
        quotes: Mapping[str, Sequence[Quote]] | None,
    ) -> None:
        self.day = day
        self.data = data
        self.universe = universe
        self.lag = lag
        self.ticks = ticks or {}
        self.quotes = quotes or {}
        # last instant that belongs to ``day`` in the venue's time zone
        self.cutoff_ns = to_ns(datetime.combine(day + timedelta(days=1), time(0), tzinfo=tz)) - 1
        self.tz = tz

    def history(self, symbol: str, n: int, field: str = "close") -> list[Decimal]:
        """Up to ``n`` latest ``field`` values known on ``day`` (``lag`` newest bars excluded)."""
        if symbol not in self.data.symbols:
            return []
        values = self.data.history(symbol, self.cutoff_ns, n + self.lag, field)
        return values[: len(values) - self.lag] if self.lag else values

    def first_bar_day(self, symbol: str) -> date | None:
        if symbol not in self.data.symbols:
            return None
        rows = self.data.rows(symbol)
        if not rows or rows[0].ts_ns > self.cutoff_ns:
            return None
        return from_ns(rows[0].ts_ns).astimezone(self.tz).date()

    def tick(self, symbol: str, price: Decimal) -> Decimal | None:
        source = self.ticks.get(symbol)
        if source is None:
            return None
        if isinstance(source, Decimal):
            return source
        return rules_on(source, self.day).ticks.tick(price)

    def recent_quotes(self, symbol: str, n: int) -> list[Quote]:
        quotes = self.quotes.get(symbol, ())
        known = [q for q in quotes if q[0] <= self.cutoff_ns]
        return known[-n:]


# ---------------------------------------------------------------------------- filters


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _decimal(value: object, name: str) -> Decimal | None:
    if value is None:
        return None
    try:
        out = Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not out.is_finite() or out < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return out


def _check_missing(value: str) -> str:
    if value not in ("drop", "keep"):
        raise ValueError("on_missing must be 'drop' or 'keep'")
    return value


class Filter(ABC):
    """One step of a chain: ``select`` returns the kept symbols in their new order."""

    kind: ClassVar[str] = "filter"

    def __init__(self, config: Mapping[str, Any]) -> None:
        self._config = dict(config)

    def config(self) -> dict[str, Any]:
        return {"method": self.kind, **self._config}

    @abstractmethod
    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]: ...


class VolumeFilter(Filter):
    """Keep the ``top_n`` symbols by average traded value (VND) over ``lookback`` bars.

    Traded value of a bar is ``close * volume * value_multiplier`` (set the multiplier to 1000 when
    prices are quoted in thousand VND).  The statistic is the ``mean`` (default) or ``median``
    over the last ``lookback`` bars; a symbol with fewer than ``min_obs`` bars (default
    ``lookback``) is dropped.  ``min_value`` additionally drops symbols below a floor, which is how
    to express a minimum-turnover screen.  Output is sorted by value, highest first (ties by
    symbol)."""

    kind = "VolumeFilter"

    def __init__(
        self,
        top_n: int | None = None,
        lookback: int = 20,
        *,
        min_value: Decimal | str | int | None = None,
        statistic: str = "mean",
        min_obs: int | None = None,
        value_multiplier: Decimal | str | int = 1,
    ) -> None:
        if top_n is not None:
            _positive_int(top_n, "top_n")
        _positive_int(lookback, "lookback")
        if statistic not in ("mean", "median"):
            raise ValueError("statistic must be 'mean' or 'median'")
        self.top_n, self.lookback, self.statistic = top_n, lookback, statistic
        self.min_obs = lookback if min_obs is None else _positive_int(min_obs, "min_obs")
        if self.min_obs > lookback:
            raise ValueError("min_obs cannot exceed lookback")
        self.min_value = _decimal(min_value, "min_value")
        self.value_multiplier = _decimal(value_multiplier, "value_multiplier") or Decimal(1)
        super().__init__(
            {
                "top_n": top_n,
                "lookback": lookback,
                "min_value": None if self.min_value is None else str(self.min_value),
                "statistic": statistic,
                "min_obs": self.min_obs,
                "value_multiplier": str(self.value_multiplier),
            }
        )

    def traded_value(self, symbol: str, env: FilterEnv) -> Decimal | None:
        closes = env.history(symbol, self.lookback, "close")
        volumes = env.history(symbol, self.lookback, "volume")
        if len(closes) < self.min_obs:
            return None
        values = sorted(c * v * self.value_multiplier for c, v in zip(closes, volumes, strict=True))
        if self.statistic == "mean":
            return sum(values, _ZERO) / len(values)
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        scored = []
        for symbol in symbols:
            value = self.traded_value(symbol, env)
            if value is None or (self.min_value is not None and value < self.min_value):
                continue
            scored.append((-value, symbol))
        scored.sort()
        kept = [s for _, s in scored]
        return kept if self.top_n is None else kept[: self.top_n]


class PriceFilter(Filter):
    """Keep symbols whose last close is within ``[min_price, max_price]`` and whose one-tick move
    is at most ``max_tick_ratio`` of the price (freqtrade ``PriceFilter.low_price_ratio``).

    The tick comes from ``FilterChain(ticks=...)``: a ``MarketRules``/``Rulebook`` (the ladder in
    force that day, so a stock at 9,950 VND on HOSE has a larger tick ratio than at 10,000) or a
    fixed ``Decimal`` tick.  ``max_tick_ratio`` without a tick source raises ``ValueError``."""

    kind = "PriceFilter"

    def __init__(
        self,
        min_price: Decimal | str | int | None = None,
        max_price: Decimal | str | int | None = None,
        *,
        max_tick_ratio: float | None = None,
        on_missing: str = "drop",
    ) -> None:
        self.min_price = _decimal(min_price, "min_price")
        self.max_price = _decimal(max_price, "max_price")
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must not exceed max_price")
        if max_tick_ratio is not None and not (
            isinstance(max_tick_ratio, int | float)
            and not isinstance(max_tick_ratio, bool)
            and math.isfinite(max_tick_ratio)
            and max_tick_ratio > 0
        ):
            raise ValueError("max_tick_ratio must be a positive number")
        self.max_tick_ratio = max_tick_ratio
        self.on_missing = _check_missing(on_missing)
        super().__init__(
            {
                "min_price": None if self.min_price is None else str(self.min_price),
                "max_price": None if self.max_price is None else str(self.max_price),
                "max_tick_ratio": max_tick_ratio,
                "on_missing": on_missing,
            }
        )

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        kept = []
        for symbol in symbols:
            last = env.history(symbol, 1, "close")
            if not last:
                if self.on_missing == "keep":
                    kept.append(symbol)
                continue
            price = last[-1]
            if self.min_price is not None and price < self.min_price:
                continue
            if self.max_price is not None and price > self.max_price:
                continue
            if self.max_tick_ratio is not None:
                tick = env.tick(symbol, price)
                if tick is None:
                    raise ValueError(f"max_tick_ratio needs a tick source for {symbol}")
                if float(tick / price) > self.max_tick_ratio:
                    continue
            kept.append(symbol)
        return kept


class SpreadFilter(Filter):
    """Keep symbols whose average relative spread over ``lookback`` observations is at most
    ``max_bps`` basis points.

    ``source="quotes"`` averages ``(ask - bid) / mid`` of the last ``lookback`` quotes at or before
    the date (``FilterChain(quotes={symbol: [(ts_ns, bid, ask), ...]})``); ``"corwin_schultz"``
    averages :func:`corwin_schultz_spread` over the last ``lookback`` bars (needs ``lookback + 1``
    bars); ``"auto"`` uses quotes where the symbol has them, else Corwin-Schultz."""

    kind = "SpreadFilter"

    def __init__(
        self,
        max_bps: float,
        lookback: int = 20,
        *,
        source: str = "auto",
        on_missing: str = "drop",
    ) -> None:
        if not (isinstance(max_bps, int | float) and math.isfinite(max_bps) and max_bps >= 0):
            raise ValueError("max_bps must be a finite nonnegative number")
        _positive_int(lookback, "lookback")
        if source not in ("auto", "quotes", "corwin_schultz"):
            raise ValueError("source must be 'auto', 'quotes' or 'corwin_schultz'")
        self.max_bps, self.lookback, self.source = float(max_bps), lookback, source
        self.on_missing = _check_missing(on_missing)
        super().__init__(
            {
                "max_bps": self.max_bps,
                "lookback": lookback,
                "source": source,
                "on_missing": on_missing,
            }
        )

    def spread_bps(self, symbol: str, env: FilterEnv) -> float | None:
        if self.source in ("auto", "quotes"):
            quotes = env.recent_quotes(symbol, self.lookback)
            if quotes:
                return (
                    math.fsum(float((ask - bid) / ((ask + bid) / 2)) for _, bid, ask in quotes)
                    / len(quotes)
                    * 1e4
                )
            if self.source == "quotes":
                return None
        highs = env.history(symbol, self.lookback + 1, "high")
        lows = env.history(symbol, self.lookback + 1, "low")
        if len(highs) < self.lookback + 1:
            return None
        estimates = corwin_schultz_spread([float(h) for h in highs], [float(x) for x in lows])
        return math.fsum(estimates) / len(estimates) * 1e4

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        kept = []
        for symbol in symbols:
            spread = self.spread_bps(symbol, env)
            if spread is None:
                if self.on_missing == "keep":
                    kept.append(symbol)
            elif spread <= self.max_bps:
                kept.append(symbol)
        return kept


class VolatilityFilter(Filter):
    """Keep symbols whose volatility of log returns over the last ``lookback`` returns lies in
    ``[min_vol, max_vol]``.  The sample standard deviation is scaled by
    ``sqrt(periods_per_year)`` (``periods_per_year=1`` leaves it per bar)."""

    kind = "VolatilityFilter"

    def __init__(
        self,
        min_vol: float | None = None,
        max_vol: float | None = None,
        lookback: int = 20,
        *,
        periods_per_year: int = 252,
        on_missing: str = "drop",
    ) -> None:
        for name, value in (("min_vol", min_vol), ("max_vol", max_vol)):
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite nonnegative number")
        if min_vol is not None and max_vol is not None and min_vol > max_vol:
            raise ValueError("min_vol must not exceed max_vol")
        if _positive_int(lookback, "lookback") < 2:
            raise ValueError("lookback must be at least 2")
        _positive_int(periods_per_year, "periods_per_year")
        self.min_vol, self.max_vol, self.lookback = min_vol, max_vol, lookback
        self.periods_per_year = periods_per_year
        self.on_missing = _check_missing(on_missing)
        super().__init__(
            {
                "min_vol": min_vol,
                "max_vol": max_vol,
                "lookback": lookback,
                "periods_per_year": periods_per_year,
                "on_missing": on_missing,
            }
        )

    def volatility(self, symbol: str, env: FilterEnv) -> float | None:
        closes = env.history(symbol, self.lookback + 1, "close")
        if len(closes) < self.lookback + 1:
            return None
        rets = [math.log(float(b / a)) for a, b in zip(closes, closes[1:], strict=False)]
        mean = math.fsum(rets) / len(rets)
        var = math.fsum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        return math.sqrt(var * self.periods_per_year)

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        kept = []
        for symbol in symbols:
            vol = self.volatility(symbol, env)
            if vol is None:
                if self.on_missing == "keep":
                    kept.append(symbol)
                continue
            if self.min_vol is not None and vol < self.min_vol:
                continue
            if self.max_vol is not None and vol > self.max_vol:
                continue
            kept.append(symbol)
        return kept


class AgeFilter(Filter):
    """Keep symbols listed for at least ``min_days`` (and at most ``max_days``) calendar days.

    Age is ``day - Universe.first_listed(symbol)``; the day of listing has age 0.  Without a
    universe, or for a symbol the universe does not know, the date of its first bar is used
    (``from_bars=True``, the default) or the symbol is dropped (``from_bars=False``)."""

    kind = "AgeFilter"

    def __init__(
        self, min_days: int = 0, max_days: int | None = None, *, from_bars: bool = True
    ) -> None:
        if isinstance(min_days, bool) or not isinstance(min_days, int) or min_days < 0:
            raise ValueError("min_days must be a nonnegative integer")
        if max_days is not None and (
            isinstance(max_days, bool) or not isinstance(max_days, int) or max_days < min_days
        ):
            raise ValueError("max_days must be an integer >= min_days")
        self.min_days, self.max_days, self.from_bars = min_days, max_days, bool(from_bars)
        super().__init__({"min_days": min_days, "max_days": max_days, "from_bars": self.from_bars})

    def age(self, symbol: str, env: FilterEnv) -> int | None:
        first = None
        if env.universe is not None and env.universe.knows(symbol):
            first = env.universe.first_listed(symbol)
        if first is None and self.from_bars:
            first = env.first_bar_day(symbol)
        return None if first is None else (env.day - first).days

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        kept = []
        for symbol in symbols:
            age = self.age(symbol, env)
            if age is None or age < self.min_days:
                continue
            if self.max_days is not None and age > self.max_days:
                continue
            kept.append(symbol)
        return kept


class ShuffleFilter(Filter):
    """Seeded shuffle of the current list.  ``frequency="daily"`` reseeds with the date (a new
    order each day, reproducible), ``"fixed"`` uses the seed alone every day.  The input is sorted
    first, so the result depends only on the set of symbols, the seed and the date."""

    kind = "ShuffleFilter"

    def __init__(self, seed: int, *, frequency: str = "daily") -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if frequency not in ("daily", "fixed"):
            raise ValueError("frequency must be 'daily' or 'fixed'")
        self.seed, self.frequency = seed, frequency
        super().__init__({"seed": seed, "frequency": frequency})

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        key = f"{self.seed}:{env.day.isoformat()}" if self.frequency == "daily" else str(self.seed)
        rng = random.Random(key)
        out = sorted(symbols)
        rng.shuffle(out)
        return out


class LimitFilter(Filter):
    """Keep ``count`` symbols of the current order starting at ``offset``."""

    kind = "LimitFilter"

    def __init__(self, count: int, offset: int = 0) -> None:
        self.count = _positive_int(count, "count")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        self.offset = offset
        super().__init__({"count": count, "offset": offset})

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        return list(symbols[self.offset : self.offset + self.count])


class StatusFilter(Filter):
    """Drop symbols for which ``is_tradable(symbol, day)`` is false (halts, suspensions, warning or
    control lists from a data feed).  A callable is not serialisable, so ``config()`` records only
    ``label``; give distinct labels to distinct hooks so the chain fingerprint tells them apart."""

    kind = "StatusFilter"

    def __init__(self, is_tradable: Callable[[str, date], bool], *, label: str = "status") -> None:
        if not callable(is_tradable):
            raise ValueError("is_tradable must be callable")
        self._fn = is_tradable
        super().__init__({"label": label})

    @classmethod
    def from_halts(
        cls, halts: Mapping[str, Iterable[tuple[date, date | None]]], *, label: str = "halts"
    ) -> StatusFilter:
        """Drop a symbol on every date inside one of its ``[start, end)`` halt spells (``end``
        ``None`` = still halted)."""
        spells = {s: tuple(v) for s, v in halts.items()}

        def tradable(symbol: str, day: date) -> bool:
            return not any(a <= day and (b is None or day < b) for a, b in spells.get(symbol, ()))

        return cls(tradable, label=label)

    def select(self, symbols: Sequence[str], env: FilterEnv) -> list[str]:
        return [s for s in symbols if self._fn(s, env.day)]


_BUILTIN: dict[str, type[Filter]] = {
    cls.kind: cls
    for cls in (
        VolumeFilter,
        PriceFilter,
        SpreadFilter,
        VolatilityFilter,
        AgeFilter,
        ShuffleFilter,
        LimitFilter,
    )
}


def _is_filter(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Filter)


#: The ``universe_filters`` slot: every filter a spec can name by ``"method"``.
filters: Registry[type[Filter]] = Registry(
    "universe filter",
    "vietquant.universe_filters",
    _is_filter,
    "a vietquant.data.universe_filters.Filter subclass whose 'kind' is the registered name; it "
    "is built as cls(**params) from the other keys of the spec, passes its parameters to "
    "Filter.__init__ and implements select(symbols, env) -> list[str]",
    lambda: _BUILTIN,
    usage='UniverseFilterChain(data, [{"method": N, ...params}]); build_filter({"method": N})',
    name_pattern=r"[A-Za-z][A-Za-z0-9_]{0,47}",
)


def build_filter(spec: Mapping[str, Any] | Filter) -> Filter:
    """``{"method": "VolumeFilter", "top_n": 30}`` -> a filter (``StatusFilter`` needs code)."""
    if isinstance(spec, Filter):
        return spec
    if not isinstance(spec, Mapping) or "method" not in spec:
        raise ValueError("a filter spec is an object with a 'method' key")
    method = spec["method"]
    if not isinstance(method, str) or method not in filters.known():
        raise ValueError(f"unknown filter {method!r}; known: {filters.names()}")
    cls = filters.get(method)
    try:
        return cls(**{k: v for k, v in spec.items() if k != "method"})
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {spec['method']}: {exc}") from None


# ---------------------------------------------------------------------------- result


class FilteredUniverse:
    """Membership per evaluation date, in the order the chain produced.

    ``symbols(day)`` answers for an evaluated date; between evaluated dates the latest evaluation
    at or before ``day`` is in force (so a monthly schedule works), and before the first one the
    answer is empty."""

    def __init__(self, by_day: Mapping[date, tuple[str, ...]], spec: Sequence[Mapping[str, Any]]):
        self._days = tuple(sorted(by_day))
        self._by_day = {d: tuple(by_day[d]) for d in self._days}
        self.spec = tuple(dict(s) for s in spec)

    @property
    def days(self) -> tuple[date, ...]:
        return self._days

    def symbols(self, day: date) -> tuple[str, ...]:
        """The chain's output (ordered) in force on ``day``."""
        from bisect import bisect_right

        i = bisect_right(self._days, day) - 1
        return self._by_day[self._days[i]] if i >= 0 else ()

    def listed(self, day: date, market: str | None = None) -> tuple[str, ...]:
        if market is not None:
            raise ValueError("a FilteredUniverse has no market information; use to_universe()")
        return tuple(sorted(self.symbols(day)))

    def is_listed(self, symbol: str, day: date) -> bool:
        return symbol in self.symbols(day)

    def ever_members(self) -> tuple[str, ...]:
        return tuple(sorted({s for syms in self._by_day.values() for s in syms}))

    def to_universe(self, base: Universe | None = None, *, index: str = "filtered") -> Universe:
        """A :class:`Universe` whose ``index`` membership spells are the runs of consecutive
        evaluated dates in which a symbol was selected.  A spell ends at the next evaluated date;
        the last one ends the day after the last evaluated date.  Listings are copied from
        ``base`` (needed for ``is_listed`` and delisting handling in the engine)."""
        spells: list[Membership] = []
        for symbol in self.ever_members():
            start: date | None = None
            for day in self._days:
                present = symbol in self._by_day[day]
                if present and start is None:
                    start = day
                if not present and start is not None:
                    spells.append(Membership(index, symbol, start, day))
                    start = None
            if start is not None:
                spells.append(Membership(index, symbol, start, self._days[-1] + timedelta(days=1)))
        listings: list[Listing] = []
        if base is not None:
            for symbol in base.symbols:
                listings.extend(base.listings(symbol))
        return Universe(listings, spells)


# ---------------------------------------------------------------------------- chain


class UniverseFilterChain:
    """Base set + ordered filters, evaluated point in time.

    ``universe`` (with optional ``index`` and ``market``) supplies the base set as the symbols
    listed (or index members) on the date; otherwise ``symbols`` (default: every symbol in
    ``data``).  ``lag`` drops that many of the newest bars from every history read (use ``lag=1``
    to build a list at the open from the previous close).  ``tz`` is the venue time zone used to
    date bars; ``ticks`` maps symbols to ``MarketRules``/``Rulebook``/fixed tick and ``quotes``
    symbols to ``(ts_ns, bid, ask)`` rows for :class:`PriceFilter` and :class:`SpreadFilter`."""

    def __init__(
        self,
        data: MarketData,
        filters: Sequence[Filter | Mapping[str, Any]] = (),
        *,
        universe: Universe | None = None,
        index: str | None = None,
        market: str | None = None,
        symbols: Sequence[str] | None = None,
        lag: int = 0,
        tz: tzinfo = UTC,
        ticks: Mapping[str, MarketRules | Rulebook | Decimal] | None = None,
        quotes: Mapping[str, Sequence[Quote]] | None = None,
    ) -> None:
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
            raise ValueError("lag must be a nonnegative integer")
        if universe is None and (index is not None or market is not None):
            raise ValueError("index and market need a universe")
        if universe is not None and symbols is not None:
            raise ValueError("give a universe or symbols, not both")
        self.data = data
        self.filters = tuple(build_filter(f) for f in filters)
        self.universe, self.index, self.market = universe, index, market
        self.symbols = None if symbols is None else tuple(sorted(set(symbols)))
        self.lag, self.tz = lag, tz
        self._ticks, self._quotes = ticks, quotes

    def base(self, day: date) -> list[str]:
        if self.universe is not None:
            out = set(self.universe.listed(day, self.market))
            if self.index is not None:
                out &= set(self.universe.members(self.index, day))
            return sorted(out)
        return list(self.symbols if self.symbols is not None else self.data.symbols)

    def select(self, day: date) -> list[str]:
        """The filtered symbols for ``day``, in the order the last filter left them."""
        env = FilterEnv(
            day,
            self.data,
            universe=self.universe,
            lag=self.lag,
            tz=self.tz,
            ticks=self._ticks,
            quotes=self._quotes,
        )
        current = self.base(day)
        for step in self.filters:
            current = step.select(current, env)
            if not current:
                break
        return current

    def run(self, days: Iterable[date] | None = None) -> FilteredUniverse:
        """Evaluate every date in ``days`` (default: the dates of the data's timeline)."""
        if days is None:
            days = self.trading_days()
        return FilteredUniverse({d: tuple(self.select(d)) for d in sorted(set(days))}, self.spec())

    def trading_days(self) -> list[date]:
        """Distinct local dates of the data's timeline."""
        return sorted({from_ns(ts).astimezone(self.tz).date() for ts in self.data.timeline})

    def spec(self) -> list[dict[str, Any]]:
        """The full, JSON-safe description: base selection, lag and each filter's config."""
        base = {
            "method": "base",
            "index": self.index,
            "market": self.market,
            "symbols": None if self.symbols is None else list(self.symbols),
            "universe": self.universe is not None,
            "lag": self.lag,
            "tz": str(self.tz),
        }
        return [base, *(f.config() for f in self.filters)]

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of :meth:`spec` (record it with study results)."""
        text = json.dumps(self.spec(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode()).hexdigest()
