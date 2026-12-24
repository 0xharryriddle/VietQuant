"""Dense price panels (time x symbol) and causal rolling statistics.

A :class:`Panel` holds float64 ``open`` and ``close`` matrices on one shared timeline; every
symbol must have a bar at every timestamp (the vectorised engine has no missing-data model, so
ragged input is rejected rather than filled).  Rolling statistics use only observations up to
and including bar ``t`` and are ``NaN`` until a full window exists.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.analytics import Annualization, resolve_periods_per_year, warn_annualization
from vietquant.data.bars import MarketData
from vietquant.fast._np import np

_CHUNK_ELEMENTS = 8_000_000  # bound on the (rows x symbols x window) temporary of a rolling op


def _matrix(values: Any, name: str) -> Any:
    array = np.array(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < 2:
        raise ValueError(f"{name} must be a (T, N) array with T >= 2")
    if not np.all(np.isfinite(array)) or not np.all(array > 0):
        raise ValueError(f"{name} must be finite and positive")
    return array


@dataclass(frozen=True, slots=True, eq=False)
class Panel:
    """``open``/``close`` matrices of shape ``(T, N)`` with symbol names and close timestamps."""

    symbols: tuple[str, ...]
    ts_ns: Any
    open: Any
    close: Any
    high: Any = None
    low: Any = None
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False)
    _has_market_time: bool = field(default=True, repr=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.open.shape != self.close.shape:
            raise ValueError("open and close must have the same shape")
        if (self.high is None) != (self.low is None):
            raise ValueError("high and low must be given together")
        if self.high is not None:
            if self.high.shape != self.close.shape or self.low.shape != self.close.shape:
                raise ValueError("high and low must have the shape of close")
            if np.any(self.low > self.high):
                raise ValueError("low must not exceed high")
        t, n = self.close.shape
        if len(self.symbols) != n or len(set(self.symbols)) != n:
            raise ValueError("symbols must be unique and match the number of columns")
        if self.ts_ns.shape != (t,) or np.any(np.diff(self.ts_ns) <= 0):
            raise ValueError("ts_ns must be strictly increasing with one entry per row")

    @classmethod
    def from_arrays(
        cls,
        open: Any,
        close: Any,
        symbols: Sequence[str] | None = None,
        ts_ns: Any = None,
        high: Any = None,
        low: Any = None,
    ) -> Panel:
        """Build from ``(T, N)`` (or ``(T,)``) open/close arrays; names default to ``S0..``.

        Optional ``high``/``low`` let the engine clamp slipped fills into the bar's range,
        as the event engine does."""
        o, c = _matrix(open, "open"), _matrix(close, "close")
        names = tuple(symbols) if symbols is not None else tuple(f"S{i}" for i in range(c.shape[1]))
        stamps = np.arange(c.shape[0], dtype=np.int64) if ts_ns is None else np.asarray(ts_ns)
        extra = (None, None) if high is None else (_matrix(high, "high"), _matrix(low, "low"))
        return cls(names, stamps.astype(np.int64), o, c, *extra, _has_market_time=ts_ns is not None)

    def _uses_row_numbers(self) -> bool:
        """Reject implicit indices and their explicit zero-based round-trip through arrays."""
        return not self._has_market_time or (
            self.ts_ns[0] == 0 and self.ts_ns[-1] == len(self.ts_ns) - 1
        )

    def periods_per_year(self, given: int | None = None) -> int:
        """``given`` when set (it must be a positive integer), else the periods per year of the
        close timestamps (:func:`vietquant.analytics.resolve_periods_per_year`: 52 for weekly
        bars, 12 for monthly, 252 for daily, the bars present in a day times 252 or 365 for
        intraday).  A panel does not say whether its bars are real, so daily bars on every day
        of the week get 252 too, with :data:`~vietquant.analytics.SEVEN_DAY_WARNING` as a
        :class:`UserWarning`: pass 365 for a market that trades every day, 252 for calendar-day
        synthetic bars.  A panel stamped with row numbers has no market time and gets 252."""
        return warn_annualization(self._annualization(given))

    def _annualization(self, given: int | None) -> Annualization:
        """:meth:`periods_per_year` with its warning, for callers that emit it themselves."""
        if isinstance(given, bool) or (given is not None and given < 1):
            raise ValueError("periods_per_year must be a positive integer")
        stamps = [] if self._uses_row_numbers() else self.ts_ns.tolist()
        return resolve_periods_per_year(stamps, given)

    @classmethod
    def from_market_data(cls, data: MarketData) -> Panel:
        """Convert exact-Decimal bars; every symbol must have a bar at every timestamp."""
        timeline = data.timeline
        names = ("open", "high", "low", "close")
        columns: dict[str, list[list[float]]] = {name: [] for name in names}
        for symbol in data.symbols:
            stamps, opens = data.series(symbol, "open")
            if len(stamps) != len(timeline) or tuple(stamps) != timeline:
                raise ValueError(
                    f"{symbol} lacks bars at some timestamps; the fast engine needs a full panel"
                )
            columns["open"].append([float(x) for x in opens])
            for name in ("high", "low", "close"):
                columns[name].append([float(x) for x in data.series(symbol, name)[1]])
        return cls.from_arrays(
            np.array(columns["open"]).T,
            np.array(columns["close"]).T,
            data.symbols,
            np.array(timeline, dtype=np.int64),
            np.array(columns["high"]).T,
            np.array(columns["low"]).T,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.close.shape  # type: ignore[no-any-return]

    def select(self, symbols: Sequence[str] | None) -> Any:
        """Column mask (bool, length N) of ``symbols``; ``None`` selects everything."""
        if symbols is None:
            return np.ones(len(self.symbols), dtype=bool)
        unknown = sorted(set(symbols) - set(self.symbols))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("symbols must be nonempty and unique")
        return np.array([s in set(symbols) for s in self.symbols])

    def cached(self, key: Any, build: Callable[[], Any]) -> Any:
        """Memoise a derived array (rolling statistics are reused across a parameter sweep)."""
        try:
            return self._cache[key]
        except KeyError:
            value = self._cache[key] = build()
            value.setflags(write=False)
            return value


def as_panel(prices: Panel | MarketData | Mapping[str, Any]) -> Panel:
    """Accept a :class:`Panel`, :class:`MarketData` or ``{"open": .., "close": ..}`` arrays."""
    if isinstance(prices, Panel):
        return prices
    if isinstance(prices, MarketData):
        return Panel.from_market_data(prices)
    if isinstance(prices, Mapping):
        allowed = {"open", "close", "high", "low", "symbols", "ts_ns"}
        if not {"open", "close"} <= set(prices) <= allowed:
            raise ValueError(f"prices mapping needs open and close, optionally {sorted(allowed)}")
        return Panel.from_arrays(
            prices["open"],
            prices["close"],
            prices.get("symbols"),
            prices.get("ts_ns"),
            prices.get("high"),
            prices.get("low"),
        )
    raise TypeError("prices must be a Panel, MarketData or a mapping with open/close arrays")


# --------------------------------------------------------------------------- rolling statistics


def rolling_mean(x: Any, window: int) -> Any:
    """Trailing mean over ``window`` rows (``NaN`` before the first full window)."""
    out = np.full(x.shape, np.nan)
    csum = np.cumsum(x, axis=0)
    out[window - 1 :] = csum[window - 1 :] / window
    out[window:] = (csum[window:] - csum[:-window]) / window
    return out


def rolling_var(x: Any, window: int) -> Any:
    """Trailing sample variance (``ddof=1``) via centred sliding windows, chunked in time.

    A window of identical values has variance exactly ``0`` (the rounding of its float mean
    would otherwise leave noise of about ``1e-34``, which a z-score turns into a spurious
    ``|z| ~ 1`` on halted or flat prices; the event strategies compute it exactly)."""
    t, n = x.shape
    out = np.full(x.shape, np.nan)
    if t < window:
        return out
    view = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)  # (T-w+1, N, w)
    rows = max(1, _CHUNK_ELEMENTS // max(1, n * window))
    for lo in range(0, view.shape[0], rows):
        chunk = view[lo : lo + rows]
        var = chunk.var(axis=2, ddof=1)
        var[chunk.max(axis=2) == chunk.min(axis=2)] = 0.0
        out[window - 1 + lo : window - 1 + lo + chunk.shape[0]] = var
    return out


def zscore(close: Any, window: int) -> Any:
    """``(close - mean) / std`` over the trailing window; ``NaN`` where the std is not positive."""
    mean = rolling_mean(close, window)
    var = rolling_var(close, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(var > 0, (close - mean) / np.sqrt(var), np.nan)
