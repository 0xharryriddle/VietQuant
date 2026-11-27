"""Incremental (streaming) indicators with explicit warm-up, identical to the batch versions.

Each object consumes one bar at a time::

    ema = StreamEMA(20)
    for bar in bars:
        value = ema.update(bar)      # None until `warmup` bars have been seen
    ema.ready, ema.value, ema.warmup, ema.count
    ema.reset()                      # start over
    ema.warm_up(history)             # feed history without collecting outputs

A bar is a number (the close), a ``Mapping`` with ``high`` / ``low`` / ``close`` keys, an
object with those attributes (a :class:`vietquant.data.bars.Bar`) or, for the range-based
indicators, a ``(high, low, close)`` tuple.  Values equal those of
:mod:`vietquant.features.indicators` computed over the same prefix (tests compare every bar to
within float rounding), so a strategy can warm up from history, then update live without drift.

``warmup`` is the number of bars after which ``value`` is first fully defined (its batch
counterpart's first non-``None`` index plus one).  Indicators returning several series
(:class:`StreamMACD`, :class:`StreamBollinger`, :class:`StreamStochastic`) report a tuple whose
parts that are not yet defined are ``None``; ``ready`` means no part is ``None``.

:class:`StreamWindow` wraps any function of the last ``window`` values.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from vietquant.features.indicators import _rsi_value

__all__ = [
    "StreamADX",
    "StreamATR",
    "StreamBollinger",
    "StreamEMA",
    "StreamIndicator",
    "StreamMACD",
    "StreamRSI",
    "StreamSMA",
    "StreamStochastic",
    "StreamWindow",
]


def _field(bar: Any, name: str) -> float:
    if isinstance(bar, Mapping):
        return _number(bar[name])
    if hasattr(bar, name):
        return _number(getattr(bar, name))
    return _hlc(bar)[("high", "low", "close").index(name)]


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"bar value must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError("bar values must be finite")
    return number


def _close(bar: Any) -> float:
    if isinstance(bar, Mapping) or hasattr(bar, "close"):
        return _field(bar, "close")
    if isinstance(bar, Sequence) and not isinstance(bar, str):
        return _hlc(bar)[2]
    return _number(bar)


def _hlc(bar: Any) -> tuple[float, float, float]:
    if isinstance(bar, Mapping) or hasattr(bar, "close"):
        return _field(bar, "high"), _field(bar, "low"), _field(bar, "close")
    if isinstance(bar, Sequence) and not isinstance(bar, str) and len(bar) == 3:
        return _number(bar[0]), _number(bar[1]), _number(bar[2])
    raise ValueError(
        "bar must be a mapping/object with high, low, close or a (high, low, close) tuple"
    )


def _complete(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, tuple):
        return None not in value
    return True


class StreamIndicator:
    """Base class: ``update(bar)``, ``ready``, ``value``, ``warmup``, ``count``, ``reset()``."""

    warmup: int = 1

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget every bar seen."""
        self._count = 0
        self._value: Any = None
        self._reset_state()

    def _reset_state(self) -> None:
        raise NotImplementedError

    def _step(self, bar: Any) -> Any:
        raise NotImplementedError

    def update(self, bar: Any) -> Any:
        """Consume one bar and return the new value (``None`` while warming up)."""
        value = self._step(bar)
        self._count += 1
        self._value = value
        return value

    def warm_up(self, bars: Iterable[Any]) -> Any:
        """Feed ``bars`` (history) and return the last value."""
        for bar in bars:
            self.update(bar)
        return self._value

    @property
    def value(self) -> Any:
        """Latest output (``None`` until defined)."""
        return self._value

    @property
    def count(self) -> int:
        """Number of bars consumed since the last reset."""
        return self._count

    @property
    def ready(self) -> bool:
        """``True`` once the latest value is fully defined."""
        return _complete(self._value)


def _positive(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


class StreamSMA(StreamIndicator):
    """Simple moving average of the close over ``window`` bars (batch: ``sma``)."""

    def __init__(self, window: int) -> None:
        self.window = _positive(window, "window")
        self.warmup = window
        super().__init__()

    def _reset_state(self) -> None:
        self._buf: deque[float] = deque(maxlen=self.window)

    def _step(self, bar: Any) -> float | None:
        self._buf.append(_close(bar))
        return math.fsum(self._buf) / self.window if len(self._buf) == self.window else None


class StreamEMA(StreamIndicator):
    """EMA, ``alpha = 2 / (span + 1)``, SMA-seeded over the first ``span`` bars (batch: ``ema``)."""

    def __init__(self, span: int) -> None:
        self.span = _positive(span, "span")
        self.warmup = span
        super().__init__()

    def _reset_state(self) -> None:
        self._seed: list[float] = []
        self._prev: float | None = None

    def _step(self, bar: Any) -> float | None:
        return self._feed(_close(bar))

    def _feed(self, x: float) -> float | None:
        alpha = 2.0 / (self.span + 1.0)
        if self._prev is None:
            self._seed.append(x)
            if len(self._seed) < self.span:
                return None
            self._prev = math.fsum(self._seed) / self.span
            return self._prev
        self._prev = alpha * x + (1.0 - alpha) * self._prev
        return self._prev


class StreamRSI(StreamIndicator):
    """Wilder RSI of the close (batch: ``rsi``); first value after ``window + 1`` bars."""

    def __init__(self, window: int = 14) -> None:
        self.window = _positive(window, "window")
        self.warmup = window + 1
        super().__init__()

    def _reset_state(self) -> None:
        self._last: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._avg: tuple[float, float] | None = None

    def _step(self, bar: Any) -> float | None:
        x = _close(bar)
        last, self._last = self._last, x
        if last is None:
            return None
        change = x - last
        gain, loss = max(change, 0.0), max(-change, 0.0)
        w = self.window
        if self._avg is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < w:
                return None
            self._avg = (math.fsum(self._gains) / w, math.fsum(self._losses) / w)
        else:
            g, lo = self._avg
            self._avg = ((g * (w - 1) + gain) / w, (lo * (w - 1) + loss) / w)
        return _rsi_value(*self._avg)


class StreamATR(StreamIndicator):
    """Wilder ATR of ``(high, low, close)`` bars (batch: ``atr``)."""

    def __init__(self, window: int = 14) -> None:
        self.window = _positive(window, "window")
        self.warmup = window
        super().__init__()

    def _reset_state(self) -> None:
        self._prev_close: float | None = None
        self._trs: list[float] = []
        self._avg: float | None = None

    def _step(self, bar: Any) -> float | None:
        h, low, c = _hlc(bar)
        tr = h - low
        if self._prev_close is not None:
            tr = max(tr, abs(h - self._prev_close), abs(low - self._prev_close))
        self._prev_close = c
        w = self.window
        if self._avg is None:
            self._trs.append(tr)
            if len(self._trs) < w:
                return None
            self._avg = math.fsum(self._trs) / w
        else:
            self._avg = (self._avg * (w - 1) + tr) / w
        return self._avg


class StreamMACD(StreamIndicator):
    """MACD ``(line, signal, hist)`` of the close (batch: ``macd``)."""

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9) -> None:
        _positive(fast, "fast")
        _positive(slow, "slow")
        _positive(signal, "signal")
        if fast >= slow:
            raise ValueError("fast must be smaller than slow")
        self.fast, self.slow, self.signal = fast, slow, signal
        self.warmup = slow + signal - 1
        super().__init__()

    def _reset_state(self) -> None:
        self._f = StreamEMA(self.fast)
        self._s = StreamEMA(self.slow)
        self._g = StreamEMA(self.signal)

    def _step(self, bar: Any) -> tuple[float | None, float | None, float | None] | None:
        x = _close(bar)
        f, s = self._f._feed(x), self._s._feed(x)
        if f is None or s is None:
            return None
        line = f - s
        sig = self._g._feed(line)
        return line, sig, None if sig is None else line - sig


class StreamBollinger(StreamIndicator):
    """Bollinger ``(mid, upper, lower, pct_b)`` with population std (batch: ``bollinger``)."""

    def __init__(self, window: int = 20, num_std: float = 2.0) -> None:
        self.window = _positive(window, "window")
        if isinstance(num_std, bool) or not num_std > 0:
            raise ValueError("num_std must be positive")
        self.num_std = float(num_std)
        self.warmup = window
        super().__init__()

    def _reset_state(self) -> None:
        self._buf: deque[float] = deque(maxlen=self.window)

    def _step(self, bar: Any) -> tuple[float, float, float, float | None] | None:
        x = _close(bar)
        self._buf.append(x)
        if len(self._buf) < self.window:
            return None
        chunk = list(self._buf)
        mean = math.fsum(chunk) / self.window
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in chunk) / self.window)
        width = self.num_std * std
        pct_b = (x - (mean - width)) / (2.0 * width) if width > 0.0 else None
        return mean, mean + width, mean - width, pct_b


class StreamStochastic(StreamIndicator):
    """Stochastic ``(%K, %D)`` from ``(high, low, close)`` bars (batch: ``stochastic``)."""

    def __init__(self, k_window: int = 14, d_window: int = 3) -> None:
        self.k_window = _positive(k_window, "k_window")
        self.d_window = _positive(d_window, "d_window")
        self.warmup = k_window + d_window - 1
        super().__init__()

    def _reset_state(self) -> None:
        self._hl: deque[tuple[float, float]] = deque(maxlen=self.k_window)
        self._ks: deque[float | None] = deque(maxlen=self.d_window)

    def _step(self, bar: Any) -> tuple[float | None, float | None] | None:
        h, low, c = _hlc(bar)
        self._hl.append((h, low))
        k: float | None = None
        if len(self._hl) == self.k_window:
            hh = max(x for x, _ in self._hl)
            ll = min(y for _, y in self._hl)
            if hh > ll:
                k = 100.0 * (c - ll) / (hh - ll)
        self._ks.append(k)
        d: float | None = None
        if len(self._ks) == self.d_window and None not in self._ks:
            d = math.fsum(self._ks) / self.d_window
        if len(self._hl) < self.k_window:
            return None
        return k, d


class StreamADX(StreamIndicator):
    """Wilder ADX of ``(high, low, close)`` bars (batch: ``adx``); has ``plus_di``, ``minus_di``."""

    def __init__(self, window: int = 14) -> None:
        self.window = _positive(window, "window")
        self.warmup = 2 * window
        super().__init__()

    def _reset_state(self) -> None:
        self._prev: tuple[float, float, float] | None = None
        self._init: tuple[list[float], list[float], list[float]] = ([], [], [])
        self._sums: list[float] = []
        self._dx: list[float | None] = []
        self._adx: float | None = None
        self._i = -1
        self.plus_di: float | None = None
        self.minus_di: float | None = None

    def _step(self, bar: Any) -> float | None:
        h, low, c = _hlc(bar)
        self._i += 1
        i, w = self._i, self.window
        prev, self._prev = self._prev, (h, low, c)
        if prev is None:
            return None
        up, down = h - prev[0], prev[1] - low
        pdm = up if up > down and up > 0.0 else 0.0
        mdm = down if down > up and down > 0.0 else 0.0
        tr = max(h - low, abs(h - prev[2]), abs(low - prev[2]))
        if i < w:
            for lst, v in zip(self._init, (tr, pdm, mdm), strict=True):
                lst.append(v)
            return None
        if i == w:
            for lst, v in zip(self._init, (tr, pdm, mdm), strict=True):
                lst.append(v)
            self._sums = [sum(lst) for lst in self._init]
        else:
            self._sums = [s + (v - s / w) for s, v in zip(self._sums, (tr, pdm, mdm), strict=True)]
        s_tr, s_p, s_m = self._sums
        if s_tr <= 0.0:
            self.plus_di = self.minus_di = 0.0
            dx = None
        else:
            self.plus_di, self.minus_di = 100.0 * s_p / s_tr, 100.0 * s_m / s_tr
            total = self.plus_di + self.minus_di
            dx = 100.0 * abs(self.plus_di - self.minus_di) / total if total > 0.0 else 0.0
        self._dx.append(dx)
        if i == 2 * w - 1:
            seed = [v for v in self._dx if v is not None]
            self._adx = sum(seed) / len(seed) if seed else None
        elif i > 2 * w - 1 and self._adx is not None and dx is not None:
            self._adx = (self._adx * (w - 1) + dx) / w
        return self._adx if i >= 2 * w - 1 else None


class StreamWindow(StreamIndicator):
    """Apply ``func(values)`` to the last ``window`` values of ``field`` (default: close).

    ``func`` receives a list of floats, oldest first, and returns the indicator value; it is
    called only once ``window`` bars exist.  ``field`` is ``close``, ``high``, ``low``, or
    ``None`` to pass whole ``(high, low, close)`` tuples.
    """

    def __init__(
        self, func: Callable[[list[Any]], Any], window: int, field: str | None = "close"
    ) -> None:
        if not callable(func):
            raise ValueError("func must be callable")
        if field not in ("close", "high", "low", None):
            raise ValueError("field must be close, high, low or None")
        self.func, self.field = func, field
        self.window = _positive(window, "window")
        self.warmup = window
        super().__init__()

    @classmethod
    def from_batch(
        cls,
        batch: Callable[..., Sequence[Any]],
        window: int,
        field: str | None = "close",
        **params: Any,
    ) -> StreamWindow:
        """Wrap a batch indicator whose value depends only on the last ``window`` inputs.

        Valid for window-local indicators such as ``sma``, ``wma``, ``rolling_std``,
        ``rolling_zscore`` or ``momentum`` (not recursive ones like ``ema``): the batch function
        is run on the window and its last element returned.
        """
        return cls(lambda xs: batch(xs, window, **params)[-1], window, field)

    def _reset_state(self) -> None:
        self._buf: deque[Any] = deque(maxlen=self.window)

    def _step(self, bar: Any) -> Any:
        if self.field is None:
            self._buf.append(_hlc(bar))
        elif self.field == "close":
            self._buf.append(_close(bar))
        else:
            self._buf.append(_field(bar, self.field))
        return self.func(list(self._buf)) if len(self._buf) == self.window else None
