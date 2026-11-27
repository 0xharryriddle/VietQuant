"""Intrabar detail (freqtrade ``timeframe_detail``): finer bars for the order-resolution path.

Strategies still run on the main bars.  When finer bars are supplied for a symbol, an order that
is eligible in a main bar is resolved by walking that main bar's finer bars in time order, so
the order of fills inside the bar (which of a stop and a take-profit came first, whether a limit
was reached before the stop) comes from data instead of a path assumption.  The result stays
causal: a strategy only sees completed main bars, and a main bar's finer bars are exactly the
ones that closed inside it.

:class:`IntrabarData` holds the finer bars and produces the *steps* of a main bar: one mapping
``symbol -> bar`` per distinct finer timestamp.  Symbols without finer bars appear once, in the
first step, with their main bar.  With a single finer bar equal to the main bar the steps are
``[main]`` and the run equals the one without detail.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal

from vietquant.core.domain import Bar


class IntrabarData:
    """Finer bars per symbol, indexed by close timestamp."""

    __slots__ = ("_bars", "_ts")

    def __init__(self, bars: Iterable[Bar]) -> None:
        grouped: dict[str, list[Bar]] = {}
        for bar in bars:
            grouped.setdefault(bar.symbol, []).append(bar)
        if not grouped:
            raise ValueError("detail bars must not be empty")
        self._bars: dict[str, tuple[Bar, ...]] = {}
        for symbol, series in sorted(grouped.items()):
            series.sort(key=lambda b: b.ts_ns)
            if any(a.ts_ns == b.ts_ns for a, b in zip(series, series[1:], strict=False)):
                raise ValueError(f"duplicate detail timestamp for {symbol}")
            self._bars[symbol] = tuple(series)
        self._ts = {s: [b.ts_ns for b in bars] for s, bars in self._bars.items()}

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self._bars)

    def window(self, symbol: str, start_ns: int | None, end_ns: int) -> tuple[Bar, ...]:
        """Finer bars of ``symbol`` closing in ``(start_ns, end_ns]`` (``start_ns=None``: from the
        beginning); empty for a symbol without detail."""
        ts = self._ts.get(symbol)
        if ts is None:
            return ()
        lo = 0 if start_ns is None else bisect_right(ts, start_ns)
        return self._bars[symbol][lo : bisect_right(ts, end_ns)]

    def steps(
        self, main: Mapping[str, Bar], previous: Callable[[str], int | None]
    ) -> list[dict[str, Bar]]:
        """The steps of one main bar.  ``main`` maps each symbol that has a main bar now to
        that bar; ``previous(symbol)`` is the close timestamp of the symbol's preceding main bar
        (``None`` if there is none)."""
        plain: dict[str, Bar] = {}
        by_ts: dict[int, dict[str, Bar]] = {}
        for symbol, bar in main.items():
            window = self.window(symbol, previous(symbol), bar.ts_ns)
            if not window:
                plain[symbol] = bar
                continue
            for sub in window:
                by_ts.setdefault(sub.ts_ns, {})[symbol] = sub
        if not by_ts:
            return [plain]
        steps = [by_ts[ts] for ts in sorted(by_ts)]
        steps[0] = {**plain, **steps[0]}
        return steps

    def validate(self, coarse: Iterable[Bar], *, tolerance: Decimal = Decimal(0)) -> list[str]:
        """Disagreements between the main bars and the finer bars inside them: open of the first
        and close of the last finer bar, the high / low extremes and the summed volume.  Main
        bars of a symbol without detail are skipped; a main bar without finer bars is not an
        error.  ``tolerance`` is a relative allowance on every comparison."""
        by_symbol: dict[str, list[Bar]] = {}
        for bar in coarse:
            by_symbol.setdefault(bar.symbol, []).append(bar)
        problems: list[str] = []
        for symbol, bars in by_symbol.items():
            if symbol not in self._bars:
                continue
            bars.sort(key=lambda b: b.ts_ns)
            previous: int | None = None
            for bar in bars:
                window = self.window(symbol, previous, bar.ts_ns)
                previous = bar.ts_ns
                if not window:
                    continue
                checks = (
                    ("open", bar.open, window[0].open),
                    ("close", bar.close, window[-1].close),
                    ("high", bar.high, max(b.high for b in window)),
                    ("low", bar.low, min(b.low for b in window)),
                    ("volume", bar.volume, sum((b.volume for b in window), Decimal(0))),
                )
                for name, want, got in checks:
                    if abs(want - got) > tolerance * abs(want):
                        problems.append(
                            f"{symbol} {bar.ts_ns}: {name} {want} but detail bars give {got}"
                        )
        return problems
