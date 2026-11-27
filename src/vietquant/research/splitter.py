"""Walk-forward window generators over a timeline (stdlib only).

A :class:`Splitter` turns a bar count or a list of ``ts_ns`` timestamps into
:class:`Fold` objects: half-open index ranges ``train=(lo, hi)`` and ``test=(lo, hi)`` into
the timeline.  Windows only ever move forward in time: every train bar precedes every test
bar, so a parameter chosen on ``train`` is applied to data it has not seen.

* :meth:`Splitter.rolling` -- fixed-length train window sliding forward by ``step`` bars
  (``anchored=True`` keeps the start fixed, i.e. expanding).
* :meth:`Splitter.expanding` -- train window growing from ``initial`` bars.
* :meth:`Splitter.calendar` -- windows of whole calendar periods (week, month, quarter, year,
  UTC dates), so folds follow the calendar instead of a bar count.

Leakage guards.  ``purge`` drops the last ``purge`` bars of every train window (use the label
horizon when targets look ahead); ``embargo`` leaves ``embargo`` bars between the nominal end
of the train window and the start of the test window.  Both create a gap, never overlap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

__all__ = ["Fold", "Splitter", "SplitterError"]

_FREQS = ("week", "month", "quarter", "year")


class SplitterError(ValueError):
    """Invalid window specification or a timeline too short for it."""


@dataclass(frozen=True, slots=True)
class Fold:
    """One split: half-open index windows into the timeline (``train`` ends before ``test``)."""

    index: int
    train: tuple[int, int]
    test: tuple[int, int]

    @property
    def warm(self) -> tuple[int, int]:
        """Window from the train start to the test end: a strategy run over it is warmed up on
        the train bars and its test-bar returns are out of sample."""
        return (self.train[0], self.test[1])


def _count(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SplitterError(f"{name} must be an integer >= {minimum}")
    return value


def _period_key(ts_ns: int, freq: str) -> tuple[int, int]:
    day = datetime.fromtimestamp(ts_ns // 1_000_000_000, UTC)
    if freq == "year":
        return (day.year, 0)
    if freq == "quarter":
        return (day.year, (day.month - 1) // 3)
    if freq == "month":
        return (day.year, day.month)
    iso = day.isocalendar()
    return (iso.year, iso.week)


class Splitter:
    """Build with :meth:`rolling`, :meth:`expanding` or :meth:`calendar`; call :meth:`split`."""

    def __init__(
        self,
        *,
        kind: str,
        train: int,
        test: int,
        step: int,
        purge: int = 0,
        embargo: int = 0,
        anchored: bool = False,
        freq: str | None = None,
    ) -> None:
        self.kind, self.train, self.test, self.step = kind, train, test, step
        self.purge, self.embargo, self.anchored, self.freq = purge, embargo, anchored, freq
        if purge >= train:
            raise SplitterError("purge must be smaller than the train window")

    def __repr__(self) -> str:
        return (
            f"Splitter({self.kind}, train={self.train}, test={self.test}, step={self.step}, "
            f"purge={self.purge}, embargo={self.embargo}, anchored={self.anchored})"
        )

    @classmethod
    def rolling(
        cls,
        train: int,
        test: int,
        step: int | None = None,
        *,
        purge: int = 0,
        embargo: int = 0,
        anchored: bool = False,
    ) -> Splitter:
        """``train`` bars of fitting then ``test`` bars out of sample, advancing by ``step``
        bars (default ``test``, so test windows tile the timeline without overlap)."""
        _count("train", train, 2)
        _count("test", test, 2)
        step = test if step is None else _count("step", step, 1)
        return cls(
            kind="rolling",
            train=train,
            test=test,
            step=step,
            purge=_count("purge", purge, 0),
            embargo=_count("embargo", embargo, 0),
            anchored=anchored,
        )

    @classmethod
    def expanding(
        cls,
        initial: int,
        test: int,
        step: int | None = None,
        *,
        purge: int = 0,
        embargo: int = 0,
    ) -> Splitter:
        """Anchored walk-forward: the train window starts at bar 0 and grows by ``step``."""
        return cls.rolling(initial, test, step, purge=purge, embargo=embargo, anchored=True)

    @classmethod
    def calendar(
        cls,
        freq: str = "year",
        train_periods: int = 3,
        test_periods: int = 1,
        step_periods: int | None = None,
        *,
        purge: int = 0,
        embargo: int = 0,
        anchored: bool = False,
    ) -> Splitter:
        """Windows made of whole ``freq`` periods (``"week" | "month" | "quarter" | "year"``)
        counted on the UTC dates of the timeline; sizes are in periods (``purge``/``embargo`` in
        bars).  ``step_periods`` defaults to ``test_periods``."""
        if freq not in _FREQS:
            raise SplitterError(f"freq must be one of {_FREQS}")
        _count("train_periods", train_periods, 1)
        _count("test_periods", test_periods, 1)
        step = test_periods if step_periods is None else _count("step_periods", step_periods, 1)
        splitter = cls.__new__(cls)
        splitter.kind, splitter.freq = "calendar", freq
        splitter.train, splitter.test, splitter.step = train_periods, test_periods, step
        splitter.purge = _count("purge", purge, 0)
        splitter.embargo = _count("embargo", embargo, 0)
        splitter.anchored = anchored
        return splitter

    def split(self, timeline: Sequence[int] | int) -> tuple[Fold, ...]:
        """Folds over ``n`` bars or the given increasing ``ts_ns`` timeline.

        Raises :class:`SplitterError` when not even one fold fits."""
        if self.kind == "calendar":
            if isinstance(timeline, int):
                raise SplitterError("calendar splits need the timestamps, not a bar count")
            folds = self._calendar(timeline)
        else:
            n = timeline if isinstance(timeline, int) else len(timeline)
            folds = self._bars(n)
        if not folds:
            raise SplitterError("the timeline is too short for even one fold")
        return tuple(folds)

    def _fold(self, i: int, a: int, b: int, c: int, d: int) -> Fold | None:
        """Nominal train ``[a, b)``, test ``[c, d)``; purge trims the train end."""
        train_hi = b - self.purge
        if train_hi - a < 2 or d - c < 2:
            return None
        return Fold(i, (a, train_hi), (c, d))

    def _bars(self, n: int) -> list[Fold]:
        out: list[Fold] = []
        a = 0
        while True:
            b = a + self.train
            c = b + self.embargo
            d = c + self.test
            if d > n:
                break
            fold = self._fold(len(out), 0 if self.anchored else a, b, c, d)
            if fold is not None:
                out.append(fold)
            a += self.step
        return out

    def _calendar(self, timeline: Sequence[int]) -> list[Fold]:
        starts: list[int] = []  # first bar index of every calendar period
        previous = None
        for i, ts in enumerate(timeline):
            key = _period_key(ts, self.freq or "year")
            if key != previous:
                starts.append(i)
                previous = key
        starts.append(len(timeline))
        n_periods = len(starts) - 1
        out: list[Fold] = []
        p = 0
        while p + self.train + self.test <= n_periods:
            a = 0 if self.anchored else starts[p]
            b = starts[p + self.train]
            c = b + self.embargo
            d = starts[p + self.train + self.test]
            if c < d:
                fold = self._fold(len(out), a, b, c, d)
                if fold is not None:
                    out.append(fold)
            p += self.step
        return out
