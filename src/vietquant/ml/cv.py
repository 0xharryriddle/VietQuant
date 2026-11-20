"""Leakage-safe cross-validation for feature panels: purged K-fold and walk-forward.

Both operate on the long panel of :func:`vietquant.features.compute_features` (``symbol, ts,
features..., fwd_ret_<h>``) and split on *time*, never on rows: all symbols at one timestamp
fall on the same side of every split.

Model (López de Prado, *Advances in Financial Machine Learning*, ch. 7): a sample taken at
timestamp ``t`` has a label that is only known after ``t + horizon`` bars, so its *label
window* is ``[t, t + horizon]`` (timeline ordinals of the panel's distinct timestamps).

* **Purging** removes every training sample whose label window overlaps the test interval.
* **Embargo** additionally removes the ``embargo`` timestamps right after a K-fold test
  interval (serial correlation leaks backwards through overlapping labels), and, for
  walk-forward, requires training labels to end ``embargo`` timestamps before the test starts.

Limits: ordinals come from the panel's own distinct timestamps, so a timestamp missing for
*every* symbol shortens real label windows; pass ``label_end`` (a column holding the time each
label becomes known) to override the ``horizon`` rule exactly.  Cross-symbol label overlap is
purged because splits are by time.  Stdlib only.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

from vietquant.tables import Table


@dataclass(frozen=True, slots=True)
class SampleWindows:
    """Per-row label windows on the panel timeline.

    ``stamps`` are the sorted distinct timestamps; ``start[i]`` / ``end[i]`` are the ordinals of
    row ``i``'s timestamp and of the first timestamp at which its label is known.
    """

    stamps: tuple[datetime, ...]
    start: tuple[int, ...]
    end: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Split:
    """One train/test split as row indices into the panel.

    ``test_start`` / ``test_end`` are inclusive timeline ordinals of the test interval;
    ``purged`` and ``embargoed`` count the rows removed from training for label overlap and for
    the embargo.
    """

    fold: int
    train: tuple[int, ...]
    test: tuple[int, ...]
    test_start: int
    test_end: int
    purged: int
    embargoed: int


def _count(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def sample_windows(
    panel: Table, *, horizon: int | None, label_end: str | None = None, ts_col: str = "ts"
) -> SampleWindows:
    """Label windows for every panel row (``horizon`` bars, or the ``label_end`` column)."""
    if ts_col not in panel:
        raise ValueError(f"panel is missing column {ts_col!r}")
    ts = panel[ts_col]
    if any(not isinstance(t, datetime) for t in ts):
        raise ValueError(f"column {ts_col!r} must hold datetimes without gaps (None)")
    stamps = tuple(sorted(set(ts)))  # type: ignore[type-var]
    start = tuple(bisect_left(stamps, t) for t in ts)  # type: ignore[type-var]
    if label_end is not None:
        if label_end not in panel:
            raise ValueError(f"panel is missing column {label_end!r}")
        ends = []
        for i, moment in enumerate(panel[label_end]):
            if not isinstance(moment, datetime):
                raise ValueError(f"{label_end!r} must hold datetimes (row {i} is {moment!r})")
            if moment < ts[i]:  # type: ignore[operator]
                raise ValueError(f"{label_end!r} precedes {ts_col!r} at row {i}")
            ends.append(bisect_left(stamps, moment))
        return SampleWindows(stamps, start, tuple(ends))
    if horizon is None:
        raise ValueError("horizon is required (or pass label_end)")
    _count(horizon, "horizon", 0)
    return SampleWindows(stamps, start, tuple(s + horizon for s in start))


def _rows_by_ordinal(windows: SampleWindows) -> dict[int, list[int]]:
    rows: dict[int, list[int]] = {}
    for i, s in enumerate(windows.start):
        rows.setdefault(s, []).append(i)
    return rows


def purged_kfold(
    panel: Table,
    n_splits: int = 5,
    *,
    horizon: int | None = None,
    embargo: int = 0,
    label_end: str | None = None,
    ts_col: str = "ts",
) -> list[Split]:
    """Contiguous time-block K-fold with purging and embargo.

    The distinct timestamps are cut into ``n_splits`` contiguous blocks; each block in turn is
    the test set.  Training rows are all rows outside the block whose label window does not
    touch the block and that do not start within ``embargo`` timestamps after it (rows *before*
    the block are purged only when their label reaches into it; rows after it only need the
    embargo, as their labels lie even further in the future).
    """
    _count(n_splits, "n_splits", 2)
    _count(embargo, "embargo", 0)
    windows = sample_windows(panel, horizon=horizon, label_end=label_end, ts_col=ts_col)
    n = len(windows.stamps)
    if n < n_splits:
        raise ValueError(f"{n} timestamps cannot form n_splits={n_splits} blocks")
    by_start = _rows_by_ordinal(windows)
    size, extra = divmod(n, n_splits)
    splits, a = [], 0
    for fold in range(n_splits):
        b = a + size + (1 if fold < extra else 0) - 1
        train, test, purged, embargoed = [], [], 0, 0
        for ordinal in sorted(by_start):
            for i in by_start[ordinal]:
                if a <= ordinal <= b:
                    test.append(i)
                elif ordinal < a:
                    if windows.end[i] >= a:
                        purged += 1
                    else:
                        train.append(i)
                elif ordinal <= b + embargo:
                    embargoed += 1
                else:
                    train.append(i)
        splits.append(Split(fold, tuple(train), tuple(test), a, b, purged, embargoed))
        a = b + 1
    return splits


def walk_forward_splits(
    panel: Table,
    *,
    min_train: int,
    test_size: int,
    horizon: int | None = None,
    embargo: int = 0,
    train_size: int | None = None,
    label_end: str | None = None,
    ts_col: str = "ts",
) -> Iterator[Split]:
    """Expanding (or rolling) walk-forward splits with purging and embargo.

    The first test block starts at timeline ordinal ``min_train`` and each following block is the
    next ``test_size`` timestamps (the last may be shorter).  Training rows must have their label
    known ``embargo`` timestamps before the block starts (``end < test_start - embargo``), which
    with ``embargo = 0`` is exactly the purge rule; with ``train_size`` only rows whose timestamp
    lies in the last ``train_size`` timestamps before the block are used (rolling window).
    """
    _count(min_train, "min_train", 1)
    _count(test_size, "test_size", 1)
    _count(embargo, "embargo", 0)
    if train_size is not None:
        _count(train_size, "train_size", 1)
    windows = sample_windows(panel, horizon=horizon, label_end=label_end, ts_col=ts_col)
    n = len(windows.stamps)
    if min_train >= n:
        raise ValueError(f"min_train={min_train} leaves no test timestamps out of {n}")
    by_start = _rows_by_ordinal(windows)
    fold, a = 0, min_train
    while a < n:
        b = min(a + test_size, n) - 1
        lo = 0 if train_size is None else max(0, a - train_size)
        train, test, purged = [], [], 0
        for ordinal in sorted(by_start):
            if ordinal > b:
                break
            for i in by_start[ordinal]:
                if ordinal >= a:
                    test.append(i)
                elif ordinal >= lo:
                    if windows.end[i] < a - embargo:
                        train.append(i)
                    else:
                        purged += 1
        yield Split(fold, tuple(train), tuple(test), a, b, purged, 0)
        fold += 1
        a = b + 1
