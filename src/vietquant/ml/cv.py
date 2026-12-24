"""Leakage-safe cross-validation for feature panels: purged K-fold, walk-forward and CPCV.

Both operate on the long panel of :func:`vietquant.features.compute_features` (``symbol, ts,
features..., fwd_ret_<h>``) and split on *time*, never on rows: all symbols at one timestamp
fall on the same side of every split.

Model (López de Prado, *Advances in Financial Machine Learning*, ch. 7): a sample taken at
timestamp ``t`` has a label that is only known after ``horizon`` bars of its own symbol, so its
*label window* runs from ``t`` to the close of that bar (timeline ordinals of the panel's
distinct timestamps; see :func:`sample_windows`).

* **Purging** removes every training sample whose label window overlaps a test sample's label
  window: samples before the test interval whose label reaches into it, and samples starting
  after it but no later than the last label end of the test interval (AFML snippet 7.1: a
  train label that starts inside a test label's span shares its returns).
* **Embargo** additionally removes the ``embargo`` timestamps after that last test label end
  (serial correlation leaks backwards through overlapping labels), and, for
  walk-forward, requires training labels to end ``embargo`` timestamps before the test starts.

* **Combinatorial purged CV** (:func:`combinatorial_purged`) cuts the timeline into ``N`` groups,
  tests every choice of ``k`` groups (``C(N, k)`` splits), and :func:`cpcv_paths` stitches the
  out-of-sample predictions into ``phi = C(N-1, k-1)`` complete backtest paths, so a strategy
  gets a *distribution* of out-of-sample results instead of one (:func:`cpcv_evaluate`).

Per-symbol ends: ``horizon`` bars of a symbol that misses timestamps other symbols trade (a
halted or suspended symbol) span more than ``horizon`` panel timestamps.  ``horizon=h`` therefore
reads the real end from the panel's ``label_end_<h>`` column (``compute_features`` adds it), on
a panel with such a symbol from a generic ``label_end`` column when there is no
``label_end_<h>``, and refuses that panel when it has neither; the ``label_end`` argument names
any column holding the time each label becomes known.  Cross-symbol label overlap is purged
because splits are by time.  Stdlib only.
"""

from __future__ import annotations

import itertools
import math
import re
import statistics
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TypeGuard

from vietquant.features.panel import _GENERIC_LABEL_END, _symbol_gap
from vietquant.tables import Table

_LABEL_END_H = re.compile(r"label_end_\d+")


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


def _end_column(panel: Table, horizon: object) -> str | None:
    """``"label_end_<horizon>"`` when the panel has that column, else ``None``.

    :func:`~vietquant.features.compute_features` adds ``label_end_<h>``, the close time of the
    bar ``h`` bars of the row's own symbol later, next to each ``fwd_ret_<h>`` label.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        return None
    name = f"label_end_{horizon}"
    return name if name in panel else None


def _timeline(panel: Table, ts_col: str) -> tuple[tuple[datetime, ...], tuple[int, ...]]:
    """Sorted distinct timestamps of the panel and each row's ordinal among them."""
    if ts_col not in panel:
        raise ValueError(f"panel is missing column {ts_col!r}")
    ts = panel[ts_col]
    if any(not isinstance(t, datetime) for t in ts):
        raise ValueError(f"column {ts_col!r} must hold datetimes without gaps (None)")
    stamps = tuple(sorted(set(ts)))  # type: ignore[type-var]
    return stamps, tuple(bisect_left(stamps, t) for t in ts)  # type: ignore[type-var,return-value]


def _end_ordinal(
    column: str, i: int, moment: object, stamps: tuple[datetime, ...], ts: Sequence[object]
) -> int:
    """Ordinal of the first timestamp at or after the time ``moment`` of row ``i``."""
    if not isinstance(moment, datetime):
        hint = "; drop the rows without a label" if moment is None else ""
        raise ValueError(f"{column!r} must hold datetimes (row {i} is {moment!r}){hint}")
    if moment < ts[i]:  # type: ignore[operator]
        raise ValueError(f"{column!r} precedes the row's timestamp at row {i}")
    return bisect_left(stamps, moment)


def _horizon_windows(
    panel: Table,
    horizon: int,
    *,
    column: str | None = None,
    labels: Sequence[object] | None = None,
    label: str = "",
    ts_col: str = "ts",
) -> SampleWindows:
    """Windows of labels that end ``horizon`` bars of each row's own symbol later.

    The real end is read from ``column`` (default: the panel's ``label_end_<horizon>``), with
    ``horizon`` timestamps as a floor.  Without such a column a window counts ``horizon`` panel
    timestamps, which is exact only when no symbol misses a timestamp between its first and
    last rows; when one does, the generic ``label_end`` column is read instead, and without it
    the call raises.  A ``None`` end ends ``horizon`` timestamps after the start only where that
    cannot cut a label short: the row has no label (by ``labels`` when given, else because a
    ``label_end_<h>`` column is ``None`` exactly where its ``fwd_ret_<h>`` is), or no symbol has
    a gap.  Any other ``None`` raises, since the row's label window is unknown.
    """
    stamps, start = _timeline(panel, ts_col)
    _count(horizon, "horizon", 0)
    found: list[tuple[object, int] | None] = []

    def gap() -> tuple[object, int] | None:
        if not found:
            sparse = horizon and "symbol" in panel
            found.append(_symbol_gap(panel["symbol"], start) if sparse else None)
        return found[0]

    def where(missing: tuple[object, int]) -> str:
        return (
            f"symbol {missing[0]!r} has no row at {stamps[missing[1]]} between its first and "
            "last rows"
        )

    column = column or _end_column(panel, horizon)
    if column is None:
        missing = gap()
        if missing is None:
            return SampleWindows(stamps, start, tuple(s + horizon for s in start))
        if _GENERIC_LABEL_END not in panel:
            raise ValueError(
                f"{where(missing)}, so horizon={horizon} panel timestamps cut its labels short; "
                "pass label_end, or keep a label_end_<h> column (compute_features adds them) or "
                "a label_end column"
            )
        column = _GENERIC_LABEL_END
    if column not in panel:
        raise ValueError(f"panel is missing column {column!r}")
    contract = labels is None and _LABEL_END_H.fullmatch(column) is not None
    who = "may have a label but has" if labels is None else f"has a {label!r} label but"
    ts = panel[ts_col]
    ends = []
    for i, moment in enumerate(panel[column]):
        if moment is None:
            unlabelled = contract if labels is None else not _finite_number(labels[i])
            missing = None if unlabelled else gap()
            if missing is not None:
                raise ValueError(
                    f"row {i} {who} no {column!r}, and {where(missing)}, so its label window "
                    "is unknown; drop the rows without a label"
                )
            ends.append(start[i] + horizon)
            continue
        end = _end_ordinal(column, i, moment, stamps, ts)
        ends.append(max(end, start[i] + horizon))
    return SampleWindows(stamps, start, tuple(ends))


def sample_windows(
    panel: Table, *, horizon: int | None, label_end: str | None = None, ts_col: str = "ts"
) -> SampleWindows:
    """Label windows for every panel row.

    * ``label_end`` names a column holding the time each row's label becomes known (a
      triple-barrier ``t1``, say): the window ends at the first panel timestamp at or after it.
      Every row needs a datetime, and ``horizon`` is not used.
    * ``horizon`` alone, on a panel with the ``label_end_<horizon>`` column that
      :func:`~vietquant.features.compute_features` adds: the window ends at that column's time
      (the close ``horizon`` bars of the row's own symbol later), and at least ``horizon``
      timestamps after its start; a row without a label (``None``) ends ``horizon`` timestamps
      after its start.  Without the column, a window ends ``horizon`` panel timestamps after its
      start, which is ``horizon`` bars of the row's own symbol only when that symbol has a row
      at every panel timestamp between its first and last rows.  On a panel where a symbol
      misses one (a halted or suspended symbol, a missing bar), a generic ``label_end`` column
      is read as above, except that a ``None`` in it raises (it cannot tell a row without a
      label from a missing end); with neither column the call raises ``ValueError``, since the
      labels would be cut short and under-purged.  Other columns (``t1``, a ``label_end_<k>``
      of another horizon) are never used.  ``horizon=0`` (no label window) is never refused.
    """
    if label_end is None and horizon is not None:
        return _horizon_windows(panel, horizon, ts_col=ts_col)
    stamps, start = _timeline(panel, ts_col)
    if label_end is None:
        raise ValueError("horizon is required (or pass label_end)")
    if label_end not in panel:
        raise ValueError(f"panel is missing column {label_end!r}")
    ts = panel[ts_col]
    ends = tuple(
        _end_ordinal(label_end, i, moment, stamps, ts) for i, moment in enumerate(panel[label_end])
    )
    return SampleWindows(stamps, start, ends)


def _rows_by_ordinal(windows: SampleWindows) -> dict[int, list[int]]:
    rows: dict[int, list[int]] = {}
    for i, s in enumerate(windows.start):
        rows.setdefault(s, []).append(i)
    return rows


def _test_span(windows: SampleWindows, a: int, b: int, test: Sequence[int]) -> tuple[int, int, int]:
    """``(a, b, last label end)`` of a test interval ``[a, b]`` holding the rows ``test``."""
    return a, b, max([b, *(windows.end[i] for i in test)])


def _exclusion(s: int, e: int, spans: Sequence[tuple[int, int, int]], embargo: int) -> int:
    """``0`` keep, ``1`` purged, ``2`` embargoed for a non-test row with window ``[s, e]``.

    Per test interval ``(a, b, end)``: purged when the label reaches into it from before
    (``s < a <= e``) or the row starts after it no later than the interval's last label end
    (``b < s <= end``); embargoed when it starts within ``embargo`` timestamps after that end.
    """
    embargoed = False
    for a, b, end in spans:
        if s < a:
            if e >= a:
                return 1
        elif s > b:
            if s <= end:
                return 1
            if s <= end + embargo:
                embargoed = True
    return 2 if embargoed else 0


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
    overlap the label window of any test row (rows before the block whose label reaches into it;
    rows after it that start no later than the last label end of the block) and that do not
    start within ``embargo`` timestamps after that last label end.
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
        for ordinal in range(a, b + 1):
            test.extend(by_start.get(ordinal, ()))
        spans = [_test_span(windows, a, b, test)]
        for ordinal in sorted(by_start):
            if a <= ordinal <= b:
                continue
            for i in by_start[ordinal]:
                reason = _exclusion(ordinal, windows.end[i], spans, embargo)
                if reason == 0:
                    train.append(i)
                elif reason == 1:
                    purged += 1
                else:
                    embargoed += 1
        splits.append(Split(fold, tuple(train), tuple(test), a, b, purged, embargoed))
        a = b + 1
    return splits


def walk_forward_splits(
    panel: Table | SampleWindows,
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
    ``panel`` may also be precomputed :class:`SampleWindows` (``horizon`` and ``label_end`` are
    then ignored).
    """
    _count(min_train, "min_train", 1)
    _count(test_size, "test_size", 1)
    _count(embargo, "embargo", 0)
    if train_size is not None:
        _count(train_size, "train_size", 1)
    if isinstance(panel, SampleWindows):
        windows = panel
    else:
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


# --------------------------------------------------------------------------- combinatorial CV


@dataclass(frozen=True, slots=True)
class CombinatorialSplit(Split):
    """A :class:`Split` whose test set is a union of ``groups`` (indices of the timeline groups).

    ``fold`` is the index of the combination in lexicographic order of ``groups``;
    ``test_start`` / ``test_end`` span the first to the last test group (the groups themselves
    need not be adjacent).
    """

    groups: tuple[int, ...] = ()


def group_bounds(n_timestamps: int, n_groups: int) -> list[tuple[int, int]]:
    """Inclusive ordinal bounds of ``n_groups`` contiguous, near-equal timeline groups.

    The first ``n_timestamps % n_groups`` groups hold one extra timestamp (as in
    :func:`purged_kfold`).
    """
    _count(n_groups, "n_groups", 2)
    _count(n_timestamps, "n_timestamps", n_groups)
    size, extra = divmod(n_timestamps, n_groups)
    bounds, a = [], 0
    for g in range(n_groups):
        b = a + size + (1 if g < extra else 0) - 1
        bounds.append((a, b))
        a = b + 1
    return bounds


def _windows_from(
    source: Table | SampleWindows | int,
    horizon: int | None,
    label_end: str | None,
    ts_col: str,
) -> SampleWindows:
    if isinstance(source, SampleWindows):
        return source
    if isinstance(source, Table):
        return sample_windows(source, horizon=horizon, label_end=label_end, ts_col=ts_col)
    if isinstance(source, int) and not isinstance(source, bool):
        _count(source, "n_samples", 1)
        if horizon is None:
            raise ValueError("horizon is required when the source is a sample count")
        _count(horizon, "horizon", 0)
        epoch = datetime(1970, 1, 1)
        stamps = tuple(epoch + timedelta(days=i) for i in range(source))
        start = tuple(range(source))
        return SampleWindows(stamps, start, tuple(s + horizon for s in start))
    raise TypeError("source must be a Table, SampleWindows or a sample count (int)")


def _check_groups(n_groups: int, n_test_groups: int) -> None:
    _count(n_groups, "n_groups", 2)
    _count(n_test_groups, "n_test_groups", 1)
    if n_test_groups >= n_groups:
        raise ValueError(f"n_test_groups={n_test_groups} must be below n_groups={n_groups}")


def combinatorial_purged(
    source: Table | SampleWindows | int,
    n_groups: int,
    n_test_groups: int,
    *,
    horizon: int | None = None,
    embargo: int = 0,
    label_end: str | None = None,
    ts_col: str = "ts",
) -> Iterator[CombinatorialSplit]:
    """Combinatorial purged cross-validation (López de Prado, AFML ch. 12).

    ``source`` is the panel (a :class:`Table`), precomputed :class:`SampleWindows`, or a plain
    sample count (one sample per timestamp; ``horizon`` required).  The timeline is cut into
    ``n_groups`` contiguous groups (:func:`group_bounds`) and one split is yielded for every
    choice of ``n_test_groups`` groups as the test set: ``C(n_groups, n_test_groups)`` splits in
    lexicographic order.  A training row is dropped when its label window overlaps the label
    window of a test row (*purged*: it reaches into a test group from before, or starts after a
    test group no later than that group's last label end) or when it starts within ``embargo``
    timestamps after that last label end (*embargoed*); nothing else is dropped.  Each group is
    tested in ``C(n_groups-1, n_test_groups-1)`` splits.
    """
    _check_groups(n_groups, n_test_groups)
    _count(embargo, "embargo", 0)
    windows = _windows_from(source, horizon, label_end, ts_col)
    n = len(windows.stamps)
    if n < n_groups:
        raise ValueError(f"{n} timestamps cannot form n_groups={n_groups} groups")
    bounds = group_bounds(n, n_groups)
    group_of = [0] * n
    for g, (a, b) in enumerate(bounds):
        for o in range(a, b + 1):
            group_of[o] = g
    start, end = windows.start, windows.end
    last_end = [b for _, b in bounds]  # per group: last label end among its samples
    for i, s in enumerate(start):
        g = group_of[s]
        last_end[g] = max(last_end[g], end[i])
    for fold, combo in enumerate(itertools.combinations(range(n_groups), n_test_groups)):
        chosen = set(combo)
        spans = [(*bounds[g], last_end[g]) for g in combo]
        train, test, purged, embargoed = [], [], 0, 0
        for i, s in enumerate(start):
            if group_of[s] in chosen:
                test.append(i)
                continue
            reason = _exclusion(s, end[i], spans, embargo)
            if reason == 0:
                train.append(i)
            elif reason == 1:
                purged += 1
            else:
                embargoed += 1
        yield CombinatorialSplit(
            fold,
            tuple(train),
            tuple(test),
            spans[0][0],
            spans[-1][1],
            purged,
            embargoed,
            combo,
        )


def cpcv_paths(n_groups: int, n_test_groups: int) -> list[list[tuple[int, int]]]:
    """The ``phi = C(n_groups-1, n_test_groups-1)`` backtest paths of CPCV.

    Splits are indexed as :func:`combinatorial_purged` yields them.  Path ``p`` is a list of
    ``n_groups`` pairs ``(split_index, group)``, one per group in timeline order: group ``g`` is
    taken from the ``p``-th split (in index order) that tests ``g``.  Every (split, group) test
    pair is used by exactly one path, so each path covers the whole timeline once with
    out-of-sample predictions.
    """
    _check_groups(n_groups, n_test_groups)
    holders: list[list[int]] = [[] for _ in range(n_groups)]
    for index, combo in enumerate(itertools.combinations(range(n_groups), n_test_groups)):
        for g in combo:
            holders[g].append(index)
    phi = math.comb(n_groups - 1, n_test_groups - 1)
    return [[(holders[g][p], g) for g in range(n_groups)] for p in range(phi)]


FitPredict = Callable[[Sequence[int], Sequence[int]], Sequence[float | None]]
PathMetric = Callable[[Sequence[int], Sequence[float | None]], float]


@dataclass(frozen=True, slots=True)
class CPCVPath:
    """One stitched out-of-sample path: panel ``rows`` in time order and their predictions."""

    index: int
    assignment: tuple[tuple[int, int], ...]
    rows: tuple[int, ...]
    predictions: tuple[float | None, ...]
    metric: float


@dataclass(frozen=True, slots=True)
class CPCVResult:
    """Distribution of out-of-sample metrics over the CPCV paths.

    ``metrics`` has one value per path (feed it to the deflated Sharpe ratio, or stack the
    per-path metrics of several candidates into a matrix for PBO).
    """

    n_groups: int
    n_test_groups: int
    n_splits: int
    paths: tuple[CPCVPath, ...]
    metrics: tuple[float, ...]
    mean: float
    std: float

    def to_dict(self) -> dict[str, object]:
        return {
            "n_groups": self.n_groups,
            "n_test_groups": self.n_test_groups,
            "n_splits": self.n_splits,
            "n_paths": len(self.paths),
            "metrics": list(self.metrics),
            "mean": self.mean,
            "std": self.std,
        }


def cpcv_evaluate(
    source: Table | SampleWindows | int,
    fit_predict: FitPredict,
    metric: PathMetric,
    *,
    n_groups: int,
    n_test_groups: int,
    horizon: int | None = None,
    embargo: int = 0,
    label_end: str | None = None,
    ts_col: str = "ts",
) -> CPCVResult:
    """Run every CPCV split once and score each of the ``phi`` stitched paths.

    ``fit_predict(train_rows, test_rows)`` fits on the training rows and returns one prediction
    per test row (``None`` where no prediction is possible); see :func:`model_fit_predict`.
    ``metric(rows, predictions)`` scores a complete path (rows in time order) and returns a
    float, for example the Sharpe ratio of a strategy trading the predictions.
    """
    windows = _windows_from(source, horizon, label_end, ts_col)
    splits = list(
        combinatorial_purged(
            windows, n_groups, n_test_groups, embargo=embargo, label_end=None, ts_col=ts_col
        )
    )
    bounds = group_bounds(len(windows.stamps), n_groups)
    predictions: list[dict[int, float | None]] = []
    for sp in splits:
        out = fit_predict(sp.train, sp.test)
        if len(out) != len(sp.test):
            raise ValueError(
                f"fit_predict returned {len(out)} predictions for {len(sp.test)} test rows"
            )
        predictions.append(dict(zip(sp.test, out, strict=True)))
    rows_of_group: list[dict[int, list[int]]] = []
    for sp in splits:
        by_group: dict[int, list[int]] = {g: [] for g in sp.groups}
        for i in sp.test:
            for g in sp.groups:
                if bounds[g][0] <= windows.start[i] <= bounds[g][1]:
                    by_group[g].append(i)
                    break
        rows_of_group.append(by_group)
    paths = []
    for p, assignment in enumerate(cpcv_paths(n_groups, n_test_groups)):
        rows: list[int] = []
        preds: list[float | None] = []
        for split_index, g in assignment:
            for i in sorted(rows_of_group[split_index][g], key=lambda r: (windows.start[r], r)):
                rows.append(i)
                preds.append(predictions[split_index][i])
        value = float(metric(rows, preds))
        paths.append(CPCVPath(p, tuple(assignment), tuple(rows), tuple(preds), value))
    metrics = tuple(path.metric for path in paths)
    std = statistics.stdev(metrics) if len(metrics) > 1 else 0.0
    return CPCVResult(
        n_groups, n_test_groups, len(splits), tuple(paths), metrics, statistics.fmean(metrics), std
    )


def _numpy() -> object:
    from importlib import import_module

    try:
        return import_module("numpy")
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        from vietquant.distribution import extra_install_command

        raise ModuleNotFoundError(
            f"numpy is required for model_fit_predict; {extra_install_command('ml')}",
            name="numpy",
        ) from None


def _finite_number(v: object) -> TypeGuard[float]:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def model_fit_predict(
    panel: Table, features: Sequence[str], label: str, factory: Callable[[], object]
) -> FitPredict:
    """Build a :class:`FitPredict` that fits ``factory()`` on panel rows (needs ``[ml]``).

    Training rows with a missing or non-finite feature or label are skipped; test rows with a
    missing feature get ``None``.  A fresh model is built for every call.
    """
    np = _numpy()
    for name in (*features, label):
        if name not in panel:
            raise ValueError(f"panel is missing column {name!r}")
    cols = [panel[f] for f in features]
    y = panel[label]

    def usable_x(i: int) -> bool:
        return all(_finite_number(c[i]) for c in cols)

    def run(train: Sequence[int], test: Sequence[int]) -> list[float | None]:
        rows = [i for i in train if usable_x(i) and _finite_number(y[i])]
        if not rows:
            raise ValueError("no usable training rows")
        model = factory()
        model.fit(  # type: ignore[attr-defined]
            np.array([[c[i] for c in cols] for i in rows], dtype=float),  # type: ignore[attr-defined]
            np.array([y[i] for i in rows], dtype=float),  # type: ignore[attr-defined]
        )
        ok = [i for i in test if usable_x(i)]
        pred = {}
        if ok:
            out = model.predict(  # type: ignore[attr-defined]
                np.array([[c[i] for c in cols] for i in ok], dtype=float)  # type: ignore[attr-defined]
            )
            pred = dict(zip(ok, (float(v) for v in out), strict=True))
        return [pred.get(i) for i in test]

    return run
