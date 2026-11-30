"""Audit: purging follows AFML 7.1 -- no train label window may overlap any test label window."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from vietquant.ml.cv import (
    combinatorial_purged,
    purged_kfold,
    sample_windows,
    walk_forward_splits,
)
from vietquant.tables import Table

START = datetime(2024, 1, 1, tzinfo=UTC)


def _panel(n: int, label_days: list[int] | None = None) -> Table:
    ts = [START + timedelta(days=i) for i in range(n)]
    cols: dict[str, list[object]] = {"ts": ts}
    if label_days is not None:
        cols["label_end"] = [t + timedelta(days=d) for t, d in zip(ts, label_days, strict=True)]
    return Table(cols)


def _overlaps(w, i: int, j: int) -> bool:
    return not (w.end[i] < w.start[j] or w.end[j] < w.start[i])


@pytest.mark.parametrize("embargo", [0, 2])
def test_purged_kfold_train_labels_never_overlap_test_labels(embargo: int) -> None:
    panel = _panel(60)
    w = sample_windows(panel, horizon=5)
    for sp in purged_kfold(panel, 4, horizon=5, embargo=embargo):
        assert sp.train and sp.test
        for i in sp.train:
            assert not any(_overlaps(w, i, j) for j in sp.test), (sp.fold, i)
        # after the block nothing starts before (last test label end + embargo)
        last = max(w.end[j] for j in sp.test)
        later = [w.start[i] for i in sp.train if w.start[i] > sp.test_end]
        assert all(s > last + embargo for s in later)
        assert len(sp.train) + len(sp.test) + sp.purged + sp.embargoed == 60


def test_purged_kfold_variable_label_end_is_purged_exactly() -> None:
    days = [1 + (i * 7) % 9 for i in range(80)]  # label spans of 1..9 bars
    panel = _panel(80, days)
    w = sample_windows(panel, horizon=None, label_end="label_end")
    for sp in purged_kfold(panel, 5, label_end="label_end"):
        for i in sp.train:
            assert not any(_overlaps(w, i, j) for j in sp.test)
        # nothing is dropped needlessly: every excluded row overlaps a test label
        excluded = set(range(80)) - set(sp.train) - set(sp.test)
        assert all(any(_overlaps(w, i, j) for j in sp.test) for i in excluded)


@pytest.mark.parametrize(("n_groups", "k", "embargo"), [(6, 2, 0), (6, 3, 2), (5, 1, 1)])
def test_cpcv_train_labels_never_overlap_test_labels(n_groups: int, k: int, embargo: int) -> None:
    panel = _panel(90)
    w = sample_windows(panel, horizon=4)
    for sp in combinatorial_purged(panel, n_groups, k, horizon=4, embargo=embargo):
        for i in sp.train:
            assert not any(_overlaps(w, i, j) for j in sp.test)
        excluded = set(range(90)) - set(sp.train) - set(sp.test)
        assert len(excluded) == sp.purged + sp.embargoed


def test_walk_forward_train_labels_end_before_test_starts() -> None:
    panel = _panel(60)
    w = sample_windows(panel, horizon=5)
    for sp in walk_forward_splits(panel, min_train=20, test_size=10, horizon=5, embargo=2):
        first_test = min(w.start[j] for j in sp.test)
        assert all(w.end[i] < first_test - 2 for i in sp.train)
