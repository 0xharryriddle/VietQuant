"""Audit: purging follows AFML 7.1 -- no train label window may overlap any test label window.

The halted-symbol tests use an oracle written here, without ``vietquant.ml.cv``: a row's label
span runs from its own day to the day ``H`` bars of its own symbol later, and a training row
leaks when its span overlaps a test row's span.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.ml.cv import (
    SampleWindows,
    Split,
    combinatorial_purged,
    purged_kfold,
    sample_windows,
    walk_forward_splits,
)
from vietquant.tables import Table

START = datetime(2024, 1, 1, tzinfo=UTC)
H = 5
DAYS = 120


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


# ------------------------------------------------------------------ halted and suspended symbols


def _halted_days() -> dict[str, list[int]]:
    """Trading days per symbol: A trades every day, B is halted 5 days in every 10, C is
    suspended on days 40-69, D lists on day 20 and delists after day 89."""
    return {
        "A": list(range(DAYS)),
        "B": [d for d in range(DAYS) if (d // 5) % 2 == 0],
        "C": [d for d in range(DAYS) if not 40 <= d < 70],
        "D": list(range(20, 90)),
    }


def _symbol_panel(
    days: dict[str, list[int]],
    *,
    end: str | None = f"label_end_{H}",
    span: int = H,
    labelled_only: bool = False,
) -> tuple[Table, list[tuple[int, int] | None]]:
    """A ``compute_features``-shaped panel (rows by symbol then day, every bar) with the time of
    the close ``span`` own bars later in column ``end`` (none when ``end`` is ``None``), and
    each row's oracle span ``(day, that close's day)``, ``None`` where the symbol has no such
    bar.  ``labelled_only`` drops those unlabelled tails."""
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], f"fwd_ret_{H}": [], "end": []}
    spans: list[tuple[int, int] | None] = []
    for symbol, own in days.items():
        for i, day in enumerate(own):
            close = own[i + span] if i + span < len(own) else None
            if close is None and labelled_only:
                continue
            cols["symbol"].append(symbol)
            cols["ts"].append(START + timedelta(days=day))
            cols[f"fwd_ret_{H}"].append(None if close is None else 0.01)
            cols["end"].append(None if close is None else START + timedelta(days=close))
            spans.append(None if close is None else (day, close))
    ends = cols.pop("end")
    if end is not None:
        cols[end] = ends
    return Table(cols), spans


def _horizon_only_windows(panel: Table) -> SampleWindows:
    """The rule before per-symbol ends: every label ends H panel timestamps after its row."""
    stamps = tuple(sorted(set(panel["ts"])))  # type: ignore[type-var]
    ordinal = {t: k for k, t in enumerate(stamps)}
    start = tuple(ordinal[t] for t in panel["ts"])
    return SampleWindows(stamps, start, tuple(s + H for s in start))  # type: ignore[arg-type]


def _leaks(split: Split, spans: list[tuple[int, int] | None]) -> tuple[int, int]:
    """Training rows whose span overlaps a test row's span: ``(starting before that test row,
    starting after it)``.  Rows without a label have no span and cannot leak."""
    test = [spans[j] for j in split.test if spans[j] is not None]
    before = after = 0
    for i in split.train:
        if spans[i] is None:
            continue
        s, e = spans[i]  # type: ignore[misc]
        hit = [sj for sj, ej in test if s <= ej and sj <= e]  # type: ignore[misc]
        before += any(s < sj for sj in hit)
        after += any(s > sj for sj in hit)
    return before, after


def test_halted_symbols_are_purged_to_their_own_label_end_in_both_directions() -> None:
    panel, spans = _symbol_panel(_halted_days())
    old = list(combinatorial_purged(_horizon_only_windows(panel), 6, 2))
    # counting panel timestamps leaks both ways here, so the assertions below can fail
    assert sum(_leaks(sp, spans)[0] for sp in old) > 0
    assert sum(_leaks(sp, spans)[1] for sp in old) > 0
    new = list(combinatorial_purged(panel, 6, 2, horizon=H))
    for sp, before in zip(new, old, strict=True):
        assert _leaks(sp, spans) == (0, 0), sp.groups
        assert sp.test == before.test
        assert set(sp.train) <= set(before.train)  # rows are only purged, never added
        assert len(sp.train) + len(sp.test) + sp.purged + sp.embargoed == len(panel)
    for embargo in (0, 2):
        for sp in purged_kfold(panel, 6, horizon=H, embargo=embargo):
            assert sp.train and _leaks(sp, spans) == (0, 0), sp.fold


def test_generic_label_end_purges_the_reviewers_halted_probe() -> None:
    """R09-02's probe: A trades every day, B is halted 5 days in every 10, H=5, 200 days, only
    rows with a known end, kept in a generic ``label_end`` column.  The reviewer measured
    1,100 / 1,025 training rows with 30 / 25 leaking under ``horizon=5`` and 1,070 / 1,000 with
    none under ``label_end=``; ``horizon=5`` now reads the column and matches the latter."""
    days = {"A": list(range(200)), "B": [d for d in range(200) if (d // 5) % 2 == 0]}
    panel, spans = _symbol_panel(days, end="label_end", labelled_only=True)
    old = list(walk_forward_splits(_horizon_only_windows(panel), min_train=100, test_size=20))
    assert sum(len(s.train) for s in old) == 1025
    assert sum(_leaks(s, spans)[0] for s in old) == 25
    folds = purged_kfold(panel, 5, horizon=H)
    walk = list(walk_forward_splits(panel, min_train=100, test_size=20, horizon=H))
    assert sum(len(s.train) for s in folds) == 1070
    assert sum(len(s.train) for s in walk) == 1000
    named = purged_kfold(panel, 5, label_end="label_end")
    assert [s.train for s in folds] == [s.train for s in named]
    for sp in (*folds, *walk, *combinatorial_purged(panel, 6, 2, horizon=H)):
        assert _leaks(sp, spans) == (0, 0)


def test_generic_label_end_fails_closed_and_other_columns_are_never_read() -> None:
    days = _halted_days()
    unknown, _ = _symbol_panel(days, end="label_end")  # unlabelled tails: end None
    with pytest.raises(ValueError, match="may have a label but has no 'label_end'"):
        purged_kfold(unknown, 5, horizon=H)
    for name in ("t1", f"label_end_{H + 1}"):  # not this horizon's label end
        other, _ = _symbol_panel(days, end=name, labelled_only=True)
        with pytest.raises(ValueError, match="'B' has no row at"):
            purged_kfold(other, 5, horizon=H)
    # without a halt the horizon rule stands, even next to a generic column that ends later
    dense = {"A": list(range(DAYS)), "B": list(range(DAYS))}
    longer, _ = _symbol_panel(dense, end="label_end", span=2 * H, labelled_only=True)
    bare, _ = _symbol_panel(dense, end=None, span=2 * H, labelled_only=True)
    assert [s.train for s in purged_kfold(longer, 5, horizon=H)] == [
        s.train for s in purged_kfold(bare, 5, horizon=H)
    ]


@pytest.mark.parametrize("embargo", [0, 3])
def test_walk_forward_with_halted_symbols_trains_only_on_labels_known_before_the_block(
    embargo: int,
) -> None:
    panel, spans = _symbol_panel(_halted_days())
    blocks = {"min_train": 30, "test_size": 15, "embargo": embargo}
    old = list(walk_forward_splits(_horizon_only_windows(panel), **blocks))
    assert sum(sum(_leaks(sp, spans)) for sp in old) > 0
    new = list(walk_forward_splits(panel, horizon=H, **blocks))
    assert len(new) == len(old)
    days = [(t - START).days for t in panel["ts"]]  # type: ignore[operator]
    for sp, before in zip(new, old, strict=True):
        opens = min(days[j] for j in sp.test)  # A trades every day: ordinal == day
        assert all(days[i] < opens for i in sp.train)  # no row from the test block or later
        for i in sp.train:
            if spans[i] is not None:
                assert spans[i][1] < opens - embargo  # type: ignore[index]
        assert _leaks(sp, spans) == (0, 0)
        assert sp.test == before.test and set(sp.train) <= set(before.train)


def test_panel_where_every_symbol_trades_between_its_first_and_last_day_is_unchanged() -> None:
    days = {"A": list(range(DAYS)), "B": list(range(DAYS)), "D": list(range(20, 90))}
    with_end, spans = _symbol_panel(days)
    without, _ = _symbol_panel(days, end=None)

    def key(splits: Iterable[Split]) -> list[tuple[object, ...]]:
        return [(s.train, s.test, s.purged, s.embargoed) for s in splits]

    for embargo in (0, 2):
        kf = purged_kfold(with_end, 5, horizon=H, embargo=embargo)
        assert key(kf) == key(purged_kfold(without, 5, horizon=H, embargo=embargo))
        blocks = {"min_train": 30, "test_size": 15, "horizon": H, "embargo": embargo}
        wf = list(walk_forward_splits(with_end, **blocks))
        assert key(wf) == key(walk_forward_splits(without, **blocks))
        cp = list(combinatorial_purged(with_end, 6, 2, horizon=H, embargo=embargo))
        assert key(cp) == key(combinatorial_purged(without, 6, 2, horizon=H, embargo=embargo))
        assert all(_leaks(sp, spans) == (0, 0) for sp in (*kf, *wf, *cp))


def test_horizon_only_purge_refuses_a_halted_symbol_without_label_ends() -> None:
    panel, _ = _symbol_panel(_halted_days(), end=None)
    with pytest.raises(ValueError, match="'B' has no row at"):
        purged_kfold(panel, 5, horizon=H)
    with pytest.raises(ValueError, match="no row at"):
        list(walk_forward_splits(panel, min_train=30, test_size=15, horizon=H))
    with pytest.raises(ValueError, match="no row at"):
        list(combinatorial_purged(panel, 6, 2, horizon=H))
    # horizon=0 has no label window to cut short; a named label_end column is used as given
    windows = sample_windows(panel, horizon=0)
    assert windows.end == windows.start
    ended, spans = _symbol_panel(_halted_days())
    labelled = [i for i, span in enumerate(spans) if span is not None]
    only = Table({c: [ended[c][i] for i in labelled] for c in ended.columns})
    for sp in purged_kfold(only, 6, label_end=f"label_end_{H}"):
        assert _leaks(sp, [spans[i] for i in labelled]) == (0, 0)
