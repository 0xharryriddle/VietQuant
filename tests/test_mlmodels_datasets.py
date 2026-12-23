"""TSDataset: window equality, no cross-symbol windows, gaps and purged boundaries."""

from __future__ import annotations

from datetime import timedelta

import pytest
from mlmodels_support import START, H, make_panel

from vietquant.ml import TSDataset, fit_predict_walk_forward, model_factory, walk_forward_splits
from vietquant.tables import Table

np = pytest.importorskip("numpy")
LABEL = f"fwd_ret_{H}"
T = 5


def _gappy_panel() -> Table:
    """Three symbols, S1 misses timestamps 10 and 25, S2's x2 is NaN at timestamp 40."""
    panel = make_panel(n=60, symbols=3)
    rows = list(panel.rows())
    keep = []
    for r in rows:
        day = (r["ts"] - START).days  # type: ignore[operator]
        if r["symbol"] == "S1" and day in (10, 25):
            continue
        if r["symbol"] == "S2" and day == 40:
            r = {**r, "x2": float("nan")}
        keep.append(r)
    return Table.from_rows(keep, list(panel.columns))


def test_windows_match_brute_force_and_never_cross_symbols_or_gaps() -> None:
    panel = _gappy_panel()
    ds = TSDataset(panel, ["x1", "x2"], LABEL, step_len=T)
    day = {i: (panel["ts"][i] - START).days for i in range(len(panel))}  # type: ignore[operator]
    present = {(panel["symbol"][i], day[i]): i for i in range(len(panel))}
    expected = set()
    for symbol, d in present:
        span = [present.get((symbol, d - k)) for k in range(T - 1, -1, -1)]
        if None in span:
            continue
        if any(not np.isfinite(panel["x2"][j]) for j in span):  # type: ignore[arg-type]
            continue
        expected.add(tuple(span))
    assert {ds.window(k) for k in range(len(ds))} == expected
    assert len(ds) == len(expected)
    X = ds.X
    assert X.shape == (len(ds), T, 2)
    for k in range(len(ds)):
        rows = ds.window(k)
        assert len({panel["symbol"][i] for i in rows}) == 1  # one symbol per window
        days = [day[i] for i in rows]
        assert days == list(range(days[0], days[0] + T))  # consecutive bars, oldest first
        assert X[k].tolist() == [[panel["x1"][i], panel["x2"][i]] for i in rows]  # window equality
        assert ds.y[k] == panel[LABEL][rows[-1]]
        assert ds.ts[k] == panel["ts"][rows[-1]]
    # the gap at S1/day 10 removes the windows that end on days 10..14 for that symbol
    s1_ends = {day[ds.window(k)[-1]] for k in range(len(ds)) if ds.symbols[k] == "S1"}
    assert not s1_ends & {10, 11, 12, 13, 14} and not s1_ends & {25, 26, 27, 28, 29}
    # and the NaN feature drops S2's windows that contain day 40
    s2_ends = {day[ds.window(k)[-1]] for k in range(len(ds)) if ds.symbols[k] == "S2"}
    assert not s2_ends & set(range(40, 40 + T))
    keep_nan = TSDataset(panel, ["x1", "x2"], LABEL, step_len=T, drop_nonfinite=False)
    assert len(keep_nan) > len(ds)


def test_restrict_keeps_only_windows_inside_the_allowed_rows_of_a_purged_split() -> None:
    panel = make_panel(n=80, symbols=3)
    ds = TSDataset(panel, ["x1", "x2"], LABEL, step_len=T)
    split = next(walk_forward_splits(panel, min_train=40, test_size=20, horizon=H, embargo=2))
    train = ds.restrict(split.train)
    allowed = set(split.train)
    assert 0 < len(train) < len(ds)
    for k in range(len(train)):
        assert allowed.issuperset(train.window(k))
    # nothing from the purged tail or the test block is in any training window
    test_rows = set(split.test)
    assert all(not test_rows & set(train.window(k)) for k in range(len(train)))
    # every window fully inside the split is kept (nothing dropped needlessly)
    assert len(train) == sum(1 for k in range(len(ds)) if allowed.issuperset(ds.window(k)))


def test_flat_panel_reshapes_to_windows_and_feeds_the_walk_forward() -> None:
    pytest.importorskip("sklearn")  # the ridge model below
    panel = make_panel(n=90, symbols=2)
    ds = TSDataset(panel, ["x1", "x2"], LABEL, step_len=3)
    flat = ds.to_flat_panel()
    names = ds.flat_features
    assert names == ["x1@2", "x2@2", "x1@1", "x2@1", "x1@0", "x2@0"]
    matrix = np.array([flat[n] for n in names]).T
    assert np.array_equal(matrix.reshape(len(ds), 3, 2), ds.X)
    assert list(flat["ts"]) == ds.ts and list(flat[LABEL]) == ds.y.tolist()
    result = fit_predict_walk_forward(
        flat, names, LABEL, model_factory("ridge"), min_train=40, test_size=20, min_rows=20
    )
    assert len(result.predictions) > 0
    # the window's own bar feature (lag 0) is the row's current x1: ridge must find it
    ic = np.corrcoef(result.predictions["prediction"], result.predictions[LABEL])[0, 1]
    assert ic > 0.5


def test_flat_panel_carries_each_labels_own_end_past_a_halt() -> None:
    panel = _gappy_panel()
    day = [(t - START).days for t in panel["ts"]]  # type: ignore[operator]
    own: dict[object, list[int]] = {}
    for symbol, d in zip(panel["symbol"], day, strict=True):
        own.setdefault(symbol, []).append(d)
    # oracle: a label closes H rows of its own symbol later, so S1's straddle its missing days
    end_of = {(s, ds[k]): ds[k + H] for s, ds in own.items() for k in range(len(ds) - H)}
    cols = panel.to_dict()
    cols[f"label_end_{H}"] = [
        None if (s, d) not in end_of else START + timedelta(days=end_of[(s, d)])
        for s, d in zip(panel["symbol"], day, strict=True)
    ]
    flat = TSDataset(Table(cols), ["x1", "x2"], LABEL, step_len=T).to_flat_panel()
    flat_days = [(t - START).days for t in flat["ts"]]  # type: ignore[operator]
    stretched = 0
    for split in walk_forward_splits(flat, min_train=10, test_size=10, horizon=H):
        opens = min(flat_days[j] for j in split.test)  # S0 has a window every day
        for i in split.train:
            end = end_of.get((flat["symbol"][i], flat_days[i]))
            assert end is None or end < opens
        stretched += sum(1 for (_, d), end in end_of.items() if d + H < opens <= end)
    assert stretched > 0  # H panel timestamps would have trained on some of them
    bare = TSDataset(panel, ["x1", "x2"], LABEL, step_len=T).to_flat_panel()
    with pytest.raises(ValueError, match="'S1' has no row at"):
        list(walk_forward_splits(bare, min_train=10, test_size=10, horizon=H))


def test_dataset_validation() -> None:
    panel = make_panel(n=30, symbols=2)
    with pytest.raises(ValueError, match="step_len"):
        TSDataset(panel, ["x1"], LABEL, step_len=0)
    with pytest.raises(ValueError, match="missing column"):
        TSDataset(panel, ["nope"], LABEL)
    with pytest.raises(ValueError, match="cannot also"):
        TSDataset(panel, ["x1", LABEL], LABEL)
    dup = Table.from_rows([*panel.rows(), next(panel.rows())], list(panel.columns))
    with pytest.raises(ValueError, match="duplicate"):
        TSDataset(dup, ["x1"], LABEL, step_len=3)
    with pytest.raises(ValueError, match="no label"):
        TSDataset(panel, ["x1"], None, step_len=3).y  # noqa: B018
    assert len(TSDataset(panel, ["x1"], LABEL, step_len=31)) == 0
