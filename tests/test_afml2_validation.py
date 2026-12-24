"""CPCV (combinatorial purged CV, backtest paths) and honest feature importance."""

from __future__ import annotations

import importlib.util
import math
import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import combinations
from typing import Any

import pytest

from vietquant.ml.cv import (
    SampleWindows,
    combinatorial_purged,
    cpcv_evaluate,
    cpcv_paths,
    group_bounds,
    model_fit_predict,
    purged_kfold,
    sample_windows,
)
from vietquant.ml.importance import (
    clustered_mda,
    clustered_mdi,
    feature_correlation,
    mda,
    mdi,
    onc,
    sfi,
)
from vietquant.tables import Table

START = datetime(2020, 1, 1, tzinfo=UTC)
needs_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="the [ml] extra is not installed"
)


def _panel(n: int = 120, symbols: int = 2) -> Table:
    cols: dict[str, list[object]] = {"symbol": [], "ts": []}
    for s in range(symbols):
        for i in range(n):
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(START + timedelta(days=i))
    return Table(cols)


# ------------------------------------------------------------------ CPCV


@pytest.mark.parametrize(("n_groups", "k"), [(6, 2), (5, 1), (6, 3), (4, 3)])
def test_cpcv_counts_and_group_coverage(n_groups: int, k: int) -> None:
    splits = list(combinatorial_purged(120, n_groups, k, horizon=3))
    assert len(splits) == math.comb(n_groups, k)
    assert [sp.groups for sp in splits] == list(combinations(range(n_groups), k))
    for g in range(n_groups):
        assert sum(g in sp.groups for sp in splits) == math.comb(n_groups - 1, k - 1)
    paths = cpcv_paths(n_groups, k)
    assert len(paths) == math.comb(n_groups - 1, k - 1) == k * math.comb(n_groups, k) // n_groups
    used = [pair for path in paths for pair in path]
    assert len(used) == len(set(used)) == k * math.comb(n_groups, k)  # each test pair used once
    for path in paths:
        assert [g for _, g in path] == list(range(n_groups))  # one entry per group, in order
        assert all(g in splits[s].groups for s, g in path)


def test_cpcv_no_train_label_window_overlaps_test() -> None:
    horizon, embargo, n = 4, 3, 90
    windows = sample_windows(_panel(n, 1), horizon=horizon)
    bounds = group_bounds(n, 6)
    for sp in combinatorial_purged(windows, 6, 2, embargo=embargo):
        test_ordinals = {o for g in sp.groups for o in range(bounds[g][0], bounds[g][1] + 1)}
        assert {windows.start[i] for i in sp.test} == test_ordinals
        train, test = set(sp.train), set(sp.test)
        assert not train & test
        test_labels = {o for j in sp.test for o in range(windows.start[j], windows.end[j] + 1)}
        for i in sp.train:
            window = set(range(windows.start[i], windows.end[i] + 1))
            assert not window & test_ordinals  # brute-force: label window never touches test
            assert not window & test_labels  # ... nor any test sample's label window
        # nothing is dropped needlessly: every excluded row overlaps a test label or is embargoed
        excluded = set(range(n)) - train - test
        assert len(excluded) == sp.purged + sp.embargoed
        for i in excluded:
            window = set(range(windows.start[i], windows.end[i] + 1))
            embargoed = any(
                bounds[g][1] < windows.start[i] <= bounds[g][1] + horizon + embargo
                for g in sp.groups
            )
            assert embargoed or window & test_labels


def test_cpcv_matches_purged_kfold_when_one_group_is_tested() -> None:
    panel = _panel(100, 3)
    a = purged_kfold(panel, 5, horizon=4, embargo=2)
    b = list(combinatorial_purged(panel, 5, 1, horizon=4, embargo=2))
    for x, y in zip(a, b, strict=True):
        assert sorted(x.train) == sorted(y.train)
        assert sorted(x.test) == sorted(y.test)
        assert (x.purged, x.embargoed) == (y.purged, y.embargoed)


def test_cpcv_accepts_precomputed_windows_and_multi_symbol_panels() -> None:
    panel = _panel(60, 3)
    windows = sample_windows(panel, horizon=2)
    assert isinstance(windows, SampleWindows)
    from_table = list(combinatorial_purged(panel, 4, 2, horizon=2))
    from_windows = list(combinatorial_purged(windows, 4, 2))
    assert [s.train for s in from_table] == [s.train for s in from_windows]
    # all symbols of one timestamp fall on the same side
    for sp in from_table:
        test_stamps = {windows.start[i] for i in sp.test}
        assert not any(windows.start[i] in test_stamps for i in sp.train)


def test_cpcv_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        list(combinatorial_purged(50, 5, 5, horizon=1))  # nothing left to train on
    with pytest.raises(ValueError):
        list(combinatorial_purged(50, 1, 1, horizon=1))
    with pytest.raises(ValueError):
        list(combinatorial_purged(50, 5, 0, horizon=1))
    with pytest.raises(ValueError):
        list(combinatorial_purged(50, 5, 2))  # horizon required for a sample count
    with pytest.raises(ValueError):
        list(combinatorial_purged(3, 5, 2, horizon=0))
    with pytest.raises(ValueError):
        list(combinatorial_purged(50, 5, 2, horizon=1, embargo=-1))
    with pytest.raises(TypeError):
        list(combinatorial_purged("x", 5, 2, horizon=1))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cpcv_paths(4, 4)


def test_cpcv_evaluate_stitches_each_path_from_oos_predictions() -> None:
    n, n_groups, k = 80, 5, 2
    splits = list(combinatorial_purged(n, n_groups, k, horizon=2))

    def fit_predict(train, test):
        # tag every prediction with the identity of the split's training set
        return [float(len(train)) + 0.001 * i for i in test]

    def metric(rows, preds):
        assert list(rows) == sorted(rows) and None not in preds
        return sum(preds) / len(preds)

    result = cpcv_evaluate(n, fit_predict, metric, n_groups=n_groups, n_test_groups=k, horizon=2)
    assert result.n_splits == len(splits) == 10
    assert len(result.paths) == len(result.metrics) == math.comb(4, 1)
    bounds = group_bounds(n, n_groups)
    for path in result.paths:
        assert list(path.rows) == list(range(n))  # complete, ordered, each row once
        for (split_index, g), (a, b) in zip(path.assignment, bounds, strict=True):
            assert g in splits[split_index].groups
            for row in range(a, b + 1):
                expected = len(splits[split_index].train) + 0.001 * row
                assert path.predictions[row] == pytest.approx(expected)
    assert result.mean == pytest.approx(sum(result.metrics) / len(result.metrics))
    assert result.std > 0 and result.to_dict()["n_paths"] == 4


def test_cpcv_evaluate_rejects_wrong_prediction_count() -> None:
    with pytest.raises(ValueError, match="predictions"):
        cpcv_evaluate(
            40, lambda tr, te: [0.0], lambda r, p: 0.0, n_groups=4, n_test_groups=1, horizon=1
        )


@needs_sklearn
def test_cpcv_evaluate_with_a_real_model_beats_noise() -> None:
    rng = random.Random(7)
    n = 200
    panel = Table(
        {
            "ts": [START + timedelta(days=i) for i in range(n)],
            "x": (xs := [rng.gauss(0, 1) for _ in range(n)]),
            "y": [0.5 * x + 0.1 * rng.gauss(0, 1) for x in xs],
        }
    )
    from vietquant.ml.models import model_factory

    fp = model_fit_predict(panel, ["x"], "y", model_factory("linear"))

    def corr_metric(rows, preds):
        ys = [panel["y"][i] for i in rows]
        mp, my = sum(preds) / len(preds), sum(ys) / len(ys)
        cov = sum((p - mp) * (y - my) for p, y in zip(preds, ys, strict=True))
        return cov / math.sqrt(sum((p - mp) ** 2 for p in preds) * sum((y - my) ** 2 for y in ys))

    result = cpcv_evaluate(
        panel, fp, corr_metric, n_groups=6, n_test_groups=2, horizon=3, embargo=2
    )
    assert len(result.metrics) == 5
    assert min(result.metrics) > 0.95


# ------------------------------------------------------------------ importance


def _signal_panel(n: int = 300, dup: int = 0, seed: int = 3, classify: bool = False) -> Table:
    rng = random.Random(seed)
    x1 = [rng.gauss(0, 1) for _ in range(n)]
    x2 = [rng.gauss(0, 1) for _ in range(n)]
    x3 = [rng.gauss(0, 1) for _ in range(n)]
    noise = [rng.gauss(0, 0.3) for _ in range(n)]
    y = [2.0 * a + 1.0 * b + e for a, b, e in zip(x1, x2, noise, strict=True)]
    cols: dict[str, list[object]] = {
        "ts": [START + timedelta(days=i) for i in range(n)],
        "x1": x1,
        "x2": x2,
        "x3": x3,  # pure noise
        "y": [1 if v > 0 else 0 for v in y] if classify else y,
    }
    for d in range(dup):
        cols[f"x1_{d}"] = list(x1)
    return Table(cols)


@needs_sklearn
def test_mda_informative_features_positive_and_noise_near_zero() -> None:
    from vietquant.ml.models import model_factory

    panel = _signal_panel()
    splits = purged_kfold(panel, 5, horizon=3, embargo=2)
    res = mda(
        panel, ["x1", "x2", "x3"], "y", model_factory("linear"), splits=splits, n_repeat=5, seed=1
    )
    imp = dict(zip(res["feature"], res["importance"], strict=True))
    se = dict(zip(res["feature"], res["std_err"], strict=True))
    # permuting x_j swaps in an independent copy: the MSE rises by 2 * coef^2 * var = 8 / 2
    assert imp["x1"] == pytest.approx(8.0, rel=0.25)
    assert imp["x2"] == pytest.approx(2.0, rel=0.3)
    assert abs(imp["x3"]) < 0.05 and abs(imp["x3"]) < 3 * se["x3"] + 0.02
    assert imp["x1"] > imp["x2"] > 10 * abs(imp["x3"])


@needs_sklearn
def test_mda_is_seeded_and_scorings_agree_on_ranking() -> None:
    from vietquant.ml.models import model_factory

    panel = _signal_panel(200)
    splits = purged_kfold(panel, 4, horizon=2)
    feats = ["x1", "x2", "x3"]
    factory = model_factory("ridge", alpha=0.1)
    a = mda(panel, feats, "y", factory, splits=splits, seed=5)
    b = mda(panel, feats, "y", factory, splits=splits, seed=5)
    c = mda(panel, feats, "y", factory, splits=splits, seed=6)
    assert list(a["importance"]) == list(b["importance"])
    assert list(a["importance"]) != list(c["importance"])
    ic = mda(panel, feats, "y", factory, splits=splits, scoring="ic", seed=5)
    ranked = sorted(zip(ic["importance"], feats, strict=True), reverse=True)
    assert [f for _, f in ranked] == ["x1", "x2", "x3"]


@needs_sklearn
def test_mda_classification_scorings() -> None:
    from sklearn.linear_model import LogisticRegression

    panel = _signal_panel(400, classify=True)
    splits = purged_kfold(panel, 4, horizon=2)
    for scoring in ("accuracy", "log_loss"):
        res = mda(
            panel,
            ["x1", "x2", "x3"],
            "y",
            lambda: LogisticRegression(),
            splits=splits,
            scoring=scoring,
            seed=2,
        )
        imp = dict(zip(res["feature"], res["importance"], strict=True))
        assert imp["x1"] > imp["x2"] > 0.0
        assert abs(imp["x3"]) < imp["x2"] / 4


@needs_sklearn
def test_clustered_mda_is_invariant_to_duplicating_a_feature() -> None:
    from vietquant.ml.models import model_factory

    base = _signal_panel(250, dup=0)
    dup = _signal_panel(250, dup=5)
    splits = purged_kfold(base, 4, horizon=2)
    factory = model_factory("linear")
    one = clustered_mda(
        base,
        ["x1", "x2", "x3"],
        "y",
        factory,
        {"sig": ["x1"], "b": ["x2"], "n": ["x3"]},
        splits=splits,
        seed=4,
    )
    copies = [f"x1_{d}" for d in range(5)]
    many = clustered_mda(
        dup,
        ["x1", *copies, "x2", "x3"],
        "y",
        factory,
        {"sig": ["x1", *copies], "b": ["x2"], "n": ["x3"]},
        splits=splits,
        seed=4,
    )
    for a, b in zip(one["importance"], many["importance"], strict=True):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-9)
    # unclustered MDA splits the credit across copies' permutations instead
    plain = mda(dup, ["x1", *copies, "x2", "x3"], "y", factory, splits=splits, seed=4)
    first = dict(zip(plain["feature"], plain["importance"], strict=True))["x1"]
    assert first < one["importance"][0]


@needs_sklearn
def test_clustered_mda_rejects_bad_clusters_and_inputs() -> None:
    from vietquant.ml.models import model_factory

    panel = _signal_panel(80)
    splits = purged_kfold(panel, 2, horizon=1)
    f = model_factory("linear")
    with pytest.raises(ValueError, match="without a cluster"):
        clustered_mda(panel, ["x1", "x2"], "y", f, {"a": ["x1"]}, splits=splits)
    with pytest.raises(ValueError, match="more than one"):
        clustered_mda(panel, ["x1", "x2"], "y", f, {"a": ["x1", "x2"], "b": ["x2"]}, splits=splits)
    with pytest.raises(ValueError, match="unknown feature"):
        clustered_mda(panel, ["x1"], "y", f, {"a": ["zz"]}, splits=splits)
    with pytest.raises(ValueError, match="scoring"):
        mda(panel, ["x1"], "y", f, splits=splits, scoring="r2")
    with pytest.raises(ValueError, match="splits"):
        mda(panel, ["x1"], "y", f, splits=[])
    with pytest.raises(ValueError, match="missing column"):
        mda(panel, ["nope"], "y", f, splits=splits)
    with pytest.raises(ValueError, match="n_repeat"):
        mda(panel, ["x1"], "y", f, splits=splits, n_repeat=0)


@needs_sklearn
def test_sfi_ranks_informative_feature_first() -> None:
    from vietquant.ml.models import model_factory

    panel = _signal_panel(300)
    splits = purged_kfold(panel, 4, horizon=2)
    res = sfi(panel, ["x1", "x2", "x3"], "y", model_factory("linear"), splits=splits)
    score = dict(zip(res["feature"], res["score"], strict=True))
    assert score["x1"] > score["x2"] > score["x3"]
    assert score["x1"] > -3.0  # explains 4 of the 5.09 variance: MSE about 1.1
    assert score["x3"] < -4.5  # no information: MSE about the label variance


@needs_sklearn
def test_mdi_and_clustered_mdi_for_a_forest() -> None:
    from vietquant.ml.models import model_factory

    panel = _signal_panel(300, dup=2)
    feats = ["x1", "x2", "x3", "x1_0", "x1_1"]
    from vietquant.ml.cv import _numpy

    np = _numpy()
    model = model_factory("random_forest", n_estimators=30, max_depth=5)()
    model.fit(np.array([[panel[f][i] for f in feats] for i in range(300)]), np.array(panel["y"]))
    res = mdi(model, feats)
    assert sum(res["importance"]) == pytest.approx(1.0)
    assert all(s is not None and s >= 0 for s in res["std_err"])
    imp = dict(zip(res["feature"], res["importance"], strict=True))
    assert imp["x3"] < imp["x2"] < max(imp["x1"], imp["x1_0"], imp["x1_1"]) + 1.0
    cl = clustered_mdi(model, feats, {"sig": ["x1", "x1_0", "x1_1"], "b": ["x2"], "n": ["x3"]})
    cimp = dict(zip(cl["cluster"], cl["importance"], strict=True))
    assert cimp["sig"] == pytest.approx(imp["x1"] + imp["x1_0"] + imp["x1_1"], abs=1e-9)
    assert sum(cl["importance"]) == pytest.approx(1.0)
    assert cimp["sig"] > cimp["b"] > cimp["n"]
    with pytest.raises(ValueError, match="tree ensemble"):
        linear = model_factory("linear")()
        linear.fit(np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 5.0]]), np.array([1.0, 2.0, 3.0]))
        mdi(linear, ["a", "b"])


def _fitted(
    name: str | Callable[[], Any], n: int = 2000, **params: object
) -> tuple[Any, list[str]]:
    """``name`` (a model name, or a zero-argument constructor) fitted on the signal panel."""
    from vietquant.ml.cv import _numpy
    from vietquant.ml.models import model_factory

    np = _numpy()
    panel = _signal_panel(n)  # y = 2 x1 + x2 + noise: x1 carries 4/5 of the signal variance
    feats = ["x1", "x2", "x3"]
    model = model_factory(name, **params)() if isinstance(name, str) else name()
    model.fit(np.array([[panel[f][i] for f in feats] for i in range(n)]), np.array(panel["y"]))
    return model, feats


@needs_sklearn
def test_mdi_of_gradient_boosting_weights_each_stage_by_its_impurity_decrease() -> None:
    model, feats = _fitted("gbr")
    res = mdi(model, feats)
    assert res["importance"] == pytest.approx([0.8, 0.2, 0.0], abs=0.03)
    assert res["importance"][2] < 0.01  # x3 is pure noise
    assert res["importance"] == pytest.approx(list(model.feature_importances_), abs=1e-12)
    assert res["std_err"] == (None, None, None)  # stages are not independent replicates
    cl = clustered_mdi(model, feats, {"signal": ["x1", "x2"], "noise": ["x3"]})
    assert cl["importance"][0] == pytest.approx(res["importance"][0] + res["importance"][1])
    assert cl["std_err"] == (None, None)


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm missing")
def test_mdi_of_lightgbm_is_the_split_gain_not_the_split_count() -> None:
    model, feats = _fitted("lightgbm")
    res = mdi(model, feats)
    assert res["importance"] == pytest.approx([0.8, 0.2, 0.0], abs=0.03)
    assert res["importance"][2] < 0.01
    assert res["std_err"] == (None, None, None)
    by_gain, _ = _fitted("lightgbm", importance_type="gain")
    total = sum(by_gain.feature_importances_)
    assert res["importance"] == pytest.approx([v / total for v in by_gain.feature_importances_])


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm missing")
def test_mdi_resolves_lightgbm_inside_ensembles_subclasses_and_rejects_a_raw_booster() -> None:
    import lightgbm
    from sklearn.ensemble import BaggingRegressor

    class Sub(lightgbm.LGBMRegressor):
        pass

    double, feats = _fitted("double_ensemble")
    res = mdi(double, feats)
    assert res["importance"] == pytest.approx([0.8, 0.2, 0.0], abs=0.03)
    assert list(double.feature_importances_) == pytest.approx(list(res["importance"]))
    bag, _ = _fitted(
        lambda: BaggingRegressor(
            lightgbm.LGBMRegressor(n_estimators=20, n_jobs=1, verbose=-1),
            n_estimators=5,
            random_state=0,
        )
    )
    res = mdi(bag, feats)
    assert res["importance"] == pytest.approx([0.8, 0.2, 0.0], abs=0.03)
    assert all(s is not None for s in res["std_err"])  # bagged members are independent
    # one thread, as in the model factory: on macOS a second OpenMP runtime (torch's) in the
    # process crashes LightGBM's parallel loops
    sub, _ = _fitted(lambda: Sub(n_jobs=1, verbose=-1))
    assert mdi(sub, feats)["importance"] == pytest.approx([0.8, 0.2, 0.0], abs=0.03)
    with pytest.raises(ValueError, match="not a tree ensemble"):
        mdi(sub.booster_, feats)  # a raw lightgbm.Booster


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="xgboost missing")
def test_mdi_of_xgboost_is_the_total_gain() -> None:
    model, feats = _fitted("xgboost")
    res = mdi(model, feats)
    assert res["importance"] == pytest.approx([0.8, 0.2, 0.0], abs=0.03)
    assert res["std_err"] == (None, None, None)
    by_total, _ = _fitted("xgboost", importance_type="total_gain")
    total = sum(by_total.feature_importances_)
    assert res["importance"] == pytest.approx([v / total for v in by_total.feature_importances_])
    with pytest.raises(ValueError, match="not a tree ensemble"):
        mdi(model.get_booster(), feats)  # a raw xgboost.Booster


@pytest.mark.skipif(importlib.util.find_spec("catboost") is None, reason="catboost missing")
def test_mdi_refuses_catboost_which_has_no_impurity_decrease() -> None:
    model, feats = _fitted("catboost", n=300)
    with pytest.raises(ValueError, match="no impurity decrease"):
        mdi(model, feats)


# ------------------------------------------------------------------ ONC


def _block_panel(blocks: int = 3, per: int = 4, n: int = 600, seed: int = 11) -> Table:
    rng = random.Random(seed)
    cols: dict[str, list[object]] = {}
    for b in range(blocks):
        factor = [rng.gauss(0, 1) for _ in range(n)]
        for j in range(per):
            cols[f"b{b}f{j}"] = [f + 0.5 * rng.gauss(0, 1) for f in factor]
    return Table(cols)


def test_onc_recovers_block_correlation_structure() -> None:
    panel = _block_panel()
    names, corr = feature_correlation(panel, list(panel.columns))
    result = onc(corr, names, seed=0)
    found = {frozenset(members) for members in result.as_mapping().values()}
    truth = {frozenset(f"b{b}f{j}" for j in range(4)) for b in range(3)}
    assert found == truth
    assert result.quality > 0 and len(result.silhouette) == 12
    again = onc(corr, names, seed=0)
    assert again.labels == result.labels  # deterministic


def test_onc_handles_a_duplicated_feature_and_rejects_bad_input() -> None:
    panel = _block_panel(blocks=2, per=3, n=400)
    cols = {c: list(panel[c]) for c in panel.columns}
    cols["dup"] = list(cols["b0f0"])
    names, corr = feature_correlation(Table(cols), list(cols))
    mapping = onc(corr, names, seed=1).as_mapping()
    dup_cluster = next(m for m in mapping.values() if "dup" in m)
    assert "b0f0" in dup_cluster
    with pytest.raises(ValueError):
        onc([[1.0, 0.0], [0.0]])
    with pytest.raises(ValueError):
        onc([[1.0, 0.0], [0.0, 1.0]], ["a", "a"])
    with pytest.raises(ValueError):
        feature_correlation(Table({"a": [1.0, 2.0, 3.0], "b": [1.0, 1.0, 1.0]}), ["a", "b"])
