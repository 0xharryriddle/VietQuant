"""ML models: classifiers, scalers fitted on train only, sample weights, quantile, boosters."""

from __future__ import annotations

import importlib.util
import math
import random
from datetime import timedelta
from typing import Any

import pytest
from mlmodels_support import START, H, make_panel

from vietquant.ml import (
    FeatureScaler,
    available_models,
    binary_label,
    fit_predict_walk_forward,
    model_factory,
    quantile_factory,
)
from vietquant.tables import Table

LABEL = f"fwd_ret_{H}"
pytest.importorskip("sklearn")
np = pytest.importorskip("numpy")


class Spy:
    """Linear model that records exactly what the walk-forward hands it."""

    fits: list[dict[str, Any]]

    def __init__(self, log: list[dict[str, Any]]) -> None:
        self.log = log

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Spy:
        self.log.append({"X": np.array(X), "y": np.array(y), "w": sample_weight})
        self.mean = float(np.mean(y))
        return self

    def predict(self, X: Any) -> Any:
        return np.full(len(X), self.mean)


# ------------------------------------------------------------------ scaling


@pytest.mark.parametrize("kind", ["standard", "robust", "minmax", "quantile"])
def test_scaler_closed_forms(kind: str) -> None:
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(5, 3, 400), rng.exponential(2, 400), np.full(400, 7.0)])
    out = FeatureScaler(kind).fit(X).transform(X)
    assert np.allclose(out[:, 2], 0.0) or kind == "quantile"  # a constant column maps to 0
    if kind == "standard":
        assert np.allclose(out[:, :2].mean(axis=0), 0, atol=1e-12)
        assert np.allclose(out[:, :2].std(axis=0), 1, atol=1e-12)
    elif kind == "robust":
        assert np.allclose(np.median(out[:, :2], axis=0), 0, atol=1e-12)
        q1, q3 = np.percentile(out[:, :2], [25, 75], axis=0)
        assert np.allclose(q3 - q1, 1, atol=1e-12)
    elif kind == "minmax":
        assert np.allclose(out[:, :2].min(axis=0), -1) and np.allclose(out[:, :2].max(axis=0), 1)
    else:
        assert out.min() >= 0 and out.max() <= 1
        order = np.argsort(X[:, 0])
        assert (np.diff(out[order, 0]) >= 0).all()
    clipped = FeatureScaler("standard", clip=0.5).fit(X).transform(X)
    assert np.abs(clipped).max() <= 0.5
    with pytest.raises(ValueError, match="not fitted"):
        FeatureScaler(kind).transform(X)
    with pytest.raises(ValueError, match="unknown scaler"):
        FeatureScaler("zscore")


def test_scaler_is_fitted_on_train_rows_only() -> None:
    panel = make_panel(n=120, symbols=3)
    log: list[dict[str, Any]] = []
    kwargs: dict[str, Any] = {
        "min_train": 60,
        "test_size": 30,
        "min_rows": 20,
        "scaler": "standard",
    }
    fit_predict_walk_forward(panel, ["x1", "x2"], LABEL, lambda: Spy(log), **kwargs)
    first = log[0]["X"]
    assert np.allclose(first.mean(axis=0), 0, atol=1e-12)  # train features have mean 0 exactly

    # Corrupt every feature at or after the first test timestamp: train matrix is bit-identical.
    cutoff = START + timedelta(days=60)
    cols = panel.to_dict()
    for name in ("x1", "x2"):
        cols[name] = [
            v * 1000 + 50 if t >= cutoff else v  # type: ignore[operator]
            for v, t in zip(cols[name], cols["ts"], strict=True)
        ]
    log2: list[dict[str, Any]] = []
    fit_predict_walk_forward(Table(cols), ["x1", "x2"], LABEL, lambda: Spy(log2), **kwargs)
    assert np.array_equal(log2[0]["X"], first)
    assert not np.array_equal(log2[1]["X"], log[1]["X"])  # later folds do train on those rows


def test_scaler_spec_validation_and_custom_factory() -> None:
    panel = make_panel(n=100, symbols=2)
    args = (panel, ["x1", "x2"], LABEL, model_factory("ridge"))
    with pytest.raises(ValueError, match="scaler must be"):
        fit_predict_walk_forward(*args, min_train=50, test_size=25, min_rows=10, scaler=3)  # type: ignore[arg-type]

    class Shift:
        def fit(self, X: Any) -> Shift:
            self.m = np.asarray(X).mean(axis=0)
            return self

        def transform(self, X: Any) -> Any:
            return np.asarray(X) - self.m

    out = fit_predict_walk_forward(*args, min_train=50, test_size=25, min_rows=10, scaler=Shift)
    assert len(out.predictions) > 0


# ------------------------------------------------------------------ sample weights


def test_sample_weights_are_passed_through_and_recency_decays() -> None:
    panel = make_panel(n=100, symbols=2)
    w = [1.0 + (i % 7) for i in range(len(panel))]
    cols = {**panel.to_dict(), "w": w}
    log: list[dict[str, Any]] = []
    fit_predict_walk_forward(
        Table(cols), ["x1", "x2"], LABEL, lambda: Spy(log), min_train=60, test_size=40,
        min_rows=10, sample_weight="w",
    )  # fmt: skip
    # rows are symbol-major; train rows of the single fold: ordinals 0..(60-H-1) of both symbols
    n_train = 2 * (60 - H)
    assert len(log[0]["w"]) == n_train
    expected = [w[s * 100 + i] for i in range(60 - H) for s in range(2)]  # ordinal-major
    assert list(log[0]["w"]) == expected

    log = []
    fit_predict_walk_forward(
        panel, ["x1", "x2"], LABEL, lambda: Spy(log), min_train=60, test_size=40, min_rows=10,
        recency_half_life=10.0,
    )  # fmt: skip
    ages = [60 - i - 1 for i in range(60 - H) for _ in range(2)]
    assert np.allclose(log[0]["w"], [0.5 ** (a / 10.0) for a in ages])

    with pytest.raises(ValueError, match=">= 0"):
        fit_predict_walk_forward(
            panel, ["x1", "x2"], LABEL, lambda: Spy([]), min_train=60, test_size=40,
            sample_weight=[-1.0] * len(panel),
        )  # fmt: skip
    with pytest.raises(ValueError, match="one value per panel row"):
        fit_predict_walk_forward(
            panel, ["x1", "x2"], LABEL, lambda: Spy([]), min_train=60, test_size=40,
            sample_weight=[1.0],
        )  # fmt: skip
    with pytest.raises(ValueError, match="does not accept sample_weight"):
        fit_predict_walk_forward(
            Table({**panel.to_dict(), "ones": [1.0] * len(panel)}), ["x1", "x2"], LABEL, _NoWeights,
            min_train=60, test_size=40,
            sample_weight="ones",
        )  # fmt: skip


class _NoWeights:
    def fit(self, X: Any, y: Any) -> _NoWeights:
        return self

    def predict(self, X: Any) -> Any:
        return np.zeros(len(X))


def test_zero_weights_equal_dropping_those_rows() -> None:
    """Independent oracle: weight 0 on a subset == fitting without it (closed-form OLS)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 2))
    y = X @ np.array([0.7, -0.2]) + rng.normal(0, 0.1, 200)
    w = (np.arange(200) % 3 != 0).astype(float)
    a = model_factory("linear")().fit(X, y, sample_weight=w)
    b = model_factory("linear")().fit(X[w > 0], y[w > 0])
    assert np.allclose(a.coef_, b.coef_, atol=1e-10)


# ------------------------------------------------------------------ classification


def _logistic_panel(n: int = 400, symbols: int = 3, seed: int = 11) -> Table:
    rng = random.Random(seed)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "x1": [], "x2": [], "up": []}
    for s in range(symbols):
        for i in range(n):
            x1, x2 = rng.gauss(0, 1), rng.gauss(0, 1)
            p = 1 / (1 + math.exp(-2.0 * x1))
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(START + timedelta(days=i))
            cols["x1"].append(x1)
            cols["x2"].append(x2)
            cols["up"].append(1 if rng.random() < p else 0)
    return Table(cols)


def test_logistic_probabilities_are_calibrated_on_planted_signal() -> None:
    panel = _logistic_panel()
    result = fit_predict_walk_forward(
        panel, ["x1", "x2"], "up", model_factory("logistic", C=100.0),
        min_train=200, test_size=100, horizon=0, min_rows=50, scaler="standard",
    )  # fmt: skip
    p = np.array(result.predictions["prediction"])
    y = np.array(result.predictions["up"], dtype=float)
    assert ((p > 0) & (p < 1)).all()
    order = np.argsort(p)
    for chunk in np.array_split(order, 6):  # reliability: mean prediction ~ observed frequency
        assert abs(p[chunk].mean() - y[chunk].mean()) < 0.1
    # AUC against the Bayes-optimal one is close
    pos, neg = p[y == 1], p[y == 0]
    auc = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    assert auc > 0.75


def test_binary_label_and_classifier_label_check() -> None:
    panel = make_panel(n=80, symbols=2)
    cols = panel.to_dict()
    cols[LABEL][3] = None
    with_gap = Table(cols)
    labelled = binary_label(with_gap, LABEL, threshold=0.0)
    assert labelled[f"{LABEL}_up"][3] is None
    assert set(labelled[f"{LABEL}_up"]) <= {0, 1, None}
    for y, up in zip(with_gap[LABEL], labelled[f"{LABEL}_up"], strict=True):
        if y is not None:
            assert up == (1 if y > 0 else 0)  # type: ignore[operator]
    with pytest.raises(ValueError, match="already has"):
        binary_label(labelled, LABEL, name=f"{LABEL}_up")
    with pytest.raises(ValueError, match="0/1 label"):
        fit_predict_walk_forward(
            panel, ["x1", "x2"], LABEL, model_factory("logistic"), min_train=40, test_size=20,
            min_rows=10,
        )  # fmt: skip


@pytest.mark.parametrize("name", ["random_forest_clf", "gbc"])
def test_tree_classifiers_predict_probabilities(name: str) -> None:
    panel = binary_label(make_panel(n=140, symbols=3), LABEL)
    factory = model_factory(
        name, n_estimators=20, **({"min_samples_leaf": 5} if "forest" in name else {})
    )
    result = fit_predict_walk_forward(
        panel,
        ["x1", "x2"],
        f"{LABEL}_up",
        factory,
        min_train=80,
        test_size=30,
        min_rows=30,
        horizon=H,
    )
    p = np.array(result.predictions["prediction"])
    y = np.array(result.predictions[f"{LABEL}_up"], dtype=float)
    assert ((p >= 0) & (p <= 1)).all()
    assert p[y == 1].mean() > p[y == 0].mean() + 0.2


def test_nonfinite_predictions_abstain() -> None:
    class Gappy:
        def fit(self, X: Any, y: Any) -> Gappy:
            return self

        def predict(self, X: Any) -> Any:
            return np.where(np.asarray(X)[:, 0] > 0, 1.0, np.nan)

    panel = make_panel(n=90, symbols=2)
    result = fit_predict_walk_forward(
        panel, ["x1", "x2"], LABEL, Gappy, min_train=50, test_size=40, min_rows=10
    )
    assert all(v == 1.0 for v in result.predictions["prediction"])
    assert sum(result.folds["abstained"]) > 0
    assert sum(result.folds["abstained"]) + len(result.predictions) == sum(
        result.folds["test_rows"]
    )


# ------------------------------------------------------------------ quantile / boosters


@pytest.mark.parametrize("base", ["gbr", "linear"])
def test_quantile_models_hit_their_coverage(base: str) -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(600, 2))
    y = 0.5 * X[:, 0] + rng.normal(0, 1.0, 600)
    for q in (0.2, 0.8):
        factory = quantile_factory(q, base=base, **({"n_estimators": 60} if base == "gbr" else {}))
        pred = factory().fit(X, y).predict(X)
        assert abs(float((y <= pred).mean()) - q) < 0.06
    lo = quantile_factory(0.2, base=base)().fit(X, y).predict(X)
    hi = quantile_factory(0.8, base=base)().fit(X, y).predict(X)
    assert (hi >= lo).mean() > 0.95
    with pytest.raises(ValueError, match="strictly between"):
        quantile_factory(1.0)
    with pytest.raises(ValueError, match="base must"):
        quantile_factory(0.5, base="forest")


def test_model_factory_names() -> None:
    names = available_models()
    assert {"logistic", "xgboost", "catboost_clf", "quantile_gbr", "gru", "double_ensemble"} <= set(
        names
    )
    assert model_factory("quantile_gbr", quantile=0.9)().alpha == 0.9
    with pytest.raises(ValueError, match="unknown sklearn model"):
        model_factory("alchemy")


@pytest.mark.parametrize("name", ["xgboost", "catboost"])
def test_optional_boosters_learn_the_planted_signal(name: str) -> None:
    pytest.importorskip(name)
    params = {"n_estimators": 30} if name == "xgboost" else {"iterations": 30}
    panel = make_panel(n=140, symbols=3)
    result = fit_predict_walk_forward(
        panel, ["x1", "x2"], LABEL, model_factory(name, **params), min_train=80, test_size=30,
        min_rows=30,
    )  # fmt: skip
    p = np.array(result.predictions["prediction"])
    y = np.array(result.predictions[LABEL], dtype=float)
    assert np.corrcoef(p, y)[0, 1] > 0.5
    clf = model_factory(f"{name}_clf", **params)()
    X = np.random.default_rng(0).normal(size=(200, 2))
    clf.fit(X, (X[:, 0] > 0).astype(int))
    assert list(clf.classes_) == [0, 1]


def test_lightgbm_classifier() -> None:
    pytest.importorskip("lightgbm")
    panel = binary_label(make_panel(n=140, symbols=3), LABEL)
    result = fit_predict_walk_forward(
        panel, ["x1", "x2"], f"{LABEL}_up",
        model_factory("lightgbm_clf", n_estimators=20, num_leaves=4, min_child_samples=5),
        min_train=80, test_size=30, min_rows=30, horizon=H,
    )  # fmt: skip
    p = np.array(result.predictions["prediction"])
    y = np.array(result.predictions[f"{LABEL}_up"], dtype=float)
    assert p[y == 1].mean() > p[y == 0].mean() + 0.2
    assert importlib.util.find_spec("lightgbm") is not None
