"""Ensembles: averaging, forward-OOF stacking and DoubleEnsemble."""

from __future__ import annotations

from typing import Any

import pytest
from mlmodels_support import H, make_panel

from vietquant.ml import (
    AveragingEnsemble,
    DoubleEnsemble,
    StackingEnsemble,
    fit_predict_walk_forward,
    model_factory,
)

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
LABEL = f"fwd_ret_{H}"


def _data(n: int = 600, features: int = 10, seed: int = 0) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, features))
    y = 0.8 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0, 0.3, n)
    return X, y


class Recorder:
    """Ridge that logs the shape and weights it was fitted with."""

    log: list[dict[str, Any]] = []

    def __init__(self) -> None:
        from sklearn.linear_model import Ridge

        self.inner = Ridge(alpha=1.0)

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Recorder:
        type(self).log.append(
            {"X": np.array(X), "w": None if sample_weight is None else np.array(sample_weight)}
        )
        self.inner.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> Any:
        return self.inner.predict(X)

    @property
    def coef_(self) -> Any:
        return self.inner.coef_


def test_averaging_is_the_mean_of_member_predictions() -> None:
    X, y = _data(200, 3)
    ens = AveragingEnsemble(["ridge", "lasso", "linear"]).fit(X, y)
    members = [model_factory(n)().fit(X, y).predict(X) for n in ("ridge", "lasso", "linear")]
    assert np.allclose(ens.predict(X), np.mean(members, axis=0), atol=1e-12)
    weighted = AveragingEnsemble(["ridge", "linear"], weights=[3, 1]).fit(X, y)
    expected = (3 * members[0] + members[2]) / 4
    assert np.allclose(weighted.predict(X), expected, atol=1e-12)
    via_name = model_factory("average_ensemble", models=["ridge", "lasso"])()
    assert np.allclose(via_name.fit(X, y).predict(X), np.mean(members[:2], axis=0), atol=1e-12)
    with pytest.raises(ValueError, match="one finite value"):
        AveragingEnsemble(["ridge"], weights=[1, 2])
    with pytest.raises(ValueError, match="must not be empty"):
        AveragingEnsemble([])


def test_averaging_classifiers_average_probabilities() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + rng.normal(0, 0.5, 300) > 0).astype(float)
    ens = AveragingEnsemble(["logistic", "gbc"]).fit(X, y)
    parts = [model_factory(n)().fit(X, y).predict_proba(X)[:, 1] for n in ("logistic", "gbc")]
    assert np.allclose(ens.predict(X), np.mean(parts, axis=0))


def test_stacking_members_never_see_the_rows_they_score() -> None:
    Recorder.log = []
    X, y = _data(400, 3)
    ens = StackingEnsemble([Recorder], meta="ridge", n_blocks=4, gap=10).fit(X, y)
    sizes = [len(rec["X"]) for rec in Recorder.log]
    # block k (1..3) is scored by a member trained on the rows before it minus the gap, then refit
    assert sizes == [100 - 10, 200 - 10, 300 - 10, 400]
    assert np.array_equal(Recorder.log[1]["X"], X[:190])  # the earliest rows, in order
    assert ens.predict(X[:5]).shape == (5,)
    with pytest.raises(ValueError, match="n_blocks"):
        StackingEnsemble(["ridge"], n_blocks=1)


def test_stacking_meta_learns_to_prefer_the_informative_member() -> None:
    X, y = _data(800, 3)
    noise_rng = np.random.default_rng(9)

    class Noise:
        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Noise:
            return self

        def predict(self, X: Any) -> Any:
            return noise_rng.normal(size=len(X))

    ens = StackingEnsemble(["ridge", Noise], meta="linear", n_blocks=4).fit(X, y)
    coef = ens.meta_.coef_
    assert coef[0] > 0.8 and abs(coef[1]) < 0.15


def test_double_ensemble_with_one_sub_model_is_the_base_model_exactly() -> None:
    X, y = _data(300, 5)
    for base in ("ridge", "gbr"):
        single = DoubleEnsemble(base, n_sub=1).fit(X, y)
        ref = model_factory(base)().fit(X, y)
        assert np.array_equal(single.predict(X), ref.predict(X))
    pytest.importorskip("lightgbm")
    params = {"n_estimators": 20, "num_leaves": 4, "min_child_samples": 5}
    single = DoubleEnsemble("lightgbm", n_sub=1, base_params=params).fit(X, y)
    assert np.array_equal(
        single.predict(X), model_factory("lightgbm", **params)().fit(X, y).predict(X)
    )


def test_double_ensemble_reweights_hard_samples_and_selects_features() -> None:
    Recorder.log = []
    X, y = _data(800, 10)
    bad = np.arange(800) % 10 == 0
    y = y.copy()
    y[bad] += np.random.default_rng(4).normal(0, 8.0, bad.sum())  # label outliers = large loss
    ens = DoubleEnsemble(Recorder, n_sub=4, bins=10, decay=0.5, sample_ratio=0.8).fit(X, y)
    log = Recorder.log
    assert len(log) == 4 and log[0]["w"] is None and log[0]["X"].shape[1] == 10
    for rec in log[1:]:
        assert rec["X"].shape[1] == 8  # ceil(0.8 * 10) features kept
        assert rec["w"].min() > 0 and rec["w"].mean() == pytest.approx(1.0)
        assert rec["w"][bad].mean() < rec["w"][~bad].mean()  # high-loss samples get less weight
        # the informative columns survive the shuffle-importance selection
        kept = {tuple(col) for col in rec["X"].T}
        assert tuple(X[:, 0]) in kept and tuple(X[:, 1]) in kept
    assert ens.predict(X[:7]).shape == (7,)
    imp = ens.feature_importances_
    assert imp.shape == (10,) and imp[0] > imp[5] and imp.sum() == pytest.approx(1.0)


def test_double_ensemble_boosted_loss_curve_and_walk_forward() -> None:
    X, y = _data(500, 6)
    ens = DoubleEnsemble("gbr", n_sub=3, base_params={"n_estimators": 20}).fit(X, y)
    assert len(ens.subs_) == 3
    panel = make_panel(n=140, symbols=3, extra=3)
    result = fit_predict_walk_forward(
        panel, ["x1", "x2", "x3", "x4", "x5"], LABEL,
        model_factory("double_ensemble", base="ridge", n_sub=3),
        min_train=80, test_size=30, min_rows=30,
    )  # fmt: skip
    ic = np.corrcoef(result.predictions["prediction"], result.predictions[LABEL])[0, 1]
    assert ic > 0.5
    assert result.importance is not None and result.importance["feature"][0] == "x1"
    with pytest.raises(ValueError, match="sample_ratio"):
        DoubleEnsemble("ridge", sample_ratio=0)
