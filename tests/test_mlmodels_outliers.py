"""Outlier gating: FreqAI dissimilarity index oracle, gates and abstention."""

from __future__ import annotations

import pytest
from mlmodels_support import H, make_panel

from vietquant.ml import (
    DIGate,
    GatedModel,
    IsolationForestGate,
    OneClassSVMGate,
    dissimilarity_index,
    fit_predict_walk_forward,
    gated_factory,
    model_factory,
)
from vietquant.tables import Table

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
LABEL = f"fwd_ret_{H}"


def test_dissimilarity_index_closed_forms() -> None:
    # FreqAI's compute_distances: mean pairwise distance with the zero diagonal dropped.
    train = [[-1.0], [1.0]]  # d_bar = (2 + 2) / 2 = 2
    di = dissimilarity_index(train, [[0.0], [1.0], [3.0], [-1.0]])
    assert di.tolist() == [0.5, 0.0, 1.0, 0.0]
    # 2-D: unit-square corners, d_bar = (8 * 1 + 4 * sqrt2) / 12, checked by brute force
    corners = np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]])
    d = np.sqrt(((corners[:, None] - corners[None]) ** 2).sum(-1))
    d_bar = d[~np.eye(4, dtype=bool)].mean()
    assert d_bar == pytest.approx((8 + 4 * np.sqrt(2)) / 12)
    probe = np.array([[0.5, 0.5], [3.0, 0.0]])
    brute = np.sqrt(((probe[:, None] - corners[None]) ** 2).sum(-1)).min(axis=1) / d_bar
    assert np.allclose(dissimilarity_index(corners, probe), brute)
    with pytest.raises(ValueError, match="at least 2"):
        dissimilarity_index([[1.0]], [[0.0]])
    with pytest.raises(ValueError, match="identical"):
        dissimilarity_index([[1.0], [1.0]], [[0.0]])
    with pytest.raises(ValueError, match="same number"):
        dissimilarity_index(corners, [[0.0]])
    with pytest.raises(ValueError, match="finite"):
        dissimilarity_index(corners, [[float("nan"), 0.0]])


def test_di_gate_flags_rows_far_from_the_training_cloud() -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(size=(300, 3))
    gate = DIGate(sigma=3.0).fit(train)
    inside = rng.normal(size=(200, 3))
    far = rng.normal(size=(20, 3)) + 12.0
    assert gate.inlier_mask(inside).mean() > 0.95
    assert not gate.inlier_mask(far).any()
    assert (gate.score(far) > 3 * gate.score(inside).mean()).all()
    assert gate.train_inliers_.mean() > 0.95
    fixed = DIGate(threshold=0.05).fit(train)
    assert fixed.cutoff_ == 0.05
    sub = DIGate(max_train=50, seed=1).fit(train)  # subsampled reference stays deterministic
    assert np.array_equal(sub.score(far), DIGate(max_train=50, seed=1).fit(train).score(far))
    with pytest.raises(ValueError, match="threshold"):
        DIGate(threshold=-1)


@pytest.mark.parametrize("gate", [IsolationForestGate(0.05), OneClassSVMGate(0.05)])
def test_sklearn_gates_flag_far_rows(gate: object) -> None:
    rng = np.random.default_rng(1)
    train = rng.normal(size=(400, 2))
    gate.fit(train)  # type: ignore[attr-defined]
    assert gate.inlier_mask(rng.normal(size=(100, 2))).mean() > 0.85  # type: ignore[attr-defined]
    assert not gate.inlier_mask(rng.normal(size=(20, 2)) + 15).any()  # type: ignore[attr-defined]
    assert gate.train_inliers_.mean() > 0.85  # type: ignore[attr-defined]


def test_gated_model_abstains_out_of_distribution_and_protects_training() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 2))
    y = X[:, 0] + rng.normal(0, 0.05, 300)
    model = GatedModel(model_factory("ridge"), lambda: DIGate(sigma=2.0)).fit(X, y)
    out = model.predict(np.array([[0.1, 0.0], [40.0, 40.0]]))
    assert np.isfinite(out[0]) and np.isnan(out[1])
    assert model.n_dropped_ > 0
    # a detector that would delete most of the rows is ignored (outlier_protection_pct)
    aggressive = GatedModel(
        model_factory("ridge"), lambda: IsolationForestGate(0.45), outlier_protection_pct=10.0
    ).fit(X, y)
    assert aggressive.n_dropped_ == 0
    with pytest.raises(ValueError, match="outlier_protection_pct"):
        GatedModel(model_factory("ridge"), lambda: DIGate(), outlier_protection_pct=101)
    with pytest.raises(ValueError, match="unknown gate"):
        gated_factory("ridge", "kmeans")


def test_walk_forward_drops_gated_rows_and_counts_them() -> None:
    panel = make_panel(n=100, symbols=3)
    cols = panel.to_dict()
    planted = {i for i in range(len(panel)) if i % 17 == 5 and i % 100 >= 60}
    for i in planted:
        cols["x1"][i] = 60.0  # far outside anything seen in training
    dirty = Table(cols)
    result = fit_predict_walk_forward(
        dirty, ["x1", "x2"], LABEL, gated_factory("ridge", "di", sigma=3.0),
        min_train=50, test_size=50, min_rows=20, scaler="standard",
    )  # fmt: skip
    predicted = set(zip(result.predictions["symbol"], result.predictions["ts"], strict=True))
    for i in planted:
        assert (dirty["symbol"][i], dirty["ts"][i]) not in predicted
    assert sum(result.folds["abstained"]) >= len(planted)
    assert len(result.predictions) > 100  # everything else is still predicted
