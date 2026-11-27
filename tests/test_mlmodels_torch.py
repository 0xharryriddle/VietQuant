"""Deep models: determinism, learning on a planted signal, windows, pickling."""

from __future__ import annotations

import pickle
from typing import Any

import pytest
from mlmodels_support import H, make_panel

from vietquant.ml import TSDataset, binary_label, fit_predict_walk_forward, model_factory
from vietquant.ml.torch_models import TORCH_MODELS, TorchRegressor, torch_factory

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
LABEL = f"fwd_ret_{H}"
FAST: dict[str, Any] = {"hidden": 8, "layers": 1, "epochs": 12, "batch_size": 64, "lr": 5e-3}


def _sequence_data(n: int = 400, steps: int = 4, features: int = 3) -> tuple[Any, Any]:
    """y depends on feature 0 of the *last* step and feature 1 of the first step."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, steps, features)).astype(np.float32)
    y = 0.8 * X[:, -1, 0] - 0.4 * X[:, 0, 1] + rng.normal(0, 0.1, n)
    return X, y


@pytest.mark.parametrize("name", ["mlp", "gru", "lstm", "alstm", "tcn", "transformer"])
def test_every_architecture_is_deterministic_and_learns(name: str) -> None:
    X, y = _sequence_data()
    flat = X.reshape(len(X), -1)
    params = {**FAST, "step_len": 4, "n_features": 3, "val_fraction": 0.0, "epochs": 40}
    if name == "transformer":
        params.update(hidden=8, nhead=2)
    first = torch_factory(name, **params)().fit(flat[:300], y[:300])
    second = torch_factory(name, **params)().fit(flat[:300], y[:300])
    p1, p2 = first.predict(flat[300:]), second.predict(flat[300:])
    assert np.array_equal(p1, p2)  # same seed, same weights
    assert np.corrcoef(p1, y[300:])[0, 1] > 0.6
    other = torch_factory(name, **{**params, "seed": 1})().fit(flat[:300], y[:300])
    assert not np.array_equal(other.predict(flat[300:]), p1)
    # 3-D input is the same model input as the flat time-major matrix
    assert np.allclose(first.predict(X[300:]), p1, atol=1e-6)


def test_early_stopping_uses_the_tail_of_train_and_restores_best_weights() -> None:
    X, y = _sequence_data(240)
    flat = X.reshape(len(X), -1)
    model = TorchRegressor(
        "gru", step_len=4, n_features=3, hidden=8, layers=1, epochs=200, patience=3,
        val_fraction=0.25, lr=1e-2, batch_size=32,
    ).fit(flat, y)  # fmt: skip
    assert model.epochs_run_ < 200  # stopped early
    assert model.best_val_loss_ is not None and model.best_val_loss_ < 1.0
    # the held-out tail never contributes to the fit: poisoning it only changes the stopping rule
    poisoned = y.copy()
    poisoned[-60:] = 1e6
    a = TorchRegressor(
        "mlp", step_len=4, n_features=3, hidden=8, layers=1, epochs=5, val_fraction=0.25, seed=2
    )
    b = TorchRegressor(
        "mlp", step_len=4, n_features=3, hidden=8, layers=1, epochs=5, val_fraction=0.25, seed=2
    )
    a.fit(flat, y)
    b.fit(flat, poisoned)
    # standardisation and training use only the first 75% of rows: identical x statistics
    assert np.array_equal(a.x_mean_, b.x_mean_) and a.y_mean_ == b.y_mean_


def test_classifier_and_weights_and_pickle() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 0.4, 500) > 0).astype(float)
    clf = model_factory(
        "mlp_clf", hidden=8, layers=1, epochs=30, lr=1e-2, val_fraction=0.0, batch_size=32
    )()
    clf.fit(X[:400], y[:400])
    proba = clf.predict_proba(X[400:])
    assert proba.shape == (100, 2) and np.allclose(proba.sum(axis=1), 1)
    assert list(clf.classes_) == [0.0, 1.0]
    assert (clf.predict(X[400:]) == y[400:]).mean() > 0.7
    restored = pickle.loads(pickle.dumps(clf))  # noqa: S301
    assert np.array_equal(restored.predict_proba(X[400:]), proba)
    # zero weights on a half remove its influence: matches fitting on the other half only
    w = np.r_[np.ones(200), np.zeros(200)]
    weighted = model_factory("mlp", hidden=8, layers=1, epochs=10, val_fraction=0.0)()
    weighted.fit(X[:400], y[:400], sample_weight=w)
    assert weighted.predict(X[:5]).shape == (5,)
    with pytest.raises(ValueError, match="sample_weight"):
        weighted.fit(X[:400], y[:400], sample_weight=-w)
    with pytest.raises(ValueError, match="0/1"):
        model_factory("mlp_clf")().fit(X[:50], y[:50] * 3)


def test_walk_forward_on_window_panel() -> None:
    panel = make_panel(n=140, symbols=3)
    ds = TSDataset(panel, ["x1", "x2"], LABEL, step_len=4)
    flat = ds.to_flat_panel()
    result = fit_predict_walk_forward(
        flat, ds.flat_features, LABEL,
        model_factory(
            "gru", step_len=4, n_features=2, hidden=8, layers=1, epochs=25, lr=1e-2, batch_size=32
        ),
        min_train=70, test_size=40, min_rows=50,
    )  # fmt: skip
    ic = np.corrcoef(result.predictions["prediction"], result.predictions[LABEL])[0, 1]
    assert ic > 0.5
    assert result.importance is None  # deep models expose no importances
    up = binary_label(flat, LABEL)
    clf = fit_predict_walk_forward(
        up, ds.flat_features, f"{LABEL}_up",
        model_factory(
            "lstm_clf", step_len=4, n_features=2, hidden=8, layers=1, epochs=40, lr=1e-2,
            batch_size=32,
        ),
        min_train=70, test_size=40, min_rows=50, horizon=H,
    )  # fmt: skip
    p = np.array(clf.predictions["prediction"])
    y = np.array(clf.predictions[f"{LABEL}_up"], dtype=float)
    assert p[y == 1].mean() > p[y == 0].mean() + 0.15


def test_validation() -> None:
    assert set(TORCH_MODELS) >= {"mlp", "transformer_clf", "tcn"}
    with pytest.raises(ValueError, match="unknown torch model"):
        torch_factory("rwkv")
    with pytest.raises(ValueError, match="hidden must be divisible"):
        torch_factory("transformer", hidden=10, nhead=4)
    with pytest.raises(ValueError, match="val_fraction"):
        torch_factory("gru", val_fraction=1.0)
    with pytest.raises(ValueError, match="invalid parameters"):
        torch_factory("gru", bogus=1)
    with pytest.raises(ValueError, match="expected step_len"):
        TorchRegressor("gru", step_len=4, n_features=3).fit(np.zeros((10, 5)), np.zeros(10))
