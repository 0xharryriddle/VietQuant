"""Model factories, walk-forward out-of-sample prediction, importance and evaluation.

A *model factory* is a zero-argument callable returning a fresh estimator with scikit-learn's
``fit(X, y)`` / ``predict(X)`` API; a new one is built for every fold so no state leaks between
folds.  Factories here need the ``ml`` extra (numpy, scikit-learn, LightGBM), imported lazily;
the error names the missing package.  Stochastic models get ``random_state=0`` by default, so a
rerun with the same panel gives identical predictions.

:func:`fit_predict_walk_forward` is the leakage contract of this package: the prediction for a
test timestamp comes from a model fitted only on rows whose label was fully known (and embargoed)
before the test block started, applied to that row's own features.  Perturbing any data after
timestamp ``T`` leaves all predictions at or before ``T`` unchanged (tested).

Limits: regression targets only (to classify, pass a derived label column); no feature scaling
or hyper-parameter search (wrap them in the factory, e.g. an sklearn ``Pipeline``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.features.factors import FactorReport, factor_report, spearman
from vietquant.ml.cv import walk_forward_splits
from vietquant.tables import Table

ModelFactory = Callable[[], Any]

_SKLEARN: dict[str, tuple[str, str, dict[str, Any]]] = {
    "ridge": ("sklearn.linear_model", "Ridge", {"alpha": 1.0}),
    "lasso": ("sklearn.linear_model", "Lasso", {"alpha": 0.001}),
    "elasticnet": ("sklearn.linear_model", "ElasticNet", {"alpha": 0.001, "l1_ratio": 0.5}),
    "linear": ("sklearn.linear_model", "LinearRegression", {}),
    "random_forest": (
        "sklearn.ensemble",
        "RandomForestRegressor",
        {"n_estimators": 100, "min_samples_leaf": 20, "random_state": 0, "n_jobs": 1},
    ),
    "gbr": (
        "sklearn.ensemble",
        "GradientBoostingRegressor",
        {"n_estimators": 100, "max_depth": 3, "random_state": 0},
    ),
}
_LIGHTGBM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 20,
    "random_state": 0,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}


def available_models() -> tuple[str, ...]:
    """Names accepted by :func:`model_factory`."""
    return (*_SKLEARN, "lightgbm")


def _import(module: str, pip_name: str) -> Any:
    from importlib import import_module

    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != module.split(".")[0]:
            raise
        raise ModuleNotFoundError(
            f"{pip_name} is required for this model; install vietquant[ml]", name=exc.name
        ) from None


def sklearn_factory(name: str, **params: Any) -> ModelFactory:
    """Factory for a scikit-learn regressor from :func:`available_models` (not ``lightgbm``).

    ``params`` override the defaults (``ridge``: ``alpha=1.0``; the forests: seed 0, one job).
    The package import is checked eagerly so a missing extra fails here, not mid-run.
    """
    if name not in _SKLEARN:
        raise ValueError(f"unknown sklearn model {name!r}; choose from {', '.join(_SKLEARN)}")
    module, cls_name, defaults = _SKLEARN[name]
    cls = getattr(_import(module, "scikit-learn"), cls_name)
    merged = {**defaults, **params}
    try:
        cls(**merged)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from None
    return lambda: cls(**merged)


def lightgbm_factory(**params: Any) -> ModelFactory:
    """Factory for ``lightgbm.LGBMRegressor`` (single-threaded, seeded, deterministic)."""
    cls = _import("lightgbm", "lightgbm").LGBMRegressor
    merged = {**_LIGHTGBM_DEFAULTS, **params}
    try:
        cls(**merged)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for lightgbm: {exc}") from None
    return lambda: cls(**merged)


def model_factory(name: str, **params: Any) -> ModelFactory:
    """Factory by name: any of :func:`available_models`."""
    if name == "lightgbm":
        return lightgbm_factory(**params)
    return sklearn_factory(name, **params)


# --------------------------------------------------------------------------- importance


def feature_importance(model: Any, features: Sequence[str]) -> Table:
    """``feature, importance`` for a fitted model, largest first.

    Linear models report ``|coef|`` (comparable only if features share a scale); tree models their
    ``feature_importances_`` (LightGBM: split-gain based when the model was built with
    ``importance_type="gain"``, otherwise split counts).  Other models raise.
    """
    if hasattr(model, "feature_importances_"):
        raw = list(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = model.coef_
        raw = [abs(float(c)) for c in (coef.ravel() if hasattr(coef, "ravel") else coef)]
    else:
        raise ValueError(f"{type(model).__name__} exposes neither feature_importances_ nor coef_")
    if len(raw) != len(features):
        raise ValueError(f"model has {len(raw)} importances for {len(features)} features")
    pairs = sorted(zip(features, (float(v) for v in raw), strict=True), key=lambda p: -p[1])
    return Table({"feature": [p[0] for p in pairs], "importance": [p[1] for p in pairs]})


# --------------------------------------------------------------------------- walk-forward


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Out-of-sample output of :func:`fit_predict_walk_forward`.

    ``predictions``: ``symbol, ts, fold, prediction, <label>`` (the realised label, ``None`` where
    not yet known).  ``folds``: per fold the train/test windows and row counts.  ``importance``:
    mean and std over folds of each feature's importance, each fold normalised to sum 1
    (``None`` when the model exposes none).
    """

    predictions: Table
    folds: Table
    importance: Table | None


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


_LABEL_HORIZON = re.compile(r"fwd_ret_(\d+)")


def label_horizon(label: str) -> int | None:
    """Horizon encoded in a ``fwd_ret_<h>`` label name, else ``None``."""
    match = _LABEL_HORIZON.fullmatch(label)
    return int(match[1]) if match else None


def fit_predict_walk_forward(
    panel: Table,
    features: Sequence[str],
    label: str,
    model_factory: ModelFactory,
    *,
    min_train: int,
    test_size: int,
    horizon: int | None = None,
    embargo: int = 0,
    train_size: int | None = None,
    min_rows: int = 30,
    label_end: str | None = None,
    pooled: bool = True,
) -> WalkForwardResult:
    """Refit on an expanding (or rolling) window and predict each following block out of sample.

    ``horizon`` (label length in bars, default parsed from a ``fwd_ret_<h>`` label name) drives
    purging; see :func:`vietquant.ml.cv.walk_forward_splits` for the split rule.  Training rows
    with a missing/non-finite feature or label are dropped; test rows with a missing feature get
    no prediction.  Folds with fewer than ``min_rows`` usable training rows are skipped and
    reported with ``trained = False``.

    ``pooled=True`` (default) fits one model on the rows of every symbol, the "universal" model
    that Sirignano and Cont (*Quantitative Finance* 2019) found to beat asset-specific ones;
    ``pooled=False`` fits one model per symbol (each needs ``min_rows`` training rows), so the
    two can be compared with :func:`vietquant.ml.compare_predictions`.
    """
    if not isinstance(pooled, bool):
        raise ValueError("pooled must be a bool")
    if not features:
        raise ValueError("features must not be empty")
    if len(set(features)) != len(features):
        raise ValueError("features must be unique")
    missing = [c for c in ("symbol", "ts", label, *features) if c not in panel]
    if missing:
        raise ValueError(f"panel is missing column(s): {', '.join(missing)}")
    if label in features:
        raise ValueError("the label cannot also be a feature")
    if horizon is None:
        horizon = label_horizon(label)
        if horizon is None and label_end is None:
            raise ValueError(f"horizon is required: cannot infer it from label {label!r}")
    np = _import("numpy", "numpy")

    x_cols = [panel[f] for f in features]
    y_col, symbols, stamps = panel[label], panel["symbol"], panel["ts"]

    def usable(i: int) -> bool:
        return all(_finite(col[i]) for col in x_cols)

    out: dict[str, list[object]] = {"symbol": [], "ts": [], "fold": [], "prediction": [], label: []}
    fold_rows: list[dict[str, Any]] = []
    importances: list[list[float]] = []
    for split in walk_forward_splits(
        panel,
        min_train=min_train,
        test_size=test_size,
        horizon=horizon,
        embargo=embargo,
        train_size=train_size,
        label_end=label_end,
    ):
        train = [i for i in split.train if usable(i) and _finite(y_col[i])]
        test = [i for i in split.test if usable(i)]
        if pooled:
            groups = [(train, test)] if len(train) >= min_rows and test else []
        else:
            by_symbol: dict[object, tuple[list[int], list[int]]] = {}
            for i in train:
                by_symbol.setdefault(symbols[i], ([], []))[0].append(i)
            for i in test:
                by_symbol.setdefault(symbols[i], ([], []))[1].append(i)
            groups = [(tr, te) for tr, te in by_symbol.values() if len(tr) >= min_rows and te]
        trained = bool(groups)
        row = {
            "fold": split.fold,
            "test_start": min(stamps[i] for i in split.test) if split.test else None,
            "test_end": max(stamps[i] for i in split.test) if split.test else None,
            "train_rows": len(train),
            "train_end": max((stamps[i] for i in train), default=None),
            "test_rows": len(test),
            "purged": split.purged,
            "trained": trained,
        }
        fold_rows.append(row)
        predicted: dict[int, float] = {}
        for group_train, group_test in groups:
            model = model_factory()
            model.fit(
                np.asarray([[col[i] for col in x_cols] for i in group_train], dtype=float),
                np.asarray([y_col[i] for i in group_train], dtype=float),
            )
            values = model.predict(
                np.asarray([[col[i] for col in x_cols] for i in group_test], dtype=float)
            )
            predicted.update(zip(group_test, (float(v) for v in values), strict=True))
            try:
                raw = feature_importance(model, features)
            except ValueError:
                continue
            weights = dict(zip(raw["feature"], raw["importance"], strict=True))
            total = math.fsum(weights.values())  # type: ignore[arg-type]
            importances.append([weights[f] / total if total > 0 else 0.0 for f in features])  # type: ignore[operator]
        for i in test:
            if i not in predicted:
                continue
            out["symbol"].append(symbols[i])
            out["ts"].append(stamps[i])
            out["fold"].append(split.fold)
            out["prediction"].append(predicted[i])
            out[label].append(y_col[i] if _finite(y_col[i]) else None)
    if not out["prediction"]:
        raise ValueError(
            "no fold had enough usable training rows; lower min_rows/min_train or check the panel"
        )
    importance = None
    if importances:
        means = [math.fsum(col) / len(col) for col in zip(*importances, strict=True)]
        stds = [
            math.sqrt(math.fsum((v - m) ** 2 for v in col) / len(col))
            for col, m in zip(zip(*importances, strict=True), means, strict=True)
        ]
        order = sorted(range(len(features)), key=lambda k: -means[k])
        importance = Table(
            {
                "feature": [features[k] for k in order],
                "mean_importance": [means[k] for k in order],
                "std_importance": [stds[k] for k in order],
            },
            name="importance",
        )
    folds = Table.from_rows(
        fold_rows,
        [
            "fold",
            "train_end",
            "test_start",
            "test_end",
            "train_rows",
            "test_rows",
            "purged",
            "trained",
        ],
        name="folds",
    )
    return WalkForwardResult(Table(out, name="predictions"), folds, importance)


# --------------------------------------------------------------------------- evaluation


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Out-of-sample quality of predictions.

    ``ic_pooled``: Spearman over all rows; ``ic_cross_sectional``: mean per-timestamp Spearman
    (needs >= 3 symbols per timestamp, else ``None``); ``hit_rate``: share of rows with the
    prediction's sign equal to the label's sign (zero labels/predictions excluded);
    ``report``: the :func:`~vietquant.features.factors.factor_report` of the predictions (quantile
    returns, IC series, turnover).
    """

    n: int
    ic_pooled: float | None
    ic_cross_sectional: float | None
    hit_rate: float | None
    long_short_return: float | None
    report: FactorReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "ic_pooled": self.ic_pooled,
            "ic_cross_sectional": self.ic_cross_sectional,
            "hit_rate": self.hit_rate,
            "long_short_return": self.long_short_return,
        }


def evaluate_predictions(
    predictions: Table, label: str, *, horizon: int | None = None, quantiles: int = 5
) -> Evaluation:
    """Score :attr:`WalkForwardResult.predictions` against the realised ``label``.

    Rows whose label is still unknown are excluded.  ``horizon`` names the ``fwd_ret_<h>`` column
    fed to ``factor_report`` (default: parsed from the label name, else 1).
    """
    missing = [c for c in ("symbol", "ts", "prediction", label) if c not in predictions]
    if missing:
        raise ValueError(f"predictions are missing column(s): {', '.join(missing)}")
    h = horizon or label_horizon(label) or 1
    keep = [i for i, y in enumerate(predictions[label]) if _finite(y)]
    if not keep:
        raise ValueError("no prediction has a realised label yet")
    pred = [predictions["prediction"][i] for i in keep]
    y = [predictions[label][i] for i in keep]
    table = Table(
        {
            "symbol": [predictions["symbol"][i] for i in keep],
            "ts": [predictions["ts"][i] for i in keep],
            "prediction": pred,
            f"fwd_ret_{h}": y,
        },
        name="evaluation",
    )
    report = factor_report(table, "prediction", horizons=[h], quantiles=quantiles)
    signed = [(p, v) for p, v in zip(pred, y, strict=True) if p != 0 and v != 0]  # type: ignore[operator]
    return Evaluation(
        n=len(keep),
        ic_pooled=spearman(pred, y),  # type: ignore[arg-type]
        ic_cross_sectional=report.summary["mean_ic"][str(h)],
        hit_rate=(sum((p > 0) == (v > 0) for p, v in signed) / len(signed)) if signed else None,  # type: ignore[operator]
        long_short_return=report.summary["long_short_return"][str(h)],
        report=report,
    )


__all__ = [
    "Evaluation",
    "ModelFactory",
    "WalkForwardResult",
    "available_models",
    "evaluate_predictions",
    "feature_importance",
    "fit_predict_walk_forward",
    "label_horizon",
    "lightgbm_factory",
    "model_factory",
    "sklearn_factory",
]
