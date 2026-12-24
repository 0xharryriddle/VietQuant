"""Model factories, walk-forward out-of-sample prediction, importance and evaluation.

A *model factory* is a zero-argument callable returning a fresh estimator with scikit-learn's
``fit(X, y)`` / ``predict(X)`` API; a new one is built for every fold so no state leaks between
folds.  Factories here need the ``ml`` extra (numpy, scikit-learn, LightGBM; XGBoost and
CatBoost optionally), imported lazily; the error names the missing package.  Stochastic models
get a fixed seed by default, so a rerun with the same panel gives identical predictions.

:func:`fit_predict_walk_forward` is the leakage contract of this package: the prediction for a
test timestamp comes from a model fitted only on rows whose label was fully known (and embargoed)
before the test block started, applied to that row's own features.  Feature scalers are fitted on
the training rows of each fold only.  Perturbing any data after timestamp ``T`` leaves all
predictions at or before ``T`` unchanged (tested).

Regression and classification both work: a model with ``predict_proba`` is scored by
``P(label = 1)`` (build the 0/1 label with :func:`binary_label`).  Deep models live in
:mod:`vietquant.ml.torch_models`, ensembles in :mod:`vietquant.ml.ensemble`; both are reachable
through :func:`model_factory`.

Limits: no hyper-parameter search (wrap one in the factory); quantile models predict one
quantile each.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from typing import Any, TypeGuard

from vietquant.features.factors import FactorReport, factor_report, spearman
from vietquant.ml.cv import (
    SampleWindows,
    Split,
    _end_column,
    _horizon_windows,
    sample_windows,
    walk_forward_splits,
)
from vietquant.plugins import PluginError, Registry, lazy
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
    "logistic": ("sklearn.linear_model", "LogisticRegression", {"C": 1.0, "max_iter": 1000}),
    "random_forest_clf": (
        "sklearn.ensemble",
        "RandomForestClassifier",
        {"n_estimators": 100, "min_samples_leaf": 20, "random_state": 0, "n_jobs": 1},
    ),
    "gbc": (
        "sklearn.ensemble",
        "GradientBoostingClassifier",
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
_XGBOOST_DEFAULTS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 3,
    "random_state": 0,
    "n_jobs": 1,
    "tree_method": "hist",
    "verbosity": 0,
}
_CATBOOST_DEFAULTS: dict[str, Any] = {
    "iterations": 100,
    "learning_rate": 0.05,
    "depth": 4,
    "random_seed": 0,
    "thread_count": 1,
    "verbose": False,
    "allow_writing_files": False,
}
_BOOSTED = ("lightgbm", "lightgbm_clf", "xgboost", "xgboost_clf", "catboost", "catboost_clf")
_QUANTILE = ("quantile_gbr", "quantile_linear", "quantile_lightgbm")
_ENSEMBLES = ("double_ensemble", "average_ensemble", "stacking_ensemble")


def _torch_names() -> tuple[str, ...]:
    from vietquant.ml.torch_models import TORCH_MODELS

    return TORCH_MODELS


def _bound(function: Callable[..., ModelFactory], *args: Any, **fixed: Any) -> Any:
    def build(**params: Any) -> ModelFactory:
        return function(*args, **fixed, **params)

    build.__module__, build.__qualname__ = function.__module__, function.__qualname__
    return build


def _torch_builder(name: str) -> Any:
    def build(**params: Any) -> ModelFactory:
        from vietquant.ml.torch_models import torch_factory

        return torch_factory(name, **params)

    build.__module__, build.__qualname__ = "vietquant.ml.torch_models", "torch_factory"
    return build


_BUILDERS: dict[str, Any] = {}


def _builtin_models() -> dict[str, Any]:
    if not _BUILDERS:
        table: dict[str, Any] = {name: _bound(sklearn_factory, name) for name in _SKLEARN}
        for name, function in (
            ("lightgbm", lightgbm_factory),
            ("xgboost", xgboost_factory),
            ("catboost", catboost_factory),
        ):
            table[name] = _bound(function)
            table[f"{name}_clf"] = _bound(function, classifier=True)
        for name in _QUANTILE:
            table[name] = _bound(quantile_factory, base=name.removeprefix("quantile_"))
        for name in _ENSEMBLES:
            table[name] = lazy(f"vietquant.ml.ensemble:{name}_factory")
        for name in _torch_names():
            table[name] = _torch_builder(name)
        _BUILDERS.update(table)
    return _BUILDERS


models: Registry[Callable[..., ModelFactory]] = Registry(
    "ML model",
    "vietquant.ml_models",
    callable,
    "a callable builder(**params) -> model factory, where the factory is a zero-argument "
    "callable returning a fresh estimator with fit(X, y) and predict(X) (predict_proba for a "
    "classifier)",
    _builtin_models,
    usage='model_factory(N, **params); a member of an ensemble ("models": [N, ...]); '
    'ml_signal strategy "model": N',
)


def available_models() -> tuple[str, ...]:
    """Names accepted by :func:`model_factory` (optional packages are checked on use): the
    built-ins, then the plugged-in ones.  Names that are switched off are left out."""
    live = models.names()
    on, builtin = set(live), _builtin_models()
    return (*(n for n in builtin if n in on), *(n for n in live if n not in builtin))


def _import(module: str, pip_name: str) -> Any:
    from importlib import import_module

    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != module.split(".")[0]:
            raise
        from vietquant.distribution import extra_install_command

        if pip_name in ("xgboost", "catboost"):
            hint = f"pip install {pip_name}"
        else:
            hint = extra_install_command("drl" if pip_name == "torch" else "ml")
        raise ModuleNotFoundError(
            f"{pip_name} is required for this model; {hint}", name=exc.name
        ) from None


def _checked(cls: Any, merged: dict[str, Any], name: str) -> ModelFactory:
    try:
        cls(**merged)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from None
    return lambda: cls(**merged)


def sklearn_factory(name: str, **params: Any) -> ModelFactory:
    """Factory for a scikit-learn model from :func:`available_models` (the plain sklearn names).

    ``params`` override the defaults (``ridge``: ``alpha=1.0``; the forests: seed 0, one job).
    ``logistic``, ``random_forest_clf`` and ``gbc`` are classifiers.  The package import is
    checked eagerly so a missing extra fails here, not mid-run.
    """
    if name not in _SKLEARN:
        raise ValueError(f"unknown sklearn model {name!r}; choose from {', '.join(_SKLEARN)}")
    models.require_enabled(name)
    module, cls_name, defaults = _SKLEARN[name]
    cls = getattr(_import(module, "scikit-learn"), cls_name)
    return _checked(cls, {**defaults, **params}, name)


def lightgbm_factory(*, classifier: bool = False, **params: Any) -> ModelFactory:
    """Factory for ``lightgbm.LGBMRegressor`` (``LGBMClassifier`` with ``classifier=True``)."""
    module = _import("lightgbm", "lightgbm")
    cls = module.LGBMClassifier if classifier else module.LGBMRegressor
    return _checked(cls, {**_LIGHTGBM_DEFAULTS, **params}, "lightgbm")


def xgboost_factory(*, classifier: bool = False, **params: Any) -> ModelFactory:
    """Factory for ``xgboost.XGBRegressor`` / ``XGBClassifier`` (one thread, seeded)."""
    module = _import("xgboost", "xgboost")
    cls = module.XGBClassifier if classifier else module.XGBRegressor
    return _checked(cls, {**_XGBOOST_DEFAULTS, **params}, "xgboost")


def catboost_factory(*, classifier: bool = False, **params: Any) -> ModelFactory:
    """Factory for ``catboost.CatBoostRegressor`` / ``CatBoostClassifier`` (one thread, seeded)."""
    module = _import("catboost", "catboost")
    cls = module.CatBoostClassifier if classifier else module.CatBoostRegressor
    return _checked(cls, {**_CATBOOST_DEFAULTS, **params}, "catboost")


def quantile_factory(quantile: float = 0.5, *, base: str = "gbr", **params: Any) -> ModelFactory:
    """Quantile-regression factory: predicts the ``quantile`` of the label given the features.

    ``base``: ``gbr`` (scikit-learn gradient boosting with quantile loss), ``linear``
    (``QuantileRegressor``, linear programme, slow beyond a few thousand rows) or ``lightgbm``
    (quantile objective).  ``quantile = 0.5`` is the median regressor.
    """
    if not (isinstance(quantile, int | float) and 0.0 < quantile < 1.0):
        raise ValueError("quantile must lie strictly between 0 and 1")
    if base == "gbr":
        cls = _import("sklearn.ensemble", "scikit-learn").GradientBoostingRegressor
        merged = {
            "n_estimators": 100,
            "max_depth": 3,
            "random_state": 0,
            **params,
            "loss": "quantile",
            "alpha": quantile,
        }
    elif base == "linear":
        cls = _import("sklearn.linear_model", "scikit-learn").QuantileRegressor
        merged = {"alpha": 0.0, "solver": "highs", **params, "quantile": quantile}
    elif base == "lightgbm":
        cls = _import("lightgbm", "lightgbm").LGBMRegressor
        merged = {**_LIGHTGBM_DEFAULTS, **params, "objective": "quantile", "alpha": quantile}
    else:
        raise ValueError("base must be one of gbr, linear, lightgbm")
    return _checked(cls, merged, f"quantile_{base}")


def model_factory(name: str, **params: Any) -> ModelFactory:
    """Factory by name: any of :func:`available_models`.

    Besides the sklearn, boosted and quantile names this resolves the deep models
    (``mlp, gru, lstm, alstm, tcn, transformer`` and ``*_clf``; :mod:`vietquant.ml.torch_models`),
    the ensembles ``double_ensemble``, ``average_ensemble`` and ``stacking_ensemble``
    (:mod:`vietquant.ml.ensemble`) and every model plugged into the ``ml_models`` slot.
    """
    try:
        build = models.get(name) if isinstance(name, str) else None
    except PluginError:
        if models.is_disabled(name) or name in models.known():
            raise
        build = None
    if build is None:
        return sklearn_factory(name, **params)
    return build(**params)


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


# --------------------------------------------------------------------------- preprocessing

_SCALERS = ("standard", "robust", "minmax", "quantile")


class FeatureScaler:
    """Column-wise feature scaling fitted on training rows only.

    ``kind``: ``standard`` (zero mean, unit std), ``robust`` (median and inter-quartile range),
    ``minmax`` (train min/max to ``[-1, 1]``, the FreqAI default) or ``quantile`` (empirical CDF
    of the train column, in ``[0, 1]``).  A constant column maps to 0.  ``clip`` bounds the
    scaled values to ``[-clip, clip]`` (applied after scaling; not for ``quantile``).  The
    statistics come from :meth:`fit` alone, so test rows can never influence them.
    """

    def __init__(self, kind: str = "standard", clip: float | None = None) -> None:
        if kind not in _SCALERS:
            raise ValueError(f"unknown scaler {kind!r}; choose from {', '.join(_SCALERS)}")
        if clip is not None and not (math.isfinite(clip) and clip > 0):
            raise ValueError("clip must be positive and finite")
        self.kind, self.clip = kind, clip
        self.center_: Any = None
        self.scale_: Any = None
        self.sorted_: Any = None

    def fit(self, X: Any) -> FeatureScaler:
        np = _import("numpy", "numpy")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2-D array")
        if self.kind == "standard":
            center, scale = X.mean(axis=0), X.std(axis=0)
        elif self.kind == "robust":
            q1, center, q3 = np.percentile(X, [25, 50, 75], axis=0)
            scale = q3 - q1
        elif self.kind == "minmax":
            lo, hi = X.min(axis=0), X.max(axis=0)
            center, scale = (hi + lo) / 2.0, (hi - lo) / 2.0
        else:
            self.sorted_ = np.sort(X, axis=0)
            return self
        self.center_ = center
        self.scale_ = np.where(scale > 0, scale, 1.0)
        return self

    def transform(self, X: Any) -> Any:
        np = _import("numpy", "numpy")
        X = np.asarray(X, dtype=float)
        if self.kind == "quantile":
            if self.sorted_ is None:
                raise ValueError("scaler is not fitted")
            n = len(self.sorted_)
            return np.column_stack(
                [
                    np.searchsorted(self.sorted_[:, j], X[:, j], side="right") / n
                    for j in range(X.shape[1])
                ]
            )
        if self.center_ is None:
            raise ValueError("scaler is not fitted")
        out = (X - self.center_) / self.scale_
        return out if self.clip is None else np.clip(out, -self.clip, self.clip)

    def __repr__(self) -> str:
        return f"FeatureScaler(kind={self.kind!r}, clip={self.clip!r})"


def _make_scaler(spec: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, str):
        return FeatureScaler(spec)
    if isinstance(spec, FeatureScaler):
        return FeatureScaler(spec.kind, spec.clip)
    if callable(spec):
        made = spec()
        if hasattr(made, "fit") and hasattr(made, "transform"):
            return made
    raise ValueError(
        "scaler must be None, a name from "
        f"{', '.join(_SCALERS)}, a FeatureScaler or a factory of fit/transform objects"
    )


def binary_label(
    panel: Table, label: str, *, threshold: float = 0.0, name: str | None = None
) -> Table:
    """Copy of ``panel`` with a 0/1 classification column: ``1`` where ``label > threshold``.

    Missing or non-finite labels stay ``None`` (unknown, not "down").  The new column is called
    ``name`` (default ``<label>_up``); use it as the label for a classifier.
    """
    if label not in panel:
        raise ValueError(f"panel is missing column {label!r}")
    if not _finite(threshold):
        raise ValueError("threshold must be finite")
    new = name or f"{label}_up"
    if new in panel:
        raise ValueError(f"panel already has a column {new!r}")
    values: list[object] = [
        (1 if v > threshold else 0) if _finite(v) else None  # type: ignore[operator]
        for v in panel[label]
    ]
    return Table({**panel.to_dict(), new: values}, name=panel.name)


def _score(model: Any, X: Any) -> Any:
    """Prediction used by the walk-forward: P(class 1) for classifiers, else ``predict``."""
    np = _import("numpy", "numpy")
    proba = getattr(model, "predict_proba", None)
    classes = getattr(model, "classes_", None)
    if proba is not None and classes is not None:
        labels = [float(c) for c in np.asarray(classes).ravel()]
        if 1.0 not in labels:
            return np.zeros(len(X))
        return np.asarray(proba(X), dtype=float)[:, labels.index(1.0)]
    return np.asarray(model.predict(X), dtype=float).ravel()


class _Fitted:
    """A scaler plus the model fitted on the scaled training rows."""

    __slots__ = ("model", "scaler")

    def __init__(self, model: Any, scaler: Any) -> None:
        self.model, self.scaler = model, scaler

    def score(self, X: Any) -> Any:
        return _score(self.model, X if self.scaler is None else self.scaler.transform(X))


def _fit_model(model: Any, X: Any, y: Any, w: Any) -> None:
    if w is None:
        model.fit(X, y)
        return
    try:
        model.fit(X, y, sample_weight=w)
    except TypeError as exc:
        if "sample_weight" in str(exc):
            raise ValueError(f"{type(model).__name__}.fit does not accept sample_weight") from None
        raise


# --------------------------------------------------------------------------- walk-forward


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Out-of-sample output of :func:`fit_predict_walk_forward`.

    ``predictions``: ``symbol, ts, fold, prediction, <label>`` (the realised label, ``None`` where
    not yet known).  ``folds``: per fold the train/test windows and row counts (``abstained``
    counts test rows whose model returned a non-finite value, e.g. an outlier gate).
    ``importance``: mean and std over folds of each feature's importance, each fold normalised
    to sum 1 (``None`` when the model exposes none).
    """

    predictions: Table
    folds: Table
    importance: Table | None


def _finite(value: object) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


_LABEL_HORIZON = re.compile(r"fwd_ret_(\d+)")


def label_horizon(label: str) -> int | None:
    """Horizon encoded in a ``fwd_ret_<h>`` label name, else ``None``."""
    match = _LABEL_HORIZON.fullmatch(label)
    return int(match[1]) if match else None


# A fit cache maps (key, metadata, builder) to a fitted pipeline (see vietquant.ml.online).
FitCache = Callable[[str, dict[str, Any], Callable[[], Any]], Any]


class _Trained:
    """Fitted pipelines of one split: one pooled model (key ``None``) or one per symbol."""

    __slots__ = ("models", "train_rows")

    def __init__(self, models: dict[object, _Fitted], train_rows: int) -> None:
        self.models, self.train_rows = models, train_rows


class _Run:
    """Validated panel columns plus the fit/predict steps shared by every walk-forward driver.

    Without ``label_end``, the label's window ends at its own per-symbol end: the column
    ``label_end_<h>`` of a ``fwd_ret_<h>`` label, else the panel's end column for ``horizon``,
    with ``horizon`` timestamps as a floor; see :func:`vietquant.ml.cv.sample_windows`.
    """

    def __init__(
        self,
        panel: Table,
        features: Sequence[str],
        label: str,
        factory: ModelFactory,
        *,
        horizon: int | None,
        label_end: str | None,
        min_rows: int,
        pooled: bool,
        scaler: Any,
        sample_weight: str | Sequence[float] | None,
        recency_half_life: float | None,
        available_at: str | None,
    ) -> None:
        if not isinstance(pooled, bool):
            raise ValueError("pooled must be a bool")
        if not features:
            raise ValueError("features must not be empty")
        if len(set(features)) != len(features):
            raise ValueError("features must be unique")
        extra = [c for c in (sample_weight, available_at) if isinstance(c, str)]
        missing = [c for c in ("symbol", "ts", label, *features, *extra) if c not in panel]
        if missing:
            raise ValueError(f"panel is missing column(s): {', '.join(missing)}")
        if label in features:
            raise ValueError("the label cannot also be a feature")
        own = label_horizon(label)
        if horizon is None and label_end is None:
            horizon = own
            if horizon is None:
                raise ValueError(f"horizon is required: cannot infer it from label {label!r}")
        if label_end is None and own is not None and horizon is not None and horizon < own:
            raise ValueError(
                f"horizon {horizon} is shorter than the {own}-bar window of label {label!r};"
                f" pass horizon >= {own} (or label_end) so training labels are purged to their end"
            )
        own_end = None if label_end is not None else _end_column(panel, own)
        if recency_half_life is not None and not (
            _finite(recency_half_life) and recency_half_life > 0
        ):
            raise ValueError("recency_half_life must be positive and finite")
        _make_scaler(scaler)  # validate eagerly
        self.np = _import("numpy", "numpy")
        self.features, self.label, self.factory = list(features), label, factory
        self.horizon, self.label_end, self.own_end = horizon, label_end, own_end
        self.min_rows, self.pooled, self.scaler = min_rows, pooled, scaler
        self.half_life = recency_half_life
        self.panel = panel
        self.x_cols = [panel[f] for f in features]
        self.y, self.symbols, self.stamps = panel[label], panel["symbol"], panel["ts"]
        self.weights: list[float] | None = None
        if sample_weight is not None:
            raw = panel[sample_weight] if isinstance(sample_weight, str) else list(sample_weight)
            if len(raw) != len(panel):
                raise ValueError("sample_weight must have one value per panel row")
            if any(_finite(v) and v < 0 for v in raw):  # type: ignore[operator]
                raise ValueError("sample_weight must be >= 0")
            self.weights = [float(v) if _finite(v) else math.nan for v in raw]  # type: ignore[arg-type]
        self.avail: list[datetime] | None = None
        if available_at is not None:
            col = panel[available_at]
            if any(not isinstance(v, datetime) for v in col):
                raise ValueError(f"{available_at!r} must hold datetimes without gaps (None)")
            self.avail = list(col)  # type: ignore[arg-type]
        template = factory()
        self.classifier = hasattr(template, "predict_proba")
        self.identity = f"{type(template).__module__}.{type(template).__qualname__}:{template!r}"
        self.scaler_identity = repr(_make_scaler(scaler))
        self.features_ok = [all(_finite(col[i]) for col in self.x_cols) for i in range(len(panel))]

    @cached_property
    def windows(self) -> SampleWindows:
        """Label windows of the panel rows, computed on first use.

        A row with a known label but no end, on a panel where a symbol has a gap, raises: its
        label window is unknown, so it could be neither purged nor trained on safely.
        """
        if self.label_end is not None or self.horizon is None:
            return sample_windows(self.panel, horizon=self.horizon, label_end=self.label_end)
        return _horizon_windows(
            self.panel, self.horizon, column=self.own_end, labels=self.y, label=self.label
        )

    def usable(self, i: int) -> bool:
        return self.features_ok[i]

    def select(self, split: Split) -> tuple[list[int], list[int]]:
        """Usable training and test rows of a split (train sees only data known at test start)."""
        opens = self.windows.stamps[split.test_start]
        train = []
        for i in split.train:
            if not (self.usable(i) and _finite(self.y[i])):
                continue
            if self.weights is not None and not math.isfinite(self.weights[i]):
                continue
            if self.avail is not None and self.avail[i] > opens:
                continue
            train.append(i)
        return train, [i for i in split.test if self.usable(i)]

    def fit(
        self,
        split: Split,
        train: list[int],
        test: Sequence[int],
        *,
        require_test: bool,
        cache: FitCache | None = None,
    ) -> _Trained:
        if self.pooled:
            ok = len(train) >= self.min_rows and (bool(test) or not require_test)
            groups: dict[object, list[int]] = {None: train} if ok else {}
        else:
            by_symbol: dict[object, list[int]] = {}
            for i in train:
                by_symbol.setdefault(self.symbols[i], []).append(i)
            tested = {self.symbols[i] for i in test}
            groups = {
                s: rows
                for s, rows in by_symbol.items()
                if len(rows) >= self.min_rows and (s in tested or not require_test)
            }
        models = {key: self._fit_group(split, rows, cache) for key, rows in groups.items()}
        return _Trained(models, len(train))

    def _fit_group(self, split: Split, rows: list[int], cache: FitCache | None) -> _Fitted:
        np = self.np
        X = np.asarray([[col[i] for col in self.x_cols] for i in rows], dtype=float)
        y = np.asarray([self.y[i] for i in rows], dtype=float)
        w = None
        if self.weights is not None or self.half_life is not None:
            base = [1.0 if self.weights is None else self.weights[i] for i in rows]
            if self.half_life is not None:
                base = [
                    b * 0.5 ** ((split.test_start - self.windows.start[i] - 1) / self.half_life)
                    for b, i in zip(base, rows, strict=True)
                ]
            w = np.asarray(base, dtype=float)
        if self.classifier and not np.isin(y, (0.0, 1.0)).all():
            raise ValueError(
                "a classifier needs a 0/1 label for every training row; see binary_label()"
            )

        def build() -> _Fitted:
            model = self.factory()
            scaler = _make_scaler(self.scaler)
            Xs = X
            if scaler is not None:
                scaler.fit(X)
                Xs = scaler.transform(X)
            _fit_model(model, Xs, y, w)
            return _Fitted(model, scaler)

        if cache is None:
            return build()
        digest = hashlib.sha256()
        for part in (self.identity, self.scaler_identity, ",".join(self.features), self.label):
            digest.update(part.encode() + b"\0")
        for arr in (X, y) if w is None else (X, y, w):
            digest.update(np.ascontiguousarray(arr).tobytes())
        meta = {
            "features": self.features,
            "label": self.label,
            "model": self.identity,
            "scaler": self.scaler_identity,
            "train_rows": len(rows),
            "train_start": min(self.stamps[i] for i in rows).isoformat(),
            "train_end": max(self.stamps[i] for i in rows).isoformat(),
            "pooled": self.pooled,
        }
        return cache(digest.hexdigest(), meta, build)

    def predict(self, trained: _Trained, test: Sequence[int]) -> dict[int, float]:
        """Predictions per row, scored one timestamp (and model) at a time.

        Scoring chunk by chunk makes a row's prediction independent of which other rows were
        scored with it, so a live run that sees one bar at a time reproduces a batch run bit for
        bit.
        """
        np = self.np
        out: dict[int, float] = {}
        j = 0
        while j < len(test):
            k, stamp = j, self.stamps[test[j]]
            while k < len(test) and self.stamps[test[k]] == stamp:
                k += 1
            by_model: dict[object, list[int]] = {}
            for i in test[j:k]:
                key = None if self.pooled else self.symbols[i]
                if key in trained.models:
                    by_model.setdefault(key, []).append(i)
            for key, rows in by_model.items():
                X = np.asarray([[col[i] for col in self.x_cols] for i in rows], dtype=float)
                out.update(zip(rows, (float(v) for v in trained.models[key].score(X)), strict=True))
            j = k
        return out

    def importances(self, trained: _Trained) -> list[list[float]]:
        found = []
        for fitted in trained.models.values():
            try:
                raw = feature_importance(fitted.model, self.features)
            except ValueError:
                continue
            weights = dict(zip(raw["feature"], raw["importance"], strict=True))
            total = math.fsum(weights.values())  # type: ignore[arg-type]
            found.append([weights[f] / total if total > 0 else 0.0 for f in self.features])  # type: ignore[operator]
        return found


def _walk_forward(
    run: _Run,
    *,
    min_train: int,
    test_size: int,
    embargo: int,
    train_size: int | None,
    skip: Callable[[Split], bool] | None = None,
    cache: FitCache | None = None,
) -> WalkForwardResult:
    out: dict[str, list[object]] = {
        "symbol": [],
        "ts": [],
        "fold": [],
        "prediction": [],
        run.label: [],
    }
    fold_rows: list[dict[str, Any]] = []
    importances: list[list[float]] = []
    for split in walk_forward_splits(
        run.windows,
        min_train=min_train,
        test_size=test_size,
        embargo=embargo,
        train_size=train_size,
    ):
        if skip is not None and skip(split):
            continue
        train, test = run.select(split)
        trained = run.fit(split, train, test, require_test=True, cache=cache)
        predicted = run.predict(trained, test)
        importances.extend(run.importances(trained))
        abstained = 0
        for i in test:
            if i not in predicted:
                continue
            if not math.isfinite(predicted[i]):
                abstained += 1
                continue
            out["symbol"].append(run.symbols[i])
            out["ts"].append(run.stamps[i])
            out["fold"].append(split.fold)
            out["prediction"].append(predicted[i])
            out[run.label].append(run.y[i] if _finite(run.y[i]) else None)
        fold_rows.append(
            {
                "fold": split.fold,
                "test_start": min(run.stamps[i] for i in split.test) if split.test else None,
                "test_end": max(run.stamps[i] for i in split.test) if split.test else None,
                "train_rows": len(train),
                "train_end": max((run.stamps[i] for i in train), default=None),
                "test_rows": len(test),
                "purged": split.purged,
                "trained": bool(trained.models),
                "abstained": abstained,
            }
        )
    importance = None
    if importances:
        features = run.features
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
            "abstained",
        ],
        name="folds",
    )
    return WalkForwardResult(Table(out, name="predictions"), folds, importance)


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
    scaler: Any = None,
    sample_weight: str | Sequence[float] | None = None,
    recency_half_life: float | None = None,
) -> WalkForwardResult:
    """Refit on an expanding (or rolling) window and predict each following block out of sample.

    ``horizon`` (label length in bars, default parsed from a ``fwd_ret_<h>`` label name) drives
    purging; see :func:`vietquant.ml.cv.walk_forward_splits` for the split rule.  Without
    ``label_end``, a ``horizon`` below the ``<h>`` of a ``fwd_ret_<h>`` label raises
    ``ValueError``: it would purge too little.  A label counts
    bars of its own symbol, so when ``label_end`` is not given the window of a ``fwd_ret_<h>``
    label ends at the panel's ``label_end_<h>`` (``compute_features`` adds it; ``horizon`` stays
    a floor): a halted symbol's training labels are purged to their real end.  On a panel with
    a halted symbol, a generic ``label_end`` column stands in when there is no such column, and
    the call is refused without either, or for a row with a known label but no end (see
    :func:`vietquant.ml.cv.sample_windows`).  Training rows with a
    missing/non-finite feature, label or weight are dropped; test rows with a missing feature get
    no prediction.  Folds with fewer than ``min_rows`` usable training rows are skipped and
    reported with ``trained = False``.

    ``pooled=True`` (default) fits one model on the rows of every symbol, the "universal" model
    that Sirignano and Cont (*Quantitative Finance* 2019) found to beat asset-specific ones;
    ``pooled=False`` fits one model per symbol (each needs ``min_rows`` training rows), so the
    two can be compared with :func:`vietquant.ml.compare_predictions`.

    ``scaler`` (a name from ``standard, robust, minmax, quantile``, a :class:`FeatureScaler`, or
    a factory of objects with ``fit``/``transform``) is fitted on each fold's training rows only
    and applied to the train and test features.  ``sample_weight`` (a panel column name or one
    weight per row) is passed to ``model.fit(X, y, sample_weight=w)``;
    ``recency_half_life`` multiplies each training weight by ``0.5 ** (age / half_life)`` where
    ``age`` counts timeline bars before the test block (FreqAI's ``weight_factor`` idea, with a
    half-life parametrisation).  A classifier (any model with ``predict_proba``) needs a 0/1
    label (:func:`binary_label`) and its prediction is ``P(label = 1)``.  A non-finite
    prediction (a model abstaining, see :mod:`vietquant.ml.outliers`) is dropped and counted in
    ``folds.abstained``.
    """
    run = _Run(
        panel,
        features,
        label,
        model_factory,
        horizon=horizon,
        label_end=label_end,
        min_rows=min_rows,
        pooled=pooled,
        scaler=scaler,
        sample_weight=sample_weight,
        recency_half_life=recency_half_life,
        available_at=None,
    )
    result = _walk_forward(
        run,
        min_train=min_train,
        test_size=test_size,
        embargo=embargo,
        train_size=train_size,
    )
    if not result.predictions["prediction"]:
        raise ValueError(
            "no fold had enough usable training rows; lower min_rows/min_train or check the panel"
        )
    return result


# --------------------------------------------------------------------------- evaluation


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Out-of-sample quality of predictions.

    ``ic_pooled``: Spearman over all rows; ``ic_cross_sectional``: mean per-timestamp Spearman
    (needs >= 3 symbols per timestamp, else ``None``); ``hit_rate``: for a 0/1 label with every
    prediction in ``[0, 1]`` (a classifier's ``P(label = 1)``), the share of all rows where
    ``prediction > 0.5`` matches ``label == 1``; otherwise the share of rows with the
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
    return Evaluation(
        n=len(keep),
        ic_pooled=spearman(pred, y),  # type: ignore[arg-type]
        ic_cross_sectional=report.summary["mean_ic"][str(h)],
        hit_rate=_hit_rate(pred, y),  # type: ignore[arg-type]
        long_short_return=report.summary["long_short_return"][str(h)],
        report=report,
    )


def _hit_rate(pred: Sequence[float], y: Sequence[float]) -> float | None:
    """The ``hit_rate`` of :class:`Evaluation`: the 0.5 rule for classifier probabilities of a
    0/1 label, else sign agreement over the rows where neither side is zero."""
    if all(v in (0, 1) for v in y) and all(0.0 <= p <= 1.0 for p in pred):
        return sum((p > 0.5) == (v == 1) for p, v in zip(pred, y, strict=True)) / len(y)
    signed = [(p, v) for p, v in zip(pred, y, strict=True) if p != 0 and v != 0]
    return sum((p > 0) == (v > 0) for p, v in signed) / len(signed) if signed else None


__all__ = [
    "Evaluation",
    "FeatureScaler",
    "ModelFactory",
    "WalkForwardResult",
    "available_models",
    "binary_label",
    "catboost_factory",
    "evaluate_predictions",
    "feature_importance",
    "fit_predict_walk_forward",
    "label_horizon",
    "lightgbm_factory",
    "model_factory",
    "quantile_factory",
    "sklearn_factory",
    "xgboost_factory",
]
