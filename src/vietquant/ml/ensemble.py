"""Ensembles over model factories: averaging, stacking and DoubleEnsemble.

Every ensemble is a scikit-learn style estimator (``fit(X, y, sample_weight=None)`` /
``predict``) built from model *names or factories*, so it plugs into
:func:`vietquant.ml.fit_predict_walk_forward` and is reachable as
``model_factory("average_ensemble", models=["ridge", "lightgbm"])``.  A member that is a
classifier contributes ``P(class 1)``.

* :class:`AveragingEnsemble` - (weighted) mean of the members' scores.
* :class:`StackingEnsemble` - a meta model fitted on *forward* out-of-fold member scores:
  the rows (in time order) are cut into ``n_blocks`` blocks and block ``k`` is scored by members
  fitted on the blocks before it only, so the meta model never sees a score from a member that
  had seen that row.  The first block only trains.  Members are then refitted on all rows.
* :class:`DoubleEnsemble` - Zhang et al., *DoubleEnsemble* (ICDM 2020), as in Qlib: ``n_sub``
  sub-models, each trained with sample weights derived from the running ensemble's per-sample
  loss (and, for boosted regressors, how fast each sample's loss fell during training) and on a
  feature subset chosen by shuffle importance.  This implementation is a simplified
  re-derivation (own ranking and binning code; the loss curve uses ``n_checkpoints`` staged
  predictions of scikit-learn / LightGBM regressors and is skipped for other bases), not a port
  of Qlib's, so results differ from Qlib's.  With ``n_sub = 1`` it is exactly the base model.

NumPy is imported lazily (``vietquant[ml]``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from vietquant.ml.importance import _impurity_vectors
from vietquant.ml.models import ModelFactory, _fit_model, _import, _score, model_factory

ModelSpec = str | ModelFactory


def _np() -> Any:
    return _import("numpy", "numpy")


def _resolve(spec: ModelSpec, **params: Any) -> ModelFactory:
    if isinstance(spec, str):
        return model_factory(spec, **params)
    if callable(spec):
        return spec
    raise ValueError("a model must be a name from available_models() or a factory")


def _rank(values: Any) -> Any:
    """Ordinal ranks 0..n-1 (stable on ties)."""
    np = _np()
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    return ranks


def _take(X: Any, cols: Any) -> Any:
    """``X[:, cols]``, but ``X`` itself (same memory layout) when every column is kept."""
    return X if len(cols) == X.shape[1] else X[:, cols]


def _weights(w: Any, n: int) -> Any:
    np = _np()
    if w is None:
        return None
    w = np.asarray(w, dtype=float).ravel()
    if len(w) != n:
        raise ValueError("sample_weight must have one value per row")
    return w


class AveragingEnsemble:
    """Weighted mean of member scores (``weights`` default equal, normalised to sum 1)."""

    def __init__(self, models: Sequence[ModelSpec], weights: Sequence[float] | None = None) -> None:
        if not models:
            raise ValueError("models must not be empty")
        self._factories = [_resolve(m) for m in models]
        if weights is not None:
            if len(weights) != len(models) or any(
                not (math.isfinite(v) and v >= 0) for v in weights
            ):
                raise ValueError("weights need one finite value >= 0 per model")
            if not sum(weights) > 0:
                raise ValueError("weights must not all be zero")
        self.weights = None if weights is None else [float(v) for v in weights]

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> AveragingEnsemble:
        np = _np()
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        w = _weights(sample_weight, len(y))
        self.models_ = [f() for f in self._factories]
        for model in self.models_:
            _fit_model(model, X, y, w)
        return self

    def predict(self, X: Any) -> Any:
        np = _np()
        X = np.asarray(X, dtype=float)
        scores = [np.asarray(_score(m, X), dtype=float) for m in self.models_]
        if self.weights is None:
            return sum(scores) / len(scores)
        total = sum(self.weights)
        return sum(w * s for w, s in zip(self.weights, scores, strict=True)) / total


class StackingEnsemble:
    """Meta model over forward out-of-fold member scores (see module docs).

    ``gap`` rows before each scored block are left out of the members' training (to purge
    overlapping labels, use the number of rows the longest label spans: the label horizon times
    the number of symbols on a panel where every symbol trades every bar, more when a symbol is
    halted, since its label then spans more timestamps).  Needs rows in time order, as
    :func:`~vietquant.ml.fit_predict_walk_forward` provides.
    """

    def __init__(
        self,
        models: Sequence[ModelSpec],
        meta: ModelSpec = "ridge",
        *,
        n_blocks: int = 4,
        gap: int = 0,
    ) -> None:
        if not models:
            raise ValueError("models must not be empty")
        if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 2:
            raise ValueError("n_blocks must be an integer >= 2")
        if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
            raise ValueError("gap must be an integer >= 0")
        self._factories = [_resolve(m) for m in models]
        self._meta = _resolve(meta)
        self.n_blocks, self.gap = n_blocks, gap

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> StackingEnsemble:
        np = _np()
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n = len(y)
        w = _weights(sample_weight, n)
        edges = [n * k // self.n_blocks for k in range(self.n_blocks + 1)]
        oof = np.full((n, len(self._factories)), np.nan)
        for k in range(1, self.n_blocks):
            lo, hi = edges[k], edges[k + 1]
            end = lo - self.gap
            if end < 2 or hi <= lo:
                continue
            for j, factory in enumerate(self._factories):
                model = factory()
                _fit_model(model, X[:end], y[:end], None if w is None else w[:end])
                oof[lo:hi, j] = _score(model, X[lo:hi])
        have = np.isfinite(oof).all(axis=1)
        if have.sum() < 2:
            raise ValueError("too few rows to build out-of-fold member scores")
        self.meta_ = self._meta()
        _fit_model(self.meta_, oof[have], y[have], None if w is None else w[have])
        self.models_ = [f() for f in self._factories]
        for model in self.models_:
            _fit_model(model, X, y, w)
        return self

    def predict(self, X: Any) -> Any:
        np = _np()
        X = np.asarray(X, dtype=float)
        stacked = np.column_stack([np.asarray(_score(m, X), dtype=float) for m in self.models_])
        return np.asarray(self.meta_.predict(stacked), dtype=float).ravel()


class DoubleEnsemble:
    """DoubleEnsemble: sample reweighting plus feature selection over ``n_sub`` sub-models.

    ``base``: model name or factory (``base_params`` are passed to :func:`model_factory` for a
    name).  Sub-model ``k`` is fitted with weights ``1 / (decay**k * h_bin + 0.1)`` (normalised
    to mean 1), where ``h`` blends ``alpha1`` times the rank of the sample's loss under the
    running ensemble and ``alpha2`` times the rank of its loss-curve trend (end-of-training loss
    over start-of-training loss; boosted regressors only), and ``h_bin`` is the mean of ``h`` in
    one of ``bins`` equal-count bins.  With ``enable_fs`` each next sub-model keeps the top
    ``sample_ratio`` share of features by shuffle importance (the rise in ensemble loss when the
    feature's group of ``fs_bins`` is permuted).  The prediction is the mean of the sub-models'
    scores.  Rows must be 2-D; stochastic parts use ``seed``.
    """

    def __init__(
        self,
        base: ModelSpec = "lightgbm",
        *,
        n_sub: int = 6,
        bins: int = 10,
        decay: float = 0.5,
        sample_ratio: float = 0.8,
        enable_fs: bool = True,
        fs_bins: int | None = None,
        alpha1: float = 1.0,
        alpha2: float = 1.0,
        n_checkpoints: int = 10,
        seed: int = 0,
        base_params: dict[str, Any] | None = None,
    ) -> None:
        for key, value in (("n_sub", n_sub), ("bins", bins), ("n_checkpoints", n_checkpoints)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be an integer >= 1")
        if not (math.isfinite(decay) and decay > 0):
            raise ValueError("decay must be positive and finite")
        if not (0.0 < sample_ratio <= 1.0):
            raise ValueError("sample_ratio must lie in (0, 1]")
        if fs_bins is not None and (isinstance(fs_bins, bool) or fs_bins < 1):
            raise ValueError("fs_bins must be an integer >= 1")
        if not (alpha1 >= 0 and alpha2 >= 0 and alpha1 + alpha2 > 0):
            raise ValueError("alpha1, alpha2 must be >= 0 and not both 0")
        self._factory = _resolve(base, **(base_params or {}))
        self.n_sub, self.bins, self.decay = n_sub, bins, decay
        self.sample_ratio, self.enable_fs, self.fs_bins = sample_ratio, enable_fs, fs_bins
        self.alpha1, self.alpha2, self.n_checkpoints, self.seed = (
            alpha1,
            alpha2,
            n_checkpoints,
            seed,
        )

    # ---------------------------------------------------------------- pieces

    def _loss_curve(self, model: Any, X: Any, y: Any) -> Any:
        """Per-sample squared error at ``n_checkpoints`` boosting stages, or ``None``."""
        np = _np()
        if hasattr(model, "predict_proba"):
            return None
        stages: list[Any] = []
        if hasattr(model, "staged_predict"):
            staged = list(model.staged_predict(X))
            picks = np.unique(np.linspace(0, len(staged) - 1, self.n_checkpoints).astype(int))
            stages = [np.asarray(staged[i], dtype=float) for i in picks]
        elif type(model).__name__ == "LGBMRegressor" and getattr(model, "n_estimators", 0) >= 2:
            total = int(model.n_estimators)
            picks = np.unique(np.linspace(1, total, self.n_checkpoints).astype(int))
            stages = [
                np.asarray(model.predict(X, num_iteration=int(i)), dtype=float) for i in picks
            ]
        if len(stages) < 2:
            return None
        return np.column_stack([(s - y) ** 2 for s in stages])

    def _reweight(self, loss: Any, curve: Any, k: int) -> Any:
        np = _np()
        n = len(loss)
        h = self.alpha1 * _rank(loss) / n
        if curve is not None and self.alpha2 > 0:
            ranks = np.column_stack([_rank(curve[:, j]) / n for j in range(curve.shape[1])])
            m = max(1, int(round(0.1 * curve.shape[1])))
            start, end = ranks[:, :m].mean(axis=1), ranks[:, -m:].mean(axis=1)
            h = h + self.alpha2 * _rank(end / np.maximum(start, 1e-12)) / n
        bin_of = np.minimum((_rank(h) * self.bins / n).astype(int), self.bins - 1)
        averaged = np.zeros(self.bins)
        for b in range(self.bins):
            members = bin_of == b
            if members.any():
                averaged[b] = h[members].mean()
        w = 1.0 / (self.decay**k * averaged[bin_of] + 0.1)
        return w / w.mean()

    def _ensemble(self, X: Any, subs: list[tuple[Any, Any]]) -> Any:
        np = _np()
        total = np.zeros(len(X))
        for cols, model in subs:
            total = total + np.asarray(_score(model, _take(X, cols)), dtype=float)
        return total / len(subs)

    def _select(self, X: Any, y: Any, subs: list[tuple[Any, Any]], k: int) -> Any:
        np = _np()
        n_features = X.shape[1]
        keep = max(1, math.ceil(self.sample_ratio * n_features))
        if keep >= n_features:
            return np.arange(n_features)
        rng = np.random.default_rng(self.seed + 7919 * k)
        n_groups = min(self.fs_bins or min(n_features, 10), n_features)
        order = rng.permutation(n_features)
        groups = np.array_split(order, n_groups)
        base_loss = float(((self._ensemble(X, subs) - y) ** 2).mean())
        importance = np.zeros(n_features)
        for group in groups:
            shuffled = X.copy()
            shuffled[:, group] = X[rng.permutation(len(X))][:, group]
            importance[group] = (
                float(((self._ensemble(shuffled, subs) - y) ** 2).mean()) - base_loss
            )
        tiebreak = np.empty(n_features)
        tiebreak[order] = np.arange(n_features)
        ranked = np.lexsort((tiebreak, -importance))
        return np.sort(ranked[:keep])

    # ---------------------------------------------------------------- estimator API

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DoubleEnsemble:
        np = _np()
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        user = _weights(sample_weight, len(y))
        w: Any = None  # ensemble-derived weights; None = uniform (first sub-model)
        cols = np.arange(X.shape[1])
        subs: list[tuple[Any, Any]] = []
        for k in range(self.n_sub):
            used = user if w is None else (w if user is None else w * user)
            model = self._factory()
            _fit_model(model, _take(X, cols), y, used)
            subs.append((cols, model))
            if k == self.n_sub - 1:
                break
            loss = (self._ensemble(X, subs) - y) ** 2
            w = self._reweight(loss, self._loss_curve(model, _take(X, cols), y), k + 1)
            if self.enable_fs:
                cols = self._select(X, y, subs, k + 1)
        self.subs_ = subs
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> Any:
        np = _np()
        return self._ensemble(np.asarray(X, dtype=float), self.subs_)

    @property
    def feature_importances_(self) -> Any:
        """Mean of the sub-models' normalised importances (0 for features a sub-model dropped).

        A tree sub-model counts by the rule of :func:`vietquant.ml.importance.mdi` (LightGBM and
        XGBoost by total split gain, not split counts), a linear one by ``|coef|``.
        """
        np = _np()
        total, used = np.zeros(self.n_features_in_), 0
        for cols, model in self.subs_:
            if hasattr(model, "feature_importances_"):
                vectors = _impurity_vectors(model)
                raw = np.mean(vectors, axis=0) if vectors else np.zeros(len(cols))
            elif hasattr(model, "coef_"):
                raw = np.abs(np.asarray(model.coef_, dtype=float).ravel())
            else:
                continue
            if raw.sum() > 0:
                total[cols] += raw / raw.sum()
            used += 1
        if not used:
            raise AttributeError("no sub-model exposes feature importances")
        return total / used


def average_ensemble_factory(
    models: Sequence[ModelSpec], weights: Sequence[float] | None = None
) -> ModelFactory:
    """Factory of :class:`AveragingEnsemble`."""
    AveragingEnsemble(models, weights)  # validate eagerly
    return lambda: AveragingEnsemble(models, weights)


def stacking_ensemble_factory(
    models: Sequence[ModelSpec], meta: ModelSpec = "ridge", *, n_blocks: int = 4, gap: int = 0
) -> ModelFactory:
    """Factory of :class:`StackingEnsemble`."""
    StackingEnsemble(models, meta, n_blocks=n_blocks, gap=gap)
    return lambda: StackingEnsemble(models, meta, n_blocks=n_blocks, gap=gap)


def double_ensemble_factory(**params: Any) -> ModelFactory:
    """Factory of :class:`DoubleEnsemble` (``base="lightgbm"``, ``n_sub=6`` ... as its init)."""
    DoubleEnsemble(**params)
    return lambda: DoubleEnsemble(**params)


__all__ = [
    "AveragingEnsemble",
    "DoubleEnsemble",
    "StackingEnsemble",
    "average_ensemble_factory",
    "double_ensemble_factory",
    "stacking_ensemble_factory",
]
