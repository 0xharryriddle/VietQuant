"""Out-of-distribution gating: abstain where a prediction extrapolates beyond the training data.

* :func:`dissimilarity_index` is FreqAI's DI.  For training features ``T`` (n >= 2 rows) and a
  probe ``x``: ``d_bar`` is the mean Euclidean distance over the ``n (n - 1)`` ordered pairs of
  distinct rows (FreqAI's ``compute_distances`` drops the zero diagonal) and
  ``DI(x) = min_i |x - T_i| / d_bar``.  ``DI = 0`` on a training point; ``DI = 1`` is one
  average-pairwise-distance away from the nearest one.
  Features should be on comparable scales (use a ``scaler`` in the walk-forward).
* :class:`DIGate`, :class:`IsolationForestGate` and :class:`OneClassSVMGate` share one API:
  ``fit(X)`` (sets ``train_inliers_``), ``inlier_mask(X)`` and ``score(X)`` (higher = more
  unusual).  The DI cutoff is a fixed ``threshold`` or ``mean + sigma * std`` of the training
  rows' leave-one-out DI.
* :class:`GatedModel` wraps any estimator: it drops detected outliers from the training set
  (unless that would drop more than ``outlier_protection_pct`` percent, then the detector is
  ignored, as in FreqAI) and returns ``NaN`` for out-of-distribution rows at predict time.
  :func:`~vietquant.ml.fit_predict_walk_forward` treats ``NaN`` as "no prediction" (an
  abstention, counted in ``folds.abstained``), and a strategy simply has no signal there.

Uses NumPy (and scikit-learn for the isolation forest / SVM) imported lazily (``vietquant[ml]``).
Limits: DI is O(n^2) in training rows, so above ``max_train`` rows a seeded random subset
serves as the reference set.
"""

from __future__ import annotations

import math
from typing import Any

from vietquant.ml.models import ModelFactory, _fit_model, _import, _score, model_factory

_CHUNK = 4_000_000  # floats per distance block


def _np() -> Any:
    return _import("numpy", "numpy")


def _matrix(X: Any) -> Any:
    np = _np()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2-D array")
    if not np.isfinite(X).all():
        raise ValueError("X must be finite")
    return X


def _reference(X: Any, max_train: int, seed: int) -> Any:
    if len(X) <= max_train:
        return X
    np = _np()
    pick = np.sort(np.random.default_rng(seed).choice(len(X), size=max_train, replace=False))
    return X[pick]


def _distances(ref: Any, X: Any) -> Any:
    """Euclidean distance from every row of ``X`` to every row of ``ref`` (chunked, exact)."""
    np = _np()
    out = np.empty((len(X), len(ref)))
    step = max(1, _CHUNK // max(1, len(ref) * ref.shape[1]))
    for a in range(0, len(X), step):
        diff = X[a : a + step, None, :] - ref[None, :, :]
        out[a : a + step] = np.sqrt((diff * diff).sum(axis=2))
    return out


def _mean_pairwise(ref: Any) -> float:
    """Mean distance between distinct rows (the zero diagonal left out, as FreqAI)."""
    np = _np()
    total = 0.0
    step = max(1, _CHUNK // max(1, len(ref) * ref.shape[1]))
    for a in range(0, len(ref), step):
        diff = ref[a : a + step, None, :] - ref[None, :, :]
        total += float(np.sqrt((diff * diff).sum(axis=2)).sum())
    return total / (len(ref) * (len(ref) - 1))


def dissimilarity_index(train: Any, x: Any, *, max_train: int = 2000, seed: int = 0) -> Any:
    """FreqAI dissimilarity index of each row of ``x`` against ``train`` (see module docs).

    ``train`` (at least 2 rows) and ``x`` are 2-D (rows by features); returns a 1-D array.
    Raises when all training rows coincide (``d_bar = 0``).
    """
    ref = _reference(_matrix(train), max_train, seed)
    if len(ref) < 2:
        raise ValueError("need at least 2 training rows")
    probe = _matrix(x)
    if probe.shape[1] != ref.shape[1]:
        raise ValueError("train and x need the same number of columns")
    d_bar = _mean_pairwise(ref)
    if not d_bar > 0:
        raise ValueError("training rows are all identical; the dissimilarity index is undefined")
    return _distances(ref, probe).min(axis=1) / d_bar


class DIGate:
    """Dissimilarity-index gate: inlier iff ``DI <= cutoff``.

    ``threshold`` fixes the cutoff; otherwise it is ``mean + sigma * std`` of the training rows'
    leave-one-out DI (nearest *other* training row over ``d_bar``).
    """

    def __init__(
        self,
        threshold: float | None = None,
        *,
        sigma: float = 2.0,
        max_train: int = 2000,
        seed: int = 0,
    ) -> None:
        if threshold is not None and not (math.isfinite(threshold) and threshold > 0):
            raise ValueError("threshold must be positive and finite")
        if not (math.isfinite(sigma) and sigma >= 0):
            raise ValueError("sigma must be >= 0 and finite")
        if isinstance(max_train, bool) or not isinstance(max_train, int) or max_train < 2:
            raise ValueError("max_train must be an integer >= 2")
        self.threshold, self.sigma, self.max_train, self.seed = threshold, sigma, max_train, seed

    def fit(self, X: Any) -> DIGate:
        np = _np()
        ref = _reference(_matrix(X), self.max_train, self.seed)
        if len(ref) < 2:
            raise ValueError("need at least 2 training rows")
        self.ref_ = ref
        d_bar = _mean_pairwise(ref)
        if not d_bar > 0:
            raise ValueError(
                "training rows are all identical; the dissimilarity index is undefined"
            )
        self.d_bar_ = d_bar
        dist = _distances(ref, ref)
        np.fill_diagonal(dist, np.inf)
        train_di = dist.min(axis=1) / d_bar
        self.cutoff_ = (
            self.threshold
            if self.threshold is not None
            else float(train_di.mean() + self.sigma * train_di.std())
        )
        full = _matrix(X)
        self.train_inliers_ = (
            self.score(full) <= self.cutoff_
            if len(full) != len(ref)
            else (train_di <= self.cutoff_)
        )
        return self

    def score(self, X: Any) -> Any:
        """DI of each row (higher = further from the training data)."""
        return _distances(self.ref_, _matrix(X)).min(axis=1) / self.d_bar_

    def inlier_mask(self, X: Any) -> Any:
        return self.score(X) <= self.cutoff_


class IsolationForestGate:
    """Isolation-forest gate (scikit-learn): ``contamination`` is the training outlier share."""

    def __init__(
        self, contamination: float = 0.1, *, n_estimators: int = 100, seed: int = 0
    ) -> None:
        if not (0.0 < contamination < 0.5):
            raise ValueError("contamination must lie in (0, 0.5)")
        self.contamination, self.n_estimators, self.seed = contamination, n_estimators, seed

    def fit(self, X: Any) -> IsolationForestGate:
        cls = _import("sklearn.ensemble", "scikit-learn").IsolationForest
        X = _matrix(X)
        self.model_ = cls(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.seed,
            n_jobs=1,
        ).fit(X)
        self.train_inliers_ = self.inlier_mask(X)
        return self

    def score(self, X: Any) -> Any:
        return -self.model_.score_samples(_matrix(X))

    def inlier_mask(self, X: Any) -> Any:
        return self.model_.predict(_matrix(X)) == 1


class OneClassSVMGate:
    """One-class SVM gate (scikit-learn, RBF kernel); ``nu`` bounds the training outlier share."""

    def __init__(self, nu: float = 0.1, *, gamma: str | float = "scale") -> None:
        if not (0.0 < nu <= 1.0):
            raise ValueError("nu must lie in (0, 1]")
        self.nu, self.gamma = nu, gamma

    def fit(self, X: Any) -> OneClassSVMGate:
        cls = _import("sklearn.svm", "scikit-learn").OneClassSVM
        X = _matrix(X)
        self.model_ = cls(nu=self.nu, gamma=self.gamma).fit(X)
        self.train_inliers_ = self.inlier_mask(X)
        return self

    def score(self, X: Any) -> Any:
        return -self.model_.decision_function(_matrix(X))

    def inlier_mask(self, X: Any) -> Any:
        return self.model_.predict(_matrix(X)) == 1


_GATES = {"di": DIGate, "isolation_forest": IsolationForestGate, "svm": OneClassSVMGate}


class GatedModel:
    """Estimator wrapper that abstains (``NaN``) on out-of-distribution rows.

    ``fit(X, y, sample_weight=None)`` fits ``gate`` on ``X``, removes its training outliers
    (kept intact if they exceed ``outlier_protection_pct`` percent of the rows) and fits the
    base model on the rest.  ``predict(X)`` is the base score (``P(1)`` for classifiers) where
    the gate says inlier and ``NaN`` elsewhere.  ``n_dropped_`` records the removed rows.
    """

    def __init__(
        self, base: ModelFactory, gate: Any, *, outlier_protection_pct: float = 30.0
    ) -> None:
        if not (0.0 <= outlier_protection_pct <= 100.0):
            raise ValueError("outlier_protection_pct must lie in [0, 100]")
        self._base, self._gate, self.outlier_protection_pct = base, gate, outlier_protection_pct

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> GatedModel:
        np = _np()
        X, y = _matrix(X), np.asarray(y, dtype=float)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.gate_ = self._gate().fit(X)
        keep = np.asarray(self.gate_.train_inliers_, dtype=bool)
        if 100.0 * (1.0 - keep.mean()) > self.outlier_protection_pct:
            keep = np.ones(len(X), dtype=bool)
        self.n_dropped_ = int((~keep).sum())
        self.model_ = self._base()
        _fit_model(self.model_, X[keep], y[keep], None if w is None else w[keep])
        return self

    def predict(self, X: Any) -> Any:
        np = _np()
        X = np.asarray(X, dtype=float)
        score = np.asarray(_score(self.model_, X), dtype=float)
        return np.where(self.gate_.inlier_mask(X), score, np.nan)


def gated_factory(
    base: str | ModelFactory,
    gate: str = "di",
    *,
    outlier_protection_pct: float = 30.0,
    **gate_params: Any,
) -> ModelFactory:
    """Factory of :class:`GatedModel`: ``base`` is a model name or factory, ``gate`` one of
    ``di``, ``isolation_forest``, ``svm`` and ``gate_params`` its constructor arguments."""
    if gate not in _GATES:
        raise ValueError(f"unknown gate {gate!r}; choose from {', '.join(_GATES)}")
    base_factory = model_factory(base) if isinstance(base, str) else base
    cls = _GATES[gate]
    cls(**gate_params)  # validate eagerly
    return lambda: GatedModel(
        base_factory, lambda: cls(**gate_params), outlier_protection_pct=outlier_protection_pct
    )


__all__ = [
    "DIGate",
    "GatedModel",
    "IsolationForestGate",
    "OneClassSVMGate",
    "dissimilarity_index",
    "gated_factory",
]
