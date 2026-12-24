"""Honest feature importance: MDI, MDA, SFI and clustered variants (López de Prado, AFML ch. 8).

* :func:`mdi` / :func:`clustered_mdi`: mean decrease in impurity of a *fitted* tree ensemble
  (in-sample, biased towards high-cardinality and correlated features).
* :func:`mda` / :func:`clustered_mda`: mean decrease in out-of-sample score when a feature (or a
  whole cluster, jointly) is permuted inside the test fold of purged splits
  (:func:`vietquant.ml.purged_kfold`).  Seeded; substitution effects are handled by permuting a
  cluster of correlated features together.
* :func:`sfi`: out-of-sample score of a model trained on one feature alone (no substitution
  effects, but no interaction effects either).
* :func:`onc` / :func:`feature_correlation`: optimal number of clusters (k-means on the
  correlation distance, silhouette quality, AFML ch. 4.2 base clustering plus the redo step) in
  pure Python.

Scores are *higher is better*: ``neg_mse``, ``ic`` (Spearman), ``accuracy`` and ``log_loss``
(the negative log loss; needs ``predict_proba``).  Importance of a feature is the baseline score
minus the permuted score, averaged over repeats and then folds; ``std_err`` is the standard
error across folds.  Models come from a zero-argument factory (see
:func:`vietquant.ml.model_factory`); fitting needs the ``[ml]`` extra, everything else is
standard library.  ``mdi`` works on any fitted tree ensemble that exposes ``estimators_`` or
``feature_importances_``: a bagged ensemble is the mean over its members (AFML), each member
resolved by the same rules; a boosted model weights each stage by its impurity decrease
(scikit-learn's rule; LightGBM and XGBoost models, found by class ancestry, by total gain).
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.features.factors import spearman
from vietquant.ml.cv import Split, _count, _finite_number, _numpy
from vietquant.tables import Table

SCORINGS = ("neg_mse", "ic", "accuracy", "log_loss")
_EPS = 1e-15


# --------------------------------------------------------------------------- clustering


@dataclass(frozen=True, slots=True)
class FeatureClusters:
    """Result of :func:`onc`.

    ``labels[i]`` is the cluster of ``names[i]``; ``silhouette`` the per-feature silhouette
    scores; ``quality`` the mean over clusters of ``mean/std`` of the silhouette scores.
    """

    names: tuple[str, ...]
    labels: tuple[int, ...]
    silhouette: tuple[float, ...]
    quality: float

    def as_mapping(self) -> dict[str, list[str]]:
        """``{"C0": [...], "C1": [...]}`` with clusters ordered by their first feature."""
        groups: dict[int, list[str]] = {}
        for name, label in zip(self.names, self.labels, strict=True):
            groups.setdefault(label, []).append(name)
        return {f"C{i}": members for i, members in enumerate(groups.values())}


def feature_correlation(
    panel: Table, features: Sequence[str]
) -> tuple[tuple[str, ...], list[list[float]]]:
    """Pearson correlation matrix of ``features`` over rows where all of them are finite."""
    if len(features) < 2:
        raise ValueError("at least two features are needed")
    for f in features:
        if f not in panel:
            raise ValueError(f"panel is missing column {f!r}")
    cols = [panel[f] for f in features]
    rows = [i for i in range(len(cols[0])) if all(_finite_number(c[i]) for c in cols)]
    if len(rows) < 3:
        raise ValueError("fewer than 3 rows have all features finite")
    data = [[float(c[i]) for i in rows] for c in cols]
    means = [math.fsum(d) / len(d) for d in data]
    centred = [[x - m for x in d] for d, m in zip(data, means, strict=True)]
    norms = [math.sqrt(math.fsum(x * x for x in d)) for d in centred]
    if any(n == 0.0 for n in norms):
        raise ValueError("a feature is constant; its correlation is undefined")
    p = len(features)
    corr = [[1.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i + 1, p):
            r = math.fsum(a * b for a, b in zip(centred[i], centred[j], strict=True))
            corr[i][j] = corr[j][i] = max(-1.0, min(1.0, r / (norms[i] * norms[j])))
    return tuple(features), corr


def _euclid(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def _kmeans(points: list[list[float]], k: int, rng: random.Random, n_init: int) -> list[int]:
    """Lloyd's k-means with k-means++ seeding; best inertia of ``n_init`` restarts."""
    n, dim = len(points), len(points[0])
    best: tuple[float, list[int]] | None = None
    for _ in range(n_init):
        centers = [points[rng.randrange(n)]]
        while len(centers) < k:
            d2 = [
                min(sum((x - c) ** 2 for x, c in zip(p, ctr, strict=True)) for ctr in centers)
                for p in points
            ]
            total = sum(d2)
            if total <= 0.0:
                centers.append(points[rng.randrange(n)])
                continue
            r, acc = rng.random() * total, 0.0
            for idx, w in enumerate(d2):
                acc += w
                if acc >= r:
                    centers.append(points[idx])
                    break
            else:
                centers.append(points[-1])
        labels = [-1] * n
        for _ in range(100):
            new = [
                min(
                    range(k),
                    key=lambda c, p=p: sum(
                        (x - y) ** 2 for x, y in zip(p, centers[c], strict=True)
                    ),
                )
                for p in points
            ]
            if new == labels:
                break
            labels = new
            for c in range(k):
                members = [points[i] for i in range(n) if labels[i] == c]
                if members:
                    centers[c] = [sum(m[d] for m in members) / len(members) for d in range(dim)]
        inertia = sum(
            sum((x - y) ** 2 for x, y in zip(points[i], centers[labels[i]], strict=True))
            for i in range(n)
        )
        if best is None or inertia < best[0]:
            best = (inertia, labels)
    assert best is not None
    return best[1]


def _silhouette(dist: list[list[float]], labels: list[int]) -> list[float]:
    members: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        members.setdefault(c, []).append(i)
    out = []
    for i, c in enumerate(labels):
        own = members[c]
        if len(own) == 1:
            out.append(0.0)
            continue
        a = sum(dist[i][j] for j in own if j != i) / (len(own) - 1)
        b = min(sum(dist[i][j] for j in m) / len(m) for o, m in members.items() if o != c)
        top = max(a, b)
        out.append(0.0 if top == 0.0 else (b - a) / top)
    return out


def _quality(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean, sd = statistics.fmean(values), statistics.stdev(values)
    if sd < 1e-12:
        return math.inf if mean > 0 else 0.0
    return mean / sd


def _base_clustering(
    dist_rows: list[list[float]], max_k: int, n_init: int, rng: random.Random
) -> tuple[list[int], list[float]]:
    n = len(dist_rows)
    if n < 3:
        return [0] * n, [0.0] * n
    pair = [[_euclid(a, b) for b in dist_rows] for a in dist_rows]
    best: tuple[float, list[int], list[float]] | None = None
    for k in range(2, min(max_k, n - 1) + 1):
        labels = _kmeans(dist_rows, k, rng, n_init)
        if len(set(labels)) < 2:
            continue
        silh = _silhouette(pair, labels)
        stat = _quality(silh)
        if best is None or stat > best[0]:
            best = (stat, labels, silh)
    if best is None:
        return [0] * n, [0.0] * n
    return best[1], best[2]


def _cluster_qualities(labels: list[int], silh: list[float]) -> dict[int, float]:
    groups: dict[int, list[float]] = {}
    for c, s in zip(labels, silh, strict=True):
        groups.setdefault(c, []).append(s)
    return {c: _quality(v) for c, v in groups.items()}


def _top(
    dist: list[list[float]], index: list[int], max_k: int, n_init: int, rng: random.Random
) -> tuple[list[int], list[float]]:
    """AFML ``clusterKMeansTop`` on the features ``index`` of the distance matrix ``dist``."""
    rows = [[dist[i][j] for j in index] for i in index]
    labels, silh = _base_clustering(rows, max_k, n_init, rng)
    qual = _cluster_qualities(labels, silh)
    finite = [q for q in qual.values() if math.isfinite(q)]
    mean_q = statistics.fmean(finite) if finite else 0.0
    redo = [c for c, q in qual.items() if q < mean_q]
    if len(redo) <= 1 or len(qual) <= 1:
        return labels, silh
    members = [i for i, c in enumerate(labels) if c in redo]
    sub_labels, sub_silh = _top(dist, [index[i] for i in members], max_k, n_init, rng)
    kept = {c: q for c, q in qual.items() if c not in redo}
    sub_qual = _cluster_qualities(sub_labels, sub_silh)
    new_values = [q for q in (*kept.values(), *sub_qual.values()) if math.isfinite(q)]
    new_mean = statistics.fmean(new_values) if new_values else 0.0
    if new_mean <= mean_q:
        return labels, silh
    next_label = max(labels) + 1
    mapped = {c: next_label + c for c in set(sub_labels)}
    merged_labels, merged_silh = list(labels), list(silh)
    for pos, i in enumerate(members):
        merged_labels[i] = mapped[sub_labels[pos]]
        merged_silh[i] = sub_silh[pos]
    return merged_labels, merged_silh


def onc(
    corr: Sequence[Sequence[float]],
    names: Sequence[str] | None = None,
    *,
    max_k: int | None = None,
    n_init: int = 10,
    seed: int = 0,
) -> FeatureClusters:
    """Optimal number of clusters for a correlation matrix (AFML ch. 4.2, pure Python).

    Features are the rows of the correlation *distance* ``sqrt((1 - rho) / 2)``; for each
    ``k`` in ``2..max_k`` (default ``n // 2``) k-means is run ``n_init`` times and the
    clustering with the best silhouette quality (``mean / std`` of the silhouette scores) wins.
    Clusters whose quality is below average are then re-clustered on their own and the result is
    kept if it raises the average quality.  Deterministic for a given ``seed``.
    """
    n = len(corr)
    if n < 1 or any(len(row) != n for row in corr):
        raise ValueError("corr must be a non-empty square matrix")
    labels_in = tuple(names) if names is not None else tuple(f"f{i}" for i in range(n))
    if len(labels_in) != n or len(set(labels_in)) != n:
        raise ValueError("names must be unique and match corr")
    _count(n_init, "n_init", 1)
    max_k = max(2, n // 2) if max_k is None else _count(max_k, "max_k", 2)
    dist = [
        [math.sqrt(max(0.0, (1.0 - float(corr[i][j])) / 2.0)) for j in range(n)] for i in range(n)
    ]
    rng = random.Random(seed)
    labels, silh = _top(dist, list(range(n)), max_k, n_init, rng)
    order: dict[int, int] = {}
    for c in labels:
        order.setdefault(c, len(order))
    final = [order[c] for c in labels]
    qual = _cluster_qualities(final, silh)
    finite = [q for q in qual.values() if math.isfinite(q)]
    return FeatureClusters(
        labels_in, tuple(final), tuple(silh), statistics.fmean(finite) if finite else 0.0
    )


def _as_clusters(
    clusters: Mapping[str, Sequence[str]] | FeatureClusters, features: Sequence[str]
) -> dict[str, list[str]]:
    mapping = clusters.as_mapping() if isinstance(clusters, FeatureClusters) else clusters
    out: dict[str, list[str]] = {}
    seen: set[str] = set()
    for name, members in mapping.items():
        members = list(members)
        if not members:
            raise ValueError(f"cluster {name!r} is empty")
        for m in members:
            if m not in features:
                raise ValueError(f"cluster {name!r} lists unknown feature {m!r}")
            if m in seen:
                raise ValueError(f"feature {m!r} belongs to more than one cluster")
            seen.add(m)
        out[str(name)] = members
    missing = [f for f in features if f not in seen]
    if missing:
        raise ValueError(f"features without a cluster: {', '.join(missing)}")
    return out


# --------------------------------------------------------------------------- MDI


def _library(model: Any) -> str:
    """``lightgbm``, ``xgboost`` or ``catboost`` when ``model`` derives from that library's
    scikit-learn model class (a raw ``Booster`` does not), else ``""``."""
    for cls in type(model).__mro__:
        module = cls.__module__
        if module in ("lightgbm.sklearn", "xgboost.sklearn") or module.startswith("catboost."):
            return module.partition(".")[0]
    return ""


def _impurity_vectors(model: Any) -> list[list[float]]:
    """Normalised impurity-decrease vectors of a fitted tree model; trees without a split are
    left out (a stump never splits: it says nothing).

    A bagged ensemble (a flat ``estimators_`` list of equally weighted members: random forest,
    extra trees, bagging, voting) gives one vector per member, each member resolved by this same
    rule and averaged over its own members.  Any other model gives one vector summed over its
    trees or stages: a LightGBM or XGBoost model (found by class ancestry) its total split gain,
    otherwise its ``feature_importances_`` (scikit-learn weights each gradient-boosting stage or
    AdaBoost tree by its decrease; :class:`~vietquant.ml.ensemble.DoubleEnsemble` resolves its
    sub-models by this rule).
    """
    library = _library(model)
    estimators = getattr(model, "estimators_", None)
    if library == "catboost":
        raise ValueError("CatBoost exposes no impurity decrease; use mda or sfi")
    if library == "lightgbm":
        rows = [model.booster_.feature_importance(importance_type="gain")]
    elif library == "xgboost":
        booster = model.get_booster()
        gains = booster.get_score(importance_type="total_gain")
        names = booster.feature_names or [f"f{i}" for i in range(booster.num_features())]
        rows = [[gains.get(name, 0.0) for name in names]]
    elif isinstance(estimators, list) and not hasattr(model, "estimator_weights_"):
        rows = []
        for member in estimators:
            if hasattr(member, "feature_importances_") and (inner := _impurity_vectors(member)):
                rows.append([math.fsum(col) / len(inner) for col in zip(*inner, strict=True)])
    elif hasattr(model, "feature_importances_"):
        rows = [model.feature_importances_]
    else:
        raise ValueError(
            f"{type(model).__name__} is not a tree ensemble (no estimators_ or "
            "feature_importances_); use mda or sfi"
        )
    vectors = [[float(v) for v in row] for row in rows]
    return [[v / total for v in row] for row in vectors if (total := sum(row)) > 0.0]


def _tree_vectors(model: Any, n_features: int) -> list[list[float]]:
    vectors = _impurity_vectors(model)
    if not vectors:
        raise ValueError("the model has no splits; MDI is undefined")
    if any(len(v) != n_features for v in vectors):
        raise ValueError(f"model importances do not match {n_features} features")
    return vectors


def _mean_and_se(columns: list[list[float]]) -> tuple[list[float], list[float | None]]:
    """Mean over trees (axis 0) of each column and its standard error (``None`` for one tree)."""
    n = len(columns[0])
    means = [math.fsum(col) / n for col in columns]
    if n < 2:
        return means, [None] * len(columns)
    return means, [statistics.stdev(col) / math.sqrt(n) for col in columns]


def mdi(model: Any, features: Sequence[str]) -> Table:
    """Mean decrease in impurity of a fitted tree ensemble: ``feature, importance, std_err``.

    A bagged ensemble (random forest, extra trees, bagging, voting) averages each member's
    normalised importances, trees without any split ignored (AFML), and ``std_err`` is the
    standard error across its independent members; a member that is itself an ensemble is
    resolved by these same rules.  A boosted model (gradient boosting, AdaBoost, LightGBM,
    XGBoost, :class:`~vietquant.ml.ensemble.DoubleEnsemble`) sums each stage's impurity decrease,
    so a late stage that fits little residual counts little; LightGBM and XGBoost models (and
    their subclasses) use total split gain.  Its stages are fitted one on the other, not drawn
    independently, so ``std_err`` is ``None``, as for a single tree.  CatBoost exposes no
    impurity decrease and raises, as does a raw ``Booster``.  The result is normalised to sum
    to 1.  In-sample and biased towards correlated features: prefer :func:`mda` or
    :func:`clustered_mdi`.  Rows keep the order of ``features``.
    """
    vectors = _tree_vectors(model, len(features))
    cols = [[v[j] for v in vectors] for j in range(len(features))]
    means, se = _mean_and_se(cols)
    total = sum(means)
    scale = total if total > 0 else 1.0
    return Table(
        {
            "feature": list(features),
            "importance": [m / scale for m in means],
            "std_err": [None if s is None else s / scale for s in se],
        }
    )


def clustered_mdi(
    model: Any,
    features: Sequence[str],
    clusters: Mapping[str, Sequence[str]] | FeatureClusters,
) -> Table:
    """MDI summed within clusters: ``cluster, features, importance, std_err``.

    Each tree's importances are summed over the cluster's features before averaging, so the
    cluster total does not depend on how many near-duplicate features share the credit.  Trees,
    weights and ``std_err`` follow :func:`mdi` (``None`` for a boosted model).
    """
    groups = _as_clusters(clusters, features)
    vectors = _tree_vectors(model, len(features))
    pos = {f: i for i, f in enumerate(features)}
    cols = [[sum(v[pos[m]] for m in members) for v in vectors] for members in groups.values()]
    means, se = _mean_and_se(cols)
    return Table(
        {
            "cluster": list(groups),
            "features": [",".join(members) for members in groups.values()],
            "importance": means,
            "std_err": se,
        }
    )


# --------------------------------------------------------------------------- scoring


class _Data:
    """Panel columns as numpy arrays plus the rows usable for modelling."""

    def __init__(
        self, panel: Table, features: Sequence[str], label: str, scoring: str, np: Any
    ) -> None:
        if scoring not in SCORINGS:
            raise ValueError(f"scoring must be one of {', '.join(SCORINGS)}, got {scoring!r}")
        if not features:
            raise ValueError("features must not be empty")
        if len(set(features)) != len(features):
            raise ValueError("features must be unique")
        for name in (*features, label):
            if name not in panel:
                raise ValueError(f"panel is missing column {name!r}")
        self.np = np
        self.features = list(features)
        self.scoring = scoring
        cols = [panel[f] for f in features]
        y = panel[label]
        n = len(y)
        self.ok = [
            i
            for i in range(n)
            if all(_finite_number(c[i]) for c in cols)
            and y[i] is not None
            and (scoring in ("accuracy", "log_loss") or _finite_number(y[i]))
        ]
        self.x = np.full((n, len(features)), np.nan)
        for j, c in enumerate(cols):
            self.x[:, j] = [float(v) if _finite_number(v) else np.nan for v in c]
        if scoring in ("accuracy", "log_loss"):
            self.y = np.array(list(y))
        else:
            self.y = np.array([float(v) if _finite_number(v) else np.nan for v in y])

    def rows(self, indices: Sequence[int]) -> list[int]:
        usable = set(self.ok)
        return [i for i in indices if i in usable]


def _score(model: Any, x: Any, y: Any, scoring: str, np: Any) -> float:
    if scoring == "log_loss":
        proba = model.predict_proba(x)
        index = {c: k for k, c in enumerate(model.classes_)}
        loss = 0.0
        for row, truth in zip(proba, y, strict=True):
            k = index.get(truth)
            p = float(row[k]) if k is not None else 0.0
            loss -= math.log(min(1.0 - _EPS, max(_EPS, p)))
        return -loss / len(y)
    pred = model.predict(x)
    if scoring == "accuracy":
        return float(sum(1 for a, b in zip(pred, y, strict=True) if a == b)) / len(y)
    if scoring == "neg_mse":
        return -float(np.mean((np.asarray(pred, dtype=float) - y.astype(float)) ** 2))
    ic = spearman([float(v) for v in pred], [float(v) for v in y])
    return 0.0 if ic is None else ic


def _fit(factory: Callable[[], Any], data: _Data, rows: list[int], cols: list[int]) -> Any:
    model = factory()
    model.fit(data.x[rows][:, cols], data.y[rows])
    return model


def _check_splits(splits: Sequence[Split]) -> None:
    if not splits:
        raise ValueError("splits must not be empty")


def _summarise(per_fold: list[list[float]]) -> tuple[list[float], list[float]]:
    """Mean and standard error over folds for each column (``per_fold[fold][column]``)."""
    n = len(per_fold)
    cols = list(zip(*per_fold, strict=True))
    means = [math.fsum(c) / n for c in cols]
    se = [statistics.stdev(c) / math.sqrt(n) if n > 1 else 0.0 for c in cols]
    return means, se


# --------------------------------------------------------------------------- MDA / SFI


def clustered_mda(
    panel: Table,
    features: Sequence[str],
    label: str,
    factory: Callable[[], Any],
    clusters: Mapping[str, Sequence[str]] | FeatureClusters,
    *,
    splits: Sequence[Split],
    n_repeat: int = 5,
    scoring: str = "neg_mse",
    seed: int = 0,
) -> Table:
    """Clustered mean decrease in accuracy: ``cluster, features, importance, std_err``.

    For every split a model is fitted on the (already purged) training rows and scored on the
    test rows; then each cluster's columns are permuted *together* (one row permutation per
    cluster, repeat and fold) and the score drop is recorded.  The permutation depends only on
    ``(seed, fold, repeat, cluster name)``, so duplicating a feature inside its cluster does not
    change the permutation, and the cluster importance is insensitive to the duplicates.
    """
    np = _numpy()
    _check_splits(splits)
    _count(n_repeat, "n_repeat", 1)
    data = _Data(panel, features, label, scoring, np)
    groups = _as_clusters(clusters, features)
    pos = {f: i for i, f in enumerate(features)}
    all_cols = list(range(len(features)))
    per_fold: list[list[float]] = []
    for fold, sp in enumerate(splits):
        train, test = data.rows(sp.train), data.rows(sp.test)
        if not train or not test:
            raise ValueError(f"split {sp.fold} has no usable train or test rows")
        model = _fit(factory, data, train, all_cols)
        x_test, y_test = data.x[test], data.y[test]
        base = _score(model, x_test, y_test, scoring, np)
        drops = []
        for name, members in groups.items():
            cols = [pos[m] for m in members]
            total = 0.0
            for rep in range(n_repeat):
                rng = random.Random(f"{seed}:{fold}:{rep}:{name}")
                perm = list(range(len(test)))
                rng.shuffle(perm)
                shuffled = x_test.copy()
                shuffled[:, cols] = x_test[perm][:, cols]
                total += base - _score(model, shuffled, y_test, scoring, np)
            drops.append(total / n_repeat)
        per_fold.append(drops)
    means, se = _summarise(per_fold)
    return Table(
        {
            "cluster": list(groups),
            "features": [",".join(m) for m in groups.values()],
            "importance": means,
            "std_err": se,
        }
    )


def mda(
    panel: Table,
    features: Sequence[str],
    label: str,
    factory: Callable[[], Any],
    *,
    splits: Sequence[Split],
    n_repeat: int = 5,
    scoring: str = "neg_mse",
    seed: int = 0,
) -> Table:
    """Mean decrease in accuracy by out-of-sample permutation: ``feature, importance, std_err``.

    Importance is ``baseline score - permuted score`` on the test rows of each split (see
    :func:`clustered_mda`, of which this is the one-feature-per-cluster case), averaged over
    ``n_repeat`` permutations and the splits.  Informative features score clearly above 0, pure
    noise about 0 (it can be slightly negative).  Rows keep the order of ``features``.
    """
    result = clustered_mda(
        panel,
        features,
        label,
        factory,
        {f: [f] for f in features},
        splits=splits,
        n_repeat=n_repeat,
        scoring=scoring,
        seed=seed,
    )
    return Table(
        {
            "feature": list(result["cluster"]),
            "importance": list(result["importance"]),
            "std_err": list(result["std_err"]),
        }
    )


def sfi(
    panel: Table,
    features: Sequence[str],
    label: str,
    factory: Callable[[], Any],
    *,
    splits: Sequence[Split],
    scoring: str = "neg_mse",
) -> Table:
    """Single-feature importance: ``feature, score, std_err``.

    Each feature alone trains a model on every split's training rows and is scored on its test
    rows; ``score`` is the mean out-of-sample score over splits (higher is better; compare with
    the same model on no information, e.g. 0 for ``ic`` or the label variance for ``neg_mse``).
    """
    np = _numpy()
    _check_splits(splits)
    data = _Data(panel, features, label, scoring, np)
    per_fold: list[list[float]] = []
    for sp in splits:
        train, test = data.rows(sp.train), data.rows(sp.test)
        if not train or not test:
            raise ValueError(f"split {sp.fold} has no usable train or test rows")
        scores = []
        for j in range(len(features)):
            model = _fit(factory, data, train, [j])
            scores.append(_score(model, data.x[test][:, [j]], data.y[test], scoring, np))
        per_fold.append(scores)
    means, se = _summarise(per_fold)
    return Table({"feature": list(features), "score": means, "std_err": se})
