"""Hierarchical portfolio allocation: linkage, distances, HERC, NCO, Schur, seriation.

Pure Python agglomerative clustering (``O(N³)``, fine for a few hundred assets).  Distances are
computed from a ``T x N`` return matrix (:func:`distance_matrix`); :func:`linkage` and
:func:`cut_tree` work on any distance matrix.  Allocators return the shared
:class:`~vietquant.portfolio.optimize.Allocation`: :func:`herc` (Raffinot's Hierarchical Equal
Risk Contribution with variance / CVaR / MAD risk), :func:`nco` (López de Prado's Nested Clustered
Optimisation using the optimisers in :mod:`~vietquant.portfolio.optimize`) and
:func:`schur_complementary` (recursive bisection on Schur-augmented blocks).  Every allocator
accepts a ``clusters`` prior (for example sectors) instead of a data-driven cut.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

from vietquant.numerics.linalg import (
    check_covariance,
    eigh,
    inv_spd,
    matmul,
    transpose,
)
from vietquant.portfolio.covariance import cov_to_corr, sample_covariance
from vietquant.portfolio.optimize import Allocation, Constraints, optimize
from vietquant.portfolio.risk import historical_cvar, portfolio_returns

Matrix = list[list[float]]

__all__ = [
    "DISTANCES",
    "LINKAGES",
    "Merge",
    "choose_n_clusters",
    "cluster",
    "cut_tree",
    "distance_matrix",
    "herc",
    "leaf_order",
    "linkage",
    "nco",
    "schur_complementary",
    "seriation",
]

DISTANCES = ("pearson", "spearman", "kendall", "vi", "dcorr")
LINKAGES = ("single", "complete", "average", "ward")


# ----------------------------------------------------------------------------------------
# Distances
# ----------------------------------------------------------------------------------------


def _rows(returns: Sequence[Sequence[float]], minimum: int = 3) -> list[list[float]]:
    rows = [[float(v) for v in r] for r in returns]
    if len(rows) < minimum:
        raise ValueError(f"need at least {minimum} return rows, got {len(rows)}")
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("returns must be a rectangular T x N matrix with N >= 1")
    if not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("returns must be finite")
    return rows


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    ma, mb = math.fsum(a) / n, math.fsum(b) / n
    sab = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    saa = math.fsum((x - ma) ** 2 for x in a)
    sbb = math.fsum((y - mb) ** 2 for y in b)
    if saa <= 0 or sbb <= 0:
        return 0.0
    return max(-1.0, min(1.0, sab / math.sqrt(saa * sbb)))


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = rank
        i = j + 1
    return out


def _kendall(a: Sequence[float], b: Sequence[float]) -> float:
    """Kendall's tau-b in ``O(T²)``."""
    n = len(a)
    conc = disc = ties_a = ties_b = 0
    for i, j in combinations(range(n), 2):
        da, db = a[i] - a[j], b[i] - b[j]
        if da == 0 and db == 0:
            continue
        if da == 0:
            ties_a += 1
        elif db == 0:
            ties_b += 1
        elif (da > 0) == (db > 0):
            conc += 1
        else:
            disc += 1
    denom = math.sqrt((conc + disc + ties_a) * (conc + disc + ties_b))
    return 0.0 if denom == 0 else (conc - disc) / denom


def _entropy(counts: Iterable[int], total: int) -> float:
    return -sum(c / total * math.log(c / total) for c in counts if c)


def _bin(values: Sequence[float], bins: int) -> list[int]:
    lo, hi = min(values), max(values)
    if hi <= lo:
        return [0] * len(values)
    width = (hi - lo) / bins
    return [min(int((v - lo) / width), bins - 1) for v in values]


def _vi_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Normalised variation of information ``(H(a) + H(b) - 2 I) / H(a, b)`` on equal-width bins
    (bin count by López de Prado's joint rule from the correlation)."""
    n = len(a)
    rho = _pearson(a, b)
    bins = max(
        2,
        round(
            math.sqrt(1.0 + math.sqrt(1.0 + 24.0 * n / (1.0 - min(rho * rho, 0.999999))))
            / math.sqrt(2.0)
        ),
    )
    ia, ib = _bin(a, bins), _bin(b, bins)
    ca: dict[int, int] = {}
    cb: dict[int, int] = {}
    cj: dict[tuple[int, int], int] = {}
    for x, y in zip(ia, ib, strict=True):
        ca[x] = ca.get(x, 0) + 1
        cb[y] = cb.get(y, 0) + 1
        cj[(x, y)] = cj.get((x, y), 0) + 1
    ha, hb, hj = _entropy(ca.values(), n), _entropy(cb.values(), n), _entropy(cj.values(), n)
    if hj <= 0:
        return 0.0
    return max(0.0, min(1.0, (2.0 * hj - ha - hb) / hj))


def _centered_distances(x: Sequence[float]) -> list[list[float]]:
    n = len(x)
    d = [[abs(x[i] - x[j]) for j in range(n)] for i in range(n)]
    row = [math.fsum(r) / n for r in d]
    grand = math.fsum(row) / n
    return [[d[i][j] - row[i] - row[j] + grand for j in range(n)] for i in range(n)]


def _dcov(a: list[list[float]], b: list[list[float]]) -> float:
    n = len(a)
    return math.fsum(a[i][j] * b[i][j] for i in range(n) for j in range(n)) / (n * n)


def distance_matrix(returns: Sequence[Sequence[float]], distance: str = "pearson") -> Matrix:
    """Pairwise asset distances from a ``T x N`` return matrix.

    ``pearson`` / ``spearman`` / ``kendall``: ``√((1 - ρ)/2)`` with the Pearson, Spearman (rank)
    or Kendall tau-b coefficient (rank-based ones damp the shared limit-up / limit-down days of
    Vietnamese stocks).  ``vi``: normalised variation of information of binned returns.
    ``dcorr``: ``√(1 - dCor)`` with the distance correlation (Székely).  Kendall and distance
    correlation cost ``O(T²)`` per pair.
    """
    if distance not in DISTANCES:
        raise ValueError(f"distance must be one of {DISTANCES}")
    rows = _rows(returns)
    cols = [list(c) for c in zip(*rows, strict=True)]
    n = len(cols)
    out = [[0.0] * n for _ in range(n)]
    if distance == "spearman":
        cols = [_ranks(c) for c in cols]
    prepared = [_centered_distances(c) for c in cols] if distance == "dcorr" else None
    selfcov = [_dcov(m, m) for m in prepared] if prepared else []
    for i in range(n):
        for j in range(i + 1, n):
            if distance in ("pearson", "spearman"):
                d = math.sqrt(max(0.0, 0.5 * (1.0 - _pearson(cols[i], cols[j]))))
            elif distance == "kendall":
                d = math.sqrt(max(0.0, 0.5 * (1.0 - _kendall(cols[i], cols[j]))))
            elif distance == "vi":
                d = _vi_distance(cols[i], cols[j])
            else:
                assert prepared is not None
                denom = math.sqrt(selfcov[i] * selfcov[j])
                dcor = (
                    math.sqrt(max(_dcov(prepared[i], prepared[j]), 0.0) / denom)
                    if denom > 0
                    else 0.0
                )
                d = math.sqrt(max(0.0, 1.0 - dcor))
            out[i][j] = out[j][i] = d
    return out


# ----------------------------------------------------------------------------------------
# Linkage
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Merge:
    """One agglomeration step: clusters ``left`` and ``right`` (ids ``< N`` are assets, ``N + s``
    the cluster made by step ``s``) joined at ``height`` into a cluster of ``size`` assets."""

    left: int
    right: int
    height: float
    size: int


def _check_distance(dist: Sequence[Sequence[float]]) -> int:
    n = len(dist)
    if n == 0 or any(len(r) != n for r in dist):
        raise ValueError("distance matrix must be square and nonempty")
    for i in range(n):
        for j in range(n):
            v = dist[i][j]
            if not (math.isfinite(v) and v >= 0):
                raise ValueError("distances must be finite and nonnegative")
            if abs(v - dist[j][i]) > 1e-9 * (1.0 + abs(v)):
                raise ValueError("distance matrix must be symmetric")
    return n


def linkage(dist: Sequence[Sequence[float]], method: str = "single") -> list[Merge]:
    """Agglomerative clustering by Lance-Williams updates (``single``, ``complete``, ``average``
    = UPGMA, ``ward``).  Ward updates squared distances and reports ``√`` heights, so for
    Euclidean input it matches ``scipy.cluster.hierarchy.linkage``.  Ties break on the lowest
    index, so results are deterministic.  Returns ``N - 1`` merges."""
    if method not in LINKAGES:
        raise ValueError(f"method must be one of {LINKAGES}")
    n = _check_distance(dist)
    ward = method == "ward"
    d = [[float(v) ** 2 if ward else float(v) for v in r] for r in dist]
    ids = list(range(n))
    size = [1] * n
    active = list(range(n))
    merges: list[Merge] = []
    for step in range(n - 1):
        best = (math.inf, -1, -1)
        for ai, i in enumerate(active):
            di = d[i]
            for j in active[ai + 1 :]:
                if di[j] < best[0]:
                    best = (di[j], i, j)
        h, i, j = best
        a, b = sorted((ids[i], ids[j]))
        merges.append(Merge(a, b, math.sqrt(h) if ward else h, size[i] + size[j]))
        for k in active:
            if k in (i, j):
                continue
            if method == "single":
                v = min(d[i][k], d[j][k])
            elif method == "complete":
                v = max(d[i][k], d[j][k])
            elif method == "average":
                v = (size[i] * d[i][k] + size[j] * d[j][k]) / (size[i] + size[j])
            else:
                tot = size[i] + size[j] + size[k]
                v = ((size[i] + size[k]) * d[i][k] + (size[j] + size[k]) * d[j][k]
                     - size[k] * d[i][j]) / tot  # fmt: skip
            d[i][k] = d[k][i] = v
        size[i] += size[j]
        ids[i] = n + step
        active.remove(j)
    return merges


def cut_tree(merges: Sequence[Merge], n: int, k: int) -> list[int]:
    """Labels ``0..k-1`` (by order of first appearance) after undoing the last ``k - 1`` merges."""
    if not 1 <= k <= n:
        raise ValueError("k must satisfy 1 <= k <= N")
    parent = list(range(n + len(merges)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for step, m in enumerate(merges[: n - k]):
        parent[root(m.left)] = n + step
        parent[root(m.right)] = n + step
    labels: dict[int, int] = {}
    return [labels.setdefault(root(i), len(labels)) for i in range(n)]


def leaf_order(merges: Sequence[Merge], n: int) -> list[int]:
    """Left-to-right leaves of the dendrogram (quasi-diagonal order)."""
    if n == 1 or not merges:
        return list(range(n))
    children = {n + s: (m.left, m.right) for s, m in enumerate(merges)}
    order: list[int] = []
    stack = [n + len(merges) - 1]
    while stack:
        node = stack.pop()
        if node < n:
            order.append(node)
        else:
            a, b = children[node]
            stack.append(b)
            stack.append(a)
    return order


def _silhouette(dist: Sequence[Sequence[float]], labels: Sequence[int], k: int) -> float:
    n = len(labels)
    groups = [[i for i in range(n) if labels[i] == g] for g in range(k)]
    total = 0.0
    for i in range(n):
        own = groups[labels[i]]
        if len(own) == 1:
            continue
        a = sum(dist[i][j] for j in own if j != i) / (len(own) - 1)
        b = min(sum(dist[i][j] for j in g) / len(g) for gi, g in enumerate(groups)
                if gi != labels[i] and g)  # fmt: skip
        total += (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return total / n


def choose_n_clusters(
    dist: Sequence[Sequence[float]],
    merges: Sequence[Merge],
    rule: str = "gap",
    max_clusters: int | None = None,
) -> int:
    """Number of clusters in ``[2, max_clusters]`` (default ``N // 2``, at least 2).

    ``gap``: the cut just below the largest jump between consecutive merge heights
    (the dendrogram gap rule; ties choose fewer clusters).  ``silhouette``: the ``k`` with the best
    mean silhouette of the cut.  (Our own definitions; Riskfolio's two-diff gap statistic is a
    different rule.)  Fewer than three assets give 1.
    """
    n = len(dist)
    if n < 3:
        return 1
    cap = max(2, n // 2) if max_clusters is None else max_clusters
    cap = min(cap, n - 1)
    if cap < 2:
        raise ValueError("max_clusters must be at least 2")
    if rule == "gap":
        best_k, best_gap = 2, -math.inf
        for k in range(2, cap + 1):
            gap = merges[n - k].height - merges[n - k - 1].height
            if gap > best_gap + 1e-15:
                best_k, best_gap = k, gap
        return best_k
    if rule == "silhouette":
        best_k, best_score = 2, -math.inf
        for k in range(2, cap + 1):
            score = _silhouette(dist, cut_tree(merges, n, k), k)
            if score > best_score + 1e-15:
                best_k, best_score = k, score
        return best_k
    raise ValueError("n_clusters must be an integer, 'gap' or 'silhouette'")


def cluster(
    returns: Sequence[Sequence[float]],
    *,
    linkage_method: str = "ward",
    distance: str = "pearson",
    n_clusters: int | str = "gap",
    max_clusters: int | None = None,
) -> list[int]:
    """Cluster labels of the assets of a ``T x N`` return matrix (distance, linkage, cut)."""
    dist = distance_matrix(returns, distance)
    merges = linkage(dist, linkage_method)
    k = _resolve_k(dist, merges, n_clusters, max_clusters)
    return cut_tree(merges, len(dist), k)


def _resolve_k(
    dist: Sequence[Sequence[float]], merges: Sequence[Merge], n_clusters: int | str,
    max_clusters: int | None,
) -> int:  # fmt: skip
    n = len(dist)
    if isinstance(n_clusters, str):
        return choose_n_clusters(dist, merges, n_clusters, max_clusters)
    if isinstance(n_clusters, bool) or not 1 <= n_clusters <= n:
        raise ValueError("n_clusters must be an integer in [1, N], 'gap' or 'silhouette'")
    return n_clusters


def seriation(
    dist: Sequence[Sequence[float]],
    method: str = "leaf",
    *,
    linkage_method: str = "average",
    backend: str = "python",
) -> list[int]:
    """Order assets so that similar ones are adjacent.

    ``leaf``: leaf order of the dendrogram.  ``spectral``: sort by the Fiedler vector (second
    smallest eigenvector of the Laplacian of the similarity ``1 - d / max d``), Atkins et al.;
    the sign of that vector is arbitrary, so the order may come out reversed.  ``backend="numpy"``
    computes the eigenvectors with NumPy (``fast`` extra) for large ``n``; the default
    ``"python"`` is dependency-free.
    """
    n = _check_distance(dist)
    if n < 3:
        return list(range(n))
    if method == "leaf":
        return leaf_order(linkage(dist, linkage_method), n)
    if method == "spectral":
        top = max(max(r) for r in dist) or 1.0
        sim = [[1.0 - dist[i][j] / top if i != j else 0.0 for j in range(n)] for i in range(n)]
        lap = [[(sum(sim[i]) if i == j else 0.0) - sim[i][j] for j in range(n)] for i in range(n)]
        _, vectors = eigh(lap, backend=backend)
        fiedler = [vectors[i][1] for i in range(n)]
        return sorted(range(n), key=lambda i: (fiedler[i], i))
    raise ValueError("method must be 'leaf' or 'spectral'")


# ----------------------------------------------------------------------------------------
# Shared pieces
# ----------------------------------------------------------------------------------------


def _check_names(names: Sequence[str] | None, n: int) -> tuple[str, ...]:
    if names is None:
        return tuple(f"x{i}" for i in range(n))
    out = tuple(names)
    if len(out) != n or len(set(out)) != n:
        raise ValueError("names must be unique, one per asset")
    return out


def _groups_from_prior(
    clusters: Sequence[object] | Mapping[str, object], n: int, names: tuple[str, ...]
) -> list[list[int]]:
    """Cluster prior as labels per asset (sequence or ``name -> label`` mapping) or a list of
    index lists; returns groups covering every asset exactly once."""
    if isinstance(clusters, Mapping):
        missing = [s for s in names if s not in clusters]
        if missing:
            raise ValueError(f"clusters misses assets: {missing}")
        labels: Sequence[object] = [clusters[s] for s in names]
    else:
        seq = list(clusters)
        nested = [g for g in seq if isinstance(g, Sequence) and not isinstance(g, str)]
        if seq and len(nested) == len(seq):
            groups = [sorted(int(i) for i in g) for g in nested]
            flat = sorted(i for g in groups for i in g)
            if flat != list(range(n)):
                raise ValueError("cluster groups must cover every asset exactly once")
            return groups
        labels = seq
    if len(labels) != n:
        raise ValueError("clusters needs one label per asset")
    order: dict[object, list[int]] = {}
    for i, lab in enumerate(labels):
        order.setdefault(lab, []).append(i)
    return list(order.values())


def _groups(
    rows: list[list[float]],
    dist: Matrix,
    merges: list[Merge],
    n_clusters: int | str,
    max_clusters: int | None,
    prior: Sequence[object] | Mapping[str, object] | None,
    names: tuple[str, ...],
) -> list[list[int]]:
    n = len(dist)
    if prior is not None:
        return _groups_from_prior(prior, n, names)
    k = _resolve_k(dist, merges, n_clusters, max_clusters)
    labels = cut_tree(merges, n, k)
    return [[i for i in range(n) if labels[i] == g] for g in range(k)]


# ----------------------------------------------------------------------------------------
# HERC
# ----------------------------------------------------------------------------------------


class _Risk:
    """Risk of one asset and of a weight vector for ``variance`` / ``cvar`` / ``mad``."""

    def __init__(
        self, measure: str, rows: list[list[float]], cov: Matrix | None, alpha: float
    ) -> None:
        if measure not in ("variance", "cvar", "mad"):
            raise ValueError("measure must be 'variance', 'cvar' or 'mad'")
        if not 0.0 < alpha <= 0.5:
            raise ValueError("alpha must satisfy 0 < alpha <= 0.5")
        self.measure, self.rows, self.alpha = measure, rows, alpha
        self.cov = cov if cov is not None else sample_covariance(rows)
        check_covariance(self.cov)
        n = len(self.cov)
        self.asset = [self._asset(i, n) for i in range(n)]
        if any(not (r > 0 and math.isfinite(r)) for r in self.asset):
            raise ValueError(f"every asset needs a positive {measure} risk")

    def _asset(self, i: int, n: int) -> float:
        if self.measure == "variance":
            return math.sqrt(self.cov[i][i])
        w = [1.0 if k == i else 0.0 for k in range(n)]
        return self.portfolio(w)

    def portfolio(self, w: Sequence[float]) -> float:
        if self.measure == "variance":
            n = len(w)
            return sum(
                w[i] * w[j] * self.cov[i][j] for i in range(n) if w[i] for j in range(n) if w[j]
            )
        series = portfolio_returns(w, self.rows)
        if self.measure == "cvar":
            return historical_cvar(series, 1.0 - self.alpha)
        mean = math.fsum(series) / len(series)
        return math.fsum(abs(v - mean) for v in series) / len(series)

    def naive(self, members: Sequence[int]) -> list[float]:
        """Inverse-risk (naive risk parity) weights over ``members``, as a full vector."""
        inv = [1.0 / self.asset[i] for i in members]
        total = sum(inv)
        w = [0.0] * len(self.asset)
        for i, v in zip(members, inv, strict=True):
            w[i] = v / total
        return w


def _fold(
    merges: Sequence[Merge],
    n_items: int,
    members_of_item: Sequence[Sequence[int]],
    terminal: Callable[[Sequence[int]], bool],
    risk: _Risk,
) -> list[float]:
    """Bottom-up recursive bisection: a terminal node (a cluster) gets inverse-risk weights; any
    other node splits ``1 - R_left / (R_left + R_right)`` to its left child."""
    members: list[list[int]] = [list(m) for m in members_of_item]
    vec: list[list[float] | None] = [None] * (n_items + len(merges))
    for i in range(n_items):
        vec[i] = risk.naive(members[i])
    for step, m in enumerate(merges):
        node = n_items + step
        members.append(members[m.left] + members[m.right])
        if terminal(members[node]):
            vec[node] = risk.naive(members[node])
            continue
        wl, wr = vec[m.left], vec[m.right]
        assert wl is not None and wr is not None
        rl, rr = risk.portfolio(wl), risk.portfolio(wr)
        a = 1.0 - rl / (rl + rr)
        vec[node] = [a * x + (1.0 - a) * y for x, y in zip(wl, wr, strict=True)]
    root = vec[n_items + len(merges) - 1] if merges else vec[0]
    assert root is not None
    return root


def herc(
    returns: Sequence[Sequence[float]],
    *,
    cov: Sequence[Sequence[float]] | None = None,
    measure: str = "variance",
    linkage_method: str = "ward",
    distance: str = "pearson",
    n_clusters: int | str = "gap",
    max_clusters: int | None = None,
    clusters: Sequence[object] | Mapping[str, object] | None = None,
    alpha: float = 0.05,
    names: Sequence[str] | None = None,
) -> Allocation:
    """Hierarchical Equal Risk Contribution (Raffinot 2018).

    1. distances and a dendrogram over the assets (or over the ``clusters`` prior: the
       cluster-level portfolios are clustered instead);
    2. cut into ``n_clusters`` clusters (an int, ``"gap"`` or ``"silhouette"``);
    3. inside a cluster, naive risk parity: ``w_i ∝ 1 / risk_i``;
    4. above the cut, walk the dendrogram bottom-up: a node's two child portfolios ``L`` and ``R``
       get ``1 - R_L / (R_L + R_R)`` and ``1 - R_R / (R_L + R_R)`` where ``R`` is the risk of
       the child *portfolio* under ``measure``.

    ``measure="variance"`` uses the portfolio variance (``cov`` or the sample covariance; asset
    risk is its standard deviation), ``"cvar"`` the historical expected shortfall at
    ``1 - alpha`` and ``"mad"`` the mean absolute deviation of the portfolio returns.  With two
    uncorrelated clusters the weights are exactly ``w_A = V_B / (V_A + V_B)`` on the
    inverse-volatility portfolio of cluster A (``V`` the variance of each cluster's
    portfolio).  Long-only, fully invested.
    """
    rows = _rows(returns)
    n = len(rows[0])
    labels = _check_names(names, n)
    risk = _Risk(measure, rows, None if cov is None else [list(map(float, r)) for r in cov], alpha)
    if len(risk.cov) != n:
        raise ValueError("cov must be N x N")
    if n == 1:
        return Allocation((1.0,), labels, "herc", 1.0)
    dist = distance_matrix(rows, distance)
    merges = linkage(dist, linkage_method)
    groups = _groups(rows, dist, merges, n_clusters, max_clusters, clusters, labels)
    if len(groups) == 1:
        weights = risk.naive(groups[0])
    elif clusters is not None:
        # tree over the cluster-level portfolios
        cluster_rows = [
            [
                sum(w * r for w, r in zip(wv, row, strict=True))
                for wv in (risk.naive(g) for g in groups)
            ]
            for row in rows
        ]
        cdist = distance_matrix(cluster_rows, distance)
        cmerges = linkage(cdist, linkage_method)
        weights = _fold(cmerges, len(groups), groups, lambda m: False, risk)
    else:
        owner = {i: g for g, members in enumerate(groups) for i in members}
        weights = _fold(
            merges, n, [[i] for i in range(n)], lambda m: len({owner[i] for i in m}) == 1, risk
        )
    return Allocation(tuple(weights), labels, "herc", 1.0, info={"n_clusters": float(len(groups))})


# ----------------------------------------------------------------------------------------
# NCO
# ----------------------------------------------------------------------------------------


def _inner(
    method: str, cov: Matrix, mu: Sequence[float] | None, constraints: Constraints | None
) -> list[float]:
    n = len(cov)
    if n == 1:
        return [1.0]
    return list(optimize(method, cov, mu=mu, constraints=constraints).weights)


def nco(
    returns: Sequence[Sequence[float]],
    *,
    cov: Sequence[Sequence[float]] | None = None,
    mu: Sequence[float] | None = None,
    inner: str = "min_variance",
    outer: str = "min_variance",
    linkage_method: str = "ward",
    distance: str = "pearson",
    n_clusters: int | str = "gap",
    max_clusters: int | None = None,
    clusters: Sequence[object] | Mapping[str, object] | None = None,
    names: Sequence[str] | None = None,
) -> Allocation:
    """Nested Clustered Optimisation (López de Prado 2019).

    Cluster the assets, solve ``inner`` inside each cluster (long-only, budget 1), build the
    reduced ``K x K`` covariance ``W' Σ W`` of the cluster portfolios and solve ``outer`` on it;
    the final weights are ``W w_outer``.  ``inner`` / ``outer`` are any name of
    :data:`~vietquant.portfolio.optimize.OPTIMIZERS`; ``mu`` (needed by ``mean_variance`` and
    ``max_sharpe``) is reduced with the same weights.  For a block-diagonal covariance whose blocks
    are the clusters, ``min_variance`` / ``min_variance`` equals the exact global minimum-variance
    solution.  Cluster choice as in :func:`herc` (``clusters=`` overrides the data).
    """
    rows = _rows(returns)
    n = len(rows[0])
    labels = _check_names(names, n)
    sigma = [list(map(float, r)) for r in cov] if cov is not None else sample_covariance(rows)
    if check_covariance(sigma) != n:
        raise ValueError("cov must be N x N")
    mu_v = None if mu is None else [float(v) for v in mu]
    if mu_v is not None and len(mu_v) != n:
        raise ValueError("mu must have one entry per asset")
    if n == 1:
        return Allocation((1.0,), labels, "nco", 1.0)
    dist = distance_matrix(rows, distance)
    merges = linkage(dist, linkage_method)
    groups = _groups(rows, dist, merges, n_clusters, max_clusters, clusters, labels)
    k = len(groups)
    w_in = [[0.0] * k for _ in range(n)]
    for g, members in enumerate(groups):
        sub = [[sigma[i][j] for j in members] for i in members]
        sub_mu = None if mu_v is None else [mu_v[i] for i in members]
        for i, wi in zip(members, _inner(inner, sub, sub_mu, None), strict=True):
            w_in[i][g] = wi
    if k == 1:
        weights = [w_in[i][0] for i in range(n)]
    else:
        reduced = matmul(transpose(w_in), matmul(sigma, w_in))
        reduced = [[0.5 * (reduced[i][j] + reduced[j][i]) for j in range(k)] for i in range(k)]
        red_mu = None
        if mu_v is not None:
            red_mu = [sum(w_in[i][g] * mu_v[i] for i in range(n)) for g in range(k)]
        w_out = _inner(outer, reduced, red_mu, None)
        weights = [sum(w_in[i][g] * w_out[g] for g in range(k)) for i in range(n)]
    return Allocation(tuple(weights), labels, "nco", 1.0, info={"n_clusters": float(k)})


# ----------------------------------------------------------------------------------------
# Schur complementary allocation
# ----------------------------------------------------------------------------------------


def schur_complementary(
    cov: Sequence[Sequence[float]],
    gamma: float = 0.5,
    *,
    order: str | Sequence[int] = "leaf",
    linkage_method: str = "single",
    names: Sequence[str] | None = None,
    backend: str = "python",
) -> Allocation:
    """Recursive bisection on Schur-complement augmented covariance blocks.

    Assets are put in quasi-diagonal ``order`` (``"leaf"`` / ``"spectral"`` seriation of the
    correlation distance, or an explicit permutation).  A block ``[A B; B' D]`` (left / right
    half) is augmented to ``A_γ = A - γ B D⁻¹ B'`` and ``D_γ = D - γ B' A⁻¹ B``; each half is
    allocated recursively with its augmented matrix and the halves share the weight in inverse
    proportion to their portfolio variances ``w'A_γ w`` and ``w'D_γ w``.  ``γ = 0`` is HRP-style
    inverse-variance bisection; ``γ`` towards 1 accounts for the cross-block covariance as a
    minimum-variance step would.  With a diagonal covariance every ``γ`` gives inverse-variance
    weights.  [Own recursive variant after Cottonet & Cardinal 2023; the exact paper recursion
    was not verified, and ``γ = 1`` is not exactly the minimum-variance portfolio.]
    Long-only, fully invested.  ``backend`` is passed to :func:`seriation` (spectral order only).
    """
    n = check_covariance(cov)
    if not (math.isfinite(gamma) and 0.0 <= gamma <= 1.0):
        raise ValueError("gamma must lie in [0, 1]")
    sigma = [list(map(float, r)) for r in cov]
    if any(sigma[i][i] <= 0 for i in range(n)):
        raise ValueError("schur_complementary needs positive variances")
    labels = _check_names(names, n)
    if isinstance(order, str):
        corr, _ = cov_to_corr(sigma)
        dist = [[math.sqrt(max(0.0, 0.5 * (1.0 - corr[i][j]))) for j in range(n)] for i in range(n)]
        idx = seriation(dist, order, linkage_method=linkage_method, backend=backend)
    else:
        idx = [int(i) for i in order]
        if sorted(idx) != list(range(n)):
            raise ValueError("order must be a permutation of the asset indices")

    def rec(items: list[int], m: Matrix) -> list[float]:
        size = len(items)
        if size == 1:
            return [1.0]
        half = size // 2
        left, right = list(range(half)), list(range(half, size))
        a = [[m[i][j] for j in left] for i in left]
        d = [[m[i][j] for j in right] for i in right]
        b = [[m[i][j] for j in right] for i in left]
        bt = transpose(b)
        if gamma > 0:
            a_aug = [[a[i][j] - gamma * x for j, x in enumerate(row)]
                     for i, row in enumerate(matmul(b, matmul(inv_spd(d), bt)))]  # fmt: skip
            d_aug = [[d[i][j] - gamma * x for j, x in enumerate(row)]
                     for i, row in enumerate(matmul(bt, matmul(inv_spd(a), b)))]  # fmt: skip
        else:
            a_aug, d_aug = a, d
        wl = rec(items[:half], a_aug)
        wr = rec(items[half:], d_aug)
        vl = sum(wl[i] * wl[j] * a_aug[i][j] for i in range(half) for j in range(half))
        vr = sum(
            wr[i] * wr[j] * d_aug[i][j] for i in range(size - half) for j in range(size - half)
        )
        alpha = vr / (vl + vr)
        return [alpha * x for x in wl] + [(1.0 - alpha) * x for x in wr]

    ordered = [[sigma[i][j] for j in idx] for i in idx]
    sub = rec(idx, ordered)
    weights = [0.0] * n
    for pos, i in enumerate(idx):
        weights[i] = sub[pos]
    return Allocation(tuple(weights), labels, "schur", 1.0, info={"gamma": float(gamma)})
