"""Linkage, distances and the hierarchical allocators against closed forms."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics.linalg import solve
from vietquant.portfolio.hierarchical import (
    choose_n_clusters,
    cluster,
    cut_tree,
    distance_matrix,
    herc,
    leaf_order,
    linkage,
    nco,
    schur_complementary,
    seriation,
)
from vietquant.portfolio.optimize import minimum_variance


def _blocks(t: int, sizes: list[int], loads: list[float], seed: int = 3) -> list[list[float]]:
    """Independent one-factor blocks with different noise scales (so asset variances differ)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(t):
        row = []
        for size, load in zip(sizes, loads, strict=True):
            f = rng.gauss(0, 1)
            row += [(1 + 0.3 * k) * (load * f + rng.gauss(0, 1)) for k in range(size)]
        rows.append(row)
    return rows


def _pairs(partition: list[int]) -> set[frozenset[int]]:
    groups: dict[int, set[int]] = {}
    for i, g in enumerate(partition):
        groups.setdefault(g, set()).add(i)
    return {frozenset(v) for v in groups.values()}


@pytest.mark.parametrize("method", ["single", "complete", "average", "ward"])
def test_linkage_matches_scipy(method: str) -> None:
    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    spatial = pytest.importorskip("scipy.spatial.distance")
    rng = random.Random(7)
    pts = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(12)]
    dist = [[math.dist(a, b) for b in pts] for a in pts]
    merges = linkage(dist, method)
    ref = hierarchy.linkage(spatial.squareform(dist), method=method)
    assert [m.height for m in merges] == pytest.approx(list(ref[:, 2]), rel=1e-9)
    assert [m.size for m in merges] == [int(v) for v in ref[:, 3]]
    for k in range(1, 12):
        ours = cut_tree(merges, 12, k)
        theirs = list(hierarchy.fcluster(ref, k, criterion="maxclust"))
        assert _pairs(ours) == _pairs(theirs)


def test_leaf_order_is_a_permutation_and_cut_tree_bounds() -> None:
    rng = random.Random(1)
    pts = [rng.random() for _ in range(9)]
    dist = [[abs(a - b) for b in pts] for a in pts]
    merges = linkage(dist, "average")
    assert sorted(leaf_order(merges, 9)) == list(range(9))
    assert cut_tree(merges, 9, 1) == [0] * 9
    assert sorted(cut_tree(merges, 9, 9)) == list(range(9))
    with pytest.raises(ValueError):
        cut_tree(merges, 9, 10)
    with pytest.raises(ValueError):
        linkage(dist, "centroid")
    with pytest.raises(ValueError):
        linkage([[0.0, 1.0], [2.0, 0.0]])


def test_distances_have_the_expected_invariants() -> None:
    rng = random.Random(5)
    x = [rng.gauss(0, 1) for _ in range(120)]
    y = [0.8 * a + 0.6 * rng.gauss(0, 1) for a in x]
    z = [rng.gauss(0, 1) for _ in x]
    rows = [[a, b, c, math.exp(a)] for a, b, c in zip(x, y, z, strict=True)]
    pear = distance_matrix(rows, "pearson")
    corr = sum((a - sum(x) / 120) * (b - sum(y) / 120) for a, b in zip(x, y, strict=True))
    corr /= math.sqrt(
        sum((a - sum(x) / 120) ** 2 for a in x) * sum((b - sum(y) / 120) ** 2 for b in y)
    )
    assert pear[0][1] == pytest.approx(math.sqrt((1 - corr) / 2))
    for kind in ("spearman", "kendall", "vi", "dcorr"):
        d = distance_matrix(rows, kind)
        assert all(d[i][i] == 0 for i in range(4))
        assert d[0][1] < d[0][2], kind  # the related pair is closer than the independent one
    # rank based distances ignore monotone transforms: x and exp(x) are the same ordering
    for kind in ("spearman", "kendall"):
        assert distance_matrix(rows, kind)[0][3] == pytest.approx(0.0, abs=1e-12)
    # Kendall tau-b by hand: concordant 2, discordant 1 of 3 pairs
    hand = distance_matrix([[1.0, 1.0], [2.0, 3.0], [3.0, 2.0]], "kendall")
    assert hand[0][1] == pytest.approx(math.sqrt((1 - 1 / 3) / 2))
    # distance correlation is sign blind: a perfectly negative pair is as close as a positive one
    neg = [[t, -t] for t in [i / 10 - 3 for i in range(61)]]
    assert distance_matrix(neg, "dcorr")[0][1] == pytest.approx(0.0, abs=1e-6)
    assert distance_matrix(neg, "pearson")[0][1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        distance_matrix(rows, "euclid")


def test_cluster_recovers_blocks_and_gap_picks_their_number() -> None:
    rows = _blocks(800, [3, 3, 3], [1.5, 1.5, 1.5])
    truth = {frozenset({0, 1, 2}), frozenset({3, 4, 5}), frozenset({6, 7, 8})}
    assert _pairs(cluster(rows, n_clusters=3)) == truth
    dist = distance_matrix(rows)
    merges = linkage(dist, "ward")
    assert choose_n_clusters(dist, merges, "gap") == 3
    assert choose_n_clusters(dist, merges, "silhouette") == 3
    assert _pairs(cluster(rows, n_clusters="gap")) == truth


def _two_cluster_rows() -> list[list[float]]:
    return _blocks(600, [2, 2], [1.2, 0.8], seed=11)


def _variance(w: list[float], cov: list[list[float]]) -> float:
    return sum(w[i] * w[j] * cov[i][j] for i in range(len(w)) for j in range(len(w)))


def test_herc_two_uncorrelated_clusters_closed_form() -> None:
    sig = [[1.0, 0.6, 0, 0], [0.6, 4.0, 0, 0], [0, 0, 2.0, 0.5], [0, 0, 0.5, 9.0]]
    rows = _two_cluster_rows()
    out = herc(rows, cov=sig, n_clusters=2)
    assert out.method == "herc" and sum(out.weights) == pytest.approx(1.0)
    inv_a = [1 / math.sqrt(sig[0][0]), 1 / math.sqrt(sig[1][1])]
    inv_b = [1 / math.sqrt(sig[2][2]), 1 / math.sqrt(sig[3][3])]
    wa = [v / sum(inv_a) for v in inv_a]
    wb = [v / sum(inv_b) for v in inv_b]
    va = _variance(wa, [r[:2] for r in sig[:2]])
    vb = _variance(wb, [r[2:] for r in sig[2:]])
    alpha = vb / (va + vb)
    want = [alpha * v for v in wa] + [(1 - alpha) * v for v in wb]
    assert list(out.weights) == pytest.approx(want, rel=1e-12)
    assert out.info["n_clusters"] == 2.0


def test_herc_measures_prior_clusters_and_permutation() -> None:
    rows = _blocks(500, [2, 2, 2], [1.0, 1.0, 1.0], seed=17)
    for measure in ("variance", "cvar", "mad"):
        out = herc(rows, measure=measure, n_clusters=3)
        assert sum(out.weights) == pytest.approx(1.0) and all(w > 0 for w in out.weights)
    base = herc(rows, n_clusters=3, names=list("abcdef"))
    perm = [4, 2, 5, 0, 3, 1]
    shuffled = herc(
        [[r[i] for i in perm] for r in rows], n_clusters=3, names=[list("abcdef")[i] for i in perm]
    )
    for name, w in base.as_dict().items():
        assert shuffled.as_dict()[name] == pytest.approx(w, rel=1e-9)
    sectors = {"a": "x", "b": "x", "c": "y", "d": "y", "e": "z", "f": "z"}
    prior = herc(rows, clusters=sectors, names=list("abcdef"))
    assert sum(prior.weights) == pytest.approx(1.0) and prior.info["n_clusters"] == 3.0
    one = herc(rows, clusters=[0] * 6)
    inv = [
        1 / math.sqrt(sum(v * v for v in c) / 500 - (sum(c) / 500) ** 2)
        for c in zip(*rows, strict=True)
    ]
    assert list(one.weights) == pytest.approx([v / sum(inv) for v in inv], rel=2e-2)
    with pytest.raises(ValueError):
        herc(rows, measure="sharpe")
    with pytest.raises(ValueError):
        herc(rows, n_clusters=0)


def test_nco_on_block_diagonal_equals_exact_minimum_variance() -> None:
    sig = [
        [1.0, 0.3, 0.1, 0, 0],
        [0.3, 2.0, 0.2, 0, 0],
        [0.1, 0.2, 1.5, 0, 0],
        [0, 0, 0, 3.0, 0.9],
        [0, 0, 0, 0.9, 1.0],
    ]
    rows = _blocks(900, [3, 2], [1.4, 1.4], seed=23)
    out = nco(rows, cov=sig, n_clusters=2)
    ones = solve(sig, [1.0] * 5)
    exact = [v / sum(ones) for v in ones]
    assert list(out.weights) == pytest.approx(exact, rel=1e-9)
    qp = minimum_variance(sig).weights
    assert list(out.weights) == pytest.approx(list(qp), abs=1e-6)
    # other inner/outer optimisers run and stay fully invested
    for inner, outer in (("risk_parity", "inverse_volatility"), ("hrp", "equal_weight")):
        alt = nco(rows, cov=sig, inner=inner, outer=outer, clusters=[0, 0, 0, 1, 1])
        assert sum(alt.weights) == pytest.approx(1.0) and all(w >= -1e-12 for w in alt.weights)
    mu = [0.01, 0.02, 0.015, 0.03, 0.025]
    ms = nco(rows, cov=sig, mu=mu, inner="max_sharpe", outer="max_sharpe", n_clusters=2)
    assert sum(ms.weights) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="mu"):
        nco(rows, cov=sig, inner="max_sharpe", n_clusters=2)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_schur_diagonal_is_inverse_variance(gamma: float) -> None:
    var = [1.0, 2.0, 4.0, 0.5, 3.0]
    sig = [[var[i] if i == j else 0.0 for j in range(5)] for i in range(5)]
    out = schur_complementary(sig, gamma, order=[2, 0, 4, 1, 3])
    inv = [1 / v for v in var]
    assert list(out.weights) == pytest.approx([v / sum(inv) for v in inv])


def test_schur_gamma_zero_matches_hand_bisection() -> None:
    sig = [
        [1.0, 0.4, 0.1, 0.0],
        [0.4, 2.0, 0.2, 0.1],
        [0.1, 0.2, 1.5, 0.6],
        [0.0, 0.1, 0.6, 3.0],
    ]
    a = sig[1][1] / (sig[0][0] + sig[1][1])  # weight of asset 0 inside the first pair
    wl = [a, 1 - a]
    c = sig[3][3] / (sig[2][2] + sig[3][3])
    wr = [c, 1 - c]
    vl = _variance(wl, [r[:2] for r in sig[:2]])
    vr = _variance(wr, [r[2:] for r in sig[2:]])
    top = vr / (vl + vr)
    want = [top * v for v in wl] + [(1 - top) * v for v in wr]
    out = schur_complementary(sig, 0.0, order=[0, 1, 2, 3])
    assert list(out.weights) == pytest.approx(want)
    # positive cross-block covariance, gamma > 0: still a valid long-only allocation
    full = schur_complementary(sig, 1.0, order=[0, 1, 2, 3])
    assert sum(full.weights) == pytest.approx(1.0) and all(w > 0 for w in full.weights)
    auto = schur_complementary(sig, 0.5)
    assert sum(auto.weights) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        schur_complementary(sig, 1.5)
    with pytest.raises(ValueError):
        schur_complementary(sig, 0.5, order=[0, 0, 1, 2])


def test_seriation_makes_blocks_contiguous() -> None:
    rows = _blocks(700, [3, 3, 3], [1.5, 1.5, 1.5], seed=29)
    perm = [0, 3, 6, 1, 4, 7, 2, 5, 8]
    shuffled = [[r[i] for i in perm] for r in rows]
    dist = distance_matrix(shuffled)
    for method in ("leaf", "spectral"):
        order = seriation(dist, method)
        assert sorted(order) == list(range(9))
        block = [perm[i] // 3 for i in order]
        changes = sum(1 for a, b in zip(block, block[1:], strict=False) if a != b)
        assert changes == 2, (method, block)
    with pytest.raises(ValueError):
        seriation(dist, "bogus")


def test_spectral_seriation_numpy_backend_matches_up_to_direction() -> None:
    pytest.importorskip("numpy")
    rows = _blocks(200, [3, 3, 4], [1.5, 1.0, 2.0])
    n = len(rows[0])
    cols = list(zip(*rows, strict=True))
    mean = [sum(c) / len(c) for c in cols]
    corr = [
        [
            sum((a - mean[i]) * (b - mean[j]) for a, b in zip(cols[i], cols[j], strict=True))
            / math.sqrt(
                sum((a - mean[i]) ** 2 for a in cols[i]) * sum((b - mean[j]) ** 2 for b in cols[j])
            )
            for j in range(n)
        ]
        for i in range(n)
    ]
    dist = [[math.sqrt(max(0.0, 0.5 * (1.0 - corr[i][j]))) for j in range(n)] for i in range(n)]
    python = seriation(dist, "spectral")
    fast = seriation(dist, "spectral", backend="numpy")
    assert fast in (python, python[::-1])
    assert seriation(dist, "spectral", backend="python") == python
