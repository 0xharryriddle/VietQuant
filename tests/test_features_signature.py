"""Path signatures: oracles, Chen/shuffle identities, invariances, rejected input."""

from __future__ import annotations

import math
import random
from itertools import product

import pytest

from vietquant.features.signature import (
    add_basepoint,
    chen,
    expected_signature,
    lead_lag,
    levy_area,
    log_signature,
    log_signature_dim,
    lyndon_words,
    shuffle_product,
    signature,
    signature_dim,
    signature_feature_names,
    signature_features,
    tensor_log,
    time_augment,
)

# iisignature 0.24 (numpy 2.4.6): iisignature.sig(P, 4) and
# iisignature.logsig(P, iisignature.prepare(2, 4, "X"), "X") on the 5-point planar path P.
P2 = [[0.0, 0.0], [1.0, 0.5], [0.5, 2.0], [-1.0, 1.0], [0.0, -0.5]]
IISIG_SIG = [
    0.0, -0.5,
    0.0, 2.375, -2.375, 0.125,
    -2.77555756156e-17, 0.145833333333, -0.291666666667, -3.20833333333,
    0.145833333333, 5.22916666667, -2.02083333333, -0.0208333333333,
    6.93889390391e-18, 0.2265625, -0.6796875, -0.268229166667, 0.6796875, 3.35677083333,
    -2.8203125, 2.43489583333, -0.2265625, -2.89322916667, 2.4296875, -5.70052083333,
    0.1953125, 4.39322916667, -1.12760416667, 0.00260416666667,
]  # fmt: skip
IISIG_LOGSIG = [
    0.0, -0.5,
    0.0, 2.375, -2.375, 0.0,
    -2.77555756156e-17, 0.145833333333, -0.291666666667, -2.61458333333,
    0.145833333333, 5.22916666667, -2.61458333333, 1.87350135405e-16,
    6.93889390391e-18, 0.2265625, -0.6796875, -0.231770833333, 0.6796875, 0.463541666667,
    0.0, 1.68229166667, -0.2265625, 0.0, -0.463541666667, -5.046875,
    0.231770833333, 5.046875, -1.68229166667, -2.79290479632e-16,
]  # fmt: skip
# iisignature.sig(P3, 3) with P3 below (levels 1..3, d = 3).
P3 = [[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.5, 0.5, 1.0], [2.0, -1.0, 0.0]]
IISIG_SIG_3D = [
    2.0, -2.0, 0.0,
    2.0, -2.0, -1.0, -2.0, 2.0, 1.0, 1.0, -1.0, 0.0,
    1.33333333333, -1.33333333333, -0.833333333333, -1.33333333333, 1.33333333333,
    0.833333333333, -0.333333333333, 0.333333333333, 0.333333333333, -1.33333333333,
    1.33333333333, 0.833333333333, 1.33333333333, -1.33333333333, -0.833333333333,
    0.333333333333, -0.333333333333, -0.333333333333, 1.16666666667, -1.16666666667,
    -0.666666666667, -1.16666666667, 1.16666666667, 0.666666666667, 0.333333333333,
    -0.333333333333, -2.77555756156e-17,
]  # fmt: skip


def _close(a: list[float], b: list[float], tol: float = 1e-9) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def _walk(rng: random.Random, n: int, d: int) -> list[list[float]]:
    pts = [[0.0] * d]
    for _ in range(n):
        pts.append([v + rng.gauss(0.0, 1.0) for v in pts[-1]])
    return pts


# ------------------------------------------------------------------------- oracles


def test_matches_iisignature_reference() -> None:
    assert _close(signature(P2, 4).flat(), IISIG_SIG)
    assert _close(signature(P3, 3).flat(), IISIG_SIG_3D)


def test_log_signature_matches_iisignature_reference() -> None:
    assert _close(log_signature(P2, 4, compact=False), IISIG_LOGSIG)


def test_straight_segment_is_tensor_exponential() -> None:
    delta = [0.5, -1.0, 2.0]
    sig = signature([[1.0, 1.0, 1.0], [1.5, 0.0, 3.0]], 4)
    for k in range(1, 5):
        for word in product(range(3), repeat=k):
            expect = math.prod(delta[i] for i in word) / math.factorial(k)
            assert sig.coefficient(word) == pytest.approx(expect, abs=1e-12)


def test_level_one_is_increment_and_scalar_is_one() -> None:
    sig = signature(P2, 3)
    assert sig.levels[0] == (1.0,)
    assert list(sig.levels[1]) == pytest.approx([P2[-1][0] - P2[0][0], P2[-1][1] - P2[0][1]])


def test_unit_square_levy_area_is_enclosed_area() -> None:
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]  # counter-clockwise
    sig = signature(square, 2)
    # Lévy area ½(S^{xy} − S^{yx}) = ½ ∮ (x dy − y dx) = signed enclosed area = 1.
    assert levy_area(sig) == pytest.approx(1.0, abs=1e-14)
    assert sig.coefficient((0, 1)) - sig.coefficient((1, 0)) == pytest.approx(2.0, abs=1e-14)
    assert levy_area(sig, 1, 0) == pytest.approx(-1.0, abs=1e-14)


def test_level_two_symmetric_part_is_half_increment_squared() -> None:
    sig = signature(P3, 2)
    inc = sig.levels[1]
    for i in range(3):
        for j in range(3):
            sym = 0.5 * (sig.coefficient((i, j)) + sig.coefficient((j, i)))
            assert sym == pytest.approx(0.5 * inc[i] * inc[j], abs=1e-12)


def test_lead_lag_area_is_half_quadratic_variation() -> None:
    rng = random.Random(4)
    path = _walk(rng, 9, 1)
    qv = sum((b[0] - a[0]) ** 2 for a, b in zip(path, path[1:], strict=False))
    area = levy_area(signature(path, 2, lead_lag=True), 0, 1)
    assert abs(area) == pytest.approx(0.5 * qv, rel=1e-12)


def test_time_augmentation_cross_term_is_trapezoid_integral() -> None:
    x = [0.0, 1.0, 0.5, 2.0]
    sig = signature([[v] for v in x], 2, time_aug=True)
    n = len(x) - 1
    # S^{x,t} = ∫ (x_s − x_0) dt for the piecewise-linear path, t uniform on [0, 1].
    expect = sum(0.5 * (a + b) - x[0] for a, b in zip(x, x[1:], strict=False)) / n
    assert sig.coefficient((0, 1)) == pytest.approx(expect, abs=1e-14)
    assert sig.coefficient((1,)) == pytest.approx(1.0)


def test_expected_signature_of_all_sign_paths_is_exact() -> None:
    n = 6
    paths = []
    for signs in product((-1.0, 1.0), repeat=n):
        pts = [[0.0, 0.0]]
        for i in range(0, n, 2):
            pts.append([pts[-1][0] + signs[i], pts[-1][1] + signs[i + 1]])
        paths.append(pts)
    es = expected_signature(paths, 2)
    steps = n // 2
    assert es.coefficient((0, 0)) == pytest.approx(steps / 2.0, abs=1e-12)  # E[(ΣΔ)²]/2
    assert es.coefficient((1, 1)) == pytest.approx(steps / 2.0, abs=1e-12)
    assert es.coefficient((0, 1)) == pytest.approx(0.0, abs=1e-12)
    assert es.coefficient((0,)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------- identities


def test_chen_identity() -> None:
    rng = random.Random(7)
    a = _walk(rng, 5, 3)
    b = _walk(rng, 4, 3)
    shift = [x - y for x, y in zip(a[-1], b[0], strict=True)]
    b_moved = [[v + s for v, s in zip(p, shift, strict=True)] for p in b]
    joined = a + b_moved[1:]
    lhs = signature(joined, 4)
    rhs = chen(signature(a, 4), signature(b_moved, 4))
    assert _close(lhs.flat(), rhs.flat(), 1e-10)


def test_shuffle_identity() -> None:
    rng = random.Random(8)
    sig = signature(_walk(rng, 6, 3), 4)
    for u, v in (((0,), (1,)), ((0, 1), (2,)), ((0, 1), (1, 2)), ((2,), (2, 0, 1))):
        lhs = sig.coefficient(u) * sig.coefficient(v)
        rhs = sum(sig.coefficient(w) for w in shuffle_product(u, v))
        assert lhs == pytest.approx(rhs, abs=1e-10)


def test_invariant_to_reparametrisation_and_translation() -> None:
    rng = random.Random(9)
    base = _walk(rng, 4, 2)
    dense: list[list[float]] = []
    for a, b in zip(base, base[1:], strict=False):  # extra collinear points + repeated points
        dense.extend([a, a, [(2 * x + y) / 3 for x, y in zip(a, b, strict=True)]])
    dense.append(base[-1])
    assert _close(signature(base, 4).flat(), signature(dense, 4).flat(), 1e-11)
    moved = [[v + 5.0 for v in p] for p in base]
    assert _close(signature(base, 3).flat(), signature(moved, 3).flat(), 1e-10)
    # with a basepoint the level matters again
    assert not _close(
        signature(base, 1, basepoint=True).flat(), signature(moved, 1, basepoint=True).flat()
    )
    # time augmentation breaks reparametrisation invariance
    assert not _close(
        signature(base, 3, time_aug=True).flat(), signature(dense, 3, time_aug=True).flat(), 1e-6
    )


def test_log_signature_properties() -> None:
    rng = random.Random(10)
    a, b = [0.0, 0.0, 0.0], [1.0, 2.0, -1.0]
    inc = [0.4, -0.3, 0.8]
    line = log_signature([a, b], 4, compact=False)
    assert _close(line[:3], b, 1e-12) and all(abs(v) < 1e-12 for v in line[3:])
    # two straight segments: level 2 of the log is ½ (u ⊗ v − v ⊗ u)
    u, v = [1.0, 0.0, 0.5], inc
    mid = [x + y for x, y in zip(a, u, strict=True)]
    end = [x + y for x, y in zip(mid, v, strict=True)]
    log2 = tensor_log(signature([a, mid, end], 2)).levels[2]
    expect = [0.5 * (u[i] * v[j] - v[i] * u[j]) for i in range(3) for j in range(3)]
    assert _close(list(log2), expect, 1e-12)
    # antisymmetric in level 2 (Lie element) for a random path
    log = tensor_log(signature(_walk(rng, 6, 3), 3))
    for i in range(3):
        for j in range(3):
            assert log.coefficient((i, j)) + log.coefficient((j, i)) == pytest.approx(0, abs=1e-12)
    # compact coordinates are the Lyndon-word entries of the full tensor log
    walk = _walk(rng, 5, 2)
    full = tensor_log(signature(walk, 4))
    assert log_signature(walk, 4) == [full.coefficient(w) for w in lyndon_words(2, 4)]


def test_lyndon_words_and_dimensions() -> None:
    assert lyndon_words(2, 3) == [(0,), (1,), (0, 1), (0, 0, 1), (0, 1, 1)]
    # Witt formula, d = 2: 2, 1, 2, 3, 6 Lyndon words of lengths 1..5
    assert [log_signature_dim(2, k) for k in range(1, 6)] == [2, 3, 5, 8, 14]
    for d, depth in ((2, 4), (3, 4), (4, 3)):
        assert len(lyndon_words(d, depth)) == log_signature_dim(d, depth)
    assert signature_dim(3, 3) == 3 + 9 + 27


def test_transforms_and_feature_helpers() -> None:
    path = [[1.0], [3.0], [2.0]]
    assert lead_lag(path) == [
        [1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [2.0, 3.0], [2.0, 2.0],
    ]  # fmt: skip
    assert add_basepoint(path)[0] == [0.0]
    assert time_augment(path) == [[1.0, 0.0], [3.0, 0.5], [2.0, 1.0]]
    assert time_augment(path, [0.0, 1.0, 4.0])[-1] == [2.0, 4.0]
    rows = signature_features([P2, P2[:3]], 3, time_aug=True)
    names = signature_feature_names(3, 3, ["x", "y", "t"])
    assert len(rows) == 2 and len(rows[0]) == len(names) == signature_dim(3, 3)
    assert names[:3] == ["S(x)", "S(y)", "S(t)"]
    logrows = signature_features([P2], 3, log=True)
    assert (
        len(logrows[0]) == len(signature_feature_names(2, 3, log=True)) == log_signature_dim(2, 3)
    )
    # a single point has the trivial signature
    assert signature([[1.0, 2.0]], 3).flat() == [0.0] * signature_dim(2, 3)


def test_features_depend_only_on_own_prefix() -> None:
    rng = random.Random(12)
    walk = _walk(rng, 10, 2)
    prefix = signature(walk[:6], 3).flat()
    again = signature([list(p) for p in walk[:6]], 3).flat()
    assert prefix == again


# ------------------------------------------------------------------- rejected input


@pytest.mark.parametrize(
    "bad",
    [
        lambda: signature([], 2),
        lambda: signature([[0.0, 1.0], [1.0]], 2),
        lambda: signature([[0.0], [float("nan")]], 2),
        lambda: signature([[0.0], [1.0]], 0),
        lambda: signature([[0.0], [1.0]], 2.5),  # type: ignore[arg-type]
        lambda: signature([[]], 2),
        lambda: chen(signature(P2, 2), signature(P2, 3)),
        lambda: time_augment(P2, [0.0, 1.0]),
        lambda: time_augment([[0.0], [1.0]], [1.0, 0.0]),
        lambda: expected_signature([], 2),
        lambda: signature(P2, 2).coefficient((5,)),
        lambda: signature(P2, 2).coefficient((0, 0, 0)),
        lambda: levy_area(signature(P2, 1)),
        lambda: signature([[0.0] * 20, [1.0] * 20], 8),
        lambda: signature_feature_names(2, 2, ["a"]),
    ],
)
def test_rejects_bad_input(bad) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        bad()
