"""Sobol/Halton/Brownian-bridge and reverse-mode AD tests (pure Python, deterministic)."""

import functools
import math

import pytest

from vietquant.derivatives.pricing import bs_delta, bs_gamma, bs_price, bs_vega
from vietquant.numerics import aad
from vietquant.numerics.sobol import (
    Sobol,
    brownian_bridge,
    halton_points,
    normal_from_uniform,
    sobol_points,
)

# --------------------------------------------------------------------------- Sobol oracles
# scipy 1.17.1 ``scipy.stats.qmc.Sobol(d, scramble=False).random(n)`` (Joe-Kuo new-joe-kuo-6.21201).
SCIPY_FIRST8_DIM4 = [
    [0.0, 0.0, 0.0, 0.0],
    [0.5, 0.5, 0.5, 0.5],
    [0.75, 0.25, 0.25, 0.25],
    [0.25, 0.75, 0.75, 0.75],
    [0.375, 0.375, 0.625, 0.875],
    [0.875, 0.875, 0.125, 0.375],
    [0.625, 0.125, 0.875, 0.625],
    [0.125, 0.625, 0.375, 0.125],
]
# column d of the same call for d = 8, 32, 64, 128, 256 (1-based), points 0..7
SCIPY_HIGH_DIMS = {
    8: [0.0, 0.5, 0.75, 0.25, 0.875, 0.375, 0.125, 0.625],
    32: [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875],
    64: [0.0, 0.5, 0.75, 0.25, 0.125, 0.625, 0.875, 0.375],
    128: [0.0, 0.5, 0.25, 0.75, 0.625, 0.125, 0.875, 0.375],
    256: [0.0, 0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125],
}
# point 1000 of the 256-dim sequence: dims 1..6, dim 100, dim 256
SCIPY_POINT_1000 = [
    0.2197265625,
    0.0966796875,
    0.5185546875,
    0.6767578125,
    0.2802734375,
    0.9072265625,
]


def test_sobol_matches_scipy_first_points():
    assert sobol_points(8, 4) == SCIPY_FIRST8_DIM4


def test_sobol_high_dimensions_match_scipy():
    pts = sobol_points(8, 256)
    for d, col in SCIPY_HIGH_DIMS.items():
        assert [p[d - 1] for p in pts] == col


def test_sobol_point_1000_via_skip_matches_scipy():
    p = sobol_points(1, 256, skip=1000)[0]
    assert p[:6] == SCIPY_POINT_1000
    assert p[99] == 0.1865234375
    assert p[255] == 0.2490234375


def test_sobol_skip_equals_discarding_and_index_tracks():
    ref = sobol_points(40, 7)
    gen = Sobol(7, skip=13)
    assert gen.index == 13
    assert [gen.next() for _ in range(5)] == ref[13:18]
    assert gen.index == 18
    s = Sobol(7, scramble="owen", seed=3, skip=13)
    full = sobol_points(40, 7, scramble="owen", seed=3)
    assert [s.next() for _ in range(5)] == full[13:18]


def test_sobol_first_coordinate_is_van_der_corput():
    x = [p[0] for p in sobol_points(8, 1)]
    assert x == [0.0, 0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125]


@pytest.mark.parametrize("scramble", [None, "shift", "owen"])
def test_sobol_every_coordinate_is_a_01_sequence(scramble):
    m = 6
    n = 1 << m
    pts = sobol_points(n, 30, scramble=scramble, seed=11)
    for d in range(30):
        cells = sorted(int(p[d] * n) for p in pts)
        assert cells == list(range(n)), (scramble, d)


@pytest.mark.parametrize("scramble", [None, "shift", "owen"])
def test_sobol_first_two_dims_form_a_02_net(scramble):
    m = 4
    n = 1 << m
    pts = sobol_points(n, 2, scramble=scramble, seed=5)
    for a in range(m + 1):  # elementary boxes 2^-a x 2^-(m-a), each exactly one point
        counts: dict[tuple[int, int], int] = {}
        for x, y in pts:
            key = (int(x * (1 << a)), int(y * (1 << (m - a))))
            counts[key] = counts.get(key, 0) + 1
        assert len(counts) == n and set(counts.values()) == {1}


def test_sobol_scrambling_is_seeded_and_changes_points():
    a = sobol_points(16, 5, scramble="owen", seed=1)
    assert a == sobol_points(16, 5, scramble="owen", seed=1)
    assert a != sobol_points(16, 5, scramble="owen", seed=2)
    assert a != sobol_points(16, 5)
    assert sobol_points(16, 5, scramble="shift", seed=1) != sobol_points(16, 5)
    assert all(0.0 <= x < 1.0 for p in a for x in p)


def test_scrambled_sobol_is_unbiased_for_a_smooth_integrand():
    # E[prod (1 + (u_i - 1/2))] = 1; the digital shift averages to the exact mean.
    vals = []
    for seed in range(20):
        pts = sobol_points(64, 3, scramble="owen", seed=seed)
        vals.append(sum(math.prod(1.0 + x - 0.5 for x in p) for p in pts) / 64)
    assert abs(sum(vals) / 20 - 1.0) < 2e-3


def test_sobol_normals_are_finite_and_standard():
    g = Sobol(4, skip=1)  # skip the origin, which maps to ppf(2**-33) = -6.2
    zs = [g.next_normals() for _ in range(256)]
    assert all(math.isfinite(z) for row in zs for z in row)
    for d in range(4):
        mean = sum(r[d] for r in zs) / 256
        var = sum(r[d] ** 2 for r in zs) / 256 - mean**2
        assert abs(mean) < 0.02 and abs(var - 1.0) < 0.06


def test_sobol_rejects_bad_arguments():
    with pytest.raises(ValueError):
        Sobol(0)
    with pytest.raises(ValueError):
        Sobol(257)
    with pytest.raises(ValueError):
        Sobol(2, scramble="bogus")
    with pytest.raises(ValueError):
        Sobol(2, skip=-1)
    with pytest.raises(ValueError):
        Sobol(2).points(-1)


# -------------------------------------------------------------------------------- Halton
def test_halton_matches_scipy_and_radical_inverse():
    # scipy 1.17.1 qmc.Halton(3, scramble=False).random(7)[1:]  (origin dropped)
    ref = [
        [0.5, 1 / 3, 0.2],
        [0.25, 2 / 3, 0.4],
        [0.75, 1 / 9, 0.6],
        [0.125, 4 / 9, 0.8],
        [0.625, 7 / 9, 0.04],
        [0.375, 2 / 9, 0.24],
    ]
    got = halton_points(6, 3)
    for r, g in zip(ref, got, strict=True):
        assert g == pytest.approx(r, abs=1e-15)
    assert halton_points(2, 3, skip=4) == halton_points(6, 3)[4:]


def test_halton_permutation_is_seeded_and_stays_in_open_unit_interval():
    a = halton_points(50, 8, permute=True, seed=4)
    assert a == halton_points(50, 8, permute=True, seed=4)
    assert a != halton_points(50, 8)
    assert all(0.0 < x < 1.0 for p in a for x in p)
    # distinct indices still give distinct points (digit maps are bijections fixing 0)
    col = [p[1] for p in halton_points(8, 2, permute=True, seed=1)]
    assert len(set(col)) == 8


def test_halton_rejects_bad_arguments():
    with pytest.raises(ValueError):
        halton_points(5, 0)
    with pytest.raises(ValueError):
        halton_points(-1, 2)


# ------------------------------------------------------------------------ Brownian bridge
def _bridge_matrix(times):
    m = len(times)
    cols = [brownian_bridge([1.0 if i == j else 0.0 for i in range(m)], times) for j in range(m)]
    return [[cols[j][i] for j in range(m)] for i in range(m)]  # W = A z


@pytest.mark.parametrize(
    "times",
    [
        [1.0],
        [0.5, 1.0],
        [0.1, 0.4, 0.5, 1.7, 2.0],
        [i / 7 for i in range(1, 8)],
        [0.25 * i for i in range(1, 17)],
    ],
)
def test_brownian_bridge_has_exact_brownian_covariance(times):
    a = _bridge_matrix(times)
    m = len(times)
    for i in range(m):
        for j in range(m):
            cov = sum(a[i][k] * a[j][k] for k in range(m))
            assert cov == pytest.approx(min(times[i], times[j]), abs=1e-12)


def test_brownian_bridge_first_normal_is_the_terminal_value():
    times = [0.2, 0.5, 1.0, 3.0]
    w = brownian_bridge([0.7, 0, 0, 0], times)
    assert w[-1] == pytest.approx(0.7 * math.sqrt(3.0))
    # with only z0 non-zero the path is the straight line through the terminal value
    assert w == pytest.approx([0.7 * math.sqrt(3.0) * t / 3.0 for t in times])
    assert brownian_bridge([0.0] * 4, times) == [0.0] * 4


def test_brownian_bridge_rejects_bad_input():
    with pytest.raises(ValueError):
        brownian_bridge([0.0, 0.0], [1.0])
    with pytest.raises(ValueError):
        brownian_bridge([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        brownian_bridge([0.0], [0.0])
    with pytest.raises(ValueError):
        brownian_bridge([], [])


def test_normal_from_uniform_clamps_and_inverts():
    assert normal_from_uniform(0.5) == pytest.approx(0.0, abs=1e-12)
    assert normal_from_uniform(0.975) == pytest.approx(1.959963984540054, abs=1e-8)
    assert math.isfinite(normal_from_uniform(0.0)) and math.isfinite(normal_from_uniform(1.0))


# -------------------------------------------------------------------------------- AAD
def test_aad_matches_analytic_gradient_to_1e12():
    def f(x, y, z):
        return x * y + aad.exp(x) / y - aad.log(z) * x + aad.sqrt(z) ** 3 + 2.0 / (1.0 + y * y)

    x, y, z = 0.7, 1.3, 2.9
    val, g = aad.value_and_grad(f, [x, y, z])
    ev = x * y + math.exp(x) / y - math.log(z) * x + math.sqrt(z) ** 3 + 2.0 / (1.0 + y * y)
    assert val == pytest.approx(ev, abs=1e-14)
    assert g[0] == pytest.approx(y + math.exp(x) / y - math.log(z), abs=1e-12)
    assert g[1] == pytest.approx(x - math.exp(x) / y**2 - 4.0 * y / (1.0 + y * y) ** 2, abs=1e-12)
    assert g[2] == pytest.approx(-x / z + 1.5 * math.sqrt(z), abs=1e-12)
    assert aad.grad(f, [x, y, z]) == g


def test_aad_erf_cdf_pdf_pow_and_neg_sub():
    x = 0.35
    g = aad.grad(
        lambda t: aad.erf(t) + aad.normal_cdf(t) + aad.normal_pdf(t) + 3.0 - t - (-t) ** 2, [x]
    )
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    exact = 2 / math.sqrt(math.pi) * math.exp(-x * x) + pdf - x * pdf - 1.0 - 2.0 * x
    assert g[0] == pytest.approx(exact, abs=1e-12)
    gp = aad.grad(lambda a, b: a**b + 2.0**a, [1.7, 0.6])
    assert gp[0] == pytest.approx(0.6 * 1.7**-0.4 + 2.0**1.7 * math.log(2), abs=1e-12)
    assert gp[1] == pytest.approx(1.7**0.6 * math.log(1.7), abs=1e-12)


def test_aad_black_scholes_greeks_equal_closed_form():
    def bs(s, k, t, r, sg):
        sd = sg * aad.sqrt(t)
        d1 = (aad.log(s / k) + (r + 0.5 * sg * sg) * t) / sd
        d2 = d1 - sd
        return s * aad.normal_cdf(d1) - k * aad.exp(-r * t) * aad.normal_cdf(d2)

    s, k, t, r, sg = 100.0, 95.0, 0.75, 0.04, 0.27
    val, g = aad.value_and_grad(bs, [s, k, t, r, sg])
    assert val == pytest.approx(bs_price(s, k, t, r, sg), abs=1e-12)
    assert g[0] == pytest.approx(bs_delta(s, k, t, r, sg), abs=1e-12)
    assert g[4] == pytest.approx(bs_vega(s, k, t, r, sg), abs=1e-11)
    # second-order check through a finite difference of the AAD delta (gamma)
    h = 1e-4
    gp = aad.grad(bs, [s + h, k, t, r, sg])[0]
    gm = aad.grad(bs, [s - h, k, t, r, sg])[0]
    assert (gp - gm) / (2 * h) == pytest.approx(bs_gamma(s, k, t, r, sg), abs=1e-8)
    # dV/dk = -e^{-rt} N(d2)
    d2 = (math.log(s / k) + (r - 0.5 * sg * sg) * t) / (sg * math.sqrt(t))
    from vietquant.numerics import normal_cdf

    assert g[1] == pytest.approx(-math.exp(-r * t) * normal_cdf(d2), abs=1e-12)


def test_aad_relu_hard_and_smooth():
    assert aad.grad(lambda x: aad.relu(x - 1.0), [2.0]) == [1.0]
    assert aad.grad(lambda x: aad.relu(x - 1.0), [0.5]) == [0.0]
    eps = 0.1
    v, g = aad.value_and_grad(lambda x: aad.relu(x, smoothing=eps), [0.0])
    assert v == pytest.approx(eps * math.log(2.0), abs=1e-15)
    assert g[0] == pytest.approx(0.5, abs=1e-15)
    # large arguments neither overflow nor lose the limit
    assert aad.value_and_grad(lambda x: aad.relu(x, smoothing=eps), [500.0])[1][0] == 1.0
    assert aad.value_and_grad(lambda x: aad.relu(x, smoothing=eps), [-500.0])[1][
        0
    ] == pytest.approx(0.0)
    assert aad.relu(3.0) == 3.0 and aad.relu(-3.0) == 0.0
    assert aad.relu(0.0, smoothing=eps) == pytest.approx(eps * math.log(2.0), abs=1e-15)
    with pytest.raises(ValueError):
        aad.relu(1.0, smoothing=-1.0)
    # smoothed payoff derivative tends to the step as eps -> 0
    d = aad.grad(lambda x: aad.relu(x - 1.0, smoothing=1e-6), [1.01])[0]
    assert d == pytest.approx(1.0, abs=1e-12)


def test_aad_constant_outputs_independent_inputs_and_branching():
    assert aad.grad(lambda x, y: x * x, [3.0, 4.0]) == [6.0, 0.0]
    val, g = aad.value_and_grad(lambda x: 5.0, [1.0])
    assert val == 5.0 and g == [0.0]
    # comparisons use values, so data-dependent branches are differentiated correctly
    f = lambda x: x * 2.0 if x > 1.0 else x * x  # noqa: E731
    assert aad.grad(f, [2.0]) == [2.0]
    assert aad.grad(f, [0.5]) == [1.0]
    assert aad.grad(lambda x: abs(x), [-2.0]) == [-1.0]
    assert aad.grad(lambda x, y: aad.maximum(x, y), [1.0, 2.0]) == [0.0, 1.0]
    # equality compares values too (it used to compare identity: Var(0) == 0.0 was False)
    tape = aad.Tape()
    zero, other_zero = tape.var(0.0), tape.var(0.0)
    assert zero == 0.0 and zero == other_zero and not (zero != 0) and zero != 1.0
    g = aad.grad(lambda x: x * 3.0 if x == 1.0 else x * x, [1.0])
    assert g == [3.0]


def test_aad_var_is_unhashable_so_equal_values_never_merge():
    # hashed by value, x and y at (2, 2) were one cache entry: the gradient of
    # sq(x) + 3 sq(y) came out [16, 0] instead of [4, 12]
    @functools.cache
    def sq(v):
        return v * v

    with pytest.raises(TypeError, match="unhashable"):
        aad.grad(lambda x, y: sq(x) + 3.0 * sq(y), [2.0, 2.0])
    with pytest.raises(TypeError, match="unhashable"):
        aad.grad(lambda x, y: sum({x: 1.0, y: 2.0}.values()) * x, [1.0, 1.0])


def test_aad_gradient_of_many_inputs_costs_one_sweep():
    n = 500
    xs = [0.5 + i / n for i in range(n)]

    def f(*v):
        acc = 0.0
        for a in v:
            acc = acc + a * a
        return aad.sqrt(acc)

    val, g = aad.value_and_grad(f, xs)
    assert val == pytest.approx(math.sqrt(sum(x * x for x in xs)), abs=1e-12)
    assert max(abs(g[i] - xs[i] / val) for i in range(n)) < 1e-14


def test_aad_rejects_invalid_operations():
    with pytest.raises(ValueError):
        aad.grad(lambda x: x ** aad.Tape().var(1.0), [2.0])
    with pytest.raises(ValueError):
        aad.grad(lambda x: (-1.0) ** x, [2.0])
    # a negative base with a fractional exponent has no real value (it returned a complex)
    with pytest.raises(ValueError, match="integer exponent"):
        aad.value_and_grad(lambda x: x**0.5, [-4.0])
    assert aad.value_and_grad(lambda x: x**3, [-2.0]) == (-8.0, [12.0])
    with pytest.raises(ValueError):
        t1, t2 = aad.Tape(), aad.Tape()
        t1.gradient(t2.var(1.0))


@pytest.mark.parametrize("op", ["mul", "add", "sub", "div", "pow"])
def test_aad_rejects_operands_from_different_tapes(op):
    a = aad.Tape().var(2.0)
    ops = {
        "mul": lambda x: x * a,
        "add": lambda x: x + a,
        "sub": lambda x: x - a,
        "div": lambda x: x / a,
        "pow": lambda x: x**a,
    }
    with pytest.raises(ValueError, match="different tapes"):
        aad.value_and_grad(ops[op], [3.0])
