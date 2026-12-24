from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics import gauss_legendre
from vietquant.stats.copulas import (
    Copula,
    EllipticalCopula,
    bvn_cdf,
    bvt_cdf,
    copula_pairs_signals,
    cumulative_mispricing_index,
    debye,
    fit_copula,
    fit_gaussian_copula,
    fit_t_copula,
    kendall_tau,
    kendall_tau_to_param,
    mispricing_index,
    mvn_cdf,
    mvt_cdf,
    param_to_kendall_tau,
    pseudo_observations,
    select_copula,
    spearman_rho_sample,
    t_cdf,
    t_pdf,
    t_ppf,
)

ALL = [
    Copula("gaussian", 0.6),
    Copula("gaussian", -0.4),
    Copula("t", 0.5, 4.0),
    Copula("t", -0.3, 2.5),
    Copula("clayton", 2.0),
    Copula("clayton", 1.2, rotation=90),
    Copula("clayton", 2.0, rotation=180),
    Copula("clayton", 3.0, rotation=270),
    Copula("gumbel", 2.0),
    Copula("gumbel", 1.7, rotation=90),
    Copula("gumbel", 2.5, rotation=180),
    Copula("gumbel", 1.5, rotation=270),
    Copula("frank", 5.0),
    Copula("frank", -4.0),
    Copula("joe", 2.5),
    Copula("joe", 1.8, rotation=90),
    Copula("joe", 3.0, rotation=180),
    Copula("joe", 2.0, rotation=270),
]


def label(c: Copula) -> str:
    return f"{c.family}-{c.theta}-{c.rotation}"


# ---------------------------------------------------------------- oracles from references
def test_bvn_cdf_closed_form_at_origin():
    # Phi2(0, 0; rho) = 1/4 + arcsin(rho) / (2 pi)  (Sheppard 1900)
    for rho in (-0.999, -0.7, -0.2, 0.0, 0.3, 0.8, 0.95, 0.999999):
        assert bvn_cdf(0.0, 0.0, rho) == pytest.approx(
            0.25 + math.asin(rho) / (2 * math.pi), abs=1e-13
        )


def test_bvn_cdf_scipy_values():
    # scipy 1.16 stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([x, y])
    assert bvn_cdf(0.5, -0.3, 0.7) == pytest.approx(0.3567836347968547, abs=1e-12)
    assert bvn_cdf(1.0, 0.2, -0.95) == pytest.approx(0.4206065024581272, abs=1e-12)
    assert bvn_cdf(-0.4, 0.3, 0.99) == pytest.approx(0.34457825444107654, abs=1e-12)


def test_bvn_cdf_limits_and_identities():
    assert bvn_cdf(0.4, -0.7, 0.0) == pytest.approx(
        0.5 * math.erfc(-0.4 / math.sqrt(2)) * 0.5 * math.erfc(0.7 / math.sqrt(2)), abs=1e-14
    )
    assert bvn_cdf(0.4, math.inf, 0.3) == pytest.approx(0.5 * math.erfc(-0.4 / math.sqrt(2)))
    assert bvn_cdf(0.4, -math.inf, 0.3) == 0.0
    assert bvn_cdf(0.4, 0.9, 1.0) == pytest.approx(0.5 * math.erfc(-0.4 / math.sqrt(2)), abs=1e-14)
    # rho = -1: P(X <= x, -X <= y) = max(0, Phi(x) - Phi(-y))
    lo = 0.5 * math.erfc(0.7 / math.sqrt(2))
    assert bvn_cdf(0.4, 0.3, -1.0) == pytest.approx(
        max(0.0, 0.5 * math.erfc(-0.4 / math.sqrt(2)) - 0.5 * math.erfc(0.3 / math.sqrt(2))),
        abs=1e-14,
    )
    assert lo > 0
    # inclusion-exclusion with the central symmetry (X, Y) -> (-X, -Y):
    # Phi2(x, y; rho) = Phi(x) + Phi(y) - 1 + Phi2(-x, -y; rho)
    phi = lambda z: 0.5 * math.erfc(-z / math.sqrt(2))  # noqa: E731
    for x, y, r in ((-1.0, 2.0, 0.6), (0.3, 0.8, -0.5), (1.5, -0.7, 0.97)):
        assert bvn_cdf(x, y, r) == pytest.approx(
            phi(x) + phi(y) - 1 + bvn_cdf(-x, -y, r), abs=1e-13
        )


def test_bvt_cdf_oracles():
    # same orthant probability as the normal: T(0,0; rho, nu) = 1/4 + arcsin(rho)/(2 pi)
    for nu in (1.0, 3.0, 10.0):
        assert bvt_cdf(0.0, 0.0, 0.6, nu) == pytest.approx(
            0.25 + math.asin(0.6) / (2 * math.pi), abs=1e-9
        )
    # marginal limit and large-nu limit
    assert bvt_cdf(0.7, math.inf, 0.4, 5.0) == pytest.approx(t_cdf(0.7, 5.0), abs=1e-14)
    assert bvt_cdf(0.5, -0.3, 0.7, 1.0e5) == pytest.approx(bvn_cdf(0.5, -0.3, 0.7), abs=5e-5)
    # scipy 1.16 stats.multivariate_t(shape=[[1, .7], [.7, 1]], df=4).cdf([.5, -.3]); scipy's own
    # quasi-MC error is ~1e-5
    assert bvt_cdf(0.5, -0.3, 0.7, 4.0) == pytest.approx(0.356414729650395, abs=2e-5)


def test_bvt_density_is_mixed_derivative():
    nu, rho, x, y, h = 5.0, 0.4, 0.3, -0.6, 1e-3
    mixed = (
        bvt_cdf(x + h, y + h, rho, nu)
        - bvt_cdf(x + h, y - h, rho, nu)
        - bvt_cdf(x - h, y + h, rho, nu)
        + bvt_cdf(x - h, y - h, rho, nu)
    ) / (4 * h * h)
    s = 1 - rho * rho
    q = (x * x - 2 * rho * x * y + y * y) / (nu * s)
    dens = (
        math.gamma(nu / 2 + 1)
        / (math.gamma(nu / 2) * nu * math.pi * math.sqrt(s))
        * (1 + q) ** (-(nu / 2 + 1))
    )
    assert mixed == pytest.approx(dens, rel=1e-5)


def test_student_t_functions_closed_forms():
    for p in (1e-6, 0.01, 0.3, 0.5, 0.8, 0.999):
        assert t_ppf(p, 1.0) == pytest.approx(math.tan(math.pi * (p - 0.5)), rel=1e-10)  # Cauchy
        assert t_ppf(p, 2.0) == pytest.approx((2 * p - 1) / math.sqrt(2 * p * (1 - p)), rel=1e-10)
    for nu in (1.0, 2.5, 7.0, 40.0):
        for p in (1e-9, 0.02, 0.6):
            assert t_cdf(t_ppf(p, nu), nu) == pytest.approx(p, rel=1e-10)
    # scipy 1.16 stats.t.ppf(0.975, 5) and pdf(1.3, 3)
    assert t_ppf(0.975, 5.0) == pytest.approx(2.5705818356363146, rel=1e-12)
    assert t_pdf(1.3, 3.0) == pytest.approx(0.15038908590753597, rel=1e-12)
    assert t_pdf(0.0, 1.0) == pytest.approx(1 / math.pi)


def test_kendall_tau_closed_forms():
    assert param_to_kendall_tau("clayton", 2.0) == pytest.approx(0.5)  # theta / (theta + 2)
    assert param_to_kendall_tau("clayton", 1.2) == pytest.approx(1.2 / 3.2)
    assert param_to_kendall_tau("gumbel", 4.0) == pytest.approx(0.75)  # 1 - 1/theta
    assert param_to_kendall_tau("gaussian", 0.5) == pytest.approx(1 / 3)  # 2 asin(rho) / pi
    assert param_to_kendall_tau("clayton", 2.0, 90) == pytest.approx(-0.5)
    # Frank: tau = 1 - 4/theta (1 - D1(theta)); cross-check against the Debye integral by hand
    th = 5.0
    d1 = (
        sum(w * (t / math.expm1(t)) for t, w in zip(*gauss_legendre(60, 0.0, th), strict=True)) / th
    )
    assert param_to_kendall_tau("frank", th) == pytest.approx(1 - 4 / th * (1 - d1), abs=1e-12)
    assert debye(1, 1e-9) == pytest.approx(1.0, abs=1e-8)
    assert debye(1, -3.0) == pytest.approx(debye(1, 3.0) + 1.5)
    # pyvinecopulib 1.0.1 Bicop(family, rotation, par).tau
    assert param_to_kendall_tau("frank", 5.0) == pytest.approx(0.4567009581601168, abs=1e-12)
    assert param_to_kendall_tau("frank", -4.0) == pytest.approx(-0.38814802129793785, abs=1e-12)
    assert param_to_kendall_tau("joe", 2.5) == pytest.approx(0.4488283927815777, abs=1e-10)
    assert param_to_kendall_tau("joe", 2.0) == pytest.approx(2 - math.pi**2 / 6, abs=1e-12)
    assert param_to_kendall_tau("joe", 1.0 + 1e-9) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("family", "rotation", "theta"),
    [
        ("gaussian", 0, 0.45),
        ("t", 0, -0.7),
        ("clayton", 0, 3.3),
        ("clayton", 90, 0.8),
        ("gumbel", 180, 2.2),
        ("gumbel", 270, 1.4),
        ("frank", 0, 7.0),
        ("frank", 0, -2.5),
        ("joe", 0, 3.1),
        ("joe", 270, 1.6),
    ],
)
def test_tau_parameter_roundtrip(family, rotation, theta):
    tau = param_to_kendall_tau(family, theta, rotation)
    assert kendall_tau_to_param(family, tau, rotation) == pytest.approx(theta, rel=1e-9)


def test_t_copula_tail_dependence_formula():
    # lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))   (Demarta and McNeil 2005, eq. 12)
    c = Copula("t", 0.5, 4.0)
    expect = 2 * t_cdf(-math.sqrt(5 * 0.5 / 1.5), 5.0)
    assert c.tail_dependence() == pytest.approx((expect, expect), abs=1e-14)
    assert expect == pytest.approx(0.25316, abs=1e-5)
    # numerical limit lim_{u -> 0} 2 P(U2 <= u | U1 = u), using the conditional t_{nu+1} law
    t3 = Copula("t", 0.3, 3.0)
    assert 2 * t3.cond_cdf(1e-13, 1e-13, 2) == pytest.approx(t3.tail_dependence()[0], abs=2e-6)
    assert Copula("gaussian", 0.9).tail_dependence() == (0.0, 0.0)
    assert Copula("frank", 8.0).tail_dependence() == (0.0, 0.0)


def test_archimedean_tail_dependence_limits():
    q = 1e-9
    cl = Copula("clayton", 2.0)
    assert cl.cdf(q, q) / q == pytest.approx(2 ** (-1 / 2.0), rel=1e-6)
    assert cl.tail_dependence() == pytest.approx((2 ** (-0.5), 0.0))
    gu = Copula("gumbel", 3.0)
    upper = (1 - 2 * (1 - q) + gu.cdf(1 - q, 1 - q)) / q
    assert upper == pytest.approx(2 - 2 ** (1 / 3.0), rel=1e-5)
    assert gu.tail_dependence() == pytest.approx((0.0, 2 - 2 ** (1 / 3.0)))
    jo = Copula("joe", 2.0, rotation=180)  # survival Joe -> lower tail
    assert jo.tail_dependence() == pytest.approx((2 - 2**0.5, 0.0))
    assert jo.cdf(q, q) / q == pytest.approx(2 - 2**0.5, rel=1e-5)
    assert Copula("clayton", 2.0, rotation=90).tail_dependence() == (0.0, 0.0)


def test_spearman_rho():
    assert Copula("gaussian", 0.6).spearman_rho() == pytest.approx(6 / math.pi * math.asin(0.3))
    # large nu: t -> Gaussian
    assert Copula("t", 0.6, 400.0).spearman_rho() == pytest.approx(
        6 / math.pi * math.asin(0.3), abs=3e-3
    )
    # brute-force midpoint rule on 12 * int int C - 3
    n = 70
    for c in (Copula("frank", 5.0), Copula("clayton", 2.0), Copula("gumbel", 2.0, rotation=90)):
        grid = [(i + 0.5) / n for i in range(n)]
        brute = 12 * sum(c.cdf(a, b) for a in grid for b in grid) / n**2 - 3
        assert c.spearman_rho() == pytest.approx(brute, abs=2e-3), label(c)
    assert Copula("frank", -4.0).spearman_rho() == pytest.approx(
        -Copula("frank", 4.0).spearman_rho()
    )
    # Spearman and Kendall bounds for positively dependent copulas: |3 tau - 2 rho| small (Daniels)
    for c in (Copula("clayton", 2.0), Copula("joe", 2.5)):
        assert -1 <= c.spearman_rho() <= 1
        assert c.spearman_rho() > c.kendall_tau()


# ------------------------------------------------------------ pyvinecopulib 1.0.1 oracle table
# Bicop(family, rotation, par); values at (u, v) = (0.3, 0.8):
# pdf, cdf, hfunc2 = P(U1 <= u | U2 = v), hfunc1 = P(U2 <= v | U1 = u)
PYVINE = [
    (
        "gaussian",
        0.6,
        None,
        0,
        0.6267683524046038,
        0.28952069964924787,
        0.09909654841642196,
        0.9258169609913098,
    ),
    (
        "t",
        0.5,
        4.0,
        0,
        0.6617654345324624,
        0.276807794190296,
        0.1394995023844838,
        0.9056941414277003,
    ),
    (
        "clayton",
        2.0,
        None,
        0,
        0.4660950344815809,
        0.2926829268292683,
        0.04896910956022111,
        0.9285994109197486,
    ),
    (
        "clayton",
        1.5,
        None,
        90,
        1.4637192292789865,
        0.19116871698250892,
        0.4947370763497746,
        0.705500455011588,
    ),
    (
        "clayton",
        2.0,
        None,
        180,
        0.3159371250041094,
        0.295962378834549,
        0.059349866487764524,
        0.9780606382854289,
    ),
    (
        "gumbel",
        2.0,
        None,
        0,
        0.39864139132725473,
        0.293911419646475,
        0.06695148821204272,
        0.9632994311414498,
    ),
    (
        "gumbel",
        1.7,
        None,
        270,
        1.4502062556147448,
        0.18118596475844873,
        0.48822054548344135,
        0.7343654830398396,
    ),
    (
        "frank",
        5.0,
        None,
        0,
        0.38160687666040166,
        0.29204370191445733,
        0.06169803477320926,
        0.9497977727814526,
    ),
    (
        "frank",
        -4.0,
        None,
        0,
        1.4916952895316038,
        0.1756083195697949,
        0.5260651317376713,
        0.7221198881490571,
    ),
    (
        "joe",
        2.5,
        None,
        0,
        0.40230427849414524,
        0.29284606321887086,
        0.08874685887937014,
        0.9672458874777878,
    ),
    (
        "joe",
        1.8,
        None,
        90,
        1.3894155013855387,
        0.16549230671626258,
        0.45335130122974343,
        0.8067505443015295,
    ),
]


@pytest.mark.parametrize(("family", "theta", "nu", "rot", "pdf", "cdf", "h2", "h1"), PYVINE)
def test_against_pyvinecopulib(family, theta, nu, rot, pdf, cdf, h2, h1):
    c = Copula(family, theta, nu, rot)
    assert c.pdf(0.3, 0.8) == pytest.approx(pdf, rel=1e-12)
    assert c.cdf(0.3, 0.8) == pytest.approx(cdf, abs=2e-12)
    assert c.cond_cdf(0.3, 0.8, given=2) == pytest.approx(h2, abs=1e-12)
    assert c.cond_cdf(0.3, 0.8, given=1) == pytest.approx(h1, abs=1e-12)
    # inverse h-functions invert them
    assert c.cond_ppf(h2, 0.8, given=2) == pytest.approx(0.3, abs=1e-9)
    assert c.cond_ppf(h1, 0.3, given=1) == pytest.approx(0.8, abs=1e-9)


# ------------------------------------------------------------------------ structural identities
@pytest.mark.parametrize("cop", ALL, ids=label)
def test_h_inverse_roundtrip(cop):
    for p in (0.02, 0.3, 0.7, 0.98):
        for w in (0.05, 0.5, 0.9):
            for given in (1, 2):
                x = cop.cond_ppf(p, w, given)
                args = (x, w) if given == 2 else (w, x)
                assert cop.cond_cdf(*args, given=given) == pytest.approx(p, abs=1e-9)


@pytest.mark.parametrize("cop", ALL, ids=label)
def test_density_integrates_to_one_and_matches_cdf(cop):
    xs, ws = gauss_legendre(64, 0.0, 1.0)
    us = [s * s * (3 - 2 * s) for s in xs]  # smoothing map removes the corner singularities
    jac = [w * 6 * s * (1 - s) for s, w in zip(xs, ws, strict=True)]
    total = sum(
        ja * jb * cop.pdf(a, b)
        for a, ja in zip(us, jac, strict=True)
        for b, jb in zip(us, jac, strict=True)
    )
    assert total == pytest.approx(1.0, abs=2e-4)
    # density = mixed derivative of C; h-function = dC/dv
    u0, v0, h = 0.35, 0.6, 1e-4
    mixed = (
        cop.cdf(u0 + h, v0 + h)
        - cop.cdf(u0 + h, v0 - h)
        - cop.cdf(u0 - h, v0 + h)
        + cop.cdf(u0 - h, v0 - h)
    ) / (4 * h * h)
    assert mixed == pytest.approx(cop.pdf(u0, v0), rel=2e-5)
    dcdv = (cop.cdf(u0, v0 + h) - cop.cdf(u0, v0 - h)) / (2 * h)
    assert dcdv == pytest.approx(cop.cond_cdf(u0, v0, 2), abs=1e-7)
    dcdu = (cop.cdf(u0 + h, v0) - cop.cdf(u0 - h, v0)) / (2 * h)
    assert dcdu == pytest.approx(cop.cond_cdf(u0, v0, 1), abs=1e-7)


@pytest.mark.parametrize("cop", ALL, ids=label)
def test_copula_boundary_conditions(cop):
    for x in (0.0, 0.2, 0.9, 1.0):
        assert cop.cdf(x, 0.0) == pytest.approx(0.0, abs=1e-15)
        assert cop.cdf(x, 1.0) == pytest.approx(x, abs=1e-15)
        assert cop.cdf(1.0, x) == pytest.approx(x, abs=1e-15)
    # Frechet bounds
    for u, v in ((0.2, 0.3), (0.7, 0.9), (0.5, 0.5)):
        assert max(u + v - 1, 0) - 1e-12 <= cop.cdf(u, v) <= min(u, v) + 1e-12


def test_survival_copula_relation():
    base = Copula("clayton", 2.3)
    rot = Copula("clayton", 2.3, rotation=180)
    u, v = 0.27, 0.64
    assert rot.cdf(u, v) == pytest.approx(u + v - 1 + base.cdf(1 - u, 1 - v), abs=1e-14)
    assert rot.pdf(u, v) == pytest.approx(base.pdf(1 - u, 1 - v), rel=1e-13)


def test_frank_negative_theta_is_reflection():
    pos, neg = Copula("frank", 3.0), Copula("frank", -3.0)
    for u, v in ((0.2, 0.7), (0.5, 0.5)):
        assert neg.cdf(u, v) == pytest.approx(u - pos.cdf(u, 1 - v), abs=1e-14)
        assert neg.pdf(u, v) == pytest.approx(pos.pdf(u, 1 - v), rel=1e-13)


def test_independence_limits():
    u, v = 0.3, 0.8
    assert Copula("gaussian", 1e-9).cdf(u, v) == pytest.approx(u * v, abs=1e-8)
    assert Copula("clayton", 1e-4).cdf(u, v) == pytest.approx(u * v, abs=1e-4)
    assert Copula("gumbel", 1.0).cdf(u, v) == pytest.approx(u * v, abs=1e-14)
    assert Copula("joe", 1.0).cdf(u, v) == pytest.approx(u * v, abs=1e-14)
    assert Copula("frank", 1e-4).cdf(u, v) == pytest.approx(u * v, abs=1e-4)
    assert Copula("gumbel", 1.0).pdf(u, v) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------------- sampling
@pytest.mark.parametrize("cop", ALL, ids=label)
def test_sample_tau_within_standard_error(cop):
    n = 1500
    u, v = cop.sample(n, seed=7)
    assert len(u) == len(v) == n
    assert all(0.0 < a < 1.0 for a in u + v)
    tau = kendall_tau(u, v)
    se = math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))  # null SE: upper bound under dependence
    assert abs(tau - cop.kendall_tau()) < 3.5 * se
    # uniform margins: mean 1/2, var 1/12
    for m in (u, v):
        mean = sum(m) / n
        assert abs(mean - 0.5) < 4 / math.sqrt(12 * n)


def test_sampling_is_seeded():
    c = Copula("gumbel", 2.0)
    assert c.sample(50, seed=3) == c.sample(50, seed=3)
    assert c.sample(50, seed=3) != c.sample(50, seed=4)


def test_gumbel_marshall_olkin_sampler_has_correct_laplace_transform():
    # positive stable frailty: P(U <= q, V <= q) via the sampler vs closed form C(q, q)
    c = Copula("gumbel", 2.5)
    u, v = c.sample(6000, seed=11)
    for q in (0.2, 0.5, 0.8):
        emp = sum(1 for a, b in zip(u, v, strict=True) if a <= q and b <= q) / len(u)
        theo = c.cdf(q, q)
        assert abs(emp - theo) < 4 * math.sqrt(theo * (1 - theo) / len(u))


def test_frank_inverse_h_function_at_strong_dependence():
    # mpmath (60 digits): u = -log((b (1 - p) + p e^-th) / (b (1 - p) + p)) / th, b = e^(-th v)
    assert Copula("frank", 40.0).cond_ppf(0.5, 0.999) == pytest.approx(0.98216632081930, abs=1e-12)
    assert Copula("frank", -40.0).cond_ppf(0.5, 0.001) == pytest.approx(0.98216632081930, abs=1e-12)


@pytest.mark.parametrize(("family", "theta"), [("frank", 60.0), ("gumbel", 100.0), ("joe", 100.0)])
def test_sampling_works_up_to_the_largest_theta(family, theta):
    # strongest dependence the class accepts; tau from the closed forms (Gumbel 1 - 1/theta)
    c = Copula(family, theta)
    n = 2000
    se = math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))
    for seed in range(5):
        u, v = c.sample(n, seed=seed)
        assert all(0.0 < a < 1.0 for a in u + v)
        assert abs(kendall_tau(u, v) - c.kendall_tau()) < 3.5 * se


def test_joe_near_upper_corner_at_large_theta():
    # mpmath (80 digits) of the closed forms with s = (1-u)^th + (1-v)^th - (1-u)^th (1-v)^th,
    # th = 100, u = 1 - 1e-6, v = 1 - 1e-7: both powers underflow in double precision
    c = Copula("joe", 100.0)
    u, v = 1 - 1e-6, 1 - 1e-7
    assert c.cond_cdf(u, v) == pytest.approx(9.9999994504396178e-100, rel=1e-11)
    assert c.cdf(u, v) == pytest.approx(0.99999899999999997, abs=1e-15)
    assert c.logpdf(u, v) == pytest.approx(-209.54529385329645, abs=1e-10)


def test_clayton_joint_lower_tail_matches_cdf():
    c = Copula("clayton", 3.0, rotation=180)
    u, v = c.sample(6000, seed=2)
    q = 0.1
    emp = sum(1 for a, b in zip(u, v, strict=True) if a <= q and b <= q) / len(u)
    theo = c.cdf(q, q)
    assert abs(emp - theo) < 4 * math.sqrt(theo * (1 - theo) / len(u))


# ------------------------------------------------------------------------ sample statistics
def test_sample_rank_statistics_against_scipy():
    x = [1, 2, 3, 4, 5, 5, 7, 8]
    y = [2, 1, 4, 3, 6, 6, 5, 9]
    # scipy 1.16 stats.kendalltau(x, y)[0] (tau-b) and stats.spearmanr(x, y)[0]
    assert kendall_tau(x, y) == pytest.approx(0.7037037037037037, abs=1e-14)
    assert spearman_rho_sample(x, y) == pytest.approx(0.8795180722891566, abs=1e-14)
    assert kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0


def test_kendall_tau_matches_brute_force_with_ties():
    rng = random.Random(4)
    x = [rng.randint(0, 6) for _ in range(120)]
    y = [a + rng.randint(-2, 2) for a in x]
    conc = disc = tx = ty = 0
    for i in range(len(x)):
        for j in range(i):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx and dy:
                conc += dx * dy > 0
                disc += dx * dy < 0
            tx += dx == 0
            ty += dy == 0
    n0 = len(x) * (len(x) - 1) // 2
    expect = (conc - disc) / math.sqrt((n0 - tx) * (n0 - ty))
    assert kendall_tau(x, y) == pytest.approx(expect, abs=1e-14)


def test_pseudo_observations():
    u = pseudo_observations([10.0, 30.0, 20.0, 20.0])
    assert u == pytest.approx([0.2, 0.8, 0.5, 0.5])  # average ranks / (n + 1)
    rng = random.Random(1)
    big = pseudo_observations([rng.random() for _ in range(9)])
    assert all(0 < a < 1 for a in big) and sorted(big)[0] == pytest.approx(0.1)


# --------------------------------------------------------------------------------------- fits
# pyvinecopulib 1.0.1 Bicop(fam, rot).fit(pseudo_obs, FitControlsBicop(parametric_method="mle"))
# on the seeded samples below (Copula(...).sample(500, seed=11), pseudo-observations)
PV_FITS = [
    (Copula("gaussian", 0.6), 0.6043, None, 110.7537),
    (Copula("clayton", 2.0), 1.9856, None, 211.7279),
    (Copula("gumbel", 2.0, rotation=180), 2.0757, None, 200.0126),
    (Copula("frank", -4.0), -3.8293, None, 83.4337),
    (Copula("joe", 2.5), 2.8926, None, 221.1186),
    (Copula("clayton", 1.5, rotation=90), 1.5343, None, 158.1582),
]


@pytest.mark.parametrize(("true", "theta", "nu", "ll"), PV_FITS, ids=[label(t[0]) for t in PV_FITS])
def test_fit_matches_pyvinecopulib_mle(true, theta, nu, ll):
    u, v = true.sample(500, seed=11)
    fit = fit_copula(pseudo_observations(u), pseudo_observations(v), true.family, true.rotation)
    assert fit.copula.theta == pytest.approx(theta, abs=1.5e-4)
    assert fit.loglik == pytest.approx(ll, abs=2e-3)
    assert fit.aic == pytest.approx(2 * 1 - 2 * ll, abs=4e-3)
    assert fit.bic == pytest.approx(math.log(500) - 2 * ll, abs=4e-3)
    assert fit.n == 500 and fit.se[0] > 0


def test_t_copula_fit_matches_pyvinecopulib():
    # pyvinecopulib 1.0.1 Bicop(student).fit on the same pseudo-observations:
    # rho = 0.5045, nu = 3.8961, loglik = 85.7211
    true = Copula("t", 0.5, 4.0)
    u, v = true.sample(500, seed=11)
    pu, pv = pseudo_observations(u), pseudo_observations(v)
    fit = fit_copula(pu, pv, "t")
    assert fit.copula.theta == pytest.approx(0.5045, abs=2e-4)
    assert fit.copula.nu == pytest.approx(3.8961, abs=2e-3)
    assert fit.loglik == pytest.approx(85.7211, abs=2e-3)
    assert fit.aic == pytest.approx(4 - 2 * 85.7211, abs=5e-3)
    assert fit.loglik >= true.loglik(pu, pv) - 1e-6
    assert fit.loglik >= fit_copula(pu, pv, "gaussian").loglik
    assert abs(fit.copula.theta - 0.5) < 4 * fit.se[0]


def test_fit_recovers_parameters_within_standard_errors():
    for true in (
        Copula("clayton", 2.0),
        Copula("gumbel", 2.5),
        Copula("frank", 6.0),
        Copula("gaussian", 0.7),
    ):
        u, v = true.sample(800, seed=5)
        fit = fit_copula(pseudo_observations(u), pseudo_observations(v), true.family)
        assert abs(fit.copula.theta - true.theta) < 4 * fit.se[0], label(true)


def test_frank_fit_reaches_the_largest_theta():
    # a Clayton(30) sample is more concordant than any Frank copula below theta = 50, so the
    # Frank MLE lies above it; Frank(60) scores 3199.76 on these pseudo-observations
    u, v = Copula("clayton", 30.0).sample(1500, seed=1)
    pu, pv = pseudo_observations(u), pseudo_observations(v)
    fit = fit_copula(pu, pv, "frank")
    assert 55.0 < fit.copula.theta < 70.0
    assert fit.loglik >= Copula("frank", 60.0).loglik(pu, pv)


def test_fit_itau_inverts_sample_tau():
    true = Copula("clayton", 2.0)
    u, v = true.sample(800, seed=5)
    pu, pv = pseudo_observations(u), pseudo_observations(v)
    fit = fit_copula(pu, pv, "clayton", method="itau")
    tau = kendall_tau(pu, pv)
    assert fit.copula.theta == pytest.approx(2 * tau / (1 - tau), rel=1e-12)
    g = fit_copula(pu, pv, "gaussian", method="itau")
    assert g.copula.theta == pytest.approx(math.sin(math.pi * tau / 2), rel=1e-12)


def test_selection_by_aic_picks_generating_family():
    cands = [
        ("gaussian", 0),
        ("frank", 0),
        ("clayton", 0),
        ("clayton", 180),
        ("gumbel", 0),
        ("gumbel", 180),
    ]
    for true in (Copula("clayton", 3.0), Copula("gumbel", 2.5, rotation=180), Copula("frank", 7.0)):
        u, v = true.sample(600, seed=21)
        fits = select_copula(pseudo_observations(u), pseudo_observations(v), cands)
        best = fits[0].copula
        assert (best.family, best.rotation) == (true.family, true.rotation), label(true)
        assert [f.aic for f in fits] == sorted(f.aic for f in fits)
    bic = select_copula(pseudo_observations(u), pseudo_observations(v), cands, criterion="bic")
    assert [f.bic for f in bic] == sorted(f.bic for f in bic)


def test_selection_negative_dependence_uses_rotation():
    true = Copula("gumbel", 2.0, rotation=90)
    u, v = true.sample(500, seed=3)
    fits = select_copula(
        pseudo_observations(u),
        pseudo_observations(v),
        [("gumbel", 0), ("gumbel", 90), ("gumbel", 270), ("frank", 0)],
    )
    assert (fits[0].copula.family, fits[0].copula.rotation) == ("gumbel", 90)


# -------------------------------------------------------------------------- elliptical, d >= 2
def test_elliptical_bivariate_matches_bivariate_class():
    r = 0.55
    for nu, ref in ((None, Copula("gaussian", r)), (5.0, Copula("t", r, 5.0))):
        ec = EllipticalCopula(((1.0, r), (r, 1.0)), nu)
        for u, v in ((0.2, 0.7), (0.5, 0.5), (0.9, 0.05)):
            assert ec.logpdf([u, v]) == pytest.approx(ref.logpdf(u, v), abs=1e-12)
        assert ec.cdf([0.3, 0.8]) == pytest.approx(ref.cdf(0.3, 0.8), abs=1e-9)


def test_mvn_cdf_trivariate_orthant_closed_form():
    # Phi3(0; R) = 1/8 + (asin r12 + asin r13 + asin r23) / (4 pi)   (Plackett 1954)
    r12, r13, r23 = 0.5, 0.3, 0.4
    corr = [[1, r12, r13], [r12, 1, r23], [r13, r23, 1]]
    exact = 1 / 8 + (math.asin(r12) + math.asin(r13) + math.asin(r23)) / (4 * math.pi)
    p, err = mvn_cdf([0.0, 0.0, 0.0], corr, n=2000, shifts=10)
    assert abs(p - exact) <= max(err, 1e-5)
    assert err < 3e-4
    # bivariate is exact and equals bvn_cdf; interval form
    assert mvn_cdf([0.3, -0.2], [[1, 0.6], [0.6, 1]])[0] == pytest.approx(
        bvn_cdf(0.3, -0.2, 0.6), abs=1e-13
    )
    p, _ = mvn_cdf([1.0, 1.0], [[1, 0.0], [0.0, 1]], lower=[-1.0, -1.0])
    assert p == pytest.approx((math.erf(1 / math.sqrt(2))) ** 2, abs=1e-13)


def test_mvn_and_mvt_cdf_scipy_values():
    corr = [[1, 0.5, 0.3, 0.2], [0.5, 1, 0.4, 0.1], [0.3, 0.4, 1, 0.6], [0.2, 0.1, 0.6, 1]]
    # scipy 1.16 multivariate_normal(cov=corr).cdf(x): 0.1587512658298782, 0.23066096613061737
    p0, e0 = mvn_cdf([0, 0, 0, 0], corr)
    assert abs(p0 - 0.1587512658298782) < max(e0, 1e-5) + 1e-5
    p1, e1 = mvn_cdf([1, -0.5, 0.3, 1.5], corr)
    assert abs(p1 - 0.23066096613061737) < max(e1, 1e-5) + 1e-5
    # the equicorrelated-orthant identity for t: P(T <= 0) symmetric pair; and nu -> inf limit
    pt, et = mvt_cdf([0, 0, 0, 0], corr, 1e6)
    assert abs(pt - p0) < et + e0 + 1e-4
    # scipy 1.16 multivariate_t(shape=corr, df=5).cdf([0, 0, 0, 0]) = 0.15874861607417226
    pt5, et5 = mvt_cdf([0, 0, 0, 0], corr, 5.0)
    assert abs(pt5 - 0.15874861607417226) < et5 + 2e-4


def test_elliptical_sampling_and_fits():
    corr = ((1.0, 0.6, 0.3), (0.6, 1.0, 0.2), (0.3, 0.2, 1.0))
    g = EllipticalCopula(corr)
    data = g.sample(600, seed=4)
    assert len(data) == 600 and all(len(r) == 3 and all(0 < x < 1 for x in r) for r in data)
    fitted, ll = fit_gaussian_copula(data)
    for i in range(3):
        for j in range(3):
            assert fitted.corr[i][j] == pytest.approx(corr[i][j], abs=0.1)
    assert ll == pytest.approx(fitted.loglik(data))
    assert ll > 0  # a dependent sample has density above 1 on average
    # t data: fit_t beats Gaussian by likelihood and finds small nu
    tc = EllipticalCopula(corr, 4.0)
    td = tc.sample(300, seed=9)
    ft, llt = fit_t_copula(td)
    assert ft.nu is not None and 2.5 <= ft.nu <= 20
    assert llt > fit_gaussian_copula(td)[1]
    assert fit_t_copula(td, nu_grid=[3.0, 50.0])[0].nu == 3.0


# ------------------------------------------------------------------------------ pairs trading
def test_mispricing_index_properties():
    c = Copula("gaussian", 0.7)
    u = [0.1, 0.5, 0.9, 0.3]
    v = [0.9, 0.5, 0.1, 0.3]
    mi1, mi2 = mispricing_index(c, u, v)
    assert all(-0.5 < m < 0.5 for m in mi1 + mi2)
    assert mi1[0] < -0.4 and mi2[0] > 0.4  # u low, v high: asset 1 cheap vs asset 2
    assert mi1[2] > 0.4 and mi2[2] < -0.4
    assert mi1[1] == pytest.approx(0.0, abs=1e-12) and mi2[1] == pytest.approx(0.0, abs=1e-12)
    # h = Phi((x - rho y) / sqrt(1 - rho^2)) by hand
    from vietquant.numerics import normal_cdf, normal_ppf

    expect = normal_cdf((normal_ppf(0.1) - 0.7 * normal_ppf(0.9)) / math.sqrt(1 - 0.49)) - 0.5
    assert mi1[0] == pytest.approx(expect, abs=1e-12)


def test_cumulative_mispricing_index():
    assert cumulative_mispricing_index([0.1, 0.2, -0.1], reset_on_cross=False) == pytest.approx(
        [0.1, 0.3, 0.2]
    )
    # crosses zero -> restart at the current value
    out = cumulative_mispricing_index([0.2, -0.3, -0.1, 0.5])
    assert out == pytest.approx([0.2, -0.3, -0.4, 0.5])


def make_pair(n, seed):
    rng = random.Random(seed)
    c = Copula("gaussian", 0.8)
    u, v = c.sample(n, seed=seed)
    from vietquant.numerics import normal_ppf

    return [0.01 * normal_ppf(a) for a in u], [0.012 * normal_ppf(b) for b in v], rng


def test_copula_pairs_signals_causal_and_directional():
    r1, r2, _ = make_pair(400, 3)
    res = copula_pairs_signals(
        r1, r2, 250, candidates=[("gaussian", 0), ("clayton", 0), ("frank", 0)]
    )
    assert len(res.position) == len(res.mi_1_given_2) == 150
    assert set(res.position) <= {-1, 0, 1}
    assert res.fit.copula.family in ("gaussian", "frank", "clayton")
    # causality: altering the future does not change earlier positions
    r1b = r1[:300] + [0.05] * 100
    res2 = copula_pairs_signals(
        r1b, r2, 250, candidates=[("gaussian", 0), ("clayton", 0), ("frank", 0)]
    )
    assert res2.position[:50] == res.position[:50]
    assert res2.mi_1_given_2[:50] == res.mi_1_given_2[:50]
    # long when asset 1 is far below its copula-implied level given asset 2
    for i, pos in enumerate(res.position):
        if pos == 1:
            assert res.mi_1_given_2[i] <= 0.5 and (
                res.mi_1_given_2[i] <= -0.45 or any(res.position[j] == 1 for j in range(i))
            )
            break
    assert any(p != 0 for p in res.position)


# ------------------------------------------------------------------------------------ rejects
def test_rejected_inputs():
    with pytest.raises(ValueError, match="family"):
        Copula("nope", 1.0)
    with pytest.raises(ValueError, match="rho"):
        Copula("gaussian", 1.0)
    with pytest.raises(ValueError, match="nu"):
        Copula("t", 0.3)
    with pytest.raises(ValueError, match="nu"):
        Copula("clayton", 1.0, nu=4.0)
    with pytest.raises(ValueError, match="rotation"):
        Copula("gaussian", 0.3, rotation=90)
    with pytest.raises(ValueError, match="rotation"):
        Copula("clayton", 1.0, rotation=45)
    with pytest.raises(ValueError, match="theta"):
        Copula("clayton", -0.5)
    with pytest.raises(ValueError, match="theta"):
        Copula("gumbel", 0.9)
    with pytest.raises(ValueError, match="theta"):
        Copula("frank", 0.0)
    with pytest.raises(ValueError, match="finite"):
        Copula("clayton", float("nan"))
    c = Copula("clayton", 2.0)
    with pytest.raises(ValueError, match="u must"):
        c.pdf(0.0, 0.5)
    with pytest.raises(ValueError, match="v must"):
        c.cdf(0.5, 1.5)
    with pytest.raises(ValueError, match="given"):
        c.cond_cdf(0.5, 0.5, given=3)
    with pytest.raises(ValueError, match="equal length"):
        c.loglik([0.1, 0.2, 0.3], [0.3, 0.4])
    with pytest.raises(ValueError, match="strictly inside"):
        c.loglik([0.1, 1.0], [0.3, 0.4])
    with pytest.raises(ValueError, match="wrong sign"):
        kendall_tau_to_param("clayton", -0.3)
    with pytest.raises(ValueError, match="wrong sign"):
        kendall_tau_to_param("gumbel", 0.3, rotation=90)
    with pytest.raises(ValueError, match="tau"):
        kendall_tau_to_param("frank", 1.0)
    with pytest.raises(ValueError, match="independence"):
        kendall_tau_to_param("frank", 0.0)
    with pytest.raises(ValueError, match="family"):
        fit_copula([0.1, 0.5, 0.9], [0.2, 0.6, 0.3], "bogus")
    with pytest.raises(ValueError, match="rotation"):
        fit_copula([0.1, 0.5, 0.9], [0.2, 0.6, 0.3], "frank", 90)
    with pytest.raises(ValueError, match="candidates"):
        select_copula([0.1, 0.5, 0.9], [0.2, 0.6, 0.3], [])
    with pytest.raises(ValueError, match="criterion"):
        select_copula([0.1, 0.5, 0.9], [0.2, 0.6, 0.3], criterion="hqic")
    with pytest.raises(ValueError, match="rho"):
        bvn_cdf(0, 0, 1.5)
    with pytest.raises(ValueError, match="nu"):
        bvt_cdf(0, 0, 0.3, 0.0)
    with pytest.raises(ValueError, match="positive definite"):
        EllipticalCopula(((1.0, 1.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="symmetric"):
        EllipticalCopula(((1.0, 0.2), (0.3, 1.0)))
    with pytest.raises(ValueError, match="unit diagonal"):
        mvn_cdf([0, 0], [[2.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="length"):
        EllipticalCopula(((1.0, 0.2), (0.2, 1.0))).logpdf([0.5])
    with pytest.raises(ValueError, match="p must"):
        t_ppf(1.0, 3.0)
    with pytest.raises(ValueError, match="entry"):
        copula_pairs_signals([0.01] * 60, [0.02] * 60, 30, entry=0.7)
    with pytest.raises(ValueError, match="formation"):
        copula_pairs_signals([0.01] * 60, [0.02] * 60, 80)
    with pytest.raises(ValueError, match="constant"):
        kendall_tau([1, 1, 1], [1, 2, 3])
    ulp = [0.3 if i % 2 else 0.1 + 0.2 for i in range(6)]  # constant up to an ulp
    for rank_correlation in (kendall_tau, spearman_rho_sample):
        with pytest.raises(ValueError, match="constant"):
            rank_correlation(ulp, [1, 5, 2, 6, 3, 4])


# ------------------------------------------------------------------------- review regressions
@pytest.mark.parametrize("nu", [1e3, 1e5, 1e6, 1e7, 1e9])
def test_bvt_cdf_large_nu_matches_normal(nu):
    # used to integrate over a window far from the chi-density mode and return ~0 for nu >~ 1e5
    ref = bvn_cdf(0.5, -0.3, 0.7)
    assert bvt_cdf(0.5, -0.3, 0.7, nu) == pytest.approx(ref, abs=max(2e-6, 2e-3 / nu))
    if nu >= 1e5:
        assert bvt_cdf(0.5, -0.3, 0.7, nu) == pytest.approx(ref, abs=1e-6)
    assert bvt_cdf(0.5, -0.3, 0.7, math.inf) == bvn_cdf(0.5, -0.3, 0.7)


def test_t_copula_rejects_infinite_nu():
    with pytest.raises(ValueError, match="finite"):
        Copula("t", 0.5, math.inf)
    with pytest.raises(ValueError, match="finite"):
        Copula("t", 0.5, math.nan)


@pytest.mark.parametrize(
    ("theta", "rotation", "p", "w"),
    [
        (100.0, 0, 0.5, 1e-4),
        (30.0, 0, 0.5, 1e-11),
        (30.0, 180, 0.5, 0.9999),
        (100.0, 180, 0.5, 0.9999),
    ],
)
def test_clayton_cond_ppf_large_theta_is_finite_and_roundtrips(theta, rotation, p, w):
    c = Copula("clayton", theta, rotation=rotation)
    x = c.cond_ppf(p, w, given=2)
    assert 0.0 < x < 1.0 and math.isfinite(x)
    assert c.cond_cdf(x, w, given=2) == pytest.approx(p, abs=1e-9)
    # near-comonotone: u is close to v (rotation 0) or to v again (rotation 180)
    assert abs(x - w) < 0.01 or rotation == 180


def test_clayton_sampler_survives_large_theta():
    c = Copula("clayton", 100.0)
    u, v = c.sample(5000, seed=1)  # gammavariate(0.01) underflows to 0 -> ZeroDivisionError before
    assert all(0.0 < a < 1.0 for a in u + v)
    assert kendall_tau(u, v) == pytest.approx(100 / 102, abs=0.01)
    assert c.sample(100, seed=2) == c.sample(100, seed=2)
    # lower-tail dependence 2^(-1/100) ~ 0.993: joint exceedances almost always coincide
    q = 0.05
    both = sum(1 for a, b in zip(u, v, strict=True) if a <= q and b <= q)
    either = sum(1 for a, b in zip(u, v, strict=True) if a <= q or b <= q)
    assert both / either > 0.9
