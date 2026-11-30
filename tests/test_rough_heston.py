"""Rough Heston characteristic function (fractional Riccati) and Fourier pricing."""

from __future__ import annotations

import cmath
import math

import pytest

from vietquant.derivatives.pricing import bs_price
from vietquant.derivatives.rough_heston import (
    RoughHestonParams,
    fractional_riccati,
    riccati_pade,
    riccati_pade_coefficients,
    riccati_series,
    rough_heston_cf,
    rough_heston_implied_vols,
    rough_heston_price,
    rough_heston_prices,
)
from vietquant.numerics import quad

# Fang and Oosterlee (SIAM J. Sci. Comput. 31(2), 2008), Table 3 Heston benchmark.
FO = {"kappa": 1.5768, "theta": 0.0398, "sigma": 0.5751, "rho": -0.5711, "v0": 0.0175}
FO_CALL = 5.785155450  # S = K = 100, T = 1, r = q = 0


def _heston_cf(u: complex, t: float) -> complex:
    """Heston CF of log(S_t/S_0), zero drift, Albrecher et al. (2007) 'little trap' form."""
    k, th, sg, rho, v0 = FO["kappa"], FO["theta"], FO["sigma"], FO["rho"], FO["v0"]
    b = k - 1j * rho * sg * u
    d = cmath.sqrt(b * b + sg * sg * (u * u + 1j * u))
    g = (b - d) / (b + d)
    e = cmath.exp(-d * t)
    return cmath.exp(
        k * th / sg**2 * ((b - d) * t - 2.0 * cmath.log((1.0 - g * e) / (1.0 - g)))
        + v0 / sg**2 * (b - d) * (1.0 - e) / (1.0 - g * e)
    )


def _heston_lewis_call(s: float, k: float, t: float) -> float:
    lk = math.log(s / k)
    integral = quad(
        lambda u: (cmath.exp(1j * u * lk) * _heston_cf(u - 0.5j, t)).real / (u * u + 0.25),
        0.0,
        math.inf,
    )
    return s - math.sqrt(s * k) * integral / math.pi


HESTON = RoughHestonParams(0.5, FO["kappa"], FO["theta"], FO["sigma"], FO["rho"], FO["v0"])


def _mittag_leffler(a: float, b: float, z: complex, terms: int = 80) -> complex:
    return sum(z**k / math.gamma(a * k + b) for k in range(terms))


# ------------------------------------------------------------------------ oracles


def test_inline_heston_reproduces_published_value() -> None:
    assert _heston_lewis_call(100.0, 100.0, 1.0) == pytest.approx(FO_CALL, abs=1e-7)


def test_half_hurst_equals_classical_heston_cf() -> None:
    for u in (0.3, 1.0, 2.5, 6.0, 12.0 - 0.5j):
        got = rough_heston_cf(u, 1.0, HESTON, steps=400, scheme="implicit")
        assert abs(got - _heston_cf(u, 1.0)) < 2e-6
    # the explicit Adams predictor-corrector converges to the same limit
    assert abs(rough_heston_cf(2.0, 1.0, HESTON, steps=400) - _heston_cf(2.0, 1.0)) < 2e-6


def test_half_hurst_price_equals_heston_oracle_and_converges_quadratically() -> None:
    errs = []
    for steps in (40, 80, 160):
        price = rough_heston_price(100.0, 100.0, 1.0, 0.0, 0.0, HESTON, steps=steps)
        errs.append(abs(price - FO_CALL))
    assert errs[-1] < 3e-5
    assert 3.0 < errs[0] / errs[1] < 5.0 and 3.0 < errs[1] / errs[2] < 5.0  # O(Δ²) at α = 1


def test_published_rough_heston_benchmark_prices() -> None:
    # Boyarchenko, de Innocentis, Levendorskii, "Fast reliable pricing and calibration of the
    # rough Heston model" (arXiv:2508.15080v2), Table 1: T = 1/252, S0 = 1, r = 0, their
    # (alpha, gamma, rho, theta, nu, v0) = (0.62, 0.1, -0.681, 0.3156, 0.331, 0.0392) which is
    # H = 0.12, lam = 0.1, vol-of-vol = gamma * nu = 0.0331 here.  Reported prices are accurate
    # to 1e-13; ours has Adams error (200 steps) and Fourier truncation.
    params = RoughHestonParams(0.12, 0.1, 0.3156, 0.1 * 0.331, -0.681, 0.0392)
    t = 1.0 / 252.0
    kw = {"steps": 200, "u_max": 300.0, "panels": 12}
    p95, p975 = rough_heston_prices(1.0, [0.95, 0.975], t, 0.0, 0.0, params, "put", **kw)
    c100, c1025, c105 = rough_heston_prices(1.0, [1.0, 1.025, 1.05], t, 0.0, 0.0, params, **kw)
    assert c100 == pytest.approx(5.0111443104e-03, rel=2e-5)
    assert p975 == pytest.approx(1.29117047e-04, rel=2e-3)
    assert c1025 == pytest.approx(9.16277402e-05, rel=2e-3)
    assert p95 == pytest.approx(2.4557955e-07, abs=2e-9)
    assert c105 == pytest.approx(3.3118e-08, abs=2e-8)


def test_fractional_riccati_vs_mittag_leffler_and_adams_order() -> None:
    # With vanishing vol-of-vol the Riccati equation is linear: D^α h = F0 − λ h, whose solution
    # is h(t) = F0 t^α E_{α,α+1}(−λ t^α) (Mittag-Leffler function).  Adams order is 1 + α.
    p = RoughHestonParams(0.12, 2.0, 0.04, 1e-9, -0.5, 0.03)
    u, alpha = 3.0, 0.62
    exact = 0.5 * (-u * u - 1j * u) * _mittag_leffler(alpha, alpha + 1.0, -2.0)
    e100 = abs(fractional_riccati(u, 1.0, p, steps=100)[0] - exact)
    e400 = abs(fractional_riccati(u, 1.0, p, steps=400)[0] - exact)
    assert e400 < 3e-5
    assert 6.5 < e100 / e400 < 13.0  # 4^{1+α} ≈ 9.4


def test_vanishing_vol_of_vol_gives_black_scholes_with_mean_variance() -> None:
    # E V_t = V0 E_α(−λ t^α) + λ θ t^α E_{α,α+1}(−λ t^α); total variance ∫_0^T E V_t dt.
    p = RoughHestonParams(0.12, 2.0, 0.04, 1e-6, -0.5, 0.03)
    t, alpha, lam, theta, v0 = 1.0, 0.62, 2.0, 0.04, 0.03
    total = sum(
        (-lam) ** k
        * (
            v0 / math.gamma(alpha * k + 1) * t ** (alpha * k + 1) / (alpha * k + 1)
            + lam
            * theta
            / math.gamma(alpha * (k + 1) + 1)
            * t ** (alpha * (k + 1) + 1)
            / (alpha * (k + 1) + 1)
        )
        for k in range(60)
    )
    sigma = math.sqrt(total / t)
    ref = bs_price(100.0, 100.0, t, 0.0, sigma, 0.0, "call")
    # The Adams error in log φ(u − i/2) grows like u² (1e-4 relative at u = 5 with 150 steps), so
    # the price error is of order 1e-3 at these step counts and falls like steps^{-(1+α)} (the
    # CF errors themselves are checked tightly in the Mittag-Leffler test above).
    kw = {"u_max": 40.0, "panels": 6}
    coarse = abs(rough_heston_price(100.0, 100.0, t, 0.0, 0.0, p, steps=100, **kw) - ref)
    fine = abs(rough_heston_price(100.0, 100.0, t, 0.0, 0.0, p, steps=300, **kw) - ref)
    assert fine < 1.2e-3 and fine < coarse


# ------------------------------------------------------------------- invariants


def test_cf_martingale_and_symmetry() -> None:
    p = RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.7, 0.02)
    assert rough_heston_cf(-1j, 1.0, p, steps=50) == pytest.approx(1.0, abs=1e-12)
    assert rough_heston_cf(0.0, 1.0, p, steps=50) == pytest.approx(1.0, abs=1e-12)
    a = rough_heston_cf(1.7, 0.5, p, steps=60)
    assert rough_heston_cf(-1.7, 0.5, p, steps=60) == pytest.approx(a.conjugate(), abs=1e-12)
    assert abs(a) < 1.0


def test_adams_converges_in_steps_for_rough_case() -> None:
    p = RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.1, 0.02)
    ref = rough_heston_cf(1.0, 1.0, p, steps=1600)
    errs = [abs(rough_heston_cf(1.0, 1.0, p, steps=n) - ref) for n in (50, 100, 200, 400)]
    assert errs[0] > errs[1] > errs[2] > errs[3]
    assert errs[0] / errs[3] > 10.0


def test_explicit_scheme_overflow_is_loud_and_implicit_is_stable() -> None:
    with pytest.raises(ValueError, match="overflowed"):
        rough_heston_cf(400.0 - 0.5j, 1.0, HESTON, steps=40)
    assert abs(rough_heston_cf(400.0 - 0.5j, 1.0, HESTON, steps=40, scheme="implicit")) < 1e-10


def test_series_and_pade_coefficients() -> None:
    p = RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.1, 0.02)
    a = 1.0
    b = riccati_series(a, p, 3)
    alpha = p.alpha
    f0 = 0.5 * (-a * a - 1j * a)
    assert b[0] == 0 and b[1] == pytest.approx(f0 / math.gamma(alpha + 1.0))
    # b_2 Γ(2α+1)/Γ(α+1) = (iaρν − λ) b_1
    assert b[2] == pytest.approx(
        (1j * a * p.rho * p.nu - p.lam) * b[1] * math.gamma(alpha + 1) / math.gamma(2 * alpha + 1)
    )
    # [1/1]: h = b_1 x / (1 + b_1 x / h_inf)
    pc, q = riccati_pade_coefficients(a, p, 1)
    w = p.lam - 1j * a * p.rho * p.nu
    h_inf = (w - cmath.sqrt(w * w + p.nu**2 * (a * a + 1j * a))) / p.nu**2
    assert pc[0] == pytest.approx(b[1]) and q[1] == pytest.approx(b[1] / h_inf)
    # short-time agreement with the Adams solution; long-time limit is h_inf
    h_adams = fractional_riccati(a, 0.05, p, steps=200)[0]
    assert abs(riccati_pade(a, 0.05, p, 4) - h_adams) < 1e-6
    assert abs(riccati_pade(a, 1e60, p, 3) - h_inf) < 1e-6


def test_pade_cf_close_to_adams_at_moderate_frequency() -> None:
    p = RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.1, 0.02)
    ref = rough_heston_cf(1.0, 1.0, p, steps=800, scheme="implicit")
    assert abs(rough_heston_cf(1.0, 1.0, p, method="pade", pade_order=3) - ref) < 5e-6
    assert (
        abs(rough_heston_cf(1.0, 1.0, p, method="pade", pade_order=2) - ref) > 1e-6
    )  # lower order is worse


def test_prices_are_arbitrage_consistent_and_skewed() -> None:
    p = RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.7, 0.02)
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    calls = rough_heston_prices(100.0, strikes, 0.5, 0.02, 0.01, p, steps=100)
    puts = rough_heston_prices(100.0, strikes, 0.5, 0.02, 0.01, p, "put", steps=100)
    for k, c, pu in zip(strikes, calls, puts, strict=True):
        assert c - pu == pytest.approx(100.0 * math.exp(-0.005) - k * math.exp(-0.01), abs=1e-12)
        assert pu >= 0.0
    assert all(a > b for a, b in zip(calls, calls[1:], strict=False))
    # convexity in strike
    assert all(calls[i - 1] - 2 * calls[i] + calls[i + 1] > 0 for i in range(1, len(calls) - 1))
    vols = rough_heston_implied_vols(100.0, strikes, 0.5, 0.02, 0.01, p, steps=100)
    assert vols[0] > vols[2] > vols[4] and all(0.05 < v < 0.8 for v in vols)  # ρ < 0 skew


# ------------------------------------------------------------------ rejected input


@pytest.mark.parametrize(
    "bad",
    [
        lambda: RoughHestonParams(0.0, 0.3, 0.02, 0.3, -0.5, 0.02),
        lambda: RoughHestonParams(0.6, 0.3, 0.02, 0.3, -0.5, 0.02),
        lambda: RoughHestonParams(0.1, -0.3, 0.02, 0.3, -0.5, 0.02),
        lambda: RoughHestonParams(0.1, 0.3, 0.02, 0.0, -0.5, 0.02),
        lambda: RoughHestonParams(0.1, 0.3, 0.02, 0.3, -1.5, 0.02),
        lambda: RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.5, float("nan")),
        lambda: rough_heston_cf(1.0, 0.0, HESTON),
        lambda: rough_heston_cf(1.0, 1.0, HESTON, steps=1),
        lambda: rough_heston_cf(1.0, 1.0, HESTON, scheme="rk4"),
        lambda: rough_heston_cf(1.0, 1.0, HESTON, method="fft"),
        lambda: rough_heston_price(100.0, 100.0, 1.0, 0.0, 0.0, HESTON, "straddle"),
        lambda: rough_heston_price(100.0, -1.0, 1.0, 0.0, 0.0, HESTON),
        lambda: rough_heston_prices(100.0, [], 1.0, 0.0, 0.0, HESTON),
        lambda: rough_heston_price(100.0, 100.0, 1.0, 0.0, 0.0, HESTON, u_max=0.0),
        lambda: riccati_pade_coefficients(1.0, HESTON, 0),
    ],
)
def test_rejects_bad_input(bad) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        bad()


def test_pade_cf_is_exactly_one_at_zero_and_minus_i() -> None:
    p = RoughHestonParams(0.1, 0.3, 0.02, 0.3, -0.7, 0.02)
    for u in (0.0, -1j):
        assert rough_heston_cf(u, 1.0, p, method="pade") == pytest.approx(1.0, abs=1e-14)
    assert riccati_pade(-1j, 1.0, p) == 0
    # a price through the Pade path (which evaluates u - i/2, not these points) still works
    assert rough_heston_price(100.0, 100.0, 1.0, 0.0, 0.0, p, method="pade", steps=2) > 0


def test_implied_vols_validate_maturity() -> None:
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="t must be"):
            rough_heston_implied_vols(100.0, [100.0], bad, 0.0, 0.0, HESTON)
