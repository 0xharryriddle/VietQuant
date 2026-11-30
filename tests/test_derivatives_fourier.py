"""Fourier pricing: COS, Carr-Madan and Lewis against published values and reference libraries."""

from __future__ import annotations

import cmath
import math
import warnings

import pytest

from vietquant.derivatives.fourier import (
    CGMY,
    NIG,
    Bates,
    BlackScholes,
    Heston,
    Kou,
    Merton,
    VarianceGamma,
    carr_madan_price,
    cos_greeks,
    cos_grid,
    cos_price,
    lewis_price,
)
from vietquant.derivatives.pricing import bs_delta, bs_gamma, bs_price, merton_price

# Fang & Oosterlee (2008), SIAM J. Sci. Comput. 31(2), eq. (53): Heston, S=K=100, T=1, r=q=0.
FO_HESTON = Heston(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
FO_HESTON_PAPER = 5.785155450  # Table 3 value as printed in the paper
# QuantLib 1.44 ql.AnalyticHestonEngine(model, 1e-12, 200000), same inputs.  It agrees with the
# COS price, Lewis and Carr-Madan to 1e-9; the paper's printed digits are 1.6e-8 higher.
FO_HESTON_QL = 5.785155434376193

# Fang & Oosterlee (2008) eq. (55) and Table 7: VG, S=100, K=90, r=0.1, q=0, sigma=0.12,
# theta=-0.14, nu=0.2.  Independently confirmed by integrating Black-Scholes against the gamma
# subordinator with scipy 1.18.1 (10.993703186655027, 19.099354724202048).
FO_VG = VarianceGamma(sigma=0.12, theta=-0.14, nu=0.2)

STRIKES = [70.0, 90.0, 100.0, 110.0, 140.0]


def _quiet_cos(*args, **kwargs):
    """COS with the series-convergence warning off (cusp densities, explicit ``n``)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return cos_price(*args, **kwargs)


# --------------------------------------------------------------------------- published oracles
def test_heston_fang_oosterlee_oracle_all_three_routes() -> None:
    cos = cos_price(FO_HESTON, 100.0, [100.0], 1.0)[0]
    assert cos == pytest.approx(FO_HESTON_QL, abs=1e-9)
    assert cos == pytest.approx(FO_HESTON_PAPER, abs=2e-8)  # paper rounding, see above
    assert lewis_price(FO_HESTON, 100.0, [100.0], 1.0)[0] == pytest.approx(cos, abs=1e-8)
    assert carr_madan_price(FO_HESTON, 100.0, [100.0], 1.0)[0] == pytest.approx(cos, abs=1e-6)


def test_vg_fang_oosterlee_table7() -> None:
    # T=0.1 has a cusp in the density: needs n = 2**14 (algebraic convergence).
    short = _quiet_cos(FO_VG, 100.0, [90.0], 0.1, 0.1, 0.0, "call", n=2**14, L=12.0, tol=1e-3)[0]
    assert short == pytest.approx(10.993703187, abs=2e-8)
    long = cos_price(FO_VG, 100.0, [90.0], 1.0, 0.1)[0]
    assert long == pytest.approx(19.099354724, abs=1e-8)
    # QuantLib 1.44 ql.VarianceGammaEngine, T = 365 days
    assert long == pytest.approx(19.099354725708498, abs=1e-8)


@pytest.mark.parametrize(
    ("y", "expected"),
    [(0.5, 19.812948843), (1.5, 49.790905469), (1.98, 99.999905510)],
)
def test_cgmy_fang_oosterlee_tables_8_to_10(y: float, expected: float) -> None:
    # S=K=100, r=0.1, q=0, C=1, G=5, M=5, T=1.  The paper's reference values come from COS
    # itself; Lewis is an independent confirmation.
    model = CGMY(c=1.0, g=5.0, m=5.0, y=y)
    assert cos_price(model, 100.0, [100.0], 1.0, 0.1)[0] == pytest.approx(expected, abs=2e-9)
    assert lewis_price(model, 100.0, [100.0], 1.0, 0.1)[0] == pytest.approx(expected, abs=1e-6)


def test_nig_against_scipy_density_integration() -> None:
    # scipy 1.18.1: integrate (S e^x - K)+ against stats.norminvgauss(alpha d, beta d, scale=d),
    # d = delta T, x = (r-q) T - omega + X.  S=100, alpha=15, beta=-5, delta=0.5, r=.03, q=.01.
    model = NIG(alpha=15.0, beta=-5.0, delta=0.5)
    for k, t, ref in (
        (100.0, 1.0, 8.581315485502769),
        (90.0, 0.5, 12.475121354422006),
        (120.0, 2.0, 5.350228195757289),
    ):
        assert cos_price(model, 100.0, [k], t, 0.03, 0.01)[0] == pytest.approx(ref, abs=1e-10)


def test_kou_against_density_convolution() -> None:
    # numpy 2.5.5 / scipy 1.18.1: Poisson mixture of FFT-convolved cell masses (Gaussian and
    # double-exponential jump densities, dx = 1e-4; ~3e-7 grid error).  S=100, sigma=.16,
    # lambda=1, p=.4, eta1=10, eta2=5, r=.05, q=0.
    model = Kou(sigma=0.16, lam=1.0, p=0.4, eta1=10.0, eta2=5.0)
    for k, t, ref in (
        (100.0, 0.5, 7.959429259186321),
        (90.0, 1.0, 18.734083887919105),
        (120.0, 0.25, 0.4175972277714207),
    ):
        assert cos_price(model, 100.0, [k], t, 0.05)[0] == pytest.approx(ref, abs=1e-6)


def test_heston_and_bates_against_quantlib() -> None:
    # QuantLib 1.44: AnalyticHestonEngine(model, 1e-12, 200000) and BatesEngine(model, 1e-12,
    # 200000).  QuantLib's BatesProcess ``nu`` argument is the mean of the log jump (= mu_j).
    h1 = Heston(0.04, 2.0, 0.04, 0.5, -0.7)
    h2 = Heston(0.09, 1.0, 0.06, 0.9, -0.3)
    b1 = Bates(0.04, 2.0, 0.04, 0.5, -0.7, 0.6, -0.12, 0.15)
    b2 = Bates(0.09, 1.0, 0.06, 0.9, -0.3, 1.2, 0.05, 0.2)
    cases = [
        (h1, 110.0, 182 / 365, 0.03, 0.01, "put", 10.343221214649617),
        (h1, 90.0, 730 / 365, 0.03, 0.01, "call", 18.33459943589224),
        (h2, 100.0, 91 / 365, 0.05, 0.0, "call", 6.028766410534603),
        (h2, 80.0, 1.0, 0.05, 0.02, "put", 2.662567253346109),
        (b1, 100.0, 1.0, 0.03, 0.01, "call", 10.14300013129222),
        (b1, 90.0, 2.0, 0.03, 0.01, "put", 7.107724057197401),
        (b2, 120.0, 182 / 365, 0.01, 0.0, "call", 3.946482918792692),
    ]
    for model, k, t, r, q, kind, ref in cases:
        assert cos_price(model, 100.0, [k], t, r, q, kind)[0] == pytest.approx(ref, abs=1e-9)
        assert lewis_price(model, 100.0, [k], t, r, q, kind)[0] == pytest.approx(ref, abs=1e-8)
        assert carr_madan_price(model, 100.0, [k], t, r, q, kind)[0] == pytest.approx(ref, abs=1e-6)


def test_vg_against_quantlib_long_maturities() -> None:
    # QuantLib 1.44 ql.VarianceGammaEngine; it is only reliable for T >= ~0.25y.
    model = VarianceGamma(0.2, -0.1, 0.3)
    put = _quiet_cos(model, 100.0, [105.0], 2.0, 0.03, 0.01, "put")[0]
    assert put == pytest.approx(11.484950999190918, abs=1e-8)
    call = _quiet_cos(model, 100.0, [95.0], 182 / 365, 0.03, 0.01, "call")[0]
    assert call == pytest.approx(8.900522429226664, abs=1e-6)


# --------------------------------------------------------------------- reductions and closed forms
def test_black_scholes_cf_reproduces_bs_price_to_1e_10() -> None:
    model = BlackScholes(0.23)
    for t, r, q in ((0.25, 0.05, 0.0), (1.0, 0.03, 0.02), (3.0, -0.01, 0.04)):
        for kind in ("call", "put"):
            got = cos_price(model, 100.0, STRIKES, t, r, q, kind)
            for k, g in zip(STRIKES, got, strict=True):
                assert g == pytest.approx(bs_price(100.0, k, t, r, 0.23, q, kind), abs=1e-10)
    lew = lewis_price(model, 100.0, STRIKES, 1.0, 0.03, 0.02)
    cm = carr_madan_price(model, 100.0, STRIKES, 1.0, 0.03, 0.02)
    for k, a, b in zip(STRIKES, lew, cm, strict=True):
        ref = bs_price(100.0, k, 1.0, 0.03, 0.23, 0.02)
        assert a == pytest.approx(ref, abs=1e-8)
        assert b == pytest.approx(ref, abs=1e-6)


def test_merton_cf_reproduces_existing_merton_price() -> None:
    model = Merton(sigma=0.2, lam=0.5, mu_j=-0.1, sigma_j=0.15)
    for t in (0.25, 1.0, 3.0):
        got = cos_price(model, 100.0, STRIKES, t, 0.03, 0.01)
        for k, g in zip(STRIKES, got, strict=True):
            ref = merton_price(100.0, k, t, 0.03, 0.2, 0.5, -0.1, 0.15, 0.01, "call")
            assert g == pytest.approx(ref, abs=1e-9)


def test_cos_delta_gamma_match_black_scholes_analytic() -> None:
    model = BlackScholes(0.3)
    for kind in ("call", "put"):
        for k in (80.0, 100.0, 125.0):
            price, delta, gamma = cos_greeks(model, 100.0, k, 0.75, 0.04, 0.01, kind)
            ref = bs_price(100.0, k, 0.75, 0.04, 0.3, 0.01, kind)
            assert price == pytest.approx(ref, abs=1e-10)
            assert delta == pytest.approx(bs_delta(100.0, k, 0.75, 0.04, 0.3, 0.01, kind), abs=1e-9)
            assert gamma == pytest.approx(bs_gamma(100.0, k, 0.75, 0.04, 0.3, 0.01, kind), abs=1e-9)


def test_heston_tiny_vol_of_vol_reduces_to_black_scholes() -> None:
    # sigma -> 0: deterministic variance, total variance theta T + (v0-theta)(1-e^{-kT})/k.
    v0, kappa, theta, t = 0.09, 1.3, 0.04, 1.5
    total = theta * t + (v0 - theta) * (1.0 - math.exp(-kappa * t)) / kappa
    model = Heston(v0, kappa, theta, 1e-7, -0.5)  # the skew correction is O(sigma)
    for k in (80.0, 100.0, 130.0):
        ref = bs_price(100.0, k, t, 0.02, math.sqrt(total / t), 0.01)
        assert cos_price(model, 100.0, [k], t, 0.02, 0.01)[0] == pytest.approx(ref, abs=1e-6)


def test_little_trap_cf_is_continuous_for_long_maturity() -> None:
    # The naive Heston form jumps branches for large u*T; the trap-free form must stay smooth
    # and bounded by 1 on the real axis.
    model = Heston(0.04, 0.5, 0.04, 1.0, -0.9)
    prev = model.cf(0.0, 10.0)
    assert prev == pytest.approx(1.0)
    for i in range(1, 400):
        cur = model.cf(i * 0.25, 10.0)
        assert abs(cur) <= 1.0 + 1e-12
        assert abs(cur - prev) < 0.2
        prev = cur


# ------------------------------------------------------------------------------- CF invariants
MODELS = [
    BlackScholes(0.2),
    Merton(0.2, 0.5, -0.1, 0.15),
    Kou(0.16, 1.0, 0.4, 10.0, 5.0),
    Heston(0.04, 2.0, 0.04, 0.5, -0.7),
    Bates(0.04, 2.0, 0.04, 0.5, -0.7, 0.6, -0.12, 0.15),
    VarianceGamma(0.2, -0.1, 0.3),
    NIG(15.0, -5.0, 0.5),
    CGMY(1.0, 5.0, 5.0, 0.5),
]
IDS = [type(m).__name__ for m in MODELS]


@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_cf_is_normalised_martingale_and_hermitian(model) -> None:
    t, r, q = 0.8, 0.03, 0.01
    assert model.cf(0.0, t, r, q) == pytest.approx(1.0)
    # E[exp(x)] = exp((r-q) t): the martingale correction
    assert model.cf(-1j, t, r, q) == pytest.approx(math.exp((r - q) * t), rel=1e-12)
    for u in (0.3, 2.0, 17.0):
        assert model.cf(-u, t, r, q) == pytest.approx(model.cf(u, t, r, q).conjugate(), rel=1e-12)
        assert abs(model.cf(u, t, r, q)) <= 1.0 + 1e-12


def _fd_cumulants(model, t: float, r: float, q: float) -> tuple[float, float, float]:
    """Cumulants of ln(S_T/S_0) from ln cf(-i z) by central differences."""

    def g(z: float) -> float:
        return cmath.log(model.cf(-1j * z, t, r, q)).real

    h = 2e-2
    c1 = (8 * (g(h) - g(-h)) - (g(2 * h) - g(-2 * h))) / (12 * h)
    c2 = (-g(2 * h) + 16 * g(h) - 30 * g(0.0) + 16 * g(-h) - g(-2 * h)) / (12 * h * h)
    c4 = (g(2 * h) - 4 * g(h) + 6 * g(0.0) - 4 * g(-h) + g(-2 * h)) / h**4
    return c1, c2, c4


@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_cumulants_match_independent_finite_differences(model) -> None:
    t, r, q = 0.7, 0.03, 0.01
    c1, c2, c4 = model.cumulants(t, r, q)
    d1, d2, d4 = _fd_cumulants(model, t, r, q)
    assert c1 == pytest.approx(d1, rel=1e-6, abs=1e-8)
    assert c2 == pytest.approx(d2, rel=1e-5, abs=1e-8)
    # the 4th difference with h = 0.02 carries truncation error plus rounding noise
    assert c4 == pytest.approx(d4, rel=0.05, abs=2e-4)


def test_heston_cumulant_c2_is_positive_and_not_the_fang_oosterlee_table_value() -> None:
    # Fang & Oosterlee Table 11's c2 is wrong by sigma^2 theta (1-e^{-kT})/(4 kappa^3) (research
    # note); the numerical value must be positive for the parameters of eq. (53).
    _, c2, c4 = FO_HESTON.cumulants(1.0)
    assert c2 > 0.0 and c4 > 0.0
    k, th, v0 = 1.5768, 0.0398, 0.0175
    mean_iv = th + (v0 - th) * (1 - math.exp(-k)) / k  # E[integrated variance] over T = 1
    assert c2 > mean_iv  # the vol-of-vol terms add positive variance here


def test_variance_gamma_reduces_to_black_scholes_as_nu_to_zero() -> None:
    sigma, theta = 0.25, 0.0
    vg = VarianceGamma(sigma, theta, 1e-6)
    for k in (90.0, 100.0, 115.0):
        ref = bs_price(100.0, k, 1.0, 0.03, sigma, 0.01)
        assert cos_price(vg, 100.0, [k], 1.0, 0.03, 0.01)[0] == pytest.approx(ref, abs=2e-4)


# -------------------------------------------------------------- route agreement and no-arbitrage
@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_three_independent_routes_agree(model) -> None:
    t, r, q = 1.0, 0.03, 0.01
    strikes = [80.0, 100.0, 125.0]
    cos = cos_price(model, 100.0, strikes, t, r, q, "call", n=512)
    lew = lewis_price(model, 100.0, strikes, t, r, q, "call")
    cm = carr_madan_price(model, 100.0, strikes, t, r, q, "call")
    for a, b, c in zip(cos, lew, cm, strict=True):
        assert a == pytest.approx(b, abs=2e-8)
        assert a == pytest.approx(c, abs=2e-6)


@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_parity_across_routes_monotone_and_convex_in_strike(model) -> None:
    t, r, q, s = 0.5, 0.03, 0.01, 100.0
    strikes = [70.0 + 5.0 * i for i in range(13)]
    calls = cos_price(model, s, strikes, t, r, q, "call")
    sub = strikes[::4]
    puts = lewis_price(model, s, sub, t, r, q, "put")  # a different route
    for k, p, c in zip(sub, puts, calls[::4], strict=True):
        # C - P = S e^{-qt} - K e^{-rt}
        assert c - p == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-7)
    disc = math.exp(-r * t)
    for k, c in zip(strikes, calls, strict=True):
        intrinsic = max(s * math.exp(-q * t) - k * disc, 0.0)
        assert intrinsic - 1e-9 <= c <= s * math.exp(-q * t) + 1e-9
    for a, b in zip(calls, calls[1:], strict=False):
        assert a > b  # strictly decreasing in strike
    for a, b, c in zip(calls, calls[1:], calls[2:], strict=False):
        assert a - 2.0 * b + c > -1e-9  # convex (non-negative density)


def test_cos_grid_reports_a_self_consistent_range() -> None:
    grid = cos_grid(FO_HESTON, 1.0)
    assert grid.mgf_defect <= 1e-10 and grid.moment_defect <= 1e-10
    assert grid.series_defect <= 1e-7
    assert grid.a < 0.0 < grid.b
    # a narrow, short start range gets widened automatically
    narrow = cos_grid(FO_HESTON, 1.0, L=4.0, n=64)
    assert narrow.L > 4.0 and narrow.n > 64


def test_cos_price_stable_in_n_and_l_once_converged() -> None:
    ref = cos_price(FO_HESTON, 100.0, [100.0], 1.0, n=2048, L=16.0)[0]
    for n, big_l in ((512, 12.0), (1024, 14.0)):
        got = cos_price(FO_HESTON, 100.0, [100.0], 1.0, n=n, L=big_l)[0]
        assert got == pytest.approx(ref, abs=1e-9)


def test_far_otm_strikes_do_not_break_the_clipped_payoff() -> None:
    model = BlackScholes(0.2)
    deep = cos_price(model, 100.0, [1.0, 10000.0], 1.0, 0.03, 0.0, "put")
    assert deep[0] == pytest.approx(bs_price(100.0, 1.0, 1.0, 0.03, 0.2, 0.0, "put"), abs=1e-10)
    assert deep[1] == pytest.approx(bs_price(100.0, 10000.0, 1.0, 0.03, 0.2, 0.0, "put"), abs=1e-6)


# --------------------------------------------------------------------------------- rejected input
def test_models_reject_invalid_parameters() -> None:
    bad = [
        lambda: BlackScholes(0.0),
        lambda: Merton(0.2, -1.0, 0.0, 0.1),
        lambda: Kou(0.2, 1.0, 1.5, 10.0, 5.0),
        lambda: Kou(0.2, 1.0, 0.4, 1.0, 5.0),  # eta1 <= 1: E[S_T] infinite
        lambda: Heston(0.04, 0.0, 0.04, 0.5, -0.5),
        lambda: Heston(0.04, 1.0, 0.04, 0.5, 1.0),
        lambda: Bates(0.04, 1.0, 0.04, 0.5, -0.5, -1.0, 0.0, 0.1),
        lambda: VarianceGamma(0.2, 1.0, 2.0),  # 1 - theta nu - sigma^2 nu / 2 <= 0
        lambda: NIG(2.0, -3.0, 1.0),
        lambda: NIG(1.0, 0.5, 1.0),  # alpha <= |beta + 1|
        lambda: NIG(0.5, -0.6, 1.0),  # alpha <= |beta|: would fail in cf, not at construction
        lambda: NIG(1.0, 0.0, 0.0),
        lambda: CGMY(1.0, 5.0, 1.0, 0.5),  # M <= 1
        lambda: CGMY(1.0, 5.0, 5.0, 1.0),  # Y == 1
        lambda: CGMY(1.0, 5.0, 5.0, 2.0),
        lambda: BlackScholes(float("nan")),
    ]
    for make in bad:
        with pytest.raises(ValueError):
            make()


def test_pricers_reject_invalid_market_inputs() -> None:
    m = BlackScholes(0.2)
    for price in (cos_price, lewis_price, carr_madan_price):
        with pytest.raises(ValueError, match="kind"):
            price(m, 100.0, [100.0], 1.0, 0.0, 0.0, "straddle")
        with pytest.raises(ValueError):
            price(m, -100.0, [100.0], 1.0)
        with pytest.raises(ValueError):
            price(m, 100.0, [100.0], 0.0)
        with pytest.raises(ValueError):
            price(m, 100.0, [0.0], 1.0)
        with pytest.raises(ValueError):
            price(m, 100.0, [], 1.0)
    with pytest.raises(ValueError):
        cos_grid(m, 1.0, n=4)
    with pytest.raises(ValueError, match="log-strike grid"):
        carr_madan_price(m, 100.0, [1e-30], 1.0)
    with pytest.raises(ValueError):
        carr_madan_price(m, 100.0, [100.0], 1.0, alpha=-1.0)


def test_carr_madan_rejects_damping_beyond_the_moment_strip() -> None:
    # CGMY with M = 2 has no moment of order 2.5: alpha = 1.5 must not silently give a number
    model = CGMY(1.0, 5.0, 2.0, 0.5)
    with pytest.raises(ValueError, match="moment"):
        carr_madan_price(model, 100.0, [100.0], 1.0, alpha=1.5)
    assert carr_madan_price(model, 100.0, [100.0], 1.0, alpha=0.5)[0] == pytest.approx(
        cos_price(model, 100.0, [100.0], 1.0)[0], abs=5e-5
    )


def test_cos_grid_raises_when_range_check_cannot_pass() -> None:
    with pytest.raises(ValueError, match="range check"):
        cos_grid(FO_HESTON, 1.0, n=16, tol=1e-14, max_widen=0)


def test_series_warning_for_non_converged_cusp_density() -> None:
    with pytest.warns(RuntimeWarning, match="not converged"):
        cos_grid(FO_VG, 0.1, 0.1, 0.0, n=256, L=12.0, tol=1e-6, max_widen=0)


def test_cos_heston_long_maturity_matches_lewis_and_quantlib() -> None:
    # Regression: the widening loop used to grow L while the series was still unconverged
    # (n=256 too small at T >= 2 for sigma = 1) and ended in ValueError / OverflowError.
    model = Heston(0.04, 0.5, 0.04, 1.0, -0.9)
    for t in (2.0, 3.0, 5.0):
        cos = cos_price(model, 100.0, [100.0], t, 0.03)[0]
        assert cos == pytest.approx(lewis_price(model, 100.0, [100.0], t, 0.03)[0], abs=1e-8)
    # QuantLib 1.44 AnalyticHestonEngine, T = 5, K = 100, r = 0.03, q = 0
    assert cos == pytest.approx(19.5702231, abs=1e-7)


def test_cos_grid_overflowing_range_raises_value_error() -> None:
    with pytest.raises(ValueError, match="overflow"):
        cos_grid(Heston(0.04, 0.05, 0.04, 3.0, -0.9), 30.0)


@pytest.mark.parametrize(
    ("rho", "c2", "c4"),
    [(-0.9, 335.8233089197201, 787836620.2826863), (0.9, 273.34486308289574, 509469337.60656035)],
)
def test_heston_cumulants_beyond_the_moment_explosion_radius(rho, c2, c4) -> None:
    # Regression: the fixed 0.05/sqrt(t) circle crossed the explosion point at T = 30 and gave
    # c1 = -0.213 and c2 = 20.5.  Reference: mpmath 1.3 (40 digits) mp.diff of ln cf(-iz) at 0
    # (c1 exact = -theta T / 2 = -0.6 for r = q = 0).
    c1_, c2_, c4_ = Heston(0.04, 0.05, 0.04, 3.0, rho).cumulants(30.0)
    assert c1_ == pytest.approx(-0.6, abs=1e-12)
    assert c2_ == pytest.approx(c2, rel=1e-8)
    assert c4_ == pytest.approx(c4, rel=1e-4)
