"""Heston: COS price/Greeks, implied-vol surface, calibration and QE Monte Carlo."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.derivatives.heston import (
    HestonModel,
    OptionQuote,
    calibrate_heston,
    feller_diagnostics,
    heston_implied_vols,
    heston_qe_paths,
)
from vietquant.derivatives.pricing import bs_delta, bs_gamma, bs_price, bs_vega, implied_vol

# Fang & Oosterlee (2008) eq. (53); S=K=100, T=1, r=q=0.  QuantLib 1.44
# ql.AnalyticHestonEngine(model, 1e-12, 200000) gives 5.785155434376193, which the three
# Fourier routes reproduce; the paper prints 5.785155450 (1.6e-8 higher).
FO = HestonModel(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
FO_QL = 5.785155434376193
FO_PAPER = 5.785155450

MODEL = HestonModel(0.04, 2.0, 0.04, 0.5, -0.7)


def test_price_matches_fang_oosterlee_and_quantlib() -> None:
    price = FO.price(100.0, 100.0, 1.0)
    assert price == pytest.approx(FO_QL, abs=1e-9)
    assert price == pytest.approx(FO_PAPER, abs=2e-8)


def test_price_matches_quantlib_with_rates_and_puts() -> None:
    # QuantLib 1.44 AnalyticHestonEngine, S=100, r=.03, q=.01, MODEL parameters
    assert MODEL.price(100.0, 110.0, 182 / 365, 0.03, 0.01, "put") == pytest.approx(
        10.343221214649617, abs=1e-9
    )
    assert MODEL.price(100.0, 90.0, 2.0, 0.03, 0.01, "call") == pytest.approx(
        18.33459943589224, abs=1e-9
    )


def test_put_call_parity_and_strike_monotonicity() -> None:
    t, r, q, s = 0.75, 0.03, 0.01, 100.0
    for k in (70.0, 100.0, 140.0):
        c = MODEL.price(s, k, t, r, q, "call")
        p = MODEL.price(s, k, t, r, q, "put")
        assert c - p == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-10)
    calls = [MODEL.price(s, 70.0 + 5.0 * i, t, r, q) for i in range(13)]
    assert all(a > b for a, b in zip(calls, calls[1:], strict=False))
    assert all(a - 2 * b + c > -1e-9 for a, b, c in zip(calls, calls[1:], calls[2:], strict=False))


# ---------------------------------------------------------------------------------------- Greeks
def _bump_price(model: HestonModel, s: float, k: float, t: float, r: float, q: float, kind: str):
    return model.price(s, k, t, r, q, kind, n=512)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_central_differences(kind: str) -> None:
    s, k, t, r, q = 100.0, 105.0, 0.8, 0.03, 0.01
    g = MODEL.greeks(s, k, t, r, q, kind)  # type: ignore[arg-type]
    assert g.price == pytest.approx(_bump_price(MODEL, s, k, t, r, q, kind), abs=1e-10)
    h = 1e-2  # central differences of the analytic-in-S COS price: error O(h^2) ~ 1e-6
    up, mid, dn = (_bump_price(MODEL, s + d, k, t, r, q, kind) for d in (h, 0.0, -h))
    assert g.delta == pytest.approx((up - dn) / (2 * h), abs=1e-6)
    assert g.gamma == pytest.approx((up - 2 * mid + dn) / h**2, abs=1e-6)
    dv = 1e-5
    hi = HestonModel(MODEL.v0 + dv, MODEL.kappa, MODEL.theta, MODEL.sigma, MODEL.rho)
    lo = HestonModel(MODEL.v0 - dv, MODEL.kappa, MODEL.theta, MODEL.sigma, MODEL.rho)
    fd_vega = (_bump_price(hi, s, k, t, r, q, kind) - _bump_price(lo, s, k, t, r, q, kind)) / (
        2 * dv
    )
    assert g.vega_v0 == pytest.approx(fd_vega, rel=1e-7)


def test_delta_call_minus_put_is_discount_and_gamma_vega_agree() -> None:
    args = (100.0, 95.0, 1.2, 0.03, 0.02)
    c = MODEL.greeks(*args, "call")
    p = MODEL.greeks(*args, "put")
    assert c.delta - p.delta == pytest.approx(math.exp(-0.02 * 1.2), abs=1e-12)
    assert c.gamma == pytest.approx(p.gamma, abs=1e-12)
    assert c.vega_v0 == pytest.approx(p.vega_v0, abs=1e-12)
    assert c.vega_v0 > 0.0 and c.gamma > 0.0


def test_greeks_reduce_to_black_scholes_for_tiny_vol_of_vol() -> None:
    v0, kappa, theta, t, r, q = 0.06, 1.3, 0.04, 1.2, 0.02, 0.01
    model = HestonModel(v0, kappa, theta, 1e-7, 0.0)
    total = theta * t + (v0 - theta) * (1.0 - math.exp(-kappa * t)) / kappa
    sig = math.sqrt(total / t)
    g = model.greeks(100.0, 105.0, t, r, q)
    assert g.delta == pytest.approx(bs_delta(100.0, 105.0, t, r, sig, q), abs=1e-7)
    assert g.gamma == pytest.approx(bs_gamma(100.0, 105.0, t, r, sig, q), abs=1e-7)
    # dV/dv0 = vega * d sigma_bs / d v0 with d(total var)/d v0 = (1 - e^{-kappa t}) / kappa
    dsig = (1.0 - math.exp(-kappa * t)) / (kappa * t) / (2.0 * sig)
    assert g.vega_v0 == pytest.approx(bs_vega(100.0, 105.0, t, r, sig, q) * dsig, rel=1e-6)


# --------------------------------------------------------------------------------- implied vols
def test_implied_vol_surface_round_trip_and_skew() -> None:
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    mats = [0.25, 1.0]
    surf = heston_implied_vols(MODEL, 100.0, strikes, mats, 0.02, 0.01)
    assert len(surf) == 2 and all(len(row) == 5 for row in surf)
    for t, row in zip(mats, surf, strict=True):
        assert all(a > b for a, b in zip(row, row[1:], strict=False))  # rho < 0: downward skew
        for k, iv in zip(strikes, row, strict=True):
            kind = "put" if k < 100.0 * math.exp(0.01 * t) else "call"
            price = MODEL.price(100.0, k, t, 0.02, 0.01, kind)
            assert bs_price(100.0, k, t, 0.02, iv, 0.01, kind) == pytest.approx(price, abs=1e-9)
            assert iv == pytest.approx(implied_vol(price, 100.0, k, t, 0.02, 0.01, kind), abs=1e-9)


def test_implied_vol_surface_with_a_price_at_float_resolution() -> None:
    # References: QuantLib 1.44 AnalyticHestonEngine prices (Actual360, so t is exact) inverted by
    # blackFormulaImpliedStdDev.  At t = 0.05 the 130 call is worth 1.5e-14, which the COS
    # price can miss by a rounding error below 0; that cell must not abort the surface.
    model = HestonModel(0.04, 1.5, 0.04, 0.3, -0.7)
    strikes = [80.0 + 5.0 * i for i in range(11)]
    surf = heston_implied_vols(model, 100.0, strikes, [0.05, 0.25, 1.0], 0.02)
    short = [
        0.24993912225927384, 0.23747800167683417, 0.224882899340209, 0.21211166826906203,
        0.19921124227726286, 0.18647117727118462, 0.1747202936986203, 0.16536626763586357,
        0.15931960057962613, 0.1561889652040635,
    ]  # fmt: skip
    for got, want in zip(surf[0], short, strict=False):
        assert got == pytest.approx(want, abs=1e-7)
    others = {
        1: [0.24403591210469605, 0.1966510965221927, 0.1521370777106504],
        2: [0.2281382464229063, 0.1926368180197101, 0.15367286887459575],
    }
    for row, want in others.items():
        assert [surf[row][j] for j in (0, 4, 10)] == pytest.approx(want, abs=1e-9)


def test_implied_vol_surface_flat_when_vol_of_vol_vanishes() -> None:
    flat = HestonModel(0.04, 1.0, 0.04, 1e-7, 0.0)
    surf = heston_implied_vols(flat, 100.0, [85.0, 100.0, 120.0], [0.5], 0.0, 0.0)
    for iv in surf[0]:
        assert iv == pytest.approx(0.2, abs=1e-6)


# ------------------------------------------------------------------------------------ calibration
STRIKES = [80.0, 90.0, 100.0, 110.0, 120.0]
MATS = [0.25, 0.5, 1.0]


def _quotes(model: HestonModel, r: float, q: float, noise: float = 0.0, seed: int = 0):
    rng = random.Random(seed)
    surf = heston_implied_vols(model, 100.0, STRIKES, MATS, r, q)
    out = []
    for t, row in zip(MATS, surf, strict=True):
        for k, iv in zip(STRIKES, row, strict=True):
            kind = "put" if k < 100.0 else "call"
            out.append(OptionQuote(k, t, iv + noise * rng.uniform(-1, 1), kind))
    return out


def test_calibration_recovers_noise_free_parameters() -> None:
    truth = HestonModel(0.05, 1.5, 0.045, 0.6, -0.65)
    res = calibrate_heston(_quotes(truth, 0.02, 0.01), 100.0, 0.02, 0.01)
    assert res.converged
    assert res.rmse < 1e-8
    got = res.model
    for name in ("v0", "kappa", "theta", "sigma", "rho"):
        assert getattr(got, name) == pytest.approx(getattr(truth, name), rel=1e-4)
    assert res.feller.ratio == pytest.approx(2 * 1.5 * 0.045 / 0.36, rel=1e-4)
    assert res.feller.satisfied is False  # 0.375 < 1
    assert res.target == "vol"


def test_calibration_to_prices_recovers_parameters() -> None:
    truth = HestonModel(0.05, 1.5, 0.045, 0.6, -0.65)
    quotes = []
    for t in MATS:
        for k in STRIKES:
            kind = "put" if k < 100.0 else "call"
            quotes.append(OptionQuote(k, t, truth.price(100.0, k, t, 0.0, 0.0, kind), kind))
    res = calibrate_heston(quotes, 100.0, target="price", x0=(0.04, 2.0, 0.04, 0.5, -0.5))
    assert res.rmse < 1e-6
    assert res.model.rho == pytest.approx(-0.65, abs=1e-4)
    assert res.model.v0 == pytest.approx(0.05, rel=1e-3)


def test_calibration_with_quote_noise_has_rmse_of_the_noise() -> None:
    truth = HestonModel(0.05, 1.5, 0.045, 0.6, -0.65)
    noise = 5e-4  # half a vol point... uniformly +-0.05 vol points
    res = calibrate_heston(_quotes(truth, 0.0, 0.0, noise, seed=3), 100.0)
    assert res.rmse < noise  # fit absorbs part of the noise
    assert res.model.v0 == pytest.approx(0.05, rel=0.1)
    assert res.model.rho == pytest.approx(-0.65, abs=0.15)


def test_feller_diagnostics() -> None:
    ok = feller_diagnostics(HestonModel(0.04, 2.0, 0.04, 0.3, -0.5))  # 0.16/0.09
    assert ok.satisfied and ok.ratio == pytest.approx(0.16 / 0.09)
    assert ok.half_life == pytest.approx(math.log(2) / 2.0)
    assert not feller_diagnostics(FO).satisfied
    assert FO.feller.ratio == pytest.approx(2 * 1.5768 * 0.0398 / 0.5751**2)


def test_calibration_rejects_bad_inputs() -> None:
    quotes = _quotes(MODEL, 0.0, 0.0)
    with pytest.raises(ValueError, match="five"):
        calibrate_heston(quotes[:4], 100.0)
    with pytest.raises(ValueError, match="target"):
        calibrate_heston(quotes, 100.0, target="variance")
    with pytest.raises(ValueError, match="five entries"):
        calibrate_heston(quotes, 100.0, x0=(0.04, 2.0, 0.04))
    with pytest.raises(ValueError):
        calibrate_heston(quotes, -1.0)
    for bad in (
        lambda: OptionQuote(-1.0, 1.0, 0.2),
        lambda: OptionQuote(100.0, 0.0, 0.2),
        lambda: OptionQuote(100.0, 1.0, float("nan")),
        lambda: OptionQuote(100.0, 1.0, 0.2, "straddle"),  # type: ignore[arg-type]
        lambda: OptionQuote(100.0, 1.0, 0.2, "call", -1.0),
    ):
        with pytest.raises(ValueError):
            bad()


def test_model_methods_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="kind"):
        MODEL.price(100.0, 100.0, 1.0, kind="straddle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MODEL.price(-1.0, 100.0, 1.0)
    with pytest.raises(ValueError):
        MODEL.greeks(100.0, 100.0, 0.0)
    with pytest.raises(ValueError):
        heston_implied_vols(MODEL, 100.0, [], [1.0])
    with pytest.raises(ValueError, match="strike"):
        heston_implied_vols(MODEL, 100.0, [100.0, -5.0], [1.0])
    with pytest.raises(ValueError, match="t must"):
        heston_implied_vols(MODEL, 100.0, [100.0], [1.0, 0.0])


# ----------------------------------------------------------------------------------- QE Monte Carlo
def _qe_price_with_control(paths, k: float, r: float, q: float, t: float, s0: float):
    """Call price with the discounted spot ``e^{-rt} S_T`` (mean ``s0 e^{-qt}``) as control."""
    disc = math.exp(-r * t)
    pay = [max(p[-1] - k, 0.0) * disc for p in paths]
    ctl = [p[-1] * disc for p in paths]
    n = len(pay)
    mp, mc = sum(pay) / n, sum(ctl) / n
    beta = sum((a - mp) * (b - mc) for a, b in zip(pay, ctl, strict=True)) / sum(
        (b - mc) ** 2 for b in ctl
    )
    adj = [a - beta * (b - s0 * math.exp(-q * t)) for a, b in zip(pay, ctl, strict=True)]
    m = sum(adj) / n
    se = math.sqrt(sum((a - m) ** 2 for a in adj) / (n - 1) / n)
    return m, se


def test_qe_price_within_three_standard_errors_of_cos() -> None:
    s0, k, t, r, q = 100.0, 100.0, 1.0, 0.02, 0.01
    paths = heston_qe_paths(MODEL, s0, t, 32, 40000, r, q, seed=11).spot
    mc, se = _qe_price_with_control(paths, k, r, q, t, s0)
    ref = MODEL.price(s0, k, t, r, q)
    assert abs(mc - ref) < 3.0 * se
    assert se < 0.04  # the control variate keeps the 3-SE test sharp


def test_qe_is_martingale_and_matches_cir_mean_variance() -> None:
    s0, t, r, q = 100.0, 1.0, 0.02, 0.01
    res = heston_qe_paths(MODEL, s0, t, 16, 20000, r, q, seed=5)
    st = [p[-1] for p in res.spot]
    n = len(st)
    mean = sum(st) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in st) / (n - 1) / n)
    assert abs(mean - s0 * math.exp((r - q) * t)) < 3.0 * se
    vt = [p[-1] for p in res.variance]
    vmean = sum(vt) / n
    vse = math.sqrt(sum((x - vmean) ** 2 for x in vt) / (n - 1) / n)
    exact = MODEL.theta + (MODEL.v0 - MODEL.theta) * math.exp(-MODEL.kappa * t)
    assert abs(vmean - exact) < 3.0 * vse
    assert min(min(p) for p in res.variance) >= 0.0


def test_qe_feller_violating_parameters_stay_nonnegative_and_martingale() -> None:
    # Fang-Oosterlee parameters violate Feller (ratio 0.38): the exponential branch is used.
    s0 = 100.0
    res = heston_qe_paths(FO, s0, 1.0, 16, 15000, seed=2)
    st = [p[-1] for p in res.spot]
    n = len(st)
    mean = sum(st) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in st) / (n - 1) / n)
    assert abs(mean - s0) < 3.0 * se
    assert min(min(p) for p in res.variance) >= 0.0
    assert any(p[j] == 0.0 for p in res.variance for j in range(1, 17))  # zero mass is sampled


def test_qe_shape_seed_and_correction_flag() -> None:
    a = heston_qe_paths(MODEL, 100.0, 0.5, 10, 50, seed=7)
    b = heston_qe_paths(MODEL, 100.0, 0.5, 10, 50, seed=7)
    c = heston_qe_paths(MODEL, 100.0, 0.5, 10, 50, seed=8)
    d = heston_qe_paths(MODEL, 100.0, 0.5, 10, 50, seed=7, martingale_correction=False)
    assert a == b and a.spot != c.spot and a.spot != d.spot
    assert len(a.spot) == 50 and all(len(p) == 11 for p in a.spot)
    assert all(p[0] == 100.0 for p in a.spot) and all(v[0] == MODEL.v0 for v in a.variance)
    assert a.times[0] == 0.0 and a.times[-1] == pytest.approx(0.5)
    assert all(x > 0.0 for p in a.spot for x in p)


def test_qe_uncorrected_scheme_is_also_nearly_a_martingale() -> None:
    s0 = 100.0
    res = heston_qe_paths(MODEL, s0, 1.0, 64, 10000, seed=4, martingale_correction=False)
    st = [p[-1] for p in res.spot]
    n = len(st)
    mean = sum(st) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in st) / (n - 1) / n)
    assert abs(mean - s0) < 4.0 * se + 0.3  # small discretisation drift allowed


def test_qe_rejects_invalid_arguments() -> None:
    for kwargs in (
        dict(s0=-1.0, t=1.0, n_steps=4, n_paths=4),
        dict(s0=100.0, t=0.0, n_steps=4, n_paths=4),
        dict(s0=100.0, t=1.0, n_steps=0, n_paths=4),
        dict(s0=100.0, t=1.0, n_steps=4, n_paths=0),
        dict(s0=100.0, t=1.0, n_steps=4, n_paths=4, psi_c=0.5),
    ):
        with pytest.raises(ValueError):
            heston_qe_paths(MODEL, **kwargs)


def test_calibration_survives_grid_failures_at_trial_points(monkeypatch) -> None:
    # Regression: a ValueError from cos_grid at one trial point used to abort the whole fit.
    import vietquant.derivatives.heston as hmod

    real = hmod.cos_grid

    def flaky(model, *args, **kwargs):
        if model.sigma > 0.75:
            raise ValueError("COS range check failed")
        return real(model, *args, **kwargs)

    truth = HestonModel(0.05, 1.5, 0.045, 0.6, -0.65)
    quotes = _quotes(truth, 0.0, 0.0)
    monkeypatch.setattr(hmod, "cos_grid", flaky)
    res = calibrate_heston(quotes, 100.0, x0=(0.04, 2.0, 0.04, 0.7, -0.5))
    assert res.model.sigma <= 0.75
    assert res.rmse < 1e-6
