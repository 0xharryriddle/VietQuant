"""Dupire local volatility (localvol.py) and the 1-D PDE solver (numerics/pde.py)."""

from __future__ import annotations

import math

import pytest

from vietquant.derivatives.localvol import (
    dupire_local_variance,
    dupire_local_vol,
    local_vol_function,
    local_vol_grid,
)
from vietquant.derivatives.pricing import bs_delta, bs_gamma, bs_price, crr_price
from vietquant.derivatives.smile import PowerLawPhi, SSVISurface, SVIParams, SVISurface
from vietquant.numerics.pde import pde_price

# ------------------------------------------------------------------------------ PDE: European
EU = (100.0, 105.0, 1.0, 0.03, 0.25, 0.01)  # S, K, T, r, sigma, q


@pytest.mark.parametrize("kind", ["call", "put"])
def test_pde_european_matches_black_scholes(kind: str) -> None:
    s, k, t, r, sigma, q = EU
    res = pde_price(s, k, t, r, sigma, q, kind, space_steps=800, time_steps=400)  # type: ignore[arg-type]
    assert res.price == pytest.approx(bs_price(s, k, t, r, sigma, q, kind), abs=1e-4)  # type: ignore[arg-type]
    assert res.delta == pytest.approx(bs_delta(s, k, t, r, sigma, q, kind), abs=1e-5)  # type: ignore[arg-type]
    assert res.gamma == pytest.approx(bs_gamma(s, k, t, r, sigma, q, kind), abs=1e-6)  # type: ignore[arg-type]
    assert res.space_steps == len(res.spots) - 1 == 800 and res.time_steps == 400


def test_pde_is_second_order_in_space_and_time() -> None:
    s, k, t, r, sigma, q = EU
    ref = bs_price(s, k, t, r, sigma, q, "call")
    errors = [
        abs(pde_price(s, k, t, r, sigma, q, "call", space_steps=n, time_steps=n).price - ref)
        for n in (50, 100, 200, 400)
    ]
    for coarse, fine in zip(errors, errors[1:], strict=False):
        assert 3.6 < coarse / fine < 4.6  # halving the grid cuts the error by ~4


def test_pde_put_call_parity_and_linear_boundary() -> None:
    s, k, t, r, sigma, q = EU
    call = pde_price(s, k, t, r, sigma, q, "call", space_steps=300, time_steps=150)
    put = pde_price(s, k, t, r, sigma, q, "put", space_steps=300, time_steps=150)
    parity = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert call.price - put.price == pytest.approx(parity, abs=2e-4)
    lin = pde_price(
        s, k, t, r, sigma, q, "call", space_steps=300, time_steps=150, boundary="linear"
    )
    assert lin.price == pytest.approx(bs_price(s, k, t, r, sigma, q, "call"), abs=3e-3)


def test_pde_time_dependent_volatility_uses_integrated_variance() -> None:
    # sigma(t) = 0.2 + 0.1 t: Black-Scholes with sigma_eff^2 = (1/T) int sigma^2 dt
    eff = math.sqrt(0.2**2 + 2 * 0.2 * 0.1 * 0.5 + 0.1**2 / 3.0)
    res = pde_price(
        100,
        100,
        1.0,
        0.03,
        lambda t, x: 0.2 + 0.1 * t,
        0.0,
        "call",
        space_steps=400,
        time_steps=400,
    )
    assert res.price == pytest.approx(bs_price(100, 100, 1.0, 0.03, eff, 0.0, "call"), abs=5e-4)


# ------------------------------------------------------------------------------ PDE: American
@pytest.mark.parametrize("method", ["brennan_schwartz", "penalty"])
def test_pde_american_put_benchmarks(method: str) -> None:
    # Longstaff & Schwartz (2001) Table 1 inputs, K = 40, r = 6%, no dividends.  Their finite
    # difference column (4.478 / 4.840 at S = 36, sigma = 20%) is a coarse grid; converged
    # values: QuantLib 1.44 FdBlackScholesVanillaEngine(2000, 2000) 4.486452 / 4.847898 /
    # 6.923138 (S = 40, sigma = 40%, T = 2); CRR 3000 steps 4.48674 / 4.84829 / 6.92315.
    cases = [
        (36.0, 0.2, 1.0, 4.486452056868278),
        (36.0, 0.2, 2.0, 4.84789775713705),
        (40.0, 0.4, 2.0, 6.923138011921679),
    ]
    for s, sigma, t, expected in cases:
        res = pde_price(
            s,
            40.0,
            t,
            0.06,
            sigma,
            0.0,
            "put",
            style="american",
            space_steps=300,
            time_steps=300,
            american_method=method,
        )  # type: ignore[arg-type]
        assert res.price == pytest.approx(expected, abs=4e-4)
    one = pde_price(
        36.0,
        40.0,
        1.0,
        0.06,
        0.2,
        0.0,
        "put",
        style="american",
        space_steps=300,
        time_steps=300,
        american_method=method,
    )  # type: ignore[arg-type]
    assert one.price == pytest.approx(4.4865, abs=3e-4)
    assert -1.0 < one.delta < 0.0 and one.gamma > 0.0
    assert one.delta == pytest.approx(-0.69, abs=0.02)  # CRR delta of the same option


def test_pde_american_vs_crr_and_european_bounds() -> None:
    s, k, t, r, sigma, q = 90.0, 100.0, 1.0, 0.08, 0.3, 0.02
    am = pde_price(s, k, t, r, sigma, q, "put", style="american", space_steps=300, time_steps=300)
    eu = pde_price(s, k, t, r, sigma, q, "put", space_steps=300, time_steps=300)
    tree = crr_price(s, k, t, r, sigma, q, "put", steps=2000)
    assert am.price == pytest.approx(tree, abs=3e-3)  # CRR 2000 steps is itself ~1e-3 off
    assert am.price > eu.price + 0.1 and am.price >= k - s
    pen = pde_price(
        s,
        k,
        t,
        r,
        sigma,
        q,
        "put",
        style="american",
        space_steps=300,
        time_steps=300,
        american_method="penalty",
    )
    assert pen.price == pytest.approx(am.price, abs=1e-6)  # two LCP solvers, one answer
    # American call on a dividend-paying stock exercises early; without dividends it does not
    call_q = pde_price(
        100, 100, 1.0, 0.05, 0.3, 0.03, "call", style="american", space_steps=300, time_steps=300
    )
    assert call_q.price == pytest.approx(
        crr_price(100, 100, 1.0, 0.05, 0.3, 0.03, "call", steps=2000), abs=3e-3
    )
    no_q = pde_price(
        100, 100, 1.0, 0.05, 0.3, 0.0, "call", style="american", space_steps=300, time_steps=300
    )
    assert no_q.price == pytest.approx(bs_price(100, 100, 1.0, 0.05, 0.3, 0.0, "call"), abs=1e-3)


# ------------------------------------------------------------------------------ PDE: barriers
# QuantLib 1.44 BarrierOption + AnalyticBarrierEngine (continuous monitoring):
# S = K = 100, T = 1, r = 5%, q = 2%, sigma = 25%.
BARRIERS = [
    ("down-out", 85.0, "call", 9.92341353476156),
    ("down-out", 90.0, "put", 0.08681623474519995),
    ("up-out", 120.0, "call", 0.6726777274420603),
    ("up-out", 115.0, "put", 6.802826492704758),
    ("down-in", 90.0, "put", 8.1400208127088),
    ("up-in", 120.0, "call", 10.451084200616078),
]


@pytest.mark.parametrize(("btype", "level", "kind", "expected"), BARRIERS)
def test_pde_barrier_options_match_quantlib(
    btype: str, level: float, kind: str, expected: float
) -> None:
    res = pde_price(
        100,
        100,
        1.0,
        0.05,
        0.25,
        0.02,
        kind,
        barrier=level,  # type: ignore[arg-type]
        barrier_type=btype,
        space_steps=400,
        time_steps=400,
    )  # type: ignore[arg-type]
    assert res.price == pytest.approx(expected, abs=3e-4)


def test_pde_barrier_in_out_parity_rebate_and_limits() -> None:
    kw = dict(space_steps=300, time_steps=300)
    van = pde_price(100, 100, 1.0, 0.05, 0.25, 0.02, "put", **kw).price  # type: ignore[arg-type]
    out = pde_price(
        100, 100, 1.0, 0.05, 0.25, 0.02, "put", barrier=90, barrier_type="down-out", **kw
    )  # type: ignore[arg-type]
    inn = pde_price(
        100, 100, 1.0, 0.05, 0.25, 0.02, "put", barrier=90, barrier_type="down-in", **kw
    )  # type: ignore[arg-type]
    assert out.price + inn.price == pytest.approx(van, abs=1e-12)
    # a distant barrier is irrelevant; a knock-out is never worth more than the vanilla
    far = pde_price(
        100, 100, 1.0, 0.05, 0.25, 0.02, "put", barrier=30, barrier_type="down-out", **kw
    )  # type: ignore[arg-type]
    assert far.price == pytest.approx(van, abs=2e-3) and out.price < van
    # QuantLib 1.44: down-out put, H = 90, rebate 3 paid at the hit -> 2.0834368776821472
    reb = pde_price(
        100,
        100,
        1.0,
        0.05,
        0.25,
        0.02,
        "put",
        barrier=90,
        barrier_type="down-out",
        rebate=3.0,
        space_steps=400,
        time_steps=400,
    )
    assert reb.price == pytest.approx(2.0834368776821472, abs=3e-4)


# ------------------------------------------------------------------------------ PDE: inputs
def test_pde_rejects_bad_inputs() -> None:
    base: dict = dict(spot=100.0, strike=100.0, maturity=1.0, rate=0.03, sigma=0.2)
    pde_price(**base, space_steps=40, time_steps=10)
    for patch in (
        {"spot": -1.0},
        {"strike": 0.0},
        {"maturity": 0.0},
        {"sigma": 0.0},
        {"rate": float("nan")},
        {"kind": "straddle"},
        {"style": "bermudan"},
        {"space_steps": 4},
        {"theta": 0.2},
        {"boundary": "neumann"},
        {"american_method": "psor"},
        {"barrier": 90.0},
        {"barrier": 110.0, "barrier_type": "down-out"},  # barrier on the wrong side of spot
        {"barrier": 90.0, "barrier_type": "down-in", "style": "american"},
        {"sigma": lambda t, x: -0.2},
    ):
        with pytest.raises(ValueError):
            pde_price(**{**base, **patch})  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ Dupire
def test_flat_surface_gives_flat_local_vol() -> None:
    flat = lambda k, t: 0.04 * t  # noqa: E731 - sigma = 0.2
    for k, t in ((0.0, 0.5), (0.4, 1.0), (-0.7, 2.0), (0.1, 0.02)):
        assert dupire_local_vol(flat, k, t) == pytest.approx(0.2, abs=1e-9)
    grid = local_vol_grid(flat, [-0.3, 0.0, 0.3], [0.25, 1.0])
    assert len(grid) == 2 and len(grid[0]) == 3
    assert all(v == pytest.approx(0.2, abs=1e-9) for row in grid for v in row)


def test_time_dependent_flat_surface_recovers_forward_variance() -> None:
    # sigma_imp(T) with w = int_0^T v(s) ds, v(s) = 0.04 + 0.02 s  ->  local variance = v(T)
    w = lambda k, t: 0.04 * t + 0.01 * t * t  # noqa: E731
    for t in (0.3, 1.0, 2.5):
        assert dupire_local_variance(w, 0.2, t) == pytest.approx(0.04 + 0.02 * t, rel=1e-8)


def _ssvi_surface() -> SSVISurface:
    return SSVISurface(-0.4, PowerLawPhi(1.0, 0.5), (1.0,), (0.04,))


def test_dupire_matches_price_form_of_dupire_formula() -> None:
    # Independent route (r = q = 0, F = S = 1): sigma_loc^2 = 2 dC/dT / (K^2 d2C/dK2) from
    # finite differences of Black prices of the surface.
    surf = _ssvi_surface()

    def call(strike: float, t: float) -> float:
        return bs_price(
            1.0, strike, t, 0.0, math.sqrt(surf.w(math.log(strike), t) / t), 0.0, "call"
        )

    for strike, t in ((0.9, 0.6), (1.0, 0.8), (1.15, 1.0)):
        hk, ht = 1e-3, 1e-3
        c_t = (call(strike, t + ht) - call(strike, t - ht)) / (2 * ht)
        c_kk = (call(strike + hk, t) - 2 * call(strike, t) + call(strike - hk, t)) / (hk * hk)
        expected = 2.0 * c_t / (strike**2 * c_kk)
        assert dupire_local_variance(surf.w, math.log(strike), t) == pytest.approx(
            expected, rel=2e-3
        )


def test_dupire_flags_butterfly_and_calendar_arbitrage() -> None:
    vogt = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    surf = SVISurface((1.0,), (vogt,))
    with pytest.raises(ValueError, match="butterfly"):
        dupire_local_variance(surf.w, 0.88, 1.0)  # g(0.88) < 0
    assert dupire_local_variance(surf.w, 0.0, 1.0) > 0.0
    with pytest.raises(ValueError, match="calendar"):
        dupire_local_variance(lambda k, t: 0.04 * (2.0 - t), 0.0, 1.0)
    with pytest.raises(ValueError):
        dupire_local_variance(lambda k, t: 0.04 * t, 0.0, 0.0)


def test_local_vol_function_uses_forward_moneyness() -> None:
    surf = _ssvi_surface()
    s0, r, q = 100.0, 0.03, 0.01
    sigma = local_vol_function(surf.w, s0, r, q)
    t = 0.7
    x = math.log(s0) + (r - q) * t  # forward: k = 0
    assert sigma(t, x) == pytest.approx(dupire_local_vol(surf.w, 0.0, t), abs=1e-12)
    x_min = math.log(s0) + (r - q) * 1e-3
    assert sigma(0.0, x_min) == sigma(1e-3, x_min)  # clamped at t_min
    with pytest.raises(ValueError):
        local_vol_function(surf.w, -1.0)


def test_local_vol_surface_in_pde_reprices_input_calls() -> None:
    # SSVI surface (rho = -0.4, theta = 0.04 T, phi = theta^-1/2) satisfies the G-J conditions.
    # Local vol from Dupire plugged into the PDE must reprice Black calls at the surface vols.
    surf = _ssvi_surface()
    s0, r, q, t = 100.0, 0.03, 0.01, 1.0
    sigma = local_vol_function(surf.w, s0, r, q)
    fwd = s0 * math.exp((r - q) * t)
    for strike in (90.0, 100.0, 115.0):
        iv = math.sqrt(surf.w(math.log(strike / fwd), t) / t)
        target = bs_price(s0, strike, t, r, iv, q, "call")
        res = pde_price(s0, strike, t, r, sigma, q, "call", space_steps=200, time_steps=400)
        assert res.price == pytest.approx(target, abs=4e-3)  # 0.05% of a 9-unit option
    # a flat surface is a Black-Scholes world: the PDE price is the Black-Scholes price
    flat_sigma = local_vol_function(lambda k, tt: 0.09 * tt, s0, r, q)  # 30% vol
    res = pde_price(s0, 100.0, t, r, flat_sigma, q, "call", space_steps=400, time_steps=200)
    assert res.price == pytest.approx(bs_price(s0, 100.0, t, r, 0.3, q, "call"), abs=3e-4)


def test_pde_american_call_boundary_is_not_below_european_when_no_dividend() -> None:
    # Regression: the American Dirichlet boundary was s_hi - K, below the European
    # s_hi e^{-q tau} - K e^{-r tau}, so the American call fell under the European one.
    kw = dict(space_steps=400, time_steps=400, n_std=3.0)
    am = pde_price(100, 100, 3.0, 0.08, 0.15, 0.0, "call", style="american", **kw)  # type: ignore[arg-type]
    eu = pde_price(100, 100, 3.0, 0.08, 0.15, 0.0, "call", **kw)  # type: ignore[arg-type]
    assert am.price >= eu.price - 1e-12
    assert am.price == pytest.approx(eu.price, abs=1e-4)
