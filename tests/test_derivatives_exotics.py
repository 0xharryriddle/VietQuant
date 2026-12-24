"""Exotic option closed forms: QuantLib values, identities, PDE and Monte Carlo cross-checks.

Reference values marked "QuantLib 1.44" were generated with the QuantLib Python wheel 1.44
(flat curves and volatility, Actual/360, expiry in whole days so that the year fraction is
exact) and frozen here.  QuantLib is not imported by the tests.
"""

import math
import random

import pytest

from vietquant.derivatives.exotics import (
    BumpGreeks,
    asian_levy,
    asian_turnbull_wakeman,
    asset_or_nothing,
    barrier_price,
    cash_or_nothing,
    chooser_simple,
    forward_start,
    gap_option,
    greeks,
    kirk_spread,
    lookback_fixed,
    lookback_floating,
    margrabe_exchange,
    no_touch,
    one_touch,
    power_option,
)
from vietquant.derivatives.montecarlo import (
    BGK_BETA,
    GBMModel,
    MCConfig,
    barrier_knock_out_price,
    geometric_asian_price,
    mc_asian,
    mc_barrier,
    mc_price,
)
from vietquant.derivatives.pricing import bs_delta, bs_gamma, bs_price, bs_vega
from vietquant.numerics.pde import pde_price
from vietquant.numerics.quadrature import quad
from vietquant.numerics.special import normal_cdf, normal_pdf

# ---------------------------------------------------------------------------------- barriers
# QuantLib 1.44 AnalyticBarrierEngine: S=100, T=0.5 (180 days), r=0.08, q=0.04, rebate 3 (paid at
# the hit for knock-outs, at expiry for knock-ins that never knock in).
# Rows: (kind, direction, knock, strike, barrier, value at sigma=0.25, value at sigma=0.30).
QUANTLIB_BARRIERS = [
    ("call", "down", "out", 90, 95, 9.02456769496687, 8.833357928668297),
    ("call", "down", "out", 100, 95, 6.792436575025221, 7.028540221676424),
    ("call", "down", "out", 110, 95, 4.875857740147612, 5.413699979632961),
    ("call", "up", "out", 90, 105, 2.6789125048401097, 2.6340419513346074),
    ("call", "up", "out", 100, 105, 2.3580197908440534, 2.4389418850581426),
    ("call", "up", "out", 110, 105, 2.3453489463869635, 2.431532678555585),
    ("call", "down", "in", 90, 95, 7.762670209856359, 9.009344380681894),
    ("call", "down", "in", 100, 95, 4.010941850449072, 5.137038582877967),
    ("call", "down", "in", 110, 95, 2.0576127527282657, 2.85168278492653),
    ("call", "up", "in", 90, 105, 14.111173119603059, 15.209845914389637),
    ("call", "up", "in", 100, 105, 8.448206354250178, 9.727822475870303),
    ("call", "up", "in", 110, 105, 4.5909692661088535, 5.835035642377962),
    ("put", "down", "out", 90, 95, 2.2798379672015345, 2.416990336500982),
    ("put", "down", "out", 100, 95, 2.2947496333430912, 2.4258098557772554),
    ("put", "down", "out", 110, 95, 2.625213584548675, 2.6246068400019364),
    ("put", "up", "out", 90, 105, 3.775955132169753, 4.229237465240176),
    ("put", "up", "out", 100, 105, 5.49322767237194, 5.8032520062966935),
    ("put", "up", "out", 110, 105, 7.5187220821130865, 7.564957407127124),
    ("put", "down", "in", 90, 95, 2.9585821306552402, 3.87689416588275),
    ("put", "down", "in", 100, 95, 6.567705376687983, 7.7988455333339175),
    ("put", "down", "in", 110, 95, 11.975227884407206, 13.307746900637564),
    ("put", "up", "in", 90, 105, 1.4653126853069613, 2.0658325935176114),
    ("put", "up", "in", 100, 105, 3.3720750572790745, 4.422588939188535),
    ("put", "up", "in", 110, 105, 7.084567106462733, 8.368581889886432),
]

GRID = [
    (s, k, h, sigma, q)
    for s in (95.0, 100.0, 104.0)
    for k in (85.0, 100.0, 115.0)
    for h in (80.0, 92.0, 108.0, 125.0)
    for sigma in (0.15, 0.4)
    for q in (0.0, 0.07)
]


@pytest.mark.parametrize(("kind", "direction", "knock", "x", "h", "v25", "v30"), QUANTLIB_BARRIERS)
def test_barrier_matches_quantlib(kind, direction, knock, x, h, v25, v30):
    # 48 values, all eight barrier types with rebate; two closed-form implementations, so the
    # tolerance is rounding error.  (The parameters are those of the standard-barrier table in
    # Haug, The Complete Guide to Option Pricing Formulas; the printed values were not looked up.)
    kw = {"direction": direction, "knock": knock, "rebate": 3.0}
    got = barrier_price(100, x, h, 0.5, 0.08, 0.25, 0.04, kind, **kw)
    assert got == pytest.approx(v25, abs=1e-11)
    got = barrier_price(100, x, h, 0.5, 0.08, 0.30, 0.04, kind, **kw)
    assert got == pytest.approx(v30, abs=1e-11)


def test_barrier_in_out_parity():
    # identity: a knock-in plus the knock-out with the same barrier is the vanilla option
    for s, k, h, sigma, q in GRID:
        direction = "up" if h > s else "down"
        for kind in ("call", "put"):
            kw = {"direction": direction}
            total = barrier_price(s, k, h, 0.75, 0.05, sigma, q, kind, knock="in", **kw)
            total += barrier_price(s, k, h, 0.75, 0.05, sigma, q, kind, knock="out", **kw)
            assert total == pytest.approx(bs_price(s, k, 0.75, 0.05, sigma, q, kind), abs=1e-10)


def test_barrier_parity_with_rebate():
    # identity: with a rebate R the pair pays R exactly once, at the hit (knock-out) or at
    # expiry if there was no hit (knock-in): in + out = vanilla + R (one-touch + no-touch)
    for s, k, h, sigma, q in GRID[::5]:
        direction = "up" if h > s else "down"
        kw = {"direction": direction, "rebate": 2.5}
        total = barrier_price(s, k, h, 0.75, 0.05, sigma, q, "put", knock="in", **kw)
        total += barrier_price(s, k, h, 0.75, 0.05, sigma, q, "put", knock="out", **kw)
        cash = one_touch(s, h, 0.75, 0.05, sigma, q) + no_touch(s, h, 0.75, 0.05, sigma, q)
        vanilla = bs_price(s, k, 0.75, 0.05, sigma, q, "put")
        assert total == pytest.approx(vanilla + 2.5 * cash, abs=1e-10)


def test_barrier_knock_out_equals_existing_closed_form():
    # independent implementation in the repo (montecarlo.barrier_knock_out_price)
    for s, k, h, sigma, q in GRID:
        direction = "up" if h > s else "down"
        for kind in ("call", "put"):
            mine = barrier_price(
                s, k, h, 0.75, 0.05, sigma, q, kind, direction=direction, knock="out", rebate=1.5
            )
            ref = barrier_knock_out_price(s, k, h, 0.75, 0.05, sigma, q, kind, direction, 1.5)
            assert mine == pytest.approx(ref, abs=1e-11)


def test_barrier_knock_in_matches_pde():
    # Crank-Nicolson PDE, 400 x 200 grid.  The scheme is second order: the error against the
    # closed form is 5.6e-4 at 200 x 100 and 1.4e-4 at 400 x 200, so 4e-4 is the PDE's error.
    kw = {"space_steps": 400, "time_steps": 200}
    pde = pde_price(
        100, 100, 0.5, 0.08, 0.25, 0.04, "call", barrier=95, barrier_type="down-in", **kw
    )
    cf = barrier_price(100, 100, 95, 0.5, 0.08, 0.25, 0.04, "call", direction="down", knock="in")
    assert cf == pytest.approx(pde.price, abs=4e-4)
    pde = pde_price(100, 90, 0.5, 0.08, 0.25, 0.04, "put", barrier=105, barrier_type="up-in", **kw)
    cf = barrier_price(100, 90, 105, 0.5, 0.08, 0.25, 0.04, "put", direction="up", knock="in")
    assert cf == pytest.approx(pde.price, abs=4e-4)


def test_barrier_already_breached():
    # documented limits: a breached knock-out is worth the rebate, a breached knock-in is vanilla
    kw = {"direction": "up", "rebate": 2.0}
    assert barrier_price(110, 100, 105, 1.0, 0.05, 0.2, knock="out", **kw) == 2.0
    assert barrier_price(110, 100, 105, 1.0, 0.05, 0.2, knock="in", **kw) == pytest.approx(
        bs_price(110, 100, 1.0, 0.05, 0.2), abs=1e-14
    )
    assert barrier_price(90, 100, 95, 1.0, 0.05, 0.2, direction="down", knock="out") == 0.0


def test_barrier_discrete_monitoring_bgk():
    # Monte Carlo with discrete monitoring only (correction="none"), 40,000 antithetic paths.
    model = GBMModel.single(100.0, 0.05, 0.2)
    cfg = MCConfig(n_paths=40_000, seed=1, antithetic=True)
    # the shift is exactly a continuous barrier at H exp(+-0.5826 sigma sqrt(dt))
    shifted = 115.0 * math.exp(BGK_BETA * 0.2 * math.sqrt(1.0 / 12))
    kw = {"direction": "up", "knock": "out"}
    assert barrier_price(
        100, 100, 115, 1.0, 0.05, 0.2, 0.0, "put", monitoring_dt=1 / 12, **kw
    ) == pytest.approx(
        barrier_price(100, 100, shifted, 1.0, 0.05, 0.2, 0.0, "put", **kw), abs=1e-12
    )
    # payoff zero at the barrier (down-and-out call, up-and-out put), 12 dates: within 3 s.e.
    mc = mc_barrier(
        model, 100, 90, 1.0, 12, "call", direction="down", correction="none", config=cfg
    )
    cf = barrier_price(
        100, 100, 90, 1.0, 0.05, 0.2, direction="down", knock="out", monitoring_dt=1 / 12
    )
    assert abs(cf - mc.price) < 3 * mc.stderr
    mc = mc_barrier(model, 100, 115, 1.0, 12, "put", direction="up", correction="none", config=cfg)
    cf = barrier_price(100, 100, 115, 1.0, 0.05, 0.2, 0.0, "put", monitoring_dt=1 / 12, **kw)
    assert abs(cf - mc.price) < 3 * mc.stderr
    # payoff positive at the barrier (up-and-out call): the first-order shift leaves a visible
    # error (0.05 on a price of 1.49 at 50 dates) but removes most of the monitoring gap (0.32)
    mc = mc_barrier(model, 100, 120, 1.0, 50, "call", direction="up", correction="none", config=cfg)
    cont = barrier_price(100, 100, 120, 1.0, 0.05, 0.2, **kw)
    cf = barrier_price(100, 100, 120, 1.0, 0.05, 0.2, monitoring_dt=1 / 50, **kw)
    assert cont < cf
    assert abs(cf - mc.price) < 0.3 * abs(cont - mc.price)


def test_barrier_and_touch_at_small_volatility():
    # Regression: at small volatility the reflected terms (H/S)^(2 mu) N(.) are a huge power
    # times a vanishing probability and used to raise OverflowError.  Oracles: bs_price when
    # the barrier is out of reach or certain to be hit, and in-out parity everywhere.
    assert barrier_price(
        100, 100, 120, 1.0, 0.05, 0.005, direction="up", knock="out"
    ) == pytest.approx(bs_price(100, 100, 1.0, 0.05, 0.005), abs=1e-12)
    for sigma in (0.005, 0.001, 0.0002):
        for r, q in ((0.05, 0.0), (0.0, 0.05), (0.03, 0.03), (-0.02, 0.0)):
            drift_up = r > q
            for h in (80.0, 99.0, 101.0, 120.0):
                direction = "up" if h > 100.0 else "down"
                # the forward ends near 100 e^(+-0.05), 95.1 to 105.1: 80 and 120 are out of
                # reach; 99 or 101 is crossed for sure when the drift points at it (8+ standard
                # deviations at sigma = 0.005)
                unreachable = h in (80.0, 120.0)
                certain = r != q and h == (101.0 if drift_up else 99.0) and abs(r - q) == 0.05
                for kind in ("call", "put"):
                    for k in (90.0, 100.0, 110.0):
                        kw = {"direction": direction}
                        args = (100.0, k, h, 1.0, r, sigma, q, kind)
                        k_in = barrier_price(*args, knock="in", **kw)
                        k_out = barrier_price(*args, knock="out", **kw)
                        vanilla = bs_price(100.0, k, 1.0, r, sigma, q, kind)
                        assert k_in + k_out == pytest.approx(vanilla, abs=1e-10)
                        if unreachable:
                            assert k_out == pytest.approx(vanilla, abs=1e-12)
                        if certain:
                            assert k_in == pytest.approx(vanilla, abs=1e-10)
                        # with a rebate: paid once, at the hit or at expiry
                        cash = one_touch(100.0, h, 1.0, r, sigma, q) + no_touch(
                            100.0, h, 1.0, r, sigma, q
                        )
                        both = barrier_price(*args, knock="in", rebate=2.0, **kw) + barrier_price(
                            *args, knock="out", rebate=2.0, **kw
                        )
                        assert both == pytest.approx(vanilla + 2.0 * cash, abs=1e-10)
                if unreachable:
                    assert no_touch(100.0, h, 1.0, r, sigma, q) == pytest.approx(
                        math.exp(-r), abs=1e-12
                    )
            # lookbacks stay finite and above the deterministic payoff of the forward path
            for kind in ("call", "put"):
                floor = (
                    100.0 * abs(math.exp(-q) - math.exp(-r))
                    if (kind == "call") == drift_up
                    else 0.0
                )
                assert lookback_floating(100.0, 1.0, r, sigma, q, kind) >= floor - 1e-12
                assert math.isfinite(lookback_fixed(100.0, 100.0, 1.0, r, sigma, q, kind))
    # a barrier that is hit for sure at a known time: S e^(b tau) = H with b = r - sigma^2/2,
    # so the one-touch paid at the hit is e^(-r tau) up to a term of order sigma^2 (1e-5 here)
    tau = math.log(1.03) / (0.05 - 0.5 * 0.005**2)
    assert one_touch(100, 103, 1.0, 0.05, 0.005) == pytest.approx(math.exp(-0.05 * tau), abs=2e-5)


# ---------------------------------------------------------------------------------- digitals
def test_digitals_black_scholes_decomposition():
    # identity: vanilla = asset-or-nothing - K * cash-or-nothing (call), mirrored for the put
    for s, k, _, sigma, q in GRID[::3]:
        a_c = asset_or_nothing(s, k, 0.6, 0.04, sigma, q, "call")
        c_c = cash_or_nothing(s, k, 0.6, 0.04, sigma, q, "call")
        assert a_c - k * c_c == pytest.approx(bs_price(s, k, 0.6, 0.04, sigma, q), abs=1e-12)
        a_p = asset_or_nothing(s, k, 0.6, 0.04, sigma, q, "put")
        c_p = cash_or_nothing(s, k, 0.6, 0.04, sigma, q, "put")
        assert k * c_p - a_p == pytest.approx(bs_price(s, k, 0.6, 0.04, sigma, q, "put"), abs=1e-12)
        # the two cash digitals pay 1 for sure, the two asset digitals deliver the asset
        assert c_c + c_p == pytest.approx(math.exp(-0.04 * 0.6), abs=1e-14)
        assert a_c + a_p == pytest.approx(s * math.exp(-q * 0.6), abs=1e-12)


def test_digitals_match_quantlib():
    # QuantLib 1.44 AnalyticEuropeanEngine with CashOrNothingPayoff, AssetOrNothingPayoff and
    # GapPayoff.  Cash-or-nothing put: S=100, K=80, T=0.75, r=0.06, q=0.06, sigma=0.35, cash 10.
    assert cash_or_nothing(100, 80, 0.75, 0.06, 0.35, 0.06, "put", cash=10) == pytest.approx(
        2.671045684461347, abs=1e-13
    )
    # asset-or-nothing put: S=70, K=65, T=0.5, r=0.07, q=0.05, sigma=0.27
    assert asset_or_nothing(70, 65, 0.5, 0.07, 0.27, 0.05, "put") == pytest.approx(
        20.206947298368537, abs=1e-12
    )
    # gap call: S=50, trigger 50, strike 57, T=0.5, r=0.09, q=0, sigma=0.20 (a negative price)
    assert gap_option(50, 50, 57, 0.5, 0.09, 0.20) == pytest.approx(
        -0.005252489258789941, abs=1e-12
    )


def test_gap_option_identities():
    # trigger == strike is Black-Scholes; in general gap = asset digital - k * cash digital
    for kind in ("call", "put"):
        assert gap_option(100, 95, 95, 0.5, 0.03, 0.25, 0.01, kind) == pytest.approx(
            bs_price(100, 95, 0.5, 0.03, 0.25, 0.01, kind), abs=1e-12
        )
    gap = gap_option(100, 105, 98, 0.5, 0.03, 0.25, 0.01, "put")
    parts = 98 * cash_or_nothing(100, 105, 0.5, 0.03, 0.25, 0.01, "put") - asset_or_nothing(
        100, 105, 0.5, 0.03, 0.25, 0.01, "put"
    )
    assert gap == pytest.approx(parts, abs=1e-12)


# ------------------------------------------------------------------------------------- touch
def test_touch_matches_quantlib():
    # QuantLib 1.44, cash 15, H=100, T=0.5, r=0.10, q=0, sigma=0.20, spot 105 (lower barrier) and
    # 95 (upper barrier).  AnalyticDigitalAmericanEngine: cash paid at the hit.
    assert one_touch(105, 100, 0.5, 0.10, 0.20, payout=15) == pytest.approx(
        9.726393830820774, abs=1e-12
    )
    assert one_touch(95, 100, 0.5, 0.10, 0.20, payout=15) == pytest.approx(
        11.655259742368795, abs=1e-12
    )
    # AnalyticDigitalAmericanKOEngine: cash paid at expiry if the barrier was never hit
    assert no_touch(105, 100, 0.5, 0.10, 0.20, payout=15) == pytest.approx(
        4.908085455450736, abs=1e-12
    )
    assert no_touch(95, 100, 0.5, 0.10, 0.20, payout=15) == pytest.approx(
        3.046111783437228, abs=1e-12
    )


def test_touch_identities():
    for s, _, h, sigma, q in GRID[::4]:
        # hit-or-not is certain: one-touch paid at expiry + no-touch = discounted cash
        at_expiry = one_touch(s, h, 0.75, 0.05, sigma, q, payout=3.0, payment="expiry")
        assert at_expiry + no_touch(s, h, 0.75, 0.05, sigma, q, payout=3.0) == pytest.approx(
            3.0 * math.exp(-0.05 * 0.75), abs=1e-12
        )
        # being paid at the hit is worth more than being paid at expiry when r > 0
        at_hit = one_touch(s, h, 0.75, 0.05, sigma, q, payout=3.0)
        assert at_expiry < at_hit <= 3.0
        # with r = 0 the timing does not matter
        assert one_touch(s, h, 0.75, 0.0, sigma, q) == pytest.approx(
            one_touch(s, h, 0.75, 0.0, sigma, q, payment="expiry"), abs=1e-12
        )
        # a knock-out's rebate is a one-touch paid at the hit
        direction = "up" if h > s else "down"
        kw = {"direction": direction, "knock": "out"}
        with_rebate = barrier_price(s, 100, h, 0.75, 0.05, sigma, q, rebate=3.0, **kw)
        assert with_rebate - barrier_price(s, 100, h, 0.75, 0.05, sigma, q, **kw) == pytest.approx(
            at_hit, abs=1e-11
        )
    # already touched
    assert one_touch(100, 100, 1.0, 0.05, 0.2, payout=2.0) == 2.0
    assert one_touch(100, 100, 1.0, 0.05, 0.2, payment="expiry") == pytest.approx(math.exp(-0.05))
    assert no_touch(100, 100, 1.0, 0.05, 0.2) == 0.0


def test_one_touch_matches_pde_rebate():
    # PDE knock-out with rebate 1 minus the same without rebate is the one-touch paid at the hit
    # (400 x 200 Crank-Nicolson grid, measured difference 5e-6)
    kw = {"barrier": 110, "barrier_type": "up-out", "space_steps": 400, "time_steps": 200}
    with_rebate = pde_price(100, 100, 0.5, 0.08, 0.25, 0.04, "call", rebate=1.0, **kw).price
    without = pde_price(100, 100, 0.5, 0.08, 0.25, 0.04, "call", **kw).price
    assert one_touch(100, 110, 0.5, 0.08, 0.25, 0.04) == pytest.approx(
        with_rebate - without, abs=5e-5
    )


# --------------------------------------------------------------------------------- lookbacks
def _extreme_paths(s, t, r, sigma, q, n, seed):
    """Exact joint samples ``(S_t, max S, min S)`` of a GBM path.

    Given the end point ``x`` of a Brownian motion with volatility ``v = sigma sqrt(t)``, the
    maximum of the bridge is ``(x + sqrt(x^2 - 2 v^2 ln U)) / 2`` with ``U`` uniform (and the
    minimum by reflection), whatever the drift.  One step, no discretisation bias.  The maximum
    and the minimum are drawn independently, so use one of them per payoff.
    """
    rng = random.Random(seed)
    v = sigma * math.sqrt(t)
    mu = (r - q - 0.5 * sigma * sigma) * t
    out = []
    for _ in range(n):
        x = mu + v * rng.gauss(0.0, 1.0)
        hi = 0.5 * (x + math.sqrt(x * x - 2.0 * v * v * math.log(1.0 - rng.random())))
        lo = 0.5 * (x - math.sqrt(x * x - 2.0 * v * v * math.log(1.0 - rng.random())))
        out.append((s * math.exp(x), s * math.exp(hi), s * math.exp(lo)))
    return out


def _estimate(paths, payoff, discount):
    values = [payoff(*p) for p in paths]
    n = len(values)
    mean = math.fsum(values) / n
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    return discount * mean, discount * sd / math.sqrt(n)


def test_lookback_matches_quantlib():
    # QuantLib 1.44 AnalyticContinuousFloatingLookbackEngine.
    # call, S=120, running minimum 100, T=0.5, r=0.10, q=0.06, sigma=0.30
    assert lookback_floating(120, 0.5, 0.10, 0.30, 0.06, "call", extreme=100) == pytest.approx(
        25.35335527181021, abs=1e-11
    )
    # put, S=100, running maximum 110, T=0.5, r=0.10, q=0.04, sigma=0.30
    assert lookback_floating(100, 0.5, 0.10, 0.30, 0.04, "put", extreme=110) == pytest.approx(
        17.712370449516268, abs=1e-11
    )
    # call, S=100, running minimum 93, T=0.8, r=0.06, q=0.02, sigma=0.25
    assert lookback_floating(100, 0.8, 0.06, 0.25, 0.02, extreme=93) == pytest.approx(
        18.588438461152748, abs=1e-11
    )
    # QuantLib 1.44 AnalyticContinuousFixedLookbackEngine: S = running extreme = 100, r=0.10,
    # q=0; key (kind, T, strike), columns sigma = 0.10, 0.20, 0.30
    table = {
        ("call", 0.5, 95): (13.268722361148935, 18.926336989228297, 24.985760140325393),
        ("call", 0.5, 100): (8.512575238645365, 14.170189866724726, 20.229613017821823),
        ("call", 0.5, 105): (4.390793522206866, 9.89053230962383, 15.851199029801094),
        ("call", 1.0, 95): (18.32415281559374, 26.073055287186378, 34.71161834136831),
        ("call", 1.0, 100): (13.799965725413946, 21.54886819700658, 30.187431251188507),
        ("call", 1.0, 105): (9.544489945341802, 17.29647968085158, 25.90018979463322),
        ("put", 0.5, 95): (0.6899329066325354, 4.444777261815144, 8.921301544387639),
        ("put", 0.5, 100): (3.391664811220331, 8.317720806810396, 13.157879570425344),
        ("put", 0.5, 105): (8.1478119337239, 13.073867929313966, 17.914026692928914),
        ("put", 1.0, 95): (1.0533670756317857, 6.281344617066076, 12.237535043454145),
        ("put", 1.0, 100): (3.80789461918969, 10.12935836132172, 16.388856866402634),
        ("put", 1.0, 105): (8.332081709369486, 14.653545451501518, 20.91304395658243),
    }
    for (kind, t, x), values in table.items():
        for sigma, value in zip((0.1, 0.2, 0.3), values, strict=True):
            assert lookback_fixed(100, x, t, 0.10, sigma, 0.0, kind) == pytest.approx(
                value, abs=1e-11
            )


def test_lookback_matches_exact_monte_carlo():
    # 100,000 exact samples of (S_T, running max, running min): no discretisation bias, so the
    # tolerance is 3 standard errors (0.09 to 0.16 on prices of 9.6 to 18.7)
    s, t, r, sigma, q = 100.0, 0.5, 0.10, 0.3, 0.04
    paths = _extreme_paths(s, t, r, sigma, q, 100_000, seed=7)
    disc = math.exp(-r * t)
    cases = [
        (lambda st, hi, lo: st - min(lo, 90.0), lookback_floating(s, t, r, sigma, q, extreme=90.0)),
        (
            lambda st, hi, lo: max(hi, 110.0) - st,
            lookback_floating(s, t, r, sigma, q, "put", extreme=110.0),
        ),
        (
            lambda st, hi, lo: max(max(hi, 104.0) - 105.0, 0.0),
            lookback_fixed(s, 105.0, t, r, sigma, q, "call", extreme=104.0),
        ),
        (
            lambda st, hi, lo: max(95.0 - min(lo, 97.0), 0.0),
            lookback_fixed(s, 95.0, t, r, sigma, q, "put", extreme=97.0),
        ),
        (lambda st, hi, lo: 1.0 if hi < 115.0 else 0.0, no_touch(s, 115.0, t, r, sigma, q)),
        (
            lambda st, hi, lo: 1.0 if lo <= 88.0 else 0.0,
            one_touch(s, 88.0, t, r, sigma, q, payment="expiry"),
        ),
    ]
    for payoff, closed in cases:
        price, stderr = _estimate(paths, payoff, disc)
        assert abs(price - closed) < 3 * stderr


def test_lookback_matches_grid_monte_carlo():
    # mc_price on a 64-step grid sees only the maximum over the grid dates, which is too low.
    # Uncorrected, the put comes out at 14.37 against 16.07: a bias of 1.70.  Multiplying the
    # grid maximum by exp(0.5826 sigma sqrt(dt)), the barrier continuity shift, removes the
    # leading term; what is left is o(sqrt(dt)), allowed for as 0.05 on top of 3 standard errors.
    n, sigma, t = 64, 0.3, 0.5
    shift = math.exp(BGK_BETA * sigma * math.sqrt(t / n))
    model = GBMModel.single(100.0, 0.10, sigma, 0.04)
    cfg = MCConfig(n_paths=10_000, seed=3, antithetic=True)
    mc = mc_price(model, t, n, lambda path: max(path[0]) * shift - path[0][-1], (), cfg)
    closed = lookback_floating(100, t, 0.10, sigma, 0.04, "put")
    assert abs(mc.price - closed) < 3 * mc.stderr + 0.05


# mpmath 1.4.1, 60 digits: the Goldman-Sosin-Gatto / Conze-Viswanathan closed form of the module
# docstring evaluated directly, with r = 0.06 and S = 100; at r = q the carry is set to 1e-45,
# which gives the b -> 0 limit to more than 40 digits.  Carries of 0, 1e-9 and 3e-4 (-1e-4 for
# T = 5) put rows on both sides of the module's switch to its series form.
# Rows: (type, kind, strike, T, sigma, q, running extreme, value).
MPMATH_LOOKBACKS = [
    ("floating", "call", None, 0.25, 0.2, 0.06, 93, 9.42982611424142120),
    ("floating", "put", None, 0.25, 0.2, 0.06, 112, 13.1889586995016881),
    ("fixed", "call", 105, 0.25, 0.2, 0.06, 103, 4.17730632313926437),
    ("fixed", "put", 95, 0.25, 0.2, 0.06, 100, 3.62398461136418459),
    ("floating", "call", None, 0.25, 0.2, 0.059999999, 93, 9.42982613138922473),
    ("floating", "put", None, 0.25, 0.2, 0.059999999, 112, 13.1889586803722017),
    ("fixed", "call", 105, 0.25, 0.2, 0.059999999, 103, 4.17730633416756129),
    ("fixed", "put", 95, 0.25, 0.2, 0.059999999, 100, 3.62398460226083284),
    ("floating", "call", None, 0.25, 0.2, 0.0597, 93, 9.43497144548020101),
    ("floating", "put", None, 0.25, 0.2, 0.0597, 112, 13.1832203770758117),
    ("fixed", "call", 105, 0.25, 0.2, 0.0597, 103, 4.18061578645002422),
    ("fixed", "put", 95, 0.25, 0.2, 0.0597, 100, 3.62125431401160240),
    ("floating", "call", None, 30, 0.2, 0.06, 93, 10.2148006480760750),
    ("floating", "put", None, 30, 0.2, 0.06, 112, 20.2656628112522852),
    ("fixed", "call", 105, 30, 0.2, 0.06, 103, 19.3187105008044632),
    ("fixed", "put", 95, 30, 0.2, 0.06, 100, 9.38124050476460551),
    ("floating", "call", None, 30, 0.2, 0.059999999, 93, 10.2148010496358867),
    ("floating", "put", None, 30, 0.2, 0.059999999, 112, 20.2656628614518472),
    ("fixed", "call", 105, 30, 0.2, 0.059999999, 103, 19.3187110498440337),
    ("fixed", "put", 95, 30, 0.2, 0.059999999, 100, 9.38124041013079346),
    ("floating", "call", None, 30, 0.2, 0.0597, 93, 10.3359303446273329),
    ("floating", "put", None, 30, 0.2, 0.0597, 112, 20.2808480379131254),
    ("fixed", "call", 105, 30, 0.2, 0.0597, 103, 19.4842178580686882),
    ("fixed", "put", 95, 30, 0.2, 0.0597, 100, 9.35284023834432879),
    ("floating", "call", None, 5, 0.25, 0.06, 93, 27.8705032819364442),
    ("floating", "put", None, 5, 0.25, 0.06, 112, 40.2365689152011738),
    ("fixed", "call", 105, 5, 0.25, 0.06, 103, 35.7325401670767721),
    ("fixed", "put", 95, 5, 0.25, 0.06, 100, 24.0736907980454812),
    ("floating", "call", None, 5, 0.25, 0.0601, 93, 27.8448493454143836),
    ("floating", "put", None, 5, 0.25, 0.0601, 112, 40.2461247999466032),
    ("fixed", "call", 105, 5, 0.25, 0.0601, 103, 35.7043816272758388),
    ("fixed", "put", 95, 5, 0.25, 0.0601, 100, 24.0851771108718841),
]


def test_lookback_small_carry_matches_mpmath():
    # Regression: r = q used to be a linear interpolation in b with an error that grew with T
    # (2.6e-5 at T = 30).  Measured error of the current form over these rows: 1.5e-12.
    for typ, kind, k, t, sigma, q, extreme, value in MPMATH_LOOKBACKS:
        if typ == "floating":
            got = lookback_floating(100, t, 0.06, sigma, q, kind, extreme=extreme)
        else:
            got = lookback_fixed(100, k, t, 0.06, sigma, q, kind, extreme=extreme)
        assert got == pytest.approx(value, abs=1e-10)


def test_lookback_zero_carry_and_identities():
    # Zero-carry (b = 0) limit of the floating-strike call, a separate closed form:
    # c = S e^(-rT) N(a1) - Smin e^(-rT) N(a2) + S e^(-rT) sigma sqrt(T) [n(a1) + a1 (N(a1) - 1)]
    # It follows from the general formula by taking b -> 0 in [e^(bT) N(-a1) - (S/m)^(-w)
    # N(-a1 + w sigma sqrt(T))] / w, w = 2b/sigma^2 (derivation in the _pv_extreme docstring);
    # the mpmath rows above check the same limit numerically.
    s, m, t, r, sigma = 100.0, 93.0, 0.8, 0.06, 0.25
    st = sigma * math.sqrt(t)
    a1 = (math.log(s / m) + 0.5 * sigma * sigma * t) / st
    disc = math.exp(-r * t)
    expected = (
        s * disc * normal_cdf(a1)
        - m * disc * normal_cdf(a1 - st)
        + s * disc * st * (normal_pdf(a1) + a1 * (normal_cdf(a1) - 1.0))
    )
    assert lookback_floating(s, t, r, sigma, r, extreme=m) == pytest.approx(expected, abs=1e-12)
    # continuity across the switch to the series form at |2 b sqrt(t) / sigma| = 1e-3
    # (the price moves about 40 per unit of b, so 2e-8 of carry moves it by about 1e-6)
    b_switch = 1e-3 * sigma / (2.0 * math.sqrt(t))
    below = lookback_floating(s, t, r, sigma, r - 0.9999 * b_switch, extreme=m)
    above = lookback_floating(s, t, r, sigma, r - 1.0001 * b_switch, extreme=m)
    assert abs(above - below) < 1e-5
    # fixed-strike call = floating-strike put with running max max(K, M) + forward - PV(strike)
    for k, mx in ((95.0, 108.0), (120.0, 108.0)):
        fixed = lookback_fixed(s, k, t, r, sigma, 0.02, "call", extreme=mx)
        floating = lookback_floating(s, t, r, sigma, 0.02, "put", extreme=max(k, mx))
        assert fixed == pytest.approx(
            floating + s * math.exp(-0.02 * t) - k * math.exp(-r * t), abs=1e-11
        )
    # a lookback is worth more than the vanilla option struck at the current extreme
    assert lookback_floating(s, t, r, sigma, 0.02, extreme=m) > bs_price(s, m, t, r, sigma, 0.02)
    assert lookback_fixed(s, 105, t, r, sigma, 0.02) > bs_price(s, 105, t, r, sigma, 0.02)


# ------------------------------------------------------------------------------------ Asians
def _levy_literal(s, s_a, x, t_total, t_rem, r, b, sigma):
    """Levy's call formula of the ``asian_levy`` docstring, coded term by term (needs b != 0)."""
    s_e = s / (t_total * b) * (math.exp((b - r) * t_rem) - math.exp(-r * t_rem))
    m = (
        2.0
        * s
        * s
        / (b + sigma**2)
        * (
            (math.exp((2.0 * b + sigma**2) * t_rem) - 1.0) / (2.0 * b + sigma**2)
            - (math.exp(b * t_rem) - 1.0) / b
        )
    )
    d = m / t_total**2
    v = math.log(d) - 2.0 * (r * t_rem + math.log(s_e))
    x_star = x - (t_total - t_rem) / t_total * s_a
    d1 = (0.5 * math.log(d) - math.log(x_star)) / math.sqrt(v)
    d2 = d1 - math.sqrt(v)
    return s_e * normal_cdf(d1) - x_star * math.exp(-r * t_rem) * normal_cdf(d2)


def test_asian_matches_quantlib_levy_engine():
    # QuantLib 1.44 ContinuousArithmeticAsianLevyEngine, arithmetic average-price calls.
    # (1) S=6.80, K=6.90, T=0.5, r=0.07, q=0.09, sigma=0.14, averaging starts today.
    # Here b + sigma^2 = -0.0004 and Levy's expression for M subtracts two nearly equal terms
    # before dividing by it, so the literal form is good to about 1e-9 only (checked with
    # 50-digit decimals: the module's form of the same moment is good to 1e-14).  QuantLib and
    # the literal formula below both differ from the module by less than 2e-9.
    assert asian_levy(6.80, 6.90, 0.5, 0.07, 0.14, 0.09) == pytest.approx(
        0.09441578066183903, abs=1e-8
    )
    assert asian_turnbull_wakeman(6.80, 6.90, 0.5, 0.07, 0.14, 0.09) == pytest.approx(
        0.09441578066183903, abs=1e-8
    )
    # (2) S=K=100, T=1, r=0.05, q=0.02, sigma=0.20, averaging starts today
    assert asian_levy(100, 100, 1.0, 0.05, 0.2, 0.02) == pytest.approx(
        5.1942982946226595, abs=1e-10
    )
    # (3) S=100, K=105, T=0.5 left, r=0.10, q=0.05, sigma=0.15, averaging began 0.25 years ago,
    # average so far 98
    assert asian_levy(100, 105, 0.5, 0.10, 0.15, 0.05, elapsed=0.25, average=98) == pytest.approx(
        0.26739720533765926, abs=1e-10
    )
    # the docstring formula coded term by term, with and without an accrued average
    assert asian_levy(6.80, 6.90, 0.5, 0.07, 0.14, 0.09) == pytest.approx(
        _levy_literal(6.80, 6.80, 6.90, 0.5, 0.5, 0.07, -0.02, 0.14), abs=1e-8
    )
    assert asian_levy(100, 105, 0.5, 0.10, 0.15, 0.05, elapsed=0.25, average=98) == pytest.approx(
        _levy_literal(100, 98, 105, 0.75, 0.5, 0.10, 0.05, 0.15), abs=1e-10
    )


def test_asian_levy_equals_turnbull_wakeman():
    # both are the same two-moment lognormal match, written in different variables
    for kind in ("call", "put"):
        for q, elapsed, average in ((0.0, 0.0, None), (0.03, 0.4, 97.0), (0.08, 0.1, 110.0)):
            kw = {"elapsed": elapsed, "average": average}
            assert asian_levy(100, 103, 0.7, 0.05, 0.3, q, kind, **kw) == pytest.approx(
                asian_turnbull_wakeman(100, 103, 0.7, 0.05, 0.3, q, kind, **kw), abs=1e-12
            )


def test_asian_matches_monte_carlo():
    # mc_asian: 250 equally spaced fixings, geometric control variate (standard error ~0.004).
    # Two documented gaps separate it from the closed forms:
    # 1. discrete vs continuous averaging, estimated by the exact geometric-Asian difference
    #    (about 0.016 here) and added to the continuous approximation;
    # 2. the lognormal approximation error, up to 0.04 at sigma sqrt(T) = 0.2 for strikes
    #    90-110 (measured; the match overprices low strikes and underprices high ones).
    model = GBMModel.single(100.0, 0.05, 0.2, 0.02)
    cfg = MCConfig(n_paths=2_000, seed=5, antithetic=True)
    for strike in (90.0, 100.0, 110.0):
        mc = mc_asian(model, strike, 1.0, 250, "call", config=cfg)
        discrete_gap = geometric_asian_price(
            100, strike, 1.0, 0.05, 0.2, 0.02, 250, "call"
        ) - geometric_asian_price(100, strike, 1.0, 0.05, 0.2, 0.02, None, "call")
        approx = asian_turnbull_wakeman(100, strike, 1.0, 0.05, 0.2, 0.02) + discrete_gap
        assert abs(approx - mc.price) < 3 * mc.stderr + 0.04
        assert asian_levy(100, strike, 1.0, 0.05, 0.2, 0.02) + discrete_gap == pytest.approx(
            mc.price, abs=3 * mc.stderr + 0.04
        )


def test_asian_forward_start_window_matches_monte_carlo():
    # averaging over [0.5, 1]: 100 steps, the payoff averages the last 50 fixings.  Tolerance:
    # 3 standard errors + 0.06 for the fixing grid and the lognormal approximation.
    model = GBMModel.single(100.0, 0.05, 0.2, 0.02)
    cfg = MCConfig(n_paths=6_000, seed=9, antithetic=True)
    mc = mc_price(
        model, 1.0, 100, lambda path: max(math.fsum(path[0][51:]) / 50.0 - 100.0, 0.0), (), cfg
    )
    approx = asian_turnbull_wakeman(100, 100, 1.0, 0.05, 0.2, 0.02, start=0.5)
    assert abs(approx - mc.price) < 3 * mc.stderr + 0.06
    # limit: a window that shrinks to the expiry date is the European option
    assert asian_turnbull_wakeman(
        100, 100, 1.0, 0.05, 0.2, 0.02, start=1.0 - 1e-9
    ) == pytest.approx(bs_price(100, 100, 1.0, 0.05, 0.2, 0.02), abs=1e-6)


def test_asian_accrued_average_and_parity():
    s, k, t, r, sigma, q, elapsed, avg = 100.0, 95.0, 0.5, 0.06, 0.3, 0.02, 0.5, 104.0
    b = r - q
    mean_rest = s * (math.exp(b * t) - 1.0) / (b * t)  # E[average over the remaining window]
    weight = t / (elapsed + t)
    fwd_avg = (1.0 - weight) * avg + weight * mean_rest
    # put-call parity on the average: C - P = e^(-rt) (E[A] - K), exact for a moment match
    for fn in (asian_turnbull_wakeman, asian_levy):
        c = fn(s, k, t, r, sigma, q, "call", elapsed=elapsed, average=avg)
        p = fn(s, k, t, r, sigma, q, "put", elapsed=elapsed, average=avg)
        assert c - p == pytest.approx(math.exp(-r * t) * (fwd_avg - k), abs=1e-12)
        # accrued average so high that the call is exercised for sure: K' <= 0
        sure = fn(s, 40.0, t, r, sigma, q, "call", elapsed=elapsed, average=avg)
        assert sure == pytest.approx(math.exp(-r * t) * (fwd_avg - 40.0), abs=1e-12)
        assert fn(s, 40.0, t, r, sigma, q, "put", elapsed=elapsed, average=avg) == 0.0
    # the small-carry branch (quadrature) joins the closed form: prices at b t just below and
    # just above the 1e-3 switch differ only by the sensitivity to b (~30 per unit of b)
    lo = asian_turnbull_wakeman(100, 100, 1.0, 0.05, 0.3, 0.05 - 0.9999e-3)
    hi = asian_turnbull_wakeman(100, 100, 1.0, 0.05, 0.3, 0.05 - 1.0001e-3)
    assert abs(hi - lo) < 1e-4
    # an average is less volatile than the terminal price
    assert asian_levy(100, 100, 1.0, 0.05, 0.3) < bs_price(100, 100, 1.0, 0.05, 0.3)


# ------------------------------------------------------------- chooser, forward start, power
def test_chooser():
    # QuantLib 1.44 AnalyticSimpleChooserEngine: S=50, K=50, choose at 0.25, expiry 0.5, r=0.08,
    # q=0, sigma=0.25
    assert chooser_simple(50, 50, 0.25, 0.5, 0.08, 0.25) == pytest.approx(
        6.107077498162336, abs=1e-12
    )
    # Rubinstein's parity: chooser = call(K, T) + e^(-q(T-t)) put(K e^(-(r-q)(T-t)), t)
    s, k, tc, t, r, sigma, q = 100.0, 105.0, 0.3, 1.0, 0.04, 0.3, 0.015
    parts = bs_price(s, k, t, r, sigma, q) + math.exp(-q * (t - tc)) * bs_price(
        s, k * math.exp(-(r - q) * (t - tc)), tc, r, sigma, q, "put"
    )
    assert chooser_simple(s, k, tc, t, r, sigma, q) == pytest.approx(parts, abs=1e-12)
    # choosing at expiry is a straddle
    straddle = bs_price(s, k, t, r, sigma, q) + bs_price(s, k, t, r, sigma, q, "put")
    assert chooser_simple(s, k, t, t, r, sigma, q) == pytest.approx(straddle, abs=1e-12)


def test_forward_start():
    # QuantLib 1.44 ForwardEuropeanEngine (ForwardVanillaOption, moneyness 1.1, reset at 0.25):
    # S=60, T=1, r=0.08, q=0.04, sigma=0.30
    assert forward_start(60, 1.1, 0.25, 1.0, 0.08, 0.30, 0.04) == pytest.approx(
        4.406454339365001, abs=1e-12
    )
    # starting now is the plain option; the price is proportional to the spot
    assert forward_start(60, 1.1, 0.0, 1.0, 0.08, 0.30, 0.04, "put") == pytest.approx(
        bs_price(60, 66, 1.0, 0.08, 0.30, 0.04, "put"), abs=1e-13
    )
    assert forward_start(120, 1.1, 0.25, 1.0, 0.08, 0.30, 0.04) == pytest.approx(
        2.0 * forward_start(60, 1.1, 0.25, 1.0, 0.08, 0.30, 0.04), abs=1e-12
    )


def test_power_option():
    # power 1 is Black-Scholes
    for kind in ("call", "put"):
        assert power_option(100, 95, 0.7, 0.04, 0.3, 0.01, kind, power=1.0) == pytest.approx(
            bs_price(100, 95, 0.7, 0.04, 0.3, 0.01, kind), abs=1e-12
        )
    # independent method: integrate the payoff against the normal density (adaptive
    # Gauss-Kronrod, split at the kink of the payoff)
    s, k, t, r, sigma, q, p = 10.0, 100.0, 0.5, 0.08, 0.10, 0.03, 2.0
    drift, vol = (r - q - 0.5 * sigma * sigma) * t, sigma * math.sqrt(t)
    kink = (math.log(k ** (1.0 / p) / s) - drift) / vol
    integral = quad(
        lambda z: ((s * math.exp(drift + vol * z)) ** p - k) * normal_pdf(z), kink, 12.0
    )
    assert power_option(s, k, t, r, sigma, q, power=p) == pytest.approx(
        math.exp(-r * t) * integral, abs=1e-9
    )
    # parity: C - P = e^(-rt) (E[S^p] - K)
    fwd = s**p * math.exp((p * (r - q) + 0.5 * p * (p - 1.0) * sigma * sigma) * t)
    diff = power_option(s, k, t, r, sigma, q, power=p) - power_option(
        s, k, t, r, sigma, q, "put", power=p
    )
    assert diff == pytest.approx(math.exp(-r * t) * (fwd - k), abs=1e-11)


# -------------------------------------------------------------------------------- two assets
def test_margrabe():
    # QuantLib 1.44 AnalyticEuropeanMargrabeEngine: S1=22, S2=20, T=0.1 (36 days), q1=0.06,
    # q2=0.04, sigma1=0.20, sigma2=0.15; rho = -0.5, 0, 0.5
    for rho, value in (
        (-0.5, 2.125061998711741),
        (0.0, 2.0445612595538902),
        (0.5, 1.9735725315956576),
    ):
        assert margrabe_exchange(22, 20, 0.1, 0.20, 0.15, rho, 0.06, 0.04) == pytest.approx(
            value, abs=1e-12
        )
    # the second asset is cash: no volatility, "dividend yield" r, price K -> Black-Scholes
    for k in (90.0, 100.0, 115.0):
        assert margrabe_exchange(100, k, 0.8, 0.25, 0.0, 0.0, 0.02, 0.05) == pytest.approx(
            bs_price(100, k, 0.8, 0.05, 0.25, 0.02), abs=1e-12
        )
        # and with cash as the first asset it is the put
        assert margrabe_exchange(k, 100, 0.8, 0.0, 0.25, 0.0, 0.05, 0.02) == pytest.approx(
            bs_price(100, k, 0.8, 0.05, 0.25, 0.02, "put"), abs=1e-12
        )
    # parity between the two directions: max(a - b, 0) - max(b - a, 0) = a - b
    one = margrabe_exchange(22, 20, 0.5, 0.2, 0.3, 0.4, 0.01, 0.03, quantity1=2.0, quantity2=2.5)
    two = margrabe_exchange(20, 22, 0.5, 0.3, 0.2, 0.4, 0.03, 0.01, quantity1=2.5, quantity2=2.0)
    assert one - two == pytest.approx(
        2.0 * 22 * math.exp(-0.005) - 2.5 * 20 * math.exp(-0.015), abs=1e-12
    )
    # perfectly correlated assets with equal volatility: no randomness left in the ratio
    assert margrabe_exchange(22, 20, 0.5, 0.2, 0.2, 1.0) == pytest.approx(2.0, abs=1e-12)


def test_kirk_spread():
    # QuantLib 1.44 KirkEngine (BasketOption with SpreadBasketPayoff on two BlackProcess
    # futures): F1=28, F2=20, K=7, T=0.25, r=0.05, sigma1=0.29, sigma2=0.36, rho=0.42.
    # Futures: q1 = q2 = r.
    assert kirk_spread(28, 20, 7, 0.25, 0.05, 0.29, 0.36, 0.42, 0.05, 0.05) == pytest.approx(
        2.1670484541050494, abs=1e-12
    )
    assert kirk_spread(28, 20, 7, 0.25, 0.05, 0.29, 0.36, 0.42, 0.05, 0.05, "put") == pytest.approx(
        1.1794706536111692, abs=1e-12
    )
    # zero strike is the Margrabe exchange option (exact)
    assert kirk_spread(100, 90, 0.0, 1.0, 0.05, 0.3, 0.2, 0.4, 0.02, 0.01) == pytest.approx(
        margrabe_exchange(100, 90, 1.0, 0.3, 0.2, 0.4, 0.02, 0.01), abs=1e-12
    )
    # put-call parity
    c = kirk_spread(100, 90, 5.0, 1.0, 0.05, 0.3, 0.2, 0.4, 0.02, 0.01)
    p = kirk_spread(100, 90, 5.0, 1.0, 0.05, 0.3, 0.2, 0.4, 0.02, 0.01, "put")
    fwd_spread = 100 * math.exp(-0.02) - 90 * math.exp(-0.01) - 5.0 * math.exp(-0.05)
    assert c - p == pytest.approx(fwd_spread, abs=1e-12)


def test_kirk_spread_matches_monte_carlo():
    # two correlated GBMs, one exact step, 40,000 antithetic paths, the zero-strike payoff as
    # control variate with its exact Margrabe mean (standard error ~0.004).  Kirk's formula is
    # an approximation: measured error 0.008 at K=5 and 0.005 at K=10, allowed for as 0.01.
    model = GBMModel((100.0, 90.0), 0.05, (0.3, 0.2), (0.02, 0.01), ((1.0, 0.4), (0.4, 1.0)))
    cfg = MCConfig(n_paths=40_000, seed=11, antithetic=True)
    control = (
        lambda path: max(path[0][-1] - path[1][-1], 0.0),
        margrabe_exchange(100, 90, 1.0, 0.3, 0.2, 0.4, 0.02, 0.01) * math.exp(0.05),
    )
    for strike in (5.0, 10.0):
        mc = mc_price(
            model,
            1.0,
            1,
            lambda path, k=strike: max(path[0][-1] - path[1][-1] - k, 0.0),
            (control,),
            cfg,
        )
        kirk = kirk_spread(100, 90, strike, 1.0, 0.05, 0.3, 0.2, 0.4, 0.02, 0.01)
        assert abs(kirk - mc.price) < 3 * mc.stderr + 0.01


# ------------------------------------------------------------------------------------ Greeks
def test_greeks_match_black_scholes_closed_forms():
    s, k, t, r, sigma, q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.015
    for kind in ("call", "put"):
        g = greeks(bs_price, s=s, k=k, t=t, r=r, sigma=sigma, q=q, kind=kind)
        assert isinstance(g, BumpGreeks)
        assert g.price == bs_price(s, k, t, r, sigma, q, kind)
        # central differences: error O(bump^2); tolerances are above the measured errors
        assert g.delta == pytest.approx(bs_delta(s, k, t, r, sigma, q, kind), abs=1e-7)
        assert g.gamma == pytest.approx(bs_gamma(s, k, t, r, sigma, q, kind), abs=1e-7)
        assert g.vega == pytest.approx(bs_vega(s, k, t, r, sigma, q, kind), abs=1e-5)
        # closed-form theta and rho of Black-Scholes-Merton, written out (derivatives of bs_price)
        phi = 1.0 if kind == "call" else -1.0
        st = sigma * math.sqrt(t)
        d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / st
        d2 = d1 - st
        theta = (
            -s * math.exp(-q * t) * normal_pdf(d1) * sigma / (2.0 * math.sqrt(t))
            + phi * q * s * math.exp(-q * t) * normal_cdf(phi * d1)
            - phi * r * k * math.exp(-r * t) * normal_cdf(phi * d2)
        )
        rho = phi * k * t * math.exp(-r * t) * normal_cdf(phi * d2)
        assert g.theta == pytest.approx(theta, abs=1e-6)
        assert g.rho == pytest.approx(rho, abs=1e-6)


def test_greeks_on_exotics():
    # in-out parity carries over to every Greek
    kw = {"s": 100.0, "k": 100.0, "h": 120.0, "t": 1.0, "r": 0.05, "sigma": 0.2, "direction": "up"}
    g_in = greeks(barrier_price, knock="in", **kw)
    g_out = greeks(barrier_price, knock="out", **kw)
    g_van = greeks(bs_price, s=100.0, k=100.0, t=1.0, r=0.05, sigma=0.2)
    for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
        assert getattr(g_in, name) + getattr(g_out, name) == pytest.approx(
            getattr(g_van, name), abs=1e-6
        )
    # the PDE solver's own delta and gamma of the knock-out (400 x 200 grid)
    pde = pde_price(
        100,
        100,
        1.0,
        0.05,
        0.2,
        barrier=120,
        barrier_type="up-out",
        space_steps=400,
        time_steps=200,
    )
    assert g_out.delta == pytest.approx(pde.delta, abs=2e-4)
    assert g_out.gamma == pytest.approx(pde.gamma, abs=2e-4)
    # custom bump sizes are honoured: a larger bump changes the estimate by O(bump^2)
    coarse = greeks(barrier_price, knock="out", spot_bump=1e-2, **kw)
    assert coarse.delta == pytest.approx(g_out.delta, abs=1e-4)
    assert coarse.delta != g_out.delta


def test_payment_at_the_hit_with_negative_rates():
    # mu^2 + 2 r / sigma^2 < 0, so lam is not real: an EURCHF-like one-touch (rd = -0.75 %,
    # rf = -0.5 %, 6 % vol) and a knock-out rebate.  References: E[e^(-r tau) 1{tau <= t}]
    # integrated over the first-passage density in time with mpmath (30 digits).
    assert one_touch(1.0, 1.05, 0.5, -0.0075, 0.06, -0.005) == pytest.approx(
        0.23631727595696309, abs=1e-13
    )
    assert one_touch(100, 110, 1.0, -0.5, 0.2, -0.48) == pytest.approx(
        0.67284965761096977, abs=1e-13
    )
    args = (1.0, 1.0, 0.95, 0.5, -0.0075, 0.06, -0.005, "call")
    rebate = barrier_price(*args, direction="down", knock="out", rebate=0.01)
    plain = barrier_price(*args, direction="down", knock="out")
    assert rebate - plain == pytest.approx(0.01 * 0.24133569003144760, abs=1e-14)
    # r = q = -sigma^2 / 8 is the boundary lam = 0; the quadrature just below it and the closed
    # form just above it agree
    below = one_touch(100, 110, 1.0, -0.005 - 1e-12, 0.2, -0.005 - 1e-12)
    above = one_touch(100, 110, 1.0, -0.005 + 1e-12, 0.2, -0.005 + 1e-12)
    assert below == pytest.approx(above, abs=1e-10)


# -------------------------------------------------------------------------------- validation
def test_validation_errors():
    with pytest.raises(ValueError, match="sigma must be positive"):
        barrier_price(100, 100, 90, 1.0, 0.05, 0.0, direction="down", knock="out")
    with pytest.raises(ValueError, match="t must be positive"):
        cash_or_nothing(100, 100, 0.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="s must be a finite number"):
        asset_or_nothing(math.nan, 100, 1.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="kind must be"):
        gap_option(100, 100, 100, 1.0, 0.05, 0.2, kind="straddle")
    with pytest.raises(ValueError, match="direction must be"):
        barrier_price(100, 100, 90, 1.0, 0.05, 0.2, direction="left", knock="out")
    with pytest.raises(ValueError, match="knock must be"):
        barrier_price(100, 100, 90, 1.0, 0.05, 0.2, direction="down", knock="maybe")
    with pytest.raises(ValueError, match="rebate must be non-negative"):
        barrier_price(100, 100, 90, 1.0, 0.05, 0.2, direction="down", knock="out", rebate=-1.0)
    with pytest.raises(ValueError, match="monitoring_dt must not exceed t"):
        barrier_price(100, 100, 90, 1.0, 0.05, 0.2, direction="down", knock="out", monitoring_dt=2)
    with pytest.raises(ValueError, match="payment must be"):
        one_touch(100, 110, 1.0, 0.05, 0.2, payment="never")
    with pytest.raises(ValueError, match="extreme must be at or below s"):
        lookback_floating(100, 1.0, 0.05, 0.2, extreme=101.0)
    with pytest.raises(ValueError, match="extreme must be at or above s"):
        lookback_fixed(100, 100, 1.0, 0.05, 0.2, kind="call", extreme=99.0)
    with pytest.raises(ValueError, match="average is required"):
        asian_levy(100, 100, 1.0, 0.05, 0.2, elapsed=0.5)
    with pytest.raises(ValueError, match="elapsed must be non-negative"):
        asian_turnbull_wakeman(100, 100, 1.0, 0.05, 0.2, elapsed=-0.1)
    with pytest.raises(ValueError, match="start must lie in"):
        asian_turnbull_wakeman(100, 100, 1.0, 0.05, 0.2, start=1.0)
    with pytest.raises(ValueError, match="start must be 0 when elapsed"):
        asian_turnbull_wakeman(100, 100, 1.0, 0.05, 0.2, elapsed=0.5, average=100.0, start=0.2)
    with pytest.raises(ValueError, match="t_choose must not exceed t"):
        chooser_simple(100, 100, 2.0, 1.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="t_start must lie in"):
        forward_start(100, 1.0, 1.0, 1.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="power must be non-zero"):
        power_option(100, 100, 1.0, 0.05, 0.2, power=0.0)
    with pytest.raises(ValueError, match="rho must lie in"):
        margrabe_exchange(100, 100, 1.0, 0.2, 0.2, 1.5)
    with pytest.raises(ValueError, match="k must be non-negative"):
        kirk_spread(100, 90, -1.0, 1.0, 0.05, 0.2, 0.2, 0.5)
    with pytest.raises(ValueError, match="params must include sigma"):
        greeks(bs_price, s=100.0, k=100.0, t=1.0, r=0.05)
    with pytest.raises(ValueError, match="t must exceed time_bump"):
        greeks(bs_price, s=100.0, k=100.0, t=5e-5, r=0.05, sigma=0.2)
    with pytest.raises(ValueError, match="spot_bump must be positive"):
        greeks(bs_price, spot_bump=0.0, s=100.0, k=100.0, t=1.0, r=0.05, sigma=0.2)
