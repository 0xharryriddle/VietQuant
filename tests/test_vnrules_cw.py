"""Covered warrants and ETF profiles: limit formulas, pricing identities."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from decimal import Decimal

import pytest

from vietquant.derivatives.pricing import bs_delta
from vietquant.markets import get_market
from vietquant.markets.vn import HOSE_ETF_ID, hose_etf, price_limits
from vietquant.markets.vn_cw import (
    WarrantBand,
    cw_break_even,
    cw_cash_settlement,
    cw_effective_gearing,
    cw_gearing,
    cw_intrinsic,
    cw_premium,
    cw_theoretical,
    hose_cw,
    warrant_limits,
)

D = Decimal


def test_call_limits_follow_the_hose_formula_in_closed_form():
    # underlying reference 9,990: ceiling 10,650 (50 tick above 10,000), floor 9,300 (10 tick)
    floor, ceiling = warrant_limits(D(1000), D(9990), D(1))
    assert (floor, ceiling) == (D(310), D(1660))  # 1000 -/+ (690 / 660) / 1
    # ratio 3: raw ceiling 1000 + 660/3 = 1220, raw floor 1000 - 690/3 = 770, both on the 10 grid
    assert warrant_limits(D(1000), D(9990), D(3)) == (D(770), D(1220))
    # ratio 4 at underlying 20,050: u ceiling 21,450, u floor 18,650 -> +-350; rounding inward
    assert warrant_limits(D(1000), D(20050), D(4)) == (D(650), D(1350))
    # ratio 3: 1400/3 = 466.67 -> ceiling 1466.67 floored to 1460, floor 533.33 ceiled to 540
    assert warrant_limits(D(1000), D(20050), D(3)) == (D(540), D(1460))


def test_put_limits_mirror_the_call_formula():
    # a falling underlying raises a put: its ceiling uses the underlying's *down* move (690)
    floor, ceiling = warrant_limits(D(1000), D(9990), D(1), kind="put")
    assert (floor, ceiling) == (D(340), D(1690))


def test_limit_move_never_exceeds_the_underlying_limit_move_over_the_ratio():
    rng = random.Random(4)
    for _ in range(300):
        ref_u = D(rng.randrange(5_000, 120_000, 50))
        ratio = D(rng.choice([1, 2, 3, 4, 5, 8, 10]))
        ref_cw = D(rng.randrange(100, 9_000, 10))
        kind = rng.choice(["call", "put"])
        u_floor, u_ceil = get_market("vn.hose").limits(ref_u)
        floor, ceiling = warrant_limits(ref_cw, ref_u, ratio, kind=kind)
        assert floor <= ref_cw <= ceiling
        assert ceiling - ref_cw <= max(u_ceil - ref_u, ref_u - u_floor) / ratio
        assert ref_cw - floor <= max(u_ceil - ref_u, ref_u - u_floor) / ratio or floor == D(10)
        assert ceiling % 10 == 0 and floor % 10 == 0


def test_cw_profile_enforces_the_band_after_the_underlying_reference_is_set():
    rules = hose_cw(D(3))
    assert rules.id == "vn.hose.cw" and rules.ticks.tick(D(123_000)) == D(10)
    assert rules.wide_band is None and rules.lot_size == D(100)
    with pytest.raises(ValueError, match="underlying_reference"):
        rules.limits(D(1000))
    day = replace(rules, band=rules.band.with_underlying(D(20050)))
    assert day.limits(D(1000)) == (D(540), D(1460))
    assert day.check_order("buy", D(100), D(1460), D(1000)) is None
    assert "outside the daily band" in day.check_order("buy", D(100), D(1470), D(1000))
    assert "tick grid" in day.check_order("buy", D(100), D(1005), D(1000))
    with pytest.raises(ValueError):
        WarrantBand(D("0.07"), D(0))


def test_hose_etf_profile():
    etf = hose_etf()
    assert etf.id == HOSE_ETF_ID == "vn.hose.etf"
    assert etf.ticks.tick(D(30)) == etf.ticks.tick(D(80_000)) == D(10)  # 10 VND at every price
    assert etf.band.pct == D("0.07") and etf.wide_band.pct == D("0.20")
    assert etf.limits(D(25_030)) == (D(23_280), D(26_780))
    assert price_limits(etf, D(25_030), first_day=True) == etf.limits(D(25_030), wide=True)
    assert etf.lot_size == D(100) and etf.max_order_quantity == D(500_000)
    # same reference on the stock board has a 50 VND tick, so its ceiling is rounded differently
    assert get_market("vn.hose").limits(D(25_030)) == (D(23_300), D(26_750))


S, K, T, R, SIG, Q = 24_000.0, 22_000.0, 0.5, 0.04, 0.3, 0.01


@pytest.mark.parametrize("ratio", [1.0, 2.0, 4.0, 10.0])
def test_put_call_parity_of_theoretical_values(ratio):
    call = cw_theoretical(S, K, T, R, SIG, ratio, q=Q, kind="call")
    put = cw_theoretical(S, K, T, R, SIG, ratio, q=Q, kind="put")
    parity = (S * math.exp(-Q * T) - K * math.exp(-R * T)) / ratio
    assert call - put == pytest.approx(parity, abs=1e-9)
    assert call == pytest.approx(cw_theoretical(S, K, T, R, SIG, 1.0, q=Q) / ratio)


def test_intrinsic_break_even_premium_and_gearing_closed_forms():
    assert cw_intrinsic(24_000, 22_000, 4) == 500 and cw_intrinsic(20_000, 22_000, 4) == 0
    assert cw_intrinsic(20_000, 22_000, 4, kind="put") == 500
    # a call bought at 800 with ratio 4 breaks even at strike + 800 * 4
    assert cw_break_even(22_000, 800, 4) == 25_200
    assert cw_break_even(22_000, 800, 4, kind="put") == 18_800
    assert cw_premium(24_000, 22_000, 800, 4) == pytest.approx((25_200 - 24_000) / 24_000)
    assert cw_premium(20_000, 22_000, 800, 4, kind="put") == pytest.approx(
        (20_000 - 18_800) / 20_000
    )
    assert cw_gearing(24_000, 800, 4) == 7.5  # 24,000 / (4 * 800)
    eg = cw_effective_gearing(S, K, T, R, SIG, 4.0, 800.0, q=Q)
    assert eg == pytest.approx(S / (4 * 800) * bs_delta(S, K, T, R, SIG, Q, "call"))
    put_eg = cw_effective_gearing(S, K, T, R, SIG, 4.0, 800.0, q=Q, kind="put")
    assert put_eg > 0  # reported as a magnitude
    assert cw_cash_settlement(25_000, 22_000, 4) == 750
    with pytest.raises(ValueError):
        cw_gearing(1, 0, 1)
    with pytest.raises(ValueError):
        cw_theoretical(S, K, T, R, SIG, 0)
    with pytest.raises(ValueError):
        cw_intrinsic(1, 1, 1, kind="straddle")
