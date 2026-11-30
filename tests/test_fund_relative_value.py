"""Tests for ``vietquant.fund.relative_value``: variance swaps, merger arbitrage, crypto carry."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from vietquant.backtest.financing import NS_PER_HOUR, FundingSchedule
from vietquant.derivatives.heston import HestonModel
from vietquant.derivatives.pricing import bs_price
from vietquant.fund.relative_value import (
    DealPosition,
    MergerDeal,
    annualised_basis,
    annualised_spread,
    average_premium_index,
    basis_trade_pnl,
    deal_break_pnl,
    deal_portfolio,
    deal_scenario_pnl,
    expected_deal_value,
    funding_pnl,
    funding_rate,
    gross_spread,
    implied_completion_probability,
    premium_index,
    realised_variance,
    variance_risk_premium,
    variance_swap_fair_strike,
    variance_swap_mtm,
    variance_swap_payoff,
)

D = Decimal

# --------------------------------------------------------------------------------------
# Oracles G1-G5 (FundResearch s7; arithmetic re-derived by hand in the comments)
# --------------------------------------------------------------------------------------


def test_g1_variance_swap_payoff():
    # vega 100,000 per vol point, K = 20: N_var = 100000 / 40 = 2500.
    # realised 25 vol => RV = 0.0625: 2500 * (625 - 400) = 562,500.
    assert variance_swap_payoff(0.0625, 20.0, vega_notional=100_000.0) == pytest.approx(
        562_500.0, abs=1e-6
    )
    assert variance_swap_payoff(0.0625, 20.0, variance_notional=2_500.0) == pytest.approx(
        562_500.0, abs=1e-6
    )
    # realised below strike loses: 15 vol => 2500 * (225 - 400) = -437,500
    assert variance_swap_payoff(0.0225, 20.0, vega_notional=100_000.0) == pytest.approx(
        -437_500.0, abs=1e-6
    )


def _bs_grid(s, t, r, sig, lo, hi, step):
    ks = [lo + i * step for i in range(round((hi - lo) / step) + 1)]
    calls = [bs_price(s, k, t, r, sig, 0.0, "call") for k in ks]
    puts = [bs_price(s, k, t, r, sig, 0.0, "put") for k in ks]
    return ks, calls, puts


def test_g2_flat_bs_vol_fair_strike_equals_sigma_squared():
    s, t, r, sig = 100.0, 0.5, 0.03, 0.2
    ks, c, p = _bs_grid(s, t, r, sig, 10.0, 600.0, 0.5)
    res = variance_swap_fair_strike(ks, c, p, s * math.exp(r * t), t, r)
    assert res.variance == pytest.approx(sig**2, abs=2e-5)  # error ~8e-6 at step 0.5
    assert res.vol_points == pytest.approx(20.0, abs=0.02)
    assert res.k0 == 101.5 and res.forward == pytest.approx(s * math.exp(r * t))
    assert res.n_strikes == len(ks) and res.strike_lo == 10.0 and res.strike_hi == 600.0


def test_replication_error_shrinks_with_grid_density():
    s, t, r, sig = 100.0, 0.5, 0.03, 0.2
    fwd = s * math.exp(r * t)
    errs = []
    for step in (10.0, 5.0, 2.5, 1.25):
        ks, c, p = _bs_grid(s, t, r, sig, 40.0, 300.0, step)
        errs.append(abs(variance_swap_fair_strike(ks, c, p, fwd, t, r).variance - sig**2))
    assert all(b < a for a, b in zip(errs, errs[1:], strict=False))
    assert errs[-1] < errs[0] / 10.0


def test_wing_truncation_understates_variance():
    s, t, r, sig = 100.0, 0.5, 0.03, 0.2
    fwd = s * math.exp(r * t)
    wide = variance_swap_fair_strike(*_split(_bs_grid(s, t, r, sig, 40.0, 300.0, 1.0)), fwd, t, r)
    narrow = variance_swap_fair_strike(*_split(_bs_grid(s, t, r, sig, 85.0, 125.0, 1.0)), fwd, t, r)
    assert narrow.variance < wide.variance - 1e-3


def _split(grid):
    return grid[0], grid[1], grid[2]


def test_heston_fair_strike_matches_expected_integrated_variance():
    # Heston: E[(1/T) int_0^T v dt] = theta + (v0 - theta) (1 - e^{-kT}) / (kT); for a
    # continuous diffusion the log-contract fair variance equals it (any rho).
    v0, kappa, theta, volvol, rho = 0.06, 1.5, 0.04, 0.3, -0.7
    s, t, r = 100.0, 0.5, 0.03
    model = HestonModel(v0, kappa, theta, volvol, rho)
    ks = [20.0 + i * 1.0 for i in range(381)]
    calls = [max(0.0, model.price(s, k, t, r, 0.0, "call")) for k in ks]
    puts = [max(0.0, model.price(s, k, t, r, 0.0, "put")) for k in ks]
    res = variance_swap_fair_strike(ks, calls, puts, s * math.exp(r * t), t, r)
    expected = theta + (v0 - theta) * (1.0 - math.exp(-kappa * t)) / (kappa * t)
    assert expected == pytest.approx(0.0540702, abs=1e-6)  # hand value of the closed form
    assert res.variance == pytest.approx(expected, abs=2e-4)


def test_g3_merger_arb_probability_identity():
    # U = 50, P = 47.5, D = 35: spread 2.5/47.5 = 5.263%, p = 12.5 / 15 = 0.8333
    assert gross_spread(47.5, 50.0) == pytest.approx(0.0526316, abs=1e-7)
    assert implied_completion_probability(47.5, 50.0, 35.0) == pytest.approx(5.0 / 6.0, abs=1e-12)
    assert annualised_spread(47.5, 50.0, 0.5) == pytest.approx(0.1052632, abs=1e-7)
    assert annualised_spread(47.5, 50.0, 0.5, compounding="compound") == pytest.approx(
        (50.0 / 47.5) ** 2 - 1.0, abs=1e-12
    )
    # identity: p U + (1 - p) D = P, also with time value and dividends
    p = implied_completion_probability(47.5, 50.0, 35.0)
    assert p * 50.0 + (1 - p) * 35.0 == pytest.approx(47.5, abs=1e-12)
    p2 = implied_completion_probability(
        47.5, 50.0, 35.0, rate=0.04, years_to_close=0.5, interim_dividends=0.2
    )
    assert expected_deal_value(
        p2, 50.0, 35.0, rate=0.04, years_to_close=0.5, interim_dividends=0.2
    ) == pytest.approx(47.5, abs=1e-12)


def test_g4_funding_rate_clamp_oracle():
    # P = 0.03%: I - P = -0.02% inside +-0.05%: F = P + (I - P) = I = 0.01% per 8h
    f = funding_rate(0.0003)
    assert f == pytest.approx(0.0001, abs=1e-15)
    assert f * 3 * 365 == pytest.approx(0.1095, abs=1e-12)
    # Binance worked example: P = 0.008% -> 0.01% (8h); 4h contract: 0.005% (divisor 8/N = 2)
    assert funding_rate(0.00008) == pytest.approx(0.0001, abs=1e-15)
    assert funding_rate(0.00008, interval_hours=4.0) == pytest.approx(0.00005, abs=1e-15)
    # same annualised yield at 8760 / N periods per year
    assert funding_rate(0.00008, interval_hours=4.0) * 2190 == pytest.approx(0.1095, abs=1e-12)
    # clamp active: P = 0.1%: I - P = -0.09% -> -0.05%: F = 0.05%;  P = -0.2%: -> +0.05%: -0.15%
    assert funding_rate(0.001) == pytest.approx(0.0005, abs=1e-15)
    assert funding_rate(-0.002) == pytest.approx(-0.0015, abs=1e-15)
    # venue caps are parameters
    assert funding_rate(0.01, clamp=0.0005, rate_cap=0.0075) == pytest.approx(0.0075, abs=1e-15)
    assert funding_rate(-0.01, rate_floor=-0.0075) == pytest.approx(-0.0075, abs=1e-15)
    assert funding_rate(0.0, interest_rate=0.0) == 0.0


def test_g5_cash_and_carry_basis():
    # spot 60,000, 90d future 61,500: 2.5% over 90d -> 0.025 * 365 / 90 = 10.139%
    assert annualised_basis(60_000.0, 61_500.0, 90.0) == pytest.approx(0.1013889, abs=1e-7)
    assert annualised_basis(60_000.0, 61_500.0, 90.0, compounding="compound") == pytest.approx(
        1.025 ** (365.0 / 90.0) - 1.0, abs=1e-12
    )
    assert annualised_basis(60_000.0, 59_000.0, 90.0) < 0.0  # backwardation


# --------------------------------------------------------------------------------------
# Variance-swap mechanics
# --------------------------------------------------------------------------------------


def test_realised_variance_market_convention():
    path = [100.0 * math.exp(0.01 * i) for i in range(11)]
    assert realised_variance(path) == pytest.approx(252.0 * 1e-4, abs=1e-12)
    assert realised_variance(path, demean=True) == pytest.approx(0.0, abs=1e-20)
    assert realised_variance(path, 365.0) == pytest.approx(365.0 * 1e-4, abs=1e-12)
    # hand value: ln(1.1)^2 + ln(0.9)^2 = 0.0090842 + 0.0111008 ; * 252 / 2
    assert realised_variance([100.0, 110.0, 99.0]) == pytest.approx(
        126.0 * (math.log(1.1) ** 2 + math.log(0.9) ** 2), abs=1e-12
    )
    assert realised_variance([100.0, 110.0, 99.0]) == pytest.approx(2.5433, abs=1e-4)


def test_mtm_seasoned_swap():
    # half elapsed, 30-vol realised so far, 15-vol fair for the rest, K = 20, N_var = 2500:
    # 2500 * (0.5 * 900 + 0.5 * 225 - 400) = 406,250 ; discounted at 0.99
    kw = {
        "variance_notional": 2_500.0,
        "strike_vol": 20.0,
        "realised_var_to_date": 0.09,
        "elapsed_days": 126.0,
        "total_days": 252.0,
        "remaining_fair_variance": 0.0225,
    }
    assert variance_swap_mtm(**kw) == pytest.approx(406_250.0, abs=1e-6)
    assert variance_swap_mtm(**kw, discount_factor=0.99) == pytest.approx(402_187.5, abs=1e-6)
    # inception at the fair strike is worth zero; at expiry it equals the payoff
    kw0 = {**kw, "elapsed_days": 0.0, "remaining_fair_variance": 0.04}
    assert variance_swap_mtm(**kw0) == pytest.approx(0.0, abs=1e-9)
    kwe = {**kw, "elapsed_days": 252.0}
    assert variance_swap_mtm(**kwe) == pytest.approx(
        variance_swap_payoff(0.09, 20.0, variance_notional=2_500.0), abs=1e-6
    )


def _path(n, seed=3):
    import random

    rng = random.Random(seed)
    px = [100.0]
    for _ in range(n):
        px.append(px[-1] * math.exp(rng.gauss(0.0, 0.01)))
    return px


def test_vrp_labelling_and_hand_value():
    px = [100.0, 101.0, 99.0, 100.0, 102.0, 101.0]
    iv = [0.2] * 6
    h = 2
    out = variance_risk_premium(iv, px, h, mode="realised")
    assert out[:2] == [None, None]
    rv = realised_variance(px[0:3])
    assert out[2] == pytest.approx(0.04 - rv, abs=1e-15)  # IV at index 0 vs RV(0..2)
    tr = variance_risk_premium(iv, px, h, mode="trailing")
    assert tr[2] == pytest.approx(0.04 - rv, abs=1e-15)
    # realised-mode value at j uses IV[j-h]
    iv2 = [0.1, 0.2, 0.3, 0.2, 0.2, 0.2]
    assert variance_risk_premium(iv2, px, h, mode="realised")[3] == pytest.approx(
        0.04 - realised_variance(px[1:4]), abs=1e-15
    )
    assert variance_risk_premium([None, *iv[1:]], px, h, mode="realised")[2] is None


def test_vrp_default_is_btz_trailing():
    # BTZ (2009): VRP_t = IV_t^2 - RV over [t-h, t]; the default must be that definition
    px = [100.0, 101.0, 99.0, 100.0, 102.0, 101.0]
    iv = [0.1, 0.2, 0.3, 0.25, 0.2, 0.15]
    out = variance_risk_premium(iv, px, 2)
    assert out == variance_risk_premium(iv, px, 2, mode="trailing")
    assert out[3] == pytest.approx(0.25**2 - realised_variance(px[1:4]), abs=1e-15)
    assert out[3] != variance_risk_premium(iv, px, 2, mode="realised")[3]


@pytest.mark.parametrize("mode", ["realised", "trailing"])
def test_vrp_causality_perturbation(mode):
    px = _path(60)
    iv = [0.15 + 0.02 * math.sin(i / 5.0) for i in range(len(px))]
    base = variance_risk_premium(iv, px, 10, mode=mode)
    cut = 35
    px2 = px[:cut] + [p * 1.7 for p in px[cut:]]
    iv2 = iv[:cut] + [0.9] * (len(iv) - cut)
    pert = variance_risk_premium(iv2, px2, 10, mode=mode)
    assert pert[:cut] == base[:cut]
    assert pert[cut:] != base[cut:]


# --------------------------------------------------------------------------------------
# Merger arbitrage
# --------------------------------------------------------------------------------------


def test_cash_and_stock_deals_and_break_pnl():
    cash = MergerDeal("CASH", 47.5, 35.0, 0.5, cash_per_share=50.0)
    assert cash.offer_value == 50.0 and cash.hedge_ratio == 0.0
    assert cash.gross_spread == pytest.approx(0.0526316, abs=1e-7)
    assert cash.implied_probability == pytest.approx(5.0 / 6.0, abs=1e-12)
    assert deal_scenario_pnl(cash, 100.0) == pytest.approx(250.0, abs=1e-9)
    assert deal_break_pnl(cash, 100.0) == pytest.approx(-1250.0, abs=1e-9)

    # 0.5 acquirer shares at 80 + 10 cash = 50; hedge: short 0.5 acquirer per target share
    mixed = MergerDeal(
        "MIX",
        47.5,
        35.0,
        0.5,
        cash_per_share=10.0,
        exchange_ratio=0.5,
        acquirer_price=80.0,
        acquirer_break_price=70.0,
    )
    assert mixed.offer_value == 50.0 and mixed.hedge_ratio == 0.5
    assert deal_scenario_pnl(mixed) == pytest.approx(2.5, abs=1e-12)
    # break: target 47.5 -> 35 (-12.5); short 0.5 acquirer gains 0.5 * (80 - 70) = 5
    assert deal_break_pnl(mixed) == pytest.approx(-7.5, abs=1e-12)
    # completion P&L is independent of the acquirer price move (hedge works)
    assert deal_scenario_pnl(mixed) == pytest.approx(mixed.offer_value - mixed.target_price)


def test_deal_portfolio_distribution_matches_hand_enumeration():
    a = MergerDeal("A", 47.5, 35.0, 0.5, cash_per_share=50.0)  # ok +2.5, break -12.5 per share
    b = MergerDeal("B", 20.0, 15.0, 0.25, cash_per_share=21.0)  # ok +1,   break -5 per share
    pos = [DealPosition(a, 100.0, probability=0.9), DealPosition(b, 200.0, probability=0.8)]
    res = deal_portfolio(pos, alpha=0.05)
    assert res.capital == pytest.approx(47.5 * 100 + 20.0 * 200)
    assert res.pnl_all_complete == pytest.approx(250.0 + 200.0)
    assert res.pnl_all_break == pytest.approx(-1250.0 - 1000.0)
    assert res.worst_single_break == pytest.approx(-1250.0 + 200.0)
    assert res.worst_single_break_name == "A"
    # outcomes: (ok,ok) 450 @0.72; (ok,br) 250-1000=-750 @0.18; (br,ok) -1050 @0.08;
    # (br,br) -2250 @0.02
    mean = 0.72 * 450 + 0.18 * -750 + 0.08 * -1050 + 0.02 * -2250
    assert res.expected_pnl == pytest.approx(mean, abs=1e-9)
    d = res.distribution
    assert d is not None
    assert d.mean == pytest.approx(mean, abs=1e-9)
    assert d.prob_loss == pytest.approx(0.28, abs=1e-12)
    assert d.worst == -2250.0 and d.best == 450.0
    # worst 5% mass: 0.02 @ -2250 + 0.03 @ -1050 -> (-45 - 31.5) / 0.05 = -1530
    assert d.cvar == pytest.approx(-1530.0, abs=1e-9)
    var = (
        0.72 * (450 - mean) ** 2
        + 0.18 * (-750 - mean) ** 2
        + 0.08 * (-1050 - mean) ** 2
        + 0.02 * (-2250 - mean) ** 2
    )
    assert d.stdev == pytest.approx(math.sqrt(var), abs=1e-9)
    # implied probabilities are the default
    res2 = deal_portfolio([DealPosition(a, 100.0)])
    assert res2.expected_pnl == pytest.approx(0.0, abs=1e-9)  # fair pricing: zero expected P&L
    assert deal_portfolio(pos, max_enumerate=1).distribution is None


# --------------------------------------------------------------------------------------
# Crypto carry
# --------------------------------------------------------------------------------------


def test_premium_index_and_average():
    # bid above index: positive premium; ask below index: negative; inside: zero
    assert premium_index(100.5, 100.6, 100.0) == pytest.approx(0.005, abs=1e-12)
    assert premium_index(99.0, 99.4, 100.0) == pytest.approx(-0.006, abs=1e-12)
    assert premium_index(99.9, 100.1, 100.0) == 0.0
    # weights 1, 2, 3: (1*0 + 2*0.0001 + 3*0.0003) / 6
    assert average_premium_index([0.0, 0.0001, 0.0003]) == pytest.approx(0.0011 / 6.0, abs=1e-15)
    assert average_premium_index([0.0002]) == 0.0002


def _sched(rate="0.0001", rates=None):
    return FundingSchedule(rates=rates or {}, rate=D(rate))


def test_funding_pnl_signs_and_schedule():
    day = 24 * NS_PER_HOUR
    s = _sched()
    long_ = funding_pnl(D("2"), D("60000"), s, 0, day)
    assert [p.timestamp for p in long_.payments] == [8 * NS_PER_HOUR, 16 * NS_PER_HOUR, day]
    assert long_.total == D("-36")  # longs pay 2 * 60000 * 0.0001 = 12 per settlement
    short = funding_pnl(D("-2"), D("60000"), s, 0, day)
    assert short.total == D("36") and short.payments[0].notional == D("-120000")
    # negative rate reverses the flow
    neg = funding_pnl(D("-2"), D("60000"), _sched("-0.0002"), 0, day)
    assert neg.total == D("-72")
    # per-timestamp rates and marks; (after, until] semantics: nothing at `after`
    s2 = _sched(rates={8 * NS_PER_HOUR: D("0.001")})
    marks = {8 * NS_PER_HOUR: D("100"), 16 * NS_PER_HOUR: D("110")}
    out = funding_pnl(D("10"), marks, s2, 8 * NS_PER_HOUR - 1, 16 * NS_PER_HOUR)
    assert out.total == D("-1.0") + D("-0.11")
    assert funding_pnl(D("10"), D("100"), s2, 8 * NS_PER_HOUR, 8 * NS_PER_HOUR).total == 0


def test_delta_neutral_basis_trade_pnl():
    day = 24 * NS_PER_HOUR
    fund = funding_pnl(D("-1"), D("60000"), _sched(), 0, day)  # short perp receives 3 * 6
    assert fund.total == D("18")
    res = basis_trade_pnl(
        D("1"),
        D("60000"),
        D("61000"),
        D("60100"),
        D("61050"),
        funding=fund,
        spot_fee_rate=D("0.0004"),
        derivative_fee_rate=D("0.0002"),
    )
    assert res.spot == D("1000") and res.derivative == D("-950")
    assert res.fees == D("0.0004") * D("121000") + D("0.0002") * D("121150")
    assert res.fees == D("72.63")
    assert res.net == res.spot + res.derivative + res.funding - res.fees == D("-4.63")
    assert res.return_on_notional == res.net / D("60000")
    # reverse side flips leg signs; funding passed through unchanged
    rev = basis_trade_pnl(
        D("1"), D("60000"), D("61000"), D("60100"), D("61050"), side="short_basis"
    )
    assert rev.spot == D("-1000") and rev.derivative == D("950")
    # price-neutral: equal moves cancel exactly, leaving funding - fees
    flat = basis_trade_pnl(D("2"), D("100"), D("130"), D("101"), D("131"), funding=D("5"))
    assert flat.spot + flat.derivative == D("0") and flat.net == D("5")
    # dated future converging to spot: carry = q * (F0 - S0)
    conv = basis_trade_pnl(D("1"), D("60000"), D("63000"), D("61500"), D("63000"))
    assert conv.net == D("1500")


# --------------------------------------------------------------------------------------
# Rejected inputs
# --------------------------------------------------------------------------------------


def test_rejected_inputs():
    with pytest.raises(ValueError, match="prices"):
        realised_variance([100.0])
    with pytest.raises(ValueError, match="prices"):
        realised_variance([100.0, -1.0])
    with pytest.raises(ValueError, match="periods_per_year"):
        realised_variance([100.0, 101.0], 0.0)
    with pytest.raises(ValueError, match="exactly one"):
        variance_swap_payoff(0.04, 20.0)
    with pytest.raises(ValueError, match="exactly one"):
        variance_swap_payoff(0.04, 20.0, vega_notional=1.0, variance_notional=1.0)
    with pytest.raises(ValueError, match="strike_vol"):
        variance_swap_payoff(0.04, 0.0, vega_notional=1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        variance_swap_fair_strike([90.0, 100.0, 100.0], [1.0] * 3, [1.0] * 3, 100.5, 0.5)
    with pytest.raises(ValueError, match="same length"):
        variance_swap_fair_strike([90.0, 100.0, 110.0], [1.0] * 2, [1.0] * 3, 100.5, 0.5)
    with pytest.raises(ValueError, match="bracket"):
        variance_swap_fair_strike([110.0, 120.0, 130.0], [1.0] * 3, [1.0] * 3, 100.0, 0.5)
    with pytest.raises(ValueError, match="at least 3"):
        variance_swap_fair_strike([90.0, 110.0], [1.0] * 2, [1.0] * 2, 100.0, 0.5)
    with pytest.raises(ValueError, match="elapsed_days"):
        variance_swap_mtm(
            variance_notional=1.0,
            strike_vol=20.0,
            realised_var_to_date=0.04,
            elapsed_days=300.0,
            total_days=252.0,
            remaining_fair_variance=0.04,
        )
    with pytest.raises(ValueError, match="horizon"):
        variance_risk_premium([0.2] * 5, [100.0] * 5, 0)
    with pytest.raises(ValueError, match="same length"):
        variance_risk_premium([0.2] * 4, [100.0] * 5, 2)
    with pytest.raises(ValueError, match="mode"):
        variance_risk_premium([0.2] * 5, [100.0] * 5, 2, mode="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offer_value"):
        implied_completion_probability(40.0, 30.0, 35.0)
    with pytest.raises(ValueError, match="probability"):
        expected_deal_value(1.5, 50.0, 35.0)
    with pytest.raises(ValueError, match="compounding"):
        annualised_spread(47.5, 50.0, 0.5, compounding="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="acquirer_price"):
        MergerDeal("X", 10.0, 5.0, 0.5, exchange_ratio=1.0)
    with pytest.raises(ValueError, match="positions"):
        deal_portfolio([])
    with pytest.raises(ValueError, match="impact_ask"):
        premium_index(101.0, 100.0, 100.0)
    with pytest.raises(ValueError, match="samples"):
        average_premium_index([])
    with pytest.raises(ValueError, match="clamp"):
        funding_rate(0.0, clamp=-0.1)
    with pytest.raises(ValueError, match="interval_hours"):
        funding_rate(0.0, interval_hours=0.0)
    with pytest.raises(ValueError, match="rate_floor"):
        funding_rate(0.0, rate_cap=0.001, rate_floor=0.002)
    with pytest.raises(ValueError, match="days_to_expiry"):
        annualised_basis(100.0, 101.0, 0.0)
    with pytest.raises(ValueError, match="mark_price missing"):
        funding_pnl(D("1"), {}, _sched(), 0, 8 * NS_PER_HOUR)
    with pytest.raises(ValueError, match="after_ns"):
        funding_pnl(D("1"), D("1"), _sched(), 5, 4)
    with pytest.raises(ValueError, match="quantity"):
        basis_trade_pnl(D("0"), D("1"), D("1"), D("1"), D("1"))
    with pytest.raises(ValueError, match="fee rates"):
        basis_trade_pnl(D("1"), D("1"), D("1"), D("1"), D("1"), spot_fee_rate=D("-0.1"))
    with pytest.raises(ValueError, match="side"):
        basis_trade_pnl(D("1"), D("1"), D("1"), D("1"), D("1"), side="x")  # type: ignore[arg-type]
