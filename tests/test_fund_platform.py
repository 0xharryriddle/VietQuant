"""Multi-manager platform: ladder, allocation, costs, netting, factors, diversification.

Oracles: reported pod ladder (5 % cut / 7.5 % terminate of the original allocation), equicorrelated
diversification closed forms (sigma_firm = sigma sqrt((1+(N-1)rho)/N), Sharpe uplift
sqrt(N/(1+(N-1)rho)), leverage target/sigma_firm) and hand computed netting / payout examples.
"""

from __future__ import annotations

import math
import random
import statistics
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.compose import stack
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import BuyAndHold, InverseVolatility, SmaCrossover
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.fund.platform import (
    AllocationRule,
    FactorPolicy,
    Ladder,
    LadderRule,
    PlatformCosts,
    Pod,
    VolTarget,
    allocation_weights,
    compare_stops,
    equicorrelated_firm_vol,
    factor_monitor,
    ladder_path,
    leverage_to_target,
    net_positions,
    perf_stats,
    pods_from_stack,
    sharpe_uplift,
    simulate_equicorrelated,
    simulate_platform,
)

# ---------------------------------------------------------------- D1: ladder transitions


def test_d1_ladder_reported_thresholds() -> None:
    """K = 1000m: loss 30m -> full; cumulative 50m -> capital 500m; cumulative 75m -> terminated."""
    m = 1e6
    path = ladder_path([-30 * m, -20 * m, -25 * m, 0.0], 1000 * m)
    assert path.multiplier == (1.0, 1.0, 0.5, 0.0, 0.0)
    assert path.capital == (1000 * m, 1000 * m, 500 * m, 0.0, 0.0)
    assert [(e.index, e.kind) for e in path.events] == [(1, "cut"), (2, "terminate")]
    assert path.cumulative_pnl[2] == -75 * m


def test_ladder_just_below_thresholds_does_nothing() -> None:
    path = ladder_path([-49.9e6, -0.0], 1e9)
    assert path.multiplier == (1.0, 1.0, 1.0)
    cut = ladder_path([-49.9e6, -0.1e6 - 24.8e6], 1e9)
    assert cut.multiplier[-1] == 0.5  # 49.9 + 24.9 = 74.8 -> cut, not terminated
    assert [e.kind for e in cut.events] == ["cut"]


def test_ladder_gap_through_both_thresholds_terminates() -> None:
    path = ladder_path([-80e6], 1e9)
    assert path.multiplier == (1.0, 0.0)
    assert [e.kind for e in path.events] == ["terminate"]


def test_ladder_all_time_peak_vs_rolling_peak() -> None:
    # +100 then slow bleed of -10 per period; capital 1000 (5% = 50 below the peak)
    pnl = [100.0] + [-10.0] * 6
    all_time = ladder_path(pnl, 1000.0, LadderRule())
    assert [(e.index, e.kind) for e in all_time.events] == [(5, "cut")]
    # rolling window 3: the peak forgets the +100 so the pod never loses 50 from its recent peak
    rolling = ladder_path(pnl, 1000.0, LadderRule(peak="rolling", window=3))
    assert rolling.events == ()
    # and a rolling window of 3 still catches a fast 50 loss
    fast = ladder_path([0.0, -30.0, -20.0], 1000.0, LadderRule(peak="rolling", window=3))
    assert [e.kind for e in fast.events] == ["cut"]


def test_ladder_current_capital_basis_resets_at_cut() -> None:
    rule = LadderRule(basis="current")
    # cut at cumulative 50 (5% of 1000); then terminate after a further 7.5% of 500 = 37.5
    path = ladder_path([-50.0, -37.0, -0.5], 1000.0, rule)
    assert [(e.index, e.kind) for e in path.events] == [(0, "cut"), (2, "terminate")]
    # original basis: cumulative 50 + 37 = 87 >= 75 terminates one period earlier
    original = ladder_path([-50.0, -37.0, -0.5], 1000.0, LadderRule())
    assert [(e.index, e.kind) for e in original.events] == [(0, "cut"), (1, "terminate")]


def test_ladder_reinstatement_and_restart() -> None:
    rule = LadderRule(reinstate_gain=0.02)
    path = ladder_path([-50.0, 10.0, 10.0], 1000.0, rule)
    assert [(e.index, e.kind) for e in path.events] == [(0, "cut"), (2, "reinstate")]
    assert path.multiplier == (1.0, 0.5, 0.5, 1.0)
    restart = LadderRule(restart_after=2, restart_multiplier=0.25)
    path = ladder_path([-80.0, 0.0, 0.0, 0.0], 1000.0, restart)
    assert [(e.index, e.kind) for e in path.events] == [(0, "terminate"), (2, "restart")]
    assert path.multiplier == (1.0, 0.0, 0.0, 0.25, 0.25)
    assert Ladder(restart, 1000.0).capital == 1000.0


def test_ladder_causal_prefix() -> None:
    pnl = [-10.0, -20.0, -25.0, 5.0, -30.0, 40.0]
    full = ladder_path(pnl, 1000.0)
    for k in range(len(pnl) + 1):
        part = ladder_path(pnl[:k], 1000.0)
        assert part.multiplier == full.multiplier[: k + 1]


def test_ladder_rule_validation() -> None:
    for kwargs in (
        {"cut_loss": 0.1, "terminate_loss": 0.05},
        {"cut_factor": 1.0},
        {"basis": "x"},
        {"peak": "rolling"},
        {"reinstate_gain": 0.0},
        {"restart_after": 0},
        {"restart_multiplier": 1.5},
    ):
        with pytest.raises(ValueError):
            LadderRule(**kwargs)
    with pytest.raises(ValueError, match="capital"):
        Ladder(LadderRule(), 0.0)


# ---------------------------------------------------------------- D2 / D3 / D4: diversification


def test_d2_d3_d4_closed_forms() -> None:
    sigma = equicorrelated_firm_vol(100, 0.05, 0.10)
    # hand: 5% * sqrt((1 + 99 * 0.1) / 100) = 5% * sqrt(0.109) = 1.65076%
    assert sigma == pytest.approx(0.05 * math.sqrt(0.109), abs=1e-15)
    assert sigma == pytest.approx(0.0165076, abs=5e-8)
    assert round(sigma, 5) == 0.01651  # the catalogue's 1.651%
    assert sharpe_uplift(100, 0.10) == pytest.approx(math.sqrt(100 / 10.9), abs=1e-15)
    assert sharpe_uplift(100, 0.10) == pytest.approx(3.0289, abs=1e-4)  # catalogue: 3.029
    lev = leverage_to_target(sigma, 0.08)
    assert lev == pytest.approx(0.08 / (0.05 * math.sqrt(0.109)), abs=1e-12)
    # exact is 4.8462; the catalogue's 4.845 comes from dividing by the rounded 1.651%
    assert lev == pytest.approx(4.8462, abs=1e-4)
    assert leverage_to_target(0.01651, 0.08) == pytest.approx(4.8455, abs=1e-4)
    # stress rho = 0.3: 5% * sqrt(30.7/100) = 2.770%
    assert equicorrelated_firm_vol(100, 0.05, 0.3) == pytest.approx(0.027703, abs=1e-6)
    # limits: independent pods sigma/sqrt(N); perfectly correlated pods sigma
    assert equicorrelated_firm_vol(100, 0.05, 0.0) == pytest.approx(0.005)
    assert equicorrelated_firm_vol(100, 0.05, 1.0) == pytest.approx(0.05)
    assert sharpe_uplift(1, 0.0) == 1.0


def test_diversification_validation() -> None:
    with pytest.raises(ValueError, match="rho"):
        equicorrelated_firm_vol(10, 0.05, -0.5)
    with pytest.raises(ValueError, match="n must"):
        sharpe_uplift(0, 0.1)
    with pytest.raises(ValueError, match="positive"):
        leverage_to_target(0.0, 0.08)
    with pytest.raises(ValueError, match="sigma"):
        equicorrelated_firm_vol(10, -1.0, 0.1)


def test_d2_d3_simulation_within_standard_error() -> None:
    n, rho, periods = 100, 0.10, 4000
    sigma = 0.05 / math.sqrt(252)
    pods = simulate_equicorrelated(n, sigma, rho, periods, seed=11)
    firm = [sum(col) / n for col in zip(*pods, strict=True)]
    firm_vol = statistics.stdev(firm)
    expected = equicorrelated_firm_vol(n, sigma, rho)
    se = expected / math.sqrt(2 * (periods - 1))
    assert abs(firm_vol - expected) < 4 * se
    # Sharpe uplift at equal mean is the vol ratio: average pod vol / firm vol
    pod_vol = sum(statistics.stdev(p) for p in pods) / n
    assert pod_vol / firm_vol == pytest.approx(sharpe_uplift(n, rho), rel=0.05)
    with pytest.raises(ValueError, match="rho"):
        simulate_equicorrelated(3, 0.01, -0.1, 10, 1)


# ---------------------------------------------------------------- allocation


def _alt(amp: float, n: int, phase: int = 0) -> list[float]:
    return [amp if (i + phase) % 2 == 0 else -amp for i in range(n)]


def test_allocation_fixed_equal_inverse_vol_risk_budget() -> None:
    n = 60
    a = Pod("A", _alt(0.01, n), 100.0, risk_budget=1.0)
    b = Pod("B", _alt(0.02, n, 1), 300.0, risk_budget=3.0)
    fixed = allocation_weights([a, b], 40, AllocationRule("fixed"))
    assert fixed == {"A": pytest.approx(0.25), "B": pytest.approx(0.75)}
    equal = allocation_weights([a, b], 40, AllocationRule("equal"))
    assert equal == {"A": 0.5, "B": 0.5}
    # window of 20 alternating returns: stds are exactly in ratio 1 : 2
    ivol = allocation_weights([a, b], 40, AllocationRule("inverse_vol", window=20))
    assert ivol["A"] == pytest.approx(2 / 3) and ivol["B"] == pytest.approx(1 / 3)
    rb = allocation_weights([a, b], 40, AllocationRule("risk_budget", window=20))
    # budgets 1 and 3 over vols 1 and 2 -> 1 : 1.5
    assert rb["A"] == pytest.approx(0.4) and rb["B"] == pytest.approx(0.6)
    # not enough history -> fixed capital weights
    early = allocation_weights([a, b], 5, AllocationRule("inverse_vol", window=20, min_obs=20))
    assert early == fixed
    capped = allocation_weights(
        [a, b], 40, AllocationRule("inverse_vol", window=20, max_weight=0.6)
    )
    assert capped["A"] == pytest.approx(0.6) and capped["B"] == pytest.approx(0.4)


def test_allocation_cap_redistributes_and_sums_to_one() -> None:
    rng = random.Random(3)
    pods = [
        Pod(f"P{i}", [rng.gauss(0, 0.002 * (i + 1)) for _ in range(80)], 100.0) for i in range(5)
    ]
    w = allocation_weights(pods, 70, AllocationRule("inverse_vol", max_weight=0.3))
    assert sum(w.values()) == pytest.approx(1.0)
    assert max(w.values()) <= 0.3 + 1e-9
    with pytest.raises(ValueError, match="infeasible"):
        allocation_weights(pods, 70, AllocationRule("inverse_vol", max_weight=0.1))


def test_performance_rule_tilts_to_winner() -> None:
    n = 80
    rng = random.Random(5)
    good = Pod("good", [0.004 + 0.01 * rng.gauss(0, 1) for _ in range(n)], 100.0)
    bad = Pod("bad", [-0.004 + 0.01 * rng.gauss(0, 1) for _ in range(n)], 100.0)
    w = allocation_weights([good, bad], 70, AllocationRule("performance", window=60))
    assert w["good"] > 0.5 > w["bad"]
    assert sum(w.values()) == pytest.approx(1.0)
    # losing pod keeps floor * base weight
    floor = AllocationRule("performance", window=60, perf_floor=0.5)
    assert w["bad"] > 0.0 and floor.perf_floor == 0.5


def test_allocation_rule_validation() -> None:
    for kwargs in (
        {"kind": "nope"},
        {"window": 1},
        {"min_obs": 1},
        {"max_weight": 0.0},
        {"perf_floor": -1.0},
        {"periods_per_year": 0},
    ):
        with pytest.raises(ValueError):
            AllocationRule(**kwargs)


# ---------------------------------------------------------------- causality perturbation


def _random_pods(seed: int, n: int) -> list[Pod]:
    rng = random.Random(seed)
    return [
        Pod(f"P{i}", [0.0005 + 0.004 * (i + 1) * rng.gauss(0, 1) for _ in range(n)], 100.0)
        for i in range(3)
    ]


def _factors(seed: int, n: int) -> dict[str, list[float]]:
    rng = random.Random(seed)
    return {"mkt": [0.01 * rng.gauss(0, 1) for _ in range(n)]}


def _perturb(pods: list[Pod], factors: dict[str, list[float]], t0: int):
    rng = random.Random(99)
    new_pods = [
        Pod(p.name, list(p.returns[:t0]) + [rng.gauss(0, 0.2) for _ in p.returns[t0:]], p.capital)
        for p in pods
    ]
    new_f = {k: list(v[:t0]) + [rng.gauss(0, 0.2) for _ in v[t0:]] for k, v in factors.items()}
    return new_pods, new_f


def test_allocation_causality() -> None:
    pods = _random_pods(1, 120)
    for kind in ("inverse_vol", "risk_budget", "performance"):
        rule = AllocationRule(kind, window=30, min_obs=10, max_weight=0.6)
        new_pods, _ = _perturb(pods, {}, 60)
        for t in range(0, 61):  # weights at t use returns strictly before t
            assert allocation_weights(pods, t, rule) == allocation_weights(new_pods, t, rule)
        assert allocation_weights(pods, 90, rule) != allocation_weights(new_pods, 90, rule)


def test_platform_causality_allocation_stops_leverage_payout_factors() -> None:
    n, t0 = 150, 100
    pods = _random_pods(2, n)
    factors = _factors(3, n)
    new_pods, new_f = _perturb(pods, factors, t0)
    kwargs = {
        "allocation": AllocationRule("inverse_vol", window=30, min_obs=10),
        "ladder": LadderRule(
            cut_loss=0.03, terminate_loss=0.06, reinstate_gain=0.01, restart_after=15
        ),
        "vol_target": VolTarget(0.10, window=30, min_obs=10, max_leverage=2.0),
        "costs": PlatformCosts(payout_rate=0.2, payout_period=50, pass_through_bps=50.0),
        "factor_policy": FactorPolicy(window=40, limits={"mkt": 0.5}, hedge_excess=True),
    }
    base = simulate_platform(pods, factors=factors, **kwargs)
    pert = simulate_platform(new_pods, factors=new_f, **kwargs)
    assert any(e for e in base.events.values())  # the ladder was actually exercised
    for name in base.names:
        # capital, weights, multiplier and leverage at t decided with data before t -> equal to t0
        assert base.capital[name][: t0 + 1] == pert.capital[name][: t0 + 1]
        assert base.weights[name][: t0 + 1] == pert.weights[name][: t0 + 1]
        assert base.multiplier[name][: t0 + 1] == pert.multiplier[name][: t0 + 1]
        assert base.pod_pnl[name][:t0] == pert.pod_pnl[name][:t0]
        assert base.payout[name][:t0] == pert.payout[name][:t0]
        assert base.pod_net_pnl[name][:t0] == pert.pod_net_pnl[name][:t0]
    assert base.leverage[: t0 + 1] == pert.leverage[: t0 + 1]
    assert base.firm_gross_pnl[t0:] != pert.firm_gross_pnl[t0:]  # the perturbation is live
    mon = factor_monitor(pods[0].returns, factors, window=40)
    mon2 = factor_monitor(new_pods[0].returns, new_f, window=40)
    assert mon.exposures["mkt"][: t0 + 1] == mon2.exposures["mkt"][: t0 + 1]
    assert mon.residual_return[:t0] == mon2.residual_return[:t0]


# ---------------------------------------------------------------- stops in simulation


def test_stop_comparison_truncates_downside() -> None:
    rets = [0.0] * 3 + [-0.01] * 20
    pod = Pod("p", rets, 1000.0)
    both = compare_stops([pod])
    with_s, without = both.with_stops, both.without_stops
    # cut after cumulative 5% (index 7), terminated after a further 2.5% (5 more periods at 0.5%)
    assert [(e.index, e.kind) for e in with_s.events["p"]] == [(7, "cut"), (12, "terminate")]
    assert sum(with_s.pod_pnl["p"]) == pytest.approx(-75.0)  # 7.5% of 1000, exactly
    assert sum(without.pod_pnl["p"]) == pytest.approx(-200.0)
    table = both.table()
    assert table["FIRM"][0].max_drawdown > table["FIRM"][1].max_drawdown  # shallower with stops
    assert table["p"][0].total_pnl == pytest.approx(-75.0)
    assert both.table(gross=True)["p"][1].total_pnl == pytest.approx(-200.0)


def test_ladder_fed_by_leveraged_pnl_with_cut_applies_next_period() -> None:
    pod = Pod("p", [-0.05, 0.0, 0.0, 0.0], 100.0)
    res = simulate_platform([pod], ladder=LadderRule())
    assert res.multiplier["p"] == (1.0, 0.5, 0.5, 0.5)
    assert res.capital["p"] == (100.0, 50.0, 50.0, 50.0)


# ---------------------------------------------------------------- vol targeting


def test_vol_target_leverage_matches_trailing_vol() -> None:
    n = 80
    pod = Pod("p", _alt(0.01, n), 100.0)
    vt = VolTarget(0.10, window=60, min_obs=20, max_leverage=5.0)
    res = simulate_platform([pod], ladder=None, vol_target=vt)
    assert res.leverage[:20] == (1.0,) * 20
    hist = [0.01 if i % 2 == 0 else -0.01 for i in range(30)]
    expected = 0.10 / (statistics.stdev(hist) * math.sqrt(252))
    assert res.leverage[30] == pytest.approx(expected, rel=1e-12)
    # pnl at 30 = capital * return, capital = 100 * leverage
    assert res.capital["p"][30] == pytest.approx(100.0 * expected, rel=1e-12)
    capped = simulate_platform(
        [pod], ladder=None, vol_target=VolTarget(0.10, window=60, min_obs=20, max_leverage=0.5)
    )
    assert capped.leverage[30] == 0.5
    with pytest.raises(ValueError):
        VolTarget(0.0)
    with pytest.raises(ValueError):
        VolTarget(0.1, min_leverage=2.0, max_leverage=1.0)


# ---------------------------------------------------------------- payout and pass-through


def test_payout_paid_when_firm_loses_and_pass_through() -> None:
    n = 10
    a = Pod("A", [0.01] * n, 100.0)
    b = Pod("B", [-0.02] * n, 100.0)
    costs = PlatformCosts(payout_rate=0.2, payout_period=n, pass_through_bps=100.0)
    res = simulate_platform([a, b], ladder=None, costs=costs, periods_per_year=10)
    # capital 100 each; gross A +10, B -20; pass-through 1% a year = 0.1 per period each
    assert sum(res.pod_pnl["A"]) == pytest.approx(10.0)
    assert sum(res.pass_through["A"]) == pytest.approx(1.0)
    assert sum(res.payout["A"]) == pytest.approx(0.2 * (10.0 - 1.0))  # 1.8
    assert sum(res.payout["B"]) == 0.0
    assert res.payout["A"][-1] == pytest.approx(1.8) and res.payout["A"][0] == 0.0
    net_a, net_b = sum(res.pod_net_pnl["A"]), sum(res.pod_net_pnl["B"])
    assert net_a == pytest.approx(10.0 - 1.0 - 1.8)
    assert net_b == pytest.approx(-20.0 - 1.0)
    firm = sum(res.firm_net_pnl)
    assert firm == pytest.approx(-13.8)  # the firm loses and still pays the winner
    assert sum(res.firm_returns) == pytest.approx(-13.8 / 200.0)
    # invariant: net = gross - pass-through - payout, firm = sum of pods
    for nm in res.names:
        for t in range(n):
            assert res.pod_net_pnl[nm][t] == pytest.approx(
                res.pod_pnl[nm][t] - res.pass_through[nm][t] - res.payout[nm][t]
            )


def test_payout_carry_losses_blocks() -> None:
    # block 1 loses 5, block 2 gains 8: without carry payout 0.5*8, with carry 0.5*3
    rets = [-0.05, 0.0, 0.0, 0.08]
    pod = Pod("p", rets, 100.0)
    plain = simulate_platform(
        [pod], ladder=None, costs=PlatformCosts(payout_rate=0.5, payout_period=2)
    )
    carry = simulate_platform(
        [pod],
        ladder=None,
        costs=PlatformCosts(payout_rate=0.5, payout_period=2, payout_carry_losses=True),
    )
    assert sum(plain.payout["p"]) == pytest.approx(4.0)
    assert sum(carry.payout["p"]) == pytest.approx(1.5)


def test_costs_validation() -> None:
    with pytest.raises(ValueError):
        PlatformCosts(payout_rate=1.5)
    with pytest.raises(ValueError):
        PlatformCosts(payout_period=0)
    with pytest.raises(ValueError):
        PlatformCosts(pass_through_bps=-1.0)


# ---------------------------------------------------------------- netting (hand computation)


def _three_pods() -> list[Pod]:
    pos = {
        "A": [{"X": 0.5, "Y": 0.2}, {"X": 0.5, "Y": 0.4}],
        "B": [{"X": -0.3}, {"X": -0.3, "Y": -0.1}],
        "C": [{"X": -0.1, "Y": -0.2}, {"X": 0.1, "Y": -0.2}],
    }
    return [Pod(k, [0.0, 0.0], 100.0, positions=v) for k, v in pos.items()]


def test_netting_saving_matches_hand_computation() -> None:
    res = net_positions(_three_pods(), {"A": 100.0, "B": 100.0, "C": 100.0}, cost_bps=2.0)
    # t0 dollars: A X50 Y20; B X-30; C X-10 Y-20 -> gross 130; net X 10, Y 0 -> 10
    # t1 dollars: A X50 Y40; B X-30 Y-10; C X10 Y-20 -> gross 160; net X 30, Y 10 -> 40
    assert res.gross_exposure == (130.0, 160.0)
    assert res.net_exposure == (10.0, 40.0)
    # trades t0 (from flat) gross 130 net 10; t1: A Y+20, B Y-10, C X+20
    # -> gross 50, net |X 20| + |Y 10| = 30
    assert res.gross_trades == (130.0, 50.0)
    assert res.net_trades == (10.0, 30.0)
    assert res.saved_trades == (120.0, 20.0)
    assert res.total_saving == pytest.approx(140.0 * 2e-4)  # 0.028
    assert res.saving_bps == pytest.approx(0.028 / 300.0 * 1e4)  # 0.93333 bps of 300 capital
    assert res.saving_bps_per_year == pytest.approx(res.saving_bps * 252 / 2)
    assert res.internalisation_ratio == pytest.approx(140.0 / 180.0)


def test_netting_uses_per_period_capital_and_rejects_bad_input() -> None:
    pods = _three_pods()
    caps = {"A": [100.0, 0.0], "B": 100.0, "C": [100.0, 100.0]}
    res = net_positions(pods, caps, cost_bps=1.0)
    # A stopped at t1: its X50 Y20 closes -> trades A: X-50, Y-20 (flat); B: Y-10; C: X+20
    assert res.gross_trades[1] == pytest.approx(50 + 20 + 10 + 20)
    with pytest.raises(ValueError, match="positions"):
        net_positions([Pod("n", [0.0, 0.0], 1.0)], {"n": 1.0}, 1.0)
    with pytest.raises(ValueError, match="missing"):
        net_positions(pods, {"A": 1.0}, 1.0)
    with pytest.raises(ValueError, match="cost_bps"):
        net_positions(pods, {"A": 1, "B": 1, "C": 1}, -1.0)
    with pytest.raises(ValueError, match="values"):
        net_positions(pods, {"A": [1.0], "B": 1.0, "C": 1.0}, 1.0)


# ---------------------------------------------------------------- factor monitor


def test_factor_monitor_matches_hand_ols_and_flags_breach() -> None:
    n, w = 200, 50
    rng = random.Random(8)
    f = [0.01 * rng.gauss(0, 1) for _ in range(n)]
    r = [0.0002 + 0.6 * f[t] + 0.002 * rng.gauss(0, 1) for t in range(n)]
    mon = factor_monitor(r, {"mkt": f}, window=w, limits={"mkt": 0.5})
    t = 120
    x, y = f[t - w : t], r[t - w : t]
    mx, my = sum(x) / w, sum(y) / w
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum(
        (a - mx) ** 2 for a in x
    )
    assert mon.exposures["mkt"][t] == pytest.approx(slope, abs=1e-10)
    assert slope == pytest.approx(0.6, abs=0.1)
    assert mon.exposures["mkt"][5] is None
    assert mon.factor_return[5] == 0.0 and mon.residual_return[5] == r[5]
    for k in range(n):
        assert mon.residual_return[k] + mon.factor_return[k] == pytest.approx(r[k])
    assert len(mon.breaches["mkt"]) > 0  # beta 0.6 > 0.5 limit
    assert all(abs(mon.exposures["mkt"][k]) > 0.5 for k in mon.breaches["mkt"])
    # residual carries (almost) no market beta
    res_x = mon.residual_return[60:]
    mf = sum(f[60:]) / len(res_x)
    mr = sum(res_x) / len(res_x)
    beta_res = sum((a - mf) * (b - mr) for a, b in zip(f[60:], res_x, strict=True)) / sum(
        (a - mf) ** 2 for a in f[60:]
    )
    assert abs(beta_res) < 0.1


def test_charge_back_pays_on_residual_and_hedge_excess() -> None:
    n = 120
    rng = random.Random(4)
    f = [0.01 * rng.gauss(0, 1) + 0.0005 for _ in range(n)]
    r = list(f)  # pure beta-1 pod, no alpha
    pod = Pod("beta", r, 100.0)
    costs = PlatformCosts(payout_rate=0.2, payout_period=n)
    plain = simulate_platform([pod], ladder=None, costs=costs)
    charged = simulate_platform(
        [pod], ladder=None, costs=costs, factors={"mkt": f}, factor_policy=FactorPolicy(window=40)
    )
    assert sum(plain.payout["beta"]) == pytest.approx(0.2 * sum(plain.pod_pnl["beta"]))
    # pure beta earns ~nothing once factor P&L is charged back (first 10 warm-up periods aside)
    assert sum(charged.payout["beta"]) < 0.5 * sum(plain.payout["beta"])
    hedged = simulate_platform(
        [pod],
        ladder=None,
        factors={"mkt": f},
        factor_policy=FactorPolicy(window=40, limits={"mkt": 0.2}, hedge_excess=True),
    )
    need = 10
    for t in range(need + 1, n):
        # exposure 1.0 is hedged down to the 0.2 limit: P&L = 0.2 * f * capital
        assert hedged.pod_pnl["beta"][t] == pytest.approx(100.0 * 0.2 * f[t], abs=1e-9)
    assert len(hedged.breaches["beta"]["mkt"]) > 0
    with pytest.raises(ValueError, match="factor_policy"):
        simulate_platform([pod], factor_policy=FactorPolicy())
    with pytest.raises(ValueError):
        FactorPolicy(window=2)
    with pytest.raises(ValueError, match="has 119"):
        factor_monitor(r, {"mkt": f[:-1]})


# ---------------------------------------------------------------- pods from backtest stacks


@pytest.fixture(scope="module")
def stacked():
    instruments, bars = synthetic_universe(
        [f"S{i}" for i in range(3)], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=5
    )
    config = BacktestConfig(initial_cash=Decimal(1_000_000))
    results = {
        "hold": run_backtest(MarketData.from_bars(bars), instruments, BuyAndHold(), config),
        "ivol": run_backtest(
            MarketData.from_bars(bars), instruments, InverseVolatility(window=20), config
        ),
        "sma": run_backtest(
            MarketData.from_bars(bars), instruments, SmaCrossover(fast=5, slow=20), config
        ),
    }
    return results, stack(results)


def test_pods_from_stack_and_backtest_result(stacked) -> None:
    results, multi = stacked
    pods = pods_from_stack(multi, 1_000_000.0)
    assert [p.name for p in pods] == ["hold", "ivol", "sma"]
    for p in pods:
        assert list(p.returns) == pytest.approx(list(multi.returns[p.name]))
        assert len(p.positions) == len(p.returns) == len(multi.timestamps) - 1
        assert p.timestamps == tuple(multi.timestamps[1:])
    single = Pod("hold", results["hold"], 1e6)
    assert list(single.returns) == pytest.approx(results["hold"].returns())
    assert single.timestamps == tuple(results["hold"].timestamps[1:])
    run = simulate_platform(pods, allocation=AllocationRule("equal"), ladder=None)
    # equal weight with no stops/leverage: firm P&L / capital == mean of pod returns
    for t in (0, 10, 50):
        assert run.firm_returns[t] == pytest.approx(sum(p.returns[t] for p in pods) / 3)
    net = run.netting(pods, cost_bps=1.0)
    assert len(net.gross_trades) == len(pods[0].returns)
    assert all(g >= n - 1e-9 for g, n in zip(net.gross_trades, net.net_trades, strict=True))
    assert (
        pods_from_stack(multi, {"hold": 1.0, "ivol": 2.0, "sma": 3.0}, with_positions=False)[
            1
        ].capital
        == 2.0
    )


# ---------------------------------------------------------------- stats and validation


def test_perf_stats_hand_example() -> None:
    s = perf_stats([1.0, -2.0, 3.0, -1.0], 100.0, periods_per_year=4)
    assert s.total_pnl == 1.0 and s.worst_period == -0.02
    assert s.ann_return == pytest.approx(0.0025 * 4)
    assert s.max_drawdown == pytest.approx(-0.02, abs=1e-12)  # cum 1,-1,2,1: fall 2 / base 100
    # +50 then -30 on base 100: drawdown is 30 / base, not 30 / peak equity (= -0.20)
    assert perf_stats([50.0, -30.0], 100.0).max_drawdown == pytest.approx(-0.30)
    with pytest.raises(ValueError):
        perf_stats([], 1.0)
    with pytest.raises(ValueError):
        perf_stats([1.0], 0.0)


def test_pod_and_input_validation() -> None:
    with pytest.raises(ValueError, match="name"):
        Pod("", [0.0], 1.0)
    with pytest.raises(ValueError, match="capital"):
        Pod("a", [0.0], 0.0)
    with pytest.raises(ValueError, match="returns"):
        Pod("a", [], 1.0)
    with pytest.raises(ValueError, match="finite"):
        Pod("a", [float("nan")], 1.0)
    with pytest.raises(ValueError, match="risk_budget"):
        Pod("a", [0.0], 1.0, risk_budget=0.0)
    with pytest.raises(ValueError, match="positions"):
        Pod("a", [0.0, 0.0], 1.0, positions=[{}])
    with pytest.raises(ValueError, match="timestamps"):
        Pod("a", [0.0, 0.0], 1.0, timestamps=[1])
    with pytest.raises(ValueError, match="empty"):
        simulate_platform([])
    with pytest.raises(ValueError, match="distinct"):
        simulate_platform([Pod("a", [0.0], 1.0), Pod("a", [0.0], 1.0)])
    with pytest.raises(ValueError, match="expected"):
        simulate_platform([Pod("a", [0.0], 1.0), Pod("b", [0.0, 0.0], 1.0)])
    with pytest.raises(ValueError, match="periods_per_year"):
        simulate_platform([Pod("a", [0.0], 1.0)], periods_per_year=0)


def test_ladder_uses_deployed_capital_not_nominal() -> None:
    """Pods nominally 100 and 900 but allocated equally (500 each): -1.1% is a 5.5 loss, which is
    5.5% of 100 nominal (old: cut) but only 1.1% of the 500 deployed (new: no cut)."""
    rets = [-0.011, 0.0, 0.0]
    pods = [Pod("A", rets, 100.0), Pod("B", rets, 900.0)]
    eq = AllocationRule("equal")
    deployed = simulate_platform(pods, allocation=eq)
    assert deployed.events["A"] == () and deployed.multiplier["A"] == (1.0, 1.0, 1.0)
    nominal = simulate_platform(pods, allocation=eq, ladder=LadderRule(capital_base="nominal"))
    assert [e.kind for e in nominal.events["A"]] == ["cut"]
    # a real 5% loss of deployed capital cuts whichever way the pod is sized
    big = [Pod("A", [-0.05, 0.0], 100.0), Pod("B", [-0.05, 0.0], 900.0)]
    res = simulate_platform(big, allocation=eq)
    assert res.multiplier["A"] == res.multiplier["B"] == (1.0, 0.5)


def test_ladder_deployed_base_scales_with_leverage() -> None:
    pod = Pod("p", [-0.03, 0.0, 0.0], 100.0)
    vt = VolTarget(0.5, window=2, min_obs=2, max_leverage=2.0, initial_leverage=2.0)
    res = simulate_platform([pod], vol_target=vt)
    # leverage 2: -3% on deployed capital is a 6 loss on 100 nominal (cut) but only 3% deployed
    assert res.events["p"] == ()
    nominal = simulate_platform([pod], vol_target=vt, ladder=LadderRule(capital_base="nominal"))
    assert [e.kind for e in nominal.events["p"]] == ["cut"]
    with pytest.raises(ValueError, match="capital_base"):
        LadderRule(capital_base="x")
