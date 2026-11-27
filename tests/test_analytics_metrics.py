from __future__ import annotations

import math
import statistics
from datetime import UTC, date

import pytest

import vietquant.analytics as va
from vietquant.markets.base import TradingCalendar


def test_ulcer_index_of_constant_ten_percent_drawdown() -> None:
    assert va.ulcer_index([-0.1] + [0.0] * 30) == pytest.approx(0.10)
    assert va.ulcer_index([0.01] * 10) == 0.0
    assert va.ulcer_index([]) is None


def test_ulcer_performance_index_and_tail_ratio() -> None:
    returns = [-0.1] + [0.0] * 29 + [0.2]
    cagr = va.annualized_return(returns, 252)
    ulcer = va.ulcer_index(returns)
    assert va.ulcer_performance_index(returns, 252) == pytest.approx(cagr / ulcer)
    assert va.ulcer_performance_index([0.01] * 5) is None
    symmetric = [x / 100 for x in range(-50, 51)]
    assert va.tail_ratio(symmetric) == pytest.approx(1.0)
    skewed = [-0.01] * 90 + [0.03] * 10
    assert va.tail_ratio(skewed, 0.95) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        va.tail_ratio(symmetric, 1.5)


def test_gain_to_pain_payoff_winloss_and_streaks() -> None:
    r = [0.10, -0.05, 0.02, -0.05, 0.0, 0.04, 0.03, 0.01, -0.02]
    assert va.gain_to_pain(r) == pytest.approx(0.08 / 0.12)
    assert va.payoff_ratio(r) == pytest.approx((0.2 / 5) / (0.12 / 3))
    assert va.win_loss_ratio(r) == pytest.approx(5 / 3)
    assert va.consecutive_wins(r) == 3
    assert va.consecutive_losses(r) == 1
    assert va.consecutive_losses([-1, -1, -1, 1, -1][:5]) == 3
    assert va.gain_to_pain([0.1, 0.2]) is None
    assert va.payoff_ratio([0.1]) is None


def test_kelly_discrete_matches_closed_form_and_continuous_is_mean_over_variance() -> None:
    p, b = 0.6, 2.0
    r = [0.02] * 6 + [-0.01] * 4  # win rate 0.6, payoff 2
    assert va.kelly_criterion(r, "discrete") == pytest.approx(p - (1 - p) / b)
    assert va.kelly_criterion(r, "continuous") == pytest.approx(
        statistics.fmean(r) / statistics.variance(r)
    )
    assert va.kelly_criterion([-0.01, -0.02], "discrete") is None
    with pytest.raises(ValueError):
        va.kelly_criterion(r, "half")


def test_recovery_factor_and_adjusted_sortino() -> None:
    r = [0.2, -0.1, 0.05]
    total = 1.2 * 0.9 * 1.05 - 1
    assert va.recovery_factor(r) == pytest.approx(total / 0.1)
    assert va.recovery_factor([0.1, 0.1]) is None
    sortino = va.sortino_ratio(r, 252)
    assert va.adjusted_sortino(r, 252) == pytest.approx(sortino / math.sqrt(2))


def test_risk_of_ruin_diffusion_orders_and_matches_simulation() -> None:
    assert va.risk_of_ruin([-0.01, 0.002, -0.005, 0.001]) == 1.0
    weak = [0.001, -0.02, 0.02, 0.0, 0.01, -0.01] * 10
    strong = [0.004, -0.02, 0.02, 0.0, 0.01, -0.01] * 10
    assert 0.0 < va.risk_of_ruin(strong) < va.risk_of_ruin(weak) < 1.0
    # finite-horizon simulation of the same distribution agrees with the infinite-horizon formula
    mc = va.montecarlo(strong, sims=1500, bust=-0.5, goal=None, horizon=3000, seed=3)
    assert mc["bust_probability"] == pytest.approx(va.risk_of_ruin(strong), abs=0.05)


def test_drawdown_records_on_a_hand_path() -> None:
    equity = [100.0, 120.0, 90.0, 108.0, 120.0, 130.0, 100.0, 110.0]
    first, second = va.drawdown_records(equity)
    assert (first.start, first.valley, first.end) == (1, 2, 4)
    assert first.depth == pytest.approx(-0.25)
    assert (first.bars_down, first.bars_recovery, first.length) == (1, 2, 3)
    assert (second.start, second.valley, second.end) == (5, 6, None)
    assert second.depth == pytest.approx(100 / 130 - 1)
    assert second.bars_recovery is None and second.length is None
    assert va.average_drawdown(equity) == pytest.approx((-0.25 + (100 / 130 - 1)) / 2)
    assert va.drawdown_records([1.0, 2.0, 3.0]) == []
    assert va.average_drawdown([1.0, 2.0]) == 0.0
    # the deepest record agrees with max_drawdown
    depth, peak, trough, recovery = va.max_drawdown(equity)
    assert (depth, peak, trough, recovery) == pytest.approx((-0.25, 1, 2, 4))


def test_drawdown_records_valley_tracks_the_lowest_point() -> None:
    (rec,) = va.drawdown_records([10.0, 9.0, 7.0, 8.0, 7.5, 10.0])
    assert (rec.start, rec.valley, rec.end, rec.depth) == (0, 2, 5, pytest.approx(-0.3))


def test_sqn_edge_ratio_omega_stability() -> None:
    assert va.sqn([1.0, 2.0, 3.0]) == pytest.approx(math.sqrt(3) * 2.0 / 1.0)
    assert va.sqn([1.0, 2.0, 3.0, 2.0] * 50, max_trades=100) == pytest.approx(
        10 * statistics.fmean([1.0, 2.0, 3.0, 2.0]) / statistics.stdev([1.0, 2.0, 3.0, 2.0] * 50)
    )
    assert va.sqn([1.0, 1.0]) is None
    assert va.edge_ratio([1.0, 2.0], [3.0, 4.0]) == pytest.approx(7 / 3)
    assert va.edge_ratio([1.0, 2.0], [3.0, 8.0], norm=[1.0, 2.0]) == pytest.approx(3.5)
    with pytest.raises(ValueError):
        va.edge_ratio([1.0], [1.0, 2.0])
    assert va.omega_ratio([0.01, -0.01] * 5) == pytest.approx(1.0)
    assert va.omega_ratio([0.03, -0.01, 0.01], threshold=0.0) == pytest.approx(0.04 / 0.01)
    assert va.omega_ratio([0.03, 0.01], 0.0) is None
    steady = [0.01 + 0.0001 * (i % 2) for i in range(60)]
    noisy = [0.05 if i % 7 < 3 else -0.04 for i in range(60)]
    assert va.stability_of_timeseries(steady) == pytest.approx(1.0, abs=1e-4)
    assert va.stability_of_timeseries(noisy) < 0.9


def test_capture_ratios_on_constructed_periods() -> None:
    bench = [0.02, -0.01, 0.03, -0.02]
    strat = [0.04, -0.005, 0.03, -0.01]
    up = (math.sqrt(1.04 * 1.03) - 1) / (math.sqrt(1.02 * 1.03) - 1)
    down = (math.sqrt(0.995 * 0.99) - 1) / (math.sqrt(0.99 * 0.98) - 1)
    assert va.up_capture(strat, bench) == pytest.approx(up)
    assert va.down_capture(strat, bench) == pytest.approx(down)
    assert va.up_down_capture(strat, bench) == pytest.approx(up / down)
    assert va.up_capture([0.1], [-0.1]) is None
    with pytest.raises(ValueError):
        va.up_capture([0.1], [0.1, 0.2])


def test_rolling_beta_and_alpha_recover_planted_values() -> None:
    bench = [0.01 * math.sin(i) + 0.002 * (i % 3) for i in range(40)]
    strat = [2.0 * b + 0.001 for b in bench]
    beta = va.rolling_beta(strat, bench, 10)
    alpha = va.rolling_alpha(strat, bench, 10, 252)
    assert beta[:9] == [None] * 9 and alpha[:9] == [None] * 9
    assert all(v == pytest.approx(2.0) for v in beta[9:])
    assert all(v == pytest.approx(0.001 * 252) for v in alpha[9:])
    with pytest.raises(ValueError):
        va.rolling_beta(strat, bench, 1)


def test_time_weighted_return_ignores_deposits() -> None:
    period = [0.10, -0.05, 0.02, 0.07]
    expected = math.prod(1 + r for r in period) - 1

    def build(flows: list[float]) -> list[float]:
        values = [100.0 + flows[0]]
        for r, f in zip(period, flows[1:], strict=True):
            values.append(values[-1] * (1 + r) + f)
        return values

    plain = build([0, 0, 0, 0, 0])
    funded = build([0, 0, 500.0, -30.0, 1000.0])
    assert va.time_weighted_return(plain) == pytest.approx(expected)
    assert va.time_weighted_return(funded, [0, 0, 500.0, -30.0, 1000.0]) == pytest.approx(expected)
    assert va.twr_returns(funded, [0, 0, 500.0, -30.0, 1000.0]) == pytest.approx(period)
    # without telling it about the flows the deposits would look like performance
    assert va.time_weighted_return(funded) > expected
    assert va.time_weighted_return([100.0]) is None
    with pytest.raises(ValueError):
        va.twr_returns([1.0, 2.0], [0.0])


def test_sessions_per_year_from_a_calendar() -> None:
    holidays = {date(2023, 1, 2), date(2023, 5, 1), date(2024, 1, 1)}
    cal = TradingCalendar("test", UTC, [], holidays=holidays)
    # 2023 has 260 weekdays, 2024 has 262
    assert va.sessions_per_year(cal, [2023]) == 260 - 2
    assert va.sessions_per_year(cal, [2023, 2024]) == pytest.approx((258 + 261) / 2)
    assert va.annualization_factor(cal, [2023], bars_per_session=4) == 258 * 4
    with pytest.raises(ValueError):
        va.sessions_per_year(cal, [])
    with pytest.raises(ValueError):
        va.annualization_factor(cal, [2023], bars_per_session=0)


def test_montecarlo_gambler_ruin_within_binomial_band() -> None:
    sims = 2000
    out = va.montecarlo(
        [1.0, -1.0] * 5, sims=sims, bust=-2.0, goal=4.0, horizon=250, compound=False, seed=11
    )
    p = 2.0 / 3.0  # P(hit -2 before +4) for a symmetric walk: b / (a + b)
    sigma = math.sqrt(p * (1 - p) / sims)
    assert abs(out["bust_first_probability"] - p) < 4 * sigma
    assert out["bust_first_probability"] + out["goal_first_probability"] == pytest.approx(1.0)
    assert out["bust_probability"] >= out["bust_first_probability"]


def test_montecarlo_is_seeded_and_reports_distributions() -> None:
    returns = [0.01, -0.02, 0.015, 0.0, 0.005, -0.01] * 8
    a = va.montecarlo(returns, sims=200, seed=5)
    assert a == va.montecarlo(returns, sims=200, seed=5)
    assert a != va.montecarlo(returns, sims=200, seed=6)
    for key in ("final_return", "cagr", "sharpe", "max_drawdown"):
        d = a[key]
        assert d["p05"] <= d["p50"] <= d["p95"]
    assert a["max_drawdown"]["p95"] <= 0.0
    blocks = va.montecarlo(returns, sims=200, method="block", block=6, seed=5)
    assert blocks["horizon"] == len(returns)
    # constant returns: every path identical, nothing is random
    flat = va.montecarlo([0.01] * 20, sims=20, bust=-0.1, goal=0.15)
    assert flat["bust_probability"] == 0.0 and flat["goal_probability"] == 1.0
    assert flat["final_return"]["std"] == pytest.approx(0.0, abs=1e-12)


def test_montecarlo_rejects_bad_input() -> None:
    for kwargs in (
        {"sims": 0},
        {"method": "x"},
        {"bust": 0.1},
        {"goal": -0.1},
        {"horizon": 0},
        {"method": "block", "block": 99},
    ):
        with pytest.raises(ValueError):
            va.montecarlo([0.01, -0.01, 0.02], **kwargs)
    with pytest.raises(ValueError):
        va.montecarlo([])


def test_extended_summary_adds_keys_without_changing_defaults() -> None:
    equity = [100.0, 102.0, 99.0, 103.0, 101.0, 106.0, 104.0, 108.0]
    ts = [i * 86_400 * 10**9 for i in range(len(equity))]
    base = va.performance_summary(ts, equity)
    ext = va.performance_summary(ts, equity, benchmark=equity[::-1], extended=True)
    assert all(ext[k] == base[k] for k in base)
    r = va.simple_returns(equity)
    assert ext["ulcer_index"] == pytest.approx(va.ulcer_index(r))
    assert ext["max_consecutive_wins"] == va.consecutive_wins(r)
    assert ext["average_drawdown"] == pytest.approx(va.average_drawdown(equity))
    assert "up_capture" in ext and "down_capture" in ext
    assert "ulcer_index" not in base
