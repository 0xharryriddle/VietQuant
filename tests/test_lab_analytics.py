from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

import vietquant.analytics as va
from vietquant.core.domain import NS_PER_DAY, Side, to_ns


def day(year: int, month: int, d: int) -> int:
    return to_ns(datetime(year, month, d, tzinfo=UTC))


def test_returns_and_log_returns() -> None:
    assert va.simple_returns([100, 110, 99]) == pytest.approx([0.1, -0.1])
    assert va.log_returns([1.0, math.e, 1.0]) == pytest.approx([1.0, -1.0])
    with pytest.raises(ValueError, match="positive"):
        va.simple_returns([0.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        va.log_returns([1.0, -1.0])


def test_drawdown_path_and_recovery() -> None:
    values = [100.0, 120.0, 90.0, 108.0, 120.0, 130.0]
    assert va.drawdown_series(values) == pytest.approx([0, 0, -0.25, -0.1, 0, 0])
    depth, peak, trough, recovery = va.max_drawdown(values)
    assert (depth, peak, trough, recovery) == pytest.approx((-0.25, 1, 2, 4))
    assert va.max_drawdown([1.0, 0.5, 0.6])[3] is None
    assert va.max_drawdown([1.0, 2.0, 3.0])[0] == 0.0
    with pytest.raises(ValueError, match="empty"):
        va.max_drawdown([])


def test_constant_returns_closed_form() -> None:
    returns = [0.01] * 252
    assert va.annualized_return(returns) == pytest.approx(1.01**252 - 1)
    assert va.annualized_volatility(returns) is None
    assert va.sharpe_ratio(returns) is None
    assert va.sortino_ratio(returns) is None  # no downside
    assert va.calmar_ratio(returns) is None  # no drawdown
    assert va.skewness(returns) is None and va.excess_kurtosis(returns) is None


def test_sharpe_sortino_known_values() -> None:
    returns = [0.02, -0.01, 0.03, -0.02]
    mean = 0.005
    std = math.sqrt(sum((r - mean) ** 2 for r in returns) / 3)
    assert va.sharpe_ratio(returns, 252) == pytest.approx(mean / std * math.sqrt(252))
    assert va.annualized_volatility(returns, 252) == pytest.approx(std * math.sqrt(252))
    downside = math.sqrt((0.01**2 + 0.02**2) / 4)
    assert va.sortino_ratio(returns, 252) == pytest.approx(mean / downside * math.sqrt(252))
    # risk-free shifts the excess return
    rf = 0.252
    shifted = [r - rf / 252 for r in returns]
    assert va.sharpe_ratio(returns, 252, rf) == pytest.approx(va.sharpe_ratio(shifted, 252))
    assert va.sharpe_ratio([0.01]) is None


def test_calmar() -> None:
    returns = [0.1, -0.2, 0.1]
    growth = 1.1 * 0.8 * 1.1
    cagr = growth ** (252 / 3) - 1
    assert va.calmar_ratio(returns) == pytest.approx(cagr / 0.2)


def test_var_cvar_historical() -> None:
    returns = [i / 100 for i in range(-10, 10)]  # -0.10 .. 0.09, n = 20
    ordered = sorted(returns)
    threshold = ordered[0] * (1 - 0.05 * 19) + ordered[1] * (0.05 * 19)
    # position 0.95 between -0.10 and -0.09
    assert va.value_at_risk(returns, 0.95) == pytest.approx(-(ordered[0] + 0.95 * 0.01))
    assert threshold == pytest.approx(ordered[0] + 0.95 * 0.01)
    assert va.conditional_value_at_risk(returns, 0.95) == pytest.approx(0.10)
    assert va.conditional_value_at_risk(returns, 0.95) >= va.value_at_risk(returns, 0.95)
    assert va.value_at_risk([]) is None
    with pytest.raises(ValueError, match="level"):
        va.value_at_risk(returns, 1.0)


def test_skew_and_kurtosis_oracles() -> None:
    symmetric = [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert va.skewness(symmetric) == pytest.approx(0.0, abs=1e-12)
    # m2 = 2, m4 = 6.8 -> 6.8/4 - 3
    assert va.excess_kurtosis(symmetric) == pytest.approx(-1.3)
    # skew of [0,0,0,4]: m2=3, m3=6 -> 6/3^1.5
    assert va.skewness([0.0, 0.0, 0.0, 4.0]) == pytest.approx(6 / 3**1.5)
    assert va.skewness([1.0, 2.0]) is None


def test_beta_alpha_information_ratio() -> None:
    bench = [0.01, -0.02, 0.03, 0.0, -0.01]
    returns = [0.002 + 1.5 * b for b in bench]
    beta, alpha = va.beta_alpha(returns, bench, 252) or (0.0, 0.0)
    assert beta == pytest.approx(1.5)
    assert alpha == pytest.approx(0.002 * 252)
    active = [r - b for r, b in zip(returns, bench, strict=True)]
    mean = sum(active) / 5
    std = math.sqrt(sum((a - mean) ** 2 for a in active) / 4)
    assert va.information_ratio(returns, bench, 252) == pytest.approx(mean / std * math.sqrt(252))
    assert va.tracking_error(returns, bench, 252) == pytest.approx(std * math.sqrt(252))
    assert va.beta_alpha(returns, [0.01] * 5) is None
    assert va.information_ratio(bench, bench) is None
    with pytest.raises(ValueError, match="equal length"):
        va.beta_alpha([0.1], [0.1, 0.2])


def test_rolling_windows() -> None:
    out = va.rolling([1.0, 2.0, 3.0, 4.0], 2, lambda w: sum(w))
    assert out == [None, 3.0, 5.0, 7.0]
    vol = va.rolling_volatility([0.01, 0.03, 0.01, 0.03], 2, 1)
    assert vol[0] is None and vol[1] == pytest.approx(math.sqrt(2) * 0.01)
    sharpe = va.rolling_sharpe([0.01, 0.01, 0.02], 2, 1)
    assert sharpe[:2] == [None, None]  # first window flat
    assert sharpe[2] is not None
    with pytest.raises(ValueError, match="window"):
        va.rolling([1.0], 0, sum)


def test_monthly_returns_cross_month_boundaries() -> None:
    ts = [day(2024, 1, 30), day(2024, 1, 31), day(2024, 2, 1), day(2024, 2, 29), day(2025, 3, 1)]
    equity = [100.0, 110.0, 99.0, 121.0, 242.0]
    rows = va.monthly_returns(ts, equity)
    assert [(r["year"], r["month"]) for r in rows] == [(2024, 1), (2024, 2), (2025, 3)]
    assert rows[0]["value"] == pytest.approx(0.10)  # vs first equity
    assert rows[1]["value"] == pytest.approx(121 / 110 - 1)  # vs Jan month-end
    assert rows[2]["value"] == pytest.approx(1.0)
    assert va.monthly_returns([], []) == []
    with pytest.raises(ValueError, match="increasing"):
        va.monthly_returns([2, 1], [1.0, 1.0])


def test_histogram() -> None:
    edges, counts = va.histogram([0.0, 1.0, 2.0, 3.0, 4.0], 4)
    assert edges == pytest.approx([0, 1, 2, 3, 4])
    assert counts == [1, 1, 1, 2]
    edges, counts = va.histogram([5.0, 5.0], 2)
    assert counts == [0, 2]
    assert edges[0] < 5.0 < edges[-1]
    with pytest.raises(ValueError, match="bins"):
        va.histogram([1.0], 0)
    with pytest.raises(ValueError, match="empty"):
        va.histogram([], 3)


def test_correlation_matrix() -> None:
    symbols, matrix = va.correlation_matrix(
        {
            "A": [1.0, 2.0, 3.0, 4.0],
            "B": [2.0, 4.0, 6.0, 8.0],
            "C": [4.0, 3.0, 2.0, 1.0],
            "D": [1.0, 1.0, 1.0, 1.0],
        }
    )
    assert symbols == ["A", "B", "C", "D"]
    assert matrix[0][1] == pytest.approx(1.0) and matrix[1][0] == pytest.approx(1.0)
    assert matrix[0][2] == pytest.approx(-1.0)
    assert matrix[0][0] == pytest.approx(1.0)
    assert matrix[0][3] is None and matrix[3][3] is None
    with pytest.raises(ValueError, match="equal length"):
        va.correlation_matrix({"A": [1.0, 2.0], "B": [1.0]})


def test_psr_dsr() -> None:
    assert va.probabilistic_sharpe_ratio(0.1, 0.1, 100, 0.0, 3.0) == pytest.approx(0.5)
    sr, n = 0.2, 101
    denominator = math.sqrt(1 + 0.5 * sr**2)  # normal: skew 0, kurtosis 3
    expected = 0.5 * (1 + math.erf(sr * math.sqrt(n - 1) / denominator / math.sqrt(2)))
    assert va.probabilistic_sharpe_ratio(sr, 0.0, n, 0.0, 3.0) == pytest.approx(expected)
    # negative skew and fat tails reduce confidence for positive SR
    fat = va.probabilistic_sharpe_ratio(sr, 0.0, n, -1.0, 6.0)
    assert fat is not None and fat < expected
    assert va.probabilistic_sharpe_ratio(0.1, 0.0, 1, 0.0, 3.0) is None
    assert va.probabilistic_sharpe_ratio(10.0, 0.0, 50, 8.0, 3.0) is None  # negative variance


def test_expected_max_sharpe_and_dsr_monotone() -> None:
    assert va.expected_max_sharpe(1, 0.04) == 0.0
    nd = va.expected_max_sharpe
    from statistics import NormalDist

    g = 0.5772156649015329
    inv = NormalDist().inv_cdf
    assert nd(10, 0.04) == pytest.approx(
        0.2 * ((1 - g) * inv(1 - 1 / 10) + g * inv(1 - 1 / (10 * math.e)))
    )
    assert nd(100, 0.04) > nd(10, 0.04) > 0
    assert nd(50, 0.0) == 0.0
    values = [
        va.deflated_sharpe_ratio(0.15, 250, 0.0, 3.0, trials, 0.01) for trials in (2, 10, 100, 1000)
    ]
    assert all(v is not None for v in values)
    assert values == sorted(values, reverse=True)  # type: ignore[type-var]
    assert values[0] > values[-1]  # type: ignore[operator]
    with pytest.raises(ValueError, match="n_trials"):
        va.expected_max_sharpe(0, 0.1)
    with pytest.raises(ValueError, match="sr_variance"):
        va.expected_max_sharpe(2, -0.1)


def test_bootstrap_determinism_and_properties() -> None:
    rng_returns = [0.002 * ((i * 37) % 11 - 4) for i in range(120)]
    kwargs = {"n_boot": 200, "seed": 7, "periods_per_year": 252}
    first = va.bootstrap_sharpe_interval(rng_returns, **kwargs)
    again = va.bootstrap_sharpe_interval(rng_returns, **kwargs)
    other = va.bootstrap_sharpe_interval(rng_returns, **{**kwargs, "seed": 8})
    assert first is not None and other is not None
    assert first == again and first != other
    point = va.sharpe_ratio(rng_returns, 252)
    assert point is not None and first[0] < point < first[1]
    blocked = va.bootstrap_sharpe_interval(rng_returns, block=10, **kwargs)
    assert blocked is not None and blocked != first
    assert va.bootstrap_sharpe_interval([0.01], **kwargs) is None
    assert va.bootstrap_sharpe_interval([0.01, 0.01, 0.01], **kwargs) is None
    with pytest.raises(ValueError, match="alpha"):
        va.bootstrap_sharpe_interval(rng_returns, alpha=0.0, **kwargs)
    with pytest.raises(ValueError, match="block"):
        va.bootstrap_sharpe_interval(rng_returns, block=0, **kwargs)
    with pytest.raises(ValueError, match="n_boot"):
        va.bootstrap_sharpe_interval(rng_returns, n_boot=0, seed=1)


def fill(ts: int, side: str | Side, qty: float, price: float, fee: float = 0.0, sym: str = "X"):
    return {"ts_ns": ts, "symbol": sym, "side": side, "quantity": qty, "price": price, "fee": fee}


def test_round_trips_partial_closes_long_and_short() -> None:
    fills = [
        fill(1, "buy", 10, 100.0, 1.0),
        fill(2, Side.BUY, 10, 110.0, 2.0),
        fill(3, "sell", 15, 120.0, 3.0),  # closes 10@100 and 5@110
        fill(4, "sell", 5, 90.0, 1.0),  # closes remaining 5@110
        fill(5, "sell", 4, 50.0, 0.0, "Y"),  # short open
        fill(6, "buy", 6, 40.0, 0.6, "Y"),  # covers 4, flips long 2 (open, unreported)
    ]
    trips = va.round_trips(fills)
    assert [t["quantity"] for t in trips] == [10, 5, 5, 4]
    first, second, third, short = trips
    assert first["pnl"] == pytest.approx(10 * 20 - 1.0 - 2.0)  # entry fee 1, exit fee 10*0.2
    assert second["pnl"] == pytest.approx(5 * 10 - 1.0 - 1.0)
    assert third["pnl"] == pytest.approx(5 * (90 - 110) - 1.0 - 1.0)
    assert short["direction"] == "short"
    assert short["pnl"] == pytest.approx(4 * 10 - 4 * 0.1)
    assert short["return"] == pytest.approx(short["pnl"] / 200)
    total = sum(float(t["pnl"]) for t in trips)  # type: ignore[arg-type]
    assert total == pytest.approx((200 - 3.0) + (50 - 2.0) + (-100 - 2.0) + (40 - 0.4))


def test_trade_statistics_and_turnover() -> None:
    trips = [
        {"pnl": 30.0, "entry_ts_ns": 0, "exit_ts_ns": 10},
        {"pnl": -10.0, "entry_ts_ns": 0, "exit_ts_ns": 20},
        {"pnl": 10.0, "entry_ts_ns": 5, "exit_ts_ns": 15},
    ]
    stats = va.trade_statistics(trips)
    assert stats["trades"] == 3
    assert stats["total_pnl"] == pytest.approx(30.0)
    assert stats["win_rate"] == pytest.approx(2 / 3)
    assert stats["profit_factor"] == pytest.approx(4.0)
    assert stats["avg_win"] == pytest.approx(20.0) and stats["avg_loss"] == pytest.approx(-10.0)
    assert stats["expectancy"] == pytest.approx(10.0)
    assert stats["avg_holding_ns"] == pytest.approx(40 / 3)
    empty = va.trade_statistics([])
    assert empty["trades"] == 0 and empty["win_rate"] is None and empty["profit_factor"] is None
    assert va.trade_statistics(trips[:1])["profit_factor"] is None

    fills = [fill(1, "buy", 10, 100.0), fill(2, "sell", 10, 100.0)]
    assert va.turnover(fills, [1000.0, 3000.0]) == pytest.approx(2000 / 2000)
    assert va.turnover(fills, []) is None


def test_performance_summary_known_path() -> None:
    equity = [100.0, 110.0, 99.0, 108.9, 120.0]
    ts = [i * NS_PER_DAY for i in range(5)]
    summary = va.performance_summary(ts, equity)
    assert summary["total_return"] == pytest.approx(0.2)
    assert summary["periods"] == 4
    assert summary["max_drawdown"] == pytest.approx(-0.1)
    assert summary["max_drawdown_duration"] == 3
    assert summary["hit_rate"] == pytest.approx(0.75)
    assert summary["best_period"] == pytest.approx(120 / 108.9 - 1)
    assert summary["worst_period"] == pytest.approx(-0.1)
    assert summary["cagr"] == pytest.approx(1.2 ** (252 / 4) - 1)
    assert "beta" not in summary
    assert all(v is None or math.isfinite(v) for v in summary.values())


def test_performance_summary_with_benchmark_and_degenerate() -> None:
    ts = [i * NS_PER_DAY for i in range(5)]
    bench = [100.0, 101.0, 100.0, 102.0, 103.0]
    equity = [100.0, 102.0, 100.0, 104.0, 106.0]
    summary = va.performance_summary(ts, equity, bench)
    for key in ("beta", "alpha", "tracking_error", "information_ratio", "correlation"):
        assert key in summary
    assert summary["benchmark_return"] == pytest.approx(0.03)
    assert 0 < summary["correlation"] <= 1  # type: ignore[operator]

    flat = va.performance_summary(ts, [100.0] * 5)
    assert flat["sharpe"] is None and flat["sortino"] is None and flat["calmar"] is None
    assert flat["max_drawdown"] == 0.0 and flat["max_drawdown_duration"] == 0
    single = va.performance_summary([0], [100.0])
    assert single["periods"] == 0 and single["cagr"] is None and single["hit_rate"] is None
    with pytest.raises(ValueError, match="benchmark"):
        va.performance_summary(ts, equity, bench[:3])
    with pytest.raises(ValueError, match="empty"):
        va.performance_summary([], [])


def test_rank_ic_matches_manual_spearman_with_ties() -> None:
    factor = {"A": 1.0, "B": 2.0, "C": 2.0, "D": 4.0}
    forward = {"A": 0.1, "B": 0.3, "C": 0.2, "D": 0.5}
    # ranks: f = [1, 2.5, 2.5, 4]; r = [1, 3, 2, 4]
    fr, rr = [1, 2.5, 2.5, 4], [1, 3, 2, 4]
    mf, mr = 2.5, 2.5
    cov = sum((a - mf) * (b - mr) for a, b in zip(fr, rr, strict=True))
    expected = cov / math.sqrt(sum((a - mf) ** 2 for a in fr) * sum((b - mr) ** 2 for b in rr))
    assert va.rank_ic(factor, forward) == pytest.approx(expected)
    assert va.rank_ic({"A": 1, "B": 2, "C": 3}, {"A": 3, "B": 2, "C": 1}) == pytest.approx(-1.0)
    assert va.rank_ic({"A": 1.0, "B": 1.0}, {"A": 1.0, "B": 2.0}) is None
    assert va.rank_ic({"A": 1.0}, {"A": 1.0}) is None
    assert va.rank_ic({"A": 1.0, "B": 2.0}, {"C": 1.0, "D": 2.0}) is None


def test_information_coefficients_skip_undefined() -> None:
    factor = {1: {"A": 1, "B": 2, "C": 3}, 2: {"A": 1, "B": 1, "C": 1}, 3: {"A": 3, "B": 2, "C": 1}}
    forward = {
        1: {"A": 1, "B": 2, "C": 3},
        2: {"A": 1, "B": 2, "C": 3},
        3: {"A": 1, "B": 2, "C": 3},
    }
    assert va.information_coefficients(factor, forward) == [
        (1, pytest.approx(1.0)),
        (3, pytest.approx(-1.0)),
    ]


def test_quantile_returns_monotone_factor() -> None:
    symbols = [f"S{i}" for i in range(10)]
    factor = {t: {s: float(i) for i, s in enumerate(symbols)} for t in (1, 2)}
    forward = {
        1: {s: i / 100 for i, s in enumerate(symbols)},
        2: {s: 3 * i / 100 for i, s in enumerate(symbols)},
    }
    result = va.quantile_returns(factor, forward, 5)
    # bucket k holds symbols 2k, 2k+1 -> mean (2k+0.5)/100 at t1, 3x at t2; averaged -> 2x
    assert result == pytest.approx([2 * (2 * k + 0.5) / 100 for k in range(5)])
    assert va.quantile_returns({1: {"A": 1.0}}, {1: {"A": 1.0}}, 5) == []
    with pytest.raises(ValueError, match="quantiles"):
        va.quantile_returns(factor, forward, 1)


def test_forward_returns_horizon_and_no_wraparound() -> None:
    prices = {"A": ([1, 2, 3, 4], [100.0, 110.0, 121.0, 100.0]), "B": ([2, 3], [10.0, 20.0])}
    out = va.forward_returns(prices, 2)
    assert out == {
        1: {"A": pytest.approx(0.21)},
        2: {"A": pytest.approx(100 / 110 - 1)},
    }
    assert va.forward_returns(prices, 1)[2]["B"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="horizon"):
        va.forward_returns(prices, 0)


def test_round_trips_and_turnover_apply_contract_multiplier() -> None:
    fills = [
        {"ts_ns": 1, "symbol": "F", "side": "buy", "quantity": 1, "price": 100, "multiplier": 50},
        {"ts_ns": 2, "symbol": "F", "side": "sell", "quantity": 1, "price": 110, "multiplier": 50},
    ]
    (trip,) = va.round_trips(fills)
    assert trip["pnl"] == pytest.approx(500.0) and trip["return"] == pytest.approx(0.1)
    assert va.turnover(fills, [100_000.0, 100_500.0]) == pytest.approx(10_500 / 100_250)
    with pytest.raises(ValueError, match="multiplier"):
        va.round_trips([{**fills[0], "multiplier": 0}])


def test_drawdown_accepts_ruined_tail_but_not_nonpositive_start() -> None:
    assert va.drawdown_series([100.0, 50.0, -10.0]) == pytest.approx([0.0, -0.5, -1.1])
    with pytest.raises(ValueError):
        va.drawdown_series([0.0, 1.0])
