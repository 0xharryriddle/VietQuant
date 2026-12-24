"""Sharpe inference under autocorrelation, Jensen's alpha, constant-series Sharpe and the cash-rate
disclosures of the lab summary.  Expected numbers are written out from the formulas."""

from __future__ import annotations

import math
import random
from statistics import NormalDist

import pytest

from vietquant import analytics as va
from vietquant import lab

N = NormalDist()


def _iid_psr(sr: float, benchmark: float, n: int, skew: float, kurt: float) -> float:
    """The Bailey & López de Prado PSR, written out as the library computed it before ``rho``."""
    variance = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    return N.cdf((sr - benchmark) * math.sqrt(n - 1) / math.sqrt(variance))


# ------------------------------------------------------------------ PSR, DSR, MinTRL


@pytest.mark.parametrize(
    ("sr", "benchmark", "n", "skew", "kurt"),
    [(0.11, 0.0, 252, 0.0, 3.0), (0.08, 0.02, 500, -0.7, 6.5), (-0.03, -0.05, 120, 0.4, 2.2)],
)
def test_rho_zero_reproduces_the_iid_psr_bit_for_bit(sr, benchmark, n, skew, kurt) -> None:
    assert va.probabilistic_sharpe_ratio(sr, benchmark, n, skew, kurt) == _iid_psr(
        sr, benchmark, n, skew, kurt
    )
    assert va.probabilistic_sharpe_ratio(sr, benchmark, n, skew, kurt, rho=0.0) == _iid_psr(
        sr, benchmark, n, skew, kurt
    )


def test_published_deflated_sharpe_examples() -> None:
    # Bailey & López de Prado (2014): annual Sharpe 2.5 over 5 years of 250 daily returns,
    # skewness -3, kurtosis 10, annual variance of the trials' Sharpe ratios 0.5
    sr, variance = 2.5 / math.sqrt(250), 0.5 / 250
    assert va.deflated_sharpe_ratio(sr, 1250, -3.0, 10.0, 100, variance) == pytest.approx(
        0.9004, abs=5e-5
    )
    assert va.deflated_sharpe_ratio(sr, 1250, -3.0, 10.0, 46, variance) == pytest.approx(
        0.9505, abs=5e-5
    )


def test_ar1_variance_lowers_the_psr_and_lengthens_the_track_record() -> None:
    # normal returns, per-period Sharpe 0.11 over 252 periods, lag-1 autocorrelation 0.3:
    # variance (1.3/0.7) + (1.09/0.91) * 0.5 * 0.11**2 = 1.864390 instead of 1.006050
    sr, rho = 0.11, 0.3
    ar_var = (1 + rho) / (1 - rho) + (1 + rho**2) / (1 - rho**2) * 0.5 * sr * sr
    assert ar_var == pytest.approx(1.864390, abs=1e-6)
    expected = N.cdf(sr * math.sqrt(251) / math.sqrt(ar_var))
    assert va.probabilistic_sharpe_ratio(sr, 0.0, 252, 0.0, 3.0, rho=rho) == pytest.approx(
        expected, rel=1e-12
    )
    assert round(va.probabilistic_sharpe_ratio(sr, 0.0, 252, 0.0, 3.0), 3) == 0.959
    assert round(expected, 3) == 0.899
    # MinTRL 1 + variance * (z_0.95 / sr)^2: 1 + 1.00605 * 223.60 -> 226 and
    # 1 + 1.86439 * 223.60 -> 418
    assert va.min_track_record_length(sr) == 226
    assert va.min_track_record_length(sr, rho=rho) == 418
    # the DSR carries the same variance
    sr0 = va.expected_max_sharpe(10, 0.001)
    assert va.deflated_sharpe_ratio(sr, 252, 0.0, 3.0, 10, 0.001, rho=rho) == pytest.approx(
        N.cdf((sr - sr0) * math.sqrt(251) / math.sqrt(ar_var)), rel=1e-12
    )


def test_rho_must_lie_strictly_between_minus_one_and_one() -> None:
    for bad in (1.0, -1.0, 1.5):
        with pytest.raises(ValueError, match="rho"):
            va.probabilistic_sharpe_ratio(0.1, 0.0, 100, 0.0, 3.0, rho=bad)
        with pytest.raises(ValueError, match="rho"):
            va.min_track_record_length(0.1, rho=bad)


def test_psr_with_rho_holds_its_size_on_ar1_noise() -> None:
    # 2000 zero-mean AR(1) series with coefficient 0.3, 252 periods each: the i.i.d. PSR calls
    # about 12% of them significant at 0.95; with rho = 0.3 the rate is back near 5%.
    rng = random.Random(11)
    plain = adjusted = 0
    reps = 2000
    for _ in range(reps):
        x, r = 0.0, []
        for t in range(282):
            x = 0.3 * x + rng.gauss(0.0, 0.01)
            if t >= 30:
                r.append(x)
        plain += va.psr(r) >= 0.95
        adjusted += va.psr(r, rho=0.3) >= 0.95
    assert 0.09 < plain / reps < 0.16
    assert 0.03 < adjusted / reps < 0.07


# ------------------------------------------------------------------ alpha


def test_alpha_is_jensens_alpha_when_a_risk_free_rate_is_given() -> None:
    # r = 1 bp + 0.5 b each day.  On raw returns alpha is 0.0001 * 252 = 2.52%.  In excess of a
    # 5% rate: r - rf = (0.0001 - 0.5 * rf) + 0.5 (b - rf), so alpha is 2.52% - 0.5 * 5% = 0.02%.
    rng = random.Random(4)
    bench = [rng.gauss(0.0004, 0.01) for _ in range(300)]
    strat = [0.0001 + 0.5 * b for b in bench]
    beta, raw = va.beta_alpha(strat, bench, 252)
    assert beta == pytest.approx(0.5, abs=1e-12) and raw == pytest.approx(0.0252, abs=1e-12)
    beta, jensen = va.beta_alpha(strat, bench, 252, risk_free=0.05)
    assert beta == pytest.approx(0.5, abs=1e-12) and jensen == pytest.approx(0.0002, abs=1e-12)
    equity, bench_equity = va.equity_from_returns(strat), va.equity_from_returns(bench)
    stamps = list(range(len(equity)))
    summary = va.performance_summary(stamps, equity, bench_equity, risk_free=0.05)
    assert summary["alpha"] == pytest.approx(0.0002, abs=1e-12)
    rates = [0.05 / 252] * len(strat)  # the same rate as a per-period series
    assert va.beta_alpha(strat, bench, 252, risk_free=rates)[1] == pytest.approx(0.0002, abs=1e-12)


# ------------------------------------------------------------------ constant series


def _cash_at_five_percent() -> list[float]:
    """1,000,000.00 earning 5% a year, credited daily and rounded to the cent."""
    equity = [1_000_000.0]
    for _ in range(250):
        equity.append(equity[-1] + round(equity[-1] * 0.05 / 365, 2))
    return equity


def test_a_practically_constant_series_has_no_sharpe_ratio() -> None:
    returns = va.simple_returns(_cash_at_five_percent())
    mean = math.fsum(returns) / len(returns)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
    assert 0 < std < 1e-4 * mean  # cent rounding is the only noise: a Sharpe of about 10^5
    assert va.sharpe_ratio(returns) is None
    assert va.psr(returns) is None
    assert va.annualized_volatility(returns) == pytest.approx(std * math.sqrt(252))
    # a real strategy is far from the rule: std 1% against a mean of 0.05% stays defined
    noisy = [0.0005 + 0.01 * (-1) ** k for k in range(250)]
    assert va.sharpe_ratio(noisy) is not None


def test_the_fast_grid_applies_the_same_constant_series_rule() -> None:
    np = pytest.importorskip("numpy")
    from vietquant.fast.grid import _metrics

    equity = np.array([_cash_at_five_percent(), va.equity_from_returns([0.01, -0.005] * 125)])
    out = _metrics(equity * 1.0, np.zeros((2, equity.shape[1] - 1)), 252)
    assert math.isnan(out["sharpe"][0]) and math.isnan(out["_sr"][0])
    assert out["volatility"][0] > 0
    returns = va.simple_returns(list(equity[1]))
    assert out["sharpe"][1] == pytest.approx(va.sharpe_ratio(returns), rel=1e-9)


# ------------------------------------------------------------------ cash interest in the lab


def _cash_run(**analysis: float) -> lab.BacktestRun:
    spec = {
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 3}},
        "strategy": {"name": "buy_and_hold", "params": {"gross": 0.01}},
        "financing": {"cash_apr": "0.05"},
    }
    if analysis:
        spec["analysis"] = analysis
    return lab.run_backtest_config(spec)


def _idle_fix(run: lab.BacktestRun) -> str:
    return next(
        f["fix"] for f in run.summary["diagnostics"]["findings"] if f["id"] == "idle_capital"
    )


def test_cash_interest_without_a_risk_free_rate_is_warned_about() -> None:
    plain = _cash_run()
    assert any("no risk-free rate" in w for w in plain.summary["warnings"])
    assert _idle_fix(plain).startswith("Idle cash earns only the financing cash rate")
    hurdle = _cash_run(risk_free=0.05)
    assert not any("no risk-free rate" in w for w in hurdle.summary["warnings"])


def test_idle_cash_without_interest_earns_nothing() -> None:
    run = lab.run_backtest_config(
        {
            "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 3}},
            "strategy": {"name": "buy_and_hold", "params": {"gross": 0.01}},
        }
    )
    assert _idle_fix(run).startswith("Cash earns nothing here")
    assert not any("no risk-free rate" in w for w in run.summary["warnings"])
