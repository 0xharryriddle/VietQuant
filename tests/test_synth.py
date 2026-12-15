from __future__ import annotations

import json
import math
import random
from datetime import UTC, datetime

import pytest

from vietquant.synth import (
    PRESETS,
    block_bootstrap,
    cointegrated_pair,
    fit_garch,
    fit_gbm,
    fit_merton,
    fit_ou,
    garch_returns,
    gbm_paths,
    heston_paths,
    merton_paths,
    ou_paths,
    preset,
    regime_switching_returns,
    sample_scenario,
    stationary_bootstrap,
    to_market_data,
)


def mean(x):
    return sum(x) / len(x)


def var(x):
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1)


def acf(x, lag):
    m = mean(x)
    den = sum((v - m) ** 2 for v in x)
    return sum((x[i] - m) * (x[i + lag] - m) for i in range(len(x) - lag)) / den


def logret(path):
    return [math.log(b / a) for a, b in zip(path, path[1:], strict=False)]


def test_shapes_and_determinism():
    a = gbm_paths(100, 0.05, 0.2, 0.01, 10, 3, random.Random(1))
    b = gbm_paths(100, 0.05, 0.2, 0.01, 10, 3, random.Random(1))
    assert a == b and len(a) == 3 and all(len(p) == 11 and p[0] == 100 for p in a)
    assert a != gbm_paths(100, 0.05, 0.2, 0.01, 10, 3, random.Random(2))
    prices, variances = heston_paths(
        100, 0.04, 2, 0.04, 0.3, -0.7, 0.01, 0.01, 5, 2, random.Random(3)
    )
    assert len(prices[0]) == len(variances[0]) == 6
    rets, hs = garch_returns(0.1, 0.1, 0.8, 7, 2, random.Random(3))
    assert len(rets[0]) == len(hs[0]) == 7
    pa, pb = cointegrated_pair(20, random.Random(4))
    assert len(pa) == len(pb) == 21


def test_gbm_log_return_moments():
    paths = gbm_paths(100, 0.10, 0.30, 1 / 252, 252, 200, random.Random(5))
    r = [x for p in paths for x in logret(p)]
    assert mean(r) == pytest.approx((0.10 - 0.045) / 252, abs=4 * 0.3 / math.sqrt(252 * len(r)))
    assert var(r) == pytest.approx(0.09 / 252, rel=0.03)


def test_ou_stationary_moments_and_exact_discretisation():
    kappa, theta, sigma = 3.0, 1.5, 0.8
    # large dt: Euler would be badly biased, the exact scheme is not
    paths = ou_paths(theta, kappa, theta, sigma, 0.5, 5000, 4, random.Random(6))
    xs = [x for p in paths for x in p[10:]]
    assert mean(xs) == pytest.approx(theta, abs=0.03)
    assert var(xs) == pytest.approx(sigma**2 / (2 * kappa), rel=0.05)
    assert acf(paths[0][10:], 1) == pytest.approx(math.exp(-kappa * 0.5), abs=0.05)


def test_garch_unconditional_variance_and_clustering():
    omega, alpha, beta = 0.05, 0.10, 0.85
    rets, hs = garch_returns(omega, alpha, beta, 4000, 10, random.Random(7))
    flat = [x for p in rets for x in p]
    assert var(flat) == pytest.approx(omega / (1 - alpha - beta), rel=0.08)
    sq = [r * r for r in rets[0]]
    assert acf(sq, 1) > 0.1 and abs(acf(rets[0], 1)) < 0.1
    assert hs[0][0] == pytest.approx(omega / (1 - alpha - beta))
    # conditional variance recursion is honoured exactly
    assert hs[0][1] == pytest.approx(omega + alpha * rets[0][0] ** 2 + beta * hs[0][0])


def test_garch_student_t_unit_variance_and_fat_tails():
    rn, _ = garch_returns(0.2, 0.0, 0.0, 20000, 1, random.Random(8))
    rt, _ = garch_returns(0.2, 0.0, 0.0, 20000, 1, random.Random(8), dist="t", nu=5)
    assert var(rt[0]) == pytest.approx(0.2, rel=0.08)

    def kurt(x):
        m, v = mean(x), var(x)
        return mean([(a - m) ** 4 for a in x]) / v**2

    assert kurt(rt[0]) > kurt(rn[0]) + 1.0


def test_heston_forward_martingale_and_variance_mean_reversion():
    s0, r, T, n = 100.0, 0.05, 1.0, 50
    prices, variances = heston_paths(
        s0, 0.09, 2.0, 0.04, 0.5, -0.7, r, T / n, n, 3000, random.Random(9)
    )
    terminal = [p[-1] for p in prices]
    se = math.sqrt(var(terminal) / len(terminal))
    assert mean(terminal) == pytest.approx(s0 * math.exp(r * T), abs=4 * se)
    # E[v_T] = theta + (v0 - theta) e^{-kappa T}
    expected_v = 0.04 + 0.05 * math.exp(-2.0)
    vt = [v[-1] for v in variances]
    assert mean(vt) == pytest.approx(expected_v, abs=4 * math.sqrt(var(vt) / len(vt)) + 2e-3)


def test_heston_full_truncation_handles_feller_violation():
    prices, variances = heston_paths(
        100, 0.01, 0.5, 0.01, 1.5, -0.5, 0.0, 0.01, 200, 20, random.Random(10)
    )
    assert any(v < 0 for p in variances for v in p)  # raw variance may dip below 0 ...
    assert all(math.isfinite(x) and x > 0 for p in prices for x in p)  # ... prices stay valid


def test_merton_compensated_mean_and_jump_frequency():
    s0, mu, T, n = 100.0, 0.08, 1.0, 20
    args = (s0, mu, 0.15, 6.0, -0.10, 0.05, T / n, n, 6000, random.Random(11))
    terminal = [p[-1] for p in merton_paths(*args)]
    se = math.sqrt(var(terminal) / len(terminal))
    assert mean(terminal) == pytest.approx(s0 * math.exp(mu * T), abs=4 * se)
    # jump frequency: with no diffusion every non-zero step is a jump
    paths = merton_paths(100, 0.0, 0.0, 12.0, -0.1, 0.0, 1 / 252, 252, 200, random.Random(12))
    # drift compensation makes each non-jump step slightly positive; jumps are ~ -0.1
    jumps = sum(1 for p in paths for r in logret(p) if r < -0.05)
    assert jumps / (200 * 252 / 252) == pytest.approx(12.0, rel=0.06)


def test_regime_durations_and_stationary_mix():
    p00, p11 = 0.97, 0.90
    trans = [[p00, 1 - p00], [1 - p11, p11]]
    rets, states = regime_switching_returns(
        [0.001, -0.002], [0.01, 0.03], trans, 40000, 1, random.Random(13)
    )
    s = states[0]
    runs = {0: [], 1: []}
    cur, length = s[0], 1
    for a in s[1:]:
        if a == cur:
            length += 1
        else:
            runs[cur].append(length)
            cur, length = a, 1
    assert mean(runs[0]) == pytest.approx(1 / (1 - p00), rel=0.1)
    assert mean(runs[1]) == pytest.approx(1 / (1 - p11), rel=0.1)
    frac1 = sum(s) / len(s)
    assert frac1 == pytest.approx((1 - p00) / ((1 - p00) + (1 - p11)), abs=0.04)
    hi = [r for r, st in zip(rets[0], s, strict=True) if st == 1]
    assert math.sqrt(var(hi)) == pytest.approx(0.03, rel=0.07)


def test_cointegrated_pair_spread_stationary_while_levels_wander():
    pa, pb = cointegrated_pair(4000, random.Random(14), beta=1.5, kappa=0.05, p0=50.0)
    spread = [
        math.log(a) - 1.5 * math.log(b) - (1 - 1.5) * math.log(50.0)
        for a, b in zip(pa, pb, strict=True)
    ]
    assert abs(mean(spread)) < 0.03
    assert acf(spread, 1) == pytest.approx(math.exp(-0.05), abs=0.04)
    lb = [math.log(x) for x in pb]
    assert max(lb) - min(lb) > 0.3  # common trend wanders
    assert fit_ou(spread).kappa == pytest.approx(0.05, abs=0.03)


@pytest.mark.parametrize(
    "call",
    [
        lambda r: gbm_paths(-1, 0, 0.2, 0.01, 5, 1, r),
        lambda r: gbm_paths(100, 0, 0.2, 0.0, 5, 1, r),
        lambda r: gbm_paths(100, 0, 0.2, 0.01, 0, 1, r),
        lambda r: gbm_paths(100, 0, -0.2, 0.01, 5, 1, r),
        lambda r: heston_paths(100, 0.04, 2, 0.04, 0.3, 1.5, 0, 0.01, 5, 1, r),
        lambda r: ou_paths(0, 0.0, 0, 1, 0.1, 5, 1, r),
        lambda r: garch_returns(0.1, 0.5, 0.5, 5, 1, r),
        lambda r: garch_returns(0.1, 0.1, 0.5, 5, 1, r, dist="t", nu=2.0),
        lambda r: garch_returns(0.1, 0.1, 0.5, 5, 1, r, dist="laplace"),
        lambda r: regime_switching_returns([0, 0], [1, 1], [[0.5, 0.6], [0.5, 0.5]], 5, 1, r),
        lambda r: regime_switching_returns([0, 0], [1], [[1, 0], [0, 1]], 5, 1, r),
        lambda r: merton_paths(100, 0, 0.2, -1, 0, 0.1, 0.01, 5, 1, r),
        lambda r: cointegrated_pair(10, r, kappa=0.0),
        lambda r: block_bootstrap([1.0], 1, 5, 1, r),
        lambda r: block_bootstrap([1.0, 2.0], 3, 5, 1, r),
        lambda r: stationary_bootstrap([1.0, 2.0], 0.5, 5, 1, r),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call(random.Random(0))


# ---------------------------------------------------------------- bootstrap


def test_block_bootstrap_preserves_mean_and_within_block_dependence():
    rng = random.Random(15)
    ar, x = [], 0.0
    for _ in range(3000):
        x = 0.7 * x + rng.gauss(0, 1)
        ar.append(x)
    ar = [v + 0.5 for v in ar]
    out = block_bootstrap(ar, 20, 3000, 30, random.Random(16))
    assert all(len(p) == 3000 for p in out)
    assert mean([mean(p) for p in out]) == pytest.approx(mean(ar), abs=0.15)
    block_acf = mean([acf(p, 1) for p in out])
    iid = block_bootstrap(ar, 1, 3000, 30, random.Random(16))
    iid_acf = mean([acf(p, 1) for p in iid])
    assert block_acf == pytest.approx(acf(ar, 1), abs=0.08)  # ~0.7 minus block-edge dilution
    assert abs(iid_acf) < 0.06 < block_acf
    sb = stationary_bootstrap(ar, 20, 3000, 30, random.Random(17))
    assert mean([acf(p, 1) for p in sb]) == pytest.approx(acf(ar, 1), abs=0.08)
    assert set(v for p in out for v in p) <= set(ar)


def test_block_bootstrap_modes_and_determinism():
    data = [float(i) for i in range(10)]
    a = block_bootstrap(data, 4, 25, 2, random.Random(1))
    assert a == block_bootstrap(data, 4, 25, 2, random.Random(1))
    # moving-block never wraps: within a block consecutive values differ by exactly 1
    mb = block_bootstrap(data, 4, 24, 5, random.Random(2), circular=False)
    for p in mb:
        for i in range(0, 24, 4):
            assert [p[i + j] - p[i] for j in range(4)] == [0, 1, 2, 3]
    # circular wraps: some block must cross the end (9 -> 0)
    cb = block_bootstrap(data, 4, 400, 1, random.Random(3))[0]
    assert any(cb[i] == 9.0 and cb[i + 1] == 0.0 for i in range(len(cb) - 1))


# ---------------------------------------------------------------- calibration


def test_fit_gbm_recovers_parameters():
    path = gbm_paths(100, 0.12, 0.25, 1 / 252, 20000, 1, random.Random(18))[0]
    fit = fit_gbm(path)
    assert fit.sigma == pytest.approx(0.25, rel=0.02)
    assert fit.mu == pytest.approx(0.12, abs=0.25 * math.sqrt(252 / 20000) * 3)
    sim = fit.simulate(100, 5, 2, random.Random(0))
    assert len(sim) == 2 and len(sim[0]) == 6
    assert fit_gbm(logret(path), kind="returns").sigma == pytest.approx(fit.sigma)


def test_fit_ou_recovers_parameters():
    x = ou_paths(0.0, 4.0, 2.0, 0.5, 1 / 52, 6000, 1, random.Random(19))[0]
    fit = fit_ou(x, dt=1 / 52)
    assert fit.kappa == pytest.approx(4.0, rel=0.3)
    assert fit.theta == pytest.approx(2.0, abs=0.1)
    assert fit.sigma == pytest.approx(0.5, rel=0.05)
    assert fit.half_life == pytest.approx(math.log(2) / fit.kappa)
    with pytest.raises(ValueError, match="mean reversion"):
        fit_ou([float(i) + random.Random(i).random() for i in range(100)])


def test_fit_garch_recovers_parameters():
    rets, _ = garch_returns(2e-6, 0.08, 0.90, 6000, 1, random.Random(20))
    fit = fit_garch(rets[0])
    assert fit.alpha == pytest.approx(0.08, abs=0.03)
    assert fit.beta == pytest.approx(0.90, abs=0.04)
    assert fit.alpha + fit.beta == pytest.approx(0.98, abs=0.02)
    assert fit.unconditional_variance == pytest.approx(1e-4, rel=0.3)
    assert math.isfinite(fit.loglik)
    # fitted model beats i.i.d. normal likelihood on clustered data
    r = rets[0]
    m, v = mean(r), sum((x - mean(r)) ** 2 for x in r) / len(r)
    iid_ll = -0.5 * len(r) * (math.log(2 * math.pi * v) + 1)
    assert fit.loglik > iid_ll + 50
    assert len(fit.simulate(10, 2, random.Random(1))[0]) == 10 and m is not None


def test_fit_merton_recovers_jump_parameters():
    dt = 1 / 252
    true = dict(mu=0.08, sigma=0.15, jump_intensity=25.0, jump_mean=-0.04, jump_std=0.03)
    path = merton_paths(100, *true.values(), dt, 20000, 1, random.Random(21))[0]
    fit = fit_merton(path, dt)
    assert fit.sigma == pytest.approx(0.15, rel=0.1)
    assert fit.jump_intensity == pytest.approx(25.0, rel=0.35)
    assert fit.jump_mean == pytest.approx(-0.04, abs=0.015)
    assert fit.jump_std == pytest.approx(0.03, abs=0.015)
    assert math.isfinite(fit.loglik)
    assert len(fit.simulate(100, 4, 1, random.Random(0))[0]) == 5


def test_calibrate_from_market_data():
    path = gbm_paths(100, 0.1, 0.2, 1 / 252, 400, 1, random.Random(22))[0]
    md = to_market_data(path, ["AAA"], datetime(2020, 1, 1, tzinfo=UTC))
    fit = fit_gbm(md, symbol="AAA")
    assert 0.15 < fit.sigma < 0.26
    with pytest.raises(ValueError, match="symbol"):
        fit_gbm(md)


# ---------------------------------------------------------------- scenarios


def test_sample_scenario_randomisation_is_seeded_and_json_ready():
    spec = {
        "model": "gbm", "n_steps": 50, "dt": 1 / 252, "params": {"mu": 0.05},
        "randomize": {"sigma": [0.1, 0.4]},
    }  # fmt: skip
    a = sample_scenario(spec, random.Random(1))
    assert a.to_dict() == sample_scenario(spec, random.Random(1)).to_dict()
    sigmas = {sample_scenario(spec, random.Random(s)).params["sigma"] for s in range(20)}
    assert len(sigmas) == 20 and all(0.1 <= s <= 0.4 for s in sigmas)
    json.dumps(a.to_dict())
    paths = a.simulate(random.Random(2), n_paths=3)
    assert len(paths) == 3 and len(paths[0]) == 51


def test_scenario_rules_and_validation():
    spec = {
        "model": "gbm", "n_steps": 5,
        "randomize": {"mu": {"choice": [0.1, 0.2]}, "sigma": {"loguniform": [0.1, 0.4]}},
    }  # fmt: skip
    s = sample_scenario(spec, random.Random(3))
    assert s.params["mu"] in (0.1, 0.2) and 0.1 <= s.params["sigma"] <= 0.4
    bad = [
        {"model": "gbm", "n_steps": 5, "params": {"mu": 0}},  # missing sigma
        {"model": "nope", "n_steps": 5},
        {"model": "gbm", "n_steps": 0, "params": {"mu": 0, "sigma": 1}},
        {"model": "gbm", "n_steps": 5, "params": {"mu": 0, "sigma": 1, "bogus": 1}},
        {"model": "gbm", "n_steps": 5, "params": {"mu": 0, "sigma": 1}, "typo": 1},
        {"model": "gbm", "n_steps": 5, "params": {"mu": 0}, "randomize": {"sigma": [0.5, 0.1]}},
        {
            "model": "gbm",
            "n_steps": 5,
            "params": {"mu": 0},
            "randomize": {"sigma": {"loguniform": [0, 1]}},
        },
    ]
    for b in bad:
        with pytest.raises(ValueError):
            sample_scenario(b, random.Random(0))


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_presets_simulate(name):
    sc = sample_scenario(preset(name), random.Random(4))
    paths = sc.simulate(random.Random(5), n_paths=2)
    assert len(paths) == 2 and all(len(p) == sc.n_steps + 1 for p in paths)
    assert all(x > 0 for p in paths for x in p)
    json.dumps(sc.to_dict())


def test_preset_semantics():
    assert preset("liquidity_drought")["cost_multiplier"] > 1
    crash = sample_scenario(preset("crash"), random.Random(6)).simulate(random.Random(7), 100)
    calm = sample_scenario(preset("trend"), random.Random(6)).simulate(random.Random(7), 100)
    worst = lambda ps: min(min(logret(p)) for p in ps)  # noqa: E731
    assert worst(crash) < worst(calm)
    mr = sample_scenario(preset("mean_reverting", n_steps=2000), random.Random(1)).simulate(
        random.Random(2)
    )[0]
    assert acf(logret(mr)[:0] or [math.log(x) for x in mr], 1) < 0.95
    assert preset("trend", params={"mu": 1.0})["params"]["mu"] == 1.0
    assert PRESETS["trend"]["params"]["mu"] == 0.6  # presets not mutated
    with pytest.raises(ValueError):
        preset("nope")
    pair = sample_scenario({"model": "cointegrated", "n_steps": 30}, random.Random(1))
    assert len(pair.simulate(random.Random(1), n_paths=2)) == 4


# ---------------------------------------------------------------- MarketData


def test_to_market_data_ohlc_consistency_and_causality():
    paths = gbm_paths(50, 0.1, 0.3, 1 / 252, 300, 3, random.Random(23))
    md = to_market_data(paths, ["A", "B", "C"], datetime(2021, 1, 4, tzinfo=UTC))
    assert md.symbols == ("A", "B", "C") and len(md.timeline) == 301
    for sym, path in zip(md.symbols, paths, strict=True):
        ts, closes = md.series(sym, "close")
        _, opens = md.series(sym, "open")
        _, highs = md.series(sym, "high")
        _, lows = md.series(sym, "low")
        _, vols = md.series(sym, "volume")
        for o, h, lo, c, v in zip(opens, highs, lows, closes, vols, strict=True):
            assert lo <= min(o, c) and max(o, c) <= h and v >= 1
        assert [float(c) for c in closes] == pytest.approx(path, abs=0.0051)
        # open follows the previous close (gap noise small): within ~3% in this setup
        gaps = [abs(float(o) / float(pc) - 1) for o, pc in zip(opens[1:], closes[:-1], strict=True)]
        assert max(gaps) < 0.05
        assert all(b > a for a, b in zip(ts, ts[1:], strict=False))


def test_to_market_data_returns_kind_zero_gap_and_volume():
    rets = [0.01, -0.02, 0.005, 0.0, 0.01]
    md = to_market_data(
        rets, ["X"], datetime(2021, 1, 4, tzinfo=UTC), kind="returns", s0=100.0, gap_noise=0.0
    )
    _, closes = md.series("X", "close")
    _, opens = md.series("X", "open")
    assert float(closes[1]) == pytest.approx(100 * math.exp(0.01), abs=0.006)
    assert opens[1:] == closes[:-1]  # zero gap noise: open == previous close
    lo = to_market_data(
        rets, ["X"], datetime(2021, 1, 4, tzinfo=UTC), kind="returns", volume_multiplier=0.1
    )
    hi = to_market_data(rets, ["X"], datetime(2021, 1, 4, tzinfo=UTC), kind="returns")
    assert sum(lo.series("X", "volume")[1]) < sum(hi.series("X", "volume")[1])
    again = to_market_data(rets, ["X"], datetime(2021, 1, 4, tzinfo=UTC), kind="returns")
    assert hi.series("X", "open") == again.series("X", "open")


def test_to_market_data_validation():
    t0 = datetime(2021, 1, 4, tzinfo=UTC)
    with pytest.raises(ValueError, match="timezone"):
        to_market_data([100.0, 101.0], ["A"], datetime(2021, 1, 4))
    with pytest.raises(ValueError, match="symbols"):
        to_market_data([100.0, 101.0], ["A", "A"], t0)
    with pytest.raises(ValueError, match="series"):
        to_market_data([[100.0, 101.0]], ["A", "B"], t0)
    with pytest.raises(ValueError, match="positive"):
        to_market_data([100.0, -1.0], ["A"], t0)
    with pytest.raises(ValueError, match="kind"):
        to_market_data([100.0, 101.0], ["A"], t0, kind="x")


def test_market_data_feeds_trading_and_portfolio_envs():
    from vietquant.rl import check_env
    from vietquant.rl.portfolio import PortfolioEnv
    from vietquant.rl.trading import TradingEnv

    paths = gbm_paths(100, 0.1, 0.2, 1 / 252, 150, 2, random.Random(24))
    md = to_market_data(paths, ["S1", "S2"], datetime(2021, 1, 4, tzinfo=UTC))
    check_env(TradingEnv(md, "S1", episode_length=40), seed=1, steps=60)
    check_env(PortfolioEnv(md, ["S1", "S2"], episode_length=40), seed=1, steps=60)


def test_synth_fit_garch_is_the_stats_fitter():
    from vietquant.stats import fit_garch as stats_fit

    rets, _ = garch_returns(2e-6, 0.08, 0.90, 1500, 1, random.Random(5))
    fit = fit_garch(rets[0])
    ref = stats_fit(rets[0], mean=True, dist="normal")
    assert (fit.omega, fit.alpha, fit.beta, fit.mu, fit.loglik) == (
        ref.omega, ref.alpha, ref.beta, ref.mu, ref.loglik
    )  # fmt: skip
    assert fit.converged == ref.converged
    flat_mean = fit_garch(rets[0], demean=False)
    assert flat_mean.mu == 0.0
