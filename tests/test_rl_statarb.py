"""Factor residuals, OU s-scores and the StatArb-v0 environment."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.portfolio.statarb import (
    _composition,
    ou_signals,
    pca_residuals,
    residual_signals,
)
from vietquant.rl.core import check_env
from vietquant.rl.registry import make
from vietquant.rl.statarb import StatArbEnv, baseline_policies
from vietquant.synth import factor_residual_returns, to_market_data


def returns(n_steps: int = 300, n_assets: int = 6, seed: int = 1) -> list[list[float]]:
    return factor_residual_returns(n_assets, n_steps, random.Random(seed), n_factors=2)


def test_removing_window_factors_lowers_every_assets_variance() -> None:
    rows = returns(120)
    window = rows[:100]
    comp = _composition(window, 2)
    resid = [[sum(p * x for p, x in zip(row, r, strict=True)) for row in comp] for r in window]
    for i in range(6):
        raw = [r[i] for r in window]
        res = [r[i] for r in resid]
        mean_raw, mean_res = sum(raw) / 100, sum(res) / 100
        assert sum((v - mean_res) ** 2 for v in res) < sum((v - mean_raw) ** 2 for v in raw)


def test_residuals_are_out_of_sample_and_identity_without_factors() -> None:
    rows = returns(200)
    resid, comps = pca_residuals(rows, n_factors=2, window=60, refit_every=1)
    assert resid[59] is None and comps[58] is None and comps[59] is not None
    assert resid[60] is not None
    changed = [list(r) for r in rows]
    for r in changed[150:]:
        r[0] += 0.5
    resid2, comps2 = pca_residuals(changed, n_factors=2, window=60, refit_every=1)
    assert resid2[:150] == resid[:150] and comps2[:150] == comps[:150]
    plain, _ = pca_residuals(rows, n_factors=0, window=60)
    assert plain[100] == pytest.approx(rows[100])


def test_ou_signal_recovers_the_half_life_and_sign() -> None:
    rng = random.Random(3)
    b, x, path = 0.9, 0.0, []
    for _ in range(4000):
        x = b * x + rng.gauss(0.0, 1.0)
        path.append(x)
    s, half = ou_signals(path)
    assert half == pytest.approx(-math.log(2) / math.log(b), rel=0.1)
    assert (s > 0) == (path[-1] > 0)
    assert ou_signals([1.0, 2.0, 3.0, 4.0, 5.0]) == (0.0, math.inf)  # trending: b >= 1
    with pytest.raises(ValueError, match="lookback"):
        residual_signals([[0.0]], lookback=2)


def test_rewards_sum_to_the_net_return_and_costs_follow_turnover() -> None:
    env = StatArbEnv(seed=2, episode_length=40, commission_bps=3.0, slippage_bps=1.0)
    rng = random.Random(0)
    obs, info = env.reset(seed=5)
    total, done = 0.0, False
    while not done:
        action = [rng.uniform(-1, 1) for _ in env.symbols]
        obs, reward, done, _, info = env.step(action)
        total += reward
        assert info["cost"] == pytest.approx(info["turnover"] * 4.0 / 1e4)
    assert total == pytest.approx(info["equity"] - 1.0)
    assert info["gross_exposure"] == pytest.approx(0.0)  # liquidated at the end


def test_ou_baseline_earns_on_mean_reverting_residuals() -> None:
    env = make("vietquant/StatArb-v0")
    policies = baseline_policies(env)
    totals = {name: [] for name in policies}
    for name, policy in policies.items():
        for seed in range(4):
            obs, info = env.reset(seed=seed)
            done, total = False, 0.0
            while not done:
                obs, reward, done, _, info = env.step(policy(obs, info))
                total += reward
            totals[name].append(total)
    assert totals["flat"] == [0.0] * 4
    assert sum(totals["ou_threshold"]) > 0 and sum(totals["contrarian"]) > 0


def test_market_data_split_and_validation() -> None:
    rows = returns(400, n_assets=5, seed=4)
    paths = [[100.0] for _ in range(5)]
    for r in rows:
        for i, v in enumerate(r):
            paths[i].append(paths[i][-1] * (1.0 + v))
    start = datetime(2020, 1, 1, tzinfo=UTC)
    data = to_market_data(paths, [f"S{i}" for i in range(5)], start, rng=random.Random(1))
    env = StatArbEnv(data, pca_window=60, lookback=20, n_factors=1)
    assert env.uses_fixed_data and len(env.symbols) == 5
    check_env(env, steps=30)
    cut = (start + timedelta(days=250)).isoformat()
    train, test = env.split(end=cut), env.split(start=cut)
    obs, _ = test.reset(seed=1)
    assert len(obs) == 3 * 5 + 1
    train.reset(seed=1)
    with pytest.raises(ValueError, match="action"):
        train.step([0.0])
    with pytest.raises(ValueError, match="n_factors"):
        StatArbEnv(data, symbols=["S0", "S1"], n_factors=2, pca_window=60, lookback=20)
    with pytest.raises(ValueError, match="split needs data"):
        StatArbEnv().split(end=cut)
