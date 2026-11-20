from __future__ import annotations

import math
import random
import statistics
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar
from vietquant.data.bars import MarketData
from vietquant.rl.agents import QLearningAgent
from vietquant.rl.core import check_env
from vietquant.rl.evaluate import compare_policies, evaluate_policy
from vietquant.rl.pairs import (
    PairsTradingEnv,
    baseline_policies,
    erfi,
    half_life_ar1,
    kalman_hedge,
    ou_threshold,
    rolling_ols_hedge,
)
from vietquant.rl.registry import list_envs
from vietquant.rl.registry import make as registry_make
from vietquant.synth import cointegrated_pair

PAIR = {"beta": 1.3, "kappa": 0.1, "sigma_spread": 0.02}


def build(**config) -> PairsTradingEnv:
    config = {**PAIR, **config}
    if "vietquant/PairsTrading-v0" in list_envs():
        env = registry_make("vietquant/PairsTrading-v0", config)
    else:
        env = PairsTradingEnv.from_config(config)
    assert isinstance(env, PairsTradingEnv)
    return env


def market(prices_a, prices_b) -> MarketData:
    bars = []
    for symbol, prices in (("AAA", prices_a), ("BBB", prices_b)):
        for i, price in enumerate(prices):
            p = Decimal(repr(price))
            bars.append(Bar(symbol, (i + 1) * NS_PER_DAY, p, p, p, p, Decimal(1000)))
    return MarketData.from_bars(bars)


def play(env, policy, seed):
    observation, info = env.reset(seed=seed)
    infos, rewards, done = [info], [], False
    while not done:
        observation, reward, done, truncated, info = env.step(policy(observation, info))
        assert not truncated
        infos.append(info)
        rewards.append(reward)
    return rewards, infos


# --------------------------------------------------------------------------- contract
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"hedge": "rolling_ols"},
        {"hedge": "fixed", "fixed_hedge": 1.3},
        {"actions": "continuous", "rehedge": True},
        {"episode_length": 80, "zscore_window": 20, "warmup": 30},
    ],
)
def test_check_env(config):
    check_env(build(**config), steps=400)


def test_check_env_with_market_data():
    a, b = cointegrated_pair(400, random.Random(3), beta=1.2, kappa=0.1, sigma_spread=0.02)
    env = PairsTradingEnv(market(a, b), ["AAA", "BBB"], episode_length=150)
    check_env(env, steps=300)
    assert env.describe()["action"]["names"] == ["short_spread", "flat", "long_spread"]
    assert env.symbols == ("AAA", "BBB")


@pytest.mark.parametrize(
    "config",
    [
        {"bogus": 1},
        {"hedge": "magic"},
        {"actions": "nope"},
        {"commission_bps": -1},
        {"warmup": 10},  # below the z-score window
        {"hedge": "rolling_ols", "hedge_window": 100, "warmup": 60},
        {"symbols": ["A", "B"]},
        {"kappa": 0},
    ],
)
def test_config_validation(config):
    with pytest.raises(ValueError):
        PairsTradingEnv.from_config(config)


# --------------------------------------------------------------------------- accounting
def test_reward_is_net_pnl_and_identity_holds():
    env = build(commission_bps=10.0, slippage_bps=5.0, rehedge=True, episode_length=120)
    rng = random.Random(0)
    observation, info = env.reset(seed=4)
    rewards, infos = [], [info]
    done = False
    while not done:
        observation, reward, done, _, info = env.step(rng.randrange(3))
        rewards.append(reward)
        infos.append(info)
    assert info["position"] == 0.0 and info["shares_a"] == 0.0  # liquidated at the end
    total_cost = sum(i["cost"] for i in infos[1:])
    total_gross = sum(i["gross_pnl"] for i in infos[1:])
    assert sum(rewards) == pytest.approx(total_gross - total_cost)
    assert info["equity"] == pytest.approx(1.0 + total_gross - total_cost)
    for r, i in zip(rewards, infos[1:], strict=True):
        assert r == pytest.approx(i["gross_pnl"] - i["cost"])
        assert i["cost"] == pytest.approx(i["commission"] + i["slippage"])
    assert total_cost > 0


def test_costs_hit_both_legs_and_fills_are_next_bar():
    env = build(commission_bps=10.0, slippage_bps=0.0, hedge="fixed", fixed_hedge=1.3)
    env.reset(seed=1)
    t = env.warmup
    pa, pb = env._a[t + 1], env._b[t + 1]  # the fill price is the *next* bar's close
    _, reward, _, _, info = env.step(2)  # long spread
    assert info["shares_a"] == pytest.approx(1.0 / pa)
    assert info["shares_b"] == pytest.approx(-1.3 / pb)
    assert info["commission"] == pytest.approx((1.0 + 1.3) * 10 / 1e4)
    assert info["gross_pnl"] == 0.0  # nothing held into the bar
    assert reward == pytest.approx(-info["commission"])
    _, reward2, _, _, info2 = env.step(2)  # held: price move on the shares, no new cost
    assert info2["cost"] == 0.0
    expected = info["shares_a"] * (env._a[t + 2] - pa) + info["shares_b"] * (env._b[t + 2] - pb)
    assert reward2 == pytest.approx(expected)


def test_flat_earns_nothing_and_hedge_locks_until_flat():
    env = build(rehedge=False)
    rewards, _ = play(env, lambda o, i=None: 1, seed=2)
    assert set(rewards) == {0.0}
    env.reset(seed=2)
    _, _, _, _, first = env.step(2)
    locked = first["hedge_ratio"]
    for _ in range(30):
        _, _, _, _, info = env.step(2)
        assert info["hedge_ratio"] == locked
    env_re = build(rehedge=True)
    env_re.reset(seed=2)
    env_re.step(2)
    ratios = {env_re.step(2)[4]["hedge_ratio"] for _ in range(30)}
    assert len(ratios) > 1


# --------------------------------------------------------------------------- causality
@pytest.mark.parametrize("hedge", ["kalman", "rolling_ols"])
def test_estimates_use_only_the_past(hedge):
    a, b = cointegrated_pair(300, random.Random(8), beta=1.2, kappa=0.1, sigma_spread=0.02)
    la, lb = [math.log(v) for v in a], [math.log(v) for v in b]
    cut = 180

    def estimate(n):
        if hedge == "kalman":
            return kalman_hedge(la[:n], lb[:n])
        return rolling_ols_hedge(la[:n], lb[:n], 50)

    full, partial = estimate(len(la)), estimate(cut)
    assert full[1][cut - 1] == partial[1][cut - 1]
    assert full[0][cut - 1] == partial[0][cut - 1]
    # perturbing the future changes nothing before it
    lb2 = lb[:cut] + [v + 0.5 for v in lb[cut:]]
    other = kalman_hedge(la, lb2) if hedge == "kalman" else rolling_ols_hedge(la, lb2, 50)
    assert other[1][:cut] == full[1][:cut]


def test_observations_do_not_depend_on_later_bars():
    a, b = cointegrated_pair(300, random.Random(9), beta=1.2, kappa=0.1, sigma_spread=0.02)
    full = PairsTradingEnv(market(a, b), ["AAA", "BBB"])
    short = PairsTradingEnv(market(a[:200], b[:200]), ["AAA", "BBB"])
    o_full, _ = full.reset(seed=0)
    o_short, _ = short.reset(seed=0)
    rng = random.Random(1)
    for _ in range(100):  # the time_remaining component legitimately differs
        action = rng.randrange(3)
        o_full, r_full, *_ = full.step(action)
        o_short, r_short, *_ = short.step(action)
        assert o_full[:4] == o_short[:4]
        assert r_full == r_short


# --------------------------------------------------------------------------- estimators
def test_kalman_tracks_the_true_hedge_ratio():
    a, b = cointegrated_pair(1500, random.Random(5), beta=1.4, kappa=0.1, sigma_spread=0.01)
    _, beta = kalman_hedge([math.log(v) for v in a], [math.log(v) for v in b], delta=1e-5)
    assert abs(statistics.fmean(beta[-300:]) - 1.4) < 0.15
    _, ols = rolling_ols_hedge([math.log(v) for v in a], [math.log(v) for v in b], 300)
    assert abs(ols[-1] - 1.4) < 0.15


def test_rolling_ols_matches_direct_regression():
    rng = random.Random(2)
    x = [rng.gauss(0, 1) for _ in range(60)]
    y = [0.7 + 1.9 * v + rng.gauss(0, 0.3) for v in x]
    la, lb = y, x
    alpha, beta = rolling_ols_hedge(la, lb, 25)
    xs, ys = [v - x[0] for v in x[-25:]], [v - y[0] for v in y[-25:]]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((p - mx) * (q - my) for p, q in zip(xs, ys, strict=True)) / sum(
        (p - mx) ** 2 for p in xs
    )
    assert beta[-1] == pytest.approx(slope)
    assert alpha[-1] == pytest.approx(my - slope * mx)


def test_half_life_recovers_ar1():
    rng = random.Random(4)
    s, series = 0.0, []
    for _ in range(20_000):
        s = 0.9 * s + rng.gauss(0, 1)
        series.append(s)
    assert half_life_ar1(series, 1e9) == pytest.approx(math.log(0.5) / math.log(0.9), rel=0.05)
    assert half_life_ar1([float(i) for i in range(50)], 77.0) == 77.0  # trending: b >= 1
    assert half_life_ar1([(-1.0) ** i for i in range(50)], 77.0) == 0.0  # b <= 0


def test_erfi_and_bertram_threshold_first_order_condition():
    assert erfi(1.0) == pytest.approx(1.6504257587975428, rel=1e-12)
    assert erfi(-0.5) == pytest.approx(-erfi(0.5))
    previous = 0.0
    for cost in (0.05, 0.2, 0.5, 1.0, 2.0):
        m = ou_threshold(cost)
        assert m > cost / 2 and m > previous  # higher costs, wider bands
        previous = m
        x = m / math.sqrt(2.0)
        # stationarity of (2m - c) / erfi(m/sqrt2), with erfi'(x) = 2 e^{x^2} / sqrt(pi)
        lhs = 2.0 * erfi(x)
        rhs = (2.0 * m - cost) * (2.0 / math.sqrt(math.pi)) * math.exp(x * x) / math.sqrt(2.0)
        assert lhs == pytest.approx(rhs, rel=1e-6)
        rate = lambda v, c=cost: (2 * v - c) / erfi(v / math.sqrt(2.0))  # noqa: E731
        assert rate(m) > rate(m - 0.05) and rate(m) > rate(m + 0.05)
    with pytest.raises(ValueError):
        ou_threshold(-1.0)


# --------------------------------------------------------------------------- baselines
def test_baselines_beat_flat_net_of_costs_and_costs_matter():
    env = build(episode_length=300)
    policies = baseline_policies(env)
    flat = evaluate_policy(env, policies["flat"], episodes=40, seed=0)
    assert flat["mean_return"] == 0.0
    results = compare_policies(env, policies, episodes=40, seed=0)
    for name in ("bollinger", "bertram"):
        stats = evaluate_policy(env, policies[name], episodes=40, seed=0)
        assert stats["ci_low"] > 0.05, name
    assert results is not None
    expensive = build(episode_length=300, commission_bps=300.0)
    bad = evaluate_policy(expensive, baseline_policies(expensive)["bollinger"], episodes=40, seed=0)
    assert bad["mean_return"] < 0.0  # 3% per leg per trade eats the reversion


def test_continuous_action_baselines_and_validation():
    env = build(actions="continuous")
    policy = baseline_policies(env)["bollinger"]
    rewards, infos = play(env, policy, seed=0)
    assert any(abs(i["position"]) == 1.0 for i in infos)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step((float("nan"),))
    with pytest.raises(ValueError):
        baseline_policies(env, entry=1.0, exit=1.5)


# --------------------------------------------------------------------------- learning
def test_tabular_q_learns_a_band_policy_that_beats_flat_net_of_costs():
    env = build(episode_length=200)
    agent = QLearningAgent(
        env.observation_space,
        env.action_space,
        bins=[8, 1, 1, 3, 1],  # z-score and position only
        bounds=[(-3, 3), (-1, 1), (0, 1), (-1, 1), (0, 1)],
        alpha=0.05,
        epsilon_decay=0.995,
        seed=1,
    )
    agent.learn(env, 1500, seed=100)
    held_out = evaluate_policy(env, agent.policy(), episodes=60, seed=5000)
    assert held_out["ci_low"] > 0.0  # beats flat (0) net of costs
    bollinger = evaluate_policy(env, baseline_policies(env)["bollinger"], episodes=60, seed=5000)
    assert held_out["mean_return"] > 0.5 * bollinger["mean_return"]

    # the learned policy is band-like: long when the spread is far below its mean, short far above
    def act(z, pos):
        return agent.act((z, 0.0, 50.0, pos, 0.5), None, explore=False)

    for z in (-2.6, -1.9, -1.1):
        assert act(z, 0.0) == 2  # long the cheap leg of the spread
    for z in (2.6, 1.9):
        assert act(z, 0.0) == 0
    assert act(2.0, 1.0) != 2  # a long position is not held into a rich spread


# --------------------------------------------------------------------------- train/test split
def iso(i: int) -> str:
    """Timestamp of bar ``i`` of ``market()`` (bar ``i`` closes at day ``i + 1``)."""
    return (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=i + 1)).isoformat()


def pair_data(n=400, seed=11, shock_from=None):
    a, b = cointegrated_pair(n - 1, random.Random(seed), beta=1.2, kappa=0.1, sigma_spread=0.02)
    if shock_from is not None:  # rewrite the future: nothing before it may change
        a = a[:shock_from] + [v * 1.4 for v in a[shock_from:]]
        b = b[:shock_from] + [v * 0.6 for v in b[shock_from:]]
    return market(a, b)


def decision_bars(env, seed):
    observation, info = env.reset(seed=seed)
    bars, done = [], False
    while not done:
        bars.append(info["bar"])
        observation, _, done, _, info = env.step(env.action_for_position(0.0))
    return bars


def test_split_windows_are_disjoint_and_decisions_stay_inside():
    env = PairsTradingEnv(pair_data(), ["AAA", "BBB"])
    assert env.uses_fixed_data
    train, test = env.split(end=iso(249)), env.split(start=iso(250))
    assert decision_bars(env, 0)[0] == 60
    train_bars, test_bars = decision_bars(train, 0), decision_bars(test, 0)
    assert train_bars == list(range(60, 249))  # the fill of the last one is bar 249 = end
    assert test_bars == list(range(250, 399))
    assert not set(train_bars) & set(test_bars)
    # a train split holds no bar after its end, and the parent is untouched
    assert len(train._a) == 250 and train._ts[-1] <= 250 * NS_PER_DAY
    assert len(env._series[0]) == 400
    # random windows of a fixed length also stay inside the split
    windowed = PairsTradingEnv(pair_data(), ["AAA", "BBB"], episode_length=50)
    inside = windowed.split(start=iso(100), end=iso(199))
    for seed in range(8):
        bars = decision_bars(inside, seed)
        assert len(bars) == 50 and min(bars) >= 100 and max(bars) <= 198


def test_split_features_equal_the_full_series_and_never_see_test_bars():
    env = PairsTradingEnv(pair_data(), ["AAA", "BBB"])
    test = env.split(start=iso(250))
    observation, _ = test.reset()
    full_obs, _ = env.reset()
    for _ in range(250 - 60):
        full_obs, *_ = env.step(1)  # flat, so the position component matches too
    assert observation[:4] == full_obs[:4]  # z, velocity, half-life from the whole past
    # train env on data whose future (bars >= 250) was rewritten sees exactly the same thing
    clean = PairsTradingEnv(pair_data(), ["AAA", "BBB"]).split(end=iso(249))
    poisoned = PairsTradingEnv(pair_data(shock_from=250), ["AAA", "BBB"]).split(end=iso(249))
    o1, _ = clean.reset()
    o2, _ = poisoned.reset()
    rng = random.Random(0)
    for _ in range(150):
        action = rng.randrange(3)
        r1 = clean.step(action)
        r2 = poisoned.step(action)
        assert r1[:4] == r2[:4]
        if r1[2]:
            break


def test_split_errors_and_synthetic_episode_seeds():
    env = PairsTradingEnv(pair_data(), ["AAA", "BBB"], episode_length=100)
    with pytest.raises(ValueError, match="too few"):
        env.split(start=iso(300))
    with pytest.raises(ValueError, match="too few"):
        env.split(start=iso(200), end=iso(250))  # 50 decisions < episode_length
    with pytest.raises(ValueError):
        env.split(start="not a time")
    synthetic = build()
    assert not synthetic.uses_fixed_data
    with pytest.raises(ValueError, match="split needs data"):
        synthetic.split(start=iso(100))
    # each episode seed draws a fresh pair; equal seeds repeat
    synthetic.reset(seed=1)
    first = list(synthetic._a)
    synthetic.reset(seed=1)
    assert synthetic._a == first
    synthetic.reset(seed=2)
    assert synthetic._a != first
    synthetic.reset()
    assert synthetic._a not in (first,)
