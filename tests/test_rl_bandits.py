"""Bandits: regret against theory, contextual identification, non-stationarity, the env."""

from __future__ import annotations

import json
import math
import random
from datetime import UTC

import pytest

from vietquant.rl.agents import Agent, agent_class, agent_names
from vietquant.rl.bandits import (
    BANDIT_AGENTS,
    DiscountedUCBBandit,
    EpsilonGreedyBandit,
    Exp3Bandit,
    LinearThompsonBandit,
    LinUCBBandit,
    SlidingWindowUCBBandit,
    StrategySelectionEnv,
    UCB1Bandit,
    baseline_policies,
    exp3_gamma,
    strategy_positions,
)
from vietquant.rl.core import check_env
from vietquant.rl.evaluate import compare_policies, evaluate_policy
from vietquant.rl.spaces import Box, Discrete

CONTEXT_FREE = Box((0.0,), (1.0,))


def test_every_bandit_is_resolved_by_the_agent_registry() -> None:
    for name, cls in BANDIT_AGENTS.items():
        assert agent_class(name) is cls and name in agent_names()


def make(cls, k: int, **params):
    return cls(CONTEXT_FREE, Discrete(k), seed=params.pop("seed", 0), **params)


def play_bernoulli(agent, means, steps: int, seed: int) -> list[float]:
    """Pull ``steps`` times; returns the cumulative pseudo-regret at every step."""
    rng = random.Random(f"bern/{seed}")
    best, regret, curve = max(means), 0.0, []
    for _ in range(steps):
        arm = agent.select((0.5,))
        agent.update(arm, 1.0 if rng.random() < means[arm] else 0.0, (0.5,))
        regret += best - means[arm]
        curve.append(regret)
    return curve


MEANS = (0.5, 0.8, 0.9, 0.6, 0.4)


def ucb1_bound(means, horizon: int) -> float:
    """Auer, Cesa-Bianchi & Fischer (2002), Theorem 1."""
    best = max(means)
    return sum(
        8.0 * math.log(horizon) / (best - m) + (1.0 + math.pi**2 / 3.0) * (best - m)
        for m in means
        if m < best
    )


def mean_curve(cls, steps: int, seeds=range(6), **params) -> list[float]:
    curves = [
        play_bernoulli(make(cls, len(MEANS), seed=s, **params), MEANS, steps, s) for s in seeds
    ]
    return [sum(c[t] for c in curves) / len(curves) for t in range(steps)]


# ------------------------------------------------------------------------- regret vs theory
def test_ucb1_regret_is_logarithmic_and_below_the_theoretical_bound() -> None:
    steps = 8000
    regret = mean_curve(UCB1Bandit, steps)
    random_regret = mean_curve(EpsilonGreedyBandit, steps, epsilon=1.0)
    print(
        f"UCB1 regret T=1000/8000: {regret[999]:.1f}/{regret[-1]:.1f}; "
        f"bound {ucb1_bound(MEANS, steps):.0f}; "
        f"uniform random {random_regret[-1]:.0f}"
    )
    assert regret[-1] < ucb1_bound(MEANS, steps)
    assert regret[-1] < regret[999] * 2.5  # log growth: ln(8000)/ln(1000) = 1.3, linear would be 8
    assert regret[-1] < 0.12 * random_regret[-1]
    assert random_regret[-1] > 0.25 * 8000 * 0.4  # uniform play pays a gap of about 0.34 per pull


def test_decaying_epsilon_greedy_is_sublinear_and_constant_epsilon_is_not() -> None:
    steps = 8000
    decaying = mean_curve(EpsilonGreedyBandit, steps, epsilon=0.5, decay=0.999, min_epsilon=0.0)
    constant = mean_curve(EpsilonGreedyBandit, steps, epsilon=0.1)
    assert decaying[-1] < constant[-1]
    late = {"decaying": decaying[-1] - decaying[3999], "constant": constant[-1] - constant[3999]}
    # constant epsilon: a fraction epsilon of pulls is uniform, paying the mean gap each time
    mean_gap = sum(max(MEANS) - m for m in MEANS) / len(MEANS)
    assert late["constant"] == pytest.approx(0.1 * mean_gap * 4000, rel=0.5)
    assert late["decaying"] < 0.3 * late["constant"]


def test_ucb1_on_gaussian_rewards_finds_the_best_arm_with_scaled_bonus() -> None:
    means, rng = (0.0, 0.5, 1.0), random.Random(3)
    agent = make(UCB1Bandit, 3, scale=2.0)
    pulls = [0, 0, 0]
    for _ in range(3000):
        arm = agent.select((0.5,))
        agent.update(arm, rng.gauss(means[arm], 1.0))
        pulls[arm] += 1
    assert pulls[2] > 0.8 * 3000
    assert agent.act((0.5,)) == 2


def test_context_free_linear_bandits_are_sublinear_too() -> None:
    for cls, params in ((LinUCBBandit, {"alpha": 2.0}), (LinearThompsonBandit, {"v": 0.5})):
        regret = mean_curve(cls, 4000, seeds=range(4), **params)
        assert regret[-1] < regret[999] * 3.0, cls.name
        assert regret[-1] < 0.1 * 4000 * 0.34


# ------------------------------------------------------------------------- contextual
THETAS = ([0.0, 1.0, -1.0], [0.2, -1.0, 0.5], [0.1, 0.0, 0.0])  # [intercept, x1, x2] per arm


def contexts(rng: random.Random) -> tuple[float, float]:
    return rng.uniform(-1, 1), rng.uniform(-1, 1)


def payoff(arm: int, x: tuple[float, float]) -> float:
    t = THETAS[arm]
    return t[0] + t[1] * x[0] + t[2] * x[1]


@pytest.mark.parametrize(
    ("cls", "params"), [(LinUCBBandit, {"alpha": 0.3}), (LinearThompsonBandit, {"v": 0.1})]
)
def test_contextual_bandits_identify_the_best_arm_per_context(cls, params) -> None:
    rng = random.Random(5)
    agent = cls(Box((-1.0, -1.0), (1.0, 1.0)), Discrete(3), seed=2, **params)
    regret = 0.0
    for t in range(1500):
        x = contexts(rng)
        arm = agent.select(x)
        agent.update(arm, payoff(arm, x) + rng.gauss(0.0, 0.1), x)
        regret += max(payoff(a, x) for a in range(3)) - payoff(arm, x)
        if t == 499:
            early = regret
    fresh = random.Random(99)
    tests = [contexts(fresh) for _ in range(400)]
    accuracy = sum(agent.act(x) == max(range(3), key=lambda a: payoff(a, x)) for x in tests) / len(
        tests
    )
    print(f"{cls.name}: accuracy {accuracy:.3f}, regret 500/1500 = {early:.1f}/{regret:.1f}")
    assert accuracy > 0.93
    assert regret - early < early * 1.0  # the last 1000 steps cost less than the first 500
    for a in range(3):
        assert agent.theta(a) == pytest.approx(THETAS[a], abs=0.06)  # ridge recovers the payoffs


def test_linucb_beats_every_context_free_bandit_when_the_context_matters() -> None:
    def run(agent) -> float:
        rng = random.Random(5)
        total = 0.0
        for _ in range(1500):
            x = contexts(rng)
            arm = agent.select(x)
            reward = payoff(arm, x) + rng.gauss(0.0, 0.1)
            agent.update(arm, reward, x)
            total += reward
        return total

    box = Box((-1.0, -1.0), (1.0, 1.0))
    lin = run(LinUCBBandit(box, Discrete(3), alpha=0.3, seed=1))
    flat = run(UCB1Bandit(box, Discrete(3), scale=1.0, seed=1))
    assert lin > flat + 150.0  # the best fixed arm earns about 0.1 per pull, the contextual 0.9


def test_linucb_needs_the_observation() -> None:
    agent = LinUCBBandit(CONTEXT_FREE, Discrete(2))
    with pytest.raises(ValueError, match="observation"):
        agent.select(None)


# ------------------------------------------------------------------------- non-stationarity
def switching_share(make_agent, seeds=range(4)) -> float:
    """Arm 0 pays 0.8 and arm 1 0.7 for 4000 pulls; then arm 0 collapses to 0.2.

    Returns the mean share of pulls on arm 1 (now best) in the 600 pulls that start 100 pulls
    after the collapse, over ``seeds``.
    """
    shares = []
    for seed in seeds:
        agent, rng, late = make_agent(seed), random.Random(f"switch/{seed}"), 0
        for t in range(4700):
            p = (0.8, 0.7) if t < 4000 else (0.2, 0.7)
            arm = agent.select((0.5,))
            agent.update(arm, 1.0 if rng.random() < p[arm] else 0.0, (0.5,))
            if 4100 <= t < 4700 and arm == 1:
                late += 1
        shares.append(late / 600)
    return sum(shares) / len(shares)


def test_sliding_window_and_discounted_ucb_adapt_after_a_switch() -> None:
    plain = switching_share(lambda s: make(UCB1Bandit, 2, seed=s))
    sliding = switching_share(lambda s: make(SlidingWindowUCBBandit, 2, window=150, seed=s))
    discounted = switching_share(lambda s: make(DiscountedUCBBandit, 2, gamma=0.98, seed=s))
    constant = switching_share(
        lambda s: make(EpsilonGreedyBandit, 2, epsilon=0.1, step_size=0.05, seed=s)
    )
    print(
        "share of pulls on the new best arm after the collapse: "
        f"ucb1={plain:.2f} sliding_window={sliding:.2f} discounted={discounted:.2f} "
        f"constant_step_eps_greedy={constant:.2f}"
    )
    assert plain < 0.75  # 4000 pulls of history still vouch for the collapsed arm
    assert sliding > 0.85 and constant > 0.85 and discounted > 0.7
    assert sliding > plain + 0.2 and discounted > plain + 0.1


def test_sliding_window_uses_only_the_window() -> None:
    agent = make(SlidingWindowUCBBandit, 2, window=4, xi=0.6)
    for arm, reward in ((0, 1.0), (0, 1.0), (1, 0.0), (1, 0.0), (0, 0.0), (0, 0.0)):
        agent.update(arm, reward)
    counts, sums = agent._window_stats()  # noqa: SLF001
    assert counts == [2, 2] and sums == [0.0, 0.0]  # the two early wins fell out
    # D-UCB statistics follow the discounted sums exactly
    d = make(DiscountedUCBBandit, 2, gamma=0.5)
    d.update(0, 1.0)
    d.update(1, 2.0)
    d.update(0, 3.0)
    assert d.counts == pytest.approx([0.25 + 1.0, 0.5])
    assert d.sums == pytest.approx([0.25 * 1.0 + 3.0, 0.5 * 2.0])


# ------------------------------------------------------------------------- EXP3
def test_exp3_expected_regret_is_below_the_adversarial_bound() -> None:
    """A reward sequence that flips the best arm; the bound holds for any sequence (Thm 3.1)."""
    steps, k = 6000, 3
    gamma = exp3_gamma(k, steps)
    agent = make(Exp3Bandit, k, gamma=gamma, seed=1)
    totals, expected = [0.0] * k, 0.0
    for t in range(steps):
        rewards = [1.0 if (t // 500) % 2 == 0 else 0.2, 0.55, 0.3 + 0.2 * ((t % 7) / 6.0)]
        probs = agent.probabilities()
        expected += sum(p * x for p, x in zip(probs, rewards, strict=True))
        totals = [a + b for a, b in zip(totals, rewards, strict=True)]
        arm = agent.select()
        agent.update(arm, rewards[arm])
    regret = max(totals) - expected
    bound = 2.0 * math.sqrt(math.e - 1.0) * math.sqrt(steps * k * math.log(k))
    print(f"EXP3 expected regret {regret:.1f} <= bound {bound:.1f}")
    assert 0.0 <= regret < bound
    assert regret < 0.2 * steps  # far from linear in this instance


def test_exp3_concentrates_on_the_best_arm_and_respects_masks() -> None:
    agent = make(Exp3Bandit, 3, gamma=0.05, seed=2)
    rng = random.Random(1)
    for _ in range(3000):
        arm = agent.select()
        agent.update(arm, 1.0 if rng.random() < (0.3, 0.8, 0.5)[arm] else 0.0)
    probs = agent.probabilities()
    assert probs[1] > 0.8 and sum(probs) == pytest.approx(1.0)
    masked = agent.probabilities((True, False, True))
    assert masked[1] == 0.0 and sum(masked) == pytest.approx(1.0)
    assert all(agent.select(mask=(True, False, True)) != 1 for _ in range(100))
    with pytest.raises(ValueError, match="masked"):
        agent.update(1, 1.0, mask=(True, False, True))
    assert exp3_gamma(4, 10_000) == pytest.approx(
        math.sqrt(4 * math.log(4) / ((math.e - 1) * 10_000))
    )


# ------------------------------------------------------------------------- generic contract
ALL = [
    (EpsilonGreedyBandit, {"epsilon": 0.2, "step_size": 0.1}),
    (UCB1Bandit, {}),
    (DiscountedUCBBandit, {"gamma": 0.95}),
    (SlidingWindowUCBBandit, {"window": 20}),
    (Exp3Bandit, {"gamma": 0.2}),
    (LinUCBBandit, {"alpha": 0.5}),
    (LinearThompsonBandit, {"v": 0.2}),
]


@pytest.mark.parametrize(("cls", "params"), ALL)
def test_masks_round_trip_and_determinism(cls, params) -> None:
    def run() -> Agent:
        agent = cls(Box((-1.0,), (1.0,)), Discrete(3), seed=4, **params)
        rng = random.Random(8)
        for _ in range(120):
            x = (rng.uniform(-1, 1),)
            arm = agent.select(x, (True, True, False))
            assert arm in (0, 1)
            agent.update(arm, rng.random() * (1 + arm), x, (True, True, False))
        return agent

    first, again = run(), run()
    assert first.to_dict() == again.to_dict()
    clone = Agent.from_dict(json.loads(json.dumps(first.to_dict())))
    assert type(clone) is cls and clone.to_dict() == first.to_dict()
    x = (0.3,)
    assert clone.act(x, (True, True, False)) == first.act(x, (True, True, False))
    assert clone.select(x) == first.select(x)  # same random state, same draw
    for agent in (first, clone):
        agent.update(1, 0.5, x)
    assert clone.to_dict() == first.to_dict()


def test_learn_runs_episodes_of_any_discrete_env() -> None:
    env = StrategySelectionEnv(reward_scale=100.0, episode_length=30)
    agent = LinUCBBandit(env.observation_space, env.action_space, alpha=0.5, seed=1)
    records = agent.learn(env, 5, seed=3)
    assert [r["steps"] for r in records] == [30] * 5
    assert agent.steps == 150


def test_validation() -> None:
    obs, act = CONTEXT_FREE, Discrete(3)
    for cls, bad in (
        (EpsilonGreedyBandit, {"epsilon": 1.5}),
        (EpsilonGreedyBandit, {"min_epsilon": 0.5, "epsilon": 0.1}),
        (UCB1Bandit, {"scale": 0.0}),
        (DiscountedUCBBandit, {"gamma": 1.0}),
        (SlidingWindowUCBBandit, {"window": 1}),
        (Exp3Bandit, {"gamma": 0.0}),
        (Exp3Bandit, {"reward_range": (1.0, 1.0)}),
        (LinUCBBandit, {"alpha": -1.0}),
        (LinearThompsonBandit, {"v": 0.0}),
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            cls(obs, act, **bad)
    with pytest.raises(ValueError, match="Discrete"):
        UCB1Bandit(obs, Box((0.0,), (1.0,)))
    agent = UCB1Bandit(obs, act)
    with pytest.raises(ValueError, match="arm"):
        agent.update(3, 1.0)
    with pytest.raises(ValueError, match="reward"):
        agent.update(0, float("nan"))


# ------------------------------------------------------------------------- environment
def hand_prices(n: int = 220) -> list[float]:
    return [
        100.0 * math.exp(0.002 * i + 0.05 * math.sin(i / 3.0) + 0.02 * math.sin(i * 1.7))
        for i in range(n)
    ]


def test_strategy_positions_use_only_the_past() -> None:
    prices = hand_prices(120)
    for spec in ("momentum:3", "reversal:3", "trend:5", "breakout:4", "buy_hold", "cash"):
        full = strategy_positions(prices, spec)
        for t in (10, 40, 90):
            assert strategy_positions(prices[: t + 1], spec)[t] == full[t], spec
    assert strategy_positions(prices, "buy_hold") == [1.0] * 120
    assert strategy_positions(prices, "short_hold") == [-1.0] * 120
    assert strategy_positions([1.0, 2.0, 3.0, 2.0, 1.0], "momentum:1") == [
        0.0,
        1.0,
        1.0,
        -1.0,
        -1.0,
    ]
    assert strategy_positions([1.0, 2.0, 3.0, 2.0, 1.0], "reversal:1") == [
        0.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
    ]
    assert strategy_positions([1.0, 1.0, 2.0, 1.0, 0.5, 0.6], "breakout:2")[2:] == [
        1.0,
        1.0,
        -1.0,
        -1.0,
    ]


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_arm_returns_match_a_hand_computation_with_costs_and_delay(delay: int) -> None:
    prices = hand_prices()
    env = StrategySelectionEnv(
        prices,
        strategies=["buy_hold", "short_hold", "cash", "momentum:2"],
        cost_bps=10.0,
        delay=delay,
        episode_length=6,
        reward_scale=1.0,
    )
    _, info = env.reset(seed=4)
    start = info["episode_start"]
    mom = strategy_positions(prices, "momentum:2")
    for step in range(6):
        t = start + step
        move = prices[t + 1 + delay] / prices[t + delay] - 1.0
        expected = {
            "buy_hold": move,
            "short_hold": -move,
            "cash": 0.0,
            "momentum:2": mom[t] * move - 1e-3 * abs(mom[t] - mom[t - 1]),
        }
        _, reward, terminated, truncated, info = env.step(3)
        assert reward == pytest.approx(expected["momentum:2"])
        for name, value in expected.items():
            assert info[f"return:{name}"] == pytest.approx(value, abs=1e-15)
        assert terminated == (step == 5) and not truncated


def test_env_observation_is_causal_and_regret_accounting_is_exact() -> None:
    prices = hand_prices(400)
    full = StrategySelectionEnv(prices, episode_length=20, seed=2, reward_scale=1.0)
    obs_full, info = full.reset(seed=7)
    start = info["episode_start"]
    # Cutting the series right after the decision bar changes nothing the agent sees
    cut = StrategySelectionEnv(prices[: start + 25], episode_length=20, seed=2)
    obs_cut = cut._observe(start)  # noqa: SLF001
    assert obs_full == obs_cut
    rng, total, best_total = random.Random(1), 0.0, [0.0] * 5
    for _ in range(20):
        arm = rng.randrange(5)
        _, reward, _, _, info = full.step(arm)
        total += reward
        best_total = [
            b + info[f"return:{n}"] for b, n in zip(best_total, full.strategy_names, strict=True)
        ]
        assert info["strategy_return"] == reward == info[f"return:{info['strategy']}"]
        assert info["step_regret"] >= -1e-15
        assert info["cum_regret_fixed"] == pytest.approx(max(best_total) - total)
    assert info["cum_regret_fixed"] >= -1e-12
    assert (
        info["cum_regret_dynamic"] >= info["cum_regret_fixed"] - 1e-12
    )  # dynamic oracle is stronger


def test_env_contract_config_and_baselines() -> None:
    env = StrategySelectionEnv.from_config({"episode_length": 40, "seed": 3, "reward_scale": 1})
    check_env(env, steps=80)
    assert env.describe()["id"] == "vietquant/StrategySelection-v0"
    scaled = StrategySelectionEnv.from_config(
        {"episode_length": 40, "seed": 3, "reward_scale": 100}
    )
    scaled.reset(seed=0)
    env.reset(seed=0)
    assert scaled.step(0)[1] == pytest.approx(100.0 * env.step(0)[1])
    for bad, match in (
        ({"bogus": 1}, "bogus"),
        ({"strategies": ["buy_hold"]}, "at least two"),
        ({"strategies": ["buy_hold", "buy_hold"]}, "distinct"),
        ({"strategies": ["buy_hold", "ma:3"]}, "unknown strategy"),
        ({"cost_bps": -1}, "cost_bps"),
        ({"delay": 1.5}, "delay"),
        ({"episode_length": 0}, "episode_length"),
        ({"prices": [1.0, 2.0, 3.0]}, "bars"),
        ({"prices": [1.0, -2.0] * 100}, "positive"),
        ({"prices": hand_prices(), "data": {"synthetic": {}}}, "either"),
    ):
        with pytest.raises(ValueError, match=match):
            StrategySelectionEnv.from_config(bad)
    policies = baseline_policies(env)
    assert {"random", "trailing_best", "oracle_fixed", "fixed:cash"} <= set(policies)
    table = compare_policies(env, policies, episodes=6, seed=11, baseline="random")
    means = dict(zip(table["policy"], table["mean_return"], strict=True))
    assert means["fixed:cash"] == 0.0


def test_oracle_fixed_is_at_least_every_fixed_arm_on_each_episode() -> None:
    """Regression: the hindsight benchmark must dominate each fixed arm episode by episode."""
    for scale in (1.0, 100.0):
        env = StrategySelectionEnv(episode_length=60, reward_scale=scale)
        policies = baseline_policies(env)
        per_episode = {
            name: evaluate_policy(env, policy, episodes=12, seed=2)["returns"]
            for name, policy in policies.items()
            if name.startswith("fixed:") or name in ("oracle_fixed", "best_fixed_in_sample")
        }
        oracle = per_episode["oracle_fixed"]
        for name, returns in per_episode.items():
            assert all(o >= r - 1e-12 for o, r in zip(oracle, returns, strict=True)), name
        fixed = [v for n, v in per_episode.items() if n.startswith("fixed:")]
        best = [max(col) for col in zip(*fixed, strict=True)]
        assert oracle == pytest.approx(best)  # it *is* the best fixed arm of each episode
        # the in-sample arm is one fixed arm, so it can not beat the per-episode oracle
        assert sum(per_episode["best_fixed_in_sample"]) <= sum(oracle) + 1e-12


def test_trailing_best_policy_is_causal() -> None:
    prices = hand_prices(300)
    env = StrategySelectionEnv(
        prices, strategies=["buy_hold", "short_hold"], delay=1, episode_length=10
    )
    obs, info = env.reset(seed=1)
    t = info["episode_start"]
    realised = [prices[i + 2] / prices[i + 1] - 1.0 for i in range(max(0, t - 2 - 59), t - 1)]
    means = env.trailing_returns(60)
    assert means[0] == pytest.approx(sum(realised) / len(realised))
    assert means[1] == pytest.approx(-means[0], abs=1e-3 * 0.0 + 1e-12)


def test_linucb_learns_to_pick_strategies_better_than_chance() -> None:
    env = StrategySelectionEnv(reward_scale=100.0)
    agent = LinUCBBandit(env.observation_space, env.action_space, alpha=0.5, seed=1)
    agent.learn(env, 50, seed=1)
    policies = {"linucb": agent.policy(), "random": baseline_policies(env)["random"]}
    table = compare_policies(env, policies, episodes=16, seed=500, baseline="random")
    means = dict(zip(table["policy"], table["mean_return"], strict=True))
    print(f"strategy selection (return x100 per 250-bar episode): {means}")
    assert means["linucb"] > means["random"] + 5.0
    assert evaluate_policy(env, agent.policy(), episodes=4, seed=500)["mean_return"] > 0.0


# ------------------------------------------------------------------------- train / test split
ISO = "2020-01-01T00:00:00+00:00"


def _day(i: int) -> str:
    """ISO timestamp of bar ``i`` of the default daily timeline (2020-01-01 + i days)."""
    from datetime import datetime, timedelta

    return (datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i)).isoformat()


def test_split_gives_disjoint_windows_and_never_holds_test_bars() -> None:
    env = StrategySelectionEnv(episode_length=100, reward_scale=1.0)
    assert env.uses_fixed_data
    train = env.split(end=_day(799))
    test = env.split(start=_day(900))
    assert len(train.prices) == 800 and train.prices == env.prices[:800]  # no bar after the end
    assert len(test._ts) == len(env.prices) and test._lo >= 900  # noqa: SLF001
    first_train, first_test = {}, {}
    for e, store in ((train, first_train), (test, first_test)):
        for seed in range(8):
            _, info = e.reset(seed=seed)
            start = info["episode_start"]
            for _ in range(100):
                _, _, terminated, _, step_info = e.step(0)
            store[seed] = (start, start + 100 + e.delay)  # decision bars and the last payoff bar
            assert terminated
    assert max(end for _, end in first_train.values()) <= 799
    assert min(s for s, _ in first_test.values()) >= 900
    # disjoint: every train bar used lies before every test decision
    assert max(end for _, end in first_train.values()) < min(s for s, _ in first_test.values())


def test_split_matches_the_full_series_with_no_look_ahead() -> None:
    env = StrategySelectionEnv(episode_length=50, reward_scale=1.0, cost_bps=5.0)
    test = env.split(start=_day(1000), end=_day(1400))
    train = env.split(end=_day(700))
    # strategy returns and features at any retained decision equal the full-series values
    for t in (test._lo, test._lo + 37, 1390 - env.delay - 1):  # noqa: SLF001
        assert test._returns[t] == env._returns[t]  # noqa: SLF001
        assert test._rows[t] == env._rows[t]  # noqa: SLF001
    for t in (60, 400, 695 - env.delay):
        assert train._returns[t] == env._returns[t]  # noqa: SLF001
    # the first test decision is the first bar of the window, and warm-up bars precede it
    assert test._lo == 1000  # noqa: SLF001
    obs, info = test.reset(seed=3)
    assert 1000 <= info["episode_start"] <= 1400 - env.delay - 50
    # truncating the series after the window cannot change anything the test env sees
    cut = StrategySelectionEnv(
        list(env.prices[:1401]), episode_length=50, reward_scale=1.0, cost_bps=5.0
    )
    cut_test = cut.split(start=_day(1000))
    assert cut_test._returns == test._returns  # noqa: SLF001
    assert test.reset(seed=3)[0] == cut_test.reset(seed=3)[0]
    check_env(test, steps=60)


def test_split_validation_and_explicit_timestamps() -> None:
    env = StrategySelectionEnv(episode_length=100)
    with pytest.raises(ValueError, match="too few"):
        env.split(start=_day(1400))
    with pytest.raises(ValueError, match="too few"):
        env.split(end=_day(120))
    with pytest.raises(ValueError, match="UTC offset"):
        env.split(start="2021-01-01T00:00:00")
    prices = hand_prices(220)
    stamps = [1_700_000_000_000_000_000 + i * 3_600_000_000_000 for i in range(220)]
    hourly = StrategySelectionEnv(prices, timestamps=stamps, episode_length=20)
    sub = hourly.split(start="2023-11-19T02:13:20+00:00")
    assert sub._lo == 100  # noqa: SLF001  (bar 100 = start + 100 h)
    with pytest.raises(ValueError, match="timestamps"):
        StrategySelectionEnv(prices, timestamps=stamps[:-1])
    with pytest.raises(ValueError, match="timestamps"):
        StrategySelectionEnv(prices, timestamps=stamps[::-1])


def test_default_reward_scale_is_percent() -> None:
    env = StrategySelectionEnv(episode_length=20)
    assert env.reward_scale == 100.0
    env.reset(seed=1)
    _, reward, _, _, info = env.step(0)
    assert reward == pytest.approx(100.0 * info["strategy_return"])
