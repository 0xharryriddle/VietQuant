"""Risk-sensitive agents: tail-aware choices on a fat-left-tail problem, closed forms."""

from __future__ import annotations

import json
import math
import random

import pytest

from vietquant.rl.agents import Agent, QLearningAgent
from vietquant.rl.core import Env
from vietquant.rl.risk_agents import (
    CVaRPolicyGradientAgent,
    ExponentialUtilityQAgent,
    MeanVariancePolicyGradientAgent,
    empirical_cvar,
    empirical_var,
    entropic_utility,
)
from vietquant.rl.spaces import Box, Discrete

RISK_AGENTS = (CVaRPolicyGradientAgent, MeanVariancePolicyGradientAgent, ExponentialUtilityQAgent)


class TailBandit(Env):
    """One step.  Risky: +1.5 (90 %) or -5 (10 %), mean 0.85.  Safe: 0.5 +- 0.05, mean 0.5."""

    id = "test/TailBandit-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Discrete(2)
    observation_names = ("o",)
    action_names = ("risky", "safe")

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"tail/{seed}")  # not the agent's stream
        return (0.5,), {}

    def step(self, action):
        if action == 0:
            reward = 1.5 if self._rng.random() < 0.9 else -5.0
        else:
            reward = 0.5 + self._rng.gauss(0.0, 0.05)
        return (0.5,), reward, True, False, {}


class Sizing(Env):
    """Pick the invested fraction f in [0, 1] of a bet paying +0.5 (90 %) or -2.0 (10 %)."""

    id = "test/Sizing-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Box((0.0,), (1.0,))
    observation_names = ("o",)
    action_names = ("fraction",)

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"size/{seed}")
        return (0.5,), {}

    def step(self, action):
        outcome = 0.5 if self._rng.random() < 0.9 else -2.0
        return (0.5,), action[0] * outcome, True, False, {}


def _train(cls, env, episodes, seed, **params):
    agent = cls(env.observation_space, env.action_space, seed=seed, **params)
    agent.learn(env, episodes, seed=seed)
    return agent


# ------------------------------------------------------------------------- statistics
def test_empirical_tail_statistics_and_entropic_utility() -> None:
    values = [float(v) for v in range(1, 11)]
    assert empirical_var(values, 0.3) == 3.0  # ceil(0.3 * 10) = 3rd smallest
    assert empirical_cvar(values, 0.3) == pytest.approx(2.0)
    assert empirical_cvar(values, 1.0) == pytest.approx(5.5)
    assert empirical_cvar(values, 0.01) == 1.0
    # entropic utility: mean + beta/2 var for small beta, exact for two points
    assert entropic_utility(values, 0.0) == pytest.approx(5.5)
    assert entropic_utility([1.0, 3.0], -1.0) == pytest.approx(
        -math.log(0.5 * math.exp(-1.0) + 0.5 * math.exp(-3.0))
    )
    assert entropic_utility(values, -1e-4) == pytest.approx(5.5 - 0.5e-4 * 8.25, abs=1e-6)
    assert entropic_utility([2.0] * 5, 3.0) == pytest.approx(2.0)
    assert entropic_utility([1.0, 1e4], 50.0) == pytest.approx(1e4 - math.log(2) / 50.0)


# ------------------------------------------------------------------------- policy gradients
def test_risk_neutral_picks_the_risky_arm_and_cvar_the_safe_one() -> None:
    """P(risky) after training: risk-neutral vs CVaR_0.2 vs mean-variance agents."""
    env = TailBandit()
    results = {}
    for name, cls, params in (
        ("neutral", CVaRPolicyGradientAgent, {"alpha": 1.0}),
        ("cvar", CVaRPolicyGradientAgent, {"alpha": 0.2}),
        ("mean_var_0", MeanVariancePolicyGradientAgent, {"risk_aversion": 0.0}),
        ("mean_var", MeanVariancePolicyGradientAgent, {"risk_aversion": 0.3}),
    ):
        agent = _train(cls, env, 2400, 1, lr=0.05, batch_episodes=40, **params)
        results[name] = agent.action_probabilities((0.5,))[0]
        expected_arm = 0 if name in ("neutral", "mean_var_0") else 1
        assert agent.act((0.5,)) == expected_arm
    assert results["neutral"] > 0.9 and results["mean_var_0"] > 0.9
    assert results["cvar"] < 0.1 and results["mean_var"] < 0.1


def test_cvar_agent_sizes_a_continuous_bet_down_and_neutral_does_not() -> None:
    """Expected value of f * bet is 0.25 f > 0, but its 10 % tail loses 2 f: CVaR shrinks f."""
    env = Sizing()
    neutral = _train(CVaRPolicyGradientAgent, env, 3000, 3, alpha=1.0, batch_episodes=50, lr=0.05)
    cautious = _train(CVaRPolicyGradientAgent, env, 3000, 3, alpha=0.1, batch_episodes=50, lr=0.05)
    assert neutral.act((0.5,))[0] > 0.9
    assert cautious.act((0.5,))[0] < 0.35


def test_cvar_weights_follow_the_estimator() -> None:
    agent = CVaRPolicyGradientAgent(
        Box((0.0,), (1.0,)), Discrete(2), alpha=0.25, baseline=False, batch_episodes=4
    )
    returns = [-4.0, -1.0, 2.0, 3.0]
    # nu = 1st smallest of 4 (ceil(0.25 * 4) = 1): only -4 is in the tail, with weight 0
    assert agent._weights(returns) == [0.0, 0.0, 0.0, 0.0]  # noqa: SLF001
    agent = CVaRPolicyGradientAgent(
        Box((0.0,), (1.0,)), Discrete(2), alpha=0.5, baseline=False, batch_episodes=4
    )
    weights = agent._weights(returns)  # noqa: SLF001  nu = -1: (R - nu) / alpha on R <= nu
    assert weights == pytest.approx([-6.0, 0.0, 0.0, 0.0])
    assert agent.last_update["cvar"] == pytest.approx(-2.5)
    with_baseline = CVaRPolicyGradientAgent(
        Box((0.0,), (1.0,)), Discrete(2), alpha=0.5, baseline=True, batch_episodes=4
    )
    loo = with_baseline._weights(returns)  # noqa: SLF001
    assert sum(loo) == pytest.approx(0.0)  # a leave-one-out baseline centres the weights
    assert loo[0] == pytest.approx(-6.0)
    assert loo[1] == pytest.approx(2.0)


def test_mean_variance_weights_follow_the_estimator() -> None:
    agent = MeanVariancePolicyGradientAgent(
        Box((0.0,), (1.0,)), Discrete(2), risk_aversion=0.5, batch_episodes=3
    )
    returns = [1.0, 2.0, 6.0]
    raw = []
    for r in returns:
        mu = (sum(returns) - r) / 2
        raw.append(r * (1 + 2 * 0.5 * mu) - 0.5 * r * r)
    expected = [w - (sum(raw) - w) / 2 for w in raw]
    assert agent._weights(returns) == pytest.approx(expected)  # noqa: SLF001
    assert agent.last_update["variance"] == pytest.approx(sum((r - 3.0) ** 2 for r in returns) / 2)


# ------------------------------------------------------------------------- exponential Q
def test_exponential_utility_q_converges_to_the_entropic_certainty_equivalent() -> None:
    env = TailBandit()
    beta = -1.0
    agent = _train(
        ExponentialUtilityQAgent,
        env,
        20000,
        1,
        beta=beta,
        alpha=0.01,
        epsilon_start=0.5,
        epsilon_end=0.5,
        gamma=0.9,
    )
    q_risky, q_safe = agent._q[(5,)]  # noqa: SLF001
    ce_risky = entropic_utility([1.5] * 9 + [-5.0], beta)  # -2.71, far below the mean 0.85
    assert q_risky == pytest.approx(ce_risky, abs=0.4)
    assert q_safe == pytest.approx(0.5, abs=0.1)
    assert agent.act((0.5,)) == 1
    neutral = _train(
        QLearningAgent,
        env,
        20000,
        1,
        alpha=0.01,
        epsilon_start=0.5,
        epsilon_end=0.5,
        gamma=0.9,
    )
    assert neutral.act((0.5,)) == 0  # the risk-neutral learner takes the tail risk


def test_exponential_utility_q_is_q_learning_for_small_beta_and_risk_seeking_for_positive() -> None:
    env = TailBandit()
    small = _train(
        ExponentialUtilityQAgent,
        env,
        3000,
        2,
        beta=1e-9,
        alpha=0.05,
        epsilon_start=0.5,
        epsilon_end=0.5,
    )
    plain = _train(QLearningAgent, env, 3000, 2, alpha=0.05, epsilon_start=0.5, epsilon_end=0.5)
    assert small._q[(5,)] == pytest.approx(plain._q[(5,)], rel=1e-5)  # noqa: SLF001
    seeking = _train(
        ExponentialUtilityQAgent,
        env,
        20000,
        1,
        beta=1.0,
        alpha=0.01,
        epsilon_start=0.5,
        epsilon_end=0.5,
    )
    assert seeking._q[(5,)][0] > 0.85  # noqa: SLF001  certainty equivalent above the mean


# ------------------------------------------------------------------------- persistence
@pytest.mark.parametrize("cls", RISK_AGENTS)
def test_round_trip_is_exact_and_training_is_deterministic(cls) -> None:
    env = TailBandit()
    params = {"batch_episodes": 8} if cls is not ExponentialUtilityQAgent else {}
    first = _train(cls, env, 60, 4, **params)
    again = _train(cls, env, 60, 4, **params)
    assert first.to_dict() == again.to_dict()
    data = json.loads(json.dumps(first.to_dict()))
    clone = Agent.from_dict(data)
    assert type(clone) is cls
    assert clone.to_dict() == first.to_dict()
    first.learn(env, 20, seed=9)
    clone.learn(env, 20, seed=9)
    assert clone.to_dict() == first.to_dict()


def test_validation_and_action_space_errors() -> None:
    box, disc = Box((0.0,), (1.0,)), Discrete(2)
    with pytest.raises(ValueError, match="alpha"):
        CVaRPolicyGradientAgent(box, disc, alpha=0.0)
    with pytest.raises(ValueError, match="batch_episodes"):
        CVaRPolicyGradientAgent(box, disc, batch_episodes=1)
    with pytest.raises(ValueError, match="risk_aversion"):
        MeanVariancePolicyGradientAgent(box, disc, risk_aversion=-1.0)
    with pytest.raises(ValueError, match="beta"):
        ExponentialUtilityQAgent(box, disc, beta=math.inf)
    with pytest.raises(ValueError, match="hidden"):
        CVaRPolicyGradientAgent(box, disc, hidden=(0,))
    with pytest.raises(ValueError, match="Discrete"):
        ExponentialUtilityQAgent(box, Box((0.0,), (1.0,)))
    agent = CVaRPolicyGradientAgent(box, Box((0.0,), (1.0,)))
    with pytest.raises(ValueError, match="discrete"):
        agent.action_probabilities((0.5,))
    data = CVaRPolicyGradientAgent(box, disc).to_dict()
    data["state"]["theta"] = [0.0]
    with pytest.raises(ValueError, match="malformed"):
        Agent.from_dict(data)


def test_policy_gradient_respects_action_masks() -> None:
    agent = CVaRPolicyGradientAgent(Box((0.0,), (1.0,)), Discrete(3), seed=1)
    for _ in range(50):
        assert agent.act((0.5,), (False, True, True), explore=True) in (1, 2)
