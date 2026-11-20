"""A2C, natural A2C and PPO: exact gradients, GAE, and convergence to known optima."""

from __future__ import annotations

import json
import math
import random

import pytest

from vietquant.rl.agents import Agent
from vietquant.rl.core import Env
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.policy_gradient import A2CAgent, PolicyNet, PPOAgent, gae
from vietquant.rl.spaces import Box, Discrete


# ------------------------------------------------------------------------- exact gradients
def _numeric_grad(f, theta: list[float], h: float = 1e-6) -> list[float]:
    out = []
    for i in range(len(theta)):
        up, down = list(theta), list(theta)
        up[i] += h
        down[i] -= h
        out.append((f(up) - f(down)) / (2 * h))
    return out


@pytest.mark.parametrize("hidden", [(), (5,), (4, 3)])
def test_discrete_policy_gradient_matches_finite_differences(hidden) -> None:
    net = PolicyNet(3, Discrete(4), hidden)
    rng = random.Random(1)
    theta = [rng.gauss(0.0, 0.7) for _ in range(net.n_params)]
    x, action, mask = [0.3, -0.8, 0.5], 2, (True, True, True, False)

    def log_prob(t: list[float]) -> float:
        out, _ = net.forward(t, x)
        return net.log_prob(t, out, action, mask)

    def entropy(t: list[float]) -> float:
        out, _ = net.forward(t, x)
        return net.entropy(t, out, mask)

    out, acts = net.forward(theta, x)
    grad = [0.0] * net.n_params
    net.accumulate(theta, acts, out, action, mask, 1.7, 0.0, grad)
    assert grad == pytest.approx([1.7 * g for g in _numeric_grad(log_prob, theta)], abs=1e-6)
    grad = [0.0] * net.n_params
    net.accumulate(theta, acts, out, action, mask, 0.0, 0.9, grad)
    assert grad == pytest.approx([0.9 * g for g in _numeric_grad(entropy, theta)], abs=1e-6)


@pytest.mark.parametrize("hidden", [(), (6,)])
def test_gaussian_policy_gradient_matches_finite_differences(hidden) -> None:
    net = PolicyNet(2, Box((-1.0, -1.0), (1.0, 1.0)), hidden, init_std=0.4)
    rng = random.Random(2)
    theta = [rng.gauss(0.0, 0.5) for _ in range(net.n_net)] + [math.log(0.4), math.log(0.7)]
    x, action = [0.6, -0.2], [0.35, -0.9]

    def log_prob(t: list[float]) -> float:
        out, _ = net.forward(t, x)
        return net.log_prob(t, out, action, None)

    def entropy(t: list[float]) -> float:
        out, _ = net.forward(t, x)
        return net.entropy(t, out, None)

    out, acts = net.forward(theta, x)
    grad = [0.0] * net.n_params
    net.accumulate(theta, acts, out, action, None, 2.0, 0.5, grad)
    numeric = [
        2.0 * a + 0.5 * b
        for a, b in zip(_numeric_grad(log_prob, theta), _numeric_grad(entropy, theta), strict=True)
    ]
    assert grad == pytest.approx(numeric, abs=1e-6)


def test_gaussian_log_prob_matches_the_normal_density() -> None:
    net = PolicyNet(1, Box((-1.0,), (1.0,)), init_std=0.5)
    theta = net.init(random.Random(0))
    out, _ = net.forward(theta, [0.0])
    expected = -0.5 * (0.3 / 0.5) ** 2 - math.log(0.5) - 0.5 * math.log(2 * math.pi)
    assert net.log_prob(theta, out, [0.3], None) == pytest.approx(expected)
    assert net.entropy(theta, out, None) == pytest.approx(
        0.5 * math.log(2 * math.pi * math.e * 0.25)
    )


def test_gae_matches_the_definition() -> None:
    rewards, values, last = [1.0, 0.0, 2.0], [0.5, 0.4, 0.3], 0.7
    g, lam = 0.9, 0.8
    deltas = [
        1.0 + g * 0.4 - 0.5,
        0.0 + g * 0.3 - 0.4,
        2.0 + g * 0.7 - 0.3,
    ]
    expected = [
        deltas[0] + g * lam * deltas[1] + (g * lam) ** 2 * deltas[2],
        deltas[1] + g * lam * deltas[2],
        deltas[2],
    ]
    assert gae(rewards, values, last, g, lam) == pytest.approx(expected)
    # lam = 1: Monte-Carlo advantage with bootstrap; lam = 0: one-step TD error
    mc = [1.0 + g * 0.0 + g * g * 2.0 + g**3 * 0.7 - 0.5]
    assert gae(rewards, values, last, g, 1.0)[0] == pytest.approx(mc[0])
    assert gae(rewards, values, last, g, 0.0) == pytest.approx(deltas)


# ------------------------------------------------------------------------- environments
class Merton(Env):
    """Log-utility investment: each step puts a fraction f of wealth in a risky asset.

    The asset returns +50 % with probability 0.65 and -50 % otherwise; the reward is the log
    growth ``log(1 + f x)``.  The growth-optimal (Kelly / Merton) fraction maximises
    ``0.65 log(1 + f/2) + 0.35 log(1 - f/2)``: ``f* = (p b_u + q b_d) / (-b_u b_d) = 0.6``.
    """

    id = "test/Merton-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Box((0.0,), (1.0,))
    observation_names = ("const",)
    action_names = ("fraction",)
    P_UP, UP, DOWN = 0.65, 0.5, -0.5

    def __init__(self, horizon: int = 4) -> None:
        self.horizon = horizon
        self._rng = random.Random(0)

    @classmethod
    def growth(cls, f: float) -> float:
        return cls.P_UP * math.log(1 + f * cls.UP) + (1 - cls.P_UP) * math.log(1 + f * cls.DOWN)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"merton/{seed}")  # independent of the agent's stream
        self._t = 0
        return (0.5,), {}

    def step(self, action):
        outcome = self.UP if self._rng.random() < self.P_UP else self.DOWN
        self._t += 1
        return (0.5,), math.log(1 + action[0] * outcome), self._t >= self.horizon, False, {}


class Chain(Env):
    """Five states, random start in 0..3; right reaches state 4 (+1, terminal), -0.05 per step."""

    id = "test/Chain-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Discrete(2)
    observation_names = ("s",)
    action_names = ("left", "right")

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"chain/{seed}")
        self._s, self._t = self._rng.randrange(4), 0
        return (self._s / 4.0,), {}

    def step(self, action):
        self._s = max(0, self._s + (1 if action == 1 else -1))
        self._t += 1
        done = self._s == 4
        return (self._s / 4.0,), (1.0 if done else -0.05), done, self._t >= 30, {}


class Xor(Env):
    """Reward 1 for action 1 iff the two signs agree: not linearly separable."""

    id = "test/Xor-v0"
    observation_space = Box((-1.0, -1.0), (1.0, 1.0))
    action_space = Discrete(2)
    observation_names = ("a", "b")
    action_names = ("zero", "one")

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"xor/{seed}")
        self._c = (self._rng.choice((-1.0, 1.0)), self._rng.choice((-1.0, 1.0)))
        return self._c, {}

    def step(self, action):
        want = 1 if self._c[0] * self._c[1] > 0 else 0
        return self._c, (1.0 if action == want else 0.0), True, False, {}


class Horizon(Env):
    """One step, reward 1, then ends: terminated or truncated (a time limit)."""

    id = "test/Horizon-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Discrete(2)
    observation_names = ("o",)
    action_names = ("a", "b")

    def __init__(self, truncate: bool) -> None:
        self.truncate = truncate

    def reset(self, seed=None, options=None):
        return (0.5,), {}

    def step(self, action):
        return (0.5,), 1.0, not self.truncate, self.truncate, {}


# ------------------------------------------------------------------------- convergence
MERTON = {
    "ppo": (PPOAgent, {"lr": 0.03, "gamma": 0.5}, 2500),
    "a2c": (A2CAgent, {"lr": 0.01, "gamma": 0.5, "n_steps": 512}, 10000),
    "natural_a2c": (
        A2CAgent,
        {"natural": True, "gamma": 0.5, "n_steps": 256, "max_kl": 0.003},
        6000,
    ),
}


@pytest.mark.parametrize("name", sorted(MERTON))
def test_gaussian_policy_finds_the_kelly_fraction(name: str) -> None:
    cls, params, episodes = MERTON[name]
    env = Merton()
    fractions = []
    for seed in (1, 2):
        agent = cls(env.observation_space, env.action_space, seed=seed, **params)
        agent.learn(env, episodes, seed=seed)
        fractions.append(agent.act((0.5,))[0])
    f_star = max((i / 1000 for i in range(1001)), key=Merton.growth)
    print(f"{name}: learned fractions {fractions}, optimum {f_star:.3f}")
    assert f_star == pytest.approx(0.6, abs=1e-3)
    for f in fractions:
        assert f == pytest.approx(0.6, abs=0.12)
        # the growth lost by being this far off is a small fraction of the optimum's
        assert Merton.growth(f) > 0.97 * Merton.growth(0.6)
    # betting everything (risk neutral) or nothing is clearly worse
    assert Merton.growth(1.0) < Merton.growth(fractions[0]) and Merton.growth(0.0) == 0.0


def _optimal_chain_return() -> float:
    return sum(1.0 - 0.05 * (4 - s - 1) for s in range(4)) / 4.0  # 4 - s steps, last pays 1


@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (PPOAgent, {"lr": 0.05, "batch_steps": 256, "minibatch": 64}),
        (A2CAgent, {"lr": 0.05, "n_steps": 64}),
        (A2CAgent, {"natural": True, "n_steps": 64, "max_kl": 0.02}),
    ],
)
def test_softmax_policy_solves_a_small_mdp(cls, params) -> None:
    env = Chain()
    agent = cls(env.observation_space, env.action_space, seed=1, **params)
    agent.learn(env, 300, seed=1)
    result = evaluate_policy(env, agent.policy(), episodes=40, seed=100)
    optimal = evaluate_policy(env, lambda o, info=None: 1, episodes=40, seed=100)["mean_return"]
    assert optimal == pytest.approx(_optimal_chain_return(), abs=0.1)
    print(f"{agent.name}: return {result['mean_return']:.3f} vs optimal {optimal:.3f}")
    assert result["mean_return"] >= optimal - 0.05
    assert all(agent.act((s / 4.0,)) == 1 for s in range(4))
    assert agent.value((0.0,)) > agent.value((0.75,)) - 1.5  # critic is finite and ordered sanely


def test_a_hidden_layer_learns_a_nonlinear_policy_and_a_linear_one_cannot() -> None:
    env = Xor()
    deep = PPOAgent(
        env.observation_space,
        env.action_space,
        hidden=(8,),
        lr=0.03,
        batch_steps=256,
        minibatch=64,
        seed=1,
    )
    deep.learn(env, 1500, seed=1)
    flat = PPOAgent(
        env.observation_space, env.action_space, lr=0.03, batch_steps=256, minibatch=64, seed=1
    )
    flat.learn(env, 1500, seed=1)
    deep_score = evaluate_policy(env, deep.policy(), episodes=100, seed=100)["mean_return"]
    flat_score = evaluate_policy(env, flat.policy(), episodes=100, seed=100)["mean_return"]
    print(f"xor: hidden=(8,) {deep_score:.2f}, linear {flat_score:.2f}")
    assert deep_score > 0.95
    assert flat_score < 0.8  # a linear policy gets at most 3 of the 4 sign patterns right


def test_truncation_bootstraps_and_termination_does_not() -> None:
    """With gamma 0.5 the value is 1 / (1 - gamma) = 2 if the task goes on, 1 if it ends."""
    values = {}
    for truncate in (False, True):
        env = Horizon(truncate)
        agent = A2CAgent(
            env.observation_space, env.action_space, gamma=0.5, lam=0.0, lr_critic=0.05, n_steps=8
        )
        agent.learn(env, 3000, seed=0)
        values[truncate] = agent.value((0.5,))
    assert values[False] == pytest.approx(1.0, abs=0.1)
    assert values[True] == pytest.approx(2.0, abs=0.25)


# ------------------------------------------------------------------------- contract
@pytest.mark.parametrize(
    ("cls", "params"),
    [
        (A2CAgent, {"n_steps": 16, "hidden": (4,)}),
        (A2CAgent, {"n_steps": 16, "natural": True}),
        (PPOAgent, {"batch_steps": 32, "minibatch": 8, "hidden": (4,)}),
    ],
)
@pytest.mark.parametrize("space", ["discrete", "box"])
def test_round_trip_and_determinism(cls, params, space) -> None:
    env = Chain() if space == "discrete" else Merton()

    def trained() -> Agent:
        agent = cls(env.observation_space, env.action_space, seed=3, **params)
        agent.learn(env, 30, seed=5)
        return agent

    first, again = trained(), trained()
    assert first.to_dict() == again.to_dict()
    clone = Agent.from_dict(json.loads(json.dumps(first.to_dict())))
    assert type(clone) is cls and clone.to_dict() == first.to_dict()
    assert clone.act((0.5,)) == first.act((0.5,))
    first.learn(env, 10, seed=8)
    clone.learn(env, 10, seed=8)
    assert clone.to_dict() == first.to_dict()


def test_masks_are_respected_in_acting_and_in_training() -> None:
    class Masked(Chain):
        def action_mask(self):
            return (False, True)

        def step(self, action):
            assert action == 1, "masked action was taken"
            return super().step(action)

    env = Masked()
    for cls in (A2CAgent, PPOAgent):
        agent = cls(env.observation_space, env.action_space, seed=1)
        agent.learn(env, 20, seed=1)
        assert agent.act((0.25,), (False, True), explore=True) == 1
        assert agent.act((0.25,), (True, False)) == 0


def test_validation() -> None:
    obs, act = Box((0.0,), (1.0,)), Discrete(2)
    for cls, bad in (
        (A2CAgent, {"lr": 0.0}),
        (A2CAgent, {"lam": 1.5}),
        (A2CAgent, {"n_steps": 0}),
        (A2CAgent, {"natural": "yes"}),
        (A2CAgent, {"max_kl": 0.0}),
        (A2CAgent, {"hidden": (0,)}),
        (A2CAgent, {"max_grad_norm": -1.0}),
        (PPOAgent, {"clip": 0.0}),
        (PPOAgent, {"batch_steps": 0}),
        (PPOAgent, {"normalize_advantage": 1}),
        (PPOAgent, {"target_kl": -0.1}),
        (PPOAgent, {"gamma": 1.1}),
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            cls(obs, act, **bad)
    data = PPOAgent(obs, act).to_dict()
    data["state"]["theta"] = [0.0]
    with pytest.raises(ValueError, match="malformed"):
        Agent.from_dict(data)
    with pytest.raises(ValueError, match="mask"):
        PPOAgent(obs, act).act((0.5,), (True,))
