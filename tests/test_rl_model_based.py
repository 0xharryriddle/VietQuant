"""Model-based agents: Dyna-Q sample efficiency and model-predictive control on an LQ problem."""

from __future__ import annotations

import json
import random

import pytest

from vietquant.rl.agents import Agent, QLearningAgent
from vietquant.rl.core import Env
from vietquant.rl.evaluate import compare_policies
from vietquant.rl.model_based import DynaQAgent, LinearGaussianMPCAgent, _Ridge, _solve
from vietquant.rl.spaces import Box, Discrete


class Chain(Env):
    """Walk right from state 0 to state n-1 (reward 1, terminal); left is the wrong way."""

    id = "test/Chain-v0"
    observation_names = ("s",)
    action_names = ("left", "right")

    def __init__(self, n: int = 12) -> None:
        self.n = n
        self.observation_space = Box((0.0,), (1.0,))
        self.action_space = Discrete(2)

    def reset(self, seed=None, options=None):
        self._s = self._t = 0
        return (0.0,), {}

    def step(self, action):
        self._s = min(max(self._s + (1 if action == 1 else -1), 0), self.n - 1)
        self._t += 1
        done = self._s == self.n - 1
        return (self._s / (self.n - 1),), (1.0 if done else 0.0), done, self._t >= 100, {}


def _steps_to_optimal(cls, seed: int, **params) -> int:
    """Real environment steps until the greedy policy is 'right' in every non-terminal state."""
    env = Chain()
    agent = cls(
        env.observation_space,
        env.action_space,
        bins=env.n,
        alpha=0.5,
        gamma=0.95,
        epsilon_start=0.1,
        epsilon_end=0.1,
        seed=seed,
        **params,
    )
    steps, first = [0], [None]

    def check(record) -> None:
        steps[0] += record["steps"]
        optimal = all(agent.act((i / (env.n - 1),)) == 1 for i in range(env.n - 1))
        if first[0] is None and optimal:
            first[0] = steps[0]

    agent.learn(env, 80, seed=seed, callback=check)
    assert first[0] is not None, "never reached the optimal policy"
    return first[0]


def test_dyna_q_needs_far_fewer_real_samples_than_q_learning() -> None:
    q = [_steps_to_optimal(QLearningAgent, s) for s in range(5)]
    dyna = [_steps_to_optimal(DynaQAgent, s, planning_steps=20) for s in range(5)]
    print(f"real steps to the optimal policy  q_learning={q}  dyna_q(20)={dyna}")
    assert sum(dyna) < 0.5 * sum(q)
    assert sorted(dyna)[2] < sorted(q)[2]  # median
    assert all(d < 1.0 * x for d, x in zip(dyna, q, strict=True))


def test_dyna_q_without_planning_is_q_learning_exactly() -> None:
    env = Chain(6)
    params = {"bins": 6, "alpha": 0.4, "gamma": 0.9, "epsilon_start": 0.3, "seed": 3}
    dyna = DynaQAgent(env.observation_space, env.action_space, planning_steps=0, **params)
    plain = QLearningAgent(env.observation_space, env.action_space, **params)
    dyna.learn(env, 15, seed=5)
    plain.learn(env, 15, seed=5)
    assert dyna._q == plain._q  # noqa: SLF001
    assert dyna.model_size > 0


def test_dyna_q_model_is_a_sample_model_and_planning_uses_the_bonus() -> None:
    space = Box((0.0,), (1.0,))
    agent = DynaQAgent(
        space, Discrete(2), bins=4, alpha=1.0, gamma=0.5, planning_steps=1, kappa=0.1, seed=1
    )
    s, t = (0,), (1,)
    agent._record(s, 0, 2.0, t)  # noqa: SLF001
    agent._record(s, 0, 4.0, None)  # noqa: SLF001
    entry = agent._model[(s, 0)]  # noqa: SLF001
    assert entry[0] == 2 and entry[1] == 6.0 and entry[3] == {t: 1, None: 1}
    # next state values and a stale pair: target = mean reward + kappa sqrt(tau) + gamma V(s')
    agent._q[t] = [0.0, 0.0]  # noqa: SLF001
    agent.real_steps = 100  # entry last tried at real step 0 -> tau = 100
    q_before = agent._q.get(s, [0.0, 0.0])[0]  # noqa: SLF001
    outcomes = set()
    for _ in range(40):
        agent._q[s] = [q_before, 0.0]  # noqa: SLF001
        agent._plan()  # noqa: SLF001
        outcomes.add(round(agent._q[s][0], 9))  # noqa: SLF001
    expected_terminal = 3.0 + 0.1 * 10.0  # alpha = 1: Q = mean reward + bonus (+ 0 bootstrap)
    assert outcomes == {round(expected_terminal, 9)}  # both outcomes share reward 3.0, V(t) = 0


def test_dyna_q_planning_bootstrap_respects_action_masks() -> None:
    agent = DynaQAgent(
        Box((0.0,), (1.0,)), Discrete(2), bins=4, alpha=1.0, gamma=1.0, planning_steps=1, seed=1
    )
    s, t = (0,), (1,)
    agent._record(s, 0, 0.0, t)  # noqa: SLF001
    agent._q[t] = [1.0, 50.0]  # noqa: SLF001
    agent._masks[t] = (True, False)  # noqa: SLF001
    agent._plan()  # noqa: SLF001
    assert agent._q[s][0] == 1.0  # noqa: SLF001  the masked 50 is never bootstrapped


def test_dyna_q_round_trip_json() -> None:
    env = Chain(6)
    agent = DynaQAgent(
        env.observation_space, env.action_space, bins=6, planning_steps=5, kappa=0.01, seed=2
    )
    agent.learn(env, 10, seed=1)
    data = json.loads(json.dumps(agent.to_dict()))
    clone = Agent.from_dict(data)
    assert isinstance(clone, DynaQAgent) and clone.to_dict() == agent.to_dict()
    agent.learn(env, 5, seed=3)
    clone.learn(env, 5, seed=3)
    assert clone.to_dict() == agent.to_dict()


def test_dyna_q_validation() -> None:
    space = Box((0.0,), (1.0,))
    with pytest.raises(ValueError, match="planning_steps"):
        DynaQAgent(space, Discrete(2), planning_steps=-1)
    with pytest.raises(ValueError, match="kappa"):
        DynaQAgent(space, Discrete(2), kappa=-0.1)
    with pytest.raises(ValueError, match="Discrete"):
        DynaQAgent(space, Box((0.0,), (1.0,)))


# ------------------------------------------------------------------------- linear algebra
def test_solve_and_ridge_recover_known_coefficients() -> None:
    a = [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]]
    x = _solve(a, [[1.0], [2.0], [3.0]])
    for row, rhs in zip(a, (1.0, 2.0, 3.0), strict=True):
        assert sum(r * v[0] for r, v in zip(row, x, strict=True)) == pytest.approx(rhs)
    with pytest.raises(ValueError, match="singular"):
        _solve([[1.0, 2.0], [2.0, 4.0]], [[1.0], [1.0]])
    rng = random.Random(1)
    model = _Ridge(3, 2, 1e-9)
    for _ in range(500):
        x = [1.0, rng.uniform(-1, 1), rng.uniform(-1, 1)]
        y = [0.5 + 2.0 * x[1] - x[2] + rng.gauss(0, 0.1), -1.0 * x[2]]
        model.add(x, y)
    model.fit()
    assert model.coef[0][0] == pytest.approx(0.5, abs=0.02)
    assert model.coef[1][0] == pytest.approx(2.0, abs=0.05)
    assert model.coef[2][0] == pytest.approx(-1.0, abs=0.05)
    assert model.noise[0] == pytest.approx(0.1, abs=0.02)
    assert model.noise[1] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------------- MPC
class LQ(Env):
    """``x' = 0.9 x + 0.5 u + 0.05 N(0, 1)``, reward ``-(x^2 + 0.1 u^2)``, 20 steps."""

    id = "test/LQ-v0"
    observation_space = Box((-5.0,), (5.0,))
    action_space = Box((-3.0,), (3.0,))
    observation_names = ("x",)
    action_names = ("u",)

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"lq/{seed}")
        self._x, self._t = self._rng.uniform(-1.5, 1.5), 0
        return (self._x,), {}

    def step(self, action):
        u = action[0]
        reward = -(self._x**2 + 0.1 * u * u)
        self._x = min(max(0.9 * self._x + 0.5 * u + 0.05 * self._rng.gauss(0, 1), -5.0), 5.0)
        self._t += 1
        return (self._x,), reward, self._t >= 20, False, {}


def _lqr_gain() -> float:
    """Stationary LQR gain for the discounted-free problem, by iterating the Riccati equation."""
    p = 0.0
    for _ in range(1000):
        k = 0.5 * p * 0.9 / (0.1 + 0.25 * p)
        p = 1.0 + 0.81 * p - 0.9 * 0.5 * p * k
    return 0.5 * p * 0.9 / (0.1 + 0.25 * p)


MPC_PARAMS = {"horizon": 6, "n_candidates": 40, "iterations": 6, "gamma": 1.0}


def _train_mpc(seed: int = 1, episodes: int = 8) -> LinearGaussianMPCAgent:
    env = LQ()
    agent = LinearGaussianMPCAgent(
        env.observation_space, env.action_space, seed=seed, warmup_episodes=3, **MPC_PARAMS
    )
    agent.learn(env, episodes, seed=seed)
    return agent


def test_mpc_learns_the_linear_dynamics_and_approaches_lqr() -> None:
    env, agent = LQ(), _train_mpc()
    model = agent.model()
    # unit coordinates: u = x / 5, a = u_env / 3  =>  A = 0.9, B = 0.5 * 3 / 5 = 0.3
    assert model["A"][0][0] == pytest.approx(0.9, abs=0.03)
    assert model["B"][0][0] == pytest.approx(0.3, abs=0.02)
    assert abs(model["c"][0]) < 0.01
    assert model["noise_std"][0] == pytest.approx(0.05 / 5, abs=0.006)
    gain = _lqr_gain()
    table = compare_policies(
        env,
        {
            "lqr": lambda o, info=None: (max(-3.0, min(3.0, -gain * o[0])),),
            "mpc": agent.policy(),
            "zero": lambda o, info=None: (0.0,),
        },
        episodes=8,
        seed=50,
        baseline="zero",
    )
    returns = dict(zip(table["policy"], table["mean_return"], strict=True))
    print(f"LQ returns over 8 episodes: {returns}  (LQR gain {gain:.3f})")
    assert returns["mpc"] > returns["lqr"] * 1.12  # costs are negative: within 12 % of optimal
    assert returns["mpc"] > 2.0 * returns["zero"]  # the do-nothing controller is far worse


def test_mpc_policy_is_a_pure_function_of_the_observation() -> None:
    agent = _train_mpc(episodes=5)
    before = json.dumps(agent.to_dict())
    first = agent.act((1.2,))
    assert agent.act((1.2,)) == first
    assert json.dumps(agent.to_dict()) == before  # planning for evaluation leaves no trace
    assert agent.act((-1.2,))[0] > 0.0 > first[0]  # pushes the state back toward 0


def test_mpc_round_trip_and_training_is_deterministic() -> None:
    first, again = _train_mpc(episodes=5), _train_mpc(episodes=5)
    assert first.to_dict() == again.to_dict()
    clone = Agent.from_dict(json.loads(json.dumps(first.to_dict())))
    assert isinstance(clone, LinearGaussianMPCAgent)
    assert clone.model() == first.model()
    assert clone.act((0.7,)) == first.act((0.7,))


def test_mpc_validation_and_unfitted_behaviour() -> None:
    obs, act = Box((-1.0,), (1.0,)), Box((-1.0,), (1.0,))
    with pytest.raises(ValueError, match="Box"):
        LinearGaussianMPCAgent(obs, Discrete(2))
    with pytest.raises(ValueError, match="horizon"):
        LinearGaussianMPCAgent(obs, act, horizon=0)
    with pytest.raises(ValueError, match="reward_model"):
        LinearGaussianMPCAgent(obs, act, reward_model="cubic")
    with pytest.raises(ValueError, match="elite_frac"):
        LinearGaussianMPCAgent(obs, act, elite_frac=0.0)
    agent = LinearGaussianMPCAgent(obs, act)
    with pytest.raises(ValueError, match="not fitted"):
        agent.model()
    assert agent.act((0.3,)) == (0.0,)  # no model yet: do nothing (greedy)
    with pytest.raises(ValueError, match="mask"):
        agent.act((0.3,), (True,))
