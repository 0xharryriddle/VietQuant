"""Pure-torch DQN variants: learning, distributional correctness, replay mechanics, persistence."""

from __future__ import annotations

import importlib.util
import json
import math
import random

import pytest

from vietquant.rl import Env
from vietquant.rl.agents import Agent, make_agent
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.spaces import Box, Discrete

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="the [drl] extra is not installed"
)

torch = pytest.importorskip("torch")
from vietquant.rl.torch_agents import (  # noqa: E402
    AGENT_CLASSES,
    TORCH_AGENTS,
    C51Agent,
    DoubleDQNAgent,
    NStepDQNAgent,
    PrioritizedDQNAgent,
    QRDQNAgent,
    SumTree,
    TorchDQNAgent,
)


class SignEnv(Env):
    """Ten steps; reward 1 when the action matches the sign shown.  Optimum 10, random 5."""

    id = "test/Sign-v0"
    observation_space = Box.uniform(-1.0, 1.0, 1)
    action_space = Discrete(2)
    observation_names = ("x",)
    action_names = ("neg", "pos")

    def __init__(self) -> None:
        self.rng, self.t, self.x = random.Random(0), 0, 1

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.t, self.x = 0, self.rng.choice([-1, 1])
        return (float(self.x),), {}

    def step(self, action):
        reward = float(action == (self.x > 0))
        self.t += 1
        self.x = self.rng.choice([-1, 1])
        return (float(self.x),), reward, self.t >= 10, False, {}


class ChainEnv(Env):
    """Move right five times in a row to be paid 1 at the end; any left move restarts."""

    id = "test/Chain-v0"
    observation_space = Box.uniform(0.0, 1.0, 1)
    action_space = Discrete(2)
    observation_names = ("position",)
    action_names = ("left", "right")

    def __init__(self) -> None:
        self.p = self.t = 0

    def reset(self, seed=None, options=None):
        self.p = self.t = 0
        return (0.0,), {}

    def step(self, action):
        self.t += 1
        self.p = self.p + 1 if action == 1 else 0
        goal = self.p >= 5
        return (self.p / 5,), float(goal), goal or self.t >= 30, False, {}


class RiskyEnv(Env):
    """One step.  Action 0 pays Uniform(0, 2) (mean 1); action 1 pays exactly 1."""

    id = "test/Risky-v0"
    observation_space = Box.uniform(0.0, 1.0, 1)
    action_space = Discrete(2)
    observation_names = ("c",)
    action_names = ("risky", "safe")

    def __init__(self) -> None:
        self.rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        return (0.0,), {}

    def step(self, action):
        return (0.0,), (self.rng.uniform(0.0, 2.0) if action == 0 else 1.0), True, False, {}


class MaskedEnv(Env):
    """Ten steps; action 1 pays.  Action 1 is invalid on even steps (and pays nothing then)."""

    id = "test/MaskedQ-v0"
    observation_space = Box.uniform(0.0, 1.0, 1)
    action_space = Discrete(3)
    observation_names = ("t",)
    action_names = ("a", "b", "c")

    def __init__(self) -> None:
        self.t, self.violations = 0, 0

    def reset(self, seed=None, options=None):
        self.t = 0
        return (0.0,), {}

    def action_mask(self):
        return (True, self.t % 2 == 1, True)

    def step(self, action):
        if not self.action_mask()[action]:
            self.violations += 1
        self.t += 1
        return (self.t / 10.0,), float(action == 1), self.t >= 10, False, {}


FAST = {
    "learning_starts": 50,
    "epsilon_decay_steps": 600,
    "hidden": [32],
    "v_min": -2.0,
    "v_max": 12.0,
}


def _agent(cls: type[TorchDQNAgent], env: Env, **params) -> TorchDQNAgent:
    return cls(env.observation_space, env.action_space, **{"seed": 1, **FAST, **params})


@pytest.mark.parametrize("name", TORCH_AGENTS)
def test_every_variant_learns_a_contextual_task(name: str) -> None:
    env = SignEnv()
    agent = _agent(AGENT_CLASSES[name], env)
    records = agent.learn(env, 80, seed=0)
    assert len(records) == 80 and agent.episodes_done == 80 and agent.steps_done == 800
    result = evaluate_policy(SignEnv(), agent.policy(), episodes=20, seed=500)
    assert result["mean_return"] >= 9.0  # optimum 10; a random policy scores about 5


def test_nstep_propagates_delayed_reward_through_a_chain() -> None:
    env = ChainEnv()
    agent = _agent(NStepDQNAgent, env, n_step=3, epsilon_decay_steps=800, learning_starts=50)
    agent.learn(env, 60, seed=0)
    result = evaluate_policy(ChainEnv(), agent.policy(), episodes=5, seed=0)
    assert result["mean_return"] == 1.0 and result["mean_steps"] == 5.0


def test_qr_quantiles_approximate_the_return_distribution_of_a_stochastic_reward() -> None:
    env = RiskyEnv()
    agent = _agent(
        QRDQNAgent, env, n_quantiles=16, kappa=0.05, lr=1e-3, batch_size=64, epsilon_decay_steps=500
    )
    agent.learn(env, 6000, seed=0)
    quantiles = agent.return_distribution((0.0,))
    # Uniform(0, 2): the quantile at fraction tau is 2 * tau, here at tau_i = (2i + 1) / 32
    true = [2.0 * (2 * i + 1) / 32 for i in range(16)]
    assert max(abs(a - b) for a, b in zip(quantiles[0], true, strict=True)) < 0.12
    assert quantiles[0] == sorted(quantiles[0]) or quantiles[0][0] < quantiles[0][-1] - 1.0
    # the safe action's return is a point mass at 1
    assert max(abs(q - 1.0) for q in quantiles[1]) < 0.08
    assert sum(quantiles[0]) / 16 == pytest.approx(1.0, abs=0.06)
    assert agent.q_values((0.0,))[0] == pytest.approx(1.0, abs=0.06)


def test_c51_distribution_has_the_right_mean_and_spread() -> None:
    env = RiskyEnv()
    agent = _agent(
        C51Agent, env, n_atoms=21, v_min=-0.5, v_max=2.5, lr=2e-3, epsilon_decay_steps=500
    )
    agent.learn(env, 5000, seed=0)
    probs = agent.return_distribution((0.0,))
    support = [-0.5 + 3.0 * i / 20 for i in range(21)]
    assert sum(probs[0]) == pytest.approx(1.0)
    mean = sum(p * z for p, z in zip(probs[0], support, strict=True))
    assert mean == pytest.approx(1.0, abs=0.08)
    inside = sum(p for p, z in zip(probs[0], support, strict=True) if 0.0 <= z <= 2.0)
    assert inside > 0.9  # reward lives in [0, 2]
    spread = math.sqrt(sum(p * (z - mean) ** 2 for p, z in zip(probs[0], support, strict=True)))
    assert 0.35 < spread < 0.8  # true std of Uniform(0, 2) is 0.577


def test_c51_projection_splits_mass_between_neighbouring_atoms() -> None:
    agent = C51Agent(
        SignEnv.observation_space, SignEnv.action_space, n_atoms=5, v_min=-1.0, v_max=1.0, seed=0
    )
    big = -30.0
    next_logits = torch.tensor([[big, big, 0.0, big, big]])  # all mass on atom z = 0
    # r = 0.3 -> Tz = 0.3 lies at atom coordinate 2.6: 0.4 to atom 2 and 0.6 to atom 3
    pred = torch.tensor([[big, big, math.log(0.4), math.log(0.6), big]])
    loss = agent._c51_loss(pred, next_logits, torch.tensor([0.3]), torch.tensor([1.0]))
    assert float(loss) == pytest.approx(-(0.4 * math.log(0.4) + 0.6 * math.log(0.6)), abs=1e-3)
    # an exact hit (Tz = 0.5 = atom 3) must keep all its mass, not lose it
    pred_hit = torch.tensor([[big, big, big, 0.0, big]])
    loss = agent._c51_loss(pred_hit, next_logits, torch.tensor([0.5]), torch.tensor([1.0]))
    assert float(loss) == pytest.approx(0.0, abs=1e-3)
    # clamping: Tz beyond v_max piles up on the last atom
    pred_top = torch.tensor([[big, big, big, big, 0.0]])
    loss = agent._c51_loss(pred_top, next_logits, torch.tensor([5.0]), torch.tensor([1.0]))
    assert float(loss) == pytest.approx(0.0, abs=1e-3)
    # a terminal step (no bootstrap) puts everything on the reward's atoms
    loss = agent._c51_loss(pred_hit, next_logits, torch.tensor([0.5]), torch.tensor([0.0]))
    assert float(loss) == pytest.approx(0.0, abs=1e-3)


def test_c51_target_at_v_max_stays_on_the_last_atom() -> None:
    # in float32, (v_max - v_min) / dz is a hair above 10 for this support: the target v_max
    # must still land on the last of the 11 atoms, not index past it
    agent = C51Agent(
        SignEnv.observation_space, SignEnv.action_space, n_atoms=11, v_min=-0.3, v_max=0.3, seed=0
    )
    next_logits = torch.zeros((1, 11))
    pred_top = torch.full((1, 11), -30.0)
    pred_top[0, 10] = 0.0
    loss = agent._c51_loss(pred_top, next_logits, torch.tensor([0.3]), torch.tensor([0.0]))
    assert float(loss) == pytest.approx(0.0, abs=1e-3)


def test_quantile_huber_loss_matches_a_direct_computation() -> None:
    agent = QRDQNAgent(
        SignEnv.observation_space, SignEnv.action_space, n_quantiles=3, kappa=1.0, seed=0
    )
    theta = torch.tensor([[0.0, 1.0, 3.0]])
    nxt = torch.tensor([[0.5, 2.0, 2.5]])
    reward, boot = torch.tensor([0.5]), torch.tensor([0.8])
    got = float(agent._qr_loss(theta, nxt, reward, boot))
    taus = [(i + 0.5) / 3 for i in range(3)]
    target = [0.5 + 0.8 * v for v in (0.5, 2.0, 2.5)]
    expected = 0.0
    for i, tau in enumerate(taus):
        for tj in target:
            u = tj - theta[0, i].item()
            huber = 0.5 * u * u if abs(u) <= 1.0 else abs(u) - 0.5
            expected += abs(tau - (1.0 if u < 0 else 0.0)) * huber / 3.0
    assert got == pytest.approx(expected, rel=1e-5)


def test_nstep_transitions_hold_discounted_returns_and_flush_at_episode_end() -> None:
    class Four(Env):
        id = "test/Four-v0"
        observation_space = Box.uniform(0.0, 1.0, 1)
        action_space = Discrete(2)
        observation_names = ("t",)
        action_names = ("a", "b")

        def __init__(self) -> None:
            self.t = 0

        def reset(self, seed=None, options=None):
            self.t = 0
            return (0.0,), {}

        def step(self, action):
            self.t += 1
            return (self.t / 4,), 1.0, self.t >= 4, False, {}

    env = Four()
    agent = _agent(NStepDQNAgent, env, n_step=3, gamma=0.5, learning_starts=10**9)
    agent.learn(env, 1, seed=0)
    items = agent._replay.items
    returns = [item[2] for item in items]
    discounts = [item[5] for item in items]
    dones = [item[4] for item in items]
    assert returns == pytest.approx([1.75, 1.75, 1.5, 1.0])
    assert discounts == pytest.approx([0.125, 0.125, 0.25, 0.5])
    assert dones == [0.0, 1.0, 1.0, 1.0]
    assert [item[3][0] for item in items] == pytest.approx(
        [0.5, 1.0, 1.0, 1.0]
    )  # scaled to [-1, 1]


def test_replay_samples_are_in_proportion_to_priority() -> None:
    tree = SumTree(5)
    for i, p in enumerate([1.0, 0.0, 3.0, 4.0, 2.0]):
        tree.set(i, p)
    assert tree.total == 10.0
    assert [tree.find(x) for x in (0.5, 1.5, 3.9, 4.0, 7.9, 8.0, 9.99)] == [0, 2, 2, 3, 3, 4, 4]
    rng = random.Random(0)
    counts = [0] * 5
    for _ in range(20_000):
        counts[tree.find(rng.random() * tree.total)] += 1
    assert counts[1] == 0
    assert [c / 20_000 for c in counts] == pytest.approx([0.1, 0.0, 0.3, 0.4, 0.2], abs=0.01)
    with pytest.raises(IndexError):
        tree.set(5, 1.0)


def test_prioritised_replay_updates_priorities_and_anneals_beta() -> None:
    env = SignEnv()
    agent = _agent(PrioritizedDQNAgent, env, learning_starts=20, epsilon_decay_steps=100)
    assert agent.beta == pytest.approx(0.4)
    agent.learn(env, 15, seed=0)
    assert agent.beta == pytest.approx(1.0)
    replay = agent._replay
    leaves = [replay.tree.get(i) for i in range(len(replay))]
    assert len({round(v, 9) for v in leaves}) > 3  # priorities moved away from the initial value
    assert replay.max_priority > 1.0 or max(leaves) > 0


def _bootstrap_loss(cls: type[TorchDQNAgent]) -> float:
    """Loss on one transition (action 0, reward 0) with hand-set networks.

    Online net values the actions [0, 2], target net [5, 1].  Vanilla DQN bootstraps from
    max target = 5 (Huber(5 - 0) = 4.5); Double DQN picks action 1 with the online net and
    evaluates it with the target net: 1 (Huber(1 - 0) = 0.5).
    """
    agent = _agent(cls, SignEnv(), learning_starts=10**9, batch_size=1)
    with torch.no_grad():
        for net, bias in ((agent._target, [5.0, 1.0]), (agent._online, [0.0, 2.0])):
            for p in net.parameters():
                p.zero_()
            net.advantage.bias.copy_(torch.tensor(bias))
    agent._replay = agent._new_replay()
    agent._replay.add(([0.0], 0, 0.0, [0.0], 0.0, 1.0, (True, True)))
    return agent._update()


def test_double_dqn_selects_with_the_online_net_and_evaluates_with_the_target() -> None:
    assert _bootstrap_loss(TorchDQNAgent) == pytest.approx(4.5)
    assert _bootstrap_loss(DoubleDQNAgent) == pytest.approx(0.5)


def test_masked_actions_are_never_chosen_nor_bootstrapped_from() -> None:
    env = MaskedEnv()
    agent = _agent(AGENT_CLASSES["torch:double_dqn"], env, epsilon_decay_steps=300)
    agent.learn(env, 60, seed=0)
    greedy = agent.policy()
    obs, info = env.reset(seed=0)
    for _ in range(10):
        action = greedy(obs, {"action_mask": env.action_mask()})
        assert env.action_mask()[action]
        obs, *_ = env.step(action)
    # exploring actions respect the mask too
    env.reset(seed=0)
    for _ in range(40):
        assert env.action_mask()[agent.act((0.0,), env.action_mask(), explore=True)]
    with pytest.raises(ValueError, match="mask"):
        agent.act((0.0,), (True, False))


def test_training_is_deterministic_and_seed_dependent() -> None:
    def trained(seed: int, learn_seed: int = 0) -> list[float]:
        env = SignEnv()
        agent = _agent(AGENT_CLASSES["torch:rainbow_lite"], env, seed=seed)
        agent.learn(env, 20, seed=learn_seed)
        return agent.q_values((1.0,)) + agent.q_values((-1.0,))

    assert trained(1) == trained(1)
    assert trained(1) != trained(2)
    assert trained(1) != trained(1, learn_seed=3)


def test_snapshot_round_trip_acts_identically_and_keeps_counters() -> None:
    env = SignEnv()
    agent = _agent(AGENT_CLASSES["torch:rainbow_lite"], env)
    agent.learn(env, 15, seed=0)
    data = json.loads(json.dumps(agent.to_dict()))
    assert data["type"] == "torch:rainbow_lite"
    clone = type(agent)(agent.observation_space, agent.action_space, **data["params"])
    clone._low, clone._high = data["state"]["low"], data["state"]["high"]
    clone._load_state(data["state"])
    assert clone.steps_done == agent.steps_done and clone.updates_done == agent.updates_done
    for x in (-1.0, -0.3, 0.4, 1.0):
        assert clone.q_values((x,)) == agent.q_values((x,))
    assert Agent.from_dict(data).q_values((1.0,)) == agent.q_values((1.0,))
    broken = dict(data["state"], online_b64="AAAA")
    with pytest.raises(ValueError, match="malformed"):
        clone._load_state(broken)
    with pytest.raises(ValueError, match="version"):
        clone._load_state(dict(data["state"], torch_version=99))


def test_validation_errors_and_presets() -> None:
    obs, act = SignEnv.observation_space, SignEnv.action_space
    with pytest.raises(ValueError, match="Discrete"):
        TorchDQNAgent(obs, Box.uniform(-1, 1, 1))
    for bad in (
        {"gamma": 1.5},
        {"n_step": 0},
        {"hidden": []},
        {"distribution": "iqn"},
        {"v_min": 1.0, "v_max": 1.0},
        {"double": 1},
        {"epsilon_start": 0.1, "epsilon_end": 0.5},
        {"lr": 0.0},
    ):
        with pytest.raises(ValueError):
            TorchDQNAgent(obs, act, **bad)
    with pytest.raises(ValueError, match="fixes double"):
        DoubleDQNAgent(obs, act, double=False)
    with pytest.raises(ValueError, match="fixes distribution"):
        C51Agent(obs, act, distribution="qr")
    agent = make_agent_like(DoubleDQNAgent)
    assert agent.double and not agent.dueling
    assert NStepDQNAgent(obs, act).n_step == 3
    with pytest.raises(ValueError, match="unbounded|bounds"):
        TorchDQNAgent(Box((-math.inf,), (math.inf,)), act, bounds=None)


def make_agent_like(cls: type[TorchDQNAgent]) -> TorchDQNAgent:
    return cls(SignEnv.observation_space, SignEnv.action_space)


def test_agents_work_with_the_stock_make_agent() -> None:
    agent = make_agent("torch:double_dqn", SignEnv(), seed=2)
    assert isinstance(agent, DoubleDQNAgent)


def test_torch_global_state_is_restored_after_training() -> None:
    env = SignEnv()
    agent = _agent(TorchDQNAgent, env)
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    agent.learn(env, 3, seed=0)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    # agent construction forks the RNG: it must not consume the caller's stream
    torch.manual_seed(123)
    _agent(TorchDQNAgent, env, seed=9)
    assert torch.equal(torch.rand(1), expected)
