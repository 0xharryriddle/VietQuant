"""Wrappers keep the environment contract and do exactly the one thing they promise."""

from __future__ import annotations

import json
import math
import random
import statistics

import pytest

from vietquant.rl.core import Env, check_env
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.wrappers import (
    ClipAction,
    DiscretizeAction,
    FrameStack,
    NormalizeObservation,
    RecordEpisode,
    ScaleReward,
    TimeLimit,
)


class Toy(Env):
    """Observation ``(x, t)``; the action moves ``x``; reward is ``x``; ends after ``horizon``.

    Because ``x`` depends on the actions, two action sequences give observations that agree
    up to the first differing action and diverge after it.  Records the last action received.
    """

    id = "test/Toy-v0"
    observation_names = ("x", "t")

    def __init__(self, box: bool = False, horizon: int = 5, dims: int = 1) -> None:
        self.horizon = horizon
        self.observation_space = Box((-1e3, 0.0), (1e3, 100.0))
        if box:
            self.action_space = Box.uniform(-1.0, 1.0, dims)
            self.action_names = tuple(f"a{i}" for i in range(dims))
        else:
            self.action_space = Discrete(2)
            self.action_names = ("down", "up")
        self.box = box
        self._rng = random.Random(0)
        self.received: object = None

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self._x, self._t = self._rng.uniform(-1.0, 1.0), 0
        return (self._x, 0.0), {"t": 0}

    def step(self, action):
        self.received = action
        move = sum(action) if self.box else (-1.0 if action == 0 else 1.0)
        self._x += move + self._rng.gauss(0.0, 0.1)
        self._t += 1
        info = {"t": self._t, "tag": "ok"}
        if self._t == 2:
            info["spike"] = 1.5
        return (self._x, float(self._t)), self._x, self._t >= self.horizon, False, info


def play(env, actions):
    observation, _ = env.reset(seed=3)
    seen = [observation]
    for action in actions:
        observation, *_ = env.step(action)
        seen.append(observation)
    return seen


# ------------------------------------------------------------------------------- TimeLimit
def test_time_limit_truncates_exactly_at_the_limit_and_resets_its_counter():
    env = TimeLimit(Toy(horizon=50), 3)
    check_env(env)
    for _ in range(2):
        env.reset(seed=0)
        flags = [env.step(1)[3] for _ in range(3)]
        assert flags == [False, False, True]


def test_time_limit_leaves_true_termination_untruncated():
    env = TimeLimit(Toy(horizon=3), 3)
    env.reset(seed=0)
    *_, terminated, truncated, _ = [env.step(0) for _ in range(3)][-1]
    assert terminated and not truncated


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "3"])
def test_time_limit_rejects_bad_limits(bad):
    with pytest.raises(ValueError, match="max_steps"):
        TimeLimit(Toy(), bad)


# ------------------------------------------------------------------------------- FrameStack
def test_frame_stack_holds_current_and_lagged_observations_without_looking_ahead():
    raw, env = Toy(), FrameStack(Toy(), 3)
    check_env(env)
    assert env.observation_names == ("x", "t", "x@t-1", "t@t-1", "x@t-2", "t@t-2")
    assert env.observation_space.shape == (6,)
    actions = [1, 1, 0, 1]
    base, stacked = play(raw, actions), play(env, actions)
    first = base[0]
    assert stacked[0] == first * 3  # no invented history: the first frame fills every slot
    for t in range(1, len(base)):
        window = [base[max(t - lag, 0)] for lag in range(3)]
        assert stacked[t] == tuple(v for frame in window for v in frame)


def test_frame_stack_of_one_is_the_identity_and_k_is_validated():
    assert play(FrameStack(Toy(), 1), [1, 0]) == play(Toy(), [1, 0])
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="k"):
            FrameStack(Toy(), bad)


# ----------------------------------------------------------------------- NormalizeObservation
def test_normalization_uses_only_observations_seen_so_far():
    actions = [1, 1, 0, 0, 1]
    raw = play(Toy(), actions)
    env = NormalizeObservation(Toy(), clip=100.0)
    check_env(env)
    out = play(env, actions)
    for t, observation in enumerate(out):
        seen = raw[: t + 1]
        for dim in range(2):
            column = [o[dim] for o in seen]
            expected = (column[-1] - statistics.fmean(column)) / math.sqrt(
                statistics.pvariance(column) + 1e-8
            )
            assert observation[dim] == pytest.approx(expected, abs=1e-9)


def test_normalized_prefix_does_not_depend_on_future_observations():
    a = play(NormalizeObservation(Toy()), [1, 1, 1, 1, 1])
    b = play(NormalizeObservation(Toy()), [1, 1, 0, 0, 0])
    assert a[:3] == b[:3]
    assert a[3:] != b[3:]


def test_normalization_clips_and_reports_a_clipped_space():
    env = NormalizeObservation(Toy(), clip=0.5)
    assert env.observation_space == Box.uniform(-0.5, 0.5, 2)
    assert all(abs(v) <= 0.5 for o in play(env, [1, 1, 1, 1, 1]) for v in o)
    for bad in (0.0, -1.0, float("inf"), True):
        with pytest.raises(ValueError, match="clip"):
            NormalizeObservation(Toy(), clip=bad)
    with pytest.raises(ValueError, match="update"):
        NormalizeObservation(Toy(), update=1)  # type: ignore[arg-type]


def test_train_statistics_transfer_to_a_frozen_test_environment():
    train = NormalizeObservation(Toy())
    for seed in range(5):
        train.reset(seed=seed) if seed == 0 else train.reset()
        for _ in range(5):
            train.step(1)
    state = json.loads(json.dumps(train.get_state()))
    assert state["count"] == 5 * 6

    test = NormalizeObservation(Toy())
    test.set_state(state)
    test.freeze()
    first, _ = test.reset(seed=11)
    assert test.get_state() == state  # frozen: nothing was learned from the test data
    raw, _ = Toy().reset(seed=11)
    for dim in range(2):
        expected = (raw[dim] - state["mean"][dim]) / math.sqrt(
            state["m2"][dim] / state["count"] + 1e-8
        )
        assert first[dim] == pytest.approx(min(max(expected, -10.0), 10.0))
    test.unfreeze()
    test.step(1)
    assert test.get_state()["count"] == state["count"] + 1


def test_seeded_reset_restores_the_baseline_but_unseeded_reset_accumulates():
    env = NormalizeObservation(Toy())
    first = play(env, [1, 1, 0])
    assert env.get_state()["count"] == 4
    env.reset()
    assert env.get_state()["count"] == 5
    assert play(env, [1, 1, 0]) == first  # reset(seed=3) starts from the construction state
    loaded = NormalizeObservation(Toy())
    loaded.set_state(env.get_state())
    count = loaded.get_state()["count"]
    loaded.reset(seed=1)
    loaded.reset(seed=1)
    assert loaded.get_state()["count"] == count + 1


def test_freeze_keeps_the_trained_statistics_through_seeded_evaluation_resets():
    from vietquant.rl.evaluate import evaluate_policy

    env, raw = NormalizeObservation(Toy()), Toy()
    seen = []
    for episode in range(4):
        seed = 0 if episode == 0 else None
        env.reset(seed=seed)
        seen.append(raw.reset(seed=seed)[0])
        for _ in range(5):
            env.step(1)
            seen.append(raw.step(1)[0])
    trained = env.get_state()
    assert trained["count"] == len(seen) == 24
    env.freeze()
    counts = []

    def policy(observation, info=None):
        counts.append(env.get_state()["count"])
        return 1

    evaluate_policy(env, policy, episodes=2, seed=100)
    assert set(counts) == {24} and env.get_state() == trained
    first, _ = env.reset(seed=11)
    observed, _ = Toy().reset(seed=11)
    for dim in range(2):  # brute-force z-score with the statistics of the 24 training observations
        column = [o[dim] for o in seen]
        expected = (observed[dim] - statistics.fmean(column)) / math.sqrt(
            statistics.pvariance(column) + 1e-8
        )
        assert first[dim] == pytest.approx(min(max(expected, -10.0), 10.0), abs=1e-9)


def test_set_state_rejects_malformed_statistics():
    env = NormalizeObservation(Toy())
    good = env.get_state()
    for bad in (
        {},
        {**good, "count": -1},
        {**good, "count": True},
        {**good, "mean": [0.0]},
        {**good, "m2": [-1.0, 0.0]},
        {**good, "mean": [float("nan"), 0.0]},
    ):
        with pytest.raises(ValueError):
            env.set_state(bad)
    assert env.get_state() == good


# ------------------------------------------------------------------------------- ScaleReward
def test_scale_reward_multiplies_and_keeps_the_original_in_info():
    base, env = Toy(), ScaleReward(Toy(), 0.25)
    check_env(env)
    base.reset(seed=1), env.reset(seed=1)
    _, reward, _, _, _ = base.step(1)
    _, scaled, _, _, info = env.step(1)
    assert scaled == pytest.approx(0.25 * reward)
    assert info["reward_unscaled"] == reward
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "2"):
        with pytest.raises(ValueError, match="scale"):
            ScaleReward(Toy(), bad)


# ------------------------------------------------------------------------------- actions
def test_clip_action_clips_into_the_box_and_rejects_bad_actions():
    inner = Toy(box=True, dims=2)
    env = ClipAction(inner)
    check_env(env)
    env.reset(seed=0)
    env.step([5.0, -7.0])
    assert inner.received == (1.0, -1.0)
    env.step([0.25, 0.5])
    assert inner.received == (0.25, 0.5)
    for bad in ([float("nan"), 0.0], [0.0], 3, "ab"):
        with pytest.raises(ValueError):
            env.step(bad)
    with pytest.raises(ValueError, match="Box"):
        ClipAction(Toy())


def test_discretize_action_maps_indices_onto_the_grid():
    inner = Toy(box=True, dims=2)
    env = DiscretizeAction(inner, 3)
    check_env(env)
    assert env.action_space == Discrete(9)
    assert env.grid[0] == (-1.0, -1.0) and env.grid[1] == (-1.0, 0.0) and env.grid[8] == (1.0, 1.0)
    assert env.action_names[4] == "a0=0,a1=0"
    env.reset(seed=0)
    env.step(5)
    assert inner.received == (0.0, 1.0)
    for bad in (9, -1, 1.0, True):
        with pytest.raises(ValueError, match="action"):
            env.step(bad)


def test_discretize_action_rejects_what_it_cannot_do():
    with pytest.raises(ValueError, match="max_actions"):
        DiscretizeAction(Toy(box=True, dims=4), 8)
    assert DiscretizeAction(Toy(box=True, dims=4), 8, max_actions=5000).action_space.n == 4096
    with pytest.raises(ValueError, match="Box"):
        DiscretizeAction(Toy(), 3)
    with pytest.raises(ValueError, match="bins"):
        DiscretizeAction(Toy(box=True), 1)

    unbounded = Toy(box=True)
    unbounded.action_space = Box((-math.inf,), (math.inf,))
    with pytest.raises(ValueError, match="finite"):
        DiscretizeAction(unbounded, 3)


# ------------------------------------------------------------------------------- RecordEpisode
def test_record_episode_logs_decision_observations_rewards_and_info():
    env = RecordEpisode(Toy(horizon=3))
    check_env(env)
    env.clear()
    observation, _ = env.reset(seed=4)
    rewards, observations = [], [observation]
    for action in (1, 0, 1):
        observation, reward, *_ = env.step(action)
        rewards.append(reward)
        observations.append(observation)
    table = env.table()
    assert table.columns == (
        "episode", "step", "obs_x", "obs_t", "action", "reward", "cumulative_reward",
        "terminated", "truncated", "info_t", "info_tag", "info_spike",
    )  # fmt: skip
    assert table["step"] == (0, 1, 2) and table["action"] == (1, 0, 1)
    assert table["obs_x"] == tuple(o[0] for o in observations[:3])  # observation before acting
    assert table["reward"] == tuple(rewards)
    assert table["cumulative_reward"][-1] == pytest.approx(sum(rewards))
    assert table["terminated"] == (False, False, True)
    assert table["info_spike"] == (None, 1.5, None)
    assert env.episodes == [
        {"episode": 0, "reward": pytest.approx(sum(rewards)), "steps": 3,
         "terminated": True, "truncated": False}
    ]  # fmt: skip


def test_record_episode_separates_episodes_and_box_actions():
    env = RecordEpisode(TimeLimit(Toy(box=True, horizon=9, dims=2), 2))
    for seed in (0, 1):
        env.reset(seed=seed)
        env.step([0.1, 0.2])
        env.step([-0.1, 0.0])
    env.reset()
    env.step([0.0, 0.0])  # an unfinished episode is still reported
    table = env.table()
    assert table["episode"] == (0, 0, 1, 1, 2)
    assert table["action_0"] == (0.1, -0.1, 0.1, -0.1, 0.0)
    assert table["action_1"] == (0.2, 0.0, 0.2, 0.0, 0.0)
    assert [e["steps"] for e in env.episodes] == [2, 2, 1]
    assert [e["truncated"] for e in env.episodes] == [True, True, False]
    env.clear()
    assert len(env.table()) == 0 and env.episodes == []
