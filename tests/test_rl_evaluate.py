"""Evaluation helpers: honest statistics, paired seeds and a single policy/mask convention."""

from __future__ import annotations

import random
import statistics

import pytest

from vietquant.rl.core import Env
from vietquant.rl.evaluate import compare_policies, evaluate_policy, learning_curve, rollout
from vietquant.rl.spaces import Box, Discrete
from vietquant.stats import bootstrap_ci


class SignalTrading(Env):
    """Toy trading: the observation is a signal whose sign predicts the sign of the reward.

    ``reward = position * (0.1 * signal + noise)`` with ``position`` in -1/0/+1 for actions
    0/1/2, where ``signal`` is the observation the action was chosen on (no look-ahead).
    Action 1 (flat) is masked out when ``mask_flat``.  Episode ``seed`` fixes every draw.
    """

    id = "test/SignalTrading-v0"
    observation_space = Box((-1.0,), (1.0,))
    action_space = Discrete(3)
    observation_names = ("signal",)
    action_names = ("short", "flat", "long")

    def __init__(self, horizon: int = 20, mask_flat: bool = False) -> None:
        self.horizon, self.mask_flat = horizon, mask_flat
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self._t, self._trades, self._pos = 0, 0, 1
        self._signal = self._rng.choice((-1.0, 1.0))
        return (self._signal,), {"t": 0}

    def action_mask(self):
        return (True, False, True) if self.mask_flat else None

    def step(self, action):
        if self.mask_flat and action == 1:
            raise ValueError("flat is masked")
        position = action - 1
        reward = position * (0.1 * self._signal + self._rng.gauss(0.0, 0.05))
        self._trades += position != self._pos
        self._pos = position
        self._t += 1
        self._signal = self._rng.choice((-1.0, 1.0))
        info = {"t": self._t, "position": position, "trades": self._trades}
        return (self._signal,), reward, self._t >= self.horizon, False, info


class Pair(Env):
    """Continuous 2-D action, one step, reward is the sum of the action."""

    id = "test/Pair-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Box.uniform(-1.0, 1.0, 2)
    observation_names = ("o",)
    action_names = ("a", "b")

    def reset(self, seed=None, options=None):
        return (0.5,), {}

    def step(self, action):
        return (0.5,), float(sum(action)), True, False, {"ok": True}


def follow(observation, info=None):
    return 2 if observation[0] > 0 else 0


def anti(observation, info=None):
    return 0 if observation[0] > 0 else 2


def flat(observation, info=None):
    return 1


# ------------------------------------------------------------------------------- rollout
def test_rollout_records_each_step_and_is_deterministic():
    env = SignalTrading(horizon=6)
    table = rollout(env, follow, seed=5)
    assert len(table) == 6
    assert table.columns == (
        "step", "action", "reward", "cumulative_reward", "terminated", "truncated",
        "info_t", "info_position", "info_trades",
    )  # fmt: skip
    assert table["step"] == tuple(range(6))
    running = 0.0
    for reward, cumulative in zip(table["reward"], table["cumulative_reward"], strict=True):
        running += reward
        assert cumulative == pytest.approx(running)
    assert table["terminated"] == (False,) * 5 + (True,)
    assert table["info_position"] == tuple(a - 1 for a in table["action"])
    assert rollout(env, follow, seed=5) == table
    assert rollout(env, follow, seed=6) != table


def test_rollout_names_continuous_action_columns():
    table = rollout(Pair(), lambda o, i=None: (0.25, -0.5), seed=0)
    assert table["action_0"] == (0.25,) and table["action_1"] == (-0.5,)
    assert table["reward"] == (-0.25,) and table["info_ok"] == (True,)


def test_policy_receives_info_with_the_current_action_mask_at_every_step():
    env = SignalTrading(horizon=4, mask_flat=True)
    seen = []

    def policy(observation, info=None):
        seen.append(dict(info))
        return 2

    table = rollout(env, policy, seed=1)
    assert len(seen) == 4
    assert all(i["action_mask"] == (True, False, True) for i in seen)
    assert [i["t"] for i in seen] == [0, 1, 2, 3]  # the info of the last reset/step
    assert "action_mask" not in " ".join(table.columns)

    plain = []
    rollout(SignalTrading(horizon=2), lambda o, i=None: plain.append(i["action_mask"]) or 0, seed=1)
    assert plain == [None, None]


# ------------------------------------------------------------------------------- evaluate_policy
def test_evaluate_policy_matches_rollouts_on_consecutive_seeds():
    env = SignalTrading()
    result = evaluate_policy(env, follow, episodes=12, seed=100, info_keys=("trades", "t"))
    totals = [rollout(env, follow, seed=100 + i)["cumulative_reward"][-1] for i in range(12)]
    assert result["returns"] == pytest.approx(totals)
    assert result["mean_return"] == pytest.approx(statistics.fmean(totals))
    assert result["std_return"] == pytest.approx(statistics.stdev(totals))
    assert (result["min_return"], result["max_return"]) == (min(totals), max(totals))
    assert result["mean_steps"] == 20 and result["steps"] == [20] * 12
    assert result["info_means"]["t"] == 20
    finals = [rollout(env, follow, seed=100 + i)["info_trades"][-1] for i in range(12)]
    assert result["info_means"]["trades"] == pytest.approx(statistics.fmean(finals))
    low, high = bootstrap_ci(result["returns"], "mean", n_boot=1000, alpha=0.05, seed=100)
    assert (result["ci_low"], result["ci_high"]) == (low, high)
    assert low < result["mean_return"] < high
    again = evaluate_policy(env, follow, episodes=12, seed=100, info_keys=("trades", "t"))
    assert again == result


def test_a_predictive_policy_separates_from_its_opposite_and_from_standing_aside():
    env = SignalTrading()
    good = evaluate_policy(env, follow, episodes=40, seed=0)
    bad = evaluate_policy(env, anti, episodes=40, seed=0)
    neutral = evaluate_policy(env, flat, episodes=40, seed=0)
    assert neutral["mean_return"] == 0.0 and neutral["std_return"] == 0.0
    assert good["ci_low"] > 0.0 > bad["ci_high"]
    assert good["mean_return"] == pytest.approx(-bad["mean_return"])


def test_evaluate_policy_rejects_bad_input():
    env = SignalTrading()
    for episodes in (1, 0, 2.5, True):
        with pytest.raises(ValueError, match="episodes"):
            evaluate_policy(env, follow, episodes=episodes, seed=0)
    with pytest.raises(ValueError, match="seed"):
        evaluate_policy(env, follow, episodes=3, seed=0.5)
    with pytest.raises(ValueError, match="nope"):
        evaluate_policy(env, follow, episodes=3, seed=0, info_keys=("nope",))


# ------------------------------------------------------------------------------- compare_policies
def test_compare_policies_pairs_episodes_and_tests_the_difference():
    env = SignalTrading()
    table = compare_policies(
        env, {"flat": flat, "follow": follow, "anti": anti}, episodes=30, seed=7, baseline="flat"
    )
    rows = {r["policy"]: r for r in table.rows()}
    assert list(rows) == ["flat", "follow", "anti"]
    assert rows["flat"]["diff_mean"] is None and rows["flat"]["diff_pvalue"] is None
    own = {
        n: evaluate_policy(env, p, episodes=30, seed=7)
        for n, p in (("follow", follow), ("anti", anti))
    }
    for name, single in own.items():
        assert rows[name]["mean_return"] == pytest.approx(single["mean_return"])
        assert rows[name]["diff_mean"] == pytest.approx(single["mean_return"])  # baseline is 0
    assert rows["follow"]["diff_pvalue"] < 0.01 and rows["anti"]["diff_pvalue"] < 0.01
    assert rows["follow"]["diff_ci_low"] > 0.0 > rows["anti"]["diff_ci_high"]


def test_pairing_removes_episode_to_episode_variance():
    class Shifted(SignalTrading):
        """A huge per-episode offset shared by every policy, plus a small policy effect."""

        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            return obs, reward + self._offset / self.horizon, term, trunc, info

        def reset(self, seed=None, options=None):
            out = super().reset(seed, options)
            self._offset = random.Random(seed).uniform(-50.0, 50.0)
            return out

    table = compare_policies(Shifted(), {"flat": flat, "follow": follow}, episodes=30, seed=2)
    row = list(table.rows())[1]
    assert row["ci_high"] - row["ci_low"] > 5.0  # unpaired: dominated by the offsets
    assert row["diff_ci_high"] - row["diff_ci_low"] < 0.5  # paired: the offsets cancel
    assert row["diff_ci_low"] > 0.0


def test_identical_policies_have_zero_difference_and_pvalue_one():
    table = compare_policies(SignalTrading(), {"a": follow, "b": follow}, episodes=10, seed=1)
    row = list(table.rows())[1]
    assert row["diff_mean"] == 0.0 and row["diff_pvalue"] == 1.0


def test_episodes_that_replay_one_path_have_no_interval():
    from vietquant.rl import make, policies

    # without random_start every seed replays the same 40-bar window of the same data
    fixed = make("vietquant/Trading-v0", episode_length=40)
    rules = {
        "buy_and_hold": policies.buy_and_hold(fixed),
        "flat": policies.flat(fixed),
        "random": policies.random_policy(fixed, 0),
    }
    rows = {r["policy"]: r for r in compare_policies(fixed, rules, episodes=6, seed=0).rows()}
    hold, flat, rand = rows["buy_and_hold"], rows["flat"], rows["random"]
    assert hold["distinct_episodes"] == flat["distinct_episodes"] == 1
    assert hold["ci_low"] is None and hold["ci_high"] is None
    # two single paths: the difference is exact for that path, but nothing is tested
    assert flat["diff_mean"] == pytest.approx(-hold["mean_return"])
    assert flat["diff_ci_low"] is None and flat["diff_pvalue"] is None
    # random actions make 6 different paths: the interval is about them, as before
    assert rand["distinct_episodes"] == 6 and rand["ci_low"] < rand["ci_high"]
    assert rand["diff_pvalue"] is not None
    single = evaluate_policy(fixed, rules["buy_and_hold"], episodes=6, seed=0)
    assert single["distinct_episodes"] == 1 and single["ci_low"] is None
    moving = make("vietquant/Trading-v0", episode_length=40, random_start=True)
    result = evaluate_policy(moving, policies.buy_and_hold(moving), episodes=6, seed=0)
    assert result["distinct_episodes"] == 6 and result["ci_low"] < result["ci_high"]


def test_compare_policies_rejects_bad_input():
    env = SignalTrading()
    with pytest.raises(ValueError, match="empty"):
        compare_policies(env, {}, episodes=5, seed=0)
    with pytest.raises(ValueError, match="baseline"):
        compare_policies(env, {"a": follow}, episodes=5, seed=0, baseline="b")
    with pytest.raises(ValueError, match="episodes"):
        compare_policies(env, {"a": follow}, episodes=1, seed=0)


# ------------------------------------------------------------------------------- learning_curve
def test_learning_curve_is_a_trailing_average_that_never_sees_later_episodes():
    records = [
        {"episode": i, "reward": float(r), "steps": 10 + i} for i, r in enumerate([1, 3, 5, 7, 9])
    ]
    table = learning_curve(records, 3)
    assert table["reward_smoothed"] == (1.0, 2.0, 3.0, 5.0, 7.0)
    assert table["steps_smoothed"] == (10.0, 10.5, 11.0, 12.0, 13.0)
    assert table["episode"] == (0, 1, 2, 3, 4) and table["reward"] == (1.0, 3.0, 5.0, 7.0, 9.0)
    assert learning_curve(records, 1)["reward_smoothed"] == table["reward"]
    assert learning_curve(records, 99)["reward_smoothed"][-1] == 5.0
    changed = learning_curve([*records[:-1], {**records[-1], "reward": -100.0}], 3)
    assert changed["reward_smoothed"][:-1] == table["reward_smoothed"][:-1]


def test_learning_curve_rejects_bad_input():
    with pytest.raises(ValueError, match="window"):
        learning_curve([{"reward": 1.0, "steps": 1}], 0)
    with pytest.raises(ValueError, match="empty"):
        learning_curve([], 2)
    with pytest.raises(ValueError, match="reward"):
        learning_curve([{"steps": 1}], 2)
    with pytest.raises(ValueError, match="steps"):
        learning_curve([{"reward": 1.0, "steps": float("nan")}], 2)
