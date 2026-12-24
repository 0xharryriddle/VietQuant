"""Vector environments: autoreset semantics, seeding, and parity of the NumPy fast path."""

from __future__ import annotations

import random
from typing import Any

import pytest

from vietquant.rl import Env, make
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.vector import (
    BatchedTradingEnv,
    SyncVectorEnv,
    benchmark_throughput,
    make_vec,
    stack_infos,
)


class Counter(Env):
    """Episode of ``length`` steps; reward = action + episode index; terminal flag configurable."""

    id = "test/Counter-v0"
    observation_space = Box.uniform(0.0, 100.0, 2)
    action_space = Discrete(3)
    observation_names = ("t", "episode")
    action_names = ("a", "b", "c")

    def __init__(self, length: int = 3, truncate: bool = False) -> None:
        self.length, self.truncate = length, truncate
        self.t = 0
        self.episode = -1
        self.base = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.base, self.episode = seed, 0
        else:
            self.episode += 1
        self.t = 0
        return (0.0, float(self.base + self.episode)), {"reset": True}

    def action_mask(self):
        return (True, self.t % 2 == 0, True)

    def step(self, action):
        self.t += 1
        done = self.t >= self.length
        return (
            (float(self.t), float(self.base + self.episode)),
            float(action) + self.episode,
            done and not self.truncate,
            done and self.truncate,
            {"t": self.t},
        )


def _vec(n: int = 3, **kwargs: Any) -> SyncVectorEnv:
    return SyncVectorEnv([lambda: Counter(**kwargs) for _ in range(n)])


def test_reset_seeds_each_copy_with_offset_and_continues_sequences() -> None:
    vec = _vec()
    obs, infos = vec.reset(seed=10)
    assert [o[1] for o in obs] == [10.0, 11.0, 12.0]
    assert infos == [{"reset": True}] * 3
    for _ in range(3):
        obs, *_ = vec.step([0, 0, 0])
    # reset() without a seed continues each copy's own episode sequence (episode 1 now)
    assert [o[1] for o in obs] == [11.0, 12.0, 13.0]


def test_same_step_autoreset_reports_final_observation_and_episode_stats() -> None:
    vec = _vec(2)
    vec.reset(seed=0)
    for _ in range(2):
        obs, rewards, term, trunc, infos = vec.step([1, 2])
        assert not any(term) and not any(trunc)
        assert "final_observation" not in infos[0]
    obs, rewards, term, trunc, infos = vec.step([1, 2])
    assert term == [True, True] and trunc == [False, False]
    assert infos[0]["final_observation"] == (3.0, 0.0)  # the terminal observation, not the reset
    assert obs[0] == (0.0, 1.0)  # first observation of episode 1
    assert infos[0]["episode"] == {"r": 3.0, "l": 3}
    assert infos[1]["episode"] == {"r": 6.0, "l": 3}
    assert infos[0]["t"] == 3  # the terminal transition's own info is kept
    # statistics restart: the next episode's return uses episode index 1
    for _ in range(3):
        obs, rewards, term, trunc, infos = vec.step([1, 1])
    assert infos[0]["episode"] == {"r": 3 * (1 + 1), "l": 3}


def test_truncation_is_reported_separately() -> None:
    vec = _vec(2, truncate=True)
    vec.reset(seed=0)
    for _ in range(3):
        _, _, term, trunc, infos = vec.step([0, 0])
    assert trunc == [True, True] and term == [False, False]
    assert infos[0]["final_observation"][0] == 3.0


def test_copies_finish_independently() -> None:
    vec = SyncVectorEnv([lambda: Counter(2), lambda: Counter(3)])
    vec.reset(seed=0)
    vec.step([0, 0])
    _, _, term, _, infos = vec.step([0, 0])
    assert term == [True, False]
    assert "episode" in infos[0] and "episode" not in infos[1]


def test_masks_and_sampling_respect_masks_and_are_seeded() -> None:
    vec = _vec(4)
    vec.reset(seed=3)
    vec.step([0] * 4)  # t == 1: action 1 invalid
    assert vec.action_masks() == [(True, False, True)] * 4
    draws = []
    for _ in range(30):
        draws.extend(vec.sample_actions())
    assert 1 not in draws and {0, 2} <= set(draws)
    other = _vec(4)
    other.reset(seed=3)
    other.step([0] * 4)
    again = []
    for _ in range(30):
        again.extend(other.sample_actions())
    assert again == draws


def test_stack_infos_fills_missing_keys_with_none() -> None:
    assert stack_infos([{"a": 1}, {"b": 2}, {"a": 3, "b": 4}]) == {
        "a": [1, None, 3],
        "b": [None, 2, 4],
    }


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        SyncVectorEnv([])
    with pytest.raises(ValueError, match="callables returning"):
        SyncVectorEnv([lambda: 1])
    with pytest.raises(ValueError, match="share observation and action spaces"):

        class Other(Counter):
            action_space = Discrete(5)

        SyncVectorEnv([Counter, Other])
    vec = _vec()
    with pytest.raises(RuntimeError, match="reset"):
        vec.step([0, 0, 0])
    vec.reset()
    with pytest.raises(ValueError, match="one action per environment"):
        vec.step([0, 0])
    with pytest.raises(ValueError, match="seed"):
        vec.reset(seed=-1)
    with pytest.raises(ValueError, match="positive int"):
        make_vec("vietquant/Trading-v0", 0)
    with pytest.raises(ValueError, match="backend"):
        make_vec("vietquant/Trading-v0", 2, backend="gpu")
    with pytest.raises(ValueError, match="only supports"):
        make_vec("vietquant/Portfolio-v0", 2, backend="numpy")


def test_make_vec_uses_constructor_seed_once() -> None:
    vec = make_vec("vietquant/Trading-v0", 2, {"episode_length": 20, "random_start": True}, seed=7)
    first, _ = vec.reset()
    again, _ = vec.reset()  # no seed: continues the sequences (episode 1), not a replay
    ref = make_vec("vietquant/Trading-v0", 2, {"episode_length": 20, "random_start": True})
    expected, _ = ref.reset(seed=7)
    assert first == expected
    assert again != first


def test_make_vec_without_a_seed_gives_distinct_copies() -> None:
    vec = make_vec("vietquant/Hedging-v0", 3)
    vec.reset()
    _, rewards, *_ = vec.step([(0.5,)] * 3)
    expected = []
    for i in range(3):  # a first reset without a seed seeds copy i with i
        single = make("vietquant/Hedging-v0")
        single.reset(seed=i)
        expected.append(single.step((0.5,))[1])
    assert rewards == expected and len(set(rewards)) == 3
    config = {"episode_length": 20, "random_start": True}
    batched = make_vec("vietquant/Trading-v0", 3, config, backend="numpy")
    _, infos = batched.reset()
    prices = [make("vietquant/Trading-v0", config).reset(seed=i)[1]["price"] for i in range(3)]
    assert infos["price"].tolist() == prices and len(set(prices)) == 3


def test_a_vector_of_your_own_environments_keeps_their_seeds() -> None:
    def build(seed: int):
        return lambda: make("vietquant/Hedging-v0", seed=seed)

    alone = []
    for seed in (10, 20):
        env = build(seed)()
        env.reset()
        alone.append(env.step((0.5,))[1])
    vec = SyncVectorEnv([build(10), build(20)])
    vec.reset()
    assert vec.step([(0.5,)] * 2)[1] == alone
    vec = SyncVectorEnv([build(10), build(20)], seed=10)  # an explicit seed wins: 10 and 11
    vec.reset()
    assert vec.step([(0.5,)] * 2)[1][0] == alone[0]
    assert vec.step([(0.5,)] * 2)[1][1] != alone[1]


def test_make_vec_starts_from_the_seed_in_the_config() -> None:
    # copy 0 plays what one environment with that config plays; copy i the config seed + i
    vec = make_vec("vietquant/Hedging-v0", 3, {"seed": 42})
    vec.reset()
    _, rewards, *_ = vec.step([(0.5,)] * 3)
    alone = make("vietquant/Hedging-v0", {"seed": 42})
    alone.reset()
    assert rewards[0] == alone.step((0.5,))[1]
    expected = []
    for i in range(3):
        single = make("vietquant/Hedging-v0")
        single.reset(seed=42 + i)
        expected.append(single.step((0.5,))[1])
    assert rewards == expected
    config = {"episode_length": 20, "random_start": True, "seed": 42}
    batched = make_vec("vietquant/Trading-v0", 3, config, backend="numpy")
    _, infos = batched.reset()
    prices = [make("vietquant/Trading-v0", config).reset(seed=42 + i)[1]["price"] for i in range(3)]
    assert infos["price"].tolist() == prices
    assert prices[0] == make("vietquant/Trading-v0", config).reset()[1]["price"]


def test_sync_vector_matches_single_env_trajectories() -> None:
    config = {"episode_length": 15, "random_start": True}
    vec = make_vec("vietquant/Trading-v0", 3, config)
    singles = [make("vietquant/Trading-v0", config) for _ in range(3)]
    obs, _ = vec.reset(seed=4)
    for i, env in enumerate(singles):
        assert env.reset(seed=4 + i)[0] == obs[i]
    rng = random.Random(0)
    for _ in range(40):  # crosses several autoresets
        actions = [rng.randrange(3) for _ in range(3)]
        obs, rewards, term, _, _ = vec.step(actions)
        for i, env in enumerate(singles):
            o, r, t, _, _ = env.step(actions[i])
            assert r == rewards[i] and t == term[i]
            if t:
                o, _ = env.reset()
            assert o == obs[i]


# ------------------------------------------------------------------ NumPy fast path
np = pytest.importorskip("numpy", reason="install the optional fast extra")

CONFIGS = {
    "default": {"episode_length": 40},
    "window_dsr_random_start": {
        "window": 3,
        "reward": "differential_sharpe",
        "episode_length": 50,
        "random_start": True,
    },
    "risk_adjusted_long_flat": {
        "reward": {"type": "risk_adjusted", "drawdown_penalty": 1.0, "turnover_penalty": 0.5},
        "episode_length": 40,
        "actions": "long_flat",
        "allow_short": False,
        "seed": 3,
    },
    "pnl_costly": {"reward": "pnl", "commission_bps": 50, "slippage_bps": 25, "episode_length": 30},
    "ruin": {"stop_equity": 0.999, "commission_bps": 300, "episode_length": 80},
    "continuous": {"actions": "continuous", "episode_length": 30, "reward": "pnl"},
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_batched_trading_matches_sync_copies_step_by_step(name: str) -> None:
    config = CONFIGS[name]
    sync = make_vec("vietquant/Trading-v0", 5, config, seed=9)
    fast = make_vec("vietquant/Trading-v0", 5, config, seed=9, backend="numpy")
    assert isinstance(fast, BatchedTradingEnv)
    o1, _ = sync.reset()
    o2, _ = fast.reset()
    assert np.allclose(o1, o2, atol=1e-12)
    finished = 0
    for _ in range(160):
        actions = sync.sample_actions()
        o1, r1, t1, u1, i1 = sync.step(actions)
        o2, r2, t2, u2, i2 = fast.step(np.asarray(actions))
        assert np.allclose(o1, o2, atol=1e-10)
        assert np.allclose(r1, r2, atol=1e-10)
        assert t1 == t2.tolist() and not u2.any()
        for key in ("equity", "position", "cost", "turnover", "pnl", "drawdown", "price"):
            assert np.allclose([i[key] for i in i1], i2[key], atol=1e-10), key
        assert [i["step"] for i in i1] == i2["step"].tolist()
        assert [i["episode_seed"] for i in i1] == i2["episode_seed"].tolist()
        for k, info in enumerate(i1):
            if "final_observation" in info:
                finished += 1
                assert np.allclose(info["final_observation"], i2["final_observation"][k])
                assert info["episode"]["r"] == pytest.approx(i2["episode_return"][k])
                assert info["episode"]["l"] == i2["episode_length"][k]
    assert finished >= 5  # the comparison crossed autoresets


def test_batched_trading_validates_actions_and_inputs() -> None:
    fast = make_vec("vietquant/Trading-v0", 3, {"episode_length": 10}, backend="numpy")
    with pytest.raises(RuntimeError, match="reset"):
        fast.step(np.zeros(3, dtype=int))
    fast.reset(seed=0)
    with pytest.raises(ValueError, match="integer array"):
        fast.step(np.zeros(3))
    with pytest.raises(ValueError, match="integer array"):
        fast.step(np.zeros(2, dtype=int))
    with pytest.raises(ValueError, match=r"in \[0, 2\]"):
        fast.step(np.array([0, 1, 3]))
    with pytest.raises(ValueError, match="TradingEnv"):
        BatchedTradingEnv(make("vietquant/Portfolio-v0"), 2)
    cont = make_vec(
        "vietquant/Trading-v0", 2, {"actions": "continuous", "episode_length": 5}, backend="numpy"
    )
    cont.reset(seed=0)
    with pytest.raises(ValueError, match="position in"):
        cont.step(np.array([[0.5], [1.5]]))


def test_benchmark_throughput_counts_env_steps() -> None:
    fast = make_vec("vietquant/Trading-v0", 16, {"episode_length": 20}, backend="numpy")
    result = benchmark_throughput(fast, 10)
    assert result["env_steps"] == 160 and result["env_steps_per_second"] > 0
    sync = make_vec("vietquant/Trading-v0", 2, {"episode_length": 20})
    assert benchmark_throughput(sync, 5)["env_steps"] == 10
