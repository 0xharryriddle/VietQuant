"""Generic Gymnasium adapter for ``vietquant.rl`` environments (needs the optional rl extra)."""

from __future__ import annotations

import warnings

import pytest

gym = pytest.importorskip("gymnasium", reason="install the optional rl extra")
np = pytest.importorskip("numpy", reason="install the optional rl extra")

from gymnasium.utils.env_checker import check_env  # noqa: E402

import vietquant.rl as vqrl  # noqa: E402
from vietquant.rl import gym as vqgym  # noqa: E402

CASES = {
    "trading-discrete": ("vietquant/Trading-v0", {}),
    "trading-continuous": ("vietquant/Trading-v0", {"actions": "continuous"}),
    "portfolio-softmax": ("vietquant/Portfolio-v0", {}),
    "portfolio-long-only": ("vietquant/Portfolio-v0", {"weights": "long_only"}),
    "execution": ("vietquant/Execution-v0", {}),
    "market-making": ("vietquant/MarketMaking-v0", {}),
}


@pytest.mark.parametrize(("env_id", "config"), CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gymnasium_check_env_passes(env_id: str, config: dict, dtype: type) -> None:
    env = vqgym.to_gymnasium(env_id, config, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # softmax logits span [-10, 10]; Gymnasium's advice to normalise is not an adapter fault
        warnings.filterwarnings("ignore", message=".*symmetric and normalized.*")
        check_env(env, skip_render_check=True)
    assert env.observation_space.dtype == dtype
    env.close()


def test_spaces_convert_with_dtype_and_infinite_bounds() -> None:
    stdlib = vqrl.make("vietquant/Portfolio-v0", {"weights": "softmax"})
    env = vqgym.GymnasiumEnv(stdlib, dtype=np.float64)
    assert env.action_space.dtype == np.float64
    assert env.action_space.shape == stdlib.action_space.shape
    assert env.observation_space.low.tolist() == list(stdlib.observation_space.low)
    assert env.observation_space.high.tolist() == list(stdlib.observation_space.high)
    discrete = vqgym.to_gymnasium("vietquant/Execution-v0")
    assert discrete.action_space == gym.spaces.Discrete(discrete.vq_env.action_space.n)

    class Unbounded(vqrl.Env):
        observation_space = vqrl.Box((-float("inf"), 0.0), (float("inf"), 1.0))
        action_space = vqrl.Discrete(2)
        observation_names = ("a", "b")
        action_names = ("x", "y")

        def reset(self, seed=None, options=None):
            return (1e30, 1.0), {}

        def step(self, action):
            return (-1e30, 0.1), 0.0, False, False, {}

    env = vqgym.GymnasiumEnv(Unbounded())
    assert np.isneginf(env.observation_space.low[0]) and np.isposinf(env.observation_space.high[0])
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    assert env.observation_space.contains(env.step(0)[0])


def test_observations_are_clipped_into_the_converted_space() -> None:
    class Edge(vqrl.Env):
        observation_space = vqrl.Box((0.0,), (0.1,))
        action_space = vqrl.Discrete(1)
        observation_names = ("a",)
        action_names = ("x",)

        def reset(self, seed=None, options=None):
            return (0.1,), {}

        def step(self, action):
            return (0.1,), 0.0, False, False, {}

    env = vqgym.GymnasiumEnv(Edge())
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    assert observation[0] == env.observation_space.high[0]


@pytest.mark.parametrize(("env_id", "config"), CASES.values(), ids=CASES.keys())
def test_trajectory_matches_stdlib_env(env_id: str, config: dict) -> None:
    stdlib = vqrl.make(env_id, config)
    wrapped = vqgym.to_gymnasium(env_id, config, dtype=np.float64)
    wrapped.action_space.seed(3)
    obs, info = stdlib.reset(seed=11)
    gobs, ginfo = wrapped.reset(seed=11)
    assert np.array_equal(gobs, np.asarray(obs))
    for _ in range(60):
        action = wrapped.action_space.sample()
        if wrapped.vq_env.action_mask() is not None:
            allowed = np.flatnonzero(wrapped.action_masks())
            action = int(allowed[int(action) % len(allowed)])
        std_action = int(action) if isinstance(action, np.integer | int) else tuple(action.tolist())
        obs, reward, term, trunc, info = stdlib.step(std_action)
        gobs, greward, gterm, gtrunc, ginfo = wrapped.step(action)
        assert np.array_equal(gobs, np.asarray(obs))
        assert (greward, gterm, gtrunc) == (reward, term, trunc)
        assert {k: v for k, v in ginfo.items() if k != "action_mask"} == info
        if term or trunc:
            break
    # float32 observations are the same values up to rounding
    narrow = vqgym.to_gymnasium(env_id, config)
    nobs, _ = narrow.reset(seed=11)
    wobs, _ = vqgym.to_gymnasium(env_id, config, dtype=np.float64).reset(seed=11)
    assert nobs.dtype == np.float32
    assert np.allclose(nobs, wobs, rtol=1e-6, atol=1e-6)


def test_reset_seed_semantics() -> None:
    env = vqgym.to_gymnasium("vietquant/Trading-v0")
    first, _ = env.reset(seed=5)
    again, _ = env.reset(seed=5)
    assert np.array_equal(first, again)
    stdlib = vqrl.make("vietquant/Trading-v0")
    stdlib.reset(seed=5)
    stdlib.reset()
    expected, _ = stdlib.reset()
    env.reset(seed=5)
    env.reset()
    nxt, _ = env.reset()  # seed None continues the episode sequence 0, 1, 2, ...
    assert np.allclose(nxt, np.asarray(expected, dtype=np.float32))
    with pytest.raises(ValueError):
        env.reset(options={"nonsense": 1})


def test_action_conversion_and_mask() -> None:
    env = vqgym.to_gymnasium("vietquant/Execution-v0")
    _, info = env.reset(seed=0)
    assert info["action_mask"].dtype == np.int8
    assert info["action_mask"].shape == (env.action_space.n,)
    masks = env.action_masks()
    assert masks.dtype == np.bool_ and masks.tolist() == [bool(m) for m in info["action_mask"]]
    for action in (np.int64(0), np.int8(0), np.array(0), 0):
        env.reset(seed=0)
        assert env.step(action)[4]["action_mask"].shape == masks.shape

    cont = vqgym.to_gymnasium("vietquant/Trading-v0", {"actions": "continuous"})
    cont.reset(seed=0)
    assert "action_mask" not in cont.step(np.array([0.5], dtype=np.float32))[4]
    cont.step([0.25])
    cont.step(np.array([1], dtype=np.int64))
    with pytest.raises(ValueError, match="discrete"):
        cont.action_masks()
    env2 = vqgym.to_gymnasium("vietquant/Execution-v0")
    with pytest.raises(RuntimeError):
        env2.action_masks()


def test_float32_bound_actions_do_not_leave_the_stdlib_box() -> None:
    env = vqgym.to_gymnasium("vietquant/Portfolio-v0")
    env.reset(seed=0)
    high = env.action_space.high.copy()
    env.step(high)
    env.step(env.action_space.low.copy())


def test_rejected_actions() -> None:
    env = vqgym.to_gymnasium("vietquant/Execution-v0")
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)
    env.reset(seed=0)
    n = env.action_space.n
    for bad in (n, -1, 1.0, True, "1", None, [0, 1], np.float32(1.0)):
        with pytest.raises(ValueError):
            env.step(bad)
    env.step(0)  # still usable after rejections

    cont = vqgym.to_gymnasium("vietquant/Portfolio-v0")
    cont.reset(seed=0)
    size = cont.action_space.shape[0]
    for bad in (
        np.zeros(size + 1),
        np.zeros((size, 1)),
        np.full(size, np.nan),
        np.full(size, np.inf),
        np.full(size, 11.0),
        np.array(["a"] * size),
        np.zeros(size, dtype=bool),
        0.0,
    ):
        with pytest.raises(ValueError):
            cont.step(bad)


def test_constructor_validation_and_render() -> None:
    stdlib = vqrl.make("vietquant/Trading-v0")
    with pytest.raises(ValueError, match="dtype"):
        vqgym.GymnasiumEnv(stdlib, dtype=np.float16)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="render_mode"):
        vqgym.GymnasiumEnv(stdlib, render_mode="human")
    with pytest.raises(ValueError, match="Env"):
        vqgym.GymnasiumEnv("vietquant/Trading-v0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="config"):
        vqgym.to_gymnasium(stdlib, {"actions": "continuous"})
    with pytest.raises(ValueError, match="unknown environment"):
        vqgym.to_gymnasium("vietquant/Nope-v0")
    env = vqgym.to_gymnasium(stdlib, render_mode="ansi")
    env.reset(seed=0)
    env.step(0)
    text = env.render()
    assert isinstance(text, str) and "\n" not in text and text.startswith("vietquant/Trading-v0")
    assert vqgym.to_gymnasium("vietquant/Trading-v0").render() is None


def test_gymnasium_make_after_registration_is_idempotent() -> None:
    vqgym.register_envs()
    vqgym.register_envs()
    for env_id in vqrl.list_envs():
        assert env_id in gym.registry
    env = gym.make("vietquant/Trading-v0", config={"actions": "continuous"}, max_episode_steps=5)
    assert isinstance(env.action_space, gym.spaces.Box)
    env.reset(seed=1)
    truncated = False
    for _ in range(5):
        *_, truncated, _info = env.step(env.action_space.sample())
    assert truncated
    assert isinstance(env.unwrapped, vqgym.GymnasiumEnv)
    float64 = gym.make("vietquant/Portfolio-v0", dtype=np.float64)
    assert float64.observation_space.dtype == np.float64
    with pytest.raises(ValueError):
        gym.make("vietquant/Trading-v0", config={"bogus": 1})
    assert gym.make("vietquant.rl.gym:vietquant/Execution-v0") is not None


def test_vector_env_and_make_vec() -> None:
    vec = vqgym.make_vec("vietquant/Execution-v0", 3)
    obs, info = vec.reset(seed=4)
    assert obs.shape[0] == 3 and info["action_mask"].shape == (3, vec.single_action_space.n)
    assert len(vec.call("action_masks")) == 3
    for _ in range(5):
        obs, reward, term, trunc, info = vec.step(np.zeros(3, dtype=np.int64))
        assert reward.shape == (3,)
    vec.close()
    manual = gym.vector.SyncVectorEnv(
        [lambda: vqgym.to_gymnasium("vietquant/Portfolio-v0") for _ in range(4)]
    )
    obs, _ = manual.reset(seed=0)
    assert obs.shape == (4, manual.single_observation_space.shape[0])
    manual.step(manual.action_space.sample())
    manual.close()
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="num_envs"):
            vqgym.make_vec("vietquant/Trading-v0", bad)  # type: ignore[arg-type]


def test_make_vec_without_a_seed_gives_distinct_copies() -> None:
    vec = vqgym.make_vec("vietquant/Hedging-v0", 3)
    vec.reset()
    _, rewards, *_ = vec.step(np.full((3, 1), 0.5, dtype=np.float32))
    expected = []
    for i in range(3):  # a first reset without a seed seeds copy i with i
        single = vqrl.make("vietquant/Hedging-v0")
        single.reset(seed=i)
        expected.append(single.step((0.5,))[1])
    assert rewards.tolist() == pytest.approx(expected, rel=1e-6)
    assert len(set(rewards.tolist())) == 3
    vec.close()


def test_make_vec_starts_from_the_seed_in_the_config() -> None:
    vec = vqgym.make_vec("vietquant/Hedging-v0", 3, {"seed": 42})
    vec.reset()
    _, rewards, *_ = vec.step(np.full((3, 1), 0.5, dtype=np.float32))
    expected = []
    for i in range(3):  # copy i: the config seed + i; copy 0 is the single env of that config
        single = vqrl.make("vietquant/Hedging-v0", {"seed": 42 + i})
        single.reset()
        expected.append(single.step((0.5,))[1])
    assert rewards.tolist() == pytest.approx(expected, rel=1e-6)
    vec.close()


def test_market_making_adapter_matches_legacy_wrapper_mask_type() -> None:
    env = vqgym.to_gymnasium("vietquant/MarketMaking-v0")
    _, info = env.reset(seed=2)
    assert info["action_mask"].dtype == np.int8
