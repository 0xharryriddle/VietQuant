"""Spaces, the environment contract checker and the registry, on a toy environment."""

from __future__ import annotations

import math
import random
import subprocess
import sys
from typing import Any

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.rl import registry as registry_module
from vietquant.rl.core import Env, Wrapper, check_env
from vietquant.rl.registry import environments, list_envs, make, register, unregister
from vietquant.rl.spaces import Box, Discrete


class Toy(Env):
    """Contract-keeping toy; ``fault`` switches on one specific violation."""

    id = "test/Toy-v0"
    observation_space = Box((0.0, 0.0), (1.0, 1.0))
    action_space = Discrete(2)
    observation_names = ("a", "b")
    action_names = ("stay", "go")

    def __init__(self, fault: str = "", horizon: int = 6) -> None:
        self.fault, self.horizon = fault, horizon
        self._rng = random.Random(0)
        self._calls = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self._t = 0
        return self._obs(), {"t": 0}

    def _obs(self):
        value = self._rng.random()
        if self.fault == "int_obs":
            return (0, 1)
        if self.fault == "nan_obs":
            return (float("nan"), 0.5)
        if self.fault == "outside":
            return (2.0, 0.5)
        if self.fault == "list_obs":
            return [value, value]
        if self.fault == "short_obs":
            return (value,)
        return (value, 1.0 - value)

    def action_mask(self):
        return (False, False) if self.fault == "empty_mask" else None

    def step(self, action):
        self._t += 1
        self._calls += 1
        reward: Any = float(action)
        info: dict[str, Any] = {"t": self._t}
        if self.fault == "int_reward":
            reward = 1
        if self.fault == "list_info":
            info["bad"] = [1]
        if self.fault == "flags":
            return self._obs(), reward, 1, False, info
        if self.fault == "nondeterministic":
            reward = float(self._calls)  # depends on how many steps ran before: not on the seed
        if self.fault == "five":
            return self._obs(), reward, False, info
        return self._obs(), reward, self._t >= self.horizon, False, info

    @classmethod
    def from_config(cls, config):
        unknown = set(config) - {"horizon"}
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        horizon = config.get("horizon", 6)
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive int")
        return cls(horizon=horizon)


# ------------------------------------------------------------------------------- spaces
def test_discrete_validates_samples_and_contains():
    space = Discrete(4)
    rng = random.Random(0)
    assert {space.sample(rng) for _ in range(200)} == {0, 1, 2, 3}
    assert {space.sample(rng, (False, True, False, True)) for _ in range(100)} == {1, 3}
    assert space.contains(3) and not space.contains(4) and not space.contains(-1)
    assert not space.contains(True) and not space.contains(1.0) and not space.contains("1")
    for bad in (0, -3, 2.5, True, "2"):
        with pytest.raises(ValueError, match="positive int"):
            Discrete(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mask length"):
        space.sample(rng, (True,))
    with pytest.raises(ValueError, match="no action"):
        space.sample(rng, (False,) * 4)


def test_box_validates_samples_clips_and_contains():
    box = Box((-1.0, 0.0), (1.0, 2.0))
    assert box.shape == (2,) and box.bounded
    rng = random.Random(1)
    assert all(box.contains(box.sample(rng)) for _ in range(100))
    assert box.contains([0.5, 2.0]) and box.contains((1, 0))
    assert not box.contains((1.1, 0.0)) and not box.contains((0.0,)) and not box.contains("ab")
    assert not box.contains((True, 0.0)) and not box.contains(0.5)
    assert box.clip([5, -5]) == (1.0, 0.0)
    with pytest.raises(ValueError, match="length"):
        box.clip([1.0])
    for low, high in (((), ()), ((0.0,), (1.0, 2.0)), ((2.0,), (1.0,)), ((math.nan,), (1.0,))):
        with pytest.raises(ValueError):
            Box(low, high)
    assert Box.uniform(0.0, 1.0, 3).shape == (3,)
    with pytest.raises(ValueError, match="size"):
        Box.uniform(0.0, 1.0, 0)
    unbounded = Box((-math.inf,), (math.inf,))
    assert not unbounded.bounded and unbounded.contains((1e300,))
    with pytest.raises(ValueError, match="unbounded"):
        unbounded.sample(rng)


# ------------------------------------------------------------------------------- check_env
def test_check_env_accepts_a_correct_environment_and_its_wrapper():
    check_env(Toy())
    check_env(Wrapper(Toy()))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("int_obs", "finite floats"),
        ("nan_obs", "finite floats"),
        ("outside", "outside observation_space"),
        ("list_obs", "tuple"),
        ("short_obs", "tuple"),
        ("int_reward", "reward must be a finite float"),
        ("list_info", "JSON scalar"),
        ("flags", "bool"),
        ("five", "5-tuple"),
        ("empty_mask", "action_mask"),
        ("nondeterministic", "differ"),
    ],
)
def test_check_env_names_each_contract_violation(fault, message):
    with pytest.raises(AssertionError, match=message):
        check_env(Toy(fault))


def test_check_env_checks_declared_names_and_space_types():
    env = Toy()
    env.observation_names = ("only_one",)
    with pytest.raises(AssertionError, match="observation_names"):
        check_env(env)
    env = Toy()
    env.action_names = ("a", "b", "c")
    with pytest.raises(AssertionError, match="action_names"):
        check_env(env)


def test_wrapper_forwards_everything_and_describes_the_unwrapped_environment():
    inner = Toy()
    wrapper = Wrapper(Wrapper(inner))
    assert wrapper.unwrapped is inner
    assert wrapper.reset(seed=1) == inner.reset(seed=1)
    assert wrapper.action_mask() is None
    description = wrapper.describe()
    assert description["id"] == "test/Toy-v0"
    assert description["action"] == {"type": "discrete", "n": 2, "names": ["stay", "go"]}
    assert description["observation"] == {"size": 2, "names": ["a", "b"]}


# ------------------------------------------------------------------------------- registry
@pytest.fixture
def registered():
    register("test/Toy-v0", Toy, "A toy")
    yield "test/Toy-v0"
    unregister("test/Toy-v0")


def test_register_make_and_unregister(registered):
    assert list_envs()[registered] == "A toy"
    assert "vietquant/Trading-v0" in list_envs()
    env = make(registered)
    assert isinstance(env, Toy) and env.horizon == 6
    assert make(registered, {"horizon": 3}).horizon == 3
    assert make(registered, {"horizon": 3}, horizon=9).horizon == 9  # overrides win
    check_env(make(registered, horizon=4))
    unregister(registered)
    assert registered not in list_envs()
    register(registered, Toy)  # the fixture unregisters it again


def test_make_and_register_reject_bad_input(registered):
    with pytest.raises(ValueError, match="unknown config keys.*bogus"):
        make(registered, bogus=1)
    with pytest.raises(ValueError, match="horizon"):
        make(registered, horizon=0)
    with pytest.raises(ValueError, match="unknown environment"):
        make("test/Missing-v0")
    with pytest.raises(ValueError, match="already registered"):
        register(registered, Toy)
    with pytest.raises(ValueError, match="already registered"):
        register("vietquant/Trading-v0", Toy)
    for bad_id in ("Toy", "test/Toy", "test/Toy-vX", ""):
        with pytest.raises(ValueError, match="env id"):
            register(bad_id, Toy)
    with pytest.raises(ValueError, match="Env subclass"):
        register("test/NotEnv-v0", dict)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a registered custom"):
        unregister("vietquant/Trading-v0")
    with pytest.raises(ValueError, match="not a registered custom"):
        unregister("test/Missing-v0")


# ------------------------------------------------------------------------------- stdlib only
def test_rl_toolkit_imports_without_numpy():
    code = (
        "import sys\n"
        "import vietquant.rl.core, vietquant.rl.wrappers, vietquant.rl.agents\n"
        "import vietquant.rl.evaluate\n"
        "bad = [m for m in ('numpy', 'pandas', 'gymnasium') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr


# ----------------------------------------------------------------------------------- slot
def test_environment_slot_lists_the_builtins_without_importing_them():
    assert environments.slot == "rl_environments"
    assert environments.names() == sorted(registry_module._BUILTIN)
    assert len(registry_module._BUILTIN) == 15
    code = (
        "import sys; from vietquant.rl.registry import environments, list_envs; "
        "environments.names(); list(environments.describe()); list_envs(); "
        "print([m for m in ('numpy', 'gymnasium', 'vietquant.rl.trading') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_plugged_environment_is_made_and_listed(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("rl_environments", "test/Plugged-v0", Toy)
    try:
        env = make("test/Plugged-v0", horizon=3)
        assert isinstance(env, Toy) and env.horizon == 3
        assert list_envs()["test/Plugged-v0"].startswith("Contract-keeping toy")
        with pytest.raises(ValueError, match="already registered"):
            register("test/Plugged-v0", Toy)
    finally:
        layers.unplug("rl_environments", "test/Plugged-v0")
    assert "test/Plugged-v0" not in list_envs()
    with pytest.raises(ValueError, match="unknown environment"):
        make("test/Plugged-v0")


def test_switched_off_environment_is_refused(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("rl_environments", "vietquant/Hedging-v0")
    try:
        with pytest.raises(ValueError, match="switched off"):
            make("vietquant/Hedging-v0")
        assert "vietquant/Hedging-v0" not in list_envs()
    finally:
        layers.enable("rl_environments", "vietquant/Hedging-v0")
    assert make("vietquant/Hedging-v0").id == "vietquant/Hedging-v0"


def test_environment_slot_refuses_wrong_objects_and_names():
    with pytest.raises(PluginError, match="Env subclass"):
        layers.plug("rl_environments", "test/NotEnv-v0", dict)
    with pytest.raises(PluginError, match="Env subclass"):
        layers.plug("rl_environments", "test/Instance-v0", Toy())
    with pytest.raises(PluginError, match="names must match"):
        layers.plug("rl_environments", "toy", Toy)
    assert "test/NotEnv-v0" not in environments.known()
