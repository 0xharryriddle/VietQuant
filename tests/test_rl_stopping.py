from __future__ import annotations

import math
import statistics

import pytest

from vietquant.derivatives import crr_price
from vietquant.rl.core import check_env
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.optimal_stopping import (
    AmericanOptionEnv,
    baseline_policies,
    binomial_price,
    european_price,
)

VARIANTS = [
    {},
    {"model": "heston"},
    {"kind": "call", "dividend": 0.08},
    {"exercise_every": 10, "n_dates": 30},
]


@pytest.mark.parametrize("config", VARIANTS, ids=lambda c: ",".join(c) or "default")
def test_contract(config: dict) -> None:
    env = AmericanOptionEnv.from_config(config)
    check_env(env, steps=env.n_dates + 5)
    assert env.describe()["id"] == "vietquant/AmericanOption-v0"
    assert env.describe()["action"]["names"] == ["continue", "exercise"]


def test_mask_and_exercise_dates() -> None:
    env = AmericanOptionEnv(n_dates=6, exercise_every=3)
    env.reset(seed=0)
    masks = []
    for _ in range(7):
        masks.append(env.action_mask())
        _, _, done, _, _ = env.step(0) if env.action_mask()[0] else env.step(1)
    assert masks == [
        (True, True),  # date 0: Bermudan dates are multiples of 3
        (True, False),
        (True, False),
        (True, True),
        (True, False),
        (True, False),
        (False, True),  # maturity: must exercise
    ]
    assert done
    assert env.action_mask() is None


def test_disallowed_actions_raise() -> None:
    env = AmericanOptionEnv(n_dates=4, exercise_every=2)
    env.reset(seed=0)
    env.step(0)
    with pytest.raises(ValueError, match="not allowed"):
        env.step(1)
    with pytest.raises(ValueError, match="action"):
        env.step(2)
    for _ in range(3):
        if env.action_mask()[0]:
            env.step(0)
    with pytest.raises(ValueError, match="not allowed"):
        env.step(0)
    env.step(1)
    with pytest.raises(RuntimeError, match="finished"):
        env.step(1)


def test_reward_is_the_discounted_payoff_at_exercise() -> None:
    env = AmericanOptionEnv(rate=0.05, n_dates=10)
    env.reset(seed=3)
    for _ in range(4):
        _, reward, done, _, info = env.step(0)
        assert reward == 0.0 and not done and not info["exercised"]
    spot = env._path[4]
    _, reward, done, truncated, info = env.step(1)
    assert done and not truncated and info["exercised"]
    assert info["spot"] == spot
    assert info["payoff"] == pytest.approx(max(100.0 - spot, 0.0))
    assert reward == pytest.approx(math.exp(-0.05 * 4 * 0.1) * max(100.0 - spot, 0.0))
    assert info["discounted_payoff"] == reward


def test_observation_is_causal_and_clipped() -> None:
    env = AmericanOptionEnv(n_dates=5, model="heston")
    obs, info = env.reset(seed=2)
    assert obs[0] == 1.0 and obs[1] == pytest.approx(1.0) and obs[3] == pytest.approx(0.04)
    obs, _, _, _, info = env.step(0)
    assert obs[0] == pytest.approx(0.8)
    assert obs[1] == pytest.approx(env._path[1] / env.strike)


def test_resets_are_reproducible() -> None:
    a, b = AmericanOptionEnv(), AmericanOptionEnv()

    def sequence(env: AmericanOptionEnv) -> list[float]:
        out = []
        env.reset(seed=5)
        out.append(env.step(0)[0][1])
        for _ in range(2):
            env.reset()
            out.append(env.step(0)[0][1])
        return out

    seq_a, seq_b = sequence(a), sequence(b)
    assert seq_a == seq_b
    assert len(set(seq_a)) == 3


def _price(env: AmericanOptionEnv, policy, episodes: int, seed: int = 1000) -> tuple[float, float]:
    result = evaluate_policy(env, policy, episodes=episodes, seed=seed, n_boot=20)
    return result["mean_return"], result["std_return"] / math.sqrt(episodes)


def test_binomial_boundary_policy_earns_the_binomial_price() -> None:
    env = AmericanOptionEnv()
    policies = baseline_policies(env)
    price = binomial_price(env)
    european = european_price(env)
    mean, err = _price(env, policies["binomial_boundary"], 8000)
    assert abs(mean - price) < 4 * err + 0.03
    assert price > european + 0.4
    never_mean, never_err = _price(env, policies["never"], 8000)
    assert abs(never_mean - european) < 4 * never_err  # holding to expiry is the European option
    # same paths: the boundary rule clearly beats holding
    boundary = evaluate_policy(
        env, policies["binomial_boundary"], episodes=3000, seed=1000, n_boot=20
    )
    never = evaluate_policy(env, policies["never"], episodes=3000, seed=1000, n_boot=20)
    gap = [a - b for a, b in zip(boundary["returns"], never["returns"], strict=True)]
    assert statistics.fmean(gap) > 0.3


def test_lsm_policy_earns_the_binomial_price_out_of_sample() -> None:
    env = AmericanOptionEnv()
    mean, err = _price(env, baseline_policies(env)["lsm"], 8000)
    assert abs(mean - binomial_price(env)) < 4 * err + 0.05


def test_exercise_immediately_earns_the_intrinsic_value() -> None:
    env = AmericanOptionEnv(s0=90.0)
    mean, err = _price(env, baseline_policies(env)["exercise_immediately"], 50)
    assert mean == pytest.approx(10.0) and err == pytest.approx(0.0)
    assert binomial_price(env) > 10.0  # the option is worth more alive than the 10 intrinsic


def test_bermudan_baselines_respect_the_exercise_dates() -> None:
    env = AmericanOptionEnv(exercise_every=10)
    policies = baseline_policies(env)
    price = binomial_price(env)
    assert price < binomial_price(AmericanOptionEnv())
    for name in ("binomial_boundary", "lsm"):
        mean, err = _price(env, policies[name], 6000)
        assert abs(mean - price) < 4 * err + 0.05, name
    observation, info = env.reset(seed=1)
    observation, *_ = env.step(0)
    assert observation[2] == 0.0  # date 1 is not an exercise date
    assert policies["binomial_boundary"](observation, {"action_mask": env.action_mask()}) == 0


def test_call_without_dividends_is_never_exercised_early() -> None:
    env = AmericanOptionEnv(kind="call", dividend=0.0, rate=0.05)
    price = crr_price(100, 100, 1.0, 0.05, 0.2, 0.0, "call", steps=500)
    assert price == pytest.approx(european_price(env), abs=0.01)
    policy = baseline_policies(env)["binomial_boundary"]
    obs, info = env.reset(seed=0)
    for _ in range(env.n_dates):
        assert policy(obs, info) == 0
        obs, _, _, _, info = env.step(0)


def test_heston_lsm_beats_holding_to_expiry() -> None:
    env = AmericanOptionEnv(model="heston", n_dates=25)
    policies = baseline_policies(env, n_train=2500)
    assert "binomial_boundary" not in policies
    lsm = evaluate_policy(env, policies["lsm"], episodes=2500, seed=500, n_boot=20)
    never = evaluate_policy(env, policies["never"], episodes=2500, seed=500, n_boot=20)
    gap = [a - b for a, b in zip(lsm["returns"], never["returns"], strict=True)]
    assert statistics.fmean(gap) > 0.2
    with pytest.raises(ValueError, match="gbm"):
        binomial_price(env)


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ({"bogus": 1}, "bogus"),
        ({"kind": "straddle"}, "kind"),
        ({"s0": 0}, "s0"),
        ({"strike": -1}, "strike"),
        ({"maturity": 0}, "maturity"),
        ({"rate": float("inf")}, "rate"),
        ({"dividend": -0.1}, "dividend"),
        ({"model": "sabr"}, "model"),
        ({"sigma": "x"}, "sigma"),
        ({"n_dates": 0}, "n_dates"),
        ({"n_dates": 10, "exercise_every": 11}, "exercise_every"),
        ({"v0": 0.04}, "v0"),
        ({"model": "heston", "sigma": 0.2}, "sigma"),
        ({"model": "heston", "rho": 2.0}, "rho"),
        ({"seed": -3}, "seed"),
    ],
)
def test_config_validation_names_the_field(config: dict, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        AmericanOptionEnv.from_config(config)


def test_baselines_reject_other_envs_and_bad_sizes() -> None:
    with pytest.raises(ValueError, match="AmericanOptionEnv"):
        baseline_policies(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_train"):
        baseline_policies(AmericanOptionEnv(), n_train=1)
