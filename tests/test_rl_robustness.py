"""Robustness tools: domain randomisation, latency, scenario tables, stress search, regimes."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.rl import policies
from vietquant.rl.core import check_env
from vietquant.rl.robustness import (
    DomainRandomization,
    LatencyWrapper,
    adversarial_stress,
    evaluate_robustness,
    random_scenarios,
    regime_conditioned_metrics,
    sensitivity_curve,
    stress_env_factory,
    stress_evaluator,
)
from vietquant.rl.trading import TradingEnv

pytest.importorskip("vietquant.synth")

T0 = datetime(2020, 1, 1, tzinfo=UTC)
FEATURES = ["returns:1", "rsi:14"]


def small_data(periods: int = 160, seed: int = 2) -> MarketData:
    _, bars = synthetic_universe(["AAA"], start=T0, periods=periods, seed=seed)
    return MarketData.from_bars(bars)


# ---------------------------------------------------------------------- DomainRandomization


def make_dr(seed: int = 0) -> DomainRandomization:
    data = small_data()

    def build(draw):
        return TradingEnv(data, features=FEATURES, episode_length=40, random_start=True, **draw)

    return DomainRandomization(
        build,
        {
            "commission_bps": {"loguniform": [0.5, 20.0]},
            "slippage_bps": [0.0, 10.0],
            "clip": {"choice": [3.0, 5.0]},
        },
        seed=seed,
    )


def test_domain_randomization_passes_check_env_and_records_draw():
    env = make_dr()
    check_env(env, seed=3, steps=60)
    _, info = env.reset(seed=1)
    assert {"dr_commission_bps", "dr_slippage_bps", "dr_clip"} <= set(info)
    assert 0.5 <= info["dr_commission_bps"] <= 20.0 and info["dr_clip"] in (3.0, 5.0)
    _, _, _, _, step_info = env.step(1)
    assert step_info["dr_commission_bps"] == info["dr_commission_bps"]
    assert env.env.commission_bps == info["dr_commission_bps"]  # the draw is really applied


def test_domain_randomization_is_deterministic_and_resamples_each_reset():
    def sequence(seed):
        env = make_dr()
        env.reset(seed=seed)
        out = [dict(env.draws[-1])]
        for _ in range(4):
            env.reset()
            out.append(dict(env.draws[-1]))
        return out

    a, b = sequence(7), sequence(7)
    assert a == b
    assert len({d["commission_bps"] for d in a}) == 5  # a new draw every episode
    assert sequence(8) != a
    # reset(seed=s) restarts the sequence, independent of what happened before
    env = make_dr()
    env.reset(seed=7)
    env.reset()
    env.reset(seed=7)
    assert env.draws[-1] == a[0]


def test_domain_randomization_paired_across_policies():
    from vietquant.rl.evaluate import evaluate_policy

    env = make_dr()
    flat = evaluate_policy(
        env, lambda o, i=None: 1, episodes=4, seed=5, info_keys=["dr_slippage_bps"]
    )
    hold = evaluate_policy(
        env, lambda o, i=None: 2, episodes=4, seed=5, info_keys=["dr_slippage_bps"]
    )
    assert flat["info_means"] == hold["info_means"]  # same draws whatever the policy does


def test_domain_randomization_validation():
    data = small_data()
    build = lambda d: TradingEnv(data, features=FEATURES, **d)  # noqa: E731
    with pytest.raises(ValueError, match="non-empty"):
        DomainRandomization(build, {})
    with pytest.raises(ValueError, match="unknown rule"):
        DomainRandomization(build, {"commission_bps": {"gauss": [0, 1]}})
    with pytest.raises(ValueError, match="lo <= hi"):
        DomainRandomization(build, {"commission_bps": [3.0, 1.0]})
    with pytest.raises(ValueError, match="JSON scalar"):
        DomainRandomization(build, {"features": {"choice": [["rsi:14"], ["returns:1"]]}})


def test_domain_randomization_rejects_space_change():
    data = small_data()
    env = DomainRandomization(
        lambda d: TradingEnv(data, features=FEATURES[: d["n"]]), {"n": {"choice": [1, 2]}}, seed=0
    )
    with pytest.raises(ValueError, match="space"):
        for _ in range(20):
            env.reset()


def test_domain_randomization_for_registered_env():
    env = DomainRandomization.for_env(
        "vietquant/Trading-v0",
        {
            "data": {"synthetic": {"symbols": ["SYN"], "periods": 120, "seed": 1}},
            "features": FEATURES,
        },
        {"commission_bps": [1.0, 5.0]},
    )
    check_env(env, steps=30)


# ---------------------------------------------------------------------- LatencyWrapper


def test_latency_wrapper_delays_actions_exactly():
    data = small_data()
    base = TradingEnv(data, features=FEATURES, commission_bps=0.0, slippage_bps=0.0)
    delayed = LatencyWrapper(
        TradingEnv(data, features=FEATURES, commission_bps=0.0, slippage_bps=0.0), 2
    )
    check_env(delayed, steps=40)
    base.reset(seed=0)
    delayed.reset(seed=0)
    chosen = [2, 0, 2, 2, 0, 1]
    targets_base, targets_delayed = [], []
    for a in chosen:
        targets_base.append(base.step(a)[4]["target_position"])
        _, _, _, _, info = delayed.step(a)
        targets_delayed.append(info["target_position"])
        assert info["latency"] == 2
    flat, long_, short = 0.0, 1.0, -1.0
    assert targets_base == [long_, short, long_, long_, short, flat]
    assert targets_delayed == [flat, flat, *targets_base[:4]]  # neutral first, then 2 late
    with pytest.raises(ValueError, match="delay"):
        LatencyWrapper(base, -1)


def test_latency_wrapper_replaces_a_delayed_action_the_mask_no_longer_allows():
    from vietquant.rl.optimal_stopping import AmericanOptionEnv

    # "continue" chosen at date 9 arrives at maturity, where only "exercise" is allowed: the
    # neutral action (continue) is not allowed either, so the first allowed one is played, and
    # the episode is the European option of the same path
    plain = AmericanOptionEnv(n_dates=10)
    delayed = LatencyWrapper(AmericanOptionEnv(n_dates=10), 1)
    for seed in range(5):
        plain.reset(seed=seed)
        delayed.reset(seed=seed)
        done, flags = False, []
        while not done:
            _, expected, _, _, _ = plain.step(0 if plain.action_mask()[0] else 1)
            _, reward, done, _, info = delayed.step(0)
            flags.append(info["latency_replaced"])
        assert reward == expected and info["exercised"] and info["step"] == 10
        assert flags == [False] * 10 + [True]
    # no delay: the action is the agent's own choice of now, so a forbidden one is an error
    undelayed = LatencyWrapper(AmericanOptionEnv(n_dates=3), 0)
    undelayed.reset(seed=0)
    for _ in range(3):
        undelayed.step(0)
    with pytest.raises(ValueError, match="'continue' is not allowed"):
        undelayed.step(0)


# ---------------------------------------------------------------------- robustness table


FACTORY = stress_env_factory(features=FEATURES, commission_bps=1.0, slippage_bps=1.0)


def trend_policy(env):
    return policies.sma_trend(env, 5, 20)  # a trend-following rule


def test_trend_policy_degrades_under_mean_reversion():
    result = evaluate_robustness(
        FACTORY,
        {"trend": trend_policy, "flat": policies.flat},
        ["trend", "mean_reverting"],
        n_draws=6,
        seed=1,
    )
    mean = {
        (p, s): m
        for p, s, m in zip(
            result.table["policy"], result.table["scenario"], result.table["mean"], strict=True
        )
    }
    assert mean[("trend", "trend")] > 0.2  # works in the regime it was built for
    assert mean[("trend", "mean_reverting")] < -0.1  # whipsawed by mean reversion
    assert mean[("trend", "mean_reverting")] < mean[("trend", "trend")] - 0.3
    assert mean[("flat", "trend")] == 0.0  # sanity: no position, no return
    # the trend policy beats flat in one scenario and loses in the other: ranking flips
    assert result.rank_stability == pytest.approx(-1.0)
    row = result.summary.to_dict()
    assert row["worst_scenario_mean"][0] == mean[("trend", "mean_reverting")]
    assert row["rank_worst"][0] == 2.0


def test_robustness_table_statistics_and_determinism():
    kwargs = {"n_draws": 5, "seed": 3, "cvar_alpha": 0.4}
    a = evaluate_robustness(FACTORY, {"trend": trend_policy}, ["crash"], **kwargs)
    b = evaluate_robustness(FACTORY, {"trend": trend_policy}, ["crash"], **kwargs)
    assert a.to_dict() == b.to_dict()
    series = sorted(a.values["trend"]["crash"])
    row = a.table.to_dict()
    assert row["worst"][0] == series[0] and row["best"][0] == series[-1]
    assert row["cvar"][0] == pytest.approx(sum(series[:2]) / 2)  # ceil(0.4 * 5) = 2 worst draws
    assert row["mean"][0] == pytest.approx(sum(series) / 5)
    assert a.rank_stability is None  # one policy, one scenario
    with pytest.raises(ValueError, match="metric"):
        evaluate_robustness(FACTORY, {"t": trend_policy}, ["crash"], metric="nope")
    with pytest.raises(ValueError, match="preset"):
        evaluate_robustness(FACTORY, {"t": trend_policy}, ["nonexistent"])


def test_costs_hurt_and_cost_multiplier_reaches_the_env():
    base = {"model": "gbm", "n_steps": 160, "params": {"mu": 0.0, "sigma": 0.2}}
    cheap = evaluate_robustness(
        FACTORY, {"t": trend_policy}, {"s": {**base, "cost_multiplier": 1.0}}, n_draws=4, seed=2
    )
    dear = evaluate_robustness(
        FACTORY, {"t": trend_policy}, {"s": {**base, "cost_multiplier": 30.0}}, n_draws=4, seed=2
    )
    # same simulated markets, only costs differ
    assert dear.table["mean"][0] < cheap.table["mean"][0]
    env = FACTORY(small_data(), {"cost_multiplier": 3.0})
    assert env.commission_bps == 3.0 and env.slippage_bps == 3.0


def test_random_scenarios_deterministic_and_valid():
    a = random_scenarios(6, seed=4)
    assert a == random_scenarios(6, seed=4) and a != random_scenarios(6, seed=5)
    drifts = [s["params"]["mu"] for s in a.values()]
    assert min(drifts) < 0 < max(drifts)  # both drift signs occur
    for spec in a.values():
        assert 0.10 <= spec["params"]["sigma"] <= 0.60
        assert 0.25 <= spec["volume_multiplier"] <= 1.0
        assert spec["cost_multiplier"] >= 1.0  # 1/sqrt(L) >= 1
    result = evaluate_robustness(FACTORY, {"hold": policies.buy_and_hold}, a, n_draws=2, seed=0)
    assert len(result.table["scenario"]) == 6 and all(
        math.isfinite(m) for m in result.table["mean"]
    )


def test_sensitivity_curve_costs_and_parameter_validation():
    curve = sensitivity_curve(
        FACTORY, trend_policy, "trend", "cost_multiplier", [1.0, 10.0, 50.0], n_draws=4, seed=1
    )
    means = curve["mean"]
    assert means[0] > means[1] > means[2]  # more costs, monotonically worse (same markets)
    assert list(curve["value"]) == [1.0, 10.0, 50.0]
    vol = sensitivity_curve(FACTORY, trend_policy, "trend", "sigma", [0.1, 0.3], n_draws=3)
    assert len(vol["mean"]) == 2
    with pytest.raises(ValueError, match="not a parameter"):
        sensitivity_curve(FACTORY, trend_policy, "trend", "kappa", [1.0])


# ---------------------------------------------------------------------- adversarial


def test_adversarial_stress_finds_the_worst_corner():
    # a synthetic objective with its minimum at (cost=4, latency=3): the search must find it
    def objective(p):
        return (p["cost_multiplier"] - 4.0) ** 2 * 0.1 + abs(p["latency"] - 3) - 5.0

    found = adversarial_stress(
        objective, {"cost_multiplier": (1.0, 4.0), "latency": (0, 3)}, budget=40, seed=0
    )
    assert found["params"] == {"cost_multiplier": 4.0, "latency": 3}
    assert found["value"] == pytest.approx(-5.0)
    assert found["evaluations"] == 40 and isinstance(found["params"]["latency"], int)
    again = adversarial_stress(
        objective, {"cost_multiplier": (1.0, 4.0), "latency": (0, 3)}, budget=40, seed=0
    )
    assert again == found
    with pytest.raises(ValueError, match="lo <= hi"):
        adversarial_stress(objective, {"cost_multiplier": (4.0, 1.0)})


def test_stress_evaluator_worse_with_costs_and_latency():
    data = small_data(260, seed=5)
    evaluate = stress_evaluator(FACTORY, trend_policy, data, seeds=(0,))
    nominal = evaluate({"cost_multiplier": 1.0, "latency": 0})
    harsh = evaluate({"cost_multiplier": 40.0, "latency": 0})
    assert harsh < nominal
    found = adversarial_stress(
        evaluate, {"cost_multiplier": (1.0, 40.0), "latency": (0, 3)}, budget=12, seed=1
    )
    assert found["value"] <= harsh + 1e-12
    assert found["value"] == min(v for _, v in found["history"])
    with pytest.raises(ValueError, match="unknown stress"):
        evaluate({"bogus": 1.0})


# ---------------------------------------------------------------------- regimes


def test_regime_conditioned_metrics_partition_the_episode():
    data = small_data(420, seed=3)
    env = TradingEnv(data, features=FEATURES, commission_bps=0.0, slippage_bps=0.0)
    table = regime_conditioned_metrics(env, policies.buy_and_hold(env), data, "AAA", seed=0)
    steps = list(table["steps"])
    assert sum(steps) == env.n_steps
    assert sum(table["share"]) == pytest.approx(1.0)
    assert set(table["regime"]) <= {
        "trend_quiet",
        "trend_volatile",
        "range_quiet",
        "range_volatile",
        "unclassified",
    }
    # compounded regime returns multiply back to the total return of the episode
    total = math.prod(1.0 + r for r in table["total_return"]) - 1.0
    from vietquant.rl.validation import episode_metrics

    assert total == pytest.approx(
        episode_metrics(env, policies.buy_and_hold(env), seed=0)["total_return"]
    )
