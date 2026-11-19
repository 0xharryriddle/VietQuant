"""PortfolioEnv: weight mapping, timing and causality, accounting, costs, validation."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar, from_ns, to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.rl import policies
from vietquant.rl.core import check_env
from vietquant.rl.portfolio import PortfolioEnv
from vietquant.rl.registry import make

T0 = datetime(2020, 1, 1, tzinfo=UTC)
SYMBOLS = ["AAA", "BBB", "CCC"]


def hand_data(series: dict[str, tuple[list[float], list[float]]]) -> MarketData:
    bars = []
    for symbol, (opens, closes) in series.items():
        for i, (o, c) in enumerate(zip(opens, closes, strict=True)):
            o_d, c_d = Decimal(str(o)), Decimal(str(c))
            ts = to_ns(T0) + i * NS_PER_DAY
            bars.append(Bar(symbol, ts, o_d, max(o_d, c_d), min(o_d, c_d), c_d))
    return MarketData.from_bars(bars)


def hand_env(**kwargs) -> PortfolioEnv:
    """Two assets, five bars, ``returns:1`` only: decisions at bars 1, 2 and 3."""
    data = hand_data(
        {
            "A": ([100, 100, 100, 132, 132], [100, 100, 120, 132, 132]),
            "B": ([100, 100, 100, 90, 99], [100, 100, 90, 99, 99]),
        }
    )
    kwargs.setdefault("commission_bps", 0.0)
    kwargs.setdefault("slippage_bps", 0.0)
    kwargs.setdefault("weights", "long_only")
    return PortfolioEnv(data, features=["returns:1"], normalize="none", **kwargs)


def synthetic(periods: int = 300, seed: int = 3) -> tuple[MarketData, list[Bar]]:
    _, bars = synthetic_universe(SYMBOLS, start=T0, periods=periods, seed=seed)
    return MarketData.from_bars(bars), bars


def iso(ts_ns: int) -> str:
    return from_ns(ts_ns).isoformat()


# ------------------------------------------------------------------ weight mapping


def test_softmax_has_implicit_cash_and_matches_the_formula():
    env = hand_env(weights="softmax")
    w = env.weights_from_action((0.0, math.log(2.0)))
    assert w == pytest.approx((1 / 4, 2 / 4))  # exp(a)/(1+sum exp)
    assert 1 - sum(w) == pytest.approx(1 / 4)
    big = env.weights_from_action((10.0, 10.0))
    assert sum(big) < 1.0 and sum(big) > 0.9998


def test_long_only_clips_and_normalises_only_above_full_investment():
    env = hand_env(weights="long_only")
    assert env.weights_from_action((0.3, 0.2)) == (0.3, 0.2)  # remainder is cash
    assert env.weights_from_action((0.8, 0.8)) == pytest.approx((0.5, 0.5))
    assert env.weights_from_action((0.0, 0.0)) == (0.0, 0.0)
    with pytest.raises(ValueError, match="action"):
        env.weights_from_action((-0.1, 0.5))


def test_long_short_scales_to_max_leverage():
    env = hand_env(weights="long_short", max_leverage=1.5)
    w = env.weights_from_action((1.0, -1.0))
    assert sum(abs(x) for x in w) == pytest.approx(1.5) and w[0] == pytest.approx(0.75)
    assert env.weights_from_action((0.5, -0.25)) == (0.5, -0.25)  # already within the limit


@pytest.mark.parametrize("mode", ["softmax", "long_only", "long_short"])
def test_action_for_weights_inverts_the_mapping(mode):
    env = hand_env(weights=mode)
    for target in ((0.2, 0.3), (0.7, 0.2), (0.0, 0.5)):
        got = env.weights_from_action(env.action_for_weights(target))
        assert got == pytest.approx(target, abs=1e-4 if mode == "softmax" else 1e-9)
    full = env.weights_from_action(env.action_for_weights((0.75, 0.25)))
    assert full == pytest.approx((0.75, 0.25), abs=1e-3)  # softmax keeps ~exp(-10) cash


# ------------------------------------------------------------------ timing and accounting


def test_one_shot_equal_weight_then_drift_without_rebalancing_matches_hand_computation():
    env = hand_env(rebalance_every=2)
    env.reset(seed=0)
    # decision at bar 1 -> fill at open of bar 2 (100, 100); bars close 120 / 90.
    obs, r1, _, _, i1 = env.step((0.5, 0.5))
    assert i1["equity"] == pytest.approx(1.05) and r1 == pytest.approx(math.log(1.05))
    assert i1["weight:A"] == pytest.approx(0.6 / 1.05) and i1["weight:B"] == pytest.approx(
        0.45 / 1.05
    )
    assert i1["cash_weight"] == pytest.approx(0.0, abs=1e-12) and i1["rebalanced"] is True
    assert i1["turnover"] == pytest.approx(1.0)
    # not a rebalancing step: the action is ignored, A gaps 120 -> 132 and B drifts 90 -> 90.
    obs, r2, _, _, i2 = env.step((1.0, 0.0))
    assert i2["rebalanced"] is False and i2["turnover"] == 0.0 and i2["cost"] == 0.0
    assert i2["equity"] == pytest.approx(0.66 + 0.45 * 1.1)
    # rebalancing step: all in A at the flat open of bar 4.
    _, _, done, _, i3 = env.step((1.0, 0.0))
    assert done and i3["rebalanced"] is True
    assert i3["turnover"] == pytest.approx(abs(1 - 0.66 / 1.155) + 0.495 / 1.155)
    assert i3["equity"] == pytest.approx(1.155)
    assert i3["weight:A"] == pytest.approx(1.0) and i3["weight:B"] == pytest.approx(0.0, abs=1e-12)


def test_action_at_t_cannot_earn_bar_t_moves():
    # Both assets jump inside bar 2 (open 100, close 150); everything else is flat.
    series = {
        s: ([100.0, 100.0, 100.0, 150.0, 150.0], [100.0, 100.0, 150.0, 150.0, 150.0])
        for s in ("A", "B")
    }
    env = PortfolioEnv(
        hand_data(series),
        features=["returns:1"],
        normalize="none",
        weights="long_only",
        commission_bps=0.0,
        slippage_bps=0.0,
    )
    env.reset(seed=0)
    _, _, _, _, early = env.step((0.5, 0.5))  # decision at bar 1 earns bar 2's jump
    assert early["equity"] == pytest.approx(1.5)
    env.reset(seed=0)
    env.step((0.0, 0.0))
    _, _, _, _, late = env.step((0.5, 0.5))  # decision at bar 2 sees the jump but cannot trade it
    assert late["equity"] == pytest.approx(1.0)


def test_costs_are_charged_on_turnover_including_drift():
    env = hand_env(commission_bps=10.0, slippage_bps=10.0)
    env.reset(seed=0)
    _, _, _, _, i1 = env.step((0.5, 0.5))  # cash -> invested: turnover 1
    assert i1["cost"] == pytest.approx(0.002)
    assert i1["equity"] == pytest.approx(1.05 - 0.002 * 1.05 / 1.05 * 1.05, rel=1e-3)
    previous = i1["equity"]
    drifted_a = i1["weight:A"] * 1.1 / (i1["weight:A"] * 1.1 + i1["weight:B"])
    _, _, _, _, i2 = env.step((0.5, 0.5))  # back to 50/50 after drift
    expected_turnover = 2 * abs(0.5 - drifted_a)
    assert i2["turnover"] == pytest.approx(expected_turnover)
    e_open = previous * (i1["weight:A"] * 1.1 + i1["weight:B"])
    assert i2["cost"] == pytest.approx(expected_turnover * e_open * 0.002)


@pytest.mark.parametrize(
    "mode_config",
    [
        {"weights": "softmax"},
        {"weights": "long_only", "rebalance_every": 3},
        {"weights": "long_short", "max_leverage": 2.0},
    ],
)
def test_pnl_minus_cost_is_equity_change_and_weights_sum_with_cash(mode_config):
    data, _ = synthetic()
    env = PortfolioEnv(
        data, commission_bps=8.0, slippage_bps=4.0, initial_equity=3.0, **mode_config
    )
    rng = random.Random(1)
    env.reset(seed=0)
    previous = 3.0
    total_pnl = total_cost = 0.0
    steps = 0
    done = False
    while not done and steps < 200:
        _, reward, done, _, info = env.step(env.action_space.sample(rng))
        assert info["pnl"] - info["cost"] == pytest.approx(info["equity"] - previous, abs=1e-10)
        assert reward == pytest.approx(math.log(info["equity"] / previous))
        weights = [info[f"weight:{s}"] for s in env.symbols]
        assert sum(weights) + info["cash_weight"] == pytest.approx(1.0)
        assert info["gross_leverage"] == pytest.approx(sum(abs(w) for w in weights))
        previous = info["equity"]
        total_pnl += info["pnl"]
        total_cost += info["cost"]
        steps += 1
    assert total_cost > 0
    assert total_pnl - total_cost == pytest.approx(previous - 3.0, abs=1e-9)


def test_benchmark_relative_reward_is_excess_over_equal_weight():
    data, _ = synthetic()
    rng = random.Random(6)
    env = PortfolioEnv(data, benchmark="equal_weight", weights="long_only", episode_length=60)
    env.reset(seed=0)
    previous, bench = 1.0, 1.0
    done = False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample(rng))
        bench_ret = info["benchmark_equity"] / bench - 1
        assert reward == pytest.approx(math.log(info["equity"] / previous) - math.log1p(bench_ret))
        previous, bench = info["equity"], info["benchmark_equity"]
    assert bench != 1.0
    assert "benchmark_equity" not in PortfolioEnv(data).reset(seed=0)[1]


@pytest.mark.parametrize(
    "reward", ["pnl", "differential_sharpe", {"type": "risk_adjusted", "turnover_penalty": 0.5}]
)
def test_reward_variants_run_and_turnover_penalty_bites(reward):
    data, _ = synthetic()
    rng = random.Random(2)
    actions = [tuple(rng.uniform(0, 1) for _ in SYMBOLS) for _ in range(50)]

    def total(r):
        env = PortfolioEnv(data, weights="long_only", reward=r, episode_length=50)
        env.reset(seed=0)
        return sum(env.step(a)[1] for a in actions)

    assert math.isfinite(total(reward))
    plain = total("log_return")
    penalised = total({"type": "risk_adjusted", "turnover_penalty": 0.5})
    assert penalised < plain


# ------------------------------------------------------------------ causality and determinism


def test_observations_do_not_change_when_later_bars_are_perturbed():
    data, bars = synthetic()
    cut = 200
    changed = [
        b
        if i // len(SYMBOLS) <= cut
        else Bar(b.symbol, b.ts_ns, b.open * 2, b.high * 2, b.low * 2, b.close * 2, b.volume)
        for i, b in enumerate(bars)
    ]
    a, b = PortfolioEnv(data, window=2), PortfolioEnv(MarketData.from_bars(changed), window=2)
    cutoff = iso(bars[cut * len(SYMBOLS)].ts_ns)
    rng = random.Random(3)
    obs_a, info_a = a.reset(seed=0)
    obs_b, _ = b.reset(seed=0)
    compared = 0
    while info_a["ts"] <= cutoff:
        assert obs_a == obs_b
        compared += 1
        action = tuple(rng.uniform(-10, 10) for _ in SYMBOLS)
        obs_a, r_a, _, _, info_a = a.step(action)
        obs_b, r_b, _, _, _ = b.step(action)
        if info_a["ts"] <= cutoff:
            assert r_a == r_b
    assert compared > 50
    action = tuple(rng.uniform(-10, 10) for _ in SYMBOLS)
    assert a.step(action)[0] != b.step(action)[0]


def test_seeded_trajectories_repeat_and_random_starts_vary():
    data, _ = synthetic(500)

    def trajectory(seed):
        env = PortfolioEnv(data, episode_length=40, random_start=True)
        rng = random.Random(0)
        out = []
        for episode in range(4):
            obs, info = env.reset(seed=seed) if episode == 0 else env.reset()
            out.append(info["ts"])
            done = False
            while not done:
                obs, reward, done, _, info = env.step(env.action_space.sample(rng))
                out.append((obs, reward))
        return out

    assert trajectory(5) == trajectory(5)
    assert trajectory(5) != trajectory(6)


def test_split_shares_data_and_gives_disjoint_ranges():
    data, bars = synthetic(400)
    env = PortfolioEnv(data)
    train = env.split(end=iso(bars[240 * 3].ts_ns))
    test = env.split(start=iso(bars[241 * 3].ts_ns))
    assert train.timeline[-1] < test.timeline[0]
    full = PortfolioEnv(data, start=iso(bars[241 * 3].ts_ns))
    assert test.reset(seed=0) == full.reset(seed=0)


# ------------------------------------------------------------------ contract and config


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"weights": "long_only", "benchmark": "equal_weight"},
        {"weights": "long_short", "max_leverage": 2.0, "rebalance_every": 5, "window": 2},
        {"reward": "differential_sharpe", "episode_length": 50, "random_start": True},
        {"symbols": ["CCC", "AAA"], "normalize": "none", "reward": {"type": "risk_adjusted"}},
    ],
)
def test_check_env_passes(config):
    check_env(make("vietquant/Portfolio-v0", config))


def test_observation_names_cover_every_component_in_documented_order():
    env = make("vietquant/Portfolio-v0", symbols=["CCC", "AAA"], features=["returns:5", "rsi:14"])
    assert env.observation_names == (
        "CCC:returns_5",
        "CCC:rsi_14",
        "AAA:returns_5",
        "AAA:rsi_14",
        "weight:CCC",
        "weight:AAA",
        "cash_weight",
        "time_remaining",
    )
    assert env.action_names == ("softmax:CCC", "softmax:AAA")
    obs, info = env.reset(seed=0)
    assert len(obs) == len(env.observation_names) and info["weight:CCC"] == 0.0


def test_misaligned_timelines_are_rejected():
    full = {
        "A": ([100.0] * 60, [100.0] * 60),
        "B": ([100.0] * 59, [100.0] * 59),
    }
    with pytest.raises(ValueError, match="different timelines"):
        PortfolioEnv(hand_data(full), features=["returns:1"])


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ({"bogus": 1}, "bogus"),
        ({"weights": "kelly"}, "weights"),
        ({"max_leverage": 0}, "max_leverage"),
        ({"rebalance_every": 0}, "rebalance_every"),
        ({"commission_bps": -2}, "commission_bps"),
        ({"slippage_bps": None}, "slippage_bps"),
        ({"benchmark": "spx"}, "benchmark"),
        ({"reward": "sortino"}, "reward"),
        ({"symbols": []}, "symbols"),
        ({"symbols": ["AAA", "AAA"]}, "symbols"),
        ({"symbols": ["ZZZ"]}, "ZZZ"),
        ({"features": ["rsi:abc"]}, "features"),
        ({"window": 0}, "window"),
        ({"episode_length": 10**7}, "episode_length"),
        ({"random_start": True}, "random_start"),
        ({"end": "2019-01-01T00:00:00Z"}, "no tradable bars"),
        ({"initial_equity": -1}, "initial_equity"),
        ({"stop_equity": 2}, "stop_equity"),
    ],
)
def test_invalid_configs_name_the_field(config, field):
    with pytest.raises(ValueError, match=field):
        PortfolioEnv.from_config(config)


def test_invalid_actions_and_lifecycle_are_rejected():
    env = make("vietquant/Portfolio-v0")
    with pytest.raises(RuntimeError, match="reset"):
        env.step((0.0,) * 4)
    env.reset(seed=0)
    for bad in ((0.0,) * 3, (float("nan"),) * 4, (11.0, 0.0, 0.0, 0.0), "abcd"):
        with pytest.raises(ValueError, match="action"):
            env.step(bad)


# ------------------------------------------------------------------ baseline policies


def test_equal_weight_policy_targets_one_over_n():
    data, _ = synthetic()
    env = PortfolioEnv(data, weights="long_only", commission_bps=0.0, slippage_bps=0.0)
    obs, info = env.reset(seed=0)
    _, _, _, _, info = env.step(policies.equal_weight(env)(obs, info))
    assert [info[f"target_weight:{s}"] for s in SYMBOLS] == pytest.approx([1 / 3] * 3)


def test_inverse_volatility_prefers_the_calm_asset_using_only_past_prices():
    rng = random.Random(0)
    calm, wild = [100.0], [100.0]
    for _ in range(80):
        calm.append(calm[-1] * (1 + rng.gauss(0, 0.002)))
        wild.append(wild[-1] * (1 + rng.gauss(0, 0.03)))
    data = hand_data({"CALM": (calm, calm), "WILD": (wild, wild)})
    env = PortfolioEnv(data, weights="long_only", features=["returns:1"], normalize="none")
    obs, info = env.reset(seed=0)
    policy = policies.inverse_volatility(env, 20)
    # at the first decision (bar 1) only 2 closes exist: equal weights, not a peek ahead
    assert policy(obs, info) == pytest.approx((0.5, 0.5))
    for _ in range(30):
        obs, _, _, _, info = env.step((0.0, 0.0))
    action = policy(obs, info)
    assert action[0] > action[1] and sum(action) == pytest.approx(1.0)
    history = env.price_history(5)
    assert [len(h) for h in history] == [5, 5] and history[0][-1] == calm[31]
