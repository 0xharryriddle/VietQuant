from __future__ import annotations

import hashlib
import math
import random
import statistics
from decimal import Decimal

import pytest

from vietquant.core.domain import Instrument, Side
from vietquant.market.flow import (
    AGENT_ID_BASE,
    AvellanedaStoikovMaker,
    FlowParams,
    Quote,
    simulate_market,
)
from vietquant.rl import book_policies
from vietquant.rl.core import check_env
from vietquant.rl.execution import ACTION_NAMES, ExecutionEnv
from vietquant.rl.registry import make

SEEDS = range(6)


def execution(**config) -> ExecutionEnv:
    env = make("vietquant/Execution-v0", {"seed": 1, **config})
    assert isinstance(env, ExecutionEnv)
    return env


def play(env: ExecutionEnv, policy, seed: int) -> tuple[list[float], list[dict]]:
    observation, _ = env.reset(seed=seed)
    rewards, infos, done = [], [], False
    while not done:
        observation, reward, done, truncated, info = env.step(policy(observation))
        assert not truncated
        rewards.append(reward)
        infos.append(info)
    return rewards, infos


def test_contract_holds_through_the_registry() -> None:
    check_env(make("vietquant/Execution-v0"))
    check_env(make("vietquant/Execution-v0", side="sell", risk_aversion=2.0))
    check_env(make("vietquant/MarketMaking-v0"))
    assert make("vietquant/Execution-v0").describe()["action"]["names"] == list(ACTION_NAMES)


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("policy", ["twap", "aggressive", "passive"])
def test_rewards_sum_to_minus_shortfall_and_risk_penalty(side: str, policy: str) -> None:
    env = execution(side=side, risk_aversion=1.5)
    sign = 1 if side == "buy" else -1
    for seed in SEEDS:
        rewards, infos = play(env, getattr(book_policies, policy)(env), seed)
        last = infos[-1]
        assert last["executed"] == env.quantity and last["remaining"] == 0.0
        # shortfall of the whole parent order, recomputed from average price and arrival mid
        expected = sign * (last["avg_price"] - last["arrival_mid"]) / 0.01
        assert last["shortfall_ticks"] == pytest.approx(expected, abs=1e-9)
        assert sum(rewards) == pytest.approx(-expected - last["risk_penalty_total"], abs=1e-9)
        assert last["shortfall_bps"] == pytest.approx(
            sign * (last["avg_price"] / last["arrival_mid"] - 1) * 1e4, rel=1e-9, abs=1e-9
        )
        assert sum(i["step_shortfall_ticks"] for i in infos) == pytest.approx(expected, abs=1e-9)
        assert sum(i["risk_penalty"] for i in infos) == pytest.approx(last["risk_penalty_total"])
        assert last["risk_penalty_total"] > 0 or policy == "aggressive"


def test_risk_aversion_only_adds_a_penalty_on_open_inventory() -> None:
    plain, risky = execution(risk_aversion=0.0), execution(risk_aversion=4.0)
    policy = book_policies.passive(plain)
    for seed in SEEDS:
        base, base_infos = play(plain, policy, seed)
        penalised, infos = play(risky, policy, seed)
        # the penalty never feeds back into the simulation ...
        assert [i["executed"] for i in infos] == [i["executed"] for i in base_infos]
        # ... and each step pays 4 * (open fraction)^2 / n_steps ticks more
        for b, p, i in zip(base, penalised, infos, strict=True):
            assert b - p == pytest.approx(i["risk_penalty"])
        for i in infos[:-1]:
            open_fraction = i["remaining"] / plain.quantity
            assert i["risk_penalty"] == pytest.approx(4.0 * open_fraction**2 / plain.n_steps)
        assert infos[-1]["risk_penalty_total"] == pytest.approx(sum(base) - sum(penalised))
        assert infos[-1]["risk_penalty_total"] > 0


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_always_completes_exactly_and_never_overfills(side: str) -> None:
    env = execution(side=side)
    rng = random.Random(0)
    for seed in SEEDS:
        env.reset(seed=seed)
        done, executed = False, 0.0
        while not done:
            _, _, done, _, info = env.step(rng.randrange(env.action_space.n))
            assert executed <= info["executed"] <= env.quantity
            assert info["executed"] + info["remaining"] == env.quantity
            executed = info["executed"]
        assert info["executed"] == env.quantity and info["remaining"] == 0.0
        assert 0.0 <= info["forced_quantity"] <= env.quantity
    # never trading means the whole order is force-completed at the horizon, and it costs.
    _, infos = play(env, lambda observation: 0, 0)
    assert infos[-1]["forced_quantity"] == env.quantity and infos[-1]["step"] == env.n_steps
    assert [i["executed"] for i in infos[:-1]] == [0.0] * (env.n_steps - 1)
    # an order bigger than the book is still completed exactly (forced over several intervals)
    big = execution(quantity=1500, horizon_s=3)
    _, infos = play(big, book_policies.aggressive(big), 0)
    assert infos[-1]["executed"] == 1500.0 and infos[-1]["forced_quantity"] > 0


def test_orders_trade_on_the_agents_own_side_at_visible_or_worse_prices() -> None:
    cross = ACTION_NAMES.index("cross_1x")
    for side in ("buy", "sell"):
        env = execution(side=side)
        for seed in SEEDS:
            env.reset(seed=seed)
            visible = env._snapshot
            _, _, _, _, info = env.step(cross)
            assert info["executed"] == env.slice_lots and info["fills"] >= 1
            if side == "buy":  # pays at least the ask the agent saw, so more than the mid
                assert info["avg_price"] >= float(visible.best_ask)
                assert info["shortfall_ticks"] > 0
            else:
                assert info["avg_price"] <= float(visible.best_bid)
                assert info["shortfall_ticks"] > 0


def test_passive_orders_rest_and_keep_queue_priority_until_refreshed() -> None:
    env = execution(quantity=300, horizon_s=30)
    names = env.observation_names
    resting, distance = names.index("has_resting_order"), names.index("own_order_distance_ticks")
    seen = {0.0: 0, 1.0: 0}
    env.reset(seed=2)
    for action in [ACTION_NAMES.index("post_back")] * 3 + [ACTION_NAMES.index("wait")]:
        observation, *_ = env.step(action)
        seen[observation[resting]] += 1
        assert observation[distance] >= 0.0
        if not observation[resting]:
            assert observation[distance] == 0.0
    assert seen[1.0] >= 1 and observation[resting] == 0.0  # wait cancels the order


def test_observations_are_side_symmetric_and_finite() -> None:
    for seed in SEEDS:
        env = execution()
        observation, _ = env.reset(seed=seed)
        assert observation[env.observation_names.index("remaining_fraction")] == 1.0
        assert observation[env.observation_names.index("time_remaining")] == 1.0
        assert observation[env.observation_names.index("mid_drift_ticks")] == 0.0
        sell = execution(side="sell")
        flipped, _ = sell.reset(seed=seed)  # same market, mirrored sign convention
        for name in ("imbalance_top", "imbalance_depth5"):
            i = env.observation_names.index(name)
            assert flipped[i] == -observation[i]
        assert all(math.isfinite(v) for v in observation)


def test_deterministic_and_seeded() -> None:
    def trace(seed: int, **config):
        env = execution(**config)
        policy = book_policies.twap(env)
        rewards, infos = play(env, policy, seed)
        return rewards, [tuple(sorted(i.items())) for i in infos]

    assert trace(3) == trace(3)
    assert trace(3) != trace(4)
    env = execution()
    first = play(env, book_policies.twap(env), 5)
    assert play(env, book_policies.twap(env), 5) == first  # reset(seed=) restarts the sequence
    env.reset(seed=5)
    again = env.reset()  # next episode of the same sequence differs
    assert again[1]["episode_seed"] != first[1][0]["episode_seed"]


def test_crossing_everything_at_once_costs_more_than_twap_and_passive_forces_a_tail() -> None:
    env = execution(quantity=60, horizon_s=20)
    seeds = range(16)

    def mean_shortfall(policy) -> float:
        return statistics.fmean(play(env, policy, s)[1][-1]["shortfall_ticks"] for s in seeds)

    twap = mean_shortfall(book_policies.twap(env))
    aggressive = mean_shortfall(book_policies.aggressive(env))
    assert aggressive > twap + 1.0  # measured: about 3.4 vs 0.4 ticks, per-seed sd about 3
    forced = [play(env, book_policies.passive(env), s)[1][-1]["forced_quantity"] for s in seeds]
    assert statistics.fmean(forced) > 0 and all(f < env.quantity for f in forced)


def test_invalid_configs_and_actions_are_rejected() -> None:
    for bad, field in (
        ({"side": "hold"}, "side"),
        ({"side": 1}, "side"),
        ({"quantity": 0}, "quantity"),
        ({"quantity": 2.5}, "quantity"),
        ({"quantity": "60"}, "quantity"),
        ({"quantity": True}, "quantity"),
        ({"horizon_s": 0}, "horizon_s"),
        ({"horizon_s": 0.5, "decision_ms": 1000}, "horizon_s"),
        ({"decision_ms": 0}, "decision_ms"),
        ({"decision_ms": 1.5}, "decision_ms"),
        ({"depth": 2}, "depth"),
        ({"risk_aversion": -1}, "risk_aversion"),
        ({"seed": -1}, "seed"),
        ({"flow": {"market_rate": -1}}, "market_rate"),
        ({"instrument": {"tick_size": "0"}}, "tick_size"),
        ({"unknown": 1}, "unknown"),
    ):
        with pytest.raises(ValueError, match=field):
            make("vietquant/Execution-v0", bad)
    with pytest.raises(ValueError, match="config"):
        ExecutionEnv.from_config([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple of the lot"):
        make("vietquant/Execution-v0", {"instrument": {"lot_size": "10"}, "quantity": 25})
    env = execution()
    with pytest.raises(ValueError, match="reset"):
        env.step(0)
    env.reset()
    for action in (-1, env.action_space.n, True, 1.0):
        with pytest.raises(ValueError):
            env.step(action)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="options"):
        env.reset(options={"x": 1})
    play(env, book_policies.aggressive(env), 0)
    with pytest.raises(ValueError, match="ended"):
        env.step(0)


# ---- simulator additions the environment relies on --------------------------------------

INST = Instrument("SIM", tick_size=Decimal("0.01"))


def test_simulator_output_is_unchanged_for_existing_callers() -> None:
    maker = AvellanedaStoikovMaker(
        gamma=0.1, k=100.0, sigma=0.015, horizon_s=30.0, order_size=5.0, max_inventory=20.0
    )
    sim = simulate_market(
        INST, FlowParams(), duration_s=20, seed=7, snapshot_interval_ms=250, depth=5, agent=maker
    )
    payload = repr((sim.snapshots, sim.trades, sim.event_counts, sim.agent_report))
    # digest recorded from the simulator before ``Quote.market_buy/market_sell`` existed
    assert (
        hashlib.sha256(payload.encode()).hexdigest()
        == "b7a31fe286f64153b030a64b56ff4c74a3b00ae04bbf6cc0280104a7202b5d3b"
    )


class _OneShotTaker:
    name = "taker"
    refresh_s = 1.0

    def __init__(self, buy: bool, size: float) -> None:
        self.buy, self.size, self.calls = buy, size, 0

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        self.calls += 1
        if self.calls != 3:
            return Quote(None, None, 0.0, 0.0)
        if self.buy:
            return Quote(None, None, 0.0, 0.0, market_buy=self.size)
        return Quote(None, None, 0.0, 0.0, market_sell=self.size)


@pytest.mark.parametrize("buy", [True, False])
def test_marketable_agent_orders_fill_against_the_book_and_update_inventory(buy: bool) -> None:
    taker = _OneShotTaker(buy, 40.0)  # larger than the best level: walks several levels
    sim = simulate_market(
        INST, FlowParams(), duration_s=6, seed=3, snapshot_interval_ms=1000, agent=taker
    )
    report = sim.agent_report
    assert report is not None
    ours = [t for t in sim.trades if t.taker_order_id >= AGENT_ID_BASE]
    assert len(ours) >= 2 and len({t.price for t in ours}) >= 2
    assert all(t.aggressor is (Side.BUY if buy else Side.SELL) for t in ours)
    assert sum(t.quantity for t in ours) == Decimal(40)
    assert [f.price for f in report.fills] == [t.price for t in ours]
    sign = 1 if buy else -1
    assert report.inventory[-1] == sign * 40
    assert report.cash[-1] == -sign * sum(t.price * t.quantity for t in ours)
    assert report.inventory[1] == 0 and report.inventory[2] == sign * 40  # at the 3rd refresh
