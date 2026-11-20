from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.rl.agents import Agent, make_agent
from vietquant.rl.core import check_env
from vietquant.rl.runtime_env import (
    PolicyStrategy,
    RuntimeTradingEnv,
    baseline_policies,
    register_policy_strategy,
)
from vietquant.runtime.events import BarEvent
from vietquant.runtime.node import TradingNode
from vietquant.runtime.replay import bar_events
from vietquant.runtime.strategy import STRATEGIES, make_strategy

INSTRUMENT = "SIM:AAA"
START = "2025-01-01T00:00:00+00:00"
DAY_NS = 86_400_000_000_000


def node_config(periods: int = 50, seed: int = 3, **venue) -> dict:
    return {
        "account": {"initial_cash": "100000"},
        "replay": {
            "synthetic": {"symbols": ["AAA"], "periods": periods, "seed": seed, "start": START}
        },
        "venue": {"commission_bps": 10, **venue},
    }


def env_config(**over) -> dict:
    cfg = {"node": node_config(), "lookback": 3}
    cfg.update(over)
    return cfg


def play(env: RuntimeTradingEnv, policy, seed: int = 0):
    obs, info = env.reset(seed=seed)
    trace = [(obs, None, info)]
    done = False
    total = 0.0
    while not done:
        obs, reward, done, truncated, info = env.step(policy(obs, info))
        assert not truncated
        total += reward
        trace.append((obs, reward, info))
    return trace, total


def momentum_policy(observation, info=None):
    """Long after an up move, short after a down move (discrete targets -1, 0, 1)."""
    total = sum(observation[:3])
    return 2 if total > 0.002 else 0 if total < -0.002 else 1


def fill_key(f):
    return (f.ts_init, f.instrument, f.side, f.price, f.quantity, f.fee, f.liquidity)


# ---------------------------------------------------------------- contract
@pytest.mark.parametrize(
    "config",
    [
        env_config(),
        env_config(actions="continuous"),
        env_config(decision_every=3, targets=[0, 1]),
        {
            "synth": {"model": "merton", "periods": 60, "seed": 2},
            "node": {"venue": {"commission_bps": 5}},
            "lookback": 2,
        },
    ],
)
def test_check_env(config):
    env = RuntimeTradingEnv.from_config(config)
    check_env(env, steps=80)
    assert env.describe()["id"] == "vietquant/RuntimeTrading-v0"


@pytest.mark.parametrize(
    "config, field",
    [
        ({"bogus": 1}, "bogus"),
        (env_config(lookback=0), "lookback"),
        (env_config(decision_on="tick"), "decision_on"),
        (env_config(actions="x"), "actions"),
        (env_config(targets=[2]), "targets"),
        (env_config(exposure=0), "exposure"),
        (env_config(reward_scale=-1), "reward_scale"),
        (env_config(interval=5), "interval"),
        (env_config(instrument="AAA"), "instrument|VENUE"),
        (env_config(instrument="SIM:ZZZ"), "rules"),
        ({"node": {}, "instrument": "SIM:AAA"}, "replay"),
        ({"synth": {"model": "nope"}}, "synth.model"),
        ({"synth": {"params": {"zzz": 1}}}, "synth.params"),
        ({"synth": {}, "lake": {}}, "at most one"),
        ({"synth": {"periods": 3}}, "short"),
    ],
)
def test_config_errors_name_the_field(config, field):
    with pytest.raises(ValueError, match=field):
        env = RuntimeTradingEnv.from_config(config)
        env.reset(seed=0)


def test_reward_is_equity_change_and_info_is_honest():
    env = RuntimeTradingEnv.from_config(env_config())
    trace, total = play(env, baseline_policies(env)["momentum"])
    final = env.runtime.accounting.equity
    assert total / env.reward_scale * 100_000 == pytest.approx(float(final - Decimal(100_000)))
    last = trace[-1][2]
    assert last["equity"] == pytest.approx(float(final))
    assert last["fees_total"] == pytest.approx(float(sum(f.fee for f in env.fills)))
    assert sum(t[2]["fills"] for t in trace[1:]) == len(env.fills)
    assert sum(t[2]["pnl_step"] for t in trace[1:]) == pytest.approx(float(final) - 100_000)
    assert env.fills and last["fees_total"] > 0
    # equity - cash = position value at the last mark
    assert last["equity"] - last["cash"] == pytest.approx(last["position"] * last["price"])


def test_costs_come_from_the_venue_rules():
    cheap, dear = (
        RuntimeTradingEnv.from_config(
            {"node": node_config(commission_bps=bps), "lookback": 3, "exposure": 0.9}
        )
        for bps in (0, 100)
    )
    policy = baseline_policies(cheap)["long"]
    _, r0 = play(cheap, policy)
    _, r1 = play(dear, policy)
    assert r0 - r1 == pytest.approx(float(sum(f.fee for f in dear.fills)) / 100_000 * 100, rel=1e-6)
    fees = sum(f.fee for f in dear.fills)
    assert fees == pytest.approx(sum(f.price * f.quantity for f in dear.fills) / 100)


def test_risk_engine_rejects_are_reported_and_blocked():
    cfg = env_config()
    cfg["node"]["risk"] = {"max_position": "50"}
    env = RuntimeTradingEnv.from_config(cfg)
    trace, _ = play(env, baseline_policies(env)["long"])
    assert sum(t[2]["rejects"] for t in trace[1:]) > 0
    assert "max_position" in trace[-1][2]["last_reject"] or trace[-1][2]["last_reject"]
    assert not env.fills and trace[-1][2]["position"] == 0.0


def test_orders_fill_only_on_later_data_and_hold_does_not_churn():
    env = RuntimeTradingEnv.from_config(env_config())
    obs, info = env.reset(seed=0)
    decision_ts = info["ts_ns"]
    obs, reward, done, _, info = env.step(2)  # go long
    assert env.fills and all(f.ts_init > decision_ts for f in env.fills)
    assert info["fees_step"] > 0 and info["position"] > 0
    n = len(env.fills)
    for _ in range(5):
        obs, *_, info = env.step(2)  # keep the target: only drift-sized rebalances are skipped
    assert len(env.fills) <= n + 2
    *_, info = env.step(1)  # flat: one closing order, filled on the next data
    assert info["position"] == 0.0


def test_observation_is_causal_and_deterministic(tmp_path: Path):
    from vietquant.data.bars import synthetic_universe

    _, bars = synthetic_universe(["AAA"], start=_dt(), periods=40, seed=5)
    events = list(bar_events(bars, venue="SIM", interval="1d"))
    cut = 25
    mutated = [
        replace(
            e,
            open=e.open * 2,
            high=e.high * 2,
            low=e.low * 2,
            close=e.close * 2,
        )
        if i >= cut
        else e
        for i, e in enumerate(events)
    ]
    paths = []
    for name, evs in (("a", events), ("b", mutated)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(e.to_dict()) for e in evs) + "\n")
        paths.append(path)
    traces = []
    for path in paths:
        cfg = {
            "node": {"replay": {"files": [str(path)]}, "venue": {"commission_bps": 10}},
            "instrument": INSTRUMENT,
            "lookback": 3,
        }
        env = RuntimeTradingEnv.from_config(cfg)
        traces.append(play(env, momentum_policy)[0])
    cut_ts = events[cut].ts_init
    same = 0
    for (oa, ra, ia), (ob, rb, _ib) in zip(traces[0], traces[1], strict=False):
        if ia["ts_ns"] < cut_ts:
            assert oa == ob and ra == rb
            same += 1
        else:
            break
    assert same >= 15
    assert traces[0][-1][2]["equity"] != traces[1][-1][2]["equity"]
    again = play(RuntimeTradingEnv.from_config(env_config()), momentum_policy)[0]
    assert again == play(RuntimeTradingEnv.from_config(env_config()), momentum_policy)[0]


def _dt():
    from datetime import datetime

    return datetime.fromisoformat(START)


def test_reseed_changes_the_synthetic_path_but_not_the_seeded_sequence():
    env = RuntimeTradingEnv.from_config(env_config())
    first = env.reset(seed=1)[0]
    second = env.reset()[0]
    assert first != second
    assert env.reset(seed=1)[0] == first
    fixed = RuntimeTradingEnv.from_config(env_config(reseed=False))
    assert fixed.reset(seed=1)[0] == fixed.reset()[0]
    synth = RuntimeTradingEnv.from_config(
        {"synth": {"model": "gbm", "periods": 40, "seed": 4}, "lookback": 3}
    )
    a = synth.reset(seed=0)[0]
    assert synth.reset()[0] != a and synth.reset(seed=0)[0] == a
    heston = RuntimeTradingEnv.from_config({"synth": {"model": "heston", "periods": 30}})
    check_env(heston, steps=30)


# ---------------------------------------------------------------- parity with TradingNode
@pytest.fixture(scope="module", autouse=True)
def _registered():
    register_policy_strategy()
    register_policy_strategy()  # idempotent
    assert STRATEGIES["rl_policy"] is PolicyStrategy


def node_run(node_cfg: dict, params: dict):
    cfg = {**node_cfg, "mode": "backtest"}
    cfg["strategies"] = [{"name": "rl_policy", "params": params}]
    node = TradingNode(cfg)
    result = node.run()
    return node, result


@pytest.mark.parametrize(
    "extra, params",
    [
        ({}, {}),
        ({"decision_every": 3}, {"decision_every": 3}),
        ({"lookback": 4, "band": 0.0}, {"lookback": 4, "band": 0.0}),
        (
            {"exposure": 0.5, "targets": [-1, -0.5, 0, 0.5, 1]},
            {"exposure": 0.5, "targets": [-1, -0.5, 0, 0.5, 1]},
        ),
    ],
)
def test_parity_discrete_policy(extra, params):
    node_cfg = node_config(latency_ns=DAY_NS // 2)
    n_targets = len(extra.get("targets", [0, 1, 2]))
    mid = n_targets // 2

    def policy(observation, info=None):
        total = sum(observation[:2])
        return (
            min(n_targets - 1, mid + 1)
            if total > 0.002
            else max(0, mid - 1)
            if total < -0.002
            else mid
        )

    env = RuntimeTradingEnv.from_config({"node": node_cfg, "lookback": 3, **extra})
    trace, _ = play(env, policy)
    env_fills = [fill_key(f) for f in env.fills]
    env_equity = env.runtime.accounting.equity
    assert len(env_fills) >= 3
    node, result = node_run(
        node_cfg, {"policy": policy, "instrument": INSTRUMENT, "lookback": 3, **params}
    )
    assert [fill_key(f) for f in result.fills] == env_fills
    assert result.account.equity == env_equity
    assert {p.instrument: p.quantity for p in result.positions} == {
        p.instrument: p.quantity for p in env.runtime.accounting.position_events(0)
    }
    # the equity the env observed at each decision point is on the node's equity curve
    curve = dict(result.equity_curve)
    for ts, equity in env.equity_curve:
        assert curve[ts] == equity


def test_parity_continuous_policy():
    node_cfg = node_config()

    def policy(observation, info=None):
        return (max(-1.0, min(1.0, 50.0 * sum(observation[:2]))),)

    params = {"actions": "continuous", "lookback": 3}
    env = RuntimeTradingEnv.from_config({"node": node_cfg, **params})
    play(env, policy)
    node, result = node_run(node_cfg, {"policy": policy, "instrument": INSTRUMENT, **params})
    assert [fill_key(f) for f in result.fills] == [fill_key(f) for f in env.fills]
    assert len(result.fills) >= 3
    assert result.account.equity == env.runtime.accounting.equity


def test_parity_trained_agent_from_json_file(tmp_path: Path):
    node_cfg = node_config()
    env = RuntimeTradingEnv.from_config({"node": node_cfg, "lookback": 2})
    agent = make_agent("q_learning", env, bins=3, initial_q=0.5)
    agent.learn(env, 4, seed=0)
    path = tmp_path / "agent.json"
    path.write_text(json.dumps(agent.to_dict()))
    reloaded = Agent.from_dict(json.loads(path.read_text()))
    play(env, reloaded.policy(), seed=11)
    env_fills = [fill_key(f) for f in env.fills]
    assert len(env_fills) >= 2
    # a fresh replay with the same data as episode 0 of seed 11 (same universe seed offset)
    cfg = json.loads(json.dumps(node_cfg))
    cfg["replay"]["synthetic"]["seed"] += 11 * 10_007
    node, result = node_run(cfg, {"agent_file": str(path), "instrument": INSTRUMENT, "lookback": 2})
    assert [fill_key(f) for f in result.fills] == env_fills
    assert result.account.equity == env.runtime.accounting.equity
    strategy = node.runtime.strategies[0]
    assert strategy.decisions > 0 and isinstance(strategy.agent, Agent)


def test_strategy_through_make_strategy_and_validation(tmp_path: Path):
    strategy = make_strategy("rl_policy", {"policy": lambda o, i=None: 1}, instruments=[INSTRUMENT])
    assert isinstance(strategy, PolicyStrategy) and strategy.spec.instrument == INSTRUMENT
    with pytest.raises(ValueError, match="exactly one"):
        make_strategy("rl_policy", {"instrument": INSTRUMENT})
    with pytest.raises(ValueError, match="exactly one"):
        make_strategy(
            "rl_policy", {"instrument": INSTRUMENT, "policy": print, "agent_file": "x.json"}
        )
    with pytest.raises(ValueError, match="agent_file"):
        make_strategy("rl_policy", {"instrument": INSTRUMENT, "agent_file": str(tmp_path / "no")})
    env = RuntimeTradingEnv.from_config(env_config())
    agent = make_agent("q_learning", env, bins=2)
    with pytest.raises(ValueError, match="observation values"):
        make_strategy("rl_policy", {"instrument": INSTRUMENT, "agent": agent, "lookback": 6})
    with pytest.raises(ValueError, match="Discrete"):
        make_strategy(
            "rl_policy",
            {"instrument": INSTRUMENT, "agent": agent, "targets": [0, 1], "lookback": 3},
        )
    with pytest.raises(ValueError, match="lookback"):
        make_strategy("rl_policy", {"instrument": INSTRUMENT, "policy": print, "lookback": 0})


def test_lake_and_recordings_sources(tmp_path: Path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from vietquant.data.bars import synthetic_universe
    from vietquant.lake import Lake

    _, bars = synthetic_universe(["AAA"], start=_dt(), periods=30, seed=2)
    events = list(bar_events(bars, venue="SIM", interval="1d"))
    root = tmp_path / "lake"
    Lake(root).write_events(events)
    cfg = {
        "lake": {"root": str(root), "instruments": [INSTRUMENT], "kinds": ["bar"]},
        "node": {"venue": {"commission_bps": 10}},
        "lookback": 3,
    }
    lake_env = RuntimeTradingEnv.from_config(cfg)
    check_env(lake_env, steps=40)
    path = tmp_path / "rec.jsonl"
    path.write_text("\n".join(json.dumps(e.to_dict()) for e in events) + "\n")
    file_env = RuntimeTradingEnv.from_config(
        {
            "node": {"replay": {"files": [str(path)]}, "venue": {"commission_bps": 10}},
            "instrument": INSTRUMENT,
            "lookback": 3,
        }
    )
    (a, ra), (b, rb) = play(lake_env, momentum_policy), play(file_env, momentum_policy)
    assert ra == rb and [t[0] for t in a] == [t[0] for t in b]
    assert all(isinstance(e, BarEvent) for e in events)


@pytest.mark.parametrize(
    "env_id",
    ["vietquant/Liquidation-v0", "vietquant/OrderRouting-v0", "vietquant/RuntimeTrading-v0"],
)
def test_registry_default_config_builds_and_passes_check_env(env_id):
    from vietquant.rl.registry import make

    env = make(env_id)
    check_env(env, steps=60)
    assert env.describe()["id"] == env_id


def test_runtime_default_source_is_a_seeded_synthetic_path():
    env = RuntimeTradingEnv()
    assert env.spec.instrument == INSTRUMENT
    first = env.reset(seed=3)[0]
    assert env.reset()[0] != first and env.reset(seed=3)[0] == first


def test_runtime_gymnasium_adapter():
    pytest.importorskip("gymnasium")
    from vietquant.rl.gym import to_gymnasium

    gym_env = to_gymnasium("vietquant/RuntimeTrading-v0")
    obs, _ = gym_env.reset(seed=0)
    obs, reward, terminated, truncated, _ = gym_env.step(gym_env.action_space.sample())
    assert obs.shape == gym_env.observation_space.shape
