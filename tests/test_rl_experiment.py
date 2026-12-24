"""The one-config RL experiment: validation, train/test discipline, statistics, payload."""

from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path
from typing import Any

import pytest

from vietquant import lab, layers
from vietquant.lab import LabConfigError
from vietquant.rl import experiment as exp_module
from vietquant.rl.agents import Agent, RandomAgent
from vietquant.rl.execution import ExecutionEnv
from vietquant.rl.experiment import (
    DEMO_RL_EXPERIMENT,
    RLExperiment,
    available_baselines,
    default_baselines,
    run_rl_evaluation,
    run_rl_experiment,
)
from vietquant.rl.registry import make
from vietquant.rl.trading import TradingEnv
from vietquant.rl.wrappers import NormalizeObservation
from vietquant.stats import bootstrap_pvalue
from vietquant.viz.dashboard import render_dashboard, validate_payload

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "lab"

TRADING: dict[str, Any] = {
    "seed": 1,
    "env": {
        "id": "vietquant/Trading-v0",
        "config": {
            "data": {"synthetic": {"symbols": ["SYN"], "periods": 400, "seed": 3}},
            "features": ["returns:1", "rsi:14"],
            "episode_length": 20,
            "random_start": True,
        },
    },
    "split": {"train_end": "2019-10-01T00:00:00Z"},
    "agent": {"name": "q_learning", "params": {"bins": 3}},
    "train": {"episodes": 20, "eval_every": 10, "eval_episodes": 2},
    "evaluate": {"episodes": 6, "n_boot": 100},
}
PORTFOLIO: dict[str, Any] = {
    "seed": 2,
    "env": {
        "id": "vietquant/Portfolio-v0",
        "config": {
            "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 400, "seed": 4}},
            "features": ["returns:5"],
            "weights": "long_only",
            "episode_length": 20,
            "random_start": True,
        },
    },
    "split": {"train_end": "2019-10-01T00:00:00Z"},
    "agent": {"name": "cem", "params": {"population": 4, "degree": 1}},
    "train": {"episodes": 8, "eval_every": 4, "eval_episodes": 2},
    "evaluate": {"episodes": 6, "n_boot": 100},
}
EXECUTION: dict[str, Any] = {
    "seed": 3,
    "env": {"id": "vietquant/Execution-v0", "config": {"horizon_s": 5, "quantity": 20}},
    "agent": {"name": "reinforce", "params": {"bounds": "observed"}},
    "train": {"episodes": 6, "eval_every": 3, "eval_episodes": 2},
    "evaluate": {"episodes": 4, "n_boot": 100},
}
MARKET_MAKING: dict[str, Any] = {
    "seed": 4,
    "env": {"id": "vietquant/MarketMaking-v0", "config": {"episode_s": 5}},
    "agent": {"name": "q_learning", "params": {"bounds": "observed", "bins": 2}},
    "train": {"episodes": 6, "eval_every": 3, "eval_episodes": 2},
    "evaluate": {"episodes": 4, "n_boot": 100},
}
ALL = {
    "trading": TRADING,
    "portfolio": PORTFOLIO,
    "execution": EXECUTION,
    "market_making": MARKET_MAKING,
}


def cfg(base: dict[str, Any] = TRADING, **changes: Any) -> dict[str, Any]:
    """A deep copy of ``base`` with dotted-path overrides, e.g. ``**{"train.episodes": 5}``."""
    out = copy.deepcopy(base)
    for path, value in changes.items():
        node = out
        *parents, leaf = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        if value is ...:
            node.pop(leaf, None)
        else:
            node[leaf] = value
    return out


@pytest.fixture(scope="module")
def trading_run() -> RLExperiment:
    return run_rl_experiment(copy.deepcopy(TRADING))


# --------------------------------------------------------------------------- config validation


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"bogus": 1}, "bogus"),
        ({"env": {"id": "vietquant/Nope-v0"}}, "env.id"),
        ({"env": {"id": "vietquant/Trading-v0", "extra": 1}}, "extra"),
        ({"split": ...}, "split.train_end is required"),
        ({"split": {"train_end": "2019-10-01"}}, "UTC offset"),
        (
            {"split": {"train_end": "2019-10-01T00:00:00Z", "test_start": "2019-09-01T00:00:00Z"}},
            "later than split.train_end",
        ),
        (
            {"split": {"train_end": "2019-10-01T00:00:00Z", "test_start": "2019-10-01T00:00:00Z"}},
            "later than split.train_end",
        ),
        ({"split": {"train_end": "2019-10-01T00:00:00Z", "bogus": 1}}, "split has unknown"),
        ({"split": {"train_end": "2030-01-01T00:00:00Z"}}, "split.test_start"),
        ({"agent": {"name": "nope"}}, "agent.name"),
        ({"agent": {"name": "q_learning", "params": {"gamma_typo": 1}}}, "agent"),
        ({"agent": {"name": "q_learning", "params": {"alpha": 5}}}, "agent"),
        ({"train": {"episodes": 0}}, "train.episodes"),
        ({"train": {"episodes": 10, "eval_every": 11}}, "train.eval_every"),
        ({"train": {"episodes": 10, "eval_episodes": 1}}, "train.eval_episodes"),
        ({"train": {"unknown": 1}}, "unknown"),
        ({"evaluate": {"episodes": 1}}, "evaluate.episodes"),
        ({"evaluate": {"n_boot": 5}}, "evaluate.n_boot"),
        ({"evaluate": {"baselines": ["twap"]}}, "evaluate.baselines[0]"),
        ({"evaluate": {"baselines": []}}, "evaluate.baselines"),
        ({"evaluate": {"baselines": ["flat", "flat"]}}, "unique"),
        ({"evaluate": {"baselines": [{"name": "flat", "label": "agent"}]}}, "label"),
        ({"evaluate": {"baselines": [{"name": "sma_trend", "params": {"x": 1}}]}}, "unknown keys"),
        (
            {"evaluate": {"baselines": [{"name": "sma_trend", "params": {"fast": 50, "slow": 5}}]}},
            "fast must be smaller",
        ),
        ({"wrappers": [{"name": "teleport"}]}, "wrappers[0].name"),
        ({"wrappers": [{"name": "normalize"}, {"name": "normalize"}]}, "listed twice"),
        ({"wrappers": [{"name": "time_limit"}]}, "max_steps"),
        ({"wrappers": [{"name": "frame_stack", "k": 0}]}, "wrappers[0].k"),
        ({"wrappers": [{"name": "discretize", "bins": 3}]}, "wrappers"),
        (
            {"env": {"id": "vietquant/Trading-v0", "config": {"start": "2019-03-01T00:00:00Z"}}},
            "conflict with split",
        ),
        ({"env.config.episode_length": ...}, "episode_length"),
        ({"env.config.random_start": False}, "random_start"),
        ({"env.config.commission_bps": -1}, "env.config"),
        ({"seed": -1}, "seed"),
        ({"title": 5}, "title"),
    ],
)
def test_rejects_invalid_config(changes: dict[str, Any], message: str) -> None:
    config = cfg()
    for key, value in changes.items():
        if "." in key:
            node = config
            *parents, leaf = key.split(".")
            for part in parents:
                node = node[part]
            if value is ...:
                node.pop(leaf)
            else:
                node[leaf] = value
        elif value is ...:
            config.pop(key)
        else:
            config[key] = value
    with pytest.raises(LabConfigError) as caught:
        run_rl_experiment(config)
    assert message in str(caught.value)


@pytest.mark.parametrize("config", [[], "x", {}, {"env": {"id": "vietquant/Trading-v0"}}])
def test_rejects_non_objects_and_missing_sections(config: Any) -> None:
    with pytest.raises(LabConfigError):
        run_rl_experiment(config)


def test_split_is_for_fixed_bar_environments_only() -> None:
    config = cfg(EXECUTION, split={"train_end": "2019-10-01T00:00:00Z"})
    with pytest.raises(LabConfigError, match="fixed bars only"):
        run_rl_experiment(config)


def test_cem_episodes_must_fill_generations() -> None:
    with pytest.raises(LabConfigError, match="multiple of population"):
        run_rl_experiment(cfg(PORTFOLIO, **{"train.episodes": 9, "train.eval_every": 3}))


def test_baselines_are_validated_against_the_environment() -> None:
    assert default_baselines("vietquant/Trading-v0")[0] == "buy_and_hold"
    assert "twap" in available_baselines("vietquant/Execution-v0")
    for env_id in ("vietquant/Portfolio-v0", "vietquant/MarketMaking-v0"):
        assert available_baselines(env_id)[-1] == "random"
        assert set(default_baselines(env_id)) <= set(available_baselines(env_id))
    with pytest.raises(LabConfigError, match="must be one of"):
        run_rl_experiment(cfg(PORTFOLIO, **{"evaluate.baselines": ["buy_and_hold"]}))


def test_discretize_needs_a_box_action_space() -> None:
    config = cfg(wrappers=[{"name": "discretize", "bins": 3}])
    with pytest.raises(LabConfigError, match="Box"):
        run_rl_experiment(config)


# --------------------------------------------------------------------------- discipline


def test_training_never_sees_the_test_period(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[bool, str]] = []
    original = TradingEnv.step

    def logged(self: TradingEnv, action: Any) -> Any:
        result = original(self, action)
        seen.append((self._params["start"] is not None, result[4]["ts"]))
        return result

    monkeypatch.setattr(TradingEnv, "step", logged)
    config = cfg(**{"wrappers": [{"name": "normalize", "episodes": 2}]})
    run_rl_experiment(config)
    start = "2019-10-01T00:00:00"
    test = [ts for is_test, ts in seen if is_test]
    train = [ts for is_test, ts in seen if not is_test]
    assert train and test
    assert max(train) < start <= min(test)
    # the default test start is the first bar after train_end, never train_end itself
    assert min(test) > "2019-10-01T00:00:00+00:00"


def test_default_test_start_is_the_first_bar_after_train_end() -> None:
    config = cfg()
    config["split"] = {"train_end": "2019-10-01T00:00:00Z"}
    run = run_rl_experiment(config)
    first = min(run.tables["test_rollout"]["info_ts"])
    assert first >= "2019-10-02T00:00:00"


def test_book_environments_use_disjoint_seed_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []
    original = ExecutionEnv.reset

    def logged(self: ExecutionEnv, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        seeds.append(self.episode_seed)
        return result

    monkeypatch.setattr(ExecutionEnv, "reset", logged)
    run = run_rl_experiment(copy.deepcopy(EXECUTION))
    stride = 1_000_003  # episode_seed = reset_seed * stride + episode index
    bases = sorted({s // stride for s in seeds})
    train = [b for b in bases if b < 1_000_000]
    valid = [b for b in bases if 1_000_000 <= b < 2_000_000]
    test = [b for b in bases if b >= 2_000_000]
    assert train == [3]  # training (and calibration) use the training seed only
    assert valid == [1_000_003, 1_000_004]  # 2 validation episodes
    assert test == [2_000_003 + i for i in range(4)]  # 4 test episodes
    assert run.summary["test"]["seed"] == 2_000_003
    assert run.summary["env"]["split"] is None


def test_normalisation_is_fitted_on_training_data_and_frozen() -> None:
    config = cfg(wrappers=[{"name": "normalize", "clip": 3.0, "episodes": 3}])
    parsed, chains = exp_module._prepare(config, None)
    states = [
        exp_module._normalizer(e).get_state() for e in (chains.train, chains.valid, chains.test)
    ]
    assert states[0] == states[1] == states[2] == chains.norm_state
    assert states[0]["count"] == 3 * 21  # three random episodes of reset + 20 steps
    agent = exp_module.make_agent("q_learning", chains.train, bins=3)
    exp_module._evaluate(parsed, chains, agent)
    after = exp_module._normalizer(chains.test).get_state()
    assert after == states[0]  # evaluating does not move the statistics
    norm = exp_module._normalizer(chains.test)
    assert isinstance(norm, NormalizeObservation) and norm.update is False


def test_without_normalize_nothing_is_fitted() -> None:
    _, chains = exp_module._prepare(cfg(), None)
    assert chains.norm_state is None and exp_module._normalizer(chains.test) is None


# --------------------------------------------------------------------------- results


def test_run_is_deterministic(trading_run: RLExperiment) -> None:
    again = run_rl_experiment(copy.deepcopy(TRADING))
    assert json.dumps(again.summary, sort_keys=True) == json.dumps(
        trading_run.summary, sort_keys=True
    )
    assert again.payload == trading_run.payload
    assert again.agent.to_dict() == trading_run.agent.to_dict()
    assert {k: v.to_dict() for k, v in again.tables.items()} == {
        k: v.to_dict() for k, v in trading_run.tables.items()
    }
    other = run_rl_experiment(cfg(seed=2))
    assert (
        other.summary["test"]["policies"]["agent"]
        != trading_run.summary["test"]["policies"]["agent"]
    )


def test_comparison_is_recomputable_from_the_episode_table(trading_run: RLExperiment) -> None:
    ev, comp = trading_run.tables["evaluation"], trading_run.tables["comparison"]
    returns: dict[str, list[float]] = {}
    for policy, value in zip(ev["policy"], ev["return"], strict=True):
        returns.setdefault(policy, []).append(value)  # type: ignore[arg-type]
    reference = trading_run.summary["test"]["reference"]
    assert reference == "buy_and_hold" and list(comp["policy"])[0] == "agent"
    assert all(len(v) == 6 for v in returns.values())
    for row in comp.rows():
        name = row["policy"]
        assert row["mean_return"] == pytest.approx(statistics.fmean(returns[name]))
        assert row["ci_low"] <= row["mean_return"] <= row["ci_high"]
        if name != reference:
            diffs = [a - b for a, b in zip(returns[name], returns[reference], strict=True)]
            assert row["diff_mean"] == pytest.approx(statistics.fmean(diffs))
            assert row["diff_pvalue"] == bootstrap_pvalue(diffs, null=0.0, n_boot=100, seed=1)
        else:
            assert row["diff_mean"] is None
        if name != "agent":
            diffs = [a - b for a, b in zip(returns["agent"], returns[name], strict=True)]
            beats = statistics.fmean(diffs) > 0 and row["agent_diff_pvalue"] < 0.05
            assert row["agent_beats"] is beats
            assert trading_run.summary["test"]["agent_vs_baselines"][name]["beats"] is beats
        else:
            assert row["agent_beats"] is None


class _SellOnce:
    """Stateful policy: sells everything on the first step after ``reset_state()``, then nothing."""

    def __init__(self) -> None:
        self.first = False

    def reset_state(self) -> None:
        self.first = True

    def __call__(self, observation: Any, info: Any = None) -> tuple[float]:
        first, self.first = self.first, False
        return (1.0,) if first else (0.0,)


class _SellOnceAgent(RandomAgent):
    def policy(self) -> _SellOnce:  # type: ignore[override]
        return _SellOnce()


def test_stateful_policies_start_every_episode_fresh() -> None:
    # reset after every env.reset, the policy is the "immediate" baseline; without the reset
    # every later episode would sell nothing until the forced liquidation at the end
    config = {
        "seed": 5,
        "env": {"id": "vietquant/Liquidation-v0", "config": {}},
        "agent": {"name": "random"},
        "train": {"episodes": 2, "eval_every": 2, "eval_episodes": 2},
        "evaluate": {"episodes": 4, "n_boot": 100, "baselines": ["immediate"]},
    }
    env = make("vietquant/Liquidation-v0")
    run = run_rl_evaluation(config, _SellOnceAgent(env.observation_space, env.action_space))
    ev = run.tables["evaluation"]
    returns: dict[str, list[float]] = {}
    for policy, value in zip(ev["policy"], ev["return"], strict=True):
        returns.setdefault(policy, []).append(value)  # type: ignore[arg-type]
    assert len(returns["agent"]) == 4
    assert returns["agent"] == pytest.approx(returns["immediate"])
    roll = run.tables["test_rollout"]
    agent_rows = [
        c for p, c in zip(roll["policy"], roll["cumulative_reward"], strict=True) if p == "agent"
    ]
    assert agent_rows[-1] == pytest.approx(returns["agent"][0])


def test_rollout_is_the_first_test_episode_of_every_policy(trading_run: RLExperiment) -> None:
    ev, roll = trading_run.tables["evaluation"], trading_run.tables["test_rollout"]
    first = {
        p: r for p, e, r in zip(ev["policy"], ev["episode"], ev["return"], strict=True) if e == 0
    }
    last: dict[str, float] = {}
    for policy, cumulative in zip(roll["policy"], roll["cumulative_reward"], strict=True):
        last[policy] = cumulative  # type: ignore[assignment]
    assert set(last) == set(first) == {"agent", "buy_and_hold", "flat", "sma_trend", "random"}
    for name, value in first.items():
        assert last[name] == pytest.approx(value), name
    assert {"step", "action", "action_name", "reward", "info_equity", "info_position"} <= set(
        roll.columns
    )


def test_summary_is_json_strict_and_complete(trading_run: RLExperiment) -> None:
    s = trading_run.summary
    json.dumps(s, allow_nan=False)
    assert s["env"]["id"] == "vietquant/Trading-v0"
    assert s["env"]["split"]["test_start"].startswith("2019-10-01T00:00:00")
    split = s["env"]["split"]
    assert split["train_last_bar"] < "2019-10-01T00:00:00+00:00" < split["test_first_bar"]
    assert split["test_first_bar"] == "2019-10-02T00:00:00+00:00"
    assert s["env"]["description"]["action"]["names"] == ["short", "flat", "long"]
    assert s["agent"]["name"] == "q_learning" and s["agent"]["episodes_done"] == 20
    assert s["train"]["episodes"] == 20 and s["train"]["validation_data"] == "train period"
    assert [v["episode"] for v in s["train"]["validation"]] == [9, 19]
    test = s["test"]
    assert test["episodes"] == 6 and set(test["policies"]) == {
        "agent", "buy_and_hold", "flat", "sma_trend", "random",
    }  # fmt: skip
    assert set(test["policies"]["agent"]["info_means"]) == {"equity", "drawdown"}
    assert test["best_baseline"] in test["agent_vs_baselines"]
    assert lab.SIMULATION_WARNING in s["warnings"]


def test_tables_have_the_documented_shape(trading_run: RLExperiment) -> None:
    t = trading_run.tables
    assert list(t) == [
        "learning_curve", "evaluation", "comparison", "test_rollout", "action_distribution",
    ]  # fmt: skip
    curve = t["learning_curve"]
    assert len(curve) == 20 and {"reward_smoothed", "valid_return", "valid_ci_low"} <= set(
        curve.columns
    )
    assert sum(v is not None for v in curve["valid_return"]) == 2
    shares: dict[str, float] = {}
    for policy, share in zip(
        t["action_distribution"]["policy"], t["action_distribution"]["share"], strict=True
    ):
        shares[policy] = shares.get(policy, 0.0) + share  # type: ignore[operator]
    assert all(v == pytest.approx(1.0) for v in shares.values())
    flat = [
        c
        for p, c in zip(
            t["action_distribution"]["policy"], t["action_distribution"]["count"], strict=True
        )
        if p == "flat"
    ]
    assert flat[1] > 0 and flat[0] == flat[2] == 0  # the flat baseline only ever picks "flat"


def test_warnings_flag_every_baseline_the_agent_does_not_beat(trading_run: RLExperiment) -> None:
    warnings = trading_run.summary["warnings"]
    for name, v in trading_run.summary["test"]["agent_vs_baselines"].items():
        mentioned = any(name in w and "agent" in w.lower() for w in warnings)
        assert mentioned is (not v["beats"]), name
    assert any("overlapping" in w for w in warnings)
    assert any("Only 6 test episodes" in w for w in warnings)


def test_identical_test_episodes_have_no_interval(capsys: pytest.CaptureFixture[str]) -> None:
    from vietquant.cli.rl import _print

    # without price noise every liquidation episode is the same path, whatever the seed
    run = run_rl_experiment(
        {
            "seed": 5,
            "env": {"id": "vietquant/Liquidation-v0", "config": {"sigma": 0.0}},
            "agent": {"name": "reinforce", "params": {"bounds": "observed"}},
            "train": {"episodes": 4, "eval_every": 2, "eval_episodes": 2},
            "evaluate": {"episodes": 4, "n_boot": 100, "baselines": ["twap", "random"]},
        }
    )
    test = run.summary["test"]
    for name, policy in test["policies"].items():
        if name == "random":
            assert policy["distinct_episodes"] == 4 and policy["ci_low"] is not None
        else:
            assert policy["distinct_episodes"] == 1 and policy["ci_low"] is None, name
    twap = test["agent_vs_baselines"]["twap"]
    assert twap["p_value"] is None and twap["beats"] is False
    assert test["agent_vs_baselines"]["random"]["p_value"] is not None
    assert any("identical" in w for w in run.summary["warnings"])
    validate_payload(run.payload)
    _print(run.summary, {})
    assert "no CI: every episode is the same path" in capsys.readouterr().out


def test_payload_validates_and_renders(trading_run: RLExperiment) -> None:
    payload = trading_run.payload
    validate_payload(payload)
    page = render_dashboard(payload)
    assert '"kind":"rl"' in page and "buildRl" in page
    assert payload["evaluation"]["policies"][0] == "agent"
    assert len(payload["learning"]["valid_episode"]) == 2
    assert payload["rollout"]["action_names"] == ["short", "flat", "long"]
    assert (
        payload["env"]["state_label"] == "position"
        and "log(1 + equity return)" in payload["env"]["reward"]
    )
    assert payload["warnings"] == trading_run.summary["warnings"]


# --------------------------------------------------------------------------- the four environments


@pytest.mark.parametrize("name", list(ALL))
def test_every_environment_runs_end_to_end(name: str) -> None:
    run = run_rl_experiment(cfg(ALL[name]))
    validate_payload(run.payload)
    json.dumps(run.summary, allow_nan=False)
    test = run.summary["test"]
    assert test["policies"]["agent"]["mean_steps"] > 0
    assert run.agent.episodes_done == run.summary["train"]["episodes"]
    assert run.payload["rollout"]["state_label"]
    assert set(run.tables) == {
        "learning_curve", "evaluation", "comparison", "test_rollout", "action_distribution",
    }  # fmt: skip
    keys = set(test["policies"]["agent"]["info_means"])
    expected = {
        "trading": {"equity", "drawdown"}, "portfolio": {"equity"},
        "execution": {"shortfall_bps", "forced_quantity", "fills"},
        "market_making": {"pnl", "inventory", "fills"},
    }  # fmt: skip
    assert keys == expected[name]


def test_portfolio_actions_are_binned_and_state_is_gross_exposure() -> None:
    run = run_rl_experiment(cfg(PORTFOLIO))
    labels = set(run.tables["action_distribution"]["action"])
    assert any(label.startswith("long_only:AAA [") for label in labels) and len(labels) == 15
    state = [s for s in run.payload["rollout"]["series"] if s["policy"] == "equal_weight"][0][
        "state"
    ]
    assert all(0.0 < v <= 1.0 + 1e-9 for v in state[1:])


def test_book_baselines_behave_like_their_names() -> None:
    run = run_rl_experiment(cfg(EXECUTION))
    policies = run.summary["test"]["policies"]
    # sweeping the whole order at once pays more than slicing it
    assert policies["aggressive"]["mean_steps"] == 1.0
    assert policies["twap"]["mean_steps"] > 1.0
    assert run.summary["test"]["reference"] == "twap"


# --------------------------------------------------------------------------- wrappers


def test_scale_reward_scales_every_policy_alike() -> None:
    plain = run_rl_experiment(cfg(**{"evaluate.baselines": ["buy_and_hold"]}))
    scaled = run_rl_experiment(
        cfg(
            **{
                "evaluate.baselines": ["buy_and_hold"],
                "wrappers": [{"name": "scale_reward", "scale": 10}],
            }
        )
    )
    a = plain.summary["test"]["policies"]["buy_and_hold"]["mean_return"]
    b = scaled.summary["test"]["policies"]["buy_and_hold"]["mean_return"]
    assert b == pytest.approx(10 * a)


def test_time_limit_and_frame_stack_change_the_environment() -> None:
    run = run_rl_experiment(
        cfg(
            EXECUTION,
            wrappers=[{"name": "frame_stack", "k": 2}, {"name": "time_limit", "max_steps": 3}],
        )
    )
    assert run.summary["test"]["policies"]["agent"]["mean_steps"] == 3.0
    assert run.summary["env"]["description"]["observation"]["size"] == 20
    assert run.payload["env"]["observation"]["names"][10].endswith("@t-1")


def test_discretized_continuous_env_matches_the_discrete_env_for_baselines() -> None:
    discrete = run_rl_experiment(cfg(**{"evaluate.baselines": ["buy_and_hold", "flat"]}))
    continuous = run_rl_experiment(
        cfg(
            **{
                "env.config.actions": "continuous",
                "wrappers": [{"name": "discretize", "bins": 3}],
                "evaluate.baselines": ["buy_and_hold", "flat"],
            }
        )
    )
    for name in ("buy_and_hold", "flat"):
        a = discrete.summary["test"]["policies"][name]["mean_return"]
        b = continuous.summary["test"]["policies"][name]["mean_return"]
        assert a == pytest.approx(b)
    assert continuous.summary["env"]["description"]["action"]["type"] == "discrete"


def test_workspace_csv_data_resolves_against_base_dir() -> None:
    config = cfg(
        PORTFOLIO,
        **{
            "env.config.data": {"csv": "synthetic_bars.csv"},
            "split": {"train_end": "2023-12-31T00:00:00Z"},
        },
    )
    run = run_rl_experiment(config, base_dir=EXAMPLES)
    assert run.summary["env"]["description"]["action"]["names"][0].endswith("VNA")
    assert run.summary["test"]["episodes"] == 6


# --------------------------------------------------------------------------- saved agents


def test_saved_agent_is_evaluated_identically_without_training(trading_run: RLExperiment) -> None:
    saved = json.loads(json.dumps(trading_run.agent.to_dict()))
    again = run_rl_evaluation(copy.deepcopy(TRADING), Agent.from_dict(saved))
    assert again.summary["train"] is None and "learning" not in again.payload
    assert again.summary["test"] == trading_run.summary["test"]
    assert again.agent.episodes_done == 20
    assert "learning_curve" not in again.tables
    validate_payload(again.payload)


def test_evaluation_rejects_an_agent_for_another_environment(trading_run: RLExperiment) -> None:
    with pytest.raises(LabConfigError, match="observation values"):
        run_rl_evaluation(copy.deepcopy(EXECUTION), trading_run.agent)
    with pytest.raises(LabConfigError, match="vietquant.rl.Agent"):
        run_rl_evaluation(copy.deepcopy(TRADING), {"type": "q_learning"})  # type: ignore[arg-type]


def test_evaluation_rejects_an_agent_with_another_action_space(trading_run: RLExperiment) -> None:
    config = cfg(**{"env.config.actions": "long_flat"})
    with pytest.raises(LabConfigError, match="action space"):
        run_rl_evaluation(config, trading_run.agent)


# --------------------------------------------------------------------------- examples and demo


def test_demo_config_matches_example_file() -> None:
    assert json.loads((EXAMPLES / "rl_trading.json").read_text()) == DEMO_RL_EXPERIMENT


@pytest.mark.parametrize("name", ["trading", "portfolio", "execution", "market_making"])
def test_example_configs_run_with_a_reduced_budget(name: str) -> None:
    config = json.loads((EXAMPLES / f"rl_{name}.json").read_text())
    agent = config["agent"]["params"]
    per = agent.get("population", 1) * agent.get("rollouts_per_candidate", 1)
    config["train"] = {"episodes": 2 * per, "eval_every": per, "eval_episodes": 2}
    config["evaluate"] = {**config["evaluate"], "episodes": 3, "n_boot": 100}
    run = run_rl_experiment(config, base_dir=EXAMPLES)
    validate_payload(run.payload)
    assert run.summary["test"]["episodes"] == 3
    assert len(config["evaluate"]["baselines"]) + 1 == len(run.summary["test"]["policies"])


# --------------------------------------------------------------------------- slots


class PluggedRandom(RandomAgent):
    """A third-party agent plugged into the ``rl_agents`` slot."""


def test_config_runs_a_plugged_agent_and_refuses_switched_off_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    config = cfg(agent={"name": "plugged_random"}, train={"episodes": 2, "eval_episodes": 2})
    layers.plug("rl_agents", "plugged_random", PluggedRandom)
    try:
        run = run_rl_experiment(config)
        assert type(run.agent) is PluggedRandom
        assert run.summary["agent"]["name"] == "plugged_random"
    finally:
        layers.unplug("rl_agents", "plugged_random")
    with pytest.raises(LabConfigError, match="agent.name must be one of"):
        run_rl_experiment(config)

    layers.disable("rl_agents", "q_learning")
    layers.disable("rl_environments", "vietquant/Execution-v0")
    try:
        with pytest.raises(LabConfigError, match="agent.name: agent 'q_learning' is switched off"):
            run_rl_experiment(cfg())
        with pytest.raises(LabConfigError, match="env.id: environment .* is switched off"):
            run_rl_experiment(cfg(EXECUTION))
    finally:
        layers.enable("rl_agents", "q_learning")
        layers.enable("rl_environments", "vietquant/Execution-v0")
    assert run_rl_experiment(cfg(EXECUTION)).summary["env"]["id"] == "vietquant/Execution-v0"
