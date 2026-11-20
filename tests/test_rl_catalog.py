"""The RL catalog: every registered environment and agent is wired end to end.

Environments build from defaults and keep the contract, the experiment runner's advertised
baselines exist, the example configs in ``examples/rl`` run through the CLI, and the config
driven subcommands (walk-forward, tune, marl) work and report config errors by field.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vietquant.cli.main import main
from vietquant.lab import LabConfigError
from vietquant.rl.agents import EXTRA_AGENTS, agent_class, agent_names
from vietquant.rl.core import check_env
from vietquant.rl.experiment import (
    available_baselines,
    default_baselines,
    run_rl_experiment,
)
from vietquant.rl.registry import env_class, list_envs, make

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "rl"
RUN_EXAMPLES = sorted(
    p.stem
    for p in EXAMPLES.glob("*.json")
    if p.stem not in {"walk_forward", "tune", "marl", "offline"}
)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["rl", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("env_id", sorted(list_envs()))
def test_every_environment_builds_from_defaults_and_keeps_the_contract(env_id: str) -> None:
    env = make(env_id)
    check_env(env, steps=60)
    assert env.describe()["observation"]["size"] == env.observation_space.shape[0]


@pytest.mark.parametrize("env_id", sorted(list_envs()))
def test_advertised_baselines_exist_for_the_default_config(env_id: str) -> None:
    names = available_baselines(env_id)
    assert names[-1] == "random" and set(default_baselines(env_id)) <= set(names)
    module = __import__(env_class(env_id).__module__, fromlist=["baseline_policies"])
    if hasattr(module, "baseline_policies") and env_id not in {
        "vietquant/Trading-v0", "vietquant/Portfolio-v0", "vietquant/MultiAgentMarket-v0",
    }:  # fmt: skip
        provided = set(module.baseline_policies(make(env_id)))
        # config-dependent extras (delta_vega needs a hedge option, browne_goal the goal mode,
        # uniform the split action) are the only names a default env may lack
        optional = {"delta_vega", "browne_goal", "uniform"}
        assert set(names) - {"random"} - optional <= provided


def test_every_extended_agent_resolves_and_is_listed() -> None:
    names = agent_names()
    for name in EXTRA_AGENTS:
        assert agent_class(name).name == name and name in names


@pytest.mark.parametrize("name", RUN_EXAMPLES)
def test_rl_example_configs_run_from_the_cli(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, name: str
) -> None:
    config = json.loads((EXAMPLES / f"{name}.json").read_text())
    params = config["agent"]["params"]
    per = params.get("population", 1) * params.get("rollouts_per_candidate", 1)
    config["train"] = {"episodes": 2 * per, "eval_every": per, "eval_episodes": 2}
    config["evaluate"] = {**config["evaluate"], "episodes": 3, "n_boot": 100}
    path = tmp_path / f"{name}.json"
    data = config["env"].get("config", {}).get("data")
    if isinstance(data, dict) and "csv" in data:  # keep the relative path valid
        data["csv"] = str((EXAMPLES / data["csv"]).resolve())
    path.write_text(json.dumps(config), encoding="utf-8")
    code, out, err = run(capsys, "run", str(path), "--html", str(tmp_path / "x.html"), "--json")
    assert code == 0 and err == ""
    summary = json.loads(out)
    assert summary["test"]["episodes"] == 3 and "agent" in summary["test"]["policies"]


def test_fixed_data_environments_require_a_time_split() -> None:
    csv = str(ROOT / "examples" / "lab" / "vn_hose_bars.csv")
    config: dict[str, Any] = {
        "env": {
            "id": "vietquant/VNTrading-v0",
            "config": {"data": {"csv": csv}, "episode_length": 20, "random_start": True},
        },
        "agent": {"name": "random"},
        "train": {"episodes": 2},
        "evaluate": {"episodes": 2, "n_boot": 100},
    }
    with pytest.raises(LabConfigError, match=r"split\.train_end is required"):
        run_rl_experiment(config)
    synthetic = {**config, "env": {"id": "vietquant/VNTrading-v0"}}
    with pytest.raises(LabConfigError, match="disjoint episode seeds"):
        run_rl_experiment({**synthetic, "split": {"train_end": "2021-01-01T00:00:00Z"}})
    result = run_rl_experiment({**config, "split": {"train_end": "2026-03-31T00:00:00Z"}})
    assert result.summary["env"]["split"]["train_end"] == "2026-03-31T00:00:00Z"


def test_module_baselines_see_raw_observations_under_normalization() -> None:
    # the routing baselines read the observation; a normalize wrapper must not change them
    base = {
        "seed": 3,
        "env": {"id": "vietquant/OrderRouting-v0"},
        "agent": {"name": "random"},
        "train": {"episodes": 2},
        "evaluate": {"episodes": 4, "baselines": ["greedy", "round_robin"], "n_boot": 100},
    }
    plain = run_rl_experiment(base).summary["test"]["policies"]
    wrapped = run_rl_experiment(
        {**base, "wrappers": [{"name": "normalize", "clip": 3.0, "episodes": 3}]}
    ).summary["test"]["policies"]
    for name in ("greedy", "round_robin"):
        assert wrapped[name]["mean_return"] == pytest.approx(plain[name]["mean_return"])


def test_agents_command_lists_families(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "agents", "--json")
    rows = {row["name"]: row for row in json.loads(out)}
    assert code == 0 and err == ""
    assert rows["q_learning"]["family"] == "core" and rows["ppo"]["family"] == "extended"
    assert rows["sb3:ppo"]["family"] == "sb3" and rows["torch:iql"]["family"] == "torch"
    # the pure-Python families need no optional package
    assert all(r["installed"] for r in rows.values() if r["family"] in {"core", "extended"})


def test_walk_forward_tune_and_marl_commands(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    walk = json.loads((EXAMPLES / "walk_forward.json").read_text())
    walk["walk_forward"] = {**walk["walk_forward"], "episodes": 3, "n_boot": 100}
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(walk), encoding="utf-8")
    code, out, err = run(capsys, "walk-forward", str(path), "--export", str(tmp_path / "wf"))
    assert code == 0 and err == "" and "folds" in out and "buy_and_hold" in out
    assert (tmp_path / "wf" / "folds.csv").is_file()

    tune = {
        "env": {"id": "vietquant/Liquidation-v0", "train_config": {"seed": 1},
                "validation_config": {"seed": 2}},
        "agent": {"name": "cem", "params": {"population": 4, "rollouts_per_candidate": 1}},
        "space": {"elite_fraction": {"uniform": [0.2, 0.5]}},
        "method": "random",
        "options": {"n_trials": 2, "budget": 8},
        "validation": {"episodes": 4, "n_boot": 100},
    }  # fmt: skip
    path = tmp_path / "tune.json"
    path.write_text(json.dumps(tune), encoding="utf-8")
    code, out, err = run(capsys, "tune", str(path), "--json")
    report = json.loads(out)
    assert code == 0 and report["n_configs"] == 2 and "elite_fraction" in report["best_params"]

    marl = json.loads((EXAMPLES / "marl.json").read_text())
    marl.update(iterations=1, episodes=2, eval_episodes=2, market={"horizon_s": 10})
    path = tmp_path / "marl.json"
    path.write_text(json.dumps(marl), encoding="utf-8")
    code, out, err = run(capsys, "marl", str(path), "--json")
    assert code == 0 and json.loads(out)["method"] == "independent"


@pytest.mark.parametrize(
    ("command", "config", "message"),
    [
        ("walk-forward", {"env": {"id": "vietquant/Trading-v0"}}, "missing"),
        ("tune", {"env": {"id": "vietquant/Liquidation-v0"}, "agent": {"name": "cem"},
                  "space": {"x": {"normal": [0, 1]}}}, "space.x"),
        ("marl", {"agents": {"m": {"role": "market_maker", "agent": "q_learning"},
                             "t": {"role": "trader", "agent": "baseline:nope"}}},
         "unknown baseline"),
    ],
)  # fmt: skip
def test_config_driven_commands_report_the_field(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, command: str, config: Any, message: str
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    code, out, err = run(capsys, command, str(path))
    assert code == 2 and out == "" and err.startswith("vietquant: error: ") and message in err
