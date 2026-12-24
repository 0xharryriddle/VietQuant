"""``vietquant rl …``: list environments and agents, run, evaluate, validate and tune RL
experiments, train multi-agent markets and check environments."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error
from vietquant.distribution import extra_install_command


def add_rl_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``rl`` and its subcommands on the top-level parser."""
    rl = commands.add_parser(
        "rl", help="reinforcement-learning environments: list, check, run and evaluate agents"
    )
    actions = rl.add_subparsers(dest="rl_command", required=True)

    envs = actions.add_parser("envs", help="list the registered environments")
    envs.add_argument("--json", action="store_true", help="print the list as JSON")

    run = actions.add_parser("run", help="train an agent and evaluate it out of sample")
    run.add_argument("config", type=Path)
    run.add_argument("--html", type=Path, help="write a self-contained RL dashboard")
    run.add_argument("--json", action="store_true", help="print the experiment summary as JSON")
    run.add_argument("--export", type=Path, help="write every result table into this directory")
    run.add_argument("--format", choices=("csv", "parquet"), default="csv")
    run.add_argument("--save-agent", type=Path, help="write the trained agent as JSON")

    evaluate = actions.add_parser(
        "evaluate", help="evaluate a saved agent out of sample against the baselines (no training)"
    )
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("--agent", type=Path, required=True, help="agent JSON from --save-agent")
    evaluate.add_argument("--json", action="store_true", help="print the summary as JSON")

    check = actions.add_parser("check", help="check that an environment keeps the contract")
    check.add_argument("env_id")
    check.add_argument("--config", type=Path, help="environment config JSON (default: defaults)")

    agents = actions.add_parser("agents", help="list the agents and whether each is installed")
    agents.add_argument("--json", action="store_true", help="print the list as JSON")

    walk = actions.add_parser(
        "walk-forward", help="retrain and test an agent over successive time folds"
    )
    walk.add_argument("config", type=Path)
    walk.add_argument("--json", action="store_true", help="print the result as JSON")
    walk.add_argument("--export", type=Path, help="write the fold and comparison tables here")
    walk.add_argument("--html", type=Path, help="write a self-contained walk-forward dashboard")

    tune = actions.add_parser(
        "tune", help="search agent hyperparameters with a selection-bias report"
    )
    tune.add_argument("config", type=Path)
    tune.add_argument("--json", action="store_true", help="print the result as JSON")
    tune.add_argument("--export", type=Path, help="write the trials table here")
    tune.add_argument("--html", type=Path, help="write a self-contained tuning dashboard")

    marl = actions.add_parser("marl", help="train learners together in the agent-based market")
    marl.add_argument("config", type=Path)
    marl.add_argument("--json", action="store_true", help="print the summary as JSON")
    marl.add_argument("--export", type=Path, help="write every result table here")
    marl.add_argument("--format", choices=("csv", "parquet"), default="csv")
    marl.add_argument("--html", type=Path, help="write a self-contained multi-agent dashboard")

    offline = actions.add_parser(
        "offline",
        help="fit offline agents on logged data and check them with off-policy evaluation",
    )
    offline.add_argument("config", type=Path)
    offline.add_argument("--json", action="store_true", help="print the summary as JSON")
    offline.add_argument("--export", type=Path, help="write every result table here")
    offline.add_argument("--format", choices=("csv", "parquet"), default="csv")
    offline.add_argument("--html", type=Path, help="write a self-contained offline-RL dashboard")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_rl(args: argparse.Namespace) -> int:
    """Dispatch an rl subcommand; invalid input exits 2 with a short message."""
    from vietquant.data.frames import DataError
    from vietquant.lab import LabConfigError

    try:
        return _HANDLERS[args.rl_command](args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pandas", "polars", "pyarrow", "duckdb"}:
            return _fail(f"this command needs optional packages: {extra_install_command('data')}")
        raise
    except OSError as exc:
        return _fail(_file_error(exc))
    except (DataError, LabConfigError) as exc:
        return _fail(str(exc))
    except AssertionError as exc:
        return _fail(f"environment check failed: {exc}")
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return _fail("invalid rl input")


def _envs(args: argparse.Namespace) -> int:
    from vietquant.rl.registry import list_envs, make

    rows = []
    for env_id, summary in list_envs().items():
        description = make(env_id).describe()
        rows.append(
            {
                "id": env_id,
                "summary": summary,
                "observation": description["observation"],
                "action": description["action"],
            }
        )
    if args.json:
        print(json.dumps(rows, allow_nan=False, sort_keys=True))
        return 0
    for row in rows:
        action = row["action"]
        size = (
            f"{action['n']} discrete"
            if action["type"] == "discrete"
            else (f"{len(action['names'])}-d box")
        )
        print(f"{row['id']}: {row['summary']}")
        obs = row["observation"]
        print(f"  observation ({obs['size']}): {', '.join(obs['names'])}")
        shown = ", ".join(action["names"][:6]) + (", ..." if len(action["names"]) > 6 else "")
        print(f"  action: {size} ({shown})")
    return 0


def _export(tables: dict[str, Any], directory: Path, fmt: str) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for name, table in tables.items():
        path = directory / f"{name}.{fmt}"
        if fmt == "parquet":
            table.to_parquet(path)
        else:
            table.to_csv(path)
        files[name] = {"path": str(path), "rows": len(table)}
    return files


def _run(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.rl.experiment import run_rl_experiment
    from vietquant.viz import write_dashboard

    experiment = run_rl_experiment(_read_config(args.config), base_dir=args.config.parent)  # type: ignore[arg-type]
    if args.html is not None:
        write_dashboard(experiment.payload, args.html)
    if args.save_agent is not None:
        args.save_agent.write_text(
            json.dumps(experiment.agent.to_dict(), allow_nan=False), encoding="utf-8"
        )
    files = _export(experiment.tables, args.export, args.format) if args.export else {}
    if args.json:
        print(json.dumps(experiment.summary, allow_nan=False, sort_keys=True))
    else:
        _print(experiment.summary, files)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.core.jsonio import _load_strict_json
    from vietquant.rl.agents import Agent
    from vietquant.rl.experiment import run_rl_evaluation

    with args.agent.open("r", encoding="utf-8-sig") as source:
        data = _load_strict_json(source.read())
    if not isinstance(data, dict):
        raise ValueError("agent file must hold a JSON object")
    agent = Agent.from_dict(data)
    experiment = run_rl_evaluation(
        _read_config(args.config),  # type: ignore[arg-type]
        agent,
        base_dir=args.config.parent,
    )
    if args.json:
        print(json.dumps(experiment.summary, allow_nan=False, sort_keys=True))
    else:
        _print(experiment.summary, {})
    return 0


def _p(value: float | None) -> str:
    """A paired p-value, or why there is none (both policies replayed one path)."""
    return "no p-value: one path each" if value is None else f"p={value:.3f}"


def _print(summary: dict[str, Any], files: dict[str, Any]) -> None:
    test = summary["test"]
    agent = summary["agent"]
    print(f"{summary['title']}: {summary['env']['id']}, agent {agent['name']}")
    train = summary["train"]
    if train is not None:
        print(
            f"trained {train['episodes']} episodes: mean return "
            f"{train['mean_reward_first_window']:.4g} (first {train['window']}) -> "
            f"{train['mean_reward_last_window']:.4g} (last {train['window']})"
        )
    print(f"out-of-sample, {test['episodes']} episodes (reference {test['reference']}):")
    for name, row in test["policies"].items():
        diff = row["diff_vs_reference"]
        tail = "" if diff is None else f"  diff {diff['diff_mean']:+.4g} ({_p(diff['p_value'])})"
        distinct = row["distinct_episodes"]
        if distinct == 1:
            ci = "no CI: every episode is the same path (1 distinct)"
        else:
            ci = f"CI [{row['ci_low']:.4g}, {row['ci_high']:.4g}]"
            if distinct < test["episodes"]:
                ci += f" ({distinct} distinct)"
        print(f"  {name:<20} mean {row['mean_return']:>9.4g}  {ci}{tail}")
    for name, v in test["agent_vs_baselines"].items():
        verdict = "beats" if v["beats"] else "does not beat"
        print(f"agent {verdict} {name}: {v['diff_mean']:+.4g}, {_p(v['p_value'])}")
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    if files:
        print(f"exported {len(files)} tables")


def _check(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.rl.core import check_env
    from vietquant.rl.registry import make

    config = _read_config(args.config)
    if config is not None and not isinstance(config, dict):
        raise ValueError("environment config must be a JSON object")
    env = make(args.env_id, config)
    check_env(env)
    description = env.describe()
    # speed: one fresh random-action episode, capped at 2000 steps
    rng = random.Random(0)
    env.reset(seed=1)
    steps = 0
    started = time.perf_counter()
    while steps < 2000:
        _, _, terminated, truncated, _ = env.step(_sample(env, rng))
        steps += 1
        if terminated or truncated:
            break
    elapsed = max(time.perf_counter() - started, 1e-9)
    action = description["action"]
    kind = (
        f"discrete({action['n']})"
        if action["type"] == "discrete"
        else f"box({len(action['names'])})"
    )
    print(f"{args.env_id}: contract OK")
    print(f"  observation: {description['observation']['size']} values")
    print(f"  action: {kind}")
    print(f"  speed: {steps / elapsed:,.0f} steps/s over {steps} random steps")
    return 0


def _sample(env: Any, rng: Any) -> Any:
    from vietquant.rl.spaces import Discrete

    space = env.action_space
    if isinstance(space, Discrete):
        return space.sample(rng, env.action_mask())
    return space.sample(rng)


def _agents(args: argparse.Namespace) -> int:
    from vietquant.rl.agents import (
        AGENTS,
        EXTRA_AGENTS,
        SB3_AGENTS,
        TORCH_AGENTS,
        agent_names,
        agents,
    )

    enabled = agents.names()
    installed = set(agent_names())
    builtin = {*AGENTS, *EXTRA_AGENTS, *SB3_AGENTS, *TORCH_AGENTS}
    rows = [
        {"name": n, "family": family, "installed": n in installed}
        for family, names in (
            ("core", sorted(AGENTS)),
            ("extended", sorted(EXTRA_AGENTS)),
            ("sb3", list(SB3_AGENTS)),
            ("torch", list(TORCH_AGENTS)),
            ("plugin", [n for n in enabled if n not in builtin]),
        )
        for n in names
        if n in enabled
    ]
    if args.json:
        print(json.dumps(rows, allow_nan=False, sort_keys=True))
        return 0
    for row in rows:
        note = "" if row["installed"] else "  (needs the [drl] extra)"
        print(f"{row['name']:<28} {row['family']}{note}")
    return 0


def _walk_forward(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.rl.validation import run_walk_forward

    config = _read_config(args.config)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    result = run_walk_forward(config, base_dir=args.config.parent)
    tables = {"folds": result.table(), "comparison": result.comparison}
    files = _export(tables, args.export, "csv") if args.export else {}
    if args.html is not None:
        from vietquant.viz import write_dashboard
        from vietquant.viz.builders import walk_forward_payload

        write_dashboard(walk_forward_payload(result, title=config.get("title")), args.html)
    if args.json:
        print(json.dumps(result.to_dict(), allow_nan=False, sort_keys=True, default=str))
        return 0
    comp = result.comparison
    agent = config["agent"]["name"]
    print(f"walk-forward: {config['env']['id']}, agent {agent}, {comp['folds'][0]} folds")
    for i, name in enumerate(comp["policy"]):
        print(
            f"  {name:<22} mean fold return {comp['mean_fold_return'][i]:+.4f}  "
            f"stitched {comp['stitched_return'][i]:+.4f}"
        )
    if files:
        print(f"exported {len(files)} tables")
    return 0


def _tune(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.rl.tune import run_tune

    config = _read_config(args.config)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    result = run_tune(config)
    method = result.method
    files = _export({"trials": result.table()}, args.export, "csv") if args.export else {}
    if args.html is not None:
        from vietquant.viz import write_dashboard
        from vietquant.viz.builders import tune_payload

        write_dashboard(tune_payload(result, title=config.get("title")), args.html)
    report = {
        "method": result.method,
        "best_params": result.best_params,
        "best_score": result.best.score,
        "n_configs": result.n_configs,
        "n_evaluations": result.n_evaluations,
        "total_budget": result.total_budget,
        "selection": result.selection,
    }
    if args.json:
        print(json.dumps(report, allow_nan=False, sort_keys=True, default=str))
        return 0
    print(
        f"{method}: {result.n_configs} configs, {result.n_evaluations} evaluations, "
        f"total budget {result.total_budget} episodes"
    )
    print(f"best score {result.best.score:.4g} with {json.dumps(result.best_params)}")
    for key, value in result.selection.items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            print(f"  {key}: {value:.4g}")
        elif isinstance(value, str):
            print(f"  {key}: {value}")
    if files:
        print(f"exported {len(files)} tables")
    return 0


def _marl(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.rl.marl import train_marl

    config = _read_config(args.config)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    result = train_marl(config)
    files = _export(result.tables, args.export, args.format) if args.export else {}
    if args.html is not None:
        from vietquant.viz import write_dashboard

        write_dashboard(result.payload(), args.html)
    if args.json:
        print(json.dumps(result.summary, allow_nan=False, sort_keys=True, default=str))
        return 0
    print(f"marl ({result.method}):")
    for key, value in result.summary.items():
        shown = f"{value:.4g}" if isinstance(value, float) else json.dumps(value, default=str)
        print(f"  {key}: {shown}")
    if files:
        print(f"exported {len(files)} tables")
    return 0


def _offline(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.rl.offline_study import run_offline_study

    config = _read_config(args.config)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    study = run_offline_study(config, base_dir=args.config.parent)
    files = _export(study.tables, args.export, args.format) if args.export else {}
    if args.html is not None:
        from vietquant.viz import write_dashboard

        write_dashboard(study.payload(), args.html)
    if args.json:
        print(json.dumps(study.summary, allow_nan=False, sort_keys=True, default=str))
        return 0
    summary, est = study.summary, study.tables["estimates"]
    data = summary["dataset"]
    print(
        f"{summary['title']}: {summary['env_id']}, {data['episodes']} logged episodes "
        f"({data['transitions']} transitions), behaviour mean return {data['mean_return']:.4g}"
    )
    for i, policy in enumerate(est["policy"]):
        low, high = est["ci_low"][i], est["ci_high"][i]
        ci = "" if low is None or high is None else f"  CI [{low:.4g}, {high:.4g}]"
        print(f"  {policy:<20} {est['method'][i]:<10} {est['estimate'][i]:>10.4g}{ci}")
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    if files:
        print(f"exported {len(files)} tables")
    return 0


def _config_errors(handler: Callable[[argparse.Namespace], int]) -> Callable[..., int]:
    """Show the validation message of a config-driven command instead of a generic error."""

    def wrapped(args: argparse.Namespace) -> int:
        from vietquant.lab import LabConfigError

        try:
            return handler(args)
        except (ValueError, TypeError) as exc:
            if isinstance(exc, LabConfigError):
                raise
            raise LabConfigError(str(exc)) from None

    return wrapped


_HANDLERS = {
    "envs": _envs,
    "run": _run,
    "evaluate": _evaluate,
    "check": _check,
    "agents": _agents,
    "walk-forward": _config_errors(_walk_forward),
    "tune": _config_errors(_tune),
    "marl": _config_errors(_marl),
    "offline": _config_errors(_offline),
}
