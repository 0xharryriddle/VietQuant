"""``vietquant rl …``: list environments, run and evaluate RL experiments, check environments."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any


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
            return _fail("this command needs optional packages: install vietquant[data]")
        raise
    except OSError:
        return _fail("unable to read or write a local file")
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
        tail = "" if diff is None else f"  diff {diff['diff_mean']:+.4g} (p={diff['p_value']:.3f})"
        print(
            f"  {name:<20} mean {row['mean_return']:>9.4g}  "
            f"CI [{row['ci_low']:.4g}, {row['ci_high']:.4g}]{tail}"
        )
    for name, v in test["agent_vs_baselines"].items():
        verdict = "beats" if v["beats"] else "does not beat"
        print(f"agent {verdict} {name}: {v['diff_mean']:+.4g}, p={v['p_value']:.3f}")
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


_HANDLERS = {"envs": _envs, "run": _run, "evaluate": _evaluate, "check": _check}
