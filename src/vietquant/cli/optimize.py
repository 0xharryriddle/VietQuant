"""``vietquant optimize CONFIG --space SPACE.json``: parameter search and walk-forward runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SAMPLER_CHOICES = (
    "grid",
    "random",
    "lhs",
    "halving",
    "hyperband",
    "tpe",
    "gp",
    "genetic",
    "cmaes",
)


def _sampler_name(value: str) -> str:
    from vietquant.research.search import samplers

    names = samplers.names()
    if value not in names:
        raise argparse.ArgumentTypeError(
            f"invalid choice: {value!r} (choose from {', '.join(names)})"
        )
    return value


def add_optimize_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``optimize`` on the top-level parser."""
    cmd = commands.add_parser(
        "optimize",
        help="search strategy parameters or run a walk-forward optimisation",
    )
    cmd.add_argument("config", type=Path, help="lab backtest config (JSON)")
    cmd.add_argument(
        "--space",
        type=Path,
        required=True,
        help='JSON search space: {"fast": {"type": "int", "low": 3, "high": 30}, ...}',
    )
    cmd.add_argument(
        "--sampler",
        type=_sampler_name,
        default="random",
        metavar="NAME",
        help=f"{', '.join(SAMPLER_CHOICES)} or a plugged-in sampler (default random)",
    )
    cmd.add_argument("--trials", type=int, default=50, help="total evaluations (default 50)")
    cmd.add_argument("--objective", default="sharpe", help="metric or loss name (default sharpe)")
    cmd.add_argument("--min-trades", type=int, help="results with fewer trades are unusable")
    cmd.add_argument("--workers", type=int, default=1, help="parallel evaluations (default 1)")
    cmd.add_argument("--engine", choices=("serial", "thread", "process"))
    cmd.add_argument("--seed", type=int, default=0)
    cmd.add_argument("--timeout", type=float, help="stop asking for new trials after N seconds")
    cmd.add_argument("--cache", type=Path, help="JSON-lines result cache file")
    cmd.add_argument("--study", type=Path, help="experiment database; every trial is recorded")
    cmd.add_argument("--study-name", default="optimize", help="study name inside --study")
    cmd.add_argument(
        "--wfo",
        metavar="TRAIN,TEST[,STEP]",
        help="walk-forward optimisation with window sizes in bars",
    )
    cmd.add_argument("--anchored", action="store_true", help="anchored (expanding) train window")
    cmd.add_argument("--purge", type=int, default=0, help="bars dropped from each train end")
    cmd.add_argument("--embargo", type=int, default=0, help="bars between train and test")
    cmd.add_argument("--html", type=Path, help="write a self-contained optimisation dashboard")
    cmd.add_argument("--json", action="store_true", help="print the result as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _windows(text: str) -> tuple[int, int, int | None]:
    parts = [int(p) for p in text.split(",")]
    if len(parts) not in (2, 3):
        raise ValueError("--wfo needs TRAIN,TEST or TRAIN,TEST,STEP")
    return parts[0], parts[1], parts[2] if len(parts) == 3 else None


def run_optimize(args: argparse.Namespace) -> int:
    """Run the optimisation; invalid input exits 2 with a short message."""
    from vietquant.cli.lab import _read_config
    from vietquant.core.jsonio import _load_strict_json
    from vietquant.experiments import ExperimentError
    from vietquant.lab import LabConfigError
    from vietquant.research.optimize import OptimizeError, optimize, walk_forward_optimize
    from vietquant.research.search import SearchError
    from vietquant.research.splitter import Splitter, SplitterError
    from vietquant.research.study import Study, StudyError

    try:
        config = _read_config(args.config)
        if not isinstance(config, dict):
            raise LabConfigError(f"{args.config} must hold a JSON object (a lab backtest config)")
        space = _load_strict_json(args.space.read_text(encoding="utf-8-sig"))
        if not isinstance(space, dict):
            raise SearchError(f"{args.space} must hold a JSON object (the search space)")
        study = (
            None
            if args.study is None
            else Study.open(args.study_name, path=args.study, hypothesis="vietquant optimize")
        )
        common: dict[str, Any] = {
            "sampler": args.sampler,
            "n_trials": args.trials,
            "objective": args.objective,
            "workers": args.workers,
            "engine": args.engine,
            "study": study,
            "seed": args.seed,
            "cache": args.cache,
            "timeout": args.timeout,
            "base_dir": args.config.parent,
            "min_trades": args.min_trades,
        }
        if args.wfo:
            train, test, step = _windows(args.wfo)
            splitter = Splitter.rolling(
                train, test, step, purge=args.purge, embargo=args.embargo, anchored=args.anchored
            )
            result: Any = walk_forward_optimize(config, space, splitter, **common)
            payload = result.to_dict()
        else:
            result = optimize(config, space, **common)
            payload = result.to_dict()
        if args.html is not None:
            from vietquant.viz import optimization_payload, write_dashboard

            page = optimization_payload(
                None if args.wfo else result,
                walk_forward=result if args.wfo else None,
                study=study,
                title=f"Parameter search \u00b7 {args.config.name}",
            )
            write_dashboard(page, args.html)
    except (
        OptimizeError,
        SearchError,
        SplitterError,
        LabConfigError,
        StudyError,
        ExperimentError,
        ValueError,
        OSError,
    ) as exc:
        return _fail(str(exc))
    if study is not None:
        payload["study"] = {"name": study.name, "trials": study.n_trials}
    if args.json:
        print(json.dumps(payload, sort_keys=True, default=str, allow_nan=False))
        return 0
    _print(payload, walk_forward=bool(args.wfo))
    return 0


def _print(payload: dict[str, Any], *, walk_forward: bool) -> None:
    if walk_forward:
        print(f"walk-forward: {len(payload['folds'])} folds, {payload['n_trials']} search trials")
        for fold in payload["folds"]:
            pct = fold["selection_percentile"]
            test = fold["test_score"]
            print(
                f"  fold {fold['index']}: {fold['params']}  train={fold['train_score']:.4f}"
                f"  test={'n/a' if test is None else f'{test:.4f}'}"
                f"  percentile={'n/a' if pct is None else f'{pct:.2f}'}"
            )
        oos = payload["oos_metrics"]
        print(f"out-of-sample: sharpe={oos['sharpe']} total_return={oos['total_return']}")
        if payload["selection_percentile"] is not None:
            print(f"mean selection percentile: {payload['selection_percentile']:.2f}")
    else:
        print(
            f"{payload['sampler']}: {payload['n_trials']} trials "
            f"({payload['n_evaluated']} run, {payload['n_cached']} cached, "
            f"{payload['n_invalid']} invalid)"
        )
        print(f"best {payload['objective']} = {payload['best_score']:.6g}")
        print(f"best params: {json.dumps(payload['best_params'], sort_keys=True)}")
    if "study" in payload:
        print(f"study {payload['study']['name']}: {payload['study']['trials']} trials recorded")
