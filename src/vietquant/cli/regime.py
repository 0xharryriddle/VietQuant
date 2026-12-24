"""``vietquant regime …``: classify market regimes and run the full regime study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error, _refuse_input_overwrite
from vietquant.distribution import extra_install_command


def add_regime_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``regime`` and its subcommands on the top-level parser."""
    regime = commands.add_parser(
        "regime", help="classify market regimes and run the one-config regime study"
    )
    actions = regime.add_subparsers(dest="regime_command", required=True)

    study = actions.add_parser("study", help="run a regime-study JSON config")
    study.add_argument("config", type=Path)
    study.add_argument("--html", type=Path, help="write a self-contained regime dashboard")
    study.add_argument("--json", action="store_true", help="print the study summary as JSON")
    study.add_argument("--export", type=Path, help="write every result table into this directory")
    study.add_argument("--format", choices=("csv", "parquet"), default="csv")

    classify = actions.add_parser(
        "classify", help="label each bar of one symbol with its directionality x volatility regime"
    )
    classify.add_argument("data_file", type=Path, help="CSV or Parquet file of bars")
    classify.add_argument("--symbol", required=True)
    classify.add_argument("--spec", help="RegimeSpec fields as a JSON object")
    classify.add_argument("--out", type=Path, help="write the CSV here instead of printing")

    jump = actions.add_parser(
        "jump", help="label each bar of one symbol with a statistical-jump-model regime"
    )
    jump.add_argument("data_file", type=Path, help="CSV or Parquet file of bars")
    jump.add_argument("--symbol", required=True)
    jump.add_argument("--n-states", type=int, default=2)
    jump.add_argument("--penalty", type=float, default=50.0, help="jump penalty λ (default 50)")
    jump.add_argument("--train-end", help="ISO timestamp: fit centroids on bars up to it only")
    jump.add_argument("--continuous", action="store_true", help="fit the continuous jump model")
    jump.add_argument(
        "--insample",
        action="store_true",
        help="back-track the whole-sample path (LOOK-AHEAD; default is online labels)",
    )
    jump.add_argument("--seed", type=int, default=0)
    jump.add_argument("--out", type=Path, help="write the CSV here instead of printing")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_regime(args: argparse.Namespace) -> int:
    """Dispatch a regime subcommand; invalid input exits 2 with a short message."""
    from vietquant.data.frames import DataError
    from vietquant.lab import LabConfigError

    try:
        _refuse_input_overwrite(args, ["config", "data_file"], ["html", "out"])
    except OSError as exc:  # an output path that cannot even be looked at
        return _fail(_file_error(exc))
    except ValueError as exc:
        return _fail(str(exc))
    try:
        return _HANDLERS[args.regime_command](args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pandas", "polars", "pyarrow", "duckdb"}:
            return _fail(f"this command needs optional packages: {extra_install_command('data')}")
        raise
    except OSError as exc:
        return _fail(_file_error(exc))
    except (DataError, LabConfigError) as exc:
        return _fail(str(exc))
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        if args.regime_command == "study":
            # a study config can hold credentials, which the text of an error could quote
            return _fail("invalid regime input")
        return _fail(str(exc) or "invalid regime input")


def _study(args: argparse.Namespace) -> int:
    from vietquant.cli.lab import _read_config
    from vietquant.regimes.study import run_regime_study
    from vietquant.viz import write_dashboard

    study = run_regime_study(_read_config(args.config), base_dir=args.config.parent)  # type: ignore[arg-type]
    if args.html is not None:
        write_dashboard(study.payload, args.html)
    files: dict[str, Any] = {}
    if args.export is not None:
        args.export.mkdir(parents=True, exist_ok=True)
        for name, table in study.tables.items():
            path = args.export / f"{name}.{args.format}"
            if args.format == "parquet":
                table.to_parquet(path)
            else:
                table.to_csv(path)
            files[name] = {"path": str(path), "rows": len(table)}
    if args.json:
        print(json.dumps(study.summary, allow_nan=False, sort_keys=True))
    else:
        _print(study.summary, files)
    return 0


def _print(summary: dict[str, Any], files: dict[str, Any]) -> None:
    regimes = summary["regimes"]
    print(f"{summary['title']}: {summary['symbol']}, {summary['bars']} bars")
    share = ", ".join(f"{k}={v:.1%}" for k, v in regimes["share"].items())
    print(f"regimes: {share}")
    print(
        f"switches: {regimes['n_switches']} with hysteresis, "
        f"{regimes['n_switches_single_threshold']} without; "
        f"decision lag {regimes['decision_lag_bars']:g} bars"
    )
    for key, row in summary.get("uses", {}).get("series", {}).items():
        sharpe = row["sharpe"]
        print(f"  {key:<22} sharpe={'n/a' if sharpe is None else format(sharpe, '.2f')}")
    walk = summary.get("validation", {}).get("walk_forward")
    if walk:
        print(f"walk-forward OOS Sharpe: {walk['stitched_sharpe']:.2f} over {walk['folds']} folds")
    if files:
        print(f"exported {len(files)} tables")


def _classify(args: argparse.Namespace) -> int:
    from vietquant.core.jsonio import _load_strict_json
    from vietquant.data.io import read_bars
    from vietquant.regimes import RegimeSpec, classify_regimes

    try:
        raw = {} if args.spec is None else _load_strict_json(args.spec)
        spec = RegimeSpec.from_dict(raw)  # type: ignore[arg-type]
    except ValueError as exc:
        raise ValueError(f"--spec: {exc}") from None
    result = classify_regimes(read_bars(args.data_file), args.symbol, spec)
    if args.out is None:
        sys.stdout.write(result.table.to_csv() or "")
    else:
        result.table.to_csv(args.out)
    return 0


def _jump(args: argparse.Namespace) -> int:
    from datetime import datetime

    from vietquant.data.io import read_bars
    from vietquant.regimes.jump import jump_regimes

    train_end = None
    if args.train_end is not None:
        try:
            train_end = datetime.fromisoformat(args.train_end)
        except ValueError as exc:
            return _fail(f"--train-end: {exc}")
        if train_end.utcoffset() is None:
            return _fail("--train-end must carry a UTC offset")
    result = jump_regimes(
        read_bars(args.data_file),
        args.symbol,
        n_states=args.n_states,
        jump_penalty=args.penalty,
        continuous=args.continuous,
        train_end=train_end,
        online=not args.insample,
        seed=args.seed,
    )
    if result.look_ahead:
        print("warning: --insample labels use the whole sample (look-ahead)", file=sys.stderr)
    if args.out is None:
        sys.stdout.write(result.table.to_csv() or "")
    else:
        result.table.to_csv(args.out)
    return 0


_HANDLERS = {"study": _study, "classify": _classify, "jump": _jump}
