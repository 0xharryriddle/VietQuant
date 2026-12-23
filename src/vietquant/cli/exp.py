"""``vietquant exp …``: browse, compare, reproduce and delete logged experiment runs."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def add_exp_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``exp`` and its subcommands on the top-level parser."""
    exp = commands.add_parser(
        "exp", help="experiment registry: list, show, compare, reproduce and remove runs"
    )
    exp.add_argument(
        "--db",
        help="registry file (default: $VIETQUANT_EXPERIMENTS or ~/.vietquant/experiments.db)",
    )
    actions = exp.add_subparsers(dest="exp_command", required=True)

    ls = actions.add_parser("ls", help="list runs, newest first")
    ls.add_argument("--kind", choices=("backtest", "regime", "rl", "ml", "custom"))
    ls.add_argument("--status", choices=("running", "ok", "failed"))
    ls.add_argument("--tag", action="append", default=[], help="require this tag (repeatable)")
    ls.add_argument("--name", help="case-insensitive substring of the run name")
    ls.add_argument("--metric", action="append", default=[], help="filter such as 'sharpe>1'")
    ls.add_argument("--limit", type=int, default=50)
    ls.add_argument("--json", action="store_true", help="print runs as JSON")

    show = actions.add_parser("show", help="show one run in full")
    show.add_argument("run_id")
    show.add_argument("--json", action="store_true")

    compare = actions.add_parser("compare", help="compare runs side by side")
    compare.add_argument("run_ids", nargs="+")
    compare.add_argument("--json", action="store_true")

    reproduce = actions.add_parser(
        "reproduce", help="re-run a backtest/rl/regime config and diff the metrics"
    )
    reproduce.add_argument("run_id")
    reproduce.add_argument("--rel-tol", type=float, default=1e-9)
    reproduce.add_argument("--json", action="store_true")

    rm = actions.add_parser("rm", help="delete runs from the registry (artifact files are kept)")
    rm.add_argument("run_ids", nargs="+")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_exp(args: argparse.Namespace) -> int:
    """Dispatch an exp subcommand; invalid input exits 2 with a short message."""
    import sqlite3

    from vietquant.experiments import ExperimentError
    from vietquant.lab import LabConfigError

    try:
        return _HANDLERS[args.exp_command](args)
    except (ExperimentError, LabConfigError) as exc:
        return _fail(str(exc))
    except sqlite3.Error as exc:
        return _fail(f"registry database error: {exc}")
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))


def _store(args: argparse.Namespace) -> Any:
    from vietquant.experiments import ExperimentStore

    return ExperimentStore(args.db)


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]
    for line in (headers, *rows):
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)).rstrip())


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _ls(args: argparse.Namespace) -> int:
    from vietquant.experiments import search

    if args.limit < 1:
        return _fail("--limit must be at least 1")
    filters: dict[str, Any] = {
        k: v
        for k, v in (
            ("kind", args.kind),
            ("status", args.status),
            ("name", args.name),
            ("tag", args.tag or None),
            ("metrics", args.metric or None),
        )
        if v is not None
    }
    runs = search(filters, store=_store(args), limit=args.limit)
    if args.json:
        print(json.dumps([r.to_dict() for r in runs], sort_keys=True, allow_nan=False))
        return 0
    if not runs:
        print("no runs")
        return 0
    rows = [
        [
            r.id,
            r.created[:19].replace("T", " "),
            r.kind,
            r.status,
            r.name[:40],
            _fmt(r.metrics.get("sharpe")),
            _fmt(r.duration_s),
            ",".join(r.tags),
        ]
        for r in runs
    ]
    _print_table(["id", "created (UTC)", "kind", "status", "name", "sharpe", "secs", "tags"], rows)
    return 0


def _show(args: argparse.Namespace) -> int:
    run = _store(args).get(args.run_id)
    if args.json:
        print(json.dumps(run.to_dict(), sort_keys=True, allow_nan=False))
        return 0
    print(f"{run.id}  {run.name}  [{run.kind}, {run.status}]")
    print(f"  created        {run.created}")
    print(f"  duration_s     {_fmt(run.duration_s)}")
    print(f"  code_version   {run.code_version}")
    print(f"  config_hash    {run.config_hash}")
    print(f"  data           {run.data_fingerprint or '-'}")
    print(f"  tags           {', '.join(run.tags) or '-'}")
    if run.error:
        print(f"  error          {run.error}")
    for title, items in (("params", run.params), ("metrics", run.metrics)):
        print(f"  {title}:")
        for key in sorted(items):
            print(f"    {key} = {_fmt(items[key])}")
    if run.artifacts:
        print("  artifacts:")
        for a in run.artifacts:
            print(f"    {a['name']}  {a['path']}  sha256={a['sha256'][:12]}  {a['bytes']} bytes")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from vietquant.experiments import compare

    table = compare(args.run_ids, store=_store(args))
    if args.json:
        print(json.dumps(table.to_dict(), sort_keys=False, allow_nan=False))
        return 0
    headers = list(table.columns)
    _print_table(headers, [[_fmt(row[c]) for c in headers] for row in table.rows()])
    return 0


def _reproduce(args: argparse.Namespace) -> int:
    from vietquant.experiments.reproduction import reproduce

    report = reproduce(args.run_id, store=_store(args), rel_tol=args.rel_tol)
    if args.json:
        print(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False))
    else:
        print(f"run {report.run_id}: {'REPRODUCED' if report.ok else 'DIFFERS'}")
        print(f"  metrics compared   {report.compared}")
        print(f"  config hash match  {report.config_hash_match}")
        match = report.data_match
        print(f"  data match         {'not recorded' if match is None else match}")
        if report.code_version_stored != report.code_version_now:
            print(f"  code version       {report.code_version_stored} -> {report.code_version_now}")
        for d in report.differences:
            print(f"  DIFF {d.metric}: stored={_fmt(d.stored)} rerun={_fmt(d.rerun)}")
    return 0 if report.ok else 1


def _rm(args: argparse.Namespace) -> int:
    store = _store(args)
    resolved = [store.resolve(r) for r in args.run_ids]
    for run_id in resolved:
        store.delete(run_id)
        print(f"removed {run_id}")
    return 0


_HANDLERS = {"ls": _ls, "show": _show, "compare": _compare, "reproduce": _reproduce, "rm": _rm}
