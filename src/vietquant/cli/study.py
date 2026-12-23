"""``vietquant study …``: list studies, show their trials, report search-adjusted significance."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

_SHOW_NOTE = (
    "code: the package version that recorded the trial.  data: the first 10 hex digits of "
    "vietquant.experiments.fingerprint (SHA-256) of the bars the trial's run was given, after "
    "the research view; equal bars give equal digits on every path.  '-': the recording path "
    "supplied none (docs/studies.md lists which paths do)."
)


def add_study_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``study`` and its subcommands on the top-level parser."""
    study = commands.add_parser(
        "study", help="search accounting: count trials, deflate significance, seal a lockbox"
    )
    study.add_argument(
        "--db",
        help="experiment database (default: $VIETQUANT_EXPERIMENTS or ~/.vietquant/experiments.db)",
    )
    actions = study.add_subparsers(dest="study_command", required=True)

    ls = actions.add_parser("list", help="list studies with their trial counts")
    ls.add_argument("--json", action="store_true")

    show = actions.add_parser("show", help="show a study's trials", description=_SHOW_NOTE)
    show.add_argument("name")
    show.add_argument("--json", action="store_true")

    report = actions.add_parser("report", help="deflated Sharpe, PBO, verdict and lockbox state")
    report.add_argument("name")
    report.add_argument("--json", action="store_true")

    seal = actions.add_parser("seal", help="seal everything from a date on as the lockbox")
    seal.add_argument("name")
    seal.add_argument("--start", required=True, metavar="YYYY-MM-DD", help="first sealed day (UTC)")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _dump(value: Any) -> None:
    print(json.dumps(value, sort_keys=True, allow_nan=False))


def run_study(args: argparse.Namespace) -> int:
    """Dispatch a study subcommand; invalid input exits 2 with a short message."""
    import sqlite3

    from vietquant.experiments import ExperimentError
    from vietquant.research.study import StudyError

    try:
        return _HANDLERS[args.study_command](args)
    except (StudyError, ExperimentError) as exc:
        return _fail(str(exc))
    except sqlite3.Error as exc:
        return _fail(f"experiment database error: {exc}")
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))


def _open(args: argparse.Namespace, *, create: bool = False) -> Any:
    from vietquant.research.study import Study

    return Study.open(args.name, path=args.db, create=create)


def _table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]
    for line in (headers, *rows):
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)).rstrip())


def _fmt(value: object, spec: str = ".4g") -> str:
    return "-" if value is None else format(value, spec) if isinstance(value, float) else str(value)


def _list(args: argparse.Namespace) -> int:
    from vietquant.research.study import list_studies

    studies = list_studies(args.db)
    if args.json:
        _dump(studies)
        return 0
    if not studies:
        print("no studies")
        return 0
    _table(
        ["name", "trials", "sealed", "opened", "created (UTC)", "hypothesis"],
        [
            [
                s["name"],
                str(s["n_trials"]),
                "yes" if s["sealed_start_ns"] is not None else "no",
                str(s["lockbox_opened"]),
                s["created_at"][:19].replace("T", " "),
                s["hypothesis"][:50],
            ]
            for s in studies
        ],
    )
    return 0


def _show(args: argparse.Namespace) -> int:
    study = _open(args)
    trials = study.trials(with_returns=False)
    if args.json:
        _dump(
            {"name": study.name, "n_trials": len(trials), "trials": [t.to_dict() for t in trials]}
        )
        return 0
    print(f"study {study.name}: {len(trials)} trials")
    if trials:
        _table(
            [
                "#",
                "kind",
                "source",
                "label",
                "obs",
                "ppy",
                "basis",
                "sharpe/yr",
                "config",
                "code",
                "data",
            ],
            [
                [
                    str(t.seq),
                    t.kind,
                    t.source,
                    t.label[:40],
                    str(t.n_obs),
                    str(t.periods_per_year),
                    t.return_basis,
                    _fmt(t.annualized_sharpe, ".3f"),
                    t.config_hash[:10],
                    t.code_version or "-",
                    (t.data_fingerprint or "-")[:10],
                ]
                for t in trials
            ],
        )
        print(_SHOW_NOTE)
    return 0


def _report(args: argparse.Namespace) -> int:
    report = _open(args).report()
    if args.json:
        _dump(report.to_dict())
    else:
        print(report.format())
    return 0


def _seal(args: argparse.Namespace) -> int:
    study = _open(args, create=True)
    start = study.seal(args.start)
    print(f"study {study.name}: lockbox sealed from {args.start} ({start} ns)")
    return 0


_HANDLERS = {"list": _list, "show": _show, "report": _report, "seal": _seal}
