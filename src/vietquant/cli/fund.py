"""``vietquant fund …``: run a simulated hedge fund from one JSON spec and write its report."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error, _refuse_input_overwrite


def _outputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", type=Path, metavar="OUT", help="write the report as JSON")
    parser.add_argument(
        "--html", type=Path, metavar="OUT", help="write a self-contained HTML investor report"
    )
    parser.add_argument(
        "--markdown", type=Path, metavar="OUT", help="write the letter and risk report as Markdown"
    )
    parser.add_argument(
        "--card", type=Path, metavar="OUT", help="write a Research Card (.json, .md or .html)"
    )
    parser.add_argument(
        "--lang", choices=("vi", "en"), default="en", help="language of the card (default en)"
    )


def add_fund_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``fund`` and its subcommands on the top-level parser."""
    fund = commands.add_parser(
        "fund",
        help="simulate a hedge fund: pods, platform, fees, investors, risk (synthetic data)",
        description=(
            "Run a simulated multi-strategy fund from a strict JSON spec. Without an output flag "
            "the Markdown report is printed. Every result is a simulation."
        ),
    )
    actions = fund.add_subparsers(dest="fund_command", required=True)

    run = actions.add_parser("run", help="run a fund spec (JSON) and report")
    run.add_argument("spec", type=Path)
    run.add_argument("--seed", type=int, help="override the spec seed")
    _outputs(run)

    demo = actions.add_parser(
        "demo", help="run the built-in example fund (same as examples/fund/global_multistrat.json)"
    )
    demo.add_argument("--seed", type=int, help="override the example seed")
    _outputs(demo)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_fund_command(args: argparse.Namespace) -> int:
    """Dispatch a fund subcommand; invalid input exits 2 with a short message."""
    from vietquant.fund.runner import FundConfigError

    try:
        return _HANDLERS[args.fund_command](args)
    except FundConfigError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(_file_error(exc))
    except (ValueError, TypeError, ArithmeticError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid fund input")


def _command(args: argparse.Namespace) -> str:
    parts = ["vietquant", "fund", args.fund_command]
    if args.fund_command == "run":
        parts.append(str(args.spec))
    if args.seed is not None:
        parts += ["--seed", str(args.seed)]
    if getattr(args, "lang", "en") != "en":
        parts += ["--lang", args.lang]
    return " ".join(shlex.quote(p) for p in parts)


def fund_card(spec_path: Path | None, *, seed: int | None = None, lang: str = "en") -> Any:
    """Run ``fund run SPEC`` (or the demo when ``spec_path`` is None) and return its card."""
    args = argparse.Namespace(fund_command="demo" if spec_path is None else "run",
                              spec=spec_path, seed=seed, lang=lang)  # fmt: skip
    return _run(args)[1]


def _run(args: argparse.Namespace, *, with_card: bool = True) -> tuple[Any, Any]:
    from vietquant.cli.lab import _read_config
    from vietquant.fund.runner import demo_spec, run_fund

    if args.fund_command == "run":
        spec: Any = _read_config(args.spec)
        base_dir: Path | None = args.spec.parent
    else:
        spec, base_dir = demo_spec(), None
    if not with_card:
        return run_fund(spec, base_dir=base_dir, seed=args.seed).report(), None

    from vietquant.distribution import needs_agents

    with needs_agents("--card"):
        from vietquant.card import Meter
        from vietquant.card.adapters import card_from_fund_report
    with Meter() as meter:
        run = run_fund(spec, base_dir=base_dir, seed=args.seed)
        report = run.report()
    card = card_from_fund_report(
        report.to_dict(), command=_command(args), spec=spec if isinstance(spec, dict) else None,
        lang=getattr(args, "lang", "en"), meter=meter,
    )  # fmt: skip
    return report, card


def _execute(args: argparse.Namespace) -> int:
    _refuse_input_overwrite(args, ["spec"], ["json", "html", "markdown", "card"])
    report, card = _run(args, with_card=args.card is not None)
    written: list[Path] = []
    for target, render in (
        (args.json, lambda: json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n"),
        (args.html, report.to_html),
        (args.markdown, report.to_markdown),
        (args.card, lambda: None),
    ):
        if target is None:
            continue
        if target is args.card:
            card.write(target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render(), encoding="utf-8")
        written.append(target)
    if written:
        for target in written:
            print(f"wrote {target}")
    else:
        print(report.to_markdown(), end="")
    return 0


_HANDLERS = {"run": _execute, "demo": _execute}
