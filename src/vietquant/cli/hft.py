"""``vietquant hft …``: run the tick/L2/L3 backtester from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vietquant.cli.common import _file_error


def add_hft_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``hft`` and its subcommands on the top-level parser."""
    hft = commands.add_parser(
        "hft", help="tick/L2/L3 backtests with queue, latency and exchange fill models"
    )
    actions = hft.add_subparsers(dest="hft_command", required=True)

    run = actions.add_parser("run", help="run an HFT backtest JSON config")
    run.add_argument("config", type=Path)
    run.add_argument("--json", action="store_true", help="print the full result as JSON")
    run.add_argument("--out", type=Path, help="write the full result JSON here")
    run.add_argument("--html", type=Path, help="write a self-contained tick-level dashboard")

    validate = actions.add_parser("validate", help="check the two clocks of a CSV event tape")
    validate.add_argument("tape", type=Path, help="CSV in the hft event format")
    validate.add_argument("--tick-size", default="0.01")
    validate.add_argument("--lot-size", default="1")

    synth = actions.add_parser("synth", help="write a seeded synthetic L2 event tape as CSV")
    synth.add_argument("out", type=Path)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--duration-s", type=float, default=60.0)
    synth.add_argument("--tick-size", default="0.01")
    synth.add_argument("--lot-size", default="1")
    synth.add_argument("--initial-price", default="100.00")
    synth.add_argument("--feed-latency-ns", type=int, default=1_000_000)

    from vietquant.cli.hft_study import add_study_parser

    add_study_parser(actions)

    from vietquant.cli.hft_fees import add_fees_parser

    add_fees_parser(actions)

    from vietquant.cli.hft_calib import add_hft_calib_parsers

    add_hft_calib_parsers(actions)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_hft(args: argparse.Namespace) -> int:
    """Dispatch an hft subcommand; invalid input exits 2 with a short message."""
    try:
        return _HANDLERS[args.hft_command](args)
    except OSError as exc:
        return _fail(_file_error(exc))
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return _fail(f"invalid hft input: {exc}")


def _run(args: argparse.Namespace) -> int:
    from vietquant.app.endpoints import run_hft_config
    from vietquant.hft.config import _TOP, _only

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    _only(config, _TOP, "config")
    result, asset = run_hft_config(config)
    payload = result.to_dict()
    if args.html is not None:
        from vietquant.viz import hft_payload, write_dashboard

        write_dashboard(
            hft_payload(result, asset, title=f"HFT backtest \u00b7 {args.config.name}"), args.html
        )
    if args.out:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    for key, value in payload["stats"].items():
        print(f"{key}: {value}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    from decimal import Decimal

    from vietquant.hft.asset import HftAsset
    from vietquant.hft.data import load_csv
    from vietquant.hft.events import validate_event_order

    asset = HftAsset(tick_size=Decimal(args.tick_size), lot_size=Decimal(args.lot_size))
    report = validate_event_order(load_csv(args.tape, asset))
    for name in report.__dataclass_fields__:
        print(f"{name}: {getattr(report, name)}")
    print(f"ok: {report.ok}")
    return 0 if report.ok else 1


def _synth(args: argparse.Namespace) -> int:
    from decimal import Decimal

    from vietquant.hft.asset import HftAsset
    from vietquant.hft.data import save_csv, synthetic_events

    asset = HftAsset(tick_size=Decimal(args.tick_size), lot_size=Decimal(args.lot_size))
    asset, events = synthetic_events(
        asset=asset,
        seed=args.seed,
        duration_s=args.duration_s,
        initial_price=args.initial_price,
        feed_latency_ns=args.feed_latency_ns,
    )
    save_csv(events, args.out, asset)
    print(f"wrote {len(events)} events to {args.out}")
    return 0


def _study(args: argparse.Namespace) -> int:
    from vietquant.cli.hft_study import run_study

    return run_study(args)


def _fees(args: argparse.Namespace) -> int:
    from vietquant.cli.hft_fees import run_fees

    return run_fees(args)


def _calib(args: argparse.Namespace) -> int:
    from vietquant.cli.hft_calib import HANDLERS

    return HANDLERS[args.hft_command](args)


_HANDLERS = {
    "run": _run,
    "validate": _validate,
    "synth": _synth,
    "study": _study,
    "fees": _fees,
    "calibrate": _calib,
    "divergence": _calib,
}
