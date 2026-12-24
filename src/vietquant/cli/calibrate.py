"""``vietquant calibrate impact``: fit impact-model coefficients from a run's fills and bars."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any


def add_calibrate_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``calibrate`` and its subcommands on the top-level parser."""
    calibrate = commands.add_parser(
        "calibrate", help="fit execution-model coefficients from a run's own fills"
    )
    actions = calibrate.add_subparsers(dest="calibrate_command", required=True)
    impact = actions.add_parser(
        "impact", help="least-squares fit of sqrt-impact or Almgren-Chriss coefficients"
    )
    impact.add_argument(
        "--fills",
        type=Path,
        required=True,
        help="fills CSV (the run's fills table) or JSON (a list, or {'fills': [...]})",
    )
    impact.add_argument(
        "--bars",
        type=Path,
        required=True,
        help="bars CSV: symbol,timestamp,open,high,low,close,volume",
    )
    impact.add_argument("--model", choices=("sqrt_impact", "almgren_chriss"), default="sqrt_impact")
    impact.add_argument(
        "--reference",
        choices=("open", "prev_close"),
        default="open",
        help="price the slippage is measured from (default: the fill bar's open)",
    )
    impact.add_argument("--include-maker", action="store_true", help="also use maker fills")
    impact.add_argument(
        "--shares-out", type=float, help="shares outstanding (Almgren-Chriss turnover factor)"
    )
    impact.add_argument("--json", action="store_true", help="print the fit as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _read_fills(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        rows = data.get("fills") if isinstance(data, dict) else data
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise ValueError("fills JSON must be a list of objects or {'fills': [...]}")
        return rows
    return list(csv.DictReader(io.StringIO(text)))


def run_calibrate(args: argparse.Namespace) -> int:
    """Run the calibration; invalid input exits 2 with a short message."""
    from vietquant.backtest.calibrate import calibrate_impact
    from vietquant.data.bars import load_bars_csv

    try:
        fills = _read_fills(args.fills)
        with args.bars.open(encoding="utf-8-sig", newline="") as stream:
            bars = load_bars_csv(stream)
        fit = calibrate_impact(
            fills,
            bars,
            model=args.model,
            reference=args.reference,
            taker_only=not args.include_maker,
            shares_out=args.shares_out,
        )
    except OSError:
        return _fail("unable to read the fills or bars file")
    except (ValueError, KeyError, TypeError, UnicodeError) as exc:
        return _fail(f"invalid calibration input: {exc}")
    if args.json:
        print(json.dumps(fit.to_dict(), indent=2, sort_keys=True))
        return 0
    print(f"model: {fit.model}  fills used: {fit.n}  skipped: {fit.skipped}")
    for name, value in fit.params.items():
        err = fit.stderr.get(name)
        print(f"  {name} = {value:.6g}" + (f" (se {err:.3g})" if err is not None else ""))
    print(f"  r2 = {fit.r2:.4f}  rmse = {fit.rmse:.3g}")
    print("slippage config:", json.dumps(fit.slippage_config(), sort_keys=True))
    return 0
