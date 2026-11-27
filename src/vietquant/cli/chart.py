"""``vietquant chart …``: render a PNG or SVG chart from a CSV, a macro store, a lab payload
or an inline-data JSON spec.

    vietquant chart csv prices.csv --x date --y close,volume --kind line --out close.png
    vietquant chart macro fred:UNRATE --store m.sqlite --as-of 2024-06-01 --out unrate.png
    vietquant chart run payload.json --name drawdown --out drawdown.svg
    vietquant chart data spec.json --kind bar --out bars.png         (``-`` reads stdin)

``run`` draws a ``kind = "backtest"`` dashboard payload, as written by
``vietquant lab backtest CONFIG --payload payload.json``.  ``--out`` is required (``.png`` or
``.svg``); the command prints the written path and a text description of the chart.  Bad input
exits with 2 and a one-line message on stderr.
"""

from __future__ import annotations

import argparse
import csv
import io
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietquant.cli.common import _MAX_CLI_INPUT_CHARS

_CSV_KINDS = ("line", "area", "bar", "scatter", "histogram")
_RUN_NAMES = ("equity", "drawdown", "returns", "monthly", "exposure", "trades")


class ChartInputError(ValueError):
    """Bad user input; the message is shown as is."""


def _look_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True, help="output file, .png or .svg")
    parser.add_argument("--scale", type=float, default=2.0, help="PNG pixel ratio, 1 to 3")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--title", help="replace the chart title")
    parser.add_argument("--theme", choices=("light", "dark"), default="light")


def add_chart_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``chart`` and its subcommands on the top-level parser."""
    chart = commands.add_parser(
        "chart", help="render PNG/SVG charts from CSV, macro series, lab payloads or JSON data"
    )
    actions = chart.add_subparsers(dest="chart_command", required=True)

    p = actions.add_parser("csv", help="chart columns of a CSV file (header row required)")
    p.add_argument("file", type=Path, metavar="FILE")
    p.add_argument("--x", help="x column (dates as ISO text or numbers; categories for bar)")
    p.add_argument("--y", required=True, help="y column, or several separated by commas")
    p.add_argument("--kind", choices=_CSV_KINDS, default="line")
    _look_options(p)

    p = actions.add_parser("macro", help="chart a series of the point-in-time macro store")
    p.add_argument("series", metavar="SERIES", help="provider:code, e.g. fred:UNRATE")
    p.add_argument("--store", type=Path, help="SQLite store (default $VIETQUANT_MACRO or ~/...)")
    p.add_argument("--as-of", help="what was known then: ISO date or time (default: now)")
    p.add_argument("--start", help="first period, e.g. 2015 or 2015-Q1")
    p.add_argument("--end", help="last period")
    _look_options(p)

    p = actions.add_parser("run", help="chart a lab backtest payload (lab backtest --payload)")
    p.add_argument("file", type=Path, metavar="PAYLOAD_JSON")
    p.add_argument("--name", choices=_RUN_NAMES, default="equity")
    _look_options(p)

    p = actions.add_parser("data", help="chart a JSON data spec (the MCP chart tool's data)")
    p.add_argument("file", metavar="FILE", help="JSON file, or - for stdin")
    p.add_argument(
        "--kind",
        choices=("line", "area", "bar", "histogram", "scatter", "heatmap"),
        help='chart kind (or put {"kind": ..., "data": {...}} in the file)',
    )
    _look_options(p)


# --------------------------------------------------------------------------- inputs


def _read_text(source: Path | None) -> str:
    if source is None:
        text = sys.stdin.read(_MAX_CLI_INPUT_CHARS + 1)
    else:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            text = handle.read(_MAX_CLI_INPUT_CHARS + 1)
    if len(text) > _MAX_CLI_INPUT_CHARS:
        raise ChartInputError("input exceeds the local size limit")
    return text


def _read_json(source: Path | None) -> Any:
    from vietquant.core.jsonio import _load_strict_json

    try:
        return _load_strict_json(_read_text(source))
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, ChartInputError):
            raise
        raise ChartInputError(f"input is not valid JSON: {exc}") from None


def _cell(text: str) -> float | None:
    if text.strip() == "":
        return None
    try:
        return float(text)
    except ValueError:
        raise ChartInputError(f"{text!r} is not a number") from None


def _csv_spec(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    from vietquant.viz.agent_charts import MAX_POINTS

    rows = list(csv.reader(io.StringIO(_read_text(args.file), newline="")))
    if len(rows) < 2:
        raise ChartInputError("the CSV needs a header row and at least one data row")
    header = [h.strip() for h in rows[0]]
    body = [r for r in rows[1:] if any(c.strip() for c in r)]

    def column(name: str) -> list[str]:
        if name not in header:
            raise ChartInputError(f"column {name!r} not found; the header has {header}")
        at = header.index(name)
        if any(len(r) <= at for r in body):
            raise ChartInputError(f"column {name!r} is missing in some rows")
        return [r[at].strip() for r in body]

    names = [n.strip() for n in args.y.split(",") if n.strip()]
    if not names:
        raise ChartInputError("--y needs at least one column")
    if len(body) * len(names) > MAX_POINTS:
        raise ChartInputError(
            f"{len(body) * len(names):,} points exceed the limit of {MAX_POINTS:,}; "
            "sample or aggregate the file first"
        )
    ys = {name: [_cell(v) for v in column(name)] for name in names}
    kind = args.kind
    if kind == "histogram":
        values = [v for v in ys[names[0]] if v is not None]
        return kind, {"values": values, "x_label": names[0]}
    if kind == "scatter":
        if args.x is None or len(names) != 1:
            raise ChartInputError("scatter needs --x and exactly one --y column")
        xs = [_cell(v) for v in column(args.x)]
        pairs = [(a, b) for a, b in zip(xs, ys[names[0]], strict=True) if None not in (a, b)]
        return kind, {
            "x": [a for a, _ in pairs],
            "y": [b for _, b in pairs],
            "x_label": args.x,
            "y_label": names[0],
        }
    if kind == "bar":
        labels = column(args.x) if args.x else [str(i + 1) for i in range(len(body))]
        return kind, {"categories": labels, "series": ys}
    data: dict[str, Any] = {"series": ys, "y_label": names[0] if len(names) == 1 else ""}
    if args.x is not None:
        raw = column(args.x)
        try:
            data["x"] = [float(v) for v in raw]
        except ValueError:
            data["x"] = raw  # ISO dates; the chart builder checks them
        data["x_label"] = args.x
    return kind, data


def _macro_points(args: argparse.Namespace) -> tuple[dict[str, Any], list[tuple[str, float]]]:
    import os

    from vietquant.cli.macro import _instant
    from vietquant.macro.model import MacroError
    from vietquant.macro.store import MacroStore

    path = args.store or Path(
        os.environ.get("VIETQUANT_MACRO") or Path.home() / ".vietquant" / "macro.sqlite"
    )
    at = _instant(args.as_of) or datetime.now(UTC)
    try:
        with MacroStore.open_readonly(path) as store:
            meta = store.meta(args.series)
            rows = store.asof(args.series, at, start=args.start, end=args.end)
    except (MacroError, sqlite3.Error) as exc:
        raise ChartInputError(str(exc)) from None
    info = {
        "id": meta.id,
        "title": meta.title,
        "unit": meta.unit,
        "frequency": meta.frequency,
    }
    return info, [(r.period_end.isoformat(), float(r.value)) for r in rows]


def _data_spec(args: argparse.Namespace) -> tuple[str, Any]:
    spec = _read_json(None if args.file == "-" else Path(args.file))
    if isinstance(spec, dict) and "kind" in spec and isinstance(spec.get("data"), dict):
        kind, data = spec["kind"], spec["data"]
    else:
        kind, data = None, spec
    kind = args.kind or kind
    if kind is None:
        raise ChartInputError('give --kind, or a file shaped {"kind": ..., "data": {...}}')
    return kind, data


# --------------------------------------------------------------------------- output


def _write(chart: Any, out: Path, scale: float, width: int, height: int) -> Path:
    from vietquant.viz.agent_charts import check_png_budget

    suffix = out.suffix.lower()
    if suffix not in (".png", ".svg"):
        raise ChartInputError("--out must end in .png or .svg")
    if suffix == ".svg":
        return chart.chart.save(out)
    try:
        check_png_budget(width, height, scale)
    except ValueError as exc:
        raise ChartInputError(str(exc)) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(chart.chart.png(scale=scale))
    return out


def run_chart(args: argparse.Namespace) -> int:
    """Run a ``chart`` subcommand; bad input exits 2 with a one-line message."""
    from vietquant.viz import agent_charts

    look = {
        "width": args.width,
        "height": args.height,
        "theme": args.theme,
        "title": args.title,
    }
    try:
        if args.out.suffix.lower() not in (".png", ".svg"):
            raise ChartInputError("--out must end in .png or .svg")
        if args.chart_command == "csv":
            kind, data = _csv_spec(args)
            drawn = agent_charts.data_chart(kind, data, **look)
        elif args.chart_command == "macro":
            meta, points = _macro_points(args)
            drawn = agent_charts.macro_chart(meta, points, as_of=args.as_of, **look)
        elif args.chart_command == "run":
            payload = _read_json(args.file)
            if not isinstance(payload, dict):
                raise ChartInputError("the payload must be a JSON object")
            drawn = agent_charts.payload_chart(payload, args.name, **look)
        else:
            kind, data = _data_spec(args)
            drawn = agent_charts.data_chart(kind, data, **look)
        written = _write(drawn, args.out, args.scale, args.width, args.height)
    except ValueError as exc:  # includes ChartInputError
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(
            f"vietquant: error: cannot read or write a file: {exc.strerror or exc}", file=sys.stderr
        )
        return 2
    print(f"wrote {written}")
    print(drawn.alt)
    return 0
