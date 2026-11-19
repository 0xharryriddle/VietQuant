"""``vietquant data …``: inspect, convert, resample and query bars; export backtest tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def add_data_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``data`` and its subcommands on the top-level parser."""
    data = commands.add_parser(
        "data", help="inspect, convert, resample and query bar data (CSV, Parquet, DuckDB)"
    )
    actions = data.add_subparsers(dest="data_command", required=True)

    inspect = actions.add_parser(
        "inspect", help="audit a bars file; exit 1 when error-severity issues are found"
    )
    inspect.add_argument("file", type=Path, help="CSV or Parquet file of bars")
    inspect.add_argument("--frequency", help="expected bar interval, e.g. 1d, 5min, 1h")
    inspect.add_argument("--json", action="store_true", help="print the full report as JSON")
    inspect.add_argument("--html", type=Path, help="write a self-contained data-quality dashboard")

    convert = actions.add_parser("convert", help="convert bars between CSV and Parquet")
    convert.add_argument("input", type=Path)
    convert.add_argument("output", type=Path)

    resample = actions.add_parser("resample", help="aggregate bars to a coarser interval")
    resample.add_argument("input", type=Path)
    resample.add_argument("output", type=Path)
    resample.add_argument("--rule", required=True, help="interval: 5min, 1h, 1d, 1w, 1mo, ...")

    query = actions.add_parser("query", help="run one DuckDB SELECT; print CSV or write a file")
    query.add_argument("sql", help="a single SELECT, e.g. \"SELECT * FROM 'bars.parquet'\"")
    query.add_argument("--database", type=Path, help="DuckDB file to open read-only")
    query.add_argument("--out", type=Path, help="write .csv or .parquet instead of printing")

    export = actions.add_parser(
        "export-backtest", help="run a lab backtest config and write every result table"
    )
    export.add_argument("config", type=Path)
    export.add_argument("--out", type=Path, required=True, help="output directory")
    export.add_argument("--format", choices=("csv", "parquet"), default="csv")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_data(args: argparse.Namespace) -> int:
    """Dispatch a data subcommand; invalid input exits 2 with a short message."""
    from vietquant import lab
    from vietquant.data.frames import DataError

    try:
        handler = _HANDLERS[args.data_command]
        return handler(args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pandas", "polars", "pyarrow", "duckdb"}:
            return _fail("this command needs optional packages: install vietquant[data]")
        raise
    except OSError:
        return _fail("unable to read or write a local file")
    except (DataError, lab.LabConfigError) as exc:
        return _fail(str(exc))
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return _fail("invalid data input")
    except Exception as exc:  # DuckDB / Arrow errors carry no common base class
        if type(exc).__module__.split(".")[0] in {"duckdb", "pyarrow", "_duckdb"}:
            return _fail("invalid data input or query")
        raise


def _inspect(args: argparse.Namespace) -> int:
    from vietquant.data.frames import DataError, market_data_from_frame
    from vietquant.data.inspect import inspect_bars
    from vietquant.data.io import read_table

    table = read_table(args.file)
    report = inspect_bars(table, frequency=args.frequency)
    if args.html is not None:
        from vietquant.lab import dataset_payload
        from vietquant.viz import write_dashboard

        try:
            bars = market_data_from_frame(table)
        except DataError:
            bars = None  # raw rows are too broken to chart; the issue tables still render
        write_dashboard(dataset_payload(report, bars, title=args.file.name), args.html)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=True, allow_nan=False))
    else:
        _print_report(report)
    return 0 if report.ok else 1


def _print_report(report: Any) -> None:
    s = report.summary
    print(
        f"{s['rows']} rows, {len(s['symbols'])} symbols, {s['start']} .. {s['end']}, "
        f"frequency {s['frequency'] or 'unknown'}, score {s['score']:g}/100"
    )
    found = {kind: n for kind, n in s["issues"].items() if n}
    print("issues: " + (", ".join(f"{k}={n}" for k, n in found.items()) or "none"))
    for row in report.symbols.rows():
        print(
            f"  {row['symbol']:<12} rows={row['rows']} coverage={row['coverage']:.3f} "
            f"missing={row['missing']} duplicates={row['duplicates']} "
            f"invalid={row['invalid_ohlc']} outliers={row['outliers']} stale={row['stale']}"
        )


def _convert(args: argparse.Namespace) -> int:
    from vietquant.data.io import read_bars, write_bars

    write_bars(read_bars(args.input), args.output)
    return 0


def _resample(args: argparse.Namespace) -> int:
    from vietquant.data.io import read_bars, resample_bars, write_bars

    write_bars(resample_bars(read_bars(args.input), args.rule), args.output)
    return 0


def _query(args: argparse.Namespace) -> int:
    from vietquant.data.io import _format_of, query_table

    table = query_table(args.sql, database=args.database)
    if args.out is None:
        sys.stdout.write(table.to_csv() or "")
    elif _format_of(args.out, None) == "parquet":
        table.to_parquet(args.out)
    else:
        table.to_csv(args.out)
    return 0


def _export_backtest(args: argparse.Namespace) -> int:
    from vietquant import lab
    from vietquant.cli.lab import _read_config

    config = _read_config(args.config)
    run = lab.run_backtest_config(config, base_dir=args.config.parent)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, table in run.tables().items():
        path = args.out / f"{name}.{args.format}"
        if args.format == "parquet":
            table.to_parquet(path)
        else:
            table.to_csv(path)
        files[name] = {"path": str(path), "rows": len(table)}
    print(json.dumps({"files": files}, sort_keys=True))
    return 0


_HANDLERS = {
    "inspect": _inspect,
    "convert": _convert,
    "resample": _resample,
    "query": _query,
    "export-backtest": _export_backtest,
}
