"""``vietquant data …``: inspect, convert, resample and query bars; export backtest tables."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error
from vietquant.distribution import extra_install_command


def add_data_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``data`` and its subcommands on the top-level parser."""
    data = commands.add_parser(
        "data", help="inspect, convert, resample and query bar data (CSV, Parquet, DuckDB)"
    )
    actions = data.add_subparsers(dest="data_command", required=True)

    inspect = actions.add_parser(
        "inspect",
        help="audit a bars file; exit 1 when error-severity issues (or --fail-on kinds) are found",
    )
    inspect.add_argument("file", type=Path, help="CSV or Parquet file of bars")
    inspect.add_argument("--frequency", help="expected bar interval, e.g. 1d, 5min, 1h")
    _session_flags(inspect, "dates daily bars and sets the sessions intraday bars should fill")
    inspect.add_argument(
        "--fail-on",
        action="append",
        default=[],
        metavar="KIND",
        help="also exit 1 when an issue of this kind is found, e.g. gap (repeatable)",
    )
    inspect.add_argument("--json", action="store_true", help="print the full report as JSON")
    inspect.add_argument("--html", type=Path, help="write a self-contained data-quality dashboard")

    convert = actions.add_parser("convert", help="convert bars between CSV and Parquet")
    convert.add_argument("input", type=Path)
    convert.add_argument("output", type=Path)
    _session_flags(convert, "restamps daily bars at its daily close (with --session)")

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

    catalog = actions.add_parser(
        "catalog",
        help="list every data source VietQuant can read: auth, terms, redistribution, dating",
        description=(
            "One entry per data source: kind, markets, auth, licence and terms URL, whether it "
            "may be redistributed ('check terms' unless the official terms were read), how "
            "values are dated point-in-time, and what VietQuant tests verify."
        ),
    )
    catalog.add_argument("--json", action="store_true", help="print the catalog as JSON")
    catalog.add_argument(
        "--source", metavar="NAME", help="one entry in detail: a name or registry:name"
    )
    catalog.add_argument("--kind", help="only this kind (prices, macro, filings, news, ...)")

    _add_pack_parser(actions)


def _add_pack_parser(actions: argparse._SubParsersAction) -> None:
    pack = actions.add_parser(
        "pack",
        help="describe a dataset by content hash (pack.json): build, verify, show, export",
        description=(
            "A data pack lists files with SHA-256, rows, period, symbols and a licence per "
            "file. It describes data; it never redistributes files whose licence is not "
            "'allowed'."
        ),
    )
    ops = pack.add_subparsers(dest="pack_command", required=True)

    build = ops.add_parser("build", help="describe local bar files, a panel dir or a lake")
    build.add_argument("name", help="pack name")
    build.add_argument("inputs", nargs="+", type=Path, help="files or directories to describe")
    build.add_argument("--out", type=Path, default=Path("pack.json"), help="pack.json (or a dir)")
    build.add_argument("--root", type=Path, help="paths in the pack are relative to this dir")
    build.add_argument("--description", default="")
    build.add_argument("--source", metavar="NAME", help="catalog source: licence defaults from it")
    build.add_argument("--licence", help="licence text for every file")
    build.add_argument(
        "--redistribution",
        choices=("allowed", "not allowed", "check terms"),
        help="default for every file (default: check terms)",
    )
    build.add_argument(
        "--file-redistribution",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="override one file (pack path), e.g. prices/vnm.csv='not allowed'; a value looser "
        "than the evidence needs --file-licence PATH=TEXT or --licence",
    )
    build.add_argument(
        "--file-licence",
        action="append",
        default=[],
        metavar="PATH=TEXT",
        help="licence text of one file (pack path): the basis of its redistribution value",
    )
    build.add_argument(
        "--derived-from",
        action="append",
        default=[],
        metavar="PATH=INPUT",
        help="PATH was computed from the packed file INPUT (repeatable): it inherits the "
        "strictest redistribution of its inputs",
    )
    build.add_argument(
        "--note", action="append", default=[], help="point-in-time note (repeatable)"
    )

    verify = ops.add_parser("verify", help="re-hash a local copy; exit 1 on mismatch or missing")
    verify.add_argument("pack", type=Path, help="pack.json or its directory")
    verify.add_argument("--root", type=Path, help="where the files live (default: pack dir)")
    verify.add_argument(
        "--allow-missing", action="store_true", help="files that are absent do not fail"
    )
    verify.add_argument("--json", action="store_true")

    show = ops.add_parser("show", help="print a pack's files, hashes, licences and notes")
    show.add_argument("pack", type=Path)
    show.add_argument("--json", action="store_true")

    export = ops.add_parser("export", help="copy only files whose licence allows redistribution")
    export.add_argument("pack", type=Path)
    export.add_argument("--out", type=Path, required=True, help="destination directory")
    export.add_argument("--root", type=Path, help="where the files live (default: pack dir)")
    export.add_argument(
        "--skip-restricted",
        action="store_true",
        help="leave out files that may not be redistributed instead of refusing",
    )
    export.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be copied or left out, and why; write nothing",
    )


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_data(args: argparse.Namespace) -> int:
    """Dispatch a data subcommand; invalid input exits 2 with a short message."""
    from vietquant import lab
    from vietquant.data.catalog import CatalogError
    from vietquant.data.frames import DataError
    from vietquant.data.pack import PackError

    try:
        handler = _HANDLERS[args.data_command]
        return handler(args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pandas", "polars", "pyarrow", "duckdb"}:
            return _fail(f"this command needs optional packages: {extra_install_command('data')}")
        raise
    except OSError as exc:
        return _fail(_file_error(exc))
    except (DataError, PackError, CatalogError, lab.LabConfigError) as exc:
        return _fail(str(exc))
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return _fail("invalid data input")
    except Exception as exc:  # DuckDB / Arrow errors carry no common base class
        if type(exc).__module__.split(".")[0] in {"duckdb", "pyarrow", "_duckdb"}:
            return _fail("invalid data input or query")
        raise


def _inspect(args: argparse.Namespace) -> int:
    from vietquant.data.frames import DataError, market_data_from_frame
    from vietquant.data.inspect import KINDS, inspect_bars
    from vietquant.data.io import read_table

    unknown = [k for k in args.fail_on if k not in KINDS]
    if unknown:
        return _fail(
            f"--fail-on: unknown issue kind {unknown[0]!r}; choose from {', '.join(KINDS)}"
        )
    table = read_table(args.file)
    report = inspect_bars(
        table, frequency=args.frequency, market=args.market, session=args.session, tz=args.tz
    )
    if args.html is not None:
        from vietquant.lab import dataset_payload
        from vietquant.viz import write_dashboard

        try:
            bars = market_data_from_frame(table, tz=args.tz)
        except DataError:
            bars = None  # raw rows are too broken to chart; the issue tables still render
        write_dashboard(dataset_payload(report, bars, title=args.file.name), args.html)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=True, allow_nan=False))
    else:
        _print_report(report)
    failing = {k: report.summary["issues"][k] for k in args.fail_on if report.summary["issues"][k]}
    for kind, n in failing.items():
        print(f"vietquant: failing on {kind}: {n} found (--fail-on)", file=sys.stderr)
    return 0 if report.ok and not failing else 1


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


def _session_flags(parser: argparse.ArgumentParser, market_does: str) -> None:
    """``--market``, ``--session`` and ``--tz``: the names and meaning of the ``data`` config
    keys and of ``market_data_from_frame`` (docs/data.md, "Daily bars and their trading date")."""
    parser.add_argument("--market", help=f"venue id that {market_does}, e.g. vn.hose")
    parser.add_argument(
        "--session",
        choices=("close", "end", "start", "utc_date"),
        help="how the source stamps a daily bar (needs --market)",
    )
    parser.add_argument("--tz", help="time zone of naive timestamps, e.g. Asia/Ho_Chi_Minh")


def _convert(args: argparse.Namespace) -> int:
    from vietquant.data.frames import DataError
    from vietquant.data.io import read_bars, write_bars

    data = read_bars(args.input, tz=args.tz)
    if args.session is not None or args.market is not None:
        from vietquant.data.bars import MarketData
        from vietquant.data.sessions import SessionError, normalize_daily

        if args.session is None or args.market is None:
            raise DataError("--session and --market go together: declare the label and the venue")
        bars = [bar for symbol in data.symbols for bar in data.rows(symbol)]
        try:
            data = MarketData.from_bars(normalize_daily(bars, args.session, args.market))
        except SessionError as exc:
            raise DataError(str(exc)) from None
    write_bars(data, args.output)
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


def _catalog(args: argparse.Namespace) -> int:
    from vietquant.data import catalog

    entries = catalog.find_entries(catalog.build_catalog(), source=args.source, kind=args.kind)
    if args.json:
        sys.stdout.write(catalog.catalog_json(entries))
    elif args.source is not None and len(entries) == 1:
        sys.stdout.write(catalog.render_detail(entries[0]))
    else:
        sys.stdout.write(catalog.render_table(entries))
    return 0


def _pack_command_line(args: argparse.Namespace) -> str:
    import shlex

    parts = ["vietquant", "data", "pack", "build", args.name, *map(str, args.inputs)]
    for flag, value in (
        ("--root", args.root),
        ("--description", args.description or None),
        ("--source", args.source),
        ("--licence", args.licence),
        ("--redistribution", args.redistribution),
    ):
        if value is not None:
            parts += [flag, str(value)]
    for flag, items in (
        ("--file-redistribution", args.file_redistribution),
        ("--file-licence", args.file_licence),
        ("--derived-from", args.derived_from),
        ("--note", args.note),
    ):
        for item in items:
            parts += [flag, item]
    return shlex.join(parts)


_PACK_PATH = re.compile(r"^(?P<path>.+?\.(?:csv|parquet|pq))=(?P<value>.+)$", re.IGNORECASE)


def _path_value(flag: str, item: str) -> tuple[str, str]:
    """Split ``PATH=VALUE`` at the ``=`` that follows the file suffix (lake paths hold ``=``)."""
    match = _PACK_PATH.match(item)
    if match is None:
        from vietquant.data.pack import PackError

        raise PackError(f"{flag} {item!r}: expected PATH=VALUE, PATH a packed .csv/.parquet file")
    return match["path"], match["value"]


def _pack(args: argparse.Namespace) -> int:
    from vietquant.data import pack

    op = args.pack_command
    if op == "build":
        overrides: dict[str, dict[str, str]] = {}
        for flag, key, items in (
            ("--file-redistribution", "redistribution", args.file_redistribution),
            ("--file-licence", "licence", args.file_licence),
        ):
            for item in items:
                path, value = _path_value(flag, item)
                overrides.setdefault(path, {})[key] = value
        derived: dict[str, list[str]] = {}
        for item in args.derived_from:
            path, value = _path_value("--derived-from", item)
            derived.setdefault(path, []).append(value)
        built = pack.build_pack(
            args.name,
            args.inputs,
            root=args.root,
            description=args.description,
            licence=args.licence,
            redistribution=args.redistribution,
            source=args.source,
            overrides=overrides,
            point_in_time=args.note,
            command=_pack_command_line(args),
            derived_from=derived,
        )
        target = pack.write_pack(built, args.out)
        print(f"wrote {target}")
        print(f"pack_sha256 {built.sha256}")
        return 0
    if op == "show":
        loaded = pack.read_pack(args.pack)
        sys.stdout.write(loaded.to_json() if args.json else pack.render_pack(loaded))
        return 0
    if op == "verify":
        report = pack.verify_pack(args.pack, root=args.root, allow_missing=args.allow_missing)
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True))
        elif report.ok:
            ok = sum(1 for c in report.checks if c.status == "ok")
            absent = len(report.checks) - ok
            tail = f", {absent} absent (allowed)" if absent else ""
            print(f"ok: {ok} file(s) match pack {report.pack_sha256[:12]}{tail}")
        else:
            for line in report.describe():
                print(line, file=sys.stderr)
            print(f"verify failed for pack {report.name!r}", file=sys.stderr)
        return 0 if report.ok else 1
    if args.dry_run:
        refused = pack.export_refusals(pack.read_pack(args.pack))
        for path, reason in refused.items():
            print(f"leave out {path}: {reason}")
    copied = pack.export_pack(
        args.pack,
        args.out,
        root=args.root,
        skip_restricted=args.skip_restricted,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        for path in copied:
            print(f"copy {path}")
        print(
            f"dry run: would export {len(copied)} file(s) and pack.json to {args.out}; "
            "nothing was written"
        )
        return 0
    print(f"exported {len(copied)} file(s) and pack.json to {args.out}")
    return 0


_HANDLERS = {
    "catalog": _catalog,
    "pack": _pack,
    "inspect": _inspect,
    "convert": _convert,
    "resample": _resample,
    "query": _query,
    "export-backtest": _export_backtest,
}
