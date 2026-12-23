"""``vietquant lake …``: inspect, fill, query, compact and export the local data lake."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from vietquant.distribution import extra_install_command


def add_lake_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``lake`` and its subcommands on the top-level parser."""
    lake = commands.add_parser(
        "lake", help="local Parquet data lake: info, ingest, declare-closed, query, compact, export"
    )
    actions = lake.add_subparsers(dest="lake_command", required=True)

    def common(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--root",
            type=Path,
            help="lake directory (default $VIETQUANT_LAKE or ~/.vietquant/lake)",
        )

    info = actions.add_parser("info", help="list what the lake holds")
    common(info)
    info.add_argument("--hashes", action="store_true", help="add per-series content hashes")
    info.add_argument("--coverage", action="store_true", help="show fetched ranges instead")
    info.add_argument("--json", action="store_true")

    ingest = actions.add_parser("ingest", help="fetch missing bars from a provider")
    common(ingest)
    ingest.add_argument("provider", help="registry name, see `vietquant providers`")
    ingest.add_argument("--symbols", nargs="+", required=True, help="SYMBOL or VENUE:SYMBOL")
    ingest.add_argument("--interval", default="1d")
    ingest.add_argument("--start", required=True, help="ISO date or datetime (UTC if no offset)")
    ingest.add_argument("--end", help="ISO date (whole day included) or datetime; default now")
    ingest.add_argument("--venue", help="venue for bare symbols (default: provider name)")
    ingest.add_argument("--strict", action="store_true", help="store nothing on quality errors")
    ingest.add_argument("--refetch", action="store_true", help="ignore the coverage log")
    ingest.add_argument(
        "--refresh-before",
        metavar="T",
        help="ask again for recorded ranges first fetched before T (ISO date or datetime)",
    )
    ingest.add_argument(
        "--calendar",
        metavar="MARKET",
        help="trading calendar of the symbols, e.g. vn.hose: empty answers on weekends, "
        "holidays and lunch breaks are recorded closed and missing sessions are counted",
    )
    ingest.add_argument(
        "--partial-last-bar",
        choices=("raise", "warn", "drop", "allow"),
        default="warn",
        help="last bar fetched before its session closed: warn (default, store and leave the "
        "range uncovered), drop, raise or allow",
    )
    ingest.add_argument("--json", action="store_true")

    closed = actions.add_parser(
        "declare-closed",
        help="record a range as closed for a stated reason (a suspension, a delisting)",
    )
    common(closed)
    closed.add_argument("--symbols", nargs="+", required=True, help="SYMBOL or VENUE:SYMBOL")
    closed.add_argument("--interval", default="1d")
    closed.add_argument("--start", required=True, help="ISO date or datetime (UTC if no offset)")
    closed.add_argument("--end", required=True, help="ISO date (whole day included) or datetime")
    closed.add_argument("--venue", help="venue for bare symbols")
    closed.add_argument(
        "--basis", required=True, help="why no bar can exist, e.g. an exchange notice number"
    )

    query = actions.add_parser("query", help="run DuckDB SQL over the views bars, trades, ...")
    common(query)
    query.add_argument("sql")
    query.add_argument("--format", choices=("text", "csv", "json"), default="text")

    compact = actions.add_parser("compact", help="merge small files, verifying content hashes")
    common(compact)
    compact.add_argument("--kind", help="only this kind, e.g. trades")
    compact.add_argument("--min-files", type=int, default=2)
    compact.add_argument("--json", action="store_true")

    export = actions.add_parser("export", help="write a query or a bar selection to a file")
    common(export)
    export.add_argument("out", type=Path, help="target file (.csv or .parquet)")
    export.add_argument("--sql", help="export this query's result")
    export.add_argument("--interval", help="bars: interval to export")
    export.add_argument("--symbols", nargs="+", help="bars: SYMBOL or VENUE:SYMBOL")
    export.add_argument("--venue", help="bars: venue for bare symbols")
    export.add_argument("--start")
    export.add_argument("--end")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_lake(args: argparse.Namespace) -> int:
    """Dispatch a lake subcommand; invalid input exits 2 with a short message."""
    from vietquant.adapters.base import AdapterError
    from vietquant.lake import LakeError

    try:
        return _HANDLERS[args.lake_command](args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pyarrow", "duckdb"}:
            return _fail(f"the data lake needs optional packages: {extra_install_command('data')}")
        raise
    except (LakeError, AdapterError, ValueError) as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(f"file system error: {exc.strerror or exc}")


def _lake(args: argparse.Namespace) -> Any:
    from vietquant.lake import Lake

    return Lake(args.root)


def _instant(text: str, *, end_of_day: bool = False) -> datetime:
    """Parse an ISO date or datetime; naive values are UTC; a bare end date spans the day."""
    try:
        if len(text) <= 10:
            day = date.fromisoformat(text)
            moment = datetime.combine(day, time.min, UTC)
            return moment + timedelta(days=1, microseconds=-1) if end_of_day else moment
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"cannot parse {text!r} as an ISO date or datetime") from None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment


def _text(table: Any, limit: int = 200) -> str:
    columns = list(table.columns)
    shown = list(table.rows())[:limit]
    cells = [[_cell(row[c]) for c in columns] for row in shown]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) for r in cells]
    if len(table) > limit:
        lines.append(f"... {len(table) - limit} more rows")
    return "\n".join(line.rstrip() for line in lines)


def _cell(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    return "" if value is None else str(value)


def _json_rows(table: Any) -> list[dict[str, object]]:
    return [
        {k: _cell(v) if isinstance(v, datetime) else v for k, v in r.items()} for r in table.rows()
    ]


def _info(args: argparse.Namespace) -> int:
    lake = _lake(args)
    table = lake.coverage() if args.coverage else lake.catalog(hashes=args.hashes)
    if args.json:
        payload = {"info": lake.info(), "rows": _json_rows(table)}
        print(json.dumps(payload, sort_keys=True, allow_nan=False))
        return 0
    info = lake.info()
    print(f"lake: {info['root']}" + ("" if info["exists"] else "  (does not exist yet)"))
    print(
        f"series: {info['series']}  files: {info['files']}  rows: {info['rows']}  "
        f"bytes: {info['bytes']}"
    )
    if len(table):
        print(_text(table))
    return 0


def _ingest(args: argparse.Namespace) -> int:
    from vietquant.adapters import get_provider
    from vietquant.lake import ingest_bars

    lake = _lake(args)
    start = _instant(args.start)
    end = _instant(args.end, end_of_day=True) if args.end else datetime.now(UTC)
    refresh = _instant(args.refresh_before) if args.refresh_before else None
    provider = get_provider(args.provider)
    try:
        report = ingest_bars(
            provider,
            args.symbols,
            args.interval,
            start,
            end,
            lake,
            venue=args.venue,
            strict=args.strict,
            refetch=args.refetch,
            partial_last_bar=args.partial_last_bar,
            calendar=args.calendar,
            refresh_before=refresh,
        )
    finally:
        asyncio.run(provider.close())
    if args.json:
        print(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False))
    else:
        for s in report.symbols:
            quality = (
                f"  quality {s.quality['score']}" + ("" if s.quality["ok"] else " (errors)")
                if s.quality
                else ""
            )
            extra = "".join(
                f"  {label} {n}"
                for label, n in (
                    ("changed", s.changed_rows),
                    ("missing sessions", s.missing_sessions),
                    ("conflicting sessions", s.conflicting_sessions),
                    ("readjusted", s.readjusted_rows),
                )
                if n
            )
            note = f"  {s.error}" if s.error else ""
            print(
                f"{s.instrument:<24} {s.status:<10} fetched {s.fetched_rows:>8} "
                f"added {s.added_rows:>8}  coverage {s.coverage}{extra}{quality}{note}"
            )
            for a, b in s.uncovered:
                print(f"  uncovered {_cell(a)} .. {_cell(b)} (asked again on the next run)")
        print(f"rows added: {report.rows_added}")
    return 0 if report.ok else 1


def _declare_closed(args: argparse.Namespace) -> int:
    from vietquant.lake.ingest import declare_closed

    recorded = declare_closed(
        _lake(args),
        args.symbols,
        args.interval,
        _instant(args.start),
        _instant(args.end, end_of_day=True),
        basis=args.basis,
        venue=args.venue,
    )
    print(f"recorded {len(recorded)} closed range(s): {', '.join(recorded)}")
    return 0


def _query(args: argparse.Namespace) -> int:
    table = _lake(args).query(args.sql)
    if args.format == "csv":
        sys.stdout.write(table.to_csv() or "")
    elif args.format == "json":
        print(json.dumps(_json_rows(table), allow_nan=False, default=str))
    else:
        print(_text(table))
    return 0


def _compact(args: argparse.Namespace) -> int:
    result = _lake(args).compact(args.kind, min_files=args.min_files)
    payload = {
        "partitions": result.partitions,
        "files_before": result.files_before,
        "files_after": result.files_after,
        "rows": result.rows,
        "duplicates_removed": result.duplicates_removed,
    }
    print(
        json.dumps(payload, sort_keys=True)
        if args.json
        else "compacted {partitions} partitions: {files_before} -> {files_after} files, "
        "{rows} rows, {duplicates_removed} duplicates removed".format(**payload)
    )
    return 0


def _export(args: argparse.Namespace) -> int:
    lake = _lake(args)
    suffix = args.out.suffix.lower()
    if suffix not in (".csv", ".parquet"):
        raise ValueError("out must end in .csv or .parquet")
    if args.sql:
        if args.interval or args.symbols:
            raise ValueError("use either --sql or --interval/--symbols, not both")
        table = lake.query(args.sql)
    else:
        if not args.interval or not args.symbols:
            raise ValueError("give --sql, or --interval and --symbols to export bars")
        table = lake.read_bars(
            args.symbols,
            args.interval,
            venue=args.venue,
            start=_instant(args.start) if args.start else None,
            end=_instant(args.end, end_of_day=True) if args.end else None,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        table.to_csv(args.out)
    else:
        table.to_parquet(args.out)
    print(f"wrote {len(table)} rows to {args.out}")
    return 0


_HANDLERS = {
    "info": _info,
    "ingest": _ingest,
    "declare-closed": _declare_closed,
    "query": _query,
    "compact": _compact,
    "export": _export,
}
