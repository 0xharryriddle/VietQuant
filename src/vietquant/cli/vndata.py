"""``vietquant vndata …``: Vietnam reference and flow tables from SSI / DNSE, snapshots, citations.

    vietquant vndata reference ssi-vn listing HOSE [cw] [--out F]
    vietquant vndata flows dnse-vn foreign_flow ACB 2026-08-03 2026-08-05
    vietquant vndata snapshot ssi-vn index_members VN30 --root lake
    vietquant vndata cite F

Credentials come from the providers' environment variables (see ``vietquant providers ssi-vn``).
Tests replace :func:`make_provider` to inject a fake transport.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error
from vietquant.distribution import extra_install_command

PROVIDERS = ("ssi-vn", "dnse-vn")


def _day(text: str) -> date:
    return date.fromisoformat(text)


def _need(args: list[str], count: int, usage: str) -> list[str]:
    if len(args) < count:
        raise ValueError(f"usage: {usage}")
    return args


# method -> (usage, call(api, positional, options))
_REFERENCE: dict[str, tuple[str, Callable[[Any, list[str], argparse.Namespace], Any]]] = {
    "listing": (
        "listing EXCHANGE [KIND]",
        lambda api, a, o: api.listing(_need(a, 1, "listing EXCHANGE [KIND]")[0], *a[1:2]),
    ),
    "index_members": (
        "index_members INDEX [--on DATE]",
        lambda api, a, o: api.index_members(
            _need(a, 1, "index_members INDEX")[0], _day(o.on) if o.on else None
        ),
    ),
    "industries": ("industries", lambda api, a, o: api.industries()),
    "corporate_events": (
        "corporate_events START END",
        lambda api, a, o: api.corporate_events(
            *map(_day, _need(a, 2, "corporate_events START END")[:2])
        ),
    ),
    "price_limits": (
        "price_limits [--on DATE] [--symbols S ...]",
        lambda api, a, o: api.price_limits(_day(o.on) if o.on else None, o.symbols or a or None),
    ),
    "status": (
        "status SYMBOL [SYMBOL ...]",
        lambda api, a, o: api.status(_need(o.symbols or a, 1, "status SYMBOL ...")),
    ),
    "trading_days": (
        "trading_days START END",
        lambda api, a, o: api.trading_days(*map(_day, _need(a, 2, "trading_days START END")[:2])),
    ),
}


def _ranged(name: str) -> Callable[[Any, list[str], argparse.Namespace], Any]:
    def call(api: Any, a: list[str], o: argparse.Namespace) -> Any:
        _need(a, 3, f"{name} SYMBOL START END")
        return getattr(api, name)(a[0], _day(a[1]), _day(a[2]))

    return call


_FLOWS: dict[str, tuple[str, Callable[[Any, list[str], argparse.Namespace], Any]]] = {
    "foreign_flow": ("foreign_flow SYMBOL START END", _ranged("foreign_flow")),
    "foreign_room": ("foreign_room SYMBOL START END", _ranged("foreign_room")),
    "proprietary_flow": ("proprietary_flow INDEX START END", _ranged("proprietary_flow")),
    "block_trades": ("block_trades SYMBOL START END", _ranged("block_trades")),
    "volume_profile": (
        "volume_profile SYMBOL DATE [--board G1]",
        lambda api, a, o: api.volume_profile(
            _need(a, 2, "volume_profile SYMBOL DATE")[0], _day(a[1]), o.board
        ),
    ),
}
_METHODS = {"reference": _REFERENCE, "flows": _FLOWS}


def add_vndata_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``vndata`` and its subcommands on the top-level parser."""
    vn = commands.add_parser(
        "vndata", help="Vietnam reference and flow tables (SSI, DNSE), snapshots, citations"
    )
    actions = vn.add_subparsers(dest="vndata_command", required=True)

    for kind, methods in _METHODS.items():
        p = actions.add_parser(kind, help=f"fetch a {kind} table: " + ", ".join(methods))
        _fetch_args(p, methods)
        p.add_argument(
            "--out",
            type=Path,
            help="write the table here in --format (or as Parquet for .parquet), plus F.cite.json",
        )
        p.add_argument("--format", choices=("csv", "json"), default="csv")

    snap = actions.add_parser(
        "snapshot", help="fetch a table and store it as a point-in-time snapshot"
    )
    _fetch_args(snap, {**_REFERENCE, **_FLOWS})
    snap.add_argument("--root", type=Path, required=True, help="lake root directory")
    snap.add_argument("--name", help="snapshot name (default: the method)")
    snap.add_argument("--key", help="snapshot key (default: the first argument, else '_')")

    cite = actions.add_parser("cite", help="print the citation stored next to a file or snapshot")
    cite.add_argument("file", type=Path, help="table file written with --out, or a snapshot dir")


def _fetch_args(parser: argparse.ArgumentParser, methods: dict[str, Any]) -> None:
    parser.add_argument("provider", choices=PROVIDERS)
    parser.add_argument("method", choices=sorted(methods))
    parser.add_argument("args", nargs="*", help="method arguments; dates are YYYY-MM-DD")
    parser.add_argument("--on", help="trading day (index_members, price_limits)")
    parser.add_argument("--symbols", nargs="+", help="symbols (price_limits, status)")
    parser.add_argument("--board", default="G1", help="board of volume_profile (default G1)")


def make_provider(name: str) -> Any:
    """The adapter for ``name``; credentials are read when a request is made."""
    from vietquant.adapters import get_provider

    return get_provider(name)


def _fail(message: str, code: int = 2) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return code


def run_vndata(args: argparse.Namespace) -> int:
    """Dispatch a vndata subcommand: usage errors exit 2, provider failures exit 1."""
    from vietquant.adapters.base import AdapterError
    from vietquant.lake.catalog import LakeError

    try:
        return _HANDLERS[args.vndata_command](args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pyarrow", "duckdb"}:
            return _fail(f"this command needs optional packages: {extra_install_command('data')}")
        raise
    except AdapterError as exc:
        return _fail(str(exc), 1)
    except (ValueError, LakeError) as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(_file_error(exc))


def _fetch(args: argparse.Namespace, methods: dict[str, Any]) -> Any:
    if args.method not in methods:
        raise ValueError(f"unknown method {args.method!r}; choose from {sorted(methods)}")
    _, call = methods[args.method]
    return call(make_provider(args.provider), list(args.args), args)


def _citation_dict(table: Any) -> dict[str, Any] | None:
    citation = getattr(table, "citation", None)
    return citation.to_dict() if citation is not None else None


def _json_rows(table: Any) -> str:
    rows = [
        {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
        for row in table.rows()
    ]
    return json.dumps(rows, allow_nan=False)


def _fetch_cmd(args: argparse.Namespace) -> int:
    parquet = args.out is not None and args.out.suffix == ".parquet"
    if parquet and args.format == "json":
        raise ValueError("--format json cannot write a .parquet file; choose another --out name")
    table = _fetch(args, _METHODS[args.vndata_command])
    if args.out is None:
        if args.format == "json":
            print(_json_rows(table))
        else:
            sys.stdout.write(table.to_csv() or "")
        return 0
    if parquet:
        table.to_parquet(args.out)
    elif args.format == "json":
        args.out.write_text(_json_rows(table) + "\n", encoding="utf-8")
    else:
        table.to_csv(args.out)
    meta = _citation_dict(table)
    if meta is not None:
        sidecar = args.out.with_name(args.out.name + ".cite.json")
        sidecar.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    print(f"wrote {len(table)} rows to {args.out}")
    return 0


def _snapshot(args: argparse.Namespace) -> int:
    from vietquant.lake.reference import ReferenceStore

    table = _fetch(args, {**_REFERENCE, **_FLOWS})
    key = args.key or (args.args[0] if args.args else "_")
    folder = ReferenceStore(args.root).write(args.name or args.method, table, key=key)
    print(str(folder))
    return 0


def _cite(args: argparse.Namespace) -> int:
    path: Path = args.file
    sidecar = (
        path / "provenance.json" if path.is_dir() else path.with_name(path.name + ".cite.json")
    )
    if not sidecar.is_file():
        return _fail(f"no citation found next to {path} (expected {sidecar.name})")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    print(json.dumps(meta, indent=2, sort_keys=True))
    parquet = (
        next(iter(sorted(path.glob("part-*.parquet"))), None)
        if path.is_dir()
        else path
        if path.suffix == ".parquet"
        else None
    )
    if parquet is None:
        print("hash: not verifiable (CSV and JSON do not keep column types)", file=sys.stderr)
        return 0
    from vietquant.data.provenance import content_hash
    from vietquant.tables import Table, require

    table = Table.from_frame(require("pyarrow.parquet").read_table(str(parquet)))
    if content_hash(table) != meta.get("content_hash"):
        return _fail("content hash does not match the citation: the file was changed", 1)
    print("hash: match", file=sys.stderr)
    return 0


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "reference": _fetch_cmd,
    "flows": _fetch_cmd,
    "snapshot": _snapshot,
    "cite": _cite,
}
