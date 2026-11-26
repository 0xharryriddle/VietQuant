"""``vietquant providers`` and ``vietquant markets``: list adapters and venue profiles."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Any


def add_catalog_parsers(commands: argparse._SubParsersAction) -> None:
    """Register ``providers`` and ``markets`` on the top-level parser."""
    providers = commands.add_parser(
        "providers", help="list data and broker providers, or describe one"
    )
    providers.add_argument("name", nargs="?", help="provider name for full details")
    providers.add_argument("--json", action="store_true", help="print JSON")
    markets = commands.add_parser("markets", help="list market profiles, or describe one")
    markets.add_argument("id", nargs="?", help="market id (for example vn.hose) for full rules")
    markets.add_argument(
        "--html", help="with ID: write the market dashboard (calendar, sessions, ticks, band)"
    )
    markets.add_argument("--year", type=int, help="calendar year for --html (default: this year)")
    markets.add_argument("--reference", help="reference price for the --html price band")
    markets.add_argument("--json", action="store_true", help="print JSON")
    markets.add_argument(
        "--history", action="store_true", help="with ID: every dated rule version and its sources"
    )
    markets.add_argument("--on", help="with ID: the rules in force on this date (YYYY-MM-DD)")


def run_catalog(args: argparse.Namespace) -> int:
    try:
        if args.command == "providers":
            return _providers(args)
        return _markets(args)
    except (KeyError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"vietquant: error: {message}", file=sys.stderr)
        return 2


def _providers(args: argparse.Namespace) -> int:
    from vietquant.adapters import list_providers, provider_info

    if args.name:
        info = dataclasses.asdict(provider_info(args.name))
        if args.json:
            print(json.dumps(info, indent=2, sort_keys=True))
        else:
            for key, value in info.items():
                if isinstance(value, (list, tuple)):
                    value = ", ".join(value) or "-"
                print(f"{key:<14} {value if value not in ('', None) else '-'}")
        return 0
    rows = [dataclasses.asdict(provider_info(name)) for name in list_providers()]
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    header = ("name", "markets", "data", "stream", "trading", "key", "verified")
    table = [
        (
            row["name"],
            ",".join(row["markets"]) or "-",
            _yes(row["data"]),
            _yes(row["streaming"]),
            "paper" if row["paper_trading"] else _yes(row["trading"]),
            _yes(row["requires_key"]),
            (row["verified"][:10] if row["verified"][:4].isdigit() else "-"),
        )
        for row in rows
    ]
    _print_table(header, table)
    return 0


def _markets(args: argparse.Namespace) -> int:
    from vietquant.markets import get_market, get_rulebook, list_markets

    if args.html and not args.id:
        raise ValueError("--html needs a market id")
    if (args.history or args.on) and not args.id:
        raise ValueError("--history and --on need a market id")
    if args.id and args.history:
        versions = get_rulebook(args.id).describe()
        if args.json:
            print(json.dumps(versions, indent=2, sort_keys=True))
            return 0
        for version in versions:
            print(f"{version['effective']}  {version['summary']}")
            for source in version["sources"]:
                print(f"            {source}")
        return 0
    if args.id:
        if args.on:
            import datetime

            day = datetime.date.fromisoformat(args.on)
            description = get_rulebook(args.id).at(day).rules.describe()
        else:
            description = get_market(args.id).describe()
        if args.html:
            import datetime

            from vietquant.viz import market_payload, write_dashboard

            year = args.year or datetime.date.today().year
            payload = market_payload(args.id, year, reference=args.reference)
            write_dashboard(payload, args.html)
            print(f"dashboard: {args.html}")
            return 0
        if args.json:
            print(json.dumps(description, indent=2, sort_keys=True))
        else:
            for key, value in description.items():
                print(f"{key:<17} {_text(value)}")
        return 0
    rows = [get_market(market_id).describe() for market_id in list_markets()]
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    header = ("id", "name", "currency", "timezone", "band", "lot", "settlement")
    table = [
        (
            row["id"],
            row["name"],
            row["currency"],
            row["timezone"],
            row["band_pct"] or "-",
            row["lot_size"],
            f"T+{row['settlement_days']}",
        )
        for row in rows
    ]
    _print_table(header, table)
    return 0


def _yes(flag: bool) -> str:
    return "yes" if flag else "-"


def _text(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return "-" if value in (None, "") else str(value)


def _print_table(header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> None:
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows, strict=True)]
    for row in (header, *rows):
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths, strict=True)))
