"""``vietquant filings …``: company filings with their acceptance instants (SEC, EDINET, ESEF).

    vietquant filings sec-facts AAPL --concept revenue [--unit USD] [--duration A|S|Q] [--csv]
    vietquant filings sec-frame Assets USD CY2023Q4I [--limit 20] [--csv]
    vietquant filings edinet 7203 --item NetSales --start 2025-06-01 --end 2025-07-15
    vietquant filings esef 549300CSLHPO6Y1AZN37 --concept Revenue
    vietquant filings to-fundamentals sec AAPL MSFT --field revenue net_income --out f.csv

Every value carries when it became known (``available_at``) and the filing that stated it
(``revision``).  ``to-fundamentals`` writes the CSV that ``load_fundamentals_csv`` reads, so it
joins as of a decision time without lookahead.  Credentials come from the environment
(``SEC_USER_AGENT``, ``EDINET_API_KEY``).  Tests replace :func:`make_provider`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SOURCES = ("sec", "edinet", "esef")


def make_provider(name: str, **options: Any) -> Any:
    """The provider for ``name``; credentials are read from the environment."""
    if name == "sec":
        from vietquant.macro.providers.sec import SecEdgar

        return SecEdgar(**options)
    if name == "edinet":
        from vietquant.macro.providers.edinet import Edinet

        return Edinet(**options)
    if name == "esef":
        from vietquant.macro.providers.esef import Esef

        return Esef(**options)
    raise ValueError(f"unknown filings source {name!r}; choose from {list(SOURCES)}")


def _fail(message: str, code: int = 2) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return code


def _instant(text: str | None) -> datetime | None:
    if text is None:
        return None
    value = datetime.fromisoformat(text)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            "--as-of must be an ISO timestamp with an offset, e.g. 2024-11-02T00:00:00Z"
        )
    return value


def add_filings_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``filings`` and its subcommands on the top-level parser."""
    top = commands.add_parser(
        "filings", help="company filings, point in time: SEC EDGAR, EDINET, ESEF"
    )
    actions = top.add_subparsers(dest="filings_command", required=True)

    def window(p: argparse.ArgumentParser) -> None:
        p.add_argument("--start", help="first period (2024, 2024-Q1, 2024-03, 2024-03-31)")
        p.add_argument("--end", help="last period")
        p.add_argument("--as-of", help="values known at this instant (ISO, with offset)")
        p.add_argument("--csv", action="store_true", help="print CSV instead of a table")

    sec = actions.add_parser("sec-facts", help="one SEC concept of a company (ticker or CIK)")
    sec.add_argument("company", help="ticker or CIK")
    sec.add_argument(
        "--concept",
        default="revenue",
        help="revenue, net_income, operating_income, total_assets, equity, or "
        "[taxonomy/]Concept (default revenue)",
    )
    sec.add_argument("--taxonomy", default="us-gaap")
    sec.add_argument("--unit", default="USD", help="USD, shares, USD-per-shares, ... (default USD)")
    sec.add_argument(
        "--duration", choices=("A", "S", "Q"), default="A", help="span: annual, half, quarter"
    )
    window(sec)

    frame = actions.add_parser("sec-frame", help="one concept for all companies in one period")
    frame.add_argument("concept", help="e.g. Assets")
    frame.add_argument("unit", help="e.g. USD")
    frame.add_argument("period", help="CY2023, CY2023Q4I, or 2023 / 2023-Q4 with --instant")
    frame.add_argument("--taxonomy", default="us-gaap")
    frame.add_argument("--instant", action="store_true", help="balance-sheet (instant) concept")
    frame.add_argument("--limit", type=int, help="print at most this many companies")
    frame.add_argument("--csv", action="store_true")

    edinet = actions.add_parser("edinet", help="annual report items from EDINET (needs a key)")
    edinet.add_argument("company", help="EDINET code (E02144) or securities code (7203)")
    edinet.add_argument(
        "--item",
        default="NetSales",
        help="NetSales, OperatingIncome, NetIncome, TotalAssets or Equity",
    )
    window(edinet)

    esef = actions.add_parser("esef", help="ESEF annual report facts of an EU company (LEI)")
    esef.add_argument("lei", help="20-character LEI")
    esef.add_argument("--concept", default="Revenue", help="Revenue, ProfitLoss, Assets, Equity")
    esef.add_argument("--max-filings", type=int, default=8)
    esef.add_argument("--list", action="store_true", help="list the indexed filings instead")
    window(esef)

    bridge = actions.add_parser(
        "to-fundamentals", help="fetch fields and write a point-in-time fundamentals CSV"
    )
    bridge.add_argument("source", choices=SOURCES)
    bridge.add_argument("companies", nargs="+", help="tickers/CIKs (sec), codes (edinet), LEIs")
    bridge.add_argument(
        "--field",
        nargs="+",
        dest="fields",
        help="revenue operating_income net_income total_assets equity (default: all)",
    )
    bridge.add_argument("--unit", default="USD", help="SEC unit (default USD)")
    bridge.add_argument("--start")
    bridge.add_argument("--end")
    bridge.add_argument("--as-of")
    bridge.add_argument("--max-filings", type=int, default=8, help="esef reports per company")
    bridge.add_argument("--out", type=Path, required=True, help="CSV path (symbol,field,...)")


def run_filings(args: argparse.Namespace) -> int:
    """Dispatch a filings subcommand: usage errors exit 2, provider failures exit 1."""
    from vietquant.adapters.base import AdapterError
    from vietquant.macro.model import MacroError

    try:
        return _HANDLERS[args.filings_command](args)
    except AdapterError as exc:
        return _fail(str(exc), 1)
    except (ValueError, MacroError) as exc:
        return _fail(str(exc))
    except OSError:
        return _fail("unable to write a local file")


def _emit(result: Any, csv_out: bool) -> None:
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if csv_out:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["period", "value", "available_at", "revision", "pit"])
        for p in result.points:
            writer.writerow(
                [p.period, format(p.value, "f"), p.available_at.isoformat(), p.revision, p.pit]
            )
        return
    meta = result.meta
    print(f"# {meta.id}  {meta.title}  [{meta.unit}, frequency {meta.frequency}]")
    for p in result.points:
        known = p.available_at.isoformat()
        print(f"{p.period:<12} {format(p.value, 'f'):>22}  known {known}  {p.revision}")


def _sec_facts(args: argparse.Namespace) -> int:
    from vietquant.adapters.base import AdapterError
    from vietquant.macro.filings import SEC_FIELDS

    provider = make_provider("sec")
    if args.concept in SEC_FIELDS:
        candidates = list(SEC_FIELDS[args.concept])
    elif "/" in args.concept:
        taxonomy, _, concept = args.concept.partition("/")
        candidates = [(taxonomy, concept)]
    else:
        candidates = [(args.taxonomy, args.concept)]
    suffix = "" if args.duration == "A" else f"/{args.duration}"
    result = None
    for taxonomy, concept in candidates:
        code = f"{args.company}/{taxonomy}/{concept}/{args.unit}{suffix}"
        try:
            result = provider.fetch(
                code, start=args.start, end=args.end, vintage=_instant(args.as_of)
            )
        except AdapterError as exc:
            if "HTTP 404" in str(exc) and len(candidates) > 1:
                continue
            raise
        if result.points:
            break
    if result is None:
        return _fail(f"{args.company} reported none of {[c for _, c in candidates]}", 1)
    _emit(result, args.csv)
    return 0


def _sec_frame(args: argparse.Namespace) -> int:
    result = make_provider("sec").frame(
        args.concept,
        args.unit,
        args.period,
        taxonomy=args.taxonomy,
        instant=args.instant,
        limit=args.limit,
    )
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    out = sys.stdout
    if args.csv:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["cik", "entity", "end", "value", "accn", "loc"])
        for r in result.rows:
            writer.writerow(
                [r.cik, r.entity, r.end.isoformat(), format(r.value, "f"), r.accn, r.loc]
            )
    else:
        print(f"# {result.meta.title}  [{result.meta.unit}]  {len(result.rows)} companies")
        for r in result.rows:
            print(f"{r.cik} {r.end.isoformat()} {format(r.value, 'f'):>22}  {r.entity}  {r.accn}")
    return 0


def _edinet(args: argparse.Namespace) -> int:
    result = make_provider("edinet").fetch(
        f"{args.company}/{args.item}",
        start=args.start,
        end=args.end,
        vintage=_instant(args.as_of),
    )
    _emit(result, args.csv)
    return 0


def _esef(args: argparse.Namespace) -> int:
    provider = make_provider("esef", max_filings=args.max_filings)
    if args.list:
        for f in provider.filings(args.lei):
            source = "date_added" if f.from_date_added else "published"
            print(
                f"{f.period_end}  {f.available_at.isoformat()} ({source})  {f.fxo_id}  {f.json_url}"
            )
        return 0
    result = provider.fetch(
        f"{args.lei}/{args.concept}",
        start=args.start,
        end=args.end,
        vintage=_instant(args.as_of),
    )
    _emit(result, args.csv)
    return 0


def _to_fundamentals(args: argparse.Namespace) -> int:
    from vietquant.macro.filings import FIELDS, collect_fundamentals, write_fundamentals_csv

    options = {"max_filings": args.max_filings} if args.source == "esef" else {}
    provider = make_provider(args.source, **options)
    store, _, notes = collect_fundamentals(
        provider,
        args.companies,
        args.fields or FIELDS,
        unit=args.unit,
        start=args.start,
        end=args.end,
        vintage=_instant(args.as_of),
    )
    for note in notes:
        print(f"warning: {note}", file=sys.stderr)
    rows = write_fundamentals_csv(store, args.out)
    print(f"wrote {rows} rows ({len(store.symbols)} symbols) to {args.out}")
    return 0


_HANDLERS = {
    "sec-facts": _sec_facts,
    "sec-frame": _sec_frame,
    "edinet": _edinet,
    "esef": _esef,
    "to-fundamentals": _to_fundamentals,
}
