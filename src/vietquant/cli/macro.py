"""``vietquant macro …``: world macro and micro data providers and the point-in-time store.

    vietquant macro providers [--json]
    vietquant macro search fred "unemployment" --limit 10
    vietquant macro fetch fred:UNRATE worldbank:VNM.NY.GDP.MKTP.CD --start 2015 --store m.sqlite
    vietquant macro sync basket.json --store m.sqlite
    vietquant macro show fred:UNRATE --as-of 2024-06-01 --strict
    vietquant macro revisions fred:GDP 2024-Q1
    vietquant macro panel fred:UNRATE fred:CPIAUCSL --as-of 2024-06-01 --csv panel.csv
    vietquant macro regions ASEAN --on 2020-01-01
    vietquant macro concepts [--area VNM] [--json]
    vietquant macro sync-concepts --basket asean --concepts cpi_yoy,fx_usd --store m.sqlite
    vietquant macro world cpi_yoy --areas ASEAN,G20 --as-of 2026-06-01 --csv world.csv

The store is ``--store`` or ``$VIETQUANT_MACRO`` or ``~/.vietquant/macro.sqlite``.  A bare date
given as ``--as-of`` means 00:00 UTC of that day (what was known before that day began); pass a
full timestamp for another instant.  Tests replace :func:`make_provider` with a fake.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any


def _store_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--store",
        type=Path,
        help="SQLite store (default $VIETQUANT_MACRO or ~/.vietquant/macro.sqlite)",
    )


def add_macro_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``macro`` and its subcommands on the top-level parser."""
    macro = commands.add_parser(
        "macro", help="world macro and micro data: providers, point-in-time store, regions, panels"
    )
    actions = macro.add_subparsers(dest="macro_command", required=True)

    p = actions.add_parser("providers", help="list the data providers and what was verified")
    p.add_argument("--json", action="store_true")

    p = actions.add_parser("search", help="search one provider's catalogue")
    p.add_argument("provider")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--json", action="store_true")

    p = actions.add_parser("fetch", help="fetch series and ingest them into the store")
    p.add_argument("series", nargs="+", metavar="SERIES_ID", help="provider:code")
    p.add_argument("--start", help="first period (canonical, e.g. 2015 or 2015-Q1)")
    p.add_argument("--end", help="last period")
    _store_option(p)

    p = actions.add_parser("sync", help="fetch every series of a JSON basket")
    p.add_argument(
        "basket",
        type=Path,
        help='JSON list of series ids or of {"series", "start", "end"} objects',
    )
    _store_option(p)

    p = actions.add_parser(
        "import", help="import a CSV you hold (no API) as series PROVIDER:CODE into the store"
    )
    p.add_argument(
        "csv", type=Path, metavar="CSV", help="columns: period,value[,available_at,revision]"
    )
    p.add_argument("--series", required=True, metavar="PROVIDER:CODE", help="e.g. user-sbv:DEPOSIT")
    p.add_argument("--title", required=True)
    p.add_argument("--frequency", required=True, choices=("A", "S", "Q", "M", "W", "D"))
    p.add_argument("--unit", default="")
    p.add_argument("--area", default="")
    p.add_argument("--concept", default="")
    p.add_argument("--scale", type=int, default=0)
    p.add_argument("--source-url", default="")
    p.add_argument("--license", default="")
    p.add_argument(
        "--calendar",
        metavar="INDICATOR",
        help="fill available_at from the Vietnam statistics release calendar (cpi, gdp, ...)",
    )
    _store_option(p)

    p = actions.add_parser("show", help="show one stored series as known at an instant")
    p.add_argument("series", metavar="SERIES_ID")
    p.add_argument("--as-of", help="ISO date or timestamp (default: latest view, look-ahead)")
    p.add_argument("--strict", action="store_true", help="ignore estimated rows")
    _store_option(p)

    p = actions.add_parser("revisions", help="every stored revision of one period")
    p.add_argument("series", metavar="SERIES_ID")
    p.add_argument("period")
    _store_option(p)

    p = actions.add_parser("panel", help="long panel of several stored series")
    p.add_argument("series", nargs="+", metavar="SERIES_ID")
    p.add_argument("--as-of", help="ISO date or timestamp (default: latest view, look-ahead)")
    p.add_argument("--strict", action="store_true", help="ignore estimated rows")
    p.add_argument("--csv", type=Path, metavar="OUT", help="write CSV here instead of printing")
    _store_option(p)

    p = actions.add_parser("regions", help="groups, or the members of one group on a date")
    p.add_argument("group", nargs="?")
    p.add_argument("--on", help="date YYYY-MM-DD (default today, UTC)")
    p.add_argument("--json", action="store_true")

    p = actions.add_parser("concepts", help="canonical concepts and baskets, or a country's chain")
    p.add_argument(
        "--area", metavar="ISO3", help="show the candidate series chain for this country"
    )
    p.add_argument("--json", action="store_true")

    p = actions.add_parser("world", help="one concept across countries from the store")
    p.add_argument("concept")
    p.add_argument(
        "--areas", required=True, help="comma list of ISO3 codes and groups, e.g. ASEAN,G20"
    )
    p.add_argument("--as-of", help="ISO date or timestamp (default: latest view, look-ahead)")
    p.add_argument("--strict", action="store_true", help="ignore estimated rows")
    p.add_argument("--on", help="date YYYY-MM-DD for group membership (default today, UTC)")
    p.add_argument(
        "--prefer",
        choices=("fresh", "chain"),
        default="fresh",
        help="fresh: newest visible period (default); chain: first source in chain order",
    )
    p.add_argument("--csv", type=Path, metavar="OUT", help="write CSV here instead of printing")
    _store_option(p)

    p = actions.add_parser("sync-concepts", help="fetch concepts for a basket or areas")
    p.add_argument("--basket", help="named basket (see `macro concepts`)")
    p.add_argument("--concepts", help="comma list of concept ids (overrides the basket's)")
    p.add_argument("--areas", help="comma list of ISO3 codes and groups (overrides the basket's)")
    p.add_argument("--start", help="first period to fetch (canonical, e.g. 2015 or 2015-Q1)")
    p.add_argument("--on", help="date YYYY-MM-DD for group membership (default today, UTC)")
    p.add_argument("--json", action="store_true")
    _store_option(p)

    p = actions.add_parser(
        "watch",
        help="poll series on a schedule and ingest each fetch (history for latest-only sources)",
    )
    p.add_argument("series", nargs="*", metavar="SERIES_ID", help="provider:code")
    p.add_argument("--basket", type=Path, help="JSON list of series ids (as for `sync`)")
    p.add_argument(
        "--every",
        metavar="DURATION",
        help="minimum time between fetches of a series: 30s, 5m, 1h (never below the "
        "provider's own limit; default the provider's, else 5m)",
    )
    p.add_argument("--iterations", type=int, metavar="N", help="fetches per series, then stop")
    p.add_argument("--once", action="store_true", help="fetch each series once and exit (cron)")
    p.add_argument("--seed", type=int, help="seed for the polling jitter (default random)")
    _store_option(p)


def make_provider(name: str) -> Any:
    """The provider object for ``name``; keys are read from the environment on request."""
    from vietquant.macro.provider import get_macro_provider

    return get_macro_provider(name)


def _fail(message: str, code: int = 2) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return code


def run_macro(args: argparse.Namespace) -> int:
    """Dispatch a macro subcommand: usage errors exit 2, provider and store failures exit 1."""
    from vietquant.adapters.base import AdapterError

    try:
        return _HANDLERS[args.macro_command](args)
    except AdapterError as exc:
        return _fail(str(exc), 1)
    except sqlite3.Error as exc:
        return _fail(f"store error: {exc}", 1)
    except ValueError as exc:  # MacroError is a ValueError
        return _fail(str(exc))
    except OSError as exc:
        return _fail(f"file system error: {exc.strerror or exc}", 1)


# ------------------------------------------------------------------------------ helpers
def _instant(text: str | None) -> datetime | None:
    if text is None:
        return None
    try:
        if len(text) <= 10:
            return datetime.combine(date.fromisoformat(text), time.min, UTC)
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"cannot parse {text!r} as an ISO date or datetime") from None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment


def _store(args: argparse.Namespace) -> Any:
    from vietquant.macro.store import MacroStore

    path = args.store or Path(
        os.environ.get("VIETQUANT_MACRO") or Path.home() / ".vietquant" / "macro.sqlite"
    )
    return MacroStore(path)


def _cell(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    return "" if value is None else str(value)


def _grid(columns: list[str], rows: Sequence[Sequence[object]], limit: int = 500) -> str:
    cells = [[_cell(v) for v in row] for row in rows[:limit]]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) for r in cells]
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more rows")
    return "\n".join(line.rstrip() for line in lines)


def _dump(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _meta_dict(meta: Any) -> dict[str, Any]:
    data = asdict(meta)
    data["id"] = meta.id
    data["notes"] = list(meta.notes)
    return data


# ------------------------------------------------------------------------------ commands
def _providers(args: argparse.Namespace) -> int:
    from vietquant.macro.provider import list_macro_providers

    infos = list_macro_providers()
    if args.json:
        _dump([{**asdict(i), "areas": list(i.areas), "env": list(i.env)} for i in infos.values()])
        return 0
    rows = [
        [
            n,
            "key" if i.requires_key else "keyless",
            "vintages" if i.vintages else "",
            i.verified or "not verified live",
            i.coverage,
        ]
        for n, i in infos.items()
    ]
    print(_grid(["provider", "access", "pit", "verified", "coverage"], rows))
    return 0


def _search(args: argparse.Namespace) -> int:
    if args.limit < 1:
        raise ValueError("--limit must be positive")
    found = make_provider(args.provider).search(args.query, limit=args.limit)
    if args.json:
        _dump([_meta_dict(m) for m in found])
        return 0
    rows = [[m.id, m.frequency, m.area, m.unit, m.title] for m in found]
    print(_grid(["series", "freq", "area", "unit", "title"], rows))
    return 0


def _ingest_one(store: Any, series: str, start: str | None, end: str | None) -> Any:
    from vietquant.macro.model import split_series_id

    provider_name, code = split_series_id(series)
    provider = make_provider(provider_name)
    result = provider.fetch(code, start=start, end=end)
    lag = getattr(type(provider), "publication_lag", None)
    return store.ingest(result, lag=lag)


def _print_report(report: Any) -> None:
    kinds = ", ".join(f"{k} {v}" for k, v in report.by_pit.items() if v) or "none inserted"
    print(
        f"{report.series_id}: {report.points} points, {report.new_periods} new periods, "
        f"{report.revisions} revisions, {report.unchanged} unchanged ({kinds})"
    )
    for warning in report.warnings:
        print(f"  warning: {warning}", file=sys.stderr)


def _fetch(args: argparse.Namespace) -> int:
    with _store(args) as store:
        for series in args.series:
            _print_report(_ingest_one(store, series, args.start, args.end))
    return 0


def _basket(path: Path) -> list[tuple[str, str | None, str | None]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("basket must be a non-empty JSON list")
    entries = []
    for item in data:
        if isinstance(item, str):
            entries.append((item, None, None))
        elif isinstance(item, dict) and isinstance(item.get("series"), str):
            extra = set(item) - {"series", "start", "end"}
            if extra:
                raise ValueError(f"unknown basket keys {sorted(extra)}")
            for key in ("start", "end"):
                if item.get(key) is not None and not isinstance(item[key], str):
                    raise ValueError(f"basket {key} must be a string")
            entries.append((item["series"], item.get("start"), item.get("end")))
        else:
            raise ValueError("basket items are series ids or objects with a 'series' key")
    return entries


def _sync(args: argparse.Namespace) -> int:
    from vietquant.adapters.base import AdapterError

    entries = _basket(args.basket)
    failed = 0
    with _store(args) as store:
        for series, start, end in entries:
            try:
                _print_report(_ingest_one(store, series, start, end))
            except (AdapterError, ValueError) as exc:  # keep going: one bad series
                failed += 1
                print(f"{series}: FAILED: {exc}", file=sys.stderr)
    print(f"synced {len(entries) - failed} of {len(entries)} series")
    return 1 if failed else 0


def _import(args: argparse.Namespace) -> int:
    from vietquant.macro.importer import read_csv
    from vietquant.macro.model import split_series_id

    provider, code = split_series_id(args.series)
    result = read_csv(
        args.csv,
        provider=provider,
        code=code,
        title=args.title,
        frequency=args.frequency,
        unit=args.unit,
        area=args.area,
        concept=args.concept,
        scale=args.scale,
        source_url=args.source_url,
        license=args.license,
        dates_from="vn_calendar" if args.calendar else None,
        indicator=args.calendar,
    )
    with _store(args) as store:
        _print_report(store.ingest(result))
    return 0


def _show(args: argparse.Namespace) -> int:
    at = _instant(args.as_of)
    with _store(args) as store:
        meta = store.meta(args.series)
        rows = (
            store.latest(args.series, strict=args.strict)
            if at is None
            else store.asof(args.series, at, strict=args.strict)
        )
    view = "latest view (look-ahead)" if at is None else f"as of {_cell(at)}"
    print(f"{meta.id}  {meta.title}  [{meta.frequency}, {meta.unit or 'no unit'}, {view}]")
    table = [[r.period, r.value, r.available_at, r.pit, r.revision] for r in rows]
    print(_grid(["period", "value", "available_at", "pit", "revision"], table))
    return 0


def _revisions(args: argparse.Namespace) -> int:
    with _store(args) as store:
        rows = store.revisions(args.series, args.period)
    table = [[r.period, r.value, r.available_at, r.pit, r.revision] for r in rows]
    print(_grid(["period", "value", "available_at", "pit", "revision"], table))
    return 0


def _panel(args: argparse.Namespace) -> int:
    from vietquant.macro.panel import panel

    with _store(args) as store:
        table = panel(store, args.series, as_of=_instant(args.as_of), strict=args.strict)
    if args.csv is not None:
        table.to_csv(args.csv)
        print(f"wrote {len(table)} rows to {args.csv}")
    else:
        columns = list(table.columns)
        print(_grid(columns, [[r[c] for c in columns] for r in table.rows()]))
    return 0


def _regions(args: argparse.Namespace) -> int:
    from vietquant.macro import regions

    on = date.fromisoformat(args.on) if args.on else None
    if args.group is None:
        names = regions.group_names()
        counts = {n: len(regions.members(n, on)) for n in names}
        if args.json:
            _dump(counts)
        else:
            print(_grid(["group", "members"], [[n, counts[n]] for n in names]))
        return 0
    codes = regions.members(args.group, on)
    rows = []
    for code in codes:
        try:
            c = regions.country(code)
            rows.append([code, c.name, c.region, c.income])
        except ValueError:  # non-country member such as EUU
            rows.append([code, "", "", ""])
    if args.json:
        _dump([dict(zip(("code", "name", "region", "income"), r, strict=True)) for r in rows])
    else:
        print(_grid(["code", "name", "region", "income"], rows))
        for code, reason in regions.disputed(args.group).items():
            print(f"note: {code}: {reason}", file=sys.stderr)
    return 0


def _csv_list(text: str | None) -> list[str] | None:
    if text is None:
        return None
    items = [part.strip() for part in text.split(",") if part.strip()]
    if not items:
        raise ValueError("expected a comma-separated list")
    return items


def _on(text: str | None) -> date | None:
    try:
        return date.fromisoformat(text) if text else None
    except ValueError:
        raise ValueError(f"cannot parse {text!r} as a date YYYY-MM-DD") from None


def _concepts(args: argparse.Namespace) -> int:
    from vietquant.macro.baskets import list_baskets
    from vietquant.macro.concepts import candidates, list_concepts

    if args.area:
        rows = [
            [c.id, c.unit, "  ".join(candidates(c.id, args.area.upper()))] for c in list_concepts()
        ]
        if args.json:
            _dump({r[0]: r[2].split("  ") if r[2] else [] for r in rows})
        else:
            print(_grid(["concept", "unit", f"candidates for {args.area.upper()}"], rows))
        return 0
    concepts = list_concepts()
    if args.json:
        _dump(
            {
                "concepts": [{**asdict(c), "frequencies": list(c.frequencies)} for c in concepts],
                "baskets": [
                    {**asdict(b), "concepts": list(b.concepts), "areas": list(b.areas)}
                    for b in list_baskets()
                ],
            }
        )
        return 0
    rows = [[c.id, c.category, c.unit, "".join(c.frequencies), c.title] for c in concepts]
    print(_grid(["concept", "category", "unit", "freq", "title"], rows))
    print()
    print(
        _grid(
            ["basket", "areas", "concepts"],
            [[b.name, " ".join(b.areas), len(b.concepts)] for b in list_baskets()],
        )
    )
    return 0


def _world(args: argparse.Namespace) -> int:
    from vietquant.macro.concepts import world_panel

    with _store(args) as store:
        table = world_panel(
            store,
            args.concept,
            _csv_list(args.areas) or [],
            as_of=_instant(args.as_of),
            strict=args.strict,
            on=_on(args.on),
            prefer=args.prefer,
        )
    if args.csv is not None:
        table.to_csv(args.csv)
        print(f"wrote {len(table)} rows to {args.csv}")
    else:
        columns = list(table.columns)
        print(_grid(columns, [[r[c] for c in columns] for r in table.rows()]))
        total = len(table) + len(table.missing)
        print(f"\ncoverage: {len(table)} of {total} areas")
    if table.missing:
        print(f"missing: {' '.join(table.missing)}", file=sys.stderr)
    return 0


def _sync_concepts(args: argparse.Namespace) -> int:
    from vietquant.macro.baskets import basket
    from vietquant.macro.concepts import sync

    chosen = basket(args.basket) if args.basket else None
    concepts = _csv_list(args.concepts) or (list(chosen.concepts) if chosen else None)
    areas = _csv_list(args.areas) or (list(chosen.areas) if chosen else None)
    if not concepts or not areas:
        raise ValueError("give --basket, or both --concepts and --areas")

    def progress(done: int, total: int) -> None:
        print(f"  [{done}/{total}]", end="\r", file=sys.stderr, flush=True)

    with _store(args) as store:
        report = sync(
            store,
            concepts,
            areas,
            start=args.start,
            on=_on(args.on),
            progress=progress,
            provider_factory=make_provider,
        )
    rows = [[c, a, s or "", st, m] for c, a, s, st, m in report.rows]
    if args.json:
        _dump(report.to_dict())
    else:
        print(_grid(["concept", "area", "series", "status", "message"], rows, limit=2000))
        print(f"\nok {report.ok}, failed {report.failed}, skipped {report.skipped}")
    return 1 if report.failed and not report.ok else 0


def _watch(args: argparse.Namespace) -> int:
    from vietquant.macro.watch import WatchEvent, parse_duration, watch

    series = list(args.series)
    if args.basket is not None:
        for entry, start, end in _basket(args.basket):
            if start is not None or end is not None:
                raise ValueError("watch takes the latest publication: no basket start/end")
            series.append(entry)
    if not series:
        raise ValueError("watch needs SERIES_ID arguments or --basket")
    every = parse_duration(args.every) if args.every else None

    def show(event: WatchEvent) -> None:
        stamp = event.at.strftime("%Y-%m-%dT%H:%M:%SZ")
        again = "" if event.next_in is None else f"; next in {event.next_in:.0f}s"
        if event.report is not None:
            r = event.report
            kinds = ", ".join(f"{k} {v}" for k, v in r.by_pit.items() if v) or "nothing inserted"
            print(
                f"{stamp} {event.series_id}: {r.points} points, {r.new_periods} new periods, "
                f"{r.revisions} revisions, {r.unchanged} unchanged ({kinds}){again}",
                flush=True,
            )
        else:
            print(
                f"{stamp} {event.series_id}: ERROR {event.error} (failure {event.failures}{again})",
                file=sys.stderr,
                flush=True,
            )

    with _store(args) as store:
        summary = watch(
            store,
            series,
            every=every,
            iterations=args.iterations,
            once=args.once,
            on_event=show,
            seed=args.seed,
            make_provider=make_provider,
        )
    print(f"watch {summary.ended}: {summary.fetches} fetches, {summary.errors} errors")
    for sid, s in summary.stats.items():
        tail = f"; last error: {s.last_error}" if s.last_error else ""
        print(
            f"  {sid}: {s.fetches} fetches, {s.errors} errors, {s.new_periods} new periods, "
            f"{s.revisions} revisions, {s.captured} captured{tail}"
        )
    return 1 if any(s.errors and not s.fetches for s in summary.stats.values()) else 0


_HANDLERS = {
    "providers": _providers,
    "search": _search,
    "fetch": _fetch,
    "sync": _sync,
    "import": _import,
    "show": _show,
    "revisions": _revisions,
    "panel": _panel,
    "regions": _regions,
    "concepts": _concepts,
    "watch": _watch,
    "world": _world,
    "sync-concepts": _sync_concepts,
}
