"""``vietquant news …``: a point-in-time news store, file ingest, event studies, video briefs.

    vietquant news ingest FILE... --db news.db [--source NAME] [--lang vi] [--tz Asia/Ho_Chi_Minh]
    vietquant news fetch URL --db news.db          # the only command that uses the network
    vietquant news query --db news.db --as-of 2026-12-03 [--tickers VNM] [--json]
    vietquant news stats --db news.db [--as-of 2026-12-03]
    vietquant news event-study --db news.db --as-of 2026-12-03 --data bars.csv --out card.json
    vietquant news brief --db news.db --series bars.csv --as-of 2026-12-03 --out brief.json

``ingest`` reads JSONL, CSV and RSS/Atom files; ``fetch`` downloads one feed (timeout, size cap).
Every query is "as of" a time: only items captured by then are visible.  See
``docs/news-events.md``.  Errors exit 2 as ``vietquant: error: ...``.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error, _refuse_input_overwrite
from vietquant.distribution import extra_install_command


def _ingest_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, required=True, help="the news store (SQLite file)")
    parser.add_argument("--source", help="source name when rows or the feed carry none")
    parser.add_argument("--lang", help="language code (vi, en) when rows or the feed carry none")
    parser.add_argument("--tickers", help="comma-separated tickers to tag every item with")
    parser.add_argument(
        "--match-tickers",
        help="comma-separated tickers; tag items whose headline or summary mention them",
    )
    parser.add_argument(
        "--captured-at", help="ISO time the items were captured (default: now, UTC)"
    )
    parser.add_argument("--tz", help="IANA zone for times without an offset, e.g. Asia/Ho_Chi_Minh")
    parser.add_argument(
        "--dedupe-hours", type=float, default=24.0, help="duplicate window (default 24)"
    )
    parser.add_argument(
        "--skip-invalid", action="store_true", help="store valid rows, list the rejected ones"
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")


def add_news_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``news`` and its subcommands on the top-level parser."""
    news = commands.add_parser(
        "news",
        help="point-in-time news store, ingest, event studies and video briefs",
        description=(
            "News items with published_at and captured_at; queries as of a time only see what "
            "had been captured by then. Only `news fetch` uses the network."
        ),
    )
    ops = news.add_subparsers(dest="news_command", required=True)

    ingest = ops.add_parser("ingest", help="read JSONL, CSV or RSS/Atom files into the store")
    ingest.add_argument("files", nargs="+", type=Path)
    ingest.add_argument("--format", choices=("jsonl", "csv", "feed"), help="override the suffix")
    _ingest_options(ingest)

    fetch = ops.add_parser("fetch", help="download ONE RSS/Atom feed and ingest it")
    fetch.add_argument("url", help="http(s) address of the feed")
    fetch.add_argument("--timeout", type=float, default=15.0, help="seconds (default 15)")
    fetch.add_argument(
        "--max-bytes", type=int, default=2 * 1024 * 1024, help="size cap (default 2 MiB)"
    )
    _ingest_options(fetch)

    query = ops.add_parser("query", help="items known at a time, oldest first")
    query.add_argument("--db", type=Path, required=True)
    query.add_argument("--as-of", help="date (end of that UTC day) or ISO time; default: all")
    query.add_argument("--since", help="published at or after this date or time")
    query.add_argument("--tickers", help="comma-separated tickers")
    query.add_argument("--source")
    query.add_argument("--lang")
    query.add_argument("--limit", type=int, help="the most recent N items")
    query.add_argument("--tz", help="IANA zone for dates and times without an offset")
    query.add_argument("--json", action="store_true")

    stats = ops.add_parser("stats", help="counts and ranges of what is known at a time")
    stats.add_argument("--db", type=Path, required=True)
    stats.add_argument("--as-of")
    stats.add_argument("--tz")
    stats.add_argument("--json", action="store_true")

    study = ops.add_parser(
        "event-study",
        help="abnormal returns around events: CAR, t-test, sign test; writes a Research Card",
        description=(
            "Events come from the store (items tagged with symbols of the data, captured by "
            "--as-of) or from --events FILE. Day 0 follows --convention. See docs/news-events.md."
        ),
    )
    study.add_argument("--db", type=Path, help="news store providing events")
    study.add_argument("--events", type=Path, help="JSONL/CSV of symbol, published_at[, id]")
    study.add_argument("--as-of", help="required with --db; bars after it are cut off too")
    data = study.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", type=Path, help="bars CSV or Parquet")
    data.add_argument("--pack", type=Path, help="pack.json of a data pack")
    study.add_argument("--pack-root", type=Path, help="where the pack's files live")
    study.add_argument("--tickers", help="comma-separated tickers to keep")
    study.add_argument("--tz", help="IANA zone for times without an offset")
    study.add_argument("--model", choices=("market", "mean"), default="market")
    study.add_argument("--market", help="market symbol in the data (default: mean of the others)")
    study.add_argument("--windows", default="0:0,0:1,0:5", help="A:B,... trading days from day 0")
    study.add_argument("--primary", help="the window the verdict uses (default: the first)")
    study.add_argument("--estimation", type=int, default=120)
    study.add_argument("--gap", type=int, default=10)
    study.add_argument("--min-estimation", type=int, default=60)
    study.add_argument("--convention", choices=("next_close", "following_close"),
                       default="next_close")  # fmt: skip
    study.add_argument("--alpha", type=float, default=0.05)
    study.add_argument("--min-events", type=int, default=20)
    study.add_argument("--lang", choices=("vi", "en"), default="en")
    study.add_argument("--label", help="what the events are called in the card (default: news)")
    study.add_argument("--out", type=Path, help="write the card (.json, .md or .html)")
    study.add_argument("--detail-json", type=Path, help="write per-event results as JSON")
    study.add_argument("--json", action="store_true", help="print the card JSON")

    brief = ops.add_parser("brief", help="build a video brief from stored news and a bars file")
    brief.add_argument("--db", type=Path, required=True)
    brief.add_argument("--series", type=Path, required=True, help="bars CSV or Parquet")
    brief.add_argument("--as-of", required=True, help="date (YYYY-MM-DD) the video speaks about")
    brief.add_argument("--out", type=Path, required=True, help="brief.json")
    brief.add_argument("--symbol", help="subject symbol (default: the only one)")
    brief.add_argument("--benchmark", help="benchmark symbol in the same file")
    brief.add_argument("--lang", choices=("vi", "en"), default="en")
    brief.add_argument("--title")
    brief.add_argument("--tickers", help="comma-separated tickers selecting the news")
    brief.add_argument("--any-ticker", action="store_true", help="news about any ticker")
    brief.add_argument("--any-lang", action="store_true", help="news in any language")
    brief.add_argument("--days", type=int, help="keep only the last N daily bars")
    brief.add_argument("--max-news", type=int, default=10)
    brief.add_argument("--platform", default="generic")
    brief.add_argument("--template", default="news_brief")
    brief.add_argument("--theme", default="dark")
    brief.add_argument("--unit", default="")
    brief.add_argument("--data-source", help="what the video cites for the bars")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_news_command(args: argparse.Namespace) -> int:
    """Dispatch a news subcommand; invalid input exits 2 with a short message."""
    from vietquant.card import CardError
    from vietquant.data.frames import DataError
    from vietquant.data.pack import PackError
    from vietquant.news.events import StudyError
    from vietquant.news.store import NewsError

    try:
        return _HANDLERS[args.news_command](args)
    except (NewsError, StudyError, PackError, DataError, CardError, ValueError) as exc:
        return _fail(str(exc))
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in {"pyarrow", "pandas", "polars", "duckdb"}:
            return _fail(f"this input needs optional packages: {extra_install_command('data')}")
        raise
    except OSError as exc:
        return _fail(_file_error(exc))


def _tz(name: str | None) -> Any:
    if name is None:
        return None
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from vietquant.news.store import NewsError

    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise NewsError(f"--tz: {name!r} is not an IANA time zone") from None


def _list(text: str | None) -> list[str] | None:
    return None if text is None else [t.strip() for t in text.split(",") if t.strip()]


def _ingest_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    from vietquant.news.store import parse_time

    tz = _tz(args.tz)
    return {
        "source": args.source,
        "lang": args.lang,
        "tickers": _list(args.tickers) or [],
        "match_tickers": _list(args.match_tickers) or [],
        "captured_at": None
        if args.captured_at is None
        else parse_time(args.captured_at, tz=tz, where="--captured-at"),
        "tz": tz,
        "dedupe_window": timedelta(hours=args.dedupe_hours),
        "on_error": "skip" if args.skip_invalid else "raise",
    }


def _print_report(label: str, report: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"input": label, **report.to_dict()}, ensure_ascii=False, sort_keys=True))
        return
    print(
        f"{label}: {report.rows} row(s), {report.added} added, {report.duplicates} duplicate(s), "
        f"{len(report.rejected)} rejected"
    )
    for where, reason in report.rejected:
        print(f"  rejected {where}: {reason}", file=sys.stderr)


def _ingest(args: argparse.Namespace) -> int:
    from vietquant.news.ingest import ingest_file
    from vietquant.news.store import NewsStore

    kwargs = _ingest_kwargs(args)
    with NewsStore(args.db) as store:
        for file in args.files:
            report = ingest_file(store, file, format=args.format, **kwargs)
            _print_report(file.name, report, args.json)
    return 0


def _fetch(args: argparse.Namespace) -> int:
    from urllib.parse import urlsplit

    from vietquant.news.ingest import fetch_feed, ingest_bytes
    from vietquant.news.store import NewsStore

    kwargs = _ingest_kwargs(args)
    body = fetch_feed(args.url, timeout=args.timeout, max_bytes=args.max_bytes)
    parts = urlsplit(args.url)
    with NewsStore(args.db) as store:
        report = ingest_bytes(store, body, "feed", label=parts.netloc or "feed", **kwargs)
    _print_report(f"{parts.netloc}{parts.path}", report, args.json)
    return 0


def _query(args: argparse.Namespace) -> int:
    from vietquant.news.store import NewsStore

    with NewsStore(args.db, create=False) as store:
        items = store.query(
            args.as_of,
            since=args.since,
            tickers=_list(args.tickers),
            source=args.source,
            lang=args.lang,
            limit=args.limit,
            tz=_tz(args.tz),
        )
    if args.json:
        print(json.dumps([i.to_dict() for i in items], ensure_ascii=False, indent=2))
        return 0
    for item in items:
        tags = ",".join(item.tickers) or "-"
        print(f"{item.published_at[:19]}Z  {item.source}  [{tags}]  {item.headline}")
    print(f"{len(items)} item(s)", file=sys.stderr)
    return 0


def _stats(args: argparse.Namespace) -> int:
    from vietquant.news.store import NewsStore

    with NewsStore(args.db, create=False) as store:
        result = store.stats(args.as_of, tz=_tz(args.tz))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print(f"items {result['items']}  as of {result['as_of'] or 'now (no cut-off)'}")
    print(f"published {result['first_published']} .. {result['last_published']}")
    print(f"captured  {result['first_captured']} .. {result['last_captured']}")
    for title in ("sources", "languages", "tickers"):
        row = ", ".join(f"{k}={v}" for k, v in result[title].items()) or "-"
        print(f"{title}: {row}")
    print(f"untagged: {result['untagged']}")
    return 0


_STUDY_FLAGS = (
    ("--db", "db"),
    ("--events", "events"),
    ("--as-of", "as_of"),
    ("--data", "data"),
    ("--pack", "pack"),
    ("--pack-root", "pack_root"),
    ("--tickers", "tickers"),
    ("--tz", "tz"),
    ("--model", "model"),
    ("--market", "market"),
    ("--windows", "windows"),
    ("--primary", "primary"),
    ("--estimation", "estimation"),
    ("--gap", "gap"),
    ("--min-estimation", "min_estimation"),
    ("--convention", "convention"),
    ("--alpha", "alpha"),
    ("--min-events", "min_events"),
    ("--lang", "lang"),
    ("--label", "label"),
)


def _study_command(args: argparse.Namespace) -> str:
    parts = ["vietquant", "news", "event-study"]
    for flag, attr in _STUDY_FLAGS:
        value = getattr(args, attr)
        if value is not None:
            parts += [flag, str(value)]
    return shlex.join(parts)


def _event_study(args: argparse.Namespace) -> int:
    from vietquant.card import Meter
    from vietquant.news.events import (
        StudyError,
        event_study_card,
        events_from_file,
        events_from_items,
        parse_windows,
        run_event_study,
    )
    from vietquant.news.store import NewsStore, parse_as_of

    _refuse_input_overwrite(args, ["db", "events", "data", "pack"], ["out", "detail_json"])
    tz = _tz(args.tz)
    if (args.db is None) == (args.events is None):
        raise StudyError("give exactly one of --db (events from the store) or --events FILE")
    as_of = None if args.as_of is None else parse_as_of(args.as_of, tz=tz)
    if args.db is not None and as_of is None:
        raise StudyError("--as-of is required with --db: the store is queried as of a time")
    pack_hash = None
    dataset = ""
    with Meter() as meter:
        if args.pack is not None:
            from vietquant.data.pack import load_pack, read_pack

            manifest = read_pack(args.pack)
            market_data = load_pack(args.pack, root=args.pack_root)
            pack_hash, dataset = manifest.sha256, manifest.name
            source = f"pack {manifest.name}"
        else:
            from vietquant.data.io import read_bars

            market_data = read_bars(args.data)
            source = args.data.name
        keep = _list(args.tickers)
        dropped: list[tuple[str, str]] = []
        if args.db is not None:
            with NewsStore(args.db, create=False) as store:
                items = store.query(as_of, tickers=keep)
            events, dropped = events_from_items(items, market_data.symbols, tickers=keep)
        else:
            events = events_from_file(args.events, tz=tz)
            if keep is not None:
                wanted = {t.upper() for t in keep}
                events = [e for e in events if e.symbol.upper() in wanted]
        windows = parse_windows(args.windows)
        primary = None if args.primary is None else parse_windows(args.primary)[0]
        study = run_event_study(
            market_data,
            events,
            model=args.model,
            market=args.market,
            windows=windows,
            primary=primary,
            estimation=args.estimation,
            gap=args.gap,
            min_estimation=args.min_estimation,
            convention=args.convention,
            as_of=as_of,
        )
    card = event_study_card(
        study,
        lang=args.lang,
        label=args.label,
        alpha=args.alpha,
        min_events=args.min_events,
        command=_study_command(args),
        data_source=source,
        dataset=dataset,
        pack=pack_hash,
        cost=meter.cost(trials=len(study.windows)),
    )
    if args.out is not None:
        card.write(args.out)
    if args.detail_json is not None:
        args.detail_json.parent.mkdir(parents=True, exist_ok=True)
        args.detail_json.write_text(
            json.dumps(study.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.json:
        sys.stdout.write(card.to_json())
    else:
        print(card.title)
        print(f"verdict: {card.verdict}")
        print(card.claim)
        print(f"events: {len(study.results)} used, {len(study.skipped)} dropped")
        print(f"card {card.id}  result_sha256 {card.result_sha256[:16]}")
        if dropped:
            print(f"{len(dropped)} stored item(s) gave no event", file=sys.stderr)
        if args.out is not None:
            print(f"wrote {args.out}")
    return 0


def _brief(args: argparse.Namespace) -> int:
    from vietquant.news.brief import build_brief
    from vietquant.news.store import NewsError, NewsStore

    _refuse_input_overwrite(args, ["db", "series"], ["out"])
    try:
        day = date.fromisoformat(args.as_of)
    except ValueError:
        raise NewsError(f"--as-of: {args.as_of!r} is not a date such as 2026-12-03") from None
    with NewsStore(args.db, create=False) as store:
        brief = build_brief(
            store,
            args.series,
            as_of=day,
            symbol=args.symbol,
            benchmark=args.benchmark,
            lang=args.lang,
            title=args.title,
            tickers=_list(args.tickers),
            any_ticker=args.any_ticker,
            any_lang=args.any_lang,
            days=args.days,
            max_news=args.max_news,
            platform=args.platform,
            template=args.template,
            theme=args.theme,
            unit=args.unit,
            data_source=args.data_source,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(brief, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {args.out}: {len(brief['news'])} news item(s), "
        f"{len(brief['series'][0]['points'])} daily point(s) up to {brief['as_of']}"
    )
    return 0


_HANDLERS = {
    "ingest": _ingest,
    "fetch": _fetch,
    "query": _query,
    "stats": _stats,
    "event-study": _event_study,
    "brief": _brief,
}
