"""``vietquant studio …``: build Vietnamese market datasets and publishable, verifiable reports.

Every report is a bundle directory: ``thread.vi.txt`` / ``thread.en.txt`` (copy-ready X posts
with their weighted lengths), ``article.<lang>.md``, ``charts/*.png`` (with the ``[studio]``
extra of vietquant-agents), ``facts.json`` and a ``manifest.json`` of sha256 hashes that
``studio verify`` checks.
Nothing is posted anywhere: the owner reviews and publishes by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error

_LANGS = ("vi", "en")


def add_studio_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``studio`` and its subcommands on the top-level parser."""
    studio = commands.add_parser(
        "studio", help="VN market datasets and publishable reports (threads, articles, charts)"
    )
    actions = studio.add_subparsers(dest="studio_command", required=True)

    data = actions.add_parser("data", help="build a market dataset directory")
    data_actions = data.add_subparsers(dest="data_command", required=True)
    demo = data_actions.add_parser("demo", help="write a synthetic VN-like dataset")
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--symbols", type=int, default=60)
    demo.add_argument("--days", type=int, default=800)
    fetch = data_actions.add_parser("fetch", help="download a dataset from SSI or DNSE (your keys)")
    fetch.add_argument("--source", choices=("ssi", "dnse"), required=True)
    fetch.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    fetch.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    fetch.add_argument("--index", help="SSI: take the universe from this index (e.g. VN30)")
    fetch.add_argument("--symbols", help="comma-separated tickers instead of an index")
    fetch.add_argument("--indices", default="VNINDEX", help="comma-separated index codes")
    fetch.add_argument("--out", type=Path, required=True)
    imp = data_actions.add_parser("import", help="build a dataset from your own CSV export")
    imp.add_argument("panel", type=Path, help="CSV with date, symbol, venue, OHLCV, ...")
    imp.add_argument("--indices", type=Path, help="CSV with date, index, close, ...")
    imp.add_argument("--price-unit", choices=("vnd", "thousand_vnd"), default="vnd")
    imp.add_argument("--map", help='column mapping as JSON, e.g. \'{"Ticker": "symbol"}\'')
    imp.add_argument("--out", type=Path, required=True)

    def report_options(parser: argparse.ArgumentParser, *, llm: bool = True) -> None:
        parser.add_argument("--out", type=Path, required=True, help="bundle directory to write")
        parser.add_argument("--lang", default="vi,en", help="languages: vi, en or vi,en")
        parser.add_argument("--brand", default="VietQuant", help="brand text on the images")
        if llm:
            parser.add_argument(
                "--llm",
                action="store_true",
                help="polish threads with the LLM in VIETQUANT_LLM_* (numbers are re-checked)",
            )

    market = actions.add_parser("market", help="daily market report from a dataset directory")
    market.add_argument("data", type=Path)
    market.add_argument("--date", help="as-of day, YYYY-MM-DD (default: last day in the data)")
    report_options(market)

    myth = actions.add_parser("myth", help="test a popular trading belief on a dataset")
    myth.add_argument("data", type=Path)
    myth.add_argument("name", help="myth name (see `studio myths`)")
    myth.add_argument("--hold", type=int, default=5, help="sessions held (>= 3 because of T+2)")
    myth.add_argument("--start", help="first signal day, YYYY-MM-DD")
    myth.add_argument("--end", help="last signal day, YYYY-MM-DD")
    myth.add_argument("--n-random", type=int, default=500, help="random-entry draws")
    myth.add_argument("--seed", type=int, default=0)
    report_options(myth)

    actions.add_parser("myths", help="list the built-in myths")

    history = actions.add_parser(
        "history", help="an index in history: drawdowns, big moves and monthly returns"
    )
    history.add_argument("data", type=Path)
    history.add_argument("--index", default="VNINDEX", help="index name in the dataset")
    history.add_argument("--date", help="as-of day, YYYY-MM-DD (default: last day in the data)")
    history.add_argument(
        "--threshold", type=float, default=0.10, help="smallest drawdown listed, as a fraction"
    )
    report_options(history)

    audit = actions.add_parser("audit", help="strategy audit report from trades or returns")
    audit.add_argument("--trades", type=Path, help="CSV: symbol, entry_date, exit_date, side, ...")
    audit.add_argument("--returns", type=Path, help="CSV: date, return [, benchmark]")
    audit.add_argument("--data", type=Path, help="dataset directory for VN rule checks and regimes")
    audit.add_argument("--n-trials", type=int, default=1, help="strategies tried before this one")
    audit.add_argument("--client", default="", help="client name for the report title")
    report_options(audit, llm=False)

    verify = actions.add_parser("verify", help="re-check a bundle's hashes, numbers and wording")
    verify.add_argument("bundle", type=Path)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_studio(args: argparse.Namespace) -> int:
    """Dispatch a studio subcommand; invalid input exits 2 with a short message."""
    from vietquant.adapters.base import AdapterError
    from vietquant.data.frames import DataError

    try:
        return _HANDLERS[args.studio_command](args)
    except ImportError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(_file_error(exc))
    except (AdapterError, DataError, ValueError, TypeError, KeyError) as exc:
        return _fail(str(exc) or "invalid studio input")


def _day(text: str | None, name: str) -> date | None:
    return None if text is None else _required_day(text, name)


def _required_day(text: str, name: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{name} must be YYYY-MM-DD") from None


def _langs(text: str) -> tuple[str, ...]:
    langs = tuple(dict.fromkeys(p.strip() for p in text.split(",") if p.strip()))
    if not langs or any(lang not in _LANGS for lang in langs):
        raise ValueError("--lang must be vi, en or vi,en")
    return langs


def _llm(args: argparse.Namespace) -> Any:
    if not args.llm:
        return None
    from vietquant.studio.llm import LLMConfig

    config = LLMConfig.from_env()
    if config is None:
        raise ValueError(
            "--llm needs VIETQUANT_LLM_BASE_URL, VIETQUANT_LLM_API_KEY and VIETQUANT_LLM_MODEL"
        )
    return config


def _load(directory: Path) -> Any:
    from vietquant.studio.panel import MarketDataset

    return MarketDataset.load(directory)


def _report(path: Path) -> int:
    from vietquant.studio.writer import PUBLISHER_NOTES

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    files = sorted(manifest.get("files", {}))
    print(f"wrote {path} ({len(files)} files)")
    for name in files:
        print(f"  {name}")
    for note in json.loads((path / "facts.json").read_text(encoding="utf-8"))["notes"]:
        if note.startswith(PUBLISHER_NOTES):
            print(f"vietquant: warning: {note}", file=sys.stderr)
    return 0


def _data(args: argparse.Namespace) -> int:
    from vietquant.studio import panel, sources

    if args.data_command == "demo":
        dataset = panel.demo_dataset(seed=args.seed, symbols=args.symbols, days=args.days)
    elif args.data_command == "fetch":
        start, end = _required_day(args.start, "--start"), _required_day(args.end, "--end")
        symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]
        indices = [s.strip().upper() for s in args.indices.split(",") if s.strip()]
        if args.source == "ssi":
            if bool(symbols) == bool(args.index):
                raise ValueError("give exactly one of --index or --symbols")
            dataset = sources.fetch_ssi(
                start=start, end=end, index=args.index, symbols=symbols or None, indices=indices
            )
        else:
            if not symbols:
                raise ValueError("DNSE needs --symbols")
            dataset = sources.fetch_dnse(start=start, end=end, symbols=symbols, indices=indices)
    else:
        mapping = json.loads(args.map) if args.map else None
        if mapping is not None and not isinstance(mapping, dict):
            raise ValueError("--map must be a JSON object")
        dataset = sources.from_csv(
            args.panel, args.indices, columns=mapping, price_unit=args.price_unit
        )
    path = dataset.save(args.out)
    days = dataset.dates()
    print(
        f"wrote {path}: {len(dataset.symbols())} symbols, {len(days)} sessions "
        f"({days[0].isoformat()} to {days[-1].isoformat()}), sha256 {dataset.sha256()[:12]}"
    )
    return 0


def _market(args: argparse.Namespace) -> int:
    from vietquant.studio.market import build_market_report

    options: dict[str, Any] = {
        "as_of": _day(args.date, "--date"),
        "langs": _langs(args.lang),
        "llm": _llm(args),
        "brand": args.brand,
    }
    path = build_market_report(_load(args.data), args.out, **options)
    return _report(path)


def _myth(args: argparse.Namespace) -> int:
    from vietquant.studio.myth import MYTHS, build_myth_report

    if args.name not in MYTHS:
        raise ValueError(f"unknown myth {args.name!r}; choose from {', '.join(sorted(MYTHS))}")
    options: dict[str, Any] = {
        "langs": _langs(args.lang),
        "llm": _llm(args),
        "brand": args.brand,
        "hold": args.hold,
        "start": _day(args.start, "--start"),
        "end": _day(args.end, "--end"),
        "n_random": args.n_random,
        "seed": args.seed,
    }
    path = build_myth_report(_load(args.data), args.name, args.out, **options)
    return _report(path)


def _myths(args: argparse.Namespace) -> int:
    from vietquant.studio.myth import MYTHS

    for name in sorted(MYTHS):
        myth = MYTHS[name]
        print(f"{name:<24} {myth.claim_en}")
    return 0


def _history(args: argparse.Namespace) -> int:
    from vietquant.studio.history import build_history_report

    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be between 0 and 1, e.g. 0.10 for 10%")
    options: dict[str, Any] = {
        "index": args.index,
        "as_of": _day(args.date, "--date"),
        "threshold": args.threshold,
        "langs": _langs(args.lang),
        "llm": _llm(args),
        "brand": args.brand,
    }
    path = build_history_report(_load(args.data), args.out, **options)
    return _report(path)


def _audit(args: argparse.Namespace) -> int:
    from vietquant.studio.audit import build_audit_report, load_returns, load_trades

    if args.trades is None and args.returns is None:
        raise ValueError("give --trades, --returns or both")
    path = build_audit_report(
        args.out,
        trades=None if args.trades is None else load_trades(args.trades),
        returns=None if args.returns is None else load_returns(args.returns),
        dataset=None if args.data is None else _load(args.data),
        n_trials=args.n_trials,
        client=args.client,
        langs=_langs(args.lang),
        brand=args.brand,
    )
    return _report(path)


def _verify(args: argparse.Namespace) -> int:
    from vietquant.studio.bundle import verify_bundle

    problems = verify_bundle(args.bundle)
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        return 1
    print(f"OK {args.bundle}: hashes, numbers and wording verified")
    return 0


_HANDLERS = {
    "data": _data,
    "market": _market,
    "myth": _myth,
    "myths": _myths,
    "history": _history,
    "audit": _audit,
    "verify": _verify,
}
