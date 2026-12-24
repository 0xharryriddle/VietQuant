"""``vietquant lab …`` commands: backtests, sweeps, order-book simulation, dashboards, live."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from vietquant.cli.common import _MAX_CLI_INPUT_CHARS, _file_error
from vietquant.core.jsonio import _load_strict_json


def add_lab_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``lab`` and its subcommands on the top-level parser."""
    lab = commands.add_parser("lab", help="multi-asset backtests, order books and dashboards")
    actions = lab.add_subparsers(dest="lab_command", required=True)

    backtest = actions.add_parser("backtest", help="run a JSON backtest config")
    backtest.add_argument("config", type=Path)
    backtest.add_argument(
        "--card", type=Path, metavar="OUT", help="write a Research Card (.json, .md or .html)"
    )
    backtest.add_argument("--lang", choices=("vi", "en"), default="en", help="card language")
    _add_outputs(backtest)

    book = actions.add_parser("book", help="simulate a limit order book with optional maker")
    book.add_argument("config", type=Path, nargs="?", help="JSON config (default: demo book)")
    book.add_argument("--seed", type=int)
    book.add_argument("--duration", type=float, help="simulated seconds")
    _add_outputs(book)

    demo = actions.add_parser("demo", help="write the demo dashboard suite")
    demo.add_argument("--out", type=Path, required=True, help="output directory")
    demo.add_argument("--open", action="store_true", help="open the index in a browser")

    live = actions.add_parser("live", help="serve a live order book on 127.0.0.1 (app server)")
    live.add_argument("config", type=Path, nargs="?", help="JSON config (default: demo book)")
    live.add_argument("--port", type=int, default=8765)
    live.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier")
    live.add_argument("--open", action="store_true", help="open the page in a browser")

    synth = actions.add_parser("synth", help="write a synthetic multi-asset OHLCV CSV")
    synth.add_argument("--symbols", required=True, help="comma-separated symbols")
    synth.add_argument("--periods", type=int, default=1260)
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--start", default="2019-01-02T00:00:00Z")
    synth.add_argument("--out", type=Path, required=True)

    actions.add_parser("strategies", help="list built-in strategies and their parameters")

    mm_eval = actions.add_parser("mm-eval", help="score baseline market-making policies (RL env)")
    mm_eval.add_argument("--episodes", type=int, default=5)
    mm_eval.add_argument("--seed", type=int, default=0)
    mm_eval.add_argument("--episode-s", type=float, default=60.0)


def _add_outputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--html", type=Path, help="write a self-contained dashboard")
    parser.add_argument("--payload", type=Path, help="write the dashboard payload JSON")


def _read_config(path: Path | None) -> object | None:
    """Read a bounded local JSON config; an error names the file and the position, never the
    text (a config can hold credentials)."""
    from vietquant.core.spec import LabConfigError

    if path is None:
        return None
    with path.open("r", encoding="utf-8-sig") as source:
        try:
            text = source.read(_MAX_CLI_INPUT_CHARS + 1)
        except UnicodeDecodeError as exc:
            raise LabConfigError(f"{path} is not UTF-8 text (byte {exc.start})") from None
    if len(text) > _MAX_CLI_INPUT_CHARS:
        raise LabConfigError(f"{path} exceeds the local character limit")
    try:
        return _load_strict_json(text)
    except json.JSONDecodeError as exc:
        raise LabConfigError(
            f"invalid JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from None
    except ValueError as exc:  # a duplicate key or a malformed string; fixed messages
        raise LabConfigError(f"invalid JSON in {path}: {exc}") from None


def _emit(payload: dict[str, Any], args: argparse.Namespace) -> None:
    if args.payload is not None:
        args.payload.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    if args.html is not None:
        from vietquant.viz import write_dashboard

        write_dashboard(payload, args.html)


def _print(report: object) -> None:
    print(json.dumps(report, ensure_ascii=True, sort_keys=True, allow_nan=False, default=str))


def run_lab(args: argparse.Namespace) -> int:
    """Dispatch a lab subcommand; invalid input exits 2 with a one-line message.

    The message names the file, the config field or the CSV line. Any other error gives a
    fixed message, since its text may quote a value of the config.
    """
    from vietquant import lab
    from vietquant.market.spec import book_spec

    try:
        if args.lab_command == "backtest":
            config = _read_config(args.config)
            if args.card is not None:
                from vietquant.distribution import needs_agents

                with needs_agents("--card"):
                    from vietquant.card import Meter
                    from vietquant.cli.card import lab_card_from_run

                with Meter() as meter:
                    run = lab.run_backtest_config(config, base_dir=args.config.parent)
                lab_card_from_run(run, config, args.config, lang=args.lang, meter=meter).write(
                    args.card
                )
            else:
                run = lab.run_backtest_config(config, base_dir=args.config.parent)
            _emit(run.payload, args)
            _print(run.summary)
        elif args.lab_command == "book":
            raw = _read_config(args.config)
            if raw is not None and not isinstance(raw, dict):
                raise lab.LabConfigError("config must be an object")
            config = dict(lab.DEMO_BOOK if raw is None else raw)
            if args.seed is not None:
                config["seed"] = args.seed
            if args.duration is not None:
                config["duration_s"] = args.duration
            spec = book_spec(config)
            payload = lab.book_payload(spec, lab.run_book(spec))
            _emit(payload, args)
            _print({"title": payload["title"], "metrics": payload["metrics"]})
        elif args.lab_command == "demo":
            entries = lab.run_demo(args.out)
            index = args.out / "index.html"
            _print({"index": str(index), "dashboards": [entry["href"] for entry in entries]})
            if args.open:
                webbrowser.open(index.resolve().as_uri())
        elif args.lab_command == "live":
            return _serve_live(args)
        elif args.lab_command == "synth":
            _write_synthetic(args)
        elif args.lab_command == "mm-eval":
            _print(
                lab.evaluate_market_making(
                    episodes=args.episodes, seed=args.seed, episode_s=args.episode_s
                )
            )
        else:
            _print(lab.strategy_catalog())
    except OSError as exc:
        print(f"vietquant: error: {_file_error(exc)}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        from vietquant.markets.rulebook import RulebookDateError

        shown = (lab.LabConfigError, RulebookDateError)
        message = str(exc) if isinstance(exc, shown) else "invalid lab input"
        print(f"vietquant: error: {message}", file=sys.stderr)
        return 2
    return 0


def _serve_live(args: argparse.Namespace) -> int:
    import tempfile

    from vietquant import lab
    from vietquant.app import AppServer
    from vietquant.market.spec import book_spec

    config = _read_config(args.config) or lab.DEMO_BOOK
    spec = book_spec(config)
    # The page needs no workspace; a scratch one keeps ~/.vietquant untouched.
    with tempfile.TemporaryDirectory(prefix="vietquant-live-") as workspace:
        server = AppServer(port=args.port, workspace=Path(workspace), live=(spec, args.speed))
        url = f"{server.url}live"
        print(f"VietQuant live order book: {url}  (Ctrl+C to stop)", file=sys.stderr)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        finally:
            server.shutdown()
    return 0


def _write_synthetic(args: argparse.Namespace) -> None:
    from vietquant.data.bars import write_bars_csv
    from vietquant.data.spec import load_data

    symbols = [item for item in args.symbols.split(",") if item]
    loaded = load_data(
        {
            "synthetic": {
                "symbols": symbols,
                "periods": args.periods,
                "seed": args.seed,
                "start": args.start,
            }
        }
    )
    bars = [
        bar
        for symbol in loaded.data.symbols
        for ts in loaded.data.series(symbol, "close")[0]
        if (bar := loaded.data.bar(symbol, ts)) is not None
    ]
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        write_bars_csv(bars, stream)
    _print({"path": str(args.out), "symbols": list(loaded.data.symbols), "bars": len(bars)})
