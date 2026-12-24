"""``vietquant live …`` and ``vietquant feed …``: run the event runtime and record feeds.

* ``live run CONFIG``: backtest, paper or live session from a node config (``--mode`` overrides
  the config; ``live`` mode also needs ``--live`` and the config's explicit acknowledgement).
* ``live replay CONFIG``: run the config's ``replay`` section as a deterministic backtest.
* ``live audit RECORDING``: check a recording made with ``record.kinds: "all"`` against the
  session invariants of :mod:`vietquant.runtime.audit`.
* ``feed record PROVIDER``: stream a provider's events into a JSONL directory.
* ``feed tail PROVIDER``: print a provider's events as JSON lines.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import sys
from pathlib import Path
from typing import Any

from vietquant.distribution import extra_install_command


def add_live_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``live`` and its subcommands on the top-level parser."""
    live = commands.add_parser(
        "live", help="run strategies on the event runtime: backtest, paper or live"
    )
    actions = live.add_subparsers(dest="live_command", required=True)

    run = actions.add_parser("run", help="run a node config (default mode: the config's)")
    run.add_argument("config", type=Path)
    run.add_argument(
        "--mode", choices=("backtest", "paper", "testnet", "live"), help="override config mode"
    )
    run.add_argument(
        "--live",
        action="store_true",
        help="allow real orders (mode live also needs i_understand_this_sends_real_orders)",
    )
    run.add_argument("--duration", type=float, help="stop a paper/live session after N seconds")
    run.add_argument("--json", action="store_true", help="print the summary as JSON")
    run.add_argument("--html", type=Path, help="write the runtime dashboard to this file")

    kill = actions.add_parser(
        "kill", help="trip, inspect or reset the kill switch of the node that runs a config"
    )
    kill.add_argument("config", type=Path)
    kill.add_argument(
        "--reason",
        help="why (recorded in the state file for a kill, in the audit file for --reset)",
    )
    kill.add_argument(
        "--mode",
        choices=("backtest", "paper", "testnet", "live"),
        help="the mode the node was started in (its --mode, else the config's): it decides "
        "the default state and trigger files; applies to --status and --reset too",
    )
    group = kill.add_mutually_exclusive_group()
    group.add_argument(
        "--status", action="store_true", help="print the state file; exit 3 if armed"
    )
    group.add_argument(
        "--reset",
        action="store_true",
        help="clear state and trigger file after checking the account (appended to the audit "
        "file first; nothing is cleared when it cannot be written)",
    )

    replay = actions.add_parser("replay", help="run the config's replay section as a backtest")
    replay.add_argument("config", type=Path)
    replay.add_argument("--json", action="store_true", help="print the summary as JSON")
    replay.add_argument("--html", type=Path, help="write the runtime dashboard to this file")

    audit = actions.add_parser(
        "audit",
        help="check a recorded session (orders, fills, positions, cash) against its invariants",
    )
    audit.add_argument("recording", type=Path, nargs="+", help="recorder directories or files")
    audit.add_argument(
        "--config",
        type=Path,
        help="the node config of the session: initial cash, risk limits, references",
    )
    audit.add_argument(
        "--provider-rules",
        action="store_true",
        help="read tick, lot and fees from the venues' public APIs to check every fee",
    )
    audit.add_argument(
        "--fill-window",
        type=float,
        default=0.0,
        metavar="S",
        help="seconds a paper venue may stamp a fill after its market event (paper: 0.25)",
    )
    audit.add_argument(
        "--match-clock",
        choices=("exchange", "arrival"),
        help="clock the venue matched on (default: the config's, else told from the recording)",
    )
    audit.add_argument("--json", action="store_true", help="print the report as JSON")


def add_feed_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``feed`` and its subcommands on the top-level parser."""
    feed = commands.add_parser("feed", help="record or tail a market-data provider's live stream")
    actions = feed.add_subparsers(dest="feed_command", required=True)
    for name, text in (("record", "write events to JSONL files"), ("tail", "print events")):
        sub = actions.add_parser(name, help=text)
        sub.add_argument("provider", help="provider name (see `vietquant providers`)")
        sub.add_argument("--symbols", required=True, help="comma-separated provider symbols")
        sub.add_argument(
            "--channels",
            default="trades",
            help="comma-separated: trades,quotes,book,bars,status,funding",
        )
        sub.add_argument("--duration", type=float, help="stop after N seconds")
        sub.add_argument(
            "--option",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="provider constructor option (repeatable; values are strings)",
        )
        if name == "record":
            sub.add_argument("--out", type=Path, required=True, help="output directory")
            sub.add_argument("--gzip", action="store_true", help="gzip the JSONL files")
            sub.add_argument(
                "--kinds", help="comma-separated event kinds to keep (default: market data)"
            )
        else:
            sub.add_argument("--limit", type=int, help="stop after N events")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _load_config(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc.strerror}") from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def run_live(args: argparse.Namespace) -> int:
    """Dispatch ``live`` (and ``feed``) subcommands; invalid input exits 2 with a message."""
    if getattr(args, "command", None) == "feed":
        return run_feed(args)
    from vietquant.adapters.base import AdapterError
    from vietquant.runtime.nodeconfig import NodeConfigError

    try:
        return _LIVE_HANDLERS[args.live_command](args)
    except ModuleNotFoundError as exc:
        return _fail(
            f"this command needs the optional package {exc.name!r}: {extra_install_command('live')}"
        )
    except (NodeConfigError, AdapterError, ValueError, OSError) as exc:
        return _fail(str(exc))


def run_feed(args: argparse.Namespace) -> int:
    from vietquant.adapters.base import AdapterError

    try:
        return _FEED_HANDLERS[args.feed_command](args)
    except ModuleNotFoundError as exc:
        return _fail(
            f"this command needs the optional package {exc.name!r}: {extra_install_command('live')}"
        )
    except (AdapterError, ValueError, OSError) as exc:
        return _fail(str(exc))


def _print_result(result: Any, as_json: bool) -> None:
    summary = result.summary()
    if as_json:
        print(json.dumps(summary, sort_keys=True))
        return
    print(f"mode: {summary['mode']}   events: {summary['events']}")
    print(f"orders: {summary['orders']} {summary['order_states']}   fills: {summary['fills']}")
    print(f"cash: {summary['cash']}   equity: {summary['equity']}   fees: {summary['fees']}")
    for instrument, quantity in summary["positions"].items():
        print(f"position {instrument}: {quantity}")
    if summary["warnings"] or summary["errors"]:
        print(f"log: {summary['warnings']} warnings, {summary['errors']} errors")
        problems = [log for log in result.logs if log.level in ("warning", "error")]
        for log in problems[:5]:
            print(f"  {log.level}: {log.message}")
        if len(problems) > 5:
            print(f"  … {len(problems) - 5} more (use --json for counts, record logs for all)")
    if summary["killed"]:
        print(f"KILL SWITCH ACTIVE: {summary['kill_reason']}")


class _PriceSink:
    """Collects bar closes and trade prices per instrument for the dashboard's price panel."""

    def __init__(self) -> None:
        self.prices: dict[str, list[tuple[int, Any]]] = {}

    def write(self, event: Any) -> None:
        from vietquant.runtime.events import BarEvent, TradeTick

        if isinstance(event, BarEvent):
            self.prices.setdefault(event.instrument, []).append((event.ts_event, event.close))
        elif isinstance(event, TradeTick) and not event.off_book:
            self.prices.setdefault(event.instrument, []).append((event.ts_event, event.price))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def _write_html(result: Any, prices: _PriceSink, path: Path) -> None:
    from vietquant.viz import node_payload, write_dashboard

    write_dashboard(node_payload(result, prices=prices.prices), path)
    print(f"dashboard: {path}")


def _run(args: argparse.Namespace) -> int:
    from vietquant.runtime.node import TradingNode

    config = _load_config(args.config)
    if args.duration is not None:
        if args.duration <= 0:
            raise ValueError("--duration must be positive")
        run = dict(config.get("run", {}))
        run["duration_s"] = args.duration
        config["run"] = run
    prices = _PriceSink()
    node = TradingNode(
        config,
        base_dir=args.config.parent,
        allow_live=args.live,
        mode=args.mode,
        sinks=[prices] if args.html else (),
    )
    if node.mode == "backtest":
        result = node.run()
    else:
        result = asyncio.run(node.run_live())
    _print_result(result, args.json)
    if args.html:
        _write_html(result, prices, args.html)
    return 3 if result.killed else 0


def _replay(args: argparse.Namespace) -> int:
    from vietquant.runtime.node import TradingNode

    prices = _PriceSink()
    node = TradingNode(
        _load_config(args.config),
        base_dir=args.config.parent,
        mode="backtest",
        sinks=[prices] if args.html else (),
    )
    result = node.run()
    _print_result(result, args.json)
    if args.html:
        _write_html(result, prices, args.html)
    return 0


def _options(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--option must look like KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def _feed_args(args: argparse.Namespace) -> tuple[Any, list[str], list[str]]:
    from vietquant.adapters import get_provider

    symbols = [s for s in args.symbols.split(",") if s]
    channels = [c for c in args.channels.split(",") if c]
    if not symbols or not channels:
        raise ValueError("--symbols and --channels must not be empty")
    if args.duration is not None and args.duration <= 0:
        raise ValueError("--duration must be positive")
    return get_provider(args.provider, **_options(args.option)), symbols, channels


async def _stream(
    provider: Any,
    symbols: list[str],
    channels: list[str],
    duration: float | None,
    sink: Any,
    limit: int | None = None,
    *,
    tick: Any = None,
    tick_s: float = 5.0,
) -> int:
    """Feed ``provider``'s events to ``sink`` until ``duration``, ``limit``, SIGINT or SIGTERM.

    ``tick`` (if given) is called every ``tick_s`` seconds by a timer of its own, so it also
    runs while the feed is quiet."""
    count = 0

    async def consume() -> None:
        nonlocal count
        async with contextlib.aclosing(provider.stream(symbols, channels)) as stream:
            async for event in stream:
                sink(event)
                count += 1
                if limit is not None and count >= limit:
                    return

    async def ticker() -> None:
        while True:
            await asyncio.sleep(tick_s)
            tick()

    loop = asyncio.get_running_loop()
    main = asyncio.ensure_future(asyncio.wait_for(consume(), timeout=duration))
    handled = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, main.cancel)
            handled.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass  # not the main thread, or a platform without signal handlers
    timer = asyncio.ensure_future(ticker()) if tick is not None else None
    try:
        await main
    except (TimeoutError, KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        for sig in handled:
            loop.remove_signal_handler(sig)
        if timer is not None:
            timer.cancel()
        await provider.close()
    return count


def _record(args: argparse.Namespace) -> int:
    from vietquant.runtime.events import EVENT_TYPES, MARKET_DATA
    from vietquant.runtime.recorder import SYNC_INTERVAL_S, JsonlSink

    provider, symbols, channels = _feed_args(args)
    kinds = {c.kind for c in MARKET_DATA} if not args.kinds else set(args.kinds.split(","))
    unknown = sorted(kinds - set(EVENT_TYPES))
    if unknown:
        raise ValueError(f"unknown event kinds {unknown}")
    sink = JsonlSink(args.out, compress=args.gzip)

    def write(event: Any) -> None:
        if event.kind in kinds:
            sink.write(event)

    try:
        # end the gzip members and fsync every few seconds, as a node's recorder does, so a
        # crash costs seconds of events; SIGINT and SIGTERM end the stream and close the sink
        asyncio.run(
            _stream(
                provider,
                symbols,
                channels,
                args.duration,
                write,
                tick=sink.sync,
                tick_s=SYNC_INTERVAL_S,
            )
        )
    finally:
        sink.close()
    print(f"recorded {sink.written} events to {args.out}")
    return 0


def _tail(args: argparse.Namespace) -> int:
    provider, symbols, channels = _feed_args(args)

    def show(event: Any) -> None:
        print(json.dumps(event.to_dict(), separators=(",", ":")), flush=True)

    asyncio.run(_stream(provider, symbols, channels, args.duration, show, args.limit))
    return 0


def _operator() -> str:
    """Who runs this command, for the audit file (``cli:<login>``)."""
    import getpass

    try:
        return f"cli:{getpass.getuser()}"
    except (OSError, KeyError, ImportError):
        return "cli"


def _kill(args: argparse.Namespace) -> int:
    import time

    from vietquant.runtime.killswitch import audit_path, read_state, request_kill, reset
    from vietquant.runtime.nodeconfig import killswitch_paths, legacy_killswitch_paths

    config = _load_config(args.config)
    state_file, trigger_file = killswitch_paths(config, base_dir=args.config.parent, mode=args.mode)
    legacy_state, legacy_trigger = legacy_killswitch_paths(
        config, base_dir=args.config.parent, mode=args.mode
    )
    unaddressed = (
        "this config and mode name no kill-switch files; pass --mode testnet|live if the "
        "node was started in that mode"
    )
    if args.status:
        if state_file is None:
            print(f"kill switch: unknown, {unaddressed}")
            return 0
        armed = False
        shared = " (directory-wide file of an earlier version)"
        for path, label in ((state_file, ""), (legacy_state, shared)):
            state = None if path is None else read_state(path)
            if state is None:
                if not label:
                    print(f"kill switch: clear ({state_file})")
                continue
            armed = armed or state.armed
            word = "ARMED" if state.armed else "clear"
            print(f"kill switch: {word} [{state.code}] {state.reason}{label}")
        for path in (trigger_file, legacy_trigger):
            if path is not None and path.exists():
                armed = True
                print(f"kill request pending: {path}")
        return 3 if armed else 0
    if args.reset:
        if state_file is None and trigger_file is None:
            print(f"nothing to reset: {unaddressed}")
            return 0
        now, by, why = time.time_ns(), _operator(), args.reason or ""
        audit = audit_path(state_file, trigger_file)
        old_state = None if legacy_state is None else read_state(legacy_state)
        earlier = [
            str(path)
            for path, armed in (
                (legacy_state, old_state is not None and old_state.armed),
                (legacy_trigger, legacy_trigger is not None and legacy_trigger.exists()),
            )
            if armed
        ]
        try:
            previous = reset(
                state_file,
                trigger_file,
                now,
                by=by,
                reason=why,
                more_states=(legacy_state,),
                more_requests=(legacy_trigger,),
            )
        except OSError as exc:
            print(
                f"kill switch reset failed ({exc.strerror or exc}); the switch stays armed (the "
                f"audit line goes first to {audit}, then the request files are removed, then the "
                "state file is cleared): check with --status",
                file=sys.stderr,
            )
            return 1
        if earlier:
            print(f"shared kill-switch files of an earlier version cleared: {', '.join(earlier)}")
        print(
            f"kill switch reset by {by} (was armed: {previous.reason}); audit: {audit}"
            if previous
            else "kill switch was not armed"
        )
        return 0
    if trigger_file is None:
        raise ValueError(
            "this config has no killswitch.trigger_file: set it, or pass --mode testnet|live "
            "(the mode the node runs in)"
        )
    created = request_kill(trigger_file, args.reason or "vietquant live kill", time.time_ns())
    print(
        f"kill requested: {trigger_file}"
        if created
        else f"a kill request is already pending: {trigger_file}"
    )
    return 0


def _audit(args: argparse.Namespace) -> int:
    from vietquant.runtime.audit import audit_recording, options_from_config

    options: dict[str, Any] = {}
    config: dict[str, Any] = {}
    if args.config is not None:
        config = _load_config(args.config)
        options = options_from_config(config)
    if args.provider_rules:
        from vietquant.adapters.rules import provider_rules

        names: list[str] = []
        for entry in config.get("strategies", []):
            names += [n for n in entry.get("instruments", []) if n not in names]
        if not names:
            raise ValueError("--provider-rules needs --config with strategy instruments")
        options["rules"] = provider_rules(names)
    if args.fill_window < 0:
        raise ValueError("--fill-window must be >= 0")
    if args.match_clock:
        options["match_clock"] = args.match_clock
    report = audit_recording(args.recording, fill_window_s=args.fill_window, **options)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.format_text())
    return 0 if report.ok else 1


_LIVE_HANDLERS = {"run": _run, "kill": _kill, "replay": _replay, "audit": _audit}
_FEED_HANDLERS = {"record": _record, "tail": _tail}
