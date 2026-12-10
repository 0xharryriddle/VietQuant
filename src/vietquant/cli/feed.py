"""``vietquant feed init|publish|close|sign|verify|track|show``: the pre-registered signal feed.

``vietquant feed`` also holds ``record`` and ``tail`` (market-data streams, ``cli/live.py``);
:func:`add_feed_parser` adds the signal-feed commands to that parser when it exists.  Signals are
statistical exposures, not advice; the log is append-only and hash-chained
(``docs/signal-feed.md``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SIGNAL_COMMANDS = ("init", "publish", "close", "sign", "verify", "track", "show")


def _actions(feed: argparse.ArgumentParser) -> argparse._SubParsersAction:
    for action in feed._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return feed.add_subparsers(dest="feed_command", required=True)


def add_feed_parser(commands: argparse._SubParsersAction) -> None:
    """Add the signal-feed subcommands to ``feed`` (created when absent)."""
    feed = commands.choices.get("feed")
    if feed is None:
        feed = commands.add_parser("feed", help="pre-registered, tamper-evident signal feed")
    actions = _actions(feed)

    def common(sub: argparse.ArgumentParser, *, at: bool = True) -> None:
        sub.add_argument("log", type=Path, help="feed log (JSONL)")
        if at:
            sub.add_argument("--at", help="time with UTC offset, e.g. 2026-12-03T09:30:00+07:00")

    init = actions.add_parser("init", help="create a feed log")
    common(init)
    init.add_argument("--name", required=True, help="feed name (letters, digits, . _ -)")
    init.add_argument("--lang", choices=("vi", "en"), default="en")
    init.add_argument("--description", default="")

    pub = actions.add_parser("publish", help="append a signal (a target exposure in [-1, 1])")
    common(pub)
    pub.add_argument("--id", dest="signal_id", required=True)
    pub.add_argument("--instrument", required=True)
    pub.add_argument("--exposure", type=float, required=True, help="target exposure, -1 to 1")
    pub.add_argument("--horizon-days", type=int, required=True)
    pub.add_argument("--rationale", required=True, help="why, in statistical terms")
    pub.add_argument("--card", type=Path, required=True, help="Research Card behind the signal")

    close = actions.add_parser("close", help="append the close of an open signal")
    common(close)
    close.add_argument("--id", dest="signal_id", required=True)
    close.add_argument("--price", type=float, required=True)

    sign = actions.add_parser("sign", help="sign the chain head with ssh-keygen -Y sign")
    common(sign, at=False)
    sign.add_argument("--key", type=Path, required=True, help="SSH private key (no passphrase)")

    verify = actions.add_parser("verify", help="check the hash chain and the open/close rules")
    common(verify, at=False)
    verify.add_argument("--expect-head", help="head hash published elsewhere; must be in the chain")
    verify.add_argument("--allowed-signers", type=Path, help="ssh allowed_signers file")
    verify.add_argument("--principal", help="signer identity in the allowed_signers file")
    verify.add_argument("--json", action="store_true")

    track = actions.add_parser("track", help="realized track record from a price CSV, as a card")
    common(track, at=False)
    track.add_argument("--prices", type=Path, required=True, help="price CSV (date + instruments)")
    track.add_argument("--out", type=Path, help="card file (.json, .md or .html); default: print")

    show = actions.add_parser("show", help="print the feed's signals and state")
    common(show, at=False)
    show.add_argument("--json", action="store_true")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_feed_command(args: argparse.Namespace) -> int:
    """Dispatch a signal-feed subcommand; invalid input exits 2, a failed check exits 1."""
    from vietquant.card.model import CardError

    try:
        return _HANDLERS[args.feed_command](args)
    except OSError as exc:
        return _fail(f"{exc.filename or 'file'}: {exc.strerror}")
    except (ValueError, CardError) as exc:
        return _fail(str(exc) or "invalid input")


def _init(args: argparse.Namespace) -> int:
    from vietquant.feed import init_feed

    entry = init_feed(
        args.log, name=args.name, lang=args.lang, description=args.description, at=args.at
    )
    print(f"created {args.log}\nhead {entry['sha256']}")
    return 0


def _publish(args: argparse.Namespace) -> int:
    from vietquant.card.model import load_card
    from vietquant.feed import publish_signal

    entry = publish_signal(
        args.log, signal_id=args.signal_id, instrument=args.instrument, exposure=args.exposure,
        horizon_days=args.horizon_days, rationale=args.rationale, card=load_card(args.card),
        at=args.at,
    )  # fmt: skip
    print(f"published {entry['signal_id']} at {entry['at']}\nhead {entry['sha256']}")
    return 0


def _close(args: argparse.Namespace) -> int:
    from vietquant.feed import close_signal

    entry = close_signal(args.log, signal_id=args.signal_id, price=args.price, at=args.at)
    print(f"closed {entry['signal_id']} at {entry['at']}\nhead {entry['sha256']}")
    return 0


def _sign(args: argparse.Namespace) -> int:
    from vietquant.feed import sign_head

    out = sign_head(args.log, args.key)
    print(f"wrote {out}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    from vietquant.feed import verify_feed, verify_signature

    result = verify_feed(args.log, expect_head=args.expect_head)
    signature = None
    if args.allowed_signers or args.principal:
        if not (args.allowed_signers and args.principal):
            return _fail("--allowed-signers and --principal go together")
        signature = verify_signature(args.log, args.allowed_signers, args.principal)
    # "skipped" means nothing was checked; a caller that named the signers wants a verdict
    ok = result.ok and (signature is None or signature[0] == "valid")
    if args.json:
        payload = result.to_dict()
        if signature:
            payload["signature"] = {"status": signature[0], "detail": signature[1]}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        state = "ok" if result.ok else "FAILED"
        print(f"chain: {state} · {result.entries} entries · {result.signals} signals · "
              f"{result.closed} closed · {len(result.open_signals)} open")  # fmt: skip
        print(f"head {result.head}")
        for problem in result.problems:
            print(f"problem: {problem}")
        for note in result.notes:
            print(f"note: {note}")
        if signature:
            print(f"signature: {signature[0]} ({signature[1]})")
    return 0 if ok else 1


def _track(args: argparse.Namespace) -> int:
    from vietquant.card.render import to_markdown
    from vietquant.feed import track_card

    command = f"vietquant feed track {args.log} --prices {args.prices}" + (
        f" --out {args.out}" if args.out else ""
    )
    card = track_card(args.log, args.prices, command=command)
    if args.out is None:
        print(to_markdown(card), end="")
    else:
        card.write(args.out)
        print(f"wrote {args.out}\ncard {card.id}")
    return 0


def _show(args: argparse.Namespace) -> int:
    from vietquant.feed import feed_state

    state = feed_state(args.log)
    ver = state["verification"]
    if args.json:
        print(json.dumps({"verification": ver.to_dict(), "init": state["init"],
                          "signals": state["signals"]}, indent=2, ensure_ascii=False))  # fmt: skip
        return 0
    init = state["init"]
    print(f"{init['name']} ({init['lang']}) · {ver.entries} entries · head {ver.head[:16]}…")
    print(init["disclaimer"])
    for sig in state["signals"].values():
        close = sig["close"]
        status = f"closed {close['at']} at {close['price']:g}" if close else "open"
        print(f"{sig['signal_id']:<14} {sig['instrument']:<10} exposure {sig['exposure']:+.2f} "
              f"{sig['horizon_days']}d  {sig['at']}  {status}  card {sig['card_id']}")  # fmt: skip
    return 0


_HANDLERS = {
    "init": _init, "publish": _publish, "close": _close, "sign": _sign,
    "verify": _verify, "track": _track, "show": _show,
}  # fmt: skip
