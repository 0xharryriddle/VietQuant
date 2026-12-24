"""``vietquant bot …``: run a chat bot that operates trading sessions and research.

* ``bot telegram CONFIG``: start the Telegram bot (token from the variable named in
  ``telegram.token_env``, default ``VQ_TELEGRAM_TOKEN``).
* ``bot check CONFIG``: validate the config and every session's node config; with ``--online``
  also check the token with ``getMe``.
* ``bot health CONFIG``: exit 0 when the bot running with this config is alive and its
  sessions get market data (a container health check), 1 otherwise.

The token comes from the variable named by ``telegram.token_env``, or from the file named by
the same variable with ``_FILE`` appended (``VQ_TELEGRAM_TOKEN_FILE=/run/secrets/...``).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vietquant.bot.config import BotConfig, SessionSpec


def add_bot_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``bot`` and its subcommands on the top-level parser."""
    bot = commands.add_parser(
        "bot", help="chat bot (Telegram) that runs and watches sessions and research"
    )
    actions = bot.add_subparsers(dest="bot_command", required=True)
    tg = actions.add_parser("telegram", help="run the Telegram bot")
    tg.add_argument("config", type=Path, help="bot config (JSON)")
    tg.add_argument(
        "--allow-live",
        action="store_true",
        help="allow live sessions (also needs allow_live in the config and "
        "VIETQUANT_ALLOW_MAINNET=1)",
    )
    tg.add_argument(
        "--setup",
        action="store_true",
        help="answer /whoami with the sender's ids and nothing else (to fill in users)",
    )
    tg.add_argument("--env-file", type=Path, help="read KEY=VALUE lines into the environment")
    tg.add_argument(
        "--drop-pending",
        action="store_true",
        help="discard updates that arrived while the bot was down",
    )
    tg.add_argument("--log-level", default="INFO", help="logging level (default INFO)")
    check = actions.add_parser("check", help="validate a bot config and its session configs")
    check.add_argument("config", type=Path)
    check.add_argument("--env-file", type=Path, help="read KEY=VALUE lines into the environment")
    check.add_argument("--online", action="store_true", help="also check the token with getMe")
    health = actions.add_parser(
        "health", help="exit 0 if the bot running with this config is alive (health checks)"
    )
    health.add_argument("config", type=Path)
    health.add_argument(
        "--max-age",
        type=float,
        default=60.0,
        help="oldest heartbeat accepted, in seconds (default 60; the bot writes one every 15)",
    )
    health.add_argument(
        "--max-silence",
        type=float,
        default=600.0,
        help="longest a running session's market data may be silent, in seconds (default 600)",
    )


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def load_env_file(path: Path, environ: dict[str, str] | None = None) -> list[str]:
    """Set ``KEY=VALUE`` lines of ``path`` (``#`` comments, optional quotes, ``export``) that
    are not set already; returns the names set (never the values)."""
    env = os.environ if environ is None else environ
    names = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key.isidentifier():  # the line may be a pasted secret: never echo it
            raise ValueError(f"{path}:{number}: not a KEY=VALUE line")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key not in env:
            env[key] = value
            names.append(key)
    return names


def read_token(name: str, environ: dict[str, str] | None = None) -> str | None:
    """The token in ``$name``, else in the file named by ``$name_FILE`` (a Docker or Kubernetes
    secret); surrounding whitespace is dropped.  ``None`` when neither is set."""
    env = os.environ if environ is None else environ
    token = env.get(name)
    if token:
        return token.strip()
    file = env.get(name + "_FILE")
    if not file:
        return None
    try:
        token = Path(file).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"${name}_FILE: cannot read {file}: {exc.strerror}") from None
    return token or None


def run_bot(args: argparse.Namespace) -> int:
    from vietquant.bot.config import BotConfig, BotConfigError

    try:
        if getattr(args, "env_file", None) is not None:
            load_env_file(args.env_file)
        setup = getattr(args, "setup", False) or args.bot_command == "health"
        config = BotConfig.load(args.config, setup=setup)
        token = None if args.bot_command == "health" else read_token(config.token_env)
    except (BotConfigError, ValueError, OSError) as exc:
        return _fail(str(exc))
    if args.bot_command == "health":
        from vietquant.bot.core import health

        problem = health(config, max_age_s=args.max_age, max_silence_s=args.max_silence)
        print(problem or "ok")
        return 1 if problem else 0
    if args.bot_command == "check":
        return _check(config, token, args.online)
    return _telegram(config, token, args)


def _check(
    config: BotConfig,
    token: str | None,
    online: bool,
    *,
    rest_urls: Mapping[str, str] | None = None,
) -> int:
    from vietquant.bot.config import tunable_warnings
    from vietquant.runtime.node import TradingNode
    from vietquant.runtime.nodeconfig import NodeConfigError

    problems = 0
    for name, spec in config.sessions.items():
        try:
            TradingNode(spec.config, base_dir=spec.base_dir, allow_live=spec.mode == "live")
            print(f"session {name}: {spec.mode}, {len(spec.instruments)} instruments, ok")
        except NodeConfigError as exc:
            problems += 1
            print(f"session {name}: {exc}")
        warnings = list(spec.warnings)
        if online:
            warnings += [
                w
                for w in tunable_warnings(spec.config, spec.tunable, _mids(spec, rest_urls))
                if w not in warnings
            ]
        for warning in warnings:
            print(f"session {name}: warning: {warning}")
    roles = ", ".join(f"{u}={r}" for u, r in sorted(config.users.items()))
    print(f"users: {roles or '(none)'}; alerts to {list(config.alert_chats)}")
    print(f"token: ${config.token_env} {'set' if token else 'NOT SET'}")
    if online:
        if not token:
            return _fail(f"${config.token_env} is not set")
        from vietquant.bot.telegram import TelegramApi, TelegramError

        try:
            me = TelegramApi(token, api_base=config.api_base).call("getMe")
        except TelegramError as exc:
            return _fail(f"getMe failed: {exc}")
        print(f"bot: @{me.get('username')} (id {me.get('id')})")
    return 1 if problems else 0


def _mids(spec: SessionSpec, rest_urls: Mapping[str, str] | None = None) -> dict[str, Decimal]:
    """Mid prices of the session's instruments from one keyless REST call each (the notional
    check of ``bot check --online``); an instrument whose quote cannot be read is left out.
    ``rest_urls`` maps ``hyperliquid`` / ``binance`` to a replacement REST host."""
    from vietquant.bot.research import market_snapshot

    urls = rest_urls or {}
    mids: dict[str, Decimal] = {}
    venues = {"HYPERLIQUID": "hyperliquid", "BINANCE_USDM": "binance"}
    for instrument in spec.instruments:
        venue, _, symbol = instrument.partition(":")
        key = venues.get(venue)
        if key is None:
            continue
        try:
            part = market_snapshot(
                symbol, hyperliquid_url=urls.get("hyperliquid"), binance_url=urls.get("binance")
            )[key]
        except Exception:
            continue
        mid = (part or {}).get("mid")
        if mid is not None:
            mids[instrument] = Decimal(str(mid))
    return mids


def _telegram(config: BotConfig, token: str | None, args: argparse.Namespace) -> int:
    from vietquant.adapters import _dns
    from vietquant.bot.core import Bot, BotLockError
    from vietquant.bot.sessions import SessionManager
    from vietquant.bot.telegram import TelegramError, TelegramTransport
    from vietquant.bot.text import t

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not token:
        return _fail(
            f"set the bot token in ${config.token_env} or ${config.token_env}_FILE "
            "(or pass --env-file)"
        )
    _dns.install()  # feeds reconnect and alerts go out through a resolver outage

    async def main() -> str | None:
        lang = config.lang

        def late_notice(chat: int | str, count: int, longest_s: float) -> str:
            return t(lang, "alerts_delayed", count=count, minutes=max(1, round(longest_s / 60)))

        transport = TelegramTransport(
            token,
            api_base=config.api_base,
            poll_timeout_s=config.poll_timeout_s,
            drop_pending=args.drop_pending,
            outbox=config.state_dir / "outbox.jsonl",
            late_notice=late_notice,
        )
        sessions = SessionManager(config, allow_live=args.allow_live)
        bot = Bot(config, transport, sessions=sessions, setup=args.setup)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, bot.request_stop)
            except (NotImplementedError, RuntimeError):
                pass
        usr1 = getattr(signal, "SIGUSR1", None)  # the emergency stop: pause every session
        if usr1 is not None:
            try:
                loop.add_signal_handler(usr1, bot.on_signal_kill)
            except (NotImplementedError, RuntimeError):
                pass
        await bot.run()
        return transport.fatal

    try:
        fatal = asyncio.run(main())
    except TelegramError as exc:
        return _fail(f"Telegram refused the bot: {exc}")
    except BotLockError as exc:
        return _fail(str(exc))
    if fatal:  # a supervisor sees a failure, not a clean stop
        return _fail(fatal)
    return 0
