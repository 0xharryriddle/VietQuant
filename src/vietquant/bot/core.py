"""The bot: commands, roles, confirmations, alerts, reports and dashboards over a chat transport.

The core is transport-neutral.  A transport delivers raw updates to :meth:`Bot.on_updates`
and offers ``send``, ``edit``, ``answer``, ``send_file`` and ``set_commands``
(:class:`~vietquant.bot.telegram.TelegramTransport` is the one that ships).  Everything here
runs on one asyncio loop, the same loop as the trading sessions, and keeps each handler short:
long work goes to research jobs in child processes.

Safety rules the code enforces:

* only users listed in the config are answered, each with a role (``viewer`` < ``trader`` <
  ``admin``), and only in a private chat with the bot or a group listed in ``group_chats``;
* a command that adds risk (start, resume, tune, A/B, flatten) asks for a button press by the
  same user within ``confirm_s``; commands that cut risk (pause, kill-all, stop) act at once;
* a command that waited in Telegram's queue longer than ``stale_command_s`` (the bot was down)
  is not executed if it changes anything;
* live sessions need the ``admin`` role for every risk-adding command, and can only start when
  the bot was launched with ``--allow-live``, the config says ``"allow_live": true`` and
  ``VIETQUANT_ALLOW_MAINNET=1`` (the node then applies its own live checks);
* every command, its outcome and who sent it go to ``audit.jsonl`` in the state directory.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from vietquant.bot import views
from vietquant.bot.config import ROLES, BotConfig
from vietquant.bot.research import Job, Jobs, market_snapshot
from vietquant.bot.sessions import Session, SessionError, SessionManager
from vietquant.bot.text import esc, num, pre, qty, split, t, table

__all__ = ["Bot", "Command", "Transport"]

log = logging.getLogger("vietquant.bot")

_RANK = {role: i for i, role in enumerate(ROLES)}


class Transport(Protocol):
    """What the core needs from a chat platform."""

    name: str

    def send(
        self,
        chat: int | str,
        text: str,
        *,
        buttons: Sequence[Sequence[tuple[str, str]]] | None = None,
        silent: bool = False,
        urgent: bool = False,
    ) -> Awaitable[Any]: ...

    def edit(
        self,
        chat: int | str,
        message_id: int,
        text: str,
        *,
        buttons: Sequence[Sequence[tuple[str, str]]] | None = None,
    ) -> Awaitable[Any]: ...

    def answer(self, callback_id: str, text: str = "", *, alert: bool = False) -> None: ...

    def send_file(
        self,
        chat: int | str,
        name: str,
        data: bytes,
        *,
        caption: str = "",
        photo: bool = False,
        silent: bool = False,
    ) -> Awaitable[Any]: ...

    def set_commands(self, commands: Sequence[tuple[str, str]]) -> Awaitable[Any]: ...


@dataclass
class Context:
    bot: Bot
    user: int
    role: str
    chat: int
    command: str
    args: list[str]
    rest: str
    date: int

    async def reply(self, text: str, **kwargs: Any) -> Any:
        last = None
        for piece in split(text):
            last = await self.bot.transport.send(self.chat, piece, **kwargs)
        return last

    def t(self, key: str, **fields: Any) -> str:
        return t(self.bot.config.lang, key, **fields)


Handler = Callable[[Context], Awaitable[None]]


@dataclass(frozen=True)
class Command:
    name: str
    handler: Handler
    role: str
    usage: str
    help_vi: str
    help_en: str
    mutating: bool = False


@dataclass
class _Pending:
    user: int
    chat: int
    what: str
    action: Callable[[], Awaitable[str]]
    expires: float
    command: str


@dataclass
class _Dashboard:
    session: str
    message_id: int
    until: float
    last: str = ""


@dataclass
class _Stats:
    started: float = field(default_factory=time.monotonic)
    commands: int = 0
    denied: int = 0
    strangers: int = 0
    errors: int = 0


class Bot:
    """Wire a transport, the sessions and the research jobs together (see the module docs)."""

    def __init__(
        self,
        config: BotConfig,
        transport: Transport,
        *,
        sessions: SessionManager | None = None,
        jobs: Jobs | None = None,
        setup: bool = False,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.transport = transport
        self.setup = setup
        self.clock = clock
        self.sessions = sessions or SessionManager(config, notify=self._on_session_event)
        if sessions is not None:
            sessions.notify = self._on_session_event
        config.state_dir.mkdir(parents=True, exist_ok=True)
        self.jobs = jobs or Jobs(
            config.state_dir / "jobs",
            timeout_s=config.research_timeout_s,
            max_jobs=config.research_jobs,
            hide_env=(config.token_env, config.token_env + "_FILE"),
        )
        self.jobs.on_done = self._on_job_done
        self._pending: dict[str, _Pending] = {}
        self._dashboards: dict[int, _Dashboard] = {}
        self._rate: dict[int, deque[float]] = {}
        self._muted: set[int] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._audit = _open_log(config.state_dir / "audit.jsonl")
        self._stop = asyncio.Event()
        self._stopping = False
        self.stats = _Stats()
        self.commands: dict[str, Command] = {}
        self._register()
        self._load_state()

    # -- registration -----------------------------------------------------------------------------

    def _add(
        self,
        name: str,
        handler: Handler,
        role: str,
        usage: str,
        help_vi: str,
        help_en: str,
        *,
        mutating: bool = False,
    ) -> None:
        self.commands[name] = Command(name, handler, role, usage, help_vi, help_en, mutating)

    def _register(self) -> None:
        a = self._add
        a("start", self.cmd_start, "viewer", "/start", "chào và vai trò", "greeting and role")
        a("help", self.cmd_help, "viewer", "/help", "danh sách lệnh", "the commands")
        a("whoami", self.cmd_whoami, "viewer", "/whoami", "user id và chat id", "your ids")
        a("ping", self.cmd_ping, "viewer", "/ping", "bot còn sống?", "is the bot alive")
        a("sessions", self.cmd_sessions, "viewer", "/sessions", "các phiên", "the sessions")
        a("status", self.cmd_status, "viewer", "/status [phiên]", "tình trạng", "status")
        a("pnl", self.cmd_pnl, "viewer", "/pnl [phiên]", "lãi lỗ chi tiết", "P&L breakdown")
        a("pos", self.cmd_pos, "viewer", "/pos [phiên]", "vị thế", "positions")
        a("orders", self.cmd_orders, "viewer", "/orders [phiên]", "lệnh đang chờ", "open orders")
        a("fills", self.cmd_fills, "viewer", "/fills [phiên] [n]", "fill gần nhất", "recent fills")
        a(
            "markouts",
            self.cmd_markouts,
            "viewer",
            "/markouts [phiên]",
            "edge lúc khớp và markout 1/10/60 s",
            "edge at fill and 1/10/60 s markouts",
        )
        a(
            "latency",
            self.cmd_latency,
            "viewer",
            "/latency [phiên]",
            "độ trễ feed, lệnh, vòng lặp",
            "feed, order and loop latency",
        )
        a("lead", self.cmd_lead, "viewer", "/lead [phiên]", "sàn nào đi trước", "lead-lag")
        a("params", self.cmd_params, "viewer", "/params [phiên]", "tham số", "parameters")
        a("chart", self.cmd_chart, "viewer", "/chart [phiên]", "đồ thị equity", "equity chart")
        a(
            "dash",
            self.cmd_dash,
            "viewer",
            "/dash [phiên|off]",
            "bảng tự cập nhật",
            "live-updating dashboard",
        )
        a("alerts", self.cmd_alerts, "viewer", "/alerts on|off", "bật/tắt cảnh báo", "alerts")
        a(
            "run",
            self.cmd_run,
            "trader",
            "/run phiên [phút]",
            "chạy một phiên",
            "start a session",
            mutating=True,
        )
        a("stop", self.cmd_stop, "trader", "/stop phiên", "dừng phiên", "stop", mutating=True)
        a(
            "pause",
            self.cmd_pause,
            "trader",
            "/pause [phiên]",
            "tạm dừng (kill switch)",
            "pause (kill switch)",
            mutating=True,
        )
        a(
            "resume",
            self.cmd_resume,
            "trader",
            "/resume [phiên]",
            "chạy lại sau khi tạm dừng",
            "resume",
            mutating=True,
        )
        a(
            "flatten",
            self.cmd_flatten,
            "trader",
            "/flatten [phiên]",
            "tạm dừng và đóng vị thế",
            "pause and close positions",
            mutating=True,
        )
        a(
            "killall",
            self.cmd_killall,
            "trader",
            "/killall",
            "tạm dừng mọi phiên",
            "pause every session",
            mutating=True,
        )
        a(
            "set",
            self.cmd_set,
            "trader",
            "/set [phiên[:chiến_lược]] tham_số giá_trị",
            "chỉnh tham số",
            "tune a parameter",
            mutating=True,
        )
        a(
            "ab",
            self.cmd_ab,
            "trader",
            "/ab [phiên] tham_số A B [phút_mỗi_khối] [số_khối] | /ab status | /ab stop",
            "thử nghiệm A/B trực tiếp",
            "live A/B test",
            mutating=True,
        )
        a("price", self.cmd_price, "viewer", "/price BTC", "giá, sổ lệnh, funding", "market")
        a(
            "ask",
            self.cmd_ask,
            "viewer",
            "/ask câu hỏi",
            "Research Card cho một câu hỏi",
            "Research Card for a question",
        )
        a("recipes", self.cmd_recipes, "viewer", "/recipes", "công thức nghiên cứu", "recipes")
        a("recipe", self.cmd_recipe, "viewer", "/recipe tên", "chạy công thức", "run a recipe")
        a(
            "audit",
            self.cmd_audit,
            "viewer",
            "/audit [phiên]",
            "kiểm tra bản ghi phiên gần nhất",
            "audit the last recording",
        )
        a(
            "study",
            self.cmd_study,
            "viewer",
            "/study [phiên] [mã]",
            "nghiên cứu alpha trên bản ghi",
            "order-flow study of a recording",
        )
        a("jobs", self.cmd_jobs, "viewer", "/jobs", "job nghiên cứu", "research jobs")
        a("cancel", self.cmd_cancel, "trader", "/cancel số_job", "huỷ job", "cancel a job")

    def menu(self) -> list[tuple[str, str]]:
        lang = self.config.lang
        return [(c.name, c.help_vi if lang == "vi" else c.help_en) for c in self.commands.values()]

    # -- lifecycle ------------------------------------------------------------------------------

    async def run(self) -> None:
        """Start the transport and the background loops; return after :meth:`stop`."""
        start = getattr(self.transport, "start", None)
        if start is not None:
            await start(self.on_updates)
        if self.setup:  # only /whoami and /start answer; nothing runs, nothing is broadcast
            log.info("setup mode: send /whoami to the bot to learn your ids")
            await self._stop.wait()
            return
        with contextlib.suppress(Exception):
            await self.transport.set_commands(self.menu())
        self._spawn(self._alert_loop())
        self._spawn(self._dashboard_loop())
        self._spawn(self._heartbeat_loop())
        if self.config.report_every_min:
            self._spawn(self._report_loop())
        resumed = await self.sessions.resume_saved()
        for session in self.sessions.sessions.values():
            if session.spec.autostart and session.spec.mode != "live" and not session.running:
                try:
                    await self.sessions.start(session.name, by="autostart")
                except SessionError as exc:
                    log.warning("autostart %s failed: %s", session.name, exc.fields)
        lang = self.config.lang
        text = t(
            lang,
            "online",
            sessions=len(self.sessions.sessions),
            live="yes" if self.sessions.live_allowed() else "no",
        )
        if resumed:
            text += "\n" + t(
                lang,
                "restarted",
                names=", ".join(
                    esc(n) + ("" if m is None else f" ({num(m, 0)} min)") for n, m in resumed
                ),
            )
        await self._broadcast(text, silent=not resumed)
        await self._stop.wait()

    async def stop(self) -> None:
        """Stop the sessions (orders cancelled, recordings flushed), the jobs and the transport.
        A second call (another Ctrl-C) while the first is running does nothing."""
        if self._stopping:
            return
        self._stopping = True
        active = self.sessions.active()
        if active:
            with contextlib.suppress(Exception):
                await self._broadcast(t(self.config.lang, "shutdown", n=len(active)), urgent=True)
        await self.sessions.shutdown()
        await self.jobs.shutdown()
        current = asyncio.current_task()
        for task in list(self._tasks):
            if task is not current:  # request_stop runs this method as one of these tasks
                task.cancel()
        close = getattr(self.transport, "close", None)
        if close is not None:
            await close()
        self._save_state()
        self._audit.close()
        self._stop.set()

    def request_stop(self) -> None:
        self._spawn(self.stop())

    def _spawn(self, coro: Awaitable[Any]) -> asyncio.Task[Any]:
        task = asyncio.get_running_loop().create_task(coro)  # type: ignore[arg-type]
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _state_file(self) -> Path:
        return self.config.state_dir / "state.json"

    def _load_state(self) -> None:
        with contextlib.suppress(OSError, ValueError, TypeError):
            data = json.loads(self._state_file().read_text(encoding="utf-8"))
            self._muted = {int(c) for c in data.get("muted", [])}

    def _save_state(self) -> None:
        with contextlib.suppress(OSError):
            path = self._state_file()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"muted": sorted(self._muted)}), encoding="utf-8")
            tmp.replace(path)

    # -- incoming -------------------------------------------------------------------------------

    def on_updates(self, updates: list[dict[str, Any]]) -> None:
        """Entry point for the transport (called on the loop)."""
        fatal = getattr(self.transport, "fatal", None)
        if fatal:
            log.error("transport stopped: %s", fatal)
            self.request_stop()
            return
        for update in updates:
            if "callback_query" in update:
                self._spawn(self._on_callback(update["callback_query"]))
            elif "message" in update:
                self._spawn(self._on_message(update["message"]))

    async def _on_message(self, message: dict[str, Any]) -> None:
        text = message.get("text") or ""
        sender = (message.get("from") or {}).get("id")
        chat = message.get("chat") or {}
        chat_id, chat_type = chat.get("id"), chat.get("type")
        if not text.startswith("/") or sender is None or chat_id is None:
            return
        head, _, rest = text.partition(" ")
        command = head[1:].split("@", 1)[0].lower()
        role = self.config.role(int(sender))
        if self.setup and command in ("whoami", "start"):
            await self.transport.send(
                chat_id, t(self.config.lang, "setup", user=sender, chat=chat_id)
            )
            return
        allowed_chat = chat_type == "private" and chat_id == sender
        allowed_chat = allowed_chat or chat_id in self.config.group_chats
        if role is None or not allowed_chat:
            self.stats.strangers += 1
            self._log(int(sender), int(chat_id), command, "ignored", "")
            return
        ctx = Context(
            self,
            int(sender),
            role,
            int(chat_id),
            command,
            rest.split(),
            rest.strip(),
            int(message.get("date") or 0),
        )
        await self.dispatch(ctx)

    async def dispatch(self, ctx: Context) -> None:
        self.stats.commands += 1
        spec = self.commands.get(ctx.command)
        if spec is None:
            await ctx.reply(ctx.t("unknown", command=ctx.command))
            return
        window = self._rate.setdefault(ctx.user, deque())
        now = time.monotonic()
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= self.config.commands_per_minute:
            await ctx.reply(ctx.t("slow_down", wait=int(60 - (now - window[0])) + 1))
            return
        window.append(now)
        if _RANK[ctx.role] < _RANK[spec.role]:
            self.stats.denied += 1
            self._log(ctx.user, ctx.chat, ctx.command, "denied", ctx.rest)
            await ctx.reply(ctx.t("denied", command=ctx.command, need=spec.role, role=ctx.role))
            return
        age = self.clock() - ctx.date if ctx.date else 0
        if spec.mutating and age > self.config.stale_command_s:
            self._log(ctx.user, ctx.chat, ctx.command, "stale", ctx.rest)
            await ctx.reply(ctx.t("stale", command=ctx.command, age=int(age)))
            return
        try:
            await spec.handler(ctx)
            self._log(ctx.user, ctx.chat, ctx.command, "ok", ctx.rest)
        except SessionError as exc:
            self._log(ctx.user, ctx.chat, ctx.command, "refused", ctx.rest)
            await ctx.reply(ctx.t(exc.key, **exc.fields))
        except _Usage:
            await ctx.reply(ctx.t("usage", usage=spec.usage))
        except Exception as exc:
            self.stats.errors += 1
            log.exception("/%s failed", ctx.command)
            self._log(ctx.user, ctx.chat, ctx.command, "error", ctx.rest)
            await ctx.reply(
                ctx.t("error", command=ctx.command, error=f"{type(exc).__name__}: {exc}")
            )

    def _log(self, user: int, chat: int, command: str, outcome: str, args: str) -> None:
        row = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "user": user,
            "chat": chat,
            "command": command[:32],
            "args": args[:200],
            "outcome": outcome,
        }
        with contextlib.suppress(OSError, ValueError):
            self._audit.write(json.dumps(row, ensure_ascii=False) + "\n")

    # -- confirmations ------------------------------------------------------------------------

    async def confirm(self, ctx: Context, what: str, action: Callable[[], Awaitable[str]]) -> None:
        nonce = secrets.token_urlsafe(9)
        ttl = self.config.confirm_s
        self._pending[nonce] = _Pending(
            ctx.user, ctx.chat, what, action, time.monotonic() + ttl, ctx.command
        )
        for key in [k for k, p in self._pending.items() if p.expires < time.monotonic()]:
            del self._pending[key]
        await ctx.reply(
            ctx.t("confirm", what=what, ttl=int(ttl)),
            buttons=[[(ctx.t("confirm_yes"), f"y:{nonce}"), (ctx.t("confirm_no"), f"n:{nonce}")]],
        )

    async def _on_callback(self, query: dict[str, Any]) -> None:
        data = str(query.get("data") or "")
        user = (query.get("from") or {}).get("id")
        message = query.get("message") or {}
        chat = (message.get("chat") or {}).get("id")
        message_id = message.get("message_id")
        callback_id = str(query.get("id") or "")
        lang = self.config.lang
        if user is None or self.config.role(int(user)) is None:
            self.stats.strangers += 1
            if callback_id:
                self.transport.answer(callback_id)
            return
        kind, _, nonce = data.partition(":")
        pending = self._pending.get(nonce)
        if pending is None or pending.expires < time.monotonic():
            self._pending.pop(nonce, None)
            self.transport.answer(callback_id, t(lang, "confirm_expired"), alert=True)
            if chat is not None and message_id is not None:
                self.transport.edit(chat, message_id, t(lang, "confirm_expired"), buttons=[])
            return
        if pending.user != int(user):
            self.transport.answer(callback_id, t(lang, "confirm_other"), alert=True)
            return
        del self._pending[nonce]
        if kind != "y":
            self.transport.answer(callback_id)
            self._log(pending.user, pending.chat, pending.command, "cancelled", pending.what)
            if message_id is not None:
                self.transport.edit(
                    pending.chat, message_id, t(lang, "cancelled", what=pending.what), buttons=[]
                )
            return
        self.transport.answer(callback_id, "…")
        try:
            result = await pending.action()
            outcome = "confirmed"
        except SessionError as exc:
            result = t(lang, exc.key, **exc.fields)
            outcome = "refused"
        except (ValueError, ArithmeticError) as exc:
            result = t(lang, "error", command=pending.command, error=str(exc))
            outcome = "refused"
        except Exception as exc:
            log.exception("confirmed /%s failed", pending.command)
            result = t(lang, "error", command=pending.command, error=f"{type(exc).__name__}: {exc}")
            outcome = "error"
        self._log(pending.user, pending.chat, pending.command, outcome, pending.what)
        if message_id is not None:
            self.transport.edit(pending.chat, message_id, result, buttons=[])
        else:
            await self.transport.send(pending.chat, result)

    # -- helpers --------------------------------------------------------------------------------

    def _name(self, ctx: Context, index: int = 0, *, consume: bool = True) -> str:
        """The session named at ``args[index]``, or the only configured session, or the only
        running one."""
        if len(ctx.args) > index and ctx.args[index] in self.sessions.sessions:
            name = ctx.args[index]
            if consume:
                del ctx.args[index]
            return name
        if len(self.sessions.sessions) == 1:
            return next(iter(self.sessions.sessions))
        active = self.sessions.active()
        if len(active) == 1:
            return active[0].name
        if len(ctx.args) > index:
            raise SessionError(
                "no_session",
                name=ctx.args[index],
                names=", ".join(self.sessions.sessions) or "(none)",
            )
        raise _Usage()

    def _who(self, ctx: Context) -> str:
        return f"{ctx.user}"

    async def _broadcast(self, text: str, *, silent: bool = False, urgent: bool = False) -> None:
        for chat in self.config.alert_chats:
            if chat in self._muted and not urgent:
                continue
            try:
                for piece in split(text):
                    await self.transport.send(chat, piece, silent=silent, urgent=urgent)
            except Exception as exc:  # one unreachable chat must not silence the others
                log.warning("cannot reach alert chat %s: %s", chat, exc)

    # -- commands: general ---------------------------------------------------------------------

    async def cmd_start(self, ctx: Context) -> None:
        await ctx.reply(ctx.t("welcome", role=ctx.role) + "\n" + ctx.t("simulated"))

    async def cmd_help(self, ctx: Context) -> None:
        lang = self.config.lang
        rows = []
        for c in self.commands.values():
            if _RANK[ctx.role] >= _RANK[c.role]:
                rows.append(f"{esc(c.usage)} — {esc(c.help_vi if lang == 'vi' else c.help_en)}")
        await ctx.reply("<b>VietQuant</b>\n" + "\n".join(rows))

    async def cmd_whoami(self, ctx: Context) -> None:
        await ctx.reply(f"user <code>{ctx.user}</code> · chat <code>{ctx.chat}</code> · {ctx.role}")

    async def cmd_ping(self, ctx: Context) -> None:
        up = time.monotonic() - self.stats.started
        stats = getattr(self.transport, "stats", lambda: {})()
        parts = [
            f"pong · up {int(up // 3600)}h{int(up % 3600 // 60):02d}m",
            f"loop lag {num(self.sessions.loop_lag_ms, 0)} ms",
            f"commands {self.stats.commands}, denied {self.stats.denied}, "
            f"strangers {self.stats.strangers}, errors {self.stats.errors}",
        ]
        if stats:
            counters = {k: v for k, v in stats.items() if k not in ("started", "last_poll")}
            parts.append(", ".join(f"{k} {v}" for k, v in counters.items()))
        await ctx.reply("\n".join(esc(p) for p in parts))

    async def cmd_sessions(self, ctx: Context) -> None:
        await ctx.reply(views.sessions_view(self.sessions))

    # -- commands: monitoring -------------------------------------------------------------------

    async def cmd_status(self, ctx: Context) -> None:
        if not ctx.args and len(self.sessions.sessions) > 1 and len(self.sessions.active()) != 1:
            await ctx.reply(views.sessions_view(self.sessions))
            return
        session = self.sessions.get(self._name(ctx))
        await ctx.reply(views.status_view(session))

    async def cmd_pnl(self, ctx: Context) -> None:
        await ctx.reply(views.pnl_view(self.sessions.running(self._name(ctx))))

    async def cmd_pos(self, ctx: Context) -> None:
        await ctx.reply(views.positions_view(self.sessions.running(self._name(ctx))))

    async def cmd_orders(self, ctx: Context) -> None:
        await ctx.reply(views.orders_view(self.sessions.running(self._name(ctx))))

    async def cmd_fills(self, ctx: Context) -> None:
        session = self.sessions.running(self._name(ctx))
        n = _int(ctx.args[0], 1, 50) if ctx.args else 10
        await ctx.reply(views.fills_view(session, n))

    async def cmd_markouts(self, ctx: Context) -> None:
        await ctx.reply(views.markouts_view(self.sessions.running(self._name(ctx))))

    async def cmd_latency(self, ctx: Context) -> None:
        session = self.sessions.running(self._name(ctx))
        await ctx.reply(views.latency_view(session, self.sessions.loop_lag_ms))

    async def cmd_lead(self, ctx: Context) -> None:
        await ctx.reply(views.lead_view(self.sessions.running(self._name(ctx))))

    async def cmd_params(self, ctx: Context) -> None:
        name = self._name(ctx)
        session = self.sessions.running(name)
        await ctx.reply(views.params_view(session, self.sessions.params(name)))

    async def cmd_chart(self, ctx: Context) -> None:
        session = self.sessions.running(self._name(ctx))
        curve = list(session.monitor.equity_curve)
        if len(curve) < 2:
            await ctx.reply(esc(f"{session.name}: the equity curve needs a few samples (10 s)."))
            return
        png = await asyncio.to_thread(_equity_png, session.name, curve)
        net = session.monitor.pnl()["net"]
        await self.transport.send_file(
            ctx.chat,
            f"{session.name}-equity.png",
            png,
            caption=f"<b>{esc(session.name)}</b> equity · net {num(net, 2, sign=True)} USD",
            photo=True,
        )

    async def cmd_dash(self, ctx: Context) -> None:
        if ctx.args and ctx.args[0].lower() == "off":
            self._dashboards.pop(ctx.chat, None)
            await ctx.reply(ctx.t("dash_off"))
            return
        session = self.sessions.running(self._name(ctx))
        text = views.dashboard(session, self.sessions.loop_lag_ms)
        message = await self.transport.send(ctx.chat, text, silent=True)
        message_id = message.get("message_id") if isinstance(message, dict) else None
        if message_id is None:
            return
        self._dashboards[ctx.chat] = _Dashboard(
            session.name, int(message_id), time.monotonic() + 6 * 3600, text
        )
        await ctx.reply(ctx.t("dash_on", name=session.name, seconds=int(self.config.dashboard_s)))

    async def cmd_alerts(self, ctx: Context) -> None:
        if not ctx.args or ctx.args[0].lower() not in ("on", "off"):
            raise _Usage()
        if ctx.args[0].lower() == "off":
            self._muted.add(ctx.chat)
            await ctx.reply(ctx.t("alerts_off"))
        else:
            self._muted.discard(ctx.chat)
            await ctx.reply(ctx.t("alerts_on"))
        self._save_state()

    # -- commands: control ----------------------------------------------------------------------

    def _require_admin_for_live(self, ctx: Context, session: Session) -> None:
        if session.spec.mode == "live" and ctx.role != "admin":
            raise SessionError("denied", command=ctx.command, need="admin", role=ctx.role)

    async def cmd_run(self, ctx: Context) -> None:
        name = self._name(ctx)
        session = self.sessions.get(name)
        self._require_admin_for_live(ctx, session)
        minutes = _number(ctx.args[0], 0.1, 7 * 24 * 60) if ctx.args else None
        if session.state in ("starting", "running", "stopping"):
            raise SessionError("already_running", name=name)

        async def go() -> str:
            started = await self.sessions.start(name, minutes=minutes, by=self._who(ctx))
            until = f", {num(minutes, 0)} min" if minutes else ""
            text = t(
                self.config.lang,
                "started",
                name=name,
                mode=started.spec.mode,
                until=until,
                record=str(started.record_dir or "-"),
            )
            return text

        what = f"/run {name} ({session.spec.mode}" + (
            f", {num(minutes, 0)} min)" if minutes else ")"
        )
        if session.spec.mode == "paper":
            await ctx.reply(await go())
        else:
            await self.confirm(ctx, what, go)

    async def cmd_stop(self, ctx: Context) -> None:
        name = self._name(ctx)
        self.sessions.stop(name, reason=f"/stop by {ctx.user}")
        await ctx.reply(ctx.t("stopping", name=name))

    async def cmd_pause(self, ctx: Context) -> None:
        name = self._name(ctx)
        self.sessions.pause(name, by=self._who(ctx))
        await ctx.reply(ctx.t("paused", name=name))

    async def cmd_resume(self, ctx: Context) -> None:
        name = self._name(ctx)
        session = self.sessions.running(name)
        if session.spec.mode != "paper" and ctx.role != "admin":
            raise SessionError("denied", command="resume", need="admin", role=ctx.role)
        if not session.paused:
            raise SessionError("not_paused", name=name)

        async def go() -> str:
            self.sessions.resume(name)
            return t(self.config.lang, "resumed", name=name)

        await self.confirm(ctx, f"/resume {name}", go)

    async def cmd_flatten(self, ctx: Context) -> None:
        name = self._name(ctx)
        self.sessions.running(name)

        async def go() -> str:
            ids = self.sessions.flatten(name, by=self._who(ctx))
            return t(self.config.lang, "flattened", name=name, n=len(ids))

        await self.confirm(ctx, f"/flatten {name}", go)

    async def cmd_killall(self, ctx: Context) -> None:
        names = self.sessions.pause_all(by=self._who(ctx))
        await ctx.reply(ctx.t("killall", n=len(names), names=", ".join(names) or "-"))

    async def cmd_set(self, ctx: Context) -> None:
        target = None
        if ctx.args and ":" in ctx.args[0]:
            head, _, target = ctx.args[0].partition(":")
            ctx.args[0] = head
        name = self._name(ctx)
        if len(ctx.args) != 2:
            raise _Usage()
        param, raw = ctx.args
        value = _decimal(raw)
        session = self.sessions.running(name)
        self._require_admin_for_live(ctx, session)
        strategies = self.sessions.check_param(name, param, value, target)
        olds = ", ".join(f"{s.id} {views._val(s.params().get(param))}" for s in strategies)

        async def go() -> str:
            changes = self.sessions.set_param(name, param, value, target)
            return "\n".join(
                t(
                    self.config.lang,
                    "set_ok",
                    name=f"{name}:{sid}",
                    param=param,
                    value=views._val(new),
                    old=views._val(old),
                )
                for sid, old, new in changes
            )

        await self.confirm(ctx, f"{name}: {param} = {qty(value)} (now {olds})", go)

    async def cmd_ab(self, ctx: Context) -> None:
        sub = ctx.args[0].lower() if ctx.args else ""
        if sub in ("status", "stop"):
            del ctx.args[0]
            name = self._name(ctx)
            session = self.sessions.get(name)
            if sub == "stop":
                test = self.sessions.stop_ab(name)
                await ctx.reply(
                    views.ab_view(test)
                    + "\n"
                    + ctx.t(
                        "ab_stopped",
                        name=name,
                        param=test.param,
                        value=", ".join(views._val(v) for v in test.original.values()),
                    )
                )
                return
            test = session.ab or session.last_ab
            if test is None:
                raise SessionError("ab_none", name=name)
            await ctx.reply(views.ab_view(test))
            return
        target = None
        if ctx.args and ":" in ctx.args[0]:
            head, _, target = ctx.args[0].partition(":")
            ctx.args[0] = head
        name = self._name(ctx)
        if not 3 <= len(ctx.args) <= 5:
            raise _Usage()
        param = ctx.args[0]
        a, b = _decimal(ctx.args[1]), _decimal(ctx.args[2])
        block_min = _number(ctx.args[3], 1, 240) if len(ctx.args) > 3 else 10.0
        blocks = _int(ctx.args[4], 2, 200) if len(ctx.args) > 4 else 12
        session = self.sessions.running(name)
        self._require_admin_for_live(ctx, session)
        self.sessions.check_param(name, param, a, target)
        self.sessions.check_param(name, param, b, target)
        washout = min(30.0, block_min * 60 / 4)

        async def go() -> str:
            test = self.sessions.start_ab(
                name,
                param,
                a,
                b,
                block_min=block_min,
                blocks=blocks,
                washout_s=washout,
                target=target,
                by=self._who(ctx),
            )
            return t(
                self.config.lang,
                "ab_started",
                name=name,
                param=param,
                a=qty(a),
                b=qty(b),
                blocks=blocks,
                minutes=num(block_min, 0),
                seed=test.seed,
            )

        total = block_min * blocks
        span = f"{num(total, 0)} min" if total < 120 else f"{num(total / 60, 1)} h"
        await self.confirm(
            ctx,
            f"A/B {name} {param}: {qty(a)} vs {qty(b)}, {blocks}×{num(block_min, 0)} min (~{span})",
            go,
        )

    # -- commands: research ---------------------------------------------------------------------

    async def cmd_price(self, ctx: Context) -> None:
        if len(ctx.args) != 1 or not ctx.args[0].replace("-", "").isalnum():
            raise _Usage()
        snap = await asyncio.wait_for(asyncio.to_thread(market_snapshot, ctx.args[0]), 20)
        await ctx.reply(views.market_view(snap))

    async def cmd_ask(self, ctx: Context) -> None:
        question = ctx.rest.strip()
        if not question or len(question) > 500:
            raise _Usage()
        self._job(
            ctx,
            "ask",
            ["ask", question, "--lang", self.config.lang, "--card", "card.html"],
            outputs=("card.html",),
        )

    async def cmd_recipes(self, ctx: Context) -> None:
        self._job(ctx, "recipes", ["recipes", "list"])

    async def cmd_recipe(self, ctx: Context) -> None:
        if len(ctx.args) != 1 or not all(c.isalnum() or c in "_-." for c in ctx.args[0]):
            raise _Usage()
        self._job(ctx, f"recipe {ctx.args[0]}", ["recipes", "run", ctx.args[0]])

    def _last_recording(self, name: str) -> tuple[Session, Path]:
        session = self.sessions.get(name)
        if not session.recordings:
            raise SessionError("no_recording", name=name)
        return session, session.recordings[-1]

    async def cmd_audit(self, ctx: Context) -> None:
        name = self._name(ctx)
        session, recording = self._last_recording(name)
        argv = [
            "live",
            "audit",
            str(recording),
            "--config",
            str(session.spec.path),
            "--fill-window",
            "0.25" if session.spec.mode == "paper" else "0",
        ]
        if session.spec.rules == "provider":
            argv.append("--provider-rules")
        self._job(ctx, f"audit {name}", argv)

    async def cmd_study(self, ctx: Context) -> None:
        name = self._name(ctx)
        session, recording = self._last_recording(name)
        pairs = []
        for entry in session.spec.config.get("strategies", []):
            params = entry.get("params") or {}
            if params.get("instrument") and params.get("reference"):
                pairs.append((params["instrument"], params["reference"]))
        if not pairs:
            raise SessionError("no_strategy", name=name)
        wanted = ctx.args[0].upper() if ctx.args else None
        chosen = next((p for p in pairs if wanted is None or p[0].endswith(":" + wanted)), None)
        if chosen is None:
            raise _Usage()
        traded, ref = chosen
        rules = session.rules
        if traded not in rules or ref not in rules:
            raise SessionError("no_recording", name=name)
        tick = _tick_of(rules[traded], session)
        argv = [
            "hft",
            "study",
            str(recording),
            "--instrument",
            traded,
            "--tick-size",
            str(tick),
            "--lot-size",
            str(rules[traded].lot_size),
            "--ref",
            str(recording),
            "--ref-instrument",
            ref,
            "--ref-tick-size",
            str(_tick_of(rules[ref], session)),
            "--ref-lot-size",
            str(rules[ref].lot_size),
            "--card",
            "study.html",
        ]
        self._job(ctx, f"study {traded}", argv, outputs=("study.html",))

    async def cmd_jobs(self, ctx: Context) -> None:
        rows = [
            [str(j.id), j.what[:28], j.state, num(j.seconds, 0) + " s"]
            for j in sorted(self.jobs.jobs.values(), key=lambda j: -j.id)[:10]
        ]
        if not rows:
            await ctx.reply(ctx.t("no_jobs"))
            return
        await ctx.reply(pre(table(rows, ["#", "what", "state", "time"])))

    async def cmd_cancel(self, ctx: Context) -> None:
        if len(ctx.args) != 1:
            raise _Usage()
        number = _int(ctx.args[0].lstrip("#"), 1, 10**9)
        if self.jobs.cancel(number):
            await ctx.reply(ctx.t("job_cancelled", job=number))
        else:
            await ctx.reply(ctx.t("no_job", job=number))

    def _job(self, ctx: Context, what: str, argv: list[str], outputs: Sequence[str] = ()) -> None:
        busy = len(self.jobs.running())
        job = self.jobs.submit(what, argv, chat=ctx.chat, user=ctx.user, outputs=outputs)
        text = ctx.t("job_started", job=job.id, what=what)
        if busy >= self.config.research_jobs:
            text += "\n" + ctx.t("job_busy", n=busy)
        self._spawn(ctx.reply(text))

    def _on_job_done(self, job: Job) -> None:
        self._spawn(self._send_job(job))

    async def _send_job(self, job: Job) -> None:
        lang = self.config.lang
        if job.state != "done":
            error = job.stderr.strip().splitlines()[-1:] or [job.state]
            await self.transport.send(
                job.chat, t(lang, "job_failed", job=job.id, what=job.what, error=error[0][:500])
            )
            return
        head = t(lang, "job_done", job=job.id, what=job.what, seconds=int(job.seconds))
        body = job.stdout.strip()
        text = head + ("\n" + pre(esc(body[:12000])) if body else "")
        for piece in split(text):
            await self.transport.send(job.chat, piece)
        for path in job.outputs:
            if path.is_file() and path.stat().st_size < 45 * 1024 * 1024:
                await self.transport.send_file(job.chat, path.name, path.read_bytes())

    # -- background loops -----------------------------------------------------------------------

    def _on_session_event(self, kind: str, session: Session, fields: dict[str, Any]) -> None:
        lang = self.config.lang
        if kind == "ended":
            summary = session.summary or {}
            text = t(
                lang,
                "ended",
                name=session.name,
                state=session.state + (f": {fields['error']}" if fields.get("error") else ""),
                pnl=num(summary.get("net"), 2, sign=True),
                fills=summary.get("fills", 0),
                fees=num(summary.get("fees"), 2),
            )
            if summary.get("killed"):
                text += f"\n⛔ {esc(summary.get('kill_reason', ''))}"
            if session.recordings:
                text += f"\n/audit {esc(session.name)} · /study {esc(session.name)}"
            for chat, dash in list(self._dashboards.items()):
                if dash.session == session.name:
                    del self._dashboards[chat]
            self._spawn(self._broadcast(text, urgent=bool(fields.get("error"))))
        elif kind == "ab_finished":
            text = t(lang, "ab_finished", name=session.name) + "\n" + views.ab_view(fields["test"])
            self._spawn(self._broadcast(text))

    async def _alert_loop(self) -> None:
        cfg = self.config.alerts
        last_fills = time.monotonic()
        while True:
            await asyncio.sleep(1.0)
            for session in self.sessions.active():
                monitor = session.monitor
                if monitor is None:
                    continue
                try:
                    alerts = monitor.alerts(cfg)
                except Exception:
                    log.exception("alerts failed for %s", session.name)
                    continue
                for alert in alerts:
                    prefix = "⛔" if alert.urgent else "⚠️"
                    await self._broadcast(
                        f"{prefix} <b>{esc(session.name)}</b>: {esc(alert.text)}",
                        urgent=alert.urgent,
                    )
            if cfg.fills != "off" and time.monotonic() - last_fills >= 10:
                last_fills = time.monotonic()
                for session in self.sessions.active():
                    fills = session.monitor.take_fills() if session.monitor else []
                    if fills:
                        await self._broadcast(
                            _fills_digest(session.name, fills), silent=cfg.fills == "silent"
                        )
            elif cfg.fills == "off":
                for session in self.sessions.active():
                    if session.monitor is not None:
                        session.monitor.take_fills()

    async def _dashboard_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.dashboard_s)
            now = time.monotonic()
            for chat, dash in list(self._dashboards.items()):
                session = self.sessions.sessions.get(dash.session)
                if session is None or not session.running or now > dash.until:
                    self._dashboards.pop(chat, None)
                    continue
                text = views.dashboard(session, self.sessions.loop_lag_ms)
                if text != dash.last:
                    dash.last = text
                    self.transport.edit(chat, dash.message_id, text)

    async def _heartbeat_loop(self, every_s: float = 15.0) -> None:
        """Write ``heartbeat.json`` (see :func:`health`) while the loop and the poller live."""
        path = self.config.state_dir / "heartbeat.json"
        tmp = path.with_suffix(".tmp")
        stats = getattr(self.transport, "stats", None)
        while True:
            beat = {
                "time": time.time(),
                "pid": os.getpid(),
                "loop_lag_ms": round(self.sessions.loop_lag_ms, 1),
                "sessions": {s.name: s.state for s in self.sessions.sessions.values()},
                "transport": stats() if stats is not None else {},
            }
            with contextlib.suppress(OSError):
                tmp.write_text(json.dumps(beat), encoding="utf-8")
                tmp.replace(path)
            await asyncio.sleep(every_s)

    async def _report_loop(self) -> None:
        every = (self.config.report_every_min or 60) * 60
        while True:
            await asyncio.sleep(every)
            active = self.sessions.active()
            if not active:
                continue
            text = "\n\n".join(views.status_view(s) for s in active)
            await self._broadcast("🕐 " + text, silent=True)


def health(config: BotConfig, *, max_age_s: float = 60.0, now: float | None = None) -> str | None:
    """``None`` when the bot that uses ``config`` is healthy, else why not: its heartbeat file
    is missing or older than ``max_age_s`` (the event loop is stuck or the process is gone), or
    no long poll has come back for two poll timeouts plus a minute (Telegram unreachable or
    the token refused)."""
    path = config.state_dir / "heartbeat.json"
    moment = time.time() if now is None else now
    try:
        beat = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"no heartbeat at {path}"
    age = moment - float(beat.get("time", 0))
    if age > max_age_s:
        return f"heartbeat is {age:.0f} s old"
    last = float((beat.get("transport") or {}).get("last_poll", 0) or 0)
    limit = 2 * config.poll_timeout_s + 60
    started = float((beat.get("transport") or {}).get("started", 0) or 0)
    if moment - max(last, started) > limit:
        return f"no answer from Telegram for {moment - max(last, started):.0f} s"
    return None


def _open_log(path: Path, max_bytes: int = 20 << 20) -> Any:
    """Append to ``path``; past ``max_bytes`` it becomes ``path.1`` (one old file kept)."""
    with contextlib.suppress(OSError):
        if path.stat().st_size > max_bytes:
            path.replace(path.with_name(path.name + ".1"))
    return path.open("a", encoding="utf-8", buffering=1)


class _Usage(Exception):
    """Wrong arguments: the dispatcher answers with the command's usage line."""


def _decimal(text: str) -> Decimal:
    try:
        value = Decimal(text.replace(",", "."))
    except InvalidOperation:
        raise _Usage() from None
    if not value.is_finite():
        raise _Usage()
    return value


def _number(text: str, low: float, high: float) -> float:
    value = float(_decimal(text))
    if not low <= value <= high:
        raise _Usage()
    return value


def _int(text: str, low: int, high: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise _Usage() from None
    if not low <= value <= high:
        raise _Usage()
    return value


def _tick_of(rules: Any, session: Session) -> Decimal:
    """The tick of a ladder at the instrument's current price (the study needs a flat tick)."""
    monitor = session.monitor
    steps = rules.ticks.steps
    if monitor is not None:
        for instrument, r in session.rules.items():
            if r is rules:
                mid = monitor.rt.cache.mid(instrument)
                if mid is not None:
                    return rules.ticks.tick(mid)
    return steps[-1][1] if len(steps) == 1 else steps[0][1]


def _fills_digest(name: str, fills: list[Any]) -> str:
    rows = []
    for f in fills[-15:]:
        rows.append([f.instrument.split(":")[-1], f.side.value, qty(f.quantity), num(f.price, 2)])
    more = f" (+{len(fills) - 15} more)" if len(fills) > 15 else ""
    return f"<b>{esc(name)}</b> {len(fills)} fills{more}\n" + pre(table(rows))


def _equity_png(name: str, curve: list[tuple[int, float]]) -> bytes:
    from vietquant.viz.raster import svg_to_png
    from vietquant.viz.svg import line_chart

    xs = [datetime.fromtimestamp(ts / 1e9, UTC) for ts, _ in curve]
    ys = [v for _, v in curve]
    chart = line_chart({"equity": ys}, xs, title=f"{name} equity (USD)", width=720, height=360)
    return svg_to_png(chart.svg)
