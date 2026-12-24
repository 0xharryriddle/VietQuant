"""The bot: commands, roles, confirmations, alerts, reports and dashboards over a chat transport.

The core is transport-neutral.  A transport delivers raw updates to :meth:`Bot.on_updates`
and offers ``send``, ``edit``, ``answer``, ``send_file`` and ``set_commands``
(:class:`~vietquant.bot.telegram.TelegramTransport` is the one that ships).  Everything here
runs on one asyncio loop, the same loop as the trading sessions, and keeps each handler short:
long work goes to research jobs in child processes.

Safety rules the code enforces:

* only users listed in the config are answered, each with a role (``viewer`` < ``trader`` <
  ``admin``), and only in a private chat with the bot or a group listed in ``group_chats``;
* re-arming a kill switch (``/resume``, or ``/run`` of a session whose switch is armed) needs
  the re-arm permission (``rearm_users``, default the admins; a ``trader`` also for a paper
  session), and its line goes to the session's kill-switch audit file, synced, before anything
  is cleared;
* a command that adds risk (start, resume, tune, A/B, flatten) asks for a button press by the
  same user within ``confirm_s``; commands that cut risk (pause, kill-all, stop) act at once;
* a command that starts a session or adds risk (run, resume, tune, A/B) and that Telegram dated
  more than ``stale_command_s`` before this machine's clock (the bot was down, or the clock is
  fast) is not executed, nor is such a button from a screen drawn before the bot started;
  commands that only cut risk (pause, kill-all, flatten, stop) always run;
* one bot per state directory: :func:`lock_state_dir` holds an exclusive ``flock`` on
  ``state_dir/bot.lock`` while the bot runs, and a second bot is refused;
* live sessions need the ``admin`` role for every risk-adding command, and can only start when
  the bot was launched with ``--allow-live``, the config says ``"allow_live": true`` and
  ``VIETQUANT_ALLOW_MAINNET=1`` (the node then applies its own live checks);
* every command, its outcome and who sent it go to ``audit.jsonl`` in the state directory; a
  line that cannot be written is counted and alerted, never silently lost;
* research jobs run with an allowlisted environment: no broker key reaches them.

Operating rules (see ``docs/bot.md``): a session paused or stopped from the chat stays down
across restarts and ``autostart`` until ``/run``; urgent alerts are retried for a day and kept
on disk; a watchdog thread alerts when this loop stalls; a session that fails to start is
reported and retried; recordings are pruned every ten minutes and free disk is watched.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import shutil
import socket
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import IO, Any, Protocol

from vietquant.bot import views
from vietquant.bot.config import ROLES, BotConfig, zone
from vietquant.bot.research import Job, Jobs, market_snapshot
from vietquant.bot.sessions import Resumed, Session, SessionError, SessionManager
from vietquant.bot.text import Raw, esc, num, pre, qty, split, t, table
from vietquant.stats.sequential import sample_size_paired

try:  # POSIX advisory lock: one bot per state directory
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

__all__ = ["Bot", "BotLockError", "Command", "Transport", "lock_state_dir"]

log = logging.getLogger("vietquant.bot")

_RANK = {role: i for i, role in enumerate(ROLES)}
_JOBS_PER_USER = 2  # research jobs one user may have queued or running
_JOBS_QUEUED = 20  # research jobs queued or running in total
_MAINTENANCE_S = 60.0  # disk check; recordings are pruned every _PRUNE_EVERY of these
_PRUNE_EVERY = 10
_DISK_REPEAT_S = 3600.0  # a low-disk alert repeats this often while the disk stays low
_RETRY_FIRST_S = 30.0  # a session that did not start is tried again after this, doubling
_RETRY_MAX_S = 600.0
_RETRY_REALERT = 6  # failed tries between two start_failed alerts
# /help sections, in order
_GROUPS = {
    "help_watch": (
        "status",
        "sessions",
        "dash",
        "pnl",
        "pos",
        "orders",
        "fills",
        "markouts",
        "latency",
        "lead",
        "params",
        "chart",
        "alerts",
    ),
    "help_control": ("run", "stop", "pause", "resume", "flatten", "killall", "set", "ab"),
    "help_research": ("price", "ask", "recipes", "recipe", "audit", "study", "jobs", "cancel"),
    "help_general": ("start", "help", "whoami", "ping"),
}
_GROUP_ICON = {"help_watch": "📊", "help_control": "🎛", "help_research": "🔬", "help_general": "ℹ️"}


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
    stale_button: bool = False  # a control button drawn before this bot process started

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
    raises_risk: bool = False  # starts a session or adds risk: refused when stale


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
    role: str = "viewer"


@dataclass
class _Stats:
    started: float = field(default_factory=time.monotonic)
    commands: int = 0
    denied: int = 0
    strangers: int = 0
    errors: int = 0
    audit_errors: int = 0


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
        self.ui = views.UI(config.lang, zone(config.timezone), config.alerts.silence_s)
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
            pass_env=config.research_env,
            max_memory_mb=config.research_max_memory_mb,
        )
        self.jobs.on_done = self._on_job_done
        self._pending: dict[str, _Pending] = {}
        self._dashboards: dict[int, _Dashboard] = {}
        self._rate: dict[int, deque[float]] = {}
        self._muted: set[int] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._audit = _AuditLog(config.state_dir / "audit.jsonl", on_error=self._audit_failed)
        self._audit_alerted = 0.0
        self.boot = secrets.token_hex(3)  # in control buttons; an earlier process drew others
        self._lock: IO[str] | None = None
        self._stop = asyncio.Event()
        self._stopping = False
        self._bot_alerted: dict[str, float] = {}
        self._disk_low = False
        self._disk_alerted = 0.0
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
        raises_risk: bool = False,
    ) -> None:
        self.commands[name] = Command(name, handler, role, usage, help_vi, help_en, raises_risk)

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
            raises_risk=True,
        )
        a("stop", self.cmd_stop, "trader", "/stop phiên", "dừng phiên", "stop")
        a(
            "pause",
            self.cmd_pause,
            "trader",
            "/pause [phiên]",
            "tạm dừng (kill switch)",
            "pause (kill switch)",
        )
        a(
            "resume",
            self.cmd_resume,
            "viewer",  # the re-arm permission is checked by the command itself
            "/resume [phiên]",
            "chạy lại sau khi tạm dừng",
            "resume",
            raises_risk=True,
        )
        a(
            "flatten",
            self.cmd_flatten,
            "trader",
            "/flatten [phiên]",
            "tạm dừng và đóng vị thế",
            "pause and close positions",
        )
        a(
            "killall",
            self.cmd_killall,
            "trader",
            "/killall",
            "tạm dừng mọi phiên",
            "pause every session",
        )
        a(
            "set",
            self.cmd_set,
            "trader",
            "/set [phiên[:chiến_lược]] tham_số giá_trị",
            "chỉnh tham số",
            "tune a parameter",
            raises_risk=True,
        )
        a(
            "ab",
            self.cmd_ab,
            "trader",
            "/ab [phiên] tham_số A B [phút_mỗi_khối] [số_khối] [outcome=pnl|markout] "
            "[stat=mean|median] [alpha=0.05] [effect=x] [auto=on|off] [cuped=on|off] "
            "| /ab status | /ab stop",
            "thử nghiệm A/B trực tiếp",
            "live A/B test",
            raises_risk=True,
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
        """Lock the state directory, start the transport and the background loops; return after
        :meth:`stop`.  Raises :class:`BotLockError` when another bot holds the directory."""
        self._lock = lock_state_dir(self.config.state_dir)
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
        self._spawn(self._maintenance_loop())
        self._start_watchdog()
        if self.config.report_every_min:
            self._spawn(self._report_loop())
        for spec in self.config.sessions.values():
            for warning in spec.warnings:
                log.warning("session %s: %s", spec.name, warning)
        resumed = await self.sessions.resume_saved()
        failed = [r for r in resumed if r.error is not None]
        for r in failed:
            self._spawn(self._retry_start(r.name, "restart", r.error or "", first_alert=True))
        tried = {r.name for r in resumed}
        for session in self.sessions.sessions.values():
            if (
                session.spec.autostart
                and session.spec.mode != "live"
                and not session.running
                and session.name not in tried
                and self.sessions.held(session.name) is None
            ):
                try:
                    await self.sessions.start(session.name, by="autostart")
                except SessionError as exc:
                    log.warning("autostart %s failed: %s", session.name, exc.fields)
                    failed.append(Resumed(session.name, None, error=str(exc.fields.get("error"))))
                    self._spawn(
                        self._retry_start(
                            session.name, "autostart", str(exc.fields.get("error")), True
                        )
                    )
        started = [r for r in resumed if r.error is None]
        lang = self.config.lang
        text = t(
            lang,
            "online",
            sessions=len(self.sessions.sessions),
            live="yes" if self.sessions.live_allowed() else "no",
        )
        if failed:
            text += "\n" + t(lang, "online_failed", names=", ".join(esc(r.name) for r in failed))
        held = [n for n in self.sessions.sessions if self.sessions.held(n)]
        if held:
            text += "\n" + t(lang, "online_held", names=", ".join(esc(n) for n in held))
        if started:
            text += "\n" + self._restarted_text(started)
        await self._broadcast(text, silent=not (started or failed))
        await self._stop.wait()

    def _restarted_text(self, resumed: list[Resumed]) -> str:
        """The "started again" message: which sessions, that paper accounts begin empty, the
        ``/set`` values applied again or no longer allowed, and A/B tests that were cut."""
        lang = self.config.lang
        lines = [
            t(
                lang,
                "restarted",
                names=", ".join(
                    esc(r.name) + ("" if r.minutes is None else f" ({num(r.minutes, 0)} min)")
                    for r in resumed
                ),
            )
        ]
        if any(self.sessions.sessions[r.name].spec.mode == "paper" for r in resumed):
            lines.append(t(lang, "restarted_paper"))
        for r in resumed:
            if r.params:
                lines.append(
                    t(
                        lang,
                        "restarted_params",
                        name=r.name,
                        params=", ".join(f"{k} = {v}" for k, v in r.params.items()),
                    )
                )
            if r.reset:
                lines.append(t(lang, "restarted_reset", name=r.name, params=", ".join(r.reset)))
            if r.ab:
                lines.append(
                    t(
                        lang,
                        "restarted_ab",
                        name=r.name,
                        param=r.ab.get("param", "?"),
                        block=r.ab.get("block", "?"),
                        blocks=r.ab.get("blocks", "?"),
                    )
                )
        return "\n".join(lines)

    async def _retry_start(self, name: str, by: str, error: str, first_alert: bool = False) -> None:
        """A session that did not start (a venue or the resolver was down at boot): say so,
        then try again after 30 s, 60 s, ... up to every 10 minutes, until it runs, someone
        holds or starts it, or the bot stops.  A kill switch that is still armed is not
        retried: it needs a person."""
        lang = self.config.lang
        delay = _RETRY_FIRST_S
        tries = 1
        if first_alert:
            self._broadcast_nowait(t(lang, "start_failed", name=name, error=error), urgent=True)
        while True:
            await asyncio.sleep(delay)
            delay = min(delay * 2, _RETRY_MAX_S)
            session = self.sessions.sessions[name]
            if self._stopping or session.state in ("starting", "running", "stopping"):
                return
            if self.sessions.held(name) is not None:
                return
            tries += 1
            try:
                if by == "restart":
                    result = await self.sessions.resume_one(name)
                    if result is None:
                        return  # nothing left to start (its time ran out, or the entry is gone)
                    if result.error is not None:
                        raise SessionError("start_failed", name=name, error=result.error)
                    text = self._restarted_text([result])
                else:
                    await self.sessions.start(name, by=by)
                    text = ""
            except SessionError as exc:
                error = str(exc.fields.get("error", exc.key))
                if "kill switch is armed" in error:
                    self.sessions.hold(name, "paused")
                    self._broadcast_nowait(
                        t(lang, "start_gave_up", name=name, error=error), urgent=True
                    )
                    return
                if tries % _RETRY_REALERT == 0:
                    self._broadcast_nowait(
                        t(lang, "start_failed", name=name, error=error), urgent=True
                    )
                continue
            await self._broadcast(
                t(lang, "start_retry_ok", name=name, tries=tries) + ("\n" + text if text else "")
            )
            return

    async def stop(self) -> None:
        """Stop the sessions (orders cancelled, recordings flushed), the jobs and the transport.
        A second call (another Ctrl-C) while the first is running does nothing."""
        if self._stopping:
            return
        self._stopping = True
        active = self.sessions.active()
        await self.sessions.shutdown()  # orders cancelled and recordings closed come first
        if active:  # queued, not awaited: the transport sends it while the jobs stop
            with contextlib.suppress(Exception):
                self._broadcast_nowait(t(self.config.lang, "shutdown", n=len(active)), urgent=True)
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
        if self._lock is not None:
            self._lock.close()  # closing the descriptor releases the flock
            self._lock = None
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
        text: str = message.get("text") or ""
        sender = (message.get("from") or {}).get("id")
        chat = message.get("chat") or {}
        chat_id, chat_type = chat.get("id"), chat.get("type")
        if not text.startswith("/") or sender is None or chat_id is None:
            return
        head, _, rest = text.partition(" ")
        command, _, addressee = head[1:].partition("@")
        command = command.lower()
        me = (getattr(self.transport, "me", None) or {}).get("username")
        if addressee and me and addressee.lower() != str(me).lower():
            return  # /cmd@other_bot in a shared group is not for us
        role = self.config.role(int(sender))
        if self.setup:
            # Setup mode only tells ids: no alerts or heartbeat run, so no command may either.
            if command in ("whoami", "start"):
                await self.transport.send(
                    chat_id, t(self.config.lang, "setup", user=sender, chat=chat_id)
                )
            return
        if role is None or not self._chat_allowed(int(sender), chat_id, chat_type):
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
        if spec.raises_risk and (ctx.stale_button or age > self.config.stale_command_s):
            self._log(ctx.user, ctx.chat, ctx.command, "stale", ctx.rest)
            if ctx.stale_button:
                await ctx.reply(ctx.t("stale_button", command=ctx.command))
            else:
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

    def _audit_failed(self, exc: Exception) -> None:
        """A line of ``audit.jsonl`` was lost: count it, log it, alert at most once an hour."""
        self.stats.audit_errors += 1
        log.error("audit.jsonl line not written: %s: %s", type(exc).__name__, exc)
        now = time.monotonic()
        if self._audit_alerted and now - self._audit_alerted < 3600:
            return
        self._audit_alerted = now
        with contextlib.suppress(RuntimeError):  # no running loop yet: the log line stays
            asyncio.get_running_loop()
            self._broadcast_nowait(
                t(self.config.lang, "audit_failed", error=f"{type(exc).__name__}: {exc}"),
                urgent=True,
            )

    def on_signal_kill(self) -> None:
        """SIGUSR1: pause every running session (each one's kill switch), as ``/killall``."""
        names = self.sessions.pause_all(by="SIGUSR1")
        self._log(0, 0, "sigusr1", "ok", ",".join(names))
        self._broadcast_nowait(
            t(self.config.lang, "killall", n=len(names), names=", ".join(names) or "-"),
            urgent=True,
        )

    def _may_rearm(self, ctx: Context, session: Session) -> None:
        """Refuse unless ``ctx.user`` may re-arm ``session``: listed in ``rearm_users`` (default
        the admins), or a ``trader`` re-arming a paper session."""
        if self.config.may_rearm(ctx.user):
            return
        if session.spec.mode == "paper" and _RANK[ctx.role] >= _RANK["trader"]:
            return
        self.stats.denied += 1
        raise SessionError("rearm_denied", command=ctx.command, role=ctx.role)

    def _log(self, user: int, chat: int, command: str, outcome: str, args: str) -> None:
        row = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "user": user,
            "chat": chat,
            "command": command[:32],
            "args": args[:200],
            "outcome": outcome,
        }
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
            ctx.t("confirm", what=Raw(what), ttl=int(ttl)),
            buttons=[[(ctx.t("confirm_yes"), f"y:{nonce}"), (ctx.t("confirm_no"), f"n:{nonce}")]],
        )

    def _chat_allowed(self, user: int, chat: int, chat_type: Any) -> bool:
        """Private chats with the user themself, and the configured groups."""
        return (chat_type == "private" and chat == user) or chat in self.config.group_chats

    async def _on_callback(self, query: dict[str, Any]) -> None:
        data = str(query.get("data") or "")
        user = (query.get("from") or {}).get("id")
        message = query.get("message") or {}
        chat_info = message.get("chat") or {}
        chat = chat_info.get("id")
        message_id = message.get("message_id")
        callback_id = str(query.get("id") or "")
        lang = self.config.lang
        role = None if user is None else self.config.role(int(user))
        if (
            self.setup
            or user is None
            or role is None
            or chat is None
            or not self._chat_allowed(int(user), chat, chat_info.get("type"))
        ):
            self.stats.strangers += 1
            if callback_id:
                self.transport.answer(callback_id)
            return
        if data[:2] in ("v:", "a:"):
            await self._on_button(data, int(user), role, int(chat), message_id, callback_id)
            return
        kind, _, nonce = data.partition(":")
        pending = self._pending.get(nonce)
        if pending is None or pending.expires < time.monotonic():
            self._pending.pop(nonce, None)
            self.transport.answer(callback_id, t(lang, "confirm_expired"), alert=True)
            if message_id is not None:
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
                    pending.chat,
                    message_id,
                    t(lang, "cancelled", what=Raw(pending.what)),
                    buttons=[],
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

    async def _on_button(
        self, data: str, user: int, role: str, chat: int, message_id: Any, callback_id: str
    ) -> None:
        """A screen button edits its message in place; an action button runs the command it
        names, with the same role check, rate limit, confirmation and audit as typing it."""
        kind, _, rest = data.partition(":")
        code, _, rest = rest.partition(":")
        name, _, boot = rest.partition(":")
        if name not in self.sessions.sessions:
            self.transport.answer(callback_id)
            return
        if kind == "a":
            if code not in ("run", "pause", "resume", "stop"):
                self.transport.answer(callback_id)
                return
            self.transport.answer(callback_id)
            # Telegram does not date a press: one queued while the bot was down carries the
            # boot of the process that drew the screen, so it is stale like an old command.
            ctx = Context(
                self, user, role, chat, code, [name], name, int(self.clock()), boot != self.boot
            )
            await self.dispatch(ctx)
            return
        if code == "ch":
            self.transport.answer(callback_id)
            try:
                await self._chart(chat, name)
            except SessionError as exc:
                await self.transport.send(chat, t(self.config.lang, exc.key, **exc.fields))
            return
        if code not in views.VIEWS:
            self.transport.answer(callback_id)
            return
        try:
            text = self.render(code, name)
        except SessionError as exc:  # the session stopped since the screen was drawn
            text = t(self.config.lang, exc.key, **exc.fields)
            code = "st"
        self.transport.answer(callback_id)
        if message_id is None:
            await self.transport.send(chat, text, buttons=self.buttons(name, role))
            return
        self.transport.edit(chat, int(message_id), split(text)[0], buttons=self.buttons(name, role))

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
        """Send ``text`` to the alert chats and wait until the transport has delivered it."""
        for chat in self.config.alert_chats:
            if chat in self._muted and not urgent:
                continue
            try:
                for piece in split(text):
                    await self.transport.send(chat, piece, silent=silent, urgent=urgent)
            except Exception as exc:  # one unreachable chat must not silence the others
                log.warning("cannot reach alert chat %s: %s", chat, exc)

    def _broadcast_nowait(self, text: str, *, silent: bool = False, urgent: bool = False) -> None:
        """Queue ``text`` for the alert chats and return at once: the alert loop must not wait
        on Telegram, or one slow delivery would hold back every other session's alerts."""
        for chat in self.config.alert_chats:
            if chat in self._muted and not urgent:
                continue
            try:
                for piece in split(text):
                    sent = self.transport.send(chat, piece, silent=silent, urgent=urgent)
                    if asyncio.iscoroutine(sent):
                        self._spawn(_swallow(sent))
                    elif isinstance(sent, asyncio.Future):
                        sent.add_done_callback(_quiet)
            except Exception as exc:
                log.warning("cannot reach alert chat %s: %s", chat, exc)

    # -- commands: general ---------------------------------------------------------------------

    async def cmd_start(self, ctx: Context) -> None:
        welcome = ctx.t("welcome", role=ctx.role) + "\n" + ctx.t("simulated")
        await ctx.reply(
            views.home_view(self.sessions, self.ui, ctx.role, welcome),
            buttons=views.home_buttons(self.sessions, self.ui),
        )

    async def cmd_help(self, ctx: Context) -> None:
        lang = self.config.lang
        parts = [ctx.t("help_title")]
        for group, names in _GROUPS.items():
            lines = []
            for name in names:
                c = self.commands[name]
                if _RANK[ctx.role] < _RANK[c.role]:
                    continue
                head, _, args = c.usage.partition(" ")
                desc = c.help_vi if lang == "vi" else c.help_en
                line = esc(head) + (f" <i>{esc(args)}</i>" if args else "") + f" — {esc(desc)}"
                lines.append(line)
            if lines:
                parts.append(f"\n{_GROUP_ICON[group]} <b>{ctx.t(group)}</b>\n" + "\n".join(lines))
        parts.append(f"<blockquote expandable>{ctx.t('help_hint')}</blockquote>")
        await ctx.reply("\n".join(parts))

    async def cmd_whoami(self, ctx: Context) -> None:
        await ctx.reply(ctx.t("whoami", user=ctx.user, chat=ctx.chat, role=ctx.role))

    async def cmd_ping(self, ctx: Context) -> None:
        up = time.monotonic() - self.stats.started
        stats = getattr(self.transport, "stats", lambda: {})()
        await ctx.reply(
            ctx.t(
                "ping",
                up=f"{int(up // 3600)}h{int(up % 3600 // 60):02d}m",
                lag=num(self.sessions.loop_lag_ms, 0),
                commands=self.stats.commands,
                denied=self.stats.denied,
                strangers=self.stats.strangers,
                errors=self.stats.errors,
                sent=stats.get("sent", 0),
                failed=stats.get("failed", 0),
                retried=stats.get("retried", 0),
                queued=stats.get("queued", 0),
            )
        )

    async def cmd_sessions(self, ctx: Context) -> None:
        await ctx.reply(
            views.sessions_view(self.sessions, self.ui),
            buttons=views.home_buttons(self.sessions, self.ui),
        )

    # -- commands: monitoring -------------------------------------------------------------------

    async def cmd_status(self, ctx: Context) -> None:
        if not ctx.args and len(self.sessions.sessions) > 1 and len(self.sessions.active()) != 1:
            await self.cmd_sessions(ctx)
            return
        await self._screen(ctx, "st", self._name(ctx))

    async def cmd_pnl(self, ctx: Context) -> None:
        await self._screen(ctx, "pnl", self._name(ctx))

    async def cmd_pos(self, ctx: Context) -> None:
        await self._screen(ctx, "pos", self._name(ctx))

    async def cmd_orders(self, ctx: Context) -> None:
        await self._screen(ctx, "ord", self._name(ctx))

    async def cmd_fills(self, ctx: Context) -> None:
        name = self._name(ctx)
        n = _int(ctx.args[0], 1, 50) if ctx.args else 10
        await self._screen(ctx, "fil", name, n=n)

    async def cmd_markouts(self, ctx: Context) -> None:
        await self._screen(ctx, "mk", self._name(ctx))

    async def cmd_latency(self, ctx: Context) -> None:
        await self._screen(ctx, "lat", self._name(ctx))

    async def cmd_lead(self, ctx: Context) -> None:
        await self._screen(ctx, "lead", self._name(ctx))

    async def cmd_params(self, ctx: Context) -> None:
        await self._screen(ctx, "par", self._name(ctx))

    def render(self, code: str, name: str, *, n: int = 10) -> str:
        """The screen ``code`` (see :data:`views.VIEWS`) of session ``name``; the status
        screen works for a stopped session, the others need it running."""
        ui = self.ui
        if code == "st":
            session = self.sessions.get(name)
            text = views.status_view(session, ui)
            held = None if session.running else self.sessions.held(name)
            return text + (f"\n⏸ {ui('held_' + held)}" if held else "")
        session = self.sessions.running(name)
        if code == "pnl":
            return views.pnl_view(session, ui)
        if code == "pos":
            return views.positions_view(session, ui)
        if code == "ord":
            return views.orders_view(session, ui)
        if code == "fil":
            return views.fills_view(session, ui, n)
        if code == "mk":
            return views.markouts_view(session, ui)
        if code == "lat":
            return views.latency_view(session, ui, self.sessions.loop_lag_ms)
        if code == "lead":
            return views.lead_view(session, ui)
        if code == "par":
            return views.params_view(session, ui, self.sessions.params(name))
        raise ValueError(f"unknown screen {code!r}")

    def buttons(self, name: str, role: str) -> list[list[tuple[str, str]]]:
        return views.session_buttons(
            self.sessions.get(name),
            self.ui,
            can_trade=_RANK[role] >= _RANK["trader"],
            boot=self.boot,
        )

    async def _screen(self, ctx: Context, code: str, name: str, **kwargs: Any) -> None:
        await ctx.reply(self.render(code, name, **kwargs), buttons=self.buttons(name, ctx.role))

    async def cmd_chart(self, ctx: Context) -> None:
        await self._chart(ctx.chat, self._name(ctx))

    async def _chart(self, chat: int, name: str) -> None:
        monitor = self.sessions.running(name).monitor
        assert monitor is not None  # running() refuses a session without one
        curve = list(monitor.equity_curve)
        lang = self.config.lang
        if len(curve) < 2:
            await self.transport.send(chat, t(lang, "chart_wait", name=name))
            return
        start = float(monitor.start_equity)
        title = t(lang, "chart_title", name=name).replace("&amp;", "&")
        x_label = "phút" if lang == "vi" else "minutes"
        png = await asyncio.to_thread(_pnl_png, title, curve, start, x_label)
        pnl = monitor.pnl()
        await self.transport.send_file(
            chat,
            f"{name}-pnl.png",
            png,
            caption=t(
                lang,
                "chart_caption",
                name=name,
                net=num(pnl["net"], 2, sign=True),
                dd=num(pnl["max_drawdown"], 2),
            ),
            photo=True,
        )

    async def cmd_dash(self, ctx: Context) -> None:
        if ctx.args and ctx.args[0].lower() == "off":
            self._dashboards.pop(ctx.chat, None)
            await ctx.reply(ctx.t("dash_off"))
            return
        session = self.sessions.running(self._name(ctx))
        text = views.dashboard(session, self.ui, self.sessions.loop_lag_ms)
        message = await self.transport.send(
            ctx.chat, text, silent=True, buttons=self.buttons(session.name, ctx.role)
        )
        message_id = message.get("message_id") if isinstance(message, dict) else None
        if message_id is None:
            return
        self._dashboards[ctx.chat] = _Dashboard(
            session.name, int(message_id), time.monotonic() + 6 * 3600, text, ctx.role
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
        armed = self.sessions.kill_armed(name)
        rearm_by = None
        if armed is not None:  # starting it re-arms the switch: the re-arm permission decides
            self._may_rearm(ctx, session)
            rearm_by = f"telegram:{ctx.user}"

        async def go() -> str:
            started = await self.sessions.start(
                name, minutes=minutes, by=self._who(ctx), rearm_by=rearm_by
            )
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

        what = ctx.t(
            "what_run",
            name=name,
            mode=session.spec.mode,
            minutes=f", {num(minutes, 0)} min" if minutes else "",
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
        self._may_rearm(ctx, session)
        if not session.paused:
            raise SessionError("not_paused", name=name)

        async def go() -> str:
            self.sessions.resume(name, by=f"telegram:{ctx.user}")
            return t(self.config.lang, "resumed", name=name)

        await self.confirm(ctx, ctx.t("what_resume", name=name), go)

    async def cmd_flatten(self, ctx: Context) -> None:
        name = self._name(ctx)
        self._require_admin_for_live(ctx, self.sessions.running(name))

        async def go() -> str:
            try:
                held = self.sessions.flatten(name, by=self._who(ctx))
            except SessionError as exc:  # paused, but the broker cannot be flattened safely
                return t(self.config.lang, exc.key, **exc.fields)
            return t(self.config.lang, "flattened", name=name, n=len(held))

        await self.confirm(ctx, ctx.t("what_flatten", name=name), go)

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

        await self.confirm(
            ctx, ctx.t("what_set", name=name, param=param, value=qty(value), old=olds), go
        )

    async def cmd_ab(self, ctx: Context) -> None:
        sub = ctx.args[0].lower() if ctx.args else ""
        if sub in ("status", "stop"):
            del ctx.args[0]
            name = self._name(ctx)
            session = self.sessions.get(name)
            if sub == "stop":
                test = self.sessions.stop_ab(name)
                await ctx.reply(
                    views.ab_view(test, self.ui)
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
            await ctx.reply(views.ab_view(test, self.ui))
            return
        options = _ab_options(ctx.args)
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
                **options,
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
        what = ctx.t(
            "what_ab",
            name=name,
            param=param,
            a=qty(a),
            b=qty(b),
            blocks=blocks,
            minutes=num(block_min, 0),
            span=span,
        )
        what += "\n" + ctx.t(
            "what_ab_plan",
            plan=Raw(self._ab_plan(session, options, blocks, block_min)),
            design=self._ab_design(options),
        )
        await self.confirm(ctx, what, go)

    @staticmethod
    def _ab_design(options: dict[str, Any]) -> str:
        outcome = options.get("outcome", "pnl")
        stat = options.get("statistic", "mean")
        alpha = options.get("alpha", 0.05)
        parts = [f"outcome {outcome}", f"stat {stat}", f"alpha {alpha:g}"]
        if options.get("effect") is not None:
            parts.append(f"effect {options['effect']:g}")
        parts.append("auto-stop" if options.get("auto_stop") else "no auto-stop")
        if options.get("cuped"):
            parts.append("CUPED")
        return ", ".join(parts)

    def _ab_plan(
        self, session: Session, options: dict[str, Any], blocks: int, block_min: float
    ) -> str:
        """The power line of the confirmation: pairs and time for the wanted effect, from the
        spread of the previous test's differences in this session (the spread of a block pair
        is unknown until one is measured)."""
        effect = options.get("effect")
        previous = session.last_ab
        sd = None
        if previous is not None and previous.outcome == options.get("outcome", "pnl"):
            found = previous.analyse()["sd"]
            if found == found and found > 0:
                sd = found
        pairs = blocks // 2
        if effect is None or sd is None:
            return t(self.config.lang, "ab_plan_unknown", pairs=pairs)
        alpha = options.get("alpha", 0.05)
        need = sample_size_paired(effect, sd, alpha=alpha, power=0.8, exact=False)
        return t(
            self.config.lang,
            "ab_plan",
            pairs=pairs,
            need=need,
            effect=num(effect, 2),
            sd=num(sd, 2),
            span=num(2 * need * block_min / 60, 1),
        )

    # -- commands: research ---------------------------------------------------------------------

    async def cmd_price(self, ctx: Context) -> None:
        if len(ctx.args) != 1 or not ctx.args[0].replace("-", "").isalnum():
            raise _Usage()
        snap = await asyncio.wait_for(asyncio.to_thread(market_snapshot, ctx.args[0]), 20)
        await ctx.reply(views.market_view(snap, self.ui))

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
        recording = self.sessions.last_recording(name)
        if recording is None:
            raise SessionError("no_recording", name=name)
        return session, recording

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
            [str(j.id), j.what[:22], j.state, num(j.seconds, 0)]
            for j in sorted(self.jobs.jobs.values(), key=lambda j: -j.id)[:10]
        ]
        if not rows:
            await ctx.reply(ctx.t("no_jobs"))
            return
        await ctx.reply(ctx.t("jobs_title") + "\n" + pre(table(rows, ["#", "job", "state", "s"])))

    async def cmd_cancel(self, ctx: Context) -> None:
        if len(ctx.args) != 1:
            raise _Usage()
        number = _int(ctx.args[0].lstrip("#"), 1, 10**9)
        if self.jobs.cancel(number):
            await ctx.reply(ctx.t("job_cancelled", job=number))
        else:
            await ctx.reply(ctx.t("no_job", job=number))

    def _job(self, ctx: Context, what: str, argv: list[str], outputs: Sequence[str] = ()) -> None:
        active = self.jobs.running()
        busy = len(active)
        mine = sum(1 for j in active if j.user == ctx.user)
        if mine >= _JOBS_PER_USER or busy >= _JOBS_QUEUED:
            self._spawn(ctx.reply(ctx.t("jobs_full", n=busy, per_user=_JOBS_PER_USER)))
            return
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
            if session.monitor is not None:  # held-back closes since the last alert loop
                for alert in session.monitor.exit_alerts(self.config.alerts):
                    self._send_alert(session.name, alert)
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
            self._broadcast_nowait(text, urgent=bool(fields.get("error")))
        elif kind == "ab_finished":
            text = (
                t(lang, "ab_finished", name=session.name)
                + "\n"
                + views.ab_view(fields["test"], self.ui)
            )
            self._broadcast_nowait(text)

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
                    self._send_alert(session.name, alert)
            self._loop_alert(cfg)
            if cfg.fills != "off" and time.monotonic() - last_fills >= 10:
                last_fills = time.monotonic()
                for session in self.sessions.active():
                    fills = session.monitor.take_fills() if session.monitor else []
                    if fills:
                        self._broadcast_nowait(
                            _fills_digest(self.config.lang, self.ui, session.name, fills),
                            silent=cfg.fills == "silent",
                        )
            elif cfg.fills == "off":
                for session in self.sessions.active():
                    if session.monitor is not None:
                        session.monitor.take_fills()

    def _send_alert(self, session: str, alert: Any) -> None:
        """Queue one monitor alert.  An alert about the bot as a whole (``dedupe_s``: a venue
        down, the host clock) goes out once for all sessions, without a session name."""
        text = t(self.config.lang, "alert_" + alert.key, **alert.fields)
        if alert.dedupe_s > 0:
            now = time.monotonic()
            last = self._bot_alerted.get(alert.kind)
            if last is not None and now - last < alert.dedupe_s:
                return
            self._bot_alerted[alert.kind] = now
            self._broadcast_nowait(text, urgent=alert.urgent)
            return
        prefix = "⛔" if alert.urgent else "⚠️"
        self._broadcast_nowait(f"{prefix} <b>{esc(session)}</b> · {text}", urgent=alert.urgent)

    def _loop_alert(self, cfg: Any) -> None:
        """One alert for the whole bot when the event loop ran late (every session shares it)."""
        peak = self.sessions.take_lag_peak_ms()
        if cfg.loop_lag_ms is None or peak <= cfg.loop_lag_ms:
            return
        now = time.monotonic()
        last = self._bot_alerted.get("loop")
        if last is not None and now - last < cfg.cooldown_s:
            return
        self._bot_alerted["loop"] = now
        self._broadcast_nowait(t(self.config.lang, "alert_loop", value=f"{peak:.0f}"))

    async def _maintenance_loop(self) -> None:
        """Every minute look at the free disk space; every ten, prune the recordings."""
        count = 0
        while True:
            try:
                self._check_disk()
                if count % _PRUNE_EVERY == 0:
                    await self.sessions.prune_recordings()
            except Exception:
                log.exception("maintenance failed")
            count += 1
            await asyncio.sleep(_MAINTENANCE_S)

    def _check_disk(self) -> None:
        limit = self.config.alerts.min_free_gb
        if limit is None:
            return
        try:
            free = _free_gb(self.config.state_dir)
        except OSError:
            return
        lang = self.config.lang
        now = time.monotonic()
        if free < limit:
            if not self._disk_low or now - self._disk_alerted >= _DISK_REPEAT_S:
                self._disk_low = True
                self._disk_alerted = now
                self._broadcast_nowait(
                    t(
                        lang,
                        "alert_disk",
                        free=f"{free:.1f}",
                        path=str(self.config.state_dir),
                        limit=f"{limit:g}",
                    ),
                    urgent=True,
                )
        elif self._disk_low:
            self._disk_low = False
            self._broadcast_nowait(t(lang, "alert_disk_back", free=f"{free:.1f}"))

    def _start_watchdog(self) -> None:
        """Start the out-of-loop watchdog (when the transport has one) and the task that
        feeds it."""
        beat = getattr(self.transport, "beat", None)
        start = getattr(self.transport, "start_watchdog", None)
        stall = self.config.alerts.stall_s
        if beat is None or start is None or stall is None:
            return
        lang = self.config.lang
        start(
            stall,
            self.config.alert_chats,
            lambda age, where: t(lang, "stall_alert", seconds=f"{age:.0f}", where=where),
            lambda away: t(lang, "stall_recovered", seconds=f"{away:.0f}"),
        )

        async def feed() -> None:
            while True:
                beat()
                await asyncio.sleep(1.0)

        self._spawn(feed())

    async def _dashboard_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.dashboard_s)
            now = time.monotonic()
            for chat, dash in list(self._dashboards.items()):
                session = self.sessions.sessions.get(dash.session)
                if session is None or not session.running or now > dash.until:
                    self._dashboards.pop(chat, None)
                    continue
                text = views.dashboard(session, self.ui, self.sessions.loop_lag_ms)
                if text != dash.last:
                    dash.last = text
                    self.transport.edit(
                        chat, dash.message_id, text, buttons=self.buttons(dash.session, dash.role)
                    )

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
                "feeds": self._feed_silence(),
                "transport": stats() if stats is not None else {},
            }
            with contextlib.suppress(OSError):
                tmp.write_text(json.dumps(beat), encoding="utf-8")
                tmp.replace(path)
            await asyncio.sleep(every_s)

    def _feed_silence(self) -> dict[str, float]:
        """Per running session, the longest any of its instruments has been silent, in
        seconds (the health check reads it)."""
        out: dict[str, float] = {}
        for session in self.sessions.active():
            if session.monitor is not None:
                with contextlib.suppress(Exception):
                    out[session.name] = round(session.monitor.max_silence_s(), 1)
        return out

    async def _report_loop(self) -> None:
        every = (self.config.report_every_min or 60) * 60
        while True:
            await asyncio.sleep(every)
            active = self.sessions.active()
            if not active:
                continue
            text = "\n\n".join(views.status_view(s, self.ui) for s in active)
            await self._broadcast(t(self.config.lang, "report") + "\n\n" + text, silent=True)


class BotLockError(RuntimeError):
    """Another bot process holds the state directory."""


def lock_state_dir(state_dir: Path) -> IO[str]:
    """Take the exclusive ``flock`` of ``state_dir/bot.lock`` and return the open file that
    holds it: one bot per state directory, since two would both resume its sessions and each
    get only some of the chat's commands.  The kernel drops the lock when the process ends,
    however it ends, so a crash or ``docker kill`` leaves no stale lock; the file names the
    holder (pid and host) for the message a second bot shows.  POSIX only: without ``fcntl``
    nothing is locked."""
    state_dir.mkdir(parents=True, exist_ok=True)
    handle = open(state_dir / "bot.lock", "a+", encoding="utf-8")  # kept open: it holds the lock
    if fcntl is not None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            holder = handle.read().strip() or "a process that did not say which"
            handle.close()
            raise BotLockError(
                f"{state_dir} is in use by another bot ({holder}): run one bot per state_dir, "
                "or give this one its own state_dir"
            ) from None
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid {os.getpid()} on {socket.gethostname()}\n")
    handle.flush()
    return handle


def health(
    config: BotConfig,
    *,
    max_age_s: float = 60.0,
    max_silence_s: float = 600.0,
    now: float | None = None,
) -> str | None:
    """``None`` when the bot that uses ``config`` is healthy, else why not: its heartbeat file
    is missing or older than ``max_age_s`` (the event loop is stuck or the process is gone),
    a running session's market data has been silent for more than ``max_silence_s`` (dead
    feeds with a live loop), or no long poll has come back for two poll timeouts plus a
    minute (Telegram unreachable or the token refused)."""
    path = config.state_dir / "heartbeat.json"
    moment = time.time() if now is None else now
    try:
        beat = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"no heartbeat at {path}"
    age = moment - float(beat.get("time", 0))
    if age > max_age_s:
        return f"heartbeat is {age:.0f} s old"
    feeds = beat.get("feeds")
    for name, silent in sorted(feeds.items()) if isinstance(feeds, dict) else []:
        if isinstance(silent, int | float) and silent > max_silence_s:
            return f"session {name}: no market data for {silent:.0f} s"
    last = float((beat.get("transport") or {}).get("last_poll", 0) or 0)
    limit = 2 * config.poll_timeout_s + 60
    started = float((beat.get("transport") or {}).get("started", 0) or 0)
    if moment - max(last, started) > limit:
        return f"no answer from Telegram for {moment - max(last, started):.0f} s"
    return None


class _AuditLog:
    """Append-only JSON lines; past ``max_bytes`` the file becomes ``path.1`` (one old file
    kept), checked on every write so strangers' messages cannot grow it without bound.  A line
    that cannot be written goes to ``on_error`` (counted and alerted by the bot)."""

    def __init__(
        self,
        path: Path,
        max_bytes: int = 20 << 20,
        *,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.on_error = on_error or (lambda exc: None)
        self._file: Any = None
        self._size = 0
        self._open()

    def _open(self) -> None:
        with contextlib.suppress(OSError):
            if self.path.stat().st_size > self.max_bytes:
                self.path.replace(self.path.with_name(self.path.name + ".1"))
        self._file = self.path.open("a", encoding="utf-8", buffering=1)
        self._size = self._file.tell()

    def write(self, line: str) -> None:
        try:
            self._file.write(line)
            self._size += len(line.encode("utf-8"))
            if self._size > self.max_bytes:
                self._file.close()
                self._open()
        except (OSError, ValueError) as exc:
            self.on_error(exc)

    def close(self) -> None:
        self._file.close()


def _free_gb(path: Path) -> float:
    """Free space on the disk that holds ``path``, in GB."""
    return shutil.disk_usage(path).free / 1e9


async def _swallow(awaitable: Awaitable[Any]) -> None:
    """Run a send whose result nobody waits for; a failure is the transport's to log."""
    with contextlib.suppress(Exception):
        await awaitable


def _quiet(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()


class _Usage(Exception):
    """Wrong arguments: the dispatcher answers with the command's usage line."""


def _decimal(text: str) -> Decimal:
    try:
        value = Decimal(text.replace(",", "."))
    except InvalidOperation:
        raise _Usage() from None
    # A finite but absurd exponent (1e-999999) would print as a million digits.
    if not value.is_finite() or not -18 <= value.adjusted() <= 18:
        if value.is_finite() and value.is_zero():
            return Decimal(0)
        raise _Usage()
    return value


def _number(text: str, low: float, high: float) -> float:
    value = float(_decimal(text))
    if not low <= value <= high:
        raise _Usage()
    return value


_AB_KEYS = ("outcome", "stat", "alpha", "effect", "auto", "cuped")
_AB_VALUE_CHARS = 24


def _ab_options(args: list[str]) -> dict[str, Any]:
    """Take the ``key=value`` tokens of ``/ab`` out of ``args`` and return the keyword arguments
    of ``start_ab``.  Only the keys in ``_AB_KEYS`` are accepted, each once, with a bounded
    value; anything else is a usage error."""
    found: dict[str, str] = {}
    rest: list[str] = []
    for token in args:
        if "=" not in token:
            rest.append(token)
            continue
        key, _, value = token.partition("=")
        key = key.lower()
        if key not in _AB_KEYS or key in found or not 0 < len(value) <= _AB_VALUE_CHARS:
            raise _Usage()
        found[key] = value.lower()
    args[:] = rest
    options: dict[str, Any] = {}
    flags = {"on": True, "off": False}
    for key, value in found.items():
        if key == "outcome":
            if value not in ("pnl", "markout"):
                raise _Usage()
            options["outcome"] = value
        elif key == "stat":
            if value not in ("mean", "median"):
                raise _Usage()
            options["statistic"] = value
        elif key == "alpha":
            options["alpha"] = _number(value, 0.001, 0.2)
        elif key == "effect":
            options["effect"] = _number(value, 1e-9, 1e9)
        elif key == "auto":
            if value not in flags:
                raise _Usage()
            options["auto_stop"] = flags[value]
        else:
            if value not in flags:
                raise _Usage()
            options["cuped"] = flags[value]
    return options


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


def _fills_digest(lang: str, ui: views.UI, name: str, fills: list[Any]) -> str:
    rows = []
    for f in fills[-15:]:
        side = f.side.value
        rows.append(
            [
                ui.clock(f.ts_init),
                f.instrument.split(":")[-1],
                ui(side) if side in ("buy", "sell") else esc(side),
                qty(f.quantity),
                num(f.price, 2),
            ]
        )
    more = f" (+{len(fills) - 15})" if len(fills) > 15 else ""
    head = t(lang, "fills_digest", name=name, n=len(fills), more=more)
    return head + "\n" + pre(table(rows, escaped=True))


def _pnl_png(title: str, curve: list[tuple[int, float]], start: float, x_label: str) -> bytes:
    """The net P&L curve against minutes since the first sample, as a PNG twice the SVG size
    so it stays sharp on a phone."""
    from vietquant.viz.raster import svg_to_png
    from vietquant.viz.svg import area_chart

    t0 = curve[0][0]
    xs = [(ts - t0) / 60e9 for ts, _ in curve]
    ys = [v - start for _, v in curve]
    chart = area_chart({"P&L": ys}, xs, title=title, width=640, height=360, x_label=x_label)
    return svg_to_png(chart.svg, scale=2)
