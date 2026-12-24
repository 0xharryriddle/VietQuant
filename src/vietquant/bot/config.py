"""The bot's configuration: who may do what, which sessions exist, when to alert.

A bot config is one JSON object.  Unknown keys are errors that name the field.  Secrets never
appear in it: ``telegram.token_env`` names the environment variable that holds the token.
Session node configs are read once, at start-up, from files; a chat can choose among them and
tune the parameters listed under ``tunable``, never upload a config or raise a risk limit.

Roles, lowest first: ``viewer`` reads (status, P&L, research), ``trader`` also starts, stops,
pauses and tunes paper and testnet sessions, ``admin`` also controls live sessions.

Re-arming a kill switch (``/resume``, or ``/run`` of a session whose switch is armed) is a
permission of its own: the users listed in ``rearm_users`` (default: the admins) may re-arm any
session, and a ``trader`` may also re-arm a ``paper`` session.  ``rearm_users`` grants nothing
else: a ``viewer`` listed there can re-arm but not start, tune or trade.

Research jobs get an allowlisted environment (:func:`vietquant.bot.research.child_env`);
``research.env`` names further variables a job may read (a data vendor's key, a proxy).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, tzinfo
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from vietquant.bot.text import LANGS

__all__ = [
    "ROLES",
    "AlertConfig",
    "BotConfig",
    "BotConfigError",
    "SessionSpec",
    "tunable_warnings",
]

ROLES = ("viewer", "trader", "admin")
_FILL_MODES = ("off", "silent", "on")


class BotConfigError(ValueError):
    """The bot config is invalid; the message names the field."""


def _keys(data: Any, where: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise BotConfigError(f"{where} must be an object")
    extra = sorted(set(data) - allowed)
    if extra:
        raise BotConfigError(f"{where}: unknown key(s) {', '.join(extra)}")
    return data


def _number(value: Any, where: str, *, low: float = 0.0, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BotConfigError(f"{where} must be a number")
    if not math.isfinite(value) or value < low:
        raise BotConfigError(f"{where} must be a finite number >= {low:g}")
    if integer and int(value) != value:
        raise BotConfigError(f"{where} must be a whole number")
    return float(value)


def _flag(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise BotConfigError(f"{where} must be true or false")
    return value


def _chat_id(value: Any, where: str) -> int:
    try:
        number = int(str(value))
    except ValueError:
        raise BotConfigError(f"{where}: {value!r} is not a numeric Telegram id") from None
    return number


@dataclass(frozen=True)
class SessionSpec:
    """One startable session: a node config file plus what a chat may change in it."""

    name: str
    config: dict[str, Any]
    base_dir: Path
    path: Path
    rules: str = "provider"
    tunable: dict[str, tuple[Decimal, Decimal]] = field(default_factory=dict)
    autostart: bool = False
    record: bool = True
    max_minutes: float | None = None
    warnings: tuple[str, ...] = ()

    @property
    def mode(self) -> str:
        return str(self.config.get("mode", "paper"))

    @property
    def instruments(self) -> list[str]:
        names: list[str] = []
        for entry in self.config.get("strategies", []):
            for name in entry.get("instruments", []) if isinstance(entry, dict) else []:
                if isinstance(name, str) and name not in names:
                    names.append(name)
        return names


@dataclass(frozen=True)
class AlertConfig:
    """Thresholds of the alerts the bot sends to ``alert_chats`` (``None``: that alert is off).

    ``cooldown_s`` is the shortest time between two alerts of one kind for one session; the
    kill switch and the end of a session always go through.  ``silence_s`` is how long a venue
    (or an instrument whose venue still talks) may be silent before the first alert, which then
    escalates at 5 min, 30 min and 2 h and is followed by a recovery message.  ``idle_min``:
    minutes without an order or a fill while the feeds are fresh.  ``stall_s``: seconds the
    event loop may stall before the watchdog thread alerts.  ``min_free_gb``: free disk space
    under the state directory."""

    drawdown_usd: float | None = None
    drawdown_pct: float | None = None
    feed_delay_ms: float | None = 2000.0
    loop_lag_ms: float | None = 250.0
    rejects_per_min: float | None = 20.0
    position_pct: float | None = 90.0
    silence_s: float | None = 30.0
    idle_min: float | None = 30.0
    stall_s: float | None = 30.0
    min_free_gb: float | None = 2.0
    cooldown_s: float = 300.0
    fills: str = "off"
    #: an executor's market close that waits, goes after a wait, or cannot be sent (urgent)
    exits: bool = True


@dataclass(frozen=True)
class BotConfig:
    users: dict[int, str]
    sessions: dict[str, SessionSpec]
    token_env: str = "VQ_TELEGRAM_TOKEN"
    api_base: str = "https://api.telegram.org"
    poll_timeout_s: int = 50
    alert_chats: tuple[int, ...] = ()
    group_chats: tuple[int, ...] = ()
    lang: str = "vi"
    timezone: str = "Asia/Ho_Chi_Minh"
    state_dir: Path = Path("~/.vietquant/bot")
    report_every_min: float | None = 60.0
    dashboard_s: float = 15.0
    alerts: AlertConfig = AlertConfig()
    research_timeout_s: float = 900.0
    research_jobs: int = 1
    research_max_memory_mb: float | None = 768.0
    confirm_s: float = 60.0
    stale_command_s: float = 120.0
    commands_per_minute: float = 30.0
    allow_live: bool = False
    recordings_max_gb: float | None = 20.0
    source: Path | None = None
    rearm_users: tuple[int, ...] | None = None  # None: the admins
    research_env: tuple[str, ...] = ()

    def role(self, user_id: int) -> str | None:
        return self.users.get(user_id)

    def may_rearm(self, user_id: int) -> bool:
        """Whether ``user_id`` may re-arm any session's kill switch (``rearm_users``, else the
        admins).  A ``trader`` may also re-arm a paper session (see the module docs)."""
        if self.rearm_users is not None:
            return user_id in self.rearm_users
        return self.users.get(user_id) == "admin"

    @classmethod
    def load(cls, path: str | Path, *, setup: bool = False) -> BotConfig:
        """Read and validate a config file; relative paths resolve against its directory.
        ``setup`` accepts an empty ``users`` table (the bot then only answers /whoami)."""
        file = Path(path).expanduser().resolve()
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except OSError as exc:
            raise BotConfigError(f"cannot read {file}: {exc.strerror}") from None
        except ValueError as exc:
            raise BotConfigError(f"{file} is not valid JSON: {exc}") from None
        if not isinstance(data, dict):
            raise BotConfigError(f"{file} must hold a JSON object")
        return cls.from_dict(data, base_dir=file.parent, source=file, setup=setup)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        source: Path | None = None,
        setup: bool = False,
    ) -> BotConfig:
        base = (base_dir or Path.cwd()).expanduser()
        top = _keys(
            dict(data),
            "config",
            {
                "description",
                "telegram",
                "users",
                "alert_chats",
                "group_chats",
                "lang",
                "timezone",
                "state_dir",
                "sessions",
                "reports",
                "alerts",
                "research",
                "confirm_s",
                "stale_command_s",
                "commands_per_minute",
                "allow_live",
                "recordings_max_gb",
                "rearm_users",
            },
        )
        tg = _keys(top.get("telegram", {}), "telegram", {"token_env", "api_base", "poll_timeout_s"})
        token_env = tg.get("token_env", "VQ_TELEGRAM_TOKEN")
        if not isinstance(token_env, str) or not token_env.isidentifier():
            raise BotConfigError("telegram.token_env must name an environment variable")
        api_base = tg.get("api_base", "https://api.telegram.org")
        if not isinstance(api_base, str):
            raise BotConfigError("telegram.api_base must be a URL")
        poll = int(_number(tg.get("poll_timeout_s", 50), "telegram.poll_timeout_s", integer=True))
        if not 1 <= poll <= 100:
            raise BotConfigError("telegram.poll_timeout_s must be 1-100")

        users_raw = top.get("users", {})
        if not isinstance(users_raw, dict):
            raise BotConfigError('users must map Telegram user ids to roles, e.g. {"123": "admin"}')
        users: dict[int, str] = {}
        for key, role in users_raw.items():
            if role not in ROLES:
                raise BotConfigError(f"users.{key}: role must be one of {', '.join(ROLES)}")
            users[_chat_id(key, "users")] = role
        if not users and not setup:
            raise BotConfigError(
                "users is empty: nobody could use the bot (run `vietquant bot telegram CONFIG "
                "--setup` and send /whoami to learn your id)"
            )
        rearm_raw = top.get("rearm_users")
        rearm_users: tuple[int, ...] | None = None
        if rearm_raw is not None:
            if not isinstance(rearm_raw, list):
                raise BotConfigError("rearm_users must list Telegram user ids")
            rearm_users = tuple(_chat_id(u, "rearm_users") for u in rearm_raw)
            strangers = sorted(u for u in rearm_users if u not in users)
            if strangers:
                raise BotConfigError(f"rearm_users: {strangers} are not listed in users")
        alert_chats = tuple(_chat_id(c, "alert_chats") for c in top.get("alert_chats", []))
        if not alert_chats:
            alert_chats = tuple(u for u, r in users.items() if r in ("trader", "admin"))
        group_chats = tuple(_chat_id(c, "group_chats") for c in top.get("group_chats", []))
        lang = top.get("lang", "vi")
        if lang not in LANGS:
            raise BotConfigError(f"lang must be one of {', '.join(LANGS)}")
        timezone = top.get("timezone", "Asia/Ho_Chi_Minh" if lang == "vi" else "UTC")
        try:
            zone(timezone)
        except (ValueError, TypeError):
            raise BotConfigError(
                f"timezone {timezone!r} is not an IANA time zone (e.g. Asia/Ho_Chi_Minh, UTC)"
            ) from None
        state_raw = top.get("state_dir", "~/.vietquant/bot")
        if not isinstance(state_raw, str) or not state_raw:
            raise BotConfigError("state_dir must be a path")
        state_dir = Path(state_raw).expanduser()
        if not state_dir.is_absolute():
            state_dir = base / state_dir

        reports = _keys(top.get("reports", {}), "reports", {"every_min", "dashboard_s"})
        every = reports.get("every_min", 60)
        report_every = None if every in (None, 0) else _number(every, "reports.every_min")
        dashboard_s = _number(reports.get("dashboard_s", 15), "reports.dashboard_s", low=5)

        alerts = _alerts(top.get("alerts", {}))
        research = _keys(
            top.get("research", {}), "research", {"timeout_s", "max_jobs", "max_memory_mb", "env"}
        )
        env_raw = research.get("env", [])
        if not isinstance(env_raw, list) or not all(
            isinstance(n, str) and n.isidentifier() for n in env_raw
        ):
            raise BotConfigError("research.env must list environment variable names")
        if token_env in env_raw or f"{token_env}_FILE" in env_raw:
            raise BotConfigError("research.env must not pass the chat token to research jobs")
        if "VIETQUANT_ALLOW_MAINNET" in env_raw:
            raise BotConfigError("research.env must not pass VIETQUANT_ALLOW_MAINNET")
        timeout = _number(research.get("timeout_s", 900), "research.timeout_s", low=1)
        jobs = int(_number(research.get("max_jobs", 1), "research.max_jobs", low=1, integer=True))
        memory = research.get("max_memory_mb", 768)
        max_memory = None if memory is None else _number(memory, "research.max_memory_mb", low=64)

        sessions_raw = top.get("sessions", {})
        if not isinstance(sessions_raw, dict):
            raise BotConfigError("sessions must map names to session objects")
        sessions = {name: _session(name, spec, base) for name, spec in sorted(sessions_raw.items())}
        return cls(
            users=users,
            sessions=sessions,
            token_env=token_env,
            api_base=api_base,
            poll_timeout_s=poll,
            alert_chats=alert_chats,
            group_chats=group_chats,
            lang=lang,
            timezone=timezone,
            state_dir=state_dir,
            report_every_min=report_every,
            dashboard_s=dashboard_s,
            alerts=alerts,
            research_timeout_s=timeout,
            research_jobs=jobs,
            research_max_memory_mb=max_memory,
            confirm_s=_number(top.get("confirm_s", 60), "confirm_s", low=5),
            stale_command_s=_number(top.get("stale_command_s", 120), "stale_command_s", low=5),
            commands_per_minute=_number(
                top.get("commands_per_minute", 30), "commands_per_minute", low=1
            ),
            allow_live=_flag(top.get("allow_live", False), "allow_live"),
            recordings_max_gb=None
            if top.get("recordings_max_gb", 20) is None
            else _number(top.get("recordings_max_gb", 20), "recordings_max_gb", low=0.01),
            source=source,
            rearm_users=rearm_users,
            research_env=tuple(env_raw),
        )


def zone(name: str) -> tzinfo:
    """The time zone ``name`` (``UTC`` needs no time-zone database); ``ValueError`` if
    unknown."""
    if name == "UTC":
        return UTC
    if not isinstance(name, str) or not name:
        raise ValueError("empty time zone")
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(str(exc)) from None


def _alerts(data: Any) -> AlertConfig:
    raw = _keys(
        data,
        "alerts",
        {
            "drawdown_usd",
            "drawdown_pct",
            "feed_delay_ms",
            "loop_lag_ms",
            "rejects_per_min",
            "position_pct",
            "silence_s",
            "idle_min",
            "stall_s",
            "min_free_gb",
            "cooldown_s",
            "fills",
            "exits",
        },
    )
    defaults = AlertConfig()
    values: dict[str, Any] = {}
    for name in (
        "drawdown_usd",
        "drawdown_pct",
        "feed_delay_ms",
        "loop_lag_ms",
        "rejects_per_min",
        "position_pct",
        "silence_s",
        "idle_min",
        "stall_s",
        "min_free_gb",
    ):
        if name in raw:
            value = raw[name]
            values[name] = None if value is None else _number(value, f"alerts.{name}")
    if "cooldown_s" in raw:
        values["cooldown_s"] = _number(raw["cooldown_s"], "alerts.cooldown_s")
    if "exits" in raw:
        if not isinstance(raw["exits"], bool):
            raise BotConfigError("alerts.exits must be true or false")
        values["exits"] = raw["exits"]
    fills = raw.get("fills", defaults.fills)
    if fills not in _FILL_MODES:
        raise BotConfigError(f"alerts.fills must be one of {', '.join(_FILL_MODES)}")
    values["fills"] = fills
    return AlertConfig(**{**defaults.__dict__, **values})


def _dec(value: Any) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def tunable_warnings(
    node: Mapping[str, Any],
    tunable: Mapping[str, tuple[Decimal, Decimal]],
    mids: Mapping[str, Decimal] | None = None,
) -> list[str]:
    """Places where a chat may set a parameter beyond the node config's own risk limits, so
    that a ``/set`` inside the tunable bounds makes the risk engine refuse every order.

    A ``max_position`` upper bound above the cap of the strategy's instrument
    (``risk.max_position_by_instrument``, else ``risk.max_position``) is reported.  With
    ``mids`` (instrument -> price, from a live quote) a ``quote_size`` upper bound whose
    notional exceeds ``risk.max_order_notional`` is reported too."""
    risk = node.get("risk")
    risk = risk if isinstance(risk, dict) else {}
    per = risk.get("max_position_by_instrument")
    per = per if isinstance(per, dict) else {}
    general_cap = _dec(risk["max_position"]) if risk.get("max_position") is not None else None
    notional_cap = (
        _dec(risk["max_order_notional"]) if risk.get("max_order_notional") is not None else None
    )
    out: list[str] = []
    for entry in node.get("strategies", []):
        if not isinstance(entry, dict):
            continue
        sid = entry.get("id")
        params = entry.get("params")
        params = params if isinstance(params, dict) else {}
        instruments = entry.get("instruments")
        instrument = params.get("instrument")
        if instrument is None and isinstance(instruments, list) and len(instruments) == 1:
            instrument = instruments[0]
        if not isinstance(instrument, str):
            continue
        for key, (_, hi) in tunable.items():
            owner, _, param = key.rpartition(".")
            if owner and owner != sid:
                continue
            if param == "max_position":
                cap = _dec(per[instrument]) if instrument in per else general_cap
                if cap is not None and hi > cap:
                    out.append(
                        f"tunable {key} may be set up to {hi:f} but the risk limit of "
                        f"{instrument} is {cap:f}: a /set above it gets every order refused"
                    )
            elif param == "quote_size" and notional_cap is not None and mids:
                mid = mids.get(instrument)
                if mid is not None and hi * mid > notional_cap:
                    out.append(
                        f"tunable {key} may be set up to {hi:f}, about {hi * mid:.0f} USD at "
                        f"{instrument} {mid:f}, above risk.max_order_notional {notional_cap:f}"
                    )
    return list(dict.fromkeys(out))


def _session(name: str, spec: Any, base: Path) -> SessionSpec:
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "_-" for c in name):
        raise BotConfigError(f"session name {name!r}: use letters, digits, _ and -")
    # "a:resume:<name>:<6 letters>" is button data, which Telegram caps at 64 bytes
    if len(name) > 24 or len(name.encode()) > 48:
        raise BotConfigError(
            f"session name {name!r} is longer than 24 characters or 48 bytes in UTF-8"
        )
    raw = _keys(
        spec,
        f"sessions.{name}",
        {"config", "rules", "tunable", "autostart", "record", "max_minutes"},
    )
    path_raw = raw.get("config")
    if not isinstance(path_raw, str):
        raise BotConfigError(f"sessions.{name}.config must be the path of a node config")
    path = Path(path_raw).expanduser()
    if not path.is_absolute():
        path = base / path
    try:
        node = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BotConfigError(f"sessions.{name}: cannot read {path}: {exc.strerror}") from None
    except ValueError as exc:
        raise BotConfigError(f"sessions.{name}: {path} is not valid JSON: {exc}") from None
    if not isinstance(node, dict):
        raise BotConfigError(f"sessions.{name}: {path} must hold a JSON object")
    mode = node.get("mode", "paper")
    if mode == "backtest":
        raise BotConfigError(
            f"sessions.{name}: a backtest config runs to the end in one go; give the bot paper, "
            "testnet or live configs and use /audit or /study for recordings"
        )
    rules = raw.get("rules", "provider")
    if rules not in ("provider", "config"):
        raise BotConfigError(f"sessions.{name}.rules must be provider or config")
    tunable: dict[str, tuple[Decimal, Decimal]] = {}
    for param, bounds in (raw.get("tunable") or {}).items():
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(isinstance(b, bool) or not isinstance(b, int | float | str) for b in bounds)
        ):
            raise BotConfigError(f"sessions.{name}.tunable.{param} must be [min, max]")
        try:
            lo, hi = (Decimal(str(b)) for b in bounds)
        except InvalidOperation:
            raise BotConfigError(
                f"sessions.{name}.tunable.{param}: bounds must be numbers"
            ) from None
        if not (lo.is_finite() and hi.is_finite()):
            raise BotConfigError(f"sessions.{name}.tunable.{param}: bounds must be finite")
        if not lo <= hi:
            raise BotConfigError(f"sessions.{name}.tunable.{param}: min is above max")
        tunable[param] = (lo, hi)
    minutes = raw.get("max_minutes")
    return SessionSpec(
        name=name,
        config=node,
        base_dir=path.parent,
        path=path,
        rules=rules,
        tunable=tunable,
        autostart=_flag(raw.get("autostart", False), f"sessions.{name}.autostart"),
        record=_flag(raw.get("record", True), f"sessions.{name}.record"),
        max_minutes=None
        if minutes is None
        else _number(minutes, f"sessions.{name}.max_minutes", low=1),
        warnings=tuple(tunable_warnings(node, tunable)),
    )
