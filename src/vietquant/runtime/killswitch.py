"""Kill switch policy: when to trip, what a trip leaves behind, and how to reset it.

The kill switch itself (blocking orders, cancelling at every broker, optionally flattening)
lives in :class:`~vietquant.runtime.kernel.Runtime` and
:class:`~vietquant.runtime.node.TradingNode`; this module is the sans-IO core they share.  It
does no network, no asyncio and reads no clock: every method takes the time (nanoseconds, any
consistent clock) from its caller.

* :class:`KillConfig` -- the ``killswitch`` section of a node config (strict ``from_dict``).
* :class:`KillMonitor` -- the *automatic* triggers that need observations over time: stale
  market data, a feed silent for too long (a websocket that stayed disconnected), the share of
  orders the venue rejected over a window.  Feed it what happens, ask :meth:`KillMonitor.check`
  on a timer.  Triggers that other components detect (daily loss, reconciliation mismatch, a
  position over its limit on the venue, a failed feed or broker) call ``kill_switch`` directly
  with their own :class:`Code`.
* :class:`KillState` and the file helpers -- the *state file* a trip writes (``armed``, code,
  reason, time) and that a restarted node refuses to run past, the *trigger file* whose
  appearance trips a running node (``vietquant live kill``), and :func:`reset`, the explicit
  human decision that clears both.

Trigger codes (``Code``) are stable strings: they name the counter in
:mod:`vietquant.diagnostics` (``trigger:<code>``) and the ``code`` of the state file.
"""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant import diagnostics as diag

SCHEMA = "vietquant.killswitch/1"
_NS = 1_000_000_000


class Code:
    """The reason families of a trip (the ``code`` of the state file and of the counters)."""

    MANUAL = "manual"  # an API call or the node's own ``kill``
    FILE = "file"  # the trigger file appeared
    SIGNAL = "signal"  # SIGUSR1
    DAILY_LOSS = "daily_loss"
    CONSECUTIVE_REJECTS = "consecutive_rejects"
    REJECT_RATE = "reject_rate"
    STALE_DATA = "stale_data"
    DISCONNECTED = "disconnected"
    RECONCILE = "reconcile"
    POSITION_LIMIT = "position_limit"
    FEED_FAILED = "feed_failed"
    BROKER_FAILED = "broker_failed"
    HANDLER_ERROR = "handler_error"
    PROCESSING_ERROR = "processing_error"

    ALL = (
        MANUAL,
        FILE,
        SIGNAL,
        DAILY_LOSS,
        CONSECUTIVE_REJECTS,
        REJECT_RATE,
        STALE_DATA,
        DISCONNECTED,
        RECONCILE,
        POSITION_LIMIT,
        FEED_FAILED,
        BROKER_FAILED,
        HANDLER_ERROR,
        PROCESSING_ERROR,
    )


def note_trigger(code: str) -> None:
    """Count one trip in the diagnostics (``trigger:<code>``)."""
    diag.count(__name__, f"trigger:{code}")


class KillStateError(ValueError):
    """A kill-switch state file that cannot be read (the node must not guess it was clear)."""


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _positive_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{path} must be a positive number")
    return float(value)


@dataclass(frozen=True, slots=True)
class KillConfig:
    """``killswitch`` section; ``None`` disables an automatic trigger.

    ``stale_data_ms``: trip when the latest market event of a watched instrument is this old on
    the node clock, ``now - ts_event``: data that arrives late, waits in the node's queue or
    stops coming is as stale as a silent feed.  An instrument that has not delivered anything
    since the node started counts from the start.
    ``reject_rate`` (a fraction in ``(0, 1]``): trip when, over the last ``reject_window_s``
    seconds, at least that share of the orders sent to the venue was rejected by it, once at
    least ``reject_min_orders`` were sent (risk-engine refusals never reach the venue and do not
    count; ``risk.max_consecutive_rejects`` covers those).  ``disconnect_s``: trip when a feed
    has been silent, or was away before it reconnected, longer than this.  ``flatten``: after the
    cancels, send reduce-only IOC market orders for every open position (off by default).
    ``state_file`` / ``trigger_file``: paths (the node resolves relative ones against the config's
    directory; a ``testnet`` or ``live`` node defaults both).  ``poll_s``: how often the node
    checks the trigger file and the monitor.  ``handle_signal``: trip on SIGUSR1 where the
    platform has it.  ``cancel_timeout_s``: how long one broker's ``cancel_all`` may take.
    """

    stale_data_ms: int | None = None
    reject_rate: float | None = None
    reject_window_s: float = 60.0
    reject_min_orders: int = 5
    disconnect_s: float | None = None
    flatten: bool = False
    state_file: str | None = None
    trigger_file: str | None = None
    poll_s: float = 0.5
    handle_signal: bool = True
    cancel_timeout_s: float = 10.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> KillConfig:
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"killswitch: unknown keys {unknown}; allowed: {sorted(known)}")
        if data.get("stale_data_ms") is not None:
            _positive_int(data["stale_data_ms"], "killswitch.stale_data_ms")
        if data.get("reject_rate") is not None:
            rate = _positive_number(data["reject_rate"], "killswitch.reject_rate")
            if rate > 1:
                raise ValueError("killswitch.reject_rate is a fraction in (0, 1]")
            data["reject_rate"] = rate
        if "reject_min_orders" in data:
            _positive_int(data["reject_min_orders"], "killswitch.reject_min_orders")
        for key in ("reject_window_s", "poll_s", "cancel_timeout_s"):
            if key in data:
                data[key] = _positive_number(data[key], f"killswitch.{key}")
        if data.get("disconnect_s") is not None:
            data["disconnect_s"] = _positive_number(data["disconnect_s"], "killswitch.disconnect_s")
        for key in ("flatten", "handle_signal"):
            if key in data and not isinstance(data[key], bool):
                raise ValueError(f"killswitch.{key} must be true or false")
        for key in ("state_file", "trigger_file"):
            if data.get(key) is not None and (not isinstance(data[key], str) or not data[key]):
                raise ValueError(f"killswitch.{key} must be a nonempty path string")
        return cls(**data)

    @property
    def monitors(self) -> bool:
        """Whether any time-based automatic trigger is configured."""
        return (
            self.stale_data_ms is not None
            or self.reject_rate is not None
            or self.disconnect_s is not None
        )


@dataclass(frozen=True, slots=True)
class Trigger:
    """An automatic trip decided by :class:`KillMonitor`."""

    code: str
    reason: str
    details: Mapping[str, str] = field(default_factory=dict)


class KillMonitor:
    """Stale data, feed silence and venue reject rate, evaluated from what the caller reports."""

    def __init__(self, config: KillConfig) -> None:
        self.config = config
        self._started_ns: int | None = None
        # watched instrument -> exchange time of its latest market event (or the start)
        self._market: dict[str, int] = {}
        self._delivered: set[str] = set()  # watched instruments that have sent an event
        self._feeds: dict[str, int] = {}  # feed -> last event
        self._sent: deque[int] = deque()
        self._rejected: deque[int] = deque()

    def start(self, now_ns: int, instruments: Iterable[str] = ()) -> None:
        """Begin watching ``instruments``; silence is measured from ``now_ns`` until data comes."""
        self._started_ns = now_ns
        for instrument in instruments:
            self._market.setdefault(instrument, now_ns)

    def rearm(self, now_ns: int) -> None:
        """After a reset: forget old rejects and measure silence from ``now_ns`` again, so the
        condition that tripped the switch has to recur to trip it again."""
        self._sent.clear()
        self._rejected.clear()
        for instrument in self._market:
            self._market[instrument] = now_ns
        for feed in self._feeds:
            self._feeds[feed] = now_ns

    def watch_feed(self, feed: str, now_ns: int) -> None:
        """Expect events from ``feed``; its silence counts from ``now_ns``."""
        self._feeds.setdefault(feed, now_ns)

    def on_market(self, instrument: str, ts_event_ns: int) -> None:
        """A market event arrived for ``instrument`` (any instrument is accepted; only watched
        ones are checked).  ``ts_event_ns`` is its exchange time (its ``ts_init`` when it has
        none): the data is as old as the node clock is ahead of it."""
        if instrument in self._market:
            self._market[instrument] = ts_event_ns
            self._delivered.add(instrument)

    def on_feed(self, feed: str, now_ns: int) -> None:
        """Some event arrived from ``feed``."""
        self._feeds[feed] = now_ns

    def on_reconnect(self, feed: str, now_ns: int) -> Trigger | None:
        """``feed`` reconnected: a trip if it had been away longer than ``disconnect_s``."""
        limit = self.config.disconnect_s
        last = self._feeds.get(feed)
        self._feeds[feed] = now_ns
        if limit is None or last is None:
            return None
        away = (now_ns - last) / _NS
        if away > limit:
            return self._disconnected(feed, away)
        return None

    def on_order(self, now_ns: int) -> None:
        """An order was sent to the venue."""
        if self.config.reject_rate is not None:
            self._sent.append(now_ns)

    def on_reject(self, now_ns: int) -> Trigger | None:
        """The venue rejected an order; returns the trip when the rate over the window is hit."""
        if self.config.reject_rate is None:
            return None
        self._rejected.append(now_ns)
        return self._reject_trigger(now_ns)

    def check(self, now_ns: int) -> Trigger | None:
        """Evaluate the time-based triggers; the first that holds, else ``None``."""
        cfg = self.config
        if cfg.disconnect_s is not None:
            for feed, last in self._feeds.items():
                away = (now_ns - last) / _NS
                if away > cfg.disconnect_s:
                    return self._disconnected(feed, away)
        if cfg.stale_data_ms is not None:
            limit_ns = cfg.stale_data_ms * 1_000_000
            for instrument, last in self._market.items():
                age = now_ns - last
                if age > limit_ns:
                    ms = age // 1_000_000
                    if instrument in self._delivered:
                        reason = (
                            f"latest market data for {instrument} is {ms} ms old "
                            f"(limit {cfg.stale_data_ms} ms)"
                        )
                    else:
                        reason = (
                            f"no market data for {instrument} for {ms} ms "
                            f"(limit {cfg.stale_data_ms} ms)"
                        )
                    return Trigger(
                        Code.STALE_DATA,
                        reason,
                        {"instrument": instrument, "age_ms": str(ms)},
                    )
        if cfg.reject_rate is not None:
            return self._reject_trigger(now_ns)
        return None

    def _disconnected(self, feed: str, away_s: float) -> Trigger:
        limit = self.config.disconnect_s
        return Trigger(
            Code.DISCONNECTED,
            f"feed {feed} silent or disconnected for {away_s:.1f} s (limit {limit} s)",
            {"feed": feed, "away_s": f"{away_s:.3f}"},
        )

    def _reject_trigger(self, now_ns: int) -> Trigger | None:
        cfg = self.config
        assert cfg.reject_rate is not None
        cutoff = now_ns - int(cfg.reject_window_s * _NS)
        for queue in (self._sent, self._rejected):
            while queue and queue[0] < cutoff:
                queue.popleft()
        sent, rejected = len(self._sent), len(self._rejected)
        if sent >= cfg.reject_min_orders and rejected >= cfg.reject_rate * sent:
            return Trigger(
                Code.REJECT_RATE,
                f"venue rejected {rejected} of {sent} orders in {cfg.reject_window_s:g} s "
                f"(limit {cfg.reject_rate:.0%})",
                {"sent": str(sent), "rejected": str(rejected)},
            )
        return None


# -- state file and trigger file -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KillState:
    """What a trip leaves on disk.  ``armed`` false records a reset (kept for the audit trail)."""

    armed: bool
    code: str = ""
    reason: str = ""
    ts_ns: int = 0
    details: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "armed": self.armed,
            "code": self.code,
            "reason": self.reason,
            "ts_ns": self.ts_ns,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KillState:
        if data.get("schema") != SCHEMA or not isinstance(data.get("armed"), bool):
            raise KillStateError(f"not a {SCHEMA} state file")
        details = data.get("details", {})
        if not isinstance(details, dict):
            raise KillStateError("state file 'details' must be an object")
        return cls(
            armed=data["armed"],
            code=str(data.get("code", "")),
            reason=str(data.get("reason", "")),
            ts_ns=int(data.get("ts_ns", 0)),
            details={str(k): str(v) for k, v in details.items()},
        )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` so a reader sees the old or the new file, never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_state(path: str | Path, state: KillState) -> None:
    """Write the state file atomically."""
    _write_json(Path(path), state.to_dict())


def read_state(path: str | Path) -> KillState | None:
    """The state file's content, ``None`` when there is none.  A file that cannot be parsed
    raises :class:`KillStateError`: a corrupt state is not a clear one."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise KillStateError(f"{target} is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise KillStateError(f"{target} must contain a JSON object")
    return KillState.from_dict(data)


def request_kill(path: str | Path, reason: str, now_ns: int, by: str = "cli") -> bool:
    """Create the trigger file a running node watches; returns ``False`` if it already exists
    (a request is already pending).  Creation is atomic."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"reason": reason, "ts_ns": now_ns, "by": by}, sort_keys=True)
    try:
        with target.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    except FileExistsError:
        return False
    return True


def read_request(path: str | Path) -> str | None:
    """The reason in the trigger file, ``""`` if the file is there but has none, ``None`` if
    there is no trigger file."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return ""
    try:
        data = json.loads(text)
    except ValueError:
        return text.strip()[:200]
    if isinstance(data, dict):
        return str(data.get("reason", ""))[:200]
    return ""


def reset(
    state_path: str | Path | None, trigger_path: str | Path | None, now_ns: int
) -> KillState | None:
    """Clear the kill switch on disk after a human decision: remove the trigger file and record
    ``armed: false`` in the state file (the previous reason is kept in ``details``).  Returns the
    state that was cleared, ``None`` if the switch was not armed."""
    previous: KillState | None = None
    if state_path is not None:
        previous = read_state(state_path)
    if trigger_path is not None:
        Path(trigger_path).unlink(missing_ok=True)
    if state_path is not None and previous is not None and previous.armed:
        write_state(
            state_path,
            KillState(
                armed=False,
                code=previous.code,
                reason=previous.reason,
                ts_ns=now_ns,
                details={**previous.details, "reset_ts_ns": str(now_ns)},
            ),
        )
        return previous
    return None


def selftest() -> list[str]:
    """Offline check of the core against known cases; returns the problems (empty: healthy)."""
    import tempfile

    problems: list[str] = []
    monitor = KillMonitor(KillConfig(stale_data_ms=10, reject_rate=0.5, reject_min_orders=2))
    monitor.start(0, ["X:A"])
    trigger = monitor.check(11_000_000)
    if trigger is None or trigger.code != Code.STALE_DATA:
        problems.append("stale market data did not trip")
    monitor.on_market("X:A", 11_000_000)
    if monitor.check(12_000_000) is not None:
        problems.append("fresh market data tripped")
    monitor.on_market("X:A", 1_000_000)  # arrives now, stamped 11 ms ago
    trigger = monitor.check(12_000_000)
    if trigger is None or trigger.code != Code.STALE_DATA:
        problems.append("lagging market data did not trip")
    monitor.on_order(0)
    monitor.on_order(0)
    monitor.on_reject(0)
    rejected = monitor.on_reject(0)
    if rejected is None or rejected.code != Code.REJECT_RATE:
        problems.append("a reject rate of 100% did not trip")
    with tempfile.TemporaryDirectory() as folder:
        state_file, request_file = Path(folder) / "state.json", Path(folder) / "kill"
        write_state(state_file, KillState(True, Code.MANUAL, "selftest", 1))
        read = read_state(state_file)
        if read is None or not read.armed or read.reason != "selftest":
            problems.append("the state file did not round-trip")
        if (
            not request_kill(request_file, "selftest", 1)
            or read_request(request_file) != "selftest"
        ):
            problems.append("the kill request file did not round-trip")
        if reset(state_file, request_file, 2) is None or request_file.exists():
            problems.append("reset did not clear the trigger and state")
    return problems


__all__ = [
    "SCHEMA",
    "Code",
    "KillConfig",
    "KillMonitor",
    "KillState",
    "KillStateError",
    "Trigger",
    "note_trigger",
    "read_request",
    "read_state",
    "request_kill",
    "reset",
    "selftest",
    "write_state",
]
