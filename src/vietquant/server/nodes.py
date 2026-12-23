"""Trading nodes behind the API server: ``GET /nodes``, ``POST /nodes/{name}/start`` and friends.

Node configs are loaded once, at server start (``vietquant serve --node CONFIG``), never over
HTTP; every start builds a fresh :class:`~vietquant.runtime.node.TradingNode` from the loaded
config.  Backtest nodes run to completion on the job pool; paper nodes run on the server's
asyncio loop via ``run_live``.  A ``live`` node is refused at load unless the server was started
with ``allow_live`` (``--allow-live``) *and* the config carries its own acknowledgement.

Events of a node stream to WebSocket topic ``node:<name>`` as ``event.to_dict()`` JSON
(orders, fills, positions, account, logs; trades/quotes/bars only when ``market_data_ms`` is
set, at most one per kind and instrument per interval of *event* time).

Control: ``start`` and ``stop`` need the ``trader`` role, ``halt`` (the kill switch) ``trader``
or ``risk``, ``rearm`` the ``risk`` role only, so whoever trades cannot undo a stop.  A re-arm
appends who did it and why to the node's kill-switch audit file and syncs it before anything is
cleared; a node without kill-switch files (a paper config without ``killswitch.state_file``)
cannot be re-armed over HTTP.  ``SIGUSR1`` to a server process whose event loop runs in the
main thread (``vietquant serve``) halts every running node, as ``halt`` does for one.

Wire it with ``serve(config, extensions=[node_extension(load_node_specs(paths))])``.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import json
import logging
import signal
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vietquant.runtime.events import (
    AccountEvent,
    BarEvent,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
)
from vietquant.server.auth import RateLimiter
from vietquant.server.routes import ApiError, Request, Response, RouteTable, dumps

if TYPE_CHECKING:
    from vietquant.runtime.node import TradingNode
    from vietquant.server.app import ApiServer

__all__ = ["NodeSpec", "load_node_specs", "node_extension"]

log = logging.getLogger("vietquant.server.nodes")

_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_CORE = (OrderEvent, FillEvent, PositionEvent, AccountEvent, LogEvent)
_MARKET = (TradeTick, QuoteTick, BarEvent)
_BUSY = ("queued", "running", "stopping")
_LOG_TAIL = 20
_PAGE_DEFAULT, _PAGE_MAX = 1000, 10_000
_OUTBOX_MAX = 5000  # worker-thread events waiting for the loop (back-pressure above this)
_BATCH = 50  # events published per loop turn when draining a backtest
_WEBHOOK_MAX_BODY = 16_384  # bytes of one alert; larger bodies are refused unread
_STALL_S = 5.0  # longest the worker waits for the loop before counting events as dropped


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """One loaded node config: its API name, the config mapping and its base directory."""

    name: str
    config: dict[str, Any]
    base_dir: Path


def load_node_specs(paths: Iterable[Path]) -> list[NodeSpec]:
    """Read JSON node configs; the name is the config's ``name`` or the file stem."""
    specs: list[NodeSpec] = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"cannot read {path}: {exc.strerror}") from None
        except ValueError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from None
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a JSON object")
        name = data.get("name", path.stem)
        specs.append(NodeSpec(name, data, path.resolve().parent))
    return specs


class _Entry:
    """One configured node: its current run (if any) and a thread-safe view of its events."""

    def __init__(self, spec: NodeSpec, mode: str, limits: dict[str, Any]) -> None:
        self.spec = spec
        self.limits = limits
        self.job: Any = None
        self.name = spec.name
        self.mode = mode
        self.node: TradingNode | None = None
        self.webhook_id: str | None = None  # id of the node's webhook strategy, if configured
        self.state = "idle"
        self.started: str | None = None
        self.finished: str | None = None
        self.error: str | None = None
        self.result: dict[str, Any] | None = None
        self.threaded = False
        self.lock = threading.Lock()
        self.tasks: set[asyncio.Task[Any]] = set()
        self._reset()

    def _reset(self) -> None:
        with self.lock:
            self.orders: dict[str, OrderEvent] = {}
            self.fills: list[FillEvent] = []
            self.positions: dict[str, PositionEvent] = {}
            self.account: AccountEvent | None = None
            self.logs: collections.deque[LogEvent] = collections.deque(maxlen=_LOG_TAIL)
            self.outbox: collections.deque[dict[str, Any]] = collections.deque()
            self.draining = False
            self.dropped = 0
            self.last_market: dict[tuple[str, str], int] = {}
            self.result = None
            self.error = None
            self.finished = None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _page(req: Request) -> tuple[int, int]:
    def number(name: str, default: int, low: int, high: int) -> int:
        values = req.query.get(name)
        if not values:
            return default
        try:
            value = int(values[-1])
        except ValueError:
            value = low - 1
        if not low <= value <= high:
            raise ApiError(400, "invalid_query", f"Query parameter {name!r} must be {low}..{high}.")
        return value

    return number("offset", 0, 0, 10**9), number("limit", _PAGE_DEFAULT, 1, _PAGE_MAX)


def node_extension(
    specs: Iterable[NodeSpec],
    *,
    allow_live: bool = False,
    market_data_ms: int | None = None,
    factory: Callable[..., TradingNode] | None = None,
) -> Callable[[RouteTable, ApiServer], None]:
    """Build the ``register_routes(table, server)`` extension for ``specs``.

    Every spec is built once here so configuration errors surface at startup (a
    :class:`~vietquant.runtime.nodeconfig.NodeConfigError`, also for a ``live`` node without
    ``allow_live``).  ``factory(config, base_dir=..., allow_live=...)`` defaults to
    ``TradingNode``; tests pass a partial with ``provider_factory``/``events``/``rules``.
    """
    from vietquant.runtime.node import TradingNode
    from vietquant.runtime.nodeconfig import NodeConfigError

    if market_data_ms is not None and market_data_ms < 0:
        raise ValueError("market_data_ms must be non-negative")
    make = factory or TradingNode
    entries: dict[str, _Entry] = {}
    for spec in specs:
        if not isinstance(spec.name, str) or not spec.name or not set(spec.name) <= _NAME_CHARS:
            raise NodeConfigError(
                f"node name {spec.name!r} must be non-empty and use only letters, digits, '.', "
                "'_' and '-'"
            )
        if spec.name in entries:
            raise NodeConfigError(f"duplicate node name {spec.name!r}")
        if spec.config.get("mode") == "live" and not allow_live:
            raise NodeConfigError(
                f"node {spec.name!r} has mode 'live': the server refuses live nodes unless "
                "started with --allow-live (the config must also carry "
                '"i_understand_this_sends_real_orders": true)'
            )
        probe = make(spec.config, base_dir=spec.base_dir, allow_live=allow_live)
        entry = _Entry(spec, probe.mode, dataclasses.asdict(probe.runtime.risk.config))
        hook = _webhook_strategy(probe)
        entry.webhook_id = None if hook is None else hook.id
        entries[spec.name] = entry
    interval_ns = None if market_data_ms is None else market_data_ms * 1_000_000

    def register_routes(table: RouteTable, server: ApiServer) -> None:
        server.hub.add_topic("node")
        ext = _Nodes(entries, server, make, allow_live, interval_ns)
        usr1 = getattr(signal, "SIGUSR1", None)
        if usr1 is not None:  # no loop, or not the main thread: no handler (tests, notebooks)
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                asyncio.get_running_loop().add_signal_handler(usr1, ext.halt_all)
        tags = ("nodes",)
        obj = {"type": "object"}
        paging = (
            ("limit", f"Items per page (1..{_PAGE_MAX}, default {_PAGE_DEFAULT})."),
            ("offset", "Items to skip."),
        )
        table.add("GET", "/nodes", ext.list, summary="List trading nodes", tags=tags, response=obj)
        table.add(
            "GET", "/nodes/{name}", ext.summary, summary="Node summary", tags=tags, response=obj
        )
        table.add(
            "GET",
            "/nodes/{name}/orders",
            ext.orders,
            summary="Latest state of every order of the current or last run",
            tags=tags,
            response=obj,
            query=(("state", "Only orders in this state."), *paging),
        )
        table.add(
            "GET",
            "/nodes/{name}/fills",
            ext.fills,
            summary="Fills of the current or last run",
            tags=tags,
            response=obj,
            query=paging,
        )
        table.add(
            "GET",
            "/nodes/{name}/positions",
            ext.positions,
            summary="Open positions and the account",
            tags=tags,
            response=obj,
        )
        if any(entry.webhook_id is not None for entry in entries.values()):
            table.add(
                "POST",
                "/nodes/{name}/webhook",
                ext.webhook,
                public=True,
                summary=(
                    "Receive a TradingView-style alert for a node with a webhook strategy. "
                    "No bearer token: the alert's HMAC signature (X-VQ-Signature: sha256=<hex>) "
                    "or body secret authenticates it. Bodies over 16384 bytes are refused (413)."
                ),
                tags=tags,
                request={"type": "object", "description": "alert JSON (docs/live.md)"},
                response={
                    "type": "object",
                    "properties": {
                        "status": {"type": "integer"},
                        "code": {"type": "string"},
                        "message": {"type": "string"},
                        "key": {"type": "string"},
                    },
                },
                max_body=_WEBHOOK_MAX_BODY,
            )
        for action, text, status, role in (
            (
                "start",
                "Start a node (backtests run on the job pool, paper nodes live)",
                202,
                "trader",
            ),
            ("stop", "Gracefully stop a running paper node", 202, "trader"),
            ("halt", "Kill switch: block new orders and cancel open ones", 200, "halt"),
            (
                "rearm",
                "Clear the kill switch of a running node (role 'risk'; audited before it acts)",
                200,
                "rearm",
            ),
        ):
            body = (
                {"type": "object", "properties": {"reason": {"type": "string"}}}
                if action in ("halt", "rearm")
                else None
            )
            table.add(
                "POST",
                f"/nodes/{{name}}/{action}",
                getattr(ext, action),
                role=role,
                summary=text,
                tags=tags,
                request=body,
                response=obj,
                status=status,
            )

    return register_routes


class _Nodes:
    """Handlers and run management; every method runs on the server's event loop."""

    def __init__(
        self,
        entries: dict[str, _Entry],
        server: ApiServer,
        make: Callable[..., TradingNode],
        allow_live: bool,
        interval_ns: int | None,
    ) -> None:
        self.entries = entries
        self.server = server
        self.make = make
        self.allow_live = allow_live
        self.interval_ns = interval_ns
        cfg = server.config
        self._hook_limiter = RateLimiter(cfg.rate_per_minute, cfg.rate_burst)

    # -- lookup and views ---------------------------------------------------------------

    def _entry(self, req: Request) -> _Entry:
        entry = self.entries.get(req.params["name"])
        if entry is None:
            raise ApiError(404, "unknown_node", "No such node.")
        return entry

    def _state(self, entry: _Entry) -> str:
        if entry.state == "queued" and entry.job is not None and entry.job.state == "running":
            return "running"
        return entry.state

    def _books(self, entry: _Entry) -> tuple[AccountEvent | None, list[PositionEvent]]:
        node = entry.node
        if node is not None and entry.state in _BUSY and not entry.threaded:
            rt = node.runtime  # same thread as the run: read the live books
            ts = rt.clock.now_ns
            return rt.accounting.account_event(ts), rt.accounting.position_events(ts)
        with entry.lock:
            return entry.account, [p for p in entry.positions.values() if p.quantity != 0]

    def _kill(self, entry: _Entry) -> tuple[bool, str]:
        node = entry.node
        if node is None:
            return False, ""
        risk = node.runtime.risk
        return risk.killed, risk.kill_reason

    def _events(self, entry: _Entry) -> int:
        node = entry.node
        if node is None:
            return 0
        return node.runtime.events_processed if entry.state in _BUSY else node.result.events

    def _brief(self, entry: _Entry) -> dict[str, Any]:
        account, _ = self._books(entry)
        killed, reason = self._kill(entry)
        return {
            "name": entry.name,
            "mode": entry.mode,
            "state": self._state(entry),
            "started": entry.started,
            "events": self._events(entry),
            "equity": None if account is None else account.equity,
            "killed": killed,
            "kill_reason": reason,
        }

    async def list(self, req: Request) -> dict[str, Any]:
        return {"nodes": [self._brief(e) for e in self.entries.values()]}

    async def summary(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        account, positions = self._books(entry)
        with entry.lock:
            states: dict[str, int] = {}
            for order in entry.orders.values():
                states[order.state.value] = states.get(order.state.value, 0) + 1
            orders, fills = len(entry.orders), len(entry.fills)
            logs = [item.to_dict() for item in entry.logs]
            dropped = entry.dropped
        node = entry.node
        limits = entry.limits if node is None else dataclasses.asdict(node.runtime.risk.config)
        return {
            **self._brief(entry),
            "finished": entry.finished,
            "error": entry.error,
            "currency": None if account is None else account.currency,
            "cash": None if account is None else account.cash,
            "positions": [p.to_dict() for p in positions],
            "orders": orders,
            "order_states": dict(sorted(states.items())),
            "fills": fills,
            "risk_limits": limits,
            "logs": logs,
            "events_dropped": dropped,
            "result": entry.result,
        }

    async def orders(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        offset, limit = _page(req)
        wanted = req.query.get("state")
        if wanted:
            try:
                state = OrderState(wanted[-1])
            except ValueError:
                raise ApiError(
                    400, "invalid_query", f"state must be one of {[s.value for s in OrderState]}."
                ) from None
        with entry.lock:
            items = [o for o in entry.orders.values() if not wanted or o.state is state]
        return _paged("orders", items, offset, limit)

    async def fills(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        offset, limit = _page(req)
        with entry.lock:
            items = list(entry.fills[offset : offset + limit])
            total = len(entry.fills)
        return {"total": total, "offset": offset, "fills": [f.to_dict() for f in items]}

    async def positions(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        account, positions = self._books(entry)
        return {
            "positions": [p.to_dict() for p in positions],
            "account": None if account is None else account.to_dict(),
        }

    # -- events -------------------------------------------------------------------------

    def _publish(self, entry: _Entry, event: dict[str, Any]) -> None:
        self.server.hub.publish(f"node:{entry.name}", event)

    def _announce(self, entry: _Entry, level: str, message: str) -> None:
        now = time.time_ns()
        event = LogEvent(
            ts_event=now, ts_init=now, level=level, message=message, source="server.nodes"
        )
        with entry.lock:
            entry.logs.append(event)
        self._publish(entry, event.to_dict())

    def _attach(self, entry: _Entry, node: TradingNode, loop: asyncio.AbstractEventLoop) -> None:
        """Mirror the node's bus into the entry's view and the WebSocket topic."""
        interval = self.interval_ns

        def on_event(event: Event) -> None:
            kind = type(event)
            if kind in _MARKET:
                if interval is None:
                    return
                key = (event.kind, getattr(event, "instrument", ""))
                last = entry.last_market.get(key)
                if last is not None and event.ts_event - last < interval:
                    return
                entry.last_market[key] = event.ts_event
            else:
                with entry.lock:
                    if kind is OrderEvent:
                        entry.orders[event.client_order_id] = event  # type: ignore[attr-defined]
                    elif kind is FillEvent:
                        entry.fills.append(event)  # type: ignore[arg-type]
                    elif kind is PositionEvent:
                        entry.positions[event.instrument] = event  # type: ignore[attr-defined]
                    elif kind is AccountEvent:
                        entry.account = event  # type: ignore[assignment]
                    else:
                        entry.logs.append(event)  # type: ignore[arg-type]
            payload = event.to_dict()
            if entry.threaded:
                self._enqueue(entry, payload, loop)
            else:
                self._publish(entry, payload)

        node.runtime.bus.subscribe((*_CORE, *_MARKET), on_event, priority=1_000_000)

    def _enqueue(
        self, entry: _Entry, payload: dict[str, Any], loop: asyncio.AbstractEventLoop
    ) -> None:
        """Worker thread -> loop hand-off with back-pressure (a slow client cannot grow memory)."""
        deadline = time.monotonic() + _STALL_S
        while len(entry.outbox) >= _OUTBOX_MAX and time.monotonic() < deadline:
            time.sleep(0.001)
        with entry.lock:
            if len(entry.outbox) >= _OUTBOX_MAX:
                entry.dropped += 1
                return
            entry.outbox.append(payload)
            kick = not entry.draining
            entry.draining = True
        if kick:
            loop.call_soon_threadsafe(self._spawn_drain, entry)

    def _spawn_drain(self, entry: _Entry) -> None:
        task = asyncio.get_running_loop().create_task(self._drain(entry))
        entry.tasks.add(task)
        task.add_done_callback(entry.tasks.discard)

    async def _drain(self, entry: _Entry) -> None:
        while True:
            with entry.lock:
                batch = [entry.outbox.popleft() for _ in range(min(_BATCH, len(entry.outbox)))]
                if not batch:
                    entry.draining = False
                    return
            for payload in batch:
                self._publish(entry, payload)
            await asyncio.sleep(0.002)  # let slow WebSocket writers keep up

    async def _flushed(self, entry: _Entry) -> None:
        while entry.draining:  # noqa: ASYNC110 - the flag is cleared from other threads
            await asyncio.sleep(0.005)

    # -- control ------------------------------------------------------------------------

    def _adopt(self, entry: _Entry) -> None:
        """Final books and summary from the node's result once its run is over."""
        node = entry.node
        assert node is not None
        result = node.result
        with entry.lock:
            if result.account is not None:
                entry.account = result.account
            if result.positions:
                entry.positions = {p.instrument: p for p in result.positions}
        entry.result = result.summary()

    async def start(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        if entry.state in _BUSY:
            raise ApiError(409, "node_busy", f"Node {entry.name!r} is already {entry.state}.")
        from vietquant.runtime.nodeconfig import NodeConfigError

        try:
            node = self.make(
                entry.spec.config, base_dir=entry.spec.base_dir, allow_live=self.allow_live
            )
        except NodeConfigError as exc:
            raise ApiError(400, "invalid_node", str(exc)) from None
        loop = asyncio.get_running_loop()
        entry._reset()
        entry.job = None
        entry.node = node
        entry.threaded = node.mode == "backtest"
        entry.started = _now()
        self._attach(entry, node, loop)
        owner = req.principal.name
        if entry.threaded:
            assert self.server.jobs is not None
            job = self.server.jobs.submit(
                f"node:{entry.name}", lambda: {"summary": node.run().summary()}, owner
            )
            entry.job = job
            entry.state = "queued"
            self._track(entry, self._watch(entry, job))
        else:
            entry.state = "running"
            self._track(entry, self._run_live(entry, node))
        self._announce(entry, "info", f"node started by {owner}")
        return self._brief(entry)

    def _track(self, entry: _Entry, coro: Any) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        entry.tasks.add(task)
        task.add_done_callback(entry.tasks.discard)

    async def _watch(self, entry: _Entry, job: Any) -> None:
        await job.finished.wait()
        await self._flushed(entry)
        if job.state == "done":
            self._adopt(entry)
            self._end(entry, None)
        else:
            self._end(entry, job.error[2] if job.error else "job failed")

    async def _run_live(self, entry: _Entry, node: TradingNode) -> None:
        from vietquant.runtime.nodeconfig import NodeConfigError

        error = None
        try:
            await node.run_live(install_signal_handlers=False)
        except asyncio.CancelledError:
            raise
        except NodeConfigError as exc:
            error = str(exc)
        except Exception as exc:
            log.exception("node %s failed", entry.name)
            error = f"{type(exc).__name__}: the node failed (see the server log)"
        else:
            self._adopt(entry)
        self._end(entry, error)

    def _end(self, entry: _Entry, error: str | None) -> None:
        entry.finished = _now()
        entry.error = error
        entry.state = "failed" if error else "finished"
        self._announce(entry, "error" if error else "info", error or "node finished")

    def _running_paper(self, entry: _Entry, action: str) -> TradingNode:
        node = entry.node
        if entry.mode == "backtest" and entry.state in _BUSY:
            raise ApiError(
                409, "not_supported", f"A running backtest cannot be {action}: it runs to the end."
            )
        if node is None or entry.state not in ("running", "stopping"):
            raise ApiError(409, "node_not_running", f"Node {entry.name!r} is not running.")
        return node

    async def webhook(self, req: Request) -> Response:
        """Hand one alert to the running node's webhook strategy.  The alert authenticates
        itself; this handler never logs or echoes the body or the headers."""
        entry = self.entries.get(req.params["name"])
        if entry is None or entry.webhook_id is None:
            raise ApiError(404, "not_found", "Not found.")
        wait = self._hook_limiter.check(f"{req.ip}|{entry.name}")
        if wait > 0:
            raise ApiError(
                429, "rate_limited", "Rate limit exceeded.", {"Retry-After": str(int(wait) + 1)}
            )
        node = entry.node
        strategy = None if node is None or entry.state not in _BUSY else _webhook_strategy(node)
        if strategy is None:
            raise ApiError(503, "node_not_running", "The node is not running.")
        answer = strategy.ingest(req.body, req.headers.get("x-vq-signature"))
        return Response(answer.status, dumps(answer.to_dict()))

    async def stop(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        node = self._running_paper(entry, "stopped")
        if entry.state == "running":
            entry.state = "stopping"
            self._announce(entry, "info", f"stop requested by {req.principal.name}")
            node.request_stop()
        return self._brief(entry)

    async def halt(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        reason = _reason(req, "halted via API")
        node = self._running_paper(entry, "halted")
        node.runtime.kill_switch(f"{reason} (by {req.principal.name})")
        return self._brief(entry)

    def halt_all(self) -> None:
        """SIGUSR1: arm the kill switch of every running paper, testnet or live node."""
        from vietquant.runtime.killswitch import Code

        for entry in self.entries.values():
            node = entry.node
            if node is None or entry.mode == "backtest" or entry.state not in _BUSY[1:]:
                continue
            node.runtime.kill_switch("SIGUSR1 received by the API server", Code.SIGNAL)
            self._announce(entry, "warning", "kill switch armed by SIGUSR1")

    async def rearm(self, req: Request) -> dict[str, Any]:
        entry = self._entry(req)
        reason = _reason(req, "")
        node = self._running_paper(entry, "rearmed")
        if not node.runtime.risk.killed:
            raise ApiError(409, "not_halted", f"Node {entry.name!r} is not halted.")
        if node.audit_file is None:
            raise ApiError(
                409,
                "no_audit",
                f"Node {entry.name!r} has no kill-switch files to audit a re-arm in: set "
                "killswitch.state_file in its config.",
            )
        try:
            node.reset_kill_switch(by=f"api:{req.principal.name}", reason=reason)
        except OSError as exc:
            log.error("rearm of %s failed: %s", entry.name, exc)
            raise ApiError(
                503,
                "audit_failed",
                "The re-arm could not be completed on disk (audit line, request file or state "
                "file); the kill switch stays armed.",
            ) from None
        self._announce(entry, "warning", f"kill switch cleared by {req.principal.name}")
        return self._brief(entry)


def _reason(req: Request, default: str) -> str:
    """The optional ``{"reason": "..."}`` body of ``halt`` and ``rearm`` (1-200 characters)."""
    if not req.body:
        return default
    body = req.json()
    if not isinstance(body, dict) or set(body) - {"reason"}:
        raise ApiError(400, "invalid_body", 'The body must be {"reason": "..."}.')
    value = body.get("reason", default)
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ApiError(400, "invalid_body", "reason must be 1-200 characters.")
    return value.strip()


def _webhook_strategy(node: TradingNode) -> Any:
    """The node's :class:`WebhookStrategy`, or ``None``."""
    from vietquant.runtime.webhook import WebhookStrategy

    return next((s for s in node.runtime.strategies if isinstance(s, WebhookStrategy)), None)


def _paged(key: str, items: list[Any], offset: int, limit: int) -> dict[str, Any]:
    return {
        "total": len(items),
        "offset": offset,
        key: [item.to_dict() for item in items[offset : offset + limit]],
    }
