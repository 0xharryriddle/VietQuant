"""The trading node.

:class:`TradingNode` builds a Runtime from a JSON config (see ``docs/live.md``)::

    {"mode": "backtest" | "paper" | "testnet" | "live",
     "market": "crypto.spot", "markets": {"HOSE": "vn.hose"},
     "account": {"currency": "USD", "initial_cash": "100000"},
     "feeds": [{"provider": "binance", "symbols": ["BTCUSDT"], "channels": ["trades"]}],
     "replay": {"synthetic": {...} | "csv": {...} | "files": [...], "start": ..., "end": ...},
     "venue": {"type": "sim" | "paper" | "broker", "latency_ns": 0, ...},
     "strategies": [{"name": "bar:sma_crossover", "params": {...}, "instruments": [...]}],
     "risk": {...}, "protections": [...], "notify": {...},
     "killswitch": {...}, "reconcile": {...},
     "record": {"dir": "..." | "lake": "..."}, "run": {...},
     "i_understand_this_sends_real_orders": false}

``run()`` executes backtests and replays; ``await run_live()`` paper/testnet/live sessions with
graceful SIGINT shutdown.  ``mode: "live"`` needs the explicit config flag, ``allow_live=True``
(the CLI's ``--live``), ``VIETQUANT_ALLOW_MAINNET=1`` and explicit risk limits; a node that
lacks any of them refuses to start and lists what is missing.  ``testnet`` runs on a
paper-trading broker.  A broker venue is reconciled with the OMS and the ledger
(:mod:`vietquant.runtime.reconcile`) and has a kill switch with automatic and manual triggers
(:mod:`vietquant.runtime.killswitch`); see ``docs/live-crypto.md``.
"""

from __future__ import annotations

import asyncio
import signal
import time
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant import diagnostics as diag
from vietquant.markets.base import (
    MarketRules,
)
from vietquant.markets.rulebook import Rulebook
from vietquant.runtime.bus import Subscription
from vietquant.runtime.clock import LiveClock
from vietquant.runtime.events import (
    AccountEvent,
    BookSnapshot,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
)
from vietquant.runtime.kernel import COMPONENT
from vietquant.runtime.killswitch import (
    Code,
    audit_path,
    risk_state_path,
)
from vietquant.runtime.nodebuild import NodeBuild, _BrokerSlot
from vietquant.runtime.nodeconfig import (
    _MODES,
    _TOP_KEYS,
    NodeConfigError,
    _int,
    _obj,
    _strings,
    _text,
    killswitch_paths,
    legacy_killswitch_paths,
)
from vietquant.runtime.nodekill import _STOP, NodeKill
from vietquant.runtime.noderesult import NodeResult
from vietquant.runtime.oms import ManagedOrder
from vietquant.runtime.orderjournal import JournalError
from vietquant.runtime.recorder import EventSink
from vietquant.runtime.replay import merge_events, window

_ZERO = Decimal(0)
# in the error of an unattended start refused for a lost kill-switch state (a supervisor holds it)
UNATTENDED_REFUSAL = "an unattended start does not trade an account whose state was lost"
_CHANNELS = frozenset({"trades", "quotes", "book", "bars", "status", "funding"})
_FEED_DONE = object()
_YIELD_EVERY = 256  # events processed between two yields to the event loop
_CONFLATE_BACKLOG = 64  # queued items from which ``run.conflate_quotes`` starts dropping quotes
_SHUTDOWN_RECANCEL_S = 0.25  # first gap before a stop sends the cancels of open orders again


class _Conflated:
    """A quote or book snapshot that a newer one superseded, still owed to the recorders."""

    __slots__ = ("event",)

    def __init__(self, event: Event) -> None:
        self.event = event


class TradingNode(NodeBuild, NodeKill):
    """Config-driven composition of feeds, venue, strategies, risk and recording."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        allow_live: bool = False,
        mode: str | None = None,
        rules: Mapping[str, MarketRules | Rulebook] | None = None,
        events: Iterable[Event] | None = None,
        provider_factory: Callable[..., Any] | None = None,
        sinks: Sequence[EventSink] = (),
        unattended: bool = False,
        request_files: Iterable[Path] = (),
    ) -> None:
        """``unattended``: nobody asked for this start (a supervisor's autostart or restart).
        Such a start is refused when the kill-switch state file is missing while a broker
        reports positions or open orders: the state of an account that trades was lost, so a
        person checks it and starts the node by hand.

        ``request_files``: more kill request files the node watches besides its trigger file
        (a bot session watches the one ``vietquant live kill CONFIG`` creates); each trips the
        running node, refuses a start while it exists and is removed by the audited re-arm."""
        cfg = _obj(dict(config), "config", _TOP_KEYS)
        self.config = cfg
        self.base_dir = base_dir or Path.cwd()
        self.mode = mode or cfg.get("mode", "paper")
        if self.mode not in _MODES:
            raise NodeConfigError("mode must be backtest, paper, testnet or live")
        if self.mode == "live":
            if cfg.get("i_understand_this_sends_real_orders") is not True:
                raise NodeConfigError(
                    "mode 'live' sends real orders: set "
                    '"i_understand_this_sends_real_orders": true in the config'
                )
            if not allow_live:
                raise NodeConfigError("mode 'live' also needs the --live flag (allow_live=True)")
        elif cfg.get("i_understand_this_sends_real_orders") is True:
            raise NodeConfigError(
                'config sets "i_understand_this_sends_real_orders" but mode is '
                f"{self.mode!r}; set mode to 'live' or remove the flag"
            )
        self._provider_factory = provider_factory
        self._injected = events
        self._extra_sinks = tuple(sinks)
        self._providers: list[Any] = []
        self._queue: asyncio.Queue[Any] | None = None
        self._stop_early = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._background: set[asyncio.Task[Any]] = set()
        self._reconcile_task: asyncio.Task[None] | None = None
        self._dead_man_task: asyncio.Task[None] | None = None
        self._dead_man_due = 0.0
        self._dead_man_armed: set[str] = set()  # providers whose broker armed the switch
        self._slots: list[_BrokerSlot] = []
        self._state_path, self._trigger_path = killswitch_paths(
            cfg, base_dir=self.base_dir, mode=self.mode
        )
        self._legacy_paths = legacy_killswitch_paths(cfg, base_dir=self.base_dir, mode=self.mode)
        watched = (self._trigger_path, self._legacy_paths[1])
        self._request_files = tuple(
            path for path in dict.fromkeys(map(Path, request_files)) if path not in watched
        )
        self._unsaved_kill = None  # the armed state of a kill whose write failed
        self._kill_save_failed = False
        self._audit_path = audit_path(self._state_path, self._trigger_path)
        self._risk_path = None if self._state_path is None else risk_state_path(self._state_path)
        self._risk_saved: dict[str, Any] | None = None
        self._risk_due = 0.0
        self._recancel_due = 0.0  # monotonic time of the next resend of the kill's cancels
        self._recancel_gap = 0.0  # the gap before that resend (doubles, see nodekill)
        self._recancel_passes = 0
        self._unattended = unattended
        self._state_missing = False
        self._flatten_requested = False
        self._flatten_task: asyncio.Task[Any] | None = None
        self._accounts: dict[int, AccountEvent] = {}
        self._build(rules)

    def _capture(self) -> None:
        result = self.result
        bus = self.runtime.bus
        bus.subscribe(OrderEvent, result.record_order, priority=1_000_000)
        bus.subscribe(FillEvent, result.record_fill, priority=1_000_000)
        bus.subscribe(LogEvent, result.record_log, priority=1_000_000)

    # -- backtest / replay ------------------------------------------------------------

    def _event_stream(self) -> Iterator[Event]:
        if self._injected is not None:
            sources: list[Any] = [self._injected]
        else:
            assert self._replay is not None
            sources = [s() if callable(s) else s for s in self._replay["sources"]]
        start = None if self._replay is None else self._replay["start"]
        stream = merge_events(*sources, start_ns=start)
        if self._replay is not None and (self._replay["start"] or self._replay["end"]):
            stream = window(stream, self._replay["start"], self._replay["end"])
        limit = self._run_cfg.get("max_events")
        if limit is not None:
            import itertools

            stream = itertools.islice(stream, _int(limit, "run.max_events", 1))
        return stream

    def run(self) -> NodeResult:
        """Run a backtest/replay to the end of the data (deterministic, synchronous)."""
        if self.mode != "backtest":
            raise NodeConfigError(f"run() is for backtests; mode {self.mode!r} needs run_live()")
        rt = self.runtime
        try:
            rt.run(self._event_stream())
        finally:
            if self._recorder is not None:
                self._recorder.close()
        return self._finish()

    def _finish(self) -> NodeResult:
        rt = self.runtime
        result = self.result
        result.events = rt.events_processed
        result.conflated = dict(self.events_conflated)
        result.equity_curve = list(rt.equity_curve)
        result.account = rt.accounting.account_event(rt.clock.now_ns)
        result.positions = rt.accounting.position_events(rt.clock.now_ns)
        if rt.account_ops is not None:
            result.financing_net = rt.accounting.financing_net
            result.ledger = list(rt.account_ops.entries)
            result.margin_events = list(rt.account_ops.margin_events)
        lag = getattr(rt.venue, "feed_lag", None)
        result.feed_lag = lag() if lag is not None else {}
        zero = getattr(rt.venue, "zero_volume", None)
        result.zero_volume = zero() if zero is not None else {}
        result.killed = rt.risk.killed
        result.kill_reason = rt.risk.kill_reason
        result.kill_code = rt.kill_code
        if rt.notifier is not None:  # at most 10 s for what is queued (run_live closed it)
            rt.notifier.close()
        return result

    # -- paper / live -----------------------------------------------------------------

    def _handler_error(self, exc: Exception, sub: Subscription, event: Event) -> None:
        rt = self.runtime
        rt.log("error", f"handler failed on {event.kind}: {type(exc).__name__}: {exc}", "runtime")
        if self._run_cfg.get("on_strategy_error", "kill") == "kill":
            rt.kill_switch(f"handler error: {type(exc).__name__}", Code.HANDLER_ERROR)

    def _publish_account(self) -> None:
        """Hand the runtime the venue account: one broker's as reported, several brokers' summed."""
        accounts = list(self._accounts.values())
        if not accounts:
            return
        total = accounts[0]
        if len(accounts) > 1:
            total = AccountEvent(
                ts_event=max(a.ts_event for a in accounts),
                ts_init=max(a.ts_init for a in accounts),
                currency=accounts[0].currency,
                cash=sum((a.cash for a in accounts), _ZERO),
                equity=sum((a.equity for a in accounts), _ZERO),
                buying_power=sum((a.buying_power for a in accounts), _ZERO),
                margin_used=sum((a.margin_used for a in accounts), _ZERO),
            )
        self.runtime._on_venue_event(total)

    def _make_provider(self, name: str, options: Mapping[str, Any]) -> Any:
        factory = self._provider_factory
        if factory is None:
            from vietquant.adapters import get_provider

            factory = get_provider
        return factory(name, **dict(options))

    async def run_live(self, *, install_signal_handlers: bool = True) -> NodeResult:
        """Run a paper or live session until feeds end, ``run.duration_s`` elapses, SIGINT or
        ``request_stop()``; then shut down (see :meth:`_shutdown`): no new orders, cancel the
        open ones (``run.cancel_on_shutdown``, default true), stop strategies, close the venue,
        recorder and providers."""
        if self.mode == "backtest":
            raise NodeConfigError("mode 'backtest' uses run(); run_live() is for paper/live")
        feeds = self._feed_specs()
        self._check_kill_state()
        self._restore_risk_state()
        rt = self.runtime
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._wake = asyncio.Event()
        clock = rt.clock
        assert isinstance(clock, LiveClock)
        clock.attach(loop)
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self._queue = queue
        if self._stop_early:
            queue.put_nowait(_STOP)
        handlers_installed: list[int] = []
        if install_signal_handlers:
            for stop_signal in (signal.SIGINT, signal.SIGTERM):  # SIGTERM: docker stop, kill
                try:
                    loop.add_signal_handler(stop_signal, self.request_stop)
                    handlers_installed.append(stop_signal)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
        usr1 = getattr(signal, "SIGUSR1", None)
        if install_signal_handlers and usr1 is not None and self._kill_cfg.handle_signal:
            try:
                loop.add_signal_handler(usr1, self._on_sigusr1)
                handlers_installed.append(usr1)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        tasks: list[asyncio.Task[None]] = []
        timer: asyncio.TimerHandle | None = None
        supervisor: asyncio.Task[None] | None = None
        try:
            if self.mode == "live":
                rt.log(
                    "warning",
                    "Real orders enabled. Live trading is not recommended: unresolved submits "
                    "are kept in the order journal and block new exposure on their instrument "
                    "until the broker confirms them. Check open orders, fills and positions at "
                    "the broker.",
                    "node",
                )
            kill = self._kill_cfg
            if (
                self._state_path is not None
                and "name" not in self.config
                and kill.scope == "node"
                and (kill.state_file is None or kill.trigger_file is None)
            ):
                rt.log(
                    "warning",
                    "the config has no 'name': its kill-switch files are the directory-wide ones "
                    "every unnamed node there shares, so a kill request reaches all of them",
                    "killswitch",
                )
            await self._start_venue()
            self._record_start()
            await self._start_dead_man()
            self._poll_trigger_file()  # a request made while the venue connected
            rt.start()
            for spec in feeds:
                provider = self._make_provider(spec["provider"], spec["options"])
                self._providers.append(provider)
                rt.watch_feed(spec["provider"])
                tasks.append(asyncio.create_task(self._pump(provider, spec, queue)))
            supervisor = loop.create_task(self._supervise())
            duration = self._run_cfg.get("duration_s")
            if duration is not None:
                timer = loop.call_later(float(duration), self.request_stop)
            await self._consume(queue, len(tasks))
        finally:
            if supervisor is not None:
                supervisor.cancel()
                await asyncio.gather(supervisor, return_exceptions=True)
            if self._reconcile_task is not None:
                self._reconcile_task.cancel()
                await asyncio.gather(self._reconcile_task, return_exceptions=True)
            if timer is not None:
                timer.cancel()
            for sig in handlers_installed:
                loop.remove_signal_handler(sig)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._shutdown()
            self._queue = None
            self._stop_early = False
            if self.runtime.notifier is not None:  # off the loop: other sessions may share it
                await asyncio.to_thread(self.runtime.notifier.close)
        return self._finish()

    def _feed_specs(self) -> list[dict[str, Any]]:
        raw = self.config.get("feeds", [])
        if not isinstance(raw, list) or not raw:
            raise NodeConfigError(f"mode {self.mode!r} needs a non-empty 'feeds' list")
        feeds = []
        for i, entry in enumerate(raw):
            path = f"feeds[{i}]"
            spec = _obj(
                entry, path, {"provider", "options", "symbols", "channels"}, {"provider", "symbols"}
            )
            channels = _strings(spec.get("channels", ["trades"]), f"{path}.channels")
            bad = sorted(set(channels) - _CHANNELS)
            if bad:
                raise NodeConfigError(
                    f"{path}.channels: unknown {bad}; choose from {sorted(_CHANNELS)}"
                )
            options = spec.get("options", {})
            if not isinstance(options, dict):
                raise NodeConfigError(f"{path}.options must be an object")
            feeds.append(
                {
                    "provider": _text(spec["provider"], f"{path}.provider"),
                    "options": options,
                    "symbols": _strings(spec["symbols"], f"{path}.symbols"),
                    "channels": channels,
                }
            )
        return feeds

    async def _start_venue(self) -> None:
        rt = self.runtime
        for slot in self._slots:
            broker = self._make_provider(slot.provider, slot.options)
            info = broker.info
            if not info.trading:
                raise NodeConfigError(f"provider {info.name!r} does not support trading")
            if self.mode in ("paper", "testnet") and not info.paper_trading:
                raise NodeConfigError(
                    f"provider {info.name!r} sends real orders; use mode 'live' (with --live) "
                    "or a paper-trading provider"
                )
            unsafe = self._needs_reduce_only()
            if unsafe and not getattr(info, "reduce_only", False):
                raise NodeConfigError(
                    f"provider {info.name!r} does not enforce reduce-only orders "
                    f"(ProviderInfo.reduce_only), so {' and '.join(unsafe)} could open the "
                    "opposite position: turn it off or use a broker that enforces reduce-only"
                )
            slot.venue.bind(broker)
            expect = getattr(broker, "expect_instruments", None)
            if callable(expect):  # optional: names what the node trades before positions()
                expect(sorted({i for s in rt.strategies for i in s.instruments}))
            self._providers.append(broker)
        try:
            await rt.venue.start()  # a broker venue locks its order journal here
        except JournalError as exc:
            raise NodeConfigError(str(exc)) from None
        if self._slots:
            await self._sync_brokers()

    async def _sync_brokers(self) -> None:
        """Seed (or compare) the ledger with every broker's account and positions, and refuse
        to start with a venue position already beyond the risk limit."""
        rt = self.runtime
        accounts: list[AccountEvent] = []
        positions: list[PositionEvent] = []
        open_orders = 0
        as_of = rt.clock.now_ns  # fills stamped up to here are in the positions read below
        for slot in self._slots:
            accounts.append(await slot.venue.broker.account())
            positions += await slot.venue.broker.positions()
            if self._unattended and self._state_missing:
                orders = await slot.venue.open_orders_snapshot()
                if orders is None:
                    raise NodeConfigError(
                        f"{UNATTENDED_REFUSAL}: cannot verify open orders on {slot.provider}; "
                        "check the account, then start the node by hand"
                    )
                open_orders += len(orders)
        held = sum(1 for p in positions if p.quantity != 0)
        if self._unattended and self._state_missing and (held or open_orders):
            raise NodeConfigError(
                f"kill-switch state file {self._state_path} is missing while the broker reports "
                f"{held} position(s) and {open_orders} open order(s): {UNATTENDED_REFUSAL}; "
                "check the account, then start the node by hand"
            )
        for position in positions:
            limit = rt.risk.position_limit(position.instrument)
            if limit is not None and abs(position.quantity) > limit:
                raise NodeConfigError(
                    f"the venue already holds {position.quantity} of {position.instrument}, "
                    f"beyond the risk limit {limit}: reduce the position or raise the limit"
                )
        if self._account_cfg.get("sync_from_broker", True):
            for account in accounts:
                if account.currency != rt.accounting.currency:
                    raise NodeConfigError(
                        f"broker account currency {account.currency} differs from the "
                        f"configured {rt.accounting.currency}; set account.currency"
                    )
            cash = sum((a.cash for a in accounts), _ZERO)
            rt.seed_ledger(cash, positions, as_of)
            rt.log(
                "info",
                f"ledger seeded from broker: cash {cash}, {len(positions)} positions",
                "node",
            )
        else:
            for issue in rt.accounting.reconcile_positions(positions):
                rt.log("warning", f"position mismatch at start: {issue}", "node")
        self._accounts = dict(enumerate(accounts))
        self._publish_account()

    async def _pump(self, provider: Any, spec: dict[str, Any], queue: asyncio.Queue[Any]) -> None:
        rt = self.runtime
        name = spec["provider"]
        try:
            async for event in provider.stream(spec["symbols"], spec["channels"]):
                if rt.observe_feed(name, event):
                    self._on_reconnect()
                queue.put_nowait(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            queue.put_nowait(_FeedError(spec["provider"], exc))
            return
        queue.put_nowait(_FEED_DONE)

    async def _consume(self, queue: asyncio.Queue[Any], feeds: int) -> None:
        """Process the feed queue until a stop, the last feed's end or a failure.

        ``queue.get`` does not suspend while items are queued, so every ``_YIELD_EVERY`` events
        the loop yields: timers, the supervisor and the websockets keep running through a
        backlog.  With ``run.conflate_quotes`` (the default) a backlog of ``_CONFLATE_BACKLOG``
        items or more is first reduced to the newest quote and the newest full book snapshot of
        each instrument; the recorders still get every event."""
        rt = self.runtime
        remaining = feeds
        handled = 0
        while True:
            items = [await queue.get()]
            if self._conflate_quotes and queue.qsize() >= _CONFLATE_BACKLOG:
                while not queue.empty():
                    items.append(queue.get_nowait())
                items = self._conflate(items)
            for item in items:
                if item is _STOP:
                    return
                if item is _FEED_DONE:
                    remaining -= 1
                    if remaining <= 0:
                        return
                    continue
                if type(item) is _Conflated:
                    try:
                        for recorder in self._recorders:
                            recorder.record(item.event)
                    except Exception as exc:
                        rt.log("error", f"recording failed: {type(exc).__name__}: {exc}", "node")
                        rt.kill_switch(
                            f"recording error: {type(exc).__name__}", Code.PROCESSING_ERROR
                        )
                        return
                    handled += 1
                    continue
                if isinstance(item, _FeedError):
                    rt.log(
                        "error",
                        f"feed {item.provider} failed: {type(item.exc).__name__}: {item.exc}",
                        "node",
                    )
                    rt.kill_switch(f"feed {item.provider} failed", Code.FEED_FAILED)
                    return
                try:
                    rt.process([item])
                except Exception as exc:
                    rt.log("error", f"event processing failed: {type(exc).__name__}: {exc}", "node")
                    rt.kill_switch(f"processing error: {type(exc).__name__}", Code.PROCESSING_ERROR)
                    return
                handled += 1
                if handled >= _YIELD_EVERY:
                    handled = 0
                    await asyncio.sleep(0)

    def _conflate(self, items: list[Any]) -> list[Any]:
        """``items`` without the ``QuoteTick`` or ``BookSnapshot`` that a later event of the same
        kind and instrument supersedes; everything else (deltas, trades, order and account
        events, errors, stops) keeps its place.  Drops are counted per kind.  A superseded event
        that a recorder writes stays in its place as a :class:`_Conflated` marker, so the
        recordings keep every event."""
        newest: dict[tuple[type, str], int] = {}
        for index, item in enumerate(items):
            kind = type(item)
            if kind is QuoteTick or kind is BookSnapshot:
                newest[(kind, item.instrument)] = index
        if not newest:
            return items
        recorders = self._recorders
        kept: list[Any] = []
        for index, item in enumerate(items):
            kind = type(item)
            if (kind is QuoteTick or kind is BookSnapshot) and newest[
                (kind, item.instrument)
            ] != index:
                self.events_conflated[item.kind] = self.events_conflated.get(item.kind, 0) + 1
                diag.count(COMPONENT, f"{item.kind}_conflated")
                if any(r.wants(item) for r in recorders):
                    kept.append(_Conflated(item))
                continue
            kept.append(item)
        return kept

    async def _shutdown(self) -> None:
        """End a session.  From the first step no strategy timer fires and no new order is sent
        (a strategy answering a cancel acknowledgement with a requote is refused; the kill
        switch's flatten and margin liquidations still go).  With ``run.cancel_on_shutdown`` the
        open orders are cancelled; submits still inside a broker are awaited (at most
        ``killswitch.cancel_timeout_s``) and, if there were any, the orders that were not yet
        acknowledged at the first pass are cancelled again, since a cancel can reach the venue
        before the order does.  While orders of the node stay open, the cancels are sent again
        (after 0.25 s, then each gap twice the last) until ``killswitch.cancel_timeout_s`` has
        passed.  The dead man's switch is cleared unless the kill switch is armed or orders are
        still open, in which case what may still work at a broker is logged (see
        :meth:`_clear_dead_man`); the risk state is saved, and a kill whose state file could not
        be written is retried until it is (see :meth:`_persist_kill`).  Last, strategies stop
        and the venue, the recorder and the providers close."""
        rt = self.runtime
        try:
            rt.close_timers()  # no strategy timer may requote while the orders are cancelled
            rt.close_sends()
            if self._dead_man_task is not None:
                self._dead_man_task.cancel()
                await asyncio.gather(self._dead_man_task, return_exceptions=True)
            if self._run_cfg.get("cancel_on_shutdown", True):
                unacked = {
                    o.client_order_id
                    for o in rt.oms.open_orders()
                    if o.state is OrderState.SUBMITTED
                }
                rt.cancel_all()
                bound = [s.venue for s in self._slots if s.venue.bound_broker is not None]
                timeout = self._kill_cfg.cancel_timeout_s
                settled = sum(await asyncio.gather(*(v.settle(timeout) for v in bound)))
                if settled and unacked:
                    again = rt.cancel_orders(lambda o: o.client_order_id in unacked)
                    if again:
                        rt.log(
                            "warning",
                            f"shutdown: {settled} submit(s) were in flight at the first cancel; "
                            f"cancelling {again} order(s) again",
                            "node",
                        )
                await self._cancel_until_closed(timeout)
            elif rt.risk.killed:  # the kill's own cancels: keep asking for them as well
                await self._cancel_until_closed(self._kill_cfg.cancel_timeout_s)
            if self._background:
                await asyncio.gather(*list(self._background), return_exceptions=True)
            await self._clear_dead_man()
            self._save_risk_state(force=True)
            await self._persist_kill()
            rt.stop()
        finally:
            await rt.venue.stop()
            if self._recorder is not None:
                self._recorder.close()
            bound = [s.venue.bound_broker for s in self._slots]
            for provider in self._providers:
                if not any(provider is b for b in bound):
                    try:
                        await provider.close()
                    except Exception as exc:
                        rt.log("warning", f"closing provider failed: {exc}", "node")

    async def _cancel_until_closed(self, seconds: float) -> None:
        """Wait up to ``seconds`` for the node's own open orders to close, sending
        their cancels again after 0.25 s and then after gaps that double: a cancel the broker
        refused (an outage, a rate limit) gets more tries before the process ends."""
        rt = self.runtime

        def own(order: ManagedOrder) -> bool:
            return not order.external

        now = time.monotonic()
        deadline = now + seconds
        gap = _SHUTDOWN_RECANCEL_S
        resend = now + gap
        while any(own(o) for o in rt.oms.open_orders()) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
            if time.monotonic() >= resend:
                rt.cancel_orders(own)
                gap *= 2
                resend = time.monotonic() + gap


class _FeedError:
    __slots__ = ("exc", "provider")

    def __init__(self, provider: str, exc: Exception) -> None:
        self.provider = provider
        self.exc = exc


__all__ = ["UNATTENDED_REFUSAL", "TradingNode"]
