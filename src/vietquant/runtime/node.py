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
    PositionEvent,
    QuoteTick,
)
from vietquant.runtime.kernel import COMPONENT
from vietquant.runtime.killswitch import (
    Code,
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
)
from vietquant.runtime.nodekill import _STOP, NodeKill
from vietquant.runtime.noderesult import NodeResult
from vietquant.runtime.recorder import EventSink
from vietquant.runtime.recovery import ADOPTED_PREFIX
from vietquant.runtime.replay import merge_events, window

_ZERO = Decimal(0)
_CHANNELS = frozenset({"trades", "quotes", "book", "bars", "status", "funding"})
_FEED_DONE = object()
_YIELD_EVERY = 256  # events processed between two yields to the event loop
_CONFLATE_BACKLOG = 64  # queued items from which ``run.conflate_quotes`` starts dropping quotes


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
    ) -> None:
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
        self._slots: list[_BrokerSlot] = []
        self._state_path, self._trigger_path = killswitch_paths(
            cfg, base_dir=self.base_dir, mode=self.mode
        )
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
        if rt.notifier is not None:
            rt.notifier.flush()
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
        ``request_stop()``; then cancel open orders (``run.cancel_on_shutdown``, default
        true), stop strategies, close the venue, recorder and providers."""
        if self.mode == "backtest":
            raise NodeConfigError("mode 'backtest' uses run(); run_live() is for paper/live")
        feeds = self._feed_specs()
        self._check_kill_state()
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
            await self._start_venue()
            await self._start_dead_man()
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
            slot.venue.bind(broker)
            self._providers.append(broker)
        await rt.venue.start()
        if self._slots:
            await self._sync_brokers()

    async def _sync_brokers(self) -> None:
        """Seed (or compare) the ledger with every broker's account and positions, and refuse
        to start with a venue position already beyond the risk limit."""
        rt = self.runtime
        accounts: list[AccountEvent] = []
        positions: list[PositionEvent] = []
        for slot in self._slots:
            accounts.append(await slot.venue.broker.account())
            positions += await slot.venue.broker.positions()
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
            rt.accounting.seed(cash, positions)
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
        rt = self.runtime
        try:
            rt.close_timers()  # no strategy timer may requote while the orders are cancelled
            if self._dead_man_task is not None:
                self._dead_man_task.cancel()
                await asyncio.gather(self._dead_man_task, return_exceptions=True)
            if self._run_cfg.get("cancel_on_shutdown", True):
                rt.cancel_all()
                for _ in range(200):  # let cancel acknowledgements arrive (<= ~2 s)
                    if not any(
                        not o.client_order_id.startswith(ADOPTED_PREFIX)
                        for o in rt.oms.open_orders()
                    ):
                        break
                    await asyncio.sleep(0.01)
            if self._background:
                await asyncio.gather(*list(self._background), return_exceptions=True)
            await self._clear_dead_man()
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


class _FeedError:
    __slots__ = ("exc", "provider")

    def __init__(self, provider: str, exc: Exception) -> None:
        self.provider = provider
        self.exc = exc


__all__ = ["TradingNode"]
