"""Live-trading safety: unknown submit outcomes, a broker stream that gives up, reconnect
reconciliation, the dead man's switch, SIGTERM, queue back-pressure and the kill-switch gaps.
Fake brokers and feeds, no network."""

from __future__ import annotations

import asyncio
import signal
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest
from test_runtime_reconcile import (
    HL,
    RULES,
    FakeBroker,
    FakeFeed,
    StubVenue,
    drive,
    factory,
    make_runtime,
    node_config,
    quote,
    until,
    venue_order,
)

from vietquant.adapters.base import AdapterError, OrderRequest, UnknownOutcome
from vietquant.backtest.margin import MarginRequest
from vietquant.core.domain import Side
from vietquant.runtime import clock as clock_module
from vietquant.runtime.clock import LiveClock
from vietquant.runtime.events import (
    BookDelta,
    BookLevel,
    BookSnapshot,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.node import TradingNode
from vietquant.runtime.recorder import MemorySink
from vietquant.runtime.strategy import Strategy, register_strategy
from vietquant.runtime.venues import BrokerVenue, is_reconnect

D = Decimal
S = OrderState


class Idle(Strategy):
    name = "idle"


@pytest.fixture(autouse=True, scope="module")
def _register_idle():
    from vietquant.runtime import strategy as module

    register_strategy("idle", Idle)
    yield
    module.STRATEGIES.pop("idle", None)


def request(cid: str = "VQ-1") -> OrderRequest:
    return OrderRequest(
        client_order_id=cid,
        instrument=HL,
        side=Side.BUY,
        quantity=D("0.1"),
        order_type="limit",
        price=D(90),
        time_in_force="gtc",
    )


def report(order: OrderRequest, state: S = S.ACCEPTED, venue_id: str = "V1") -> OrderEvent:
    return OrderEvent(
        ts_event=1,
        ts_init=1,
        client_order_id=order.client_order_id,
        instrument=order.instrument,
        state=state,
        side=order.side,
        quantity=order.quantity,
        order_type=order.order_type,
        price=order.price,
        venue_order_id=venue_id,
    )


def marker(message: str = "user stream reconnected", **data: str) -> LogEvent:
    return LogEvent(
        ts_event=1, ts_init=1, level="warning", message=message, source="b", data=dict(data)
    )


class ScriptedBroker:
    """A broker whose submit and order_status behaviour the test scripts."""

    info = SimpleNamespace(name="scripted")

    def __init__(self) -> None:
        self.submit_error: Exception | None = None
        self.statuses: list[object] = []  # OrderEvent | None | Exception, one per query
        self.queries = 0
        self.stream: asyncio.Queue[object] = asyncio.Queue()
        self.closed = False

    async def connect(self) -> None: ...

    async def submit(self, order: OrderRequest) -> None:
        if self.submit_error is not None:
            raise self.submit_error

    async def order_status(self, order: OrderRequest) -> OrderEvent | None:
        self.queries += 1
        outcome = self.statuses.pop(0) if self.statuses else None
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]

    async def events(self) -> AsyncIterator[Event]:
        while True:
            item = await self.stream.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item  # type: ignore[misc]

    async def close(self) -> None:
        self.closed = True
        self.stream.put_nowait(None)


class Harness:
    def __init__(self, broker: ScriptedBroker | None = None, **options: object) -> None:
        self.broker = broker or ScriptedBroker()
        self.events: list[Event] = []
        self.failures: list[str] = []
        self.reconnects = 0
        self.venue = BrokerVenue(
            self.broker,  # type: ignore[arg-type]
            name="scripted",
            on_failure=self.failures.append,
            on_reconnect=self._reconnected,
            unknown_outcome_delays=options.pop("delays", (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
        )
        self.venue.connect(self.events.append, LiveClock(), None)  # type: ignore[arg-type]

    def _reconnected(self) -> None:
        self.reconnects += 1

    def states(self, cid: str = "VQ-1") -> list[S]:
        return [
            e.state for e in self.events if isinstance(e, OrderEvent) and e.client_order_id == cid
        ]

    def logs(self) -> list[str]:
        return [e.message for e in self.events if isinstance(e, LogEvent)]


async def settled(harness: Harness) -> None:
    """Let the submit task and the resolution task run to the end."""
    await harness.venue.settle(2)
    while harness.venue._resolving:  # noqa: ASYNC110 - the venue exposes no event to await
        await asyncio.sleep(0)


# -- RT-3: a submit of unknown outcome is not a refusal --------------------------------------------


def test_a_submit_of_unknown_outcome_keeps_the_order_and_adopts_what_the_venue_says():
    async def main() -> Harness:
        h = Harness()
        order = request()
        h.broker.submit_error = UnknownOutcome("HTTP 503")
        h.broker.statuses = [None, report(order, S.ACCEPTED)]  # not visible yet, then there
        await h.venue.start()
        h.venue.submit(order)
        await settled(h)
        assert h.venue.unknown_outcome == frozenset()
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [S.ACCEPTED]  # never REJECTED
    assert h.broker.queries == 2
    assert any("unknown outcome" in text for text in h.logs())


def test_an_order_the_venue_never_heard_of_is_rejected_after_the_last_query():
    async def main() -> Harness:
        h = Harness(delays=(0.0, 0.0))
        h.broker.submit_error = UnknownOutcome("timed out")
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [S.REJECTED] and h.broker.queries == 2
    rejection = next(e for e in h.events if isinstance(e, OrderEvent))
    assert "no such order" in rejection.reason


def test_a_failing_status_query_leaves_the_order_open_for_reconciliation():
    async def main() -> Harness:
        h = Harness()
        h.broker.submit_error = UnknownOutcome("reset")
        h.broker.statuses = [AdapterError("HTTP 503")] * 3
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == []  # neither accepted nor rejected: the OMS keeps SUBMITTED
    assert any("stays unresolved" in text for text in h.logs())


def test_a_broker_without_order_status_leaves_the_order_open():
    async def main() -> Harness:
        broker = ScriptedBroker()
        broker.order_status = None  # type: ignore[assignment]
        h = Harness(broker)
        broker.submit_error = UnknownOutcome("reset")
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [] and any("cannot report" in t for t in h.logs())


def test_the_stream_answering_first_stops_the_status_queries():
    async def main() -> Harness:
        h = Harness(delays=(0.05, 0.05))
        order = request()
        h.broker.submit_error = UnknownOutcome("timeout")
        await h.venue.start()
        h.venue.submit(order)
        await h.venue.settle(2)
        h.broker.stream.put_nowait(report(order, S.ACCEPTED))  # the user stream reports it
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [S.ACCEPTED] and h.broker.queries == 0


def test_a_definite_refusal_is_still_rejected_at_once():
    async def main() -> Harness:
        h = Harness()
        h.broker.submit_error = AdapterError("hyperliquid refused the action: bad")
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [S.REJECTED] and h.broker.queries == 0


# -- RT-4: a broker stream that stops is a failure -------------------------------------------------


def test_an_event_stream_that_raises_or_ends_is_a_broker_failure():
    async def raising() -> Harness:
        h = Harness()
        await h.venue.start()
        h.broker.stream.put_nowait(AdapterError("user stream stopped"))
        await until(lambda: h.failures)
        await h.venue.stop()
        return h

    h = asyncio.run(raising())
    assert "user stream stopped" in h.failures[0]

    async def ends() -> Harness:
        h = Harness()
        await h.venue.start()
        h.broker.stream.put_nowait(None)  # events() returns although nobody stopped the venue
        await until(lambda: h.failures)
        await h.venue.stop()
        return h

    assert asyncio.run(ends()).failures == ["broker event stream ended"]


def test_stopping_the_venue_is_not_a_failure():
    async def main() -> Harness:
        h = Harness()
        await h.venue.start()
        await h.venue.stop()
        return h

    assert asyncio.run(main()).failures == []


# -- RT-7: a broker reconnect asks for a reconcile pass ---------------------------------------


def test_reconnect_markers_of_a_broker_request_a_reconcile():
    assert is_reconnect(marker(state="reconnected"))
    assert is_reconnect(marker("websocket reconnected; resyncing books"))
    assert not is_reconnect(marker("user stream error"))

    async def main() -> Harness:
        h = Harness()
        await h.venue.start()
        h.broker.stream.put_nowait(marker("user data stream restarted", state="reconnected"))
        h.broker.stream.put_nowait(marker("something else"))
        await until(lambda: len(h.events) == 2)
        await h.venue.stop()
        return h

    assert asyncio.run(main()).reconnects == 1


def test_a_broker_reconnect_triggers_a_node_reconcile_pass(tmp_path):
    broker = FakeBroker()
    feed = FakeFeed([quote(), 0.3])
    node = TradingNode(
        node_config(reconcile={"interval_s": 0}, run={"duration_s": 20}, mode="paper"),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed, **{"fake-broker": broker}),
    )

    async def scenario():
        assert broker.snapshots == 0
        broker._out.put_nowait(marker("user stream reconnected", state="reconnected"))
        await until(lambda: broker.snapshots == 1)

    result = asyncio.run(drive(node, scenario))
    assert broker.snapshots == 1 and not result.killed


# -- RT-5: the dead man's switch and SIGTERM -------------------------------------------------------


class DeadManBroker(FakeBroker):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.beats: list[tuple[float | None, list[str]]] = []
        self.fail_beats = False

    async def dead_man(self, seconds: float | None, instruments: Sequence[str] = ()) -> None:
        if self.fail_beats and seconds is not None:
            raise AdapterError("HTTP 503")
        self.beats.append((seconds, list(instruments)))


def dead_man_node(tmp_path, broker, feed=None, *, run=None, mode="testnet", **config):
    return TradingNode(
        node_config(
            mode=mode,
            strategies=[{"name": "idle", "instruments": [HL]}],
            run={"duration_s": 20, **(run or {})},
            **config,
        ),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed or FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )


def test_the_dead_man_switch_is_armed_at_start_rearmed_and_cleared_at_the_end(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "vietquant.runtime.nodekill._DEAD_MAN_BEATS", 400.0
    )  # a beat every 25 ms for 10 s
    broker = DeadManBroker()
    node = dead_man_node(tmp_path, broker, run={"dead_man_s": 10})

    async def scenario():
        await until(lambda: len(broker.beats) >= 4)

    asyncio.run(drive(node, scenario))
    armed = [b for b in broker.beats if b[0] is not None]
    assert len(armed) >= 4 and {seconds for seconds, _ in armed} == {10.0}
    assert armed[0][1] == [HL]  # the strategies' instruments the broker serves
    assert broker.beats[-1][0] is None  # a clean stop clears the switch


def test_the_dead_man_switch_defaults_to_60_seconds_on_testnet_and_can_be_turned_off(tmp_path):
    broker = DeadManBroker()
    node = dead_man_node(tmp_path, broker)
    assert node._dead_man_s == 60.0
    asyncio.run(drive(node, lambda: asyncio.sleep(0.05)))
    assert broker.beats[0][0] == 60.0
    off = DeadManBroker()
    asyncio.run(
        drive(dead_man_node(tmp_path, off, run={"dead_man_s": 0}), lambda: asyncio.sleep(0.05))
    )
    assert off.beats == []
    paper = dead_man_node(tmp_path, FakeBroker(), mode="paper")
    assert paper._dead_man_s is None  # opt-in outside live and testnet


@pytest.mark.parametrize("bad", ["60", True, 5, -1])
def test_dead_man_seconds_are_validated(tmp_path, bad):
    from vietquant.runtime.nodeconfig import NodeConfigError

    with pytest.raises(NodeConfigError, match="dead_man_s"):
        dead_man_node(tmp_path, DeadManBroker(), run={"dead_man_s": bad})


def test_the_heartbeat_stops_once_the_kill_switch_is_armed(tmp_path, monkeypatch):
    monkeypatch.setattr("vietquant.runtime.nodekill._DEAD_MAN_BEATS", 400.0)
    broker = DeadManBroker()
    node = dead_man_node(tmp_path, broker, run={"dead_man_s": 10})

    async def scenario():
        await until(lambda: len(broker.beats) >= 2)
        node.kill("test")
        await asyncio.sleep(0.1)
        seen = len(broker.beats)
        await asyncio.sleep(0.15)
        assert len(broker.beats) == seen  # the exchange's countdown now backs the kill's cancels

    asyncio.run(drive(node, scenario))


def test_a_failed_arm_is_logged_on_testnet_and_a_failed_heartbeat_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("vietquant.runtime.nodekill._DEAD_MAN_BEATS", 400.0)
    broker = DeadManBroker()
    broker.fail_beats = True
    node = dead_man_node(tmp_path, broker, run={"dead_man_s": 10})
    logs: list[str] = []
    node.runtime.bus.subscribe(LogEvent, lambda e: logs.append(e.message))

    async def scenario():
        await until(lambda: any("not re-armed" in text for text in logs))
        broker.fail_beats = False
        await until(lambda: any(seconds is not None for seconds, _ in broker.beats))

    asyncio.run(drive(node, scenario))
    assert any("not armed" in text for text in logs)  # the start: logged, the node still ran


def test_sigterm_stops_run_live_like_sigint(tmp_path):
    broker = FakeBroker()
    node = TradingNode(
        node_config(),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )

    async def main():
        task = asyncio.create_task(node.run_live())  # installs the signal handlers
        await until(lambda: node.runtime._started)
        signal.raise_signal(signal.SIGTERM)
        return await asyncio.wait_for(task, 5)

    result = asyncio.run(main())
    assert not result.killed
    assert broker.closed  # the shutdown path ran: the venue was stopped and the broker closed


# -- RT-9: timers after a stall, and the feed queue ------------------------------------------------


def test_a_live_timer_fires_once_after_a_stall_and_realigns(monkeypatch):
    now = [1_000_000_000]
    monkeypatch.setattr(clock_module.time, "time_ns", lambda: now[0])
    fired: list[int] = []

    async def main() -> tuple[int, int]:
        clock = LiveClock()
        clock.attach()
        clock.set_timer(
            "t", 100_000_000, lambda e: fired.append(e.ts_event), start_ns=1_100_000_000
        )
        timer = clock._timers["t"]
        now[0] = 3_000_000_000  # a 1.9 s stall: 19 intervals went by
        clock._fire("t", timer.generation)
        after_first = timer.next_ns
        assert len(fired) == 1  # no burst of 19 catch-up fires
        clock.cancel_timer("t")
        return after_first, now[0]

    nxt, current = asyncio.run(main())
    assert fired == [1_100_000_000]
    assert nxt > current and (nxt - 1_100_000_000) % 100_000_000 == 0  # the next grid point
    assert nxt - current <= 100_000_000


def test_a_live_timer_on_time_keeps_its_cadence(monkeypatch):
    now = [1_000_000_000]
    monkeypatch.setattr(clock_module.time, "time_ns", lambda: now[0])

    async def main() -> int:
        clock = LiveClock()
        clock.attach()
        clock.set_timer("t", 100_000_000, lambda e: None, start_ns=1_100_000_000)
        timer = clock._timers["t"]
        now[0] = 1_100_500_000  # 0.5 ms late
        clock._fire("t", timer.generation)
        nxt = timer.next_ns
        clock.cancel_timer("t")
        return nxt

    assert asyncio.run(main()) == 1_200_000_000


def quote_tick(instrument: str, bid: str, ts: int) -> QuoteTick:
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(1),
        ask=D(bid) + 1,
        ask_size=D(1),
    )


def consume_node(
    tmp_path, *, conflate: bool | None, sinks: Sequence[MemorySink] = ()
) -> tuple[TradingNode, list]:
    run: dict = {"duration_s": 20}
    if conflate is not None:
        run["conflate_quotes"] = conflate
    node = TradingNode(
        node_config(run=run),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([]), **{"fake-broker": FakeBroker()}),
        sinks=sinks,
    )
    seen: list = []

    def process(events: Sequence[Event]) -> None:
        seen.extend(events)
        for event in events:
            node.runtime.bus.publish(event)  # what the kernel does: strategies, then recorders

    node.runtime.process = process  # type: ignore[method-assign]
    return node, seen


def test_the_consumer_yields_to_the_event_loop_through_a_backlog(tmp_path):
    from vietquant.runtime.nodekill import _STOP

    node, seen = consume_node(tmp_path, conflate=False)
    progress: list[int] = []

    async def main() -> None:
        queue: asyncio.Queue = asyncio.Queue()
        for i in range(1000):
            queue.put_nowait(TradeTick(ts_event=i, ts_init=i, instrument=HL, price=D(1), size=D(1)))
        queue.put_nowait(_STOP)

        async def heartbeat() -> None:  # a timer, a supervisor, a websocket keepalive ...
            while True:
                progress.append(len(seen))
                await asyncio.sleep(0)

        beat = asyncio.create_task(heartbeat())
        await node._consume(queue, 1)
        beat.cancel()

    asyncio.run(main())
    assert len(seen) == 1000
    # the other task ran between slices of _YIELD_EVERY events, not only before and after
    assert len(set(progress)) >= 3


OTHER = "BINANCE_USDM:BTCUSDT"


def book_snapshot(instrument: str, bid: int, ts: int) -> BookSnapshot:
    return BookSnapshot(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        bids=(BookLevel(price=D(bid), size=D(1)),),
        asks=(BookLevel(price=D(bid + 1), size=D(1)),),
        sequence=ts,
    )


def book_delta(instrument: str, price: int, ts: int) -> BookDelta:
    return BookDelta(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        side=Side.BUY,
        price=D(price),
        size=D(1),
        sequence=ts,
    )


def backlog_items(n: int) -> list[object]:
    """``n`` rounds of a quote and a snapshot per instrument, with a trade and a delta between."""
    from vietquant.runtime.nodekill import _STOP

    items: list[object] = []
    for i in range(n):
        items.append(quote_tick(HL, str(100 + i), 10 * i))
        items.append(quote_tick(OTHER, str(200 + i), 10 * i + 1))
        items.append(book_snapshot(HL, 100 + i, 10 * i + 2))
        items.append(book_snapshot(OTHER, 200 + i, 10 * i + 3))
        items.append(book_delta(HL, 50 + i, 10 * i + 4))
        items.append(
            TradeTick(ts_event=10 * i + 5, ts_init=10 * i + 5, instrument=HL, price=D(1), size=D(1))
        )
    items.append(_STOP)
    return items


def feed(node: TradingNode, items: Sequence[object]) -> None:
    async def run() -> None:
        queue: asyncio.Queue = asyncio.Queue()
        for item in items:
            queue.put_nowait(item)
        await node._consume(queue, 1)

    asyncio.run(run())


def by_type(seen: list, cls: type) -> list:
    return [e for e in seen if isinstance(e, cls)]


def test_a_backlog_keeps_the_newest_quote_and_snapshot_per_instrument_and_counts_the_drops(
    tmp_path,
):
    from vietquant.runtime.node import _CONFLATE_BACKLOG

    n = _CONFLATE_BACKLOG
    node, seen = consume_node(tmp_path, conflate=True)
    feed(node, backlog_items(n))
    assert [(q.instrument, q.bid) for q in by_type(seen, QuoteTick)] == [
        (HL, D(100 + n - 1)),
        (OTHER, D(200 + n - 1)),
    ]
    assert [(b.instrument, b.sequence) for b in by_type(seen, BookSnapshot)] == [
        (HL, 10 * (n - 1) + 2),
        (OTHER, 10 * (n - 1) + 3),
    ]
    assert len(by_type(seen, BookDelta)) == n and len(by_type(seen, TradeTick)) == n
    assert node.events_conflated == {"quote": 2 * n - 2, "book": 2 * n - 2}
    assert node._finish().summary()["conflated"] == {"book": 2 * n - 2, "quote": 2 * n - 2}


def test_without_a_backlog_nothing_is_conflated(tmp_path):
    from vietquant.runtime.node import _CONFLATE_BACKLOG

    n = (_CONFLATE_BACKLOG - 1) // 6  # one short of the threshold in total
    items = backlog_items(n)
    assert len(items) < _CONFLATE_BACKLOG
    node, seen = consume_node(tmp_path, conflate=True)
    feed(node, items)
    assert len(seen) == len(items) - 1  # everything but the stop marker
    assert node.events_conflated == {} and "conflated" not in node._finish().summary()


def test_conflation_is_on_by_default_and_false_keeps_every_event(tmp_path):
    from vietquant.runtime.node import _CONFLATE_BACKLOG

    items = backlog_items(_CONFLATE_BACKLOG)
    default, seen_default = consume_node(tmp_path, conflate=None)
    feed(default, items)
    assert len(seen_default) < len(items) - 1 and default.events_conflated

    plain, seen_plain = consume_node(tmp_path, conflate=False)
    feed(plain, items)
    assert len(seen_plain) == len(items) - 1 and plain.events_conflated == {}


def test_recorders_get_every_event_of_a_conflated_backlog_in_order(tmp_path):
    from vietquant.runtime.node import _CONFLATE_BACKLOG

    items = backlog_items(_CONFLATE_BACKLOG)
    expected = [e for e in items if isinstance(e, Event)]

    sink = MemorySink()
    node, seen = consume_node(tmp_path, conflate=True, sinks=[sink])
    feed(node, items)
    assert len(seen) < len(expected)  # the strategies saw the conflated stream ...
    assert sink.events == expected  # ... the recording is complete and in feed order

    # a recorder that does not keep quotes does not get them, conflated or not
    narrow = MemorySink()
    node2, _ = consume_node(tmp_path, conflate=True)
    from vietquant.runtime.recorder import Recorder

    recorder = Recorder(narrow, ["trade"])
    recorder.attach(node2.runtime.bus)
    node2._recorders.append(recorder)
    feed(node2, items)
    assert narrow.events == [e for e in expected if isinstance(e, TradeTick)]


# -- RT-14: kill-switch gaps -----------------------------------------------------------------------


class ModifyVenue(StubVenue):
    supports_modify = True

    def __init__(self) -> None:
        super().__init__()
        self.modified: list[str] = []

    def modify(self, client_order_id, **fields) -> None:
        self.modified.append(client_order_id)


def test_a_modify_refused_by_risk_arms_the_whole_kill_switch():
    venue = ModifyVenue()
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.risk import RiskConfig

    rt = Runtime(
        rules={"*": RULES},
        venue=venue,
        initial_cash=D(10_000),
        risk=RiskConfig.from_dict({"max_order_notional": "50", "max_consecutive_rejects": 1}),
    )
    rt.start(1)
    cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
    rt._on_venue_event(venue_order(HL, cid, "V1", quantity="0.1", price="90", ts=2))
    assert rt.modify_order(cid, price=D(1000)) is False  # 0.1 * 1000 = 100 > 50
    assert rt.risk.killed and rt._kill_logged
    assert venue.canceled == [cid]  # the kill switch's cancel sweep ran
    assert venue.modified == []


def test_a_margin_liquidation_goes_out_while_the_kill_switch_is_armed():
    rt = make_runtime()
    venue = rt.venue
    rt.kill_switch("manual")
    refused = rt.submit_order("s", HL, Side.SELL, D(1))
    assert rt.oms.get(refused).state is S.REJECTED and venue.submitted == []
    rt._send_liquidation(MarginRequest(HL, Side.SELL, D(2)))
    (sent,) = venue.submitted
    assert (sent.side, sent.quantity, sent.order_type) == (Side.SELL, D(2), "market")
    assert sent.tags["exit_reason"] == "margin_call" and sent.tags["reduce_only"] == "1"
    assert rt.submit_blocked(sent) is None  # the broker venue's kill gate lets it through
    assert rt.submit_blocked(request("VQ-other")) is not None  # others stay blocked


def test_a_margin_liquidation_is_a_normal_risk_checked_order_while_not_killed():
    rt = make_runtime()
    rt._send_liquidation(MarginRequest(HL, Side.SELL, D(2)))
    (sent,) = rt.venue.submitted
    assert sent.time_in_force == "gtc" and sent.tags["exit_reason"] == "margin_call"


class SilentBroker(FakeBroker):
    """A broker whose user stream ends by itself (it gave up) after the first report."""

    async def events(self) -> AsyncIterator[Event]:
        yield await self._out.get()


def test_a_broker_stream_that_ends_kills_and_stops_the_node(tmp_path):
    from vietquant.runtime.killswitch import Code

    broker = SilentBroker()
    node = TradingNode(
        node_config(run={"duration_s": 20}),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )

    async def main():
        task = asyncio.create_task(node.run_live(install_signal_handlers=False))
        await until(lambda: node.runtime._started)
        broker._out.put_nowait(marker("anything"))  # the stream delivers one event and ends
        return await asyncio.wait_for(task, 5)  # run_live returns: the node stopped itself

    result = asyncio.run(main())
    assert result.killed and result.kill_code == Code.BROKER_FAILED
    assert "ended" in result.kill_reason
    assert "cancel_all" in broker.calls


# -- reconciliation leaves an order alone while its submit outcome is being resolved --------------


class LostAckBroker(FakeBroker):
    """The order reaches the venue but the submit's answer is lost (UnknownOutcome); the venue's
    own report arrives only when the test says so."""

    def __init__(self, status_state: S = S.ACCEPTED, known: bool = True) -> None:
        super().__init__()
        self.status_state = status_state
        self.known = known
        self.status_queries = 0

    async def submit(self, order: OrderRequest) -> None:
        self.calls.append(f"submit:{order.client_order_id}")
        self.submitted.append(order)
        if self.known:
            self.resting[order.client_order_id] = venue_order(
                order.instrument,
                order.client_order_id,
                "V1",
                side=order.side,
                quantity=str(order.quantity),
                price=str(order.price),
            )
        raise UnknownOutcome("HTTP 503")

    async def order_status(self, order: OrderRequest) -> OrderEvent | None:
        self.status_queries += 1
        if not self.known:
            return None
        resting = self.resting[order.client_order_id]
        if self.status_state is S.FILLED:
            return replace(resting, state=S.FILLED, filled=order.quantity)
        return resting


def lost_ack_node(tmp_path, broker):
    node = TradingNode(
        node_config(reconcile={"interval_s": 0, "missing_grace_s": 0, "confirmations": 1}),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )
    node._slots[0].venue._delays = (0.3, 0.3)  # a resolution window the test can reconcile in
    return node


def test_reconcile_during_the_resolution_window_neither_cancels_nor_counts_missing(tmp_path):
    from vietquant.runtime.reconcile import Kind

    broker = LostAckBroker()
    node = lost_ack_node(tmp_path, broker)
    logs: list[str] = []
    node.runtime.bus.subscribe(LogEvent, lambda e: logs.append(e.message))

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: node._slots[0].venue.unknown_outcome)
        (outcome,) = await node.reconcile_now()  # the venue lists the order; the OMS has SUBMITTED
        assert outcome.clean and rt.oms.get(cid).state is S.SUBMITTED
        # the venue lists nothing yet (a lagging snapshot): still not "missing"
        broker.resting.clear()
        (outcome,) = await node.reconcile_now()
        assert not [m for m in outcome.mismatches + outcome.pending if m.kind is Kind.MISSING_ORDER]
        assert rt.oms.get(cid).state is S.SUBMITTED  # not closed as canceled
        broker.resting[cid] = venue_order(HL, cid, "V1", side=Side.BUY, quantity="0.1", price="90")
        await until(lambda: rt.oms.get(cid).state is S.ACCEPTED)  # the status query answered
        # a fill that trails the answer is booked once, and reconciliation stays quiet
        now = 5
        fill = FillEvent(
            ts_event=now, ts_init=now, client_order_id=cid, instrument=HL, side=Side.BUY,
            price=D(90), quantity=D("0.1"), trade_id="T1",
        )  # fmt: skip
        broker._out.put_nowait(fill)
        broker._out.put_nowait(fill)  # the stream repeats it
        await until(lambda: rt.oms.get(cid).state is S.FILLED)
        assert rt.oms.get(cid).filled == D("0.1")
        assert rt.accounting.quantity(HL) == D("0.1")
        broker.resting.clear()
        broker.set_position(HL, "0.1", "90")
        (outcome,) = await node.reconcile_now()
        assert outcome.clean

    result = asyncio.run(drive(node, scenario))
    assert broker.status_queries >= 1
    assert not any("not applied" in e.message for e in result.logs)
    assert not any(o.state is S.CANCELED for o in result.orders)
    assert not any("reconcile" in text for text in logs)


def test_a_filled_report_during_the_window_books_the_fill_once(tmp_path):
    broker = LostAckBroker(status_state=S.FILLED)
    node = lost_ack_node(tmp_path, broker)

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: node._slots[0].venue.unknown_outcome)
        await node.reconcile_now()
        assert rt.oms.get(cid).state is S.SUBMITTED
        fill = FillEvent(
            ts_event=5, ts_init=5, client_order_id=cid, instrument=HL, side=Side.BUY,
            price=D(90), quantity=D("0.1"), trade_id="T1",
        )  # fmt: skip
        broker._out.put_nowait(fill)
        await until(lambda: rt.oms.get(cid).state is S.FILLED)
        await until(lambda: not node._slots[0].venue.unknown_outcome)
        await asyncio.sleep(0.05)
        assert rt.oms.get(cid).filled == D("0.1") and rt.accounting.quantity(HL) == D("0.1")

    result = asyncio.run(drive(node, scenario))
    assert not any("not applied" in e.message for e in result.logs)
    assert not any(o.state is S.CANCELED for o in result.orders)


def test_an_order_the_venue_never_had_is_rejected_not_cancelled_by_reconcile(tmp_path):
    broker = LostAckBroker(known=False)
    node = lost_ack_node(tmp_path, broker)

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: node._slots[0].venue.unknown_outcome)
        await node.reconcile_now()
        assert rt.oms.get(cid).state is S.SUBMITTED  # in flight: not "missing"
        await until(lambda: rt.oms.get(cid).state is S.REJECTED)
        assert "no such order" in rt.oms.get(cid).reason
        (outcome,) = await node.reconcile_now()  # resolved: the normal rules apply again
        assert outcome.clean

    result = asyncio.run(drive(node, scenario))
    assert not any("not applied" in e.message for e in result.logs)
    assert not any(o.state is S.CANCELED for o in result.orders)


def test_an_unresolvable_order_is_left_to_reconciliation_after_the_last_query(tmp_path):
    broker = LostAckBroker(known=False)
    broker.order_status = None  # type: ignore[assignment]
    node = lost_ack_node(tmp_path, broker)

    async def scenario():
        cid = node.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: not node._slots[0].venue.unknown_outcome and broker.submitted)
        (outcome,) = await node.reconcile_now()
        assert [m.client_order_id for m in outcome.mismatches] == [cid]  # normal rules: missing

    asyncio.run(drive(node, scenario))
