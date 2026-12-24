"""Live-trading safety: unknown submit outcomes and the exposure they hold, execution identity
(quarantined fills, refusals the venue contradicts, superseded and late reports), the order
journal across a restart or a crash, a broker stream that gives up, reconnect reconciliation,
the dead man's switch, SIGTERM, queue back-pressure and the kill-switch gaps.  Fake brokers and
feeds, temporary directories, no network."""

from __future__ import annotations

import asyncio
import shutil
import signal
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest
from test_runtime_reconcile import (
    BN,
    HL,
    RULES,
    FakeBroker,
    FakeFeed,
    StubVenue,
    ack,
    drive,
    factory,
    make_runtime,
    node_config,
    quote,
    until,
    venue_order,
    venue_position,
)

from vietquant.adapters._http import TransportError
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
from vietquant.runtime.orderjournal import OrderJournal, journal_path, resolve_journal_hold
from vietquant.runtime.recorder import MemorySink
from vietquant.runtime.recovery import RECOVERED_OWNER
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

    info = SimpleNamespace(name="scripted", reduce_only=True)  # the venue enforces reduce-only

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
        self.snapshots = 0  # reconciliation snapshots the venue asked for
        self.venue = BrokerVenue(
            self.broker,  # type: ignore[arg-type]
            name="scripted",
            on_failure=self.failures.append,
            on_reconnect=self._reconnected,
            on_unresolved=self._snapshot,
            unknown_outcome_delays=options.pop("delays", (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
        )
        self.venue.connect(self.events.append, LiveClock(), None)  # type: ignore[arg-type]

    def _reconnected(self) -> None:
        self.reconnects += 1

    def _snapshot(self) -> None:
        self.snapshots += 1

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


def test_empty_lookups_leave_the_order_pending_until_an_explicit_refusal():
    async def main() -> Harness:
        h = Harness(delays=(0.0, 0.0))
        h.broker.submit_error = UnknownOutcome("timed out")
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        assert h.states() == [] and h.venue.unknown_outcome == {"VQ-1"}
        h.broker.stream.put_nowait(report(request(), S.REJECTED))
        await until(lambda: not h.venue.unknown_outcome)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [S.REJECTED] and h.broker.queries == 2


def test_wrong_order_status_cannot_resolve_a_submit():
    async def main():
        h = Harness(delays=(0, 0))
        h.broker.submit_error = UnknownOutcome("timeout")
        h.broker.statuses = [report(request("other")), replace(report(request()), instrument="X:Y")]
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        await h.venue.stop()
        assert h.states() == h.states("other") == []
        assert h.venue.unknown_outcome == {"VQ-1"}

    asyncio.run(main())


def test_stream_ack_before_submit_timeout_is_not_lost():
    async def main():
        h = Harness()

        async def ack_first(order):
            h.broker.stream.put_nowait(report(order))
            await until(lambda: h.states())
            raise TransportError("response lost")

        h.broker.submit = ack_first  # type: ignore[method-assign]
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        await h.venue.stop()
        assert h.states() == [S.ACCEPTED]
        assert not h.venue.unknown_outcome and h.broker.queries == 0

    asyncio.run(main())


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
    assert h.venue.unknown_outcome == {"VQ-1"}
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


class SelectiveBroker(ScriptedBroker):
    """Records every send; the answer to the sends in ``lost`` is lost (UnknownOutcome)."""

    def __init__(self, *lost: str) -> None:
        super().__init__()
        self.sent: list[str] = []
        self.lost = set(lost)

    async def submit(self, order: OrderRequest) -> None:
        self.sent.append(order.client_order_id)
        if order.client_order_id in self.lost:
            raise UnknownOutcome("timed out")
        await super().submit(order)


def test_an_ambiguous_send_holds_new_exposure_on_its_instrument_until_confirmed():
    other = "BINANCE_USDM:BTCUSDT"

    async def main() -> Harness:
        h = Harness(SelectiveBroker("VQ-1"))
        await h.venue.start()
        h.venue.submit(request("VQ-1"))
        await settled(h)
        h.venue.submit(request("VQ-2"))  # would double the position if VQ-1 is working
        h.venue.submit(replace(request("VQ-3"), side=Side.SELL, tags={"reduce_only": "1"}))
        h.venue.submit(replace(request("VQ-4"), instrument=other))
        await settled(h)
        h.broker.stream.put_nowait(report(request("VQ-1")))  # the venue had it after all
        await until(lambda: not h.venue.unknown_outcome)
        h.venue.submit(request("VQ-5"))
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.broker.sent == ["VQ-1", "VQ-3", "VQ-4", "VQ-5"]  # type: ignore[attr-defined]
    (held,) = [e for e in h.events if isinstance(e, OrderEvent) and e.client_order_id == "VQ-2"]
    assert held.state is S.REJECTED and "VQ-1" in held.reason and "reduce-only" in held.reason
    assert h.states("VQ-1") == [S.ACCEPTED]


def reduce_only(cid: str) -> OrderRequest:
    return replace(request(cid), side=Side.SELL, tags={"reduce_only": "1"})


def test_a_reduce_only_tag_passes_the_hold_only_on_a_broker_that_enforces_it():
    async def main() -> Harness:
        broker = SelectiveBroker("VQ-1")
        broker.info = SimpleNamespace(name="scripted", reduce_only=False)  # type: ignore[misc]
        h = Harness(broker)
        await h.venue.start()
        h.venue.submit(request("VQ-1"))
        await settled(h)
        h.venue.submit(reduce_only("VQ-2"))  # the venue would let it grow the position
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.broker.sent == ["VQ-1"]  # type: ignore[attr-defined]
    (held,) = [e for e in h.events if isinstance(e, OrderEvent) and e.client_order_id == "VQ-2"]
    assert held.state is S.REJECTED and "VQ-1" in held.reason


def test_unresolved_lists_the_sends_whose_status_queries_gave_up():
    async def main() -> None:
        h = Harness(delays=(0.05, 0.05))
        h.broker.submit_error = UnknownOutcome("timed out")
        await h.venue.start()
        h.venue.submit(request("VQ-1"))
        await h.venue.settle(2)
        # still being resolved: pending, not given up
        assert h.venue.unknown_outcome == {"VQ-1"} and h.venue.unresolved == frozenset()
        await settled(h)
        assert h.venue.unresolved == {"VQ-1"}
        h.broker.stream.put_nowait(report(request("VQ-1")))  # the venue reports it after all
        await until(lambda: not h.venue.unknown_outcome)
        assert h.venue.unresolved == frozenset()
        await h.venue.stop()

    asyncio.run(main())


def test_fills_without_a_trade_id_are_quarantined_and_hold_new_exposure():
    other = "BINANCE_USDM:BTCUSDT"

    async def main() -> Harness:
        h = Harness(SelectiveBroker())
        await h.venue.start()
        for trade_id in ("", "", "T1"):
            h.broker.stream.put_nowait(execution("VQ-1", trade_id))
        await until(lambda: any(isinstance(e, FillEvent) for e in h.events))
        # no reconciliation here: the hold stays however long the venue runs
        h.venue.submit(request("VQ-2"))
        h.venue.submit(reduce_only("VQ-3"))
        h.venue.submit(replace(request("VQ-4"), instrument=other))
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert [e.trade_id for e in h.events if isinstance(e, FillEvent)] == ["T1"]
    assert len(h.venue.quarantined) == 2 and h.snapshots == 2
    assert sum("quarantined, not booked" in text for text in h.logs()) == 2
    assert list(h.venue.holds) == [HL]
    assert h.broker.sent == ["VQ-3", "VQ-4"]  # type: ignore[attr-defined]
    (held,) = [e for e in h.events if isinstance(e, OrderEvent) and e.client_order_id == "VQ-2"]
    assert held.state is S.REJECTED and f"{HL} is on hold" in held.reason


def test_a_venue_report_contradicting_a_definite_refusal_holds_the_instrument():
    async def main() -> Harness:
        h = Harness()
        h.broker.submit_error = AdapterError("HTTP 400 bad request")
        await h.venue.start()
        h.venue.submit(request())
        await settled(h)
        h.broker.stream.put_nowait(report(request(), S.REJECTED))  # agrees: nothing to do
        h.broker.stream.put_nowait(report(request()))  # the venue has it after all
        h.broker.stream.put_nowait(report(request()))
        await until(lambda: len(h.states()) == 4)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.states() == [S.REJECTED, S.REJECTED, S.ACCEPTED, S.ACCEPTED]  # applied, not hidden
    assert sum("was refused but the venue reports" in text for text in h.logs()) == 1
    assert h.snapshots == 1 and list(h.venue.holds) == [HL]


def test_a_hold_ends_only_after_two_agreeing_snapshots_in_a_row():
    h = Harness()
    h.venue._hold(HL, "execution report without a trade id", "VQ-1")
    assert not h.venue.confirm_hold(HL, True)  # may have been read before the hold began
    assert not h.venue.confirm_hold(HL, False)  # disagreeing: the count starts again
    assert not h.venue.confirm_hold(HL, True)
    assert list(h.venue.holds) == [HL]
    assert h.venue.confirm_hold(HL, True) and h.venue.holds == {}
    assert any("hold on" in text and "released" in text for text in h.logs())


def test_an_ack_trailing_the_first_fill_is_not_an_error_in_a_live_runtime():
    rt = make_runtime(strict=False)
    errors: list[str] = []
    rt.bus.subscribe(LogEvent, lambda e: errors.append(e.message) if e.level == "error" else None)
    cid = rt.submit_order("s", HL, Side.BUY, D("0.2"), "limit", D(90), "gtc")
    rt._on_venue_event(execution(cid, "f1"))  # the execution channel was faster
    rt._on_venue_event(venue_order(HL, cid, "V1", quantity="0.2", price="90"))  # the late ack
    assert rt.oms.get(cid).state is S.PARTIALLY_FILLED and rt.oms.stale_reports == 1
    assert errors == [] and rt.accounting.quantity(HL) == D("0.1")


def test_a_late_fill_for_an_order_past_retain_orders_reaches_the_ledger_once():
    rt = make_runtime(retain_orders=1)
    cids = [rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc") for _ in "ab"]
    for cid in cids:
        ack(rt, cid)
        rt._on_venue_event(venue_order(HL, cid, "V1", state=S.CANCELED, quantity="0.1", price="90"))
    assert rt.oms.orders()[0].client_order_id == cids[1]  # the first left the first tier
    rt._on_venue_event(execution(cids[0], "late"))
    rt._on_venue_event(execution(cids[0], "late"))
    assert rt.accounting.quantity(HL) == D("0.1") and rt.oms.late_fills == 1


class _FullDisk:
    """A journal file whose writes fail like a full disk."""

    def __init__(self, real) -> None:
        self.real = real

    def write(self, text: str) -> int:
        raise OSError(28, "No space left on device")

    def flush(self) -> None: ...

    def fileno(self) -> int:
        return self.real.fileno()

    def close(self) -> None:
        self.real.close()


def test_a_send_that_cannot_be_journaled_is_refused_and_nothing_leaves(tmp_path):
    journal = OrderJournal.load(tmp_path / "orders.jsonl")
    logged: list[str] = []
    journal.on_error = logged.append

    async def main() -> Harness:
        h = Harness(SelectiveBroker())
        h.venue.use_journal(journal)
        await h.venue.start()
        h.venue.submit(request("VQ-1"))
        await settled(h)
        journal._file = _FullDisk(journal._file)  # type: ignore[assignment]
        h.venue.submit(request("VQ-2"))
        h.venue.submit(request("VQ-3"))
        await settled(h)
        await h.venue.stop()
        return h

    h = asyncio.run(main())
    assert h.broker.sent == ["VQ-1"]  # type: ignore[attr-defined]
    for cid in ("VQ-2", "VQ-3"):
        (refused,) = [e for e in h.events if isinstance(e, OrderEvent) and e.client_order_id == cid]
        assert refused.state is S.REJECTED and refused.reason.startswith("not sent:")
    assert journal.failed and len(logged) == 1 and journal.closed
    assert [o.client_order_id for o in OrderJournal.load(tmp_path / "orders.jsonl").orders()] == [
        "VQ-1"
    ]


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


def test_a_fill_the_oms_cannot_apply_asks_for_a_reconcile_pass_at_once(tmp_path):
    broker = FakeBroker()
    node = TradingNode(
        node_config(),  # periodic passes every 30 s
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )

    async def scenario():
        await asyncio.sleep(0.05)
        before = broker.snapshots
        broker.set_position(HL, "3")  # bought by hand at the venue
        broker._out.put_nowait(
            FillEvent(
                ts_event=1,
                ts_init=1,
                client_order_id="BY-HAND-1",
                instrument=HL,
                side=Side.BUY,
                price=D(100),
                quantity=D(3),
                trade_id="T9",
            )
        )
        await until(lambda: broker.snapshots > before, timeout=1.0)
        assert node.runtime.accounting.quantity(HL) == 0  # the fill itself is not booked

    result = asyncio.run(drive(node, scenario))
    (line,) = [e for e in result.logs if "venue report not applied" in e.message]
    assert line.level == "error" and "BY-HAND-1" in line.message
    assert line.message.endswith("; reconcile pass requested")


def test_a_venue_position_report_is_logged_and_recorded_beside_the_ledger():
    from vietquant.runtime.recorder import Recorder

    rt = make_runtime()
    sink = MemorySink()
    Recorder(sink, ["log"]).attach(rt.bus)
    rt._on_venue_event(venue_position(HL, "2", "101.5"))
    (entry,) = sink.events
    assert isinstance(entry, LogEvent) and entry.level == "info"
    assert entry.message == f"venue position {HL}: 2 @ 101.5 (ledger 0)"
    assert entry.data["quantity"] == "2" and entry.data["ledger"] == "0"
    assert rt.cache.position(HL) is None  # strategies keep the ledger's view
    assert rt.venue_positions[HL].quantity == D(2)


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


class Unreachable(DeadManBroker):
    """Every cancel fails: the orders stay at the venue."""

    async def cancel(self, client_order_id: str) -> None:
        self.calls.append(f"cancel:{client_order_id}")
        raise AdapterError("HTTP 429")

    async def cancel_all(self, instrument: str | None = None) -> None:
        self.calls.append("cancel_all")
        raise AdapterError("HTTP 429")


@pytest.mark.parametrize("kill", [True, False])
def test_the_dead_man_switch_stays_armed_while_orders_may_still_rest(tmp_path, kill):
    broker = Unreachable()
    node = dead_man_node(
        tmp_path,
        broker,
        run={"dead_man_s": 10},
        killswitch={"poll_s": 0.02, "cancel_timeout_s": 0.5},  # how long a stop keeps cancelling
    )

    async def scenario():
        cid = node.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: node.runtime.oms.get(cid).state is S.ACCEPTED)
        if kill:
            node.kill("operator")
            await until(lambda: "cancel_all" in broker.calls)

    result = asyncio.run(drive(node, scenario))
    assert len(broker.resting) == 1
    assert broker.beats and all(seconds == 10.0 for seconds, _ in broker.beats)  # never cleared
    why = "the kill switch is armed" if kill else "1 order(s) still open"
    assert any(f"dead man's switch left armed ({why})" in e.message for e in result.logs)


def test_a_clean_stop_clears_the_dead_man_switch_beside_an_order_placed_by_hand(tmp_path):
    broker = DeadManBroker()
    node = dead_man_node(
        tmp_path,
        broker,
        run={"dead_man_s": 10},
        reconcile={"interval_s": 0, "confirmations": 1},
    )

    async def scenario():
        by_hand = venue_order(HL, "", "V901", price="80", ts=time.time_ns())
        broker.resting["V901"] = by_hand
        await node.reconcile_now()
        assert node.runtime.oms.get("EXT-V901").external

    result = asyncio.run(drive(node, scenario))
    assert set(broker.resting) == {"V901"}  # not the node's order: the stop leaves it alone
    assert broker.beats[-1][0] is None  # no order of the node rests: the switch is cleared
    assert not any("dead man's switch left armed" in e.message for e in result.logs)


def test_a_stop_while_a_submit_is_inside_the_broker_leaves_no_order_resting(tmp_path):
    broker = DeadManBroker()
    broker.submit_delay = 0.15
    node = dead_man_node(tmp_path, broker, run={"dead_man_s": 10})
    sent: list[str] = []

    async def scenario():
        sent.append(node.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"))
        await asyncio.sleep(0.02)  # inside broker.submit: a cancel now finds nothing

    result = asyncio.run(drive(node, scenario))
    assert [r.client_order_id for r in broker.submitted] == sent
    assert broker.resting == {}
    assert node.runtime.oms.get(sent[0]).state is S.CANCELED
    assert broker.calls.count(f"cancel:{sent[0]}") == 2  # before and after it reached the venue
    assert broker.beats[-1][0] is None  # nothing rests: the dead man's switch is cleared
    assert any("submit(s) were in flight at the first cancel" in e.message for e in result.logs)


class Requoting(Strategy):
    """Keeps one quote: every 50 ms it cancels it, and places the next one as soon as the
    venue confirms the cancel (or at once when it has none)."""

    def on_start(self) -> None:
        self.quotes = 0
        self.set_timer("requote", 50_000_000)

    def on_timer(self, event) -> None:
        mine = [
            o
            for o in self.cache.orders(HL, open_only=True)
            if self.host.owner_of(o.client_order_id) == self.id
        ]
        if mine:
            self.cancel_all()
        else:
            self.quote()

    def on_order(self, event: OrderEvent) -> None:
        if event.state is S.CANCELED:
            self.quote()

    def quote(self) -> None:
        self.quotes += 1
        self.submit(HL, Side.BUY, D("0.1"), "limit", D(80 + self.quotes % 10), "gtc")


@pytest.fixture
def requoting():
    from vietquant.runtime import strategy as module

    register_strategy("requote", Requoting)
    yield
    module.STRATEGIES.pop("requote", None)


@pytest.mark.usefixtures("requoting")
def test_a_requoting_maker_leaves_no_order_at_the_venue_after_a_stop(tmp_path):
    broker = FakeBroker()
    broker.submit_delay = 0.1
    node = TradingNode(
        node_config(strategies=[{"name": "requote", "instruments": [HL]}]),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )

    async def scenario():
        await until(lambda: len(broker.submitted) >= 4)

    result = asyncio.run(drive(node, scenario))
    assert broker.resting == {}
    assert not node.runtime.oms.open_orders()
    refused = [o for o in result.orders if o.reason.startswith("the node is shutting down")]
    assert refused  # the requotes answering the shutdown's cancels never left the node
    assert not {o.client_order_id for o in refused} & {r.client_order_id for r in broker.submitted}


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
        node_config(
            reconcile={"interval_s": 0, "missing_grace_s": 0, "confirmations": 1},
            killswitch={"poll_s": 0.02, "cancel_timeout_s": 1},  # how long a stop keeps cancelling
        ),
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
        # The venue lists nothing yet (a lagging snapshot): still not "missing".
        broker.resting.clear()
        (outcome,) = await node.reconcile_now()
        assert not [m for m in outcome.mismatches + outcome.pending if m.kind is Kind.MISSING_ORDER]
        assert not outcome.clean and outcome.unresolved == (cid,)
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
        (outcome,) = await node.reconcile_now()
        assert outcome.clean and rt.oms.get(cid).state is S.ACCEPTED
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


@pytest.mark.parametrize("has_status", [True, False])
def test_a_late_ack_and_repeated_fill_survive_empty_snapshots(tmp_path, has_status):
    broker = LostAckBroker(known=False)
    if not has_status:
        broker.order_status = None  # type: ignore[assignment]

        async def timeout(order):
            broker.submitted.append(order)
            raise TransportError("connection reset")

        broker.submit = timeout  # type: ignore[method-assign]
    node = lost_ack_node(tmp_path, broker)
    venue = node._slots[0].venue
    venue._delays = (0, 0)

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: broker.snapshots)  # requested even with interval_s=0
        assert broker.status_queries == (2 if has_status else 0)
        (outcome,) = await node.reconcile_now()
        assert not outcome.clean and outcome.unresolved == (cid,)
        assert rt.oms.get(cid).state is S.SUBMITTED
        assert len(broker.submitted) == 1
        broker._out.put_nowait(report(broker.submitted[0]))
        fill = FillEvent(
            ts_event=5, ts_init=5, client_order_id=cid, instrument=HL, side=Side.BUY,
            price=D(90), quantity=D("0.1"), trade_id="late",
        )  # fmt: skip
        broker._out.put_nowait(fill)
        broker._out.put_nowait(fill)
        await until(lambda: rt.oms.get(cid).state is S.FILLED)
        assert not venue.unknown_outcome
        broker.set_position(HL, "0.1", "90")
        (outcome,) = await node.reconcile_now()
        assert outcome.clean and rt.accounting.quantity(HL) == D("0.1")

    result = asyncio.run(drive(node, scenario))
    assert len(result.fills) == 1
    assert not any("not applied" in e.message for e in result.logs)
    assert not any(o.state in (S.REJECTED, S.CANCELED) for o in result.orders)


def test_open_order_snapshot_recovers_a_lost_ack_and_allows_cancel(tmp_path):
    broker = LostAckBroker(known=False)
    node = lost_ack_node(tmp_path, broker)
    venue = node._slots[0].venue
    venue._delays = ()

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: broker.snapshots)
        broker.resting[cid] = report(broker.submitted[0])
        (outcome,) = await node.reconcile_now()
        assert outcome.clean and not venue.unknown_outcome
        assert rt.oms.get(cid).state is S.ACCEPTED
        venue.cancel(cid)
        await until(lambda: rt.oms.get(cid).state is S.CANCELED)
        assert len(broker.submitted) == 1

    asyncio.run(drive(node, scenario))


# -- execution identity and the order journal across a restart ------------------------------------


def journal_node(base, broker, *, poll_s: float = 0.02, **reconcile: object) -> TradingNode:
    """A testnet node (so it keeps an order journal next to its kill-switch file in ``base``)
    that leaves its orders at the broker when it stops, like a crash would.  A position
    difference is only logged unless ``policy`` says otherwise: a snapshot read while a test
    streams fills must not arm the kill switch.  A long ``poll_s`` keeps the supervisor from
    starting passes of its own unless something wakes it (a hold, a restored journal)."""
    reconcile.setdefault("policy", {"position_drift": "log"})
    node = TradingNode(
        node_config(
            reconcile={"interval_s": 0, "missing_grace_s": 0, "confirmations": 1, **reconcile},
            run={"duration_s": 20, "cancel_on_shutdown": False},
            killswitch={"poll_s": poll_s},
        ),
        base_dir=base,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )
    node._slots[0].venue._delays = (0, 0)
    return node


def execution(cid: str, trade_id: str, price: str = "90", ts: int | None = None) -> FillEvent:
    """A buy of 0.1 HL, stamped ``ts`` (default: now, an execution after the node started)."""
    stamp = time.time_ns() if ts is None else ts
    return FillEvent(
        ts_event=stamp, ts_init=stamp, client_order_id=cid, instrument=HL, side=Side.BUY,
        price=D(price), quantity=D("0.1"), trade_id=trade_id,
    )  # fmt: skip


def test_a_repeated_fill_without_a_trade_id_books_the_position_once(tmp_path):
    broker = FakeBroker()
    node = journal_node(tmp_path, broker, policy={"position_drift": "adopt"})
    rt = node.runtime
    venue = node._slots[0].venue

    async def scenario():
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: rt.oms.get(cid).state is S.ACCEPTED)
        broker.set_position(HL, "0.1", "90")  # the venue filled it once...
        blind = execution(cid, "")
        broker._out.put_nowait(blind)  # ...and reports the execution twice, without its id
        broker._out.put_nowait(blind)
        await until(lambda: len(venue.quarantined) == 2)  # each one put the instrument on hold
        # the snapshots decide: the drift is adopted, then two listings agree with the ledger
        await until(lambda: not venue.holds)
        assert rt.accounting.quantity(HL) == D("0.1") and broker.snapshots >= 2
        (outcome,) = await node.reconcile_now()
        assert outcome.clean and rt.oms.get(cid).filled == 0

    result = asyncio.run(drive(node, scenario))
    assert rt.accounting.quantity(HL) == D("0.1") and list(result.fills) == []
    assert sum("quarantined, not booked" in e.message for e in result.logs) == 2
    assert any("hold on" in e.message and "released" in e.message for e in result.logs)


@pytest.fixture
def drive_restart():
    # Each node starts from disk. Only the external venue (including its event queue)
    # survives, so the runs must share the loop that owns the queue.
    with asyncio.Runner() as runner:
        yield runner.run


def test_a_hold_survives_restarts_and_empty_snapshots_until_resolved_offline(
    tmp_path, drive_restart
):
    broker = FakeBroker()  # the venue lists no position at all
    off = {"enabled": False}
    ids: list[str] = []

    def buy(node: TradingNode, price: str) -> str:
        cid = node.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(price), "gtc")
        ids.append(cid)
        return cid

    first = journal_node(tmp_path, broker, **off)

    async def unidentified_fill():
        rt = first.runtime
        cid = buy(first, "90")
        await until(lambda: rt.oms.get(cid).state is S.ACCEPTED)
        broker._out.put_nowait(execution(cid, ""))
        await until(lambda: first._slots[0].venue.holds)
        held = buy(first, "89")  # reconciliation is off: the hold is not just a log line
        await until(lambda: rt.oms.get(held).state is S.REJECTED)

    drive_restart(drive(first, unidentified_fill))
    second = journal_node(tmp_path, broker)  # reconciliation on, the venue lists nothing

    async def empty_snapshots():
        rt = second.runtime
        assert list(second._slots[0].venue.holds) == [HL]
        for _ in range(3):
            (outcome,) = await second.reconcile_now()
            assert outcome.held == (HL,) and not outcome.clean
        held = buy(second, "88")
        await until(lambda: rt.oms.get(held).state is S.REJECTED)
        assert "on hold" in rt.oms.get(held).reason

    drive_restart(drive(second, empty_snapshots))
    (path,) = tmp_path.glob("*.orders.fake-broker.jsonl")
    resolve_journal_hold(path, HL, "broker statement: one 0.1 fill, booked by hand")
    third = journal_node(tmp_path, broker, **off)

    async def released():
        assert third._slots[0].venue.holds == {}
        cid = buy(third, "87")
        await until(lambda: len(broker.submitted) == 2)
        assert broker.submitted[-1].client_order_id == cid

    drive_restart(drive(third, released))
    assert [o.client_order_id for o in broker.submitted] == [ids[0], ids[-1]]


class StallingBroker(FakeBroker):
    """A fake broker whose position read hangs while ``stall`` is set, until the pass times out
    or is cancelled; ``stalled`` counts the reads that hung."""

    stall = False
    stalled = 0

    async def positions(self):
        if self.stall:
            self.stalled += 1
            await asyncio.sleep(10)
        return await super().positions()


async def supervisor_pass_done(node: TradingNode) -> None:
    """Wait for the pass the supervisor started on its own (a hold or a restored journal)."""
    await until(lambda: node._reconcile_task is not None and node._reconcile_task.done())


async def unreadable_pass(node: TradingNode, broker: StallingBroker, fault: str) -> None:
    """One pass that never gets to check the holds: the broker's read fails (``error``) or
    hangs past ``reconcile.timeout_s`` (``timeout``), the pass is cancelled while it waits for
    the broker (``cancel``), or the node cannot read its own ledger (``local``)."""
    if fault == "local":
        ledger = node.runtime.accounting

        def unreadable():
            raise RuntimeError("ledger unreadable")

        ledger.positions = unreadable
        try:
            with pytest.raises(RuntimeError, match="ledger unreadable"):
                await node.reconcile_now()
        finally:
            del ledger.positions
        return
    if fault == "error":
        broker.fail_positions = True
    else:
        broker.stall = True
    hung = broker.stalled
    try:
        if fault == "cancel":
            task = asyncio.create_task(node.reconcile_now())
            await until(lambda: broker.stalled > hung)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return
        (outcome,) = await node.reconcile_now()
    finally:
        broker.fail_positions = broker.stall = False
    assert outcome.failed == ("AdapterError: HTTP 503" if fault == "error" else "TimeoutError")
    assert outcome.held == (HL,) and not outcome.clean
    assert not (outcome.checked_orders or outcome.checked_positions or outcome.mismatches)


@pytest.mark.parametrize("fault", ["error", "timeout", "cancel", "local"])
def test_a_hold_needs_two_agreeing_snapshots_in_a_row_across_failures_and_restarts(
    tmp_path, drive_restart, fault
):
    broker = StallingBroker(positions={HL: ("0.1", "90")})  # the ledger is seeded from it

    def node() -> TradingNode:
        return journal_node(tmp_path, broker, poll_s=60, timeout_s=0.5 if fault == "timeout" else 5)

    first = node()

    async def quarantine():
        venue = first._slots[0].venue
        broker._out.put_nowait(execution("VQ-X", ""))  # an execution without its trade id
        await until(lambda: venue.holds)
        await supervisor_pass_done(first)  # the snapshot the hold asked for agrees: only once
        assert list(venue.holds) == [HL] and broker.snapshots == 1

    drive_restart(drive(first, quarantine))
    second = node()
    rt = second.runtime

    async def gaps():
        venue = second._slots[0].venue
        await supervisor_pass_done(second)  # agrees, but the count of the last run is gone
        assert list(venue.holds) == [HL] and broker.snapshots == 2
        await unreadable_pass(second, broker, fault)
        (outcome,) = await second.reconcile_now()  # agrees: the first of a new run
        assert outcome.held == (HL,) and list(venue.holds) == [HL]
        blocked = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: rt.oms.get(blocked).state is S.REJECTED)
        assert "on hold" in rt.oms.get(blocked).reason
        (outcome,) = await second.reconcile_now()  # the second in a row
        assert outcome.clean and venue.holds == {}

    result = drive_restart(drive(second, gaps))
    third = node()

    async def released():
        assert third._slots[0].venue.holds == {}

    drive_restart(drive(third, released))
    assert broker.submitted == []  # nothing was sent, retried or flattened
    assert not result.killed and rt.accounting.quantity(HL) == D("0.1")  # nothing adopted
    if fault in ("error", "timeout"):
        assert any(
            "snapshot from fake-broker failed" in e.message and f"still on hold: {HL}" in e.message
            for e in result.logs
        )


def test_each_broker_counts_its_holds_on_its_own_through_another_brokers_failure(tmp_path):
    hl = FakeBroker("hl-broker", positions={HL: ("0.1", "90")})
    bn = FakeBroker("bn-broker", positions={BN: ("0.2", "100")})
    for provider, instrument in (("hl-broker", HL), ("bn-broker", BN)):  # what a crash left
        journal = OrderJournal.open(journal_path(tmp_path / "vietquant-killswitch.json", provider))
        journal.hold(instrument, "execution report without a trade id", "VQ-X", 1)
        journal.close()
    node = TradingNode(
        node_config(
            venue={
                "type": "broker",
                "brokers": [
                    {"provider": "hl-broker", "venues": ["HYPERLIQUID"]},
                    {"provider": "bn-broker", "venues": ["BINANCE_USDM"]},
                ],
            },
            reconcile={"interval_s": 0, "confirmations": 1, "policy": {"position_drift": "log"}},
            run={"duration_s": 20, "cancel_on_shutdown": False},
            killswitch={"poll_s": 60},
        ),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}),
    )
    hl_venue, bn_venue = (slot.venue for slot in node._slots)

    async def scenario():
        await supervisor_pass_done(node)  # asked for by the restored holds: both agree once
        assert list(hl_venue.holds) == [HL] and list(bn_venue.holds) == [BN]
        hl.fail_positions = True
        failed, read = await node.reconcile_now()  # one outcome per broker, in config order
        assert failed.failed == "AdapterError: HTTP 503" and failed.held == (HL,)
        assert not failed.clean and list(hl_venue.holds) == [HL]
        assert read.clean and bn_venue.holds == {}  # its second agreeing snapshot in a row
        hl.fail_positions = False
        first, _ = await node.reconcile_now()
        assert first.held == (HL,)  # the failure restarted HL's count; BN's never counted
        second, _ = await node.reconcile_now()
        assert second.clean and hl_venue.holds == {}

    result = asyncio.run(drive(node, scenario))
    assert not result.killed and hl.submitted == [] and bn.submitted == []


def test_an_unresolved_send_survives_a_restart_and_is_never_sent_again(tmp_path, drive_restart):
    broker = LostAckBroker(known=False)  # the answer is lost and the venue does not list it yet
    first = journal_node(tmp_path, broker)
    sent: list[str] = []

    async def lose_the_answer():
        sent.append(first.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"))
        await until(lambda: broker.status_queries == 2 and broker.snapshots)

    drive_restart(drive(first, lose_the_answer))
    (cid,) = sent
    second = journal_node(tmp_path, broker, missing_grace_s=60)
    rt = second.runtime
    restored = rt.oms.get(cid)
    assert restored.state is S.SUBMITTED and restored.strategy_id == RECOVERED_OWNER
    reconciler = rt.reconciler
    assert reconciler is not None

    def reconciled() -> bool:  # the passes asked for at start and when the queries gave up
        task = second._reconcile_task
        return reconciler.checks >= 1 and not reconciler._requested and bool(task and task.done())

    async def resume():
        await until(lambda: broker.status_queries == 4 and reconciled())  # read-only queries
        held = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(89), "gtc")
        await until(lambda: rt.oms.get(held).state is S.REJECTED)
        assert cid in rt.oms.get(held).reason
        again = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc", cid)
        assert again == cid and len(broker.submitted) == 1
        broker._out.put_nowait(report(broker.submitted[0]))  # the late acknowledgement
        broker._out.put_nowait(execution(cid, "T1"))
        broker._out.put_nowait(execution(cid, "T1"))  # delivered twice
        await until(lambda: rt.oms.get(cid).state is S.FILLED)
        broker.set_position(HL, "0.1", "90")
        after = rt.submit_order("s", HL, Side.SELL, D("0.1"), "limit", D(91), "gtc")
        await until(lambda: len(broker.submitted) == 2)
        assert broker.submitted[1].client_order_id == after

    result = drive_restart(drive(second, resume))
    assert broker.submitted[0].client_order_id == cid and len(broker.submitted) == 2
    assert rt.accounting.quantity(HL) == D("0.1") and len(result.fills) == 1
    assert not result.killed


def test_after_a_crash_a_replayed_execution_is_ignored_and_a_late_fill_booked_once(
    tmp_path, drive_restart
):
    broker = FakeBroker()
    live, crashed = tmp_path / "live", tmp_path / "crashed"
    live.mkdir()
    first = journal_node(live, broker)
    ids: list[str] = []

    async def trade_then_crash():
        rt = first.runtime
        ids.append(rt.submit_order("s", HL, Side.BUY, D("0.1")))  # market: fills (T-V1)
        ids.append(rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"))
        await until(
            lambda: rt.oms.get(ids[0]).state is S.FILLED and rt.oms.get(ids[1]).state is S.ACCEPTED
        )
        shutil.copytree(live, crashed)  # what the disk holds if the process dies now

    drive_restart(drive(first, trade_then_crash))
    market, limit = ids
    second = journal_node(crashed, broker)
    rt = second.runtime
    assert rt.oms.get(limit).state is S.ACCEPTED and rt.oms.get(limit).strategy_id == "recovered"
    assert rt.oms.find(market).state is S.FILLED  # type: ignore[union-attr]

    async def replay():
        assert rt.accounting.quantity(HL) == D("0.1")  # seeded from the broker
        # the pass the restored journal asks for at start sees the limit still resting; a pass
        # read after its fill but before the fake broker drops it would see a filled order open
        await supervisor_pass_done(second)
        broker._out.put_nowait(execution(market, "T-V1", "100"))  # replayed: booked last run
        broker._out.put_nowait(execution(limit, "T-L1"))
        broker._out.put_nowait(execution(limit, "T-L1"))
        await until(lambda: rt.oms.get(limit).state is S.FILLED)
        broker.set_position(HL, "0.2", "95")

    result = drive_restart(drive(second, replay))
    assert rt.accounting.quantity(HL) == D("0.2")
    assert [f.trade_id for f in result.fills] == ["T-L1"]
    assert not result.killed


# -- fills the ledger's seed already holds, and drift behind an unresolved send --------------------


def restored_buys(base, *cids: str) -> None:
    """What a crash leaves: buys of 0.1 HL that the previous run sent and never saw fill."""
    journal = OrderJournal.open(journal_path(base / "vietquant-killswitch.json", "fake-broker"))
    for cid in cids:
        journal.submit(OrderRequest(cid, HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"), 1)
        journal.sent(cid)
    journal.close()


def test_a_fill_the_seeded_position_already_holds_is_not_booked_again(tmp_path):
    restored_buys(tmp_path, "OLD-1", "OLD-2")
    executed = time.time_ns()  # OLD-1 filled while no node was running
    broker = FakeBroker(positions={HL: ("0.1", "90")})  # so the broker already holds it
    read = broker.positions

    async def snapshot():
        positions = await read()
        served = time.time_ns()
        broker.positions = read  # later reads (reconciliation) are plain

        def after_the_seed() -> None:
            broker._out.put_nowait(execution("OLD-1", "T1", ts=executed))
            broker.set_position(HL, "0.2", "90")  # OLD-2 fills 1 ms after the snapshot
            broker._out.put_nowait(execution("OLD-2", "T2", ts=served + 1_000_000))

        asyncio.get_running_loop().call_soon(after_the_seed)
        return positions

    broker.positions = snapshot
    node = journal_node(tmp_path, broker, missing_grace_s=60, policy={"position_drift": "kill"})
    rt = node.runtime

    async def scenario():
        await until(lambda: rt.oms.get("OLD-2").state is S.FILLED)
        assert rt.oms.get("OLD-1").state is S.FILLED
        assert rt.accounting.quantity(HL) == D("0.2")  # seeded 0.1, plus OLD-2 only
        reconciler = rt.reconciler
        assert reconciler is not None
        await until(lambda: reconciler.checks >= 1 and not reconciler._requested)
        await supervisor_pass_done(node)

    result = asyncio.run(drive(node, scenario))
    assert not result.killed and rt.accounting.quantity(HL) == D("0.2")
    assert [f.trade_id for f in result.fills] == ["T1", "T2"]
    (held,) = [e.message for e in result.logs if "the ledger is not" in e.message]
    assert held.startswith("fill T1 of OLD-1 (buy 0.1 HYPERLIQUID:BTC @ 90) is stamped at or")
    journal = OrderJournal.load(journal_path(tmp_path / "vietquant-killswitch.json", "fake-broker"))
    for cid, trade_id in (("OLD-1", "T1"), ("OLD-2", "T2")):  # a restart will not book them
        entry = journal.get(cid)
        assert entry is not None and entry.trade_ids == {trade_id} and entry.filled == D("0.1")


def test_a_fill_that_arrives_before_the_seed_does_not_stop_the_start(tmp_path):
    restored_buys(tmp_path, "OLD-1")
    broker = FakeBroker()
    read = broker.positions

    async def snapshot():
        broker.set_position(HL, "0.1", "90")  # the restored buy fills while the node starts
        broker._out.put_nowait(execution("OLD-1", "T1"))
        await until(lambda: node.runtime.oms.get("OLD-1").state is S.FILLED)  # delivered first
        broker.positions = read
        return await read()

    broker.positions = snapshot
    node = journal_node(tmp_path, broker, missing_grace_s=60, policy={"position_drift": "kill"})
    rt = node.runtime

    async def scenario():
        assert rt.accounting.quantity(HL) == D("0.1")  # the seed, the fill not again
        await supervisor_pass_done(node)

    result = asyncio.run(drive(node, scenario))
    assert not result.killed and rt.accounting.quantity(HL) == D("0.1")
    assert any(
        "fill T1 of OLD-1" in e.message and "arrived before the ledger was seeded" in e.message
        for e in result.logs
    )


def test_a_drift_behind_an_unresolved_send_is_reported_once_then_the_policy_applies(tmp_path):
    broker = LostAckBroker(known=False)  # the order fills, but neither report nor status comes
    node = lost_ack_node(tmp_path, broker)  # status queries 0.3 s apart; drift policy: kill
    venue = node._slots[0].venue

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: cid in venue.unknown_outcome)
        broker.set_position(HL, "0.1", "90")
        for _ in range(3):  # inside the resolution window: reported once, nothing applied
            await node.reconcile_now()
            assert not rt.risk.killed
        await until(lambda: cid in venue.unresolved)  # the status queries gave up
        await until(lambda: rt.risk.killed)  # the pass they request applies the policy
        assert "position 0.1, ledger position 0" in rt.risk.kill_reason

    result = asyncio.run(drive(node, scenario))
    deferred = [e for e in result.logs if "is still being resolved" in e.message]
    assert len(deferred) == 1 and deferred[0].level == "warning"
    assert deferred[0].message.startswith(f"reconcile position_drift: {HL}: fake-broker position")
