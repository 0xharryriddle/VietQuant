"""Reconciliation of broker state with the OMS and the ledger: the sans-IO core, the policy the
runtime applies, and the node's periodic and on-reconnect passes (fake brokers, no network)."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from decimal import Decimal

import pytest

from vietquant.adapters.base import AdapterError, OrderRequest, ProviderInfo
from vietquant.core.domain import Side
from vietquant.markets.crypto import perpetual_for
from vietquant.runtime.events import (
    AccountEvent,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.killswitch import read_state
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.orderjournal import OrderJournal
from vietquant.runtime.reconcile import (
    Kind,
    LocalOrder,
    LocalView,
    ReconcileConfig,
    Reconciler,
)
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.venues import BrokerVenue

D = Decimal
S = OrderState
NS = 1_000_000_000
T0 = 1_800_000_000 * NS
HL = "HYPERLIQUID:BTC"
BN = "BINANCE_USDM:BTCUSDT"
RULES = perpetual_for("0.01", "0.001")


# -- shared fakes (the killswitch and mode tests import these) ---------------------------


def provider_info(name: str, *, paper: bool = True, trading: bool = True) -> ProviderInfo:
    return ProviderInfo(
        name=name,
        title=name,
        markets=("crypto.perp",),
        data=True,
        streaming=True,
        trading=trading,
        paper_trading=paper,
        requires_key=False,
        free_tier="",
        terms_url="",
        docs_url="",
    )


def venue_order(
    instrument: str = HL,
    client_order_id: str = "",
    venue_order_id: str = "V99",
    *,
    state: OrderState = S.ACCEPTED,
    side: Side = Side.BUY,
    quantity: str = "1",
    price: str | None = "100",
    ts: int = T0,
) -> OrderEvent:
    return OrderEvent(
        ts_event=ts,
        ts_init=ts,
        client_order_id=client_order_id,
        instrument=instrument,
        state=state,
        side=side,
        quantity=D(quantity),
        order_type="limit",
        price=None if price is None else D(price),
        venue_order_id=venue_order_id,
    )


def venue_position(instrument: str, quantity: str, average_price: str = "100") -> PositionEvent:
    return PositionEvent(
        ts_event=T0,
        ts_init=T0,
        instrument=instrument,
        quantity=D(quantity),
        average_price=D(average_price),
        settled=D(quantity),
    )


def quote(instrument: str = HL, bid: str = "99.9", ask: str = "100.1") -> QuoteTick:
    now = time.time_ns()
    return QuoteTick(
        ts_event=now,
        ts_init=now,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(10),
        ask=D(ask),
        ask_size=D(10),
    )


class FakeBroker:
    """A broker that implements the whole broker contract in memory: ``submit`` / ``cancel`` /
    ``cancel_all`` / ``open_orders`` / ``positions`` / ``account`` / ``events``.  Market orders
    fill at 100; limit orders rest.  ``calls`` records what the runtime asked, in order."""

    def __init__(
        self,
        name: str = "fake-broker",
        *,
        paper: bool = True,
        cash: str = "10000",
        positions: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.info = provider_info(name, paper=paper)
        self.cash = D(cash)
        self.book = {i: (D(q), D(p)) for i, (q, p) in (positions or {}).items()}
        self.resting: dict[str, OrderEvent] = {}
        self.submitted: list[OrderRequest] = []
        self.calls: list[str] = []
        self.snapshots = 0
        self.margin_used = D(0)
        self.fail_positions = False
        self.fail_cancel_all = False
        self.submit_delay = 0.0  # seconds a submit takes to reach the venue
        self.max_order_notional: Decimal | None = None  # a bigger order is refused whole
        self.connected = self.closed = False
        self._out: asyncio.Queue[Event] = asyncio.Queue()
        self._ids = itertools.count(1)

    def set_position(self, instrument: str, quantity: str, price: str = "100") -> None:
        self.book[instrument] = (D(quantity), D(price))

    async def connect(self) -> None:
        self.connected = True

    async def submit(self, order: OrderRequest) -> None:
        if self.submit_delay:
            await asyncio.sleep(self.submit_delay)
        if self.max_order_notional is not None:
            notional = order.quantity * (order.price or D(100))
            if notional > self.max_order_notional:
                raise AdapterError(
                    f"order notional {notional} exceeds the cap {self.max_order_notional}"
                )
        self.calls.append(f"submit:{order.client_order_id}")
        self.submitted.append(order)
        venue_id = f"V{next(self._ids)}"
        now = time.time_ns()
        accepted = OrderEvent(
            ts_event=now,
            ts_init=now,
            client_order_id=order.client_order_id,
            instrument=order.instrument,
            state=S.ACCEPTED,
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type,
            price=order.price,
            venue_order_id=venue_id,
        )
        self._out.put_nowait(accepted)
        if order.order_type == "market":
            held, _ = self.book.get(order.instrument, (D(0), D(0)))
            self.book[order.instrument] = (held + order.side.sign * order.quantity, D(100))
            self._out.put_nowait(
                FillEvent(
                    ts_event=now,
                    ts_init=now,
                    client_order_id=order.client_order_id,
                    instrument=order.instrument,
                    side=order.side,
                    price=D(100),
                    quantity=order.quantity,
                    fee=D("0.05"),
                    liquidity="taker",
                    trade_id=f"T-{venue_id}",
                )
            )
        else:
            self.resting[order.client_order_id] = accepted

    def _cancelled(self, resting: OrderEvent) -> OrderEvent:
        now = time.time_ns()
        return replace(resting, state=S.CANCELED, ts_event=now, ts_init=now)

    async def cancel(self, client_order_id: str) -> None:
        self.calls.append(f"cancel:{client_order_id}")
        resting = self.resting.pop(client_order_id, None)
        if resting is not None:
            self._out.put_nowait(self._cancelled(resting))

    async def cancel_all(self, instrument: str | None = None) -> None:
        self.calls.append("cancel_all")
        if self.fail_cancel_all:
            raise AdapterError("HTTP 503")
        for cid, resting in list(self.resting.items()):
            if instrument is None or resting.instrument == instrument:
                del self.resting[cid]
                self._out.put_nowait(self._cancelled(resting))

    async def open_orders(self) -> list[OrderEvent]:
        self.calls.append("open_orders")
        self.snapshots += 1
        return list(self.resting.values())

    async def positions(self) -> list[PositionEvent]:
        self.calls.append("positions")
        if self.fail_positions:
            raise AdapterError("HTTP 503")
        return [venue_position(i, str(q), str(p)) for i, (q, p) in self.book.items() if q != 0]

    async def account(self) -> AccountEvent:
        return AccountEvent(
            ts_event=0,
            ts_init=0,
            currency="USD",
            cash=self.cash,
            equity=self.cash,
            buying_power=self.cash,
            margin_used=self.margin_used,
        )

    async def events(self) -> AsyncIterator[Event]:
        while True:
            yield await self._out.get()

    async def close(self) -> None:
        self.closed = True


class FakeFeed:
    """Async market-data provider playing a script: events, float seconds to sleep, or
    callables (run when reached, in the event loop)."""

    info = provider_info("fake-feed", paper=False, trading=False)

    def __init__(self, script: Sequence[Event | float | Callable[[], object]]) -> None:
        self.script = list(script)
        self.closed = False

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        for item in self.script:
            if isinstance(item, float):
                await asyncio.sleep(item)
            elif callable(item):
                item()
            else:
                yield item

    async def close(self) -> None:
        self.closed = True


def reconnect_marker() -> LogEvent:
    now = time.time_ns()
    return LogEvent(
        ts_event=now,
        ts_init=now,
        level="warning",
        message="websocket reconnected; resyncing books",
        source="fake-feed",
    )


def factory(feed: FakeFeed, **brokers: FakeBroker) -> Callable[..., object]:
    def make(name: str, **options: object) -> object:
        return brokers.get(name, feed)

    return make


def node_config(**overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "mode": "testnet",
        "account": {"currency": "USD", "initial_cash": "10000"},
        "venue": {"type": "broker", "provider": "fake-broker"},
        "feeds": [{"provider": "fake-feed", "symbols": ["BTC"], "channels": ["quotes"]}],
        "strategies": [],
        "run": {"duration_s": 20},
        "killswitch": {"poll_s": 0.02},
    }
    config.update(overrides)
    return config


async def until(predicate: Callable[[], object], timeout: float = 3.0) -> None:  # noqa: ASYNC109
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


async def drive(node: TradingNode, scenario: Callable[[], object], timeout: float = 5.0):  # noqa: ASYNC109
    """Run ``node`` as a task, wait until it is started, run ``scenario`` (a coroutine
    function) against it, stop the node and return its result."""
    task = asyncio.create_task(node.run_live(install_signal_handlers=False))
    failure: BaseException | None = None
    try:
        await until(lambda: node.runtime._started or task.done())
        if task.done():
            task.result()
        await scenario()  # type: ignore[misc]
    except BaseException as exc:
        failure = exc
    node.request_stop()
    result = await asyncio.wait_for(task, timeout)
    if failure is not None:
        raise failure
    return result


class StubVenue:
    """Records what the runtime sends; the tests feed reports in by hand."""

    name = "stub"

    def __init__(self) -> None:
        self.submitted: list[OrderRequest] = []
        self.canceled: list[str] = []

    def connect(self, sink, clock, accounting) -> None:
        self.sink = sink

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def submit(self, request: OrderRequest) -> None:
        self.submitted.append(request)

    def cancel(self, client_order_id: str) -> None:
        self.canceled.append(client_order_id)

    def on_market_events(self, events) -> None: ...


def make_runtime(reconcile: dict | None = None, risk: dict | None = None, **kwargs) -> Runtime:
    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        risk=RiskConfig.from_dict(risk) if risk else None,
        reconcile=ReconcileConfig.from_dict({"confirmations": 1, **(reconcile or {})}),
        **kwargs,
    )
    rt.start(T0)
    return rt


def ack(rt: Runtime, cid: str, venue_id: str = "V1") -> None:
    order = rt.oms.get(cid)
    rt._on_venue_event(
        venue_order(
            order.instrument,
            cid,
            venue_id,
            side=order.side,
            quantity=str(order.quantity),
            price=None if order.price is None else str(order.price),
            ts=rt.clock.now_ns,
        )
    )


# -- the sans-IO core --------------------------------------------------------------------


def lo(cid: str, instrument: str = HL, *, vid: str = "", open: bool = True, ts: int = T0):
    return LocalOrder(cid, instrument, vid, open, "accepted" if open else "filled", ts)


def view(open_orders=(), finished=(), positions=None) -> LocalView:
    table = {o.client_order_id: o for o in (*open_orders, *finished)}
    return LocalView(tuple(open_orders), table.get, positions or {})


def make_reconciler(limit=None, **config) -> Reconciler:
    cfg = ReconcileConfig.from_dict({"confirmations": 1, **config})
    return Reconciler(cfg, limit_of=lambda _i: limit)


def test_core_classifies_unknown_missing_and_finished_orders():
    r = make_reconciler()
    local = view(
        open_orders=[lo("VQ-1", vid="V1"), lo("VQ-2", vid="V2")],
        finished=[lo("VQ-3", open=False)],
    )
    venue = [
        venue_order(HL, "VQ-1", "V1"),  # matches
        venue_order(HL, "", "V77"),  # nobody created it
        venue_order(HL, "VQ-3", "V3"),  # the OMS thinks it is finished
        venue_order(HL, "", "V2"),  # matched by venue order id
        venue_order(HL, "VQ-9", "V9", state=S.FILLED),  # finished at the venue: not open
    ]
    out = r.check("hl", T0 + 60 * NS, local, venue, [])
    kinds = {(m.kind, m.client_order_id or m.venue_order_id) for m in out.mismatches}
    assert kinds == {(Kind.UNKNOWN_ORDER, "V77"), (Kind.ORDER_STATE, "VQ-3")}
    assert out.checked_orders and out.checked_positions

    out = r.check("hl", T0 + 60 * NS, local, [venue_order(HL, "VQ-1", "V1")], [])
    assert [(m.kind, m.client_order_id) for m in out.mismatches] == [(Kind.MISSING_ORDER, "VQ-2")]


def test_core_does_not_call_a_fresh_order_missing():
    r = make_reconciler(missing_grace_s=5)
    local = view(open_orders=[lo("VQ-1", ts=T0)])
    assert r.check("hl", T0 + 4 * NS, local, [], None).clean
    (m,) = r.check("hl", T0 + 5 * NS, local, [], None).mismatches
    assert m.kind is Kind.MISSING_ORDER and m.action == "adopt"


def test_core_position_drift_beyond_tolerance():
    r = make_reconciler(position_tolerance="0.01", tolerance_by_instrument={BN: "1"})
    local = view(positions={HL: D(2), BN: D(5)})
    inside = [venue_position(HL, "2.005"), venue_position(BN, "5.5")]
    ok = r.check("hl", T0, local, None, inside)
    assert ok.clean and not ok.checked_orders  # inside the tolerances; orders not checked
    out = r.check("hl", T0, local, None, [venue_position(HL, "2.5"), venue_position(BN, "6.5")])
    drifts = {m.instrument: (m.local, m.remote) for m in out.mismatches}
    assert drifts == {HL: (D(2), D("2.5")), BN: (D(5), D("6.5"))}
    # a position the ledger holds and the venue no longer reports is a drift to zero
    gone = r.check("hl", T0, view(positions={HL: D(1)}), None, [])
    assert [(m.kind, m.remote) for m in gone.mismatches] == [(Kind.POSITION_DRIFT, D(0))]


def test_core_flags_a_venue_position_beyond_the_limit():
    r = make_reconciler(limit=D(3))
    out = r.check("hl", T0, view(positions={BN: D(5)}), None, [venue_position(BN, "5")])
    (m,) = out.mismatches
    assert (m.kind, m.instrument, m.remote, m.action) == (Kind.POSITION_LIMIT, BN, D(5), "kill")


def test_core_reports_a_mismatch_only_once_it_is_seen_again():
    r = Reconciler(ReconcileConfig.from_dict({}))  # confirmations default: 2
    local = view(positions={HL: D(1)})
    drift = [venue_position(HL, "2")]
    first = r.check("hl", T0, local, None, drift)
    assert not first.mismatches and [m.kind for m in first.pending] == [Kind.POSITION_DRIFT]
    second = r.check("hl", T0 + NS, local, None, drift)
    assert [m.kind for m in second.mismatches] == [Kind.POSITION_DRIFT] and not second.pending
    assert r.check("hl", T0 + 2 * NS, local, None, [venue_position(HL, "1")]).clean
    again = r.check("hl", T0 + 3 * NS, local, None, drift)  # the count started over
    assert not again.mismatches and again.pending


def test_core_limit_breach_is_never_delayed():
    r = Reconciler(ReconcileConfig.from_dict({}), limit_of=lambda _i: D(1))
    out = r.check("hl", T0, view(), None, [venue_position(HL, "5")])
    assert [m.kind for m in out.mismatches] == [Kind.POSITION_LIMIT]
    assert [m.kind for m in out.pending] == [Kind.POSITION_DRIFT]  # that one still waits


def test_core_schedule_interval_reconnect_and_recheck():
    r = Reconciler(ReconcileConfig.from_dict({"interval_s": 30, "recheck_s": 1}))
    r.start(T0)
    assert not r.due(T0 + 29 * NS) and r.due(T0 + 30 * NS)
    r.request()  # a reconnect
    assert r.due(T0 + NS)
    r.begin()
    assert not r.due(T0 + NS)
    r.check("hl", T0 + 40 * NS, view(positions={HL: D(1)}), None, [venue_position(HL, "2")])
    r.finish(T0 + 40 * NS)  # a mismatch awaits confirmation: look again soon, not in 30 s
    assert not r.due(T0 + 40 * NS + NS // 2) and r.due(T0 + 41 * NS)
    r.begin()
    r.finish(T0 + 41 * NS)
    assert not r.due(T0 + 60 * NS) and r.due(T0 + 71 * NS)
    off = Reconciler(ReconcileConfig.from_dict({"interval_s": 0}))
    off.start(T0)
    assert not off.due(T0 + 10_000 * NS)


def test_config_is_strict_and_limits_each_kind_to_actions_that_make_sense():
    cfg = ReconcileConfig.from_dict({"policy": {"position_drift": "log"}})
    assert cfg.policy[Kind.POSITION_DRIFT] == "log"
    assert cfg.policy[Kind.UNKNOWN_ORDER] == "adopt" and cfg.policy[Kind.POSITION_LIMIT] == "kill"
    for bad, message in (
        ({"intervall_s": 3}, "unknown keys"),
        ({"policy": {"drift": "log"}}, "unknown kind"),
        ({"policy": {"position_limit": "adopt"}}, "not allowed"),
        ({"policy": {"order_state": "adopt"}}, "not allowed"),
        ({"policy": {"position_drift": "ignore"}}, "not allowed"),
        ({"confirmations": 0}, "confirmations"),
        ({"position_tolerance": 0.1}, "decimal string"),
        ({"position_tolerance": "-1"}, "nonnegative"),
        ({"timeout_s": 0}, "timeout_s"),
        ({"interval_s": "30"}, "number"),
    ):
        with pytest.raises(ValueError, match=message):
            ReconcileConfig.from_dict(bad)


# -- policy applied by the runtime ---------------------------------------------------------


def test_runtime_adopts_a_venue_order_and_closes_a_local_one_the_venue_lost():
    rt = make_runtime()
    cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(100), "gtc")
    ack(rt, cid)
    rt.clock.advance_to(T0 + 10 * NS)
    hand = venue_order(HL, "", "V77", side=Side.SELL, quantity="2", price="120")
    out = rt.reconcile("hl", [hand], [])
    assert {m.kind for m in out.mismatches} == {Kind.UNKNOWN_ORDER, Kind.MISSING_ORDER}
    assert rt.oms.get(cid).state is S.CANCELED  # the venue does not have it
    adopted = rt.oms.get("EXT-V77")
    assert adopted.external and adopted.is_open and adopted.venue_order_id == "V77"
    assert rt.cache.order("EXT-V77").state is S.ACCEPTED  # the bus carried it to the cache
    # the adopted order is now part of the shared state: a second pass agrees with the venue
    assert rt.reconcile("hl", [hand], []).clean


def test_runtime_reconciles_orders_restored_from_the_order_journal(tmp_path):
    def request(cid: str) -> OrderRequest:
        return OrderRequest(cid, HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")

    def event(cid: str, state: S) -> OrderEvent:
        return venue_order(HL, cid, f"V-{cid}", state=state, quantity="0.1", price="90")

    def execution(cid: str, trade_id: str) -> FillEvent:
        return FillEvent(
            ts_event=T0, ts_init=T0, client_order_id=cid, instrument=HL, side=Side.BUY,
            price=D(90), quantity=D("0.1"), trade_id=trade_id,
        )  # fmt: skip

    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path)
    for cid in ("OLD-1", "OLD-2", "OLD-3"):
        journal.submit(request(cid), T0)
    journal.sent("OLD-1")  # acknowledged, still working when the last run ended
    journal.record(event("OLD-1", S.ACCEPTED))
    journal.lost("OLD-2", "TransportError: timed out")  # nobody knows
    journal.sent("OLD-3")  # filled and finished
    journal.record(event("OLD-3", S.ACCEPTED))
    journal.record(execution("OLD-3", "t3"))
    journal.record(event("OLD-3", S.FILLED))
    journal.close()

    venue = BrokerVenue(None, name="hl")
    rt = Runtime(
        rules={"*": RULES},
        venue=venue,
        initial_cash=D(10_000),
        reconcile=ReconcileConfig.from_dict({"confirmations": 1, "missing_grace_s": 0}),
    )
    rt.start(T0)
    assert rt.attach_journal(OrderJournal.load(path), venue) == ("OLD-2",)
    assert [(o.client_order_id, o.state, o.strategy_id) for o in rt.oms.open_orders()] == [
        ("OLD-1", S.ACCEPTED, "recovered"),
        ("OLD-2", S.SUBMITTED, "recovered"),
    ]
    assert rt.oms.find("OLD-3").filled == D("0.1")  # type: ignore[union-attr]
    assert venue.unknown_outcome == {"OLD-2"}
    rt.clock.advance_to(T0 + NS)
    out = rt.reconcile("hl", [], [], pending=venue.unknown_outcome)
    # the acknowledged order is gone from the venue; the unresolved one may still arrive
    assert [(m.kind, m.client_order_id) for m in out.mismatches] == [(Kind.MISSING_ORDER, "OLD-1")]
    assert out.unresolved == ("OLD-2",) and not out.clean
    assert rt.oms.get("OLD-1").state is S.CANCELED and rt.oms.get("OLD-2").is_open
    rt._on_venue_event(execution("OLD-1", "t1"))  # a fill trailing the cancel: booked once
    rt._on_venue_event(execution("OLD-1", "t1"))
    rt._on_venue_event(execution("OLD-3", "t3"))  # booked by the last run: ignored
    assert rt.accounting.quantity(HL) == D("0.1")
    assert rt.oms.get("OLD-1").filled == D("0.1")


def test_runtime_ends_a_hold_only_on_two_snapshots_that_list_the_instrument(tmp_path):
    eth = "HYPERLIQUID:ETH"
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path, keep_finished=1)
    for n in (1, 2, 3):
        cid = f"VQX-{n:08d}"
        journal.submit(OrderRequest(cid, HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"), T0)
        journal.sent(cid)
        journal.record(venue_order(HL, cid, f"V-{n}", state=S.CANCELED, quantity="0.1"))
    journal.hold(HL, "execution report without a trade id", "VQX-00000003", T0)
    journal.close()

    venue = BrokerVenue(None, name="hl")
    rt = Runtime(
        rules={"*": RULES},
        venue=venue,
        initial_cash=D(10_000),
        order_prefix="VQX",
        reconcile=ReconcileConfig.from_dict(
            {"confirmations": 1, "missing_grace_s": 0, "policy": {"position_drift": "log"}}
        ),
    )
    rt.start(T0)
    back = OrderJournal.load(path)
    assert rt.attach_journal(back, venue) == ()
    back.start()
    assert rt.oms.new_id() == "VQX-00000004"  # 1 and 2 were trimmed, 3 is still journaled
    assert list(venue.holds) == [HL]
    rec = rt.reconciler
    assert rec is not None

    def check(positions, pending=()) -> tuple[str, ...]:
        rec.begin()
        return rt.reconcile("hl", [], positions, pending=pending).held

    flat = [venue_position(HL, "0")]  # listed, and equal to the (flat) ledger
    # nothing that proves the ledger (no positions, an empty list, one without the instrument)
    # breaks a run of agreeing snapshots: the next agreeing one is a first again
    for gap in (None, [], [venue_position(eth, "0")]):
        assert check(flat) == (HL,) and rec.due(rt.clock.now_ns)  # a second look is asked for
        assert check(gap) == (HL,) and not rec.due(rt.clock.now_ns)
    assert check(flat) == (HL,) and rec.due(rt.clock.now_ns)
    assert check([venue_position(HL, "0.3")]) == (HL,)  # drift, logged: the count restarts
    assert check(flat) == (HL,)
    assert check(flat, pending={"VQX-00000003"}) == (HL,)  # a send on it may still land
    assert check(flat) == (HL,)
    assert check(flat) == () and venue.holds == {}
    assert rt.reconcile("hl", [], flat).clean
    back.close()
    assert OrderJournal.load(path).holds() == {}


def test_runtime_adopts_the_venue_position_by_booking_the_difference():
    rt = make_runtime(reconcile={"policy": {"position_drift": "adopt"}})
    out = rt.reconcile("hl", [], [venue_position(HL, "2", "101")])
    assert [m.kind for m in out.mismatches] == [Kind.POSITION_DRIFT]
    assert not rt.risk.killed
    assert rt.accounting.quantity(HL) == D(2)
    (position,) = rt.accounting.positions()
    assert position.average_price == D(101)
    assert rt.reconcile("hl", [], [venue_position(HL, "2", "101")]).clean
    flat = rt.reconcile("hl", [], [])  # the venue closed it by hand
    assert flat.mismatches and rt.accounting.quantity(HL) == D(0)


def test_runtime_kill_policy_arms_the_kill_switch_and_cancels_open_orders():
    rt = make_runtime(reconcile={"policy": {"position_drift": "kill"}})
    cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(100), "gtc")
    ack(rt, cid)
    rt.reconcile("hl", [venue_order(HL, cid, "V1")], [venue_position(HL, "3")])
    assert rt.risk.killed and rt.kill_code == "reconcile"
    assert (
        "reconciliation: HYPERLIQUID:BTC: hl position 3, ledger position 0" in rt.risk.kill_reason
    )
    assert rt.venue.canceled == [cid]
    assert rt.accounting.quantity(HL) == D(0)  # the ledger was not touched
    assert not rt.cache.fills()  # no synthetic fill was booked either


def test_runtime_log_policy_only_reports():
    rt = make_runtime(reconcile={"policy": {"position_drift": "log", "unknown_order": "log"}})
    seen: list[LogEvent] = []
    rt.bus.subscribe(LogEvent, seen.append)
    rt.reconcile("hl", [venue_order(HL, "", "V5")], [venue_position(HL, "1")])
    assert not rt.risk.killed and rt.accounting.quantity(HL) == D(0) and not rt.oms.orders()
    messages = [e.message for e in seen if e.source == "reconcile"]
    assert len(messages) == 2 and all("(policy: log)" in m for m in messages)


def test_runtime_position_limit_breach_seen_at_the_venue_arms_the_switch():
    rt = make_runtime(reconcile={"policy": {"position_drift": "log"}}, risk={"max_position": "1"})
    rt.reconcile("hl", [], [venue_position(HL, "2")])
    assert rt.risk.killed and rt.kill_code == "position_limit"
    assert "exceeds the limit 1" in rt.risk.kill_reason


def test_reconciling_one_venue_leaves_the_other_venues_alone():
    rt = make_runtime()
    rt.accounting.apply_fill(
        FillEvent(
            ts_event=T0,
            ts_init=T0,
            client_order_id="x",
            instrument=BN,
            side=Side.BUY,
            price=D(100),
            quantity=D(1),
        )
    )
    only_hl = lambda instrument: instrument.startswith("HYPERLIQUID:")  # noqa: E731
    out = rt.reconcile("hl", [], [], scope=only_hl)
    assert out.clean  # the Binance position is not Hyperliquid's business


def test_reconcile_needs_to_be_configured():
    rt = Runtime(rules={"*": RULES}, venue=StubVenue())
    with pytest.raises(RuntimeError, match="not configured"):
        rt.reconcile("hl", [], [])


# -- the node's passes -----------------------------------------------------------------------


def test_node_reconciles_periodically_and_a_drift_kills_the_node(tmp_path):
    broker = FakeBroker()
    feed = FakeFeed([quote(), 0.05, lambda: broker.set_position(HL, "3"), 1.0])
    node = TradingNode(
        node_config(reconcile={"interval_s": 0.05, "confirmations": 1}),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed, **{"fake-broker": broker}),
    )
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert result.killed and result.kill_code == "reconcile"
    assert "cancel_all" in broker.calls  # the kill switch cancelled at the broker
    assert broker.snapshots >= 2  # open orders were read on every pass
    state = read_state(tmp_path / "vietquant-killswitch.json")
    assert state is not None and state.armed and state.code == "reconcile"
    assert any(log.source == "reconcile" and log.level == "error" for log in result.logs)


def test_node_reconciles_when_a_feed_reconnects(tmp_path):
    broker = FakeBroker()
    feed = FakeFeed([quote(), 0.1, reconnect_marker(), 0.3])
    node = TradingNode(
        node_config(reconcile={"interval_s": 0}),  # no periodic pass: only the reconnect
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed, **{"fake-broker": broker}),
    )
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert broker.snapshots == 1 and not result.killed


def test_node_without_a_reconnect_pass_does_not_read_the_snapshot(tmp_path):
    broker = FakeBroker()
    feed = FakeFeed([quote(), 0.1, reconnect_marker(), 0.1])
    node = TradingNode(
        node_config(reconcile={"interval_s": 0, "on_reconnect": False}),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed, **{"fake-broker": broker}),
    )
    asyncio.run(node.run_live(install_signal_handlers=False))
    assert broker.snapshots == 0


def test_node_reconcile_now_adopts_an_order_and_survives_an_unreadable_snapshot(tmp_path):
    broker = FakeBroker()
    broker.resting["HAND-1"] = venue_order(HL, "", "V50", quantity="2", price="95")
    feed = FakeFeed([quote(), 30.0])
    node = TradingNode(
        node_config(reconcile={"interval_s": 0, "confirmations": 1}),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed, **{"fake-broker": broker}),
    )

    async def scenario():
        (outcome,) = await node.reconcile_now()
        assert [m.kind for m in outcome.mismatches] == [Kind.UNKNOWN_ORDER]
        assert node.runtime.oms.get("EXT-V50").external
        broker.fail_positions = True
        (failed,) = await node.reconcile_now()  # logged, not fatal, and never clean
        assert failed.failed == "AdapterError: HTTP 503" and not failed.clean
        assert not (failed.checked_orders or failed.checked_positions or failed.mismatches)
        assert not node.runtime.risk.killed

    result = asyncio.run(drive(node, scenario))
    assert any(
        "snapshot from fake-broker failed: AdapterError: HTTP 503" in e.message for e in result.logs
    )


def test_reconcile_section_needs_a_broker_venue():
    config = {
        "mode": "paper",
        "feeds": [{"provider": "fake-feed", "symbols": ["BTC"]}],
        "reconcile": {"interval_s": 10},
    }
    with pytest.raises(NodeConfigError, match="needs venue.type"):
        TradingNode(config, rules={"*": RULES})
    TradingNode({**config, "reconcile": {"enabled": False}}, rules={"*": RULES})
    with pytest.raises(NodeConfigError, match="unknown keys"):
        TradingNode({**config, "reconcile": {"nope": 1}}, rules={"*": RULES})


def test_a_paper_node_reconciles_only_when_asked(tmp_path):
    base = node_config(mode="paper")
    assert TradingNode(base, base_dir=tmp_path, rules={"*": RULES}).runtime.reconciler is None
    asked = TradingNode(
        {**base, "reconcile": {"interval_s": 5}}, base_dir=tmp_path, rules={"*": RULES}
    )
    assert asked.runtime.reconciler is not None
    testnet = TradingNode(node_config(), base_dir=tmp_path, rules={"*": RULES})
    assert testnet.runtime.reconciler is not None
    off = TradingNode(
        node_config(reconcile={"enabled": False}), base_dir=tmp_path, rules={"*": RULES}
    )
    assert off.runtime.reconciler is None
