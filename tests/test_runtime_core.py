"""Bus dispatch order, clocks and timers, and the latest-state cache."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal

import pytest

from vietquant.core.domain import Side
from vietquant.runtime.bus import AsyncBridge, Bus
from vietquant.runtime.cache import Cache
from vietquant.runtime.clock import LiveClock, SimClock
from vietquant.runtime.events import (
    BarEvent,
    BookDelta,
    BookLevel,
    BookSnapshot,
    Event,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TimerEvent,
    TradeTick,
)

D = Decimal


def trade(ts: int, instrument: str = "X:A", price: str = "10") -> TradeTick:
    return TradeTick(ts_event=ts, ts_init=ts, instrument=instrument, price=D(price), size=D(1))


def quote(ts: int, bid: str, ask: str, instrument: str = "X:A") -> QuoteTick:
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(5),
        ask=D(ask),
        ask_size=D(7),
    )


# -- bus -----------------------------------------------------------------------------------


def test_bus_dispatch_order_is_priority_then_subscription_order_across_routes():
    bus = Bus()
    calls: list[str] = []
    bus.subscribe(TradeTick, lambda e: calls.append("type-1"))
    bus.subscribe(TradeTick, lambda e: calls.append("instrument"), instrument="X:A")
    bus.subscribe(Event, lambda e: calls.append("wildcard"))
    bus.subscribe(TradeTick, lambda e: calls.append("early"), priority=-5)
    bus.subscribe(TradeTick, lambda e: calls.append("other-instrument"), instrument="X:B")
    bus.publish(trade(1))
    assert calls == ["early", "type-1", "instrument", "wildcard"]
    calls.clear()
    bus.publish(quote(2, "9", "10"))  # only the wildcard hears quotes
    assert calls == ["wildcard"]


def test_bus_reentrant_publish_is_queued_after_current_event_reaches_all_handlers():
    bus = Bus()
    seen: list[str] = []

    def first(event: Event) -> None:
        seen.append(f"first:{event.kind}")
        if event.kind == "trade":
            bus.publish(quote(2, "9", "10"))

    bus.subscribe((TradeTick, QuoteTick), first, priority=0)
    bus.subscribe((TradeTick, QuoteTick), lambda e: seen.append(f"second:{e.kind}"), priority=1)
    bus.publish(trade(1))
    assert seen == ["first:trade", "second:trade", "first:quote", "second:quote"]


def test_bus_unsubscribe_and_error_policy():
    bus = Bus()
    seen: list[int] = []
    sub = bus.subscribe(TradeTick, lambda e: seen.append(1))
    bus.publish(trade(1))
    bus.unsubscribe(sub)
    bus.publish(trade(2))
    assert seen == [1]

    boom = Bus()
    boom.subscribe(TradeTick, lambda e: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        boom.publish(trade(1))
    boom.publish(quote(1, "1", "2"))  # the bus is usable again after a failed dispatch

    errors: list[Exception] = []
    soft = Bus(on_error=lambda exc, sub, event: errors.append(exc))
    reached: list[str] = []
    soft.subscribe(TradeTick, lambda e: 1 / 0)
    soft.subscribe(TradeTick, lambda e: reached.append("after"))
    soft.publish(trade(1))
    assert reached == ["after"] and isinstance(errors[0], ZeroDivisionError)
    with pytest.raises(TypeError):
        soft.subscribe(int, lambda e: None)  # type: ignore[arg-type]


def test_async_bridge_pump_queue_and_threadsafe_publish():
    async def scenario() -> list[str]:
        bus = Bus()
        bridge = AsyncBridge(bus)
        queue = bridge.listen(TradeTick, maxsize=2)

        async def source():
            for ts in (1, 2, 3):
                yield trade(ts)

        assert await bridge.pump(source()) == 3
        assert queue.dropped == 1  # bounded queue drops the oldest, and says so
        got = [queue.get_nowait().ts_init, queue.get_nowait().ts_init]
        loop = asyncio.get_running_loop()
        threaded = AsyncBridge(bus, loop)
        await loop.run_in_executor(None, threaded.publish_threadsafe, trade(9))
        await asyncio.sleep(0.01)
        return [str(t) for t in got] + [str(queue.get_nowait().ts_init)]

    assert asyncio.run(scenario()) == ["2", "3", "9"]


# -- clocks --------------------------------------------------------------------------------


def test_sim_clock_fires_timers_in_time_order_with_their_own_timestamps():
    clock = SimClock(100)
    fired: list[tuple[str, int, int]] = []

    def cb(event: TimerEvent) -> None:
        fired.append((event.name, event.ts_init, clock.now_ns))

    clock.set_timer("fast", 10, cb)  # fires at 110, 120, ...
    clock.set_alarm("once", 125, cb)
    clock.set_timer("slow", 25, cb, start_ns=100, stop_ns=150)
    clock.advance_to(130)
    assert fired == [
        ("slow", 100, 100),
        ("fast", 110, 110),
        ("fast", 120, 120),
        ("once", 125, 125),
        ("slow", 125, 125),
        ("fast", 130, 130),
    ]
    assert clock.now_ns == 130
    fired.clear()
    clock.advance_to(200)
    assert [f for f in fired if f[0] == "slow"] == [("slow", 150, 150)]  # stop_ns inclusive
    assert "slow" not in clock.timer_names and "once" not in clock.timer_names
    assert clock.cancel_timer("fast") and not clock.cancel_timer("fast")
    with pytest.raises(ValueError, match="backwards"):
        clock.advance_to(5)
    with pytest.raises(ValueError, match="interval"):
        clock.set_timer("bad", 0, cb)


def test_sim_clock_is_deterministic_and_timers_may_rearm_themselves():
    def run() -> list[tuple[str, int]]:
        clock = SimClock(0)
        out: list[tuple[str, int]] = []

        def tick(event: TimerEvent) -> None:
            out.append((event.name, event.ts_init))
            if event.name == "chain" and event.ts_init < 50:
                clock.set_alarm("chain", event.ts_init + 20, tick)

        clock.set_alarm("chain", 5, tick)
        clock.set_timer("beat", 15, tick)
        clock.advance_to(60)
        return out

    first = run()
    assert first == run()
    assert [t for n, t in first if n == "chain"] == [5, 25, 45]


def test_live_clock_runs_timers_on_the_loop_and_never_goes_backwards():
    clock = LiveClock()
    a = clock.now_ns
    assert clock.now_ns >= a and abs(clock.now_ns - time.time_ns()) < 5_000_000_000

    async def scenario() -> list[str]:
        fired: list[str] = []
        clock.attach()
        clock.set_timer("beat", 5_000_000, lambda e: fired.append(e.name), stop_ns=None)
        clock.set_alarm("once", clock.now_ns + 2_000_000, lambda e: fired.append(e.name))
        await asyncio.sleep(0.05)
        assert clock.cancel_timer("beat")
        count = fired.count("beat")
        await asyncio.sleep(0.02)
        assert fired.count("beat") == count  # cancelled timers stay quiet
        return fired

    fired = asyncio.run(scenario())
    assert fired[0] == "once" and fired.count("beat") >= 3


def test_wall_clock_stamps_hold_when_the_system_clock_steps_back(monkeypatch):
    # NTP corrected the clock by ~140 ms during a 6-hour recording; raw stamps went backwards
    # and replay refused the files.  Receive stamps of the adapters must stay ordered.
    from vietquant.adapters import _crypto, _global
    from vietquant.runtime import clock as clock_mod

    base = 1_796_730_477_462_418_000
    monkeypatch.setattr(clock_mod, "_wall_last", 0)  # restored after the test
    readings = iter([base, base + 1_000, base - 140_000_000, base - 139_000_000, base + 2_000])
    monkeypatch.setattr(clock_mod.time, "time_ns", lambda: next(readings))
    stamps = [_crypto.now_ns(), _global.now_ns(), _crypto.now_ns(), _crypto.now_ns()]
    stamps.append(clock_mod.wall_ns())
    assert stamps == [base, base + 1_000, base + 1_000, base + 1_000, base + 2_000]


def test_live_clock_timers_set_before_a_loop_exists_start_on_attach():
    clock = LiveClock()
    fired: list[str] = []
    clock.set_alarm("early", clock.now_ns + 1_000_000, lambda e: fired.append(e.name))

    async def scenario() -> None:
        clock.attach()
        await asyncio.sleep(0.03)

    asyncio.run(scenario())
    assert fired == ["early"]


# -- cache ---------------------------------------------------------------------------------


def test_cache_tracks_latest_state_and_rebuilds_the_book_from_deltas():
    cache = Cache(bar_history=3)
    assert cache.price("X:A") is None and cache.mid("X:A") is None
    cache.update(quote(1, "9", "11"))
    assert cache.mid("X:A") == D(10) and cache.price("X:A") == D(10)
    cache.update(trade(2, price="10.5"))
    assert cache.price("X:A") == D("10.5")
    for ts in range(3, 8):
        cache.update(
            BarEvent(
                ts_event=ts,
                ts_init=ts,
                instrument="X:A",
                interval="1m",
                open=D(1),
                high=D(2),
                low=D(1),
                close=D(ts),
                volume=D(1),
            )
        )
    assert [b.ts_init for b in cache.bars("X:A", "1m")] == [5, 6, 7]  # bounded history
    assert cache.bar("X:A").close == D(7) and cache.price("X:A") == D(7)  # newer than the trade

    cache.update(
        BookSnapshot(
            ts_event=8,
            ts_init=8,
            instrument="X:B",
            bids=(BookLevel(price=D(9), size=D(2)), BookLevel(price=D(8), size=D(3))),
            asks=(BookLevel(price=D(11), size=D(4)),),
        )
    )
    cache.update(
        BookDelta(ts_event=9, ts_init=9, instrument="X:B", side=Side.BUY, price=D(9), size=D(0))
    )
    cache.update(
        BookDelta(ts_event=9, ts_init=9, instrument="X:B", side=Side.SELL, price=D(10), size=D(1))
    )
    book = cache.book("X:B")
    assert book.best_bid().price == D(8) and book.best_ask().price == D(10)
    assert cache.mid("X:B") == D(9)
    assert [lv.price for lv in book.levels(Side.SELL)] == [D(10), D(11)]


def test_cache_orders_status_and_log_passthrough():
    cache = Cache()
    base = dict(
        ts_event=1,
        ts_init=1,
        client_order_id="C1",
        instrument="X:A",
        side=Side.BUY,
        quantity=D(1),
        order_type="limit",
    )
    cache.update(OrderEvent(state=OrderState.SUBMITTED, **base))
    cache.update(OrderEvent(state=OrderState.CANCELED, **{**base, "ts_init": 2}))
    cache.update(OrderEvent(state=OrderState.ACCEPTED, **{**base, "client_order_id": "C2"}))
    assert cache.order("C1").state is OrderState.CANCELED
    assert [o.client_order_id for o in cache.orders(open_only=True)] == ["C2"]
    cache.update(LogEvent(ts_event=3, ts_init=3, level="info", message="x"))  # ignored
    cache.update(
        StatusEvent(
            ts_event=4,
            ts_init=4,
            instrument="X:A",
            status="trading",  # type: ignore[arg-type]
            reference=D(10),
        )
    )
    assert cache.reference_price("X:A") == D(10) and cache.last_ts_init == 4
