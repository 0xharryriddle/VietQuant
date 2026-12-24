"""A venue fed both quotes and depth keeps one book: the newer view holds the touch.

The paper session of 2026-12-11 (Hyperliquid best bid/offer every block, l2 depth about every
0.5 s) filled about 40 % of its post-only quotes as taker, every one of them at a price better
than the latest quote: the post-only check read the quote, matching read the older depth.
"""

from __future__ import annotations

from test_runtime_risk import A, D, S, build, quote, send

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side
from vietquant.runtime.events import BookLevel, BookSnapshot

POST_ONLY = OrderSpec(post_only=True)


def depth(t: int, bid: str, ask: str, size: int = 1000) -> BookSnapshot:
    return BookSnapshot(
        ts_event=t,
        ts_init=t,
        instrument=A,
        bids=(BookLevel(price=D(bid), size=D(size)),),
        asks=(BookLevel(price=D(ask), size=D(size)), BookLevel(price=D("10.3"), size=D(size))),
    )


def post_only(rt, side: Side, price: str) -> str:
    return rt.submit_order("probe", A, side, D(10), "limit", D(price), "gtc", spec=POST_ONLY)


def test_a_post_only_buy_at_a_depth_ask_the_newer_quote_removed_rests_as_a_maker() -> None:
    rt, probe = build()
    rt.process([depth(1, bid="9.9", ask="10.0"), quote(2, bid="9.9", ask="10.1")])
    cid = post_only(rt, Side.BUY, "10.0")  # the 10.0 ask is gone: the order is the new best bid
    assert probe.fills == []
    assert probe.last(cid).state is S.ACCEPTED


def test_a_market_order_takes_the_quoted_touch_not_a_stale_depth_level() -> None:
    rt, probe = build()
    rt.process([depth(1, bid="9.9", ask="10.0"), quote(2, bid="9.9", ask="10.1", size=5)])
    send(rt, Side.BUY, 8, "market", None)
    # the quote holds the touch with its own size; the depth behind it is still walked
    assert [(f.price, f.quantity) for f in probe.fills] == [(D("10.1"), D(5)), (D("10.3"), D(3))]


def test_a_depth_update_older_than_the_last_quote_does_not_bring_back_the_old_touch() -> None:
    rt, probe = build()
    rt.process([quote(5, bid="9.9", ask="10.1"), depth(3, bid="9.9", ask="10.0")])
    cid = post_only(rt, Side.BUY, "10.0")
    assert probe.fills == [] and probe.last(cid).state is S.ACCEPTED


def test_a_newer_depth_update_moves_the_touch() -> None:
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10.1"), depth(2, bid="9.9", ask="10.0")])
    cid = post_only(rt, Side.BUY, "10.0")
    assert probe.last(cid).state is S.REJECTED
    assert "post-only" in probe.last(cid).reason


def test_a_post_only_order_that_crosses_the_quote_is_refused() -> None:
    rt, probe = build()
    rt.process([depth(1, bid="9.9", ask="10.1"), quote(2, bid="9.9", ask="10.0")])
    cid = post_only(rt, Side.BUY, "10.0")
    assert probe.fills == []
    assert probe.last(cid).state is S.REJECTED


def test_a_resting_post_only_order_fills_as_a_maker_when_the_market_reaches_it() -> None:
    rt, probe = build()
    rt.process([depth(1, bid="9.9", ask="10.1"), quote(2, bid="9.9", ask="10.1")])
    cid = post_only(rt, Side.SELL, "10.05")
    assert probe.last(cid).state is S.ACCEPTED and probe.fills == []
    rt.process([quote(3, bid="10.05", ask="10.1")])
    assert [(f.price, f.liquidity) for f in probe.fills] == [(D("10.05"), "maker")]


def test_crossing_post_only_quotes_are_their_own_answer_not_venue_failures() -> None:
    from test_runtime_risk import Probe, rules

    from vietquant.runtime.events import WOULD_TAKE
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.killswitch import KillConfig
    from vietquant.runtime.venues.sim import SimulatedVenue

    market = rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(lambda _i: market),
        initial_cash=D(1_000_000),
        killswitch=KillConfig(reject_rate=0.5, reject_min_orders=4),
    )
    probe = Probe()
    rt.add_strategy(probe)
    rt.start(0)
    rt.process([quote(1, bid="9.9", ask="10.0")])
    cids = [post_only(rt, Side.BUY, "10.0") for _ in range(5)]  # each would take the 10.0 ask
    assert [(probe.last(c).state, probe.last(c).reason_code) for c in cids] == [
        (S.REJECTED, WOULD_TAKE)
    ] * 5
    assert not rt.risk.killed  # 5 of 5 refused, none of them a venue failure
