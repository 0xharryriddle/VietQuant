"""Audit regressions of the simulated venue's tick path: an amendment to a marketable price takes
liquidity at the book, and a trade print never fills a market order against a quoted book."""

from __future__ import annotations

from test_runtime_risk import A, D, S, build, quote, send

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side
from vietquant.runtime.events import TradeTick


def print_(t: int, price: str, size: int = 1) -> TradeTick:
    return TradeTick(ts_event=t, ts_init=t, instrument=A, price=D(price), size=D(size))


def test_amending_a_resting_buy_through_the_ask_takes_the_ask_now() -> None:
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10", size=1000)])
    cid = send(rt, Side.BUY, 100, price="9.5")  # rests below the touch
    assert probe.last(cid).state is S.ACCEPTED and probe.fills == []
    assert rt.modify_order(cid, price=D("10.2"))
    # marketable on amendment: a taker fill at the ask (price improvement), not a later maker
    # fill at the 10.2 limit once the next quote arrives
    (fill,) = probe.fills
    assert (fill.price, fill.quantity, fill.liquidity) == (D("10"), D(100), "taker")
    assert probe.last(cid).state is S.FILLED
    rt.process([quote(2, bid="9.9", ask="10", size=1000)])
    assert len(probe.fills) == 1


def test_amending_a_resting_sell_through_the_bid_takes_only_the_displayed_size() -> None:
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10", size=60)])
    cid = send(rt, Side.SELL, 100, price="10.5")
    assert rt.modify_order(cid, price=D("9.8"))
    assert [(f.price, f.quantity, f.liquidity) for f in probe.fills] == [(D("9.9"), D(60), "taker")]
    assert probe.last(cid).state is S.PARTIALLY_FILLED


def test_amending_a_post_only_order_through_the_touch_is_refused() -> None:
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10", size=1000)])
    cid = rt.submit_order(
        "probe", A, Side.BUY, D(10), "limit", D("9.5"), "gtc", spec=OrderSpec(post_only=True)
    )
    assert probe.last(cid).state is S.ACCEPTED
    rt.modify_order(cid, price=D("10"))
    assert probe.fills == []
    assert probe.last(cid).state is S.ACCEPTED
    assert any("post-only" in log.message for log in probe.logs)


def test_a_print_does_not_fill_the_rest_of_a_market_order_below_the_ask() -> None:
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10", size=50)])
    cid = send(rt, Side.BUY, 100, "market", None)
    assert [(f.price, f.quantity) for f in probe.fills] == [(D(10), D(50))]  # top size only
    rt.process([print_(2, "9.9")])  # a sell at the bid says nothing about the ask
    assert [(f.price, f.quantity) for f in probe.fills] == [(D(10), D(50))]
    rt.process([quote(3, bid="9.9", ask="10.1", size=80)])  # the next update serves the rest
    assert [(f.price, f.quantity) for f in probe.fills][-1] == (D("10.1"), D(50))
    assert probe.last(cid).state is S.FILLED


def test_a_market_order_without_a_quote_still_fills_at_the_first_print() -> None:
    rt, probe = build()
    cid = send(rt, Side.BUY, 10, "market", None)
    assert probe.fills == []
    rt.process([print_(5, "10.3")])
    assert [(f.price, f.quantity) for f in probe.fills] == [(D("10.3"), D(10))]
    assert probe.last(cid).state is S.FILLED
