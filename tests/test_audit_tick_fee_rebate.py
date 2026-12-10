"""Audit regression: a maker rebate (negative ``maker_bps``) is paid, not floored by the minimum
commission, and a positive rate keeps the floor."""

from __future__ import annotations

from decimal import Decimal

from test_runtime_risk import A, D, S, build, quote, rules, send

from vietquant.core.domain import Side
from vietquant.markets.base import FeeSchedule
from vietquant.runtime.events import TradeTick


def test_a_negative_maker_rate_is_a_rebate_whatever_the_minimum() -> None:
    fees = FeeSchedule(commission_bps=Decimal(5), min_commission=Decimal(1), maker_bps=Decimal(-2))
    # notional 100 * 10 = 1000: a 2 bp rebate is 0.2 received, not floored to 0 or charged 1
    assert fees.fee(Side.BUY, Decimal(100), Decimal(10), Decimal(1), maker=True) == Decimal("-0.2")
    assert FeeSchedule(maker_bps=Decimal(-2)).fee(
        Side.SELL, Decimal(100), Decimal(10), Decimal(1), maker=True
    ) == Decimal("-0.2")
    # taker and positive maker rates keep the minimum
    assert fees.fee(Side.BUY, Decimal(100), Decimal(10), Decimal(1)) == Decimal(1)
    positive = FeeSchedule(commission_bps=Decimal(5), min_commission=Decimal(1))
    assert positive.fee(Side.BUY, Decimal(100), Decimal(10), Decimal(1), maker=True) == Decimal(1)


def test_a_simulated_maker_fill_receives_the_rebate() -> None:
    fees = FeeSchedule(commission_bps=Decimal(5), maker_bps=Decimal(-2))
    rt, probe = build(market=rules(fees=fees), cash="10000")
    rt.process([quote(1, bid="9.9", ask="10", size=0)])
    cid = send(rt, Side.BUY, 100, price="9.9")  # rests at the bid
    rt.process([TradeTick(ts_event=2, ts_init=2, instrument=A, price=D("9.8"), size=D(1))])
    assert probe.last(cid).state is S.FILLED
    (fill,) = probe.fills
    assert fill.liquidity == "maker" and fill.price == D("9.9")
    assert fill.fee == D("-0.198")  # 990 * -2 bp
    assert rt.accounting.cash == D(10000) - D(990) + D("0.198")
