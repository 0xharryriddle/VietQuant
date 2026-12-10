"""Audit regressions: gross exposure, leverage and buying power count the orders still working,
so a burst of orders cannot each pass a limit that all of them together exceed."""

from __future__ import annotations

from test_runtime_risk import A, D, S, build, quote, rejected, send

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side

B = "X:B"


def states(probe, ids) -> list[S]:
    return [probe.last(c).state for c in ids]


def test_gross_exposure_limit_counts_working_orders() -> None:
    rt, probe = build(risk={"max_gross_exposure": 1_500}, cash="2000")
    rt.process([quote(1)])
    first = send(rt, Side.BUY, 100, price="9")  # rests: 900 of exposure promised
    assert probe.last(first).state is S.ACCEPTED
    rejected(probe, send(rt, Side.BUY, 100, price="9"), "max_gross_exposure")  # 900 + 900 > 1500
    assert probe.last(send(rt, Side.BUY, 60, price="9")).state is S.ACCEPTED  # 900 + 540


def test_leverage_limit_counts_working_orders_of_other_instruments() -> None:
    rt, probe = build(risk={"max_leverage": 1}, cash="2000")
    rt.process([quote(1)])
    other = rt.submit_order("probe", B, Side.BUY, D(150), "limit", D("10"), "gtc")  # 1500 pending
    assert probe.last(other).state is not S.REJECTED
    rejected(probe, send(rt, Side.BUY, 100, price="9"), "leverage")  # (1500 + 900) / 2000 > 1


def test_buying_power_counts_cash_promised_to_working_buys() -> None:
    rt, probe = build(risk={"require_buying_power": True}, cash="2000")
    rt.process([quote(1)])
    ids = [send(rt, Side.BUY, 100, price="9") for _ in range(3)]  # 900 each, 2000 of cash
    assert states(probe, ids) == [S.ACCEPTED, S.ACCEPTED, S.REJECTED]
    assert "buying power" in probe.last(ids[2]).reason


def test_reduce_only_exits_ignore_working_orders() -> None:
    rt, probe = build(risk={"max_gross_exposure": 1_500, "max_leverage": 1}, cash="2000")
    rt.process([quote(1)])
    assert probe.last(send(rt, Side.BUY, 100, "limit", "10")).state is S.FILLED  # long 100
    assert probe.last(send(rt, Side.BUY, 40, price="9")).state is S.ACCEPTED  # working, 360 more
    exit_id = rt.submit_order(
        "probe", A, Side.SELL, D(100), "limit", D("11"), "gtc", spec=OrderSpec(reduce_only=True)
    )
    assert probe.last(exit_id).state is not S.REJECTED
