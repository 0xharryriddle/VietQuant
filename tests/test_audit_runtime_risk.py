"""Audit regressions: the daily-loss baseline and exposure-reducing orders past a limit."""

from __future__ import annotations

from decimal import Decimal

from test_runtime_risk import A, D, S, build, quote, rejected, send, ts

from vietquant.core.domain import Side
from vietquant.runtime.events import TradeTick
from vietquant.runtime.risk import RiskConfig


def tick(t: int, price: str) -> TradeTick:
    return TradeTick(ts_event=t, ts_init=t, instrument=A, price=D(price), size=D(1))


def test_overnight_gap_counts_toward_the_new_days_loss() -> None:
    rt, probe = build(risk={"daily_loss_limit": 500}, cash="10000", start=ts(3))
    rt.process([quote(ts(3))])
    assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED  # 1000 at 10
    rt.process([tick(ts(3, 15), "9")])  # Monday close: equity 9900
    assert rt.risk.daily_pnl() == D(-100) and not rt.risk.killed
    rt.process([tick(ts(4, 9), "3")])  # Tuesday's first print gaps down: -600 since Monday's close
    assert rt.risk.killed, rt.risk.daily_pnl()
    assert rt.risk.daily_pnl() == D(-600)


def test_a_flat_new_day_starts_from_the_previous_close() -> None:
    rt, probe = build(
        risk={"daily_loss_limit": 500, "auto_kill_on_daily_loss": False}, cash="10000", start=ts(3)
    )
    rt.process([quote(ts(3))])
    send(rt, Side.BUY, 100, "market", None)
    rt.process([tick(ts(3, 13), "4")])  # Monday: -600, over the limit
    rejected(probe, send(rt, Side.BUY, 1, price="9"), "daily loss limit 500 reached")
    rt.process([tick(ts(4), "4")])  # Tuesday opens where Monday closed: a fresh window
    assert rt.risk.daily_pnl() == 0
    assert probe.last(send(rt, Side.BUY, 1, price="3")).state is not S.REJECTED


def test_orders_that_shrink_a_position_are_allowed_above_a_lowered_limit() -> None:
    rt, probe = build()
    rt.process([quote(1)])
    assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED
    rt.risk.config = RiskConfig(max_position=Decimal(50), max_position_notional=Decimal(500))
    assert probe.last(send(rt, Side.SELL, 10, price="10")).state is not S.REJECTED  # 100 -> 90
    rejected(probe, send(rt, Side.BUY, 1, price="9"), "max_position 50")  # growth still refused
    rejected(probe, send(rt, Side.SELL, 300, price="10"), "max_position 50")  # flips past it
