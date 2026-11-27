"""Hedging legs in the OMS, the risk engine's gross view, PLO / negotiated pre-trade rules and the
simulated venue's settings."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from vietquant import markets
from vietquant.adapters.base import OrderRequest
from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side, to_ns
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.cache import Cache
from vietquant.runtime.events import FillEvent
from vietquant.runtime.oms import ExtendedOrderRequest, OmsError, OrderManager
from vietquant.runtime.risk import RiskConfig, RiskEngine
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
F = "X:F"


def futures_rules(**kw: object) -> MarketRules:
    base: dict[str, object] = {
        "id": "t.fut",
        "name": "t",
        "currency": "USD",
        "calendar": TradingCalendar("wk", UTC, ()),
        "ticks": TickLadder.flat("0.1"),
        "fees": FeeSchedule(),
    }
    return MarketRules(**{**base, **kw})  # type: ignore[arg-type]


def book(oms: str, rules: MarketRules, now: datetime | None = None, **risk: object):
    manager = OrderManager("VQ", oms=oms)
    accounting = Accounting(D(1_000_000), "USD", lambda _i: rules)
    stamp = to_ns(now or datetime(2026, 11, 11, 9, tzinfo=UTC))
    engine = RiskEngine(
        RiskConfig.from_dict(risk),
        rules_of=lambda _i: rules,
        cache=Cache(),
        accounting=accounting,
        oms=manager,
        now_ns=lambda: stamp,
    )
    return manager, accounting, engine


def trade(manager, accounting, cid, side, qty, price="100", reduce_only=False):
    spec = OrderSpec(reduce_only=True) if reduce_only else None
    order, _ = manager.create(
        instrument=F,
        side=side,
        quantity=D(qty),
        order_type="market",
        client_order_id=cid,
        spec=spec,
    )
    fill = FillEvent(
        ts_event=1,
        ts_init=1,
        client_order_id=cid,
        instrument=F,
        side=side,
        price=D(price),
        quantity=D(qty),
        trade_id=f"T-{cid}",
    )
    manager.on_fill(fill)
    accounting.apply_fill(fill)
    return order


def test_order_manager_hedging_legs() -> None:
    manager, accounting, _ = book("hedging", futures_rules())
    trade(manager, accounting, "a", Side.BUY, 3)
    trade(manager, accounting, "b", Side.SELL, 2)  # a plain sell opens a short leg
    assert manager.legs(F) == (D(3), D(2)) and accounting.quantity(F) == D(1)
    trade(manager, accounting, "c", Side.SELL, 3, reduce_only=True)
    assert manager.legs(F) == (D(0), D(2)) and manager.hedged_instruments() == (F,)
    trade(manager, accounting, "d", Side.BUY, 2, reduce_only=True)
    assert manager.legs(F) == (D(0), D(0)) and manager.hedged_instruments() == ()
    netting = OrderManager("VQ")
    assert not netting.hedging
    with pytest.raises(OmsError, match="hedging"):
        netting.legs(F)
    with pytest.raises(ValueError, match="oms"):
        OrderManager("VQ", oms="mirror")


def request(side: Side, qty: int, *, reduce_only: bool = False, cid: str = "n") -> OrderRequest:
    spec = OrderSpec(reduce_only=True) if reduce_only else None
    if spec is None:
        return OrderRequest(cid, F, side, D(qty), "market", None, "day")
    return ExtendedOrderRequest(cid, F, side, D(qty), "market", None, "day", spec=spec)


def test_risk_counts_both_legs_under_hedging() -> None:
    rules = futures_rules()
    hedged, acct_h, risk_h = book("hedging", rules, max_position=D(5))
    net, acct_n, risk_n = book("netting", rules, max_position=D(5))
    for manager, accounting in ((hedged, acct_h), (net, acct_n)):
        trade(manager, accounting, "a", Side.BUY, 3)
        trade(manager, accounting, "b", Side.SELL, 2)
    assert risk_n.check(request(Side.BUY, 1)) is None  # net 1 + 1
    reason = risk_h.check(request(Side.BUY, 1))
    assert reason is not None and "projected position 6" in reason  # gross 3 + 2 + 1
    assert risk_h.check(request(Side.SELL, 3, reduce_only=True, cid="r")) is None


def test_hedging_plain_sell_opens_a_short_so_the_rules_must_allow_shorts() -> None:
    cash_rules = futures_rules(allow_short=False)
    _, _, risk = book("hedging", cash_rules)
    reason = risk.check(request(Side.SELL, 1))
    assert reason is not None and "opens a short leg" in reason
    assert risk.check(request(Side.SELL, 1, reduce_only=True, cid="r")) is None


ICT = ZoneInfo("Asia/Ho_Chi_Minh")


def test_plo_only_in_the_post_close_session_and_negotiated_is_not_tick_checked() -> None:
    hnx = markets.get_market("vn.hnx")
    plo = OrderRequest("p", "X:AAA", Side.BUY, D(200), "PLO", None, "day")
    _, _, morning = book(
        "netting", hnx, datetime(2026, 11, 11, 10, tzinfo=ICT), check_sessions=True
    )
    reason = morning.check(plo)
    assert reason is not None and "post-close session" in reason
    _, _, after = book(
        "netting", hnx, datetime(2026, 11, 11, 14, 50, tzinfo=ICT), check_sessions=True
    )
    assert after.check(plo) is None
    hose = markets.get_market("vn.hose")
    _, _, risk = book("netting", hose, datetime(2026, 11, 11, 10, tzinfo=ICT))
    negotiated = OrderRequest("n", "X:AAA", Side.BUY, D(20_000), "NEGOTIATED", D(10_005), "day")
    assert risk.check(negotiated) is None  # 10,005 is off the 50 VND ladder but on the 1 VND step
    on_ladder_only = OrderRequest("l", "X:AAA", Side.BUY, D(100), "limit", D(10_005), "day")
    assert "tick" in risk.check(on_ladder_only)
    assert "not supported" in risk.check(
        OrderRequest("q", "X:AAA", Side.BUY, D(200), "PLO", None, "day")
    )


def test_venue_settings_are_validated() -> None:
    rules = futures_rules()
    for bad in (-0.1, 1.1, True):
        with pytest.raises(ValueError, match="reject_prob"):
            SimulatedVenue({F: rules}.__getitem__, reject_prob=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oms"):
        SimulatedVenue({F: rules}.__getitem__, oms="mirror")
    with pytest.raises(ValueError, match="reject_seed"):
        SimulatedVenue({F: rules}.__getitem__, reject_seed=1.5)  # type: ignore[arg-type]
