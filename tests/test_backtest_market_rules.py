"""Venue rules in the bar engine: lots, ticks, bands, locks, settlement, auctions, fees, shorts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path

import pytest

from vietquant import lab, markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission, ZeroCost
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import (
    Bar,
    Instrument,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    to_ns,
)
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
)

ICT = timezone(timedelta(hours=7))
SYMBOL = "AAA"
CASH = D(1_000_000_000)
Step = Callable[[Context], object]


def vn_rules(**overrides: object) -> MarketRules:
    """A HOSE-like venue built by hand: lot 100, 7% band, T+2, no shorts, 15 bps + 10 bps tax."""
    sessions = [
        Session(Phase.OPENING_AUCTION, time(9, 0), time(9, 15)),
        Session(Phase.CONTINUOUS, time(9, 15), time(11, 30)),
        Session(Phase.BREAK, time(11, 30), time(13, 0)),
        Session(Phase.CONTINUOUS, time(13, 0), time(14, 30)),
        Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
    ]
    calendar = TradingCalendar("TEST-VN", ICT, sessions, holidays=[date(2026, 11, 16)])
    base = MarketRules(
        id="test.vn",
        name="Test VN",
        currency="VND",
        calendar=calendar,
        ticks=TickLadder(((D(0), D(10)), (D(10_000), D(50)), (D(50_000), D(100)))),
        lot_size=D(100),
        band=PriceBand(D("0.07")),
        settlement_days=2,
        sell_unsettled=False,
        allow_short=False,
        fees=FeeSchedule(commission_bps=D(15), sell_tax_bps=D(10)),
    )
    return replace(base, **overrides)


def instrument(**overrides: object) -> Instrument:
    fields: dict[str, object] = {"currency": "VND", "tick_size": D(10), "lot_size": D(1)}
    return Instrument(SYMBOL, **{**fields, **overrides})  # type: ignore[arg-type]


def daily(rows: list[tuple[int, int, int, int]], start: date = date(2026, 11, 9)) -> MarketData:
    """One bar per calendar day stamped 00:00 UTC (07:00 in Hanoi, the same date)."""
    bars = []
    for i, (o, h, low, c) in enumerate(rows):
        day = datetime.combine(start + timedelta(days=i), time(0), tzinfo=UTC)
        bars.append(Bar(SYMBOL, to_ns(day), D(o), D(h), D(low), D(c), D(1_000_000)))
    return MarketData.from_bars(bars)


def flat(price: int) -> tuple[int, int, int, int]:
    return (price, price, price, price)


class Scripted(Strategy):
    """Run ``plan[i](ctx)`` on the i-th bar."""

    name = "scripted"

    def __init__(self, plan: dict[int, Step]) -> None:
        super().__init__()
        self._plan = plan
        self._i = -1

    def on_start(self, ctx: Context) -> None:
        self._i = -1

    def on_bar(self, ctx: Context) -> None:
        self._i += 1
        step = self._plan.get(self._i)
        if step is not None:
            step(ctx)


def run(
    data: MarketData,
    plan: dict[int, Step],
    *,
    rules: MarketRules | None = None,
    inst: Instrument | None = None,
    **config: object,
) -> BacktestResult:
    mapping = {SYMBOL: rules} if rules is not None else {}
    cfg = BacktestConfig(initial_cash=CASH, base_currency="VND", markets=mapping, **config)  # type: ignore[arg-type]
    return run_backtest(data, {SYMBOL: inst or instrument()}, Scripted(plan), cfg)


def buy(qty: int, **kwargs: object) -> Step:
    return lambda ctx: ctx.order(SYMBOL, D(qty), **kwargs)  # type: ignore[arg-type]


def sell(qty: int, **kwargs: object) -> Step:
    return lambda ctx: ctx.order(SYMBOL, D(-qty), **kwargs)  # type: ignore[arg-type]


def status(result: BacktestResult, order_id: int) -> tuple[OrderStatus, str]:
    record = next(r for r in result.orders if r.order.id == order_id)
    return record.status, record.reason


# --------------------------------------------------------------------------- legacy parity

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "lab"
_LEGACY_HASHES = {
    "backtest_csv": "5f3631bd1b5d0f2c32b72e56a311ada669403a33893dde9d53bd06055b452127",
    "backtest_trend": "96c396c5b66e372c42e338b7d18abf551aac681dcddd289ae6dd8026b1b8d85d",
}


@pytest.mark.parametrize("name", sorted(_LEGACY_HASHES))
def test_runs_without_a_market_are_byte_identical_to_the_pre_market_engine(name: str) -> None:
    """Hashes were taken before the market-rule work: no market configured, nothing changes."""
    spec = json.loads((_EXAMPLES / f"{name}.json").read_text())
    result = lab.run_backtest_config(spec, base_dir=_EXAMPLES).result
    payload = json.dumps(result.to_dict(), sort_keys=True).encode()
    assert hashlib.sha256(payload).hexdigest() == _LEGACY_HASHES[name]


# --------------------------------------------------------------------------- order conformity


def test_quantity_rounds_down_to_lots_and_sub_lot_orders_are_rejected() -> None:
    data = daily([flat(25_000)] * 3)
    plan = {0: lambda ctx: (ctx.order(SYMBOL, D(250)), ctx.order(SYMBOL, D(50)))}
    result = run(data, plan, rules=vn_rules())
    assert [(f.quantity, f.price) for f in result.fills] == [(D(200), D(25_000))]
    assert result.orders[0].order.quantity == D(200)
    state, reason = status(result, 2)
    assert state is OrderStatus.REJECTED and "below one lot" in reason


def test_reject_mode_leaves_lots_and_ticks_to_the_venue_checks() -> None:
    data = daily([flat(25_000)] * 3)
    fine = instrument(tick_size=D(1))  # keep Context from snapping the price itself
    plan = {
        0: lambda ctx: (
            ctx.order(SYMBOL, D(250)),
            ctx.order(SYMBOL, D(100), limit=D(25_020)),
            ctx.order(SYMBOL, D(100), limit=D(25_050)),
        )
    }
    result = run(data, plan, rules=vn_rules(), inst=fine, rounding="reject")
    assert status(result, 1)[0] is OrderStatus.REJECTED
    assert "multiple of the lot size" in status(result, 1)[1]
    assert "tick grid" in status(result, 2)[1]
    assert status(result, 3)[0] is OrderStatus.FILLED  # 25_050 sits on the 50-VND ladder


def test_round_mode_snaps_limit_prices_passively_to_the_ladder() -> None:
    data = daily([flat(25_000)] * 3)
    # 24_990 and 25_010 are on Context's 10-VND grid but between ladder steps (50 above 10_000)
    plan = {
        0: lambda ctx: (
            ctx.order(SYMBOL, D(100), limit=D(24_990)),
            ctx.order(SYMBOL, D(-100), limit=D(25_010)),
        )
    }
    result = run(data, plan, rules=vn_rules(allow_short=True))
    assert result.orders[0].order.limit_price == D(24_950)  # buys round down
    assert result.orders[1].order.limit_price == D(25_050)  # sells round up


def test_daily_price_band_rejects_orders_outside_it() -> None:
    data = daily([flat(25_000)] * 3)  # reference 25_000 -> band [23_250, 26_750]
    plan = {
        0: lambda ctx: (
            ctx.order(SYMBOL, D(100), limit=D(27_000)),
            ctx.order(SYMBOL, D(100), limit=D(26_750)),
            ctx.order(SYMBOL, D(100), limit=D(23_250)),
            ctx.order(SYMBOL, D(100), limit=D(23_200)),
        )
    }
    result = run(data, plan, rules=vn_rules())
    assert status(result, 1)[0] is OrderStatus.REJECTED
    assert "outside the daily band" in status(result, 1)[1]
    assert status(result, 2)[0] is OrderStatus.FILLED
    assert status(result, 3)[0] is OrderStatus.SUBMITTED  # accepted at the floor, resting
    assert status(result, 4)[0] is OrderStatus.REJECTED  # below the floor


def test_band_reference_is_the_last_trading_close_not_a_weekend_print() -> None:
    # Fri 11-13 closes 30_000; Sat, Sun and holiday Mon print junk that must not become the
    # reference for Tue 11-17, whose band is therefore [27_900, 32_100].
    rows = [flat(25_000)] * 4 + [flat(30_000), flat(9_000), flat(9_000), flat(9_000), flat(30_000)]
    data = daily(rows)  # Mon 11-09 .. Tue 11-17
    plan = {
        7: lambda ctx: (
            ctx.order(SYMBOL, D(100), limit=D(32_100)),
            ctx.order(SYMBOL, D(100), limit=D(32_150)),
        )
    }
    result = run(data, plan, rules=vn_rules())
    assert status(result, 1)[0] is OrderStatus.FILLED
    state, reason = status(result, 2)
    assert state is OrderStatus.REJECTED and "[27900, 32100]" in reason


# --------------------------------------------------------------------------- limit locks


def test_ceiling_locked_bar_has_no_sellers_so_buys_wait() -> None:
    data = daily([flat(25_000), flat(26_750), (26_000, 26_500, 25_900, 26_200), flat(26_000)])
    result = run(data, {0: buy(100)}, rules=vn_rules())
    (fill,) = result.fills
    assert fill.ts_ns == data.timeline[2] and fill.price == D(26_000)


def test_floor_locked_bar_has_no_buyers_so_sells_wait() -> None:
    free = vn_rules(sell_unsettled=True)
    data = daily(
        [flat(25_000), flat(25_000), flat(23_250), (23_300, 23_300, 23_100, 23_200), flat(23_200)]
    )
    result = run(data, {0: buy(100), 1: sell(100)}, rules=free)
    buy_fill, sell_fill = result.fills
    assert buy_fill.ts_ns == data.timeline[1]
    assert sell_fill.ts_ns == data.timeline[3] and sell_fill.price == D(23_300)


def test_a_day_order_meeting_a_locked_bar_lapses() -> None:
    data = daily([flat(25_000), flat(26_750), (26_000, 26_500, 25_900, 26_200)])
    result = run(data, {0: buy(100, tif=TimeInForce.DAY)}, rules=vn_rules())
    assert not result.fills and status(result, 1)[0] is OrderStatus.EXPIRED


# --------------------------------------------------------------------------- settlement


def _settlement_run(**cfg: object) -> tuple[MarketData, BacktestResult]:
    # Tue 11-10 .. Fri 11-20 every calendar day; Mon 11-16 is a holiday in the test calendar.
    data = daily([flat(25_000)] * 11, start=date(2026, 11, 10))
    plan = {
        1: buy(1000),  # Wed -> filled Thu 11-12
        2: sell(1000),  # Thu: eligible Fri 11-13, shares still unsettled
        3: sell(1000),  # Fri: waits through Sat/Sun/holiday Mon, accepted Tue 11-17
    }
    return data, run(data, plan, rules=vn_rules(), **cfg)


def test_t_plus_2_sell_is_rejected_then_accepted_after_the_weekend_and_holiday() -> None:
    assert vn_rules().calendar.add_trading_days(date(2026, 11, 12), 2) == date(2026, 11, 17)
    data, result = _settlement_run()
    buy_fill, sell_fill = result.fills
    assert buy_fill.ts_ns == data.timeline[2]  # Thu 11-12
    state, reason = status(result, 2)
    assert state is OrderStatus.REJECTED
    assert "only 0 shares are settled" in reason and "T+2" in reason and "2026-11-13" in reason
    assert status(result, 3)[0] is OrderStatus.FILLED
    assert sell_fill.ts_ns == data.timeline[7]  # Tue 11-17, not Sat/Sun/holiday Mon
    assert result.final_positions == ()


def test_only_the_unsettled_part_of_a_holding_is_locked() -> None:
    data = daily([flat(25_000)] * 12, start=date(2026, 11, 10))
    plan = {
        0: buy(500),  # fills Wed 11-11, settles Fri 11-13
        3: buy(500),  # Fri: next tradable bar is Tue 11-17, settles Thu 11-19
        7: lambda ctx: (ctx.order(SYMBOL, D(-500)), ctx.order(SYMBOL, D(-300))),
        9: sell(500),  # Thu 11-19: the second lot has settled by Fri 11-20
    }
    result = run(data, plan, rules=vn_rules())
    assert [(f.side, f.quantity, f.ts_ns) for f in result.fills] == [
        (Side.BUY, D(500), data.timeline[1]),
        (Side.BUY, D(500), data.timeline[7]),
        (Side.SELL, D(500), data.timeline[8]),  # the settled lot
        (Side.SELL, D(500), data.timeline[10]),
    ]
    assert status(result, 4)[0] is OrderStatus.REJECTED and "only 0 shares" in status(result, 4)[1]
    assert result.final_positions == ()


def test_sell_unsettled_true_allows_immediate_resale() -> None:
    data = daily([flat(25_000)] * 4)
    result = run(data, {0: buy(100), 1: sell(100)}, rules=vn_rules(sell_unsettled=True))
    assert [f.side for f in result.fills] == [Side.BUY, Side.SELL]


# ---------------------------------------------- corporate actions while shares settle (case 9)

# Independent expectation: a bonus or a split changes how many shares there are, not whether they
# have settled.  Every share keeps its lock, a fraction derived from a locked share is never freed
# by rounding, and settled + locked = shares held at each step.  Calendar: Mon 2026-11-09 on, one
# bar per calendar day, Mon 11-16 a holiday.


def _fills(result: BacktestResult) -> list[tuple[Side, D, D, int]]:
    return [(f.side, f.quantity, f.price, f.ts_ns) for f in result.fills]


def test_split_during_t_plus_2_keeps_the_unsettled_lot_locked() -> None:
    # bought Tue 11-10 (settles Thu 11-12); 2-for-1 ex Wed 11-11: none of the 2,000 has settled
    data = daily([flat(25_000)] * 2 + [flat(12_500)] * 3)
    split = CorporateAction(SYMBOL, date(2026, 11, 11), ActionType.SPLIT, D(2))
    plan = {0: buy(1000), 1: sell(1000), 2: sell(2000)}
    result = run(data, plan, rules=vn_rules(), corporate_actions=(split,))
    assert _fills(result) == [
        (Side.BUY, D(1000), D(25_000), data.timeline[1]),
        (Side.SELL, D(2000), D(12_500), data.timeline[3]),  # Thu: the whole scaled lot settles
    ]
    assert status(result, 2) == (
        OrderStatus.REJECTED,
        "selling 1000 but only 0 shares are settled "
        "(T+2 on test.vn, 2026-11-11; next shares sellable from 2026-11-12)",
    )
    assert result.final_positions == ()


def test_reverse_split_keeps_the_settled_part_sellable() -> None:
    # 1,000 bought Tue 11-10 (settled Thu 11-12) + 1,000 bought Fri 11-13 (settles Wed 11-18, Mon
    # 11-16 being a holiday); 1-for-2 ex Tue 11-17: 500 settled + 500 locked
    data = daily([flat(25_000)] * 8 + [flat(50_000)] * 3)
    reverse = CorporateAction(SYMBOL, date(2026, 11, 17), ActionType.SPLIT, D("0.5"))
    plan = {
        0: buy(1000),
        3: buy(1000),
        7: lambda ctx: (ctx.order(SYMBOL, D(-600)), ctx.order(SYMBOL, D(-500))),  # tried Tue
        8: sell(500),  # tried Wed 11-18: the second lot has settled
    }
    result = run(data, plan, rules=vn_rules(), corporate_actions=(reverse,))
    assert _fills(result) == [
        (Side.BUY, D(1000), D(25_000), data.timeline[1]),
        (Side.BUY, D(1000), D(25_000), data.timeline[4]),
        (Side.SELL, D(500), D(50_000), data.timeline[8]),
        (Side.SELL, D(500), D(50_000), data.timeline[9]),
    ]
    assert status(result, 3) == (
        OrderStatus.REJECTED,
        "selling 600 but only 500 shares are settled "
        "(T+2 on test.vn, 2026-11-17; next shares sellable from 2026-11-18)",
    )
    assert result.final_positions == ()


def test_bonus_with_a_listing_date_locks_unsettled_parents_and_unlisted_shares_apart() -> None:
    # 1,000 settled Thu 11-12 + 1,000 settling Tue 11-17; 1:2 bonus ex Fri 11-13, listed Thu 11-19
    data = daily([flat(30_000)] * 4 + [flat(20_000)] * 8)
    bonus = CorporateAction(
        SYMBOL,
        date(2026, 11, 13),
        ActionType.STOCK_DIVIDEND,
        D("0.5"),
        listing_date=date(2026, 11, 19),
    )
    both = lambda ctx: (ctx.order(SYMBOL, D(-1100)), ctx.order(SYMBOL, D(-1000)))  # noqa: E731
    plan = {0: buy(1000), 2: buy(1000), 3: both, 8: both, 9: sell(1000)}
    result = run(data, plan, rules=vn_rules(), corporate_actions=(bonus,))
    # Fri: 3,000 = 1,000 free + 1,000 unsettled + 1,000 unlisted; Wed: 1,000 free + 1,000 unlisted
    assert _fills(result) == [
        (Side.BUY, D(1000), D(30_000), data.timeline[1]),
        (Side.BUY, D(1000), D(30_000), data.timeline[3]),
        (Side.SELL, D(1000), D(20_000), data.timeline[4]),
        (Side.SELL, D(1000), D(20_000), data.timeline[9]),
        (Side.SELL, D(1000), D(20_000), data.timeline[10]),
    ]
    assert status(result, 3) == (
        OrderStatus.REJECTED,
        "selling 1100 but only 1000 shares are settled and listed (2026-11-13)",
    )
    assert status(result, 5) == (
        OrderStatus.REJECTED,
        "selling 1100 but only 1000 shares are listed (bonus shares list on 2026-11-19, "
        "2026-11-18)",
    )
    assert result.final_positions == ()


def test_a_fraction_derived_from_a_locked_share_is_not_freed_by_rounding() -> None:
    # 1 share settled + 1 settling Tue 11-17; 1:2 bonus ex Fri 11-13 (no listing date): 3 shares,
    # 1.5 settled and 1.5 locked; the half share stays locked, so only 1 is sellable on Friday
    data = daily([flat(30_000)] * 4 + [flat(20_000)] * 8)
    bonus = CorporateAction(SYMBOL, date(2026, 11, 13), ActionType.STOCK_DIVIDEND, D("0.5"))
    plan = {
        0: buy(1),
        2: buy(1),
        3: lambda ctx: (ctx.order(SYMBOL, D(-2)), ctx.order(SYMBOL, D(-1))),  # tried Fri
        8: sell(2),  # tried Wed 11-18
    }
    result = run(data, plan, rules=vn_rules(lot_size=D(1)), corporate_actions=(bonus,))
    assert [(side, q, ts) for side, q, _, ts in _fills(result)] == [
        (Side.BUY, D(1), data.timeline[1]),
        (Side.BUY, D(1), data.timeline[3]),
        (Side.SELL, D(1), data.timeline[4]),
        (Side.SELL, D(2), data.timeline[9]),
    ]
    assert status(result, 3) == (
        OrderStatus.REJECTED,
        "selling 2 but only 1 shares are settled "
        "(T+2 on test.vn, 2026-11-13; next shares sellable from 2026-11-17)",
    )


def test_reinvested_dividend_shares_leave_an_unsettled_lot_locked() -> None:
    # lots settle Thu 11-12 and Fri 11-13; dividend 5,000 ex Thu (reference 25,000 -> 20,000),
    # reinvested: 2,000 x 5,000 / 20,000 = 500 shares, so Thursday has 2,500 = 1,500 free + 1,000
    data = daily([flat(25_000)] * 3 + [flat(20_000)] * 4)
    dividend = CorporateAction(SYMBOL, date(2026, 11, 12), ActionType.CASH_DIVIDEND, D(5_000))
    plan = {
        0: buy(1000),
        1: buy(1000),
        2: lambda ctx: (ctx.order(SYMBOL, D(-1600)), ctx.order(SYMBOL, D(-1500))),  # tried Thu
        3: sell(1000),  # tried Fri
    }
    result = run(
        data,
        plan,
        rules=vn_rules(),
        corporate_actions=(dividend,),
        reinvest_dividends=True,
    )
    assert [(side, q, ts) for side, q, _, ts in _fills(result)] == [
        (Side.BUY, D(1000), data.timeline[1]),
        (Side.BUY, D(1000), data.timeline[2]),
        (Side.SELL, D(1500), data.timeline[3]),
        (Side.SELL, D(1000), data.timeline[4]),
    ]
    assert status(result, 3) == (
        OrderStatus.REJECTED,
        "selling 1600 but only 1500 shares are settled "
        "(T+2 on test.vn, 2026-11-12; next shares sellable from 2026-11-13)",
    )
    assert result.final_positions == ()


def test_subscribed_rights_lock_until_listing_beside_an_unsettled_lot() -> None:
    # lots settle Thu 11-12 and Fri 11-13; rights 1 per 10 at 10,000, ex and paid Thu, listed Thu
    # 11-19 (TERP (21,000 + 0.1 x 10,000) / 1.1 = 20,000): Thursday holds 2,200 = 1,000 free +
    # 1,000 unsettled + 200 unlisted
    data = daily([flat(21_000)] * 3 + [flat(20_000)] * 9)
    rights = CorporateAction(
        SYMBOL,
        date(2026, 11, 12),
        ActionType.RIGHTS,
        D("0.1"),
        price=D(10_000),
        payment_date=date(2026, 11, 12),
        listing_date=date(2026, 11, 19),
    )
    plan = {
        0: buy(1000),
        1: buy(1000),
        2: lambda ctx: (ctx.order(SYMBOL, D(-1100)), ctx.order(SYMBOL, D(-1000))),  # tried Thu
        3: sell(1000),  # tried Fri
        9: sell(200),  # tried Thu 11-19
    }
    result = run(data, plan, rules=vn_rules(), corporate_actions=(rights,))
    assert [(side, q, ts) for side, q, _, ts in _fills(result)] == [
        (Side.BUY, D(1000), data.timeline[1]),
        (Side.BUY, D(1000), data.timeline[2]),
        (Side.SELL, D(1000), data.timeline[3]),
        (Side.SELL, D(1000), data.timeline[4]),
        (Side.SELL, D(200), data.timeline[10]),
    ]
    assert status(result, 3) == (
        OrderStatus.REJECTED,
        "selling 1100 but only 1000 shares are settled and listed (2026-11-12)",
    )
    assert result.final_positions == ()


# --------------------------------------------------------------------------- shorts and fees


def test_market_rules_forbid_shorting_even_when_the_config_allows_it() -> None:
    data = daily([flat(25_000)] * 3)
    result = run(data, {0: sell(100)}, rules=vn_rules(), allow_short=True)
    state, reason = status(result, 1)
    assert state is OrderStatus.REJECTED and reason == "short selling not allowed on test.vn"
    allowed = run(data, {0: sell(100)}, rules=vn_rules(allow_short=True), allow_short=True)
    assert [f.side for f in allowed.fills] == [Side.SELL]
    off = run(data, {0: sell(100)}, rules=vn_rules(allow_short=True), allow_short=False)
    assert status(off, 1)[1] == "short selling disabled"


def test_venue_fees_apply_with_the_sell_tax_unless_a_cost_model_is_given() -> None:
    _, result = _settlement_run()
    buy_fill, sell_fill = result.fills
    notional = D(1000) * D(25_000)
    assert buy_fill.fee == notional * D(15) / D(10_000)
    assert sell_fill.fee == notional * D(25) / D(10_000)  # 15 bps commission + 10 bps sell tax
    _, explicit = _settlement_run(cost=BpsCommission(D(1)))
    assert [f.fee for f in explicit.fills] == [notional / D(10_000)] * 2
    _, free = _settlement_run(cost=ZeroCost())
    assert [f.fee for f in free.fills] == [D(0), D(0)]


# --------------------------------------------------------------------------- auction orders


def test_at_open_and_at_close_fill_at_the_next_bars_open_and_close() -> None:
    data = daily(
        [
            flat(25_000),
            (25_100, 25_900, 24_800, 25_500),
            (25_400, 26_000, 25_200, 25_800),
            flat(25_800),
        ]
    )
    plan = {0: buy(100, type="ATO"), 1: buy(100, type="ATC")}
    for rules in (None, vn_rules()):
        result = run(data, plan, rules=rules)
        ato, atc = result.fills
        assert (ato.ts_ns, ato.price) == (data.timeline[1], D(25_100))
        assert (atc.ts_ns, atc.price) == (data.timeline[2], D(25_800))
        assert [r.order.type for r in result.orders] == [OrderType.AT_OPEN, OrderType.AT_CLOSE]
        assert result.to_dict()["orders"][0]["type"] == "at_open"


def test_auction_orders_obey_band_lot_and_lock_checks() -> None:
    data = daily([flat(25_000), flat(26_750), (26_000, 26_500, 25_900, 26_200)])
    plan = {
        0: lambda ctx: (ctx.order(SYMBOL, D(250), type="ATO"), ctx.order(SYMBOL, D(50), type="ATC"))
    }
    result = run(data, plan, rules=vn_rules())
    assert result.orders[0].order.quantity == D(200)
    assert result.fills[0].ts_ns == data.timeline[2]  # the ceiling-locked bar blocked the ATO buy
    assert "below one lot" in status(result, 2)[1]


def test_auction_order_argument_errors() -> None:
    data = daily([flat(25_000)] * 2)
    with pytest.raises(ValueError, match="at_open orders must not carry a limit"):
        run(data, {0: lambda ctx: ctx.order(SYMBOL, D(100), type="ATO", limit=D(25_000))})
    with pytest.raises(ValueError, match="unknown order type"):
        run(data, {0: lambda ctx: ctx.order(SYMBOL, D(100), type="iceberg")})
    with pytest.raises(ValueError, match="limit orders require"):
        run(data, {0: lambda ctx: ctx.order(SYMBOL, D(100), type="limit")})
    with pytest.raises(ValueError, match="must not carry limit_price"):
        Order(1, SYMBOL, Side.BUY, D(1), OrderType.AT_CLOSE, D(1))
    assert OrderType.AT_OPEN.value == "at_open" and OrderType.MARKET.value == "market"


# --------------------------------------------------------------------------- intraday phases


def _intraday() -> MarketData:
    bars = []
    times = ["09:10", "09:30", "11:30", "12:00", "13:30", "14:30", "14:45"]
    for day in (date(2026, 11, 10), date(2026, 11, 11)):
        for k, text in enumerate(times):
            hour, minute = map(int, text.split(":"))
            ts = to_ns(datetime.combine(day, time(hour, minute), tzinfo=ICT))
            base = 25_000 + 50 * k + (100 if day.day == 11 else 0)
            bar = Bar(SYMBOL, ts, D(base), D(base + 100), D(base - 50), D(base + 50), D(10**6))
            bars.append(bar)
    return MarketData.from_bars(bars)


def test_intraday_orders_fill_only_in_continuous_or_matching_auction_phases() -> None:
    data = _intraday()
    ts = data.timeline
    plan = {
        0: buy(100),  # 09:10 -> next bar 09:30 (continuous): fills
        2: buy(100),  # 11:30 -> the 12:00 bar is the lunch BREAK, so it waits for 13:30
        6: buy(100, type="ATO"),  # day-1 close -> first bar of day 2 is the opening auction
        8: buy(100, type="ATC"),  # day 2 09:30 -> fills at the close of the 14:45 auction bar
        9: buy(100, type="ATO"),  # no longer the day's first bar: waits, never fills
        12: buy(100),  # 14:30 -> next bar 14:45 is the closing auction: no continuous fill
    }
    result = run(data, plan, rules=vn_rules(sell_unsettled=True))
    by_id = {f.order_id: f for f in result.fills}
    bar = {t: data.bar(SYMBOL, t) for t in ts}
    assert (by_id[1].ts_ns, by_id[1].price) == (ts[1], bar[ts[1]].open)
    assert (by_id[2].ts_ns, by_id[2].price) == (ts[4], bar[ts[4]].open)
    assert (by_id[3].ts_ns, by_id[3].price) == (ts[7], bar[ts[7]].open)
    assert (by_id[4].ts_ns, by_id[4].price) == (ts[13], bar[ts[13]].close)
    assert set(by_id) == {1, 2, 3, 4}
    assert {r.order.id for r in result.orders if r.status is OrderStatus.SUBMITTED} == {5, 6}
    assert any("2 order(s) unfilled" in w for w in result.warnings)


# --------------------------------------------------------------------------- invalid setups


def test_invalid_market_configs_are_rejected() -> None:
    data = daily([flat(25_000)] * 2)
    strategy = Scripted({})
    cfg = BacktestConfig(base_currency="VND", markets={"ZZZ": vn_rules()})
    with pytest.raises(ValueError, match="symbols not in the data: ZZZ"):
        run_backtest(data, {SYMBOL: instrument()}, strategy, cfg)
    cfg = BacktestConfig(base_currency="USD", markets={SYMBOL: vn_rules()})
    with pytest.raises(ValueError, match="does not match test.vn"):
        run_backtest(data, {SYMBOL: Instrument(SYMBOL)}, strategy, cfg)
    with pytest.raises(ValueError, match="rounding must be"):
        BacktestConfig(rounding="floor")
    with pytest.raises(ValueError, match="markets must map"):
        BacktestConfig(markets={SYMBOL: "vn.hose"})  # type: ignore[dict-item]


# --------------------------------------------------------------------------- lab wiring


@pytest.fixture
def lab_market():
    rules = vn_rules(
        id="test.lab",
        currency="SYN",
        calendar=TradingCalendar("TEST-LAB", UTC, ()),
        lot_size=D(10),
        ticks=TickLadder.flat("0.01"),
        band=PriceBand(D("0.5")),
        settlement_days=0,
        sell_unsettled=True,
    )
    markets.register_market(rules)
    yield rules
    markets.unregister_market("test.lab")


def _lab_spec(**extra: object) -> dict[str, object]:
    synthetic = {"symbols": ["A", "B"], "periods": 40, "seed": 3, "start": "2026-01-05T00:00:00Z"}
    return {
        "data": {"synthetic": synthetic},
        "strategy": {"name": "buy_and_hold", "params": {"gross": 0.9}},
        **extra,
    }


def test_lab_market_block_applies_venue_lots_fees_and_trading_days(lab_market: MarketRules) -> None:
    run_ = lab.run_backtest_config(_lab_spec(market="test.lab", account={"initial_cash": "100000"}))
    fills = run_.result.fills
    assert fills
    assert all(i.currency == "SYN" and i.lot_size == D(10) for i in run_.instruments.values())
    assert all(f.quantity % 10 == 0 for f in fills)
    assert all(datetime.fromtimestamp(f.ts_ns / 1e9, UTC).weekday() < 5 for f in fills)
    first = fills[0]
    assert first.fee == lab_market.fees.fee(first.side, first.quantity, first.price, D(1)) > 0


def test_lab_instruments_block_overrides_the_market_per_symbol(lab_market: MarketRules) -> None:
    config = lab.backtest_config(_lab_spec(market="test.lab"), ["A", "B"])
    assert set(config.markets) == {"A", "B"} and config.base_currency == "SYN"
    only_b = lab.backtest_config(_lab_spec(instruments={"B": {"market": "test.lab"}}), ["A", "B"])
    assert set(only_b.markets) == {"B"}
    explicit = lab.backtest_config(
        _lab_spec(costs={"commission_bps": "2"}, market="test.lab"), ["A"]
    )
    assert explicit.cost is not None


def test_lab_rejects_bad_market_blocks() -> None:
    symbols = ["A", "B"]
    with pytest.raises(lab.LabConfigError, match="unknown market 'nowhere.x'"):
        lab.backtest_config(_lab_spec(market="nowhere.x"), symbols)
    with pytest.raises(lab.LabConfigError, match="market must be a market id"):
        lab.backtest_config(_lab_spec(market=7), symbols)
    with pytest.raises(lab.LabConfigError, match="not in the data"):
        lab.backtest_config(_lab_spec(instruments={"ZZ": {"market": "us.equity"}}), symbols)
    with pytest.raises(lab.LabConfigError, match="unknown keys"):
        lab.backtest_config(_lab_spec(instruments={"A": {"lot": 1}}), symbols)
    with pytest.raises(lab.LabConfigError, match="execution.rounding"):
        lab.backtest_config(_lab_spec(execution={"rounding": "up"}), symbols)


# --------------------------------------------------------------------------- real profile


def test_hose_profile_enforces_its_own_lot_and_band() -> None:
    rules = markets.get_market("vn.hose")
    ref = D(25_000)
    if rules.ticks.tick(ref) < 10:
        pytest.skip("profile quotes prices in thousands of VND; this fixture uses whole dong")
    _, ceiling = rules.limits(ref)  # type: ignore[misc]
    lot = rules.lot_size
    inst = Instrument(
        SYMBOL, currency=rules.currency, tick_size=min(t for _, t in rules.ticks.steps)
    )
    cfg = BacktestConfig(initial_cash=CASH, base_currency=rules.currency, markets={SYMBOL: rules})
    above = ceiling + rules.ticks.tick(ceiling)
    plan = {
        0: lambda ctx: (ctx.order(SYMBOL, lot * 2 + lot / 2), ctx.order(SYMBOL, lot, limit=above))
    }
    result = run_backtest(daily([flat(25_000)] * 3), {SYMBOL: inst}, Scripted(plan), cfg)
    assert [f.quantity for f in result.fills] == [lot * 2]
    assert "daily band" in status(result, 2)[1]
    fill = result.fills[0]
    assert fill.fee == rules.fees.fee(Side.BUY, fill.quantity, fill.price, D(1))
