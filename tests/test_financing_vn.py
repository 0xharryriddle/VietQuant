"""VN account realism in the bar engine: T+n cash settlement, VN30F lifecycle, rights issues,
foreign room and stock status timelines."""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from zoneinfo import ZoneInfo

import pytest

from vietquant.backtest.account import ForeignAccount
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.financing import CashSettlement
from vietquant.backtest.futures_lifecycle import FuturesConfig, RollSpec, roll_specs
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, Side, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.continuous import ContractBar, ContractSeries, continuous_series
from vietquant.data.corporate import (
    ActionType,
    CorporateAction,
    adjust_bars,
    load_actions_csv,
)
from vietquant.markets import get_market
from vietquant.markets.vn_status import Status, StatusSpell, StatusTimeline

HOSE = get_market("vn.hose")
VN30F = get_market("vn.vn30f")
Step = Callable[[Context], object]
ICT = ZoneInfo("Asia/Ho_Chi_Minh")


def day_ns(day: date) -> int:
    return to_ns(datetime.combine(day, time(0), tzinfo=UTC))


def trading_days(start: date, count: int) -> list[date]:
    days = HOSE.calendar.trading_days(start, start + timedelta(days=count * 3))
    return list(days)[:count]


def flat_bars(symbol: str, price: int, days: Sequence[date]) -> list[Bar]:
    p = D(price)
    return [Bar(symbol, day_ns(d), p, p, p, p, D(10**9)) for d in days]


def path_bars(symbol: str, closes: Sequence[str | int], days: Sequence[date]) -> list[Bar]:
    """Open is the previous close (the first bar's own close)."""
    out, previous = [], D(closes[0])
    for d, c in zip(days, closes, strict=True):
        close = D(c)
        out.append(
            Bar(
                symbol,
                day_ns(d),
                previous,
                max(previous, close),
                min(previous, close),
                close,
                D(10**9),
            )
        )
        previous = close
    return out


class Scripted(Strategy):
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


def hose_run(
    bars: list[Bar], plan: dict[int, Step], *, cash: int, **config: object
) -> BacktestResult:
    symbols = sorted({b.symbol for b in bars})
    instruments = {
        s: Instrument(s, currency="VND", tick_size=D(10), lot_size=D(100)) for s in symbols
    }
    cfg = BacktestConfig(
        initial_cash=D(cash),
        base_currency="VND",
        cost=ZeroCost(),
        markets={s: HOSE for s in symbols},
        **config,  # type: ignore[arg-type]
    )
    return run_backtest(MarketData.from_bars(bars), instruments, Scripted(plan), cfg)


def orders_of(result: BacktestResult, symbol: str):
    return [r for r in result.orders if r.order.symbol == symbol]


# ------------------------------------------------------------------ T+n cash settlement

DAYS = trading_days(date(2026, 3, 2), 10)  # Mar 2..13; idx 4 = Fri Mar 6, idx 6 = Tue Mar 10


def _settlement_bars() -> list[Bar]:
    return flat_bars("AAA", 20_000, DAYS) + flat_bars("BBB", 20_000, DAYS)


def _rotate(sell: int, buy: int) -> Step:
    def step(ctx: Context) -> None:
        ctx.order("AAA", D(-sell))
        ctx.order("BBB", D(buy))

    return step


def test_calendar_assumptions_of_the_settlement_scenarios() -> None:
    assert DAYS[4] == date(2026, 3, 6) and DAYS[6] == date(2026, 3, 10)
    assert HOSE.calendar.add_trading_days(DAYS[4], 2) == DAYS[6]  # T+2 over a weekend


def test_default_run_reuses_sale_proceeds_immediately() -> None:
    plan = {0: lambda ctx: ctx.order("AAA", D(1000)), 3: _rotate(1000, 900)}
    result = hose_run(_settlement_bars(), plan, cash=20_000_000)
    assert [f.symbol for f in result.fills] == ["AAA", "AAA", "BBB"]
    assert result.unsettled == () and result.ledger == ()


def test_buy_funded_by_same_day_sale_proceeds_is_rejected_without_advance() -> None:
    plan = {0: lambda ctx: ctx.order("AAA", D(1000)), 3: _rotate(1000, 900)}
    result = hose_run(_settlement_bars(), plan, cash=20_000_000, cash_settlement=CashSettlement())
    (bbb,) = orders_of(result, "BBB")
    assert bbb.status is OrderStatus.REJECTED
    assert bbb.reason == "insufficient settled cash (T+2 sale proceeds are not yet available)"
    assert [f.symbol for f in result.fills] == ["AAA", "AAA"]
    assert result.cash[4] == D(20_000_000)  # the money is there, but unsettled
    # the proceeds settle exactly at add_trading_days(sale date, 2): Tue Mar 10
    assert result.unsettled[:4] == (D(0),) * 4
    assert result.unsettled[4:6] == (D(20_000_000),) * 2
    assert result.unsettled[6:] == (D(0),) * 4
    assert any("insufficient settled cash" in w for w in result.warnings)


def test_buy_is_allowed_when_the_proceeds_have_settled() -> None:
    plan = {
        0: lambda ctx: ctx.order("AAA", D(1000)),
        3: lambda ctx: ctx.order("AAA", D(-1000)),
        4: lambda ctx: ctx.order("BBB", D(900)),  # fills Mon Mar 9: still unsettled
        5: lambda ctx: ctx.order("BBB", D(900)),  # fills Tue Mar 10: settled at its start
    }
    result = hose_run(_settlement_bars(), plan, cash=20_000_000, cash_settlement=CashSettlement())
    first, second = orders_of(result, "BBB")
    assert first.status is OrderStatus.REJECTED and second.status is OrderStatus.FILLED
    later = hose_run(
        _settlement_bars(),
        plan,
        cash=20_000_000,
        cash_settlement=CashSettlement(days=3),  # one more day: Wed Mar 11
    )
    assert [r.status for r in orders_of(later, "BBB")] == [OrderStatus.REJECTED] * 2
    immediate = hose_run(
        _settlement_bars(), plan, cash=20_000_000, cash_settlement=CashSettlement(days=0)
    )
    first, second = orders_of(immediate, "BBB")  # no restriction: only the cash (2M) limits
    assert first.status is OrderStatus.FILLED
    assert second.reason == "leverage limit exceeded"


def test_cash_advance_fee_is_exact() -> None:
    plan = {0: lambda ctx: ctx.order("AAA", D(1000)), 3: _rotate(1000, 900)}
    apr = D("0.12")
    result = hose_run(
        _settlement_bars(),
        plan,
        cash=20_000_000,
        cash_settlement=CashSettlement(advance_fee_apr=apr),
    )
    (bbb,) = orders_of(result, "BBB")
    assert bbb.status is OrderStatus.FILLED
    # proceeds of the Mar 6 sale settle Mar 10: 4 calendar days of advance
    f = apr * 4 / 365
    need = D(900) * D(20_000)  # the buy, no trading fee
    advanced = need / (1 - f)
    fee = advanced * f
    assert [e.amount for e in result.ledger if e.kind == "advance_fee"] == [-fee]
    assert result.cash[4] == D(20_000_000) - need - fee
    assert result.unsettled[4] == D(20_000_000) - advanced
    # settled cash is exactly used up: cash minus unsettled proceeds is zero
    assert result.cash[4] - result.unsettled[4] == pytest.approx(D(0), abs=D("1e-18"))
    assert result.equity[4] == D(20_000_000) - fee  # the fee is the only cost of the round trip


def test_advance_cannot_exceed_the_unsettled_proceeds() -> None:
    plan = {0: lambda ctx: ctx.order("AAA", D(1000)), 3: _rotate(1000, 1000)}
    result = hose_run(
        _settlement_bars(),
        plan,
        cash=20_000_000,
        cash_settlement=CashSettlement(advance_fee_apr=D("0.12")),
    )
    (bbb,) = orders_of(result, "BBB")  # 20M of purchases cannot be funded net of the fee
    assert bbb.status is OrderStatus.REJECTED and "even with a cash advance" in bbb.reason


def test_settlement_only_touches_cash_products_with_t_plus_n() -> None:
    days = DAYS
    bars = flat_bars("FUT", 1800, days)
    instrument = Instrument("FUT", currency="VND", tick_size=D("0.1"), multiplier=D(100_000))
    cfg = BacktestConfig(
        initial_cash=D(10**9),
        base_currency="VND",
        cost=ZeroCost(),
        markets={"FUT": VN30F},
        cash_settlement=CashSettlement(),
    )
    plan = {0: lambda ctx: ctx.order("FUT", D(5)), 2: lambda ctx: ctx.order("FUT", D(-5))}
    result = run_backtest(MarketData.from_bars(bars), {"FUT": instrument}, Scripted(plan), cfg)
    assert [f.quantity for f in result.fills] == [D(5), D(5)]
    assert set(result.unsettled) == {D(0)}


# ---------------------------------------------------------------------- VN30F lifecycle

F1, F2 = "VN30F2603", "VN30F2604"  # expiries: Thu 2026-03-19, Thu 2026-04-16
FDAYS = trading_days(date(2026, 3, 9), 10)  # Mar 9 .. Mar 20; idx 8 = expiry day
FCLOSES = [1800, 1805, 1810, 1795, 1800, 1820, 1815, 1825, 1830, 1830]
MULT = D(100_000)


def fut_instrument(symbol: str) -> Instrument:
    return Instrument(symbol, currency="VND", tick_size=D("0.1"), multiplier=MULT)


def fut_run(
    bars: list[Bar], plan: dict[int, Step], futures: FuturesConfig, *, cash: int = 10**12
) -> BacktestResult:
    symbols = sorted({b.symbol for b in bars})
    cfg = BacktestConfig(
        initial_cash=D(cash),
        base_currency="VND",
        cost=ZeroCost(),
        markets={s: VN30F for s in symbols},
        futures=futures,
    )
    return run_backtest(
        MarketData.from_bars(bars),
        {s: fut_instrument(s) for s in symbols},
        Scripted(plan),
        cfg,
    )


def variation(result: BacktestResult) -> list[D]:
    return [e.amount for e in result.ledger if e.kind == "variation"]


def test_daily_variation_sums_to_the_final_settlement_pnl() -> None:
    bars = path_bars(F1, FCLOSES, FDAYS)
    fsp = D("1828.0")
    result = fut_run(
        bars, {0: lambda ctx: ctx.order(F1, D(10))}, FuturesConfig(final_prices={F1: fsp})
    )
    entry = D(FCLOSES[0])  # filled at the bar-1 open = bar-0 close
    assert result.fills[0].price == entry
    settles = [D(c) for c in FCLOSES[1:8]] + [fsp]  # bar 8 (expiry) settles at the FSP
    expected, previous = [], entry
    for s in settles:
        expected.append((s - previous) * 10 * MULT)
        previous = s
    assert variation(result) == expected
    assert sum(variation(result), D(0)) == (fsp - entry) * 10 * MULT
    # equity is cash + unrealized, so settlement moves cash without changing equity
    assert result.cash[-1] == D(10**12) + (fsp - entry) * 10 * MULT
    assert result.equity[-1] == result.cash[-1]
    assert result.final_positions == ()


def test_expiry_closes_at_the_fsp_tagged_expiry_and_later_orders_are_rejected() -> None:
    bars = path_bars(F1, FCLOSES, FDAYS)
    plan = {0: lambda ctx: ctx.order(F1, D(10)), 8: lambda ctx: ctx.order(F1, D(1))}
    result = fut_run(bars, plan, FuturesConfig(final_prices={F1: D("1828.0")}))
    closing = result.fills[-1]
    assert (closing.side, closing.quantity, closing.price) == (Side.SELL, D(10), D("1828.0"))
    forced = next(r for r in result.orders if r.order.tag == "expiry")
    assert forced.status is OrderStatus.FILLED and forced.reason == "expired"
    (late,) = [r for r in result.orders if r.order.quantity == 1]
    assert late.status is OrderStatus.REJECTED
    assert late.reason == f"{F1} contract expired on 2026-03-19"
    assert any("expired on 2026-03-19: closed 10 at 1828.0" in w for w in result.warnings)


def test_expiry_without_a_final_price_uses_the_last_close() -> None:
    bars = path_bars(F1, FCLOSES, FDAYS)
    result = fut_run(bars, {0: lambda ctx: ctx.order(F1, D(10))}, FuturesConfig())
    assert result.fills[-1].price == D(FCLOSES[8])
    assert "last close" in " ".join(result.warnings)


def test_expiry_final_price_from_the_vsdc_tick_rule() -> None:
    """15 continuous values 1800..1814 minus the 3 lowest and 3 highest, plus one closing value."""
    day = FDAYS[8]
    ticks = [
        (datetime.combine(day, time(14, 15 + i), tzinfo=ICT), D(1800 + i)) for i in range(15)
    ] + [(datetime.combine(day, time(14, 30), tzinfo=ICT), D(1810))]
    kept = [D(1800 + i) for i in range(3, 12)]
    fsp = (sum(kept, D(0)) + D(1810)) / 10  # 1807.3
    assert fsp == D("1807.3")
    result = fut_run(
        path_bars(F1, FCLOSES, FDAYS),
        {0: lambda ctx: ctx.order(F1, D(10))},
        FuturesConfig(index_ticks=tuple(ticks)),
    )
    assert result.fills[-1].price == fsp
    assert sum(variation(result), D(0)) == (fsp - D(FCLOSES[0])) * 10 * MULT


def test_short_positions_settle_with_the_opposite_sign() -> None:
    bars = path_bars(F1, FCLOSES, FDAYS)
    fsp = D("1828.0")
    result = fut_run(
        bars, {0: lambda ctx: ctx.order(F1, D(-4))}, FuturesConfig(final_prices={F1: fsp})
    )
    assert sum(variation(result), D(0)) == (D(FCLOSES[0]) - fsp) * 4 * MULT
    assert result.fills[-1].side is Side.BUY


def test_a_given_settlement_series_replaces_the_close() -> None:
    bars = path_bars(F1, FCLOSES, FDAYS)
    series = {F1: {FDAYS[2]: D("1812.5")}}
    result = fut_run(
        bars,
        {0: lambda ctx: ctx.order(F1, D(10))},
        FuturesConfig(settle_prices=series, final_prices={F1: D("1828.0")}),
    )
    amounts = variation(result)
    assert amounts[1] == (D("1812.5") - D(1805)) * 10 * MULT  # day 2 settles off the close
    assert amounts[2] == (D(1795) - D("1812.5")) * 10 * MULT  # ... and day 3 starts from it
    assert sum(amounts, D(0)) == (D("1828.0") - D(1800)) * 10 * MULT


def test_position_limit_refuses_the_fill_that_reaches_it() -> None:
    days = FDAYS[:4]
    bars = flat_bars(F1, 1800, days)

    def many(ctx: Context) -> None:
        for _ in range(11):
            ctx.order(F1, D(500))

    result = fut_run(bars, {0: many}, FuturesConfig(investor_type="individual"))
    states = [r.status for r in result.orders]
    assert states.count(OrderStatus.FILLED) == 9  # 4,500 contracts; 5,000 is not "under" 5,000
    assert states.count(OrderStatus.REJECTED) == 2
    assert all("position limit" in r.reason for r in result.orders if r.reason)
    unlimited = fut_run(bars, {0: many}, FuturesConfig())
    assert [r.status for r in unlimited.orders].count(OrderStatus.FILLED) == 11


def test_rolls_move_the_position_between_contracts() -> None:
    c1 = path_bars(F1, FCLOSES[:9], FDAYS[:9])
    c2 = path_bars(F2, [c + 10 for c in FCLOSES], FDAYS)
    plan = {0: lambda ctx: ctx.order(F1, D(10))}
    roll = RollSpec(FDAYS[6], F1, F2)  # first session of the new contract: Tue Mar 17
    result = fut_run(c1 + c2, plan, FuturesConfig(roll=(roll,), final_prices={F1: D(1828)}))
    rolled = [r for r in result.orders if r.order.tag == "roll"]
    assert [(r.order.symbol, r.order.side, r.order.quantity) for r in rolled] == [
        (F1, Side.SELL, D(10)),
        (F2, Side.BUY, D(10)),
    ]
    stamps = {
        r.order.symbol: next(f.ts_ns for f in result.fills if f.order_id == r.order.id)
        for r in rolled
    }
    assert all(from_ns(ts).date() == roll.day for ts in stamps.values())
    held = {p.symbol: p.quantity for p in result.final_positions}
    assert held == {F2: D(10)}
    # the old contract closed at its own open; the new one opened at its own open
    assert {
        f.symbol: f.price for f in result.fills if f.order_id in {r.order.id for r in rolled}
    } == {
        F1: D(FCLOSES[5]),
        F2: D(FCLOSES[5] + 10),
    }


def test_roll_specs_follow_a_stitched_continuous_series() -> None:
    def contract(symbol: str, offset: int, days: Sequence[date]) -> ContractSeries:
        bars = [
            ContractBar(d, D(c + offset), D(c + offset + 2), D(c + offset - 2), D(c + offset))
            for d, c in zip(days, FCLOSES, strict=False)
        ]
        return ContractSeries.vn30f(symbol, bars)

    series = continuous_series(
        [contract(F1, 0, FDAYS[:9]), contract(F2, 10, FDAYS)], roll="expiry", adjust="none"
    )
    specs = roll_specs(series)
    assert len(specs) == 1 and (specs[0].from_symbol, specs[0].to_symbol) == (F1, F2)
    c1 = path_bars(F1, FCLOSES[:9], FDAYS[:9])
    c2 = path_bars(F2, [c + 10 for c in FCLOSES], FDAYS)
    result = fut_run(
        c1 + c2,
        {0: lambda ctx: ctx.order(F1, D(10))},
        FuturesConfig(roll=specs, final_prices={F1: D(1828)}),
    )
    first_new = next(f for f in result.fills if f.symbol == F2)
    assert from_ns(first_new.ts_ns).date() == specs[0].day


def test_futures_config_validation() -> None:
    with pytest.raises(ValueError, match="investor_type"):
        FuturesConfig(investor_type="whale")
    with pytest.raises(ValueError, match="RollSpec"):
        FuturesConfig(roll=("x",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        FuturesConfig(final_prices={F1: D(0)})
    with pytest.raises(ValueError, match="not in the data"):
        fut_run(path_bars(F1, FCLOSES, FDAYS), {}, FuturesConfig(final_prices={F2: D(1800)}))
    with pytest.raises(ValueError, match="no data"):
        fut_run(
            path_bars(F1, FCLOSES, FDAYS), {}, FuturesConfig(roll=(RollSpec(FDAYS[5], F1, F2),))
        )


# ----------------------------------------------------------------------- rights issues

RIGHTS_SYM = "XYZ"
RSTART = date(2026, 1, 5)
EX = RSTART + timedelta(days=3)  # Jan 8: bar index 3


def raw_series(closes: Sequence[int]) -> MarketData:
    bars = [
        Bar(RIGHTS_SYM, day_ns(RSTART + timedelta(days=i)), D(c), D(c) + 1, D(c) - 1, D(c), D(1000))
        for i, c in enumerate(closes)
    ]
    return MarketData.from_bars(bars)


def rights(policy: str | None = None, **kw: object) -> CorporateAction:
    return CorporateAction(RIGHTS_SYM, EX, ActionType.RIGHTS, D("0.25"), D(80), policy=policy, **kw)  # type: ignore[arg-type]


def rights_run(
    closes: Sequence[int], action: CorporateAction, plan: dict[int, Step], **config: object
) -> BacktestResult:
    cfg = BacktestConfig(initial_cash=D(1_000_000), corporate_actions=(action,), **config)  # type: ignore[arg-type]
    instrument = Instrument(RIGHTS_SYM, tick_size=D("1e-18"))
    return run_backtest(raw_series(closes), {RIGHTS_SYM: instrument}, Scripted(plan), cfg)


def hold(qty: int) -> Step:
    return lambda ctx: ctx.order(RIGHTS_SYM, D(qty))


def test_subscribe_pays_the_price_for_new_shares_and_keeps_equity_continuous() -> None:
    # TERP = (100 + 0.25 * 80) / 1.25 = 96 = the ex-date close
    result = rights_run([100, 100, 100, 96, 96], rights("subscribe"), {0: hold(1000)})
    assert result.final_positions[0].quantity == D(1250)
    assert result.cash[3] == result.cash[2] - D(250) * 80
    assert result.equity[3] == result.equity[2]  # the ex-date drop is exactly the dilution
    # cost basis absorbs the subscription: (1000 * 100 + 250 * 80) / 1250
    assert result.final_positions[0].avg_price == D(96)


def test_total_return_identity_against_adjusted_bars() -> None:
    closes = [100, 100, 100, 96, 99, 102]
    result = rights_run(closes, rights("subscribe"), {0: hold(1000)})
    adjusted, _ = adjust_bars(raw_series(closes), [rights()], tz=UTC)
    adj = [b.close for b in adjusted.rows(RIGHTS_SYM)]
    assert adj[:3] == [D(96)] * 3  # backward adjustment by TERP / P
    shares = D(1250)
    value_at_ex = shares * D(96)  # position value incl. the money put into the subscription
    pnl_engine = result.equity[-1] - result.equity[3]
    assert pnl_engine == value_at_ex * (adj[-1] / adj[3] - 1)
    assert pnl_engine == shares * (D(102) - D(96))  # N (1 + v) (P_end - TERP)
    # the ex-date itself is flat in total-return terms, like the adjusted series
    assert result.equity[3] == result.equity[2] and adj[3] / adj[2] == 1


def test_sell_policy_sells_the_rights_at_their_theoretical_value() -> None:
    result = rights_run([100, 100, 100, 96, 96], rights("sell"), {0: hold(1000)})
    # value of 250 rights at the ex-date mark: 250 * (96 - 80)
    assert result.cash[3] == result.cash[2] + D(250) * 16
    assert result.final_positions[0].quantity == D(1000)
    assert result.equity[3] == result.equity[2]


def test_lapse_policy_lets_the_rights_expire_and_the_holder_bears_the_drop() -> None:
    result = rights_run([100, 100, 100, 96, 96], rights("lapse"), {0: hold(1000)})
    assert result.final_positions[0].quantity == D(1000)
    assert result.cash[3] == result.cash[2]
    assert result.equity[3] == result.equity[2] - D(1000) * 4


def test_engine_default_policy_applies_when_the_action_names_none() -> None:
    lapsed = rights_run(
        [100, 100, 100, 96, 96], rights(None), {0: hold(1000)}, rights_policy="lapse"
    )
    assert lapsed.final_positions[0].quantity == D(1000)
    subscribed = rights_run([100, 100, 100, 96, 96], rights(None), {0: hold(1000)})
    assert subscribed.final_positions[0].quantity == D(1250)


def test_payment_date_defers_the_cash_and_the_right_is_valued_meanwhile() -> None:
    pay = EX + timedelta(days=2)
    result = rights_run(
        [100, 100, 100, 96, 96, 96], rights("subscribe", payment_date=pay), {0: hold(1000)}
    )
    assert result.cash[3] == result.cash[4] == result.cash[2]  # nothing paid yet
    assert result.cash[5] == result.cash[2] - D(250) * 80
    assert result.equity[3] == result.equity[2]  # the right (250 * (96 - 80)) is on the books
    assert result.equity[5] == result.equity[2]
    assert result.final_positions[0].quantity == D(1250)


def test_new_rights_shares_cannot_be_sold_before_listing() -> None:
    listing = EX + timedelta(days=3)  # Jan 11: bar index 6
    result = rights_run(
        [100, 100, 100, 96, 96, 96, 96, 96],
        rights("subscribe", listing_date=listing),
        {0: hold(1000), 3: hold(-1250), 6: hold(-1250)},
    )
    early, late = result.orders[1], result.orders[2]
    assert early.status is OrderStatus.REJECTED and "listed" in early.reason
    assert late.status is OrderStatus.FILLED
    assert result.final_positions == ()


def test_rights_subscription_is_limited_by_cash_without_leverage() -> None:
    result = rights_run(
        [100, 100, 100, 96, 96],
        rights("subscribe"),
        {0: hold(9_950)},  # leaves 5,000 of cash: only 62 of the 2,487 new shares fit
    )
    assert result.final_positions[0].quantity == D(9_950) + D(62)
    assert any("cash covers 62 of 2487" in w for w in result.warnings)


def test_shorts_and_flat_accounts_get_no_rights() -> None:
    flat = rights_run([100, 100, 100, 96, 96], rights("subscribe"), {})
    assert flat.final_positions == () and flat.cash[-1] == D(1_000_000)
    short = rights_run([100, 100, 100, 96, 96], rights("subscribe"), {0: hold(-500)})
    assert short.final_positions[0].quantity == D(-500)


def test_rights_fields_validate_and_parse() -> None:
    with pytest.raises(ValueError, match="policy"):
        CorporateAction(RIGHTS_SYM, EX, ActionType.RIGHTS, D("0.1"), D(10), policy="keep")
    with pytest.raises(ValueError, match="payment_date"):
        CorporateAction(RIGHTS_SYM, EX, ActionType.RIGHTS, D("0.1"), D(10), payment_date=RSTART)
    with pytest.raises(ValueError, match="listing_date must be on or after payment_date"):
        CorporateAction(
            RIGHTS_SYM,
            EX,
            ActionType.RIGHTS,
            D("0.1"),
            D(10),
            payment_date=EX + timedelta(days=5),
            listing_date=EX + timedelta(days=2),
        )
    with pytest.raises(ValueError, match="do not take policy"):
        CorporateAction(RIGHTS_SYM, EX, ActionType.SPLIT, D(2), policy="sell")
    text = (
        "symbol,ex_date,type,value,price,policy,payment_date,listing_date\n"
        "XYZ,2026-01-08,rights,0.25,80,sell,2026-01-12,2026-02-02\n"
    )
    (parsed,) = load_actions_csv(io.StringIO(text))
    assert parsed.policy == "sell" and parsed.pays_on == date(2026, 1, 12)
    assert parsed.listing_date == date(2026, 2, 2)
    with pytest.raises(ValueError, match="header"):
        load_actions_csv(io.StringIO("symbol,ex_date,type,value,bogus\n"))


# -------------------------------------------------------------------------- foreign room


def foreign_run(plan: dict[int, Step], room: int, **config: object) -> BacktestResult:
    return hose_run(
        flat_bars("AAA", 20_000, DAYS),
        plan,
        cash=500_000_000,
        foreign=ForeignAccount({"AAA": room}),
        **config,
    )


def test_foreign_buy_is_rejected_exactly_when_it_exceeds_the_room() -> None:
    def three(ctx: Context) -> None:
        for qty in (600, 500, 400):  # room 1000: ok, then 500 > 400 left, then 400 <= 400
            ctx.order("AAA", D(qty))

    result = foreign_run({0: three}, 1000)
    states = [(r.order.quantity, r.status) for r in result.orders]
    assert states == [
        (D(600), OrderStatus.FILLED),
        (D(500), OrderStatus.REJECTED),
        (D(400), OrderStatus.FILLED),
    ]
    assert result.orders[1].reason == "foreign room 400 is below the quantity 500"
    assert result.final_positions[0].quantity == D(1000)
    exact = foreign_run({0: lambda ctx: ctx.order("AAA", D(1000))}, 1000)
    assert exact.orders[0].status is OrderStatus.FILLED
    over = foreign_run({0: lambda ctx: ctx.order("AAA", D(1100))}, 1000)
    assert over.orders[0].status is OrderStatus.REJECTED


def test_open_orders_hold_room_until_they_end() -> None:
    ids: list[int] = []

    def rest(ctx: Context) -> None:
        # a limit inside the band that never fills still takes room at entry (KRX)
        ids.append(ctx.order("AAA", D(300), limit=D(18_700)))

    plan: dict[int, Step] = {
        0: rest,
        1: lambda ctx: ctx.order("AAA", D(800)),  # room is 700: rejected
        2: lambda ctx: ctx.cancel(ids[0]),
        3: lambda ctx: ctx.order("AAA", D(800)),  # the 300 came back: accepted
    }
    result = foreign_run(plan, 1000)
    by_qty = [(r.order.quantity, r.status) for r in result.orders]
    assert by_qty == [
        (D(300), OrderStatus.CANCELLED),
        (D(800), OrderStatus.REJECTED),
        (D(800), OrderStatus.FILLED),
    ]


def test_room_returns_when_a_sale_settles() -> None:
    plan: dict[int, Step] = {
        0: lambda ctx: ctx.order("AAA", D(500)),
        3: lambda ctx: ctx.order("AAA", D(-500)),  # fills Fri Mar 6; releases Tue Mar 10
        4: lambda ctx: ctx.order("AAA", D(100)),  # eligible Mon Mar 9: no room yet
        5: lambda ctx: ctx.order("AAA", D(100)),  # eligible Tue Mar 10: the room is back
    }
    result = foreign_run(plan, 500)
    states = [r.status for r in result.orders]
    assert states == [
        OrderStatus.FILLED,
        OrderStatus.FILLED,
        OrderStatus.REJECTED,
        OrderStatus.FILLED,
    ]


def test_foreign_account_validation() -> None:
    with pytest.raises(ValueError, match="ForeignAccount"):
        BacktestConfig(foreign={"AAA": 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not in the data"):
        hose_run(
            flat_bars("AAA", 20_000, DAYS),
            {},
            cash=10**6,
            foreign=ForeignAccount({"ZZZ": 5}),
        )


# ------------------------------------------------------------------- status timeline


def test_a_suspended_stock_does_not_trade_until_the_suspension_ends() -> None:
    timeline = StatusTimeline(
        [StatusSpell("AAA", DAYS[2], DAYS[4], Status.SUSPENDED)]  # Mar 4 and Mar 5
    )
    plan = {1: lambda ctx: ctx.order("AAA", D(100))}  # eligible on Mar 4
    plain = hose_run(flat_bars("AAA", 20_000, DAYS), plan, cash=10**8)
    held = hose_run(flat_bars("AAA", 20_000, DAYS), plan, cash=10**8, statuses=timeline)
    assert from_ns(plain.fills[0].ts_ns).date() == DAYS[2]
    assert from_ns(held.fills[0].ts_ns).date() == DAYS[4]  # first day it trades again


def test_a_restricted_stock_follows_the_periodic_auction_order_types() -> None:
    timeline = StatusTimeline([StatusSpell("AAA", DAYS[1], DAYS[5], Status.RESTRICTED)])
    plan: dict[int, Step] = {
        0: lambda ctx: ctx.order("AAA", D(100), type="mtl"),  # normal trading: allowed
        1: lambda ctx: ctx.order("AAA", D(100), type="mtl"),  # restricted: LO / ATO / ATC only
        2: lambda ctx: ctx.order("AAA", D(100), limit=D(20_000)),
    }
    result = hose_run(flat_bars("AAA", 20_000, DAYS), plan, cash=10**8, statuses=timeline)
    first, second, third = result.orders
    assert first.status is OrderStatus.FILLED
    assert second.status is OrderStatus.REJECTED and "'MTL'" in second.reason
    assert third.status is OrderStatus.FILLED


def test_an_empty_status_timeline_changes_nothing() -> None:
    plan = {0: lambda ctx: ctx.order("AAA", D(500)), 4: lambda ctx: ctx.order("AAA", D(-500))}
    plain = hose_run(flat_bars("AAA", 20_000, DAYS), plan, cash=10**8)
    empty = hose_run(flat_bars("AAA", 20_000, DAYS), plan, cash=10**8, statuses=StatusTimeline())
    assert empty.equity == plain.equity and empty.cash == plain.cash
    with pytest.raises(ValueError, match="not in the data"):
        hose_run(
            flat_bars("AAA", 20_000, DAYS),
            {},
            cash=10**6,
            statuses=StatusTimeline([StatusSpell("ZZZ", DAYS[0], None, Status.SUSPENDED)]),
        )


# ------------------------------------------------------------ forced sales obey the venue


def test_a_forced_sale_sells_what_is_settled_and_waits_for_the_rest() -> None:
    from vietquant.backtest.margin import MarginPolicy

    policy = MarginPolicy(initial=D("0.9"), maintenance=D("0.9"), warn=D(0), buffer=D("0.05"))
    # buy 1,100 at 20,000 on 19.8M of cash (the admission limit), then the stock falls to the
    # floor on the buy day: equity / value = 0.8925 <= 0.9 is a call, but the shares are unsettled
    bars = path_bars("AAA", [20_000, 18_600, 18_600, 18_600, 18_600, 18_600], DAYS[:6])
    result = hose_run(
        bars, {0: lambda ctx: ctx.order("AAA", D(1100))}, cash=19_800_000, margin=policy
    )
    (forced,) = [r for r in result.orders if r.order.tag == "margin_call"]
    assert forced.order.reduce_only and forced.status is OrderStatus.FILLED
    (fill,) = [f for f in result.fills if f.order_id == forced.order.id]
    assert from_ns(fill.ts_ns).date() == DAYS[3]  # the first day the shares can be sold
    assert fill.side is Side.SELL and fill.quantity % 100 == 0
    assert sum(1 for e in result.margin_events if e.kind == "call") == 1


def test_a_forced_sale_takes_the_settled_shares_first() -> None:
    from vietquant.backtest.margin import MarginPolicy

    policy = MarginPolicy(initial=D("0.9"), maintenance=D("0.9"), warn=D(0), buffer=D("0.1"))
    # 100 settled shares and 1,000 bought on the day of the call.  Equity 18.26M carries
    # 18.26M / 0.99 = 18.44M of the 20.46M held: 109 shares too many, so two lots are sold
    bars = path_bars("AAA", [20_000, 18_600, 18_600, 18_600, 18_600, 18_600], DAYS[:6])
    result = hose_run(
        bars,
        {0: lambda ctx: ctx.order("AAA", D(1000))},
        cash=17_800_000,
        margin=policy,
        initial_positions={"AAA": (D(100), D(20_000))},
    )
    (forced,) = [r for r in result.orders if r.order.tag == "margin_call"]
    sold = [
        (from_ns(f.ts_ns).date(), f.quantity) for f in result.fills if f.order_id == forced.order.id
    ]
    assert forced.order.quantity == 200
    assert sold == [(DAYS[2], D(100)), (DAYS[3], D(100))]  # the settled lot goes at once
    assert not any(r.status is OrderStatus.REJECTED for r in result.orders)
