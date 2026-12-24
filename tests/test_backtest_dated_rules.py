"""Dated venue rules, wide band, universe, bonus-share listing lag, futures margin."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal as D

import pytest

from vietquant import markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.financing import CashSettlement
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.data.universe import Listing, Membership, Universe
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
)
from vietquant.markets.rulebook import Rulebook, RuleVersion
from vietquant.markets.vn_history import (
    hnx_to_hose,
    release_epoch,
    scenario_rulebook,
    share_release,
)
from vietquant.trapbench.oracle import settlement_on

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


def bars_on(rows: list[tuple[date, int, int, int, int]], symbol: str = SYMBOL) -> list[Bar]:
    """One bar per listed date, stamped 00:00 UTC (07:00 in Hanoi, the same date)."""
    return [
        Bar(
            symbol,
            to_ns(datetime.combine(day, time(0), tzinfo=UTC)),
            D(o),
            D(h),
            D(lo),
            D(c),
            D(10**6),
        )
        for day, o, h, lo, c in rows
    ]


def flat_days(start: date, days: int, price: int = 10_000) -> list[tuple[date, int, int, int, int]]:
    return [(start + timedelta(days=i), price, price, price, price) for i in range(days)]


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
    bars: list[Bar],
    plan: dict[int, Step],
    *,
    markets_: dict[str, MarketRules | Rulebook] | None = None,
    inst: Instrument | None = None,
    **config: object,
) -> BacktestResult:
    cfg = BacktestConfig(
        initial_cash=CASH,
        base_currency="VND",
        markets=markets_ or {},
        **config,  # type: ignore[arg-type]
    )
    data = MarketData.from_bars(bars)
    return run_backtest(data, {SYMBOL: inst or instrument()}, Scripted(plan), cfg)


def buy(qty: int, **kwargs: object) -> Step:
    return lambda ctx: ctx.order(SYMBOL, D(qty), **kwargs)  # type: ignore[arg-type]


def sell(qty: int, **kwargs: object) -> Step:
    return lambda ctx: ctx.order(SYMBOL, D(-qty), **kwargs)  # type: ignore[arg-type]


def status(result: BacktestResult, order_id: int) -> tuple[OrderStatus, str]:
    record = next(r for r in result.orders if r.order.id == order_id)
    return record.status, record.reason


def fills(result: BacktestResult) -> list[tuple[str, D, D]]:
    return [(f.side.value, f.quantity, f.price) for f in result.fills]


MON = date(2026, 11, 9)


# --------------------------------------------------------------------------- dated rules in a run


def test_a_backtest_spanning_a_dated_change_uses_old_rules_before_and_new_rules_after():
    old = vn_rules(lot_size=D(100))
    new = vn_rules(lot_size=D(10))
    book = Rulebook(
        "test.vn",
        [
            RuleVersion(date(2026, 1, 1), old, summary="lot 100"),
            RuleVersion(date(2026, 11, 12), new, summary="lot 10"),
        ],
    )
    bars = bars_on(flat_days(MON, 10))
    ids: dict[str, int] = {}

    def order(label: str, qty: int) -> Step:
        return lambda ctx: ids.__setitem__(label, ctx.order(SYMBOL, D(qty)))

    # Nov 9 (old rules, lot 100) 250 -> 200; Nov 13 (new rules, lot 10) 250 -> 250.
    result = run(bars, {0: order("before", 250), 4: order("after", 250)}, markets_={SYMBOL: book})
    assert [q for _, q, _ in fills(result)] == [D(200), D(250)]
    assert [r.order.quantity for r in result.orders] == [D(200), D(250)]


def test_settlement_release_dates_use_the_rules_of_the_trade_date():
    t3 = vn_rules(settlement_days=3)
    t2 = vn_rules(settlement_days=2)
    book = Rulebook(
        "test.vn",
        [
            RuleVersion(date(2026, 1, 1), t3),
            RuleVersion(date(2026, 11, 12), t2),
        ],
    )
    rows = flat_days(MON, 14)
    # Bought Nov 10 under T+3: sellable from Nov 13.  The T+2 rules from Nov 12 do not shorten it.
    ids: dict[str, int] = {}
    plan: dict[int, Step] = {
        0: buy(100),
        2: lambda ctx: ids.__setitem__("early", ctx.order(SYMBOL, D(-100))),  # eligible Nov 12
        3: lambda ctx: ids.__setitem__("late", ctx.order(SYMBOL, D(-100))),  # eligible Nov 13
    }
    result = run(bars_on(rows), plan, markets_={SYMBOL: book})
    # fills: the buy on Nov 10 and the sell on Nov 13 (T+3 from the buy's trade date Nov 10)
    assert [(s, q) for s, q, _ in fills(result)] == [("buy", D(100)), ("sell", D(100))]
    assert status(result, ids["early"])[0] is OrderStatus.REJECTED
    # the message names the cycle that locked the lot (T+3), not the rules of the day (T+2)
    assert status(result, ids["early"])[1] == (
        "selling 100 but only 0 shares are settled "
        "(T+3 on test.vn, 2026-11-12; next shares sellable from 2026-11-13)"
    )
    # the buy filled on Nov 10; the T+3 sell is from Nov 13
    assert result.fills[1].ts_ns == to_ns(datetime(2026, 11, 13, tzinfo=UTC))


# ------------------------------------------------- share release: the 2022 cut-over, T+2 at 13:00

# Independent oracle, read from the sources and not from the engine: VSD Decisions 109/110 apply
# to settlements from 2022-08-29; "an investor trading on 25/8/2022 (T+0) receives the securities
# before 13:00 on 29/8/2022 (T+2) and can sell them in the afternoon session of that day"
# (chinhphu.vn 2022-08-30; VSD notice 2022-08-19).  Trades up to 24/8 keep T+3 (securities settle
# at 16:30 on T+2, so they sell from the open of T+3).  HOSE trading days around the cut-over:
# 22-26 Aug, 29-31 Aug, (1-2 Sep National Day holiday), 5-7 Sep 2022.
VSD_2022 = {
    date(2022, 8, 24): (date(2022, 8, 29), None),
    date(2022, 8, 25): (date(2022, 8, 29), time(13, 0)),
    date(2022, 8, 26): (date(2022, 8, 30), time(13, 0)),
    date(2022, 8, 29): (date(2022, 8, 31), time(13, 0)),
}
HOSE_DAYS_2022 = [date(2022, 8, d) for d in (22, 23, 24, 25, 26, 29, 30, 31)] + [
    date(2022, 9, d) for d in (5, 6, 7)
]
# Bars closing (Hanoi time) three times in the morning session and twice in the afternoon one.
SLOTS = (time(9, 45), time(10, 30), time(11, 30), time(13, 30), time(14, 30))


def intraday_bars(days: list[date], price: int = 20_000) -> list[Bar]:
    p = D(price)
    return [
        Bar(SYMBOL, to_ns(datetime.combine(day, slot, tzinfo=ICT)), p, p, p, p, D(10**6))
        for day in days
        for slot in SLOTS
    ]


def local_fills(result: BacktestResult, side: str) -> list[datetime]:
    return [from_ns(f.ts_ns).astimezone(ICT) for f in result.fills if f.side.value == side]


def rejections(result: BacktestResult) -> list[str]:
    return [r.reason for r in result.orders if r.status is OrderStatus.REJECTED]


@pytest.mark.parametrize("bought", sorted(VSD_2022))
def test_share_release_follows_the_vsd_cut_over_by_buy_date(bought: date):
    hose = markets.get_rulebook("vn.hose").at(bought).rules
    release = share_release(hose, bought)
    assert (release.day, release.at) == VSD_2022[bought]
    assert release.days == HOSE_DAYS_2022.index(release.day) - HOSE_DAYS_2022.index(bought)
    # the plain current profile (T+2) gives the same release from the cut-over on
    if bought >= date(2022, 8, 25):
        assert share_release(markets.get_market("vn.hose"), bought)[:2] == VSD_2022[bought]


def test_hnx_and_upcom_release_in_the_afternoon_of_t_plus_2():
    for venue in ("vn.hnx", "vn.upcom"):
        rules = markets.get_rulebook(venue).at(date(2022, 8, 29)).rules
        assert share_release(rules, date(2022, 8, 29))[:2] == (date(2022, 8, 31), time(13, 0))


def test_rules_outside_a_documented_epoch_keep_the_generic_release():
    hose = markets.get_market("vn.hose")
    what_if = replace(hose, settlement_days=1)  # a hand-made T+1 study keeps its own cycle
    assert release_epoch(what_if, date(2026, 11, 2)) is None
    assert share_release(what_if, date(2026, 11, 2))[:3] == (date(2026, 11, 3), None, 1)
    t0 = scenario_rulebook("t0", markets.get_rulebook("vn.hose"), effective=date(2027, 1, 4))
    assert release_epoch(t0.at(date(2027, 1, 4)).rules, date(2027, 1, 4)) is None
    generic = vn_rules()  # test.vn: no release time is encoded for it
    assert share_release(generic, MON)[:3] == (date(2026, 11, 11), None, 2)
    # before the first documented epoch (2016-01-04) a T+3 version is not guessed into one
    assert release_epoch(replace(hose, settlement_days=3), date(2015, 12, 31)) is None


@pytest.mark.parametrize("bought", sorted(VSD_2022))
def test_daily_hose_run_first_sells_on_the_vsd_release_date(bought: date):
    rows = [(day, 20_000, 20_000, 20_000, 20_000) for day in HOSE_DAYS_2022]
    k = HOSE_DAYS_2022.index(bought)
    plan: dict[int, Step] = {k - 1: buy(100)}  # fills at the open of ``bought``
    plan.update({j: sell(100) for j in range(k, len(HOSE_DAYS_2022) - 1)})
    result = run(bars_on(rows), plan, markets_={SYMBOL: markets.get_rulebook("vn.hose")})
    days = [(f.side.value, from_ns(f.ts_ns).astimezone(ICT).date()) for f in result.fills]
    assert days == [("buy", bought), ("sell", VSD_2022[bought][0])]


@pytest.mark.parametrize(
    ("bought", "first_sell", "early"),
    [
        (
            date(2022, 8, 24),
            datetime(2022, 8, 29, 9, 45, tzinfo=ICT),  # T+3: settled after the close of 26/8
            "(T+3 on vn.hose, 2022-08-26; next shares sellable from 2022-08-29)",
        ),
        (
            date(2022, 8, 25),
            datetime(2022, 8, 29, 13, 30, tzinfo=ICT),  # first afternoon bar of T+2
            "(T+2 on vn.hose, 2022-08-29; next shares sellable from 2022-08-29 13:00)",
        ),
    ],
)
def test_intraday_cut_over_sells_from_the_documented_release(
    bought: date, first_sell: datetime, early: str
):
    days = [d for d in HOSE_DAYS_2022 if date(2022, 8, 24) <= d <= date(2022, 8, 31)]
    bars = intraday_bars(days)
    k = days.index(bought) * len(SLOTS)
    plan: dict[int, Step] = {k: buy(100)}  # fills in the 10:30 bar of ``bought``
    plan.update({j: sell(100) for j in range(k + 1, len(bars) - 1)})
    result = run(bars, plan, markets_={SYMBOL: markets.get_rulebook("vn.hose")})
    assert local_fills(result, "buy") == [datetime.combine(bought, time(10, 30), tzinfo=ICT)]
    assert local_fills(result, "sell")[0] == first_sell
    assert any(early in reason for reason in rejections(result))


@pytest.mark.parametrize(
    ("source", "first_sell"),
    [
        (markets.get_rulebook("vn.hose"), time(13, 30)),
        (markets.get_market("vn.hose"), time(13, 30)),
        (vn_rules(), time(9, 45)),  # generic fixture: no release time, sellable from the open
    ],
    ids=["hose-book", "hose-profile", "test.vn"],
)
def test_t_plus_2_shares_bought_intraday_sell_from_the_afternoon_on_hose(
    source: MarketRules | Rulebook, first_sell: time
):
    # R15 probe: bought in the 10:30 bar of Mon 2026-11-02; a sell is sent on every later bar.
    days = [date(2026, 11, d) for d in (2, 3, 4, 5, 6)]
    bars = intraday_bars(days)
    plan: dict[int, Step] = {0: buy(100)}
    plan.update({j: sell(100) for j in range(1, len(bars) - 1)})
    result = run(bars, plan, markets_={SYMBOL: source})
    assert local_fills(result, "buy") == [datetime(2026, 11, 2, 10, 30, tzinfo=ICT)]
    assert local_fills(result, "sell")[0] == datetime.combine(
        date(2026, 11, 4), first_sell, tzinfo=ICT
    )


def test_settled_shares_still_sell_in_the_morning_a_new_lot_waits_for_13h():
    days = [date(2026, 11, d) for d in (2, 3, 4, 5, 6)]
    bars = intraday_bars(days)
    # index = 5 * day + slot; slots 09:45, 10:30, 11:30, 13:30, 14:30
    plan: dict[int, Step] = {
        0: buy(100),  # Mon 10:30: lot A, sellable Wed 13:00
        10: buy(100),  # Wed 10:30: lot B, sellable Fri 13:00
        19: sell(200),  # tried Fri 09:45: only lot A is settled
        20: sell(100),  # tried Fri 10:30: lot A sells
        21: sell(100),  # tried Fri 11:30: lot B is still locked
        22: sell(100),  # tried Fri 13:30: lot B has been released
    }
    result = run(bars, plan, markets_={SYMBOL: markets.get_market("vn.hose")})
    assert local_fills(result, "sell") == [
        datetime(2026, 11, 6, 10, 30, tzinfo=ICT),
        datetime(2026, 11, 6, 13, 30, tzinfo=ICT),
    ]
    assert rejections(result) == [
        "selling 200 but only 100 shares are settled "
        "(T+2 on vn.hose, 2026-11-06; next shares sellable from 2026-11-06 13:00)",
        "selling 100 but only 0 shares are settled "
        "(T+2 on vn.hose, 2026-11-06; next shares sellable from 2026-11-06 13:00)",
    ]
    assert result.final_positions == ()


def test_sale_proceeds_of_the_cut_over_settle_t_plus_2():
    # 49,000 bought Tue 23/8 (T+3: sellable Fri 26/8) and sold Fri 26/8: the proceeds settle on
    # Tue 30/8 under the cut-over (T+2), not Wed 31/8.  A buy they fund is refused on Mon 29/8
    # and filled on Tue 30/8.
    rows = [(day, 20_000, 20_000, 20_000, 20_000) for day in HOSE_DAYS_2022]
    plan: dict[int, Step] = {0: buy(49_000), 3: sell(49_000), 4: buy(49_000), 5: buy(49_000)}
    result = run(
        bars_on(rows),
        plan,
        markets_={SYMBOL: markets.get_rulebook("vn.hose")},
        cash_settlement=CashSettlement(),
    )
    settles = VSD_2022[date(2022, 8, 26)][0]
    assert settles == HOSE_DAYS_2022[6]
    days = [(f.side.value, from_ns(f.ts_ns).astimezone(ICT).date()) for f in result.fills]
    assert days == [
        ("buy", date(2022, 8, 23)),
        ("sell", date(2022, 8, 26)),
        ("buy", settles),
    ]
    state, reason = status(result, 3)
    assert state is OrderStatus.REJECTED and reason.startswith("insufficient settled cash")
    assert result.unsettled[5] > 0 and result.unsettled[6] == 0  # released on 30/8


@pytest.mark.parametrize("bought", sorted(VSD_2022))
def test_trap_bench_oracle_settles_the_cut_over_by_buy_date(bought: date):
    first_sell = VSD_2022[bought][0]
    lag = HOSE_DAYS_2022.index(first_sell) - HOSE_DAYS_2022.index(bought)
    assert settlement_on(bought) == lag


def test_fees_follow_the_rule_version_in_force():
    cheap = vn_rules(fees=FeeSchedule(commission_bps=D(10)))
    dear = vn_rules(fees=FeeSchedule(commission_bps=D(50)))
    book = Rulebook(
        "test.vn",
        [RuleVersion(date(2026, 1, 1), cheap), RuleVersion(date(2026, 11, 12), dear)],
    )
    plan: dict[int, Step] = {0: buy(100), 3: buy(100)}
    result = run(bars_on(flat_days(MON, 8)), plan, markets_={SYMBOL: book})
    notional = D(100) * D(10_000)
    assert [f.fee for f in result.fills] == [notional * D(10) / 10_000, notional * D(50) / 10_000]


def test_a_bar_before_the_first_version_is_an_error_naming_its_date():
    book = Rulebook("test.vn", [RuleVersion(date(2026, 11, 12), vn_rules())])
    with pytest.raises(ValueError, match="first version is effective 2026-11-12"):
        run(bars_on(flat_days(MON, 6)), {}, markets_={SYMBOL: book})


def test_a_single_version_rulebook_behaves_like_plain_rules():
    rules = vn_rules()
    rows = [
        (MON, 10_000, 10_000, 10_000, 10_000),
        (MON + timedelta(days=1), 10_700, 10_700, 10_700, 10_700),  # locked up
        (MON + timedelta(days=2), 10_700, 10_900, 10_500, 10_600),
        (MON + timedelta(days=3), 10_600, 10_700, 10_500, 10_650),
    ]
    plan: dict[int, Step] = {0: buy(300)}
    plain = run(bars_on(rows), plan, markets_={SYMBOL: rules})
    booked = run(bars_on(rows), plan, markets_={SYMBOL: Rulebook.single(rules)})
    assert fills(plain) == fills(booked) == [("buy", D(300), D(10_700))]
    assert plain.equity == booked.equity


def test_currency_is_validated_over_every_version():
    usd = vn_rules(currency="USD")
    with pytest.raises(ValueError, match="currency changes"):
        Rulebook(
            "test.vn",
            [RuleVersion(date(2026, 1, 1), vn_rules()), RuleVersion(date(2026, 6, 1), usd)],
        )
    book = Rulebook.single(usd)
    with pytest.raises(ValueError, match="does not match"):
        run(bars_on(flat_days(MON, 3)), {}, markets_={SYMBOL: book})


# --------------------------------------------------------------------------- HNX -> HOSE


def test_hnx_to_hose_transfer_switches_band_and_ticks_on_2026_12_28():
    book = hnx_to_hose()
    d = date
    rows = [
        (d(2026, 12, 22), 20_000, 20_000, 20_000, 20_000),
        (d(2026, 12, 23), 20_500, 21_900, 19_900, 20_000),  # last HNX session
        (d(2026, 12, 28), 20_000, 20_000, 20_000, 20_000),  # first HOSE session
        (d(2026, 12, 29), 20_000, 21_500, 20_000, 21_000),
    ]
    ids: dict[str, int] = {}

    def remember(label: str, step: Step) -> Step:
        def go(ctx: Context) -> None:
            ids[label] = step(ctx)  # type: ignore[assignment]

        return go

    plan: dict[int, Step] = {
        # HNX day: band +-10% around 20,000 allows 21,800; tick 100 snaps nothing here
        0: remember("hnx", lambda ctx: ctx.order(SYMBOL, D(100), limit=D(21_800))),
        # submitted on the last HNX day, first checked on the first HOSE day: band +-7%
        1: remember("hose_band", lambda ctx: ctx.order(SYMBOL, D(100), limit=D(21_800))),
        # HOSE day: the tick ladder is 50 above 10,000, so 20,975 snaps down to 20,950
        2: remember("hose_tick", lambda ctx: ctx.order(SYMBOL, D(100), limit=D(20_975))),
    }
    result = run(bars_on(rows), plan, markets_={SYMBOL: book}, max_leverage=D(5))
    assert status(result, ids["hnx"])[0] is OrderStatus.FILLED
    state, reason = status(result, ids["hose_band"])
    assert state is OrderStatus.REJECTED and "outside the daily band [18600, 21400]" in reason
    tick_order = next(r for r in result.orders if r.order.id == ids["hose_tick"])
    assert tick_order.order.limit_price == D(20_950)
    assert [r.id for r in (book.at(d(2026, 12, 23)).rules, book.at(d(2026, 12, 28)).rules)] == [
        "vn.hnx",
        "vn.hose",
    ]


def test_hnx_band_and_ticks_before_the_transfer_differ_from_hose():
    book = hnx_to_hose()
    hnx, hose = book.at(date(2026, 12, 23)).rules, book.at(date(2026, 12, 28)).rules
    assert hnx.band is not None and hose.band is not None
    assert (hnx.band.pct, hose.band.pct) == (D("0.10"), D("0.07"))
    assert hnx.ticks.tick(D(20_000)) == D(100) and hose.ticks.tick(D(20_000)) == D(50)


# --------------------------------------------------------------------------- wide band


def _wide_rules() -> MarketRules:
    return vn_rules(wide_band=PriceBand(D("0.20")), wide_band_after_days=25)


def _gap_rows(first: date, second: date) -> list[tuple[date, int, int, int, int]]:
    return [
        (first, 10_000, 10_000, 10_000, 10_000),
        (second, 11_800, 11_900, 11_700, 11_800),
    ]


def test_wide_band_applies_on_the_first_bar_after_a_25_trading_day_gap():
    rules = _wide_rules()
    first = MON
    cal = rules.calendar
    after_gap = cal.add_trading_days(first, 26)  # 25 trading days missed in between
    just_short = cal.add_trading_days(first, 25)  # 24 missed
    plan: dict[int, Step] = {0: buy(100, limit=D(11_800))}

    wide = run(bars_on(_gap_rows(first, after_gap)), plan, markets_={SYMBOL: rules})
    assert fills(wide) == [("buy", D(100), D(11_800))]

    short = run(bars_on(_gap_rows(first, just_short)), plan, markets_={SYMBOL: rules})
    (record,) = short.orders
    assert record.status is OrderStatus.REJECTED
    assert "outside the daily band [9300, 10700]" in record.reason


def test_wide_band_applies_on_a_first_listing_day_when_the_universe_says_so():
    rules = _wide_rules()
    listing = date(2026, 11, 10)
    universe = Universe([Listing(SYMBOL, "test.vn", start=listing)])
    rows = [
        (MON, 10_000, 10_000, 10_000, 10_000),  # a reference close before the listing day
        (listing, 11_800, 11_900, 11_700, 11_800),
        (listing + timedelta(days=1), 11_800, 11_900, 11_700, 11_800),
    ]
    plan: dict[int, Step] = {0: buy(100, limit=D(11_800)), 1: buy(100, limit=D(13_000))}
    result = run(bars_on(rows), plan, markets_={SYMBOL: rules}, universe=universe)
    first, second = result.orders
    assert first.status is OrderStatus.FILLED
    assert second.status is OrderStatus.REJECTED and "outside the daily band" in second.reason


def test_vn_profiles_carry_the_wide_band_and_price_limits_agree():
    from vietquant.markets import vn

    for market_id, pct in vn.FIRST_DAY_BAND_PCT.items():
        rules = markets.get_market(market_id)
        assert rules.wide_band is not None and rules.wide_band.pct == pct
        assert rules.describe()["wide_band_pct"] == str(pct)
        ref = D(20_000) if market_id != "vn.vn30f" else D(1_800)
        assert vn.price_limits(rules, ref, first_day=True) == rules.limits(ref, wide=True)
        expected = {"vn.vn30f": None, "vn.upcom": 26}.get(market_id, 25)
        assert rules.wide_band_after_days == expected


@pytest.mark.parametrize(
    ("market_id", "needed"), [("vn.hose", 25), ("vn.hnx", 25), ("vn.upcom", 26)]
)
def test_the_wide_band_needs_25_missed_days_on_hose_and_hnx_and_more_than_25_on_upcom(
    market_id: str, needed: int
):
    # HOSE/HNX: suspended "từ hai mươi lăm (25) ngày ... trở lên"; UPCoM (Decision 23/2026
    # art. 19(2)(b)): no trade "trên 25 ngày giao dịch liên tiếp"
    book = markets.get_rulebook(market_id)
    rules = book.at(date(2026, 6, 1)).rules
    reference = D(20_000)
    ceiling = rules.limits(reference)[1]
    above = ceiling + rules.ticks.tick(ceiling)  # outside the normal band, inside the wide one
    assert above <= rules.limits(reference, wide=True)[1]
    first = date(2026, 6, 1)
    plan: dict[int, Step] = {0: buy(100, limit=above)}
    for missed, wide in ((needed - 1, False), (needed, True)):
        back = rules.calendar.add_trading_days(first, missed + 1)
        rows = [(first, 20_000, 20_000, 20_000, 20_000), (back, *(int(above),) * 4)]
        result = run(bars_on(rows), plan, markets_={SYMBOL: book})
        (record,) = result.orders
        if wide:
            assert record.status is OrderStatus.FILLED, (missed, record.reason)
        else:
            assert (
                record.status is OrderStatus.REJECTED and "outside the daily band" in record.reason
            )


# --------------------------------------------------------------------------- universe


def test_an_order_for_an_unlisted_symbol_is_rejected_with_the_date():
    universe = Universe([Listing(SYMBOL, "vn.hose", start=date(2026, 11, 12))])
    ids: dict[str, int] = {}
    plan: dict[int, Step] = {
        0: lambda ctx: ids.__setitem__("early", ctx.order(SYMBOL, D(100))),  # trades Nov 10
        3: lambda ctx: ids.__setitem__("later", ctx.order(SYMBOL, D(100))),  # trades Nov 13
    }
    result = run(bars_on(flat_days(MON, 6)), plan, universe=universe)
    assert status(result, ids["early"]) == (
        OrderStatus.REJECTED,
        "AAA not listed on 2026-11-10",
    )
    assert status(result, ids["later"])[0] is OrderStatus.FILLED
    assert "1 order(s) rejected: AAA not listed on 2026-11-10" in result.warnings


def _held_through_delisting(delist_value: D | None, end: date, days: int = 6) -> BacktestResult:
    universe = Universe(
        [Listing(SYMBOL, "vn.hose", start=date(2026, 1, 1), end=end, delist_value=delist_value)]
    )
    rows = flat_days(MON, days)
    return run(bars_on(rows), {0: buy(1000)}, universe=universe)


def test_delisting_at_zero_is_a_total_loss_by_a_synthetic_fill():
    result = _held_through_delisting(D(0), date(2026, 11, 12))
    buy_fill, last = result.fills
    assert (last.side.value, last.quantity, last.price, last.fee) == ("sell", D(1000), D(0), D(0))
    # liquidated at the first bar dated on or after the end (Nov 12); the whole stake is lost
    assert last.ts_ns == to_ns(datetime(2026, 11, 12, tzinfo=UTC))
    assert result.final_positions == ()
    assert result.cash[-1] == CASH - buy_fill.quantity * buy_fill.price
    assert result.equity[-1] == result.cash[-1]
    record = result.orders[-1]
    assert (record.order.tag, record.status, record.reason) == (
        "delisting",
        OrderStatus.FILLED,
        "delisted",
    )
    assert any("AAA delisted on 2026-11-12" in w for w in result.warnings)
    assert not any("no delisting payoff supplied" in w for w in result.warnings)
    # equity fell on the delisting bar, not before
    idx = result.timestamps.index(last.ts_ns)
    assert result.equity[idx - 1] == CASH and result.equity[idx] < CASH


def test_delisting_without_a_value_closes_at_the_last_close():
    rows = [
        (
            MON + timedelta(days=i),
            10_000 + 100 * i,
            10_000 + 100 * i,
            10_000 + 100 * i,
            10_000 + 100 * i,
        )
        for i in range(6)
    ]
    universe = Universe(
        [Listing(SYMBOL, "vn.hose", start=date(2026, 1, 1), end=date(2026, 11, 13))]
    )
    result = run(bars_on(rows), {0: buy(1000)}, universe=universe)
    last = result.fills[-1]
    # the last close before the first bar dated Nov 13 is Nov 12's: 10,300
    assert (last.side.value, last.price, last.fee) == ("sell", D(10_300), D(0))
    assert any("no delisting payoff supplied" in w for w in result.warnings)
    assert result.cash[-1] == CASH - D(1000) * D(10_100) + D(1000) * D(10_300)


def test_delisting_after_the_data_ends_closes_at_the_end_of_data():
    result = _held_through_delisting(D(5_000), date(2026, 12, 31), days=4)
    last = result.fills[-1]
    assert (last.side.value, last.price) == ("sell", D(5_000))
    assert last.ts_ns == result.timestamps[-1]
    assert result.equity[-1] == result.cash[-1] < CASH  # the final equity point shows the loss
    assert result.final_positions == ()


def test_first_hose_session_after_the_move_takes_board_lots_only():
    # HOSE notice 2026-12-11: last HNX session 23/12, no trading 24-25/12, first HOSE session
    # 28/12 in board lots by order matching only; odd lots again from 29/12
    days = [date(2026, 12, d) for d in (22, 23, 28, 29, 30)]
    rows = [(d, 20_000, 20_000, 20_000, 20_000) for d in days]
    book = hnx_to_hose()
    # an order sent on a bar trades in the next session: after 23/12 that is the first HOSE one
    odd = run(bars_on(rows), {1: buy(50), 2: buy(50), 3: buy(50)}, markets_={SYMBOL: book})
    assert "not a multiple" in status(odd, 1)[1]  # checked on arrival on 28/12
    assert "below one lot (100)" in status(odd, 2)[1]  # rounding at entry on 28/12
    assert [t.date() for t in local_fills(odd, "buy")] == [date(2026, 12, 30)]
    # Without entry rounding the order encounters the lot rule only at the next session.
    exact = run(bars_on(rows), {2: buy(50)}, markets_={SYMBOL: book}, rounding="reject")
    assert [t.date() for t in local_fills(exact, "buy")] == [date(2026, 12, 29)]
    board = run(bars_on(rows), {1: buy(100)}, markets_={SYMBOL: book})
    assert [t.date() for t in local_fills(board, "buy")] == [date(2026, 12, 28)]
    # no stock stays on HNX: vn.hnx rejects the same order on 28/12 and names HOSE
    stays = run(bars_on(rows), {1: buy(50)}, markets_={SYMBOL: markets.get_rulebook("vn.hnx")})
    assert not stays.fills
    assert "no share is listed on HNX any more" in status(stays, 1)[1]
    assert "HOSE:SHS" in status(stays, 1)[1]
    halt = book.at(date(2026, 12, 24))
    assert halt.rules is markets.get_market("vn.hnx") and halt.suspended


def test_moving_symbol_halts_even_when_vendor_supplies_bars_and_no_negotiated_first_day():
    from vietquant.backtest.boards import Boards, NegotiatedBoard

    days = [date(2026, 12, d) for d in (23, 24, 25, 28, 29)]
    bars = bars_on([(d, 20_000, 20_000, 20_000, 20_000) for d in days])
    book = hnx_to_hose()
    result = run(bars, {0: buy(100), 1: buy(100)}, markets_={SYMBOL: book})
    assert not set(local.date() for local in local_fills(result, "buy")) & set(days[1:3])
    # both orders first meet 24/12: the suspension ends, so they wait and fill on HOSE on 28/12
    assert [local.date() for local in local_fills(result, "buy")] == [days[3]] * 2
    assert all(status(result, i)[0] is OrderStatus.FILLED for i in (1, 2))
    stays = run(bars, {0: buy(100)}, markets_={SYMBOL: markets.get_rulebook("vn.hnx")})
    assert not stays.fills and "suspended on 2026-12-24" in status(stays, 1)[1]
    negotiated = buy(20_000, type="negotiated", limit=D(20_000))
    trading = run(
        [bars[0], *bars[3:]],
        {0: negotiated, 1: negotiated},
        markets_={SYMBOL: book},
        boards=Boards(negotiated=NegotiatedBoard()),
    )
    assert any("matching-only" in reason for reason in rejections(trading))
    assert [local.date() for local in local_fills(trading, "buy")] == [days[4]]


def test_a_venue_transfer_is_not_a_delisting():
    universe = Universe(
        [
            Listing(SYMBOL, "vn.hnx", start=date(2026, 1, 1), end=date(2026, 11, 12)),
            Listing(SYMBOL, "vn.hose", start=date(2026, 11, 12)),
        ]
    )
    result = run(bars_on(flat_days(MON, 5)), {0: buy(100)}, universe=universe)
    assert len(result.fills) == 1 and len(result.final_positions) == 1


class _Spy(Strategy):
    name = "spy"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[tuple[str, ...], tuple[str, ...], bool]] = []

    def on_bar(self, ctx: Context) -> None:
        self.seen.append((ctx.members("VN30"), ctx.listed(), ctx.is_listed(SYMBOL)))


def test_context_exposes_point_in_time_members_listings_and_membership():
    universe = Universe(
        [
            Listing(SYMBOL, "vn.hose", start=date(2026, 1, 1), end=date(2026, 11, 12)),
            Listing("BBB", "vn.hose", start=date(2026, 11, 11)),
        ],
        [
            Membership("VN30", SYMBOL, start=date(2026, 1, 1), end=date(2026, 11, 12)),
            Membership("VN30", "BBB", start=date(2026, 11, 12)),
        ],
    )
    spy = _Spy()
    data = MarketData.from_bars(bars_on(flat_days(MON, 5)))
    config = BacktestConfig(initial_cash=CASH, base_currency="VND", universe=universe)
    run_backtest(data, {SYMBOL: instrument()}, spy, config)
    assert spy.seen == [
        ((SYMBOL,), (SYMBOL,), True),  # Nov 9
        ((SYMBOL,), (SYMBOL,), True),  # Nov 10
        ((SYMBOL,), (SYMBOL, "BBB"), True),  # Nov 11
        (("BBB",), ("BBB",), False),  # Nov 12: AAA's spells end, BBB joins the index
        (("BBB",), ("BBB",), False),  # Nov 13
    ]


def test_context_universe_calls_need_a_universe():
    spy = _Spy()
    data = MarketData.from_bars(bars_on(flat_days(MON, 2)))
    config = BacktestConfig(initial_cash=CASH, base_currency="VND")
    with pytest.raises(RuntimeError, match="no universe"):
        run_backtest(data, {SYMBOL: instrument()}, spy, config)


# ------------------------------------------------------------------ bonus share listing lag


def test_bonus_shares_cannot_be_sold_before_their_listing_date():
    action = CorporateAction(
        SYMBOL,
        date(2026, 11, 11),
        ActionType.STOCK_DIVIDEND,
        D("0.5"),
        listing_date=date(2026, 11, 16),
    )
    rows = [(MON + timedelta(days=i), 10_000, 10_000, 10_000, 10_000) for i in range(2)] + [
        (MON + timedelta(days=i), 6_660, 6_670, 6_650, 6_660) for i in range(2, 10)
    ]
    ids: dict[str, int] = {}
    plan: dict[int, Step] = {
        0: buy(1000),  # fills Nov 10
        2: lambda ctx: ids.__setitem__("all", ctx.order(SYMBOL, D(-1500))),  # Nov 12: 500 locked
        3: lambda ctx: ids.__setitem__("old", ctx.order(SYMBOL, D(-1000))),  # Nov 13: old shares
        6: lambda ctx: ids.__setitem__("bonus", ctx.order(SYMBOL, D(-500))),  # Nov 16: listed
    }
    result = run(bars_on(rows), plan, corporate_actions=(action,))
    state, reason = status(result, ids["all"])
    assert state is OrderStatus.REJECTED
    assert "only 1000 shares are listed (bonus shares list on 2026-11-16" in reason
    assert status(result, ids["old"])[0] is OrderStatus.FILLED
    assert status(result, ids["bonus"])[0] is OrderStatus.FILLED
    assert result.final_positions == ()


def test_listing_date_validation():
    ex = date(2026, 11, 11)
    with pytest.raises(ValueError, match="on or after ex_date"):
        CorporateAction(SYMBOL, ex, ActionType.SPLIT, D(2), listing_date=date(2026, 11, 10))
    with pytest.raises(ValueError, match="do not take a listing_date"):
        CorporateAction(SYMBOL, ex, ActionType.CASH_DIVIDEND, D(100), listing_date=ex)


# --------------------------------------------------------------------------- futures margin


def _futures_run(rules: MarketRules, contracts: int) -> BacktestResult:
    rows = flat_days(MON, 3, price=1_800)
    inst = Instrument(
        SYMBOL,
        currency="VND",
        tick_size=D("0.1"),
        lot_size=D(1),
        multiplier=D(100_000),
    )
    return run(bars_on(rows), {0: buy(contracts)}, markets_={SYMBOL: rules}, inst=inst)


def test_vn30f_margin_allows_about_5_8_times_notional_at_max_leverage_1():
    rules = markets.get_market("vn.vn30f")
    notional_per_contract = D(1_800) * D(100_000)
    # equity 1e9 / (0.17 * 180e6) = 32.7 contracts: 32 pass, 33 do not
    ok = _futures_run(rules, 32)
    assert ok.fills and ok.fills[0].quantity == D(32)
    assert ok.fills[0].quantity * notional_per_contract / CASH > D("5.7")
    too_big = _futures_run(rules, 33)
    (record,) = too_big.orders
    assert record.status is OrderStatus.REJECTED and record.reason == "leverage limit exceeded"
    assert not too_big.fills


def test_without_margin_the_same_futures_position_is_refused():
    plain = replace(markets.get_market("vn.vn30f"), margin=None)
    (record,) = _futures_run(plain, 32).orders
    assert record.status is OrderStatus.REJECTED and record.reason == "leverage limit exceeded"
