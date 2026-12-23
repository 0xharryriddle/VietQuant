"""Order boards in the bar engine: PLO, negotiated, odd lots, hedging, reject_prob, baskets.

Oracles are hand-computed fills per rule, a brute force over small baskets and an independent
re-computation of the seeded rejection draw."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from vietquant import markets
from vietquant.backtest.boards import (
    BlockFill,
    BoardRuntime,
    Boards,
    HedgeBook,
    NegotiatedBoard,
    OddLotBoard,
    PloBoard,
)
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BarExecutionModel, FixedBpsSlippage
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, Side, to_ns
from vietquant.data.bars import MarketData

D = Decimal
Step = Callable[[Context], object]
START = date(2026, 11, 9)  # a Monday, well after the listing days of the synthetic series


def _stamp(i: int) -> int:
    day = START
    n = 0
    while True:
        if day.weekday() < 5:
            if n == i:
                return to_ns(datetime(day.year, day.month, day.day, tzinfo=UTC))
            n += 1
        day += timedelta(days=1)


def bars_of(symbol: str, rows: list[tuple], vol: int | list[int] = 10**6) -> list[Bar]:
    vols = vol if isinstance(vol, list) else [vol] * len(rows)
    return [
        Bar(symbol, _stamp(i), D(o), D(h), D(low), D(c), D(v))
        for i, ((o, h, low, c), v) in enumerate(zip(rows, vols, strict=True))
    ]


class Plan(Strategy):
    """Runs ``steps[i](ctx)`` on bar ``i`` and keeps what the steps return."""

    name = "plan"

    def __init__(self, steps: dict[int, Step]) -> None:
        super().__init__()
        self.steps = steps
        self.i = -1
        self.out: dict[int, object] = {}

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        step = self.steps.get(self.i)
        if step is not None:
            self.out[self.i] = step(ctx)


def inst(symbol: str = "AAA", **kw: object) -> Instrument:
    fields: dict[str, object] = {"currency": "VND", "tick_size": D(1), "lot_size": D(1)}
    return Instrument(symbol, **{**fields, **kw})  # type: ignore[arg-type]


def run(
    rows: list[tuple],
    steps: dict[int, Step],
    market: str | None = "vn.hose",
    *,
    vol: int | list[int] = 10**6,
    cash: int = 10**10,
    instrument: Instrument | None = None,
    **config: object,
) -> BacktestResult:
    markets_arg = {} if market is None else {"AAA": markets.get_market(market)}
    return run_backtest(
        MarketData.from_bars(bars_of("AAA", rows, vol)),
        {"AAA": instrument or inst()},
        Plan(steps),
        BacktestConfig(initial_cash=D(cash), base_currency="VND", markets=markets_arg, **config),  # type: ignore[arg-type]
    )


FLAT = (10_000, 10_000, 10_000, 10_000)
DAY1 = (10_000, 10_200, 9_900, 10_100)
DAY2 = (10_100, 10_200, 10_000, 10_150)
HOSE = markets.get_market("vn.hose")


def first(result: BacktestResult):
    return result.orders[0]


# --------------------------------------------------------------------------------------- PLO


def test_plo_fills_at_the_closing_price_without_slippage_and_with_board_fees() -> None:
    result = run(
        [FLAT, DAY1, DAY2],
        {0: lambda c: c.order("AAA", D(200), type="plo")},
        "vn.hnx",
        boards=Boards(plo=PloBoard()),
        slippage=FixedBpsSlippage(D(500)),
    )
    (fill,) = result.fills
    assert (fill.price, fill.quantity) == (D(10_100), D(200))  # the day-1 close
    assert fill.fee == D(200) * D(10_100) * D("0.0015")  # 15 bps commission, as a board trade
    assert first(result).status is OrderStatus.FILLED


def test_plo_is_hnx_only_opt_in_and_board_lots_only() -> None:
    plo = {0: lambda c: c.order("AAA", D(200), type="plo")}
    on = Boards(plo=PloBoard())
    hose = first(run([FLAT, DAY1], plo, "vn.hose", boards=on))
    assert hose.status is OrderStatus.REJECTED and "not supported by vn.hose" in hose.reason
    off = first(run([FLAT, DAY1], plo, "vn.hnx"))
    assert off.status is OrderStatus.REJECTED and "PLO orders are off" in off.reason
    odd = first(
        run([FLAT, DAY1], {0: lambda c: c.order("AAA", D(50), type="plo")}, "vn.hnx", boards=on)
    )
    assert odd.status is OrderStatus.REJECTED and "board lots only" in odd.reason
    bare = first(run([FLAT, DAY1], plo, None, boards=on))
    assert bare.status is OrderStatus.REJECTED and "market rules" in bare.reason


def test_plo_has_no_counter_order_when_the_day_closed_at_the_ceiling() -> None:
    locked = (11_000, 11_000, 11_000, 11_000)  # +10% on HNX: locked at the ceiling
    buy = run(
        [FLAT, locked, DAY2],
        {0: lambda c: c.order("AAA", D(200), type="plo", tif="day")},
        "vn.hnx",
        boards=Boards(plo=PloBoard()),
    )
    assert not buy.fills and first(buy).status is OrderStatus.EXPIRED


def test_plo_participation_cap_is_per_bar_and_resting_remainder_fills_next_day() -> None:
    result = run(
        [FLAT, DAY1, DAY2],
        {0: lambda c: c.order("AAA", D(200), type="plo")},
        "vn.hnx",
        vol=1_000,
        boards=Boards(plo=PloBoard(participation=D("0.1"))),
    )
    assert [(f.quantity, f.price) for f in result.fills] == [
        (D(100), D(10_100)),
        (D(100), D(10_150)),
    ]


# --------------------------------------------------------------------------- negotiated


NEG = Boards(negotiated=NegotiatedBoard())


def neg(qty: int, price: int, **kw: object) -> Step:
    return lambda c: c.order("AAA", D(qty), limit=D(price), type="negotiated", **kw)


def test_negotiated_fills_at_the_agreed_price_with_the_board_fee_and_tax_rules() -> None:
    result = run([FLAT, DAY1], {0: neg(20_000, 10_050)}, boards=NEG)
    (fill,) = result.fills
    assert (fill.price, fill.quantity) == (D(10_050), D(20_000))  # 1 VND step, not the 50 tick
    assert fill.fee == HOSE.fees.fee(Side.BUY, D(20_000), D(10_050), D(1)) == D(301_500)


def test_negotiated_minimum_band_and_switch() -> None:
    small = first(run([FLAT, DAY1], {0: neg(10_000, 10_000)}, boards=NEG))
    assert (
        small.status is OrderStatus.REJECTED and "below the vn.hose minimum 20000" in small.reason
    )
    hnx = run([FLAT, DAY1], {0: neg(5_000, 10_000)}, "vn.hnx", boards=NEG)
    assert len(hnx.fills) == 1  # HNX minimum is 5,000
    band = first(run([FLAT, DAY1], {0: neg(20_000, 11_000)}, boards=NEG))
    assert band.status is OrderStatus.REJECTED and "outside the daily band" in band.reason
    off = first(run([FLAT, DAY1], {0: neg(20_000, 10_000)}))
    assert off.status is OrderStatus.REJECTED and "negotiated orders are off" in off.reason
    custom = Boards(negotiated=NegotiatedBoard(min_quantity={"vn.hose": D(100)}))
    assert len(run([FLAT, DAY1], {0: neg(100, 10_000)}, boards=custom).fills) == 1


def test_negotiated_counterparty_discount_and_size_cap() -> None:
    # day 1 opens at 10,000; a buy with a 100 bps counterparty needs at least 10,100
    board = Boards(negotiated=NegotiatedBoard(block=BlockFill(discount_bps=D(100))))
    below = run([FLAT, DAY1, DAY2], {0: neg(20_000, 10_099)}, boards=board)
    assert not below.fills
    exact = run([FLAT, DAY1], {0: neg(20_000, 10_100)}, boards=board)
    assert [f.price for f in exact.fills] == [D(10_100)]
    # a sell needs at most open * 0.99 = 9,900
    sell = lambda price: run(  # noqa: E731
        [FLAT, DAY1],
        {0: lambda c: c.order("AAA", D(-20_000), limit=D(price), type="negotiated")},
        boards=board,
        initial_positions={"AAA": (D(30_000), D(10_000))},
    )
    assert not sell(9_901).fills
    (hit,) = sell(9_900).fills
    assert hit.fee == HOSE.fees.fee(Side.SELL, D(20_000), D(9_900), D(1))  # includes the sale tax
    # cap_adv 1%: 10,000 of the 1,000,000 bar volume per bar, the rest on the next bar
    capped = Boards(negotiated=NegotiatedBoard(block=BlockFill(cap_adv=D("0.01"))))
    result = run([FLAT, DAY1, DAY2], {0: neg(20_000, 10_200)}, boards=capped)
    assert [f.quantity for f in result.fills] == [D(10_000), D(10_000)]


def test_negotiated_trades_do_not_use_the_boards_volume_participation() -> None:
    steps = {0: lambda c: (c.order("AAA", D(1_000)), neg(20_000, 10_050)(c))}
    result = run([FLAT, DAY1], steps, vol=2_000, boards=NEG, max_participation=D("0.5"))
    assert sorted(f.quantity for f in result.fills) == [D(1_000), D(20_000)]


def test_negotiated_listing_day_and_step_checks() -> None:
    runtime = BoardRuntime(NEG, BarExecutionModel())
    day = SimpleNamespace(matching_only=False, listing_day=False, wide=False, reference=D(10_000))
    assert runtime.negotiated_issue(D(20_000), D(10_000), HOSE, day) is None
    first_day = SimpleNamespace(matching_only=False, listing_day=True, wide=False, reference=None)
    assert "first listing day" in runtime.negotiated_issue(D(20_000), D(10_000), HOSE, first_day)
    back = SimpleNamespace(matching_only=False, listing_day=False, wide=True, reference=D(10_000))
    assert "25+ day suspension" in runtime.negotiated_issue(D(20_000), D(10_000), HOSE, back)
    assert "step" in runtime.negotiated_issue(D(20_000), D("10000.5"), HOSE, day)


# ---------------------------------------------------------------------------------- odd lots


ODD = Boards(odd_lot=OddLotBoard(discount_bps=D(100)))


def test_odd_lot_board_tape_sits_against_the_order() -> None:
    buy = {0: lambda c: c.order("AAA", D(50), limit=D(9_950))}
    plain = run([FLAT, DAY1], buy)  # today: the main board's low 9,900 reaches the limit
    assert [(f.quantity, f.price) for f in plain.fills] == [(D(50), D(9_950))]
    shifted = run([FLAT, DAY1], buy, boards=ODD)  # the odd-lot tape is 1% higher: low 9,999
    assert not shifted.fills
    reach = run([FLAT, DAY1], {0: lambda c: c.order("AAA", D(50), limit=D(10_000))}, boards=ODD)
    assert [f.price for f in reach.fills] == [D(10_000)]  # at the limit, never worse
    # sells: the tape is 1% lower, high 10,200 -> 10,098
    held = {"initial_positions": {"AAA": (D(50), D(10_000))}}
    sell = lambda limit: run(  # noqa: E731
        [FLAT, DAY1],
        {0: lambda c: c.order("AAA", D(-50), limit=D(limit))},
        boards=ODD,
        **held,  # type: ignore[arg-type]
    )
    assert not sell(10_150).fills
    assert [f.price for f in sell(10_050).fills] == [D(10_050)]


def test_odd_lot_board_has_its_own_liquidity_cap_and_is_limit_only() -> None:
    capped = Boards(odd_lot=OddLotBoard(participation=D("0.05")))
    result = run(
        [FLAT, DAY1, DAY2],
        {0: lambda c: c.order("AAA", D(60), limit=D(10_100))},
        vol=1_000,
        boards=capped,
    )
    assert [f.quantity for f in result.fills] == [D(50), D(10)]  # 5% of 1,000 per bar
    market = first(run([FLAT, DAY1], {0: lambda c: c.order("AAA", D(50))}, boards=capped))
    assert market.status is OrderStatus.REJECTED and "limit only" in market.reason


def test_a_venue_without_odd_lots_still_rejects_them() -> None:
    from dataclasses import replace

    rules = replace(HOSE, odd_lot_allowed=False)
    result = run_backtest(
        MarketData.from_bars(bars_of("AAA", [FLAT, DAY1])),
        {"AAA": inst()},
        Plan({0: lambda c: c.order("AAA", D(50), limit=D(10_000))}),
        BacktestConfig(
            initial_cash=D(10**9), base_currency="VND", markets={"AAA": rules}, boards=ODD
        ),
    )
    assert first(result).status is OrderStatus.REJECTED
    assert "below one lot" in first(result).reason


# ----------------------------------------------------------------------------------- hedging


FUT = markets.get_market("vn.vn30f")
FUT_INST = inst(tick_size=D("0.1"), multiplier=D(100_000))
FUT_ROWS = (
    [(1_300, 1_305, 1_295, 1_300)] * 2
    + [(1_300, 1_310, 1_290, 1_305)] * 3
    + [(1_305, 1_312, 1_300, 1_310)] * 2
)


def fut(steps: dict[int, Step], cash: int = 100_000_000, **config: object) -> BacktestResult:
    return run(FUT_ROWS, steps, "vn.vn30f", cash=cash, instrument=FUT_INST, **config)


class Legs:
    def __init__(self) -> None:
        self.seen: list[tuple[Decimal, Decimal]] = []

    def __call__(self, ctx: Context) -> None:
        self.seen.append(ctx.legs("AAA"))


def test_hedging_keeps_separate_legs_and_reduce_only_closes_the_matching_one() -> None:
    legs = Legs()
    steps = {
        0: lambda c: c.order("AAA", D(3)),
        1: lambda c: c.order("AAA", D(-2)),  # a plain sell opens a short leg
        2: legs,
        3: lambda c: c.order("AAA", D(-3), reduce_only=True),  # closes the long leg
        4: legs,
        5: lambda c: c.order("AAA", D(2), reduce_only=True),  # closes the short leg
        6: legs,
    }
    result = fut(steps, cash=300_000_000, oms="hedging")
    assert legs.seen == [(D(3), D(2)), (D(0), D(2)), (D(0), D(0))]
    assert result.hedge_legs == ()
    # flat in the end: the P&L is minus the signed notional of the fills, less fees
    pnl = -sum(f.signed_quantity * f.price * D(100_000) for f in result.fills)
    assert result.equity[-1] == D(300_000_000) + pnl - sum(f.fee for f in result.fills)


def test_netting_default_reduces_the_net_position() -> None:
    legs = Legs()
    steps = {0: lambda c: c.order("AAA", D(3)), 1: lambda c: c.order("AAA", D(-2)), 2: legs}
    result = fut(steps)
    assert legs.seen == [(D(1), D(0))]
    assert result.hedge_legs == ()
    assert "hedge_legs" not in result.to_dict()


def test_hedging_leverage_and_gross_exposure_see_both_legs() -> None:
    # 4 contracts need 4 * 0.17 * 130M = 88.4M of 100M; hedging a plain sell makes it 176.8M
    steps = {0: lambda c: c.order("AAA", D(4)), 1: lambda c: c.order("AAA", D(-4))}
    netting = fut(steps)
    assert [f.side for f in netting.fills] == [Side.BUY, Side.SELL]
    hedged = fut(steps, oms="hedging")
    assert [f.side for f in hedged.fills] == [Side.BUY]
    assert hedged.orders[1].reason == "leverage limit exceeded"
    closing = fut(
        {0: steps[0], 1: lambda c: c.order("AAA", D(-4), reduce_only=True)}, oms="hedging"
    )
    assert [f.side for f in closing.fills] == [Side.BUY, Side.SELL]

    legs = {0: lambda c: c.order("AAA", D(2)), 1: lambda c: c.order("AAA", D(-1))}
    result = fut(legs, cash=300_000_000, oms="hedging")
    assert result.hedge_legs == (("AAA", D(2), D(1)),)
    mark = D(1_310)
    assert result.gross_exposure[-1] == D(3) * mark * D(100_000)  # both legs
    assert result.net_exposure[-1] == D(1) * mark * D(100_000)


def test_hedge_book_realized_and_unrealized_per_leg() -> None:
    book = HedgeBook()
    book.apply("X", Side.BUY, D(2), D(100), D(10))
    book.apply("X", Side.SELL, D(1), D(110), D(10))
    assert book.legs("X") == (D(2), D(1)) and book.overlap("X") == D(2)
    assert book.unrealized("X", D(105), D(10)) == (D(100), D(50))
    book.apply("X", Side.SELL, D(1), D(120), D(10), reduce_only=True)
    assert book.leg("X", Side.BUY).realized == D(200) and book.legs("X") == (D(1), D(1))
    book.apply("X", Side.BUY, D(5), D(90), D(10), reduce_only=True)  # only 1 on the short leg
    assert book.legs("X") == (D(1), D(0)) and book.leg("X", Side.SELL).realized == D(200)


# ------------------------------------------------------------------------------- reject_prob


def _draw(seed: int, order_id: int, ts_ns: int) -> float:
    key = repr((seed, "reject", order_id, ts_ns)).encode()
    return (int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") + 0.5) / 2.0**64


def _one_share_every_bar(n: int) -> dict[int, Step]:
    return {i: (lambda c: c.order("AAA", D(1))) for i in range(n)}


def test_reject_prob_matches_the_independent_draw_and_is_reproducible() -> None:
    n, p, seed = 120, 0.3, 11
    rows = [(100, 101, 99, 100)] * (n + 1)
    result = run(rows, _one_share_every_bar(n), None, cash=10**6, reject_prob=p, reject_seed=seed)
    expected = {o.order.id for o in result.orders if _draw(seed, o.order.id, o.order.ts_ns) < p}
    got = {o.order.id for o in result.orders if o.status is OrderStatus.REJECTED}
    assert got == expected and 15 < len(got) < 60
    assert all("reject_prob" in o.reason for o in result.orders if o.order.id in got)
    again = run(rows, _one_share_every_bar(n), None, cash=10**6, reject_prob=p, reject_seed=seed)
    assert [o.status for o in again.orders] == [o.status for o in result.orders]
    other = run(rows, _one_share_every_bar(n), None, cash=10**6, reject_prob=p, reject_seed=12)
    assert [o.status for o in other.orders] != [o.status for o in result.orders]


def test_reject_prob_bounds_and_default_off() -> None:
    rows = [(100, 101, 99, 100)] * 6
    steps = _one_share_every_bar(5)
    none = run(rows, steps, None, cash=10**6)
    assert all(o.status is OrderStatus.FILLED for o in none.orders)
    every = run(rows, steps, None, cash=10**6, reject_prob=1.0)
    assert all(o.status is OrderStatus.REJECTED for o in every.orders) and not every.fills
    for bad in (-0.1, 1.5, True, "x"):
        with pytest.raises(ValueError, match="reject_prob"):
            BacktestConfig(reject_prob=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oms"):
        BacktestConfig(oms="mirror")


# ---------------------------------------------------------------------------------- baskets


SYMBOLS = ("AAA", "BBB", "CCC")


def basket_run(
    volumes: dict[str, int],
    legs: list[tuple],
    *,
    cash: int = 10**9,
    all_or_none: bool = True,
    tif: str = "gtc",
    rows: int = 4,
    **config: object,
) -> BacktestResult:
    data = MarketData.from_bars(
        [bar for s in SYMBOLS for bar in bars_of(s, [(10, 11, 9, 10)] * rows, volumes[s])]
    )
    return run_backtest(
        data,
        {s: inst(s, tick_size=D(1)) for s in SYMBOLS},
        Plan({0: lambda c: c.basket(legs, all_or_none=all_or_none, tif=tif)}),
        BacktestConfig(initial_cash=D(cash), base_currency="VND", **config),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("volumes", list(itertools.product((100, 2_000), repeat=3)))
def test_all_or_none_basket_brute_force(volumes: tuple[int, int, int]) -> None:
    """A 100-share leg fits when 10% of the bar's volume is at least 100."""
    vols = dict(zip(SYMBOLS, volumes, strict=True))
    legs = [(s, D(100)) for s in SYMBOLS]
    fits = [vols[s] * 0.1 >= 100 for s in SYMBOLS]
    aon = basket_run(vols, legs, max_participation=D("0.1"))
    assert len(aon.fills) == (3 if all(fits) else 0)
    assert {f.ts_ns for f in aon.fills} <= {_stamp(1)}  # every leg on the same bar
    loose = basket_run(vols, legs, all_or_none=False, max_participation=D("0.1"))
    full = sorted(f.symbol for f in loose.fills if f.quantity == 100)
    assert full == sorted(s for s, ok in zip(SYMBOLS, fits, strict=True) if ok)  # others: slices


def test_all_or_none_basket_lapses_together_when_it_is_not_a_resting_order() -> None:
    vols = {"AAA": 2_000, "BBB": 100, "CCC": 2_000}
    legs = [(s, D(100)) for s in SYMBOLS]
    result = basket_run(vols, legs, tif="day", max_participation=D("0.1"))
    assert not result.fills
    assert {o.status for o in result.orders} == {OrderStatus.EXPIRED}


def test_basket_leg_rejection_ends_the_whole_basket() -> None:
    vols = dict.fromkeys(SYMBOLS, 10**6)
    result = basket_run(vols, [("AAA", D(100)), ("BBB", D(-50))], allow_short=False)
    assert not result.fills
    status = {o.order.symbol: o for o in result.orders}
    assert status["BBB"].status is OrderStatus.REJECTED
    assert status["AAA"].status is OrderStatus.CANCELLED and "rejected" in status["AAA"].reason
    assert result.baskets[0].status == "rejected"


def test_all_or_none_basket_checks_risk_against_the_earlier_legs() -> None:
    vols = dict.fromkeys(SYMBOLS, 10**6)
    legs = [("AAA", D(100)), ("BBB", D(100))]  # 1,000 each at 10: alone fine, together 2,000
    both = basket_run(vols, legs, cash=1_500)
    assert not both.fills
    reasons = {o.reason for o in both.orders}
    assert "leverage limit exceeded" in reasons
    loose = basket_run(vols, legs, cash=1_500, all_or_none=False)
    assert [f.symbol for f in loose.fills] == ["AAA"]


def test_basket_report_combines_the_legs_pnl_net_of_fees() -> None:
    data = MarketData.from_bars(
        bars_of("AAA", [(10, 10, 10, 10), (10, 12, 10, 12), (12, 12, 12, 12)])
        + bars_of("BBB", [(20, 20, 20, 20), (20, 20, 18, 18), (18, 18, 18, 18)])
    )
    steps = {0: lambda c: c.basket([("AAA", D(100)), ("BBB", D(-50))])}
    result = run_backtest(
        data,
        {s: inst(s) for s in ("AAA", "BBB")},
        Plan(steps),
        BacktestConfig(initial_cash=D(10**6), base_currency="VND", cost=_bps(10)),
    )
    (report,) = result.baskets
    assert report.status == "filled" and report.all_or_none
    fees = D(100) * D(10) * D("0.001") + D(50) * D(20) * D("0.001")
    assert report.fees == fees
    assert report.cost == D(100) * 10 - D(50) * 20  # net cash paid for the fills
    # long 100 AAA from 10 to 12, short 50 BBB from 20 to 18
    assert report.pnl == D(200) + D(100) - fees
    assert result.to_dict()["baskets"][0]["pnl"] == str(report.pnl)


def _bps(bps: int):
    from vietquant.backtest.execution import BpsCommission

    return BpsCommission(D(bps))


def test_basket_input_validation() -> None:
    vols = dict.fromkeys(SYMBOLS, 10**6)
    with pytest.raises(ValueError, match="rounds to zero"):
        basket_run(
            vols,
            [("AAA", D("0.2"))],
        )
    with pytest.raises(ValueError, match="at least one leg"):
        basket_run(vols, [])
    with pytest.raises(ValueError, match="unknown symbol"):
        basket_run(vols, [("ZZZ", D(1))])


def test_hedged_legs_both_carry_margin() -> None:
    from vietquant.backtest.futures_lifecycle import FuturesConfig
    from vietquant.backtest.margin import MarginPolicy

    steps = {0: lambda c: c.order("AAA", D(2)), 1: lambda c: c.order("AAA", D(-2))}
    kwargs = {
        "futures": FuturesConfig(auto_expiry=False),
        "margin": MarginPolicy(initial=D("0.17"), maintenance=D("0.17")),
    }
    hedged = fut(steps, cash=95_000_000, oms="hedging", **kwargs)
    netted = fut(steps, cash=95_000_000, **kwargs)
    assert [f.side for f in hedged.fills] == [Side.BUY, Side.SELL]
    assert not netted.margin_events  # net flat: nothing to margin
    # 4 contracts: maintenance 88.4M against 95M of equity is inside the 10% warning band
    assert {e.kind for e in hedged.margin_events} == {"warning"}


def test_target_orders_under_hedging_close_the_opposite_leg_first() -> None:
    legs = Legs()
    steps = {
        0: lambda c: c.order("AAA", D(3)),
        1: lambda c: c.order("AAA", D(-2)),  # explicit plain sell: opens a short leg
        2: legs,
        3: lambda c: c.order_target_quantity("AAA", D(0)),  # net 1 -> 0: closes 1 of the long leg
        4: legs,
        5: lambda c: c.order_target_quantity("AAA", D(-2)),  # net 0 -> -2: closes 2 more long
        6: legs,
    }
    result = fut(steps, cash=300_000_000, oms="hedging")
    assert legs.seen == [(D(3), D(2)), (D(2), D(2)), (D(0), D(2))]
    closing = [o for o in result.orders if o.order.reduce_only]
    assert [o.order.quantity for o in closing] == [D(1), D(2)]
    assert result.hedge_legs == (("AAA", D(0), D(2)),)


def test_sma_crossover_under_hedging_equals_netting() -> None:
    from vietquant.backtest.strategy import SmaCrossover
    from vietquant.data.bars import synthetic_universe

    instruments, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2025, 1, 1, tzinfo=UTC), periods=250, seed=5
    )

    def go(oms: str) -> BacktestResult:
        return run_backtest(
            MarketData.from_bars(bars),
            instruments,
            SmaCrossover(),
            BacktestConfig(initial_cash=D(10**6), oms=oms),
        )

    netting, hedging = go("netting"), go("hedging")
    assert len(netting.fills) > 4
    assert [(f.symbol, f.side, f.quantity, f.price, f.fee) for f in hedging.fills] == [
        (f.symbol, f.side, f.quantity, f.price, f.fee) for f in netting.fills
    ]
    assert hedging.equity == netting.equity
    assert [o.reason for o in hedging.orders] == [o.reason for o in netting.orders]
