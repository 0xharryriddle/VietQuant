"""Bar-engine account realism: interest, borrow, funding, cash flows and the margin model.

Every number is checked against a closed form written independently of the engine.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_CEILING
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.financing import CashSettlement, Financing, FundingSchedule, RateSeries
from vietquant.backtest.margin import MarginPolicy, MarginRequest
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, Side, to_ns
from vietquant.data.bars import MarketData

SYM = "AAA"
START = date(2026, 1, 5)
Step = Callable[[Context], object]
NS_HOUR = 3_600_000_000_000


def day_ns(day: date) -> int:
    return to_ns(datetime.combine(day, time(0), tzinfo=UTC))


def make_bars(
    closes: Sequence[int | str],
    *,
    symbol: str = SYM,
    step_days: int = 1,
    ts: Sequence[int] | None = None,
) -> MarketData:
    """Bars whose open is the previous close, so a market order fills at the last close."""
    bars = []
    previous = D(closes[0])
    for i, c in enumerate(closes):
        close = D(c)
        stamp = ts[i] if ts is not None else day_ns(START + timedelta(days=i * step_days))
        bars.append(
            Bar(
                symbol, stamp, previous, max(previous, close), min(previous, close), close, D(10**9)
            )
        )
        previous = close
    return MarketData.from_bars(bars)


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


def run(
    data: MarketData,
    plan: dict[int, Step],
    *,
    strategy: Strategy | None = None,
    cash: int = 100_000,
    symbol: str = SYM,
    **config: object,
) -> BacktestResult:
    cfg = BacktestConfig(initial_cash=D(cash), **config)  # type: ignore[arg-type]
    instrument = Instrument(symbol, tick_size=D("1e-9"))
    return run_backtest(data, {symbol: instrument}, strategy or Scripted(plan), cfg)


def buy(qty: int) -> Step:
    return lambda ctx: ctx.order(SYM, D(qty))


def entries(result: BacktestResult, kind: str) -> list[D]:
    return [e.amount for e in result.ledger if e.kind == kind]


# --------------------------------------------------------------------------- interest


@pytest.mark.parametrize("basis", [365, 360])
def test_margin_interest_is_debt_times_apr_times_days_over_basis(basis: int) -> None:
    data = make_bars([100] * 5, step_days=7)
    apr = D("0.12")
    result = run(
        data,
        {0: buy(1500)},  # 150000 notional on 100000 cash: debt 50000 from bar 1 on
        max_leverage=D(2),
        financing=Financing(margin_apr=RateSeries(apr), day_count=basis),
    )
    assert result.cash[1] == D(-50_000)
    first = D(50_000) * apr * 7 / basis
    assert result.cash[2] == D(-50_000) - first
    second = (D(50_000) + first) * apr * 7 / basis  # interest compounds on the larger debt
    assert result.cash[3] == result.cash[2] - second
    assert entries(result, "margin_interest") == [
        -first,
        -second,
        -(D(50_000) + first + second) * apr * 7 / basis,
    ]
    # a flat price: equity moves by exactly the interest paid
    assert result.equity[2] == result.equity[1] - first


def test_interest_accrues_per_calendar_day_not_per_bar() -> None:
    """Weekends and gaps accrue: 3 daily bars then a 4-day gap."""
    days = [0, 1, 2, 6]
    ts = [day_ns(START + timedelta(days=d)) for d in days]
    data = make_bars([100] * 4, ts=ts)
    result = run(
        data,
        {0: buy(1500)},
        max_leverage=D(2),
        financing=Financing(margin_apr=RateSeries(D("0.10"))),
    )
    flows = entries(result, "margin_interest")
    debt = D(50_000)
    expected = []
    for gap in (1, 4):  # bars 2 and 3 (bar 1 is where the debt appears)
        fee = debt * D("0.10") * gap / 365
        expected.append(-fee)
        debt += fee
    assert flows == expected


def test_cash_interest_is_paid_on_positive_cash() -> None:
    data = make_bars([100] * 3, step_days=7)
    result = run(data, {}, financing=Financing(cash_apr=RateSeries(D("0.05"))))
    first = D(100_000) * D("0.05") * 7 / 365
    assert result.cash[1] == D(100_000) + first
    assert result.cash[2] == result.cash[1] + result.cash[1] * D("0.05") * 7 / 365
    assert result.equity[2] == result.cash[2]


def test_a_dated_rate_series_applies_the_rate_in_force_before_the_period() -> None:
    data = make_bars([100] * 4, step_days=7)
    rate = RateSeries({START: "0.10", START + timedelta(days=14): "0.20"})
    result = run(data, {0: buy(1500)}, max_leverage=D(2), financing=Financing(margin_apr=rate))
    flows = entries(result, "margin_interest")
    debt = D(50_000)
    fee0 = debt * D("0.10") * 7 / 365  # period START+7 -> START+14 uses the rate of START+7: 0.10
    debt += fee0
    fee1 = debt * D("0.20") * 7 / 365  # period START+14 -> START+21: the rate dated START+14
    assert flows == [-fee0, -fee1]


def test_short_borrow_fee_is_market_value_times_rate() -> None:
    data = make_bars([100] * 3, step_days=7)
    result = run(
        data,
        {0: buy(-100)},
        financing=Financing(borrow={SYM: RateSeries(D("0.03"))}),
    )
    fee = D(10_000) * D("0.03") * 7 / 365
    assert entries(result, "borrow_fee") == [-fee]
    assert result.cash[1] == D(110_000)
    assert result.cash[2] == D(110_000) - fee


def test_default_borrow_rate_covers_unlisted_symbols() -> None:
    data = make_bars([100] * 3, step_days=7)
    result = run(data, {0: buy(-100)}, financing=Financing(default_borrow=RateSeries(D("0.02"))))
    assert entries(result, "borrow_fee") == [-(D(10_000) * D("0.02") * 7 / 365)]


def test_locate_limits_the_short_position() -> None:
    data = make_bars([100] * 4)
    refused = run(data, {0: buy(-100)}, financing=Financing(locate={SYM: RateSeries(50)}))
    assert not refused.fills
    assert refused.orders[0].status is OrderStatus.REJECTED
    assert "no borrow available" in refused.orders[0].reason
    allowed = run(data, {0: buy(-50)}, financing=Financing(locate={SYM: RateSeries(50)}))
    assert [f.quantity for f in allowed.fills] == [D(50)]
    # availability is a series: more shares become locatable later
    series = RateSeries({START: 10, START + timedelta(days=2): 200})
    later = run(
        data,
        {0: buy(-100), 2: buy(-100)},
        financing=Financing(locate={SYM: series}),
    )
    statuses = [r.status for r in later.orders]
    assert statuses == [OrderStatus.REJECTED, OrderStatus.FILLED]


def test_funding_sign_and_amount_from_a_scripted_rate_series() -> None:
    stamps = [day_ns(START) + k * 8 * NS_HOUR for k in range(6)]
    data = make_bars([100] * 6, ts=stamps)
    schedule = FundingSchedule({stamps[3]: D("0.0003")}, rate=D("0.0001"), interval_hours=8)
    longs = run(data, {0: buy(10)}, financing=Financing(funding={SYM: schedule}))
    # the position exists from bar 1's fill, so it is charged from bar 2 on (bar 1's event
    # settles before the fill): 10 * 100 * rate
    assert entries(longs, "funding") == [
        D(-1000) * D(r) for r in ("0.0001", "0.0003", "0.0001", "0.0001")
    ]
    shorts = run(data, {0: buy(-10)}, financing=Financing(funding={SYM: schedule}))
    assert entries(shorts, "funding") == [
        D(1000) * D(r) for r in ("0.0001", "0.0003", "0.0001", "0.0001")
    ]
    assert longs.cash[-1] == D(100_000) - 1000 + sum(entries(longs, "funding"), D(0))
    flat = run(data, {}, financing=Financing(funding={SYM: schedule}))
    assert entries(flat, "funding") == []


def test_negative_funding_rates_reverse_the_flow() -> None:
    stamps = [day_ns(START) + k * 8 * NS_HOUR for k in range(4)]
    data = make_bars([100] * 4, ts=stamps)
    schedule = FundingSchedule(rate=D("-0.0002"))
    result = run(data, {0: buy(10)}, financing=Financing(funding={SYM: schedule}))
    assert entries(result, "funding") == [D(1000) * D("0.0002")] * 2


def test_zero_financing_leaves_the_run_bit_identical() -> None:
    data = make_bars([100, 101, 99, 103, 98, 104, 100])
    plan = {0: buy(300), 3: buy(-200), 5: buy(-100)}
    plain = run(data, plan, max_leverage=D(2))
    zero = run(
        data,
        plan,
        max_leverage=D(2),
        financing=Financing(),
        cash_settlement=None,
    )
    assert zero.equity == plain.equity and zero.cash == plain.cash
    assert [(f.price, f.quantity) for f in zero.fills] == [
        (f.price, f.quantity) for f in plain.fills
    ]
    assert zero.ledger == ()


# -------------------------------------------------------------------- cash flows


def test_deposits_are_neutral_to_time_weighted_returns() -> None:
    closes = [100, 100, 110, 121, 121]
    data = make_bars(closes)
    plan = {0: buy(500)}
    base = run(data, plan)
    flow_day = START + timedelta(days=3)
    deposit = run(data, plan, cash_flows={flow_day: D(50_000)})
    assert deposit.equity[3] - base.equity[3] == D(50_000)
    assert deposit.flows == (D(0), D(0), D(0), D(50_000), D(0))
    twr = deposit.returns()
    plain = base.returns()
    assert twr[2] == pytest.approx(plain[2], abs=1e-15)  # the deposit bar earns what it earned
    simple = float(deposit.equity[3] / deposit.equity[2]) - 1
    assert simple > twr[2] + 0.1  # a naive return would call the deposit performance
    assert twr[0] == plain[0] and twr[1] == plain[1]
    # growth of the chain equals the price-only growth of the invested slice
    growth = 1.0
    for r in twr:
        growth *= 1 + r
    assert growth == pytest.approx(float(base.equity[-1] / base.equity[0]), rel=1e-12)


def test_idle_deposit_with_flat_prices_has_zero_return() -> None:
    data = make_bars([100] * 4)
    result = run(data, {}, cash_flows={START + timedelta(days=2): D(25_000)})
    assert result.equity == (D(100_000), D(100_000), D(125_000), D(125_000))
    assert result.returns() == [0.0, 0.0, 0.0]


def test_withdrawal_and_flow_on_a_non_trading_date() -> None:
    data = make_bars([100] * 4, step_days=2)  # bars on days 0, 2, 4, 6
    result = run(
        data,
        {},
        cash_flows={START + timedelta(days=3): D(-10_000)},  # booked at the first bar on/after
    )
    assert result.flows == (D(0), D(0), D(-10_000), D(0))
    assert result.cash[2] == D(90_000)
    assert [e.kind for e in result.ledger] == ["withdrawal"]
    assert result.returns() == [0.0, 0.0, 0.0]


def test_initial_positions_are_valued_at_the_marks_and_sold_against_their_cost() -> None:
    data = make_bars([100, 100, 105, 105])
    held = {SYM: (D(100), D(90))}
    result = run(data, {1: buy(-100)}, initial_positions=held)
    assert result.equity[0] == D(100_000) + D(100) * D(100)
    (final,) = [p for p in result.final_positions] or [None]
    assert final is None or final.quantity == 0
    # sold at the bar-2 open (105): realized against the cost of 90
    sold = result.fills[0]
    assert sold.price == D(100) and sold.quantity == D(100)  # open of bar 2 is the bar-1 close
    held_only = run(data, {}, initial_positions=held)
    assert held_only.final_positions[0].avg_price == D(90)
    assert held_only.final_positions[0].quantity == D(100)
    assert held_only.equity[-1] == D(100_000) + D(100) * D(105)


def test_flow_and_position_config_validation() -> None:
    with pytest.raises(ValueError, match="cash_flows"):
        BacktestConfig(cash_flows={"2026-01-01": D(1)})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="initial_positions"):
        BacktestConfig(initial_positions={SYM: (D(1), D(0))})
    with pytest.raises(ValueError, match="not in the data"):
        run(make_bars([100] * 3), {}, initial_positions={"ZZZ": (D(1), D(1))})
    with pytest.raises(ValueError, match="not in the data"):
        run(make_bars([100] * 3), {}, financing=Financing(borrow={"ZZZ": RateSeries(D("0.01"))}))
    with pytest.raises(ValueError, match="CashSettlement"):
        BacktestConfig(cash_settlement=object())  # type: ignore[arg-type]


# ----------------------------------------------------------------------- margin call


class Levered(Strategy):
    """Buys once, records the margin hooks."""

    name = "levered"

    def __init__(self, quantity: int, call_answer: Callable | None = None) -> None:
        super().__init__()
        self.quantity = quantity
        self.call_answer = call_answer
        self.warnings = 0
        self.calls: list[list[MarginRequest]] = []
        self.bars = 0

    def on_start(self, ctx: Context) -> None:
        self.warnings = 0
        self.calls = []
        self.bars = 0

    def on_bar(self, ctx: Context) -> None:
        self.bars += 1
        if self.bars == 1:
            ctx.order(SYM, D(self.quantity))

    def on_margin_warning(self, ctx: Context) -> None:
        self.warnings += 1

    def on_margin_call(self, ctx: Context, requests: list[MarginRequest]):
        self.calls.append(list(requests))
        return None if self.call_answer is None else self.call_answer(requests)


POLICY = MarginPolicy(initial=D("0.5"), maintenance=D("0.3"), warn=D("0.1"), buffer=D("0.1"))
DECLINE = [100, 100, 80, 75, 74, 72, 70, 70, 70, 70]


def test_margin_call_fires_at_the_closed_form_price_and_restores_the_buffer() -> None:
    data = make_bars(DECLINE)
    strategy = Levered(2000)
    result = run(data, {}, strategy=strategy, margin=POLICY)
    loan, quantity, m, buffer = D(100_000), D(2000), D("0.3"), D("0.1")
    p_star = loan / (quantity * (1 - m))  # 71.428...: (q p - L) / (q p) <= m
    kinds = [(e.kind, i) for e in result.margin_events for i in [result.timestamps.index(e.ts_ns)]]
    call_bar = next(i for k, i in kinds if k == "call")
    closes = [D(c) for c in DECLINE]
    assert closes[call_bar] <= p_star < closes[call_bar - 1]  # the very first bar at or below p*
    assert call_bar == 6
    assert [k for k, _ in kinds] == ["warning", "call", "liquidation"]
    assert kinds[0][1] == 4  # warned at 74 (<= L / (q (1 - m (1 + warn))) = 74.63), not at 75
    assert strategy.warnings == 2  # bars 4 and 5
    # forced order: ceil(q - E / ((1 + buffer) m p)) shares, tagged, filled at the next open
    equity = quantity * closes[call_bar] - loan
    expected = (quantity - equity / ((1 + buffer) * m * closes[call_bar])).to_integral_value(
        rounding=ROUND_CEILING
    )
    forced = [r for r in result.orders if r.order.tag == "margin_call"]
    assert len(forced) == 1 and forced[0].status is OrderStatus.FILLED
    fill = next(f for f in result.fills if f.order_id == forced[0].order.id)
    assert (fill.side, fill.quantity, fill.price) == (Side.SELL, expected, D(70))
    assert result.timestamps.index(fill.ts_ns) == call_bar + 1
    # post-liquidation invariant at the fill price: equity covers (1 + buffer) x maintenance
    held = quantity - expected
    cash = -loan + expected * fill.price
    equity_after = cash + held * fill.price
    assert equity_after >= (1 + buffer) * m * held * fill.price
    assert result.final_positions[0].quantity == held
    assert sum(1 for e in result.margin_events if e.kind == "call") == 1
    assert "1 margin call(s); 1 forced order(s) sent" in result.warnings
    assert strategy.calls == [[MarginRequest(SYM, Side.SELL, expected)]]


def test_strategy_can_replace_the_forced_orders() -> None:
    data = make_bars(DECLINE)
    custom = Levered(2000, call_answer=lambda requests: [MarginRequest(SYM, Side.SELL, D(1000))])
    result = run(data, {}, strategy=custom, margin=POLICY)
    forced = [f for f in result.fills if f.quantity == D(1000)]
    assert len(forced) == 1 and forced[0].side is Side.SELL
    declined = Levered(2000, call_answer=lambda requests: [])
    result = run(data, {}, strategy=declined, margin=POLICY)
    assert [f.quantity for f in result.fills] == [D(2000)]  # nothing was sold
    assert any(e.kind == "unmet" for e in result.margin_events)
    assert "margin call(s) produced no liquidation order" in " ".join(result.warnings)


def test_without_a_margin_model_nothing_is_liquidated() -> None:
    data = make_bars(DECLINE)
    result = run(data, {}, strategy=Levered(2000), max_leverage=D(2))
    assert [f.quantity for f in result.fills] == [D(2000)]
    assert result.margin_events == ()


def test_initial_margin_bounds_the_position_size() -> None:
    data = make_bars([100] * 4)
    accepted = run(data, {}, strategy=Levered(2000), margin=POLICY)  # 0.5 * 200000 <= 100000
    assert accepted.fills and accepted.fills[0].quantity == D(2000)
    rejected = run(data, {}, strategy=Levered(2001), margin=POLICY)
    assert not rejected.fills
    assert rejected.orders[0].status is OrderStatus.REJECTED
    assert rejected.orders[0].reason == "leverage limit exceeded"


def test_with_a_margin_model_ruin_liquidates_instead_of_stopping() -> None:
    crash = [100, 100, 40, 40, 40, 40]
    data = make_bars(crash)
    with_margin = run(data, {}, strategy=Levered(2000), margin=POLICY)
    # bar 2: equity 2000 * 40 - 100000 = -20000 -> forced sale of everything at bar 3's open
    forced = [f for f in with_margin.fills if f.side is Side.SELL]
    assert [(f.quantity, f.price) for f in forced] == [(D(2000), D(40))]
    assert with_margin.final_positions == ()
    assert len(with_margin.equity) == 4  # halts only once flat with equity still <= 0
    assert with_margin.equity[-1] == D(-20_000)
    assert any("equity exhausted" in w for w in with_margin.warnings)
    without = run(data, {}, strategy=Levered(2000), max_leverage=D(2))
    assert len(without.equity) == 3 and without.final_positions[0].quantity == D(2000)


def test_shorts_are_covered_by_a_margin_call() -> None:
    rally = [100, 100, 120, 140, 160, 160, 160]
    data = make_bars(rally)
    # short 1000 at 100 on 100000: V = 100000, initial requirement 0.5 * V
    result = run(data, {}, strategy=Levered(-1000), margin=POLICY, allow_short=True)
    covers = [f for f in result.fills if f.side is Side.BUY]
    assert covers, "the rally must force a cover"
    assert all(r.order.tag == "margin_call" for r in result.orders[1:])
    assert result.final_positions[0].quantity > -1000


def test_liquidation_fee_is_charged_on_forced_notional() -> None:
    data = make_bars(DECLINE)
    fee_policy = MarginPolicy(
        initial=D("0.5"),
        maintenance=D("0.3"),
        warn=D("0.1"),
        buffer=D("0.1"),
        liquidation_fee_rate=D("0.001"),
    )
    result = run(data, {}, strategy=Levered(2000), margin=fee_policy)
    forced = next(f for f in result.fills if f.price == D(70) and f.side is Side.SELL)
    (fee,) = entries(result, "liquidation_fee")
    assert fee == -(forced.quantity * forced.price * D("0.001"))


def test_default_config_has_no_account_options() -> None:
    cfg = BacktestConfig()
    assert cfg.financing is None and cfg.cash_settlement is None and cfg.margin is None
    assert cfg.futures is None and cfg.foreign is None and cfg.statuses is None
    assert not cfg.cash_flows and not cfg.initial_positions
    assert CashSettlement().advance is False
