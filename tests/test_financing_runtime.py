"""Runtime accounting parity: the live ledger applies the same financing, cash-advance and
margin-call rules as the bar engine, checked by replaying the engine's own fills."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from zoneinfo import ZoneInfo

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.financing import CashSettlement, Financing, FundingSchedule, RateSeries
from vietquant.backtest.margin import MarginPolicy, MarginRequest
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Fill, Instrument, Side, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets import get_market
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.events import FillEvent

HOSE = get_market("vn.hose")
ICT = ZoneInfo("Asia/Ho_Chi_Minh")
START = date(2026, 1, 5)
NS_HOUR = 3_600_000_000_000


def day_ns(day: date) -> int:
    return to_ns(datetime.combine(day, time(0), tzinfo=UTC))


def bars(symbol: str, closes: list[int], *, step_days: int = 1, ts: list[int] | None = None):
    out, previous = [], D(closes[0])
    for i, c in enumerate(closes):
        close = D(c)
        stamp = ts[i] if ts else day_ns(START + timedelta(days=i * step_days))
        out.append(
            Bar(
                symbol, stamp, previous, max(previous, close), min(previous, close), close, D(10**9)
            )
        )
        previous = close
    return MarketData.from_bars(out)


class Scripted(Strategy):
    name = "scripted"

    def __init__(self, plan: dict) -> None:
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


def engine(data: MarketData, plan: dict, **config: object) -> BacktestResult:
    cfg = BacktestConfig(initial_cash=D(100_000), **config)  # type: ignore[arg-type]
    return run_backtest(data, {"AAA": Instrument("AAA", tick_size=D("1e-9"))}, Scripted(plan), cfg)


def replay(account: Accounting, fill: Fill) -> None:
    account.apply_fill(
        FillEvent(
            ts_event=fill.ts_ns,
            ts_init=fill.ts_ns,
            client_order_id=str(fill.order_id),
            instrument=fill.symbol,
            side=fill.side,
            price=fill.price,
            quantity=fill.quantity,
            fee=fill.fee,
        )
    )


def ledger(rules=HOSE, cash: int = 100_000) -> Accounting:
    return Accounting(D(cash), "VND", lambda instrument: rules)


def date_of(ts_ns: int) -> date:
    return from_ns(ts_ns).date()


def test_margin_interest_and_borrow_fees_match_the_engine() -> None:
    data = bars("AAA", [100] * 5, step_days=7)
    fin = Financing(
        margin_apr=RateSeries(D("0.12")),
        borrow={"AAA": RateSeries(D("0.03"))},
        cash_apr=RateSeries(D("0.02")),
    )
    result = engine(
        data, {0: lambda ctx: ctx.order("AAA", D(1500))}, max_leverage=D(2), financing=fin
    )
    account = ledger()
    account.mark("AAA", D(100))
    for i in range(1, 5):
        last = date_of(result.timestamps[i - 1])
        account.accrue_financing(fin, last, date_of(result.timestamps[i]), result.timestamps[i])
        if i == 1:
            replay(account, result.fills[0])  # the bar-1 fill comes after the day's accrual
        assert account.cash == result.cash[i]
    assert account.financing_net == sum((e.amount for e in result.ledger), D(0))
    assert account.equity == result.equity[-1]

    shorts = engine(data, {0: lambda ctx: ctx.order("AAA", D(-100))}, financing=fin)
    account = ledger()
    account.mark("AAA", D(100))
    for i in range(1, 5):
        last, today = date_of(shorts.timestamps[i - 1]), date_of(shorts.timestamps[i])
        account.accrue_financing(fin, last, today, shorts.timestamps[i])
        if i == 1:
            replay(account, shorts.fills[0])
        assert account.cash == pytest.approx(shorts.cash[i], abs=D("1e-18"))
    assert account.equity == pytest.approx(shorts.equity[-1], abs=D("1e-18"))


def test_a_same_day_or_backwards_date_accrues_nothing() -> None:
    account = ledger(cash=0)
    account.cash = D(-1000)
    fin = Financing(margin_apr=RateSeries(D("0.12")))
    assert account.accrue_financing(fin, date(2026, 1, 5), date(2026, 1, 5), 0) == []
    assert account.accrue_financing(fin, date(2026, 1, 6), date(2026, 1, 5), 0) == []
    assert account.cash == -1000


def test_funding_matches_the_engine() -> None:
    stamps = [day_ns(START) + k * 8 * NS_HOUR for k in range(5)]
    schedule = FundingSchedule(rate=D("0.0001"))
    data = bars("AAA", [100] * 5, ts=stamps)
    result = engine(
        data,
        {0: lambda ctx: ctx.order("AAA", D(10))},
        financing=Financing(funding={"AAA": schedule}),
    )
    account = ledger()
    account.mark("AAA", D(100))
    replay(account, result.fills[0])
    for i in range(2, 5):
        account.settle_funding("AAA", D("0.0001"), stamps[i])
    assert account.cash == result.cash[-1]
    assert account.settle_funding("AAA", D("0.0001"), 0) != []
    assert ledger().settle_funding("AAA", D("0.0001"), 0) == []


def _hose_bars(symbol: str, days: list[date]) -> list[Bar]:
    p = D(20_000)
    return [Bar(symbol, day_ns(d), p, p, p, p, D(10**9)) for d in days]


def test_cash_advance_matches_the_engine() -> None:
    days = list(HOSE.calendar.trading_days(date(2026, 3, 2), date(2026, 3, 20)))[:10]
    data = MarketData.from_bars(_hose_bars("AAA", days) + _hose_bars("BBB", days))

    def rotate(ctx: Context) -> None:
        ctx.order("AAA", D(-1000))
        ctx.order("BBB", D(900))

    apr = D("0.12")
    cfg = BacktestConfig(
        initial_cash=D(20_000_000),
        base_currency="VND",
        cost=ZeroCost(),
        markets={"AAA": HOSE, "BBB": HOSE},
        cash_settlement=CashSettlement(advance_fee_apr=apr),
    )
    instruments = {
        s: Instrument(s, currency="VND", tick_size=D(10), lot_size=D(100)) for s in ("AAA", "BBB")
    }
    plan = {0: lambda ctx: ctx.order("AAA", D(1000)), 3: rotate}
    result = run_backtest(data, instruments, Scripted(plan), cfg)
    buy_aaa, sell_aaa, buy_bbb = result.fills

    account = Accounting(D(20_000_000), "VND", lambda instrument: HOSE)
    replay(account, buy_aaa)
    assert account.unsettled_cash == 0
    replay(account, sell_aaa)
    assert account.unsettled_cash == D(20_000_000)  # the same T+2 proceeds the engine holds
    assert account.buying_power == 0
    need = buy_bbb.quantity * buy_bbb.price
    advanced, fee = account.advance_cash("BBB", need, apr, sell_aaa.ts_ns)
    assert advanced == need / (1 - apr * 4 / 365)
    assert fee == [e.amount for e in result.ledger if e.kind == "advance_fee"][0] * -1
    replay(account, buy_bbb)
    assert account.cash == pytest.approx(result.cash[4], abs=D("1e-18"))
    assert account.unsettled_cash == result.unsettled[4]
    assert account.advance_fees == fee
    # the remaining proceeds settle at Tue Mar 10 00:00 venue time, like the engine's lot
    due = to_ns(datetime.combine(date(2026, 3, 10), time(0), tzinfo=ICT))
    account.on_time(due - 1)
    assert account.unsettled_cash == result.unsettled[4]
    account.on_time(due)
    assert account.unsettled_cash == 0 == result.unsettled[6]
    assert account.advance_cash("BBB", D(1), apr, due) == (0, 0)  # nothing left to advance


def test_advance_cannot_cover_more_than_the_lots_net_of_fee() -> None:
    account = ledger(cash=0)
    day = to_ns(datetime(2026, 3, 6, tzinfo=UTC))
    account.apply_fill(
        FillEvent(
            ts_event=day,
            ts_init=day,
            client_order_id="c",
            instrument="AAA",
            side=Side.BUY,
            price=D(20_000),
            quantity=D(100),
        )
    )
    account.apply_fill(
        FillEvent(
            ts_event=day,
            ts_init=day,
            client_order_id="d",
            instrument="AAA",
            side=Side.SELL,
            price=D(20_000),
            quantity=D(100),
        )
    )
    proceeds = D(2_000_000)
    advanced, fee = account.advance_cash("AAA", proceeds, D("0.12"), day)
    assert advanced == proceeds  # the whole lot is drawn...
    f = D("0.12") * 4 / 365
    assert advanced - fee == proceeds * (1 - f)  # ...and yields less than was asked for
    assert account.unsettled_cash == 0


# ------------------------------------------------------------------------- margin call


POLICY = MarginPolicy(initial=D("0.5"), maintenance=D("0.3"), warn=D("0.1"), buffer=D("0.1"))
DECLINE = [100, 100, 80, 75, 74, 72, 70, 70]


class Levered(Strategy):
    name = "levered"

    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    def on_start(self, ctx: Context) -> None:
        self.n = 0

    def on_bar(self, ctx: Context) -> None:
        self.n += 1
        if self.n == 1:
            ctx.order("AAA", D(2000))


def test_margin_state_and_forced_orders_match_the_engine() -> None:
    data = bars("AAA", DECLINE)
    cfg = BacktestConfig(initial_cash=D(100_000), margin=POLICY)
    result = run_backtest(data, {"AAA": Instrument("AAA", tick_size=D("1e-9"))}, Levered(), cfg)
    rules = replace(
        HOSE, lot_size=D(1), odd_lot_allowed=True, settlement_days=0, sell_unsettled=True
    )
    account = ledger(rules)
    replay(account, result.fills[0])
    states = []
    for close in DECLINE[1:]:
        account.mark("AAA", D(close))
        states.append(account.margin_status(POLICY).state)
    assert states == ["ok", "ok", "ok", "warning", "warning", "call", "call"]
    kinds = {e.kind: result.timestamps.index(e.ts_ns) for e in result.margin_events}
    assert kinds["warning"] == 4 and kinds["call"] == 6  # the same bars as the engine
    account.mark("AAA", D(70))
    requests = account.liquidation_requests(POLICY)
    forced = [f for f in result.fills if f.side is Side.SELL]
    assert requests == [MarginRequest("AAA", Side.SELL, forced[0].quantity)]
    status = account.margin_status(POLICY)
    assert status.equity == result.equity[6] and status.maintenance_requirement == D(42_000)


def test_futures_use_the_rule_margin_for_the_requirement() -> None:
    fut = get_market("vn.vn30f")
    account = Accounting(D(10**9), "VND", lambda instrument: fut)
    account.apply_fill(
        FillEvent(
            ts_event=0,
            ts_init=0,
            client_order_id="c",
            instrument="FUT",
            side=Side.BUY,
            price=D(1800),
            quantity=D(10),
        )
    )
    policy = MarginPolicy(futures_maintenance_ratio=D("0.8"))
    (item,) = account.margin_items(policy)
    assert item.maintenance == fut.margin * D("0.8")
    notional = D(10) * D(1800) * D(100_000)
    assert account.margin_status(policy).maintenance_requirement == notional * item.maintenance
    account.mark("FUT", D(1700))  # a loss of 100 points x 10 x 100k = 100M on 1e9 of cash
    assert account.margin_status(policy).state == "ok"
    with pytest.raises(ValueError, match="maintenance"):
        MarginPolicy(initial=D("0.1"), maintenance=D("0.2"))
