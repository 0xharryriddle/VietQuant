"""Node financing / margin: a replayed runtime books the same interest, borrow fees, funding,
margin calls and liquidation fee as the bar engine on the same bars."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.financing import Financing, FundingSchedule, RateSeries
from vietquant.backtest.margin import MarginPolicy
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import Strategy as RuntimeStrategy
from vietquant.runtime.venues.sim import SimulatedVenue

START = date(2026, 1, 5)
NS_HOUR = 3_600_000_000_000
INSTR = Instrument("AAA", tick_size=D("1e-9"))
ID = "SIM:AAA"


def day_ns(day: date) -> int:
    return to_ns(datetime.combine(day, time(0), tzinfo=UTC))


def make_bars(closes: list[int], stamps: list[int]) -> MarketData:
    out, previous = [], D(closes[0])
    for close_i, ts in zip(closes, stamps, strict=True):
        close = D(close_i)
        out.append(
            Bar("AAA", ts, previous, max(previous, close), min(previous, close), close, D(10**9))
        )
        previous = close
    return MarketData.from_bars(out)


def daily(closes: list[int], step_days: int = 1) -> MarketData:
    return make_bars(
        closes, [day_ns(START + timedelta(days=i * step_days)) for i in range(len(closes))]
    )


class Opening(Strategy):
    """Bar-engine strategy: order ``quantity`` on the first bar."""

    name = "opening"

    def __init__(self, quantity: int) -> None:
        super().__init__(quantity=quantity)
        self.quantity = quantity
        self._done = False

    def on_start(self, ctx: Context) -> None:
        self._done = False

    def on_bar(self, ctx: Context) -> None:
        if not self._done:
            self._done = True
            ctx.order("AAA", D(self.quantity))


class RuntimeOpening(RuntimeStrategy):
    name = "opening"

    def __init__(self, quantity: int) -> None:
        super().__init__(None, [ID])
        self.quantity = quantity
        self._done = False

    def on_bar(self, event) -> None:
        if not self._done:
            self._done = True
            side = Side.BUY if self.quantity > 0 else Side.SELL
            self.submit(ID, side, abs(self.quantity))


def run_engine(data: MarketData, quantity: int, **config):
    cfg = BacktestConfig(initial_cash=D(100_000), max_leverage=D(2), **config)
    return run_backtest(data, {"AAA": INSTR}, Opening(quantity), cfg)


def run_runtime(
    data: MarketData, quantity: int, *, interval: str = "1d", financing=None, margin=None
) -> Runtime:
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    venue = SimulatedVenue(rules.__getitem__, max_leverage=D(2))
    rt = Runtime(
        rules=rules,
        venue=venue,
        initial_cash=D(100_000),
        currency="USD",
        financing=financing,
        margin=margin,
    )
    rt.add_strategy(RuntimeOpening(quantity))
    rt.run(bar_events(data, interval=interval))
    return rt


def test_margin_interest_is_hand_computed_and_matches_the_engine() -> None:
    data = daily([100] * 5, step_days=7)
    fin_engine = Financing(margin_apr=RateSeries(D("0.12")))
    fin_runtime = Financing(margin_apr=RateSeries(D("0.12")))
    # 1500 shares at 100 on 100 000 cash: the loan is 50 000 from bar 1 on; each weekly roll
    # accrues loan * 0.12 * 7 / 365 and capitalises it (negative cash grows).
    loan = D(50_000)
    expected = []
    for _ in range(3):  # rolls at bars 2, 3, 4
        loan += loan * D("0.12") * 7 / 365
        expected.append(-loan)
    rt = run_runtime(data, 1500, financing=fin_runtime)
    assert rt.accounting.cash == expected[-1]
    assert abs(rt.accounting.financing_net - (expected[-1] + 50_000)) < D("1e-15")
    assert rt.accounting.financing_net == sum(e.amount for e in rt.account_ops.entries)
    result = run_engine(data, 1500, financing=fin_engine)
    assert rt.accounting.cash == result.cash[-1]
    assert [e for _, e in rt.equity_curve] == list(result.equity)
    # identity: equity = initial + realized + unrealized - fees + financing
    acct = rt.accounting
    rebuilt = (
        acct.initial_cash
        + acct.realized_pnl
        + acct.unrealized_pnl
        - acct.fees_paid
        + acct.financing_net
    )
    assert abs(acct.equity - rebuilt) < D("1e-15")


def test_borrow_fee_and_cash_interest_match_the_engine() -> None:
    data = daily([100] * 5, step_days=7)
    fin = Financing(
        cash_apr=RateSeries(D("0.02")),
        borrow={"AAA": RateSeries(D("0.03"))},
    )
    result = run_engine(data, -100, financing=fin)
    rt = run_runtime(
        data,
        -100,
        financing=Financing(cash_apr=RateSeries(D("0.02")), borrow={ID: RateSeries(D("0.03"))}),
    )
    assert rt.accounting.cash == result.cash[-1]
    assert [e for _, e in rt.equity_curve] == list(result.equity)
    assert rt.accounting.financing_net != 0


def test_funding_settles_on_the_carried_position_like_the_engine() -> None:
    stamps = [day_ns(START) + i * 4 * NS_HOUR for i in range(13)]
    data = make_bars([100, 100, 102, 101, 104, 103, 103, 105, 107, 106, 106, 108, 109], stamps)
    schedule = FundingSchedule(rate=D("0.001"), interval_hours=8)
    result = run_engine(data, 10, financing=Financing(funding={"AAA": schedule}))
    rt = run_runtime(
        data, 10, interval="4h", financing=Financing(funding={ID: FundingSchedule(rate=D("0.001"))})
    )
    assert rt.accounting.cash == result.cash[-1]
    assert [e for _, e in rt.equity_curve] == list(result.equity)
    kinds = {e.kind for e in rt.account_ops.entries}
    assert kinds == {"funding"}
    # 10 contracts carried from bar 1; a settlement every 8 h pays 10 * close * 0.001 (longs pay)
    amounts = [e.amount for e in rt.account_ops.entries]
    assert amounts == [-D(10) * D(c) * D("0.001") for c in (102, 104, 103, 107, 106, 109)]


def test_margin_call_liquidates_with_the_engine_orders_and_fee() -> None:
    data = daily([100, 100, 70, 40, 40, 40, 40])
    policy = MarginPolicy(
        initial=D("0.5"),
        maintenance=D("0.3"),
        warn=D("0.1"),
        buffer=D("0.1"),
        liquidation_fee_rate=D("0.01"),
    )
    result = run_engine(data, 1500, margin=policy)
    assert any(e.kind == "liquidation" for e in result.margin_events)
    rt = run_runtime(data, 1500, margin=policy)
    got = [(f.side, f.quantity, f.price, f.ts_init) for f in rt.cache.fills()]
    want = [(f.side, f.quantity, f.price, f.ts_ns) for f in result.fills]
    assert got == want
    assert len(got) >= 2  # the entry and at least one forced sale
    assert rt.accounting.cash == result.cash[-1]
    assert [e for _, e in rt.equity_curve] == list(result.equity)
    assert [(e.kind, e.ts_ns) for e in rt.account_ops.margin_events] == [
        (e.kind, e.ts_ns) for e in result.margin_events
    ]
    assert any(o.state.value == "filled" for o in rt.cache.orders())
    tagged = [o for o in rt.oms._orders.values() if o.tags.get("exit_reason") == "margin_call"]
    assert tagged
    assert all(o.spec is not None and o.spec.reduce_only for o in tagged)
    fee_total = sum(e.amount for e in rt.account_ops.entries if e.kind == "liquidation_fee")
    assert fee_total < 0


def test_a_flat_account_has_no_margin_orders() -> None:
    data = daily([100] * 6)
    rt = run_runtime(data, 100, margin=MarginPolicy())
    assert rt.account_ops.margin_events == []
    assert all(o.tags.get("exit_reason") != "margin_call" for o in rt.oms._orders.values())


def _node_config(**extra) -> dict:
    cfg = {
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "replay": {
            "synthetic": {
                "symbols": ["AAA"],
                "periods": 30,
                "seed": 3,
                "start": "2026-01-05T00:00:00+00:00",
                "period_ns": 7 * 86_400_000_000_000,
            }
        },
        "venue": {"type": "sim", "max_leverage": "3"},
        "strategies": [{"name": "bar:buy_and_hold", "instruments": ["SIM:AAA"]}],
    }
    cfg.update(extra)
    return cfg


def test_node_config_enables_financing_and_reports_it() -> None:
    node = TradingNode(
        _node_config(financing={"margin_apr": "0.2", "borrow": {"AAA": "0.05"}}, margin={})
    )
    assert node.runtime.account_ops is not None
    assert "SIM:AAA" in node.runtime.account_ops.financing.borrow
    result = node.run()
    summary = result.summary()
    assert "financing_net" in summary
    assert D(summary["financing_net"]) == result.financing_net

    plain = TradingNode(_node_config()).run().summary()
    assert "financing_net" not in plain


@pytest.mark.parametrize(
    ("block", "fragment"),
    [
        ({"financing": {"cash_settlement": True}}, "financing.cash_settlement"),
        ({"financing": {"locate": {"AAA": "100"}}}, "financing.locate"),
        ({"financing": {"margin_apr": "-1"}}, "financing"),
        ({"financing": {"borrow": {"ZZZ": "0.1"}}}, "financing.borrow"),
        ({"margin": {"initial": "5"}}, "margin"),
        ({"margin": {"bogus": 1}}, "margin"),
    ],
)
def test_node_financing_errors_name_the_key(block: dict, fragment: str) -> None:
    with pytest.raises(NodeConfigError, match=fragment):
        TradingNode(_node_config(**block))
