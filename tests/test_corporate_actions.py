"""Corporate actions: factors, adjusted bars, CSV loading and the engine's ex-date handling."""

from __future__ import annotations

import io
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from vietquant.backtest.portfolio import Portfolio
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Fill, Instrument, OrderStatus, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import (
    ActionType,
    CorporateAction,
    adjust_bars,
    load_actions_csv,
    parse_action,
    price_factor,
)

SYM = "XYZ"
START = date(2026, 1, 5)
CASH = D(10_000_000)
TOL = D("1e-9")
Step = Callable[[Context], object]


def at(day: date, hour: int = 0, tz=UTC) -> int:
    return to_ns(datetime.combine(day, time(hour), tzinfo=tz))


def series(closes: list[int | str], *, symbol: str = SYM, start: date = START) -> MarketData:
    """Daily bars, one per calendar day; open == close so a fill at the open is the prior mark."""
    bars = []
    for i, c in enumerate(closes):
        price = D(c)
        bars.append(
            Bar(symbol, at(start + timedelta(days=i)), price, price + 1, price - 1, price, D(1000))
        )
    return MarketData.from_bars(bars)


def action(kind: ActionType, value: str, ex: date, price: str | None = None) -> CorporateAction:
    return CorporateAction(SYM, ex, kind, D(value), None if price is None else D(price))


def cash_div(value: str, ex: date) -> CorporateAction:
    return action(ActionType.CASH_DIVIDEND, value, ex)


# --------------------------------------------------------------------------- factors and records


@pytest.mark.parametrize(
    ("act", "previous", "expected"),
    [
        (action(ActionType.CASH_DIVIDEND, "10", START), "100", D("0.9")),
        (action(ActionType.STOCK_DIVIDEND, "0.25", START), "100", D("0.8")),
        (action(ActionType.SPLIT, "4", START), "100", D("0.25")),
        (action(ActionType.SPLIT, "0.5", START), "100", D(2)),
        # TERP = (100 + 0.25 * 80) / 1.25 = 96
        (action(ActionType.RIGHTS, "0.25", START, "80"), "100", D("0.96")),
    ],
)
def test_price_factor_follows_the_standard_ratio_formulas(
    act: CorporateAction, previous: str, expected: D
) -> None:
    assert price_factor(act, D(previous)) == expected


def test_price_factor_rejects_impossible_actions() -> None:
    with pytest.raises(ValueError, match="not below the previous close"):
        price_factor(cash_div("100", START), D(100))
    with pytest.raises(ValueError, match="above the previous close"):
        price_factor(action(ActionType.RIGHTS, "0.25", START, "150"), D(100))
    with pytest.raises(ValueError, match="previous_close"):
        price_factor(cash_div("1", START), D(0))


def test_corporate_action_validation() -> None:
    with pytest.raises(ValueError, match="value must be a positive"):
        action(ActionType.SPLIT, "0", START)
    with pytest.raises(ValueError, match="split value 1"):
        action(ActionType.SPLIT, "1", START)
    with pytest.raises(ValueError, match="rights actions require price"):
        action(ActionType.RIGHTS, "0.2", START)
    with pytest.raises(ValueError, match="do not take a price"):
        action(ActionType.CASH_DIVIDEND, "1", START, "5")
    with pytest.raises(TypeError, match="ex_date"):
        CorporateAction(SYM, "2026-01-05", ActionType.SPLIT, D(2))  # type: ignore[arg-type]


def test_csv_loader_accepts_aliases_and_optional_price() -> None:
    text = (
        "symbol,ex_date,type,value,price\n"
        "XYZ,2026-01-08,dividend,500,\n"
        "XYZ,2026-02-01,rights,0.2,15\n\n"
    )
    actions = load_actions_csv(io.StringIO(text))
    assert [(a.type, a.value, a.price) for a in actions] == [
        (ActionType.CASH_DIVIDEND, D(500), None),
        (ActionType.RIGHTS, D("0.2"), D(15)),
    ]
    plain = load_actions_csv(io.StringIO("symbol,ex_date,type,value\nXYZ,2026-01-08,bonus,0.1\n"))
    assert plain[0].type is ActionType.STOCK_DIVIDEND


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("symbol,date,type,value\n", "header must be"),
        ("symbol,ex_date,type,value\nXYZ,2026-01-08,merger,1\n", "type must be one of"),
        ("symbol,ex_date,type,value\nXYZ,08/01/2026,split,2\n", "ex_date must be YYYY-MM-DD"),
        ("symbol,ex_date,type,value\nXYZ,2026-01-08,split,two\n", "decimal numbers"),
        ("symbol,ex_date,type,value\nXYZ,2026-01-08,split\n", "expected 4 columns"),
        ("symbol,ex_date,type,value,price\nXYZ,2026-01-08,rights,0.2,\n", "require price"),
    ],
)
def test_csv_loader_rejects_malformed_rows(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_actions_csv(io.StringIO(text))


def test_parse_action_rejects_unknown_and_missing_fields() -> None:
    with pytest.raises(ValueError, match="unknown fields"):
        parse_action(
            {"symbol": "A", "ex_date": "2026-01-05", "type": "split", "value": "2", "x": 1}
        )
    with pytest.raises(ValueError, match="missing fields"):
        parse_action({"symbol": "A", "type": "split", "value": "2"})


# --------------------------------------------------------------------------- adjusted bars


def test_backward_adjustment_removes_the_ex_date_gap_and_scales_volume() -> None:
    raw = series([100, 102, 104, 52, 53, 54])  # 2-for-1 split on day index 3 (2026-01-08)
    adjusted, factors = adjust_bars(raw, [action(ActionType.SPLIT, "2", date(2026, 1, 8))])
    closes = [b.close for b in (adjusted.bar(SYM, t) for t in raw.timeline)]
    assert closes == [D(50), D(51), D(52), D(52), D(53), D(54)]
    assert factors[SYM] == (D("0.5"),) * 3 + (D(1),) * 3
    first = adjusted.bar(SYM, raw.timeline[0])
    assert (first.volume, first.high, first.low) == (D(2000), D(50.5), D(49.5))
    assert adjusted.bar(SYM, raw.timeline[-1]) == raw.bar(SYM, raw.timeline[-1])


def test_forward_adjustment_anchors_the_first_bar() -> None:
    raw = series([100, 102, 104, 52, 53, 54])
    adjusted, factors = adjust_bars(
        raw, [action(ActionType.SPLIT, "2", date(2026, 1, 8))], method="forward"
    )
    closes = [adjusted.bar(SYM, t).close for t in raw.timeline]
    assert closes == [D(100), D(102), D(104), D(104), D(106), D(108)]
    assert factors[SYM] == (D(1),) * 3 + (D(2),) * 3
    assert adjusted.bar(SYM, raw.timeline[5]).volume == D(500)


def test_actions_compose_across_dates_and_within_a_day() -> None:
    raw = series([100, 100, 90, 45, 45, 45])
    acts = [
        cash_div("10", date(2026, 1, 7)),  # P = 100 -> 0.9
        cash_div("10", date(2026, 1, 8)),
        action(ActionType.SPLIT, "2", date(2026, 1, 8)),
    ]
    _, factors = adjust_bars(raw, acts)
    f1 = D(90 - 10) / D(90)  # dividend on 01-08, P = 90 (the 01-07 close)
    f2 = D(1) / D(2)  # the split then applies to the dividend-adjusted reference
    assert factors[SYM][0] == D("0.9") * f1 * f2
    assert factors[SYM][1] == D("0.9") * f1 * f2
    assert factors[SYM][2] == f1 * f2
    assert factors[SYM][3] == D(1)


def test_adjustment_ignores_actions_without_an_earlier_bar_and_rejects_unknown_symbols() -> None:
    raw = series([100, 101, 102])
    adjusted, factors = adjust_bars(raw, [cash_div("5", START)])  # ex-date == first bar
    assert (
        factors[SYM] == (D(1),) * 3
        and adjusted.series(SYM, "close")[1] == raw.series(SYM, "close")[1]
    )
    stranger = CorporateAction("NOPE", START, ActionType.SPLIT, D(2))
    with pytest.raises(ValueError, match="not in the data: NOPE"):
        adjust_bars(raw, [stranger])
    with pytest.raises(ValueError, match="method must be"):
        adjust_bars(raw, [], method="sideways")


def test_bars_are_dated_in_the_requested_timezone() -> None:
    ict = timezone(timedelta(hours=7))
    # 20:00 UTC on 01-07 is 03:00 on 01-08 in Hanoi, so the bar already trades ex-dividend there.
    bars = [
        Bar(SYM, at(date(2026, 1, 6), 20), D(100), D(100), D(100), D(100)),
        Bar(SYM, at(date(2026, 1, 7), 20), D(90), D(90), D(90), D(90)),
        Bar(SYM, at(date(2026, 1, 8), 20), D(91), D(91), D(91), D(91)),
    ]
    raw = MarketData.from_bars(bars)
    ex = cash_div("10", date(2026, 1, 8))
    _, utc = adjust_bars(raw, [ex])
    _, local = adjust_bars(raw, [ex], tz=ict)
    assert utc[SYM] == (D(80) / D(90),) * 2 + (D(1),)  # two bars precede 01-08, P = 90
    assert local[SYM] == (D("0.9"), D(1), D(1))  # only the first bar precedes 01-08, P = 100


# --------------------------------------------------------------------------- engine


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
    data: MarketData, plan: dict[int, Step], actions: list[CorporateAction], **config: object
) -> BacktestResult:
    cfg = BacktestConfig(initial_cash=CASH, corporate_actions=tuple(actions), **config)  # type: ignore[arg-type]
    # a very fine tick keeps fills on adjusted (off-grid) prices exact
    fine = Instrument(SYM, tick_size=D("1e-18"))
    return run_backtest(data, {SYM: fine}, Scripted(plan), cfg)


def hold(qty: int) -> Step:
    return lambda ctx: ctx.order(SYM, D(qty))


def test_cash_dividend_credits_holders_net_of_withholding_tax() -> None:
    raw = series([100, 100, 100, 98, 98])
    ex = cash_div("2", date(2026, 1, 8))  # idx 3
    plain = run(raw, {0: hold(1000)}, [ex])
    taxed = run(raw, {0: hold(1000)}, [ex], dividend_tax=D("0.05"))
    assert plain.cash[3] - plain.cash[2] == D(2000)
    assert taxed.cash[3] - taxed.cash[2] == D(1900)
    # equity change on the ex bar: price drop 1000 * 2 against the dividend received
    assert plain.equity[3] - plain.equity[2] == D(0)
    assert taxed.equity[3] - taxed.equity[2] == D(-100)
    assert plain.cash[4] == plain.cash[3]  # paid once


def test_short_positions_pay_the_dividend_gross() -> None:
    raw = series([100, 100, 100, 98, 98])
    result = run(
        raw,
        {0: lambda ctx: ctx.order(SYM, D(-100))},
        [cash_div("2", date(2026, 1, 8))],
        dividend_tax=D("0.05"),
    )
    assert result.cash[3] - result.cash[2] == D(-200)
    assert result.equity[3] == result.equity[2]


def test_bonus_shares_keep_value_with_fractions_paid_in_cash() -> None:
    raw = series([110, 110, 110, 100, 100])  # 10% bonus, ex 01-08; 110 / 1.1 = 100
    result = run(raw, {0: hold(105)}, [action(ActionType.STOCK_DIVIDEND, "0.1", date(2026, 1, 8))])
    (position,) = result.final_positions
    assert position.quantity == D(115)  # 115.5 -> 115 whole shares, 0.5 share in cash
    assert abs((result.cash[3] - result.cash[2]) - D(50)) < TOL
    assert abs(result.equity[3] - result.equity[2]) < TOL  # the ex-date changes no wealth
    assert abs(position.avg_price - D(110) / D("1.1")) < TOL


def test_split_and_reverse_split_rescale_the_position_and_cost_basis() -> None:
    raw = series([100, 100, 100, 50, 50])
    result = run(raw, {0: hold(300)}, [action(ActionType.SPLIT, "2", date(2026, 1, 8))])
    (position,) = result.final_positions
    assert (position.quantity, position.avg_price) == (D(600), D(50))
    assert result.cash[3] == result.cash[2]
    reverse = series([100, 100, 100, 200, 200])
    result = run(reverse, {0: hold(101)}, [action(ActionType.SPLIT, "0.5", date(2026, 1, 8))])
    (position,) = result.final_positions
    assert position.quantity == D(50) and result.cash[3] - result.cash[2] == D(100)  # 0.5 * 200
    assert result.equity[3] == result.equity[2]


@pytest.mark.parametrize(
    ("closes", "act", "qty"),
    [
        ([100, 100, 104, 52, 54, 56], action(ActionType.SPLIT, "2", date(2026, 1, 8)), 1000),
        (
            [100, 100, 110, 100, 102, 105],
            action(ActionType.STOCK_DIVIDEND, "0.1", date(2026, 1, 8)),
            1000,
        ),
        ([100, 100, 100, 95, 97, 99], cash_div("10", date(2026, 1, 8)), 900),
    ],
    ids=["split", "bonus", "dividend-reinvested"],
)
def test_raw_series_with_actions_matches_the_adjusted_series(
    closes: list[int], act: CorporateAction, qty: int
) -> None:
    """Total return identity: raw + actions (dividends reinvested at the ex reference)
    equals buy-and-hold on the backward-adjusted series, equity and benchmark alike."""
    raw = series(closes)
    adjusted, factors = adjust_bars(raw, [act])
    shares = (D(qty) / factors[SYM][1]).quantize(D(1))  # same cash buys more adjusted shares
    on_raw = run(raw, {0: hold(qty)}, [act], reinvest_dividends=True)
    on_adjusted = run(adjusted, {0: hold(int(shares))}, [])
    assert on_raw.fills[0].quantity == D(qty) and on_adjusted.fills[0].quantity == shares
    for a, b in zip(on_raw.equity[1:], on_adjusted.equity[1:], strict=True):
        assert abs(a - b) < TOL * 100
    for a, b in zip(on_raw.benchmark_equity, on_adjusted.benchmark_equity, strict=True):
        assert abs(a - b) < TOL * 100


def test_cash_dividend_without_reinvestment_is_not_the_adjusted_total_return() -> None:
    raw = series([100, 100, 100, 95, 97, 99])
    act = cash_div("10", date(2026, 1, 8))
    adjusted, factors = adjust_bars(raw, [act])
    cash_run = run(raw, {0: hold(900)}, [act])
    reinvested = run(raw, {0: hold(900)}, [act], reinvest_dividends=True)
    assert cash_run.equity[-1] != reinvested.equity[-1]  # the dividend sits idle in cash
    assert reinvested.final_positions[0].quantity == D(1000)  # 900 + 900 * 10 / 90


def test_ex_date_on_a_day_without_a_bar_applies_at_the_next_bar_once() -> None:
    bars = [
        Bar(SYM, at(date(2026, 1, d)), D(p), D(p), D(p), D(p), D(1))
        for d, p in ((5, 100), (6, 100), (9, 98), (10, 98))
    ]
    data = MarketData.from_bars(bars)
    result = run(data, {0: hold(100)}, [cash_div("2", date(2026, 1, 8))])  # Thu: no bar
    assert [result.cash[i] - result.cash[i - 1] for i in (2, 3)] == [D(200), D(0)]


def test_actions_before_the_first_bar_do_not_touch_the_run() -> None:
    raw = series([100, 100, 100])
    with_old = run(raw, {0: hold(10)}, [cash_div("5", date(2025, 6, 1)), cash_div("5", START)])
    plain = run(raw, {0: hold(10)}, [])
    assert with_old.equity == plain.equity and with_old.cash == plain.cash


def test_resting_limit_orders_are_cancelled_when_shares_change_but_not_for_dividends() -> None:
    raw = series([100, 100, 100, 50, 50])
    plan = {0: lambda ctx: ctx.order(SYM, D(10), limit=D(10))}
    split = run(raw, plan, [action(ActionType.SPLIT, "2", date(2026, 1, 8))])
    record = split.orders[0]
    assert record.status is OrderStatus.CANCELLED and "split ex-date" in record.reason
    dividend = run(raw, plan, [cash_div("1", date(2026, 1, 8))])
    assert dividend.orders[0].status is OrderStatus.SUBMITTED


def test_engine_rejects_unsupported_or_inconsistent_actions() -> None:
    raw = series([100, 100, 100, 98])
    rights = action(ActionType.RIGHTS, "0.2", date(2026, 1, 8), "80")
    with pytest.raises(ValueError, match="rights issues are not simulated"):
        BacktestConfig(corporate_actions=(rights,))
    with pytest.raises(ValueError, match="dividend_tax"):
        BacktestConfig(dividend_tax=D(1))
    with pytest.raises(ValueError, match="CorporateAction records"):
        BacktestConfig(corporate_actions=("x",))  # type: ignore[arg-type]
    stranger = CorporateAction("NOPE", date(2026, 1, 8), ActionType.SPLIT, D(2))
    with pytest.raises(ValueError, match="not in the data: NOPE"):
        run(raw, {}, [stranger])
    with pytest.raises(ValueError, match="not below the previous close"):
        run(raw, {}, [cash_div("100", date(2026, 1, 8))])


def test_portfolio_identity_holds_through_dividends_and_share_changes() -> None:
    instruments = {SYM: Instrument(SYM)}
    book = Portfolio(D(100_000), instruments)
    book.apply(Fill(1, SYM, Side.BUY, D(105), D(110), 1, D(12)))
    book.mark({SYM: D(110)})

    def identity() -> D:
        return book.equity - (
            book.initial_cash
            + book.realized_pnl
            + book.unrealized_pnl
            - book.fees_paid
            + book.dividends
        )

    assert identity() == 0
    book.credit_dividend(D(105))
    book.mark({SYM: D(120)})
    assert identity() == 0
    before = book.equity
    book.rescale_mark(SYM, D(1) / D("1.1"))
    book.scale_position(SYM, D("1.1"), D(120) / D("1.1"))
    assert abs(book.equity - before) < TOL and abs(identity()) < TOL
    assert book.position(SYM).quantity == D(115)


# --------------------------------------------------------------------------- lab config


def _spec(**block: object) -> dict[str, object]:
    synthetic = {"symbols": ["A", "B"], "periods": 60, "seed": 5, "start": "2026-01-05T00:00:00Z"}
    return {
        "data": {"synthetic": synthetic},
        "strategy": {"name": "buy_and_hold", "params": {"gross": 0.9}},
        "corporate_actions": block,
    }


def test_lab_corporate_actions_inline_and_csv(tmp_path: Path) -> None:
    ex = date(2026, 2, 2)
    inline = _spec(
        actions=[{"symbol": "A", "ex_date": ex.isoformat(), "type": "dividend", "value": "0.5"}],
        dividend_tax="0.05",
    )
    run_ = lab.run_backtest_config(inline)
    timeline = run_.result.timestamps
    i = next(k for k, t in enumerate(timeline) if datetime.fromtimestamp(t / 1e9, UTC).date() == ex)
    held = next(p for p in run_.result.final_positions if p.symbol == "A").quantity
    assert run_.result.cash[i] - run_.result.cash[i - 1] == held * D("0.5") * D("0.95")

    (tmp_path / "actions.csv").write_text(f"symbol,ex_date,type,value\nA,{ex},dividend,0.5\n")
    from_csv = lab.run_backtest_config(
        _spec(path="actions.csv", dividend_tax="0.05"), base_dir=tmp_path
    )
    assert from_csv.result.cash == run_.result.cash


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({}, "exactly one of path or actions"),
        ({"path": "a.csv", "actions": []}, "exactly one of path or actions"),
        ({"actions": "nope"}, "must be a list of objects"),
        (
            {"actions": [{"symbol": "A", "ex_date": "2026-02-02", "type": "merger", "value": "1"}]},
            "type must be one of",
        ),
        ({"actions": [], "dividend_tax": "1"}, "below 1"),
        ({"actions": [], "reinvest_dividends": "yes"}, "must be a boolean"),
        ({"path": "missing.csv"}, "corporate_actions.path"),
        ({"actions": [], "tax": "0"}, "unknown keys"),
        (
            {
                "actions": [
                    {
                        "symbol": "A",
                        "ex_date": "2026-02-02",
                        "type": "rights",
                        "value": "0.2",
                        "price": "10",
                    }
                ]
            },
            "rights issues are not simulated",
        ),
    ],
)
def test_lab_rejects_malformed_corporate_action_blocks(
    block: dict[str, object], message: str
) -> None:
    with pytest.raises(lab.LabConfigError, match=message):
        lab.run_backtest_config(_spec(**block))


def test_csv_loader_reads_the_optional_listing_date_column() -> None:
    text = (
        "symbol,ex_date,type,value,price,listing_date\n"
        "AAA,2026-03-10,bonus,0.1,,2026-04-02\n"
        "AAA,2026-06-01,rights,0.2,9000,\n"
    )
    bonus, rights = load_actions_csv(io.StringIO(text))
    assert bonus.listing_date == date(2026, 4, 2) and bonus.price is None
    assert rights.listing_date is None and rights.price == D(9000)
    only = load_actions_csv(
        io.StringIO("symbol,ex_date,type,value,listing_date\nAAA,2026-03-10,split,2,2026-03-10\n")
    )
    assert only[0].listing_date == date(2026, 3, 10)
    with pytest.raises(ValueError, match="listing_date must be YYYY-MM-DD"):
        load_actions_csv(
            io.StringIO("symbol,ex_date,type,value,listing_date\nAAA,2026-03-10,split,2,soon\n")
        )
    with pytest.raises(ValueError, match="do not take a listing_date"):
        load_actions_csv(
            io.StringIO(
                "symbol,ex_date,type,value,listing_date\nAAA,2026-03-10,cash,100,2026-03-12\n"
            )
        )


def test_lab_inline_actions_accept_listing_date() -> None:
    spec = {
        "market": None,
        "corporate_actions": {
            "actions": [
                {
                    "symbol": "AAA",
                    "ex_date": "2026-03-10",
                    "type": "bonus",
                    "value": "0.1",
                    "listing_date": "2026-04-02",
                }
            ]
        },
    }
    config = lab.backtest_config(spec, ["AAA"])
    assert config.corporate_actions[0].listing_date == date(2026, 4, 2)
