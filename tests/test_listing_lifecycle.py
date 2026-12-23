"""Security lifecycle in the bar engine, the feature panel and lab configs: delisting payoffs in
the benchmark, a ticker listed again after a delisting, ticker changes and share exchanges,
stale ex-date reference closes, futures left unsettled and the VN30F expiry tax."""

from __future__ import annotations

import io
import warnings
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from vietquant import lab, markets
from vietquant.backtest.account import ForeignAccount
from vietquant.backtest.config import BacktestConfig, research_view_config
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.financing import Financing, RateSeries
from vietquant.backtest.futures_lifecycle import FuturesConfig
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction, adjust_bars
from vietquant.data.universe import Listing, Universe, load_listings_csv, parse_listing
from vietquant.features import compute_features
from vietquant.lab.config import with_market_instruments
from vietquant.markets.vn_status import Status, StatusSpell, StatusTimeline
from vietquant.research.optimize import LabEvaluator, _spec_inputs, optimize
from vietquant.research.search import Int, Space
from vietquant.research.study import Study

HOSE = markets.get_market("vn.hose")
VN30F = markets.get_market("vn.vn30f")
LONG_AGO = date(2020, 1, 1)


def weekdays(start: date, n: int) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def close_bar(symbol: str, day: date, price: int | str) -> Bar:
    """A flat daily bar stamped 08:00 UTC (15:00 in Vietnam, the same date everywhere)."""
    p = D(price)
    return Bar(symbol, to_ns(datetime.combine(day, time(8), tzinfo=UTC)), p, p, p, p, D(10**6))


class Plan(Strategy):
    """Run ``steps[i](ctx)`` on the i-th bar."""

    name = "plan"

    def __init__(self, steps: dict[int, object]) -> None:
        super().__init__()
        self._steps = steps
        self._i = -1

    def on_start(self, ctx: Context) -> None:
        self._i = -1

    def on_bar(self, ctx: Context) -> None:
        self._i += 1
        step = self._steps.get(self._i)
        if step is not None:
            step(ctx)  # type: ignore[operator]


def buying(*orders: tuple[str, int]) -> Plan:
    return Plan({0: lambda ctx: [ctx.order(s, D(q)) for s, q in orders]})


def plain_run(bars: list[Bar], strategy: Strategy, universe: Universe, **config: object):
    data = MarketData.from_bars(bars)
    instruments = {s: Instrument(s) for s in data.symbols}
    cfg = BacktestConfig(initial_cash=D(100_000), universe=universe, **config)  # type: ignore[arg-type]
    return run_backtest(data, instruments, strategy, cfg)


DAYS = weekdays(date(2026, 4, 1), 30)


# ------------------------------------------------------------------ the universe records


def test_a_payoff_may_end_any_spell_and_the_ends_and_gaps_are_named() -> None:
    first = Listing("XYZ", "vn.hose", LONG_AGO, date(2026, 4, 16), D(0), "bankrupt")
    again = Listing("XYZ", "vn.hose", date(2026, 4, 29))
    moved = [
        Listing("CCC", "vn.hnx", LONG_AGO, date(2026, 4, 20)),
        Listing("CCC", "vn.hose", date(2026, 4, 22)),
    ]
    gap = [
        Listing("GGG", "vn.hose", LONG_AGO, date(2026, 4, 20)),
        Listing("GGG", "vn.hose", DAYS[20]),
    ]
    universe = Universe([first, again, *moved, *gap])
    assert universe.ends("XYZ") == (first,)
    assert universe.ends("CCC") == ()  # a venue transfer carries the shares over
    assert universe.gaps("CCC") == ()  # the market changed: a transfer, not a gap
    assert universe.gaps("GGG") == ((gap[0], gap[1]),)
    assert universe.gaps("XYZ") == ()  # the payoff explains the gap


@pytest.mark.parametrize(
    ("listings", "message"),
    [
        ([Listing("OLD", "m", LONG_AGO, DAYS[5], successor="NEW")], "successor NEW has no listing"),
        (
            [
                Listing("OLD", "m", LONG_AGO, DAYS[5], successor="NEW"),
                Listing("NEW", "m", LONG_AGO, DAYS[4]),
            ],
            "on or after",
        ),
    ],
)
def test_a_successor_must_be_listed_after_the_change(listings, message) -> None:
    with pytest.raises(ValueError, match=message):
        Universe(listings)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"successor": "NEW"}, "successor needs an end date"),
        ({"end": "2026-04-15", "ratio": "2"}, "ratio needs a successor"),
        ({"end": "2026-04-15", "successor": "OLD"}, "another symbol"),
        ({"end": "2026-04-15", "successor": "NEW", "delist_value": "0"}, "not both"),
        ({"end": "2026-04-15", "successor": "NEW", "ratio": "-1"}, "positive"),
        ({"end": "2026-04-15", "successor": "NEW", "ratio": "x"}, "ratio must be a decimal"),
        ({"bogus": "1"}, r"unknown fields \['bogus'\]"),
    ],
)
def test_listing_records_refuse_bad_successor_fields(fields, message) -> None:
    record = {"symbol": "OLD", "market": "m", "start": "2020-01-01", **fields}
    with pytest.raises(ValueError, match=message):
        parse_listing(record)


def test_listings_csv_takes_successor_columns_and_reads_older_files() -> None:
    text = (
        "symbol,market,start,end,delist_value,reason,successor,ratio\n"
        "OLD,vn.hose,2020-01-01,2026-04-15,,renamed,NEW,\n"
        "SWP,vn.hose,2020-01-01,2026-04-15,,exchange,NEW,0.5\n"
        "NEW,vn.hose,2026-04-15,,,,,\n"
    )
    old, swap, new = load_listings_csv(io.StringIO(text))
    assert (old.successor, old.ratio, old.share_ratio) == ("NEW", None, D(1))
    assert (swap.successor, swap.share_ratio) == ("NEW", D("0.5"))
    assert new == Listing("NEW", "vn.hose", date(2026, 4, 15))
    older = load_listings_csv(io.StringIO("symbol,market,start,end\nAAA,vn.hose,2020-01-01,\n"))
    assert older == [Listing("AAA", "vn.hose", LONG_AGO)]


# ------------------------------------------------------------------ benchmark and payoffs


def test_the_benchmark_takes_the_delisting_payoff() -> None:
    bars = [close_bar("AAA", d, 100) for d in DAYS[:15]]
    bars += [close_bar("BBB", d, 100) for d in DAYS[:10]]
    universe = Universe(
        [Listing("AAA", "x", LONG_AGO), Listing("BBB", "x", LONG_AGO, DAYS[12], D(0), "bankrupt")]
    )
    both = buying(("AAA", 500), ("BBB", 500))
    result = plain_run(bars, both, universe)
    # 50,000 in each name; BBB pays nothing on DAYS[12], the first bar on or after its end
    assert result.equity[-1] == D(50_000)
    assert result.benchmark_equity[11] == D(100_000)
    assert result.benchmark_equity[12] == result.benchmark_equity[-1] == D(50_000)
    alone = plain_run(bars, both, universe, benchmark="BBB")
    assert alone.benchmark_equity[0] == D(100_000) and alone.benchmark_equity[-1] == D(0)


def test_a_payoff_after_the_data_settles_the_last_benchmark_point() -> None:
    bars = [close_bar("AAA", d, 100) for d in DAYS[:5]] + [
        close_bar("BBB", d, 100) for d in DAYS[:5]
    ]
    universe = Universe(
        [Listing("AAA", "x", LONG_AGO), Listing("BBB", "x", LONG_AGO, DAYS[20], D(40))]
    )
    result = plain_run(bars, buying(("BBB", 100)), universe)
    # 50,000 + 50,000 * 40 / 100 at the end of the data; the account gets 100 * 40 for 100 * 100
    assert result.benchmark_equity[-2] == D(100_000)
    assert result.benchmark_equity[-1] == D(70_000)
    assert result.equity[-1] == D(100_000) - D(100) * (D(100) - D(40))


def _relisted(payoff: D | None) -> BacktestResult:
    bars = [close_bar("AAA", d, 100) for d in DAYS]
    bars += [close_bar("XYZ", d, 50) for d in DAYS[:10]]
    bars += [close_bar("XYZ", d, 200) for d in DAYS[20:]]
    universe = Universe(
        [
            Listing("AAA", "x", LONG_AGO),
            Listing("XYZ", "x", LONG_AGO, DAYS[11], payoff, "bankrupt"),
            Listing("XYZ", "x", DAYS[20]),  # another company takes the ticker
        ]
    )
    return plain_run(bars, buying(("XYZ", 100)), universe)


def test_a_ticker_listed_again_pays_the_old_shares_at_the_earlier_spells_end() -> None:
    result = _relisted(D(0))
    # 100 shares bought at 50 are worth nothing: 100,000 - 5,000
    assert result.equity[-1] == D(95_000)
    assert result.final_positions == ()
    closing = result.fills[-1]
    assert (closing.symbol, closing.quantity, closing.price) == ("XYZ", D(100), D(0))
    assert from_ns(closing.ts_ns).date() == DAYS[11]
    # the XYZ benchmark slice is paid nothing and ignores the new company's 200
    assert result.benchmark_equity[-1] == D(50_000)


def test_an_unexplained_listing_gap_carries_the_shares_and_warns() -> None:
    result = _relisted(None)
    assert result.equity[-1] == D(100_000) - D(5_000) + D(100) * D(200)
    assert any(
        "XYZ: listed on x until 2026-04-16 and again from 2026-04-29" in w for w in result.warnings
    )


def test_a_listing_that_ended_before_the_data_does_not_touch_the_new_company() -> None:
    bars = [close_bar("XYZ", d, 200) for d in DAYS[:5]] + [close_bar("XYZ", DAYS[5], 220)]
    universe = Universe(
        [
            Listing("XYZ", "x", LONG_AGO, date(2026, 3, 2), D(0), "bankrupt"),
            Listing("XYZ", "x", date(2026, 3, 16)),
        ]
    )
    result = plain_run(bars, buying(("XYZ", 100)), universe)
    assert result.equity[-1] == D(100_000) + D(100) * D(20)
    assert result.benchmark_equity[-1] == D(110_000)  # the slice holds the listed company
    assert not any("delisted" in w for w in result.warnings)


@pytest.mark.parametrize("end", [{"delist_value": D(0)}, {"successor": "DEF"}])
def test_a_listing_that_ended_before_the_symbols_own_first_bar_is_history(end: dict) -> None:
    bars = [close_bar("AAA", d, 100) for d in DAYS[:12]]
    bars += [close_bar("XYZ", d, 10) for d in DAYS[8:11]] + [close_bar("XYZ", DAYS[11], 31)]
    universe = Universe(
        [
            Listing("AAA", "x", LONG_AGO),
            Listing("XYZ", "x", LONG_AGO, DAYS[3], **end),
            Listing("XYZ", "x", DAYS[8]),
            Listing("DEF", "x", LONG_AGO),  # not in the data
        ]
    )
    result = plain_run(bars, Plan({}), universe)
    # two 50,000 slices: AAA stays flat, XYZ enters at its own first close (10) and ends at 31
    assert result.benchmark_equity[-1] == D(50_000) + D(155_000)
    assert not any("delisted" in w or "became" in w for w in result.warnings)


# ------------------------------------------------------------------ ticker change, exchange


class HoldCompany(Strategy):
    """Holds 100 shares of whichever ticker of the company is listed."""

    name = "hold_company"

    def on_bar(self, ctx: Context) -> None:
        for symbol in ("OLD", "NEW"):
            if (
                ctx.is_listed(symbol)
                and ctx.price(symbol) is not None
                and ctx.position(symbol).quantity == 0
                and not ctx.open_orders(symbol)
            ):
                ctx.order(symbol, D(100))


HOSE_DAYS = HOSE.calendar.trading_days(date(2026, 4, 1), date(2026, 5, 15))[:15]


def _renamed(new_price: int) -> BacktestResult:
    rules = {"OLD": HOSE, "NEW": HOSE}
    bars = [close_bar("OLD", d, 50_000) for d in HOSE_DAYS[:10]]
    bars += [close_bar("NEW", d, new_price) for d in HOSE_DAYS[10:]]
    universe = Universe(
        [
            Listing(
                "OLD", "vn.hose", LONG_AGO, HOSE_DAYS[10], reason="ticker change", successor="NEW"
            ),
            Listing("NEW", "vn.hose", HOSE_DAYS[10]),
        ]
    )
    instruments = with_market_instruments({s: Instrument(s) for s in rules}, rules)
    config = BacktestConfig(
        initial_cash=D(100_000_000), base_currency="VND", markets=rules, universe=universe
    )
    return run_backtest(MarketData.from_bars(bars), instruments, HoldCompany(), config)


def test_a_ticker_change_moves_the_position_without_a_fill() -> None:
    result = _renamed(50_000)
    # one buy of 100 at 50,000 with the 15 bps commission (7,500); the change is no trade
    assert [(f.symbol, f.quantity, f.fee) for f in result.fills] == [("OLD", D(100), D(7_500))]
    assert result.equity[-1] == D(99_992_500)
    ((symbol, quantity, cost),) = [
        (p.symbol, p.quantity, p.avg_price) for p in result.final_positions
    ]
    assert (symbol, quantity, cost) == ("NEW", D(100), D(50_000))
    assert f"OLD became NEW on {HOSE_DAYS[10]}" in " ".join(result.warnings)


def test_the_benchmark_follows_the_successor() -> None:
    result = _renamed(55_000)
    # OLD's 50,000,000 slice becomes NEW at 55,000 (+10%); NEW's own slice enters at 55,000
    assert result.benchmark_equity[9] == D(100_000_000)
    assert result.benchmark_equity[-1] == D(105_000_000)
    assert result.equity[-1] == D(100_000_000) - D(7_500) + D(100) * D(5_000)


def test_a_share_exchange_converts_at_the_ratio_and_pays_the_fraction() -> None:
    bars = [close_bar("OLD", d, 30) for d in DAYS[:6]] + [
        close_bar("NEW", d, 60) for d in DAYS[6:9]
    ]
    universe = Universe(
        [
            Listing("OLD", "x", LONG_AGO, DAYS[6], successor="NEW", ratio=D("0.5")),
            Listing("NEW", "x", DAYS[6]),
        ]
    )
    result = plain_run(bars, buying(("OLD", 101)), universe)
    # 101 OLD at 30 -> 50.5 NEW at 60: 50 shares kept at cost 60, half a share paid at 60
    assert [(p.symbol, p.quantity, p.avg_price) for p in result.final_positions] == [
        ("NEW", D(50), D(60))
    ]
    assert result.cash[-1] == D(100_000) - D(101) * D(30) + D(30)
    assert result.equity[-1] == D(100_000)
    assert len(result.fills) == 1


def test_unsettled_shares_stay_locked_under_the_new_ticker() -> None:
    rules = {"OLD": HOSE, "NEW": HOSE}
    d = HOSE_DAYS
    bars = [close_bar("OLD", day, 50_000) for day in d[:2]]
    bars += [close_bar("NEW", day, 50_000) for day in d[2:6]]
    universe = Universe(
        [
            Listing("OLD", "vn.hose", LONG_AGO, d[2], successor="NEW"),
            Listing("NEW", "vn.hose", d[2]),
        ]
    )
    steps: dict[int, object] = {
        0: lambda ctx: ctx.order("OLD", D(100)),  # fills on d[1]: settles T+2, on d[3]
        1: lambda ctx: ctx.order("NEW", D(-100)),  # tried on d[2], under the new ticker
        2: lambda ctx: ctx.order("NEW", D(-100)),  # tried on d[3]
    }
    instruments = with_market_instruments({s: Instrument(s) for s in rules}, rules)
    config = BacktestConfig(
        initial_cash=D(100_000_000), base_currency="VND", markets=rules, universe=universe
    )
    result = run_backtest(MarketData.from_bars(bars), instruments, Plan(steps), config)
    early, late = [r for r in result.orders if r.order.symbol == "NEW"]
    assert early.status is OrderStatus.REJECTED
    assert "only 0 shares are settled" in early.reason and str(d[3]) in early.reason
    assert late.status is OrderStatus.FILLED
    assert from_ns(result.fills[-1].ts_ns).date() == d[3]


def test_a_rename_leaves_cash_bit_identical_at_an_awkward_cost() -> None:
    cost = D(1) / D(3)  # 0.3333333333333333333333333333
    bars = [close_bar("OLD", d, 1) for d in DAYS[:3]] + [close_bar("NEW", d, 1) for d in DAYS[3:6]]
    universe = Universe(
        [Listing("OLD", "x", LONG_AGO, DAYS[3], successor="NEW"), Listing("NEW", "x", DAYS[3])]
    )
    result = plain_run(bars, Plan({}), universe, initial_positions={"OLD": (D(7), cost)})
    # moving 7 shares at a cost of 1/3 is no trade: cash stays the exact starting Decimal
    assert all(c == D(100_000) and str(c) == "100000" for c in result.cash)
    ((symbol, quantity, avg),) = [
        (p.symbol, p.quantity, p.avg_price) for p in result.final_positions
    ]
    assert (symbol, quantity, avg) == ("NEW", D(7), cost)


def test_portfolio_transfer_moves_quantity_cost_and_realized_exactly() -> None:
    from vietquant.backtest.portfolio import Portfolio, Position
    from vietquant.core.domain import Fill, Side

    instruments = {s: Instrument(s) for s in ("OLD", "NEW")}
    instruments["FUT"] = Instrument("FUT", multiplier=D(50))
    book = Portfolio(D(1_000), instruments)
    book.apply(Fill(1, "OLD", Side.BUY, D(10), D(3), 1))  # cash 970
    book.apply(Fill(2, "OLD", Side.SELL, D(3), D(4), 2))  # cash 982; realizes 3 x (4 - 3) = 3
    book.apply(Fill(3, "NEW", Side.BUY, D(2), D(5), 3))  # cash 972
    # 7 OLD at 3 -> 3.5 NEW at 6: 3 shares join the 2 held at 5, half a share is paid at 6
    assert book.attach(book.detach("OLD"), "NEW", D("0.5"), D(6)) == D(3)
    assert book.cash == D(975)
    assert book.position("NEW") == Position("NEW", D(5), D("5.6"), D(3))  # (2x5 + 3x6) / 5
    assert book.position("OLD") == Position("OLD")
    assert book.mark_of("NEW") == D(5)  # a successor's own mark is kept
    assert book.equity == D(975) + 5 * D(5)
    with pytest.raises(ValueError, match="multipliers or ledgers differ"):
        book.attach(book.detach("NEW"), "FUT", D(1), D(6))


def test_a_change_after_the_data_needs_no_successor_data() -> None:
    universe = Universe(
        [Listing("OLD", "x", LONG_AGO, DAYS[20], successor="NEW"), Listing("NEW", "x", DAYS[20])]
    )
    result = plain_run([close_bar("OLD", d, 30) for d in DAYS[:5]], buying(("OLD", 100)), universe)
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("OLD", D(100))]


def _renamed_lab(tmp_path: Path) -> dict:
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i, day in enumerate(DAYS):
        price = 50 + i % 5
        symbol = "OLD" if i < 20 else "NEW"
        rows.append(f"{symbol},{day}T08:00:00+00:00,{price},{price + 1},{price - 1},{price},10000")
    (tmp_path / "bars.csv").write_text("\n".join(rows) + "\n")
    change = {"end": str(DAYS[20]), "successor": "NEW"}
    listings = [
        {"symbol": "OLD", "market": "x", "start": "2020-01-01", **change},
        {"symbol": "NEW", "market": "x", "start": str(DAYS[20])},
    ]
    return {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "sma_crossover", "params": {"fast": 2, "slow": 4}},
        "universe": {"listings": listings},
    }


def test_a_sealed_lockbox_hiding_the_successor_still_runs_and_searches(tmp_path: Path) -> None:
    config = _renamed_lab(tmp_path)
    study = Study.open("rename", path=tmp_path / "s.db")
    study.seal(DAYS[15])  # the change (DAYS[20]) and every NEW bar are in the lockbox
    run = lab.run_backtest_config(config, base_dir=tmp_path, study=study)
    assert run.data.symbols == ("OLD",)
    found = optimize(config, Space({"fast": Int(2, 3)}), n_trials=2, study=study, base_dir=tmp_path)
    assert [t.error for t in found.trials] == [None, None]


def test_a_search_window_does_not_learn_a_later_delisting(tmp_path: Path) -> None:
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i, day in enumerate(DAYS):
        for symbol, price in [("ETF", 10)] + ([("OLD", 50 + i % 3)] if i < 25 else []):
            rows.append(f"{symbol},{day}T08:00:00+00:00,{price},{price},{price},{price},100000")
    (tmp_path / "bars.csv").write_text("\n".join(rows) + "\n")

    def metrics(payoff: str, window: tuple[int, int] | None) -> dict[str, float]:
        bust = {"end": str(DAYS[25]), "delist_value": payoff}
        listings = [
            {"symbol": "OLD", "market": "x", "start": "2020-01-01", **bust},
            {"symbol": "ETF", "market": "x", "start": "2020-01-01"},
        ]
        config = {
            "data": {"csv": "bars.csv"},
            "strategy": {"name": "buy_and_hold", "params": {"weights": {"OLD": 0.9}}},
            "universe": {"listings": listings},
        }
        return LabEvaluator(config, base_dir=tmp_path)({}, 1.0, window).metrics

    # a training window of DAYS[0] to DAYS[19] is scored alike whatever OLD pays on DAYS[25]
    assert metrics("0", (0, 20)) == metrics("50", (0, 20))
    assert metrics("0", None)["total_return"] < -0.8  # the whole data: 90% held, paid 0


def _venue_run(
    bars: list[Bar], steps: dict[int, object], universe: Universe, **config: object
) -> BacktestResult:
    rules = {s: HOSE for s in {b.symbol for b in bars}}
    instruments = with_market_instruments({s: Instrument(s) for s in rules}, rules)
    cfg = BacktestConfig(
        initial_cash=D(10**9),
        base_currency="VND",
        markets=rules,
        universe=universe,
        cost=ZeroCost(),
        **config,  # type: ignore[arg-type]
    )
    return run_backtest(MarketData.from_bars(bars), instruments, Plan(steps), cfg)


def test_the_change_day_keeps_the_price_band_of_the_old_ticker() -> None:
    def hourly(symbol: str, day: date, price: int) -> list[Bar]:
        p = D(price)
        stamps = (datetime.combine(day, time(h), tzinfo=UTC) for h in (3, 4, 7))
        return [Bar(symbol, to_ns(s), p, p, p, p, D(10**6)) for s in stamps]

    old = [b for d in HOSE_DAYS[:10] for b in hourly("OLD", d, 20_000)]
    new = [b for d in HOSE_DAYS[10:14] for b in hourly("NEW", d, 18_600)]
    universe = Universe(
        [
            Listing("OLD", "vn.hose", LONG_AGO, HOSE_DAYS[10], successor="NEW"),
            Listing("NEW", "vn.hose", HOSE_DAYS[10]),
        ]
    )
    assert not universe.is_new_listing("NEW", HOSE_DAYS[10])  # a ticker change trades on
    steps = {0: lambda ctx: ctx.order("OLD", D(100)), 30: lambda ctx: ctx.order("NEW", D(-100))}
    result = _venue_run(old + new, steps, universe)
    # 20,000 - 7% = 18,600: NEW is locked at the floor all day, so the sell fills the next day
    sold = result.fills[-1]
    assert (sold.symbol, sold.price) == ("NEW", D(18_600))
    assert from_ns(sold.ts_ns).date() == HOSE_DAYS[11]


def _held_across_a_rename(actions: tuple[CorporateAction, ...]) -> BacktestResult:
    bars = [close_bar("OLD", d, 200) for d in DAYS[:10]]
    bars += [close_bar("NEW", d, 200) for d in DAYS[10:15]]
    universe = Universe(
        [Listing("OLD", "x", LONG_AGO, DAYS[10], successor="NEW"), Listing("NEW", "x", DAYS[10])]
    )
    return plain_run(bars, buying(("OLD", 100)), universe, corporate_actions=actions)


def test_rights_open_at_a_ticker_change_are_paid_in_the_successor() -> None:
    rights = CorporateAction(
        "OLD",
        DAYS[7],
        ActionType.RIGHTS,
        D("0.5"),
        price=D(100),
        payment_date=DAYS[12],
        policy="subscribe",
    )
    result = _held_across_a_rename((rights,))
    # 100 held at the ex-date -> 50 new shares, subscribed at 100 after OLD became NEW
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("NEW", D(150))]
    assert result.cash[-1] == D(100_000) - D(100) * D(200) - D(50) * D(100)
    assert [(e.kind, e.symbol, e.after) for e in result.position_events][-1] == (
        "rights",
        "NEW",
        D(50),
    )


def test_a_dividend_of_the_successor_on_the_change_day_is_paid() -> None:
    dividend = CorporateAction("NEW", DAYS[10], ActionType.CASH_DIVIDEND, D(10))
    result = _held_across_a_rename((dividend,))
    assert result.cash[-1] == D(100_000) - D(100) * D(200) + D(100) * D(10)


def test_changes_due_on_one_bar_run_in_date_order() -> None:
    universe = Universe(
        [
            Listing("Z", "x", LONG_AGO, DAYS[5], successor="B"),
            Listing("B", "x", LONG_AGO, DAYS[6], successor="C"),
            Listing("C", "x", LONG_AGO),
        ]
    )
    bars = [close_bar(s, d, 50) for s in ("Z", "B", "C") for d in DAYS[:5]]
    bars += [close_bar("C", d, 60) for d in DAYS[7:10]]  # no bar on either change date
    result = plain_run(bars, buying(("Z", 100)), universe)
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("C", D(100))]
    assert result.equity[-1] == D(100_000) + D(100) * D(10)


def _handover(a: str, m: str, z: str) -> tuple[dict, list[Listing], dict]:
    """``a`` takes the ticker ``m`` on DAYS[10], the day ``m``'s company becomes ``z``."""
    prices = {a: (40, None), m: (100, 40), z: (None, 100)}
    listings = [
        Listing(a, "x", LONG_AGO, DAYS[10], successor=m),
        Listing(m, "x", LONG_AGO, DAYS[10], successor=z),
        Listing(m, "x", DAYS[10]),
        Listing(z, "x", DAYS[10]),
    ]
    return prices, listings, {m: D(100), z: D(100)}


def _paid_and_taken(a: str, m: str) -> tuple[dict, list[Listing], dict]:
    """``m``'s company is paid out at 100 on DAYS[10], when ``a`` takes the ticker ``m``."""
    prices = {a: (40, None), m: (100, 40)}
    listings = [
        Listing(a, "x", LONG_AGO, DAYS[10], successor=m),
        Listing(m, "x", LONG_AGO, DAYS[10], D(100)),
        Listing(m, "x", DAYS[10]),
    ]
    return prices, listings, {m: D(100)}


def _swap(a: str, b: str) -> tuple[dict, list[Listing], dict]:
    """``a`` and ``b`` swap tickers on DAYS[10]."""
    prices = {a: (40, 100), b: (100, 40)}
    listings = [
        Listing(a, "x", LONG_AGO, DAYS[10], successor=b),
        Listing(b, "x", LONG_AGO, DAYS[10], successor=a),
        Listing(a, "x", DAYS[10]),
        Listing(b, "x", DAYS[10]),
    ]
    return prices, listings, {a: D(100), b: D(100)}


@pytest.mark.parametrize(
    "case",
    [
        _handover("AAA", "MMM", "ZZZ"),
        _handover("ZZZ", "MMM", "AAA"),
        _paid_and_taken("AAA", "MMM"),
        _paid_and_taken("ZZZ", "MMM"),
        _swap("AAA", "BBB"),
    ],
)
def test_tickers_changing_hands_on_one_day_keep_each_companys_shares(case: tuple) -> None:
    prices, listings, held = case
    bars = []
    for symbol, (before, after) in prices.items():
        if before is not None:
            bars += [close_bar(symbol, d, before) for d in DAYS[:10]]
        if after is not None:
            bars += [close_bar(symbol, d, after) for d in DAYS[10:16]]
    # 100 shares of each ticker held before the day: 40 x 100 + 100 x 100 bought
    orders = [(symbol, 100) for symbol, (before, _) in prices.items() if before is not None]
    result = plain_run(bars, buying(*orders), Universe(listings))
    assert {p.symbol: p.quantity for p in result.final_positions if p.quantity} == held
    assert set(result.equity) == {D(100_000)}


def test_a_listing_end_comes_before_an_ex_date_of_the_same_day() -> None:
    bars = [close_bar("AAA", d, 100) for d in DAYS[:3]] + [
        close_bar("AAA", d, 90) for d in DAYS[3:6]
    ]
    bonus = CorporateAction("AAA", DAYS[3], ActionType.STOCK_DIVIDEND, D("0.1"))
    universe = Universe([Listing("AAA", "x", LONG_AGO, DAYS[3])])  # paid the last close, 100
    result = plain_run(bars, buying(("AAA", 100)), universe, corporate_actions=(bonus,))
    # the 100 shares held when the listing ended are paid; no bonus shares at the old close
    assert result.fills[-1].quantity == D(100)
    assert result.cash[-1] == D(100_000)


def test_the_successors_actions_before_the_change_never_reach_the_converted_shares() -> None:
    bars = [close_bar("OLD", d, 100) for d in DAYS[:3]] + [
        close_bar("OLD", d, 50) for d in DAYS[3:10]
    ]
    bars += [close_bar("NEW", d, 50) for d in DAYS[10:15]]
    universe = Universe(
        [Listing("OLD", "x", LONG_AGO, DAYS[10], successor="NEW"), Listing("NEW", "x", DAYS[10])]
    )
    history = ((ActionType.SPLIT, D(2), DAYS[3]), (ActionType.CASH_DIVIDEND, D(1), DAYS[5]))
    actions = (
        # the company's history, filed under both tickers, and older history under NEW only
        *(
            CorporateAction(s, day, kind, value)
            for s in ("OLD", "NEW")
            for kind, value, day in history
        ),
        CorporateAction("NEW", date(2019, 6, 3), ActionType.SPLIT, D(2)),
        CorporateAction("NEW", DAYS[6], ActionType.CASH_DIVIDEND, D(5)),
        CorporateAction("OLD", DAYS[12], ActionType.STOCK_DIVIDEND, D("0.1")),
    )
    result = plain_run(bars, buying(("OLD", 100)), universe, corporate_actions=actions)
    # 100 bought at 100 split once into 200, and a dividend of 1 paid once on the 200
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("NEW", D(200))]
    assert result.equity[-1] == D(100_000) + D(200)
    assert (
        f"OLD became NEW on {DAYS[10]}: NEW cash_dividend {DAYS[6]}, OLD stock_dividend "
        f"{DAYS[12]} not applied (actions dated before the change belong under OLD, later ones "
        "under NEW)"
    ) in result.warnings


@pytest.mark.parametrize(
    ("end", "paid", "held"),
    [
        # 200 NEW at 50 after the split
        ({"successor": "NEW"}, None, [("NEW", D(200))]),
        # a payoff of 40 on each of the 200 shares
        ({"delist_value": D(40)}, D(40), []),
        # the last close 100, halved by the split and less the dividend: 49
        ({}, D(49), []),
    ],
)
def test_actions_between_the_last_bar_and_the_end_reach_the_holder(
    end: dict, paid: D | None, held: list
) -> None:
    bars = [close_bar("OLD", d, 100) for d in DAYS[:7]] + [
        close_bar("ETF", d, 10) for d in DAYS[:14]
    ]
    listings = [Listing("OLD", "x", LONG_AGO, DAYS[9], **end), Listing("ETF", "x", LONG_AGO)]
    if "successor" in end:
        bars += [close_bar("NEW", d, 50) for d in DAYS[9:14]]
        listings.append(Listing("NEW", "x", DAYS[9]))
    actions = (  # dated on two days without a bar of OLD, before its listing ends
        CorporateAction("OLD", DAYS[7], ActionType.SPLIT, D(2)),
        CorporateAction("OLD", DAYS[8], ActionType.CASH_DIVIDEND, D(1)),
    )
    result = plain_run(bars, buying(("OLD", 100)), Universe(listings), corporate_actions=actions)
    assert [(p.symbol, p.quantity) for p in result.final_positions] == held
    # bought 100 at 100; the dividend of 1 on the 200 shares of the split
    cash = D(90_000) + D(200)
    if paid is not None:  # the 200 shares paid out
        assert (result.fills[-1].quantity, result.fills[-1].price) == (D(200), paid)
        cash += D(200) * paid
    assert result.cash[-1] == cash


@pytest.mark.parametrize(("policy", "held"), [("subscribe", [("NEW", D(50))]), ("sell", [])])
def test_rights_paid_before_the_successors_first_bar_keep_their_value(
    policy: str, held: list
) -> None:
    bars = [close_bar("OLD", d, 100) for d in DAYS[:4]] + [
        close_bar("OLD", d, 90) for d in DAYS[4:10]
    ]
    bars += [close_bar("ETF", d, 10) for d in DAYS[:16]]
    bars += [close_bar("NEW", d, 90) for d in DAYS[13:16]]
    rights = CorporateAction(
        "OLD",
        DAYS[4],
        ActionType.RIGHTS,
        D("0.5"),
        price=D(70),
        payment_date=DAYS[11],
        policy=policy,
    )
    universe = Universe(
        [
            Listing("OLD", "x", LONG_AGO, DAYS[10], successor="NEW"),
            Listing("NEW", "x", DAYS[10]),
            Listing("ETF", "x", LONG_AGO),
        ]
    )
    steps = {0: lambda ctx: ctx.order("OLD", D(100)), 6: lambda ctx: ctx.order("OLD", D(-100))}
    result = plain_run(bars, Plan(steps), universe, corporate_actions=(rights,))
    # bought at 100 and sold at 90 (-1,000); 50 rights at 70 on a share worth 90 (+1,000),
    # paid on DAYS[11] at NEW's mark taken over from OLD, before NEW's first bar
    assert [(p.symbol, p.quantity) for p in result.final_positions] == held
    assert result.equity[-1] == D(100_000)


@pytest.mark.parametrize(
    ("paid", "policy", "payoff", "cash"),
    [
        (8, "subscribe", D(100), D(90_000) - D(3_500) + D(15_000)),  # all 150 paid out
        (9, "subscribe", D(0), D(90_000)),  # lapsed
        (9, "sell", D(100), D(90_000) + D(10_000) + D(1_500)),  # sold for 100 - 70
        (9, "sell", D(0), D(90_000)),  # worth nothing
    ],
)
def test_rights_open_when_the_listing_ends_are_paid_sold_or_lapse(
    paid: int, policy: str, payoff: D, cash: D
) -> None:
    bars = [close_bar("X", d, 100) for d in DAYS[:8]] + [close_bar("ETF", d, 10) for d in DAYS[:12]]
    rights = CorporateAction(
        "X",
        DAYS[3],
        ActionType.RIGHTS,
        D("0.5"),
        price=D(70),
        payment_date=DAYS[paid],
        policy=policy,
    )
    universe = Universe(
        [Listing("X", "x", LONG_AGO, DAYS[8], payoff), Listing("ETF", "x", LONG_AGO)]
    )
    result = plain_run(bars, buying(("X", 100)), universe, corporate_actions=(rights,))
    assert not [p for p in result.final_positions if p.quantity]  # no share of X bought later
    assert result.cash[-1] == cash
    lapsed = (
        f"X rights {DAYS[3]}: 50 new shares lapsed, the listing ended on {DAYS[8]} before "
        f"their payment on {DAYS[9]}"
    )
    assert (lapsed in result.warnings) == (paid == 9 and policy == "subscribe")


def test_a_successor_without_data_keeps_the_old_position_and_warns() -> None:
    bars = [close_bar("OLD", d, 30) for d in DAYS[:4]] + [close_bar("OLD", DAYS[4], 33)]
    bars += [close_bar("ETF", d, 10) for d in DAYS[:8]]  # the data end before NEW's first bar
    universe = Universe(
        [
            Listing("OLD", "x", LONG_AGO, DAYS[6], successor="NEW"),
            Listing("NEW", "x", DAYS[6]),
            Listing("ETF", "x", LONG_AGO),
        ]
    )
    result = plain_run(bars, buying(("OLD", 100)), universe)
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("OLD", D(100))]
    assert result.equity[-1] == D(100_000) + D(100) * D(3)  # bought at 30, last at 33
    assert (
        f"OLD became NEW on {DAYS[6]}, but NEW has no data in this run: the position (100) "
        "stays OLD, valued at its last price"
    ) in result.warnings


@pytest.mark.parametrize(
    ("onward", "held", "equity"),
    [
        ({"successor": "C"}, [("C", D(100))], D(103_000)),  # bought at 50, C closes at 80
        ({"delist_value": D(30)}, [], D(98_000)),  # B paid 30 a share
    ],
)
def test_shares_follow_a_successor_without_data_to_its_own_end(
    onward: dict, held: list, equity: D
) -> None:
    bars = [close_bar("A", d, 50) for d in DAYS[:10]] + [close_bar("C", d, 80) for d in DAYS[12:16]]
    bars += [close_bar("ETF", d, 10) for d in DAYS[:16]]
    universe = Universe(
        [
            Listing("A", "x", LONG_AGO, DAYS[10], successor="B"),
            Listing("B", "x", DAYS[10], DAYS[12], **onward),  # B never traded
            Listing("C", "x", DAYS[12]),
            Listing("ETF", "x", LONG_AGO),
        ]
    )
    result = plain_run(bars, buying(("A", 100)), universe)
    assert [(p.symbol, p.quantity) for p in result.final_positions if p.quantity] == held
    assert result.equity[-1] == equity
    then = f"B became C on {DAYS[12]}" if held else f"B's listing ended on {DAYS[12]}"
    assert (
        f"A became B on {DAYS[10]}, but B has no data in this run: the position (100) stays A "
        f"until {then}, valued at its last price"
    ) in result.warnings


@pytest.mark.parametrize(
    ("ratio", "bought", "held"),
    [(None, 100, 100), (D("0.5"), 101, 50)],  # one for one; one new share for two
)
def test_shares_that_come_back_to_their_ticker_stay_there(
    ratio: D | None, bought: int, held: int
) -> None:
    """XYZ trades as XYZD, which has no data in the run, from DAYS[6] to DAYS[12]."""
    after = 50 if ratio is None else 100
    bars = [close_bar("XYZ", d, 50) for d in DAYS[:6]] + [
        close_bar("XYZ", d, after) for d in DAYS[12:16]
    ]
    bars += [close_bar("ETF", d, 10) for d in DAYS[:16]]
    back = {} if ratio is None else {"ratio": ratio}
    universe = Universe(
        [
            Listing("XYZ", "x", LONG_AGO, DAYS[6], successor="XYZD"),
            Listing("XYZD", "x", DAYS[6], DAYS[12], successor="XYZ", **back),
            Listing("XYZ", "x", DAYS[12]),
            Listing("ETF", "x", LONG_AGO),
        ]
    )
    result = plain_run(bars, buying(("XYZ", bought)), universe)
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("XYZ", D(held))]
    # 101 x 0.5 = 50.5 shares: half a share is paid at 100
    assert set(result.equity) == {D(100_000)}
    assert result.cash[-1] == D(100_000) - bought * 50 + (50 if ratio else 0)


def test_a_second_merger_into_a_reused_ticker_keeps_its_pending_split() -> None:
    """BBB's earlier company is paid out on DAYS[6]; RRR becomes BBB on DAYS[8] and TWO merges
    into it on DAYS[12], before BBB's first bar on DAYS[13]; BBB splits on DAYS[10]."""
    bars = [close_bar("BBB", d, 7) for d in DAYS[:6]] + [close_bar("RRR", d, 50) for d in DAYS[:5]]
    bars += [close_bar("TWO", d, 25) for d in DAYS[:12]] + [
        close_bar("BBB", d, 25) for d in DAYS[13:16]
    ]
    universe = Universe(
        [
            Listing("BBB", "x", LONG_AGO, DAYS[6], D(7)),
            Listing("BBB", "x", DAYS[8]),
            Listing("RRR", "x", LONG_AGO, DAYS[8], successor="BBB"),
            Listing("TWO", "x", LONG_AGO, DAYS[12], successor="BBB"),
        ]
    )
    split = CorporateAction("BBB", DAYS[10], ActionType.SPLIT, D(2))
    result = plain_run(bars, buying(("RRR", 100)), universe, corporate_actions=(split,))
    # the 100 RRR bought at 50 became 100 BBB, split into 200 at 25 before TWO joined
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("BBB", D(200))]
    assert set(result.equity) == {D(100_000)}


def test_shares_waiting_for_a_successor_without_data_are_paid_when_the_ticker_is_reused() -> None:
    """III becomes BBB, which has no data in the run and is paid out at 100 on DAYS[14], on
    DAYS[6]; QQQ takes the ticker III on DAYS[10]."""
    bars = [close_bar("III", d, 100) for d in DAYS[:6]] + [
        close_bar("QQQ", d, 50) for d in DAYS[:10]
    ]
    bars += [close_bar("III", d, 50) for d in DAYS[10:16]]
    universe = Universe(
        [
            Listing("III", "x", LONG_AGO, DAYS[6], successor="BBB"),
            Listing("BBB", "x", DAYS[6], DAYS[14], D(100)),
            Listing("QQQ", "x", LONG_AGO, DAYS[10], successor="III"),
            Listing("III", "x", DAYS[10]),
        ]
    )
    result = plain_run(bars, buying(("III", 100), ("QQQ", 200)), universe)
    # III's own 100 shares are paid at their last price, 100, and QQQ's 200 become III
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("III", D(200))]
    assert set(result.equity) == {D(100_000)}
    assert (
        f"III delisted on {DAYS[6]}: closed 100 at 100 (its last price: it became BBB, which "
        f"has no data in this run, and III is listed again on {DAYS[10]})"
    ) in result.warnings


def _merged(acq: list[Bar], actions: tuple[CorporateAction, ...]) -> BacktestResult:
    """100 OLD bought at 50; OLD merges one for one into ACQ, which trades, on DAYS[10]."""
    bars = [close_bar("OLD", d, 50) for d in DAYS[:10]] + acq
    bars += [close_bar("ETF", d, 10) for d in DAYS[:16]]
    universe = Universe(
        [
            Listing("OLD", "x", LONG_AGO, DAYS[10], successor="ACQ"),
            Listing("ACQ", "x", LONG_AGO),
            Listing("ETF", "x", LONG_AGO),
        ]
    )
    return plain_run(bars, buying(("OLD", 100)), universe, corporate_actions=actions)


def test_a_merger_names_the_old_tickers_actions_it_does_not_apply() -> None:
    dividend = CorporateAction("OLD", DAYS[10], ActionType.CASH_DIVIDEND, D(1))
    result = _merged([close_bar("ACQ", d, 50) for d in DAYS[:16]], (dividend,))
    assert result.equity[-1] == D(100_000)  # the change-day dividend under OLD is not paid
    assert (
        f"OLD became ACQ on {DAYS[10]}: OLD cash_dividend {DAYS[10]} not applied (actions dated "
        "before the change belong under OLD, later ones under ACQ)"
    ) in result.warnings


@pytest.mark.parametrize("reinvest", [False, True])
def test_a_cash_dividend_is_paid_per_share_of_each_contract(reinvest: bool) -> None:
    bars = [close_bar("X", d, 50) for d in DAYS[:3]] + [close_bar("X", d, 49) for d in DAYS[3:6]]
    instruments = {"X": Instrument("X", multiplier=D(10))}
    config = BacktestConfig(
        initial_cash=D(100_000),
        corporate_actions=(CorporateAction("X", DAYS[3], ActionType.CASH_DIVIDEND, D(1)),),
        reinvest_dividends=reinvest,
    )
    data = MarketData.from_bars(bars)
    result = run_backtest(data, instruments, buying(("X", 100)), config)
    # 100 units of 10 shares at 50: the price falls by the dividend, 1 x 10 x 100 = 1,000 is paid
    assert result.equity[2] == D(100_000)
    if reinvest:  # 1,000 buys 1,000 / (49 x 10) units
        ((kind, after),) = [(e.kind, e.after) for e in result.position_events]
        assert kind == "reinvest" and abs(after * 490 - 1_000) < D("1e-20")
        assert abs(result.equity[-1] - D(100_000)) < D("1e-20")
    else:
        assert result.equity[-1] == D(100_000)


@pytest.mark.parametrize("market", [None, "vn.hose"])
@pytest.mark.parametrize("end", [20, 25])  # on the seal date, a week later
def test_a_research_view_does_not_learn_a_delisting_inside_the_lockbox(
    tmp_path: Path, market: str | None, end: int
) -> None:
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i, day in enumerate(DAYS):  # 08:00 UTC: 15:00 in Vietnam, on the seal date too
        for symbol in ("ETF", "XYZ") if i < end else ("ETF",):
            rows.append(f"{symbol},{day}T08:00:00+00:00,50000,50000,50000,50000,10000")
    (tmp_path / "bars.csv").write_text("\n".join(rows) + "\n")
    listings = [
        {"symbol": "XYZ", "market": "x", "start": "2020-01-01"},
        {"symbol": "ETF", "market": "x", "start": "2020-01-01"},
    ]
    config = {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "buy_and_hold", "params": {"weights": {"XYZ": 0.9}}},
        "universe": {"listings": listings},
        "account": {"initial_cash": "1000000000"},
        **({} if market is None else {"market": market}),
    }
    study = Study.open("bust", path=tmp_path / "s.db")
    study.seal(DAYS[20])  # midnight UTC, 07:00 in Vietnam
    unaware = lab.run_backtest_config(config, base_dir=tmp_path, study=study).result
    listings[0] |= {"end": str(DAYS[end]), "delist_value": "0"}  # inside the lockbox
    run = lab.run_backtest_config(config, base_dir=tmp_path, study=study)
    assert from_ns(run.data.timeline[-1]).date() == DAYS[19]
    ((symbol, held),) = [(p.symbol, p.quantity) for p in run.result.final_positions if p.quantity]
    assert symbol == "XYZ" and held > 0  # still held at 50,000: the payoff of 0 is not known
    assert run.result.equity == unaware.equity
    assert not [w for w in run.result.warnings if "delisted" in w]
    # the same bars cut without a study: a run settles a later delisting at the end of its data
    rows = rows[:1] + [r for r in rows[1:] if r.split(",")[1][:10] < str(DAYS[20])]
    (tmp_path / "bars.csv").write_text("\n".join(rows) + "\n")
    cut = lab.run_backtest_config(config, base_dir=tmp_path)
    assert not [p for p in cut.result.final_positions if p.quantity]
    assert cut.result.equity[-1] < cut.result.equity[0] / 5  # 90% held, paid 0


def test_a_research_view_ending_before_the_successors_first_bar_runs(tmp_path: Path) -> None:
    """A sealed study cuts the data before NEW's first bar: what the config says about NEW (here
    the company's dividend, filed under both tickers, and a later split) is dropped with NEW,
    and OLD is held on.  A symbol in no data still stops the run."""
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i, day in enumerate(DAYS):
        price = 50 + i % 5
        tickers = ["ETF"] + (["OLD"] if i < 20 else ["NEW"] if i >= 22 else [])
        for symbol in tickers:
            stamp = f"{day}T08:00:00+00:00"
            rows.append(f"{symbol},{stamp},{price},{price + 1},{price - 1},{price},10000")
    (tmp_path / "bars.csv").write_text("\n".join(rows) + "\n")
    change = {"end": str(DAYS[20]), "successor": "NEW"}
    listings = [
        {"symbol": "OLD", "market": "x", "start": "2020-01-01", **change},
        {"symbol": "NEW", "market": "x", "start": str(DAYS[20])},
        {"symbol": "ETF", "market": "x", "start": "2020-01-01"},
    ]
    dividend = {"ex_date": str(DAYS[5]), "type": "cash_dividend", "value": "1"}
    actions = [{"symbol": s, **dividend} for s in ("OLD", "NEW")]
    actions.append({"symbol": "NEW", "ex_date": str(DAYS[25]), "type": "split", "value": "2"})
    config = {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "buy_and_hold", "params": {"weights": {"OLD": 1.0}}},
        "universe": {"listings": listings},
        "corporate_actions": {"actions": actions},
    }
    study = Study.open("rename", path=tmp_path / "s.db")
    study.seal(DAYS[22])  # the change (DAYS[20]) is in the view, NEW's first bar is not
    run = lab.run_backtest_config(config, base_dir=tmp_path, study=study)
    assert run.data.symbols == ("ETF", "OLD")
    assert from_ns(run.data.timeline[-1]).date() == DAYS[21]
    ((symbol, held),) = [(p.symbol, p.quantity) for p in run.result.final_positions]
    assert symbol == "OLD" and held > 0
    assert (
        f"OLD became NEW on {DAYS[20]}, but NEW has no data in this run: the position ({held}) "
        "stays OLD, valued at its last price"
    ) in run.result.warnings
    typo = {"symbol": "NWE", **dividend}
    config["corporate_actions"] = {"actions": [*actions, typo]}
    with pytest.raises(ValueError, match="corporate actions for symbols not in the data: NWE"):
        lab.run_backtest_config(config, base_dir=tmp_path, study=study)


def test_a_research_view_config_drops_only_what_belongs_to_the_hidden_symbols() -> None:
    def warned(symbol: str) -> StatusSpell:
        return StatusSpell(symbol, LONG_AGO, None, Status.WARNING)

    both = {"AAA": RateSeries(D(50)), "HID": RateSeries(D(50))}
    config = BacktestConfig(
        statuses=StatusTimeline([warned("AAA"), warned("HID")]),
        financing=Financing(locate=both, borrow=both),
        futures=FuturesConfig(final_prices={"HID": D(1)}, symbols=frozenset({"HID"})),
        foreign=ForeignAccount({"AAA": 10, "HID": 10}),
        corporate_actions=(
            CorporateAction("AAA", DAYS[2], ActionType.CASH_DIVIDEND, D(1)),
            CorporateAction("HID", DAYS[2], ActionType.CASH_DIVIDEND, D(1)),
        ),
    )
    data = MarketData.from_bars([close_bar("AAA", d, 30) for d in DAYS[:5]])
    view = research_view_config(config, ("AAA", "HID"), data)
    assert view.statuses is not None and view.statuses.symbols == ("AAA",)
    assert view.financing is not None and set(view.financing.locate) == {"AAA"}
    assert set(view.financing.borrow) == {"AAA"}
    assert view.futures is not None and view.futures.final_prices == {}
    assert view.futures.symbols == frozenset()
    assert view.foreign is not None and view.foreign.rooms == {"AAA": 10}
    assert [a.symbol for a in view.corporate_actions] == ["AAA"]
    instruments = {"AAA": Instrument("AAA")}
    run_backtest(data, instruments, buying(("AAA", 10)), view)  # runs on the view
    with pytest.raises(ValueError, match="for symbols not in the data: HID"):
        run_backtest(data, instruments, buying(("AAA", 10)), config)
    assert research_view_config(config, ("AAA",), data) is config  # nothing hidden


# ------------------------------------------------------------------ labels


def test_the_last_labels_of_a_delisted_name_are_its_payoff() -> None:
    closes = [100] * 9 + [80]
    bars = [close_bar("AAA", d, 100) for d in DAYS[:15]]
    bars += [close_bar("BBB", d, c) for d, c in zip(DAYS, closes, strict=False)]
    universe = Universe(
        [Listing("AAA", "x", LONG_AGO), Listing("BBB", "x", LONG_AGO, DAYS[12], D(40))]
    )
    panel = compute_features(
        MarketData.from_bars(bars), ["returns"], horizons=(1, 5), universe=universe
    )
    rows = [i for i, s in enumerate(panel["symbol"]) if s == "BBB"]
    one = [panel["fwd_ret_1"][i] for i in rows]
    five = [panel["fwd_ret_5"][i] for i in rows]
    assert one[8] == pytest.approx(80 / 100 - 1)  # an ordinary label inside the spell
    assert one[9] == pytest.approx(40 / 80 - 1)  # the payoff of 40 on the last close of 80
    assert five[4] == pytest.approx(80 / 100 - 1)
    assert five[5:9] == pytest.approx([40 / 100 - 1] * 4)
    assert five[9] == pytest.approx(40 / 80 - 1)
    paid = datetime.combine(DAYS[12], time(8), tzinfo=UTC)  # AAA's bar on the delisting date
    assert panel["label_end_1"][rows[9]] == paid == panel["label_end_5"][rows[5]]
    total_loss = Universe(
        [Listing("AAA", "x", LONG_AGO), Listing("BBB", "x", LONG_AGO, DAYS[12], D(0))]
    )
    wiped = compute_features(
        MarketData.from_bars(bars), ["returns"], horizons=(1,), universe=total_loss
    )
    assert wiped["fwd_ret_1"][rows[9]] == -1.0


def test_labels_never_reach_into_a_later_listing_of_the_ticker() -> None:
    bars = [close_bar("AAA", d, 100) for d in DAYS]
    bars += [close_bar("XYZ", d, 50) for d in DAYS[:10]]
    bars += [close_bar("XYZ", d, 200) for d in DAYS[20:]]
    data = MarketData.from_bars(bars)

    def xyz_labels(payoff: D | None) -> list[float | None]:
        universe = Universe(
            [
                Listing("AAA", "x", LONG_AGO),
                Listing("XYZ", "x", LONG_AGO, DAYS[11], payoff),
                Listing("XYZ", "x", DAYS[20]),
            ]
        )
        panel = compute_features(data, ["returns"], horizons=(1,), universe=universe)
        return [r for s, r in zip(panel["symbol"], panel["fwd_ret_1"], strict=True) if s == "XYZ"]

    unknown = xyz_labels(None)
    assert unknown[8:11] == [0.0, None, 0.0]  # never the +300% of the new company's price
    assert xyz_labels(D(0))[9] == -1.0
    plain = compute_features(data, ["returns"], horizons=(1,))
    assert [r for s, r in zip(plain["symbol"], plain["fwd_ret_1"], strict=True) if s == "XYZ"][
        9
    ] == pytest.approx(3.0)  # without a universe the panel cannot know


def test_labels_and_positions_cross_a_venue_transfer_alike() -> None:
    # HNX -> HOSE: last HNX session 23/12, no trading 24-25/12, first HOSE session 28/12
    days = [date(2026, 12, d) for d in (21, 22, 23, 28, 29, 30)]
    closes = [20_000, 20_000, 20_000, 22_000, 22_000, 22_000]
    bars = [close_bar("SHS", d, c) for d, c in zip(days, closes, strict=True)]
    universe = Universe(
        [
            Listing("SHS", "vn.hnx", LONG_AGO, date(2026, 12, 24), reason="transfer"),
            Listing("SHS", "vn.hose", date(2026, 12, 28)),
        ]
    )
    panel = compute_features(
        MarketData.from_bars(bars), ["returns"], horizons=(1, 2), universe=universe
    )
    assert panel["fwd_ret_1"][2] == pytest.approx(22_000 / 20_000 - 1)  # 23/12 -> 28/12
    assert panel["fwd_ret_2"][1] == pytest.approx(22_000 / 20_000 - 1)  # 22/12 -> 28/12
    assert panel["label_end_1"][2] == datetime.combine(days[3], time(8), tzinfo=UTC)
    result = plain_run(bars, buying(("SHS", 2)), universe)
    assert [(p.symbol, p.quantity) for p in result.final_positions] == [("SHS", D(2))]
    assert not any("SHS" in w for w in result.warnings)


# ------------------------------------------------------------------ stale ex-date references

MON, TUE, WED = date(2026, 3, 2), date(2026, 3, 3), date(2026, 3, 4)
DIVIDEND = CorporateAction("AAA", WED, ActionType.CASH_DIVIDEND, D(500))


def _dividend_run(days: list[date]) -> BacktestResult:
    prices = {MON: 10_000, TUE: 9_800, WED: 9_300}
    bars = [close_bar("AAA", d, prices[d]) for d in days]
    rules = {"AAA": HOSE}
    config = BacktestConfig(
        initial_cash=D(10**9), base_currency="VND", markets=rules, corporate_actions=(DIVIDEND,)
    )
    instruments = with_market_instruments({"AAA": Instrument("AAA")}, rules)
    return run_backtest(MarketData.from_bars(bars), instruments, Plan({}), config)


def test_an_ex_date_after_a_missing_session_warns_about_the_stale_reference() -> None:
    gappy = _dividend_run([MON, WED])
    assert any(
        "AAA cash_dividend 2026-03-04: the reference close is from 2026-03-02, not from the "
        "previous session 2026-03-03" in w
        for w in gappy.warnings
    )
    assert not any("reference close" in w for w in _dividend_run([MON, TUE, WED]).warnings)


def test_adjust_bars_warns_once_per_symbol_about_a_stale_reference() -> None:
    gappy = MarketData.from_bars([close_bar("AAA", MON, 100), close_bar("AAA", WED, 76)])
    div = CorporateAction("AAA", WED, ActionType.CASH_DIVIDEND, D(5))
    with pytest.warns(UserWarning, match="previous session 2026-03-03") as caught:
        _, factors = adjust_bars(gappy, [div], calendar=HOSE.calendar)
    assert len(caught) == 1
    assert factors["AAA"][0] == D("0.95")  # (100 - 5) / 100: the stale close of Monday
    full = MarketData.from_bars(
        [close_bar("AAA", d, p) for d, p in ((MON, 100), (TUE, 80), (WED, 76))]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, factors = adjust_bars(full, [div], calendar=HOSE.calendar)
    assert factors["AAA"][0] == D("0.9375")  # (80 - 5) / 80
    # without a calendar the sessions are the dates any symbol of the data has a bar on
    other = MarketData.from_bars(
        [*gappy.rows("AAA"), *(close_bar("BBB", d, 10) for d in (MON, TUE, WED))]
    )
    with pytest.warns(UserWarning, match="AAA cash_dividend 2026-03-04"):
        adjust_bars(other, [div])


# ------------------------------------------------------------------ futures lifecycle


def test_a_futures_contract_held_past_its_last_bar_warns() -> None:
    bars = [close_bar("ESM6", d, 5_000) for d in DAYS[:5]] + [
        close_bar("SPY", d, 500) for d in DAYS[:10]
    ]
    instruments = {"ESM6": Instrument("ESM6", multiplier=D(50)), "SPY": Instrument("SPY")}
    config = BacktestConfig(
        initial_cash=D(10**6), futures=FuturesConfig(symbols=frozenset({"ESM6"}))
    )
    data = MarketData.from_bars(bars)
    result = run_backtest(data, instruments, buying(("ESM6", 1)), config)
    assert (
        f"ESM6: futures position 1 was never settled: its last bar is from {DAYS[4]}, the run "
        f"ends on {DAYS[9]} and no expiry is known" in " ".join(result.warnings)
    )
    whole = run_backtest(
        MarketData.from_bars([b for b in bars if b.symbol == "ESM6"]),
        instruments,
        buying(("ESM6", 1)),
        config,
    )
    assert not any("never settled" in w for w in whole.warnings)


def test_the_vn30f_expiry_close_pays_the_income_tax_and_no_fee() -> None:
    contract = "VN30F2603"  # last trading day Thursday 2026-03-19
    days = VN30F.calendar.trading_days(date(2026, 3, 9), date(2026, 3, 20))
    bars = [close_bar(contract, d, 1_800) for d in days]
    instrument = Instrument(contract, currency="VND", tick_size=D("0.1"), multiplier=D(100_000))

    def expiry_fee(**config: object) -> D:
        cfg = BacktestConfig(
            initial_cash=D(10**10),
            base_currency="VND",
            markets={contract: VN30F},
            futures=FuturesConfig(final_prices={contract: D(1_800)}),
            **config,  # type: ignore[arg-type]
        )
        result = run_backtest(
            MarketData.from_bars(bars), {contract: instrument}, buying((contract, 1)), cfg
        )
        expiry = next(r for r in result.orders if r.order.tag == "expiry")
        (fill,) = [f for f in result.fills if f.order_id == expiry.order.id]
        return fill.fee

    # 0.1% x 1,800 x 100,000 x 17% / 2 = 15,300 VND; the 7,250 per-contract fee is not charged
    assert expiry_fee() == D(15_300)
    assert expiry_fee(cost=ZeroCost()) == D(0)  # given costs replace the venue schedule


def test_under_hedging_both_legs_pay_the_vn30f_expiry_tax() -> None:
    contract = "VN30F2603"
    days = VN30F.calendar.trading_days(date(2026, 3, 9), date(2026, 3, 20))
    instrument = Instrument(contract, currency="VND", tick_size=D("0.1"), multiplier=D(100_000))
    config = BacktestConfig(
        initial_cash=D(10**10),
        base_currency="VND",
        markets={contract: VN30F},
        futures=FuturesConfig(final_prices={contract: D(1_800)}),
        oms="hedging",
    )
    legs = Plan({0: lambda ctx: (ctx.order(contract, D(3)), ctx.order(contract, D(-1)))})
    bars = [close_bar(contract, d, 1_800) for d in days]
    result = run_backtest(MarketData.from_bars(bars), {contract: instrument}, legs, config)
    tags = {r.order.id: r.order.tag for r in result.orders}
    closes = [
        (f.side.value, f.quantity, f.fee) for f in result.fills if tags[f.order_id] == "expiry"
    ]
    # 15,300 VND per contract on the 3 long and the 1 short closed
    assert closes == [("sell", D(3), D(45_900)), ("buy", D(1), D(15_300))]


# ------------------------------------------------------------------ lab configs

SPEC = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 60, "seed": 3}},
    "strategy": {"name": "buy_and_hold", "params": {}},
}


def _synthetic_day(index: int) -> date:
    from vietquant.data.spec import load_data

    return from_ns(load_data(SPEC["data"]).data.timeline[index]).date()


def test_a_lab_run_with_an_inline_universe_pays_the_delisting() -> None:
    end = _synthetic_day(30)
    config = {
        **SPEC,
        "universe": {
            "listings": [
                {"symbol": "AAA", "market": "x", "start": "2000-01-01"},
                {
                    "symbol": "BBB",
                    "market": "x",
                    "start": "2000-01-01",
                    "end": end.isoformat(),
                    "delist_value": "0",
                    "reason": "bankrupt",
                },
            ],
            "memberships": [{"index": "IDX", "symbol": "AAA", "start": "2000-01-01"}],
        },
    }
    result = lab.run_backtest_config(config).result
    closing = [r for r in result.orders if r.order.tag == "delisting"]
    assert [(r.order.symbol, r.avg_price) for r in closing] == [("BBB", D(0))]
    assert any(f"BBB delisted on {end}" in w for w in result.warnings)
    held = {p.symbol for p in result.final_positions}
    assert held == {"AAA"}


def test_bars_outside_the_listings_warn_once_per_symbol() -> None:
    listed, ended = _synthetic_day(10), _synthetic_day(40)  # the data has 60 daily bars
    config = {
        **SPEC,
        "universe": {
            "listings": [
                {"symbol": "AAA", "market": "x", "start": listed.isoformat()},
                {"symbol": "BBB", "market": "x", "start": "2000-01-01", "end": ended.isoformat()},
            ]
        },
    }
    warnings_ = lab.run_backtest_config(config).result.warnings
    assert (
        f"AAA: the data has 10 bar(s) before its first listing on {listed}, which strategies "
        "and the benchmark still use; orders on those days are rejected"
    ) in warnings_
    assert (
        f"BBB: the data has 20 bar(s) on or after its listing ended on {ended}, which "
        "strategies still see; orders on those days are rejected"
    ) in warnings_
    assert sum(w.startswith(("AAA: the data", "BBB: the data")) for w in warnings_) == 2


def test_the_local_lab_tool_takes_an_inline_universe_and_no_universe_file() -> None:
    from vietquant.localtool.dispatch import invoke_local_tool

    end = _synthetic_day(30).isoformat()
    listings = [
        {"symbol": "AAA", "market": "x", "start": "2000-01-01"},
        {"symbol": "BBB", "market": "x", "start": "2000-01-01", "end": end, "delist_value": "0"},
    ]
    summary = invoke_local_tool(
        {"method": "lab_backtest", "params": {**SPEC, "universe": {"listings": listings}}}
    )
    assert any(f"BBB delisted on {end}: closed" in w for w in summary["warnings"])
    for block in ({"listings_file": "listings.csv"}, {"listings": [], "memberships_file": "m.csv"}):
        with pytest.raises(ValueError, match="file access is not available here"):
            invoke_local_tool({"method": "lab_backtest", "params": {**SPEC, "universe": block}})


def test_a_lab_universe_reads_csv_files_beside_the_config(tmp_path: Path) -> None:
    (tmp_path / "listings.csv").write_text(
        "symbol,market,start,end,delist_value\nAAA,x,2000-01-01,,\nBBB,x,2000-01-01,2019-02-01,0\n"
    )
    (tmp_path / "members.csv").write_text("index,symbol,start\nIDX,BBB,2000-01-01\n")
    block = {"listings_file": "listings.csv", "memberships_file": "members.csv"}
    config = lab.backtest_config({**SPEC, "universe": block}, ("AAA", "BBB"), base_dir=tmp_path)
    assert config.universe is not None
    assert config.universe.delisting("BBB") == Listing(
        "BBB", "x", date(2000, 1, 1), date(2019, 2, 1), D(0)
    )
    assert config.universe.members("IDX", date(2019, 1, 5)) == ("BBB",)


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({}, "exactly one of listings or listings_file"),
        ({"listings": [], "bogus": 1}, r"unknown keys \['bogus'\]"),
        (
            {"listings": [{"symbol": "AAA", "market": "x", "start": "2000-01-01", "x": "1"}]},
            r"universe.listings\[0\] has unknown keys \['x'\]",
        ),
        (
            {"listings": [{"symbol": "AAA", "market": "x", "start": "2000-01-01", "ratio": 2}]},
            r"universe.listings\[0\].ratio must be a string",
        ),
        (
            {"listings": [{"symbol": "AAA", "market": "x", "start": "1/1/2000"}]},
            r"universe.listings\[0\]: start must be YYYY-MM-DD",
        ),
        (
            {"listings": [{"symbol": "AAA", "market": "x", "start": "2000-01-01"}]},
            r"no listing for the data symbols \['BBB'\]",
        ),
        ({"listings": [], "listings_file": "l.csv"}, "exactly one"),
        ({"listings_file": "missing.csv"}, "universe.listings_file"),
        ({"listings": [], "memberships": "m.csv"}, "universe.memberships must be a list"),
    ],
)
def test_a_lab_universe_block_is_strict(block: dict, message: str) -> None:
    with pytest.raises(lab.LabConfigError, match=message):
        lab.backtest_config({**SPEC, "universe": block}, ("AAA", "BBB"))


def test_untrusted_configs_contain_universe_files(tmp_path: Path) -> None:
    (tmp_path / "listings.csv").write_text("symbol,market,start\nAAA,x,2000-01-01\n")

    def contain(name: object, where: str) -> str:
        return lab.contain_workspace_file(name, where, workspace=tmp_path)

    inside = {**SPEC, "universe": {"listings_file": "listings.csv"}}
    clean = lab.guard_untrusted_config(inside, contain)
    assert clean["universe"]["listings_file"] == str((tmp_path / "listings.csv").resolve())
    outside = {**SPEC, "universe": {"listings_file": "../listings.csv"}}
    with pytest.raises(lab.LabConfigError, match="universe.listings_file"):
        lab.guard_untrusted_config(outside, contain)
    with pytest.raises(lab.LabConfigError, match="file access is not available"):
        lab.guard_untrusted_config(inside, lab.refuse_files)


def test_universe_files_are_part_of_the_optimizer_cache_key(tmp_path: Path) -> None:
    path = tmp_path / "listings.csv"
    config = {**SPEC, "universe": {"listings_file": "listings.csv"}}
    path.write_text("symbol,market,start,end,delist_value\nBBB,x,2000-01-01,2019-02-01,0\n")
    zero = _spec_inputs(config, tmp_path)
    path.write_text("symbol,market,start,end,delist_value\nBBB,x,2000-01-01,2019-02-01,5\n")
    five = _spec_inputs(config, tmp_path)
    assert zero is not None and five is not None
    assert set(zero) == {"universe.listings_file"} and zero != five
    inline = {**SPEC, "universe": {"listings": [{"symbol": "AAA", "market": "x", "start": "x"}]}}
    assert _spec_inputs(inline, tmp_path) == {}  # inline rows are part of the spec itself
    assert _spec_inputs({**SPEC, "universe": {"listings_file": "gone.csv"}}, tmp_path) is None
