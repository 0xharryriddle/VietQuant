"""Tests for studio.audit on tiny hand-checkable inputs and the synthetic demo dataset."""

from __future__ import annotations

import math
import random
import statistics
from datetime import date, timedelta
from pathlib import Path

import pytest

from vietquant.markets.vn import hose
from vietquant.studio.audit import (
    audit,
    audit_article,
    audit_charts,
    build_audit_report,
    load_returns,
    load_trades,
)
from vietquant.studio.bundle import verify_bundle
from vietquant.studio.panel import INDEX_COLUMNS, PANEL_COLUMNS, MarketDataset, demo_dataset
from vietquant.tables import Table

TINY = [0.01, -0.02, 0.03, 0.01, -0.01, 0.02]


def _days(n: int, start: date = date(2026, 1, 5)) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _returns_table(values: list[float]) -> Table:
    return Table({"date": _days(len(values)), "return": values}, name="returns")


def test_hand_computed_metrics() -> None:
    sheet = audit(returns=_returns_table(TINY))
    mean, sd = statistics.fmean(TINY), statistics.stdev(TINY)
    assert sheet.kind == "audit"
    assert sheet.value("n_obs") == 6
    assert sheet.value("total_return") == pytest.approx(math.prod(1 + r for r in TINY) - 1)
    assert sheet.value("sharpe") == pytest.approx(mean / sd * math.sqrt(252))
    downside = math.sqrt(sum(min(r, 0) ** 2 for r in TINY) / 6)
    assert sheet.value("sortino") == pytest.approx(mean / downside * math.sqrt(252))
    assert sheet.value("ann_vol") == pytest.approx(sd * math.sqrt(252))
    # equity 1.01 -> 0.9898 is the only (and deepest) dip: -2%
    assert sheet.value("max_dd") == pytest.approx(-0.02)
    assert sheet.value("max_dd_obs") == 1
    growth = math.prod(1 + r for r in TINY)
    assert sheet.value("ann_return") == pytest.approx(growth ** (252 / 6) - 1)
    assert sheet.value("calmar") == pytest.approx(sheet.value("ann_return") / 0.02)
    assert sheet.value("n_trades") is None


def test_monthly_returns_meet_a_monthly_benchmark() -> None:
    dataset = demo_dataset()
    month_end: dict[tuple[int, int], tuple[date, float]] = {}
    for day, index, close in sorted(
        zip(
            dataset.indices["date"], dataset.indices["index"], dataset.indices["close"], strict=True
        )
    ):
        if index == "VNINDEX":
            month_end[(day.year, day.month)] = (day, close)
    ends = [month_end[k] for k in sorted(month_end)]
    index_moves = [b[1] / a[1] - 1 for a, b in zip(ends, ends[1:], strict=False)]  # month ends
    rng = random.Random(1)
    strategy = [0.6 * m + rng.gauss(0.005, 0.02) for m in index_moves]
    table = Table({"date": [d for d, _ in ends[1:]], "return": strategy}, name="returns")
    sheet = audit(returns=table, dataset=dataset)
    # the first month's period start is unknown, so the benchmark starts at the second month
    assert sheet.value("bench_ann_vol") == pytest.approx(
        statistics.stdev(index_moves[1:]) * math.sqrt(12), rel=1e-9
    )
    assert sheet.value("bench_corr") == pytest.approx(
        statistics.correlation(strategy[1:], index_moves[1:]), rel=1e-9
    )
    assert sheet.value("bench_corr") > 0.9


def test_dsr_falls_with_trials() -> None:
    rng = random.Random(1)
    table = _returns_table([rng.gauss(0.001, 0.01) for _ in range(300)])
    dsr = [audit(returns=table, n_trials=n).value("dsr") for n in (1, 5, 50, 500)]
    assert all(a > b for a, b in zip(dsr, dsr[1:], strict=False))
    psr = audit(returns=table).value("psr")
    assert dsr[0] == pytest.approx(psr)


def test_loaders_validate(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing column.*exit_price"):
        load_trades(Table({"symbol": ["A"], "entry_date": ["2026-01-05"]}))
    base = {
        "symbol": ["aaa"],
        "entry_date": ["2026-01-05"],
        "exit_date": ["2026-01-09"],
        "side": ["long"],
        "quantity": ["100"],
        "entry_price": ["10000"],
        "exit_price": ["10500"],
    }
    assert load_trades(Table(base))["symbol"] == ("AAA",)
    with pytest.raises(ValueError, match="side"):
        load_trades(Table({**base, "side": ["buy"]}))
    with pytest.raises(ValueError, match="before entry_date"):
        load_trades(Table({**base, "exit_date": ["2026-01-02"]}))
    with pytest.raises(ValueError, match="invalid number"):
        load_trades(Table({**base, "quantity": ["abc"]}))
    assert load_trades(Table({**base, "quantity": ["1,234,500"]}))["quantity"] == (1_234_500.0,)
    with pytest.raises(ValueError, match="row 2 entry_price.*not 25,5"):
        load_trades(Table({**base, "entry_price": ["25,5"]}))  # not 255
    with pytest.raises(ValueError, match="row 3 return.*takes no comma"):
        load_returns(Table({"date": ["2026-01-05", "2026-01-06"], "return": ["1%", "1,2%"]}))
    with pytest.raises(ValueError, match="missing column"):
        load_returns(Table({"date": ["2026-01-05"]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_returns(Table({"date": ["2026-01-05", "2026-01-05"], "return": ["0.1", "0.2"]}))
    path = tmp_path / "r.csv"
    path.write_text("date,return\n05/01/2026,1%\n06/01/2026,-0.5%\n", encoding="utf-8")
    table = load_returns(path)
    assert table["return"] == (pytest.approx(0.01), pytest.approx(-0.005))


# --------------------------------------------------------------------------- rule checks


def _tiny_market() -> MarketDataset:
    days = [
        date(2026, 11, 2),
        date(2026, 11, 3),
        date(2026, 11, 4),
        date(2026, 11, 5),
        date(2026, 11, 6),
        date(2026, 11, 9),
    ]
    rows = []
    for symbol, venue, ref in (("AAA", "HOSE", 10000.0), ("BBB", "HNX", 20000.0)):
        pct = 0.07 if venue == "HOSE" else 0.10
        for day in days:
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "venue": venue,
                    "open": ref,
                    "high": ref * (1 + pct),
                    "low": ref * (1 - pct),
                    "close": ref,
                    "volume": 1e6,
                    "ref": ref,
                    "ceiling": ref * (1 + pct),
                    "floor": ref * (1 - pct),
                }
            )
    panel = Table.from_rows(rows, PANEL_COLUMNS, name="panel")
    indices = Table.from_rows(
        [{"date": d, "index": "VNINDEX", "close": 1000.0} for d in days], INDEX_COLUMNS
    )
    return MarketDataset(panel, indices, {"source": "hand-built"})


def _trade(**kw: object) -> dict[str, object]:
    base = {
        "symbol": "AAA",
        "entry_date": date(2026, 11, 2),
        "exit_date": date(2026, 11, 5),
        "side": "long",
        "quantity": 100,
        "entry_price": 10000.0,
        "exit_price": 10100.0,
        "fees": None,
    }
    return {**base, **kw}


def test_vietnam_rule_violations_detected() -> None:
    rows = [
        _trade(),  # clean
        _trade(quantity=150),  # odd lot
        _trade(entry_price=11000.0),  # above the ceiling 10700
        _trade(entry_date=date(2026, 11, 3), exit_date=date(2026, 11, 4)),  # exit before T+2
        _trade(entry_price=10700.0),  # buy at the ceiling
        _trade(exit_price=9300.0),  # sell at the floor
        _trade(side="short"),  # short selling
        _trade(symbol="ZZZ"),  # no market data
    ]
    trades = Table.from_rows(
        rows,
        (
            "symbol",
            "entry_date",
            "exit_date",
            "side",
            "quantity",
            "entry_price",
            "exit_price",
            "fees",
        ),
    )
    sheet = audit(trades=trades, dataset=_tiny_market())
    assert sheet.value("rules_checked") == "yes"
    assert sheet.value("v_odd_lot") == 1
    assert sheet.value("v_outside_band") == 1
    assert sheet.value("v_early_exit") == 1
    assert sheet.value("v_limit_fill") == 2
    assert sheet.value("v_short_sale") == 1
    assert sheet.value("rule_unmatched") == 1
    # odd lot, band (+ range), early exit, short; the ZZZ trade has no symbol data
    assert sheet.value("rule_violation_trades") == 4
    flagged = {(r["trade"], r["rule"]) for r in sheet.tables["violations"].rows()}
    assert (2, "odd_lot") in flagged and (7, "short_sale") in flagged
    assert not any(t == 1 for t, _ in flagged)
    assert sheet.value("exec_status") == "violations"


# --------------------------------------------------------------------------- demo dataset


def _demo_trades(dataset: MarketDataset, limit: int = 120) -> Table:
    by_symbol: dict[str, list[dict[str, object]]] = {}
    for row in dataset.panel.rows():
        by_symbol.setdefault(str(row["symbol"]), []).append(row)
    out = []
    for symbol in sorted(by_symbol)[:12]:
        series = by_symbol[symbol]
        closes = [float(r["close"]) for r in series]  # type: ignore[arg-type]
        for i in range(20, len(series) - 7, 9):
            if closes[i] > max(closes[i - 20 : i]):
                entry, exit_ = series[i + 1], series[i + 6]
                out.append(
                    {
                        "symbol": symbol,
                        "entry_date": entry["date"],
                        "exit_date": exit_["date"],
                        "side": "long",
                        "quantity": 1000,
                        "entry_price": entry["open"],
                        "exit_price": exit_["close"],
                        "fees": None,
                    }
                )
    return Table.from_rows(
        out[:limit],
        (
            "symbol",
            "entry_date",
            "exit_date",
            "side",
            "quantity",
            "entry_price",
            "exit_price",
            "fees",
        ),
    )


@pytest.fixture(scope="module")
def demo() -> tuple[MarketDataset, Table]:
    dataset = demo_dataset(symbols=20, days=500)
    return dataset, _demo_trades(dataset)


def test_cost_sensitivity_monotone(demo: tuple[MarketDataset, Table]) -> None:
    dataset, trades = demo
    assert len(trades) >= 20
    sheet = audit(trades=trades, dataset=dataset)
    returns = [sheet.value(f"ret_cost_{m}") for m in (1, 2, 3)]
    assert returns[0] > returns[1] > returns[2]
    assert sheet.value("avg_cost") > 0
    if sheet.value("gross_expectancy") > 0:
        assert sheet.value("breakeven_mult") == pytest.approx(
            sheet.value("gross_expectancy") / sheet.value("avg_cost")
        )
    # per-trade mode (no dataset) is monotone too
    plain = audit(trades=trades)
    assert plain.value("basis") == "trade"
    values = [plain.value(f"ret_cost_{m}") for m in (1, 2, 3)]
    assert values[0] > values[1] > values[2]


def test_articles_and_bundle(demo: tuple[MarketDataset, Table], tmp_path: Path) -> None:
    dataset, trades = demo
    for lang in ("vi", "en"):
        sheet = audit(trades=trades, dataset=dataset)
        text = audit_article(sheet, lang)
        assert "Sharpe" in text and ("mô phỏng" in text or "synthetic" in text)
    root = build_audit_report(
        tmp_path / "out", trades=trades, dataset=dataset, n_trials=20, client="Quỹ X"
    )
    assert verify_bundle(root) == []
    assert (root / "article.vi.md").is_file() and (root / "thread.en.txt").is_file()
    first = (root / "thread.vi.txt").read_text(encoding="utf-8")
    assert "[Dữ liệu mô phỏng]" in first


def test_returns_only_bundle(tmp_path: Path) -> None:
    rng = random.Random(3)
    table = _returns_table([rng.gauss(0.0005, 0.01) for _ in range(260)])
    root = build_audit_report(tmp_path / "ret", returns=table, langs=("en",))
    assert verify_bundle(root) == []
    assert "not checked" in (root / "article.en.md").read_text(encoding="utf-8")


def test_charts_png(demo: tuple[MarketDataset, Table]) -> None:
    pytest.importorskip("matplotlib")
    dataset, trades = demo
    charts = audit_charts(audit(trades=trades, dataset=dataset), langs=("en",))
    assert {"equity.en", "drawdown.en", "card.en"} <= set(charts)
    assert all(data[:8] == b"\x89PNG\r\n\x1a\n" for data in charts.values())


@pytest.mark.parametrize("cell", ["0,012", "-0,005", "1,250", "1,234%"])
def test_return_columns_take_no_comma(cell: str) -> None:
    table = Table({"date": ["2026-01-05", "2026-01-06"], "return": ["0.01", cell]})
    with pytest.raises(ValueError, match="returns row 3 return.*takes no comma"):
        load_returns(table)


@pytest.mark.parametrize("period", ["daily", "weekly", "monthly"])
@pytest.mark.parametrize(("skip", "hole"), [(0, False), (7, False), (0, True)])
def test_a_series_equal_to_the_index_has_the_figures_of_the_benchmark(
    period: str, skip: int, hole: bool
) -> None:
    dataset = demo_dataset()
    closes = sorted(
        (d, c)
        for d, i, c in zip(
            dataset.indices["date"],
            dataset.indices["index"],
            dataset.indices["close"],
            strict=True,
        )
        if i == "VNINDEX"
    )
    key = {
        "daily": lambda d: d,
        "weekly": lambda d: d.isocalendar()[:2],
        "monthly": lambda d: (d.year, d.month),
    }[period]
    ends = list({key(d): (d, c) for d, c in closes}.values())[skip:]
    days = [d for d, _ in ends[1:]]
    moves = [b[1] / a[1] - 1 for a, b in zip(ends, ends[1:], strict=False)]
    missing = 0
    if hole:  # some periods are not listed: the next one still is one period's move
        missing = {"daily": 5, "weekly": 1, "monthly": 1}[period]
        middle = len(days) // 2
        del days[middle : middle + missing], moves[middle : middle + missing]
    sheet = audit(returns=Table({"date": days, "return": moves}), dataset=dataset)
    for name in ("total_return", "ann_return", "ann_vol", "max_dd", "sharpe"):
        assert sheet.value(f"cmp_{name}") == pytest.approx(sheet.value(f"bench_{name}")), name
    # a daily series is compared over every date; weekly and monthly lack the first one
    if period == "daily":
        assert sheet.value("cmp_n") == len(days)
    else:  # no benchmark for the first date, nor after a gap over 1.5 times the median one
        gaps = [(b - a).days for a, b in zip(days, days[1:], strict=False)]
        assert sheet.value("cmp_n") == sum(g <= 1.5 * statistics.median(gaps) for g in gaps)
    article = audit_article(sheet, "en")
    assert "is below the VNINDEX benchmark" not in article
    assert ("Strategy (benchmark's periods)" in article) == (period != "daily")


@pytest.mark.parametrize(
    ("column", "cell", "message"),
    [
        ("quantity", "1.000", "whole number of shares"),  # Vietnamese grouping: not 1
        ("quantity", "1.234", "whole number of shares"),
        ("entry_price", "25.500", "too small for prices in VND"),  # not 25.5 VND
    ],
)
def test_trade_log_refuses_dot_grouping(column: str, cell: str, message: str) -> None:
    trade = {"symbol": "AAA", "entry_date": "2026-01-05", "exit_date": "2026-01-09"}
    trade |= {"side": "long", "quantity": "100", "entry_price": "25500.0", "exit_price": "26000"}
    assert load_trades(Table({k: [v] for k, v in trade.items()}))["entry_price"] == (25500.0,)
    trade[column] = cell
    with pytest.raises(ValueError, match=message):
        load_trades(Table({k: [v] for k, v in trade.items()}))


def _hose_index(start: date, end: date) -> list[tuple[date, float]]:
    """A made-up index on the real HOSE sessions, holidays included."""
    calendar, rng, level = hose().calendar, random.Random(5), 1000.0
    out, day = [], start
    while day <= end:
        if calendar.is_trading_day(day):
            level *= 1 + rng.gauss(0.0002, 0.014)
            out.append((day, level))
        day += timedelta(days=1)
    return out


@pytest.mark.parametrize(
    "case",
    ["short week missing", "index starts late", "index lacks a day", "tuesdays and fridays"],
)
def test_returns_equal_to_the_index_never_differ_from_it(case: str) -> None:
    index = _hose_index(date(2021, 1, 4), date(2024, 6, 28))
    weekly = list({d.isocalendar()[:2]: (d, c) for d, c in index}.values())
    points, listed, missing = weekly, index, None
    if case == "short week missing":
        missing = date(2024, 2, 7)  # three sessions, the last before Tet
    elif case == "index starts late":
        listed = [p for p in index if p[0] >= date(2023, 9, 1)]
    elif case == "index lacks a day":
        points, listed = index, [p for p in index if p[0] != date(2023, 5, 10)]
    else:
        points = [p for p in index if p[0].weekday() in (1, 4)]
    rows = [(b[0], b[1] / a[1] - 1) for a, b in zip(points, points[1:], strict=False)]
    rows = [r for r in rows if r[0] != missing]
    dataset = demo_dataset(seed=1, symbols=5, days=60)
    table = [{"date": d, "index": "VNINDEX", "close": c} for d, c in listed]
    indices = Table.from_rows(table, ["date", "index", "close"], name="indices")
    dataset = MarketDataset(dataset.panel, indices, {"source": "test"})
    returns = Table({"date": [d for d, _ in rows], "return": [r for _, r in rows]})
    sheet = audit(returns=returns, dataset=dataset)
    assert sheet.value("cmp_total_return") == pytest.approx(sheet.value("bench_total_return"))
    assert "is below the VNINDEX benchmark" not in audit_article(sheet, "en")


def test_penny_prices_and_three_decimal_volumes_are_read() -> None:
    trade = {"symbol": ["PVX"], "entry_date": ["2026-01-05"], "exit_date": ["2026-01-09"]}
    trade |= {"side": ["long"], "quantity": ["500.000"], "entry_price": ["900.0"]}
    with pytest.raises(ValueError, match="whole number of shares"):  # alone, 500,000 or 500
        load_trades(Table(trade | {"exit_price": ["800.0"]}))
    loaded = load_trades(Table(trade | {"quantity": ["500.0"], "exit_price": ["800.00"]}))
    assert (loaded["quantity"], loaded["entry_price"]) == ((500.0,), (900.0,))
    with pytest.raises(ValueError, match="a trade log is in VND"):
        load_trades(Table(trade | {"quantity": ["500"], "exit_price": ["25.500"]}))
