"""Tests for studio.audit on tiny hand-checkable inputs and the synthetic demo dataset."""

from __future__ import annotations

import math
import random
import statistics
from datetime import date, timedelta
from pathlib import Path

import pytest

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
