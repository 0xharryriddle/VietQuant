from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.research.trades import (
    edge_scan,
    expectancy,
    rule_significance,
    shuffle_trades,
    trade_breakdown,
)
from vietquant.tables import Table

MON = datetime(2024, 1, 1, tzinfo=UTC)  # a Monday


def trades_table() -> Table:
    rows = [
        # tag, reason, symbol, entry offset days, hold days, pnl, return, mae
        ("trend", "stop", "AAA", 0, 1, -10.0, -0.02, 0.025),
        ("trend", "target", "AAA", 1, 3, 30.0, 0.06, 0.01),
        ("trend", "target", "BBB", 2, 5, 20.0, 0.04, 0.005),
        ("revert", "stop", "BBB", 7, 2, -5.0, -0.01, 0.015),
        ("revert", "time", "CCC", 35, 10, 0.0, 0.0, 0.004),
        ("revert", "target", "CCC", 36, 1, 15.0, 0.03, 0.002),
    ]
    entry = [MON + timedelta(days=r[3]) for r in rows]
    return Table(
        {
            "symbol": [r[2] for r in rows],
            "direction": ["long"] * 6,
            "entry_ts": entry,
            "exit_ts": [e + timedelta(days=r[4]) for e, r in zip(entry, rows, strict=False)],
            "pnl": [r[5] for r in rows],
            "return": [r[6] for r in rows],
            "holding_seconds": [r[4] * 86400.0 for r in rows],
            "tag": [r[0] for r in rows],
            "exit_reason": [r[1] for r in rows],
            "mae": [r[7] for r in rows],
        }
    )


def by_key(table: Table, key: str) -> dict:
    return {r[key]: r for r in table.rows()}


def test_breakdown_by_tag_matches_hand_computation() -> None:
    out = by_key(trade_breakdown(trades_table(), "tag"), "tag")
    trend, revert = out["trend"], out["revert"]
    assert (trend["trades"], trend["wins"], trend["losses"], trend["draws"]) == (3, 2, 1, 0)
    assert trend["win_rate"] == pytest.approx(2 / 3)
    assert trend["total_pnl"] == 40.0 and trend["avg_pnl"] == pytest.approx(40 / 3)
    assert trend["profit_factor"] == pytest.approx(50 / 10)
    assert trend["avg_return"] == pytest.approx((-0.02 + 0.06 + 0.04) / 3)
    assert trend["avg_holding"] == pytest.approx((1 + 3 + 5) * 86400 / 3)
    assert (revert["wins"], revert["losses"], revert["draws"]) == (1, 1, 1)
    assert revert["profit_factor"] == pytest.approx(15 / 5)


def test_breakdowns_conserve_totals_for_every_key() -> None:
    table = trades_table()
    total_pnl = sum(table["pnl"])
    for by in (
        "tag",
        "exit_reason",
        "symbol",
        "side",
        "weekday",
        "month",
        "month_of_year",
        "year",
        "holding",
        ["tag", "exit_reason"],
        ("symbol", "weekday"),
    ):
        out = trade_breakdown(table, by)
        assert sum(out["trades"]) == 6, by
        assert sum(out["total_pnl"]) == pytest.approx(total_pnl), by
    assert tuple(by_key(trade_breakdown(table, "side"), "side")) == ("long",)


def test_weekday_month_and_holding_groups() -> None:
    table = trades_table()
    weekdays = trade_breakdown(table, "weekday")
    # entries: Mon, Tue, Wed, Mon(+7), Mon(+35 -> Feb 5), Tue(+36)
    assert list(weekdays["weekday"]) == ["Mon", "Tue", "Wed"]
    assert list(weekdays["trades"]) == [3, 2, 1]
    months = by_key(trade_breakdown(table, "month"), "month")
    assert months["2024-01"]["trades"] == 4 and months["2024-02"]["trades"] == 2
    assert list(trade_breakdown(table, "month_of_year")["month_of_year"]) == ["01", "02"]
    hold = trade_breakdown(table, "holding", holding_bins=[0, 2 * 86400, 20 * 86400])
    assert list(hold["trades"]) == [2, 4]
    assert hold["holding"][0] == "[0, 172800)"
    quant = trade_breakdown(table, "holding", holding_bins=2)
    assert sum(quant["trades"]) == 6 and len(quant) == 2
    multi = trade_breakdown(table, ["tag", "exit_reason"])
    assert multi.columns[:2] == ("tag", "exit_reason") and len(multi) == 5


def test_breakdown_errors_and_missing_values() -> None:
    table = trades_table()
    with pytest.raises(ValueError, match="unknown column"):
        trade_breakdown(table, "nope")
    with pytest.raises(ValueError, match="pnl"):
        trade_breakdown(table.select("tag"), "tag")
    with pytest.raises(ValueError):
        trade_breakdown(table, [])
    no_hold = table.select("tag", "pnl")
    with pytest.raises(ValueError, match="holding"):
        trade_breakdown(no_hold, "holding")
    with_none = Table({"tag": ["a", None, "a"], "pnl": [1.0, -2.0, 3.0]})
    out = by_key(trade_breakdown(with_none, "tag"), "tag")
    assert out["none"]["trades"] == 1 and out["a"]["total_pnl"] == 4.0


def test_expectancy_matches_the_freqtrade_example() -> None:
    assert expectancy(0.28, 5.0) == pytest.approx(0.68)
    assert expectancy(0.5, 1.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        expectancy(1.5, 1.0)


def test_edge_scan_is_a_hand_checkable_stop_scan() -> None:
    table = trades_table()
    scan = edge_scan(table, [0.02, 0.05])
    rows = {r["stop"]: r for r in scan.rows()}
    # stop 2%: trade 1 (mae 2.5%) and trade 4? mae .015 no; only the first is stopped at -2%
    r = rows[0.02]
    assert r["stopped"] == 1 and r["trades"] == 6
    wins = [0.06, 0.04, 0.03]
    losses = [0.02, 0.01]  # -0.02 (stopped) and -0.01
    assert r["win_rate"] == pytest.approx(3 / 6)
    assert r["avg_win"] == pytest.approx(sum(wins) / 3)
    assert r["avg_loss"] == pytest.approx(sum(losses) / 2)
    rr = (sum(wins) / 3) / (sum(losses) / 2)
    assert r["risk_reward"] == pytest.approx(rr)
    assert r["expectancy"] == pytest.approx(rr * 0.5 - 0.5)
    assert r["mean_return"] == pytest.approx((-0.02 + 0.06 + 0.04 - 0.01 + 0.0 + 0.03) / 6)
    # a wide stop never fires and reproduces the actual outcomes
    wide = rows[0.05]
    assert wide["stopped"] == 0
    assert wide["mean_return"] == pytest.approx(sum(table["return"]) / 6)
    with pytest.raises(ValueError):
        edge_scan(table, [1.5])
    with pytest.raises(ValueError, match="mae"):
        edge_scan(table.select("return"), [0.02])


def test_shuffle_trades_preserves_total_and_changes_the_path() -> None:
    returns = [0.05, -0.04, 0.03, -0.06, 0.02, 0.04, -0.01, -0.03, 0.06, 0.01]
    out = shuffle_trades(returns, n=400, seed=1)
    assert out["final_return"] == pytest.approx(math.prod(1 + r for r in returns) - 1)
    dd = out["max_drawdown"]
    assert dd["worst"] <= dd["p05"] <= dd["p50"] <= dd["p95"] <= 0.0
    assert dd["worst"] < dd["p95"]  # order matters for drawdown
    assert out["observed_max_drawdown"] <= 0.0
    assert 0.0 <= out["drawdown_percentile"] <= 1.0
    assert shuffle_trades(returns, n=400, seed=1) == out
    # losses first is the worst order, so almost every shuffle is milder than it
    assert shuffle_trades(sorted(returns), n=300, seed=2)["drawdown_percentile"] > 0.9
    table = Table({"return": returns})
    assert shuffle_trades(table, n=50, seed=1)["final_return"] == out["final_return"]
    with pytest.raises(ValueError):
        shuffle_trades([0.1])
    with pytest.raises(ValueError):
        shuffle_trades(returns, n=0)


def random_world(seed: int, n: int = 300):
    rng = random.Random(seed)
    returns = [rng.gauss(0.0, 0.01) for _ in range(n)]
    signals = [rng.choice((-1, 0, 1)) for _ in range(n)]
    return signals, returns


def test_rule_significance_has_nominal_size_for_random_rules() -> None:
    rejections = 0
    runs = 120
    for seed in range(runs):
        signals, returns = random_world(seed)
        out = rule_significance(signals, returns, n=39, seed=seed)
        rejections += out["p_value"] <= 0.05
    assert 0.0 < rejections / runs <= 0.12


def test_rule_significance_detects_a_planted_edge() -> None:
    rng = random.Random(3)
    signals = [rng.choice((-1, 1)) for _ in range(400)]
    returns = [0.004 * s + rng.gauss(0, 0.01) for s in signals]
    out = rule_significance(signals, returns, n=199, seed=1)
    assert out["p_value"] == pytest.approx(1 / 200)
    assert out["observed_mean"] > out["null_mean"] + 5 * out["null_std"]
    block = rule_significance(signals, returns, n=99, seed=1, block=5)
    assert block["p_value"] <= 0.02


def test_rule_significance_detrend_separates_drift_from_timing() -> None:
    rng = random.Random(4)
    returns = [0.003 + rng.gauss(0, 0.01) for _ in range(500)]
    always_long = [1] * 500
    raw = rule_significance(always_long, returns, n=199, seed=1, detrend=False)
    timing = rule_significance(always_long, returns, n=199, seed=1, detrend=True)
    assert raw["p_value"] <= 0.02  # profitable thanks to the drift
    assert timing["observed_mean"] == pytest.approx(0.0, abs=1e-12)  # but no timing skill
    assert timing["p_value"] > 0.3
    with pytest.raises(ValueError):
        rule_significance([1] * 5, [0.1] * 4)
    with pytest.raises(ValueError, match="10"):
        rule_significance([1] * 5, [0.1] * 5)
    with pytest.raises(ValueError):
        rule_significance([1] * 20, [0.1] * 20, block=0.5)
