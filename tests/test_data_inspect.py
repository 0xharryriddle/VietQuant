from __future__ import annotations

import json
import random
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.frames import DataError, bars_table
from vietquant.data.inspect import KINDS, inspect_bars
from vietquant.tables import Table


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def weekdays(start: datetime, n: int) -> list[datetime]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def rows(symbol: str, stamps: list[datetime], *, base: float = 100.0) -> dict[str, list[object]]:
    """Valid raw rows: a seeded random walk with ~0.4% daily moves and positive volume."""
    rng = random.Random(sum(map(ord, symbol)))
    closes, price = [], base
    for _ in stamps:
        price *= 1 + rng.gauss(0.0, 0.004)
        closes.append(round(price, 4))
    opens = [base, *closes[:-1]]
    return {
        "symbol": [symbol] * len(stamps),
        "ts": list(stamps),
        "open": opens,
        "high": [max(o, c) * 1.001 for o, c in zip(opens, closes, strict=True)],
        "low": [min(o, c) * 0.999 for o, c in zip(opens, closes, strict=True)],
        "close": closes,
        "volume": [1000.0 + i for i in range(len(stamps))],
    }


def table(*parts: dict[str, list[object]]) -> Table:
    return Table({k: [v for part in parts for v in part[k]] for k in parts[0]})


def kinds(report) -> list[str]:
    return list(report.issues["kind"])


DAYS = weekdays(utc(2024, 1, 1, 21), 40)


def test_clean_daily_data_scores_100() -> None:
    report = inspect_bars(table(rows("AAA", DAYS), rows("BBB", DAYS)))
    assert report.ok and report.summary["score"] == 100
    assert report.summary["frequency"] == "1d"
    assert report.summary["symbols"] == ["AAA", "BBB"] and report.summary["rows"] == 80
    assert len(report.issues) == 0
    assert report.symbols.columns == (
        "symbol", "rows", "first", "last", "missing", "duplicates", "invalid_ohlc",
        "zero_volume", "outliers", "stale", "coverage",
    )  # fmt: skip
    assert list(report.symbols["coverage"]) == [1.0, 1.0]
    assert report.summary["issues"] == dict.fromkeys(KINDS, 0)
    assert sum(report.coverage["present"]) == 80 and report.coverage.columns == (
        "symbol", "period", "expected", "present",
    )  # fmt: skip


def test_weekends_are_not_gaps_but_missing_weekdays_are() -> None:
    data = rows("AAA", DAYS)
    keep = [i for i, ts in enumerate(DAYS) if ts != utc(2024, 1, 10, 21)]  # Wednesday removed
    cut = {k: [v[i] for i in keep] for k, v in data.items()}
    report = inspect_bars(Table(cut))
    assert kinds(report) == ["gap"]
    assert report.issues["ts"][0] == utc(2024, 1, 11, 21)
    assert "1 missing" in report.issues["detail"][0]
    assert report.symbols["missing"] == (1,)
    assert report.symbols["coverage"][0] == pytest.approx(39 / 40)
    january = [r for r in report.coverage.rows() if r["period"] == "2024-01"][0]
    assert january["expected"] - january["present"] == 1
    assert report.ok  # gaps are warnings
    assert 90 < report.summary["score"] < 100


def test_seven_day_calendars_expect_weekend_bars() -> None:
    days = [utc(2024, 1, 1, 21) + timedelta(days=i) for i in range(30)]
    clean = inspect_bars(Table(rows("BTC", days)))
    assert clean.symbols["missing"] == (0,) and kinds(clean) == []
    keep = [i for i in range(30) if i != 5]  # a Saturday is missing
    gappy = inspect_bars(Table({k: [v[i] for i in keep] for k, v in rows("BTC", days).items()}))
    assert kinds(gappy) == ["gap"]


def test_midnight_close_bars_use_their_session_day() -> None:
    # a bar closing Saturday 00:00 UTC covers Friday; Monday's closes Tuesday 00:00
    closes = [d.replace(hour=0) + timedelta(days=1) for d in weekdays(utc(2024, 1, 1), 15)]
    assert kinds(inspect_bars(Table(rows("X", closes)))) == []


def test_intraday_gaps_ignore_overnight_breaks() -> None:
    day1 = [utc(2024, 1, 2, 14, 30) + timedelta(minutes=5 * i) for i in range(12)]
    day2 = [utc(2024, 1, 3, 14, 30) + timedelta(minutes=5 * i) for i in range(12)]
    clean = inspect_bars(Table(rows("X", day1 + day2)))
    assert clean.summary["frequency"] == "5min" and kinds(clean) == []
    broken = day1[:5] + day1[8:] + day2  # three bars missing inside day 1
    report = inspect_bars(Table(rows("X", broken)))
    assert kinds(report) == ["gap"] and report.symbols["missing"] == (3,)
    assert "3 missing" in report.issues["detail"][0]


def test_frequency_override_and_validation() -> None:
    hourly = [utc(2024, 1, 2, 9) + timedelta(hours=i) for i in range(6)]
    report = inspect_bars(Table(rows("X", hourly)), frequency="30min")
    assert report.summary["frequency"] == "30min" and report.symbols["missing"] == (5,)
    for bad in ("1mo", "soon", "0h"):
        with pytest.raises(DataError):
            inspect_bars(Table(rows("X", hourly)), frequency=bad)


def test_duplicates_unsorted_and_scoring() -> None:
    data = rows("AAA", DAYS[:10])
    order = [0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 9]  # 4/3 swapped (unsorted) and a repeated last row
    report = inspect_bars(Table({k: [v[i] for i in order] for k, v in data.items()}))
    assert sorted(kinds(report)) == ["duplicate", "unsorted"]
    assert report.symbols["duplicates"] == (1,)
    assert not report.ok  # duplicates are errors
    assert report.summary["severities"] == {"error": 1, "warning": 1, "info": 0}
    assert report.summary["score"] == pytest.approx(100 - 100 * (2 + 1) / 11, abs=0.01)


def test_invalid_rows_are_reported_not_raised() -> None:
    data = rows("AAA", DAYS[:12])
    data["high"][1] = data["low"][1] - 1.0  # high below low
    data["open"][2] = 0.0  # non-positive
    data["close"][3] = None  # missing
    data["volume"][4] = -5.0  # negative
    data["volume"][5] = 0.0  # zero (informational)
    data["close"][6] = "n/a"  # text in a price cell
    data["low"][7] = data["open"][7] + 1.0  # low above open
    report = inspect_bars(Table(data))
    by_kind = {k: kinds(report).count(k) for k in set(kinds(report))}
    assert by_kind["invalid_ohlc"] == 2
    assert by_kind["nonpositive_price"] == 3
    assert by_kind["negative_volume"] == 1 and by_kind["zero_volume"] == 1
    assert not report.ok
    assert report.symbols["invalid_ohlc"] == (5,)  # invalid_ohlc + nonpositive_price rows
    severities = dict(zip(report.issues["kind"], report.issues["severity"], strict=True))
    assert severities["zero_volume"] == "info" and severities["invalid_ohlc"] == "error"
    assert 0 <= report.summary["score"] < 100


def test_string_cells_from_csv_style_tables_are_coerced() -> None:
    data = rows("AAA", DAYS[:5])
    text = {k: [None if v is None else str(v) for v in col] for k, col in data.items()}
    text["ts"] = [ts.isoformat() for ts in data["ts"]]  # type: ignore[attr-defined]
    assert inspect_bars(Table(text)).summary["score"] == 100


def test_naive_timestamps_are_read_as_utc_and_bad_ones_raise() -> None:
    data = rows("AAA", DAYS[:5])
    naive = dict(data, ts=[d.replace(tzinfo=None).isoformat() for d in DAYS[:5]])
    assert inspect_bars(Table(naive)).summary["start"] == "2024-01-01T21:00:00Z"
    with pytest.raises(DataError, match=r"row 0: column 'ts' is not an ISO-8601"):
        inspect_bars(Table(dict(data, ts=["x"] + data["ts"][1:])))
    with pytest.raises(DataError, match="missing column 'close'"):
        inspect_bars(Table({k: v for k, v in data.items() if k != "close"}))
    with pytest.raises(DataError, match="no rows"):
        inspect_bars(Table({k: [] for k in data}))
    with pytest.raises(TypeError):
        inspect_bars(42)


def test_outlier_returns_by_robust_z_and_large_moves() -> None:
    data = rows("AAA", DAYS)
    for k in ("open", "high", "low", "close"):
        data[k][20] = float(data[k][20]) * 1.2  # +20%: far above typical moves of ~0.3%
        data[k][21] = float(data[k][21]) * 1.2
    report = inspect_bars(Table(data))
    flagged = [r for r in report.issues.rows() if r["kind"] == "outlier_return"]
    # the jump in (bar 20) and the reversal out (bar 22); staying elevated on bar 21 is not a move
    assert [r["ts"] for r in flagged] == [DAYS[20], DAYS[22]]
    assert "robust z" in flagged[0]["detail"]
    assert report.symbols["outliers"] == (2,)
    # a halving trips the 50% rule even without enough history for a z-score
    short = rows("BBB", DAYS[:4])
    for k in ("open", "high", "low", "close"):
        short[k][3] = float(short[k][3]) * 0.4
    assert kinds(inspect_bars(Table(short))) == ["outlier_return"]


def test_stale_runs_need_five_identical_flat_or_zero_volume_bars() -> None:
    data = rows("AAA", DAYS[:20])
    for i in range(5, 10):  # five bars: same close, zero volume
        data["close"][i] = 105.0
        data["open"][i] = data["high"][i] = data["low"][i] = 105.0
        data["volume"][i] = 0.0
    for i in range(12, 16):  # only four: not stale
        data["open"][i] = data["high"][i] = data["low"][i] = data["close"][i] = 107.0
    report = inspect_bars(Table(data))
    stale = [r for r in report.issues.rows() if r["kind"] == "stale_price"]
    assert [r["ts"] for r in stale] == [DAYS[5]] and "5 consecutive" in stale[0]["detail"]
    assert report.symbols["stale"] == (1,) and report.symbols["zero_volume"] == (5,)
    # identical closes with real volume and a real range are just a flat market
    flat = rows("BBB", DAYS[:20])
    for i in range(5, 12):
        flat["close"][i] = 100.0
    assert "stale_price" not in kinds(inspect_bars(Table(flat)))


def test_accepts_market_data_and_bar_sequences() -> None:
    bars = [
        Bar(
            "AAA",
            to_ns(ts),
            Decimal("10"),
            Decimal("11"),
            Decimal("9"),
            Decimal("10.5"),
            Decimal(5),
        )
        for ts in DAYS[:10]
    ]
    from_data = inspect_bars(MarketData.from_bars(bars))
    from_list = inspect_bars(bars)
    from_table = inspect_bars(bars_table(MarketData.from_bars(bars)))
    assert from_data.summary == from_list.summary == from_table.summary
    assert from_data.summary["frequency"] == "1d" and from_data.ok
    with pytest.raises(DataError, match="no rows"):
        inspect_bars([])


def test_report_to_dict_is_json_safe_and_complete() -> None:
    data = rows("AAA", DAYS[:12])
    data["volume"][3] = 0.0
    report = inspect_bars(Table(data))
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert set(payload) == {"summary", "symbols", "issues", "coverage", "ok"}
    assert payload["issues"]["ts"][0].endswith("Z") and payload["issues"]["kind"] == ["zero_volume"]
    assert payload["symbols"]["first"] == ["2024-01-01T21:00:00Z"]
    assert payload["ok"] is True and payload["summary"]["issues"]["zero_volume"] == 1


def test_inspection_works_without_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    assert inspect_bars(Table(rows("AAA", DAYS))).ok


def test_pandas_frame_input() -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    data = rows("AAA", DAYS[:10])
    data["high"][2] = float(data["low"][2]) - 1.0
    report = inspect_bars(pd.DataFrame(data))
    assert "invalid_ohlc" in kinds(report) and not report.ok
