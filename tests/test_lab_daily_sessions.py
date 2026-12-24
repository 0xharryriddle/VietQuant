"""Daily-bar session labels through a lab config ``data`` block and the ``data`` CLI.

Synthetic HOSE bars only.  A Vietnamese trading date ``d`` closes at 15:00 Vietnam time, which is
``d`` 08:00 UTC (Vietnam is UTC+7 without DST); a vendor that stamps the next local midnight
writes ``d`` 17:00 UTC.  Expected stamps are built from those two facts, not from the code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vietquant import lab
from vietquant.cli.main import main
from vietquant.core.domain import to_ns
from vietquant.core.spec import LabConfigError
from vietquant.data.sessions import mixed_daily_clocks
from vietquant.data.spec import load_data
from vietquant.markets import get_market

HOSE = get_market("vn.hose").calendar
# 2 March .. 17 April 2026: 35 sessions, no Vietnamese holiday in between
DAYS = HOSE.trading_days(date(2026, 3, 2), date(2026, 4, 17))


def at_08z(d: date) -> str:
    return f"{d.isoformat()}T08:00:00+00:00"


def at_17z(d: date) -> str:
    return f"{d.isoformat()}T17:00:00+00:00"


def ns_08z(d: date) -> int:
    return to_ns(datetime(d.year, d.month, d.day, 8, tzinfo=UTC))


def write_csv(
    path: Path,
    days: Iterable[date],
    stamp: Callable[[date], str],
    symbols: Iterable[str] = ("AAA",),
) -> Path:
    """A flat-OHLC price path on the HOSE tick (50 VND) moving at most 4.5% a day."""
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    for k, symbol in enumerate(symbols):
        for i, d in enumerate(days):
            price = 20_000 + 50 * ((5 * i + 3 * k) % 19)
            lines.append(f"{symbol},{stamp(d)},{price},{price},{price},{price},1000000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def config(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": "daily sessions",
        "data": data,
        "market": "vn.hose",
        "strategy": {"name": "sma_crossover", "params": {"fast": 3, "slow": 8}},
        "account": {"initial_cash": "1000000000"},
    }


def test_declared_vendor_stamps_run_like_session_close_stamps(tmp_path: Path) -> None:
    write_csv(tmp_path / "close.csv", DAYS, at_08z)
    write_csv(tmp_path / "vendor.csv", DAYS, at_17z)
    plain = lab.run_backtest_config(config({"csv": "close.csv"}), base_dir=tmp_path)
    declared = lab.run_backtest_config(
        config({"csv": "vendor.csv", "session": "end", "market": "vn.hose"}), base_dir=tmp_path
    )
    assert declared.result.timestamps == plain.result.timestamps == tuple(map(ns_08z, DAYS))
    assert declared.result.equity == plain.result.equity
    assert declared.result.fills == plain.result.fills and plain.result.fills
    assert not any("daily bar(s)" in w for w in declared.result.warnings)


def test_undeclared_vendor_stamps_run_with_a_warning_for_lost_sessions(tmp_path: Path) -> None:
    write_csv(tmp_path / "vendor.csv", DAYS, at_17z)
    legacy = lab.run_backtest_config(config({"csv": "vendor.csv"}), base_dir=tmp_path)
    # 17:00 UTC on d is 00:00 on d + 1 in Vietnam: every bar before a closed day is lost
    lost = sum(not HOSE.is_trading_day(d + timedelta(days=1)) for d in DAYS)
    assert lost == 7  # the seven Fridays
    assert any(w.startswith(f"AAA: {lost} daily bar(s)") for w in legacy.result.warnings)


def test_two_stamping_sources_in_one_file_are_refused(tmp_path: Path) -> None:
    lines = write_csv(tmp_path / "a.csv", DAYS, at_08z).read_text().splitlines()
    other = write_csv(tmp_path / "b.csv", DAYS, at_17z, ("BBB",)).read_text().splitlines()
    (tmp_path / "mixed.csv").write_text("\n".join(lines + other[1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="daily bars on two clocks"):
        lab.run_backtest_config(config({"csv": "mixed.csv"}), base_dir=tmp_path)
    with pytest.raises(LabConfigError, match=r"data\.session: AAA: .*neither 24 h after"):
        load_data({"csv": "mixed.csv", "session": "end", "market": "vn.hose"}, base_dir=tmp_path)


def test_a_date_column_keeps_its_default_and_restamps_when_declared(tmp_path: Path) -> None:
    write_csv(tmp_path / "dates.csv", DAYS, date.isoformat)
    tz = {"csv": "dates.csv", "tz": "Asia/Ho_Chi_Minh"}
    kept = load_data(tz, base_dir=tmp_path).data  # local midnight: 17:00 UTC the day before
    first = DAYS[0] - timedelta(days=1)
    assert kept.timeline[0] == to_ns(datetime(first.year, first.month, first.day, 17, tzinfo=UTC))
    declared = load_data({**tz, "session": "start", "market": "vn.hose"}, base_dir=tmp_path)
    assert declared.data.timeline == tuple(map(ns_08z, DAYS))
    with pytest.raises(ValueError, match="timestamp needs a UTC offset"):  # a label is no zone
        load_data({"csv": "dates.csv", "session": "start", "market": "vn.hose"}, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"session": "end"}, "go together"),
        ({"market": "vn.hose"}, "go together"),
        ({"session": "noon", "market": "vn.hose"}, "data.session must be one of"),
        ({"session": "close", "market": "vn.hose", "close": "25:00"}, "data.close"),
        ({"session": "close", "market": "vn.hose", "off_calendar": "skip"}, "off_calendar"),
        ({"session": "close", "market": "nowhere.exchange"}, "data.session"),
        ({"session": "close", "market": {"BBB": "vn.hose"}}, "AAA: no market given"),
        ({"session": "close", "market": {}}, "at least one symbol"),
    ],
)
def test_session_keys_are_validated(tmp_path: Path, extra: dict, message: str) -> None:
    write_csv(tmp_path / "close.csv", DAYS, at_08z)
    with pytest.raises(LabConfigError, match=message):
        load_data({"csv": "close.csv", **extra}, base_dir=tmp_path)


def test_synthetic_data_takes_no_session_or_time_zone() -> None:
    synthetic = {"symbols": ["AAA"], "periods": 40, "seed": 1}
    with pytest.raises(LabConfigError, match="not synthetic"):
        load_data({"synthetic": synthetic, "session": "close", "market": "vn.hose"})
    with pytest.raises(LabConfigError, match="data.tz applies"):
        load_data({"synthetic": synthetic, "tz": "UTC"})


def test_five_thousand_vendor_bars_keep_their_trading_dates(tmp_path: Path) -> None:
    days = HOSE.trading_days(date(2022, 1, 4), date(2026, 6, 30))[:1000]
    assert len(days) == 1000
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE")
    write_csv(tmp_path / "vendor.csv", days, at_17z, symbols)
    market = dict.fromkeys(symbols, "vn.hose")
    data = load_data(
        {"csv": "vendor.csv", "session": "end", "market": market}, base_dir=tmp_path
    ).data
    expected = list(map(ns_08z, days))
    assert sum(len(data.rows(s)) for s in symbols) == 5000
    for symbol in symbols:
        assert [bar.ts_ns for bar in data.rows(symbol)] == expected
    assert data.timeline == tuple(expected) and mixed_daily_clocks(data) is None


def test_cli_convert_writes_the_same_bars_the_config_declares(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_csv(tmp_path / "vendor.csv", DAYS, at_17z)
    fixed = tmp_path / "fixed.csv"
    argv = ["data", "convert", str(tmp_path / "vendor.csv"), str(fixed)]
    assert main([*argv, "--session", "end", "--market", "vn.hose"]) == 0
    plain = load_data({"csv": "fixed.csv"}, base_dir=tmp_path).data
    declared = load_data(
        {"csv": "vendor.csv", "session": "end", "market": "vn.hose"}, base_dir=tmp_path
    ).data
    assert plain.timeline == declared.timeline == tuple(map(ns_08z, DAYS))
    assert [b.close for b in plain.rows("AAA")] == [b.close for b in declared.rows("AAA")]
    assert main([*argv, "--session", "end"]) != 0  # the label needs its venue
    assert "go together" in capsys.readouterr().err
    inspect = ["data", "inspect", str(tmp_path / "vendor.csv"), "--market", "vn.hose"]
    assert main(inspect) == 1  # Friday bars read as Saturdays
    assert "off_calendar" in capsys.readouterr().out
    assert main([*inspect, "--session", "end"]) == 0
