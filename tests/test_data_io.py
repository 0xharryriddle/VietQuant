from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.frames import DataError, bars_table
from vietquant.data.io import (
    parse_rule,
    query_table,
    read_bars,
    read_bars_sql,
    read_table,
    resample_bars,
    write_bars,
)

HEADER = "symbol,timestamp,open,high,low,close,volume\n"


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def make(symbol: str, stamps: list[datetime]) -> list[Bar]:
    """Bar i: open 100+i, close 100.5+i, high close+1, low open-1, volume i+1."""
    return [
        Bar(
            symbol,
            to_ns(ts),
            Decimal(100 + i),
            Decimal(100 + i) + Decimal("1.5"),
            Decimal(99 + i),
            Decimal(100 + i) + Decimal("0.5"),
            Decimal(i + 1),
        )
        for i, ts in enumerate(stamps)
    ]


def sample() -> MarketData:
    start = utc(2024, 1, 2, 21)
    return MarketData.from_bars(
        make("AAA", [start + timedelta(days=i) for i in range(5)])
        + make("BBB", [start + timedelta(days=i) for i in range(3)])
    )


def same(a: MarketData, b: MarketData) -> None:
    assert a.symbols == b.symbols
    for symbol in a.symbols:
        for field in ("open", "high", "low", "close", "volume"):
            assert a.series(symbol, field) == b.series(symbol, field)


# ------------------------------------------------------------------------------ CSV
def test_csv_round_trip_is_exact(tmp_path: Path) -> None:
    data = sample()
    path = write_bars(data, tmp_path / "bars.csv")
    assert path.read_text().splitlines()[0] == "symbol,timestamp,open,high,low,close,volume"
    same(read_bars(path), data)


def test_csv_accepts_ts_header_bom_and_column_order(tmp_path: Path) -> None:
    path = tmp_path / "bars.csv"
    path.write_text(
        "\ufeffts,symbol,close,open,high,low\n2024-01-02T21:00:00Z,AAA,2.50,2.0,3.0,1.5\n",
        encoding="utf-8",
    )
    data = read_bars(path)
    assert data.series("AAA", "close")[1] == [Decimal("2.50")]
    assert data.series("AAA", "volume")[1] == [Decimal(0)]


def test_table_csv_and_read_table_keep_text_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    path.write_text(HEADER + "AAA,2024-01-02T21:00:00Z,1,2,0.5,,10\n")
    table = read_table(path)
    assert table["close"] == (None,) and table["open"] == ("1",)
    with pytest.raises(DataError, match=r"row 0: column 'close' is missing"):
        read_bars(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "csv file is empty"),
        (HEADER + "AAA,2024-01-02T21:00:00Z,1,2\n", "line 2: expected 7 columns"),
        (HEADER + "AAA,2024-01-02T21:00:00,1,2,1,2,3\n", "naive timestamp"),
        (HEADER + "AAA,2024-01-02T21:00:00Z,1,2,3,2,3\n", "row 0: invalid bar"),
        (HEADER + "AAA,2024-01-02T21:00:00Z,x,2,1,2,3\n", "row 0: column 'open' is not a number"),
        ("symbol,timestamp,open\nAAA,2024-01-02T21:00:00Z,1\n", "missing column 'high'"),
    ],
)
def test_bad_csv_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(DataError, match=message):
        read_bars(path)


def test_format_detection(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="unsupported file format"):
        write_bars(sample(), tmp_path / "bars.txt")
    path = write_bars(sample(), tmp_path / "bars.txt", format="csv")
    same(read_bars(path, format="csv"), sample())
    with pytest.raises(DataError, match="unsupported file format"):
        read_bars(path, format="xlsx")
    with pytest.raises(FileNotFoundError):
        read_bars(tmp_path / "missing.csv")


def test_write_table_as_is(tmp_path: Path) -> None:
    write_bars(bars_table(sample()), tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().splitlines()[
        0
    ] == "symbol,ts,open,high,low,close,volume"
    same(read_bars(tmp_path / "t.csv"), sample())


# ------------------------------------------------------------------------------ Parquet
def test_parquet_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    path = write_bars(sample(), tmp_path / "bars.parquet")
    same(read_bars(path), sample())
    path = write_bars(bars_table(sample()), tmp_path / "t.pq")
    same(read_bars(path), sample())
    assert read_table(path).columns == bars_table(sample()).columns
    with pytest.raises(Exception, match="(?i)parquet|arrow"):
        read_bars(tmp_path / "bars.csv", format="parquet")  # not a Parquet file / missing


# ------------------------------------------------------------------------------ SQL
def test_sql_over_parquet_files_with_params(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    path = write_bars(sample(), tmp_path / "bars.parquet")
    query = f"SELECT * FROM read_parquet('{path}') WHERE symbol = ?"
    data = read_bars_sql(query, params=["BBB"])
    assert data.symbols == ("BBB",)
    assert len(data.series("BBB", "close")[0]) == 3
    named = read_bars_sql(
        f"SELECT * FROM read_parquet('{path}') WHERE symbol = $s", params={"s": "AAA"}
    )
    assert named.symbols == ("AAA",)
    counts = query_table(
        f"SELECT symbol, count(*) AS n FROM '{path}' GROUP BY symbol ORDER BY symbol"
    )
    assert counts["symbol"] == ("AAA", "BBB") and counts["n"] == (5, 3)


def test_sql_database_is_read_only_and_decimals_stay_exact(tmp_path: Path) -> None:
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    database = tmp_path / "bars.duckdb"
    con = duckdb.connect(str(database))
    con.execute(
        "CREATE TABLE bars AS SELECT 'AAA' AS symbol, TIMESTAMPTZ '2024-01-02 21:00:00+00' AS ts, "
        "CAST(10.10 AS DECIMAL(9,2)) AS open, CAST(12.35 AS DECIMAL(9,2)) AS high, "
        "CAST(9.99 AS DECIMAL(9,2)) AS low, CAST(11.50 AS DECIMAL(9,2)) AS close, 5 AS volume"
    )
    con.close()
    data = read_bars_sql("SELECT * FROM bars", database=database)
    assert data.series("AAA", "high")[1] == [Decimal("12.35")]
    with pytest.raises(DataError, match="single SELECT"):
        query_table("INSERT INTO bars VALUES (1)", database=database)
    with pytest.raises(DataError, match="SQL failed"):
        query_table("SELECT * FROM missing_table", database=database)
    with pytest.raises(DataError, match="single SELECT"):
        query_table("SELECT 1; SELECT 2")
    with pytest.raises(DataError, match="invalid SQL"):
        query_table("SELEC 1")
    with pytest.raises(DataError, match="non-empty"):
        query_table("  ")
    with pytest.raises(DataError, match="params"):
        query_table("SELECT ?", params="x")  # type: ignore[arg-type]
    with pytest.raises(DataError, match="naive"):
        read_bars_sql(
            "SELECT 'A' AS symbol, TIMESTAMP '2024-01-02 21:00:00' AS ts, 1 AS open, 2 AS high, "
            "1 AS low, 2 AS close"
        )
    with pytest.raises(DataError, match="missing timestamp column"):
        read_bars_sql("SELECT 1 AS x")


def test_data_extras_missing_gives_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    # standard-library paths keep working
    path = write_bars(sample(), tmp_path / "bars.csv")
    same(read_bars(path), sample())
    assert len(resample_bars(sample(), "1w").symbols) == 2
    for call in (
        lambda: write_bars(sample(), tmp_path / "bars.parquet"),
        lambda: read_bars(tmp_path / "bars.parquet"),
        lambda: query_table("SELECT 1"),
    ):
        with pytest.raises(ModuleNotFoundError, match=r"vietquant\[data\]"):
            call()


# ------------------------------------------------------------------------------ resample
def test_resample_minutes_uses_close_time_buckets() -> None:
    stamps = [utc(2024, 1, 2, 10, m) for m in range(1, 12)]
    out = resample_bars(MarketData.from_bars(make("X", stamps)), "5min")
    closes, _ = out.series("X", "close")
    assert closes == [
        to_ns(utc(2024, 1, 2, 10, 5)),
        to_ns(utc(2024, 1, 2, 10, 10)),
        to_ns(utc(2024, 1, 2, 10, 15)),
    ]
    first = out.bar("X", closes[0])
    # bars i=0..4 (closing 10:01..10:05): the 10:05 bar belongs to the bucket ending 10:05
    assert (first.open, first.high, first.low, first.close, first.volume) == (
        Decimal(100),
        Decimal("105.5"),
        Decimal(99),
        Decimal("104.5"),
        Decimal(15),
    )
    last = out.bar("X", closes[2])
    assert last.open == last.close - Decimal("0.5") and last.volume == Decimal(11)


def test_resample_hours_and_days_from_finer_bars() -> None:
    hourly = make("X", [utc(2024, 1, 2, 0) + timedelta(hours=h) for h in range(1, 27)])
    data = MarketData.from_bars(hourly)
    daily = resample_bars(data, "1d")
    assert daily.series("X", "close")[0] == [to_ns(utc(2024, 1, 3)), to_ns(utc(2024, 1, 4))]
    day = daily.bar("X", to_ns(utc(2024, 1, 3)))
    assert day.volume == sum(range(1, 25)) and day.close == Decimal("123.5")
    assert resample_bars(data, "2h").series("X", "close")[0][0] == to_ns(utc(2024, 1, 2, 2))
    # re-aggregating is idempotent for the same rule
    assert resample_bars(daily, "1d").series("X", "close") == daily.series("X", "close")


def test_resample_weeks_end_monday_midnight() -> None:
    days = [utc(2024, 1, 2, 21) + timedelta(days=i) for i in range(11)]  # Tue Jan 2 .. Fri Jan 12
    days = [d for d in days if d.weekday() < 5]
    days.append(utc(2024, 1, 15))  # exactly Monday 00:00: closes the previous week
    weekly = resample_bars(MarketData.from_bars(make("X", days)), "1w")
    assert weekly.series("X", "close")[0] == [
        to_ns(utc(2024, 1, 8)),
        to_ns(utc(2024, 1, 15)),
    ]
    assert weekly.bar("X", to_ns(utc(2024, 1, 15))).volume == sum(range(5, len(days) + 1))
    two = resample_bars(MarketData.from_bars(make("X", days)), "2w")
    # two-week buckets are anchored on the epoch's first Monday (1970-01-05): edges Jan 8, Jan 22
    assert two.series("X", "close")[0] == [to_ns(utc(2024, 1, 8)), to_ns(utc(2024, 1, 22))]


def test_resample_months_follow_the_calendar() -> None:
    stamps = [utc(2024, 1, 31, 21), utc(2024, 2, 1, 21), utc(2024, 2, 29, 21)]
    stamps += [utc(2024, 3, 1), utc(2024, 3, 1, 21), utc(2024, 12, 31, 21)]
    monthly = resample_bars(MarketData.from_bars(make("X", stamps)), "1mo")
    assert monthly.series("X", "close")[0] == [
        to_ns(utc(2024, 2, 1)),
        to_ns(utc(2024, 3, 1)),
        to_ns(utc(2024, 4, 1)),
        to_ns(utc(2025, 1, 1)),
    ]
    assert monthly.bar("X", to_ns(utc(2024, 3, 1))).volume == Decimal(2 + 3 + 4)
    quarterly = resample_bars(MarketData.from_bars(make("X", stamps)), "3mo")
    assert quarterly.series("X", "close")[0][0] == to_ns(utc(2024, 4, 1))


def test_resample_is_per_symbol_and_preserves_totals() -> None:
    data = sample()
    weekly = resample_bars(data, "1w")
    assert weekly.symbols == data.symbols
    for symbol in data.symbols:
        assert sum(weekly.series(symbol, "volume")[1]) == sum(data.series(symbol, "volume")[1])
        assert max(weekly.series(symbol, "high")[1]) == max(data.series(symbol, "high")[1])


@pytest.mark.parametrize("rule", ["", "5", "0min", "5x", "-1d", "1.5h", "1 d", "1mo5"])
def test_invalid_rules(rule: str) -> None:
    with pytest.raises(DataError, match="invalid rule"):
        resample_bars(sample(), rule)


def test_parse_rule() -> None:
    assert parse_rule("5min") == (5, "min")
    assert parse_rule("1MO") == (1, "mo")
    assert parse_rule("w") == (1, "w")
    assert parse_rule("min") == (1, "min")
    with pytest.raises(DataError):
        parse_rule(5)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ lab data forms
def test_lab_parquet_and_sql_sources_resolve_relative_paths(tmp_path: Path) -> None:
    from vietquant import lab
    from vietquant.data.spec import load_data

    pytest.importorskip("pyarrow")
    duckdb = pytest.importorskip("duckdb")
    write_bars(sample(), tmp_path / "bars.parquet")
    instruments = {"AAA": {"tick_size": "0.05", "multiplier": "2"}}
    loaded = load_data({"parquet": "bars.parquet", "instruments": instruments}, base_dir=tmp_path)
    same(loaded.data, sample())
    assert loaded.source == "parquet:bars.parquet"
    assert loaded.instruments["AAA"].tick_size == Decimal("0.05")
    assert loaded.instruments["AAA"].multiplier == Decimal(2)
    assert loaded.instruments["BBB"].multiplier == Decimal(1)

    con = duckdb.connect(str(tmp_path / "bars.duckdb"))
    con.execute(f"CREATE TABLE bars AS SELECT * FROM read_parquet('{tmp_path / 'bars.parquet'}')")
    con.close()
    sql = {"query": "SELECT * FROM bars WHERE symbol = 'AAA'", "database": "bars.duckdb"}
    loaded = load_data({"sql": sql}, base_dir=tmp_path)
    assert loaded.data.symbols == ("AAA",) and loaded.source == "sql:bars.duckdb"
    in_memory = {"query": f"SELECT * FROM read_parquet('{tmp_path / 'bars.parquet'}')"}
    assert load_data({"sql": in_memory}).source == "sql"

    start = utc(2024, 1, 2, 21)
    full = MarketData.from_bars(
        make("AAA", [start + timedelta(days=i) for i in range(40)])
        + make("BBB", [start + timedelta(days=i) for i in range(40)])
    )
    write_bars(full, tmp_path / "full.parquet")
    run = lab.run_backtest_config(
        {"data": {"parquet": "full.parquet"}, "strategy": {"name": "buy_and_hold", "params": {}}},
        base_dir=tmp_path,
    )
    assert run.summary["fills"] and run.summary["performance"]


def test_lab_runs_a_long_sql_query_but_keeps_the_limit_on_names(tmp_path: Path) -> None:
    from vietquant import lab

    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    write_bars(sample(), tmp_path / "bars.parquet")
    query = f"SELECT * FROM read_parquet('{tmp_path / 'bars.parquet'}') WHERE symbol = 'AAA'"
    query += " AND 1 = 1" * ((1000 - len(query)) // 10 + 1)
    assert len(query) >= 1000
    config = {"data": {"sql": {"query": query}}, "strategy": {"name": "buy_and_hold"}}
    run = lab.run_backtest_config(config, base_dir=tmp_path)
    assert run.summary["fills"]
    long_name = {"data": {"source": {"name": "x" * 201}}, "strategy": {"name": "buy_and_hold"}}
    with pytest.raises(lab.LabConfigError, match="at most 200 characters"):
        lab.run_backtest_config(long_name)


def test_lab_and_study_accept_a_file_path_longer_than_200_characters(tmp_path: Path) -> None:
    from vietquant.data.spec import load_data
    from vietquant.research.study import Study

    folder = tmp_path / ("d" * 120) / ("e" * 120)
    folder.mkdir(parents=True)
    write_bars(sample(), folder / "bars.csv")
    path = str(folder / "bars.csv")
    assert len(path) > 200
    assert load_data({"csv": path}).data.symbols == ("AAA", "BBB")
    assert load_data({"csv": path, "tz": "UTC"}).data.symbols == ("AAA", "BBB")
    study = Study.from_config({"name": "long", "path": str(folder / "study.db")})
    assert study.path == folder / "study.db"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"parquet": "a.parquet", "csv": "a.csv"}, "exactly one of"),
        ({"sql": {}}, "data.sql is missing"),
        ({"sql": {"query": "SELECT 1", "extra": 1}}, "data.sql"),
        ({"sql": {"query": "DROP TABLE x"}}, "data.sql: query must be a single SELECT"),
        ({"sql": {"query": "SELECT 1 AS x"}}, "data.sql: missing timestamp column"),
        ({"parquet": 5}, "data.parquet"),
    ],
)
def test_lab_rejects_bad_columnar_sources(spec: dict[str, object], message: str) -> None:
    from vietquant import lab
    from vietquant.data.spec import load_data

    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    with pytest.raises(lab.LabConfigError, match=message):
        load_data(spec)


def test_lab_columnar_sources_without_extras_explain_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vietquant import lab
    from vietquant.data.spec import load_data

    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    for spec in ({"parquet": "x.parquet"}, {"sql": {"query": "SELECT 1"}}):
        with pytest.raises(lab.LabConfigError, match=r"vietquant\[data\]"):
            load_data(spec, base_dir=tmp_path)
