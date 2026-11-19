from __future__ import annotations

import sys
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.frames import DataError, bars_table, market_data_from_frame
from vietquant.tables import Table

T0 = datetime(2024, 1, 2, 21, tzinfo=UTC)


def bars() -> MarketData:
    out = []
    for symbol, base in (("BBB", 20), ("AAA", 50)):
        for i in range(4):
            ts = to_ns(T0) + i * 86_400 * 10**9
            price = Decimal(base) + Decimal("0.25") * i
            out.append(
                Bar(
                    symbol,
                    ts,
                    price,
                    price + 1,
                    price - 1,
                    price + Decimal("0.5"),
                    Decimal(100 + i),
                )
            )
    return MarketData.from_bars(out)


def columns(**overrides: list[object]) -> dict[str, list[object]]:
    base: dict[str, list[object]] = {
        "symbol": ["AAA", "AAA"],
        "ts": [T0, datetime(2024, 1, 3, 21, tzinfo=UTC)],
        "open": [10.0, 11.0],
        "high": [12.0, 12.5],
        "low": [9.5, 10.5],
        "close": [11.0, 12.0],
        "volume": [100, 200],
    }
    base.update(overrides)
    return base


def test_bars_table_layout_and_round_trip() -> None:
    data = bars()
    table = bars_table(data)
    assert table.columns == ("symbol", "ts", "open", "high", "low", "close", "volume")
    assert len(table) == 8
    assert table["symbol"] == ("AAA",) * 4 + ("BBB",) * 4
    assert table["ts"][0] == T0
    assert table["close"][0] == 50.5
    again = market_data_from_frame(table)
    assert again.symbols == data.symbols
    for symbol in data.symbols:
        for field in ("open", "high", "low", "close", "volume"):
            assert again.series(symbol, field) == data.series(symbol, field)


def test_accepts_timestamp_alias_iso_strings_and_custom_columns() -> None:
    frame = columns()
    frame["timestamp"] = ["2024-01-02T21:00:00Z", "2024-01-03T21:00:00+00:00"]
    del frame["ts"]
    data = market_data_from_frame(frame)
    assert data.series("AAA", "close")[0] == [to_ns(T0), to_ns(T0) + 86_400 * 10**9]
    renamed = {"sym": ["AAA"], "when": [T0], "open": [1], "high": [2], "low": [1], "close": [2]}
    data = market_data_from_frame(renamed, symbol_col="sym", ts_col="when")
    assert data.series("AAA", "volume")[1] == [Decimal(0)]  # volume is optional


def test_floats_become_exact_decimals() -> None:
    frame = columns(open=[0.1, 0.2], high=[0.3, 0.3], low=[0.1, 0.1], close=[0.2, 0.2])
    data = market_data_from_frame(frame)
    assert data.series("AAA", "open")[1] == [Decimal("0.1"), Decimal("0.2")]


def test_naive_timestamps_rejected_unless_tz_given() -> None:
    naive = columns(ts=[datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 3, 9, 30)])
    with pytest.raises(DataError, match=r"row 0: column 'ts' has a naive timestamp"):
        market_data_from_frame(naive)
    data = market_data_from_frame(naive, tz="America/New_York")
    assert data.series("AAA", "close")[0][0] == to_ns(datetime(2024, 1, 2, 14, 30, tzinfo=UTC))
    with pytest.raises(DataError, match="unknown time zone"):
        market_data_from_frame(naive, tz="Mars/Base")
    with pytest.raises(DataError, match="naive"):
        market_data_from_frame(columns(ts=["2024-01-02T21:00:00", "2024-01-03T21:00:00"]))


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        ({k: v for k, v in columns().items() if k != "close"}, "missing column 'close'"),
        ({k: v for k, v in columns().items() if k != "ts"}, "missing timestamp column"),
        (columns(close=[11.0, float("nan")]), r"row 1: column 'close' is missing"),
        (columns(open=[10.0, float("inf")]), r"row 1: column 'open' must be finite"),
        (columns(close=[11.0, True]), r"row 1: column 'close' must be a number"),
        (columns(close=[11.0, "abc"]), r"row 1: column 'close' is not a number"),
        (columns(high=[12.0, 10.0]), r"row 1: invalid bar \(inconsistent OHLC"),
        (columns(low=[9.5, -1.0]), r"row 1: invalid bar"),
        (columns(volume=[100, -5]), r"row 1: invalid bar"),
        (columns(symbol=["AAA", ""]), r"row 1: column 'symbol' must be a non-empty string"),
        (columns(ts=[T0, "yesterday"]), r"row 1: column 'ts' is not an ISO-8601 timestamp"),
        (columns(ts=[T0, 5]), r"row 1: column 'ts' must be a timestamp"),
        (columns(ts=[T0, T0]), "duplicate timestamp for AAA"),
        (columns(symbol=[], ts=[], open=[], high=[], low=[], close=[], volume=[]), "empty"),
    ],
)
def test_invalid_frames_name_the_problem(frame: dict[str, list[object]], message: str) -> None:
    with pytest.raises(DataError, match=message):
        market_data_from_frame(frame)


def test_unsupported_frame_type() -> None:
    with pytest.raises(TypeError, match="cannot read bars from list"):
        market_data_from_frame([1, 2, 3])


def test_pandas_polars_arrow_frames() -> None:
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    table = bars_table(bars())
    expected = market_data_from_frame(table)
    for frame in (table.to_pandas(), table.to_polars(), table.to_arrow()):
        data = market_data_from_frame(frame)
        assert data.symbols == expected.symbols
        assert data.series("AAA", "close") == expected.series("AAA", "close")
    naive = pd.DataFrame(columns() | {"ts": pd.to_datetime(["2024-01-02", "2024-01-03"])})
    with pytest.raises(DataError, match="naive"):
        market_data_from_frame(naive)
    assert market_data_from_frame(naive, tz="UTC").series("AAA", "close")[0][0] == to_ns(
        datetime(2024, 1, 2, tzinfo=UTC)
    )
    naive_polars = pl.DataFrame(columns() | {"ts": [datetime(2024, 1, 2), datetime(2024, 1, 3)]})
    with pytest.raises(DataError, match="naive"):
        market_data_from_frame(naive_polars)
    naive_arrow = pa.table(columns() | {"ts": [datetime(2024, 1, 2), datetime(2024, 1, 3)]})
    with pytest.raises(DataError, match="naive"):
        market_data_from_frame(naive_arrow)
    bad = pd.DataFrame(columns(close=[11.0, None]))
    with pytest.raises(DataError, match=r"row 1: column 'close' is missing"):
        market_data_from_frame(bad)


def test_tables_and_mappings_need_no_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    table = bars_table(bars())
    assert market_data_from_frame(table).symbols == ("AAA", "BBB")
    assert market_data_from_frame(table.to_dict()).symbols == ("AAA", "BBB")
    assert isinstance(table, Table)
    with pytest.raises(ModuleNotFoundError, match=r"vietquant\[data\]"):
        table.to_pandas()
