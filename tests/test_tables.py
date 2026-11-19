"""Table: the columnar interchange format and its optional converters."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from vietquant import tables
from vietquant.tables import Table

T0 = datetime(2024, 1, 2, tzinfo=UTC)


def sample() -> Table:
    return Table(
        {
            "ts": [T0, T0 + timedelta(days=1)],
            "symbol": ["AAA", "BBB"],
            "close": [Decimal("10.25"), None],
            "volume": [100, 0],
        },
        name="bars",
    )


def test_values_are_normalized_to_plain_types() -> None:
    plus7 = timezone(timedelta(hours=7))
    table = Table({"ts": [datetime(2024, 1, 2, 7, tzinfo=plus7)], "x": [Decimal("1.5")]})
    assert table["ts"] == (T0,)
    assert table["x"] == (1.5,)


@pytest.mark.parametrize(
    "columns, error",
    [
        ({"a": [1, 2], "b": [1]}, ValueError),
        ({"": [1]}, ValueError),
        ({"ts": [datetime(2024, 1, 2)]}, ValueError),
        ({"a": [object()]}, TypeError),
    ],
)
def test_rejects_invalid_columns(columns: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        Table(columns)


def test_rows_dict_and_csv() -> None:
    table = sample()
    assert list(table.rows())[1] == {
        "ts": T0 + timedelta(days=1),
        "symbol": "BBB",
        "close": None,
        "volume": 0,
    }
    assert table.to_dict()["close"] == [10.25, None]
    assert table.to_csv() == (
        "ts,symbol,close,volume\n2024-01-02T00:00:00Z,AAA,10.25,100\n2024-01-03T00:00:00Z,BBB,,0\n"
    )
    stream = io.StringIO()
    assert table.to_csv(stream) is None
    assert stream.getvalue().startswith("ts,symbol")


def test_from_rows_fills_missing_keys() -> None:
    table = Table.from_rows([{"a": 1}, {"b": 2}], ["a", "b"])
    assert table.to_dict() == {"a": [1, None], "b": [None, 2]}


@pytest.mark.parametrize("kind", ["pandas", "polars", "arrow"])
def test_round_trips_through_frames(kind: str) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip({"pandas": "pandas", "polars": "polars"}.get(kind, "pyarrow"))
    table = sample()
    frame = getattr(table, f"to_{kind}")()
    assert Table.from_frame(frame) == table


def test_parquet_round_trip(tmp_path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    path = sample().to_parquet(tmp_path / "bars.parquet")
    assert Table.from_frame(pq.read_table(path)) == sample()


def test_from_frame_rejects_unknown_objects() -> None:
    with pytest.raises(TypeError):
        Table.from_frame([1, 2, 3])


def test_missing_optional_dependency_names_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "pandas", None)
    with pytest.raises(ModuleNotFoundError, match=r"vietquant\[data\]"):
        sample().to_pandas()
    with pytest.raises(ModuleNotFoundError, match=r"vietquant\[data\]"):
        tables.require("pandas")


def test_html_preview_escapes_values() -> None:
    html = Table({"name": ["<b>x</b>"]})._repr_html_()
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "<b>x</b>" not in html
