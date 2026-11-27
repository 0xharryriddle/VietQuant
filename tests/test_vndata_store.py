"""Point-in-time reference snapshots in the lake: what was known at time T."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from vietquant.data.provenance import sourced
from vietquant.lake.catalog import LakeError
from vietquant.lake.reference import ReferenceStore
from vietquant.tables import Table

T1 = datetime(2026, 10, 1, 3, 0, tzinfo=UTC)
T2 = datetime(2026, 11, 1, 3, 0, tzinfo=UTC)


def members(at: datetime, *symbols: str) -> Table:
    return Table(
        {
            "index": ["VN30"] * len(symbols),
            "symbol": list(symbols),
            "weight": [None] * len(symbols),
            "available_at": [at] * len(symbols),
        }
    )


def test_read_returns_the_newest_snapshot_known_by_then(tmp_path: Path) -> None:
    store = ReferenceStore(tmp_path)
    store.write("index_members", members(T1, "A", "B"), key="VN30")
    store.write("index_members", members(T2, "A", "C"), key="VN30")
    assert store.stamps("index_members", key="VN30") == [T1, T2]

    before = store.read("index_members", key="VN30", as_of=T1 - timedelta(seconds=1))
    first = store.read("index_members", key="VN30", as_of=T1)
    between = store.read("index_members", key="VN30", as_of=T2 - timedelta(microseconds=1))
    latest = store.read("index_members", key="VN30", as_of=T2)
    default = store.read("index_members", key="VN30")
    assert before is None
    assert first["symbol"] == between["symbol"] == ("A", "B")
    assert latest["symbol"] == default["symbol"] == ("A", "C")


def test_snapshots_of_other_keys_and_names_are_separate(tmp_path: Path) -> None:
    store = ReferenceStore(tmp_path)
    store.write("index_members", members(T1, "A"), key="VN30")
    assert store.read("index_members", key="VN100") is None
    assert store.read("listing", key="VN30") is None
    assert store.stamps("nothing") == []


def test_round_trip_keeps_dates_numbers_nulls_and_times(tmp_path: Path) -> None:
    table = Table(
        {
            "symbol": ["HPG", "SSI"],
            "date": [date(2026, 10, 12), date(2026, 10, 13)],
            "ceiling": [27500.0, None],
            "lot": [100, 100],
            "available_at": [T1, T1],
        }
    )
    store = ReferenceStore(tmp_path)
    store.write("price_limits", table)
    back = store.read("price_limits")
    assert back == table
    assert back["date"][0] == date(2026, 10, 12)
    assert back["available_at"][0] == T1


def test_available_at_defaults_to_the_latest_row_and_must_not_be_exceeded(tmp_path: Path) -> None:
    store = ReferenceStore(tmp_path)
    mixed = Table({"symbol": ["A", "B"], "available_at": [T1, T2]})
    store.write("x", mixed)
    assert store.stamps("x") == [T2]
    with pytest.raises(LakeError, match="after the snapshot stamp"):
        store.write("y", mixed, available_at=T1)  # row B was not known at T1
    with pytest.raises(LakeError, match="pass available_at"):
        store.write("z", Table({"symbol": ["A"]}))
    with pytest.raises(LakeError, match="timezone-aware"):
        store.write("z", Table({"symbol": ["A"]}), available_at=datetime(2026, 1, 1))


def test_rewriting_identical_content_is_a_no_op_and_different_content_is_refused(
    tmp_path: Path,
) -> None:
    store = ReferenceStore(tmp_path)
    one = store.write("index_members", members(T1, "A"), key="VN30")
    again = store.write("index_members", members(T1, "A"), key="VN30")
    assert one == again
    assert len(list(one.glob("part-*.parquet"))) == 1
    with pytest.raises(LakeError, match="already exists"):
        store.write("index_members", members(T1, "B"), key="VN30")


def test_empty_snapshots_and_naive_as_of_are_refused(tmp_path: Path) -> None:
    store = ReferenceStore(tmp_path)
    with pytest.raises(LakeError, match="empty"):
        store.write("x", Table({"symbol": [], "available_at": []}), available_at=T1)
    with pytest.raises(LakeError, match="timezone-aware"):
        store.read("x", as_of=datetime(2026, 1, 1))


def test_citation_is_stored_next_to_the_snapshot(tmp_path: Path) -> None:
    table = sourced(
        members(T1, "A"),
        source="ssi",
        endpoint="/api/v3/data/securitiesByBoard",
        params={"index": "VN30"},
    )
    folder = ReferenceStore(tmp_path).write("index_members", table, key="VN30")
    import json

    meta = json.loads((folder / "provenance.json").read_text())
    assert meta["source"] == "ssi" and meta["params"] == {"index": "VN30"}
    assert (
        meta["content_hash"]
        == sourced(members(T1, "A"), source="x", endpoint="/").citation.content_hash
    )


def test_reference_snapshots_do_not_disturb_the_bar_lake(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from vietquant.lake import Lake

    ReferenceStore(tmp_path).write("index_members", members(T1, "A"), key="VN30")
    assert len(Lake(tmp_path).catalog()) == 0
