"""Lake ingest of bars whose last bar was fetched before its session closed."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from test_lake import FakeProvider

from vietquant.data.provenance import PartialBarError, sourced
from vietquant.lake import Lake
from vietquant.lake.catalog import LakeError
from vietquant.lake.ingest import ingest_bars

START = datetime(2025, 1, 6, tzinfo=UTC)  # Monday
END = datetime(2025, 1, 10, 23, tzinfo=UTC)  # Friday: five weekday bars
NOW = datetime(2025, 2, 1, tzinfo=UTC)


class PartialProvider(FakeProvider):
    """FakeProvider whose tables claim the last bar was fetched before it was final."""

    def __init__(self, partial: bool = True) -> None:
        super().__init__()
        self.partial = partial

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Any:
        table = super().bars(symbol, interval, start, end)
        return sourced(
            table, source="fake", endpoint="/bars", last_bar_partial=self.partial and len(table) > 0
        )


def run(lake: Lake, provider: Any, **kwargs: Any) -> Any:
    return ingest_bars(provider, ["X"], "1d", START, END, lake, venue="FAKE", now=NOW, **kwargs)


def stored(lake: Lake) -> int:
    return len(lake.read_bars("X", "1d", venue="FAKE"))


def test_default_warns_stores_everything_and_refetches_next_time(tmp_path: Path) -> None:
    lake, provider = Lake(tmp_path), PartialProvider()
    with pytest.warns(UserWarning, match="before its session closed"):
        report = run(lake, provider)
    assert stored(lake) == 5 and report.symbols[0].added_rows == 5
    assert report.symbols[0].partial_last_bar is True
    assert report.symbols[0].to_dict()["partial_last_bar"] is True
    with pytest.warns(UserWarning):
        run(lake, provider)
    assert len(provider.calls) == 2  # the range was not marked covered
    assert stored(lake) == 5  # upserted, not duplicated


def test_allow_is_silent_but_still_leaves_the_range_uncovered(tmp_path: Path) -> None:
    lake, provider = Lake(tmp_path), PartialProvider()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(lake, provider, partial_last_bar="allow")
        run(lake, provider, partial_last_bar="allow")
    assert stored(lake) == 5 and len(provider.calls) == 2


def test_drop_removes_exactly_the_last_bar(tmp_path: Path) -> None:
    lake = Lake(tmp_path)
    report = run(lake, PartialProvider(), partial_last_bar="drop")
    assert stored(lake) == 4 and report.symbols[0].added_rows == 4
    bars = lake.read_bars("X", "1d", venue="FAKE")
    assert max(bars["ts"]) < datetime(2025, 1, 10, tzinfo=UTC)  # Friday's bar is gone


def test_raise_stops_before_storing_anything(tmp_path: Path) -> None:
    lake = Lake(tmp_path)
    with pytest.raises(PartialBarError):
        run(lake, PartialProvider(), partial_last_bar="raise")
    assert stored(lake) == 0


def test_complete_bars_and_unsourced_providers_are_unaffected(tmp_path: Path) -> None:
    lake, provider = Lake(tmp_path), PartialProvider(partial=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = run(lake, provider, partial_last_bar="raise")
        run(lake, provider, partial_last_bar="raise")
    assert report.symbols[0].partial_last_bar is False
    assert len(provider.calls) == 1  # covered after the first run
    plain = Lake(tmp_path / "plain")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(plain, FakeProvider(), partial_last_bar="raise")
    assert stored(plain) == 5


def test_unknown_policy_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LakeError, match="partial_last_bar"):
        run(Lake(tmp_path), PartialProvider(), partial_last_bar="ignore")


def test_providers_without_bars_cannot_be_ingested(tmp_path: Path) -> None:
    from vietquant.adapters import get_provider

    with pytest.raises(LakeError, match="ssi-vn serves no bars"):
        run(Lake(tmp_path), get_provider("ssi-vn"))
