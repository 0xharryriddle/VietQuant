"""Provenance: citations, content hashes, partial last bars and resampled flags.

Partial-bar cases are worked out by hand in Vietnam time (UTC+7, session close 15:00).
"""

from __future__ import annotations

import json
import warnings
from datetime import UTC, datetime, time, timedelta, timezone
from typing import Any

import pytest

from vietquant.adapters.ssi import SsiData
from vietquant.data.provenance import (
    Citation,
    PartialBarError,
    SourcedTable,
    cite,
    content_hash,
    derived,
    last_bar_partial,
    mark_resampled,
    require_complete,
    sourced,
    sourced_bars,
)
from vietquant.tables import Table

ICT = timezone(timedelta(hours=7))
BARS = Table(
    {
        "symbol": ["HOSE:SSI"] * 2,
        "ts": [datetime(2026, 10, 12, 8, 0, tzinfo=UTC), datetime(2026, 10, 12, 8, 5, tzinfo=UTC)],
        "close": [25700.0, 25800.0],
    }
)


def ict(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=ICT)


# ----------------------------------------------------------------------------- last bar


def test_intraday_bar_is_partial_until_its_close_time() -> None:
    last = ict(2026, 10, 13, 10, 5)  # a 5m bar closing 10:05
    assert last_bar_partial(last, 300, ict(2026, 10, 13, 10, 3)) is True
    assert last_bar_partial(last, 300, ict(2026, 10, 13, 10, 5)) is False  # closed exactly then
    assert last_bar_partial(last, 300, ict(2026, 10, 13, 15, 30)) is False


def test_daily_bar_is_partial_until_the_session_close() -> None:
    last = ict(
        2026, 10, 14, 0, 0
    )  # the bar of Tue 2026-10-13: open 10-13 00:00, close stamp +1 day
    assert last_bar_partial(last, 86400, ict(2026, 10, 13, 10, 0)) is True
    assert last_bar_partial(last, 86400, ict(2026, 10, 13, 14, 59, 59)) is True
    assert last_bar_partial(last, 86400, ict(2026, 10, 13, 15, 0)) is False
    assert last_bar_partial(last, 86400, ict(2026, 10, 14, 9, 0)) is False
    # a bar of an earlier day is complete even when fetched during today's session
    assert last_bar_partial(ict(2026, 10, 13, 0, 0), 86400, ict(2026, 10, 13, 10, 0)) is False
    # the same Tuesday bar stamped at its 15:00 session close (the adapters' daily stamp)
    closed = ict(2026, 10, 13, 15, 0)
    assert last_bar_partial(closed, 86400, ict(2026, 10, 13, 10, 0)) is True
    assert last_bar_partial(closed, 86400, ict(2026, 10, 13, 15, 0)) is False


def test_session_close_is_configurable() -> None:
    last = ict(2026, 10, 14, 0, 0)
    fetched = ict(2026, 10, 13, 14, 50)
    assert last_bar_partial(last, 86400, fetched, session_close=time(15, 0)) is True
    assert last_bar_partial(last, 86400, fetched, session_close=time(14, 45)) is False


def test_weekly_bar_covers_five_trading_days() -> None:
    last = ict(2026, 10, 19, 0, 0)  # week of Mon 2026-10-12
    assert last_bar_partial(last, 7 * 86400, ict(2026, 10, 16, 14, 0)) is True  # Friday
    assert last_bar_partial(last, 7 * 86400, ict(2026, 10, 16, 15, 0)) is False


def test_last_bar_partial_rejects_naive_times_and_bad_intervals() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        last_bar_partial(datetime(2026, 1, 1), 60, ict(2026, 1, 1, 9))
    with pytest.raises(ValueError, match="positive"):
        last_bar_partial(ict(2026, 1, 1, 9), 0, ict(2026, 1, 1, 9))


def test_sourced_bars_flag_follows_the_last_row_and_empty_tables_are_complete() -> None:
    early = datetime(2026, 10, 12, 8, 2, tzinfo=UTC)  # between the two bar closes
    late = datetime(2026, 10, 12, 9, 0, tzinfo=UTC)
    kwargs: dict[str, Any] = {"source": "t", "endpoint": "/e"}
    assert cite(sourced_bars(BARS, 300, fetched_at=early, **kwargs)).last_bar_partial is True
    assert cite(sourced_bars(BARS, 300, fetched_at=late, **kwargs)).last_bar_partial is False
    empty = Table({"symbol": [], "ts": [], "close": []})
    assert cite(sourced_bars(empty, 300, fetched_at=early, **kwargs)).last_bar_partial is False


# ----------------------------------------------------------------------------- citation


def test_content_hash_depends_on_values_names_and_order_only() -> None:
    same = Table({"symbol": BARS["symbol"], "ts": BARS["ts"], "close": BARS["close"]}, name="x")
    assert content_hash(BARS) == content_hash(same)
    assert len(content_hash(BARS)) == 64
    changed = Table({"symbol": BARS["symbol"], "ts": BARS["ts"], "close": [25700.0, 25801.0]})
    assert content_hash(changed) != content_hash(BARS)
    renamed = Table({"sym": BARS["symbol"], "ts": BARS["ts"], "close": BARS["close"]})
    assert content_hash(renamed) != content_hash(BARS)
    reordered = Table({"ts": BARS["ts"], "symbol": BARS["symbol"], "close": BARS["close"]})
    assert content_hash(reordered) != content_hash(BARS)
    int_vs_float = Table({"a": [1]}), Table({"a": [1.0]})
    assert content_hash(int_vs_float[0]) != content_hash(int_vs_float[1])


def test_cite_returns_source_endpoint_params_time_and_hash() -> None:
    when = datetime(2026, 11, 27, 3, 0, tzinfo=UTC)
    table = sourced(
        BARS, source="ssi", endpoint="/api/v3/data/ohlc", params={"symbol": "SSI"}, fetched_at=when
    )
    assert isinstance(table, SourcedTable) and table == BARS
    citation = cite(table)
    assert citation == Citation(
        source="ssi",
        endpoint="/api/v3/data/ohlc",
        params={"symbol": "SSI"},
        fetched_at=when,
        content_hash=content_hash(BARS),
    )
    dumped = citation.to_dict()
    assert dumped["fetched_at"] == "2026-11-27T03:00:00+00:00"
    assert json.loads(json.dumps(dumped)) == dumped  # JSON-safe


def test_sourced_normalises_fetch_time_to_utc_and_refuses_naive_time() -> None:
    local = datetime(2026, 11, 27, 10, 0, tzinfo=ICT)
    assert cite(sourced(BARS, source="s", endpoint="/e", fetched_at=local)).fetched_at == datetime(
        2026, 11, 27, 3, 0, tzinfo=UTC
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        sourced(BARS, source="s", endpoint="/e", fetched_at=datetime(2026, 11, 27))


def test_cite_refuses_a_plain_table_and_a_forged_hash() -> None:
    with pytest.raises(ValueError, match="no provenance"):
        cite(BARS)
    good = cite(sourced(BARS, source="s", endpoint="/e"))
    with pytest.raises(ValueError, match="content_hash"):
        SourcedTable(
            BARS.to_dict(),
            citation=Citation("s", "/e", {}, good.fetched_at, "0" * 64),
        )
    with pytest.raises(ValueError, match="needs a citation"):
        SourcedTable(BARS.to_dict())


def test_slicing_a_table_drops_provenance_and_derived_keeps_it() -> None:
    table = sourced(BARS, source="ssi", endpoint="/e", params={"a": 1}, last_bar_partial=True)
    head = table.head(1)
    with pytest.raises(ValueError, match="no provenance"):
        cite(head)
    kept = derived(head, table, step="head(1)")
    citation = cite(kept)
    assert (citation.source, citation.endpoint, dict(citation.params)) == ("ssi", "/e", {"a": 1})
    assert citation.fetched_at == cite(table).fetched_at
    assert citation.notes == ("head(1)",)
    assert citation.content_hash == content_hash(head) != cite(table).content_hash
    assert citation.last_bar_partial is True
    with pytest.raises(ValueError, match="unknown provenance flags"):
        derived(head, table, step="x", colour="red")


def test_resampled_flag_names_the_source_interval_and_keeps_the_partial_flag() -> None:
    parent = sourced(BARS, source="ssi", endpoint="/e", last_bar_partial=True)
    coarse = Table({"symbol": ["HOSE:SSI"], "ts": [BARS["ts"][-1]], "close": [25800.0]})
    out = mark_resampled(coarse, parent, "5m")
    citation = cite(out)
    assert citation.resampled_from == "5m"
    assert citation.last_bar_partial is True
    assert citation.notes == ("resampled from 5m",)
    assert cite(parent).resampled_from is None


# ----------------------------------------------------------------------------- engines hook


def test_require_complete_policies() -> None:
    partial = sourced(BARS, source="ssi", endpoint="/e", last_bar_partial=True)
    complete = sourced(BARS, source="ssi", endpoint="/e", last_bar_partial=False)
    unknown = sourced(BARS, source="ssi", endpoint="/e")
    with pytest.raises(PartialBarError, match="before its session closed"):
        require_complete(partial)
    with pytest.warns(UserWarning, match="ssi"):
        require_complete(partial, policy="warn")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        require_complete(partial, policy="allow")
        for table in (complete, unknown, BARS):
            require_complete(table)
            require_complete(table, policy="warn")
    with pytest.raises(ValueError, match="policy"):
        require_complete(partial, policy="ignore")


# ----------------------------------------------------------------------------- adapter bars


def _ssi_bars(trading_date: str, interval: str, end: datetime) -> Table:
    api = SsiData()
    page = [
        {
            "tradingDate": trading_date,
            "open": "25.70",
            "high": "25.90",
            "low": "25.60",
            "close": "25.80",
            "volume": "1000",
        }
    ]
    api._api.call = lambda *a, **k: {"data": page}  # type: ignore[method-assign]
    return api.bars("HOSE:SSI", interval, end - timedelta(days=3650), end)


def test_ssi_bars_in_the_past_are_complete_and_cited() -> None:
    table = _ssi_bars("2020/01/02 09:00:00", "5m", datetime(2020, 1, 3, tzinfo=UTC))
    citation = cite(table)
    assert citation.source == "ssi" and citation.endpoint == "/api/v3/data/ohlc"
    assert citation.last_bar_partial is False
    assert citation.params["symbol"] == "HOSE:SSI" and citation.params["interval"] == "5m"
    assert table["close"] == (25800.0,)  # unchanged behaviour: VND, close-stamped


def test_ssi_intraday_bar_stamped_after_the_fetch_is_partial() -> None:
    end = datetime(2099, 1, 3, tzinfo=UTC)
    table = _ssi_bars("2099/01/02 09:00:00", "5m", end)  # closes in the year 2099
    assert cite(table).last_bar_partial is True
    with pytest.raises(PartialBarError):
        require_complete(table)


def test_ssi_daily_bar_of_a_future_day_is_partial_and_an_old_one_is_not() -> None:
    assert cite(_ssi_bars("2099/01/02", "1d", datetime(2099, 1, 5, tzinfo=UTC))).last_bar_partial
    assert not cite(
        _ssi_bars("2020/01/02", "1d", datetime(2020, 1, 5, tzinfo=UTC))
    ).last_bar_partial


def test_provenance_copy_of_input_columns_is_independent() -> None:
    columns = BARS.to_dict()
    table = sourced(Table(columns), source="s", endpoint="/e")
    columns["close"].append(1.0)
    assert len(table) == 2
