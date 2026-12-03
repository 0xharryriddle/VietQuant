"""The point-in-time news store: dedupe, as-of queries, validation, persistence."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from vietquant.news.store import (
    NewsError,
    NewsStore,
    make_item,
    normalise_headline,
    parse_as_of,
    parse_time,
)

T0 = datetime(2026, 12, 1, 3, 0, tzinfo=UTC)


def item(headline="VNM công bố kết quả", source="Tin A", pub=T0, cap=None, **kw):
    kw.setdefault("lang", "vi")
    return make_item(headline, source, pub, cap or pub + timedelta(minutes=5), **kw)


def test_make_item_normalises_and_hashes_content_not_capture_time() -> None:
    a = item("  VNM   công bố\tkết quả ", tickers=["vnm", "VNM", " fpt "])
    b = item("VNM công bố kết quả", tickers=["FPT", "VNM"], cap=T0 + timedelta(days=3))
    assert a.headline == "VNM công bố kết quả" and a.tickers == ("FPT", "VNM")
    assert a.sha256 == b.sha256 and a.id == b.id and a.captured_at != b.captured_at
    assert a.published_at == "2026-12-01T03:00:00.000000Z"
    other = item("VNM công bố kết quả", summary="khác")
    assert other.sha256 != a.sha256 and other.id == a.id


def test_make_item_rejects_bad_input_naming_the_field() -> None:
    with pytest.raises(NewsError, match="headline: must not be empty"):
        item("   ")
    with pytest.raises(NewsError, match="no UTC offset"):
        make_item("h", "s", "2026-12-01T03:00:00", T0, lang="en")
    with pytest.raises(NewsError, match="before published_at"):
        make_item("h", "s", T0, T0 - timedelta(seconds=1), lang="en")
    with pytest.raises(NewsError, match="tickers"):
        item(tickers=["bad ticker"])
    with pytest.raises(NewsError, match="url"):
        item(url="ftp://x")
    with pytest.raises(NewsError, match="lang"):
        make_item("h", "s", T0, T0, lang="english")
    with pytest.raises(NewsError, match="not an ISO-8601"):
        make_item("h", "s", "yesterday", T0, lang="en")


def test_local_time_needs_an_explicit_zone() -> None:
    from zoneinfo import ZoneInfo

    vn = ZoneInfo("Asia/Ho_Chi_Minh")
    moment = parse_time("2026-12-01T10:00:00", tz=vn)
    assert moment == datetime(2026, 12, 1, 3, 0, tzinfo=UTC)
    assert parse_time("2026-12-01T10:00:00+07:00") == moment
    with pytest.raises(NewsError, match="no time of day"):
        parse_time("2026-12-01")


def test_as_of_date_means_the_end_of_that_utc_day() -> None:
    assert parse_as_of("2026-12-03") == datetime(2026, 12, 3, 23, 59, 59, 999999, tzinfo=UTC)
    assert parse_as_of("2026-12-03T10:00:00+07:00") == datetime(2026, 12, 3, 3, 0, tzinfo=UTC)
    with pytest.raises(NewsError, match="real date"):
        parse_as_of("2026-13-45")


def test_dedupe_by_normalised_headline_and_source_inside_the_window() -> None:
    with NewsStore() as store:
        assert store.add(item("VNM công bố kết quả!"))
        # same words, other case/punctuation/spacing, 2 h later: duplicate
        again = item("vnm  CÔNG BỐ kết quả", pub=T0 + timedelta(hours=2))
        assert not store.add(again)
        # same headline from another source is a different item
        assert store.add(item("VNM công bố kết quả", source="Tin B"))
        # outside the window: kept (a recurring headline is a new event)
        assert store.add(item("VNM công bố kết quả", pub=T0 + timedelta(hours=30)))
        # diacritics are not stripped: different words stay different
        assert store.add(item("VNM cong bo ket qua"))
        assert store.count() == 4


def test_dedupe_window_is_configurable_and_first_capture_wins() -> None:
    with NewsStore() as store:
        first = item(summary="bản đầu")
        store.add(first)
        later = item(pub=T0 + timedelta(hours=3), summary="bản sửa", cap=T0 + timedelta(days=1))
        assert not store.add(later)
        assert store.query()[0].summary == "bản đầu"
        assert store.add(later, dedupe_window=timedelta(hours=1))
        assert store.count() == 2
        with pytest.raises(NewsError, match="negative"):
            store.add(item("x"), dedupe_window=timedelta(hours=-1))


def test_reingesting_the_same_items_adds_nothing() -> None:
    items = [item(f"headline {i}", pub=T0 + timedelta(hours=i)) for i in range(5)]
    with NewsStore() as store:
        assert store.add_many(items).added == 5
        result = store.add_many(items)
        assert (result.added, result.duplicates) == (0, 5)


def test_as_of_query_excludes_items_captured_later() -> None:
    early = item("early", pub=T0, cap=T0 + timedelta(minutes=1))
    late = item("published early, captured late", pub=T0, cap=T0 + timedelta(days=2))
    with NewsStore() as store:
        store.add_many([late, early])
        assert [i.headline for i in store.query(T0 + timedelta(hours=1))] == ["early"]
        both = store.query(T0 + timedelta(days=2))  # boundary is inclusive
        assert {i.headline for i in both} == {"early", "published early, captured late"}
        assert store.query(T0 - timedelta(seconds=1)) == []
        assert len(store.query()) == 2
        # a bare date sees everything captured by the end of that day
        assert len(store.query("2026-12-01")) == 1 and len(store.query("2026-12-03")) == 2


def test_query_filters_and_limit() -> None:
    with NewsStore() as store:
        store.add_many(
            [
                item("a", pub=T0, tickers=["VNM"]),
                item("b", pub=T0 + timedelta(hours=1), tickers=["FPT", "VNM"], source="Tin B"),
                item("c", pub=T0 + timedelta(hours=2), tickers=["FPT"], lang="en"),
                item("d", pub=T0 + timedelta(hours=3)),
            ]
        )
        heads = lambda **kw: [i.headline for i in store.query(**kw)]  # noqa: E731
        assert heads(tickers=["vnm"]) == ["a", "b"]
        assert heads(tickers=["FPT", "VNM"]) == ["a", "b", "c"]
        assert heads(tickers=[]) == []
        assert heads(source="Tin B") == ["b"]
        assert heads(lang="en") == ["c"]
        assert heads(since="2026-12-01T05:00:00Z") == ["c", "d"]
        assert heads(limit=2) == ["c", "d"]  # most recent two, oldest first
        assert store.get(store.query()[0].id).headline == "a"
        assert store.get("nope") is None
        with pytest.raises(NewsError, match="limit"):
            store.query(limit=0)


def test_naive_as_of_is_rejected_unless_a_zone_is_given() -> None:
    with NewsStore() as store, pytest.raises(NewsError, match="no UTC offset"):
        store.query("2026-12-01T10:00:00")


def test_stats() -> None:
    with NewsStore() as store:
        store.add_many(
            [
                item("a", tickers=["VNM"]),
                item("b", pub=T0 + timedelta(days=1), source="Tin B", lang="en"),
            ]
        )
        s = store.stats()
        assert s["items"] == 2 and s["untagged"] == 1
        assert s["sources"] == {"Tin A": 1, "Tin B": 1} and s["languages"] == {"en": 1, "vi": 1}
        assert s["tickers"] == {"VNM": 1}
        assert s["first_published"] < s["last_published"]
        assert store.stats(T0 + timedelta(hours=1))["items"] == 1


def test_store_persists_and_refuses_foreign_files(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "news.db"
    with NewsStore(path) as store:
        store.add(item(tickers=["VNM"]))
    with NewsStore(path, create=False) as store:
        (only,) = store.query()
        assert only.tickers == ("VNM",) and only.headline == "VNM công bố kết quả"
    with pytest.raises(NewsError, match="no news store here"):
        NewsStore(tmp_path / "missing.db", create=False)
    junk = tmp_path / "junk.db"
    junk.write_text("this is not sqlite" * 50)
    with pytest.raises(NewsError, match="not a VietQuant news store"):
        NewsStore(junk)


def test_normalise_headline() -> None:
    assert normalise_headline("  Giá  VÀNG: tăng!! ") == "giá vàng tăng"
    # NFC and NFD spellings of the same Vietnamese word are one key
    assert normalise_headline("tăng") == normalise_headline("ta\u0306ng")


def test_timezone_aware_non_utc_inputs_are_stored_in_utc() -> None:
    plus7 = timezone(timedelta(hours=7))
    made = item(pub=datetime(2026, 12, 1, 10, 0, tzinfo=plus7))
    assert made.published_at == "2026-12-01T03:00:00.000000Z"


def test_a_foreign_sqlite_database_is_not_adopted(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "other.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (id INTEGER)")
    con.commit()
    con.close()
    with pytest.raises(NewsError, match="not a VietQuant news store"):
        NewsStore(path)
    con = sqlite3.connect(path)
    assert [r[0] for r in con.execute("SELECT name FROM sqlite_master")] == ["users"]
    con.close()
