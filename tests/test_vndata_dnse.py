"""DNSE OpenAPI reference and flow adapter, offline against hand-made documented payloads.

Oracles are computed by hand from ``tests/fixtures/vndata/dnse.json`` (see its README).  The signed
REST call is replaced by a router over the fixtures; no credentials and no network.
"""

from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters import vn_flows as flows
from vietquant.adapters import vn_reference as ref
from vietquant.adapters.base import AdapterError
from vietquant.adapters.dnse import DnseData, DnseVnData
from vietquant.data.provenance import cite
from vietquant.tables import Table

FX = json.loads((Path(__file__).parent / "fixtures" / "vndata" / "dnse.json").read_text())
FETCHED = datetime(2026, 11, 27, 3, 0, tzinfo=UTC)
ICT = timezone(timedelta(hours=7))


def epoch(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=ICT).timestamp())


def route(fx: dict[str, Any], path: str, query: dict[str, Any]) -> Any:
    if path == "/market/instruments":
        if "indexName" in query:
            return fx[f"instruments_{query['indexName'].lower()}"]
        return fx["instruments_sto_st"]
    if path.endswith("/secdef"):
        return fx[f"secdef_{path.split('/')[2]}"]
    if path.endswith("/foreign-trading"):
        day = date(2026, 8, 3)
        if query["from"] == epoch(day):
            return fx["foreign_trading_ACB_20260803"]
        return {"foreigners": [], "nextPageToken": None}
    if path.endswith("/trades"):
        if query["boardId"] == "G1":
            return fx[
                "trades_ACB_G1_20260804_page2"
                if query.get("nextPageToken")
                else ("trades_ACB_G1_20260804_page1")
            ]
        if query["boardId"] == "T1":
            return fx["trades_ACB_T1_20260804"]
        return fx["trades_empty"]
    if path == "/market/working-dates":
        return fx["working_dates"]
    raise AssertionError(f"unexpected path {path}")


def make(fx: dict[str, Any] | None = None, **kwargs: Any) -> tuple[DnseVnData, list[tuple]]:
    data = fx or FX
    calls: list[tuple] = []
    base = DnseData()

    def call(method: str, path: str, *, query: Any = None, body: Any = None, headers: Any = None):
        assert method == "GET"
        calls.append((path, dict(query or {})))
        return route(data, path, dict(query or {}))

    base._rest.call = call  # type: ignore[method-assign]
    return DnseVnData(base, clock=lambda: FETCHED, **kwargs), calls


def rows(table: Table) -> list[dict[str, object]]:
    return list(table.rows())


# ----------------------------------------------------------------------------- reference


def test_listing_maps_market_group_and_index_names() -> None:
    api, calls = make()
    table = api.listing("HOSE")
    assert table["symbol"] == ("ACB", "DSE", "SSI")
    assert table["index_names"] == ("VN100,VN30", "VN100", "VN100,VN30")
    assert table["listed_date"][2] == date(2007, 10, 29)
    assert table["name"][0] == "Ngân hàng TMCP Á Châu"
    assert set(table["kind"]) == {"stock"} and set(table["exchange"]) == {"HOSE"}
    path, query = calls[0]
    assert path == "/market/instruments"
    assert (query["marketId"], query["securityGroupId"], query["page"]) == ("STO", "ST", 1)
    assert cite(table).params == {"marketId": "STO", "securityGroupId": "ST"}


def test_listing_refuses_rows_of_another_market() -> None:
    fx = copy.deepcopy(FX)
    fx["instruments_sto_st"]["data"][0]["marketId"] = "STX"
    api, _ = make(fx)
    with pytest.raises(AdapterError, match="ACB"):
        api.listing("HOSE")


def test_listing_paginates_until_total() -> None:
    fx = copy.deepcopy(FX)
    pages = {1: fx["instruments_sto_st"]["data"][:2], 2: fx["instruments_sto_st"]["data"][2:]}
    api, calls = make(fx, page_limit=2)
    base_call = api._rest.call
    api._rest.call = lambda m, p, *, query=None, **kw: (
        {
            "data": pages[query["page"]],
            "total": 3,
            "page": query["page"],
        }
        if p == "/market/instruments"
        else base_call(m, p, query=query, **kw)
    )
    assert api.listing("HOSE")["symbol"] == ("ACB", "DSE", "SSI")


def test_listing_future_and_bond_rules() -> None:
    api, _ = make()
    with pytest.raises(ref.NotAvailable):
        api.listing("HOSE", "bond")
    with pytest.raises(ValueError, match="HNXDS"):
        api.listing("HOSE", "future")
    with pytest.raises(ValueError, match="exchange"):
        api.listing("NYSE")


def test_index_members_current_only() -> None:
    api, calls = make()
    table = api.index_members("vn30")
    assert table["symbol"] == ("ACB", "SSI")
    assert table["weight"] == (None, None)
    assert calls[0][1]["indexName"] == "VN30"
    with pytest.raises(ref.NotAvailable):
        api.index_members("VN30", on=date(2025, 1, 2))


def test_undocumented_capabilities_raise_not_available() -> None:
    api, _ = make()
    with pytest.raises(ref.NotAvailable, match="ICB"):
        api.industries()
    with pytest.raises(ref.NotAvailable, match="Market Corporate Actions' on 2026-10-15"):
        api.corporate_events(date(2026, 1, 1), date(2026, 1, 5))
    with pytest.raises(ref.NotAvailable, match="proprietary"):
        api.proprietary_flow("VN30", date(2026, 1, 1), date(2026, 1, 5))


def test_price_limits_are_vnd_with_the_record_time_as_available_at() -> None:
    api, calls = make()
    table = api.price_limits(None, ["HOSE:HPG"])
    [row] = rows(table)
    assert (row["ceiling"], row["reference"], row["floor"]) == (28750.0, 26900.0, 25050.0)
    assert row["exchange"] == "HOSE" and row["date"] == date(2026, 8, 4)
    assert row["available_at"] == datetime(2026, 8, 4, 1, 0, 24, 8000, tzinfo=UTC)  # 08:00:24 ICT
    assert calls[0] == ("/price/HPG/secdef", {"boardId": "G1"})
    with pytest.raises(ValueError, match="symbol"):
        api.price_limits()
    with pytest.raises(ref.NotAvailable):
        api.price_limits(date(2025, 1, 2), ["HPG"])


def test_status_flags_halt_and_sanction_like_the_stream_mapping() -> None:
    api, _ = make()
    table = api.status(["HPG", "HNX:XYZ"])
    by = {r["symbol"]: r for r in rows(table)}
    assert by["HPG"]["halted"] is False and by["HPG"]["admin_status"] == "NRM"
    assert by["XYZ"]["halted"] is True  # sanction SUS
    assert by["XYZ"]["admin_status"] == "WID" and by["XYZ"]["exchange"] == "HNX"
    assert by["XYZ"]["ceiling"] == 5500.0
    assert by["HPG"]["listed_date"] == date(2007, 11, 15)
    assert by["HPG"]["final_trade_date"] is None
    with pytest.raises(ValueError):
        api.status([])


def test_trading_days_inside_and_outside_the_documented_window() -> None:
    api, _ = make()
    table = api.trading_days(date(2026, 8, 4), date(2026, 8, 6))
    assert table["date"] == (date(2026, 8, 4), date(2026, 8, 5), date(2026, 8, 6))
    with pytest.raises(ref.NotAvailable, match="2026-08-03..2026-08-10"):
        api.trading_days(date(2026, 8, 1), date(2026, 8, 5))
    with pytest.raises(ref.NotAvailable):
        api.trading_days(date(2026, 8, 3), date(2026, 8, 12))
    with pytest.raises(ValueError):
        api.trading_days(date(2026, 8, 5), date(2026, 8, 4))


# ----------------------------------------------------------------------------- flows


def test_foreign_flow_uses_the_last_cumulative_row_of_each_weekday() -> None:
    api, calls = make()
    table = api.foreign_flow("ACB", date(2026, 8, 1), date(2026, 8, 5))
    # 08-01 and 08-02 are a weekend: only Mon 08-03, Tue 08-04 and Wed 08-05 are requested
    assert [c[1]["from"] for c in calls] == [
        epoch(date(2026, 8, 3)),
        epoch(date(2026, 8, 4)),
        epoch(date(2026, 8, 5)),
    ]
    assert all(c[1]["to"] - c[1]["from"] == 86399 and c[1]["limit"] == 1 for c in calls)
    [row] = rows(table)  # only 08-03 has data
    assert row["date"] == date(2026, 8, 3)
    assert (row["buy_volume"], row["sell_volume"], row["net_volume"]) == (500.0, 200.0, 300.0)
    assert (row["buy_value"], row["sell_value"]) == (49350000.0, 19800000.0)
    assert row["net_value"] == 49350000.0 - 19800000.0
    assert flows.check_flow(table) == []


def test_foreign_flow_picks_the_latest_row_whatever_the_order() -> None:
    fx = copy.deepcopy(FX)
    fx["foreign_trading_ACB_20260803"]["foreigners"].reverse()
    api, _ = make(fx)
    [row] = rows(api.foreign_flow("HOSE:ACB", date(2026, 8, 3), date(2026, 8, 3)))
    assert row["buy_volume"] == 500.0  # the 11:30 row, not the 11:28 one


def test_foreign_flow_rejects_a_row_of_another_day() -> None:
    fx = copy.deepcopy(FX)
    for r in fx["foreign_trading_ACB_20260803"]["foreigners"]:
        r["time"] = r["time"].replace("2026-08-03", "2026-08-02")
    api, _ = make(fx)
    with pytest.raises(AdapterError, match="2026-08-02"):
        api.foreign_flow("ACB", date(2026, 8, 3), date(2026, 8, 3))


def test_foreign_room_total_is_buy_possible_and_remaining_is_order_limit() -> None:
    # guide: foreignerOrderLimitQuantity "Room còn lại có thể mua", foreignerBuyPossibleQuantity
    # "Tổng room sở hữu tối đa của NĐT nước ngoài"; with it the sample's remaining is below total
    api, _ = make()
    table = api.foreign_room("ACB", date(2026, 8, 3), date(2026, 8, 3))
    assert (table["room_total"], table["room_remaining"]) == ((265119351.0,), (62397864.0,))
    assert flows.check_foreign_room(table) == []
    assert flows.check_room_vs_total(table) == []


def test_foreign_room_refuses_negative_room() -> None:
    fx = copy.deepcopy(FX)
    for r in fx["foreign_trading_ACB_20260803"]["foreigners"]:
        r["foreignerOrderLimitQuantity"] = -1  # the remaining room
    api, _ = make(fx)
    with pytest.raises(AdapterError, match="negative"):
        api.foreign_room("ACB", date(2026, 8, 3), date(2026, 8, 3))


def test_block_trades_scan_every_put_through_board() -> None:
    api, calls = make()
    table = api.block_trades("HOSE:ACB", date(2026, 8, 4), date(2026, 8, 4))
    assert [c[1]["boardId"] for c in calls] == ["T1", "T3", "T4", "T6"]
    [row] = rows(table)
    assert row["board"] == "T1" and row["granularity"] == "trade"
    assert row["price"] == 24600.0 and row["quantity"] == 50000.0
    assert row["value"] == 24600.0 * 50000
    assert row["ts"] == datetime(2026, 8, 4, 3, 15, tzinfo=UTC)  # 10:15 ICT
    assert flows.check_block_trades(table) == []


def test_block_trade_boards_are_configurable() -> None:
    api, calls = make(block_boards=("T3",))
    assert len(api.block_trades("ACB", date(2026, 8, 4), date(2026, 8, 4))) == 0
    assert [c[1]["boardId"] for c in calls] == ["T3"]
    with pytest.raises(ValueError):
        DnseVnData(DnseData(), block_boards=())
    with pytest.raises(ValueError):
        DnseVnData(DnseData(), page_limit=0)


def test_volume_profile_adds_up_to_the_traded_volume() -> None:
    api, calls = make()
    table = api.volume_profile("HOSE:ACB", date(2026, 8, 4))
    # page 1 has no token, page 2 sends the token of page 1, then the empty token stops
    assert [c[1].get("nextPageToken") for c in calls] == [None, "page-2-token"]
    assert table["price"] == (24500.0, 24550.0)
    assert table["volume"] == (350.0, 300.0)
    assert table["buy_volume"] == (100.0, 0.0)
    assert table["sell_volume"] == (200.0, 300.0)
    assert table["other_volume"] == (50.0, 0.0)
    assert table["trades"] == (3, 1)
    assert sum(table["volume"]) == 100 + 300 + 200 + 50  # sum of matchQtty over all pages
    assert flows.check_profile(table) == []
    assert cite(table).params == {"symbol": "ACB", "date": "2026-08-04", "board": "G1"}


def test_derivative_profile_keeps_index_points() -> None:
    fx = copy.deepcopy(FX)
    fx["trades_ACB_G1_20260804_page1"]["nextPageToken"] = None
    api, _ = make(fx)
    table = api.volume_profile("HNXDS:ACB", date(2026, 8, 4))
    assert table["price"] == (24.5, 24.55)  # no x1000 for derivatives


def test_publication_lag_and_available_at() -> None:
    api, _ = make(publication_lag=timedelta(hours=2))
    table = api.foreign_flow("ACB", date(2026, 8, 3), date(2026, 8, 3))
    assert table["available_at"] == (datetime(2026, 8, 3, 10, 0, tzinfo=UTC),)  # 15:00 ICT + 2 h


def test_dnse_tables_carry_citations() -> None:
    api, _ = make()
    citation = cite(api.trading_days(date(2026, 8, 4), date(2026, 8, 4)))
    assert (citation.source, citation.endpoint) == ("dnse", "/market/working-dates")
    assert citation.fetched_at == FETCHED
    cited = cite(api.foreign_flow("ACB", date(2026, 8, 3), date(2026, 8, 3)))
    assert cited.endpoint == "/price/{symbol}/foreign-trading"
    assert cited.params["symbol"] == "ACB"


# ----------------------------------------------------------------------------- invariants


def test_profile_and_block_checks_detect_broken_rows() -> None:
    profile = Table(
        {
            "symbol": ["A", "A", "A"],
            "date": [date(2026, 1, 2)] * 3,
            "price": [10.0, 10.0, -1.0],
            "volume": [5.0, 5.0, 1.0],
            "buy_volume": [2.0, 2.0, 0.0],
            "sell_volume": [2.0, 2.0, 0.0],
            "other_volume": [0.0, 0.0, 0.0],
        }
    )
    problems = flows.check_profile(profile)
    assert any("duplicate price" in p for p in problems)
    assert any("volume 5.0 != 4.0" in p for p in problems)
    assert any("bad price" in p for p in problems)

    def trade(price: float | None, quantity: float, value: float | None) -> Table:
        return Table(
            {
                "symbol": ["A"],
                "date": [date(2026, 1, 2)],
                "ts": [None],
                "price": [price],
                "quantity": [quantity],
                "value": [value],
            }
        )

    assert flows.check_block_trades(trade(10.0, 5.0, 50.0)) == []
    assert flows.check_block_trades(trade(None, 5.0, 50.0)) == []
    assert "price x quantity" in flows.check_block_trades(trade(10.0, 5.0, 80.0))[0]
    assert "quantity" in flows.check_block_trades(trade(10.0, -5.0, 50.0))[0]
