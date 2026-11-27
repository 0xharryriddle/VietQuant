"""SSI Market Data reference and flow adapter, offline against hand-made documented payloads.

Oracles are computed by hand from ``tests/fixtures/vndata/ssi.json`` (see its README).  Nothing
touches the network: the REST call of the session is replaced by a router over the fixtures.
"""

from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters import vn_flows as flows
from vietquant.adapters import vn_reference as ref
from vietquant.adapters.base import AdapterError
from vietquant.adapters.ssi import SsiData, SsiVnData
from vietquant.data.provenance import cite
from vietquant.tables import Table

FX = json.loads((Path(__file__).parent / "fixtures" / "vndata" / "ssi.json").read_text())
FETCHED = datetime(2026, 11, 27, 3, 0, tzinfo=UTC)


def route(fx: dict[str, Any], path: str, query: dict[str, Any]) -> Any:
    if path.endswith("securitiesByBoard"):
        if "board" in query:
            return fx[f"securitiesByBoard_{query['board'].lower()}"]
        return fx[f"securitiesByBoard_index_{query['index']}"]
    if path.endswith("corporateActions"):
        return fx["corporateActions"].get(query["from"])
    if path.endswith("masterdata"):
        return fx["masterdata_20261012"]
    if path.endswith("securitiesSummary"):
        return fx[f"securitiesSummary_{query.get('symbol') or query.get('index')}"]
    if path.endswith("indexSummary"):
        return fx[f"indexSummary_{query['index']}"].get(query["tradingDate"])
    raise AssertionError(f"unexpected path {path}")


def make(fx: dict[str, Any] | None = None, **kwargs: Any) -> tuple[SsiVnData, list[tuple]]:
    data = fx or FX
    calls: list[tuple] = []
    base = SsiData()

    def call(method: str, path: str, *, query: Any = None, body: Any = None, extra: Any = None):
        assert method == "GET"
        calls.append((path, dict(query or {})))
        return route(data, path, dict(query or {}))

    base._api.call = call  # type: ignore[method-assign]
    return SsiVnData(base, clock=lambda: FETCHED, **kwargs), calls


def rows(table: Table) -> list[dict[str, object]]:
    return list(table.rows())


# ----------------------------------------------------------------------------- reference


def test_listing_classifies_by_documented_fields_and_converts_units() -> None:
    api, calls = make()
    stocks = api.listing("HOSE")
    assert stocks["symbol"] == ("HPG", "SSI")
    assert stocks["lot_size"] == (100.0, 100.0)
    assert stocks["listed_date"][0] == date(2007, 11, 15)
    assert stocks["last_trading_date"] == (None, None)
    assert calls == [("/api/v3/data/securitiesByBoard", {"board": "HOSE"})]

    [cw] = rows(api.listing("hose", "cw"))
    assert cw["symbol"] == "CHPG2601"
    assert cw["underlying"] == "HPG"
    assert cw["exercise_price"] == 27500.0  # 27.5 thousand VND [unverified unit] x 1000
    assert cw["maturity_date"] == date(2026, 12, 30)
    assert cw["available_at"] == FETCHED

    assert api.listing("HOSE", "etf")["symbol"] == ("E1VFVN30",)


def test_listing_rejects_what_the_endpoint_cannot_serve() -> None:
    api, _ = make()
    with pytest.raises(ref.NotAvailable):
        api.listing("HOSE", "future")
    with pytest.raises(ref.NotAvailable):
        api.listing("HOSE", "bond")
    with pytest.raises(ValueError, match="exchange"):
        api.listing("NYSE")
    with pytest.raises(ValueError, match="kind"):
        api.listing("HOSE", "warrant")


def test_index_members_are_current_only_and_unweighted() -> None:
    api, calls = make()
    table = api.index_members("vn30")
    assert rows(table) == [
        {"index": "VN30", "symbol": s, "weight": None, "available_at": FETCHED}
        for s in ("HPG", "SSI")
    ]
    assert calls[0][1] == {"index": "VN30"}
    assert api.index_members("VN30", on=ref.today())["symbol"] == ("HPG", "SSI")
    with pytest.raises(ref.NotAvailable, match="ReferenceStore"):
        api.index_members("VN30", on=date(2020, 1, 2))
    with pytest.raises(ValueError, match="index"):
        api.index_members("VN 30")


def test_unknown_index_is_an_error_not_an_empty_table() -> None:
    fx = copy.deepcopy(FX)
    fx["securitiesByBoard_index_NOPE"] = []
    api, _ = make(fx)
    with pytest.raises(AdapterError, match="NOPE"):
        api.index_members("NOPE")


def test_industries_cover_all_boards_and_keep_missing_codes_empty() -> None:
    api, calls = make()
    table = api.industries()
    assert [c[1]["board"] for c in calls] == ["HOSE", "HNX", "UPCOM"]
    by = {r["symbol"]: r for r in rows(table)}
    assert by["HPG"]["icb_code"] == "1757" and by["HPG"]["icb_name"] == "Steel"
    assert by["SHS"]["exchange"] == "HNX" and by["SHS"]["icb_code"] == "8777"
    assert by["CHPG2601"]["icb_code"] is None  # the warrant has no sector
    assert len(table) == 5


def test_corporate_events_use_five_day_windows_and_dedupe() -> None:
    api, calls = make()
    table = api.corporate_events(date(2026, 10, 8), date(2026, 10, 15))
    windows = [(q["from"], q["to"]) for _, q in calls]
    assert windows == [("2026/10/08", "2026/10/12"), ("2026/10/13", "2026/10/15")]
    assert all(q["pageSize"] == 100 and q["pageIndex"] == 1 for _, q in calls)
    # GDA appears in both windows (it is dated 10/12 but also returned by record date)
    assert table["symbol"] == ("GDA", "XYZ", "ABC")  # undated events sort last
    assert table["ex_date"] == (date(2026, 10, 12), date(2026, 10, 14), None)
    assert table["ratio"] == (0.9388, 0.1, None)
    assert table["record_date"][2] is None
    assert max(len(w[0]) for w in windows) == 10


def test_corporate_events_window_longer_than_five_days_never_exceeds_it() -> None:
    api, calls = make()
    api.corporate_events(date(2026, 10, 1), date(2026, 10, 20))
    for _, q in calls:
        a = date.fromisoformat(q["from"].replace("/", "-"))
        b = date.fromisoformat(q["to"].replace("/", "-"))
        assert 0 <= (b - a).days <= 4
    assert len(calls) == 4  # 1-5, 6-10, 11-15, 16-20
    with pytest.raises(ValueError, match="start"):
        api.corporate_events(date(2026, 10, 2), date(2026, 10, 1))


def test_price_limits_scale_prices_and_keep_derivative_points() -> None:
    api, calls = make()
    table = api.price_limits(date(2026, 10, 12))
    assert calls[0][1]["from"] == calls[0][1]["to"] == "2026/10/12"
    by = {r["symbol"]: r for r in rows(table)}
    assert (by["HPG"]["ceiling"], by["HPG"]["reference"], by["HPG"]["floor"]) == (
        27500.0,
        25700.0,
        23900.0,
    )
    assert by["SHS"]["exchange"] == "HNX"
    fut = by["VN30F2612"]
    assert fut["exchange"] == "HNXDS"
    assert (fut["ceiling"], fut["reference"], fut["floor"]) == (1355.5, 1268.0, 1180.5)
    assert by["HPG"]["available_at"] == datetime(2026, 10, 12, 1, 0, tzinfo=UTC)  # 08:00 ICT
    assert ref.check_price_limits(table) == []

    assert api.price_limits(date(2026, 10, 12), ["HOSE:HPG"])["symbol"] == ("HPG",)


def test_price_limits_latest_day_sends_no_range() -> None:
    api, calls = make()
    api.price_limits()
    assert "from" not in calls[0][1] and "to" not in calls[0][1]


def test_price_limits_refuse_a_band_that_is_not_ordered() -> None:
    fx = copy.deepcopy(FX)
    fx["masterdata_20261012"]["data"][0]["floor"] = "26.50"  # floor above reference
    api, _ = make(fx)
    with pytest.raises(AdapterError, match="HPG"):
        api.price_limits(date(2026, 10, 12))


def test_status_and_volume_profile_are_not_documented() -> None:
    api, _ = make()
    with pytest.raises(ref.NotAvailable):
        api.status(["HOSE:HPG"])
    with pytest.raises(ref.NotAvailable):
        api.volume_profile("HOSE:HPG", date(2026, 10, 12))


def test_trading_days_are_days_with_an_index_summary() -> None:
    api, calls = make()
    table = api.trading_days(date(2026, 10, 8), date(2026, 10, 12))
    assert table["date"] == (date(2026, 10, 8), date(2026, 10, 9), date(2026, 10, 12))
    assert calls[0][1]["index"] == "VNINDEX"
    # available at 15:00 ICT = 08:00 UTC of the day
    assert table["available_at"][0] == datetime(2026, 10, 8, 8, 0, tzinfo=UTC)
    assert len(api.trading_days(date(2026, 10, 9), date(2026, 10, 9))) == 1  # range filter


# ----------------------------------------------------------------------------- flows


def test_foreign_flow_is_buy_minus_sell_per_day_in_date_order() -> None:
    api, calls = make()
    table = api.foreign_flow("HOSE:HPG", date(2026, 10, 8), date(2026, 10, 12))
    assert calls[0][1]["symbol"] == "HPG"
    assert table["date"] == (date(2026, 10, 8), date(2026, 10, 9), date(2026, 10, 12))
    assert table["buy_volume"] == (100000.0, 80000.0, 0.0)
    assert table["sell_volume"] == (40000.0, 120000.0, 30000.0)
    assert table["net_volume"] == (60000.0, -40000.0, -30000.0)
    assert table["net_value"] == (
        2580000000.0 - 1032000000.0,
        2060000000.0 - 3090000000.0,
        0.0 - 774000000.0,
    )
    assert flows.check_flow(table) == []


def test_foreign_flow_window_filters_and_value_scale_applies() -> None:
    api, _ = make(value_scale=1000)
    table = api.foreign_flow("HPG", date(2026, 10, 9), date(2026, 10, 9))
    assert table["date"] == (date(2026, 10, 9),)
    assert table["buy_value"] == (2060000000.0 * 1000,)
    assert table["buy_volume"] == (80000.0,)  # volumes are never scaled


def test_foreign_room_reports_total_and_remaining_shares() -> None:
    api, _ = make()
    table = api.foreign_room("HPG", date(2026, 10, 8), date(2026, 10, 9))
    assert table["room_total"] == (1900000000.0, 1900000000.0)
    assert table["room_remaining"] == (500000000.0, 490000000.0)
    assert flows.check_foreign_room(table) == []
    assert flows.check_room_vs_total(table) == []


def test_block_trades_are_daily_putthrough_totals_without_empty_days() -> None:
    api, _ = make()
    table = api.block_trades("HPG", date(2026, 10, 8), date(2026, 10, 12))
    [row] = rows(table)
    assert row["date"] == date(2026, 10, 9)
    assert (row["quantity"], row["value"]) == (500000.0, 12900000000.0)
    assert row["granularity"] == "day" and row["price"] is None and row["ts"] is None
    assert flows.check_block_trades(table) == []


def test_proprietary_flow_asks_one_weekday_at_a_time() -> None:
    api, calls = make()
    table = api.proprietary_flow("VN30", date(2026, 10, 8), date(2026, 10, 12))
    assert [c[1]["tradingDate"] for c in calls] == ["2026/10/08", "2026/10/09", "2026/10/12"]
    assert table["index"] == ("VN30", "VN30")
    assert table["net_volume"] == (1000000.0, -3000000.0)
    assert table["net_value"] == (30000000000.0, -90000000000.0)
    assert table["buy_value"] == (150000000000.0, 90000000000.0)


def test_index_foreign_flow_checks_ssis_own_net_against_buy_minus_sell() -> None:
    api, _ = make()
    table = api.index_foreign_flow("VN30", date(2026, 10, 8), date(2026, 10, 9))
    assert table["net_volume"] == (-3000000.0, 1000000.0)
    assert table["net_value"] == (-90000000000.0, 30000000000.0)

    bad = copy.deepcopy(FX)
    bad["indexSummary_VN30"]["2026/10/09"][0]["netPurchasesForeignVolume"] = "999"
    api, _ = make(bad)
    with pytest.raises(AdapterError, match="2026-10-09"):
        api.index_foreign_flow("VN30", date(2026, 10, 8), date(2026, 10, 9))


def test_flows_refuse_rows_with_missing_or_malformed_fields() -> None:
    bad = copy.deepcopy(FX)
    del bad["securitiesSummary_HPG"]["data"][1]["totalForeignSell"]
    api, _ = make(bad)
    with pytest.raises(AdapterError, match="totalForeignSell"):
        api.foreign_flow("HPG", date(2026, 10, 8), date(2026, 10, 12))
    bad = copy.deepcopy(FX)
    bad["securitiesSummary_HPG"]["data"][0]["tradingDate"] = "12/10/2026"
    api, _ = make(bad)
    with pytest.raises(AdapterError, match="tradingDate"):
        api.foreign_flow("HPG", date(2026, 10, 8), date(2026, 10, 12))


def test_publication_lag_moves_available_at_but_not_the_data() -> None:
    api, _ = make(publication_lag=timedelta(hours=3))
    table = api.foreign_flow("HPG", date(2026, 10, 8), date(2026, 10, 8))
    assert table["available_at"] == (datetime(2026, 10, 8, 11, 0, tzinfo=UTC),)


# ----------------------------------------------------------------------------- provenance


def test_every_table_cites_its_endpoint_and_parameters() -> None:
    api, _ = make()
    citation = cite(api.foreign_flow("HPG", date(2026, 10, 8), date(2026, 10, 9)))
    assert citation.source == "ssi"
    assert citation.endpoint == "/api/v3/data/securitiesSummary"
    assert citation.params == {"symbol": "HPG", "from": "2026/10/08", "to": "2026/10/09"}
    assert citation.fetched_at == FETCHED
    assert len(citation.content_hash) == 64
    assert citation.last_bar_partial is None

    assert cite(api.industries()).params == {"boards": ["HOSE", "HNX", "UPCOM"]}
    assert cite(api.listing("HOSE", "cw")).params == {"board": "HOSE", "kind": "cw"}


# ----------------------------------------------------------------------------- invariants


def test_index_member_weights_must_sum_to_one() -> None:
    def table(*weights: float | None, index: str = "X") -> Table:
        return Table(
            {
                "index": [index] * len(weights),
                "symbol": [f"S{i}" for i in range(len(weights))],
                "weight": list(weights),
                "available_at": [FETCHED] * len(weights),
            }
        )

    assert ref.check_index_members(table(0.5, 0.3, 0.2)) == []
    assert ref.check_index_members(table(None, None)) == []
    assert "sum to 0.9" in ref.check_index_members(table(0.5, 0.4))[0]
    assert "no weight" in ref.check_index_members(table(0.5, None))[0]
    assert "negative" in ref.check_index_members(table(1.5, -0.5))[0]
    dup = Table(
        {
            "index": ["X", "X"],
            "symbol": ["A", "A"],
            "weight": [0.5, 0.5],
            "available_at": [FETCHED] * 2,
        }
    )
    assert "duplicate member A" in ref.check_index_members(dup)[0]


def test_price_band_order_is_ceiling_reference_floor() -> None:
    def band(ceiling: float, floor: float, reference: float) -> Table:
        return Table(
            {"symbol": ["A"], "ceiling": [ceiling], "floor": [floor], "reference": [reference]}
        )

    assert ref.check_price_limits(band(110, 90, 100)) == []
    assert ref.check_price_limits(band(100, 100, 100)) == []  # a flat band is legal
    assert ref.check_price_limits(band(99, 90, 100))  # ceiling below reference
    assert ref.check_price_limits(band(110, 101, 100))  # floor above reference
    assert ref.check_price_limits(band(110, 0, 100))  # non-positive floor


def test_flow_check_flags_net_that_is_not_buy_minus_sell() -> None:
    def flow(net_volume: float, net_value: float, buy_volume: float = 10) -> Table:
        return Table(
            {
                "symbol": ["A"],
                "date": [date(2026, 1, 2)],
                "buy_volume": [buy_volume],
                "buy_value": [100.0],
                "sell_volume": [4.0],
                "sell_value": [30.0],
                "net_volume": [net_volume],
                "net_value": [net_value],
            }
        )

    assert flows.check_flow(flow(6, 70.0)) == []
    assert "net_volume" in flows.check_flow(flow(5, 70.0))[0]
    assert "net_value" in flows.check_flow(flow(6, 71.0))[0]
    assert "negative" in flows.check_flow(flow(-4, 70.0, buy_volume=-4))[0]
