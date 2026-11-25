"""Studio data sources: SSI (fake transport), DNSE (fake bars client) and CSV, all offline.

The JSON below is synthetic and only mimics the documented SSI FastConnect reply shapes.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from vietquant.markets import vn
from vietquant.studio.sources import fetch_dnse, fetch_ssi, from_csv, parse_date
from vietquant.tables import Table

INFO = [
    {"symbol": "AAA", "board": "HOSE", "icbName": "Banks", "listedShare": 1_000_000},
    {"symbol": "BBB", "board": "HNX", "icbName": "Real Estate", "listedShare": 50_000},
]


def _bar(symbol: str, day: str, close: float, **extra: Any) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "tradingDate": day,
        "open": close - 0.1,
        "high": close + 0.2,
        "low": close - 0.3,
        "close": close,
        "totalMatch": 1200,
        "totalMatchValue": 30_000_000,
        "totalForeignBuyValue": 5_000_000,
        "totalForeignSellValue": 2_000_000,
        "remainForeignRoom": 9000,
        **extra,
    }


# AAA uses dd/MM/yyyy, BBB uses yyyy/MM/dd HH:mm:ss; prices are thousands of VND.
SUMMARY = [
    _bar("AAA", "04/03/2024", 25.3),
    _bar("AAA", "05/03/2024", 25.8, refPrice=25.3, ceiling=27.0, floor=23.5),
    _bar("AAA", "06/03/2024", 0.0),  # no trade: skipped
    _bar("AAA", "07/03/2024", 26.1),
    _bar("BBB", "2024/03/04 00:00:00", 10.0),
    _bar("BBB", "2024/03/05 00:00:00", 10.4),
    _bar("BBB", "2024/03/08 00:00:00", 10.2),
]
INDEX_DAYS = {
    "2024/03/04": {
        "tradingDate": "04/03/2024",
        "indexValue": 1250.5,
        "totalMatch": 5_000_000,
        "totalMatchValue": 9e12,
        "totalAdvanceStock": 200,
        "totalDeclineStock": 150,
        "totalNoChangeStock": 50,
        "totalCeilingStock": 7,
        "totalFloorStock": 3,
        "netPurchasesForeignValue": -1.5e9,
    },
    "2024/03/05": {"tradingDate": "05/03/2024", "indexValue": 1260.0},
}


class FakeSsi:
    def __init__(self, page_size_limit: int | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, method: str, path: str, *, query: dict[str, Any] | None = None) -> Any:
        assert method == "GET"
        query = dict(query or {})
        self.calls.append((path, query))
        if path.endswith("securitiesByBoard"):
            wanted = [i for i in INFO if i["symbol"] == query.get("symbol", i["symbol"])]
            return wanted if "symbol" in query else INFO
        if path.endswith("securitiesSummary"):
            assert ("symbol" in query) != ("index" in query), "exactly one of symbol/index"
            lo = datetime.strptime(query["from"], "%Y/%m/%d").date()
            hi = datetime.strptime(query["to"], "%Y/%m/%d").date()
            rows = [
                r
                for r in SUMMARY
                if lo <= parse_date(r["tradingDate"]) <= hi
                and query.get("symbol", r["symbol"]) == r["symbol"]
            ]
            size, page = query["pageSize"], query["pageIndex"]
            pages = max(1, -(-len(rows) // size))
            return {"data": rows[(page - 1) * size : page * size], "pagesCount": pages}
        if path.endswith("indexSummary"):
            reply = INDEX_DAYS.get(query["tradingDate"])
            return [reply] if reply else {"code": 204}
        raise AssertionError(path)


def test_fetch_ssi_parses_units_dates_and_derives_reference() -> None:
    api = FakeSsi()
    ds = fetch_ssi(
        start=date(2024, 3, 4), end=date(2024, 3, 8), session=api, index="VN30", page_size=10
    )
    rows = {(r["symbol"], r["date"]): r for r in ds.panel.rows()}
    assert set(rows) == {
        ("AAA", date(2024, 3, 4)),
        ("AAA", date(2024, 3, 5)),
        ("AAA", date(2024, 3, 7)),
        ("BBB", date(2024, 3, 4)),
        ("BBB", date(2024, 3, 5)),
        ("BBB", date(2024, 3, 8)),
    }
    first = rows[("AAA", date(2024, 3, 4))]
    assert first["close"] == pytest.approx(25_300.0)  # thousands of VND -> VND
    assert first["open"] == pytest.approx(25_200.0)
    assert first["volume"] == 1200.0
    assert first["value"] == 30_000_000.0
    assert first["foreign_buy_value"] == 5_000_000.0
    assert first["foreign_room"] == 9000.0
    assert (first["venue"], first["sector"], first["listed_shares"]) == ("HOSE", "Banks", 1e6)
    assert first["ref"] is None and first["ceiling"] is None  # first day: nothing to derive from
    # explicit reference/band fields are scaled and kept
    second = rows[("AAA", date(2024, 3, 5))]
    assert (second["ref"], second["ceiling"], second["floor"]) == (25_300.0, 27_000.0, 23_500.0)
    # derived: previous close within the fetched range, band from the venue rules
    third = rows[("AAA", date(2024, 3, 7))]
    assert third["ref"] == 25_800.0
    floor, ceiling = vn.price_limits(vn.hose(), Decimal(25_800))
    assert (third["floor"], third["ceiling"]) == (float(floor), float(ceiling))
    bbb = rows[("BBB", date(2024, 3, 5))]
    assert bbb["venue"] == "HNX" and bbb["ref"] == 10_000.0
    assert bbb["ceiling"] == 11_000.0 and bbb["floor"] == 9_000.0  # +-10%
    assert ds.meta["source"] == "ssi"


def test_fetch_ssi_indices_breadth_and_missing_days() -> None:
    api = FakeSsi()
    ds = fetch_ssi(start=date(2024, 3, 4), end=date(2024, 3, 8), session=api)
    rows = list(ds.indices.rows())
    assert [(r["date"], r["index"], r["close"]) for r in rows] == [
        (date(2024, 3, 4), "VNINDEX", 1250.5),
        (date(2024, 3, 5), "VNINDEX", 1260.0),
    ]
    first = rows[0]
    assert (first["advances"], first["declines"], first["unchanged"]) == (200, 150, 50)
    assert (first["ceilings"], first["floors"]) == (7, 3)
    assert first["foreign_net_value"] == -1.5e9
    assert first["open"] is None
    assert rows[1]["advances"] is None
    asked = [q["tradingDate"] for p, q in api.calls if p.endswith("indexSummary")]
    assert asked == ["2024/03/04", "2024/03/05", "2024/03/06", "2024/03/07", "2024/03/08"]


def test_fetch_ssi_pages_and_chunks_ranges() -> None:
    api = FakeSsi()
    ds = fetch_ssi(
        start=date(2024, 3, 4),
        end=date(2024, 3, 8),
        session=api,
        indices=(),
        chunk_days=2,
        page_size=2,
    )
    summary = [q for p, q in api.calls if p.endswith("securitiesSummary")]
    windows = {(q["from"], q["to"]) for q in summary}
    assert windows == {
        ("2024/03/04", "2024/03/05"),
        ("2024/03/06", "2024/03/07"),
        ("2024/03/08", "2024/03/08"),
    }
    assert all(q["pageSize"] == 2 and q["index"] == "VN30" for q in summary)
    # window 1 holds four rows -> two pages
    first = [q["pageIndex"] for q in summary if q["from"] == "2024/03/04"]
    assert first == [1, 2]
    assert len(ds.panel) == 6  # nothing lost or duplicated across pages and windows


def test_fetch_ssi_pages_without_pagescount_until_short_page() -> None:
    class Bare(FakeSsi):
        def call(self, method: str, path: str, *, query: dict[str, Any] | None = None) -> Any:
            reply = super().call(method, path, query=query)
            if path.endswith("securitiesSummary"):
                return reply["data"]  # bare list, no envelope
            return reply

    api = Bare()
    ds = fetch_ssi(
        start=date(2024, 3, 4), end=date(2024, 3, 8), session=api, indices=(), page_size=2
    )
    assert len(ds.panel) == 6
    pages = [q["pageIndex"] for p, q in api.calls if p.endswith("securitiesSummary")]
    assert pages == [1, 2, 3, 4]  # 7 raw rows: 2+2+2+1


def test_fetch_ssi_explicit_symbols_one_query_each() -> None:
    api = FakeSsi()
    ds = fetch_ssi(
        start=date(2024, 3, 4), end=date(2024, 3, 8), session=api, symbols=["aaa"], indices=()
    )
    assert ds.symbols() == ["AAA"]
    summary = [q for p, q in api.calls if p.endswith("securitiesSummary")]
    assert [q.get("symbol") for q in summary] == ["AAA"]
    assert all("index" not in q for q in summary)


def test_fetch_ssi_rejects_bad_arguments_and_unknown_venue() -> None:
    api = FakeSsi()
    with pytest.raises(ValueError, match="start"):
        fetch_ssi(start=date(2024, 3, 9), end=date(2024, 3, 4), session=api)
    with pytest.raises(ValueError, match="universe"):
        fetch_ssi(start=date(2024, 3, 4), end=date(2024, 3, 5), session=api, index=None)
    INFO_BACKUP = list(INFO)
    try:
        INFO[0] = {"symbol": "AAA", "board": "???"}
        with pytest.raises(ValueError, match="venue"):
            fetch_ssi(start=date(2024, 3, 4), end=date(2024, 3, 5), session=api, indices=())
    finally:
        INFO[:] = INFO_BACKUP


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("25/11/2026", date(2026, 11, 25)),
        ("2026/11/25", date(2026, 11, 25)),
        ("2026-11-25", date(2026, 11, 25)),
        ("2026/11/25 00:00:00", date(2026, 11, 25)),
        ("25/11/2026 09:15:00", date(2026, 11, 25)),
        ("20261125", date(2026, 11, 25)),
    ],
)
def test_parse_date_variants(text: str, expected: date) -> None:
    assert parse_date(text) == expected


def test_parse_date_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="unrecognised"):
        parse_date("yesterday")


# --------------------------------------------------------------------------- DNSE


class FakeDnse:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        assert interval == "1d" and start.tzinfo is not None
        self.calls.append(symbol)
        days = [date(2024, 3, 1), date(2024, 3, 4), date(2024, 3, 5)]
        base = 1200.0 if symbol.startswith("INDEX") else 20_000.0
        stamps = [
            datetime(d.year, d.month, d.day, tzinfo=UTC) - timedelta(hours=7) + timedelta(days=1)
            for d in days
        ]
        n = len(days)
        return Table(
            {
                "symbol": [symbol] * n,
                "ts": stamps,
                "open": [Decimal(base + i * 100) for i in range(n)],
                "high": [Decimal(base + i * 100 + 50) for i in range(n)],
                "low": [Decimal(base + i * 100 - 50) for i in range(n)],
                "close": [Decimal(base + i * 100 + 10) for i in range(n)],
                "volume": [Decimal(1000 * (i + 1)) for i in range(n)],
            }
        )


def test_fetch_dnse_derives_reference_and_bands() -> None:
    api = FakeDnse()
    ds = fetch_dnse(
        start=date(2024, 3, 4), end=date(2024, 3, 5), symbols=["HPG", "HNX:SHS"], data=api
    )
    assert api.calls == ["HOSE:HPG", "HNX:SHS", "INDEX:VNINDEX"]
    rows = list(ds.panel.rows())
    assert [(r["symbol"], r["date"]) for r in rows] == [
        ("HPG", date(2024, 3, 4)),
        ("SHS", date(2024, 3, 4)),
        ("HPG", date(2024, 3, 5)),
        ("SHS", date(2024, 3, 5)),
    ]
    hpg = rows[0]
    assert hpg["ref"] == 20_010.0  # previous close, from the look-back day
    floor, ceiling = vn.hose().limits(Decimal(20_010)) or (0, 0)
    assert (hpg["floor"], hpg["ceiling"]) == (float(floor), float(ceiling))
    assert rows[1]["venue"] == "HNX" and rows[1]["ceiling"] == 22_000.0  # +10%, 100 tick
    assert hpg["foreign_buy_value"] is None and hpg["value"] is None and hpg["sector"] is None
    assert hpg["volume"] == 2000.0
    index = list(ds.indices.rows())
    assert [(r["index"], r["date"]) for r in index] == [
        ("VNINDEX", date(2024, 3, 4)),
        ("VNINDEX", date(2024, 3, 5)),
    ]
    assert index[0]["advances"] is None


def test_fetch_dnse_rejects_unknown_venue() -> None:
    with pytest.raises(ValueError, match="venue"):
        fetch_dnse(
            start=date(2024, 3, 4), end=date(2024, 3, 5), symbols=["NYSE:IBM"], data=FakeDnse()
        )


# --------------------------------------------------------------------------- CSV

PANEL_CSV = (
    "Ngay,Ma,San,Mo,Cao,Thap,Dong,KL,Tham chieu\n"
    "04/03/2024,AAA,HOSE,25.3,25.8,25.0,25.5,1200,25.2\n"
    "05/03/2024,AAA,HOSE,25.5,26.0,25.4,26.0,1500,\n"
)
PANEL_MAP = {
    "Ngay": "date",
    "Ma": "symbol",
    "San": "venue",
    "Mo": "open",
    "Cao": "high",
    "Thap": "low",
    "Dong": "close",
    "KL": "volume",
    "Tham chieu": "ref",
}


def test_from_csv_maps_columns_and_scales_thousands(tmp_path) -> None:
    path = tmp_path / "p.csv"
    path.write_text(PANEL_CSV, encoding="utf-8")
    idx = tmp_path / "i.csv"
    idx.write_text("date,index,close,advances\n2024-03-04,VNINDEX,1250.5,120\n", encoding="utf-8")
    ds = from_csv(path, idx, columns=PANEL_MAP, price_unit="thousand_vnd")
    rows = list(ds.panel.rows())
    assert rows[0]["date"] == date(2024, 3, 4)
    assert rows[0]["close"] == pytest.approx(25_500.0)
    assert rows[0]["ref"] == pytest.approx(25_200.0)
    assert rows[1]["ref"] is None
    assert rows[0]["volume"] == 1200.0  # volumes are never scaled
    assert rows[0]["foreign_room"] is None
    index = list(ds.indices.rows())[0]
    assert index["close"] == 1250.5  # index points are never scaled
    assert index["advances"] == 120
    assert ds.meta["source"] == "csv" and ds.meta["params"]["price_unit"] == "thousand_vnd"


def test_from_csv_plain_vnd_and_default_venue(tmp_path) -> None:
    path = tmp_path / "p.csv"
    path.write_text(
        "date,symbol,open,high,low,close,volume\n2024-03-04,AAA,100,110,95,105,1000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="venue"):
        from_csv(path)
    ds = from_csv(path, venue="HNX")
    row = next(iter(ds.panel.rows()))
    assert (row["venue"], row["close"]) == ("HNX", 105.0)
    assert len(ds.indices) == 0


def test_from_csv_errors(tmp_path) -> None:
    path = tmp_path / "p.csv"
    path.write_text(PANEL_CSV, encoding="utf-8")
    with pytest.raises(ValueError, match="price_unit"):
        from_csv(path, columns=PANEL_MAP, price_unit="usd")
    with pytest.raises(ValueError, match="no column"):
        from_csv(path, columns={"Nope": "date"})
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "date,symbol,venue,open,high,low,close,volume\n2024-03-04,AAA,HOSE,1,2,1,abc,5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="close"):
        from_csv(bad)
