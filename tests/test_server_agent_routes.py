"""Read-only macro routes: point-in-time JSON/CSV and chart images over REST."""

from __future__ import annotations

import csv
import http.client
import io
import json
from datetime import UTC, datetime
from decimal import Decimal
from urllib.parse import quote

import pytest

from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.store import MacroStore
from vietquant.server import (
    BackgroundServer,
    ServerConfig,
    ServerConfigError,
    TokenStore,
    hash_token,
)

TOKEN = "agent-secret-token"
TOKENS = f"reader:{hash_token(TOKEN)}"


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def make_store(path) -> None:
    meta = SeriesMeta("fake", "CPI", "Consumer prices", "M", unit="index", area="VNM")
    points = tuple(
        MacroPoint(f"2024-0{m}", Decimal(100 + m), utc(2024, m + 1, 15), "release")
        for m in range(1, 7)
    )
    citation = Citation("fake", "/series/CPI", {}, utc(2026, 1, 1), "0" * 64)
    with MacroStore(path) as store:
        store.ingest(FetchResult(meta, points, citation), fetched_at=utc(2026, 1, 1))
        other = SeriesMeta("fake", "A/B", "Slash code", "M", area="THA")
        store.ingest(
            FetchResult(other, (MacroPoint("2024-01", Decimal("1")),), citation),
            fetched_at=utc(2026, 1, 1),
        )


def get(srv, path, token=TOKEN):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    try:
        conn.request("GET", path, headers={"Authorization": f"Bearer {token}"} if token else {})
        response = conn.getresponse()
        return response.status, response.read(), response
    finally:
        conn.close()


def config(**extra) -> ServerConfig:
    return ServerConfig(port=0, tokens=TokenStore.parse(TOKENS), rate_per_minute=100_000, **extra)


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    path = tmp_path_factory.mktemp("macro") / "macro.sqlite"
    make_store(path)
    with BackgroundServer(config(macro_store=str(path))) as running:
        yield running


def test_series_json_is_point_in_time(srv):
    status, body, response = get(srv, "/macro/series/fake:CPI?as_of=2024-04-01")
    data = json.loads(body)
    assert status == 200 and response.getheader("Cache-Control") == "no-store"
    assert data["view"] == "as_of" and data["as_of"] == "2024-04-01T00:00:00Z"
    # Jan..Feb known (released Feb 15, Mar 15); March is released Apr 15: not yet.
    assert [p["period"] for p in data["points"]] == ["2024-01", "2024-02"]
    assert data["points"][0]["value"] == "101" and data["series"]["id"] == "fake:CPI"
    latest = json.loads(get(srv, "/macro/series/fake:CPI")[1])
    assert latest["look_ahead"] is True and len(latest["points"]) == 6
    ranged = json.loads(get(srv, "/macro/series/fake:CPI?start=2024-03&end=2024-04")[1])
    assert [p["period"] for p in ranged["points"]] == ["2024-03", "2024-04"]


def test_series_csv_and_encoded_id(srv):
    status, body, response = get(srv, "/macro/series/fake:CPI?format=csv&as_of=2024-04-01")
    assert status == 200 and response.getheader("Content-Type") == "text/csv; charset=utf-8"
    assert response.getheader("Content-Length") == str(len(body))
    rows = list(csv.DictReader(io.StringIO(body.decode())))
    assert [r["period"] for r in rows] == ["2024-01", "2024-02"] and rows[0]["pit"] == "release"
    status, body, _ = get(srv, f"/macro/series/{quote('fake:A/B', safe='')}")
    assert status == 200 and json.loads(body)["series"]["id"] == "fake:A/B"


def test_search_and_reference(srv):
    found = json.loads(get(srv, "/macro/series?query=price&country=VNM")[1])
    assert [s["id"] for s in found["series"]] == ["fake:CPI"] and found["truncated"] is False
    both = json.loads(get(srv, "/macro/series?provider=fake&limit=1")[1])
    assert both["total"] == 2 and both["truncated"] is True and len(both["series"]) == 1
    assert get(srv, "/macro/series?limit=0")[0] == 400
    assert json.loads(get(srv, "/macro/providers")[1])["providers"]
    assert json.loads(get(srv, "/macro/concepts")[1])["concepts"]
    groups = json.loads(get(srv, "/macro/regions")[1])["groups"]
    assert "ASEAN" in groups
    members = json.loads(get(srv, "/macro/regions?group=ASEAN")[1])["members"]
    assert any(m["code"] == "VNM" for m in members)


def test_charts(srv):
    status, body, response = get(srv, "/macro/series/fake:CPI/chart.svg?as_of=2024-06-01")
    assert status == 200 and response.getheader("Content-Type") == "image/svg+xml"
    assert response.getheader("Cache-Control") == "no-store"
    assert body.lstrip().startswith(b"<svg") or body.startswith(b"<?xml")
    assert response.getheader("Content-Length") == str(len(body))
    status, body, response = get(srv, "/macro/series/fake:CPI/chart.png?scale=1")
    if status == 501:  # the rasteriser is optional until it lands
        pytest.skip("svg_to_png not available")
    assert status == 200 and response.getheader("Content-Type") == "image/png"
    assert body.startswith(b"\x89PNG\r\n\x1a\n")
    assert get(srv, "/macro/series/fake:CPI/chart.svg?as_of=2023-01-01")[0] == 404  # nothing known
    assert get(srv, "/macro/series/fake:CPI/chart.png?scale=99")[0] == 400


def test_errors_and_auth(srv):
    status, body, _ = get(srv, "/macro/series/fake:NOPE")
    assert status == 404 and json.loads(body)["error"]["code"] == "not_found"
    assert get(srv, "/macro/series/fake:CPI?as_of=yesterday")[0] == 400
    assert get(srv, "/macro/series/fake:CPI?start=garbage")[0] == 400
    assert get(srv, "/macro/series/fake:CPI?format=xml")[0] == 400
    for path in (
        "/macro/series",
        "/macro/series/fake:CPI",
        "/macro/series/fake:CPI/chart.svg",
        "/macro/providers",
    ):
        assert get(srv, path, token=None)[0] == 401
        assert get(srv, path, token="wrong")[0] == 401


def test_unconfigured_store_is_a_clear_conflict():
    with BackgroundServer(config()) as bare:
        status, body, _ = get(bare, "/macro/series/fake:CPI")
        error = json.loads(body)["error"]
        assert status == 409 and error["code"] == "macro_store_not_configured"
        assert "--macro-store" in error["message"]
        assert get(bare, "/macro/series")[0] == 409
        assert get(bare, "/macro/providers")[0] == 200  # static reference needs no store


def test_missing_store_file_is_a_config_error(tmp_path):
    with pytest.raises(ServerConfigError):
        config(macro_store=str(tmp_path / "absent.sqlite")).validate()


def test_openapi_lists_routes_and_media(srv):
    status, body, _ = get(srv, "/openapi.json", token=None)
    paths = json.loads(body)["paths"]
    assert status == 200
    series = paths["/macro/series/{id}"]["get"]
    names = {p["name"] for p in series["parameters"]}
    assert {"id", "as_of", "start", "end", "strict", "format"} <= names
    assert set(series["responses"]["200"]["content"]) == {"application/json", "text/csv"}
    assert "409" in series["responses"]
    png = paths["/macro/series/{id}/chart.png"]["get"]
    assert png["responses"]["200"]["content"]["image/png"]["schema"]["format"] == "binary"
    assert "scale" in {p["name"] for p in png["parameters"]}
    svg = paths["/macro/series/{id}/chart.svg"]["get"]
    assert "image/svg+xml" in svg["responses"]["200"]["content"]
    for path in ("/macro/providers", "/macro/concepts", "/macro/regions", "/macro/series"):
        assert path in paths and paths[path]["get"]["tags"] == ["macro"]
