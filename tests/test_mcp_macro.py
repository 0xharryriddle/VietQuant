"""MCP macro tools and resources: offline, over a temp store and a fake provider."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.data.provenance import Citation
from vietquant.macro import provider as provider_mod
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo, register_macro_provider
from vietquant.macro.store import MacroStore
from vietquant.mcp.macro_tools import series_points
from vietquant.mcp.registry import SessionOptions, ToolOutput
from vietquant.mcp.tools import ResearchSession, ToolError
from vietquant.research.study import Study

FAKE = "mcpmacrofake"
KEYED = "mcpmacrokeyed"
KEY_ENV = "MCP_MACRO_TEST_KEY"
UTC_ = UTC


def _cite(code: str) -> Citation:
    return Citation(FAKE, f"/{code}", {}, datetime(2026, 1, 1, tzinfo=UTC), "0" * 64)


class FakeProvider:
    info = MacroProviderInfo(
        FAKE, "Fake", "synthetic", ("WLD",), False, "free", "t", "d", "synthetic"
    )

    def fetch(self, code: str, *, start=None, end=None, vintage=None) -> FetchResult:
        points = tuple(MacroPoint(p, Decimal(i + 1)) for i, p in enumerate(("2020-01", "2020-02")))
        return FetchResult(SeriesMeta(FAKE, code, code, "M", area="VNM"), points, _cite(code))


class KeyedProvider:
    info = MacroProviderInfo(
        KEYED, "Keyed", "synthetic", ("WLD",), True, "free", "t", "d", "synthetic", env=(KEY_ENV,)
    )

    def fetch(self, code: str, *, start=None, end=None, vintage=None) -> FetchResult:
        raise AssertionError("must not be called without a key")


@pytest.fixture(autouse=True)
def providers() -> Iterator[None]:
    register_macro_provider(FAKE, FakeProvider)
    register_macro_provider(KEYED, KeyedProvider)
    yield
    provider_mod._CUSTOM.pop(FAKE, None)
    provider_mod._CUSTOM.pop(KEYED, None)


def _ingest(
    store: MacroStore,
    meta: SeriesMeta,
    points: list[MacroPoint],
    *,
    fetched: datetime = datetime(2026, 6, 1, tzinfo=UTC),
) -> None:
    store.ingest(FetchResult(meta, tuple(points), _cite(meta.code)), fetched_at=fetched)


def _vintage(period: str, value: str, day: int, month: int = 3) -> MacroPoint:
    return MacroPoint(
        period, Decimal(value), datetime(2024, month, day, tzinfo=UTC), "vintage", f"r{day}"
    )


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    path = tmp_path / "macro.sqlite"
    with MacroStore(path) as store:
        # UNRATE 2024-01: first published Mar 1 at 4.0, revised Mar 20 to 4.5.
        _ingest(
            store,
            SeriesMeta(FAKE, "UNRATE", "Unemployment rate", "M", "%", "VNM", "unemployment_rate"),
            [
                _vintage("2024-01", "4.0", 1),
                _vintage("2024-01", "4.5", 20),
                MacroPoint("2023-12", Decimal("3.9")),  # no instant: estimated
            ],
        )
        _ingest(
            store,
            SeriesMeta(FAKE, "CPI", "Consumer prices", "Q", "index", "THA"),
            [_vintage("2024-Q1", "101", 5)],
        )
        for area in ("VNM", "THA"):
            _ingest(
                store,
                SeriesMeta(
                    "worldbank",
                    f"{area}.NY.GDP.MKTP.CD",
                    f"GDP {area}",
                    "A",
                    "USD",
                    area,
                    "gdp_nominal_usd",
                ),
                [
                    MacroPoint(
                        "2022",
                        Decimal("100") if area == "VNM" else Decimal("200"),
                        datetime(2023, 7, 1, tzinfo=UTC),
                        "release",
                    )
                ],
            )
    return path


def make_session(tmp_path: Path, **options: Any) -> ResearchSession:
    study = Study.open("t", path=tmp_path / "s.db")
    return ResearchSession(study, options=SessionOptions(**options))


@pytest.fixture
def session(tmp_path: Path, store_path: Path) -> ResearchSession:
    return make_session(tmp_path, macro_store=store_path)


def call(session: ResearchSession, name: str, **args: Any) -> Any:
    out = session.tools[name].handler(args)
    return out.payload if isinstance(out, ToolOutput) else out


def test_registered_with_annotations_and_schemas(session: ResearchSession) -> None:
    for name in (
        "macro_providers",
        "macro_concepts",
        "macro_regions",
        "macro_search",
        "macro_series",
        "macro_world",
        "macro_fetch",
    ):
        tool = session.tools[name]
        assert tool.output_schema is not None and tool.annotations is not None
        assert tool.annotations["destructiveHint"] is False
    assert session.tools["macro_fetch"].annotations["openWorldHint"] is True
    assert session.tools["macro_fetch"].annotations["readOnlyHint"] is False
    assert session.tools["macro_series"].annotations["readOnlyHint"] is True


def test_providers_never_reveal_keys(
    session: ResearchSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_ENV, "super-secret-value")
    out = call(session, "macro_providers")
    by_name = {p["name"]: p for p in out["providers"]}
    assert by_name[FAKE]["keyless"] is True
    assert by_name[KEYED]["keyless"] is False
    assert by_name[KEYED]["env"] == [{"name": KEY_ENV, "set": True}]
    assert "super-secret-value" not in json.dumps(out)


def test_concepts_and_regions_without_store(tmp_path: Path) -> None:
    bare = make_session(tmp_path)
    concepts = call(bare, "macro_concepts")
    cpi = next(c for c in concepts["concepts"] if c["id"] == "cpi_yoy")
    assert cpi["unit"] and "description" in cpi
    chain = call(bare, "macro_concepts", area="USA")["concepts"]
    assert any(c["chain"] for c in chain)
    asean = call(bare, "macro_regions", group="ASEAN", on="2020-01-01")["groups"][0]
    assert "VNM" in [m["code"] for m in asean["members"]]
    assert any(g["group"] == "G20" for g in call(bare, "macro_regions")["groups"])


def test_asof_hides_later_revision(session: ResearchSession) -> None:
    early = call(session, "macro_series", series=f"{FAKE}:UNRATE", as_of="2024-03-10")
    by_period = {p["period"]: p for p in early["points"]}
    assert by_period["2024-01"]["value"] == 4.0 and by_period["2024-01"]["pit_kind"] == "vintage"
    late = call(session, "macro_series", series=f"{FAKE}:UNRATE", as_of="2024-03-21")
    assert {p["period"]: p["value"] for p in late["points"]}["2024-01"] == 4.5
    before = call(session, "macro_series", series=f"{FAKE}:UNRATE", as_of="2024-02-01")
    assert "2024-01" not in {p["period"] for p in before["points"]}
    assert "no look-ahead" in early["note"] and early["meta"]["title"] == "Unemployment rate"


def test_revisions_strict_and_window(session: ResearchSession) -> None:
    sid = f"{FAKE}:UNRATE"
    revs = call(session, "macro_series", series=sid, as_of="2024-03-10", include="revisions")
    assert [p["revision"] for p in revs["points"] if p["period"] == "2024-01"] == ["r1"]
    revs = call(session, "macro_series", series=sid, as_of="2024-04-01", include="revisions")
    assert [p["value"] for p in revs["points"] if p["period"] == "2024-01"] == [4.0, 4.5]
    loose = call(session, "macro_series", series=sid, as_of="2030-01-01")
    assert "estimated" in loose["counts"]["by_pit_kind"]
    strict = call(session, "macro_series", series=sid, as_of="2030-01-01", strict=True)
    assert "estimated" not in {p["pit_kind"] for p in strict["points"]}
    assert [p["period"] for p in strict["points"]] == ["2024-01"]
    windowed = call(session, "macro_series", series=sid, as_of="2030-01-01", start="2024")
    assert [p["period"] for p in windowed["points"]] == ["2024-01"]
    capped = call(session, "macro_series", series=sid, as_of="2030-01-01", limit=1)
    assert capped["counts"]["truncated"] is True and len(capped["points"]) == 1


def test_series_csv_format(session: ResearchSession) -> None:
    out = session.tools["macro_series"].handler(
        {"series": f"{FAKE}:UNRATE", "as_of": "2024-04-01", "format": "csv"}
    )
    assert isinstance(out, ToolOutput) and out.text
    rows = list(csv.DictReader(io.StringIO(out.text)))
    assert rows[-1]["period"] == "2024-01" and rows[-1]["pit_kind"] == "vintage"
    assert out.payload["format"] == "csv"


def test_unknown_series_and_bad_dates(session: ResearchSession) -> None:
    with pytest.raises(ToolError, match="unknown series"):
        call(session, "macro_series", series=f"{FAKE}:NOPE")
    with pytest.raises(ToolError, match="cannot parse"):
        call(session, "macro_series", series=f"{FAKE}:UNRATE", as_of="yesterday")


def test_search_filters(session: ResearchSession) -> None:
    allr = call(session, "macro_search")
    assert allr["matched"] == 4
    hit = call(session, "macro_search", query="unemployment")
    [row] = hit["series"]
    assert row["series"] == f"{FAKE}:UNRATE" and row["frequency"] == "M" and row["unit"] == "%"
    assert row["last_period"] == "2024-01" and row["pit_kind"] == "vintage"
    assert row["last_available"].startswith("2024-03-20")
    assert call(session, "macro_search", provider="worldbank")["count"] == 2
    assert call(session, "macro_search", frequency="Q")["series"][0]["series"] == f"{FAKE}:CPI"
    assert call(session, "macro_search", country="tha")["count"] == 2
    assert call(session, "macro_search", concept="gdp_nominal_usd", region="VNM")["count"] == 1
    assert call(session, "macro_search", limit=1)["truncated"] is True


def test_world_panel_rows_and_missing(session: ResearchSession) -> None:
    out = call(
        session,
        "macro_world",
        concept="gdp_nominal_usd",
        region="VNM,THA,LAO",
        as_of="2024-01-01",
    )
    rows = {r["country"]: r for r in out["rows"]}
    assert rows["VNM"]["value"] == 100 and rows["THA"]["value"] == 200
    assert rows["VNM"]["series"] == "worldbank:VNM.NY.GDP.MKTP.CD"
    assert rows["VNM"]["period"] == "2022" and rows["VNM"]["pit_kind"] == "release"
    assert rows["VNM"]["lag_days"] == 182 and rows["VNM"]["concept"] == "gdp_nominal_usd"
    assert out["missing"] == {"gdp_nominal_usd": ["LAO"]}
    early = call(
        session, "macro_world", concept="gdp_nominal_usd", region="VNM,THA", as_of="2023-01-01"
    )
    assert early["rows"] == [] and early["missing"]["gdp_nominal_usd"] == ["VNM", "THA"]
    with pytest.raises(ToolError, match="concept"):
        call(session, "macro_world", region="ASEAN")


def test_no_store_errors_but_static_tools_work(tmp_path: Path) -> None:
    bare = make_session(tmp_path)
    for name, args in (
        ("macro_search", {}),
        ("macro_series", {"series": "x:y"}),
        ("macro_world", {"concept": "cpi_yoy", "region": "VNM"}),
    ):
        with pytest.raises(ToolError, match="--macro-store"):
            call(bare, name, **args)
    missing = make_session(tmp_path, macro_store=tmp_path / "absent.sqlite")
    with pytest.raises(ToolError, match="does not exist"):
        call(missing, "macro_search")
    assert not (tmp_path / "absent.sqlite").exists()
    assert call(bare, "macro_providers")["providers"]


def test_reads_do_not_write(session: ResearchSession, store_path: Path) -> None:
    before = store_path.stat().st_mtime_ns
    call(session, "macro_search")
    call(session, "macro_series", series=f"{FAKE}:UNRATE")
    assert store_path.stat().st_mtime_ns == before
    with session.registry and pytest.raises(Exception):
        from vietquant.mcp.macro_tools import _holder

        _holder(session).store._db.execute("DELETE FROM series")


def test_fetch_refused_without_network_or_store(tmp_path: Path, store_path: Path) -> None:
    offline = make_session(tmp_path, macro_store=store_path)
    with pytest.raises(ToolError, match="--allow-network"):
        call(offline, "macro_fetch", series=[f"{FAKE}:A"])
    no_store = make_session(tmp_path, allow_network=True)
    with pytest.raises(ToolError, match="--macro-store"):
        call(no_store, "macro_fetch", series=[f"{FAKE}:A"])


def test_fetch_ingests_with_fake_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV, raising=False)
    path = tmp_path / "new.sqlite"
    session = make_session(tmp_path, macro_store=path, allow_network=True)
    out = call(session, "macro_fetch", series=[f"{FAKE}:A", f"{KEYED}:B", "bogus"])
    assert [r["series_id"] for r in out["ingested"]] == [f"{FAKE}:A"]
    assert out["ingested"][0]["points"] == 2 and out["ingested"][0]["new_periods"] == 2
    errors = {e["series"]: e["error"] for e in out["errors"]}
    assert KEY_ENV in errors[f"{KEYED}:B"] and "bogus" in errors
    assert out["counts"] == {"ok": 1, "failed": 2}
    # the freshly created store is now readable by the reading tools on the same session
    got = call(session, "macro_series", series=f"{FAKE}:A", as_of="2030-01-01")
    assert [p["period"] for p in got["points"]] == ["2020-01", "2020-02"]
    again = call(session, "macro_fetch", series=[f"{FAKE}:A"])
    assert again["ingested"][0]["unchanged"] == 2
    with pytest.raises(ToolError, match="at most 20"):
        call(session, "macro_fetch", series=[f"{FAKE}:S{i}" for i in range(21)])
    with pytest.raises(ToolError, match="together"):
        call(session, "macro_fetch", concept="cpi_yoy")


def test_fetch_concept_for_a_comma_list_of_countries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vietquant.cli import macro as cli

    monkeypatch.setattr(cli, "make_provider", lambda name: FakeProvider())
    session = make_session(tmp_path, macro_store=tmp_path / "new.sqlite", allow_network=True)
    out = call(session, "macro_fetch", concept="gdp_nominal_usd", region="VNM, THA")
    rows = out["concept_sync"]["rows"]
    assert [(r["area"], r["status"]) for r in rows] == [("VNM", "ok"), ("THA", "ok")]


def test_resources_and_templates(session: ResearchSession) -> None:
    registry = session.registry
    uris = {r.uri for r in registry.list_resources()}
    assert {
        f"vietquant://macro/{n}.json" for n in ("providers", "concepts", "regions", "catalog")
    } <= uris
    providers = json.loads(registry.read("vietquant://macro/providers.json")[0].text)
    assert any(p["name"] == FAKE for p in providers["providers"])
    assert json.loads(registry.read("vietquant://macro/concepts.json")[0].text)["concepts"]
    assert json.loads(registry.read("vietquant://macro/regions.json")[0].text)["groups"]
    catalog = json.loads(registry.read("vietquant://macro/catalog.json")[0].text)
    assert {s["series"] for s in catalog["series"]} >= {f"{FAKE}:UNRATE", f"{FAKE}:CPI"}
    as_json = registry.read(f"vietquant://macro/series/{FAKE}:UNRATE.json")[0]
    assert as_json.mime_type == "application/json"
    body = json.loads(as_json.text)
    assert body["meta"]["id"] == f"{FAKE}:UNRATE" and body["points"]
    as_csv = registry.read(f"vietquant://macro/series/{FAKE}:UNRATE.csv")[0]
    assert as_csv.mime_type == "text/csv" and as_csv.text.startswith("period,period_end")
    template = next(t for t in registry.templates if t.uri_template.endswith("{series}.json"))
    assert template.complete is not None
    assert template.complete("series", f"{FAKE}:U") == [f"{FAKE}:UNRATE"]
    assert template.complete("series", "nope") == []


def test_no_store_catalog_and_series_resource(tmp_path: Path) -> None:
    bare = make_session(tmp_path)
    catalog = json.loads(bare.registry.read("vietquant://macro/catalog.json")[0].text)
    assert catalog["series"] == [] and "--macro-store" in catalog["note"]
    with pytest.raises(ToolError, match="--macro-store"):
        bare.registry.read("vietquant://macro/series/a:b.json")
    template = next(t for t in bare.registry.templates if t.uri_template.endswith("{series}.json"))
    assert template.complete("series", "a") == []


def test_series_id_with_slash_via_percent_encoding(tmp_path: Path) -> None:
    path = tmp_path / "slash.sqlite"
    code = "DF/A.B"
    with MacroStore(path) as store:
        _ingest(store, SeriesMeta(FAKE, code, "Slashed", "A"), [_vintage("2023", "7", 1)])
    session = make_session(tmp_path, macro_store=path)
    uri = f"vietquant://macro/series/{FAKE}:DF%2FA.B.json"
    body = json.loads(session.registry.read(uri)[0].text)
    assert body["series"] == f"{FAKE}:{code}" and body["points"][0]["value"] == 7
    assert session.registry.read(uri.replace(".json", ".csv"))[0].text.count("\n") == 2


def test_series_points_contract(session: ResearchSession, tmp_path: Path) -> None:
    meta, points = series_points(session, f"{FAKE}:UNRATE", as_of="2024-03-10")
    assert meta["title"] == "Unemployment rate" and meta["unit"] == "%"
    assert meta["frequency"] == "M"
    assert points == [("2023-12-31", 3.9), ("2024-01-31", 4.0)]
    _, windowed = series_points(session, f"{FAKE}:UNRATE", as_of="2030-01-01", start="2024-01")
    assert windowed == [("2024-01-31", 4.5)]
    with pytest.raises(ToolError, match="unknown series"):
        series_points(session, f"{FAKE}:NOPE")
    with pytest.raises(ToolError, match="--macro-store"):
        series_points(make_session(tmp_path), f"{FAKE}:UNRATE")
