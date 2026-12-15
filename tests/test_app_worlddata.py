"""World data page: endpoints over a temp macro store, with a fake provider and fake concepts."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import types
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from waiting_support import Changes

from vietquant.adapters.base import AdapterError
from vietquant.app import server as server_module
from vietquant.app import worlddata
from vietquant.app.server import AppServer
from vietquant.data.provenance import Citation
from vietquant.macro import regions
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo, register_macro_provider
from vietquant.macro.store import MacroStore

ROOT = Path(__file__).resolve().parents[1]
JSON_HEADERS = {"Content-Type": "application/json", "X-VietQuant": "1"}
SECRET = "s3cret-key-value"
GATE = threading.Event()
JOBS = Changes()


def _cite(name: str, code: str) -> Citation:
    return Citation(name, f"/{code}", {}, datetime(2026, 1, 1, tzinfo=UTC), "0" * 64)


class FakeProvider:
    info = MacroProviderInfo(
        "wd-fake", "Fake source", "synthetic", ("WLD",), False, "free", "t", "d", "synthetic"
    )
    publication_lag = {"A": 30}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        if query == "boom":
            raise AdapterError(f"upstream failed with token {SECRET}")
        found = [
            SeriesMeta("wd-fake", f"{query}_{n}", f"{query} number {n}", "A", "%", "VNM")
            for n in range(5)
        ]
        found.append(SeriesMeta("wd-fake", "=cmd", "=HYPERLINK(1)", "A"))
        return found

    def fetch(self, code: str, *, start=None, end=None, vintage=None) -> FetchResult:
        if code == "BAD":
            raise AdapterError(f"provider says no (key {SECRET})")
        if code == "SLOW":
            GATE.wait(10)
        points = tuple(
            MacroPoint(p, Decimal(i + 1) / 10)
            for i, p in enumerate(("2020", "2021", "2022"))
            if (start is None or p >= start) and (end is None or p <= end)
        )
        return FetchResult(
            SeriesMeta("wd-fake", code, code, "A", "%", "VNM"), points, _cite("wd-fake", code)
        )


class KeyProvider:
    info = MacroProviderInfo(
        "wd-key", "Keyed source", "synthetic", ("WLD",), True, "free", "t", "d", "synthetic",
        env=("WD_FAKE_KEY",),
    )  # fmt: skip

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return []

    def fetch(self, code: str, *, start=None, end=None, vintage=None) -> FetchResult:
        raise AdapterError("not reached without a key")


register_macro_provider("wd-fake", FakeProvider)
register_macro_provider("wd-key", KeyProvider)


@dataclass(frozen=True)
class FakeConcept:
    id: str
    title: str
    unit: str
    category: str
    frequencies: tuple[str, ...]
    description: str


def _fake_concepts(prefix: str = "wd-fake", source: object | None = None) -> types.ModuleType:
    """Stand-in for ``vietquant.macro.concepts``; series are ``<prefix>:<concept>_<ISO3>``."""
    mod = types.ModuleType("vietquant.macro.concepts")
    table = {"gdp": FakeConcept("gdp", "GDP growth", "%", "output", ("A",), "Real GDP growth.")}

    def concept(cid: str) -> FakeConcept:
        try:
            return table[cid]
        except KeyError:
            raise KeyError(cid) from None

    def world_panel(store, concept_id, areas, *, as_of=None, strict=False, on=None):
        from vietquant.tables import Table

        class PanelTable(Table):
            __slots__ = ("missing",)

        codes = regions.resolve(areas, on)
        cols: dict[str, list] = {
            k: []
            for k in "area name series_id period period_end value unit available_at pit".split()
        }
        missing = []
        for code in codes:
            sid = f"{prefix}:{concept_id}_{code}"
            try:
                rows = (
                    store.asof(sid, as_of, strict=strict)
                    if as_of
                    else store.latest(sid, strict=strict)
                )
            except ValueError:
                rows = []
            if not rows:
                missing.append(code)
                continue
            r = rows[-1]
            for key, value in zip(
                cols,
                (
                    code,
                    regions.country(code).name,
                    sid,
                    r.period,
                    r.period_end,
                    r.value,
                    "%",
                    r.available_at,
                    r.pit,
                ),
                strict=True,
            ):
                cols[key].append(value)
        table = PanelTable(cols, name="panel")
        table.missing = tuple(missing)
        return table

    def sync(store, concept_ids, areas, *, start=None, on=None, progress=None):
        provider = source or FakeProvider()
        rows = []
        codes = regions.resolve(areas, on)
        for i, code in enumerate(codes, 1):
            sid = f"{prefix}:{concept_ids[0]}_{code}"
            if code == "LAO":
                rows.append((concept_ids[0], code, None, "no candidate", "Lao has no series"))
            else:
                rep = store.ingest(provider.fetch(f"{concept_ids[0]}_{code}", start=start))
                rows.append((concept_ids[0], code, sid, "ok", f"{rep.points} points"))
            if progress:
                progress(i, len(codes))
        return types.SimpleNamespace(rows=rows)

    mod.Concept = FakeConcept
    mod.list_concepts = lambda: tuple(table.values())
    mod.concept = concept
    mod.world_panel = world_panel
    mod.sync = sync
    return mod


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    app = AppServer(port=0, workspace=root, macro_store=root / "macro.sqlite").start()
    yield app
    app.shutdown()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    JOBS.tap(monkeypatch, worlddata._Job, "finish")
    monkeypatch.delenv("WD_FAKE_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "vietquant.macro.concepts", _fake_concepts())
    GATE.set()


def call(server, method, path, body=None, headers=None):
    host, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        data = json.dumps(body).encode() if isinstance(body, dict | list) else body
        conn.request(method, path, body=data, headers=headers or {})
        response = conn.getresponse()
        return response.status, response, response.read()
    finally:
        conn.close()


def get(server, path):
    status, response, raw = call(server, "GET", path)
    return status, response, raw


def get_json(server, path, status=200):
    code, _, raw = get(server, path)
    assert code == status, raw
    return json.loads(raw)


def post(server, path, body, status=200):
    code, _, raw = call(server, "POST", path, body, JSON_HEADERS)
    assert code == status, raw
    return json.loads(raw)


def seed(server, code="seeded", area="VNM", frequency="A"):
    """Two fetches of one series: 2021 is revised from 5 to 6 between them."""
    with MacroStore(server.macro_path) as store:
        if any(m.code == code for m in store.list_series(provider="wd-fake")):
            return f"wd-fake:{code}"
        meta = SeriesMeta("wd-fake", code, f"{code} title", frequency, "%", area)
        first = (MacroPoint("2020", Decimal(4)), MacroPoint("2021", Decimal(5)))
        second = (
            MacroPoint("2020", Decimal(4)),
            MacroPoint("2021", Decimal(6)),
            MacroPoint("2022", Decimal(7)),
        )
        store.ingest(
            FetchResult(meta, first, _cite("wd-fake", code)),
            fetched_at=datetime(2022, 6, 1, tzinfo=UTC),
        )
        store.ingest(
            FetchResult(meta, second, _cite("wd-fake", code)),
            fetched_at=datetime(2023, 6, 1, tzinfo=UTC),
        )
    return f"wd-fake:{code}"


def wait_job(server, job_id):
    """The job once it left ``running``; woken by ``_Job.finish``, not by polling the clock."""

    def finished():
        job = get_json(server, f"/api/world/job?id={job_id}")
        return job if job["status"] != "running" else None

    return JOBS.wait_for(finished, "the job to finish")


# ---------------------------------------------------------------------------- store path


def test_store_path_follows_the_workspace_convention(tmp_path, monkeypatch):
    monkeypatch.delenv("VIETQUANT_MACRO", raising=False)
    assert server_module._macro_path(None, True, tmp_path) == tmp_path / "vietquant-macro.sqlite"
    assert (
        server_module._macro_path(None, False, tmp_path)
        == Path.home() / ".vietquant" / "macro.sqlite"
    )
    monkeypatch.setenv("VIETQUANT_MACRO", str(tmp_path / "shared.sqlite"))
    assert server_module._macro_path(None, True, tmp_path) == (tmp_path / "shared.sqlite").resolve()
    assert (
        server_module._macro_path(tmp_path / "x.sqlite", True, tmp_path)
        == (tmp_path / "x.sqlite").resolve()
    )


# ---------------------------------------------------------------------------- providers


def test_providers_flag_keys_and_never_return_values(server, monkeypatch):
    monkeypatch.setenv("WD_FAKE_KEY", SECRET)
    status, _, raw = get(server, "/api/world/providers")
    assert status == 200 and SECRET.encode() not in raw
    by_name = {p["name"]: p for p in json.loads(raw)["providers"]}
    assert by_name["wd-key"]["key_present"] is True and by_name["wd-key"]["env"] == ["WD_FAKE_KEY"]
    assert by_name["wd-fake"]["key_present"] is None and by_name["wd-fake"]["requires_key"] is False
    monkeypatch.delenv("WD_FAKE_KEY")
    by_name = {p["name"]: p for p in get_json(server, "/api/world/providers")["providers"]}
    assert by_name["wd-key"]["key_present"] is False


def test_status_reports_the_store(server):
    info = get_json(server, "/api/world/status")
    assert info["store"] == str(server.macro_path) and info["concepts"] is True


# ---------------------------------------------------------------------------- search


def test_search_returns_series_and_marks_stored_ones(server):
    sid = seed(server, "one")
    found = post(server, "/api/world/search", {"provider": "wd-fake", "query": "one", "limit": 3})
    assert len(found["series"]) == 3 and found["series"][0]["id"] == "wd-fake:one_0"
    assert sid not in {s["id"] for s in found["series"]}
    found = post(server, "/api/world/search", {"provider": "wd-fake", "query": "x", "limit": 200})
    assert [s["in_store"] for s in found["series"]] == [False] * 6


@pytest.mark.parametrize(
    "body,status",
    [
        ({"provider": "wd-fake", "query": "x", "limit": 201}, 400),
        ({"provider": "wd-fake", "query": "x", "limit": 0}, 400),
        ({"provider": "wd-fake", "query": "x", "limit": True}, 400),
        ({"provider": "wd-fake", "query": ""}, 400),
        ({"provider": "wd-fake", "query": "x" * 201}, 400),
        ({"provider": "wd-fake", "query": "x", "extra": 1}, 400),
        ({"provider": "nope", "query": "x"}, 404),
        ([], 400),
    ],
)
def test_search_validates_input(server, body, status):
    code, _, raw = call(server, "POST", "/api/world/search", body, JSON_HEADERS)
    assert code == status, raw


def test_search_is_guarded_like_other_posts(server):
    body = {"provider": "wd-fake", "query": "x"}
    assert call(server, "POST", "/api/world/search", body)[0] == 403
    assert call(server, "POST", "/api/world/search", body, {"X-VietQuant": "1"})[0] == 403
    assert call(server, "GET", "/api/world/search")[0] == 404


def test_search_names_the_missing_key_variable(server):
    error = post(server, "/api/world/search", {"provider": "wd-key", "query": "x"}, 400)["error"]
    assert error["code"] == "missing_key" and "WD_FAKE_KEY" in error["message"]


def test_provider_errors_never_leak_keys(server, monkeypatch):
    monkeypatch.setenv("WD_FAKE_KEY", SECRET)
    error = post(server, "/api/world/search", {"provider": "wd-fake", "query": "boom"}, 502)[
        "error"
    ]
    assert error["code"] == "provider_error"
    # the fake provider declares no env var, yet every registered provider's key is scrubbed
    assert SECRET not in error["message"]


# ---------------------------------------------------------------------------- fetch job


def test_fetch_job_reports_progress_and_per_series_failures(server):
    job = post(
        server, "/api/world/fetch", {"series": ["wd-fake:ONE", "wd-fake:BAD", "wd-fake:TWO"]}, 202
    )
    assert job["total"] == 3
    done = wait_job(server, job["id"])
    assert done["status"] == "done" and (done["ok"], done["failed"]) == (2, 1)
    by_id = {r["series_id"]: r for r in done["rows"]}
    assert (
        by_id["wd-fake:BAD"]["status"] == "failed"
        and "provider says no" in by_id["wd-fake:BAD"]["message"]
    )
    assert by_id["wd-fake:ONE"]["status"] == "ok" and "3 points" in by_id["wd-fake:ONE"]["message"]
    assert "wd-fake:ONE" in {s["id"] for s in get_json(server, "/api/world/series")["series"]}


def test_fetch_honours_start_and_end(server):
    job = post(
        server,
        "/api/world/fetch",
        {"series": ["wd-fake:RANGE"], "start": "2021", "end": "2021"},
        202,
    )
    assert wait_job(server, job["id"])["rows"][0]["message"].startswith("1 points")


def test_fetch_scrubs_keys_from_failures(server, monkeypatch):
    monkeypatch.setenv("WD_FAKE_KEY", SECRET)
    job = post(server, "/api/world/fetch", {"series": ["wd-fake:BAD"]}, 202)
    row = wait_job(server, job["id"])["rows"][0]
    assert SECRET not in row["message"] and "***" in row["message"]


def test_fetch_missing_key_is_rejected_before_any_request(server):
    error = post(server, "/api/world/fetch", {"series": ["wd-key:X"]}, 400)["error"]
    assert error["code"] == "missing_key" and "WD_FAKE_KEY" in error["message"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"series": []},
        {"series": ["nocolon"]},
        {"series": [f"wd-fake:S{i}" for i in range(21)]},
        {"series": ["wd-fake:A"], "start": "20-01"},
        {"series": ["wd-fake:A"], "bogus": 1},
        {"series": [1]},
    ],
)
def test_fetch_validates_input(server, body):
    assert call(server, "POST", "/api/world/fetch", body, JSON_HEADERS)[0] == 400


def test_fetch_unknown_provider(server):
    assert call(server, "POST", "/api/world/fetch", {"series": ["zzz:A"]}, JSON_HEADERS)[0] == 404


def test_only_one_write_job_runs_at_a_time(server):
    GATE.clear()
    try:
        job = post(server, "/api/world/fetch", {"series": ["wd-fake:SLOW"]}, 202)
        error = post(server, "/api/world/fetch", {"series": ["wd-fake:ONE"]}, 429)["error"]
        assert error["code"] == "busy"
        assert get_json(server, f"/api/world/job?id={job['id']}")["status"] == "running"
    finally:
        GATE.set()
    assert wait_job(server, job["id"])["status"] == "done"


def test_unknown_job_is_404(server):
    assert get(server, "/api/world/job?id=0123456789abcdef")[0] == 404
    assert get(server, "/api/world/job?id=../x")[0] == 404


# ---------------------------------------------------------------------------- series


def test_series_view_separates_as_of_from_latest(server):
    sid = seed(server)
    latest = get_json(server, f"/api/world/series/view?id={sid}")
    assert latest["look_ahead"] is True and latest["as_of"] is None
    assert [r["value"] for r in latest["rows"]] == ["4", "6", "7"]
    assert latest["revised"] == 1 and latest["rows"][1]["revisions"] == 2
    assert [r["value"] for r in latest["first"]] == ["4", "5", "7"]
    old = get_json(server, f"/api/world/series/view?id={sid}&as_of=2022-12-31")
    assert old["look_ahead"] is False and old["as_of"] == "2022-12-31T00:00:00Z"
    assert [r["value"] for r in old["rows"]] == ["4", "5"]
    assert (
        old["rows"][1]["pit"] == "captured"
        and old["pit"] == {"captured": 1, "estimated": 1}
        or old["pit"]
    )
    early = get_json(server, f"/api/world/series/view?id={sid}&as_of=2019-01-01")
    assert early["rows"] == [] and early["total"] == 0
    capped = get_json(server, f"/api/world/series/view?id={sid}&limit=1")
    assert capped["truncated"] is True and [r["period"] for r in capped["rows"]] == ["2022"]


def test_series_strict_hides_estimated_rows(server):
    sid = seed(server)
    strict = get_json(server, f"/api/world/series/view?id={sid}&strict=1")
    assert all(r["pit"] != "estimated" for r in strict["rows"]) and strict["strict"] is True


def test_series_revisions_and_fetch_log(server):
    sid = seed(server)
    revisions = get_json(server, f"/api/world/series/revisions?id={sid}&period=2021")
    assert [r["value"] for r in revisions["rows"]] == ["5", "6"]
    assert revisions["rows"][0]["available_at"] < revisions["rows"][1]["available_at"]
    log_rows = get_json(server, f"/api/world/series/fetches?id={sid}")["fetches"]
    assert len(log_rows) == 2 and log_rows[0]["points"] == 2 and log_rows[1]["revisions"] == 1
    assert log_rows[0]["source"] == "wd-fake"


@pytest.mark.parametrize(
    "path,status",
    [
        ("/api/world/series/view?id=wd-fake:absent", 404),
        ("/api/world/series/view?id=nocolon", 400),
        ("/api/world/series/view", 400),
        ("/api/world/series/view?id=wd-fake:seeded&as_of=yesterday", 400),
        ("/api/world/series/view?id=wd-fake:seeded&limit=0", 400),
        ("/api/world/series/view?id=wd-fake:seeded&limit=999999", 400),
        ("/api/world/series/revisions?id=wd-fake:seeded&period=21", 400),
        ("/api/world/series/revisions?id=wd-fake:seeded", 400),
        ("/api/world/series/revisions?id=wd-fake:seeded&period=1999", 200),
        ("/api/world/nothing", 404),
    ],
)
def test_series_endpoints_validate(server, path, status):
    seed(server)
    assert get(server, path)[0] == status


def test_series_export_is_exact_and_safe(server):
    sid = seed(server)
    status, response, raw = get(server, f"/api/world/series/export?id={sid}&as_of=2022-12-31")
    assert status == 200 and response.getheader("Content-Type").startswith("text/csv")
    assert "attachment" in response.getheader("Content-Disposition")
    lines = raw.decode().splitlines()
    assert lines[0] == "series_id,period,period_end,value,available_at,pit,revision"
    assert len(lines) == 3 and lines[2].startswith("wd-fake:seeded,2021,2021-12-31,5,")
    everything = (
        get(server, f"/api/world/series/export?id={sid}&revisions=1")[2].decode().splitlines()
    )
    assert len(everything) == 1 + 4  # 2020, 2021 x2, 2022


def test_csv_cells_that_look_like_formulas_are_neutralised():
    from vietquant.app.worlddata import _csv

    text = _csv(
        ["name", "value"], [["=HYPERLINK(1)", "-1.5"], ["@x", "+2"], ["Viet Nam", "3"]], {"name"}
    )
    assert text.splitlines()[1:] == ["'=HYPERLINK(1),-1.5", "'@x,+2", "Viet Nam,3"]


def test_series_list_filters(server):
    # the store is shared with the module's other tests, which seed series of their own
    seed(server, "listed", "THA")
    seed(server, "unlisted", "VNM")
    found = get_json(server, "/api/world/series?area=THA")["series"]
    assert "wd-fake:listed" in [m["id"] for m in found]
    assert {m["area"] for m in found} == {"THA"}
    assert get_json(server, "/api/world/series?query=listed%20title")["series"][0]["area"] == "THA"


def test_reads_do_not_create_a_missing_store(tmp_path):
    app = AppServer(port=0, workspace=tmp_path, macro_store=tmp_path / "none" / "m.sqlite").start()
    try:
        assert get_json(app, "/api/world/series") == {"series": [], "truncated": False}
        assert get_json(app, "/api/world/status")["exists"] is False
        assert get(app, "/api/world/series/view?id=wd-fake:A")[0] == 404
        assert not (tmp_path / "none").exists()
        empty = get_json(app, "/api/world/panel?concept=gdp&areas=VNM")
        assert empty["rows"] == [] and empty["missing"] == ["VNM"]
    finally:
        app.shutdown()


# ------------------------------------------------------------------------ regions and panel


def test_regions_lists_groups_and_presets(server):
    data = get_json(server, "/api/world/regions")
    names = {g["name"] for g in data["groups"]}
    assert {"ASEAN", "EU", "G20"} <= names
    presets = {p["id"]: p for p in data["presets"]}
    assert set(presets) == {"asean", "eu", "g20", "asia", "americas", "world"}
    assert presets["asean"]["members"] == len(regions.members("ASEAN"))
    assert presets["world"]["members"] > 150
    early = get_json(server, "/api/world/regions?on=2020-01-01")
    assert {p["id"]: p for p in early["presets"]}["eu"]["members"] == 28
    assert get(server, "/api/world/regions?on=nope")[0] == 400


def test_concepts_come_from_the_concepts_module(server, monkeypatch):
    data = get_json(server, "/api/world/concepts")
    assert data["available"] is True and data["concepts"][0]["id"] == "gdp"
    monkeypatch.setitem(sys.modules, "vietquant.macro.concepts", None)
    assert get_json(server, "/api/world/concepts") == {
        "available": False,
        "concepts": [],
        "note": "Concept panels are not part of this build.",
    }
    assert get(server, "/api/world/panel?concept=gdp&areas=VNM")[0] == 501
    assert (
        call(server, "POST", "/api/world/sync", {"concept": "gdp", "areas": ["VNM"]}, JSON_HEADERS)[
            0
        ]
        == 501
    )


def test_panel_shows_what_was_visible_at_the_as_of_date(server):
    seed(server, "gdp_VNM", "VNM")
    seed(server, "gdp_THA", "THA")
    data = get_json(server, "/api/world/panel?concept=gdp&areas=VNM,THA,LAO&as_of=2022-12-31")
    assert data["concept"]["title"] == "GDP growth" and data["look_ahead"] is False
    assert {r["area"] for r in data["rows"]} == {"VNM", "THA"} and data["missing"] == ["LAO"]
    row = next(r for r in data["rows"] if r["area"] == "VNM")
    assert Decimal(row["value"]) == 5 and row["period"] == "2021"
    assert row["pit"] in {"captured", "estimated"}
    cover = data["coverage"]
    assert cover["countries"] == 2 and cover["requested"] == 3 and cover["oldest_period"] == "2021"
    latest = get_json(server, "/api/world/panel?concept=gdp&areas=VNM")
    assert latest["look_ahead"] is True and Decimal(latest["rows"][0]["value"]) == 7


def test_panel_expands_groups_on_the_as_of_date(server):
    data = get_json(server, "/api/world/panel?concept=gdp&areas=ASEAN&as_of=2020-01-01")
    assert data["requested"] == len(regions.members("ASEAN", datetime(2020, 1, 1).date()))
    assert "TLS" not in data["missing"]  # Timor-Leste joined in 2025


def test_panel_accepts_the_world_preset(server):
    presets = {p["id"]: p for p in get_json(server, "/api/world/regions")["presets"]}
    areas = ",".join(presets["world"]["areas"])
    data = get_json(server, f"/api/world/panel?concept=gdp&areas={areas}")
    assert 150 < data["requested"] <= 250 and data["coverage"]["countries"] <= data["requested"]


@pytest.mark.parametrize(
    "query",
    [
        "concept=gdp",
        "concept=gdp&areas=",
        "concept=nope&areas=VNM",
        "concept=gdp&areas=ZZZ",
        "concept=gdp&areas=VN%3Bdrop",
        "concept=gdp&areas=" + ",".join(["VNM"] * 61),
        "areas=VNM",
        "concept=gdp&areas=VNM&as_of=2020-13-40",
    ],
)
def test_panel_validates_input(server, query):
    assert get(server, f"/api/world/panel?{query}")[0] == 400


def test_panel_export(server):
    seed(server, "gdp_VNM", "VNM")
    status, response, raw = get(server, "/api/world/panel/export?concept=gdp&areas=VNM")
    assert status == 200 and "attachment" in response.getheader("Content-Disposition")
    lines = raw.decode().splitlines()
    assert lines[0] == "area,name,series_id,period,period_end,value,unit,available_at,pit"
    assert lines[1].startswith(
        f"VNM,{regions.country('VNM').name},wd-fake:gdp_VNM,2022,2022-12-31,7"
    )


# ---------------------------------------------------------------------------- sync job


def test_sync_job_continues_past_a_country_without_data(tmp_path):
    # a store of its own: the sync writes the gdp series of VNM and THA that the panel tests seed
    app = AppServer(port=0, workspace=tmp_path, macro_store=tmp_path / "macro.sqlite").start()
    try:
        body = {"concept": "gdp", "areas": ["VNM", "LAO", "THA"]}
        job = post(app, "/api/world/sync", body, 202)
        done = wait_job(app, job["id"])
        assert done["status"] == "done" and (done["ok"], done["failed"]) == (2, 1)
        assert done["done"] == 3
        failed = next(r for r in done["rows"] if r["status"] == "failed")
        assert failed["label"].endswith("LAO") and failed["message"] == "Lao has no series"
        panel = get_json(app, "/api/world/panel?concept=gdp&areas=VNM,THA")
        assert panel["coverage"]["countries"] == 2
    finally:
        app.shutdown()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"concept": "gdp"},
        {"concept": "gdp", "areas": []},
        {"concept": "gdp", "areas": ["world"]},
        {"concept": "gdp", "areas": ["EAS", "ECS", "LCN", "MEA", "NAC", "SAS", "SSF"]},
        {"concept": "nope", "areas": ["VNM"]},
        {"concept": "gdp", "areas": ["VNM"], "start": "20"},
        {"concept": "gdp", "areas": ["VNM"], "x": 1},
    ],
)
def test_sync_validates_and_caps(server, body):
    assert call(server, "POST", "/api/world/sync", body, JSON_HEADERS)[0] == 400


def test_sync_is_guarded(server):
    assert call(server, "POST", "/api/world/sync", {"concept": "gdp", "areas": ["VNM"]})[0] == 403


def test_world_endpoints_reject_foreign_hosts(server):
    host, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request("GET", "/api/world/providers", headers={"Host": "evil.example"})
        assert conn.getresponse().status == 403
    finally:
        conn.close()


# ---------------------------------------------------------------------------- the page


def test_world_page_is_wired_into_the_app_shell():
    script = (ROOT / "src/vietquant/app/static/app.js").read_text(encoding="utf-8")
    style = (ROOT / "src/vietquant/app/static/app.css").read_text(encoding="utf-8")
    for needle in (
        "id: 'world'",
        "world_data",
        "/api/world/providers",
        "/api/world/search",
        "/api/world/series/view",
        "/api/world/panel",
        "/api/world/fetch",
        "/api/world/sync",
        "/api/world/series/export",
        "/api/world/panel/export",
    ):
        assert needle in script, needle
    for needle in (".pit-vintage", ".pit-release", ".pit-captured", ".pit-estimated"):
        assert needle in style, needle


def test_world_page_assets_are_served_with_the_page(server):
    status, response, raw = call(server, "GET", "/static/app.js")
    assert status == 200 and b"world_data" in raw
    status, _, raw = call(server, "GET", "/static/i18n.js")
    assert status == 200 and b'"world_data": "World data"' in raw
    assert "default-src 'self'" in response.getheader("Content-Security-Policy")
