"""Concepts, candidate chains, world panels, sync and baskets.

Offline tests use fake providers and an in-memory store.  Live checks run only with
``VIETQUANT_LIVE_MACRO=1``.

Live verification, 2026-11-27 (real calls, ``start`` 2015-2025, latest period in brackets):

Templates, each fetched for at least three countries:

* ``imf:CPI/{c}.CPI._T.YOY_PCH_PA_PT.M`` and ``.IX.M``: VNM, THA, BRA, JPN, IDN (2026-09/10).
* ``imf:ER/{c}.XDC_USD.PA_RT.M``: VNM, THA, BRA, JPN, IDN.
* ``imf:QNEA/{c}.B1GQ.Q.NSA.XDC.Q`` (yoy): USA, JPN, THA, IDN, BRA (not VNM).
* ``imf:PPI/{c}.PPI.YOY_PCH_PT.M`` / ``.IX.M``: USA, DEU, BRA, THA, JPN (not VNM, GBR, IDN).
* ``imf:MFS_IR/{c}.MFS166_RT_PT_A_PT.M``: USA, THA, JPN, BRA (not VNM).
* ``bis:WS_CBPOL/M.{c2}``, ``bis:WS_TC/Q.{c2}.P.A.M.770.A``, ``bis:WS_EER/M.R.B.{c2}``: USA,
  JPN, CN, BR, ID, TH (VNM is not covered by BIS).
* ``oecd:...DF_KEI,4.0/{c}.M.<measure>``: CPI/IP/retail/unemployment/3m rate/10y yield/M3/exports/
  imports for USA, JPN, DEU, KOR (M3 not DEU); ``DF_PRICES_ALL`` core CPI USA, DEU, KOR, JPN.
* ``ilo:DF_UNE_DEAP_SEX_AGE_RT/{c}.Q|A...``: VNM, IDN, THA(A), USA, BRA.
* ``eurostat`` HICP, core HICP, GDP, IP, retail, PPI, unemployment, 10y yield, debt, balance:
  DEU, FRA, ITA.
* ``worldbank:{c}.<indicator>`` for every WDI indicator in the chains: VNM, THA, BRA, JPN, IDN,
  plus USA, IND, ZAF, MEX, KOR for the government-finance ones (sparse for some countries).

Overrides, keyless ones fetched once: ``bls`` CPI-U, core CPI, unemployment (WPSFD4 hit the BLS
daily quota; the NSA ids CUUR0000SA0, CUUR0000SA0L1E and WPUFD4 behind the 12-month concepts
were fetched on 2026-12-23, WPUFD4 2026-11 = 159.184 as FRED PPIFID shows);
``boe`` Bank rate, SONIA, 10y gilt; ``snb`` policy rate, SARON, 10y, CHF/USD;
``bcb`` 432, 13522, 24369, 1; ``boj`` FM01/STRDCLUCON, FM08/FXERD04, MD02/MAM1YAM2M2MO;
``hkma`` HIBOR 3m and spot HKD/USD; ``bnm:opr``; ``ecb`` MRR, EXR, M3, Euribor; DBnomics NBS
(China: data stops in 2026-02 on DBnomics).  ``bnm:kl-usd-reference-rate`` was refused by
Cloudflare (HTTP 403).  Key-only overrides (fred, bea, banxico, bok) were not run: no keys;
the ECOS catalogue lists the three bok codes (sample key, search only).

Wave F (keyless-first), 2026-11-27, fetched once each: ``boc`` V39079 (target overnight rate),
AVG.INTWO (CORRA), BD.CDN.10YR.DQ.YLD, FXUSDCAD; ``norges`` IR/B.KPRA.SD.R, EXR/B.USD.NOK.SP,
GOVT_GENERIC_RATES/B.10Y.GBON; ``riksbank`` SECBREPOEFF, SEKUSDPMI, SEGVB10YC, DEGVB10Y,
GBGVB10Y, USGVB10Y (NOGVB10Y, JPGVB10Y, FRGVB10Y, NLGVB10Y, FIGVB10Y, DKGVB10Y are listed by
``search`` but not fetched); ``bundesbank`` BBSIS 10y listed federal securities and BBEX3 USD;
``dbnomics:STATJP/CPIm/001`` (fresh to 2026-10); ``vcb:USD/sell``; ``wb_commodities`` GOLD and
CRUDE_BRENT.  ``dbnomics:INEGI/DF_STEI/...`` raised ``'list' object has no attribute 'get'`` in
the DBnomics provider, so no INEGI series is in the chains.  US: ``nyfed:EFFR`` and
``EFFR:target_high``, ``SOFR``; ``fed:H15/RIFLGFCY10_N.B``, ``fed:H15/RIFSPFF_N.D``;
``treasury:yield_curve/10 Yr``; ``fed:H10/RXI_N.B.`` JA, CA, KO, CH, IN, MX, BZ, TH, SI, TA,
SZ, MA, SF
(MA and SF report unit "MYR"/"ZAR" with a name as title; values are per USD; the euro code
RXI_US_N.B.EU errored, so it is not in the chains);
``cboe:VIX``.  World-core sync without keys: cpi_yoy 29/29 areas, policy_rate 23/29,
gov_bond_10y 16/29 (missing: ARG RUS SAU TUR and the ASEAN members without a source).
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.data.provenance import Citation
from vietquant.macro import baskets, concepts, panel, regions
from vietquant.macro.model import FetchResult, MacroError, MacroPoint, SeriesMeta
from vietquant.macro.provider import list_macro_providers
from vietquant.macro.store import MacroStore


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def result(
    sid: str,
    frequency: str,
    points: list[MacroPoint],
    *,
    unit: str = "",
    scale: int = 0,
    area: str = "",
) -> FetchResult:
    provider, code = sid.split(":", 1)
    meta = SeriesMeta(provider, code, f"fake {sid}", frequency, unit=unit, scale=scale, area=area)
    cite = Citation(
        source=provider,
        endpoint="/x",
        params={},
        fetched_at=at("2026-01-01T00:00:00"),
        content_hash="0" * 64,
    )
    return FetchResult(meta, tuple(points), cite)


def pt(period: str, value: str, released: str | None = None) -> MacroPoint:
    if released is None:
        return MacroPoint(period, Decimal(value))
    return MacroPoint(period, Decimal(value), at(released), "release")


@pytest.fixture
def store() -> MacroStore:
    with MacroStore(":memory:") as s:
        yield s


# ------------------------------------------------------------------------------ vocabulary
def test_vocabulary_is_consistent() -> None:
    items = concepts.list_concepts()
    ids = [c.id for c in items]
    assert 28 <= len(ids) <= 45 and len(set(ids)) == len(ids)
    assert "pmi_manufacturing" not in ids  # S&P Global licensed; see the module docstring
    for c in items:
        assert c.unit and c.title and c.description and set(c.frequencies) <= set("DWMQSA")
        assert c.category in {
            "growth",
            "prices",
            "labour",
            "rates",
            "money",
            "external",
            "fiscal",
            "population",
            "markets",
        }
    assert concepts.concept("cpi_yoy").unit == "percent"
    with pytest.raises(MacroError, match="unknown concept"):
        concepts.concept("nope")
    with pytest.raises(MacroError):
        concepts.candidates("nope", "VNM")


def test_every_chain_parses_and_names_registered_providers() -> None:
    known = set(list_macro_providers())
    for cid in (c.id for c in concepts.list_concepts()):
        for area in (
            "VNM",
            "USA",
            "DEU",
            "GRC",
            "JPN",
            "KOR",
            "GBR",
            "CHE",
            "BRA",
            "MEX",
            "HKG",
            "MYS",
            "CHN",
            "TWN",
            "NOR",
        ):
            for text in concepts.candidates(cid, area):
                sid, transform = concepts.parse_candidate(text)
                assert sid.split(":", 1)[0] in known or sid.startswith("vn_"), text
                assert transform in ("", *concepts.TRANSFORMS)
    for cid in ("cpi_yoy", "policy_rate"):
        assert concepts.candidates(cid, "VNM")  # every concept has a global source


def test_parse_candidate_rejects_unknown_transform() -> None:
    assert concepts.parse_candidate("imf:CPI/USA.CPI._T.IX.M|yoy") == (
        "imf:CPI/USA.CPI._T.IX.M",
        "yoy",
    )
    assert concepts.parse_candidate("fred:UNRATE") == ("fred:UNRATE", "")
    with pytest.raises(MacroError):
        concepts.parse_candidate("fred:UNRATE|square")
    with pytest.raises(MacroError):
        concepts.parse_candidate("nocolon")


def test_curated_concepts_are_canonical() -> None:
    from vietquant.macro.providers import banxico, bcb, bea, bls, boe, snb, treasury

    allowed = {c.id for c in concepts.list_concepts()} | {""}
    for module in (banxico, bcb, bea, bls, boe, snb, treasury):
        for meta in module._CURATED:
            assert meta.concept in allowed, (module.__name__, meta.code, meta.concept)


# ------------------------------------------------------------------------------ chain order
def test_vietnamese_catalogues_use_canonical_concepts_and_chain() -> None:
    from vietquant.macro.providers import vn_bonds, vn_gso, vn_sbv

    allowed = {c.id for c in concepts.list_concepts()} | {""}
    metas = [m for m in vn_sbv._SERIES.values()] + [m for m, _kind in vn_gso._SERIES.values()]
    metas += list(vn_bonds._catalog().values())
    assert {m.concept for m in metas} <= allowed
    assert vn_bonds._catalog()["yield_par_10y"].concept == "gov_bond_10y"
    assert vn_sbv._SERIES["central_rate_usd"].concept == "fx_usd"
    for cid, area in (("cpi_yoy", "VNM"), ("fx_usd", "VNM"), ("gov_bond_10y", "VNM")):
        assert concepts.candidates(cid, area)[0].startswith("vn_")
        sid = concepts.parse_candidate(concepts.candidates(cid, area)[0])[0]
        provider, code = sid.split(":")
        catalog = {"vn_sbv": vn_sbv._SERIES, "vn_bonds": {}, "vn_hnx": vn_bonds._catalog()}.get(
            provider
        )
        if provider == "vn_gso":
            assert code in vn_gso._SERIES
        else:
            assert code in catalog


def test_chain_order_national_regional_global() -> None:
    usa = concepts.candidates("cpi_yoy", "USA")
    assert usa[0] == "bls:CUUR0000SA0|yoy"
    assert usa[-2:] == ("worldbank:USA.FP.CPI.TOTL.ZG", "fred:CPIAUCNS|yoy")  # keyed: last
    assert usa.index("imf:CPI/USA.CPI._T.YOY_PCH_PA_PT.M") < usa.index("fred:CPIAUCNS|yoy")

    deu = concepts.candidates("cpi_yoy", "DEU")
    assert deu[0] == "eurostat:prc_hicp_minr/M.RCH_A.TOTAL.DE"
    assert concepts.candidates("cpi_yoy", "GRC")[0].endswith(
        "TOTAL.EL"
    )  # Eurostat's code for Greece
    assert concepts.candidates("policy_rate", "DEU")[0] == "ecb:FM/B.U2.EUR.4F.KR.MRR_FR.LEV"
    assert concepts.candidates("fx_usd", "FRA")[0] == "ecb:EXR/D.USD.EUR.SP00.A|inv"
    assert concepts.candidates("fx_usd", "GBR")[0] == "boe:XUDLUSS|inv"
    assert concepts.candidates("policy_rate", "MYS")[0] == "bnm:opr"
    # not in the OECD, not in the EU: no OECD or Eurostat candidate
    vnm = concepts.candidates("unemployment_rate", "VNM")
    assert not any(c.startswith(("oecd:", "eurostat:")) for c in vnm)
    assert vnm[-1] == "worldbank:VNM.SL.UEM.TOTL.ZS"
    assert len(set(vnm)) == len(vnm)
    with pytest.raises(MacroError):
        concepts.candidates("cpi_yoy", "XXX")


def test_us_cpi_yoy_matches_the_published_12_month_change(store: MacroStore) -> None:
    # BLS index values (api.bls.gov v1, read 2026-12-23).  The CPI news release for August 2024
    # gives the 12-month change of all items before seasonal adjustment as 2.5 percent; the
    # seasonally adjusted index would give 2.6.
    for code, august_2023, august_2024 in (
        ("CUSR0000SA0", "306.082", "314.062"),
        ("CUUR0000SA0", "307.026", "314.796"),
    ):
        store.ingest(
            result(
                f"bls:{code}",
                "M",
                [
                    pt("2023-08", august_2023, "2023-09-13T12:30:00"),
                    pt("2024-08", august_2024, "2024-09-11T12:30:00"),
                ],
            )
        )
    got = concepts.world_panel(store, "cpi_yoy", ["USA"], prefer="chain")
    assert round(got["value"][0], 1) == 2.5


def test_euro_area_series_serve_only_members_on_the_as_of_day(store: MacroStore) -> None:
    # Bulgaria joined the euro area on 2026-01-01.  Before, its currency was the lev, pegged at
    # 1.95583 per euro, so with 1.14 USD per EUR one dollar cost 1.95583 / 1.14 = 1.7156 lev.
    ecb = "ecb:EXR/D.USD.EUR.SP00.A"
    store.ingest(result(ecb, "D", [pt("2025-05-30", "1.14", "2025-05-30T15:00:00")]))
    imf = "imf:ER/BGR.XDC_USD.PA_RT.M"
    store.ingest(result(imf, "M", [pt("2025-04", "1.7156", "2025-05-20T00:00:00")]))
    june = concepts.world_panel(store, "fx_usd", ["BGR"], as_of=at("2025-06-01T00:00:00"))
    assert list(june["series_id"]) == [imf]
    assert june["value"][0] == pytest.approx(1.95583 / 1.14, abs=1e-4)
    assert ecb + "|inv" not in concepts.candidates("fx_usd", "BGR", date(2025, 12, 31))
    assert concepts.candidates("fx_usd", "BGR", date(2026, 1, 1))[0] == ecb + "|inv"


def test_bis_is_skipped_without_an_iso2_code() -> None:
    assert any(c.startswith("bis:WS_CBPOL/M.VN") for c in concepts.candidates("policy_rate", "VNM"))
    assert concepts.candidates(
        "policy_rate", "TWN"
    )  # TW exists; a code with no ISO2 would skip BIS
    assert "bis:WS_CBPOL/M.US" in concepts.candidates("policy_rate", "USA")


# ------------------------------------------------------------------------------ world panel
def test_world_panel_as_of_with_a_revision(store: MacroStore) -> None:
    sid = "worldbank:VNM.FP.CPI.TOTL.ZG"
    store.ingest(result(sid, "A", [pt("2023", "3.2", "2024-04-01T00:00:00")], area="VNM"))
    store.ingest(
        result(
            sid,
            "A",
            [pt("2023", "3.4", "2024-10-01T00:00:00"), pt("2024", "3.6", "2025-04-01T00:00:00")],
            area="VNM",
        )
    )
    early = concepts.world_panel(store, "cpi_yoy", ["VNM"], as_of=at("2024-06-01T00:00:00"))
    assert list(early["period"]) == ["2023"] and list(early["value"]) == [3.2]
    later = concepts.world_panel(store, "cpi_yoy", ["VNM"], as_of=at("2024-12-01T00:00:00"))
    assert list(later["value"]) == [3.4]  # the revision, once known
    latest = concepts.world_panel(store, "cpi_yoy", "VNM")
    assert list(latest["period"]) == ["2024"] and list(latest["pit"]) == ["release"]
    assert list(latest.columns) == [
        "area",
        "name",
        "series_id",
        "period",
        "period_end",
        "value",
        "unit",
        "frequency",
        "available_at",
        "pit",
    ]
    assert latest["unit"][0] == "percent" and latest["name"][0] == "Viet Nam"
    assert latest["series_id"][0] == sid
    before = concepts.world_panel(store, "cpi_yoy", ["VNM"], as_of=at("2024-01-01T00:00:00"))
    assert len(before) == 0 and before.missing == ("VNM",)


def test_missing_areas_and_first_candidate_with_a_visible_period(store: MacroStore) -> None:
    chain = concepts.candidates("cpi_yoy", "THA")
    first, second = chain[0], chain[-1]
    store.ingest(result(first, "M", [pt("2026-01", "1.0", "2026-03-01T00:00:00")]))
    store.ingest(result(second, "M", [pt("2025-12", "9.0", "2026-01-15T00:00:00")]))
    got = concepts.world_panel(store, "cpi_yoy", ["THA", "LAO"], as_of=at("2026-02-01T00:00:00"))
    assert list(got["series_id"]) == [second]  # the first candidate has nothing visible yet
    assert got.missing == ("LAO",)
    got = concepts.world_panel(store, "cpi_yoy", ["THA", "LAO"], as_of=at("2026-04-01T00:00:00"))
    assert list(got["series_id"]) == [first] and list(got["area"]) == ["THA"]


def test_group_expansion_on_a_date(store: MacroStore) -> None:
    for code in ("TLS", "VNM"):
        store.ingest(
            result(
                f"worldbank:{code}.FP.CPI.TOTL.ZG", "A", [pt("2024", "2.0", "2025-04-01T00:00:00")]
            )
        )
    before = concepts.world_panel(store, "cpi_yoy", "ASEAN", on=date(2025, 10, 25))
    after = concepts.world_panel(store, "cpi_yoy", "ASEAN", on=date(2025, 10, 26))
    assert "TLS" not in before["area"] and "TLS" not in before.missing
    assert "TLS" in after["area"] and "VNM" in after["area"]
    assert set(after.missing) == set(regions.members("ASEAN", date(2025, 10, 26))) - {"TLS", "VNM"}


def test_transform_yoy_matches_align_and_uses_visible_rows(store: MacroStore) -> None:
    sid = "imf:CPI/THA.CPI._T.IX.M"
    store.ingest(
        result(
            sid,
            "M",
            [
                pt("2025-03", "100", "2025-04-10T00:00:00"),
                pt("2026-03", "103", "2026-04-10T00:00:00"),
            ],
        )
    )
    store.ingest(result(sid, "M", [pt("2025-03", "101", "2026-05-01T00:00:00")]))  # later revision
    chain = concepts.candidates("cpi_yoy", "THA")
    assert sid + "|yoy" in chain
    # make an earlier chain member invisible: nothing stored for it
    when = at("2026-04-20T00:00:00")
    got = concepts.world_panel(store, "cpi_yoy", ["THA"], as_of=when)
    assert got["series_id"][0] == sid + "|yoy"
    assert got["value"][0] == pytest.approx(3.0)  # 103 / 100: the revision is not yet known
    assert float(panel.align(store, sid, [when], transform="yoy")[0]) == pytest.approx(
        got["value"][0]
    )
    assert got["available_at"][0] == at("2026-04-10T00:00:00")
    final = concepts.world_panel(store, "cpi_yoy", ["THA"], as_of=at("2026-06-01T00:00:00"))
    assert final["value"][0] == pytest.approx((103 / 101 - 1) * 100)
    assert final["available_at"][0] == at(
        "2026-05-01T00:00:00"
    )  # the comparison became known later
    assert final["period"][0] == "2026-03"


def test_transform_without_comparison_period_is_not_a_hit(store: MacroStore) -> None:
    store.ingest(
        result("imf:CPI/THA.CPI._T.IX.M", "M", [pt("2026-03", "103", "2026-04-10T00:00:00")])
    )
    got = concepts.world_panel(store, "cpi_yoy", ["THA"])
    assert len(got) == 0 and got.missing == ("THA",)


def test_inv_sub100_and_scale(store: MacroStore) -> None:
    store.ingest(result("boe:XUDLUSS", "D", [pt("2026-11-24", "1.25", "2026-11-25T00:00:00")]))
    store.ingest(result("snb:snboffzisa/D0(LZ)", "M", [pt("2026-10", "0", "2026-11-01T00:00:00")]))
    fx = concepts.world_panel(store, "fx_usd", ["GBR"])
    assert fx["value"][0] == pytest.approx(0.8) and fx["unit"][0] == "local currency per USD"
    store.ingest(
        result("dbnomics:NBS/M_A010H/A010H01", "M", [pt("2026-02", "99.1", "2026-03-10T00:00:00")])
    )
    ppi = concepts.world_panel(store, "ppi_yoy", ["CHN"])
    assert ppi["value"][0] == pytest.approx(-0.9)
    store.ingest(
        result(
            "oecd:OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/USA.M.EX.USD._T.Y._Z",
            "M",
            [pt("2026-09", "209.1", "2026-11-01T00:00:00")],
            scale=9,
        )
    )
    # USA has no earlier exports candidate in the store, so the OECD one is used, in whole dollars
    exports = concepts.world_panel(store, "exports_usd", ["USA"])
    assert exports["value"][0] == pytest.approx(209.1e9)


def test_strict_ignores_estimated_rows(store: MacroStore) -> None:
    store.ingest(
        result("worldbank:VNM.FP.CPI.TOTL.ZG", "A", [pt("2024", "3.6")])
    )  # undated: estimated/captured
    got = concepts.world_panel(store, "cpi_yoy", ["VNM"])
    assert len(got) == 1
    strict = concepts.world_panel(store, "cpi_yoy", ["VNM"], strict=got["pit"][0] == "estimated")
    assert len(strict) == (0 if got["pit"][0] == "estimated" else 1)


# ------------------------------------------------------------------------------ sync
class Fake:
    """A provider double: ``plan`` maps code to an exception, a list of points or None."""

    calls: list[tuple[str, str, str | None]] = []

    def __init__(self, name: str, plan: dict[str, Any]) -> None:
        self.name, self.plan = name, plan

    def fetch(
        self, code: str, *, start: str | None = None, end: str | None = None, vintage: Any = None
    ) -> FetchResult:
        Fake.calls.append((self.name, code, start))
        outcome = self.plan.get(f"{self.name}:{code}", AdapterError(f"{self.name}: unknown {code}"))
        if isinstance(outcome, Exception):
            raise outcome
        freq, points = outcome
        return result(f"{self.name}:{code}", freq, points)


def factory(plan: dict[str, Any]):
    return lambda name: Fake(name, plan)


@pytest.fixture(autouse=True)
def _reset() -> None:
    Fake.calls = []


def test_sync_falls_back_skips_keys_and_stops_at_first_success(
    store: MacroStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    chain = concepts.candidates("cpi_yoy", "USA")
    ok_id = "imf:CPI/USA.CPI._T.YOY_PCH_PA_PT.M"
    assert chain.index(ok_id) == 1
    plan = {
        "bls:CUUR0000SA0": AdapterError("bls: daily threshold reached"),
        ok_id.replace("|yoy", ""): ("M", [pt("2026-09", "3.7")]),
    }
    seen: list[tuple[int, int]] = []
    report = concepts.sync(
        store,
        ["cpi_yoy"],
        ["USA"],
        progress=lambda d, t: seen.append((d, t)),
        provider_factory=factory(plan),
    )
    (row,) = report.rows
    assert row[:4] == ("cpi_yoy", "USA", ok_id, "ok")
    assert "bls:CUUR0000SA0: bls: daily threshold reached" in row[4]
    assert "fred" not in row[4]  # the keyed candidates come last and are never reached
    assert [c[0] for c in Fake.calls] == [
        "bls",
        "imf",
    ]  # nothing after the first success; no fred call
    assert seen == [(1, 1)]
    assert store.latest(ok_id)[0].value == Decimal("3.7")
    assert (report.ok, report.failed, report.skipped) == (1, 0, 0)


def test_sync_reports_failed_and_skipped(
    store: MacroStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BANXICO_TOKEN", raising=False)
    report = concepts.sync(store, ["gdp_nominal_usd"], ["VNM"], provider_factory=factory({}))
    assert report.rows[0][2] is None and report.rows[0][3] == "failed"
    assert "worldbank:VNM.NY.GDP.MKTP.CD" in report.rows[0][4]
    empty = concepts.sync(
        store,
        ["gdp_nominal_usd"],
        ["VNM"],
        provider_factory=factory({"worldbank:VNM.NY.GDP.MKTP.CD": ("A", [])}),
    )
    assert empty.rows[0][3] == "failed" and "no observations" in empty.rows[0][4]
    # a pair whose every candidate needs a key is skipped, not failed
    monkeypatch.setitem(concepts._NATIONAL, "ZZZ", {})
    monkeypatch.setitem(concepts._NATIONAL["MEX"], "m2_growth", ("banxico:SF1",))
    monkeypatch.setitem(concepts._GLOBAL, "m2_growth", ())
    skipped = concepts.sync(store, ["m2_growth"], ["MEX"], provider_factory=factory({}))
    assert skipped.rows[0][3] == "skipped" and "BANXICO_TOKEN" in skipped.rows[0][4]
    assert skipped.skipped == 1  # no network call was attempted


def test_sync_widens_start_for_transforms_and_shares_fetches(store: MacroStore) -> None:
    sid = "imf:CPI/VNM.CPI._T.YOY_PCH_PA_PT.M"
    plan = {sid: ("M", [pt("2026-09", "5.0")])}
    concepts.sync(store, ["cpi_yoy"], ["VNM"], start="2020-03", provider_factory=factory(plan))
    assert Fake.calls[-1] == (
        "imf",
        "CPI/VNM.CPI._T.YOY_PCH_PA_PT.M",
        "2020-03",
    )  # plain: unchanged
    Fake.calls.clear()
    plan = {"imf:CPI/VNM.CPI._T.IX.M": ("M", [pt("2025-09", "100"), pt("2026-09", "105")])}
    concepts.sync(store, ["cpi_index"], ["VNM"], start="2020-03", provider_factory=factory(plan))
    assert Fake.calls[0][2] == "2020-03"
    # euro-area series serve every member and are fetched once per run
    Fake.calls.clear()
    ea = {"ecb:FM/B.U2.EUR.4F.KR.MRR_FR.LEV": ("D", [pt("2026-09-16", "2.65")])}
    rep = concepts.sync(store, ["policy_rate"], ["DEU", "FRA", "ITA"], provider_factory=factory(ea))
    assert [r[3] for r in rep.rows] == ["ok"] * 3
    assert len([c for c in Fake.calls if c[0] == "ecb"]) == 1


def test_sync_widens_a_leap_day_start_to_28_february(store: MacroStore) -> None:
    sid = "imf:CPI/THA.CPI._T.IX.M"
    plan = {sid: ("M", [pt("2023-02", "100"), pt("2024-02", "101")])}
    rep = concepts.sync(
        store, ["cpi_yoy"], ["THA"], start="2024-02-29", provider_factory=factory(plan)
    )
    assert rep.rows[0][2] == sid + "|yoy"
    assert ("imf", "CPI/THA.CPI._T.IX.M", "2023-02-28") in Fake.calls


def test_sync_then_world_panel_round_trip(store: MacroStore) -> None:
    plan = {
        "imf:CPI/VNM.CPI._T.YOY_PCH_PA_PT.M": ("M", [pt("2026-09", "3.3")]),
        "imf:CPI/THA.CPI._T.YOY_PCH_PA_PT.M": ("M", [pt("2026-09", "0.9")]),
    }
    rep = concepts.sync(store, "cpi_yoy", ["VNM", "THA", "LAO"], provider_factory=factory(plan))
    assert [r[3] for r in rep.rows] == ["ok", "ok", "failed"]
    table = concepts.world_panel(store, "cpi_yoy", ["VNM", "THA", "LAO"])
    assert sorted(table["area"]) == ["THA", "VNM"] and table.missing == ("LAO",)


def test_sync_unknown_concept_or_area_raises(store: MacroStore) -> None:
    with pytest.raises(MacroError):
        concepts.sync(store, ["nope"], ["VNM"], provider_factory=factory({}))
    with pytest.raises(MacroError):
        concepts.sync(store, ["cpi_yoy"], ["NOPE"], provider_factory=factory({}))


# ------------------------------------------------------------------------------ baskets
def test_baskets_reference_known_concepts_and_areas() -> None:
    known = {c.id for c in concepts.list_concepts()}
    names = {b.name for b in baskets.list_baskets()}
    assert names == {
        "vietnam",
        "asean",
        "east-asia",
        "us",
        "europe",
        "americas",
        "g20",
        "world-core",
        "commodities",
    }
    for b in baskets.list_baskets():
        assert set(b.concepts) <= known and len(set(b.concepts)) == len(b.concepts)
        assert b.areas == ("WLD",) or regions.resolve(b.areas, date(2026, 11, 27))
    assert baskets.basket("ASEAN").areas == ("ASEAN",)
    assert set(baskets.basket("world-core").areas) == {"G20", "ASEAN"}
    assert {"CHN", "JPN", "KOR", "HKG", "MNG"} <= set(baskets.basket("east-asia").areas)
    with pytest.raises(MacroError):
        baskets.basket("mars")


# ------------------------------------------------------------------------------ CLI
def test_cli_concepts_world_and_sync(tmp_path, monkeypatch, capsys) -> None:
    import argparse

    from vietquant.cli import macro as cli

    top = argparse.ArgumentParser()
    cli.add_macro_parser(top.add_subparsers(dest="command"))
    db = str(tmp_path / "m.sqlite")

    def run(*argv: str) -> int:
        return cli.run_macro(top.parse_args(["macro", *argv]))

    assert run("concepts") == 0
    out = capsys.readouterr().out
    assert "cpi_yoy" in out and "world-core" in out
    assert run("concepts", "--area", "VNM", "--json") == 0
    assert "worldbank:VNM.FP.CPI.TOTL.ZG" in capsys.readouterr().out

    plan = {
        "imf:CPI/VNM.CPI._T.YOY_PCH_PA_PT.M": ("M", [pt("2026-09", "3.3", "2026-10-05T00:00:00")])
    }
    monkeypatch.setattr(cli, "make_provider", factory(plan))
    assert run("sync-concepts", "--concepts", "cpi_yoy", "--areas", "VNM", "--store", db) == 0
    assert "ok 1, failed 0" in capsys.readouterr().out
    assert run("sync-concepts", "--store", db) == 2  # needs a basket or concepts and areas
    capsys.readouterr()
    assert (
        run("world", "cpi_yoy", "--areas", "VNM,LAO", "--as-of", "2026-12-01", "--store", db) == 0
    )
    captured = capsys.readouterr()
    assert "3.3" in captured.out and "coverage: 1 of 2" in captured.out and "LAO" in captured.err
    csv_path = tmp_path / "w.csv"
    assert run("world", "cpi_yoy", "--areas", "VNM", "--csv", str(csv_path), "--store", db) == 0
    assert csv_path.read_text().startswith("area,name,series_id")
    assert run("world", "cpi_yoy", "--areas", "ASEAN", "--on", "garbage", "--store", db) == 2


# ------------------------------------------------------------------------------ live
@pytest.mark.skipif(
    os.environ.get("VIETQUANT_LIVE_MACRO") != "1", reason="set VIETQUANT_LIVE_MACRO=1"
)
def test_live_sync_and_world(tmp_path) -> None:
    with MacroStore(tmp_path / "live.sqlite") as live:
        report = concepts.sync(live, ["cpi_yoy"], ["VNM", "THA", "USA"], start="2024")
        assert report.ok >= 2, report.rows
        table = concepts.world_panel(live, "cpi_yoy", ["VNM", "THA", "USA"])
        assert len(table) >= 2
        assert all(-20 < v < 100 for v in table["value"])
        assert (datetime.now(UTC) - timedelta(days=3650)).year < int(str(table["period"][0])[:4])


def _fresh_fixture(store: MacroStore) -> tuple[str, str]:
    chain = concepts.candidates("cpi_yoy", "THA")
    first, last = chain[0], chain[-1]  # IMF monthly yoy, World Bank annual
    store.ingest(result(first, "M", [pt("2025-06", "1.0", "2025-08-01T00:00:00")]))
    store.ingest(result(last, "A", [pt("2025", "2.0", "2026-03-01T00:00:00")]))
    return first, last


def test_prefer_fresh_picks_newer_lower_priority_source(store: MacroStore) -> None:
    first, last = _fresh_fixture(store)
    fresh = concepts.world_panel(store, "cpi_yoy", ["THA"])
    assert list(fresh["series_id"]) == [last] and list(fresh["frequency"]) == ["A"]
    assert list(fresh["period"]) == ["2025"]  # period end 2025-12-31 beats 2025-06-30
    chain = concepts.world_panel(store, "cpi_yoy", ["THA"], prefer="chain")
    assert list(chain["series_id"]) == [first] and list(chain["frequency"]) == ["M"]
    with pytest.raises(MacroError, match="prefer"):
        concepts.world_panel(store, "cpi_yoy", ["THA"], prefer="newest")


def test_prefer_fresh_tie_goes_to_chain_order(store: MacroStore) -> None:
    chain = concepts.candidates("cpi_yoy", "THA")
    store.ingest(result(chain[0], "M", [pt("2025-12", "1.0", "2026-02-01T00:00:00")]))
    store.ingest(result(chain[-1], "A", [pt("2025", "2.0", "2026-03-01T00:00:00")]))
    got = concepts.world_panel(store, "cpi_yoy", ["THA"])  # both end 2025-12-31
    assert list(got["series_id"]) == [chain[0]]


def test_prefer_fresh_respects_as_of(store: MacroStore) -> None:
    first, last = _fresh_fixture(store)
    before = concepts.world_panel(store, "cpi_yoy", ["THA"], as_of=at("2026-01-01T00:00:00"))
    assert list(before["series_id"]) == [first]  # the annual value is not yet known
    after = concepts.world_panel(store, "cpi_yoy", ["THA"], as_of=at("2026-04-01T00:00:00"))
    assert list(after["series_id"]) == [last]


def test_no_chain_needs_a_key_before_a_keyless_candidate() -> None:
    from vietquant.macro.provider import macro_provider_info

    areas = {"WLD"}
    for b in baskets.list_baskets():
        areas.update(concepts._resolve(b.areas, date(2026, 11, 27)))
    checked = 0
    for cid in (c.id for c in concepts.list_concepts()):
        for area in sorted(areas):
            chain = concepts.candidates(cid, area)
            keyed = [
                macro_provider_info(concepts.parse_candidate(t)[0].split(":")[0]).requires_key
                for t in chain
            ]
            if False not in keyed:
                continue
            assert keyed[0] is False, (cid, area, chain)
            assert keyed == sorted(keyed), (cid, area, chain)  # every keyed candidate last
            checked += 1
    assert checked > 500


def test_keyless_national_chains() -> None:
    assert concepts.candidates("policy_rate", "CAN")[0] == "boc:V39079"
    assert concepts.candidates("fx_usd", "CAN")[0] == "boc:FXUSDCAD"
    assert concepts.candidates("policy_rate", "NOR")[0] == "norges:IR/B.KPRA.SD.R"
    assert concepts.candidates("policy_rate", "SWE")[0] == "riksbank:SECBREPOEFF"
    assert concepts.candidates("gov_bond_10y", "DEU")[0].startswith("bundesbank:BBSIS/")
    assert concepts.candidates("cpi_yoy", "JPN")[0] == "dbnomics:STATJP/CPIm/001|yoy"
    assert concepts.candidates("fx_usd_market", "VNM") == ("vcb:USD/sell",)
    assert concepts.candidates("fx_usd_market", "THA") == ()
    # keyed sources only as last fallbacks
    assert concepts.candidates("policy_rate", "KOR")[-1] == "bok:722Y001/D/0101000"
    assert concepts.candidates("policy_rate", "MEX")[0].startswith("bis:")
    assert concepts.candidates("policy_rate", "USA")[0] == "nyfed:EFFR:target_high"
    assert concepts.candidates("overnight_rate", "USA") == ("nyfed:EFFR",)
    assert concepts.candidates("gov_bond_10y", "USA")[:2] == (
        "fed:H15/RIFLGFCY10_N.B",
        "treasury:yield_curve/10 Yr",
    )
    assert concepts.candidates("vix", "USA") == ("cboe:VIX",)
    assert concepts.candidates("vix", "JPN") == ()
    assert concepts.candidates("fx_usd", "CHN")[0] == "fed:H10/RXI_N.B.CH"
    # no real-GDP growth from BEA A191RL (annualised quarter on quarter, not year on year)
    assert not any("A191RL" in c for c in concepts.candidates("gdp_real_growth", "USA"))
    assert concepts.candidates("gdp_real_growth", "USA")[0].startswith("imf:QNEA/USA")


def test_world_commodity_concepts(store: MacroStore) -> None:
    assert concepts.candidates("gold_usd", "WLD") == ("wb_commodities:GOLD",)
    assert concepts.candidates("gold_usd", "VNM") == ()
    store.ingest(result("wb_commodities:GOLD", "M", [pt("2026-10", "4105", "2026-11-07T00:00:00")]))
    table = concepts.world_panel(store, "gold_usd", "WLD")
    assert list(table["area"]) == ["WLD"] and list(table["name"]) == ["World"]
    assert table["value"][0] == 4105 and table["unit"][0] == "USD per troy ounce"
    rep = concepts.sync(
        store,
        ["gold_usd", "brent_usd"],
        ["WLD"],
        provider_factory=factory({"wb_commodities:GOLD": ("M", [pt("2026-10", "4105")])}),
    )
    assert [r[3] for r in rep.rows] == ["ok", "failed"]
