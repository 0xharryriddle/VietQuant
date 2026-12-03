"""The data catalog: derived from the registries, honest about terms."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

import vietquant.adapters as adapters
import vietquant.macro.provider as macro_provider
from vietquant.adapters import ProviderInfo, list_providers
from vietquant.cli.main import main
from vietquant.data import catalog
from vietquant.macro.provider import list_macro_providers


@pytest.fixture(scope="module", autouse=True)
def shipped_providers_only():
    # other test modules register fake providers with made-up terms for the whole session
    with (
        patch.dict(adapters._CUSTOM, clear=True),
        patch.dict(macro_provider._CUSTOM, clear=True),
    ):
        yield


@pytest.fixture(scope="module")
def entries(shipped_providers_only) -> list[catalog.CatalogEntry]:
    return catalog.build_catalog()


def test_every_adapter_and_macro_provider_has_an_entry(entries) -> None:
    keys = {e.key for e in entries}
    for name in list_providers():
        assert f"adapter:{name}" in keys
    for name in list_macro_providers():
        assert f"macro:{name}" in keys
    for name in ("ssi", "dnse", "csv"):
        assert f"studio:{name}" in keys


def test_new_registry_entries_appear_without_editing_the_catalog(monkeypatch) -> None:
    class Demo:
        info = ProviderInfo(
            name="zz-demo",
            title="Demo feed",
            markets=("us.equity",),
            data=True,
            streaming=False,
            trading=False,
            paper_trading=False,
            requires_key=True,
            free_tier="none",
            terms_url="https://example.invalid/terms",
            docs_url="https://example.invalid/docs",
            env=("DEMO_KEY",),
        )

    monkeypatch.setitem(adapters._CUSTOM, "zz-demo", Demo)
    found = catalog.find_entries(catalog.build_catalog(), source="adapter:zz-demo")
    assert found[0].auth == "env:DEMO_KEY"
    assert found[0].redistribution == "check terms"
    assert found[0].verification == "fixture-tested"


def test_every_entry_has_the_required_fields_in_the_vocabulary(entries) -> None:
    assert len({e.key for e in entries}) == len(entries)
    for e in entries:
        d = e.to_dict()
        assert set(catalog.REQUIRED_FIELDS) <= set(d), e.key
        assert d["kind"] in catalog.KINDS
        assert d["redistribution"] in catalog.REDISTRIBUTION
        assert d["point_in_time"] in catalog.POINT_IN_TIME
        assert d["verification"] in ("live-checked", "fixture-tested")
        assert d["registry"] in catalog.REGISTRIES
        assert d["title"].strip() and d["licence"].strip() and d["latency"].strip()
        assert d["point_in_time_note"].strip() and d["verification_detail"].strip()
        if e.registry in ("adapter", "macro"):
            assert e.terms_url.startswith("https://"), e.key
        assert e.auth == "none" or e.auth_env, e.key


def test_all_kinds_are_represented(entries) -> None:
    assert {e.kind for e in entries} == set(catalog.KINDS)


def test_redistribution_is_check_terms_unless_a_page_was_read(entries) -> None:
    for e in entries:
        if e.redistribution == "check terms":
            assert not e.redistribution_basis and not e.terms_read
        else:
            assert (
                e.redistribution_basis
                and e.terms_read
                and e.redistribution_url.startswith("https://")
            )
    allowed = {e.key for e in entries if e.redistribution == "allowed"}
    assert allowed == {"macro:abs", "macro:bls", "macro:sec", "macro:treasury"}
    # licensed vendors and commercial feeds are never assumed redistributable
    by_key = {e.key: e for e in entries}
    for key in ("adapter:ssi", "adapter:dnse", "adapter:vnstock", "adapter:finnhub", "macro:fred"):
        assert by_key[key].redistribution == "check terms"


def test_auth_verification_and_point_in_time_come_from_the_registry(entries) -> None:
    by_key = {e.key: e for e in entries}
    assert by_key["adapter:alpaca"].auth == "env:ALPACA_API_KEY_ID+ALPACA_API_SECRET_KEY"
    assert by_key["adapter:binance"].auth == "none"
    assert by_key["adapter:binance"].verification == "live-checked"
    assert by_key["macro:bls"].auth == "optional env:BLS_API_KEY"
    assert by_key["adapter:ssi"].verification == "fixture-tested"
    # a record that reports a failed live check is not shown as verified
    assert by_key["adapter:stooq"].verification == "fixture-tested"
    assert by_key["macro:sec"].point_in_time == "release"
    assert by_key["macro:fred"].point_in_time == "vintage"
    assert by_key["adapter:fred"].point_in_time == "vintage"
    assert by_key["macro:bls"].point_in_time == "captured"
    assert by_key["macro:sec"].kind == "filings"
    assert by_key["adapter:ssi-vn"].kind == "flows"


def test_json_is_deterministic_and_complete(entries) -> None:
    first, second = catalog.catalog_json(entries), catalog.catalog_json(catalog.build_catalog())
    assert first == second
    doc = json.loads(first)
    assert doc["schema"] == catalog.SCHEMA and doc["count"] == len(entries)
    assert all(set(catalog.REQUIRED_FIELDS) == set(row) for row in doc["entries"])


def test_find_entries_filters_and_rejects_unknown(entries) -> None:
    assert [e.key for e in catalog.find_entries(entries, source="BLS")] == ["macro:bls"]
    both = catalog.find_entries(entries, source="fred")
    assert {e.key for e in both} == {"adapter:fred", "macro:fred"}
    assert {e.kind for e in catalog.find_entries(entries, kind="news")} == {"news"}
    with pytest.raises(catalog.CatalogError, match="no catalog entry named 'nope'"):
        catalog.find_entries(entries, source="nope")
    with pytest.raises(catalog.CatalogError, match="kind"):
        catalog.find_entries(entries, kind="weather")


def test_cli_catalog_table_json_and_detail(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "catalog"]) == 0
    out = capsys.readouterr().out
    assert "adapter:binance" in out and "macro:bls" in out and "check terms" in out
    assert main(["data", "catalog", "--json", "--kind", "filings"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert {e["name"] for e in doc["entries"]} == {"sec", "edinet", "esef"}
    assert main(["data", "catalog", "--source", "macro:bls"]) == 0
    detail = capsys.readouterr().out
    assert "redistribution" in detail and "public domain" in detail
    assert main(["data", "catalog", "--source", "nope"]) == 2
    assert "no catalog entry named 'nope'" in capsys.readouterr().err
