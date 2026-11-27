"""``vietquant macro``: offline, through a fake registered provider."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.cli import macro
from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo, register_macro_provider
from vietquant.macro.store import MacroStore


class FakeProvider:
    info = MacroProviderInfo(
        "cli-fake", "Fake", "synthetic", ("WLD",), False, "free", "t", "d", "synthetic"
    )
    publication_lag = {"M": 20}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return [SeriesMeta("cli-fake", "ONE", f"{query} one", "M", area="VNM")][:limit]

    def fetch(self, code: str, *, start=None, end=None, vintage=None) -> FetchResult:
        if code == "BAD":
            raise AdapterError("provider says no")
        pts = tuple(
            MacroPoint(p, Decimal(i + 1))
            for i, p in enumerate(("2020-01", "2020-02"))
            if (start is None or p >= start) and (end is None or p <= end)
        )
        cite = Citation("cli-fake", f"/{code}", {}, datetime(2026, 1, 1, tzinfo=UTC), "0" * 64)
        return FetchResult(SeriesMeta("cli-fake", code, code, "M", area="VNM"), pts, cite)


register_macro_provider("cli-fake", FakeProvider)


def run(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    macro.add_macro_parser(parser.add_subparsers(dest="command", required=True))
    return macro.run_macro(parser.parse_args(["macro", *argv]))


@pytest.fixture
def db(tmp_path: Path) -> str:
    return str(tmp_path / "m.sqlite")


def test_providers_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("providers", "--json") == 0
    names = [p["name"] for p in json.loads(capsys.readouterr().out)]
    assert "cli-fake" in names
    assert run("providers") == 0
    assert "cli-fake" in capsys.readouterr().out


def test_search(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("search", "cli-fake", "gdp", "--json") == 0
    [item] = json.loads(capsys.readouterr().out)
    assert item["id"] == "cli-fake:ONE" and item["area"] == "VNM"
    assert run("search", "cli-fake", "gdp", "--limit", "0") == 2
    assert run("search", "nope", "gdp") == 2


def test_fetch_show_revisions_panel(
    db: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("fetch", "cli-fake:A", "cli-fake:B", "--start", "2020-02", "--store", db) == 0
    out = capsys.readouterr().out
    assert "cli-fake:A: 1 points, 1 new periods" in out and "estimated 1" in out
    assert run("show", "cli-fake:A", "--store", db) == 0
    assert "look-ahead" in capsys.readouterr().out
    assert run("show", "cli-fake:A", "--as-of", "2020-03-01", "--store", db) == 0
    shown = capsys.readouterr().out
    assert "2020-02" not in shown.split("\n", 1)[1]  # lag 20 days: public 2020-03-21
    assert (
        run("show", "cli-fake:A", "--as-of", "2020-03-21T00:00:00Z", "--strict", "--store", db) == 0
    )
    assert run("revisions", "cli-fake:A", "2020-02", "--store", db) == 0
    assert "estimated" in capsys.readouterr().out
    csv_path = tmp_path / "panel.csv"
    assert run("panel", "cli-fake:A", "cli-fake:B", "--csv", str(csv_path), "--store", db) == 0
    assert len(csv_path.read_text().splitlines()) == 3
    assert run("panel", "cli-fake:A", "--store", db) == 0


def test_sync_basket_continues_after_failure(
    db: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    basket = tmp_path / "b.json"
    basket.write_text(
        json.dumps(
            ["cli-fake:A", {"series": "cli-fake:BAD"}, {"series": "cli-fake:C", "end": "2020-01"}]
        )
    )
    assert run("sync", str(basket), "--store", db) == 1
    captured = capsys.readouterr()
    assert "synced 2 of 3" in captured.out and "BAD: FAILED" in captured.err
    with MacroStore(db) as store:
        assert [m.code for m in store.list_series()] == ["A", "C"]
        assert len(store.latest("cli-fake:C")) == 1
    basket.write_text('{"not": "a list"}')
    assert run("sync", str(basket), "--store", db) == 2
    basket.write_text('[{"series": "cli-fake:A", "bogus": 1}]')
    assert run("sync", str(basket), "--store", db) == 2


def test_errors(db: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("fetch", "cli-fake:BAD", "--store", db) == 1
    assert "provider says no" in capsys.readouterr().err
    assert run("fetch", "nocolon", "--store", db) == 2
    assert run("show", "cli-fake:none", "--store", db) == 2
    assert run("show", "cli-fake:none", "--as-of", "garbage", "--store", db) == 2


def test_import_csv_dates_and_refuses_registered_names(
    db: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "deposit.csv"
    csv_path.write_text(
        "period,value,available_at\n2025-01,4.50,2025-01-10T09:00:00+07:00\n2025-02,4.25,\n"
    )
    args = ("--title", "Deposit rate", "--frequency", "M", "--store", db)
    assert run("import", str(csv_path), "--series", "user-bank:DEP", *args) == 0
    captured = capsys.readouterr()
    assert "release 1, estimated 1" in captured.out and "cannot verify" in captured.err
    assert run("show", "user-bank:DEP", "--as-of", "2025-01-10T02:00:00Z", "--store", db) == 0
    rows = capsys.readouterr().out.splitlines()[2:]
    assert [row.split()[:2] for row in rows] == [["2025-01", "4.50"]]
    assert run("import", str(csv_path), "--series", "cli-fake:DEP", *args) == 2
    assert "user-cli-fake" in capsys.readouterr().err


def test_default_store_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "env.sqlite"
    monkeypatch.setenv("VIETQUANT_MACRO", str(target))
    assert run("fetch", "cli-fake:A") == 0
    assert target.exists()


def test_regions(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("regions", "--json") == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["G7"] == 7 and "ASEAN" in counts
    assert run("regions", "ASEAN", "--on", "2020-01-01", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 10 and rows[0]["code"] == "BRN"
    assert run("regions", "BRICS", "--on", "2025-06-01") == 0
    assert "SAU" in capsys.readouterr().err
    assert run("regions", "G20", "--on", "2025-06-01") == 0
    assert run("regions", "NOPE") == 2
    assert run("regions", "EU", "--on", "2020-13-01") == 2
