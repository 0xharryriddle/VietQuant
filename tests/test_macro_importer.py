"""CSV importer: parsing, every error, ingest into the store, visibility of dated rows."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.macro import importer
from vietquant.macro.importer import read_csv
from vietquant.macro.model import MacroError
from vietquant.macro.provider import MacroProviderInfo, register_macro_provider
from vietquant.macro.store import MacroStore


class _Taken:
    info = MacroProviderInfo("taken-name", "T", "c", (), False, "", "", "", "")


register_macro_provider("taken-name", _Taken)

BASE = {"provider": "user-sbv", "code": "DEPOSIT", "title": "Deposit rate", "frequency": "M"}


def write(tmp_path: Path, text: str, name: str = "rates.csv", *, bom: bool = False) -> Path:
    path = tmp_path / name
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode())
    return path


def read(tmp_path: Path, text: str, **kw: object):
    return read_csv(write(tmp_path, text), **{**BASE, **kw})  # type: ignore[arg-type]


def test_happy_path_with_dates_and_citation(tmp_path: Path) -> None:
    text = (
        "Period, Value ,available_at,revision\n"
        "2024-02,5.25,2024-03-05T09:00:00+07:00,first\n"
        "2024-01,5.0,2024-02-05T00:00:00Z,\n"
        "2024-03,5.5,,\n"
    )
    path = write(tmp_path, text, bom=True)
    res = read_csv(
        path, **BASE, unit="percent", area="VNM", concept="deposit_rate", scale=0, notes=("n",)
    )
    assert [p.period for p in res.points] == ["2024-01", "2024-02", "2024-03"]
    assert res.points[0].pit == "release" and res.points[0].value == Decimal("5.0")
    assert res.points[1].available_at == datetime(2024, 3, 5, 2, tzinfo=UTC)
    assert res.points[1].revision == "first"
    assert res.points[2].available_at is None and res.points[2].pit == ""
    assert res.meta.id == "user-sbv:DEPOSIT" and res.meta.unit == "percent"
    assert res.meta.notes == ("n",)
    cite = res.citation
    assert cite.source == "user-sbv" and cite.endpoint == "file:rates.csv"
    assert str(tmp_path) not in cite.endpoint and dict(cite.params) == {}
    assert cite.content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert any("cannot verify" in w for w in res.warnings)


def test_stream_input_and_daily_periods(tmp_path: Path) -> None:
    res = read_csv(
        io.StringIO("period,value\n2024-03-14,1\n2024-03-15,2\n"), **{**BASE, "frequency": "D"}
    )
    assert [p.period for p in res.points] == ["2024-03-14", "2024-03-15"]
    assert res.citation.endpoint == "file:stream"
    weekly = read_csv(io.BytesIO(b"period,value\n2024-03-17,1\n"), **{**BASE, "frequency": "W"})
    assert weekly.points[0].period == "2024-03-17"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("period,value\n2024-03-14,1\n", "row 2.*does not fit frequency M"),
        ("period,value\n2024,1\n", "does not fit frequency M"),
        ("period,value\n2024-13,1\n", "row 2.*invalid month"),
        ("period,value\n2024-01,1\n2024-02,abc\n", "row 3.*plain decimal"),
        ("period,value\n2024-01,1_000\n", "plain decimal"),
        ("period,value\n2024-01,1,000\n", "expected 2 cells"),
        ("period,value\n2024-01,\n", "plain decimal"),
        ("period,value\n2024-01,NaN\n", "plain decimal"),
        ("period,value\n2024-01,Infinity\n", "plain decimal"),
        ("period,value,available_at\n2024-01,1,2024-02-01T00:00:00\n", "needs a timezone"),
        ("period,value,available_at\n2024-01,1,yesterday\n", "not ISO 8601"),
        (
            "period,value,available_at\n2024-01,1,2024-02-01T00:00:00Z\n"
            "2024-01,2,2024-02-01T00:00:00Z\n",
            "row 3.*duplicate.*row 2",
        ),
        ("period,value\n2024-01,1\n2024-01,2\n", "row 3.*duplicate"),
        ("period\n2024-01\n", "needs 'period' and 'value'"),
        ("period,value,extra\n2024-01,1,x\n", "unknown or repeated"),
        ("period,value,value\n2024-01,1,1\n", "unknown or repeated"),
        ("period,value\n", "no data rows"),
        ("", "empty file"),
    ],
)
def test_row_errors(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(MacroError, match=match):
        read(tmp_path, text)


def test_bad_arguments(tmp_path: Path) -> None:
    good = write(tmp_path, "period,value\n2024-01,1\n")
    with pytest.raises(MacroError, match="registered provider"):
        read_csv(good, **{**BASE, "provider": "taken-name"})
    with pytest.raises(MacroError, match="registered provider"):
        read_csv(good, **{**BASE, "provider": "taken-name"})
    with pytest.raises(MacroError, match="frequency"):
        read_csv(good, **{**BASE, "frequency": "X"})
    with pytest.raises(MacroError, match="provider name"):
        read_csv(good, **{**BASE, "provider": "a:b"})
    with pytest.raises(MacroError, match="go together"):
        read_csv(good, **BASE, dates_from="vn_calendar")
    with pytest.raises(MacroError, match="dates_from must be"):
        read_csv(good, **BASE, dates_from="other", indicator="cpi")
    with pytest.raises(MacroError, match="unknown calendar indicator"):
        read_csv(good, **BASE, dates_from="vn_calendar", indicator="nope")
    dated = write(tmp_path, "period,value,available_at\n2024-01,1,2024-02-01T00:00:00Z\n", "d.csv")
    with pytest.raises(MacroError, match="do not also pass"):
        read_csv(dated, **BASE, dates_from="vn_calendar", indicator="cpi")


def test_encoding_and_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"period,value\n2024-01,\xff\n")
    with pytest.raises(MacroError, match="UTF-8"):
        read_csv(bad, **BASE)
    monkeypatch.setattr(importer, "MAX_BYTES", 10)
    with pytest.raises(MacroError, match="larger than"):
        read_csv(write(tmp_path, "period,value\n2024-01,1\n"), **BASE)
    with pytest.raises(MacroError, match="larger than"):
        read_csv(io.StringIO("period,value\n2024-01,1\n"), **BASE)
    monkeypatch.setattr(importer, "MAX_BYTES", 10_000)
    monkeypatch.setattr(importer, "MAX_ROWS", 2)
    with pytest.raises(MacroError, match="more than 2 rows"):
        read(tmp_path, "period,value\n2024-01,1\n2024-02,1\n2024-03,1\n")


def test_calendar_dates(tmp_path: Path) -> None:
    res = read(
        tmp_path,
        "period,value\n2026-03,3.2\n2010-01,1\n",
        dates_from="vn_calendar",
        indicator="cpi",
    )
    by = {p.period: p for p in res.points}
    assert by["2026-03"].pit == "release" and by["2026-03"].available_at is not None
    assert by["2026-03"].available_at.year == 2026 and by["2026-03"].available_at.month == 4
    assert by["2010-01"].available_at is None
    assert any("no sourced release date" in w for w in res.warnings)


def test_ingest_and_asof_visibility(tmp_path: Path) -> None:
    res = read(
        tmp_path,
        "period,value,available_at\n"
        "2024-01,5.0,2024-02-05T00:00:00Z\n"
        "2024-02,5.2,2024-03-05T00:00:00Z\n",
    )
    with MacroStore(":memory:") as store:
        report = store.ingest(res, fetched_at=datetime(2024, 6, 1, tzinfo=UTC))
        assert report.by_pit["release"] == 2 and report.new_periods == 2
        sid = "user-sbv:DEPOSIT"
        edge = datetime(2024, 3, 5, tzinfo=UTC)
        assert [r.period for r in store.asof(sid, edge)] == ["2024-01", "2024-02"]
        before = datetime(2024, 3, 4, 23, 59, 59, tzinfo=UTC)
        assert [r.period for r in store.asof(sid, before)] == ["2024-01"]
        assert [r.pit for r in store.asof(sid, edge, strict=True)] == ["release", "release"]
        assert store.fetch_log(sid)[0].citation["endpoint"] == "file:rates.csv"
        # re-importing the same file changes nothing
        again = store.ingest(res, fetched_at=datetime(2024, 7, 1, tzinfo=UTC))
        assert (again.new_periods, again.revisions, again.unchanged) == (0, 0, 2)


def test_undated_rows_are_dated_by_the_store(tmp_path: Path) -> None:
    res = read(tmp_path, "period,value\n2020-01,1\n")
    with MacroStore(":memory:") as store:
        store.ingest(res, fetched_at=datetime(2024, 1, 1, tzinfo=UTC))
        assert store.latest("user-sbv:DEPOSIT")[0].pit == "estimated"
