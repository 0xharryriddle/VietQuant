"""Vietcombank exchange-rate XML provider: offline, from a synthetic fixture."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.macro.providers import vcb
from vietquant.macro.store import MacroStore

FIXTURE = Path(__file__).parent / "fixtures" / "macro" / "vn" / "vcb_exrate.xml"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def net(monkeypatch: pytest.MonkeyPatch):
    """Patch the HTTP call and the throttle clock; ``net.calls`` counts requests."""
    vcb._reset_throttle()
    clock = Clock()
    state = type("Net", (), {})()
    state.calls = 0
    state.body = FIXTURE.read_bytes()
    state.clock = clock

    def fake(method, url, **kwargs):
        state.calls += 1
        return state.body

    monkeypatch.setattr(vcb, "request", fake)
    monkeypatch.setattr(vcb, "_monotonic", clock)
    yield state
    vcb._reset_throttle()


def test_parse_fixture() -> None:
    quoted, rates, names, notes = vcb.parse_xml(FIXTURE.read_bytes())
    assert quoted.isoformat() == "2026-11-27T16:10:39+07:00"
    assert rates["USD/buy_cash"] == Decimal("25000.00")
    assert rates["USD/buy_transfer"] == Decimal("25030.00")
    assert rates["USD/sell"] == Decimal("25400.00")
    assert rates["JPY/sell"] == Decimal("160.75")
    assert "KWD/buy_cash" not in rates and "KWD/buy_cash is not quoted" in notes
    assert names["USD"] == "Us Dollar"


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        ("1/5/2026 12:00:00 AM", "2026-01-05T00:00:00+07:00"),
        ("1/5/2026 12:30:00 PM", "2026-01-05T12:30:00+07:00"),
        ("12/31/2026 11:59:59 PM", "2026-12-31T23:59:59+07:00"),
    ],
)
def test_quote_time_formats(stamp: str, expected: str) -> None:
    assert vcb._quote_time(stamp).isoformat() == expected


@pytest.mark.parametrize(
    "body",
    [
        b"<nope",
        b"<Other/>",
        b"<ExrateList><Exrate CurrencyCode='USD' Buy='1' Transfer='1' Sell='1'/></ExrateList>",
        b"<ExrateList><DateTime>yesterday</DateTime></ExrateList>",
        b"<ExrateList><DateTime>11/27/2026 4:10:39 PM</DateTime></ExrateList>",
        b"<ExrateList><DateTime>11/27/2026 4:10:39 PM</DateTime>"
        b"<Exrate CurrencyCode='USD' Buy='abc' Transfer='1' Sell='1'/></ExrateList>",
    ],
)
def test_malformed_feed_raises(body: bytes) -> None:
    with pytest.raises(AdapterError):
        vcb.parse_xml(body)


def test_fetch_point_is_a_vintage_dated_by_the_bank(net) -> None:
    result = vcb.Vcb().fetch("USD/sell")
    (point,) = result.points
    assert point.period == "2026-11-27"
    assert point.value == Decimal("25400.00")
    assert point.pit == "vintage"
    assert point.available_at == datetime(2026, 11, 27, 9, 10, 39, tzinfo=UTC)
    assert point.revision == "2026-11-27T16:10:39+07:00"
    assert result.meta.id == "vcb:USD/sell" and result.meta.unit == "VND per USD"
    assert "not the SBV central rate" in result.meta.title
    assert any("For reference only" in n for n in result.meta.notes)


def test_period_is_local_date_even_when_utc_date_differs(net) -> None:
    net.body = FIXTURE.read_bytes().replace(b"4:10:39 PM", b"12:05:00 AM")
    (point,) = vcb.Vcb().fetch("USD/sell").points
    assert point.period == "2026-11-27"
    assert point.available_at == datetime(2026, 11, 26, 17, 5, tzinfo=UTC)


def test_unquoted_and_unknown_series_warn_or_raise(net) -> None:
    provider = vcb.Vcb()
    result = provider.fetch("KWD/buy_cash")
    assert result.points == () and "not quoted" in result.warnings[0]
    assert provider.fetch("XXX/sell").points == ()
    with pytest.raises(AdapterError, match="series code"):
        provider.fetch("USD")
    with pytest.raises(AdapterError, match="vintage"):
        provider.fetch("USD/sell", vintage=datetime(2026, 1, 1, tzinfo=UTC))


def test_range_outside_the_quote_day_gives_no_point(net) -> None:
    result = vcb.Vcb().fetch("USD/sell", start="2026-11-28")
    assert result.points == () and "history comes from earlier fetches" in result.warnings[0]


def test_shared_throttle_across_instances(net) -> None:
    a, b = vcb.Vcb(), vcb.Vcb()
    assert vcb.Vcb.min_interval_s == 300
    a.fetch("USD/sell")
    b.fetch("EUR/sell")
    a.fetch("JPY/buy_cash")
    assert net.calls == 1
    net.clock.now += 299.0
    b.fetch("USD/sell")
    assert net.calls == 1
    net.clock.now += 1.0
    a.fetch("USD/sell")
    assert net.calls == 2


def test_failed_request_is_not_cached(net, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(method, url, **kwargs):
        raise AdapterError("down")

    monkeypatch.setattr(vcb, "request", boom)
    with pytest.raises(AdapterError):
        vcb.Vcb().fetch("USD/sell")
    monkeypatch.setattr(vcb, "request", lambda *a, **k: net.body)
    assert vcb.Vcb().fetch("USD/sell").points


def test_store_builds_intraday_history_and_dedupes(net, tmp_path: Path) -> None:
    with MacroStore(tmp_path / "m.sqlite") as store:
        provider = vcb.Vcb()
        first = store.ingest(provider.fetch("USD/sell"))
        assert (first.new_periods, first.revisions) == (1, 0)
        again = store.ingest(provider.fetch("USD/sell"))  # same quote instant and value
        assert again.unchanged == 1 and again.revisions == 0
        net.clock.now += 400
        net.body = (
            FIXTURE.read_bytes()
            .replace(b"4:10:39 PM", b"4:20:00 PM")
            .replace(b'Sell="25,400.00"', b'Sell="25,450.00"')
        )
        newer = store.ingest(provider.fetch("USD/sell"))
        assert (newer.new_periods, newer.revisions) == (0, 1)
        rows = store.revisions("vcb:USD/sell", "2026-11-27")
        assert [r.value for r in rows] == [Decimal("25400.00"), Decimal("25450.00")]
        assert {r.pit for r in rows} == {"vintage"}


def test_search_and_info() -> None:
    hits = vcb.Vcb().search("usd sell")
    assert [m.id for m in hits] == ["vcb:USD/sell"]
    assert vcb.Vcb.info.requires_key is False and vcb.Vcb.info.vintages is True
