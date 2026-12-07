"""Studio market panel: schema validation, hashing, causality, adjusted returns, demo data.

Everything here is synthetic; no real market data and no network.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date
from decimal import Decimal

import pytest

from vietquant.markets import vn
from vietquant.markets.vn_calendar import vn_is_holiday
from vietquant.studio import panel as panel_mod
from vietquant.studio.panel import (
    INDEX_COLUMNS,
    PANEL_COLUMNS,
    MarketDataset,
    adjusted_closes,
    daily_returns,
    demo_dataset,
    validate_panel,
)
from vietquant.tables import Table

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))


def _row(day: date, symbol: str = "AAA", **over: object) -> dict[str, object]:
    row: dict[str, object] = {
        "date": day,
        "symbol": symbol,
        "venue": "HOSE",
        "open": 100.0,
        "high": 105.0,
        "low": 98.0,
        "close": 102.0,
        "volume": 1000.0,
    }
    row.update(over)
    return row


def _table(rows: list[dict[str, object]]) -> Table:
    return Table.from_rows(rows, PANEL_COLUMNS, name="panel")


def _indices() -> Table:
    return Table.from_rows(
        [{"date": date(2024, 3, 4), "index": "VNINDEX", "close": 1250.5, "advances": 3}],
        INDEX_COLUMNS,
    )


def test_validate_panel_accepts_good_rows() -> None:
    validate_panel(_table([_row(date(2024, 3, 4)), _row(date(2024, 3, 5))]))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_row(date(2024, 3, 4), venue="NYSE")], "bad venue"),
        ([_row(date(2024, 3, 4), high=90.0)], "high"),
        ([_row(date(2024, 3, 4), close=0.0)], "non-positive close"),
        ([_row(date(2024, 3, 4), open=-1.0)], "non-positive open"),
        ([_row(date(2024, 3, 4), close=None)], "close must be a number"),
        ([_row(date(2024, 3, 4), volume=-5.0)], "volume"),
        ([_row(date(2024, 3, 4), ref=0.0)], "non-positive ref"),
        ([_row(date(2024, 3, 4), ceiling="x")], "ceiling must be a number"),
        ([_row(date(2024, 3, 4)), _row(date(2024, 3, 4))], "duplicate"),
        ([_row("2024-03-04")], "datetime.date"),
    ],
)
def test_validate_panel_rejects(rows: list[dict[str, object]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_panel(_table(rows))


def test_validate_panel_missing_column() -> None:
    table = _table([_row(date(2024, 3, 4))]).select("date", "symbol", "venue", "open")
    with pytest.raises(ValueError, match="missing required column.*high"):
        validate_panel(table)


def test_dataset_canonicalises_and_sorts() -> None:
    minimal = Table(
        {
            "date": [date(2024, 3, 5), date(2024, 3, 4)],
            "symbol": ["BBB", "AAA"],
            "venue": ["HNX", "HOSE"],
            "open": [1, 2],
            "high": [2, 3],
            "low": [1, 2],
            "close": [2, 3],
            "volume": [100, 200],
        }
    )
    ds = MarketDataset(minimal, _indices(), {})
    assert ds.panel.columns == PANEL_COLUMNS
    assert ds.panel["symbol"] == ("AAA", "BBB")
    assert ds.panel["close"] == (3.0, 2.0)
    assert ds.panel["ref"] == (None, None)
    assert ds.indices.columns == INDEX_COLUMNS
    assert ds.indices["advances"] == (3,)
    assert ds.dates() == [date(2024, 3, 4), date(2024, 3, 5)]
    assert ds.symbols() == ["AAA", "BBB"]


def test_save_load_roundtrip_and_tamper(tmp_path) -> None:
    ds = demo_dataset(symbols=8, days=40)
    target = ds.save(tmp_path / "ds")
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["sha256"] == ds.sha256()
    assert set(manifest["files"]) == {"panel.csv", "indices.csv"}
    assert manifest["meta"]["source"] == "synthetic"

    loaded = MarketDataset.load(target)
    assert loaded.panel == ds.panel
    assert loaded.indices == ds.indices
    assert loaded.sha256() == ds.sha256()
    assert isinstance(loaded.panel["date"][0], date)
    assert isinstance(loaded.indices["advances"][0], int)

    csv = target / "panel.csv"
    csv.write_text(csv.read_text().replace(",HOSE,", ",HNX,", 1))
    with pytest.raises(ValueError, match="manifest"):
        MarketDataset.load(target)


def test_load_detects_manifest_hash_tamper(tmp_path) -> None:
    ds = demo_dataset(symbols=4, days=10)
    target = ds.save(tmp_path / "ds")
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["sha256"] = "0" * 64
    (target / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="dataset hash"):
        MarketDataset.load(target)


def test_until_is_causal() -> None:
    ds = demo_dataset(symbols=6, days=60)
    cut = ds.dates()[30]
    past = ds.until(cut)
    assert past.dates()[-1] == cut
    assert len(past.dates()) == 31
    assert max(past.indices["date"]) == cut  # type: ignore[type-var]
    # Rows up to the cut are bit-identical to the full dataset (nothing depends on the future).
    assert past.sha256() == ds.until(cut).sha256()
    n = len(past.panel)
    for column in ("close", "ref", "ceiling"):
        assert past.panel[column] == ds.panel[column][:n]


def test_adjusted_closes_chain_ref_across_ex_dividend() -> None:
    rows = [
        _row(date(2024, 3, 4), close=100.0, ref=100.0, high=100.0, low=100.0, open=100.0),
        # ex-dividend: previous close 100, 10 paid out, exchange reference 90, closes flat at 90
        _row(date(2024, 3, 5), close=90.0, ref=90.0, high=90.0, low=90.0, open=90.0),
        _row(date(2024, 3, 6), close=99.0, ref=90.0, high=99.0, low=90.0, open=90.0),
    ]
    panel = _table(rows)
    adj = [v for _, v in adjusted_closes(panel)["AAA"]]
    assert adj[0] == 100.0
    assert adj[1] == pytest.approx(100.0)  # an ex-dividend day with no price move: return 0
    assert adj[2] == pytest.approx(110.0)  # the economic +10% from 90 to 99
    returns = [r for _, r in daily_returns(panel)["AAA"]]
    assert returns == pytest.approx([0.0, 0.10])
    # without ref the same closes show a fake -10% drop
    no_ref = Table(
        {c: panel[c] for c in panel.columns if c != "ref"},
    )
    assert [r for _, r in daily_returns(no_ref)["AAA"]][0] == pytest.approx(-0.10)


def test_adjusted_closes_are_per_symbol_and_ordered() -> None:
    rows = [
        _row(date(2024, 3, 5), "BBB", close=11.0, high=11.0, low=10.0),
        _row(date(2024, 3, 4), "BBB", close=10.0, high=10.0, low=10.0),
        _row(date(2024, 3, 4), "AAA", close=50.0, high=50.0, low=50.0),
    ]
    series = adjusted_closes(Table.from_rows(rows, PANEL_COLUMNS))
    assert [d for d, _ in series["BBB"]] == [date(2024, 3, 4), date(2024, 3, 5)]
    assert series["BBB"][1][1] == pytest.approx(11.0)
    assert len(series["AAA"]) == 1


def test_demo_is_deterministic_and_seed_dependent() -> None:
    a, b = demo_dataset(symbols=12, days=80), demo_dataset(symbols=12, days=80)
    assert a.sha256() == b.sha256()
    assert demo_dataset(seed=8, symbols=12, days=80).sha256() != a.sha256()
    assert a.meta["source"] == "synthetic"
    assert any("synthetic" in note.lower() for note in a.meta["notes"])


def test_demo_default_size_is_fast_and_valid() -> None:
    started = time.perf_counter()
    ds = demo_dataset()
    assert time.perf_counter() - started < 3.0 * _TIME_SCALE
    assert len(ds.panel) == 60 * 800
    validate_panel(ds.panel)


def test_demo_calendar_skips_weekends_and_holidays() -> None:
    ds = demo_dataset(symbols=3, days=400)
    days = ds.dates()
    assert len(days) == 400
    assert all(d.weekday() < 5 and not vn_is_holiday(d) for d in days)
    assert date(2023, 4, 29) not in days  # holiday-eve long weekend
    assert min(ds.indices["date"]) == days[0]  # type: ignore[type-var]


def test_demo_has_ceiling_and_floor_hits_on_every_venue() -> None:
    ds = demo_dataset()
    bands = {"HOSE": 0.07, "HNX": 0.10, "UPCOM": 0.15}
    hits: dict[str, int] = {v: 0 for v in bands}
    floors: dict[str, int] = {v: 0 for v in bands}
    for row in ds.panel.rows():
        venue = str(row["venue"])
        ref, close = float(row["ref"]), float(row["close"])  # type: ignore[arg-type]
        assert float(row["floor"]) <= close <= float(row["ceiling"])  # type: ignore[arg-type]
        if ref >= 5000:  # the 100 VND tick distorts the band on very low prices
            assert abs(close / ref - 1) <= bands[venue] + 0.01
        hits[venue] += close == row["ceiling"]
        floors[venue] += close == row["floor"]
    assert all(n > 0 for n in hits.values()), hits
    assert all(n > 0 for n in floors.values()), floors
    total = sum(hits.values())
    assert 0.0005 < total / len(ds.panel) < 0.05  # rare but present


def test_demo_prices_follow_tick_grid_lots_and_band_rules() -> None:
    ds = demo_dataset(symbols=30, days=120)
    rules = {"HOSE": vn.hose(), "HNX": vn.hnx(), "UPCOM": vn.upcom()}
    for row in ds.panel.rows():
        rule = rules[str(row["venue"])]
        for name in ("open", "high", "low", "close", "ref", "ceiling", "floor"):
            assert rule.ticks.on_grid(Decimal(str(row[name]))), (name, row)
        assert float(row["volume"]) % 100 == 0  # type: ignore[arg-type]
        assert float(row["low"]) <= float(row["open"]) <= float(row["high"])  # type: ignore[arg-type]
        assert float(row["low"]) <= float(row["close"]) <= float(row["high"])  # type: ignore[arg-type]
        floor, ceiling = rule.limits(Decimal(str(row["ref"]))) or (None, None)
        assert (float(floor), float(ceiling)) == (row["floor"], row["ceiling"])  # type: ignore[arg-type]


@pytest.mark.parametrize("ref", [500, 9_990, 10_000, 14_950, 25_300, 49_950, 50_000, 120_000])
@pytest.mark.parametrize("venue", ["HOSE", "HNX", "UPCOM"])
def test_integer_limits_match_market_rules(venue: str, ref: int) -> None:
    rule = {"HOSE": vn.hose(), "HNX": vn.hnx(), "UPCOM": vn.upcom()}[venue]
    tick = int(rule.ticks.tick(Decimal(ref)))
    ref = max(tick, ref // tick * tick)
    floor, ceiling = rule.limits(Decimal(ref))  # type: ignore[misc]
    assert panel_mod._limits(ref, venue) == (int(floor), int(ceiling))


def test_demo_reference_adjusts_on_ex_dividend_days_and_returns_are_economic() -> None:
    ds = demo_dataset(symbols=20, days=300)
    previous: dict[str, float] = {}
    adjusted_days = 0
    for row in ds.panel.rows():
        symbol, ref, close = str(row["symbol"]), float(row["ref"]), float(row["close"])  # type: ignore[arg-type]
        if symbol in previous and ref < previous[symbol] * 0.995:
            adjusted_days += 1
            # naive close/prev_close return differs from the economic close/ref return
            assert close / previous[symbol] != pytest.approx(close / ref)
        previous[symbol] = close
    assert adjusted_days >= 15
    series = adjusted_closes(ds.panel)
    returns = daily_returns(ds.panel)
    for symbol, points in returns.items():
        levels = [v for _, v in series[symbol]]
        for k, (_, r) in enumerate(points):
            assert levels[k + 1] / levels[k] - 1 == pytest.approx(r)


def test_demo_indices_and_foreign_columns() -> None:
    ds = demo_dataset(symbols=40, days=100)
    names = set(ds.indices["index"])
    assert {"VNINDEX", "HNXINDEX"} <= names
    vnindex = [r for r in ds.indices.rows() if r["index"] == "VNINDEX"]
    assert len(vnindex) == 100
    for r in vnindex:
        assert r["advances"] + r["declines"] + r["unchanged"] == sum(  # type: ignore[operator]
            1 for p in ds.panel.rows() if p["date"] == r["date"] and p["venue"] == "HOSE"
        )
        assert r["foreign_net_value"] is not None
        assert r["low"] <= r["close"] <= r["high"]  # type: ignore[operator]
    foreign = [v for v in ds.panel["foreign_buy_value"] if v is not None]
    assert len(foreign) == len(ds.panel)
    assert all(v >= 0 for v in ds.panel["foreign_room"])  # type: ignore[operator]
    assert set(ds.panel["sector"]) <= set(panel_mod._SECTORS)


def test_demo_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        demo_dataset(symbols=0)
