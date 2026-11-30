"""Global instrument catalogue: spec arithmetic against published tick values, registration of
``futures.cme.<root>`` profiles, FX / perp / ETF / Vietnam members."""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from vietquant import markets
from vietquant.core.domain import AssetClass
from vietquant.fund.universe import (
    FUTURES,
    FX_MAJORS,
    PERPS,
    SECTOR_MARGIN,
    US_ETFS,
    FutureSpec,
    build_universe,
    cme_rules,
    etf_member,
    future_member,
    future_spec,
    fx_member,
    member,
    perp_member,
    register_cme_markets,
    vietnam_member,
)

# Dollar value of one minimum tick as published on the CME contract-spec pages (ES, 6E, CL
# confirmed by search snippets 2026-11-30; the rest are the standard published figures).
PUBLISHED_TICK_VALUE = {
    "ES": D("12.50"), "NQ": D("5.00"), "RTY": D("5.00"), "YM": D("5.00"),
    "ZN": D("15.625"), "ZB": D("31.25"), "ZF": D("7.8125"), "ZT": D("7.8125"),
    "CL": D("10.00"), "NG": D("10.00"), "GC": D("10.00"), "SI": D("25.00"), "HG": D("12.50"),
    "ZC": D("12.50"), "ZS": D("12.50"), "ZW": D("12.50"),
    "6E": D("6.25"), "6J": D("6.25"), "6B": D("6.25"), "6A": D("5.00"), "6C": D("5.00"),
    "BTC": D("25.00"), "MBT": D("0.50"), "ETH": D("25.00"),
}  # fmt: skip


def test_catalogue_covers_requested_roots() -> None:
    wanted = "ES NQ RTY YM ZN ZB ZF ZT CL NG GC SI HG ZC ZS ZW 6E 6J 6B 6A 6C BTC MBT ETH".split()
    assert set(wanted) == set(FUTURES)
    assert {FUTURES[r].sector for r in wanted} == set(SECTOR_MARGIN)


@pytest.mark.parametrize("root", sorted(PUBLISHED_TICK_VALUE))
def test_tick_value_matches_published(root: str) -> None:
    spec = FUTURES[root]
    assert spec.tick_value == PUBLISHED_TICK_VALUE[root]
    assert spec.currency == "USD"
    assert spec.source_url.startswith("https://www.cmegroup.com/")
    assert spec.verified in ("search-snippet", False)
    assert spec.exchange in ("CME", "CBOT", "NYMEX", "COMEX")


def test_verified_flag_only_where_a_snippet_showed_the_figure() -> None:
    assert {r for r, s in FUTURES.items() if s.verified} == {
        "ES",
        "NQ",
        "RTY",
        "ZN",
        "CL",
        "HG",
        "SI",
        "ZC",
        "ZW",
        "6E",
        "ETH",
    }


def test_spec_validation() -> None:
    with pytest.raises(ValueError, match="sector"):
        FutureSpec("XX", "x", "CME", "bogus", D(1), D(1), "https://x")
    with pytest.raises(ValueError, match="https"):
        FutureSpec("XX", "x", "CME", "rates", D(1), D(1), "http://x")
    with pytest.raises(ValueError, match="verified"):
        FutureSpec("XX", "x", "CME", "rates", D(1), D(1), "https://x", verified=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown futures root"):
        future_spec("ZZ")


def test_future_member_carries_multiplier_and_tick() -> None:
    m = future_member("ES")
    assert m.instrument.asset_class is AssetClass.FUTURE
    assert (m.instrument.multiplier, m.instrument.tick_size) == (D(50), D("0.25"))
    assert m.market.multiplier == D(50) and m.market.margin == SECTOR_MARGIN["equity_index"]
    assert m.market.id == "futures.cme.es" and m.market.currency == m.instrument.currency
    assert future_member("6J").instrument.multiplier == D(12_500_000)


def test_register_cme_markets_is_idempotent_and_named() -> None:
    before = set(markets.list_markets())
    try:
        rules = register_cme_markets(["ES", "ZN"], margins={"ES": "0.07"})
        assert markets.get_market("futures.cme.es").margin == D("0.07")
        assert markets.get_market("futures.cme.zn").multiplier == D(1000)
        again = register_cme_markets(["ES"], margins={"ES": "0.5"})  # existing profile wins
        assert again["ES"] is rules["ES"]
        assert (
            cme_rules("NQ").id == "futures.cme.nq"
            and "futures.cme.nq" not in markets.list_markets()
        )
    finally:
        for market_id in set(markets.list_markets()) - before:
            markets.unregister_market(market_id)


def test_fx_perp_etf_members() -> None:
    eur = fx_member("EUR/USD")
    assert eur.symbol == "EURUSD" and eur.instrument.currency == "USD"
    assert eur.market.id == "fx.spot.eurusd"
    assert eur.instrument.asset_class is AssetClass.FX
    with pytest.raises(ValueError, match="USD-quoted"):
        fx_member("USDJPY")
    btc = perp_member("BTCUSDT")
    assert btc.instrument.asset_class is AssetClass.PERPETUAL
    assert btc.market.id == "crypto.perp.btcusdt" and btc.market.margin == D("0.1")
    assert (btc.instrument.tick_size, btc.instrument.lot_size) == (
        PERPS["BTCUSDT"].tick,
        D("0.001"),
    )
    spy = etf_member("spy")
    assert spy.market.id == "us.equity" and spy.instrument.asset_class is AssetClass.ETF
    assert set(FX_MAJORS) <= {m for m in ("EURUSD", "GBPUSD", "AUDUSD", "NZDUSD")}
    with pytest.raises(ValueError, match="unknown"):
        perp_member("DOGE")
    with pytest.raises(ValueError, match="unknown"):
        etf_member("XYZ")
    assert "VNM" in US_ETFS


def test_vietnam_is_one_option() -> None:
    fut = vietnam_member("vn30f", "VN30F2612")
    assert fut.instrument.currency == "VND" and fut.instrument.multiplier == D(100_000)
    assert fut.market.id == "vn.vn30f"
    stock = vietnam_member("hose", "VNM")
    assert stock.market.id == "vn.hose" and stock.instrument.lot_size == D(100)
    with pytest.raises(ValueError, match="kind"):
        vietnam_member("hnx", "X")  # type: ignore[arg-type]


def test_member_resolution_and_build_universe() -> None:
    instruments, rule_map, members = build_universe(["ES", "EURUSD", "BTCUSDT", "SPY"])
    assert set(instruments) == set(rule_map) == set(members) == {"ES", "EURUSD", "BTCUSDT", "SPY"}
    assert member("zn").symbol == "ZN"
    with pytest.raises(ValueError, match="unknown catalogue"):
        member("nope")
    with pytest.raises(ValueError, match="unique"):
        build_universe(["ES", "ES"])
    with pytest.raises(ValueError, match="nonempty"):
        build_universe([])
