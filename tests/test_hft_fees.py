"""Fee schedules: tier selection by each venue's volume rule, sources, the engine's fee model."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.hft import HftAsset, HftBacktest, OrderType, depth_event
from vietquant.hft import fees as hf

D = Decimal


def bps(percent: str) -> Decimal:
    """A published rate in percent of notional, as basis points."""
    return D(percent) * 100


def test_every_table_cites_an_official_url_and_the_read_date() -> None:
    for venue in ("hyperliquid", "binance-usdm"):
        tables = hf.tier_table(venue)
        assert tables
        for t in tables:
            assert t["source_url"].startswith("https://")
            assert t["read_on"] == "2026-12-08"
            assert t["volume_rule"]
    assert "hyperliquid.gitbook.io" in hf.HYPERLIQUID_PERP.source_url
    assert hf.BINANCE_USDM_USDT.source_url == "https://www.binance.com/en/fee/futureFee"
    for conv in hf.FUNDING_CONVENTIONS.values():
        assert conv.source_url.startswith("https://") and conv.read_on == "2026-12-08"


def test_hyperliquid_tiers_use_strictly_greater_weighted_volume() -> None:
    t0 = hf.hyperliquid_fees(0)
    assert (t0.maker_bps, t0.taker_bps) == (bps("0.015"), bps("0.045"))
    assert hf.hyperliquid_fees(5_000_000).taker_bps == bps("0.045")  # needs > 5M
    t1 = hf.hyperliquid_fees(5_000_001)
    assert (t1.maker_bps, t1.taker_bps) == (bps("0.012"), bps("0.040"))
    # spot counts double: 2.5M perps + 1.3M spot = 5.1M weighted
    assert hf.hyperliquid_fees(2_500_000, 1_300_000).taker_bps == bps("0.040")
    assert hf.hyperliquid_fees(2_500_000, 1_200_000).taker_bps == bps("0.045")  # exactly 4.9M
    top = hf.hyperliquid_fees(8_000_000_000)
    assert (top.maker_bps, top.taker_bps) == (0, bps("0.024"))


def test_hyperliquid_staking_matches_the_published_table_cells() -> None:
    cells = [  # (14d volume, staking tier, published taker %, published maker %)
        (0, "diamond", "0.0270", "0.0090"),
        (0, "wood", "0.0428", "0.0143"),  # published rounded to 4 decimals of a percent
        (6_000_000, "silver", "0.0340", "0.0102"),
        (200_000_000, "wood", "0.0285", "0.0038"),
        (30_000_000, "gold", "0.0280", "0.0064"),
    ]
    for volume, stake, taker, maker in cells:
        tier = hf.hyperliquid_fees(volume, staking=stake)
        # the page prints four decimals of a percent: half a unit of the last digit is 0.005 bp
        assert abs(tier.taker_bps - bps(taker)) <= D("0.005")
        assert abs(tier.maker_bps - bps(maker)) <= D("0.005")
    # an amount of HYPE is compared with the thresholds, strictly greater
    assert hf.hyperliquid_fees(0, hype_staked=10).taker_bps == bps("0.045")
    assert hf.hyperliquid_fees(0, hype_staked=10_001).taker_bps == bps("0.045") * D("0.8")
    with pytest.raises(ValueError, match="not both"):
        hf.hyperliquid_fees(0, staking="gold", hype_staked=5)
    with pytest.raises(ValueError, match="unknown staking"):
        hf.hyperliquid_fees(0, staking="mithril")


def test_hyperliquid_maker_rebates_and_referral() -> None:
    assert hf.hyperliquid_fees(0, maker_volume_share="0.004").maker_bps == bps("0.015")
    assert hf.hyperliquid_fees(0, maker_volume_share="0.006").maker_bps == bps("-0.001")
    assert hf.hyperliquid_fees(0, maker_volume_share="0.02").maker_bps == bps("-0.002")
    assert hf.hyperliquid_fees(0, maker_volume_share="0.031").maker_bps == bps("-0.003")
    ref = hf.hyperliquid_fees(0, referral_discount="0.04")
    assert ref.taker_bps == bps("0.045") * D("0.96")
    # a rebate is not scaled by the referral discount (developer formula of the fee page)
    rebate = hf.hyperliquid_fees(0, maker_volume_share="0.006", referral_discount="0.04")
    assert rebate.maker_bps == bps("-0.001")
    with pytest.raises(ValueError):
        hf.hyperliquid_fees(0, referral_discount="1")


def test_binance_tiers_need_30d_volume_and_bnb_balance() -> None:
    reg = hf.binance_usdm_fees(0)
    assert (reg.name, reg.maker_bps, reg.taker_bps) == ("Regular", bps("0.0200"), bps("0.0500"))
    # VIP 1: >= 5M volume *and* >= 5 BNB
    assert hf.binance_usdm_fees(5_000_000).name == "VIP 1"
    assert hf.binance_usdm_fees(5_000_000, bnb_balance=4).name == "Regular"
    vip1 = hf.binance_usdm_fees(5_000_000, bnb_balance=5)
    assert (vip1.maker_bps, vip1.taker_bps) == (bps("0.0180"), bps("0.0500"))
    assert hf.binance_usdm_fees(D("4999999.99")).name == "Regular"
    # a big volume with too little BNB falls back to the best tier the BNB balance allows
    assert hf.binance_usdm_fees(60_000_000, bnb_balance=30).name == "VIP 2"
    vip9 = hf.binance_usdm_fees(25_000_000_000, bnb_balance=5_500)
    assert (vip9.maker_bps, vip9.taker_bps) == (0, bps("0.0170"))


def test_binance_bnb_discount_and_usdc_promotion_columns() -> None:
    bnb = hf.binance_usdm_fees(0, pay_fees_in_bnb=True)
    assert (bnb.maker_bps, bnb.taker_bps) == (bps("0.0180"), bps("0.0450"))
    assert bnb.taker_bps == hf.binance_usdm_fees(0).taker_bps * D("0.9")
    usdc = hf.binance_usdm_fees(0, quote="USDC")
    assert (usdc.maker_bps, usdc.taker_bps) == (0, bps("0.0400"))
    assert hf.binance_usdm_fees(0, quote="usd1").taker_bps == bps("0.0400")
    both = hf.binance_usdm_fees(0, quote="USDC", pay_fees_in_bnb=True)
    assert both.taker_bps == bps("0.0360")
    with pytest.raises(ValueError, match="quote"):
        hf.binance_usdm_fees(0, quote="EUR")


def test_tiers_are_monotone_in_volume() -> None:
    for schedule in (*hf.SCHEDULES["HYPERLIQUID"], *hf.SCHEDULES["BINANCE_USDM"]):
        volumes = [t.min_volume for t in schedule.tiers]
        assert volumes == sorted(volumes) and len(set(volumes)) == len(volumes)
        takers = [t.taker_bps for t in schedule.tiers]
        assert takers == sorted(takers, reverse=True)


def test_venue_aliases_and_unknown_venue() -> None:
    assert hf.fee_tier("binance-usdm", 0).name == "Regular"
    assert hf.fee_tier("Hyperliquid", 0).name == "tier 0"
    assert hf.funding_convention("hyperliquid").price_basis == "index"
    assert hf.funding_convention("binance-usdm").price_basis == "mark"
    with pytest.raises(ValueError, match="unknown venue"):
        hf.fee_model("ftx")


def test_fee_model_charges_the_tier_in_the_engine() -> None:
    asset = HftAsset("BTC", D("0.5"), D("0.001"))
    tape = [
        depth_event(1, 1, 1, 200_000, 50),  # bid 100000.0
        depth_event(1, 1, -1, 200_002, 50),  # ask 100001.0
    ]
    for venue, volume, expected_bps in [
        ("hyperliquid", 0, D("4.5")),
        ("hyperliquid", 30_000_000, D("3.5")),
        ("binance-usdm", 0, D("5")),
    ]:
        bt = HftBacktest(tape, asset, fees=hf.fee_model(venue, volume), native=False)
        bt.elapse(10)
        bt.submit_buy_order(1, 0, "0.010", otype=OrderType.MARKET, wait=True)
        (fill,) = bt.finish().fills
        notional = D("100001.0") * D("0.010")
        assert not fill.maker
        assert fill.fee == notional * expected_bps / 10_000
    # a maker rebate is a negative fee, as in FillEvent.fee
    model = hf.fee_model("hyperliquid", 0, maker_volume_share="0.006")
    assert model.fee(1, D(1000), 1, True) == D(1000) * bps("-0.001") / 10_000
