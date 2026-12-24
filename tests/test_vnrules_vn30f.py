"""VN30F lifecycle: settlement prices, variation margin, expiry, limits, margin, dated margin."""

from __future__ import annotations

import heapq
import random
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from zoneinfo import ZoneInfo

import pytest

from vietquant.markets import get_market
from vietquant.markets.rulebook import RulebookDateError
from vietquant.markets.vn30f import (
    SettlementTrade,
    check_position_limit,
    daily_settlement_price,
    final_settlement_price,
    initial_margin,
    maintenance_margin,
    margin_status,
    margin_usage,
    position_limit,
    trading_days_to_expiry,
    variation_margin,
    vn30f_contract,
    vn30f_margin_rulebook,
)

D = Decimal
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
DAY = date(2026, 12, 17)


def tape(seed: int = 3) -> list[tuple[time, Decimal]]:
    """A synthetic 14:15-14:45 index tape: one value per second until 14:30, then per minute."""
    rng = random.Random(seed)
    level = D("1250.00")
    out = []
    t = datetime(2026, 12, 17, 14, 15)
    while t < datetime(2026, 12, 17, 14, 30):
        level += D(rng.randint(-40, 40)) / 100
        out.append((t.time(), level))
        t += timedelta(seconds=1)
    while t <= datetime(2026, 12, 17, 14, 45):
        level += D(rng.randint(-40, 40)) / 100
        out.append((t.time(), level))
        t += timedelta(minutes=1)
    return out


def oracle_fsp(ticks: list[tuple[time, Decimal]]) -> Decimal:
    """Independent computation: drop the 3 top and 3 bottom continuous values by index, then the
    exact rational mean rounded half up to two decimals."""
    cont = [(i, v) for i, (t, v) in enumerate(ticks) if t < time(14, 30)]
    drop = {i for i, _ in heapq.nlargest(3, cont, key=lambda p: (p[1], p[0]))}
    drop |= {
        i
        for i, _ in heapq.nsmallest(
            3, [c for c in cont if c[0] not in drop], key=lambda p: (p[1], p[0])
        )
    }
    kept = [Fraction(v) for i, (t, v) in enumerate(ticks) if i not in drop]
    mean = sum(kept) / len(kept)
    cents = mean * 100
    return D(int((cents + Fraction(1, 2)) // 1)) / 100


def test_final_settlement_hand_case():
    cont = [10, 11, 12, 13, 14, 15, 16, 17]
    ticks = [(time(14, 15, i), v) for i, v in enumerate(cont)]
    ticks += [(time(14, 30), 20), (time(14, 45), 22)]
    # drops 10,11,12 and 15,16,17 -> mean(13, 14, 20, 22)
    assert final_settlement_price(ticks) == D("17.25")


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_final_settlement_matches_independent_oracle(seed):
    ticks = tape(seed)
    assert final_settlement_price(ticks) == oracle_fsp(ticks)


def test_final_settlement_is_not_the_plain_mean_and_ignores_outside_window():
    ticks = tape(7)
    plain = sum((v for _, v in ticks), D(0)) / len(ticks)
    assert final_settlement_price(ticks, digits=None) != plain
    # values before 14:15 and after 14:45 are ignored
    extra = [(time(10, 0), D("5")), (time(14, 50), D("9999"))]
    assert final_settlement_price(ticks + extra) == final_settlement_price(ticks)


def test_final_settlement_accepts_aware_datetimes_and_a_day_filter():
    ticks = [(datetime(2026, 12, 17, 14, 15, i, tzinfo=TZ), D(100 + i)) for i in range(8)] + [
        (datetime(2026, 12, 17, 14, 40, tzinfo=TZ), D(200))
    ]
    other_day = [(datetime(2026, 12, 16, 14, 40, tzinfo=TZ), D(1))]
    assert final_settlement_price(ticks + other_day, day=DAY) == final_settlement_price(
        [(t.time(), v) for t, v in ticks]
    )


def test_final_settlement_rejects_unusable_tapes():
    with pytest.raises(ValueError, match="more than 6 continuous"):
        final_settlement_price([(time(14, 20), 1)] * 6 + [(time(14, 40), 1)])
    with pytest.raises(ValueError, match="closing-call"):
        final_settlement_price([(time(14, 20, i), 1 + i) for i in range(10)])
    with pytest.raises(ValueError, match="positive"):
        final_settlement_price([(time(14, 20, i), 0) for i in range(10)] + [(time(14, 40), 1)])


def test_daily_settlement_is_vwap_without_ato_and_negotiated():
    trades = [
        SettlementTrade(D("1000"), 5, opening_auction=True),
        SettlementTrade(D("1002"), 10),
        SettlementTrade(D("1004"), 30),
        SettlementTrade(D("900"), 999, negotiated=True),
    ]
    assert daily_settlement_price(trades) == D("1003.50")  # (10*1002 + 30*1004) / 40
    with pytest.raises(ValueError, match="fallback"):
        daily_settlement_price([SettlementTrade(D("1000"), 5, opening_auction=True)])
    theo = daily_settlement_price(
        [SettlementTrade(D("1"), 5, negotiated=True)], fallback="1001.234"
    )
    assert theo == D("1001.23")


def test_variation_margin_cases_follow_circular_58():
    m = D(100_000)
    # carried long 2: settlement - previous settlement
    assert variation_margin(2, D("1000"), D("1010"), multiplier=m) == 2 * D(10) * m
    # opened 3 today at 1005, settles 1010
    assert variation_margin(0, D("1000"), D("1010"), [(3, D("1005"))], multiplier=m) == 3 * 5 * m
    # carried long 1 closed today at 1008: price - previous settlement
    assert variation_margin(1, D("1000"), D("1010"), [(-1, D("1008"))], multiplier=m) == 8 * m
    # same-day round trip: exit - entry
    assert (
        variation_margin(0, D("1000"), D("1010"), [(1, D("1002")), (-1, D("1007"))], multiplier=m)
        == 5 * m
    )


def test_daily_variation_sums_to_final_settlement_minus_entry():
    m = D(100_000)
    entry, dsp1, dsp2, fsp = D("1003.5"), D("1008"), D("1001.25"), D("1012.75")
    day1 = variation_margin(0, D("1000"), dsp1, [(4, entry)], multiplier=m)
    day2 = variation_margin(4, dsp1, dsp2, multiplier=m)
    last = variation_margin(4, dsp2, fsp, multiplier=m)  # last trading day: FSP replaces DSP
    assert day1 + day2 + last == 4 * (fsp - entry) * m
    with pytest.raises(ValueError):
        variation_margin(0, 1, 1, [(0, 1)])


def test_contract_dates_and_codes():
    c = vn30f_contract(2026, 12)
    assert (c.symbol, c.krx_symbol) == ("VN30F2612", "41I1GC000")
    assert c.last_trading_day == date(2026, 12, 17)  # third Thursday
    assert c.final_settlement_date == date(2026, 12, 18)  # next business day
    # September 2026: third Thursday is the 17th; settlement the next business day
    assert vn30f_contract(2026, 9).last_trading_day == date(2026, 9, 17)
    assert trading_days_to_expiry(date(2026, 12, 16), 2026, 12) == 1
    assert trading_days_to_expiry(date(2026, 12, 17), 2026, 12) == 0
    assert trading_days_to_expiry(date(2026, 12, 18), 2026, 12) == -1
    assert trading_days_to_expiry(date(2026, 12, 14), 2026, 12) == 3  # Tue, Wed, Thu


def test_position_limits_are_strict_upper_bounds():
    assert [position_limit(k) for k in ("individual", "institution", "professional")] == [
        5000,
        10000,
        20000,
    ]
    assert check_position_limit("individual", 4999) is None
    assert check_position_limit("individual", -4999) is None
    assert "below the individual limit" in check_position_limit("individual", 5000)
    assert check_position_limit("professional", 19_999) is None
    with pytest.raises(ValueError):
        position_limit("whale")


def test_margin_formulas_match_the_vpbanks_worked_example():
    im = initial_margin(800, 10)  # 100,000 * 10 * 800 * 17%
    assert im == D(136_000_000)
    usage = margin_usage(im, D(200_000_000))
    assert usage == D("0.68") and margin_status(usage) == "safe"
    assert maintenance_margin(im, 7_000_000, 1_000) == D(143_001_000)
    assert [margin_status(D(x)) for x in ("0.79", "0.80", "0.89", "0.90", "0.999", "1.0", "2")] == [
        "safe",
        "warning",
        "warning",
        "top_up",
        "top_up",
        "liquidate",
        "liquidate",
    ]
    assert margin_usage(1, 0) == D("Infinity") and margin_status(margin_usage(1, 0)) == "liquidate"
    with pytest.raises(ValueError):
        maintenance_margin(im, -1)


def test_margin_rulebook_is_dated_and_carries_the_tax_formula():
    book = vn30f_margin_rulebook()
    # VSDC table published 2026-12-16, effective 2026-12-18: 17% for every listed contract
    with pytest.raises(RulebookDateError):
        book.at(date(2026, 12, 17))
    rules = book.at(date(2026, 12, 18)).rules
    assert rules.margin == D("0.17") and rules.fees.commission_bps == D("0.85")
    sources = book.at(date(2026, 12, 18)).sources
    assert "https://vsdc.vn/vi/ad/204054" in sources
    assert all(s.startswith("http") for s in sources)

    custom = vn30f_margin_rulebook(
        [
            (date(2026, 1, 1), "0.15", ("https://example.test/a",)),
            (date(2026, 6, 10), "0.20", ("https://example.test/b",)),
        ]
    )
    assert custom.at(date(2026, 3, 1)).rules.margin == D("0.15")
    later = custom.at(date(2026, 7, 1)).rules
    assert later.margin == D("0.20") and later.fees.commission_bps == D("1")  # 10 bps * 0.20 / 2
    assert later.multiplier == get_market("vn.vn30f").multiplier
    with pytest.raises(ValueError):
        vn30f_margin_rulebook([(date(2026, 1, 1), "1.5", ())])
