"""Continuous futures: roll rules, exact roll log, adjustment identities."""

from __future__ import annotations

import io
from datetime import date, timedelta
from decimal import Decimal

import pytest

from vietquant.data.continuous import (
    ContractBar,
    ContractSeries,
    continuous_series,
    load_contracts_csv,
)

D = Decimal


def sessions(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def contract(symbol, expiry, days, level, spread, *, volume=lambda i: 100, oi=lambda i: 100):
    """Bars whose close is ``level + i + spread`` (open = previous close)."""
    bars = []
    for i, day in enumerate(days):
        close = D(level + i) + spread
        bars.append(
            ContractBar(day, close - D("0.5"), close + 1, close - 1, close, D(volume(i)), D(oi(i)))
        )
    return ContractSeries(symbol, expiry, tuple(bars))


DAYS = sessions(date(2026, 1, 5), 30)  # Jan 5 .. Feb 13
A_EXP, B_EXP, C_EXP = date(2026, 1, 15), date(2026, 2, 5), date(2026, 2, 13)


def chain():
    # level is a function of the session index, so every contract is a shifted copy of one path
    a = contract("A", A_EXP, DAYS, 1000, D(0))
    b = contract("B", B_EXP, DAYS, 1000, D(5))
    c = contract("C", C_EXP, DAYS, 1000, D(12))
    return [a, b, c]


def raw(series: ContractSeries) -> dict[date, ContractBar]:
    return {b.day: b for b in series.bars}


def test_expiry_roll_log_is_exact():
    a, b, c = chain()
    out = continuous_series([c, a, b], roll="expiry", days_before=1, adjust="none")
    # A expires Thu 2026-01-15: the session before is Wed 01-14, so B is first used on 01-14
    # and the gap is read on 01-13.  B expires 02-05: roll on 02-04, gap read on 02-03.
    assert [(e.day, e.gap_day, e.from_contract, e.to_contract, e.reason) for e in out.rolls] == [
        (date(2026, 1, 14), date(2026, 1, 13), "A", "B", "expiry"),
        (date(2026, 2, 4), date(2026, 2, 3), "B", "C", "expiry"),
    ]
    first = out.rolls[0]
    assert first.old_close == raw(a)[date(2026, 1, 13)].close
    assert first.new_close == raw(b)[date(2026, 1, 13)].close
    assert first.gap == D(5) and out.rolls[1].gap == D(7)
    used = {r.day: r.contract for r in out.rows}
    assert used[date(2026, 1, 13)] == "A" and used[date(2026, 1, 14)] == "B"
    assert used[date(2026, 2, 3)] == "B" and used[date(2026, 2, 4)] == "C"
    assert out.rows[-1].day == C_EXP  # the series ends at the last expiry


def test_days_before_zero_rolls_on_the_expiry_session():
    a, b, _ = chain()
    out = continuous_series([a, b], roll="expiry", days_before=0, adjust="none")
    assert out.rolls[0].day == A_EXP and out.rolls[0].gap_day == date(2026, 1, 14)


def test_difference_adjusted_returns_equal_the_live_contract_returns():
    contracts = chain()
    out = continuous_series(contracts, roll="expiry", adjust="difference")
    by_symbol = {s.symbol: raw(s) for s in contracts}
    rows = out.rows
    roll_days = {e.day for e in out.rolls}
    for prev, row in zip(rows, rows[1:], strict=False):
        live = by_symbol[row.contract]
        # the live contract's own close-to-close change (it has a bar on the previous session)
        expected = live[row.day].close - live[prev.day].close
        assert row.close - prev.close == expected
        if row.day not in roll_days:
            assert prev.contract == row.contract
    # anchored on the latest segment: the last rows are the raw prices
    assert rows[-1].close == rows[-1].close_raw
    # earliest rows carry the sum of both gaps
    assert rows[0].close == rows[0].close_raw + D(5) + D(7)
    assert rows[0].open == by_symbol["A"][rows[0].day].open + D(12)
    assert rows[0].volume == by_symbol["A"][rows[0].day].volume  # volume untouched


def test_ratio_adjusted_percentage_returns_equal_the_live_contract_returns():
    contracts = chain()
    out = continuous_series(contracts, roll="expiry", adjust="ratio")
    by_symbol = {s.symbol: raw(s) for s in contracts}
    for prev, row in zip(out.rows, out.rows[1:], strict=False):
        live = by_symbol[row.contract]
        expected = live[row.day].close / live[prev.day].close
        assert abs(row.close / prev.close - expected) < D("1e-20")
    assert out.rows[-1].close == out.rows[-1].close_raw


def test_unadjusted_roll_day_return_contains_the_spread_jump():
    contracts = chain()
    out = continuous_series(contracts, roll="expiry", adjust="none")
    by_symbol = {s.symbol: raw(s) for s in contracts}
    rows = {r.day: r for r in out.rows}
    for event in out.rolls:
        prev_day = event.gap_day
        jump = rows[event.day].close - rows[prev_day].close
        own = by_symbol[event.to_contract]
        live_change = own[event.day].close - own[prev_day].close
        assert jump - live_change == event.gap  # the splice includes exactly the gap
    assert all(r.close == r.close_raw for r in out.rows)


def test_volume_and_open_interest_rules_roll_on_the_first_crossing():
    days = DAYS[:12]
    a = contract("A", A_EXP, days, 1000, D(0), volume=lambda i: 500 - 40 * i, oi=lambda i: 900)
    b = contract(
        "B", B_EXP, days, 1000, D(3), volume=lambda i: 100 + 40 * i, oi=lambda i: 100 + 120 * i
    )
    # volume: A 500-40i vs B 100+40i -> B > A when 100+40i > 500-40i -> i > 5 -> i = 6
    v = continuous_series([a, b], roll="volume", adjust="none")
    assert [(e.day, e.reason) for e in v.rolls] == [(days[6], "volume")]
    # open interest: B 100+120i > 900 -> i > 6.67 -> i = 7
    o = continuous_series([a, b], roll="oi", adjust="none")
    assert [(e.day, e.reason) for e in o.rolls] == [(days[7], "oi")]
    # an expired contract is left even if its volume is still larger
    heavy = contract("A", date(2026, 1, 8), days, 1000, D(0), volume=lambda i: 10_000)
    f = continuous_series([heavy, b], roll="volume", adjust="none")
    assert f.rolls[0].reason == "expired" and f.rolls[0].day == date(2026, 1, 9)


def test_roll_needs_an_overlap_to_measure_the_gap():
    a = contract("A", A_EXP, DAYS[:8], 1000, D(0))
    b = contract("B", B_EXP, DAYS[8:], 1000, D(5))  # no bar on the previous session
    with pytest.raises(ValueError, match="previous session"):
        continuous_series([a, b], roll="expiry", days_before=0)


def test_validation():
    a, b, _ = chain()
    with pytest.raises(ValueError):
        continuous_series([a, b], roll="sometimes")
    with pytest.raises(ValueError):
        continuous_series([a, b], adjust="magic")
    with pytest.raises(ValueError):
        continuous_series([a, a])
    with pytest.raises(ValueError):
        continuous_series([])
    with pytest.raises(ValueError):
        ContractBar(DAYS[0], D(10), D(9), D(8), D(10))
    with pytest.raises(ValueError, match="increasing"):
        ContractSeries("X", A_EXP, (a.bars[1], a.bars[0]))


def test_vn30f_constructor_uses_the_contract_expiry():
    bars = chain()[0].bars
    s = ContractSeries.vn30f("41I1GC000", bars)
    assert s.expiry == date(2026, 12, 17)
    assert ContractSeries.vn30f("VN30F2601", bars).expiry == date(2026, 1, 15)


def test_tables_and_csv_roundtrip():
    contracts = chain()[:2]
    lines = ["symbol,expiry,date,open,high,low,close,volume,open_interest"]
    for s in contracts:
        for b in s.bars[:12]:
            lines.append(
                f"{s.symbol},{s.expiry},{b.day},{b.open},{b.high},{b.low},{b.close},{b.volume},{b.open_interest}"
            )
    loaded = load_contracts_csv(io.StringIO("\n".join(lines) + "\n"))
    assert [(s.symbol, s.expiry, len(s.bars)) for s in loaded] == [
        ("A", A_EXP, 12),
        ("B", B_EXP, 12),
    ]
    out = continuous_series(loaded, roll="expiry")
    table = out.to_table()
    assert table.columns[:3] == ("day", "contract", "open") and len(table) == len(out.rows)
    assert len(out.roll_table()) == 1
    with pytest.raises(ValueError, match="line 2"):
        load_contracts_csv(
            io.StringIO("symbol,expiry,date,open,high,low,close,volume\nA,x,y,1,1,1,1,1\n")
        )
    with pytest.raises(ValueError, match="header"):
        load_contracts_csv(io.StringIO("a,b\n1,2\n"))
