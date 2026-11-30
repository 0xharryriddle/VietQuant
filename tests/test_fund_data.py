"""Global data layer: FX identity, calendar alignment, continuous futures, synthetic universe,
French parser (synthetic file only: no library data is used or shipped)."""

from __future__ import annotations

import io
import math
import random
import urllib.request
import zipfile
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.strategy import Context, Strategy
from vietquant.fund import data as fd
from vietquant.fund.data import (
    FillPolicy,
    FrenchBlock,
    FrenchFile,
    RegimeSpec,
    align_series,
    base_per_local,
    compound_to_timeline,
    continuous_front,
    continuous_to_bars,
    day_ns,
    download_french,
    format_french_csv,
    funding_schedules,
    fx_identity_error,
    local_returns_from_base,
    panel_returns,
    parse_french_csv,
    quarterly_contracts,
    quarterly_expiry,
    simple_returns,
    synthetic_contract_chain,
    synthetic_global_universe,
    target_correlation,
    to_base_prices,
    to_base_returns,
)

# ------------------------------------------------------------------ (a) FX


def test_fx_identity_exact_on_random_series() -> None:
    rng = random.Random(7)
    local = [100.0]
    fx = [0.0067]
    for _ in range(500):
        local.append(local[-1] * (1 + rng.gauss(0, 0.01)))
        fx.append(fx[-1] * (1 + rng.gauss(0, 0.005)))
    assert fx_identity_error(local, fx) < 1e-14
    r_l, r_f = simple_returns(local), simple_returns(fx)
    r_b = simple_returns(to_base_prices(local, fx))
    from_identity = to_base_returns(r_l, r_f)
    assert all(
        abs(a - b) < 1e-14
        for a, b in zip(r_b[1:], from_identity[1:], strict=True)  # type: ignore[operator]
    )
    back = local_returns_from_base(from_identity, r_f)
    assert all(abs(a - b) < 1e-14 for a, b in zip(back[1:], r_l[1:], strict=True))  # type: ignore[operator]


def test_fx_hand_example_and_cross_term() -> None:
    # +10% local asset, local currency +5% vs base: base return 15.5%, not 15%.
    assert to_base_returns([0.10], [0.05])[0] == pytest.approx(0.155, abs=1e-15)
    # local asset flat while local currency falls 20%: base return -20%.
    assert to_base_returns([0.0], [-0.20])[0] == pytest.approx(-0.20, abs=1e-15)


def test_fx_none_propagation_and_pair_direction() -> None:
    assert simple_returns([1.0, None, 2.0, 3.0]) == [None, None, None, 0.5]
    assert to_base_returns([None, 0.1], [0.1, 0.1])[0] is None
    usdjpy = [150.0, 160.0, None]
    jpy_in_usd = base_per_local(usdjpy, "USDJPY", "JPY", "USD")
    assert jpy_in_usd[:2] == [1 / 150.0, 1 / 160.0] and jpy_in_usd[2] is None
    assert base_per_local([1.1], "EUR/USD", "EUR", "USD") == [1.1]
    with pytest.raises(ValueError, match="does not connect"):
        base_per_local([1.0], "EURUSD", "GBP", "USD")
    with pytest.raises(ValueError, match="same length"):
        to_base_prices([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="greater than -1"):
        local_returns_from_base([0.0], [-1.0])


# ------------------------------------------------------------------ (b) alignment

MON = date(2026, 1, 5)


def _ns(d: date) -> int:
    return day_ns(d)


def test_align_five_day_to_seven_day_with_staleness() -> None:
    week = [MON + timedelta(days=k) for k in range(14)]  # Mon .. Sun, Mon .. Sun
    timeline = [_ns(d) for d in week]
    wk = [d for d in week if d.weekday() < 5]
    equity = ([_ns(d) for d in wk], [100.0 + i for i in range(len(wk))])
    aligned = align_series({"EQ": equity}, FillPolicy(2), timeline)
    vals, stale, age = aligned.values["EQ"], aligned.stale["EQ"], aligned.age_days["EQ"]
    # Sat (index 5) and Sun (6): Friday's 104 filled, ages 1 and 2; Monday observed again
    assert vals[4] == 104.0 and not stale[4] and age[4] == 0
    assert vals[5] == 104.0 and stale[5] and age[5] == 1
    assert vals[6] == 104.0 and stale[6] and age[6] == 2
    assert vals[7] == 105.0 and not stale[7]
    # policy of 1 day: Sunday is older than the limit -> None, not flagged stale
    tight = align_series({"EQ": equity}, FillPolicy(1), timeline)
    assert tight.values["EQ"][5] == 104.0 and tight.values["EQ"][6] is None
    assert tight.stale["EQ"][6] is False and tight.age_days["EQ"][6] == 2
    none = align_series({"EQ": equity}, FillPolicy(0), timeline)
    assert none.values["EQ"][5] is None


def test_align_union_timeline_and_leading_gap_and_none_values() -> None:
    a = ([_ns(MON), _ns(MON + timedelta(days=1))], [1.0, None])
    b = ([_ns(MON + timedelta(days=1))], [5.0])
    out = align_series({"a": a, "b": b}, FillPolicy(3))
    assert out.timestamps == (_ns(MON), _ns(MON + timedelta(days=1)))
    assert out.values["a"] == [1.0, 1.0] and out.stale["a"] == [False, True]  # None -> gap
    assert out.values["b"] == [None, 5.0] and out.age_days["b"] == [None, 0]


def test_align_is_causal() -> None:
    days = [MON + timedelta(days=k) for k in range(10)]
    stamps = [_ns(d) for d in days]
    base = ([_ns(d) for d in days[::2]], [1.0, 2.0, 3.0, 4.0, 5.0])
    changed = (base[0], [1.0, 2.0, 3.0, 99.0, 99.0])  # perturb obs from index 3 (day 6) on
    p0 = align_series({"x": base}, FillPolicy(3), stamps).values["x"]
    p1 = align_series({"x": changed}, FillPolicy(3), stamps).values["x"]
    assert p0[:6] == p1[:6] and p0[6:] != p1[6:]


def test_panel_returns_do_not_treat_fills_as_observations() -> None:
    days = [MON + timedelta(days=k) for k in range(6)]  # Mon..Sat
    wk = days[:5]
    prices = ([_ns(d) for d in wk], [100.0, 102.0, 101.0, 103.0, 104.0])
    # timeline adds the Saturday plus following Monday; Monday has no price (holiday)
    timeline = [_ns(d) for d in [*days, days[0] + timedelta(days=7), days[0] + timedelta(days=8)]]
    panel = align_series({"p": prices}, FillPolicy(5), timeline)
    r = panel_returns(panel)["p"]
    assert r[0] is None and r[1] == pytest.approx(0.02)
    assert r[5] is None and r[6] is None and r[7] is None  # Sat/Mon/Tue are stale fills
    # real observation after a gap yields the multi-day return
    later = ([*prices[0], _ns(MON + timedelta(days=8))], [*prices[1], 110.0])
    panel2 = align_series({"p": later}, FillPolicy(5), timeline)
    assert panel_returns(panel2)["p"][7] == pytest.approx(110.0 / 104.0 - 1.0)


def test_compound_seven_day_returns_onto_weekdays() -> None:
    days = [MON + timedelta(days=k) for k in range(8)]  # Mon .. Mon
    rets = [None, 0.01, 0.02, -0.01, 0.03, 0.02, -0.02, 0.01]
    weekdays = [_ns(d) for d in days if d.weekday() < 5]  # Mon..Fri, Mon
    out = compound_to_timeline([_ns(d) for d in days], rets, weekdays)
    assert out[0] is None
    assert out[1] == pytest.approx(0.01) and out[4] == pytest.approx(0.03)
    # Monday window = Sat, Sun, Mon
    assert out[5] == pytest.approx(1.02 * 0.98 * 1.01 - 1.0)
    assert compound_to_timeline([], [], []) == []


# ------------------------------------------------------------------ (c) continuous futures


def test_quarterly_expiry_hand_dates() -> None:
    assert quarterly_expiry("ES", 2026, 12) == date(2026, 12, 18)  # third Friday
    assert quarterly_expiry("6E", 2026, 12) == date(2026, 12, 14)  # third Wed 16th - 2 bd
    assert quarterly_expiry("ZN", 2026, 3) == date(2026, 3, 20)  # last bd Mar 31 - 7 bd
    with pytest.raises(ValueError, match="no expiry rule"):
        quarterly_expiry("CL", 2026, 3)
    cycle = quarterly_contracts("ES", 2026, 2026)
    assert [s for s, _ in cycle] == ["ESH6", "ESM6", "ESU6", "ESZ6"]


def test_continuous_chain_difference_adjustment_and_roll_yield() -> None:
    carry = 0.04
    chain = synthetic_contract_chain(
        "ES", 3, date(2024, 1, 1), 420, spot0=5000.0, annual_vol=0.15, carry=carry
    )
    series = continuous_front(chain, adjust="difference")
    assert series.rolls
    by_symbol = {c.symbol: {b.day: b for b in c.bars} for c in chain}
    rows = series.rows
    # stitched price change == live contract's own change, rolls included
    for prev, cur in zip(rows, rows[1:], strict=False):
        live = by_symbol[cur.contract]
        assert prev.day in live  # the live contract (incl. on roll days) has the previous bar
        assert cur.close - prev.close == live[cur.day].close - live[prev.day].close
    # analytic roll ratio: F(T2)/F(T1) = exp(-carry * (T2 - T1) / 365) at the gap day
    expiry = {c.symbol: c.expiry for c in chain}
    for e in series.rolls:
        expected = math.exp(-carry * (expiry[e.to_contract] - expiry[e.from_contract]).days / 365.0)
        assert float(e.ratio) == pytest.approx(expected, rel=2e-4)
    bars = continuous_to_bars(series, "ES")
    assert len(bars) == len(rows) and bars[-1].close == rows[-1].close
    ratio = continuous_front(chain, adjust="ratio")
    assert len(ratio.rows) == len(rows)


# ------------------------------------------------------------------ (d) synthetic universe

START = date(2026, 1, 5)  # Monday
ALL = ("ES", "NQ", "ZN", "GC", "CL", "6E", "6J", "EURUSD", "BTCUSDT", "ETHUSDT")


def _ret(u: fd.GlobalUniverse, sym: str) -> dict[int, float]:
    return {t: r for t, r in zip(u.timestamps, u.returns[sym], strict=True) if r is not None}


def _stats(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


@pytest.fixture(scope="module")
def plain() -> fd.GlobalUniverse:
    return synthetic_global_universe(11, START, 4200, ALL, regime=None)


def test_generator_is_deterministic_and_subset_invariant(plain: fd.GlobalUniverse) -> None:
    again = synthetic_global_universe(11, START, 4200, ALL, regime=None)
    assert again.returns == plain.returns and again.carry == plain.carry
    assert again.funding == plain.funding and again.rates == plain.rates
    other = synthetic_global_universe(12, START, 300, ALL, regime=None)
    assert other.returns["ES"][1:60] != plain.returns["ES"][1:60]
    sub = synthetic_global_universe(11, START, 4200, ("ES", "BTCUSDT"), regime=None)
    assert sub.returns["ES"] == plain.returns["ES"]
    assert [b.close for b in sub.data.rows("ES")] == [b.close for b in plain.data.rows("ES")]


@pytest.mark.parametrize("sym", ALL)
def test_volatility_within_standard_error_of_target(plain: fd.GlobalUniverse, sym: str) -> None:
    ann = 365.0 if sym.endswith("USDT") else 252.0
    xs = list(_ret(plain, sym).values())
    _, sd = _stats(xs)
    target = plain.vol_targets[sym]
    se = target / math.sqrt(2.0 * len(xs))  # normal-sample SE of an annualised sd
    assert abs(sd * math.sqrt(ann) - target) < 4.0 * se


@pytest.mark.parametrize(
    ("a", "b"),
    [("ES", "NQ"), ("ES", "ZN"), ("ES", "BTCUSDT"), ("ZN", "GC"), ("6E", "EURUSD"), ("6E", "6J")],
)
def test_correlation_within_standard_error_of_target(
    plain: fd.GlobalUniverse, a: str, b: str
) -> None:
    ra, rb = _ret(plain, a), _ret(plain, b)
    common = sorted(set(ra) & set(rb))
    xa, xb = [ra[t] for t in common], [rb[t] for t in common]
    ma, sa = _stats(xa)
    mb, sb = _stats(xb)
    corr = sum((x - ma) * (y - mb) for x, y in zip(xa, xb, strict=True)) / (
        (len(common) - 1) * sa * sb
    )
    target = target_correlation(a, b)
    se = (
        (1.0 - target**2) / math.sqrt(len(common)) if target < 0.999 else 1e-3
    )  # shared underlying: only tick snapping separates them
    assert abs(corr - target) < 4.0 * se + 1e-9


def test_calendars_and_panels_share_one_timeline(plain: fd.GlobalUniverse) -> None:
    n = len(plain.timestamps)
    for panel in (plain.carry, plain.funding, plain.rates, plain.returns):
        assert all(len(v) == n for v in panel.values())
    assert len(plain.regimes) == n and set(plain.regimes) == {0}
    es_days = {
        t for t, p in zip(plain.timestamps, plain.returns["ES"], strict=True) if p is not None
    }
    assert all(date(1970, 1, 1) + timedelta(days=t // 86_400_000_000_000) >= START for t in es_days)
    btc_bars = {b.ts_ns for b in plain.data.rows("BTCUSDT")}
    es_bars = {b.ts_ns for b in plain.data.rows("ES")}
    assert es_bars < btc_bars and set(plain.data.timeline) == btc_bars
    assert len(btc_bars) == 4200
    saturday = day_ns(START + timedelta(days=5))
    i = plain.timestamps.index(saturday)
    assert plain.carry["ES"][i] is None and plain.funding["BTCUSDT"][i] is not None
    assert plain.rates["USD"][i] is not None


def test_carry_rates_and_funding_structure(plain: fd.GlobalUniverse) -> None:
    # FX carry = rate differential up to a small basis noise
    for sym, ccy in (("6E", "EUR"), ("EURUSD", "EUR"), ("6J", "JPY")):
        gaps = [
            c - (plain.rates[ccy][i] - plain.rates["USD"][i])  # type: ignore[operator]
            for i, c in enumerate(plain.carry[sym])
            if c is not None
        ]
        assert max(abs(g) for g in gaps) < 0.02
    assert set(plain.carry_in_price) == {"ES", "NQ", "ZN", "GC", "CL", "6E", "6J"}
    assert "EURUSD" not in plain.carry_in_price and set(plain.funding) == {"BTCUSDT", "ETHUSDT"}
    fund = [f for f in plain.funding["BTCUSDT"] if f is not None]
    assert 0.0 < sum(fund) / len(fund) < 0.001 and max(fund) <= 0.003 and min(fund) >= -0.003
    # funding rises with same-day returns (beta 0.01)
    r = plain.returns["BTCUSDT"]
    pairs = [
        (x, f)
        for x, f in zip(r, plain.funding["BTCUSDT"], strict=True)
        if x is not None and f is not None
    ]
    mx, my = sum(p[0] for p in pairs) / len(pairs), sum(p[1] for p in pairs) / len(pairs)
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    assert cov > 0.0
    # futures carry is earned in the price: mean ES return minus its zero-carry twin
    spy_like = synthetic_global_universe(11, START, 4200, ("ES", "SPY"), regime=None)
    d = [
        a - b
        for a, b in zip(spy_like.returns["ES"][1:], spy_like.returns["SPY"][1:], strict=True)
        if a is not None and b is not None
    ]  # type: ignore[operator]
    carry = [c for c in spy_like.carry["ES"] if c is not None]
    expected = sum(carry) / len(carry) / 252.0
    assert sum(d) / len(d) == pytest.approx(expected, abs=2e-4)


def test_regime_shocks_raise_stress_volatility_and_shift_correlation() -> None:
    reg = RegimeSpec()
    u = synthetic_global_universe(5, START, 9000, ("ES", "ZN"), regime=reg)
    assert 0.08 < sum(u.regimes) / len(u.regimes) < 0.26  # stationary stress share 1/6
    es = {t: r for t, r in zip(u.timestamps, u.returns["ES"], strict=True) if r is not None}
    state = dict(zip(u.timestamps, u.regimes, strict=True))
    calm = [r for t, r in es.items() if state[t] == 0]
    stress = [r for t, r in es.items() if state[t] == 1]
    ratio = _stats(stress)[1] / _stats(calm)[1]
    assert ratio == pytest.approx(reg.vol_mult, rel=0.2)
    # unconditional vol is normalised to the target
    ann = _stats(list(es.values()))[1] * math.sqrt(252)
    assert ann == pytest.approx(0.16, rel=0.12)
    zn = {t: r for t, r in zip(u.timestamps, u.returns["ZN"], strict=True) if r is not None}

    def corr(sel: int) -> float:
        ts = [t for t in es if t in zn and state[t] == sel]
        x, y = [es[t] for t in ts], [zn[t] for t in ts]
        mx, sx = _stats(x)
        my, sy = _stats(y)
        return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / (
            (len(x) - 1) * sx * sy
        )

    assert corr(1) < corr(0) < 0.05  # flight to quality: more negative in stress


def test_bars_are_valid_and_tick_snapped(plain: fd.GlobalUniverse) -> None:
    for sym in ("ES", "6J", "BTCUSDT"):
        tick = plain.instruments[sym].tick_size
        for b in plain.data.rows(sym)[:200]:
            assert b.low <= min(b.open, b.close) and b.high >= max(b.open, b.close)
            assert all(x % tick == 0 for x in (b.open, b.high, b.low, b.close))


def test_generator_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="periods"):
        synthetic_global_universe(1, START, 2)
    with pytest.raises(ValueError, match="unique"):
        synthetic_global_universe(1, START, 10, ("ES", "ES"))
    with pytest.raises(ValueError, match="annual_vol"):
        synthetic_global_universe(1, START, 10, ("ES",), annual_vol={"ES": -1.0})
    with pytest.raises(ValueError, match="unknown catalogue"):
        synthetic_global_universe(1, START, 10, ("NOPE",))
    with pytest.raises(ValueError, match="vol_mult"):
        RegimeSpec(vol_mult=0.5)


def test_funding_schedule_maps_daily_rate_to_three_settlements() -> None:
    u = synthetic_global_universe(2, START, 30, ("BTCUSDT",), regime=None)
    sched = funding_schedules(u)["BTCUSDT"]
    t0 = u.timestamps[3]
    events = sched.events(t0, t0 + 86_400_000_000_000)
    assert len(events) == 3
    assert float(sum(rate for _, rate in events)) == pytest.approx(
        u.funding["BTCUSDT"][3], abs=1e-15
    )  # type: ignore[arg-type]


class Hold(Strategy):
    name = "hold"

    def __init__(self, book: dict[str, D]) -> None:
        super().__init__()
        self._book = book
        self._done = False

    def on_start(self, ctx: Context) -> None:
        self._done = False

    def on_bar(self, ctx: Context) -> None:
        if not self._done:
            for symbol, qty in self._book.items():
                ctx.order(symbol, qty)
            self._done = True


def test_mixed_book_runs_through_backtest_with_correct_multipliers() -> None:
    syms = ("ES", "ZN", "GC", "6E", "BTCUSDT")
    u = synthetic_global_universe(21, START, 60, syms)
    book = {"ES": D(2), "ZN": D(-3), "GC": D(1), "6E": D(2), "BTCUSDT": D("0.5")}
    cash = D(1_000_000)
    cfg = u.backtest_config(initial_cash=cash, cost=ZeroCost())
    result = run_backtest(u.data, u.instruments, Hold(book), cfg)
    assert {f.symbol for f in result.fills} == set(syms)
    expected = D(0)
    for f in result.fills:
        last = u.data.rows(f.symbol)[-1].close
        expected += f.signed_quantity * (last - f.price) * u.instruments[f.symbol].multiplier
    assert expected != 0
    # margined settlement: variation moves cash, equity = initial + PnL (no fees)
    assert result.equity[-1] == cash + expected
    assert result.cash[-1] == cash + expected
    # multipliers matter: ES 50, ZN 1000, GC 100, 6E 125,000, perp 1
    assert [u.instruments[s].multiplier for s in syms] == [D(50), D(1000), D(100), D(125000), D(1)]
    assert all(e.kind == "variation" for e in result.ledger)
    assert {e.symbol for e in result.ledger} == set(syms)


# ------------------------------------------------------------------ (e) French library parser

SYNTHETIC_FRENCH = """\
This is a SYNTHETIC test file in the Fama/French library layout (no library data).
It was created by a unit test.  Missing data are indicated by -99.99 or -999.

,Mkt-RF,SMB,HML,RF
192607,    2.96,   -2.56,   -2.43,    0.22
192608,    2.64,   -1.17,    3.82,    0.25
192609,    0.36,   -1.40,    0.13,  -99.99
192610,-999,    0.50,    1.00,    0.30

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
1927,   29.47,   -2.46,   -3.76,    3.12
1928,   35.39,    4.59,   -6.04,    3.56

 Daily Factors
,Mkt-RF,SMB,HML,RF
19260701,    0.10,   -0.25,   -0.27,    0.009
19260702,    0.45,   -0.33,   -0.06,  -99.99

Copyright 2099 Nobody.  Synthetic.
"""


def test_french_parser_blocks_sentinels_and_percent() -> None:
    f = parse_french_csv(SYNTHETIC_FRENCH)
    assert len(f.preamble) == 2 and f.preamble[0].startswith("This is a SYNTHETIC")
    assert [b.frequency for b in f.blocks] == ["monthly", "annual", "daily"]
    m = f.block("monthly")
    assert m.columns == ("Mkt-RF", "SMB", "HML", "RF") and m.title == ""
    assert m.periods == (192607, 192608, 192609, 192610)
    assert m.dates[0] == date(1926, 7, 31) and m.dates[3] == date(1926, 10, 31)
    assert m.data["Mkt-RF"][:3] == pytest.approx([0.0296, 0.0264, 0.0036])
    assert m.data["RF"][2] is None and m.data["Mkt-RF"][3] is None  # -99.99 and -999
    a = f.block("annual")
    assert a.title == "Annual Factors: January-December" and a.dates == (
        date(1927, 12, 31),
        date(1928, 12, 31),
    )
    assert a.data["Mkt-RF"] == pytest.approx([0.2947, 0.3539])
    d = f.block("daily")
    assert d.dates[0] == date(1926, 7, 1) and d.data["RF"][0] == pytest.approx(0.00009)
    assert d.data["RF"][1] is None
    assert f.footer == ("Copyright 2099 Nobody.  Synthetic.",)
    raw = parse_french_csv(SYNTHETIC_FRENCH, to_decimal=False).block("monthly")
    assert raw.data["Mkt-RF"][0] == 2.96


def test_french_round_trip() -> None:
    f = parse_french_csv(SYNTHETIC_FRENCH)
    text = format_french_csv(f, decimals=3)
    g = parse_french_csv(text)
    assert [b.frequency for b in g.blocks] == [b.frequency for b in f.blocks]
    for b0, b1 in zip(f.blocks, g.blocks, strict=True):
        assert (b0.title, b0.columns, b0.periods, b0.dates) == (
            b1.title,
            b1.columns,
            b1.periods,
            b1.dates,
        )
        for c in b0.columns:
            for x, y in zip(b0.data[c], b1.data[c], strict=True):
                assert (x is None) == (y is None)
                if x is not None:
                    assert abs(x - y) < 1e-12  # type: ignore[operator]
    assert g.preamble == f.preamble and g.footer == f.footer
    synthetic = FrenchFile(
        ("pre",),
        (FrenchBlock("T", "monthly", ("A",), (200001,), (date(2000, 1, 31),), {"A": [0.0123]}),),
    )
    assert parse_french_csv(format_french_csv(synthetic)).blocks[0].data["A"] == [0.0123]


def test_french_parser_rejects_malformed_input() -> None:
    with pytest.raises(ValueError, match="no data block"):
        parse_french_csv("just text\nmore text\n")
    with pytest.raises(ValueError, match="header"):
        parse_french_csv("192607,1.0,2.0\n")
    with pytest.raises(ValueError, match="2 values but 3 columns"):
        parse_french_csv(",A,B,C\n192607,1.0,2.0\n")
    with pytest.raises(ValueError, match="not a number"):
        parse_french_csv(",A\n192607,abc\n")
    with pytest.raises(ValueError, match="invalid period"):
        parse_french_csv(",A\n192613,1.0\n")
    with pytest.raises(ValueError, match="mixed period"):
        parse_french_csv(",A\n192607,1.0\n1927,2.0\n")


def test_french_downloader_uses_cache_and_never_touches_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("network must not be used")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    cached = tmp_path / "F-F_Test.csv"
    cached.write_text(SYNTHETIC_FRENCH, encoding="latin-1")
    assert download_french("F-F_Test", tmp_path) == cached
    assert fd.load_french("F-F_Test", tmp_path).block("annual").periods == (1927, 1928)
    with pytest.raises(ValueError, match="file stem"):
        download_french("../evil", tmp_path)
    with pytest.raises(ValueError, match="https"):
        download_french("X", tmp_path, base_url="http://example.com/")
    with pytest.raises(ValueError, match="timeout"):
        download_french("X", tmp_path, timeout=0)


def test_french_downloader_fetch_path_with_stubbed_urlopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F-F_Test.csv", SYNTHETIC_FRENCH)
    seen: dict[str, object] = {}

    class Response(io.BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def fake(request: urllib.request.Request, timeout: float) -> Response:
        seen["url"], seen["timeout"] = request.full_url, timeout
        return Response(buf.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    path = download_french("F-F_Test", tmp_path / "cache", timeout=5.0)
    assert seen == {"url": f"{fd.FRENCH_BASE_URL}F-F_Test_CSV.zip", "timeout": 5.0}
    assert parse_french_csv(path.read_text()).block("monthly").periods[0] == 192607
