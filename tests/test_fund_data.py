"""Global data layer: FX identity, calendar alignment, continuous futures, synthetic universe,
French parser (synthetic file only: no library data is used or shipped)."""

from __future__ import annotations

import io
import math
import random
import urllib.request
import zipfile
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.futures_lifecycle import FuturesConfig
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import AssetClass, Bar, Instrument, from_ns, to_ns
from vietquant.data.bars import MarketData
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
    first_position_day,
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
from vietquant.fund.universe import cme_rules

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


def test_quarterly_expiry_skips_exchange_holidays() -> None:
    # Friday 2026-06-19 is Juneteenth: ESM6 stopped trading on Thursday 18 June
    assert quarterly_expiry("ES", 2026, 6) == date(2026, 6, 18)
    # Good Friday 2008-03-21: CME advisory Q2008-056 moved ESH8 to Thursday 20 March
    assert quarterly_expiry("ES", 2008, 3) == date(2008, 3, 20)
    # ZN: last business day 2024-03-28 (Good Friday 29th), seven business days earlier is 19 Mar
    assert quarterly_expiry("ZN", 2024, 3) == date(2024, 3, 19)
    # ZN Dec 2025: 31 Dec, then 30, 29, 26, 24, 23, 22, 19 (Christmas skipped)
    assert quarterly_expiry("ZN", 2025, 12) == date(2025, 12, 19)
    # ZF and ZT trade until the last business day of the month (CBOT chapters 20 and 21)
    assert quarterly_expiry("ZT", 2026, 3) == date(2026, 3, 31)
    assert quarterly_expiry("ZF", 2024, 3) == date(2024, 3, 28)


def test_treasury_chain_rolls_before_the_first_position_day() -> None:
    # two business days before Friday 1 March 2024, the first business day of the delivery month
    assert first_position_day("ZN", 2024, 3) == date(2024, 2, 28)
    assert first_position_day("ES", 2024, 3) is None  # cash settled
    chain = synthetic_contract_chain("ZN", 1, date(2023, 10, 2), 200)
    series = continuous_front(chain, days_before=1)
    # last close a long may hold: Tue 27 Feb; one session earlier the series is on ZNM4
    znh4 = [r.day for r in series.rows if r.contract == "ZNH4"]
    assert max(znh4) == date(2024, 2, 23)
    roll = next(e for e in series.rolls if e.from_contract == "ZNH4")
    assert (roll.day, roll.to_contract) == (date(2024, 2, 26), "ZNM4")
    # an equity-index chain still rolls by its last trading day
    es = continuous_front(synthetic_contract_chain("ES", 1, date(2023, 10, 2), 200))
    assert max(r.day for r in es.rows if r.contract == "ESH4") == date(2024, 3, 13)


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


def _previous_bar(u: fd.GlobalUniverse, sym: str) -> dict[int, int]:
    stamps = [b.ts_ns for b in u.data.rows(sym)]
    return dict(zip(stamps[1:], stamps[:-1], strict=True))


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
    pa, pb = _previous_bar(plain, a), _previous_bar(plain, b)
    # returns over the same span: a holiday of one venue folds two days into its next return
    common = sorted(t for t in set(ra) & set(rb) if pa.get(t) == pb.get(t))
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


def test_funding_settles_on_the_utc_eight_hour_marks_after_each_close() -> None:
    u = synthetic_global_universe(2, START, 30, ("BTCUSDT",), regime=None)
    close = u.timestamps[3]
    assert close == to_ns(datetime(2026, 1, 8, 22, tzinfo=UTC))  # Thursday's 22:00 UTC close
    events = funding_schedules(u)["BTCUSDT"].events(close, close + 86_400_000_000_000)
    marks = [to_ns(datetime(2026, 1, 9, hour, tzinfo=UTC)) for hour in (0, 8, 16)]
    assert [t for t, _ in events] == marks
    assert all(rate != 0 for _, rate in events)  # the panel's rate, not the schedule default


def test_every_member_venue_dates_the_daily_stamp_on_its_own_date() -> None:
    zones = [ZoneInfo(z) for z in ("America/New_York", "America/Chicago", "UTC")]
    for day in (date(2026, 1, 12), date(2026, 3, 9), date(2026, 7, 13), date(2026, 11, 2)):
        moment = from_ns(day_ns(day))
        assert moment == datetime(day.year, day.month, day.day, 22, tzinfo=UTC)
        assert all(moment.astimezone(z).date() == day for z in zones)


class EveryBar(Strategy):
    name = "every_bar"

    def __init__(self, symbol: str) -> None:
        super().__init__()
        self.symbol = symbol

    def on_bar(self, ctx: Context) -> None:
        ctx.order(self.symbol, D(1))


def test_us_etf_fills_on_mondays_across_the_spring_dst_change() -> None:
    # March 2026 has no NYSE holiday; New York moves to EDT on Sunday 8 March
    first = date(2026, 3, 2)
    u = synthetic_global_universe(3, first, 28, ("SPY",), regime=None)
    result = run_backtest(
        u.data,
        u.instruments,
        EveryBar("SPY"),
        u.backtest_config(initial_cash=D(10**9), cost=ZeroCost()),
    )
    weekdays = [d for d in (first + timedelta(days=k) for k in range(28)) if d.weekday() < 5]
    filled = [from_ns(f.ts_ns).date() for f in result.fills]
    assert filled == weekdays[1:]  # each order fills on the next session
    assert [d for d in filled if d.weekday() == 0] == [
        date(2026, 3, 9),
        date(2026, 3, 16),
        date(2026, 3, 23),
    ]
    assert not any("daily bar(s)" in w for w in result.warnings)


def test_synthetic_bars_skip_the_days_each_venue_is_closed() -> None:
    first = date(2024, 1, 1)
    u = synthetic_global_universe(4, first, 366, ("ES", "SPY", "BTCUSDT"), regime=None)
    days = {s: [from_ns(b.ts_ns).date() for b in u.data.rows(s)] for s in ("ES", "SPY", "BTCUSDT")}
    weekdays = [d for d in (first + timedelta(days=k) for k in range(366)) if d.weekday() < 5]
    good_friday, july_3, july_5 = date(2024, 3, 29), date(2024, 7, 3), date(2024, 7, 5)
    nyse_closed = {date(2024, 1, 1), date(2024, 1, 15), date(2024, 2, 19), good_friday,
                   date(2024, 5, 27), date(2024, 6, 19), date(2024, 7, 4), date(2024, 9, 2),
                   date(2024, 11, 28), date(2024, 12, 25)}  # fmt: skip
    assert days["SPY"] == [d for d in weekdays if d not in nyse_closed]
    assert good_friday not in days["ES"] and date(2024, 4, 1) in days["ES"]
    assert len(days["BTCUSDT"]) == 366 and good_friday in days["BTCUSDT"]  # crypto never closes
    # the first SPY bar (2 January) is flat, and the return over 4 July matches the two closes
    spy = {from_ns(b.ts_ns).date(): b for b in u.data.rows("SPY")}
    assert spy[date(2024, 1, 2)].open == spy[date(2024, 1, 2)].close
    assert spy[july_5].open == spy[july_3].close
    i = u.timestamps.index(day_ns(july_5))
    move = float(spy[july_5].close / spy[july_3].close) - 1.0
    assert u.returns["SPY"][i] == pytest.approx(move, abs=1e-4)
    assert u.returns["SPY"][u.timestamps.index(day_ns(date(2024, 7, 4)))] is None
    # the engine, which checks every daily bar against the venue's calendar, finds none closed
    for symbol in ("ES", "SPY", "BTCUSDT"):
        result = run_backtest(
            u.data,
            u.instruments,
            EveryBar(symbol),
            u.backtest_config(initial_cash=D(10**12), cost=ZeroCost()),
        )
        assert not any("daily bar(s)" in w for w in result.warnings), symbol


def test_cme_settlement_of_a_trade_date_moves_that_dates_bar() -> None:
    days = [date(2026, 3, 9) + timedelta(days=k) for k in range(5)]  # Monday .. Friday
    closes = [D(5000), D(5010), D(5020), D(5030), D(5040)]
    bars, prev = [], closes[0]
    for day, close in zip(days, closes, strict=True):
        high, low = max(prev, close), min(prev, close)
        bars.append(Bar("ES", day_ns(day), prev, high, low, close, D(1000)))
        prev = close
    cfg = BacktestConfig(
        initial_cash=D(1_000_000),
        cost=ZeroCost(),
        markets={"ES": cme_rules("ES")},
        max_leverage=D(5),
        futures=FuturesConfig(settle_prices={"ES": {date(2026, 3, 11): D(5100)}}),
    )
    es = Instrument("ES", AssetClass.FUTURE, "USD", D("0.25"), D(1), D(50))
    result = run_backtest(MarketData.from_bars(bars), {"ES": es}, Hold({"ES": D(1)}), cfg)
    # one contract bought at Tuesday's open 5000, x50: settlements 5010 (Tue), 5100 (the given
    # Wednesday price), 5030 (Thu), 5040 (Fri)
    variation = [e.amount for e in result.ledger if e.kind == "variation"]
    assert variation == [D(500), D(4500), D(-3500), D(500)]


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
