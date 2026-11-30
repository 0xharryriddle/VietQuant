"""Tests for vietquant.fund.factors: FF 2x3 sorts, momentum, BAB, QMJ, generic sorts."""

from __future__ import annotations

import datetime as dt
import math
import random
import statistics
from fractions import Fraction

import pytest

from vietquant.fund.factors import (
    CharacteristicsPanel,
    bab_betas,
    bab_factor,
    bab_portfolio,
    characteristic_sort,
    fama_french_factors,
    long_short_spread,
    momentum_factor,
    momentum_signal,
    month_end_indices,
    qmj_factor,
    quality_score,
    quality_series,
    quantile,
    rank_zscore,
    shrunk_beta,
    size_sort_factor,
    ts_beta,
    two_by_three_spreads,
)


# --------------------------------------------------------------------------- fixtures
def month_ends(n: int, start_year: int = 2000) -> list[dt.date]:
    out = []
    y, m = start_year, 1
    for _ in range(n):
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append(dt.date(ny, nm, 1) - dt.timedelta(days=1))
        y, m = ny, nm
    return out


def random_panel(
    seed: int, n_assets: int, n: int, *, start_year: int = 2000
) -> CharacteristicsPanel:
    rng = random.Random(seed)
    dates = month_ends(n, start_year)
    names = [f"A{k:02d}" for k in range(n_assets)]
    ret: dict = {}
    cap: dict = {}
    bm: dict = {}
    op: dict = {}
    inv: dict = {}
    exch: dict = {}
    for a in names:
        c0 = math.exp(rng.gauss(4.0, 1.0))
        ret[a] = [rng.gauss(0.008, 0.06) for _ in range(n)]
        cap[a] = [c0 * math.exp(rng.gauss(0, 0.2)) for _ in range(n)]
        bm[a] = [rng.gauss(0.8, 0.5) for _ in range(n)]
        op[a] = [rng.gauss(0.2, 0.15) for _ in range(n)]
        inv[a] = [rng.gauss(0.1, 0.2) for _ in range(n)]
        exch[a] = ["NYSE" if rng.random() < 0.5 else "NASDAQ"] * n
    return CharacteristicsPanel(dates, ret, cap, bm, op, inv, exch)


def perturbed(panel: CharacteristicsPanel, t: int, seed: int = 99) -> CharacteristicsPanel:
    """Same panel with every data point at index > t replaced by different random numbers."""
    rng = random.Random(seed)

    def tweak(table, fn):
        return {a: s[: t + 1] + [fn(v) for v in s[t + 1 :]] for a, s in table.items()}

    return CharacteristicsPanel(
        panel.dates,
        tweak(panel.returns, lambda v: rng.gauss(0.0, 0.2)),
        tweak(panel.market_cap, lambda v: v * rng.uniform(0.1, 10)),
        tweak(panel.book_to_market, lambda v: rng.gauss(0, 3)),
        tweak(panel.operating_profitability, lambda v: rng.gauss(0, 3)),
        tweak(panel.investment, lambda v: rng.gauss(0, 3)),
        tweak(panel.exchange, lambda v: "NYSE" if rng.random() < 0.5 else "AMEX"),
    )


# --------------------------------------------------------------------------- oracles
def test_f1_f2_ts_beta_and_shrinkage():
    # Frazzini-Pedersen (2014) Eqs. 14-15, [C] hand arithmetic from the formulas.
    assert ts_beta(0.40, 0.20, 0.8) == pytest.approx(1.6, abs=1e-12)
    assert shrunk_beta(1.6) == pytest.approx(1.36, abs=1e-12)
    assert ts_beta(0.30, 0.15, 0.5) == pytest.approx(1.0, abs=1e-12)
    assert shrunk_beta(1.0) == pytest.approx(1.0, abs=1e-12)
    assert shrunk_beta(0.5, shrinkage=0.6, prior_beta=1.0) == pytest.approx(0.7)


def test_f3_bab_leverage_matches_paper_example():
    # beta_L = 0.7, beta_H = 1.4 -> long 1/0.7 = 1.4286, short 1/1.4 = 0.7143, net beta 0.
    p = bab_portfolio({"L": 0.7, "M": 1.05, "H": 1.4})
    assert p.beta_low == pytest.approx(0.7) and p.beta_high == pytest.approx(1.4)
    assert sum(p.long.values()) == pytest.approx(1 / 0.7, abs=1e-12)
    assert sum(p.short.values()) == pytest.approx(1 / 1.4, abs=1e-12)
    assert p.ex_ante_beta == pytest.approx(0.0, abs=1e-14)
    assert p.low_weights == {"L": pytest.approx(1.0)}


def test_f4_bab_rank_weights_five_assets():
    # Ranks 1..5, zbar 3, deviations -2,-1,0,1,2, k = 2/6 = 1/3 (Eq. 16; same shape as E4).
    betas = {"a": 0.5, "b": 0.8, "c": 1.0, "d": 1.2, "e": 1.9}
    p = bab_portfolio(betas)
    assert p.low_weights == {"a": pytest.approx(2 / 3), "b": pytest.approx(1 / 3)}
    assert p.high_weights == {"d": pytest.approx(1 / 3), "e": pytest.approx(2 / 3)}
    assert "c" not in p.low_weights and "c" not in p.high_weights
    assert sum(p.low_weights.values()) == pytest.approx(1.0)
    assert sum(p.high_weights.values()) == pytest.approx(1.0)
    assert p.beta_low == pytest.approx(2 / 3 * 0.5 + 1 / 3 * 0.8)
    assert p.beta_high == pytest.approx(1 / 3 * 1.2 + 2 / 3 * 1.9)


def test_bab_rank_weights_ties_share_average_rank():
    p = bab_portfolio({"a": 0.5, "b": 1.0, "c": 1.0, "d": 1.5})
    # ranks 1, 2.5, 2.5, 4 -> zbar 2.5 -> b, c carry zero weight
    assert set(p.low_weights) == {"a"} and set(p.high_weights) == {"d"}


def test_f5_smb_hml_from_six_portfolios():
    # SL=1 SM=2 SH=3 BL=0.5 BM=1 BH=2 (%): SMB = 2 - 3.5/3 = 0.8333, HML = 2.5 - 0.75 = 1.75.
    six = {"S/Low": 1, "S/Mid": 2, "S/High": 3, "B/Low": 0.5, "B/Mid": 1, "B/High": 2}
    smb, hml = two_by_three_spreads(six)
    assert smb == pytest.approx(0.8333333333333, abs=1e-12)
    assert hml == pytest.approx(1.75, abs=1e-12)


def test_quantile_type7_and_rank_zscore_oracle():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert quantile(list(range(1, 12)), 0.3) == pytest.approx(4.0)
    z = rank_zscore({"a": 10.0, "b": 20.0, "c": 30.0, "d": None})
    assert z["d"] is None
    s = math.sqrt(2 / 3)  # population std of ranks 1,2,3
    assert z["a"] == pytest.approx(-1 / s) and z["b"] == 0.0 and z["c"] == pytest.approx(1 / s)
    assert rank_zscore({"a": 1.0, "b": 1.0}) == {"a": 0.0, "b": 0.0}


# --------------------------------------------------------------------------- naive 2x3
def exact_pct(xs, p):
    """Type-7 percentile in exact rational arithmetic (no float noise at order statistics)."""
    xs = sorted(Fraction(x) for x in xs)
    pos = (len(xs) - 1) * p
    k = pos.numerator // pos.denominator
    hi = min(k + 1, len(xs) - 1)
    return xs[k] + (pos - k) * (xs[hi] - xs[k])


def naive_2x3(panel, i, f, june_f=None, weighting="value"):
    """Independent re-derivation of one holding period by explicit loops (statistics module)."""
    assets = list(panel.returns)
    form = f if june_f is None else june_f
    rows = []
    for a in assets:
        c = panel.market_cap[a][form]
        x = panel.book_to_market[a][form]
        if c is None or x is None or x <= 0:
            continue
        rows.append((a, c, x, panel.exchange[a][form]))
    nyse = [r for r in rows if r[3] == "NYSE"]
    med = exact_pct([r[1] for r in nyse], Fraction(1, 2))
    lo = exact_pct([r[2] for r in nyse], Fraction(3, 10))
    hi = exact_pct([r[2] for r in nyse], Fraction(7, 10))
    six = {}
    for s in ("S", "B"):
        for b in ("Low", "Mid", "High"):
            num = den = 0.0
            for a, c, x, _ in rows:
                size = "S" if Fraction(c) <= med else "B"
                bk = "Low" if Fraction(x) <= lo else ("High" if Fraction(x) > hi else "Mid")
                if (size, bk) != (s, b):
                    continue
                # buy-and-hold simulation from formation to the holding period
                value = c if weighting == "value" else 1.0
                for k in range(form + 1, i):
                    value *= 1.0 + panel.returns[a][k]
                num += value * panel.returns[a][i]
                den += value
            six[f"{s}/{b}"] = num / den
    smb = (six["S/Low"] + six["S/Mid"] + six["S/High"]) / 3 - (
        six["B/Low"] + six["B/Mid"] + six["B/High"]
    ) / 3
    hml = (six["S/High"] + six["B/High"]) / 2 - (six["S/Low"] + six["B/Low"]) / 2
    return six, smb, hml


def test_monthly_2x3_matches_naive_loop():
    panel = random_panel(1, 45, 8)
    res = size_sort_factor(panel, panel.book_to_market, require_positive=True)
    assert res.spread[0] is None and res.smb[0] is None
    for i in range(1, 8):
        six, smb, hml = naive_2x3(panel, i, i - 1)
        for k, v in six.items():
            assert res.portfolios[k][i] == pytest.approx(v, abs=1e-12)
        assert res.smb[i] == pytest.approx(smb, abs=1e-12)
        assert res.spread[i] == pytest.approx(hml, abs=1e-12)


@pytest.mark.parametrize("weighting", ["value", "equal"])
def test_june_rebalance_2x3_matches_naive_loop(weighting):
    panel = random_panel(2, 50, 30, start_year=2000)  # Jan 2000 .. Jun 2002
    ff = fama_french_factors(panel, factors=("HML",), rebalance="june", weighting=weighting)
    june = [i for i, d in enumerate(panel.dates) if d.month == 6]
    assert june[0] == 5
    for i in range(30):
        prior = [j for j in june if j < i]
        if not prior:
            assert ff.factors["HML"][i] is None and ff.factors["SMB"][i] is None
            continue
        _, smb, hml = naive_2x3(panel, i, i - 1, june_f=prior[-1], weighting=weighting)
        assert ff.factors["HML"][i] == pytest.approx(hml, abs=1e-12)
        assert ff.factors["SMB"][i] == pytest.approx(smb, abs=1e-12)


def test_five_factor_definitions_and_signs():
    panel = random_panel(3, 60, 12)
    ff = fama_french_factors(panel, rebalance="monthly")
    op = size_sort_factor(panel, panel.operating_profitability)
    inv = size_sort_factor(panel, panel.investment)
    bm = size_sort_factor(panel, panel.book_to_market, require_positive=True)
    for i in range(1, 12):
        assert ff.factors["RMW"][i] == pytest.approx(op.spread[i], abs=1e-15)
        assert ff.factors["CMA"][i] == pytest.approx(-inv.spread[i], abs=1e-15)  # low - high
        assert ff.factors["HML"][i] == pytest.approx(bm.spread[i], abs=1e-15)
        assert ff.factors["SMB"][i] == pytest.approx(
            (bm.smb[i] + op.smb[i] + inv.smb[i]) / 3, abs=1e-15
        )


def test_nyse_breakpoints_differ_from_all_stock_breakpoints_and_filter():
    # 11 NYSE stocks with B/M 1..11 -> median cap/30/70 from NYSE only; small caps are non-NYSE.
    dates = month_ends(2)
    names = [f"N{k}" for k in range(11)] + [f"Q{k}" for k in range(20)]
    cap = {a: [100.0 + k] * 2 for k, a in enumerate(names)}
    for k in range(11, 31):
        cap[names[k]] = [1.0 + k] * 2  # tiny non-NYSE
    bm = {a: [float(k + 1) if k < 11 else 50.0 + k] * 2 for k, a in enumerate(names)}
    ex = {a: ["NYSE" if k < 11 else "NASDAQ"] * 2 for k, a in enumerate(names)}
    ret = {a: [0.0, 0.01 * (1 + k % 3)] for k, a in enumerate(names)}
    panel = CharacteristicsPanel(dates, ret, cap, bm, {}, {}, ex)
    nyse = size_sort_factor(panel, bm)
    allb = size_sort_factor(panel, bm, breakpoints="all")
    # NYSE: 30th/70th pct of 1..11 = 4 / 8; all 20 NASDAQ stocks (B/M >= 61) are High
    assert nyse.counts["S/High"][1] + nyse.counts["B/High"][1] == 3 + 20
    assert nyse.counts["S/Low"][1] + nyse.counts["B/Low"][1] == 4
    assert allb.counts["S/High"][1] + allb.counts["B/High"][1] != 23
    with pytest.raises(ValueError, match="reference assets"):
        size_sort_factor(panel, bm, breakpoints="nyse", nyse_label="NYSE_MISSING")


def test_negative_book_to_market_excluded_from_hml():
    panel = random_panel(4, 40, 4)
    bm = {a: list(s) for a, s in panel.book_to_market.items()}
    bm["A00"][1] = -2.0
    res = size_sort_factor(panel, bm, require_positive=True)
    total = sum(res.counts[k][2] for k in res.counts)
    clean = size_sort_factor(panel, panel.book_to_market, require_positive=True)
    assert total == sum(clean.counts[k][2] for k in clean.counts) - 1


# --------------------------------------------------------------------------- generic sort
def test_characteristic_sort_quintiles_oracle_and_spread():
    dates = month_ends(2)
    names = [f"S{k}" for k in range(1, 11)]
    x = {a: [float(k + 1)] * 2 for k, a in enumerate(names)}  # 1..10
    cap = {a: [1.0 + k] * 2 for k, a in enumerate(names)}
    ret = {a: [0.0, 0.01 * (k + 1)] for k, a in enumerate(names)}
    panel = CharacteristicsPanel(dates, ret, cap)
    # type-7 quantiles of 1..10: 2.8, 4.6, 6.4, 8.2 -> buckets {1,2},{3,4},{5,6},{7,8},{9,10}
    eq = characteristic_sort(panel, x, n_portfolios=5, weighting="equal")
    assert [p[1] for p in eq.portfolios] == [
        pytest.approx(v) for v in (0.015, 0.035, 0.055, 0.075, 0.095)
    ]
    assert eq.spread[1] == pytest.approx(0.08)
    assert eq.spread[0] is None and eq.counts[0][1] == 2
    vw = characteristic_sort(panel, x, n_portfolios=5, weighting="value")
    # bucket {9,10}: caps 9,10 returns .09,.10 -> (9*.09+10*.10)/19
    assert vw.portfolios[4][1] == pytest.approx((9 * 0.09 + 10 * 0.10) / 19)
    assert long_short_spread([1.0, None], [0.5, 1.0]) == [0.5, None]


# --------------------------------------------------------------------------- momentum
def test_momentum_signal_12_2_window():
    r = [0.01 * (k + 1) for k in range(14)]
    sig = momentum_signal({"a": r})["a"]
    assert sig[10] is None  # needs 12 returns
    # at j=12: months j-11..j-1 = r[1..11], skipping r[12]
    expect = math.prod(1 + v for v in r[1:12]) - 1
    assert sig[12] == pytest.approx(expect, abs=1e-15)
    assert sig[11] == pytest.approx(math.prod(1 + v for v in r[0:11]) - 1, abs=1e-15)
    miss = list(r)
    miss[5] = None
    assert momentum_signal({"a": miss})["a"][12] is None
    assert momentum_signal({"a": r}, lookback=3, skip=0)["a"][5] == pytest.approx(
        math.prod(1 + v for v in r[3:6]) - 1
    )
    with pytest.raises(ValueError, match="lookback"):
        momentum_signal({"a": r}, lookback=2, skip=2)


def test_momentum_factor_matches_size_sort_on_signal():
    panel = random_panel(5, 60, 20)
    umd = momentum_factor(panel)
    sig = momentum_signal(panel.returns)
    ref = size_sort_factor(panel, sig)
    assert umd.spread == ref.spread
    assert all(v is None for v in umd.spread[:12])
    assert umd.spread[13] is not None


# --------------------------------------------------------------------------- QMJ
def test_quality_score_composite_oracle():
    comp = {
        "roe": {"a": 1.0, "b": 2.0, "c": 3.0},
        "gm": {"a": 3.0, "b": 2.0, "c": 1.0},
        "safe": {"a": 1.0, "b": 3.0, "c": 2.0},
    }
    # groups: profitability = {roe, gm} cancel exactly (z's opposite) -> all zero -> tied ->
    # z=0 for everyone; safety then decides: ranks of safe 1,3,2.
    q = quality_score(comp, {"prof": ["roe", "gm"], "safety": ["safe"]})
    s = math.sqrt(2 / 3)
    assert q["a"] == pytest.approx(-1 / s) and q["b"] == pytest.approx(1 / s) and q["c"] == 0.0
    # asset missing every safety measure is dropped
    comp2 = {**comp, "safe": {"a": 1.0, "b": 3.0, "c": None}}
    q2 = quality_score(comp2, {"prof": ["roe", "gm"], "safety": ["safe"]})
    assert q2["c"] is None and q2["a"] < q2["b"]
    with pytest.raises(ValueError, match="unknown components"):
        quality_score(comp, {"g": ["nope"]})


def test_qmj_factor_recovers_planted_quality_premium():
    rng = random.Random(7)
    n, n_assets = 120, 200
    dates = month_ends(n)
    names = [f"Q{k:03d}" for k in range(n_assets)]
    prof = {a: [rng.gauss(0, 1)] * n for a in names}  # persistent profitability
    safe = {a: [rng.gauss(0, 1)] * n for a in names}
    comps = {"prof": prof, "safe": safe}
    qs = quality_series(comps)
    cap = {a: [math.exp(rng.gauss(4, 0.8))] * n for a in names}
    lam = 0.003  # planted monthly premium per unit of (prof + safe)/2
    ret = {
        a: [0.005 + lam * (prof[a][0] + safe[a][0]) + rng.gauss(0, 0.04) for _ in range(n)]
        for a in names
    }
    ex = {a: ["NYSE" if k % 2 == 0 else "NASDAQ" for k in [int(a[1:])]] * n for a in names}
    panel = CharacteristicsPanel(dates, ret, cap, exchange=ex)
    res = qmj_factor(panel, qs, weighting="equal")
    vals = [v for v in res.spread if v is not None]
    mean = statistics.fmean(vals)
    t = mean / (statistics.stdev(vals) / math.sqrt(len(vals)))
    assert mean > 0.0 and t > 4.0


# --------------------------------------------------------------------------- planted premia
def planted_panel(seed: int, n: int = 240, n_assets: int = 400):
    rng = random.Random(seed)
    dates = month_ends(n)
    names = [f"P{k:03d}" for k in range(n_assets)]
    z = {a: math.sqrt(3) * (2 * rng.random() - 1) for a in names}  # B/M loading, unit variance
    zs = {a: rng.gauss(0, 1) for a in names}  # size
    zi = {a: rng.gauss(0, 1) for a in names}  # investment: no premium (placebo)
    zp = {a: math.sqrt(3) * (2 * rng.random() - 1) for a in names}  # profitability
    cap0 = {a: math.exp(1.0 * zs[a] + 5) for a in names}
    c_v, c_p, c_s = 0.002, 0.0015, 0.001
    ret = {
        a: [0.004 + c_v * z[a] + c_p * zp[a] - c_s * zs[a] + rng.gauss(0, 0.04) for _ in range(n)]
        for a in names
    }
    ex = {a: ["NYSE" if rng.random() < 0.5 else "NASDAQ"] * n for a in names}
    panel = CharacteristicsPanel(
        dates,
        ret,
        {a: [cap0[a]] * n for a in names},
        {a: [math.exp(z[a])] * n for a in names},  # monotone in z: same sort
        {a: [zp[a]] * n for a in names},
        {a: [zi[a]] * n for a in names},
        ex,
    )
    return panel, (c_v, c_p, c_s)


def tstat(xs):
    v = [x for x in xs if x is not None]
    return statistics.fmean(v) / (statistics.stdev(v) / math.sqrt(len(v))), statistics.fmean(v)


def test_planted_factor_premia_recovered():
    panel, (c_v, c_p, c_s) = planted_panel(11)
    ff = fama_french_factors(panel, rebalance="monthly", weighting="equal")
    t_hml, m_hml = tstat(ff.factors["HML"])
    t_rmw, m_rmw = tstat(ff.factors["RMW"])
    t_smb, m_smb = tstat(ff.factors["SMB"])
    t_cma, _ = tstat(ff.factors["CMA"])
    # E[z | top 30%] - E[z | bottom 30%] for uniform z with unit variance = 2*0.7*sqrt(3)
    spread = 2 * 0.7 * math.sqrt(3)
    assert t_hml > 5 and m_hml == pytest.approx(c_v * spread, rel=0.25)
    assert t_rmw > 4 and m_rmw == pytest.approx(c_p * spread, rel=0.3)
    assert t_smb > 2.5 and m_smb > 0  # small stocks earn more by construction
    assert abs(t_cma) < 3.5  # placebo: no planted investment premium
    # value-weighted June version still has the right sign
    ffj = fama_french_factors(panel, rebalance="june")
    assert tstat(ffj.factors["HML"])[0] > 2.5
    # decile spread on the same characteristic is positive
    dec = characteristic_sort(panel, panel.operating_profitability, weighting="equal")
    assert tstat(dec.spread)[0] > 5


def bab_world(seed: int, n_days: int = 1100, n_assets: int = 50, alpha_scale: float = 0.001):
    rng = random.Random(seed)
    dates = []
    d = dt.date(2010, 1, 4)
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(days=1)
    mkt = [rng.gauss(0.0003, 0.01) for _ in range(n_days)]
    names = [f"B{k:02d}" for k in range(n_assets)]
    beta = {a: 0.4 + 1.4 * k / (n_assets - 1) for k, a in enumerate(names)}
    ret = {
        a: [beta[a] * m + alpha_scale * (1 - beta[a]) + rng.gauss(0, 0.008) for m in mkt]
        for a in names
    }
    return dates, ret, mkt, beta


SMALL = {"vol_window": 60, "corr_window": 250, "min_vol_obs": 40, "min_corr_obs": 100}


def test_bab_betas_exact_for_perfectly_correlated_asset():
    rng = random.Random(3)
    lm = [rng.gauss(0.0, 0.01) for _ in range(400)]
    mkt = [math.expm1(x) for x in lm]
    ret = {"a": [math.expm1(1.6 * x) for x in lm]}  # log return = 1.6 * market log return
    b = bab_betas(ret, mkt, 399, **SMALL)["a"]
    # rho = 1, sigma ratio = 1.6 -> beta_ts 1.6 -> shrunk 0.6*1.6 + 0.4 = 1.36 (oracle F1)
    assert b == pytest.approx(1.36, abs=1e-10)


def test_bab_betas_match_independent_computation():
    dates, ret, mkt, _ = bab_world(5, n_days=420, n_assets=3)
    t = 400
    got = bab_betas(ret, mkt, t, **SMALL)
    lm = [math.log1p(x) for x in mkt]
    for a, r in ret.items():
        la = [math.log1p(x) for x in r]
        sig_i = statistics.stdev(la[t - 59 : t + 1])  # last 60 days
        sig_m = statistics.stdev(lm[t - 59 : t + 1])
        # 3-day overlapping sums, window of the last 250 days
        x3 = [sum(la[k - 2 : k + 1]) for k in range(t - 249 + 2, t + 1)]
        m3 = [sum(lm[k - 2 : k + 1]) for k in range(t - 249 + 2, t + 1)]
        rho = statistics.correlation(x3, m3)
        assert got[a] == pytest.approx(0.6 * rho * sig_i / sig_m + 0.4, abs=1e-10)


def test_bab_betas_minimum_observations_and_missing_data():
    dates, ret, mkt, _ = bab_world(6, n_days=300, n_assets=2)
    assert bab_betas(ret, mkt, 30, **SMALL) == {"B00": None, "B01": None}  # < min_vol_obs
    assert all(v is not None for v in bab_betas(ret, mkt, 299, **SMALL).values())
    # every second day missing leaves no valid 3-day overlapping sums -> None
    sparse = {"x": [None if k % 2 == 0 else v for k, v in enumerate(ret["B00"])]}
    assert bab_betas(sparse, mkt, 299, **SMALL) == {"x": None}


def test_bab_ex_ante_beta_neutral_and_leverage_at_formation():
    dates, ret, mkt, _ = bab_world(8)
    res = bab_factor(dates, ret, mkt, **SMALL)
    live = [p for p in res.portfolios if p is not None]
    assert len(live) > 25
    for p in live:
        assert p.ex_ante_beta == pytest.approx(0.0, abs=1e-12)
        assert sum(p.long.values()) == pytest.approx(1 / p.beta_low, abs=1e-12)
        assert sum(p.short.values()) == pytest.approx(1 / p.beta_high, abs=1e-12)
        assert sum(p.low_weights.values()) == pytest.approx(1.0)
        assert sum(p.high_weights.values()) == pytest.approx(1.0)
        assert p.beta_low < p.beta_high
    for a, b, c in zip(res.factor, res.ex_ante_beta, res.portfolios, strict=True):
        if c is not None:
            assert a is not None and b == pytest.approx(0.0, abs=1e-12)
    # factor identity with rf = 0: (rL)/bL - (rH)/bH
    p = next(i for i, c in enumerate(res.portfolios) if c is not None)
    assert res.factor[p] == pytest.approx(
        res.long_return[p] / res.beta_low[p] - res.short_return[p] / res.beta_high[p], abs=1e-14
    )


def test_bab_period_return_matches_naive_and_risk_free():
    dates, ret, mkt, _ = bab_world(9, n_days=330, n_assets=12)
    rf = [0.00005] * len(dates)
    idx = month_end_indices(dates)
    res = bab_factor(dates, ret, mkt, rf, rebalance_indices=idx, **SMALL)
    p = next(i for i, c in enumerate(res.portfolios) if c is not None)
    t0, t1 = idx[p], idx[p + 1]
    port = res.portfolios[p]
    assert res.formation_dates[p] == dates[t0] and res.period_end_dates[p] == dates[t1]

    def grow(xs):
        g = 1.0
        for x in xs:
            g *= 1 + x
        return g - 1

    rf_p = grow(rf[t0 + 1 : t1 + 1])
    rl = sum(w * grow(ret[a][t0 + 1 : t1 + 1]) for a, w in port.low_weights.items())
    rh = sum(w * grow(ret[a][t0 + 1 : t1 + 1]) for a, w in port.high_weights.items())
    expect = (rl - rf_p) / port.beta_low - (rh - rf_p) / port.beta_high
    assert res.factor[p] == pytest.approx(expect, abs=1e-14)


def test_bab_planted_low_beta_premium_recovered_and_market_neutral():
    dates, ret, mkt, _ = bab_world(10, n_days=1500, n_assets=60, alpha_scale=0.001)
    res = bab_factor(dates, ret, mkt, **SMALL)
    f = [v for v in res.factor if v is not None]
    assert len(f) > 50
    t, mean = tstat(f)
    assert mean > 0 and t > 5
    # realised market beta of the monthly factor is small (formation-neutral, noisy ex post)
    mkt_m = []
    idx = month_end_indices(dates)
    for p in range(len(res.factor)):
        if res.factor[p] is not None:
            mkt_m.append(math.prod(1 + x for x in mkt[idx[p] + 1 : idx[p + 1] + 1]) - 1)
    cov = statistics.covariance(f, mkt_m)
    assert abs(cov / statistics.variance(mkt_m)) < 0.45  # estimation noise in betas
    # no planted premium -> no significant BAB
    d2, r2, m2, _ = bab_world(10, n_days=1500, n_assets=60, alpha_scale=0.0)
    f0 = [v for v in bab_factor(d2, r2, m2, **SMALL).factor if v is not None]
    assert abs(tstat(f0)[0]) < 3.5


# --------------------------------------------------------------------------- causality
@pytest.mark.parametrize("t", [7, 16])
def test_ff_and_momentum_are_causal(t):
    panel = random_panel(21, 50, 26)
    alt = perturbed(panel, t)
    for kw in ({"rebalance": "june"}, {"rebalance": "monthly", "weighting": "equal"}):
        a = fama_french_factors(panel, **kw)
        b = fama_french_factors(alt, **kw)
        for name, s in a.factors.items():
            assert s[: t + 1] == b.factors[name][: t + 1], name
    assert momentum_factor(panel).spread[: t + 1] == momentum_factor(alt).spread[: t + 1]
    s1 = characteristic_sort(panel, panel.book_to_market, n_portfolios=4)
    s2 = characteristic_sort(alt, alt.book_to_market, n_portfolios=4)
    assert [p[: t + 1] for p in s1.portfolios] == [p[: t + 1] for p in s2.portfolios]
    assert s1.spread[: t + 1] == s2.spread[: t + 1]
    # the next value is different, proving the perturbation was effective
    assert s1.spread[t + 1] != s2.spread[t + 1]


def test_signals_quality_and_bab_are_causal():
    panel = random_panel(22, 30, 24)
    alt = perturbed(panel, 15)
    assert momentum_signal(panel.returns)["A03"][:16] == momentum_signal(alt.returns)["A03"][:16]
    comps = {"p": panel.operating_profitability, "i": panel.investment}
    comps_alt = {"p": alt.operating_profitability, "i": alt.investment}
    assert [v[:16] for v in quality_series(comps).values()] == [
        v[:16] for v in quality_series(comps_alt).values()
    ]
    dates, ret, mkt, _ = bab_world(23, n_days=700, n_assets=20)
    t = 520
    rng = random.Random(5)
    ret2 = {a: r[: t + 1] + [rng.gauss(0, 0.05) for _ in r[t + 1 :]] for a, r in ret.items()}
    mkt2 = mkt[: t + 1] + [rng.gauss(0, 0.05) for _ in mkt[t + 1 :]]
    assert bab_betas(ret, mkt, t, **SMALL) == bab_betas(ret2, mkt2, t, **SMALL)
    r1 = bab_factor(dates, ret, mkt, **SMALL)
    r2 = bab_factor(dates, ret2, mkt2, **SMALL)
    done = [k for k, d in enumerate(r1.period_end_dates) if d <= dates[t]]
    assert len(done) > 5
    for k in done:
        assert r1.factor[k] == r2.factor[k]
    assert r1.factor[done[-1] + 1] != r2.factor[done[-1] + 1]


# --------------------------------------------------------------------------- rejected inputs
def test_invalid_inputs_rejected():
    panel = random_panel(30, 20, 4)
    d = panel.dates
    with pytest.raises(ValueError, match="strictly increasing"):
        CharacteristicsPanel([d[1], d[0]], {"a": [0.0, 0.0]}, {})
    with pytest.raises(ValueError, match=r"returns\['a'\] has length"):
        CharacteristicsPanel(d, {"a": [0.0]}, {})
    with pytest.raises(ValueError, match="below -100%"):
        CharacteristicsPanel(d, {"a": [-2.0, 0, 0, 0]}, {})
    with pytest.raises(ValueError, match="market_cap"):
        CharacteristicsPanel(d, {"a": [0.0] * 4}, {"a": [1.0, -1.0, 1.0, 1.0]})
    with pytest.raises(ValueError, match="missing from returns"):
        CharacteristicsPanel(d, {"a": [0.0] * 4}, {"b": [1.0] * 4})
    with pytest.raises(ValueError, match="rebalance"):
        size_sort_factor(panel, panel.book_to_market, rebalance="weekly")
    with pytest.raises(ValueError, match="weighting"):
        size_sort_factor(panel, panel.book_to_market, weighting="cap")
    with pytest.raises(ValueError, match="breakpoints"):
        size_sort_factor(panel, panel.book_to_market, breakpoints="x")
    with pytest.raises(ValueError, match="lower"):
        size_sort_factor(panel, panel.book_to_market, lower=0.8, upper=0.3)
    with pytest.raises(ValueError, match="n_portfolios"):
        characteristic_sort(panel, panel.book_to_market, n_portfolios=1)
    with pytest.raises(ValueError, match="factors"):
        fama_french_factors(panel, factors=("XYZ",))
    empty = CharacteristicsPanel(d, panel.returns, panel.market_cap)
    with pytest.raises(ValueError, match="empty"):
        fama_french_factors(empty)
    with pytest.raises(ValueError, match="tied"):
        bab_portfolio({"a": 1.0, "b": 1.0})
    with pytest.raises(ValueError, match="positive"):
        bab_portfolio({"a": -1.0, "b": 0.5, "c": 1.0})
    with pytest.raises(ValueError, match="at least two"):
        bab_portfolio({"a": 1.0, "b": None})
    with pytest.raises(ValueError, match="shrinkage"):
        shrunk_beta(1.0, 1.5)
    with pytest.raises(ValueError, match="sigma"):
        ts_beta(0.0, 0.2, 0.5)
    with pytest.raises(ValueError, match="no available"):
        rank_zscore({"a": None})
    with pytest.raises(ValueError, match="min_vol_obs"):
        bab_betas({"a": [0.0] * 300}, [0.0] * 300, 299, vol_window=60, min_vol_obs=100)
    with pytest.raises(ValueError, match="rebalance_indices"):
        bab_factor([d[0], d[1]], {"a": [0.0, 0.0]}, [0.0, 0.0], rebalance_indices=[1])
    with pytest.raises(ValueError, match="same length"):
        long_short_spread([1.0], [1.0, 2.0])


def test_non_finite_characteristic_rejected_in_every_sort():
    panel = random_panel(40, 6, 4)
    for bad in (float("nan"), float("inf")):
        for name in ("book_to_market", "operating_profitability", "investment"):
            table = {a: list(v) for a, v in getattr(panel, name).items()}
            table["A02"][1] = bad
            with pytest.raises(ValueError, match=r"characteristic\['A02'\]\[1\] is not finite"):
                size_sort_factor(panel, table, breakpoints="all")
            with pytest.raises(ValueError, match="not finite"):
                characteristic_sort(panel, table, n_portfolios=2, breakpoints="all")
    with pytest.raises(ValueError, match="not finite"):
        qmj_factor(panel, {**panel.book_to_market, "A00": [0.1, float("nan"), 0.1, 0.1]})


def test_quality_series_skips_missing_but_raises_on_invalid_input():
    comps = {
        "p": {"a": [1.0, None, 3.0], "b": [2.0, None, 1.0], "c": [3.0, None, 2.0]},
        "q": {"a": [None, None, 1.0], "b": [None, None, 2.0], "c": [None, None, 3.0]},
    }
    out = quality_series(comps)
    assert out["a"][1] is None  # no data at all on that date: skipped
    assert out["a"][0] is None  # default groups: q is its own group and has no data yet
    pooled = quality_series(comps, {"all": ["p", "q"]})
    assert pooled["a"][0] is not None  # one pooled group: only p is available at date 0
    bad = {**comps, "p": {**comps["p"], "a": [1.0, None, float("nan")]}}
    with pytest.raises(ValueError, match="not finite"):
        quality_series(bad)
    with pytest.raises(ValueError, match="unknown components"):
        quality_series(comps, {"g": ["nope"]})
