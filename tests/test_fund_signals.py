"""Fund signals: published oracles, independent loops, library cross-checks, causality."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.fund.signals import (
    backtest_weights,
    carry_weights,
    cross_sectional_momentum,
    ewma_decay,
    ewma_volatility,
    futures_carry,
    fx_carry,
    rank_weights,
    realised_variance,
    risk_parity_weights,
    rolling_risk_parity,
    sample_covariance,
    trailing_return,
    trend_weights,
    tsmom_weights,
    value_scores,
    value_weights,
    vol_managed,
)


def wave(n: int, a: float, b: float, c: float) -> list[float]:
    """Deterministic return series (also used to produce the pandas/scipy reference values)."""
    return [a * math.sin(0.9 * t + c) + b * math.cos(0.37 * t * t + c) for t in range(n)]


def noise(n: int, seed: int, vol: float = 0.01, drift: float = 0.0) -> list[float]:
    rng = random.Random(seed)
    return [drift + vol * rng.gauss(0, 1) for _ in range(n)]


def panel(n: int = 400, seed: int = 3) -> dict[str, list[float | None]]:
    out: dict[str, list[float | None]] = {}
    for i, (name, vol) in enumerate((("A", 0.006), ("B", 0.011), ("C", 0.02), ("D", 0.008))):
        rng = random.Random(seed + i)
        out[name] = [
            0.0004 * math.sin(2 * math.pi * t / (90 + 40 * i)) * 4 + vol * rng.gauss(0, 1)
            for t in range(n)
        ]
    return out


def brute_vol(r: list[float], com: float, ann: float) -> float:
    """MOP equation with explicit finite weights delta**i / sum delta**j (demeaned)."""
    d = com / (1 + com)
    w = [d**i for i in range(len(r))]
    total = sum(w)
    mean = sum(wi * x for wi, x in zip(w, reversed(r), strict=True)) / total
    var = sum(wi * (x - mean) ** 2 for wi, x in zip(w, reversed(r), strict=True)) / total
    return math.sqrt(ann * var)


def perturb(p: dict, t0: int, seed: int = 99) -> dict:
    """Same panel with every observation after ``t0`` replaced by something else."""
    rng = random.Random(seed)
    return {
        s: v[: t0 + 1] + [None if rng.random() < 0.1 else rng.gauss(0, 0.03) for _ in v[t0 + 1 :]]
        for s, v in p.items()
    }


# --------------------------------------------------------------------------- oracles E1-E8


def test_e3_ewma_decay_and_centre_of_mass():
    assert ewma_decay(60) == pytest.approx(60 / 61, abs=1e-15)
    assert 60 / 61 == pytest.approx(0.983607, abs=5e-7)
    d = ewma_decay(60)
    # centre of mass: sum_i i (1 - d) d^i = d / (1 - d) = 60
    assert sum(i * (1 - d) * d**i for i in range(8000)) == pytest.approx(60.0, abs=1e-9)


def test_ewma_vol_matches_mop_equation_and_pandas():
    r = wave(80, 0.012, 0.005, 0.0)
    vol = ewma_volatility(r, 60, 261, min_periods=20)
    assert vol[18] is None and vol[19] is not None
    for t in (30, 79):
        assert vol[t] == pytest.approx(brute_vol(r[: t + 1], 60, 261), rel=1e-12)
    # pandas 2.3.3 / numpy 2.4.6: Series.ewm(com=60, adjust=True).var(bias=True), x261, sqrt
    assert vol[30] == pytest.approx(0.15280239571098497, rel=1e-10)
    assert vol[79] == pytest.approx(0.15049614663403238, rel=1e-10)


def test_ewma_vol_skips_none_and_demean_flag():
    r = noise(60, 1)
    holes = r[:30] + [None] + r[30:]
    clean = ewma_volatility(r)
    gappy = ewma_volatility(holes)
    assert gappy[30] == gappy[29]
    assert gappy[-1] == pytest.approx(clean[-1], rel=1e-12)
    raw = ewma_volatility(r, demean=False)[-1]
    d = ewma_decay(60)
    w = [d**i for i in range(60)]
    expected = math.sqrt(
        261 * sum(wi * x * x for wi, x in zip(w, reversed(r), strict=True)) / sum(w)
    )
    assert raw == pytest.approx(expected, rel=1e-12)


def scaled_series(n: int, seed: int, drift: float, target_vol: float, _unused: int = 0):
    """Series scaled so the EWMA vol at the last date is exactly ``target_vol``."""
    base = noise(n, seed, 0.01, drift)
    k = target_vol / ewma_volatility(base)[-1]
    return [k * x for x in base]


@pytest.mark.parametrize(("sigma", "lev"), [(0.20, 2.0), (0.40, 1.0)])
def test_e1_tsmom_leverage(sigma, lev):
    r = scaled_series(150, 5, 0.002, sigma, 60)
    w = tsmom_weights({"X": r}, lookback=60)[-1]
    assert abs(w["X"]) == pytest.approx(lev, rel=1e-12)
    assert ewma_volatility(r)[-1] == pytest.approx(sigma, rel=1e-12)


def test_e2_tsmom_sign_negative_return():
    r = scaled_series(150, 5, -0.002, 0.25, 60)
    window = math.prod(1 + x for x in r[-60:]) - 1
    assert window < 0
    w = tsmom_weights({"X": r}, lookback=60)[-1]
    assert w["X"] == pytest.approx(-0.40 / 0.25, rel=1e-12)


def test_tsmom_equal_weights_instruments_and_cap():
    p = {"X": scaled_series(150, 5, 0.002, 0.2, 60), "Y": scaled_series(150, 6, 0.002, 0.4, 60)}
    w = tsmom_weights(p, lookback=60)[-1]
    assert w["X"] == pytest.approx(0.5 * 2.0, rel=1e-12)
    assert w["Y"] == pytest.approx(0.5 * 1.0, rel=1e-12)
    capped = tsmom_weights(p, lookback=60, max_leverage=1.5)[-1]
    assert capped["X"] == pytest.approx(0.5 * 1.5, rel=1e-12)
    assert tsmom_weights(p, lookback=60)[10] == {}


def test_trend_weights_average_of_signs():
    p = {"X": scaled_series(300, 8, 0.001, 0.1, 60)}
    looks = (21, 63, 252)
    signs = [(trailing_return(p["X"], k)[-1] > 0) * 2 - 1 for k in looks]
    sigma = ewma_volatility(p["X"])[-1]
    w = trend_weights(p, looks, vol_target=0.10, target="instrument")[-1]["X"]
    assert w == pytest.approx(sum(signs) / 3 * 0.10 / sigma, rel=1e-12)
    book = trend_weights(p, looks, vol_target=0.10)[-1]["X"]  # one asset: book vol = own vol
    assert book == pytest.approx(math.copysign(0.10 / sigma, sum(signs)), rel=1e-9)
    assert trend_weights(p, looks)[200] == {}  # 252-day window not yet available


def test_trailing_return_window_and_skip():
    r = [0.01, 0.02, -0.03, 0.04, 0.05, 0.06]
    out = trailing_return(r, 3)
    assert out[:2] == [None, None]
    assert out[3] == pytest.approx(1.02 * 0.97 * 1.04 - 1, abs=1e-14)
    assert out[5] == pytest.approx(1.04 * 1.05 * 1.06 - 1, abs=1e-14)
    skipped = trailing_return(r, 3, skip=1)
    assert skipped[4] == pytest.approx(1.02 * 0.97 * 1.04 - 1, abs=1e-14)
    assert skipped[2] is None
    assert trailing_return([0.01, None, 0.02, 0.03], 2)[2] is None
    assert trailing_return([0.01, None, 0.02, 0.03], 2)[3] == pytest.approx(1.02 * 1.03 - 1)


def test_e4_rank_weights_five_assets():
    w = rank_weights({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0})
    assert [w[s] for s in "abcde"] == pytest.approx([-2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3], abs=1e-15)
    assert sum(w.values()) == pytest.approx(0, abs=1e-15)
    assert sum(abs(x) for x in w.values()) == pytest.approx(2.0)
    assert rank_weights({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0}, gross=1.0)["e"] == (
        pytest.approx(1 / 3)
    )


def test_rank_weights_ties_none_and_degenerate():
    # scipy 1.17.1 scipy.stats.rankdata(vals) (average ties), w = k (z - mean z), k = 2/sum|d|
    scores = {"a": 0.3, "b": -1.2, "c": 0.3, "d": 5.0, "e": 2.2, "f": None}
    w = rank_weights(scores)
    expected = {"a": -1 / 6, "b": -2 / 3, "c": -1 / 6, "d": 2 / 3, "e": 1 / 3}
    assert set(w) == set(expected)
    for s, x in expected.items():
        assert w[s] == pytest.approx(x, abs=1e-15)
    assert rank_weights({"a": 1.0, "b": 1.0}) == {"a": 0.0, "b": 0.0}
    assert rank_weights({"a": 1.0}) == {"a": 0.0}
    assert rank_weights({}) == {}


def test_e5_fx_carry():
    s, r_usd, r_eur = 1.10, 0.05, 0.04
    forward = s * 1.05 / 1.04
    assert forward == pytest.approx(1.110577, abs=5e-7)
    c = fx_carry(s, r_usd, r_eur)
    # KMPV Eq. 7: C = (r* - r) / (1 + r), r the domestic (USD) rate
    assert c == pytest.approx(-0.01 / 1.05, abs=1e-15)
    assert c == pytest.approx(-0.0095238, abs=5e-8)
    assert c == pytest.approx((s - forward) / forward, abs=1e-15)
    assert fx_carry(1.10, 0.04, 0.05) > 0 > fx_carry(1.10, 0.05, 0.04)


def test_e6_futures_carry():
    # KMPV (2018) Eq. 5: C = (S - F) / F  (arXiv-free check: Stern PDF / NBER w19325)
    assert futures_carry(100.0, 98.0, 365.0) == pytest.approx(2 / 98, abs=1e-15)
    assert futures_carry(100.0, 98.0) == pytest.approx(0.0204082, abs=5e-8)
    assert futures_carry(100.0, 98.0, 91.25) == pytest.approx(4 * 2 / 98, abs=1e-15)
    assert futures_carry(100.0, 102.0, 365.0) == pytest.approx(-2 / 102, abs=1e-15)
    assert futures_carry(100.0, 50.0) == pytest.approx(1.0, abs=1e-15)  # basis in units of F


def test_e7_inverse_vol_and_vol_target():
    # annual vols 10% / 20%, rho 0 -> per-period cov with periods_per_year = 1
    cov = [[0.01, 0.0], [0.0, 0.04]]
    res = risk_parity_weights(cov, ["a", "b"], "inverse_vol", target_vol=0.10, periods_per_year=1)
    assert res.unlevered["a"] == pytest.approx(2 / 3, abs=1e-15)
    assert res.unlevered["b"] == pytest.approx(1 / 3, abs=1e-15)
    assert res.volatility == pytest.approx(0.10, abs=1e-15)
    assert res.leverage == pytest.approx(0.10 / math.sqrt((2 / 3 * 0.1) ** 2 + (1 / 3 * 0.2) ** 2))
    assert res.leverage == pytest.approx(1.0607, abs=5e-5)
    assert res.weights["a"] == pytest.approx(2 / 3 * res.leverage, abs=1e-15)
    assert not res.capped
    unlev = risk_parity_weights(cov, ["a", "b"], periods_per_year=1)
    assert unlev.leverage == 1.0
    assert unlev.volatility == pytest.approx(0.094281, abs=5e-7)
    capped = risk_parity_weights(
        cov, ["a", "b"], target_vol=0.5, max_leverage=2.0, periods_per_year=1
    )
    assert capped.capped and capped.leverage == 2.0


def test_erc_equals_inverse_vol_for_equal_correlation_and_equalises_risk():
    # rho = 0: ERC == inverse vol (equal correlations)
    cov = [[0.01, 0.0], [0.0, 0.04]]
    erc = risk_parity_weights(cov, ["a", "b"], "erc", periods_per_year=1)
    assert erc.unlevered["a"] == pytest.approx(2 / 3, abs=1e-9)
    cols = [wave(60, 0.01, 0.004, 0.0), wave(60, 0.02, 0.003, 1.0), wave(60, 0.005, 0.002, 2.0)]
    c = sample_covariance(cols)
    # numpy 2.4.6 np.cov(cols)
    assert c[0][0] == pytest.approx(6.048878920289984e-05, rel=1e-12)
    assert c[0][2] == pytest.approx(-1.3527747209273967e-05, rel=1e-12)
    assert c[1][2] == pytest.approx(2.9101714954185073e-05, rel=1e-12)
    iv = risk_parity_weights(c, ["a", "b", "c"], "inverse_vol")
    assert [iv.unlevered[k] for k in "abc"] == pytest.approx(
        [0.283730752873496, 0.15304817336152798, 0.563221073764976], rel=1e-12
    )
    assert iv.volatility == pytest.approx(0.07156708534528201, rel=1e-12)  # sqrt(w'Cw*252)
    erc3 = risk_parity_weights(c, ["a", "b", "c"], "erc")
    w = [erc3.unlevered[k] for k in "abc"]
    # scipy 1.17.1 minimize(SLSQP) of 0.5 y'Cy - sum(log y)/3, w = y/sum(y) (tolerance of SLSQP)
    assert w == pytest.approx(
        [0.3056324717146449, 0.08758970171010629, 0.6067778265752488], abs=2e-5
    )
    rc = [w[i] * sum(c[i][j] * w[j] for j in range(3)) for i in range(3)]
    assert max(rc) / min(rc) == pytest.approx(1.0, abs=1e-8)


def test_risk_parity_target_leverage_and_cap_on_panel():
    p = panel(300)
    out = rolling_risk_parity(p, window=120, target_vol=0.10, max_leverage=3.0)
    assert out[100] == {}
    w = out[-1]
    cols = [[float(x) for x in p[s][-120:]] for s in w]  # type: ignore[misc]
    cov = sample_covariance(cols)
    wv = list(w.values())
    vol = math.sqrt(
        252 * sum(wv[i] * cov[i][j] * wv[j] for i in range(len(wv)) for j in range(len(wv)))
    )
    lev = sum(wv)
    assert vol == pytest.approx(0.10, rel=1e-9) or lev == pytest.approx(3.0)
    erc = rolling_risk_parity(p, window=120, method="erc", target_vol=None)[-1]
    assert sum(erc.values()) == pytest.approx(1.0, abs=1e-9)
    # zero-variance and gappy instruments are excluded
    q = dict(p)
    q["Z"] = [0.0] * 300
    q["G"] = [None] + [0.001 * (i % 5) for i in range(299)]
    assert set(rolling_risk_parity(q, window=120)[-1]) == set(w) | {"G"}


def test_e8_vol_managed_identities():
    f = noise(200, 4, 0.01, 0.0004)
    var = [0.0001] * 200
    managed = vol_managed(f, var, c=0.00005, calibration="fixed")
    assert managed.returns[0] is None
    for t in (1, 50, 199):
        assert managed.returns[t] == pytest.approx(0.00005 * f[t] / 0.0001, abs=1e-18)
        assert managed.exposure[t] == pytest.approx(0.5)
    # in-sample c (LOOK-AHEAD): managed and unmanaged volatility are equal
    rv = realised_variance(f, 21)
    ins = vol_managed(f, rv, calibration="insample")
    raw = [ins.returns[t] for t in range(1, 200) if ins.returns[t] is not None]
    used = [f[t] for t in range(1, 200) if rv[t - 1] is not None]
    assert statistics.stdev(raw) == pytest.approx(statistics.stdev(used), rel=1e-10)
    # constant variance: calibrated c = variance, so managed == unmanaged
    flat = vol_managed(f, var, calibration="insample")
    assert flat.c == pytest.approx(0.0001, rel=1e-10)
    assert flat.returns[10] == pytest.approx(f[10], rel=1e-10)


def test_vol_managed_expanding_c_matches_prefix_calibration():
    f = noise(120, 11, 0.01)
    rv = realised_variance(f, 10)
    res = vol_managed(f, rv, calibration="expanding", min_periods=30)
    assert res.c[40] is not None and res.c[8] is None
    t = 80
    idx = [s for s in range(1, t + 1) if rv[s - 1] is not None]
    num = statistics.stdev([f[s] for s in idx])
    den = statistics.stdev([f[s] / rv[s - 1] for s in idx])
    assert res.c[t] == pytest.approx(num / den, rel=1e-9)
    assert res.exposure[t] == pytest.approx(num / den / rv[t], rel=1e-9)
    capped = vol_managed(f, rv, calibration="expanding", min_periods=30, max_leverage=0.5)
    assert max(abs(e) for e in capped.exposure if e is not None) <= 0.5


def test_realised_variance_is_sample_variance():
    r = noise(50, 2)
    out = realised_variance(r, 21)
    assert out[19] is None
    assert out[40] == pytest.approx(statistics.variance(r[20:41]), rel=1e-12)


def test_cross_sectional_momentum_scores_and_neutrality():
    p = panel(300)
    w = cross_sectional_momentum(p, 120, 20)
    assert w[100] == {}
    last = w[-1]
    assert sum(last.values()) == pytest.approx(0, abs=1e-12)
    assert sum(abs(x) for x in last.values()) == pytest.approx(2.0)
    score = {s: math.prod(1 + x for x in v[-120:-20]) - 1 for s, v in p.items()}  # type: ignore[union-attr]
    best = max(score, key=score.get)
    worst = min(score, key=score.get)
    assert last[best] == max(last.values()) and last[worst] == min(last.values())


def test_carry_weights_rank_and_sign():
    cp = {"A": [0.02, 0.02], "B": [-0.01, None], "C": [0.05, 0.05], "D": [0.0, -0.03]}
    r = carry_weights(cp, "rank")
    assert r[0]["C"] > r[0]["A"] > r[0]["D"] > r[0]["B"]
    assert sum(r[0].values()) == pytest.approx(0, abs=1e-15)
    assert set(r[1]) == {"A", "C", "D"}
    s = carry_weights(cp, "sign", gross=1.0)
    assert s[0] == {"A": 0.25, "B": -0.25, "C": 0.25, "D": 0.0}
    assert s[1] == {"A": 1 / 3, "C": 1 / 3, "D": -1 / 3}


def test_value_scores_amp_definition():
    n = 700
    # deterministic price path with returns 0 except two jumps
    r = [0.0] * n
    r[10] = 1.0  # price doubles at t = 10 and stays there
    r[500] = -0.5  # halves at t = 500
    p = {"X": r, "Y": [0.0] * n}
    # years=1, 4 periods per year -> back = 4, half = 2 (window 5 points centred 4 back)
    sc = value_scores(p, years=1.0, periods_per_year=4)
    t = 520
    # window t-6..t-2 all after the halving: score = ln(mean(P)/P_t) = ln(1) = 0
    assert sc["X"][t] == pytest.approx(0.0, abs=1e-12)
    # t = 505: window 499..503 -> indices 499 (P=2) and 500..503 (P=1): mean = 1.2; P_t = 1
    assert sc["X"][505] == pytest.approx(math.log(1.2), abs=1e-12)
    assert sc["X"][3] is None  # window not available yet
    assert value_weights(p, 1.0, 4)[505]["X"] > value_weights(p, 1.0, 4)[505]["Y"]


# --------------------------------------------------------------------------- backtest_weights


def hand_loop(returns, targets, bps, fin_rate, ppy):
    """Independent dollar-position loop (equity 1)."""
    equity = 1.0
    pos: dict[str, float] = {}
    net = []
    for t, tgt in enumerate(targets):
        before = equity
        equity += sum(v * returns[s][t] for s, v in pos.items())
        equity -= fin_rate / ppy * max(0.0, sum(pos.values()) / before - 1.0) * before
        pos = {s: v * (1 + returns[s][t]) for s, v in pos.items()}
        if tgt is not None:
            names = set(pos) | set(tgt)
            trade = sum(abs(tgt.get(s, 0.0) * equity - pos.get(s, 0.0)) for s in names)
            equity -= bps / 1e4 * trade
            pos = {s: x * equity for s, x in tgt.items()}
        net.append(equity / before - 1.0)
    return net


def test_backtest_weights_equals_hand_loop_with_costs_hold_and_financing():
    rng = random.Random(7)
    n = 120
    p = {s: [rng.gauss(0.0003, v) for _ in range(n)] for s, v in (("A", 0.01), ("B", 0.02))}
    p["A"][0] = 0.0
    targets: list = []
    for t in range(n):
        if t % 7 == 0:
            targets.append({"A": rng.uniform(-1, 2), "B": rng.uniform(-1, 1)})
        elif t % 11 == 0:
            targets.append({})
        else:
            targets.append(None)
    res = backtest_weights(p, targets, cost_bps=12.0, financing=0.04, periods_per_year=252)
    expected = hand_loop(p, targets, 12.0, 0.04, 252)
    assert res.returns == pytest.approx(expected, abs=1e-12)
    assert all(
        g - c - f == pytest.approx(r, abs=1e-15)
        for g, c, f, r in zip(
            res.gross_returns, res.costs, res.financing_costs, res.returns, strict=True
        )
    )
    assert res.turnover[1] == 0.0 and res.turnover[0] == pytest.approx(
        sum(abs(x) for x in targets[0].values())
    )
    assert res.costs[7] > 0 and res.costs[1] == 0.0


def test_backtest_weights_timing_weights_at_t_earn_next_return():
    p = {"A": [0.0, 0.10, -0.05, 0.02]}
    res = backtest_weights(p, [{"A": 1.0}, {"A": 0.5}, {"A": 0.0}, {"A": 1.0}])
    assert res.returns == pytest.approx([0.0, 0.10, 0.5 * -0.05, 0.0], abs=1e-15)
    assert res.gross_exposure == [1.0, 0.5, 0.0, 1.0]
    held = backtest_weights(p, [{"A": 1.0}, None, None, None])
    assert held.returns == pytest.approx([0.0, 0.10, -0.05, 0.02], abs=1e-15)
    assert held.net_exposure[3] == pytest.approx(1.0, abs=1e-15)  # single asset: weight stays 1


def test_backtest_weights_missing_returns_and_fully_invested_growth():
    p = {"A": [0.0, 0.01, None, 0.02]}
    res = backtest_weights(p, [{"A": 2.0}] * 4)
    assert res.returns == pytest.approx([0.0, 0.02, 0.0, 0.04], abs=1e-15)
    growth = math.prod(1 + r for r in res.returns)
    assert growth == pytest.approx(1.02 * 1.04)


# --------------------------------------------------------------------------- causality


def same(a, b, upto):
    return a[: upto + 1] == b[: upto + 1]


def test_causality_signals_are_unchanged_by_future_data():
    p = panel(400)
    t0 = 300
    q = perturb(p, t0)
    for fn in (
        lambda x: [ewma_volatility(v) for v in x.values()],
        lambda x: [trailing_return(v, 50, 5) for v in x.values()],
        lambda x: [realised_variance(v, 21) for v in x.values()],
        lambda x: tsmom_weights(x, lookback=100),
        lambda x: trend_weights(x, (10, 30, 90)),
        lambda x: cross_sectional_momentum(x, 100, 10),
        lambda x: carry_weights(x, "rank"),
        lambda x: carry_weights(x, "sign"),
        lambda x: list(value_scores(x, 1.0, 100).values()),
        lambda x: value_weights(x, 1.0, 100),
        lambda x: rolling_risk_parity(x, 60),
        lambda x: rolling_risk_parity(x, 60, "erc", 0.1),
    ):
        a, b = fn(p), fn(q)
        assert len(a) == len(b)
        for ca, cb in zip(a, b, strict=True):
            if isinstance(ca, list):
                assert same(ca, cb, t0)
        if a and isinstance(a[0], dict):
            assert same(a, b, t0)


def test_causality_vol_managed_expanding_causal_insample_lookahead():
    f = noise(300, 21, 0.01)
    t0 = 200
    g = f[: t0 + 1] + noise(99, 22, 0.05)
    a = vol_managed(f, realised_variance(f, 21))
    b = vol_managed(g, realised_variance(g, 21))
    assert same(a.exposure, b.exposure, t0) and same(a.returns, b.returns, t0)
    c = vol_managed(f, realised_variance(f, 21), calibration="insample")
    d = vol_managed(g, realised_variance(g, 21), calibration="insample")
    assert c.c != d.c  # whole-sample calibration depends on the future: LOOK-AHEAD


def test_causality_backtest_weights_prefix():
    rng = random.Random(5)
    n, t0 = 150, 100
    p = {"A": [rng.gauss(0, 0.01) for _ in range(n)], "B": [rng.gauss(0, 0.02) for _ in range(n)]}
    w = [
        {"A": rng.uniform(-1, 1), "B": rng.uniform(-1, 1)} if t % 3 == 0 else None for t in range(n)
    ]
    q = perturb(p, t0)
    w2 = w[: t0 + 1] + [{"A": 5.0, "B": -5.0}] * (n - t0 - 1)
    a = backtest_weights(p, w, 10.0, 0.03)
    b = backtest_weights({s: [x or 0.0 for x in v] for s, v in q.items()}, w2, 10.0, 0.03)
    assert same(a.returns, b.returns, t0)
    assert same(a.turnover, b.turnover, t0)


# --------------------------------------------------------------------------- rejected inputs


@pytest.mark.parametrize(
    "call",
    [
        lambda: ewma_decay(0),
        lambda: ewma_volatility([0.01, 0.02], annualisation=-1),
        lambda: ewma_volatility([0.01, float("nan")]),
        lambda: ewma_volatility([0.01, -1.0]),
        lambda: ewma_volatility([0.01], min_periods=1),
        lambda: trailing_return([0.01], 0),
        lambda: trailing_return([0.01], 1, skip=-1),
        lambda: tsmom_weights({"A": [0.0, 0.0], "B": [0.0]}),
        lambda: tsmom_weights({}),
        lambda: tsmom_weights({"A": [0.0]}, vol_target=0),
        lambda: trend_weights({"A": [0.0]}, lookbacks=()),
        lambda: trend_weights({"A": [0.0]}, max_leverage=-1),
        lambda: rank_weights({"a": 1.0}, gross=0),
        lambda: rank_weights({"a": float("inf"), "b": 1.0}),
        lambda: cross_sectional_momentum({"A": [0.0]}, 10, 10),
        lambda: carry_weights({"A": [0.0]}, "bad"),
        lambda: futures_carry(0, 1),
        lambda: futures_carry(1, 1, days=0),
        lambda: fx_carry(1.1, -1.0, 0.0),
        lambda: risk_parity_weights([[0.01]], ["a", "b"]),
        lambda: risk_parity_weights([[0.01]], ["a"], "nope"),
        lambda: risk_parity_weights([[0.0]], ["a"]),
        lambda: risk_parity_weights([[0.01]], ["a"], target_vol=-1),
        lambda: rolling_risk_parity({"A": [0.0] * 5}, window=2),
        lambda: vol_managed([0.0, 0.1], [1.0]),
        lambda: vol_managed([0.0, 0.1], [1.0, -1.0]),
        lambda: vol_managed([0.0, 0.1], [1.0, 1.0], calibration="fixed"),
        lambda: vol_managed([0.0, 0.1], [1.0, 1.0], c=1.0),
        lambda: vol_managed([0.0, 0.1], [1.0, 1.0], calibration="oops"),
        lambda: backtest_weights({"A": [0.0, 0.0]}, [{}]),
        lambda: backtest_weights({"A": [0.0]}, [{"Z": 1.0}]),
        lambda: backtest_weights({"A": [0.0]}, [{"A": float("nan")}]),
        lambda: backtest_weights({"A": [0.0]}, [{}], cost_bps=-1),
        lambda: backtest_weights({"A": [0.0, -0.5]}, [{"A": 3.0}, {}]),
    ],
)
def test_rejected_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_trend_portfolio_vol_target_hits_ten_percent_for_ten_independent_assets():
    # HOP 2017: positions are aggregated and scaled to a 10% ex-ante *portfolio* volatility.
    n, k = 3000, 10
    daily = 0.20 / math.sqrt(261)
    p = {f"A{i}": noise(n, 100 + i, daily) for i in range(k)}
    looks = (21, 63)
    w = trend_weights(p, looks)  # default target="portfolio", vol_target=0.10
    book = backtest_weights(p, w).returns[300:]
    vol = statistics.stdev(book) * math.sqrt(261)
    assert vol == pytest.approx(0.10, abs=0.012)  # estimation noise of a ~3000-bar sample
    legacy = trend_weights(p, looks, target="instrument")
    legacy_vol = statistics.stdev(backtest_weights(p, legacy).returns[300:]) * math.sqrt(261)
    assert legacy_vol < 0.05  # per-instrument 10% / N diversifies to about 2-3%
    only = trend_weights({"X": p["A0"]}, looks)[-1]["X"]  # a single asset: portfolio == own vol
    own = trend_weights({"X": p["A0"]}, looks, target="instrument")[-1]["X"]
    assert only == pytest.approx(own, rel=1e-9)
    capped = trend_weights(p, looks, max_leverage=0.5)
    assert max(sum(abs(x) for x in d.values()) for d in capped) <= 0.5 + 1e-12


def test_trend_portfolio_causal_and_rejects_bad_target():
    p = panel(400)
    q = perturb(p, 300)
    a, b = trend_weights(p, (10, 30, 90)), trend_weights(q, (10, 30, 90))
    assert a[:301] == b[:301]
    with pytest.raises(ValueError):
        trend_weights(p, target="book")
