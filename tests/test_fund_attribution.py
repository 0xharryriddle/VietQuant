"""Tests for ``vietquant.fund.attribution``.

Oracles I1-I7 (arithmetic re-verified in comments), cross-checks against R ``sandwich``
3.1.3 (``NeweyWest(prewhite = FALSE, adjust = FALSE/TRUE)``, ``vcovHC(type = "HC0")``) and
R ``quadprog`` 1.5.8 (``solve.QP``) on seeded data (R 4.6.2), invariants, causality perturbations
and rejected input.
"""

from __future__ import annotations

import math
import random

import pytest

from vietquant.fund.attribution import (
    FUNG_HSIEH_FACTORS,
    alpha_beta_hac,
    brinson_fachler,
    clone_diagnostics,
    credit_spread_changes,
    fung_hsieh_regression,
    henriksson_merton,
    link_attribution,
    lookback_straddle_payoff,
    lookback_straddle_payoffs,
    newey_west_lag,
    ols_hac,
    rolling_clone,
    rolling_style,
    style_analysis,
    style_confidence_intervals,
    treynor_mazuy,
    yield_changes,
)


def _reg_data() -> dict[str, list[float]]:
    """120 monthly rows: random.Random(2024), factors f1..f3, AR(1) noise, rounded to 6 dp."""
    rng = random.Random(2024)
    n = 120
    f1 = [0.005 + 0.04 * rng.gauss(0, 1) for _ in range(n)]
    f2 = [0.003 + 0.02 * rng.gauss(0, 1) for _ in range(n)]
    f3 = [0.002 + 0.03 * rng.gauss(0, 1) for _ in range(n)]
    e, y = 0.0, []
    for t in range(n):
        e = 0.5 * e + 0.01 * rng.gauss(0, 1)
        y.append(0.002 + 0.5 * f1[t] + 0.3 * f2[t] + 0.2 * f3[t] * 0 + 0.1 * f3[t] + e)
    f1, f2, f3, y = ([round(v, 6) for v in s] for s in (f1, f2, f3, y))
    return {"y": y, "f1": f1, "f2": f2, "f3": f3}


# --------------------------------------------------------------------------- oracles I1-I7


def test_i1_style_analysis_exact_recovery() -> None:
    rng = random.Random(1)
    f1 = [0.01 * rng.gauss(0, 1) for _ in range(60)]
    f2 = [0.02 * rng.gauss(0, 1) for _ in range(60)]
    r = [0.6 * a + 0.4 * b for a, b in zip(f1, f2, strict=True)]
    res = style_analysis(r, {"F1": f1, "F2": f2})
    assert res.weights["F1"] == pytest.approx(0.6, abs=1e-7)
    assert res.weights["F2"] == pytest.approx(0.4, abs=1e-7)
    assert res.r_squared == pytest.approx(1.0, abs=1e-9)
    assert max(abs(v) for v in res.residuals) < 1e-8
    assert res.converged and res.n_obs == 60


def test_i2_newey_west_lag_rule() -> None:
    assert 4.0 * 1.2 ** (2.0 / 9.0) == pytest.approx(4.1654, abs=1e-4)  # 4.165 -> floor 4
    assert newey_west_lag(120) == 4
    assert newey_west_lag(100) == 4  # 4 * 1^(2/9)
    assert newey_west_lag(1000) == 6  # 4 * 10^(2/9) = 6.67
    assert newey_west_lag(120, "stock_watson") == 3  # 0.75 * 120^(1/3) = 3.70
    with pytest.raises(ValueError, match="rule"):
        newey_west_lag(120, "bogus")  # type: ignore[arg-type]


def test_i3_hac_t_stat_for_a_mean() -> None:
    # x = 1..5, mean 3, e = (-2,-1,0,1,2): g0 = 2, g1 = 0.8, L = 1, w1 = 0.5
    # S = 2 + 2*0.5*0.8 = 2.8; var(mean) = S / 5 = 0.56; se 0.7483; t = 3 / 0.7483 = 4.0089
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    hac = ols_hac(x, {}, lags=1)
    assert hac.coef("alpha") == pytest.approx(3.0, abs=1e-12)
    assert hac.se("alpha") == pytest.approx(math.sqrt(0.56), abs=1e-12)
    assert hac.t("alpha") == pytest.approx(4.0089, abs=5e-5)
    white = ols_hac(x, {}, lags=0)  # se sqrt(2/5) = 0.6325, t = 4.743
    assert white.se("alpha") == pytest.approx(math.sqrt(0.4), abs=1e-12)
    assert white.t("alpha") == pytest.approx(4.743, abs=5e-4)


def test_i4_treynor_mazuy_exact_recovery() -> None:
    rm = [-0.04, -0.02, 0.01, 0.03, 0.05]
    rp = [0.001 + 0.8 * m + 2.0 * m * m for m in rm]
    res = treynor_mazuy(rp, rm, lags=1)
    assert res.coefficients == pytest.approx((0.001, 0.8, 2.0), abs=1e-9)
    assert res.r_squared == pytest.approx(1.0, abs=1e-12)
    # excess-return handling: constant rf is subtracted from both sides
    rf = 0.002
    shifted = treynor_mazuy([p + rf for p in rp], [m + rf for m in rm], lags=1, risk_free=rf)
    assert shifted.coefficients == pytest.approx(res.coefficients, abs=1e-9)
    # Henriksson-Merton exact recovery: rp = a + b m + c max(0, -m)
    hm_p = [0.002 + 0.9 * m + 0.5 * max(0.0, -m) for m in rm]
    hm = henriksson_merton(hm_p, rm, lags=0)
    assert hm.coefficients == pytest.approx((0.002, 0.9, 0.5), abs=1e-9)


def test_i5_brinson_fachler() -> None:
    res = brinson_fachler(
        {"A": 0.6, "B": 0.4}, {"A": 0.5, "B": 0.5}, {"A": 0.10, "B": 0.02}, {"A": 0.08, "B": 0.03}
    )
    assert res.benchmark_return == pytest.approx(0.055, abs=1e-15)
    assert res.portfolio_return == pytest.approx(0.068, abs=1e-15)
    a, b = res.rows
    assert (a.allocation, b.allocation) == pytest.approx((0.0025, 0.0025), abs=1e-15)
    assert (a.selection, b.selection) == pytest.approx((0.010, -0.005), abs=1e-15)
    assert (a.interaction, b.interaction) == pytest.approx((0.002, 0.001), abs=1e-15)
    total = res.allocation + res.selection + res.interaction
    assert total == pytest.approx(0.013, abs=1e-15)  # 0.005 + 0.005 + 0.003 = 0.068 - 0.055
    assert total == pytest.approx(res.active, abs=1e-15)
    bhb = brinson_fachler(
        {"A": 0.6, "B": 0.4},
        {"A": 0.5, "B": 0.5},
        {"A": 0.10, "B": 0.02},
        {"A": 0.08, "B": 0.03},
        method="bhb",
    )
    assert bhb.allocation == pytest.approx(0.1 * 0.08 - 0.1 * 0.03, abs=1e-15)
    assert bhb.allocation + bhb.selection + bhb.interaction == pytest.approx(0.013, abs=1e-15)


def test_i6_lookback_straddle_payoff() -> None:
    assert lookback_straddle_payoff([100.0, 105.0, 95.0, 102.0]) == 10.0
    # (S_max - S_T) + (S_T - S_min) = 105 - 102 + 102 - 95
    assert (105.0 - 102.0) + (102.0 - 95.0) == 10.0
    prices = [100.0, 105.0, 95.0, 102.0, 110.0, 99.0, 101.0]
    assert lookback_straddle_payoffs(prices, 3, relative=False) == [10.0, 11.0]
    assert lookback_straddle_payoffs(prices, 3) == pytest.approx([0.10, 11.0 / 102.0], abs=1e-15)
    assert lookback_straddle_payoffs(prices, 4, relative=False) == [15.0]  # trailing steps dropped


def test_i7_fung_hsieh_recovers_loadings() -> None:
    rng = random.Random(77)
    n = 240
    ten_year = [4.0]
    spread = [2.0]
    for _ in range(n):
        ten_year.append(ten_year[-1] + 0.15 * rng.gauss(0, 1))
        spread.append(spread[-1] + 0.05 * rng.gauss(0, 1))
    baa = [t + s for t, s in zip(ten_year, spread, strict=True)]
    factors = {
        "PTFSBD": [0.15 * rng.gauss(0, 1) for _ in range(n)],
        "PTFSFX": [0.18 * rng.gauss(0, 1) for _ in range(n)],
        "PTFSCOM": [0.12 * rng.gauss(0, 1) for _ in range(n)],
        "SNPMRF": [0.04 * rng.gauss(0, 1) for _ in range(n)],
        "SCMLC": [0.03 * rng.gauss(0, 1) for _ in range(n)],
        "BD10RET": yield_changes(ten_year),  # CHANGES in the yield, not returns
        "BAAMTSY": credit_spread_changes(baa, ten_year),
    }
    assert factors["BAAMTSY"] == pytest.approx(yield_changes(spread), abs=1e-12)
    true = {"PTFSBD": 0.03, "PTFSFX": 0.02, "PTFSCOM": 0.01, "SNPMRF": 0.4, "SCMLC": 0.25,
            "BD10RET": -0.002, "BAAMTSY": -0.004}  # fmt: skip
    rf = 0.003
    y = [
        0.001 + rf + sum(true[k] * factors[k][t] for k in true) + 0.004 * rng.gauss(0, 1)
        for t in range(n)
    ]
    res = fung_hsieh_regression(y, factors, lags=newey_west_lag(n), risk_free=rf)
    assert res.names == ("alpha", *FUNG_HSIEH_FACTORS)
    for name, beta in true.items():
        assert abs(res.coef(name) - beta) < 3.5 * res.se(name), name
    assert res.coef("alpha") == pytest.approx(0.001, abs=4.0 * res.se("alpha"))
    assert res.r_squared > 0.8 and res.n_obs == n and res.lags == newey_west_lag(n)


# --------------------------------------------------------------------------- R cross-checks


def test_hac_matches_r_sandwich() -> None:
    d = _reg_data()
    x = {"f1": d["f1"], "f2": d["f2"], "f3": d["f3"]}
    fit = ols_hac(d["y"], x, lags=4)
    # R 4.6.2 / sandwich 3.1.3: m <- lm(y ~ f1 + f2 + f3); coef(m); NeweyWest(m, lag = 4,
    # prewhite = FALSE, adjust = FALSE); vcovHC(m, type = "HC0"); NeweyWest(..., adjust = TRUE)
    assert fit.coefficients == pytest.approx(
        (0.00147801502618, 0.49033414817510, 0.32178517522622, 0.10214722706264), abs=1e-12
    )
    assert fit.std_errors == pytest.approx(
        (0.00149979548106, 0.02082150390328, 0.05833636567946, 0.04616773007852), abs=1e-12
    )
    assert ols_hac(d["y"], x, lags=0).std_errors == pytest.approx(
        (0.00101330276818, 0.02319302190219, 0.05765693580029, 0.03930928195030), abs=1e-12
    )
    assert ols_hac(d["y"], x, lags=4, small_sample=True).std_errors == pytest.approx(
        (0.0015254348679, 0.0211774528310, 0.0593336407517, 0.0469569792169), abs=1e-11
    )
    assert fit.r_squared == pytest.approx(0.793242044284, abs=1e-11)
    assert fit.adj_r_squared == pytest.approx(1 - (1 - 0.793242044284) * 119 / 116, abs=1e-11)
    assert fit.t_stats[1] == pytest.approx(fit.coefficients[1] / fit.std_errors[1], abs=1e-15)
    assert all(0.0 <= p <= 1.0 for p in fit.p_values) and fit.p_values[1] < 1e-10
    # the lag-0 HAC is not the OLS formula; both are exposed
    assert fit.ols_std_errors[1] == pytest.approx(0.025693391184950794, abs=1e-12)
    cap = alpha_beta_hac(d["y"], d["f1"], lags=3)
    assert cap.names == ("alpha", "beta")
    assert cap.coef("beta") == pytest.approx(
        sum(
            (a - sum(d["f1"]) / 120) * (b - sum(d["y"]) / 120)
            for a, b in zip(d["f1"], d["y"], strict=True)
        )
        / sum((a - sum(d["f1"]) / 120) ** 2 for a in d["f1"]),
        abs=1e-12,
    )


def test_timing_regressions_match_r() -> None:
    d = _reg_data()
    tm = treynor_mazuy(d["y"], d["f1"], lags=3)
    # R: lm(y ~ f1 + I(f1^2)) and NeweyWest(lag = 3, prewhite = FALSE, adjust = FALSE)
    assert tm.names == ("alpha", "beta", "gamma")
    assert tm.coefficients == pytest.approx(
        (0.00201780078153, 0.50060938761516, 0.11069122820333), abs=1e-12
    )
    assert tm.std_errors == pytest.approx(
        (0.0017798383178, 0.0314213727623, 0.4736669514309), abs=1e-11
    )
    hm = henriksson_merton(d["y"], d["f1"], lags=3)
    # R: neg <- pmax(0, -f1); lm(y ~ f1 + neg)
    assert hm.coefficients == pytest.approx(
        (0.00183064959662, 0.51160342494203, 0.02361047295899), abs=1e-12
    )
    assert hm.std_errors == pytest.approx(
        (0.00217269929908, 0.06511993801564, 0.10574637712544), abs=1e-11
    )


def test_style_analysis_matches_r_quadprog() -> None:
    d = _reg_data()
    f = {"f1": d["f1"], "f2": d["f2"], "f3": d["f3"]}
    res = style_analysis(d["y"], f)
    # R quadprog 1.5.8: solve.QP(2 F'F, 2 F'y, cbind(1, I), c(1, 0, 0, 0), meq = 1)
    assert tuple(res.weights.values()) == pytest.approx(
        (0.508997846948, 0.377334864754, 0.113667288299), abs=1e-9
    )
    assert res.r_squared == pytest.approx(0.789599663546, abs=1e-9)
    assert res.residual_std == pytest.approx(0.0113701307966, abs=1e-10)
    assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-10)
    # binding long-only bound: y2 = y - 0.4 f3 pushes the f3 weight to zero
    y2 = [a - 0.4 * c for a, c in zip(d["y"], d["f3"], strict=True)]
    res2 = style_analysis(y2, f)
    assert tuple(res2.weights.values()) == pytest.approx(
        (0.524106390852, 0.475893609148, 0.0), abs=1e-9
    )
    assert res2.r_squared == pytest.approx(0.585926228438, abs=1e-9)
    assert res2.converged and res2.kkt < 1e-6


def test_style_weight_bounds_and_budget() -> None:
    d = _reg_data()
    f = {"f1": d["f1"], "f2": d["f2"], "f3": d["f3"]}
    capped = style_analysis(d["y"], f, upper=0.4)
    assert max(capped.weights.values()) <= 0.4 + 1e-9
    assert sum(capped.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert capped.r_squared <= style_analysis(d["y"], f).r_squared + 1e-12
    assert sum(style_analysis(d["y"], f, budget=0.8).weights.values()) == pytest.approx(
        0.8, abs=1e-9
    )


# --------------------------------------------------------------------------- rolling and bootstrap


def test_rolling_style_matches_window_fit_and_is_causal() -> None:
    d = _reg_data()
    f = {"f1": d["f1"], "f2": d["f2"], "f3": d["f3"]}
    roll = rolling_style(d["y"], f, 36)
    assert roll[:35] == [None] * 35 and roll[35] is not None
    t = 70
    direct = style_analysis(d["y"][t - 35 : t + 1], {k: v[t - 35 : t + 1] for k, v in f.items()})
    assert roll[t] is not None
    assert roll[t].weights == pytest.approx(direct.weights, abs=1e-12)
    # perturbation: change everything strictly after t -> outputs up to t unchanged
    y2 = d["y"][: t + 1] + [v + 0.3 for v in d["y"][t + 1 :]]
    f2 = {k: v[: t + 1] + [x - 0.2 for x in v[t + 1 :]] for k, v in f.items()}
    again = rolling_style(y2, f2, 36)
    for i in range(t + 1):
        a, b = roll[i], again[i]
        assert (a is None) == (b is None)
        if a is not None and b is not None:
            assert a.weights == b.weights


def test_style_bootstrap_intervals_are_seeded_and_bracket_estimates() -> None:
    d = _reg_data()
    f = {"f1": d["f1"], "f2": d["f2"], "f3": d["f3"]}
    ci = style_confidence_intervals(d["y"], f, n_boot=100, seed=3)
    again = style_confidence_intervals(d["y"], f, n_boot=100, seed=3)
    assert ci == again
    base = style_analysis(d["y"], f)
    for name, iv in ci.items():
        assert iv.weight == base.weights[name]
        assert 0.0 <= iv.lower <= iv.upper <= 1.0 and iv.std_error > 0.0
        assert iv.lower - 0.05 <= iv.weight <= iv.upper + 0.05
    wide = style_confidence_intervals(d["y"], f, n_boot=100, seed=3, level=0.99)
    assert all(wide[k].upper - wide[k].lower >= ci[k].upper - ci[k].lower - 1e-12 for k in ci)
    blocks = style_confidence_intervals(d["y"], f, n_boot=40, seed=3, block_length=4)
    assert set(blocks) == set(ci)


# --------------------------------------------------------------------------- linking


def _period(seed: int) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    segs = ["EQ", "FX", "CRYPTO", "FUT"]
    raw = [rng.uniform(0.1, 1.0) for _ in segs]
    raw_b = [rng.uniform(0.1, 1.0) for _ in segs]
    return {
        "wp": {s: v / sum(raw) for s, v in zip(segs, raw, strict=True)},
        "wb": {s: v / sum(raw_b) for s, v in zip(segs, raw_b, strict=True)},
        "rp": {s: rng.uniform(-0.04, 0.06) for s in segs},
        "rb": {s: rng.uniform(-0.04, 0.05) for s in segs},
    }


def test_brinson_single_period_sums_to_active_return() -> None:
    for seed in range(5):
        p = _period(seed)
        for method in ("fachler", "bhb"):
            res = brinson_fachler(p["wp"], p["wb"], p["rp"], p["rb"], method=method)  # type: ignore[arg-type]
            assert res.allocation + res.selection + res.interaction == pytest.approx(
                res.active, abs=1e-14
            )
        fach = brinson_fachler(p["wp"], p["wb"], p["rp"], p["rb"])
        assert math.fsum(r.allocation for r in fach.rows) == pytest.approx(
            math.fsum(
                (p["wp"][s] - p["wb"][s]) * (p["rb"][s] - fach.benchmark_return) for s in p["wp"]
            ),
            abs=1e-15,
        )
        assert fach.selection == pytest.approx(
            sum(p["wb"][s] * (p["rp"][s] - p["rb"][s]) for s in p["wb"]), abs=1e-15
        )


@pytest.mark.parametrize("method", ["carino", "menchero"])
def test_linking_reconciles_to_compounded_active_return(method: str) -> None:
    periods = []
    for seed in range(12):
        p = _period(seed)
        periods.append(brinson_fachler(p["wp"], p["wb"], p["rp"], p["rb"]))
    linked = link_attribution(periods, method=method)  # type: ignore[arg-type]
    rp = math.prod(1.0 + r.portfolio_return for r in periods) - 1.0
    rb = math.prod(1.0 + r.benchmark_return for r in periods) - 1.0
    assert linked.portfolio_return == pytest.approx(rp, abs=1e-15)
    assert linked.benchmark_return == pytest.approx(rb, abs=1e-15)
    assert linked.allocation + linked.selection + linked.interaction == pytest.approx(
        rp - rb, abs=1e-13
    )
    assert linked.active_return == pytest.approx(rp - rb, abs=1e-15)
    assert [r.segment for r in linked.rows] == ["EQ", "FX", "CRYPTO", "FUT"]


def test_carino_scaling_hand_computed_and_single_period_identity() -> None:
    p1 = brinson_fachler({"A": 1.0}, {"A": 1.0}, {"A": 0.10}, {"A": 0.05})
    p2 = brinson_fachler({"A": 1.0}, {"A": 1.0}, {"A": -0.02}, {"A": 0.01})
    linked = link_attribution([p1, p2], method="carino")
    k1 = (math.log(1.10) - math.log(1.05)) / 0.05
    k2 = (math.log(0.98) - math.log(1.01)) / (-0.03)
    rp, rb = 1.10 * 0.98 - 1.0, 1.05 * 1.01 - 1.0
    big_k = (math.log(1 + rp) - math.log(1 + rb)) / (rp - rb)
    expected = (0.05 * k1 + (-0.03) * k2) / big_k
    assert linked.rows[0].selection == pytest.approx(expected, abs=1e-14)
    assert expected == pytest.approx(rp - rb, abs=1e-14)
    for method in ("carino", "menchero"):
        one = link_attribution([p1], method=method)  # type: ignore[arg-type]
        assert one.rows[0].selection == pytest.approx(0.05, abs=1e-14)
    # Menchero: M + a_t with M = ((rp-rb)/T) / ((1+rp)^(1/T) - (1+rb)^(1/T))
    m = ((rp - rb) / 2) / ((1 + rp) ** 0.5 - (1 + rb) ** 0.5)
    gap = rp - rb - m * (0.05 - 0.03)
    c1 = m + gap * 0.05 / (0.05**2 + 0.03**2)
    c2 = m + gap * (-0.03) / (0.05**2 + 0.03**2)
    men = link_attribution([p1, p2], method="menchero")
    assert men.rows[0].selection == pytest.approx(c1 * 0.05 + c2 * (-0.03), abs=1e-14)
    assert men.rows[0].selection == pytest.approx(rp - rb, abs=1e-14)


def test_linking_when_cumulative_returns_are_equal() -> None:
    rp2 = 1.05 * 1.04 / 1.10 - 1.0
    p1 = brinson_fachler({"A": 1.0}, {"A": 1.0}, {"A": 0.10}, {"A": 0.05})
    p2 = brinson_fachler({"A": 1.0}, {"A": 1.0}, {"A": rp2}, {"A": 0.04})
    for method in ("carino", "menchero"):
        linked = link_attribution([p1, p2], method=method)  # type: ignore[arg-type]
        assert linked.active_return == pytest.approx(0.0, abs=1e-14)
        assert linked.rows[0].total == pytest.approx(0.0, abs=1e-13)


# --------------------------------------------------------------------------- linear clone


def test_rolling_clone_recovers_exact_factor_portfolio() -> None:
    rng = random.Random(8)
    n = 70
    f = {k: [0.03 * rng.gauss(0, 1) for _ in range(n)] for k in ("A", "B", "C")}
    r = [0.5 * f["A"][t] - 0.2 * f["B"][t] + 0.7 * f["C"][t] for t in range(n)]
    res = rolling_clone(r, f, window=24)
    assert res.clone[:24] == [None] * 24 and res.betas[23] is None
    for t in range(24, n):
        assert res.clone[t] == pytest.approx(r[t], abs=1e-9)
        assert res.betas[t] == pytest.approx({"A": 0.5, "B": -0.2, "C": 0.7}, abs=1e-8)
    diag = clone_diagnostics(r, res)
    assert diag.n == n - 24 and diag.correlation == pytest.approx(1.0, abs=1e-9)
    assert diag.tracking_error < 1e-9 and diag.r_squared == pytest.approx(1.0, abs=1e-9)


def test_rolling_clone_is_causal_and_alpha_is_optional() -> None:
    d = _reg_data()
    f = {"f1": d["f1"], "f2": d["f2"], "f3": d["f3"]}
    base = rolling_clone(d["y"], f, window=24)
    t = 60
    # returns[t] and later are unseen by clone[t]; factors after t are unseen as well
    y2 = d["y"][:t] + [v + 0.5 for v in d["y"][t:]]
    f2 = {k: v[: t + 1] + [x + 0.4 for x in v[t + 1 :]] for k, v in f.items()}
    again = rolling_clone(y2, f2, window=24)
    assert again.clone[: t + 1] == base.clone[: t + 1]
    assert again.betas[: t + 1] == base.betas[: t + 1]
    with_alpha = rolling_clone(d["y"], f, window=24, include_alpha=True)
    assert with_alpha.clone[t] == pytest.approx(base.clone[t] + base.alphas[t], abs=1e-15)  # type: ignore[operator]
    diag = clone_diagnostics(d["y"], base)
    assert 0.5 < diag.correlation <= 1.0 and diag.vol_clone > 0.0


# --------------------------------------------------------------------------- rejected input


def test_rejected_inputs() -> None:
    d = _reg_data()
    f = {"f1": d["f1"], "f2": d["f2"]}
    with pytest.raises(ValueError, match="lags"):
        ols_hac(d["y"], f, lags=-1)
    with pytest.raises(ValueError, match="lags"):
        ols_hac(d["y"], f, lags=500)
    with pytest.raises(TypeError):
        ols_hac(d["y"], f)  # type: ignore[call-arg]  # lag must be explicit
    with pytest.raises(ValueError, match="same length"):
        ols_hac(d["y"], {"f1": d["f1"][:-1]}, lags=1)
    with pytest.raises(ValueError, match="collinear"):
        ols_hac(d["y"], {"a": d["f1"], "b": d["f1"]}, lags=1)
    with pytest.raises(ValueError, match="finite"):
        ols_hac([float("nan")] * 10, {"a": [1.0] * 10}, lags=1)
    with pytest.raises(ValueError, match="regressor or an intercept"):
        ols_hac(d["y"], {}, lags=1, intercept=False)
    with pytest.raises(ValueError, match="equal length"):
        alpha_beta_hac(d["y"], d["f1"][:-1], lags=1)
    with pytest.raises(ValueError, match="risk_free"):
        treynor_mazuy(d["y"], d["f1"], lags=1, risk_free=[0.0, 0.0])
    with pytest.raises(ValueError, match="infeasible"):
        style_analysis(d["y"], f, upper=0.3)
    with pytest.raises(ValueError, match="observations"):
        style_analysis([0.01, 0.02], {"a": [0.0, 0.1], "b": [0.1, 0.0]})
    with pytest.raises(ValueError, match="window"):
        rolling_style(d["y"], f, 3)
    with pytest.raises(ValueError, match="n_boot"):
        style_confidence_intervals(d["y"], f, n_boot=5)
    with pytest.raises(ValueError, match="missing"):
        fung_hsieh_regression(d["y"], {"PTFSBD": d["f1"]}, lags=2)
    with pytest.raises(ValueError, match="at least two"):
        lookback_straddle_payoff([100.0])
    with pytest.raises(ValueError, match="at least two"):
        yield_changes([4.0])
    with pytest.raises(ValueError, match="equal length"):
        credit_spread_changes([5.0, 6.0], [4.0])
    with pytest.raises(ValueError, match="window"):
        rolling_clone(d["y"], f, window=3)
    w = {"A": 0.6, "B": 0.4}
    with pytest.raises(ValueError, match="sum to 1"):
        brinson_fachler({"A": 0.6, "B": 0.3}, w, {"A": 0.1, "B": 0.1}, {"A": 0.1, "B": 0.1})
    with pytest.raises(ValueError, match="same segments"):
        brinson_fachler(w, w, {"A": 0.1}, {"A": 0.1, "B": 0.1})
    with pytest.raises(ValueError, match="method"):
        brinson_fachler(w, w, {"A": 0.1, "B": 0.1}, {"A": 0.1, "B": 0.1}, method="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        link_attribution([])
    one = brinson_fachler({"A": 1.0}, {"A": 1.0}, {"A": 0.1}, {"A": 0.0})
    other = brinson_fachler({"B": 1.0}, {"B": 1.0}, {"B": 0.1}, {"B": 0.0})
    with pytest.raises(ValueError, match="same segments"):
        link_attribution([one, other])
    with pytest.raises(ValueError, match="method"):
        link_attribution([one], method="grap")  # type: ignore[arg-type]
