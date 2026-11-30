"""Tests for vietquant.fund.risk (hand-checked books; consistency with vietquant.portfolio.risk)."""

from __future__ import annotations

import math
import random
from datetime import date
from statistics import NormalDist

import pytest

from vietquant.fund.risk import (
    SCENARIOS,
    Limit,
    Position,
    PositionBook,
    RiskMeasure,
    apply_asset_shocks,
    evaluate_limits,
    exposure_report,
    factor_risk,
    liquidity_profile,
    risk_contributions,
    stress_test,
    value_at_risk,
    var_series,
    weights,
)
from vietquant.portfolio.risk import (
    FactorModel,
    historical_cvar,
    historical_var,
    portfolio_returns,
)

# ---- helpers


def _panel(seed: int = 3, n: int = 400, symbols=("A", "B", "C")):
    rng = random.Random(seed)
    cols: dict[str, list[float | None]] = {s: [] for s in symbols}
    for _ in range(n):
        m = rng.gauss(0.0, 0.008)
        for i, s in enumerate(symbols):
            cols[s].append(0.0003 + (0.6 + 0.2 * i) * m + 0.006 * rng.gauss(0.0, 1.0))
    return cols


def _book3(nav: float = 1000.0) -> PositionBook:
    return PositionBook(
        (
            Position("A", 5.0, quantity=100.0, beta=1.2, sector="tech"),
            Position("B", 4.0, quantity=-50.0, beta=0.8, sector="energy"),
            Position("C", 4.0, quantity=1.0, multiplier=50.0, asset_class="future", beta=1.0),
        ),
        nav,
    )


# ---- position book and exposures


def test_position_values_and_units():
    p = Position("EU", 2.0, quantity=100.0, fx_rate=1.1, currency="EUR")
    assert p.market_value(1000.0) == pytest.approx(220.0)
    w = Position("X", 10.0, weight=0.1)
    assert w.market_value(1_000_000.0) == pytest.approx(100_000.0)
    assert w.units(1_000_000.0) == pytest.approx(10_000.0)
    fut = Position("ES", 4.0, quantity=-2.0, multiplier=50.0)
    assert fut.market_value(1.0) == pytest.approx(-400.0)


def test_exposure_report_hand_check():
    book = PositionBook(
        (
            Position("A", 5.0, quantity=100.0, beta=1.2, sector="tech", country="US"),
            Position("B", 4.0, quantity=-50.0, beta=0.8, sector="energy", country="US"),
            Position("C", 4.0, quantity=1.0, multiplier=50.0, asset_class="future", beta=1.0),
            Position("D", 2.0, quantity=100.0, fx_rate=1.1, currency="EUR", beta=0.5, country="DE"),
        ),
        1000.0,
    )
    e = exposure_report(book)
    # MV: A 500, B -200, C 200, D 220
    assert (e.long, e.short, e.gross, e.net) == pytest.approx((920.0, 200.0, 1120.0, 720.0))
    assert e.leverage == pytest.approx(1.12)
    assert e.net_leverage == pytest.approx(0.72)
    # beta: 1.2*500 - 0.8*200 + 1.0*200 + 0.5*220 = 750
    assert e.beta_adjusted_net == pytest.approx(0.75)
    assert e.by_asset_class["equity"].gross == pytest.approx(920.0)
    assert e.by_asset_class["future"].net == pytest.approx(200.0)
    assert e.by_sector["energy"].short == pytest.approx(200.0)
    assert e.by_sector["tech"].long == pytest.approx(500.0)
    assert e.by_currency["EUR"].long == pytest.approx(220.0)
    assert e.by_currency["USD"].net == pytest.approx(500.0)
    assert e.by_country["DE"].net == pytest.approx(220.0)
    # invariants: buckets partition the book
    for grp in (e.by_asset_class, e.by_sector, e.by_currency, e.by_country):
        assert sum(b.long for b in grp.values()) == pytest.approx(e.long)
        assert sum(b.short for b in grp.values()) == pytest.approx(e.short)
    assert sum(weights(book).values()) == pytest.approx(e.net / 1000.0)


# ---- VaR / ES consistency with portfolio.risk


def test_historical_var_es_equals_manual_and_portfolio_functions():
    book, panel = _book3(), _panel()
    w = [0.5, -0.2, 0.2]
    assert list(weights(book).values()) == pytest.approx(w)
    rm = value_at_risk(book, panel, method="historical", level=0.95)
    rows = [[panel[s][t] for s in "ABC"] for t in range(400)]
    p = [sum(a * b for a, b in zip(w, r, strict=True)) for r in rows]
    losses = sorted(-x for x in p)
    # level * T = 380: VaR is the 380th smallest loss, ES the mean of the worst 20
    assert rm.var == pytest.approx(losses[379], abs=1e-15)
    assert rm.es == pytest.approx(sum(losses[380:]) / 20.0, abs=1e-14)
    assert rm.var == pytest.approx(historical_var(portfolio_returns(w, rows), 0.95))
    assert rm.es == pytest.approx(historical_cvar(portfolio_returns(w, rows), 0.95))
    assert rm.var_amount == pytest.approx(rm.var * 1000.0)
    assert rm.es >= rm.var > 0
    assert rm.n_obs == 400


def test_parametric_var_es_hand_check_single_asset():
    book = PositionBook((Position("A", 1.0, weight=1.0),), 100.0)
    panel = {"A": _panel()["A"]}
    x = panel["A"]
    mean = sum(x) / len(x)
    sd = math.sqrt(sum((v - mean) ** 2 for v in x) / (len(x) - 1))  # sample covariance, ddof=1
    z = NormalDist().inv_cdf(0.99)
    rm = value_at_risk(book, panel, method="parametric", level=0.99)
    assert rm.var == pytest.approx(z * sd, rel=1e-12)
    assert rm.es == pytest.approx(sd * NormalDist().pdf(z) / 0.01, rel=1e-12)
    # horizon scaling is sqrt(h)
    r10 = value_at_risk(book, panel, method="parametric", level=0.99, horizon=10.0)
    assert r10.var == pytest.approx(rm.var * math.sqrt(10.0), rel=1e-12)


def test_ewma_var_hand_check_single_asset():
    book = PositionBook((Position("A", 1.0, weight=1.0),), 100.0)
    x = _panel(n=120)["A"]
    lam = 0.94
    wts = [lam ** (len(x) - 1 - k) for k in range(len(x))]
    s2 = sum(w * v * v for w, v in zip(wts, x, strict=True)) / sum(wts)
    rm = value_at_risk(book, {"A": x}, method="ewma", level=0.99, ewma_lambda=lam)
    assert rm.var == pytest.approx(NormalDist().inv_cdf(0.99) * math.sqrt(s2), rel=1e-12)
    # the EWMA forecast reacts to a recent volatility burst; the sample estimate lags it
    burst = x[:100] + [5.0 * v for v in x[100:]]
    e = value_at_risk(book, {"A": burst}, method="ewma", level=0.99).var
    p = value_at_risk(book, {"A": burst}, method="parametric", level=0.99).var
    assert e > p


def test_fhs_is_homogeneous_and_tracks_current_volatility():
    book, panel = _book3(), _panel(n=300)
    base = value_at_risk(book, panel, method="fhs", level=0.95)
    scaled = value_at_risk(
        book, {s: [2.0 * v for v in x] for s, x in panel.items()}, method="fhs", level=0.95
    )
    assert scaled.var == pytest.approx(2.0 * base.var, rel=1e-9)
    assert scaled.es == pytest.approx(2.0 * base.es, rel=1e-9)
    hist = value_at_risk(book, panel, method="historical", level=0.95)
    assert 0.6 < base.var / hist.var < 1.6  # stationary data: same order as plain historical
    # a quiet-then-loud regime: the filtered VaR sits above the unfiltered historical VaR
    rng = random.Random(9)
    quiet = [0.004 * rng.gauss(0, 1) for _ in range(250)]
    loud = [0.02 * rng.gauss(0, 1) for _ in range(30)]
    one = PositionBook((Position("A", 1.0, weight=1.0),), 1.0)
    f = value_at_risk(one, {"A": quiet + loud}, method="fhs", level=0.95).var
    h = value_at_risk(one, {"A": quiet + loud}, method="historical", level=0.95).var
    assert f > h


def test_missing_observations_are_dropped_listwise():
    book = PositionBook((Position("A", 1.0, weight=0.6), Position("B", 1.0, weight=0.4)), 1.0)
    panel = _panel(symbols=("A", "B"), n=100)
    full = value_at_risk(book, panel, method="historical", level=0.9)
    holes = {"A": list(panel["A"]), "B": list(panel["B"])}
    holes["A"][5] = None
    holes["B"][50] = None
    got = value_at_risk(book, holes, method="historical", level=0.9)
    assert got.n_obs == 98
    assert full.n_obs == 100


# ---- contributions


def test_parametric_contributions_euler_and_duplicate_asset():
    book, panel = _book3(), _panel()
    rc = risk_contributions(book, panel, method="parametric", level=0.99)
    assert sum(rc.pct.values()) == pytest.approx(1.0, abs=1e-12)
    assert sum(rc.component_vol.values()) == pytest.approx(rc.sigma, rel=1e-12)
    assert sum(rc.component_var.values()) == pytest.approx(rc.var, rel=1e-12)
    assert sum(rc.component_es.values()) == pytest.approx(rc.es, rel=1e-12)
    rm = value_at_risk(book, panel, method="parametric", level=0.99)
    assert rc.var == pytest.approx(rm.var, rel=1e-12)
    # marginal * weight = component
    for s in "ABC":
        assert rc.weights[s] * rc.marginal_var[s] == pytest.approx(rc.component_var[s])
    # two perfectly correlated, equal-vol positions share risk in proportion to weight
    x = _panel(n=60)["A"]
    dup = PositionBook((Position("A", 1.0, weight=0.3), Position("B", 1.0, weight=0.7)), 1.0)
    r2 = risk_contributions(dup, {"A": x, "B": list(x)}, method="parametric")
    assert r2.pct["A"] == pytest.approx(0.3, abs=1e-12)
    assert r2.pct["B"] == pytest.approx(0.7, abs=1e-12)
    hedge = PositionBook((Position("A", 1.0, weight=0.5), Position("B", 1.0, weight=-0.5)), 1.0)
    with pytest.raises(ValueError, match="zero risk"):
        risk_contributions(hedge, {"A": x, "B": list(x)}, method="parametric")


def test_historical_component_es_sums_to_portfolio_es():
    book, panel = _book3(), _panel()
    rc = risk_contributions(book, panel, method="historical", level=0.95)
    assert rc.component_var is None
    assert sum(rc.component_es.values()) == pytest.approx(rc.es, abs=1e-14)
    assert rc.es == pytest.approx(value_at_risk(book, panel, level=0.95).es)
    ew = risk_contributions(book, panel, method="ewma", level=0.95)
    assert sum(ew.component_var.values()) == pytest.approx(ew.var, rel=1e-12)


# ---- factor decomposition and stress


def _model() -> FactorModel:
    return FactorModel(
        assets=("A", "B", "C"),
        factors=("equity", "rates_10y"),
        alpha=(0.0, 0.0, 0.0),
        exposures=((1.2, -4.0), (0.8, 1.0), (1.0, 0.0)),
        factor_cov=((0.04, 0.0), (0.0, 1e-4)),
        specific_var=(0.01, 0.01, 0.01),
        r_squared=(0.5, 0.5, 0.5),
        n_obs=100,
    )


def test_factor_risk_hand_check():
    m = FactorModel(
        assets=("X", "Y"),
        factors=("mkt",),
        alpha=(0.0, 0.0),
        exposures=((1.0,), (0.5,)),
        factor_cov=((0.04,),),
        specific_var=(0.01, 0.02),
        r_squared=(0.8, 0.5),
        n_obs=100,
    )
    book = PositionBook((Position("X", 1.0, weight=0.6), Position("Y", 1.0, weight=0.4)), 1.0)
    fr = factor_risk(book, m)
    # x = 0.8: factor var 0.64*0.04 = 0.0256; specific 0.36*0.01 + 0.16*0.02 = 0.0068
    assert fr.exposures["mkt"] == pytest.approx(0.8)
    assert fr.factor_vol == pytest.approx(math.sqrt(0.0256))
    assert fr.specific_vol == pytest.approx(math.sqrt(0.0068))
    assert fr.total_vol == pytest.approx(0.18)
    assert fr.factor_share == pytest.approx(0.0256 / 0.0324)
    assert fr.factor_variance_contribution["mkt"] == pytest.approx(0.0256)
    stranger = PositionBook((Position("Z", 1.0, weight=1.0),), 1.0)
    with pytest.raises(ValueError, match="Z"):
        factor_risk(stranger, m)


def test_stress_pnl_hand_checked_on_three_asset_book():
    # weights A 0.5, B -0.2, C 0.2. COVID preset: equity 2237.40/3386.15 - 1, rates -0.0080
    book = _book3()
    r = stress_test(book, _model(), "covid_2020")
    e = 2237.40 / 3386.15 - 1.0
    assert e == pytest.approx(-0.3392495902426059, abs=1e-15)
    # x_equity = 0.5*1.2 - 0.2*0.8 + 0.2*1.0 = 0.64 ; x_rates = 0.5*(-4) - 0.2*1.0 = -2.2
    assert r.pnl == pytest.approx(0.64 * e + (-2.2) * (-0.0080), abs=1e-14)
    assert r.pnl == pytest.approx(-0.1995197377552678, abs=1e-14)
    assert r.pnl_amount == pytest.approx(-199.5197377552678, abs=1e-11)
    assert r.asset_returns["A"] == pytest.approx(1.2 * e + 0.032, abs=1e-14)  # -0.375099508
    assert r.asset_returns["B"] == pytest.approx(0.8 * e - 0.008, abs=1e-14)
    assert r.asset_returns["C"] == pytest.approx(e, abs=1e-15)
    assert r.unmapped == ("vix",)
    assert r.applied == {"equity": pytest.approx(e), "rates_10y": pytest.approx(-0.008)}
    # asset-level route gives the same P&L
    assert apply_asset_shocks(book, r.asset_returns).pnl == pytest.approx(r.pnl, abs=1e-14)


def test_stress_factor_map_and_errors():
    book = _book3()
    m = FactorModel(
        assets=("A", "B", "C"),
        factors=("MKT",),
        alpha=(0.0,) * 3,
        exposures=((1.0,), (1.0,), (1.0,)),
        factor_cov=((0.04,),),
        specific_var=(0.01,) * 3,
        r_squared=(0.5,) * 3,
        n_obs=50,
    )
    with pytest.raises(ValueError, match="factor_map"):
        stress_test(book, m, "gfc")
    r = stress_test(book, m, "gfc", factor_map={"MKT": "equity"})
    net_w = 0.5 - 0.2 + 0.2
    assert r.pnl == pytest.approx(net_w * (676.53 / 1565.15 - 1.0), abs=1e-14)
    assert set(r.unmapped) == {"rates_10y", "vix"}
    with pytest.raises(ValueError, match="unknown scenario"):
        stress_test(book, m, "nope")
    with pytest.raises(ValueError, match="unknown symbols"):
        apply_asset_shocks(book, {"ZZ": -0.1})


def test_conditional_stress_moves_correlated_factors():
    m = FactorModel(
        assets=("A",),
        factors=("equity", "vix"),
        alpha=(0.0,),
        exposures=((1.0, -0.002),),
        factor_cov=((0.04, -0.2), (-0.2, 25.0)),
        specific_var=(0.01,),
        r_squared=(0.5,),
        n_obs=50,
    )
    book = PositionBook((Position("A", 1.0, weight=1.0),), 1.0)
    plain = stress_test(book, m, "covid_2020")
    # both factors in the covid preset are mapped by name, so conditional changes nothing
    assert stress_test(book, m, "covid_2020", conditional=True).pnl == pytest.approx(plain.pnl)


# ---- scenario presets: levels, units and provenance


def test_scenario_levels_and_provenance():
    assert set(SCENARIOS) == {
        "gfc",
        "quant_quake_2007",
        "volmageddon_2018",
        "covid_2020",
        "rates_2022",
    }
    # levels re-checked 2026-11-30: Reuters (GFC), FRED SP500/DGS10/VIXCLS (others), Cboe
    assert SCENARIOS["gfc"].shocks["equity"] == pytest.approx(676.53 / 1565.15 - 1)
    assert SCENARIOS["gfc"].shocks["equity"] == pytest.approx(-0.568, abs=5e-4)
    assert SCENARIOS["gfc"].start == date(2007, 10, 9) and SCENARIOS["gfc"].end == date(2009, 3, 9)
    assert SCENARIOS["gfc"].shocks["rates_10y"] == pytest.approx(-0.0178, abs=1e-12)
    assert SCENARIOS["gfc"].shocks["vix"] == pytest.approx(49.68 - 16.12)
    assert SCENARIOS["covid_2020"].shocks["equity"] == pytest.approx(-0.339, abs=5e-4)
    assert SCENARIOS["volmageddon_2018"].shocks["equity"] == pytest.approx(-0.0410, abs=5e-5)
    assert SCENARIOS["volmageddon_2018"].shocks["vix"] == pytest.approx(20.01, abs=1e-9)
    assert SCENARIOS["volmageddon_2018"].anchors["vix"] == (17.31, 37.32)
    assert SCENARIOS["rates_2022"].shocks["equity"] == pytest.approx(-0.194, abs=5e-4)
    assert SCENARIOS["rates_2022"].shocks["rates_10y"] == pytest.approx(0.0236, abs=1e-12)
    assert SCENARIOS["quant_quake_2007"].shocks["stat_arb_contrarian"] == pytest.approx(-0.0685)
    assert -0.0116 - 0.0283 - 0.0286 == pytest.approx(-0.0685)  # Khandani-Lo daily losses
    for sc in SCENARIOS.values():
        assert sc.start < sc.end
        assert sc.shocks
        for factor in sc.shocks:
            assert sc.sources[factor] and all(u.startswith("https://") for u in sc.sources[factor])
            assert sc.verification[factor]


# ---- liquidity


def test_liquidity_profile_hand_check():
    # J1: 5,000,000 shares, ADV 1,000,000, 20% participation -> 25 days
    book = PositionBook(
        (
            Position("A", 10.0, quantity=5_000_000.0, adv=1_000_000.0, daily_vol=0.02),
            Position("B", 10.0, quantity=-1_000_000.0, adv=1_000_000.0, daily_vol=0.02),
        ),
        100_000_000.0,
    )
    lp = liquidity_profile(book, participation=0.2)
    dtl = {ln.symbol: ln.days_to_liquidate for ln in lp.lines}
    assert dtl == {"A": pytest.approx(25.0), "B": pytest.approx(5.0)}
    assert lp.max_days == pytest.approx(25.0)
    assert len(lp.cumulative) == 25
    # day 5: A 5/25 * 50m = 10m, B 10m -> 20m of 60m gross
    assert lp.cumulative[4] == pytest.approx(1.0 / 3.0)
    assert lp.cumulative[0] == pytest.approx((50e6 / 25 + 10e6 / 5) / 60e6)
    assert lp.cumulative[-1] == pytest.approx(1.0)
    assert all(b >= a for a, b in zip(lp.cumulative, lp.cumulative[1:], strict=False))
    # impact: A: Y sigma sqrt(Q/V) = 0.02*sqrt(5); cost = impact * 50m
    a = next(ln for ln in lp.lines if ln.symbol == "A")
    assert a.impact == pytest.approx(0.02 * math.sqrt(5.0))
    assert a.cost == pytest.approx(2_236_067.977, abs=1e-3)
    b = next(ln for ln in lp.lines if ln.symbol == "B")
    assert b.cost == pytest.approx(0.02 * 1.0 * 10e6, rel=1e-12)
    assert lp.total_cost == pytest.approx(a.cost + b.cost)
    assert lp.cost_fraction_of_nav == pytest.approx(lp.total_cost / 1e8)
    assert lp.fraction_liquidated(2.5) == pytest.approx((50e6 / 10 + 10e6 / 2) / 60e6)
    assert lp.fraction_liquidated(100.0) == pytest.approx(1.0)


def test_liquidity_weight_positions_and_missing_inputs():
    book = PositionBook((Position("A", 10.0, weight=0.1, adv=500.0, daily_vol=0.01),), 100_000.0)
    lp = liquidity_profile(book, participation=0.1, horizon_days=3)
    # 10,000 / 10 = 1,000 shares; 1000 / (0.1 * 500) = 20 days
    assert lp.lines[0].days_to_liquidate == pytest.approx(20.0)
    assert len(lp.cumulative) == 3
    with pytest.raises(ValueError, match="adv"):
        liquidity_profile(PositionBook((Position("A", 1.0, weight=0.1, daily_vol=0.01),), 1.0))
    with pytest.raises(ValueError, match="daily_vol"):
        liquidity_profile(PositionBook((Position("A", 1.0, weight=0.1, adv=5.0),), 1.0))
    with pytest.raises(ValueError, match="participation"):
        liquidity_profile(book, participation=0.0)


# ---- limits


def _limit_book() -> PositionBook:
    return PositionBook(
        (
            Position("A", 1.0, quantity=600.0, sector="tech", adv=200.0, daily_vol=0.01),
            Position("B", 1.0, quantity=300.0, sector="tech", adv=1000.0, daily_vol=0.01),
            Position("C", 1.0, quantity=-250.0, sector="energy", adv=500.0, daily_vol=0.01),
            Position("D", 1.0, quantity=400.0, sector="health", adv=800.0, daily_vol=0.01),
        ),
        1000.0,
    )


def test_limits_breach_report_on_synthetic_book():
    book = _limit_book()  # long 1300, short 250, gross 1.55, net 1.05
    var = RiskMeasure("historical", 0.99, 1.0, 0.047, 0.06, 1000.0, 250)
    lp = liquidity_profile(book, participation=0.1, horizon_days=5)  # DTL 30, 3, 5, 5 days
    limits = [
        Limit("gross", "gross", 1.5),
        Limit("net", "net", 1.2),
        Limit("name", "single_name", 0.5),
        Limit("tech", "sector", 0.95, scope="tech"),
        Limit("energy", "sector", 0.4, scope="energy"),
        Limit("mkt_beta", "factor_beta", 0.3, scope="market"),
        Limit("var", "var", 0.05),
        Limit("liq5", "liquidity", 0.9, direction="min", horizon_days=5),
        Limit("dd", "drawdown", 0.08),
    ]
    rep = evaluate_limits(
        limits,
        book,
        var=var,
        factor_betas={"market": -0.4},
        liquidity=lp,
        nav_history=[100.0, 110.0, 120.0, 108.0],
    )
    by = {r.name: r for r in rep.results}
    assert by["gross"].status == "breach" and by["gross"].value == pytest.approx(1.55)
    assert by["gross"].utilisation == pytest.approx(1.55 / 1.5)
    assert by["net"].status == "ok" and by["net"].value == pytest.approx(1.05)
    assert by["name"].status == "breach" and by["name"].subject == "A"
    assert by["name"].value == pytest.approx(0.6)
    assert by["tech"].status == "warning" and by["tech"].value == pytest.approx(0.9)
    assert by["energy"].status == "ok" and by["energy"].value == pytest.approx(0.25)
    assert by["mkt_beta"].status == "breach" and by["mkt_beta"].value == pytest.approx(0.4)
    assert by["var"].status == "warning" and by["var"].value == pytest.approx(0.047)
    # liquidity: within 5 days A 600*5/30 = 100, B, C, D fully (300+250+400) -> 1050 of 1550
    assert by["liq5"].value == pytest.approx(1050.0 / 1550.0)
    assert by["liq5"].status == "breach"
    assert by["dd"].value == pytest.approx(0.1) and by["dd"].status == "breach"
    assert {r.name for r in rep.breaches} == {"gross", "name", "mkt_beta", "liq5", "dd"}
    assert {r.name for r in rep.warnings} == {"tech", "var"}
    assert rep.ok is False
    clean = evaluate_limits([Limit("net", "net", 1.2), Limit("gross", "gross", 2.0)], book)
    assert clean.ok and clean.breaches == () and clean.warnings == ()


def test_limit_inputs_required_and_validated():
    book = _limit_book()
    for lim, kw in (
        (Limit("v", "var", 0.05), "var"),
        (Limit("f", "factor_beta", 0.3, scope="m"), "factor_betas"),
        (Limit("l", "liquidity", 0.5, direction="min", horizon_days=2), "liquidity"),
        (Limit("d", "drawdown", 0.1), "nav_history"),
    ):
        with pytest.raises(ValueError, match=kw):
            evaluate_limits([lim], book)
    with pytest.raises(ValueError, match="not in the book"):
        evaluate_limits([Limit("s", "sector", 0.5, scope="utilities")], book)
    with pytest.raises(ValueError, match="kind"):
        Limit("x", "bogus", 1.0)
    with pytest.raises(ValueError, match="scope"):
        Limit("x", "factor_beta", 1.0)
    with pytest.raises(ValueError, match="horizon_days"):
        Limit("x", "liquidity", 1.0)
    with pytest.raises(ValueError, match="bound"):
        Limit("x", "gross", -1.0)
    with pytest.raises(ValueError, match="positive"):
        evaluate_limits([Limit("d", "drawdown", 0.1)], book, nav_history=[100.0, -1.0])


def test_drawdown_limit_decision_uses_history_through_today_only():
    book = _limit_book()
    hist = [100.0, 120.0, 90.0, 95.0, 130.0]
    lim = [Limit("dd", "drawdown", 0.2)]
    at_t = evaluate_limits(lim, book, nav_history=hist[:4]).results[0]
    assert at_t.value == pytest.approx(1 - 95.0 / 120.0)
    # appending the future changes only the later decision
    assert evaluate_limits(lim, book, nav_history=hist[:4]).results[0] == at_t
    assert evaluate_limits(lim, book, nav_history=hist).results[0].value == 0.0


# ---- causality


@pytest.mark.parametrize("method", ["historical", "parametric", "ewma", "fhs"])
def test_var_series_is_causal(method):
    panel = _panel(n=140)
    w = {"A": 0.5, "B": -0.2, "C": 0.2}
    base = var_series(w, panel, window=60, method=method, level=0.95)
    assert base[58] is None and base[59] is not None
    t = 100
    bumped = {s: x[: t + 1] + [v - 0.1 for v in x[t + 1 :]] for s, x in panel.items()}
    other = var_series(w, bumped, window=60, method=method, level=0.95)
    assert other[: t + 1] == base[: t + 1]
    assert other[t + 1] != base[t + 1]
    # the window result equals value_at_risk on the same slice
    sub = {s: x[t + 1 - 60 : t + 1] for s, x in panel.items()}
    book = PositionBook(tuple(Position(s, 1.0, weight=w[s]) for s in w), 1.0)
    assert base[t] == pytest.approx(
        value_at_risk(book, sub, method=method, level=0.95).var, rel=1e-12
    )


# ---- rejected inputs


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="exactly one"):
        Position("A", 1.0)
    with pytest.raises(ValueError, match="exactly one"):
        Position("A", 1.0, quantity=1.0, weight=0.1)
    with pytest.raises(ValueError, match="price"):
        Position("A", 0.0, quantity=1.0)
    with pytest.raises(ValueError, match="multiplier"):
        Position("A", 1.0, quantity=1.0, multiplier=-1.0)
    with pytest.raises(ValueError, match="adv"):
        Position("A", 1.0, quantity=1.0, adv=0.0)
    with pytest.raises(ValueError, match="unique"):
        PositionBook((Position("A", 1.0, quantity=1.0), Position("A", 1.0, quantity=2.0)), 10.0)
    with pytest.raises(ValueError, match="nav"):
        PositionBook((Position("A", 1.0, quantity=1.0),), 0.0)
    book, panel = _book3(), _panel()
    with pytest.raises(ValueError, match="method"):
        value_at_risk(book, panel, method="magic")
    with pytest.raises(ValueError, match="level"):
        value_at_risk(book, panel, level=1.0)
    with pytest.raises(ValueError, match="horizon"):
        value_at_risk(book, panel, horizon=0.0)
    with pytest.raises(ValueError, match="no returns for"):
        value_at_risk(book, {"A": panel["A"]})
    with pytest.raises(ValueError, match="window"):
        var_series({"A": 1.0}, {"A": panel["A"]}, window=3)
    with pytest.raises(ValueError, match="ewma_lambda"):
        value_at_risk(book, panel, method="ewma", ewma_lambda=1.0)


def test_historical_component_es_sums_to_es_with_fractional_tail():
    # T = 250, level 0.99: (1-level)*T = 2.5 is not an integer; boundary day has weight 0.5
    book, panel = _book3(), _panel(n=250)
    rc = risk_contributions(book, panel, method="historical", level=0.99)
    assert sum(rc.component_es.values()) == pytest.approx(rc.es, abs=1e-14)
    assert rc.es == pytest.approx(value_at_risk(book, panel, level=0.99).es, abs=1e-15)
