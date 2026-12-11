"""Momentum upgrades: crash guard, residual momentum, value-momentum and multi-factor blends.

Planted effects on seeded synthetic panels: the dynamic scale falls in a planted momentum crash,
residual momentum ranks the planted residual winners first while total-return momentum ranks them
last, and the blends equal their hand-built definitions.  Oracles are explicit OLS loops and
``portfolio.risk.fit_factor_model``.
"""

from __future__ import annotations

import math
import random
import statistics

import pytest
from test_fund_strategies import SYMBOLS, equity_returns, panel_of, paths, run, schedule

from vietquant.backtest.strategy import build_strategy
from vietquant.fund.momentum import (
    dynamic_momentum_scale,
    dynamic_momentum_weights,
    momentum_scores,
    multi_factor_blend,
    residual_momentum_scores,
    residual_momentum_weights,
    value_momentum_weights,
)
from vietquant.fund.signals import (
    backtest_weights,
    cross_sectional_momentum,
    rank_weights,
    value_scores,
    value_weights,
)
from vietquant.fund.strategies import (
    CrossSectionalMomentumLS,
    MultiFactorBlend,
    ResidualMomentumLS,
    ValueMomentumLS,
)
from vietquant.portfolio.risk import fit_factor_model

# ------------------------------------------------------------------------ crash guard

GUARD = {
    "bear_window": 120,
    "variance_window": 40,
    "wml_variance_window": 40,
    "min_periods": 60,
}


def crash_series(seed: int = 5) -> tuple[list[float], list[float], list[bool]]:
    """Market and WML returns: a calm bull market with two panics (a bear market with high
    volatility, then a sharp rebound) in which the WML mean is planted at -0.3% a day."""
    rng = random.Random(seed)
    episodes = [
        (400, 0.0004, 0.008, False),
        (100, -0.003, 0.02, True),
        (60, 0.008, 0.03, True),
        (400, 0.0004, 0.008, False),
        (100, -0.003, 0.02, True),
        (60, 0.008, 0.03, True),
        (300, 0.0004, 0.008, False),
    ]
    market, wml, panic = [], [], []
    for length, drift, vol, stressed in episodes:
        for _ in range(length):
            market.append(rng.gauss(drift, vol))
            wml.append(rng.gauss(-0.003 if stressed else 0.0012, 0.008))
            panic.append(stressed)
    return wml, market, panic


def test_the_dynamic_scale_cuts_exposure_in_a_planted_crash() -> None:
    wml, market, panic = crash_series()
    out = dynamic_momentum_scale(wml, market, **GUARD)
    second = range(960, 1120)  # the second panic; the first one trained the forecast
    calm = [out.scale[i] for i in range(700, len(wml)) if not panic[i] and out.scale[i] is not None]
    assert statistics.median(calm) > 0.1
    assert all(out.scale[i] is not None for i in second)
    # the paper's weight turns negative in a panic: the forecast mean is negative there
    assert statistics.fmean(out.scale[i] for i in second) < 0 < statistics.median(calm)
    assert all(out.mean[i] < 0 for i in range(1040, 1100))
    static = sum(wml[i] for i in second)
    dynamic = sum(out.returns[i] for i in second)
    assert static < -0.4 and dynamic > 0.5  # the static book loses 48%, the guarded one gains
    # a pure exposure cut: floored at zero the guard sits out the panic instead of flipping
    cut = dynamic_momentum_scale(wml, market, min_scale=0.0, **GUARD)
    assert min(cut.scale[i] for i in second) == 0.0 and min(s for s in cut.scale if s) >= 0.0
    assert sum(cut.returns[i] for i in second) > static + 0.35
    capped = dynamic_momentum_scale(wml, market, max_scale=0.5, **GUARD)
    assert max(s for s in capped.scale if s is not None) == 0.5


def test_the_mean_forecast_is_the_expanding_regression_of_wml_on_the_bear_variance_term() -> None:
    wml, market, _ = crash_series()
    out = dynamic_momentum_scale(wml, market, **GUARD)
    t = 1075  # inside the second panic: bear = 1 and the market variance is high
    assert out.bear[t] is True
    pairs = []
    for s in range(1, t + 1):
        prior = out.bear[s - 1], out.market_variance[s - 1]
        if prior[0] is not None and prior[1] is not None:
            pairs.append((prior[1] if prior[0] else 0.0, wml[s]))
    n = len(pairs)
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    slope = sum((x - mx) * (y - my) for x, y in pairs) / sum((x - mx) ** 2 for x, _ in pairs)
    x_now = out.market_variance[t]
    assert out.mean[t] == pytest.approx(my + slope * (x_now - mx), rel=1e-9)
    assert slope < 0  # the planted panic state predicts a low WML return
    # the bear indicator is "the market fell over the last bear_window periods"
    cumulative = math.prod(1 + r for r in market[t + 1 - 120 : t + 1]) - 1
    assert (cumulative < 0) is out.bear[t]
    var = statistics.variance(market[t - 39 : t + 1])
    assert out.market_variance[t] == pytest.approx(var, rel=1e-9)
    assert out.variance[t] == pytest.approx(statistics.variance(wml[t - 39 : t + 1]), rel=1e-9)


def test_without_a_bear_market_the_forecast_is_the_mean_wml_return() -> None:
    rng = random.Random(2)
    market = [rng.gauss(0.003, 0.008) for _ in range(500)]
    wml = [rng.gauss(0.001, 0.008) for _ in range(500)]
    out = dynamic_momentum_scale(wml, market, **GUARD)
    assert not any(out.bear[i] for i in range(120, 500))
    t = 300
    pairs = [wml[s] for s in range(1, t + 1) if out.bear[s - 1] is not None]
    assert out.mean[t] == pytest.approx(sum(pairs) / len(pairs), rel=1e-9)


def test_dynamic_momentum_scale_rejects_bad_input() -> None:
    wml, market, _ = crash_series()
    for bad in (
        {"bear_window": 0},
        {"variance_window": 1},
        {"vol_target": 0.0},
        {"min_periods": 1},
        {"min_scale": 1.0, "max_scale": 0.5},
        {"max_scale": math.inf},
    ):
        with pytest.raises(ValueError):
            dynamic_momentum_scale(wml, market, **{**GUARD, **bad})
    with pytest.raises(ValueError, match="share one length"):
        dynamic_momentum_scale(wml, market[:-1], **GUARD)
    with pytest.raises(ValueError):
        dynamic_momentum_scale([-1.0, 0.0], [0.0, 0.0])


def beta_panel(
    n_assets: int = 12, length: int = 700, seed: int = 21
) -> tuple[dict[str, list[float | None]], list[float]]:
    rng = random.Random(seed)
    market = [rng.gauss(0.0004 if t % 250 < 150 else -0.002, 0.012) for t in range(length)]
    beta = [0.4 + 1.2 * i / (n_assets - 1) for i in range(n_assets)]
    drift = [rng.uniform(-0.0006, 0.0006) for _ in range(n_assets)]
    panel: dict[str, list[float | None]] = {
        f"S{i:02d}": [beta[i] * market[t] + drift[i] + rng.gauss(0, 0.01) for t in range(length)]
        for i in range(n_assets)
    }
    return panel, market


def test_dynamic_momentum_weights_scale_the_base_book() -> None:
    panel, market = beta_panel()
    base = cross_sectional_momentum(panel, 60, 5, 2.0)
    kw = {**GUARD, "vol_target": 0.2}
    got = dynamic_momentum_weights(panel, 60, 5, 2.0, **kw)
    equal = {s: [sum(panel[k][t] for k in panel) / len(panel) for t in range(700)] for s in ("m",)}
    explicit = dynamic_momentum_weights(panel, 60, 5, 2.0, equal["m"], **kw)
    assert got == explicit  # the default market is the equal-weighted mean of the panel
    live = [t for t, w in enumerate(got) if w]
    assert live and live[0] > 200 and all(got[t] for t in range(live[0], 700))
    for t in live[::40]:
        ratio = {s: got[t][s] / base[t][s] for s in got[t] if base[t][s]}
        assert len({round(r, 9) for r in ratio.values()}) == 1  # one scale for the whole book
        assert abs(sum(got[t].values())) < 1e-9  # still dollar neutral
    with pytest.raises(ValueError, match="one entry per date"):
        dynamic_momentum_weights(panel, 60, 5, 2.0, market[:-1], **GUARD)


def test_the_scale_is_calibrated_so_the_dynamic_book_has_the_target_volatility() -> None:
    wml, market, _ = crash_series()
    out = dynamic_momentum_scale(wml, market, vol_target=0.15, annualisation=252.0, **GUARD)
    t = max(i for i, v in enumerate(out.scale) if v is not None)
    raw = [
        None if m is None or v is None else m / v
        for m, v in zip(out.mean, out.variance, strict=True)
    ]
    dyn = [raw[s - 1] * wml[s] for s in range(1, t + 1) if raw[s - 1] is not None]
    c = out.scale[t] / raw[t]
    assert c * statistics.stdev(dyn) * math.sqrt(252) == pytest.approx(0.15, rel=1e-9)


def test_dynamic_momentum_is_causal() -> None:
    panel, market = beta_panel()
    cut = 450
    changed = {s: v[: cut + 1] + [0.05 * ((i + k) % 3 - 1) for k in range(len(v) - cut - 1)]
               for i, (s, v) in enumerate(panel.items())}  # fmt: skip
    kw = {**GUARD, "vol_target": 0.2}
    a = dynamic_momentum_weights(panel, 60, 5, 2.0, **kw)
    b = dynamic_momentum_weights(changed, 60, 5, 2.0, **kw)
    assert a[: cut + 1] == b[: cut + 1] and a[-1] != b[-1]
    wml, mkt, _ = crash_series()
    base = dynamic_momentum_scale(wml, mkt, **GUARD)
    wml2 = wml[:900] + [0.2] * (len(wml) - 900)
    mkt2 = mkt[:900] + [-0.1] * (len(mkt) - 900)
    other = dynamic_momentum_scale(wml2, mkt2, **GUARD)
    for field in ("scale", "mean", "variance", "bear", "returns"):
        assert getattr(base, field)[:900] == getattr(other, field)[:900]


# ------------------------------------------------------------------------ residual momentum

WIN, LOOK, SKIP = 60, 40, 5


def residual_panel(
    seed: int = 7, n: int = 20, length: int = 200
) -> tuple[dict[str, list[float | None]], list[float], list[str], list[str]]:
    """Three planted residual winners with low betas, three losers with high betas, a market that
    rallies through the formation window: total-return momentum ranks them backwards."""
    rng = random.Random(seed)
    names = [f"S{i:02d}" for i in range(n)]
    winners, losers = names[:3], names[3:6]
    beta = {s: 0.8 + 0.4 * rng.random() for s in names}
    beta.update(dict.fromkeys(winners, 0.2))
    beta.update(dict.fromkeys(losers, 1.8))
    end = length - 1
    first, last = end - LOOK + 1, end - SKIP  # the formation window of the last date
    market = [rng.gauss(0.008 if first <= t <= last else 0.0, 0.008) for t in range(length)]
    panel: dict[str, list[float | None]] = {}
    for s in names:
        row: list[float | None] = []
        for t in range(length):
            drift = 0.0
            if first <= t <= last:
                drift = 0.004 if s in winners else -0.004 if s in losers else 0.0
            row.append(beta[s] * market[t] + drift + rng.gauss(0, 0.004))
        panel[s] = row
    return panel, market, winners, losers


@pytest.mark.parametrize("seed", [7, 9])
def test_residual_momentum_picks_the_planted_residual_winners(seed: int) -> None:
    panel, market, winners, losers = residual_panel(seed)
    scores = residual_momentum_scores(panel, {"mkt": market}, WIN, LOOK, SKIP)
    last = {s: scores[s][-1] for s in panel}
    ranked = sorted(last, key=last.__getitem__, reverse=True)
    assert set(ranked[:3]) == set(winners) and set(ranked[-3:]) == set(losers)
    # total-return momentum is fooled by the market: the high-beta losers look like winners
    total = cross_sectional_momentum(panel, LOOK, SKIP)[-1]
    by_total = sorted(total, key=total.__getitem__, reverse=True)
    assert len(set(by_total[:3]) & set(losers)) >= 2 and len(set(by_total[-3:]) & set(winners)) >= 2
    weights = residual_momentum_weights(panel, {"mkt": market}, WIN, LOOK, SKIP, 2.0)[-1]
    assert abs(sum(weights.values())) < 1e-9 and sum(map(abs, weights.values())) == pytest.approx(2)
    assert min(weights, key=weights.__getitem__) in losers
    assert max(weights, key=weights.__getitem__) in winners
    # the default factor is the equal-weighted market: the ranking survives
    default = residual_momentum_scores(panel, None, WIN, LOOK, SKIP)
    ranked = sorted((s for s in panel), key=lambda s: default[s][-1], reverse=True)
    assert set(ranked[:3]) == set(winners)


def test_residual_momentum_matches_a_window_regression_of_fit_factor_model() -> None:
    panel, market, _, _ = residual_panel(8)
    factors = {"mkt": market, "smb": [random.Random(i).gauss(0, 0.005) for i in range(len(market))]}
    scores = residual_momentum_scores(panel, factors, WIN, LOOK, SKIP)
    for t in (WIN - 1, 120, len(market) - 1):
        lo = t - WIN + 1
        rows = {k: v[lo : t + 1] for k, v in factors.items()}
        for s in ("S00", "S04", "S11"):
            y = panel[s][lo : t + 1]
            model = fit_factor_model({s: y}, rows)
            alpha, beta = model.alpha[0], model.exposures[0]
            first = t - SKIP - (LOOK - SKIP) + 1 - lo
            resid = [
                y[k]
                - alpha
                - sum(b * factors[f][lo + k] for b, f in zip(beta, factors, strict=True))
                for k in range(first, first + LOOK - SKIP)
            ]
            expected = sum(resid) / statistics.stdev(resid)
            assert scores[s][t] == pytest.approx(expected, rel=1e-7)
    assert scores["S00"][WIN - 2] is None  # an incomplete regression window has no score


def test_residual_momentum_needs_complete_windows_and_distinct_factors() -> None:
    panel, market, _, _ = residual_panel(7, length=300)
    hole = {**panel, "S02": [*panel["S02"][:150], None, *panel["S02"][151:]]}
    out = residual_momentum_scores(hole, {"mkt": market}, WIN, LOOK, SKIP)
    assert out["S02"][150] is None and out["S02"][150 + WIN - 1] is None  # windows holding the gap
    assert out["S02"][149] is not None and out["S02"][150 + WIN] is not None
    assert out["S01"][150] is not None
    gap = [*market[:100], None, *market[101:]]
    assert residual_momentum_scores(panel, {"mkt": gap}, WIN, LOOK, SKIP)["S01"][120] is None
    with pytest.raises(ValueError, match="collinear"):
        residual_momentum_scores(
            panel, {"a": market, "b": [2 * x for x in market]}, WIN, LOOK, SKIP
        )
    with pytest.raises(ValueError, match="at least lookback"):
        residual_momentum_scores(panel, None, 30, 40, 5)
    with pytest.raises(ValueError, match="at least 3"):
        residual_momentum_scores(panel, None, 60, 40, 39)
    with pytest.raises(ValueError, match="timeline"):
        residual_momentum_scores(panel, {"m": market[:-1]}, WIN, LOOK, SKIP)


def test_residual_momentum_is_causal() -> None:
    panel, market, _, _ = residual_panel(7)
    cut = 150
    other = {s: v[: cut + 1] + [0.03] * (len(v) - cut - 1) for s, v in panel.items()}
    other_market = market[: cut + 1] + [-0.02] * (len(market) - cut - 1)
    a = residual_momentum_scores(panel, {"m": market}, WIN, LOOK, SKIP)
    b = residual_momentum_scores(other, {"m": other_market}, WIN, LOOK, SKIP)
    assert all(a[s][: cut + 1] == b[s][: cut + 1] for s in panel)
    assert a["S00"][-1] != b["S00"][-1]


# ------------------------------------------------------------------------ blends


def drifting_panel(length: int = 400, seed: int = 4, n: int = 8) -> dict[str, list[float | None]]:
    rng = random.Random(seed)
    names = [f"A{i}" for i in range(n)]
    vol = {s: 0.005 + 0.004 * (i % 3) for i, s in enumerate(names)}
    return {
        s: [rng.gauss(0.0003 * math.sin((t + 30 * i) / 25), vol[s]) for t in range(length)]
        for i, s in enumerate(names)
    }


def test_the_blend_is_the_coefficient_weighted_sum_of_rank_weights() -> None:
    panel = drifting_panel()
    short = momentum_scores(panel, 20, 0)
    sigs = {
        "mom": momentum_scores(panel, 60, 5),
        "rev": {s: [None if v is None else -v for v in col] for s, col in short.items()},
    }
    got = multi_factor_blend(panel, sigs, {"mom": 0.7, "rev": 0.3}, gross=2.0)
    t = 300
    mom = rank_weights({s: sigs["mom"][s][t] for s in panel}, 2.0)
    rev = rank_weights({s: sigs["rev"][s][t] for s in panel}, 2.0)
    for s in panel:
        assert got[t][s] == pytest.approx(0.7 * mom[s] + 0.3 * rev[s], abs=1e-12)
    equal = multi_factor_blend(panel, sigs)
    assert equal[t][next(iter(panel))] == pytest.approx(0.5 * (mom["A0"] + rev["A0"]), abs=1e-12)
    # flat until every component has a book: momentum is ready at 59, the 20-period reversal earlier
    assert got[58] == {} and got[59] != {}
    late = {"mom": momentum_scores(panel, 10, 0), "val": value_scores(panel, 1.0, 20)}
    got = multi_factor_blend(panel, late)
    first = next(t for t, w in enumerate(got) if w)
    assert first == 20 + 10  # one year back at 20 periods plus the half-year window
    assert all(not w for w in got[:first])


def test_value_momentum_is_the_fifty_fifty_blend_of_value_and_momentum() -> None:
    panel = drifting_panel(600)
    got = value_momentum_weights(panel, 60, 5, years=1.0, periods_per_year=20, gross=2.0)
    value = value_weights(panel, 1.0, 20, 2.0)
    momentum = cross_sectional_momentum(panel, 60, 5, 2.0)
    for t in (100, 300, 599):
        for s in panel:
            assert got[t][s] == pytest.approx(0.5 * value[t][s] + 0.5 * momentum[t][s], abs=1e-12)
    custom = value_momentum_weights(panel, 60, 5, 1.0, 20, (0.25, 0.75), 2.0)
    assert custom[300]["A1"] == pytest.approx(
        0.25 * value[300]["A1"] + 0.75 * momentum[300]["A1"], abs=1e-12
    )
    # negatively correlated books diversify: the blend's gross is below the components'
    gross = sum(abs(x) for x in got[300].values())
    assert gross < 2.0
    with pytest.raises(ValueError, match="pair"):
        value_momentum_weights(panel, weights=(1.0,))  # type: ignore[arg-type]


def test_groups_rank_within_a_class_and_split_the_gross() -> None:
    panel = drifting_panel(200, n=6)
    groups = {"A0": "x", "A1": "x", "A2": "x", "A3": "y", "A4": "y", "A5": "y"}
    sig = {"m": momentum_scores(panel, 40, 0)}
    got = multi_factor_blend(panel, sig, gross=2.0, groups=groups)[150]
    for members in (("A0", "A1", "A2"), ("A3", "A4", "A5")):
        assert sum(got[s] for s in members) == pytest.approx(0, abs=1e-12)
        assert sum(abs(got[s]) for s in members) == pytest.approx(1.0)  # an equal share of 2
    with pytest.raises(ValueError, match="every ranked symbol"):
        multi_factor_blend(panel, sig, groups={"A0": "x"})


def book(panel, weights):
    return backtest_weights(panel, weights).gross_returns


def test_vol_target_hits_the_target_and_max_leverage_caps_the_book() -> None:
    panel = drifting_panel(900, seed=9)
    mom = momentum_scores(panel, 60, 5)
    target = 0.10
    targeted = multi_factor_blend(
        panel, {"mom": mom}, gross=2.0, vol_target=target, annualisation=252.0, min_periods=40
    )
    live = [t for t, w in enumerate(targeted) if w]
    realised = statistics.pstdev(book(panel, targeted)[live[0] + 200 :]) * math.sqrt(252)
    assert realised == pytest.approx(target, rel=0.35)
    capped = multi_factor_blend(
        panel, {"mom": mom}, gross=2.0, vol_target=target, min_periods=40, max_leverage=0.5
    )
    assert max(sum(map(abs, w.values())) for w in capped) == pytest.approx(0.5)


def test_inverse_vol_sizes_components_by_their_own_book_volatility() -> None:
    rng = random.Random(1)
    n = 500
    # two assets 3x more volatile than the other two; one signal loads on each pair
    panel = {
        "L1": [rng.gauss(0, 0.03) for _ in range(n)],
        "L2": [rng.gauss(0, 0.03) for _ in range(n)],
        "Q1": [rng.gauss(0, 0.01) for _ in range(n)],
        "Q2": [rng.gauss(0, 0.01) for _ in range(n)],
    }
    flip = [1.0 if (t // 50) % 2 == 0 else -1.0 for t in range(n)]
    loud = {"L1": flip, "L2": [-x for x in flip], "Q1": [0.0] * n, "Q2": [0.0] * n}
    quiet = {"L1": [0.0] * n, "L2": [0.0] * n, "Q1": flip, "Q2": [-x for x in flip]}
    out = multi_factor_blend(
        panel, {"loud": loud, "quiet": quiet}, gross=2.0, scale="inverse_vol", min_periods=60
    )
    w = out[400]
    # the quiet component is levered by roughly the volatility ratio of the two books
    ratio = abs(w["Q1"]) / abs(w["L1"])
    assert 2.0 < ratio < 4.5
    assert out[10] == {}  # volatilities are undefined early


def test_blend_validation() -> None:
    panel = drifting_panel(100, n=4)
    sig = {"m": momentum_scores(panel, 20, 0)}
    for kwargs in (
        {"coefficients": {"x": 1.0}},
        {"coefficients": {"m": 0.0}},
        {"coefficients": {"m": math.nan}},
        {"scale": "vol"},
        {"vol_target": 0.0},
        {"max_leverage": -1.0},
        {"gross": 0.0},
    ):
        with pytest.raises(ValueError):
            multi_factor_blend(panel, sig, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        multi_factor_blend(panel, {})
    with pytest.raises(ValueError, match="missing from returns"):
        multi_factor_blend(panel, {"m": {"ZZ": [0.0] * 100}})
    with pytest.raises(ValueError, match="timeline"):
        multi_factor_blend(panel, {"m": {"A0": [0.0] * 99}})


def test_blends_are_causal() -> None:
    panel = drifting_panel(500, seed=6)
    cut = 330
    tail = [0.04 * (k % 2 - 0.5) for k in range(500 - cut - 1)]
    other = {s: v[: cut + 1] + tail for s, v in panel.items()}

    def make(p):
        return multi_factor_blend(
            p,
            {"mom": momentum_scores(p, 60, 5), "val": value_scores(p, 1.0, 20)},
            scale="inverse_vol",
            vol_target=0.1,
            min_periods=40,
        )

    a, b = make(panel), make(other)
    assert a[: cut + 1] == b[: cut + 1] and a[-1] != b[-1]
    assert any(a[: cut + 1])


# ------------------------------------------------------------------------ strategies


def test_the_new_strategies_are_registered_and_validate_their_parameters() -> None:
    for name, cls in (
        ("residual_momentum_ls", ResidualMomentumLS),
        ("value_momentum_ls", ValueMomentumLS),
        ("multi_factor_blend", MultiFactorBlend),
    ):
        assert type(build_strategy(name, {})) is cls
    assert build_strategy("xs_momentum_ls", {}).params == {
        "rebalance_every": 21,
        "lookback": 252,
        "skip": 21,
        "gross": 1.0,
    }
    assert build_strategy("xs_momentum_ls", {"crash_guard": {"vol_target": 0.1}}).params[
        "crash_guard"
    ] == {"vol_target": 0.1}
    assert build_strategy("value_momentum_ls", {"weights": [0.3, 0.7]}).params["weights"] == [
        0.3,
        0.7,
    ]
    bad: list[tuple[str, dict]] = [
        ("xs_momentum_ls", {"crash_guard": {"vol_target": -1}}),
        ("xs_momentum_ls", {"crash_guard": {"nope": 1}}),
        ("xs_momentum_ls", {"crash_guard": 3}),
        ("xs_momentum_ls", {"market_symbol": "ES"}),
        ("residual_momentum_ls", {"window": 30, "lookback": 40}),
        ("residual_momentum_ls", {"factor_symbols": []}),
        ("residual_momentum_ls", {"factor_symbols": "ES"}),
        ("multi_factor_blend", {"signals": []}),
        ("multi_factor_blend", {"signals": ["carry"]}),
        ("multi_factor_blend", {"signals": ["value"], "coefficients": {"momentum": 1.0}}),
        ("multi_factor_blend", {"signals": ["value"], "factor_symbols": ["ES"]}),
        ("multi_factor_blend", {"scale": "equal"}),
        ("multi_factor_blend", {"coefficients": {"value": 0.0, "momentum": 0.0}}),
        ("value_momentum_ls", {"weights": [1.0]}),
    ]
    for name, params in bad:
        with pytest.raises(ValueError):
            build_strategy(name, params)


GUARD_SMALL = {
    "bear_window": 30,
    "variance_window": 10,
    "wml_variance_window": 10,
    "min_periods": 20,
}
STRATEGY_CASES = [
    (
        "xs_crash_guard",
        lambda **kw: CrossSectionalMomentumLS(
            lookback=40, skip=3, gross=1.0, crash_guard=GUARD_SMALL, **kw
        ),
        lambda p: dynamic_momentum_weights(p, 40, 3, 1.0, **GUARD_SMALL),
    ),
    (
        "residual",
        lambda **kw: ResidualMomentumLS(window=60, lookback=30, skip=3, gross=1.0, **kw),
        lambda p: residual_momentum_weights(p, None, 60, 30, 3, 1.0),
    ),
    (
        "value_momentum",
        lambda **kw: ValueMomentumLS(
            lookback=40, skip=3, value_years=1.0, periods_per_year=20, gross=1.0, **kw
        ),
        lambda p: value_momentum_weights(p, 40, 3, 1.0, 20, (0.5, 0.5), 1.0),
    ),
    (
        "blend_scaled",
        lambda **kw: MultiFactorBlend(
            signals=("momentum", "residual_momentum"),
            lookback=40,
            skip=3,
            window=80,
            scale="inverse_vol",
            vol_target=0.15,
            periods_per_year=252,
            gross=1.0,
            **kw,
        ),
        lambda p: multi_factor_blend(
            p,
            {
                "momentum": momentum_scores(p, 40, 3),
                "residual_momentum": residual_momentum_scores(p, None, 80, 40, 3),
            },
            gross=1.0,
            scale="inverse_vol",
            vol_target=0.15,
            annualisation=252.0,
        ),
    ),
]


@pytest.mark.parametrize(
    ("label", "make", "pure"), STRATEGY_CASES, ids=[c[0] for c in STRATEGY_CASES]
)
def test_new_strategies_reproduce_backtest_weights_daily_frictionless(label, make, pure) -> None:
    p = paths()
    result = run(make(rebalance_every=1), p)
    expected = backtest_weights(panel_of(p), pure(panel_of(p)))
    got = equity_returns(result)
    assert max(abs(a - b) for a, b in zip(got[1:], expected.returns[1:], strict=True)) < 2e-6
    assert any(abs(r) > 1e-4 for r in expected.returns)  # the book trades


def test_the_tail_the_blend_strategy_uses_equals_the_whole_history() -> None:
    panel = drifting_panel(700, seed=12, n=6)
    for signals in (("value", "momentum"), ("momentum", "residual_momentum", "value")):
        strategy = MultiFactorBlend(
            signals=signals, lookback=60, skip=5, window=90, value_years=1.0, periods_per_year=20,
            gross=1.0,
        )  # fmt: skip
        assert strategy._history() == (90 if "residual_momentum" in signals else 60)
        sig = {
            "momentum": momentum_scores(panel, 60, 5),
            "residual_momentum": residual_momentum_scores(panel, None, 90, 60, 5),
            "value": value_scores(panel, 1.0, 20),
        }
        full = multi_factor_blend(panel, {k: sig[k] for k in signals}, gross=1.0)
        for end in (400, 699):
            cut = {s: v[: end + 1] for s, v in panel.items()}
            got = strategy._weights(None, cut)  # type: ignore[arg-type]
            assert got == pytest.approx(full[end], abs=1e-12) and got


def test_the_crash_guard_and_the_market_symbol() -> None:
    p = paths()
    panel = panel_of(p)
    # an explicit market symbol is the market return and leaves the ranking
    strategy = CrossSectionalMomentumLS(
        lookback=40, skip=3, gross=1.0, crash_guard=GUARD_SMALL, market_symbol="ES"
    )
    got = strategy._weights(None, panel)  # type: ignore[arg-type]
    ranked = {s: v for s, v in panel.items() if s != "ES"}
    expected = dynamic_momentum_weights(ranked, 40, 3, 1.0, panel["ES"], **GUARD_SMALL)[-1]
    assert got == expected and "ES" not in got
    with pytest.raises(ValueError, match="not in the run's universe"):
        CrossSectionalMomentumLS(
            lookback=40, skip=3, crash_guard=True, market_symbol="NOPE"
        )._weights(None, panel)  # type: ignore[arg-type]
    # off by default, the strategy is the plain rank-centred book
    plain = CrossSectionalMomentumLS(lookback=40, skip=3, gross=1.0)._weights(None, panel)  # type: ignore[arg-type]
    assert plain == cross_sectional_momentum(panel, 40, 3, 1.0)[-1]
    # a schedule of the pure weights (helper shared with the engine parity tests) is well formed
    assert len(schedule(dynamic_momentum_weights(panel, 40, 3, 1.0, **GUARD_SMALL), 5)) == len(
        panel[SYMBOLS[0]]
    )


def test_residual_momentum_strategy_uses_factor_symbols_and_leaves_them_out() -> None:
    panel, market, winners, losers = residual_panel(7)
    bars = {**panel, "MKT": market}
    strategy = ResidualMomentumLS(
        window=WIN, lookback=LOOK, skip=SKIP, gross=2.0, factor_symbols=["MKT"]
    )
    w = strategy._weights(None, bars)  # type: ignore[arg-type]
    assert "MKT" not in w and set(w) == set(panel)
    assert max(w, key=w.__getitem__) in winners and min(w, key=w.__getitem__) in losers
    assert w == residual_momentum_weights(panel, {"MKT": market}, WIN, LOOK, SKIP, 2.0)[-1]
    # too short a history is flat
    short = {s: v[:30] for s, v in bars.items()}
    assert strategy._weights(None, short) == {}  # type: ignore[arg-type]
