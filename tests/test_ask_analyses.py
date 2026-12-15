"""Built-in analyses of the ask engine, checked on series with known answers."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.ask import analyses
from vietquant.data.bars import Bar, MarketData

DAY = 86_400 * 10**9
START = int(datetime(2021, 1, 1, tzinfo=UTC).timestamp()) * 10**9


def stamps(n: int) -> list[int]:
    return [START + i * DAY for i in range(n)]


def test_welch_detects_a_shift_and_ignores_noise():
    rng = random.Random(1)
    a = [rng.gauss(0.5, 1) for _ in range(300)]
    b = [rng.gauss(0.0, 1) for _ in range(300)]
    t, p = analyses.welch(a, b)
    assert t > 5 and p < 1e-6
    t2, p2 = analyses.welch(b, a)
    assert t2 < -5 and p2 > 0.999
    c = [rng.gauss(0.0, 1) for _ in range(300)]
    assert analyses.welch(b, c)[1] > 0.02
    assert analyses.welch([1.0], [1.0, 2.0]) == (0.0, 1.0)
    assert analyses.welch([1.0, 1.0], [1.0, 1.0]) == (0.0, 1.0)


def test_seasonality_finds_a_planted_january_effect_and_counts_buckets():
    n = 4 * 365
    st = stamps(n)
    rng = random.Random(2)
    rets = [
        rng.gauss(0.0, 0.01) + (0.004 if datetime.fromtimestamp(t / 1e9, UTC).month == 1 else 0.0)
        for t in st
    ]
    named = analyses.seasonality(st, rets, effect="month", value=1, named=True)
    assert named["k"] == 1 and named["p_adjusted"] < 0.001
    assert named["best"]["n"] == 4 * 31
    omnibus = analyses.seasonality(st, rets, effect="month", value=None, named=False)
    assert omnibus["k"] == 12 and omnibus["best"]["bucket"] == "month 01"
    assert omnibus["p_adjusted"] <= 1.0 and omnibus["p_adjusted"] >= omnibus["best"]["p_two_sided"]
    labels, (series, series_ts) = next(iter(omnibus["series"].items()))
    assert len(series) == n == len(series_ts)
    assert sum(1 for r in series if r != 0.0) <= n // 12 + 40  # only in-bucket days are held


def test_seasonality_on_noise_is_not_significant_and_bonferroni_is_applied():
    st = stamps(1260)
    rng = random.Random(3)
    rets = [rng.gauss(0.0, 0.01) for _ in st]
    res = analyses.seasonality(st, rets, effect="day_of_week", value=None, named=False)
    assert res["k"] == 5
    assert res["p_adjusted"] == pytest.approx(min(1.0, 5 * res["best"]["p_two_sided"]))
    assert {b["bucket"] for b in res["buckets"]} == set(analyses.DOW)
    with pytest.raises(ValueError, match="unknown seasonality effect"):
        analyses.seasonality(st, rets, effect="lunar", value=None, named=True)


def test_turn_of_month_flags_last_and_first_three_bars():
    st = stamps(90)
    flags = analyses._bucket_flags(st, "turn_of_month", None)["turn of month"]
    assert flags[0] and flags[30] and flags[31]  # Jan 1, Jan 31, Feb 1
    assert not flags[5] and not flags[34]
    assert sum(flags) == 3 * 3 + 3  # first three bars of three months plus three month ends


def test_autocorrelation_signs_and_significance():
    alternating = [(-1.0) ** i * 0.01 for i in range(400)]
    res = analyses.autocorr(alternating, transform="level", lag=1)
    assert res["rho"] < -0.99 and res["p_two_sided"] < 1e-6
    clustered = [0.001 if (i // 20) % 2 else 0.02 for i in range(400)]
    big = analyses.autocorr(
        [(-1) ** i * v for i, v in enumerate(clustered)], transform="abs", lag=1
    )
    assert big["rho"] > 0.8
    rng = random.Random(4)
    noise = analyses.autocorr([rng.gauss(0, 1) for _ in range(2000)], transform="level", lag=1)
    assert abs(noise["rho"]) < 0.1 and noise["p_two_sided"] > 0.001
    assert analyses.autocorr([0.1, 0.2], transform="level", lag=5)["p_two_sided"] == 1.0
    with pytest.raises(ValueError, match="unknown transform"):
        analyses.autocorr([0.1] * 10, transform="cube", lag=1)


def test_regime_split_uses_only_past_volatility_and_reports_groups():
    rng = random.Random(5)
    st = stamps(400)
    market = [rng.gauss(0, 0.002 if i < 200 else 0.02) for i in range(400)]
    series = [r + (0.003 if i < 200 else -0.003) for i, r in enumerate(market)]
    res = analyses.regime_split(st, series, st, market, better="low")
    assert res["n_low"] > 100 and res["n_high"] > 100
    assert res["mean_low"] > res["mean_high"] and res["p_one_sided"] < 0.05
    flipped = analyses.regime_split(st, series, st, market, better="high")
    assert flipped["p_one_sided"] > 0.95
    flags = analyses.vol_regime_flags(market)
    assert flags[:20] == [None] * 20 and flags[300] is True


def test_paired_bootstrap_is_deterministic_and_directional():
    rng = random.Random(6)
    base = [rng.gauss(0.0003, 0.01) for _ in range(500)]
    better = [r + 0.002 for r in base]
    a = analyses.paired_bootstrap(base, better, metric="sharpe", seed=1, periods_per_year=252)
    b = analyses.paired_bootstrap(base, better, metric="sharpe", seed=1, periods_per_year=252)
    assert a == b and a["p_better"] == 1.0 and a["diff"] > 0
    calmer = [r * 0.5 for r in base]
    vol = analyses.paired_bootstrap(base, calmer, metric="volatility", seed=1, periods_per_year=252)
    assert vol["p_better"] == 1.0 and vol["treat"] == pytest.approx(vol["base"] * 0.5)
    same = analyses.paired_bootstrap(base, base, metric="sharpe", seed=1, periods_per_year=252)
    assert same["p_better"] == 0.0 and same["diff"] == 0.0
    dd = analyses.paired_bootstrap(
        base, [0.0] * 500, metric="max_drawdown", seed=2, periods_per_year=252
    )
    assert dd["treat"] == 0.0 and dd["p_better"] > 0.9
    # the annualisation comes from the caller: 365 bars a year scale Sharpe by sqrt(365 / 252)
    year = analyses.paired_bootstrap(base, better, metric="sharpe", seed=1, periods_per_year=365)
    assert year["base"] == pytest.approx(a["base"] * math.sqrt(365 / 252))
    # a flat treatment has no Sharpe; it counts as 0.0 in the comparison only
    flat = analyses.paired_bootstrap(
        base, [0.0] * 500, metric="sharpe", seed=1, periods_per_year=252
    )
    assert flat["treat"] == 0.0


def test_metric_functions():
    assert analyses.total_return([0.1, 0.1]) == pytest.approx(0.21)
    assert analyses.max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(-0.5)
    assert analyses.sharpe([0.01, 0.01, 0.01], 252) is None  # flat: undefined, as in analytics
    sample_std = 0.01 * math.sqrt(2.0)  # sample (n - 1) standard deviation of [0.01, -0.01]
    assert analyses.volatility([0.01, -0.01], 252) == pytest.approx(sample_std * math.sqrt(252))
    assert analyses.volatility([0.01, -0.01], 365) == pytest.approx(sample_std * math.sqrt(365))


def test_limit_hits_counts_events_at_the_band_and_forward_returns():
    closes = [100.0] * 40
    closes[10] = 107.0  # +7% (limit-up at a 7% band)
    for i in range(11, 40):
        closes[i] = closes[i - 1] * 1.01  # continues up after the hit
    px = [Decimal(str(round(c, 6))) for c in closes]
    bars = [Bar("AAA", START + i * DAY, p, p, p, p, Decimal(1000)) for i, p in enumerate(px)]
    data = MarketData.from_bars(bars)
    res = analyses.limit_hits(data, band=0.07, side="up", horizon=1)
    assert res["n_events"] == 1 and res["mean_after"] == pytest.approx(0.01)
    assert res["mean_other"] < res["mean_after"]
    none = analyses.limit_hits(data, band=0.07, side="down", horizon=1)
    assert none["n_events"] == 0 and none["min_group"] == 0


def test_kelly_fraction_and_growth_peak_at_the_fraction():
    rng = random.Random(7)
    rets = [rng.gauss(0.001, 0.01) for _ in range(2000)]
    res = analyses.kelly(rets, 252)
    assert res["f_star"] == pytest.approx(res["mean"] / res["variance"])
    half, full, double = res["rows"]
    assert full["growth"] > half["growth"] > double["growth"] or full["growth"] > double["growth"]
    assert full["growth"] >= max(half["growth"], double["growth"]) - 1e-9


def test_kelly_growth_is_annualised_with_the_callers_periods():
    rng = random.Random(7)
    rets = [rng.gauss(0.001, 0.01) for _ in range(500)]
    daily, crypto = analyses.kelly(rets, 252), analyses.kelly(rets, 365)
    for a, b in zip(daily["rows"], crypto["rows"], strict=True):
        assert b["growth"] == pytest.approx(a["growth"] * 365 / 252)
