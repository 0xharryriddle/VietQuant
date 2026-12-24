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


def test_two_large_days_in_a_row_are_not_autocorrelation_evidence():
    # Demeaned, the series is a = 0.0496 on days 100 and 101 and b = -0.0004 elsewhere, so the
    # lag-1 products are a*a once, a*b twice and b*b 246 times.
    x = [0.0] * 250
    x[100] = x[101] = 0.05
    a, b = 0.0496, -0.0004
    t = (a * a + 2 * a * b + 246 * b * b) / math.sqrt(a**4 + 2 * (a * b) ** 2 + 246 * b**4)
    res = analyses.autocorr(x, transform="level", lag=1)
    assert res["t"] == pytest.approx(t, rel=1e-9) and t == pytest.approx(0.9998, abs=1e-4)
    assert res["p_two_sided"] == pytest.approx(0.3174, abs=1e-4)
    assert res["rho"] == pytest.approx(
        (a * a + 2 * a * b + 246 * b * b) / (2 * a * a + 248 * b * b)
    )


def test_autocorrelation_test_keeps_its_size_under_volatility_clustering():
    # GARCH(1,1) with Student-t(6) shocks: no autocorrelation in returns, strong in volatility.
    rng = random.Random(3)
    rejected = 0
    for _ in range(600):
        variance, returns = 1.0, []
        for _ in range(1000):
            shock = rng.gauss(0, 1) / math.sqrt(rng.gammavariate(3, 2) / 6) / math.sqrt(1.5)
            e = math.sqrt(variance) * shock
            returns.append(0.01 * e)
            variance = 0.03 + 0.09 * e * e + 0.88 * variance
        rejected += analyses.autocorr(returns, transform="level", lag=1)["p_two_sided"] < 0.05
    assert 0.02 <= rejected / 600 <= 0.08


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


def _bars(closes: dict[str, list[float]]) -> MarketData:
    return MarketData.from_bars(
        Bar(symbol, START + i * DAY, p, p, p, p, Decimal(1000))
        for symbol, path in closes.items()
        for i, p in enumerate(Decimal(str(round(c, 9))) for c in path)
    )


def test_limit_hits_compare_each_event_day_with_the_other_names_that_day():
    # AAA hits +7% on bars 1, 4, ..., 28; the next day it gains 2% after even events and 0% after
    # odd ones.  BBB gains 0.5% on each of those next days, so every event day contributes
    # 0.015 or -0.005: mean 0.005, standard error 0.01 / 3, t = 1.5.
    aaa, bbb = [100.0], [100.0]
    for k in range(10):
        aaa += [aaa[-1] * 1.07, aaa[-1] * 1.07 * (1.02 if k % 2 == 0 else 1.0)]
        aaa.append(aaa[-1])
        bbb += [bbb[-1], bbb[-1] * 1.005, bbb[-1] * 1.005]
    aaa.append(aaa[-1])
    bbb.append(bbb[-1])
    res = analyses.limit_hits(_bars({"AAA": aaa, "BBB": bbb}), band=0.07, side="up", horizon=1)
    assert res["n_events"] == res["n_hit_days"] == res["n_event_days"] == res["min_group"] == 10
    assert res["mean_after"] == pytest.approx(0.01, abs=1e-8)
    assert res["mean_other"] == pytest.approx(0.005, abs=1e-8)
    assert res["t"] == pytest.approx(1.5, rel=1e-5)
    assert res["p_one_sided"] == pytest.approx(0.5 - math.erf(1.5 / math.sqrt(2)) / 2, rel=1e-4)
    none = analyses.limit_hits(_bars({"AAA": aaa, "BBB": bbb}), band=0.07, side="down", horizon=1)
    assert none["n_events"] == none["n_hit_days"] == none["min_group"] == 0
    assert none["mean_after"] is None and none["mean_other"] is None and none["p_one_sided"] is None


def test_one_market_wide_limit_up_day_is_one_observation_at_most():
    from vietquant.ask.run import _p_verdict

    rng = random.Random(1)
    closes: dict[str, list[float]] = {}
    for k in range(30):
        path = [100.0]
        for i in range(1, 250):
            if i == 120:
                move = 0.069
            else:
                move = 0.02 + rng.gauss(0, 0.005) if i == 121 else rng.gauss(0, 0.01)
            path.append(path[-1] * (1 + move))
        closes[f"S{k:02d}"] = path
    every = analyses.limit_hits(_bars(closes), band=0.07, side="up", horizon=1)
    assert every["n_events"] == 30 and every["n_hit_days"] == 1 and every["n_event_days"] == 0
    # no day to compare: no means and no test, rather than 0.00% against 0.00%
    assert every["mean_after"] is None and every["mean_other"] is None
    assert every["t"] is None and every["p_one_sided"] is None
    assert _p_verdict(every["p_one_sided"], every["min_group"]) == "inconclusive"
    closes["S00"][120:] = [c / 1.069 for c in closes["S00"][120:]]  # one name stays flat
    most = analyses.limit_hits(_bars(closes), band=0.07, side="up", horizon=1)
    assert most["n_events"] == 29 and most["n_hit_days"] == most["n_event_days"] == 1
    # one day gives the two means; a test needs two days
    assert most["mean_after"] is not None and most["p_one_sided"] is None
    assert _p_verdict(most["p_one_sided"], most["min_group"]) == "inconclusive"


class _Panel:
    """Close series by symbol, as ``MarketData.series`` returns them."""

    def __init__(self, closes: dict[str, list[float]]) -> None:
        self.symbols = list(closes)
        self._closes = closes

    def series(self, symbol: str, field: str) -> tuple[list[int], list[float]]:
        return stamps(len(self._closes[symbol])), self._closes[symbol]


def test_limit_hit_test_keeps_its_size_with_a_common_market_factor():
    # No continuation: every name loads 0.7 on one fat-tailed market factor and moves are capped
    # at the band.  A nominal 5% test must reject about 5% of these worlds.
    rejected = runs = 0
    for seed in range(300):
        rng = random.Random(seed)
        market = [rng.gauss(0, 1) * math.sqrt(3.0 / rng.gammavariate(2.5, 2)) for _ in range(400)]
        closes = {}
        for k in range(12):
            path, price = [], 100.0
            for m in market:
                x = 0.03 * (0.7 * m + math.sqrt(0.51) * rng.gauss(0, 1))
                price *= 1 + max(-0.07, min(0.07, x))
                path.append(price)
            closes[f"S{k}"] = path
        res = analyses.limit_hits(_Panel(closes), band=0.07, side="up", horizon=3)
        if res["min_group"] >= analyses.MIN_GROUP:
            runs += 1
            rejected += res["p_one_sided"] < 0.05
    assert runs > 250 and 0.02 <= rejected / runs <= 0.08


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
