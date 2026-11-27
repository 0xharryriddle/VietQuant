from __future__ import annotations

import json
import math
import random
import statistics
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.features import factor_report
from vietquant.features.factors import factor_alpha_beta
from vietquant.tables import Table

START = datetime(2024, 1, 1, tzinfo=UTC)


def dates(n: int, step: int = 1) -> list[datetime]:
    return [START + timedelta(days=step * i) for i in range(n)]


def panel(n_dates: int, n_sym: int, make, horizons=(1,), step: int = 1, seed: int = 0) -> Table:
    """``make(rng, d, s)`` returns ``(factor, {horizon: forward return})``."""
    rng = random.Random(seed)
    cols: dict[str, list] = {"ts": [], "symbol": [], "f": []}
    cols.update({f"fwd_ret_{h}": [] for h in horizons})
    for d, ts in enumerate(dates(n_dates, step)):
        for s in range(n_sym):
            f, rets = make(rng, d, s)
            cols["ts"].append(ts)
            cols["symbol"].append(f"S{s:03d}")
            cols["f"].append(f)
            for h in horizons:
                cols[f"fwd_ret_{h}"].append(rets[h])
    return Table(cols)


def mean_ic(report, h=1) -> float:
    return next(r["mean_ic"] for r in report.ic_summary.rows() if r["horizon"] == h)


def test_planted_factor_ic_matches_closed_form() -> None:
    sigma = 1.0

    def make(rng, d, s):
        ret = rng.gauss(0, 1)
        return ret + sigma * rng.gauss(0, 1), {1: ret}

    table = panel(60, 200, make, seed=1)
    rho = 1 / math.sqrt(1 + sigma**2)
    pearson = factor_report(table, "f", horizons=[1], ic_method="pearson")
    assert mean_ic(pearson) == pytest.approx(rho, abs=0.015)
    # Spearman of a bivariate normal pair: (6 / pi) * asin(rho / 2)
    spearman = factor_report(table, "f", horizons=[1])
    assert mean_ic(spearman) == pytest.approx(6 / math.pi * math.asin(rho / 2), abs=0.015)


def test_ic_summary_adds_pvalue_skew_and_kurtosis() -> None:
    def make(rng, d, s):
        ret = rng.gauss(0, 1)
        return ret + 2.0 * rng.gauss(0, 1), {1: ret}

    table = panel(40, 30, make, seed=2)
    report = factor_report(table, "f", horizons=[1])
    row = next(report.ic_summary.rows())
    ics = [v for v in report.ic["ic"]]
    mean, sd, n = statistics.fmean(ics), statistics.stdev(ics), len(ics)
    assert row["t_stat"] == pytest.approx(mean / (sd / math.sqrt(n)))
    assert 0.0 < row["p_value"] < 0.001  # strong signal over 40 dates
    m2 = sum((v - mean) ** 2 for v in ics) / n
    assert row["skew"] == pytest.approx(sum((v - mean) ** 3 for v in ics) / n / m2**1.5)
    assert row["kurtosis"] == pytest.approx(sum((v - mean) ** 4 for v in ics) / n / m2**2 - 3)


def test_default_report_keeps_backward_compatible_payload() -> None:
    table = panel(8, 10, lambda rng, d, s: (s, {1: 0.01 * s}), seed=0)
    report = factor_report(table, "f", horizons=[1])
    payload = report.to_dict()
    assert set(payload) == {"factor", "summary", "ic", "ic_summary", "quantile_returns", "turnover"}
    assert report.ic_by_group is None and report.spread_ci is None
    assert report.summary["data_loss"] == {"1": 0.0}


def test_rank_autocorrelation_of_an_ar1_factor() -> None:
    rho = 0.8
    state: dict[int, float] = {}

    def make(rng, d, s):
        prev = state.get(s, rng.gauss(0, 1))
        state[s] = rho * prev + math.sqrt(1 - rho**2) * rng.gauss(0, 1)
        return state[s], {1: rng.gauss(0, 1)}

    table = panel(30, 800, make, seed=3)
    report = factor_report(table, "f", horizons=[1], extended=True, autocorr_periods=[1, 3])
    for lag, level in ((1, rho), (3, rho**3)):
        expected = 6 / math.pi * math.asin(level / 2)  # Spearman of a bivariate normal pair
        assert report.summary["mean_rank_autocorr"][str(lag)] == pytest.approx(expected, abs=0.035)
    assert set(report.rank_autocorr["period"]) == {1, 3}


def test_turnover_by_quantile_summary_for_a_static_and_a_rotating_factor() -> None:
    static = panel(6, 10, lambda rng, d, s: (s, {1: 0.0}))
    rep = factor_report(static, "f", horizons=[1], quantiles=5, extended=True)
    assert all(v == 0.0 for v in rep.summary["mean_turnover_by_quantile"].values())
    rotating = panel(6, 10, lambda rng, d, s: ((s + 2 * d) % 10, {1: 0.0}))
    rep = factor_report(rotating, "f", horizons=[1], quantiles=5, extended=True)
    assert rep.summary["mean_turnover_by_quantile"]["3"] == pytest.approx(1.0)


def test_group_neutral_removes_the_sector_effect() -> None:
    groups = {f"S{s:03d}": f"G{s % 4}" for s in range(200)}
    effect: dict[tuple[int, int], float] = {}

    def make(rng, d, s):
        g = s % 4
        effect.setdefault((d, g), rng.gauss(0, 1))
        ret = 3.0 * effect[(d, g)] + rng.gauss(0, 1)
        return effect[(d, g)] + 0.01 * rng.gauss(0, 1), {1: ret}

    table = panel(30, 200, make, seed=4)
    raw = factor_report(table, "f", horizons=[1], quantiles=3)
    neutral = factor_report(
        table, "f", horizons=[1], quantiles=3, groups=groups, group_neutral=True
    )
    assert mean_ic(raw) > 0.3  # the factor is just the sector return
    assert abs(mean_ic(neutral)) < 0.05
    top = {r["quantile"]: r["mean_return"] for r in neutral.quantile_returns.rows()}
    assert abs(top[3] - top[1]) < 0.3  # within-sector quantiles carry no spread
    with pytest.raises(ValueError, match="requires groups"):
        factor_report(table, "f", horizons=[1], group_neutral=True)


def test_ic_by_group_separates_informative_and_random_groups() -> None:
    groups = {f"S{s:03d}": ("A" if s < 100 else "B") for s in range(200)}

    def make(rng, d, s):
        ret = rng.gauss(0, 1)
        f = ret + rng.gauss(0, 0.5) if s < 100 else rng.gauss(0, 1)
        return f, {1: ret}

    table = panel(25, 200, make, seed=5)
    report = factor_report(table, "f", horizons=[1], groups=groups)
    ic = {r["group"]: r for r in report.ic_by_group.rows()}
    assert ic["A"]["mean_ic"] > 0.8
    assert abs(ic["B"]["mean_ic"]) < 0.08
    assert ic["A"]["n_dates"] == 25
    assert "ic_by_group" in report.to_dict()


def test_monthly_ic_averages_per_calendar_month() -> None:
    n_dates = 40  # Jan 1 .. Feb 9

    def make(rng, d, s):
        sign = 1 if (START + timedelta(days=d)).month == 1 else -1
        return float(s), {1: sign * 0.01 * s}

    report = factor_report(panel(n_dates, 8, make), "f", horizons=[1], extended=True)
    rows = {r["month"]: r for r in report.ic_monthly.rows()}
    assert rows["2024-01"]["mean_ic"] == pytest.approx(1.0)
    assert rows["2024-02"]["mean_ic"] == pytest.approx(-1.0)
    assert rows["2024-01"]["n_dates"] == 31 and rows["2024-02"]["n_dates"] == 9


def test_factor_weighted_returns_recover_planted_alpha_and_beta() -> None:
    n_sym, n_dates, a = 40, 50, 0.0007
    rng = random.Random(9)
    z = [rng.gauss(0, 1) for _ in range(n_sym)]
    market = {ts: rng.gauss(0.0005, 0.01) for ts in dates(n_dates)}

    def make(r, d, s):
        m = market[START + timedelta(days=d)]
        return z[s], {1: (1.0 + 0.5 * z[s]) * m + a * z[s]}

    table = panel(n_dates, n_sym, make)
    report = factor_report(
        table, "f", horizons=[1], quantiles=4, extended=True, market_returns=market
    )
    zbar = statistics.fmean(z)
    k = sum((v - zbar) * v for v in z) / sum(abs(v - zbar) for v in z)
    fit = next(report.factor_alpha_beta.rows())
    assert fit["beta"] == pytest.approx(0.5 * k, rel=1e-6)
    assert fit["alpha"] == pytest.approx(a * k, rel=1e-6)
    assert fit["n"] == n_dates
    assert json.loads(json.dumps(report.to_dict()))["factor_returns"]["horizon"][0] == 1


def test_factor_alpha_beta_matches_ols_closed_form() -> None:
    market = [0.01, -0.02, 0.03, 0.0, 0.015, -0.01]
    factor = [
        0.002 + 0.5 * m + e
        for m, e in zip(market, [0.001, -0.001, 0.0, 0.002, -0.002, 0.0], strict=False)
    ]
    fit = factor_alpha_beta(factor, market)
    mx, my = statistics.fmean(market), statistics.fmean(factor)
    beta = sum((x - mx) * (y - my) for x, y in zip(market, factor, strict=False)) / sum(
        (x - mx) ** 2 for x in market
    )
    assert fit["beta"] == pytest.approx(beta)
    assert fit["alpha"] == pytest.approx(my - beta * mx)
    assert 0.0 <= fit["r2"] <= 1.0 and fit["n"] == 6
    assert factor_alpha_beta([0.1, 0.2], [0.1, 0.2])["alpha"] is None
    with pytest.raises(ValueError):
        factor_alpha_beta([0.1], [0.1, 0.2])


def test_spread_ci_has_standard_error_and_newey_west_for_overlap() -> None:
    def make(rng, d, s):
        ret = 0.002 * s + rng.gauss(0, 0.01)
        return float(s), {1: ret}

    table = panel(120, 20, make, seed=6)
    report = factor_report(table, "f", horizons=[1], quantiles=4, extended=True)
    row = next(report.spread_ci.rows())
    # independent recomputation of the per-date top-minus-bottom spread
    ret = table["fwd_ret_1"]
    sym = table["symbol"]
    spreads = []
    for d in range(120):
        day = {sym[i]: ret[i] for i in range(d * 20, d * 20 + 20)}
        top = [day[f"S{s:03d}"] for s in range(15, 20)]
        bottom = [day[f"S{s:03d}"] for s in range(0, 5)]
        spreads.append(statistics.fmean(top) - statistics.fmean(bottom))
    assert row["mean_spread"] == pytest.approx(statistics.fmean(spreads))
    # horizon 1 -> no overlap correction: the plain standard error of the mean
    assert row["se"] == pytest.approx(statistics.stdev(spreads) / math.sqrt(120), rel=0.01)
    assert row["ci_low"] < row["mean_spread"] < row["ci_high"]
    assert row["ci_low"] > 0.0  # a real, strong spread
    assert row["n_dates"] == 120


def test_overlapping_horizons_widen_the_spread_error() -> None:
    # returns over 5 days overlap: build them as rolling sums of independent daily shocks
    rng = random.Random(8)
    shocks = [[rng.gauss(0, 0.01) for _ in range(20)] for _ in range(140)]

    def make(r, d, s):
        fwd5 = sum(shocks[d + k][s] for k in range(5)) + 0.0005 * s
        return float(s), {1: shocks[d][s], 5: fwd5}

    table = panel(130, 20, make, horizons=(1, 5))
    rows = {
        r["horizon"]: r
        for r in factor_report(
            table, "f", horizons=[1, 5], quantiles=4, extended=True
        ).spread_ci.rows()
    }
    naive5 = rows[5]["se"]
    assert naive5 > 0.0 and rows[1]["se"] > 0.0
    plain = []
    sym = table["symbol"]
    ret5 = table["fwd_ret_5"]
    for d in range(130):
        day = {sym[i]: ret5[i] for i in range(d * 20, d * 20 + 20)}
        plain.append(
            statistics.fmean([day[f"S{s:03d}"] for s in range(15, 20)])
            - statistics.fmean([day[f"S{s:03d}"] for s in range(5)])
        )
    assert naive5 > statistics.stdev(plain) / math.sqrt(130)  # positive autocorrelation -> wider


def test_demean_zeroes_the_quantile_return_sum_and_keeps_ic() -> None:
    def make(rng, d, s):
        ret = 0.01 + 0.002 * (s - 5) + rng.gauss(0, 0.003)
        return float(s), {1: ret}

    table = panel(20, 10, make, seed=7)
    raw = factor_report(table, "f", horizons=[1], quantiles=5)
    dem = factor_report(table, "f", horizons=[1], quantiles=5, demean=True)
    assert sum(dem.quantile_returns["mean_return"]) == pytest.approx(0.0, abs=1e-12)
    assert sum(raw.quantile_returns["mean_return"]) > 0.04
    assert mean_ic(raw) == pytest.approx(mean_ic(dem))


def test_max_loss_reports_and_enforces_unusable_rows() -> None:
    def make(rng, d, s):
        # the last two dates have no horizon-5 label
        late = d >= 10
        return float(s), {1: 0.01 * s, 5: float("nan") if late else 0.02 * s}

    table = panel(12, 6, make, horizons=(1, 5))
    report = factor_report(table, "f", horizons=[1, 5], quantiles=3, max_loss=0.2)
    assert report.summary["data_loss"] == {"1": 0.0, "5": pytest.approx(2 / 12)}
    with pytest.raises(ValueError, match="max_loss"):
        factor_report(table, "f", horizons=[1, 5], quantiles=3, max_loss=0.1)
    with pytest.raises(ValueError):
        factor_report(table, "f", horizons=[1], max_loss=2.0)
    with pytest.raises(ValueError):
        factor_report(table, "f", horizons=[1], ic_method="kendall")
