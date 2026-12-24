"""Structural-break tests: SADF/GSADF, Chow-DF, CUSUM, with independent brute-force oracles."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.stats.breaks import (
    adf_statistic,
    bsadf,
    chow_dickey_fuller,
    chu_stinchcombe_white,
    csw_critical_constant,
    cusum_ols,
    gsadf,
    sadf,
    simulate_critical_values,
)

np = pytest.importorskip("numpy")


def random_walk(n: int, seed: int, drift: float = 0.0) -> list[float]:
    rng = random.Random(seed)
    out = [0.0]
    for _ in range(n - 1):
        out.append(out[-1] + drift + rng.gauss(0, 1))
    return out


def ar1(n: int, rho: float, seed: int, y0: float = 1.0, scale: float = 1.0) -> list[float]:
    rng = random.Random(seed)
    out = [y0]
    for _ in range(n - 1):
        out.append(rho * out[-1] + rng.gauss(0, scale))
    return out


def brute_adf(y: list[float], r1: int, r2: int, lags: int, model: str) -> float:
    """Textbook OLS on the window with raw (unscaled) regressors."""
    arr = np.asarray(y)
    rows, target = [], []
    for t in range(r1 + 1 + lags, r2 + 1):
        s = t / 10.0
        det = {"none": [], "constant": [1.0], "trend": [1.0, s], "quadratic": [1.0, s, s * s]}[
            model
        ]
        rows.append(det + [arr[t - 1]] + [arr[t - i] - arr[t - i - 1] for i in range(1, lags + 1)])
        target.append(arr[t] - arr[t - 1])
    x, yy = np.asarray(rows), np.asarray(target)
    beta = np.linalg.lstsq(x, yy, rcond=None)[0]
    resid = yy - x @ beta
    s2 = resid @ resid / (len(yy) - x.shape[1])
    j = x.shape[1] - 1 - lags
    cov = s2 * np.linalg.inv(x.T @ x)
    return float(beta[j] / math.sqrt(cov[j, j]))


@pytest.mark.parametrize("model", ["none", "constant", "trend", "quadratic"])
@pytest.mark.parametrize("lags", [0, 2])
def test_adf_statistic_matches_brute_force_ols(model: str, lags: int) -> None:
    y = random_walk(70, seed=1)
    assert adf_statistic(y, lags=lags, model=model) == pytest.approx(
        brute_adf(y, 0, 69, lags, model), rel=1e-7, abs=1e-9
    )


def test_sadf_bsadf_gsadf_match_brute_force_windows() -> None:
    y = ar1(48, 1.02, seed=2)
    w, lags = 12, 1
    forward = sadf(y, w, lags=lags, model="trend")
    for r2 in range(w - 1, 48):
        assert forward.series[r2] == pytest.approx(brute_adf(y, 0, r2, lags, "trend"), rel=1e-6)
    assert all(v is None for v in forward.series[: w - 1])
    assert forward.statistic == max(v for v in forward.series if v is not None)
    back = bsadf(y, w, lags=lags, model="trend")
    for r2 in range(w - 1, 48):
        expected = max(brute_adf(y, r1, r2, lags, "trend") for r1 in range(0, r2 - w + 2))
        assert back[r2] == pytest.approx(expected, rel=1e-6)
    g = gsadf(y, w, lags=lags, model="trend")
    assert g.statistic == pytest.approx(max(v for v in back if v is not None))
    assert g.series[g.index] == g.statistic and g.rejects(g.statistic - 1e-9)


def test_bsadf_is_causal() -> None:
    y = ar1(60, 1.01, seed=3)
    full = bsadf(y, 15)
    cut = bsadf(y[:45], 15)
    assert cut[14:45] == pytest.approx(full[14:45])  # later data never changes earlier values


def test_sadf_flags_explosive_series_and_not_stationary_ar1() -> None:
    n = 100
    cv = simulate_critical_values("sadf", n, n_sim=120, seed=5, levels=(0.95,))[0.95]
    explosive = sadf(ar1(n, 1.04, seed=6, y0=3.0), lags=0)
    stationary = sadf(ar1(n, 0.8, seed=7), lags=0)
    walk = sadf(random_walk(n, seed=8), lags=0)
    assert explosive.rejects(cv) and explosive.statistic > cv + 5
    assert not stationary.rejects(cv) and stationary.statistic < 0
    assert not walk.rejects(cv)


def test_gsadf_dates_a_bubble_that_collapses() -> None:
    rng = random.Random(9)
    y = [100.0]
    for t in range(1, 160):
        if 60 <= t < 100:  # explosive episode ...
            y.append(1.05 * y[-1] + rng.gauss(0, 1))
        elif 100 <= t < 115:  # ... then a crash back
            y.append(0.85 * y[-1] + rng.gauss(0, 1))
        else:
            y.append(y[-1] + rng.gauss(0, 1))
    result = gsadf(y, 20)
    cv = simulate_critical_values("gsadf", 160, min_window=20, n_sim=30, seed=1, levels=(0.95,))
    assert result.rejects(cv[0.95])
    assert 70 <= result.index <= 100
    calm = gsadf(random_walk(160, seed=10), 20)
    assert not calm.rejects(cv[0.95])


def test_simulated_critical_values_are_seeded_and_monotone() -> None:
    a = simulate_critical_values("sadf", 60, n_sim=40, seed=3, levels=(0.9, 0.95, 0.99))
    b = simulate_critical_values("sadf", 60, n_sim=40, seed=3, levels=(0.9, 0.95, 0.99))
    c = simulate_critical_values("sadf", 60, n_sim=40, seed=4, levels=(0.9, 0.95, 0.99))
    assert a == b and a != c
    assert a[0.9] <= a[0.95] <= a[0.99]
    assert -1.0 < a[0.95] < 3.0  # right-tail ADF supremum under a unit root: of order 1


def test_adf_family_rejects_bad_arguments() -> None:
    y = random_walk(40, 1)
    with pytest.raises(ValueError, match="model"):
        adf_statistic(y, model="cubic")
    with pytest.raises(ValueError, match="lags"):
        adf_statistic(y, lags=-1)
    with pytest.raises(ValueError, match="constant"):
        adf_statistic([1.0] * 30)
    for model in ("constant", "none"):  # 0.3 written two ways: constant up to an ulp
        with pytest.raises(ValueError, match="constant"):
            adf_statistic([0.3 if i % 2 else 0.1 + 0.2 for i in range(30)], model=model)
    with pytest.raises(ValueError, match="min_window"):
        sadf(y, 2)
    with pytest.raises(ValueError, match="exceeds"):
        sadf(y, 41)
    with pytest.raises(ValueError):
        adf_statistic([1.0, float("nan")] + [0.0] * 20)
    with pytest.raises(ValueError, match="test must"):
        simulate_critical_values("adf", 30)
    with pytest.raises(ValueError):
        simulate_critical_values("sadf", 30, levels=(1.5,))


# ------------------------------------------------------------------ Chow-type DF


def test_chow_dickey_fuller_matches_brute_force_and_finds_the_break() -> None:
    rng = random.Random(11)
    y = [0.0]
    for t in range(1, 200):
        y.append(
            y[-1] * (1.04 if t > 120 else 1.0) + rng.gauss(0, 1) if t != 1 else rng.gauss(0, 1)
        )
    y = [v + 50.0 for v in y]
    res = chow_dickey_fuller(y, 0.1)
    arr = np.asarray(y)
    dy, lag = np.diff(arr), arr[:-1]
    for tau in (30, 90, 150):
        d = (np.arange(1, len(y)) > tau).astype(float)
        x = lag * d
        delta = (x @ dy) / (x @ x)
        e = dy - delta * x
        t_stat = delta / math.sqrt((e @ e / (len(dy) - 1)) / (x @ x))
        assert res.series[tau] == pytest.approx(t_stat, rel=1e-9)
    assert abs(res.index - 120) <= 25
    cv = simulate_critical_values("chow_df", 200, n_sim=80, seed=2, levels=(0.95,))[0.95]
    assert res.rejects(cv)
    calm = chow_dickey_fuller([50.0 + v for v in random_walk(200, seed=12)], 0.1)
    assert not calm.rejects(cv)
    assert res.series[5] is None and res.series[-2] is None  # outside [t0, n - t0]


def test_chow_dickey_fuller_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        chow_dickey_fuller(random_walk(50, 1), 0.6)
    with pytest.raises(ValueError):
        chow_dickey_fuller(random_walk(50, 1), 0.0)
    with pytest.raises(ValueError):
        chow_dickey_fuller(random_walk(5, 1))


# ------------------------------------------------------------------ CUSUM


def test_cusum_recursive_residuals_match_brute_force_ols() -> None:
    rng = random.Random(13)
    n = 60
    x = [[1.0, rng.gauss(0, 1)] for _ in range(n)]
    y = [1.0 + 2.0 * r[1] + rng.gauss(0, 0.5) for r in x]
    res = cusum_ols(y, x)
    xa, ya = np.asarray(x), np.asarray(y)
    k = 2
    for t in range(k, n):
        xt = xa[:t]
        beta = np.linalg.lstsq(xt, ya[:t], rcond=None)[0]
        f = 1.0 + xa[t] @ np.linalg.inv(xt.T @ xt) @ xa[t]
        assert res.recursive_residuals[t - k] == pytest.approx(
            (ya[t] - xa[t] @ beta) / math.sqrt(f), rel=1e-7, abs=1e-9
        )
    # identity: the sum of squared recursive residuals equals the full-sample OLS SSR
    full = np.linalg.lstsq(xa, ya, rcond=None)[0]
    ssr = float(np.sum((ya - xa @ full) ** 2))
    assert sum(v * v for v in res.recursive_residuals) == pytest.approx(ssr, rel=1e-9)
    assert res.start == k and len(res.cusum) == len(res.bound) == n - k


def test_cusum_detects_mean_and_slope_shifts_but_not_stable_models() -> None:
    rng = random.Random(14)
    stable = [rng.gauss(0, 1) for _ in range(120)]
    assert not cusum_ols(stable).rejects
    shifted = stable[:60] + [v + 2.5 for v in stable[60:]]
    hit = cusum_ols(shifted)
    assert hit.rejects and hit.first_break is not None and hit.first_break >= 60
    xs = [rng.gauss(3, 1) for _ in range(160)]
    broken = [1.0 + (1.0 if i < 80 else 0.0) * x + rng.gauss(0, 0.3) for i, x in enumerate(xs)]
    assert cusum_ols(broken, [[1.0, x] for x in xs]).rejects
    steady = [1.0 + 1.0 * x + rng.gauss(0, 0.3) for x in xs]
    assert not cusum_ols(steady, [[1.0, x] for x in xs]).rejects
    assert not cusum_ols(steady, xs, level=0.01).rejects  # a single regressor column is accepted


def test_cusum_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="level"):
        cusum_ols([1.0, 2.0, 3.0, 4.0], level=0.2)
    with pytest.raises(ValueError, match="rows"):
        cusum_ols([1.0, 2.0, 3.0, 4.0], [[1.0], [2.0]])
    with pytest.raises(ValueError):
        cusum_ols([1.0, 2.0], None)
    with pytest.raises(ValueError, match="collinear"):
        cusum_ols(
            [1.0, 2.0, 3.0, 4.0, 5.0], [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 1.0], [0.0, 3.0]]
        )


# ------------------------------------------------------------------ Chu-Stinchcombe-White


def test_csw_matches_brute_force_formula() -> None:
    y = random_walk(40, seed=15)
    c = 3.0
    res = chu_stinchcombe_white(y, c_alpha=c)
    for t in (5, 20, 39):
        sigma = math.sqrt(sum((y[i] - y[i - 1]) ** 2 for i in range(1, t + 1)) / t)
        ratios = [
            (y[t] - y[s]) / (sigma * math.sqrt(t - s)) / math.sqrt(c + math.log(t - s))
            for s in range(t)
        ]
        assert res.upper[t] == pytest.approx(max(ratios))
        assert res.lower[t] == pytest.approx(min(ratios))
    assert res.upper[0] is None


def test_csw_flags_a_trend_break_both_ways_and_calibration_controls_size() -> None:
    rng = random.Random(16)
    up = [0.0]
    for t in range(1, 160):
        up.append(up[-1] + (1.5 if t > 100 else 0.0) + rng.gauss(0, 1))
    c = csw_critical_constant(160, alpha=0.05, n_sim=60, seed=1)
    hit = chu_stinchcombe_white(up, c_alpha=c)
    assert hit.rejects and hit.first_break is not None and hit.first_break > 100
    down = [-v for v in up]
    flipped = chu_stinchcombe_white(down, c_alpha=c)
    assert flipped.rejects and flipped.first_break == hit.first_break
    assert min(v for v in flipped.lower if v is not None) < -1.0
    c80 = csw_critical_constant(80, alpha=0.05, n_sim=120, seed=1)
    assert c80 == csw_critical_constant(80, alpha=0.05, n_sim=120, seed=1)
    assert csw_critical_constant(80, alpha=0.01, n_sim=120, seed=1) >= c80
    rejections = sum(
        chu_stinchcombe_white(random_walk(80, seed=1000 + i), c_alpha=c80).rejects
        for i in range(150)
    )
    assert rejections / 150 < 0.15  # either side, calibrated: near the nominal 5% (+-noise)


def test_csw_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        chu_stinchcombe_white([1.0, 2.0], c_alpha=5.0)
    with pytest.raises(ValueError):
        chu_stinchcombe_white(random_walk(20, 1), c_alpha=0.0)
