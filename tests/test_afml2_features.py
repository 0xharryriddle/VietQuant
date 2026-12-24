"""Microstructure, entropy and turbulence features against closed forms and simulations."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.features.entropy import (
    encode_binary,
    encode_quantile,
    encode_sigma,
    entropy,
    kontoyiannis_entropy,
    lempel_ziv_complexity,
    lempel_ziv_entropy,
    plugin_entropy,
    rolling_entropy,
)
from vietquant.features.microstructure import (
    amihud_lambda,
    becker_parkinson_vol,
    corwin_schultz,
    hasbrouck_lambda,
    kyle_lambda_bars,
    roll_impact,
    roll_spread,
    signed_volume,
    tick_rule,
    volume_buckets,
    vpin,
)
from vietquant.features.turbulence import absorption_ratio, mahalanobis_sq, turbulence

# ------------------------------------------------------------------ microstructure


def test_tick_rule_carries_the_last_sign() -> None:
    assert tick_rule([10, 10, 11, 11, 10, 10, 12]) == [0, 0, 1, 1, -1, -1, 1]
    assert signed_volume([1, 2, 2, 1], [5, 6, 7, 8]) == [0, 6, 7, -8]


def test_roll_spread_recovers_half_spread_of_a_simulated_bounce() -> None:
    rng = random.Random(3)
    c, m, prices = 0.5, 100.0, []
    for _ in range(40000):
        m += rng.gauss(0, 0.05)
        prices.append(m + c * rng.choice((-1, 1)))
    full = roll_spread(prices, len(prices) - 1)[-1]
    assert full is not None and full / 2 == pytest.approx(c, rel=0.03)  # spread = 2c
    series = roll_spread(prices, 500)
    assert all(v is None for v in series[:500]) and series[500] is not None
    assert sum(series[500:]) / len(series[500:]) == pytest.approx(2 * c, rel=0.1)


def test_roll_spread_zero_for_trending_prices_and_none_when_asked() -> None:
    ramp = [100.0 + i * i / 10.0 for i in range(60)]  # accelerating: dp_t and dp_{t-1} co-move
    assert roll_spread(ramp, 20)[-1] == 0.0  # positive serial covariance: no Roll solution
    assert roll_spread(ramp, 20, floor_zero=False)[-1] is None


def test_roll_spread_matches_hand_computed_covariance() -> None:
    # dp = [+1, -1, +1, -1]: pairs (-1,+1), (+1,-1), (-1,+1): cov = -4/3 (sample, ddof 1)
    prices = [10.0, 11.0, 10.0, 11.0, 10.0]
    got = roll_spread(prices, 4)[-1]
    a, b = [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]
    cov = sum((x - sum(a) / 3) * (y - sum(b) / 3) for x, y in zip(a, b, strict=True)) / 2
    assert cov == pytest.approx(-4 / 3)
    assert got == pytest.approx(2 * math.sqrt(4 / 3))


def test_roll_impact_divides_by_mean_dollar_volume() -> None:
    rng = random.Random(4)
    p = [100 + rng.gauss(0, 1) for _ in range(60)]
    dv = [1000.0 + 10 * i for i in range(60)]
    spread = roll_spread(p, 20)
    impact = roll_impact(p, dv, 20)
    for t in (25, 40, 59):
        assert impact[t] == pytest.approx(spread[t] / (sum(dv[t - 19 : t + 1]) / 20))
    assert impact[10] is None
    with pytest.raises(ValueError):
        roll_impact(p, dv[:-1])


def test_corwin_schultz_recovers_a_known_constant_spread() -> None:
    mid, spread = 100.0, 1.0
    high = [mid + spread / 2] * 30
    low = [mid - spread / 2] * 30
    est = corwin_schultz(high, low)
    assert est[0] is None
    assert all(v == pytest.approx(spread / mid, rel=1e-12) for v in est[1:])
    smoothed = corwin_schultz(high, low, window=5)
    assert smoothed[-1] == pytest.approx(0.01, rel=1e-12)
    # zero-volatility, constant-spread bars carry no volatility
    vol = becker_parkinson_vol(high, low, window=5)
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in vol[1:])


def test_corwin_schultz_skips_locked_limit_bars() -> None:
    high = [100.5] * 12
    low = [99.5] * 12
    high[6] = low[6] = 107.0  # locked at the ceiling: H == L
    locked = [False] * 12
    locked[6] = True
    clean = corwin_schultz(high, low, lock_mask=locked)
    assert clean[6] is None and clean[7] is None  # both pairs touching the locked bar
    assert clean[5] == pytest.approx(0.01) and clean[8] == pytest.approx(0.01)
    dirty = corwin_schultz(high, low)
    assert dirty[6] is not None and abs(dirty[6] - 0.01) > 0.005  # the artefact it prevents
    assert corwin_schultz(high, low, window=3, lock_mask=locked)[7] == pytest.approx(0.01)
    vol = becker_parkinson_vol(high, low, window=1, lock_mask=locked)
    assert vol[6] is None and vol[7] is None
    with pytest.raises(ValueError, match="lock_mask"):
        corwin_schultz(high, low, lock_mask=[False])


def test_becker_parkinson_recovers_volatility_of_simulated_brownian_bars() -> None:
    rng = random.Random(5)
    steps, sigma_bar = 400, 0.01
    sd = sigma_bar / math.sqrt(steps)
    log_p, high, low = 0.0, [], []
    for _ in range(800):
        lo = hi = path = log_p
        for _ in range(steps):
            path += rng.gauss(0, sd)
            hi, lo = max(hi, path), min(lo, path)
        high.append(math.exp(hi))
        low.append(math.exp(lo))
        log_p = path
    vol = becker_parkinson_vol(high, low, window=799)
    assert vol[-1] == pytest.approx(sigma_bar, rel=0.1)


def test_hl_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="high < low"):
        corwin_schultz([1.0, 1.0], [2.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        corwin_schultz([1.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="equal length"):
        becker_parkinson_vol([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="window"):
        corwin_schultz([2.0, 2.0], [1.0, 1.0], window=0)


def test_lambdas_recover_exact_impact_coefficients() -> None:
    rng = random.Random(6)
    lam, n = 0.002, 120
    flow = [rng.choice((-1, 1)) * rng.uniform(100, 1000) for _ in range(n)]
    close = [50.0]
    for f in flow[1:]:
        close.append(close[-1] + lam * f)
    est = kyle_lambda_bars(close, flow, window=30)
    assert est[28] is None and est[30] is not None
    assert all(v == pytest.approx(lam, rel=1e-9) for v in est[30:])
    with_icpt = kyle_lambda_bars(close, flow, window=30, intercept=True)
    assert with_icpt[-1] == pytest.approx(lam, rel=1e-9)
    # Amihud lambda: |log return| = a * dollar volume exactly
    dv = [rng.uniform(1e5, 1e6) for _ in range(n)]
    a, px, prices = 1e-9, 100.0, [100.0]
    for i in range(1, n):
        px *= math.exp(a * dv[i] * (1 if i % 2 else -1))
        prices.append(px)
    got = amihud_lambda(prices, dv, window=40)
    assert got[-1] == pytest.approx(a, rel=1e-9)
    # Hasbrouck: log return = h * b * sqrt(dollar volume) with b from the tick rule
    h, level, hp = 3e-5, 100.0, [100.0]
    sign = 1
    for i in range(1, n):
        sign = 1 if i % 2 else -1
        level *= math.exp(h * sign * math.sqrt(dv[i]))
        hp.append(level)
    assert hasbrouck_lambda(hp, dv, window=40)[-1] == pytest.approx(h, rel=1e-6)


def test_rolling_lambda_recovers_after_a_huge_outlier_leaves_the_window() -> None:
    rng = random.Random(8)
    lam, n, window = 0.002, 400, 30
    flow = [rng.choice((-1, 1)) * rng.uniform(1, 10) for _ in range(n)]
    flow[100], flow[101] = 5e9, -5e9  # a block print and its reversal, then quiet bars
    close = [50.0]
    for f in flow[1:]:
        close.append(close[-1] + lam * f)
    est = kyle_lambda_bars(close, flow, window=window)
    # once bar 101 has left the window the slope is exactly lam again; a running add/subtract
    # of the squares would keep ~1e-16 * (5e9)^2 = 2e3 in the sums, far above the quiet sxx
    after = est[101 + window + 1 :]
    assert all(v is not None and v == pytest.approx(lam, rel=1e-9) for v in after)


def test_rolling_lambda_matches_direct_window_regressions() -> None:
    rng = random.Random(9)
    n, window = 250, 20
    flow = [rng.gauss(0, 1) * 10 ** rng.choice((0, 0, 0, 6)) for _ in range(n)]
    close = [100.0]
    for f in flow[1:]:
        close.append(max(close[-1] + 0.001 * f + rng.gauss(0, 0.01), 1.0))
    got = kyle_lambda_bars(close, flow, window=window)
    dp = [None] + [close[i] - close[i - 1] for i in range(1, n)]
    for t in range(window, n):
        xs, ys = flow[t - window + 1 : t + 1], dp[t - window + 1 : t + 1]
        want = math.fsum(x * y for x, y in zip(xs, ys, strict=True)) / math.fsum(x * x for x in xs)
        assert got[t] == pytest.approx(want, rel=1e-9)


def test_rolling_lambda_does_not_drift_over_a_long_series_of_moderate_spikes() -> None:
    # No print is big enough to trip the outlier rebuild (a spike is at most ~500x the rest of
    # the window), but each leaves ~1e-16 * spike^2 in the running sums; over 20,000 slides these
    # add up to ~1e-11 relative without a periodic exact rebuild.
    rng = random.Random(1)
    n, window = 20_000, 20
    flow = [rng.gauss(0, 1) for _ in range(n)]
    for i in range(0, n, 7):
        flow[i] *= 100 * rng.random()
    close = [100.0]
    for i in range(1, n):
        close.append(
            close[-1] + 0.01 * flow[i] * (1 + 0.3 * rng.gauss(0, 1)) + 0.001 * rng.gauss(0, 1)
        )
    got = kyle_lambda_bars(close, flow, window=window)
    dp = [None] + [close[i] - close[i - 1] for i in range(1, n)]
    worst = 0.0
    for t in range(window, n):
        xs, ys = flow[t - window + 1 : t + 1], dp[t - window + 1 : t + 1]
        want = math.fsum(x * y for x, y in zip(xs, ys, strict=True)) / math.fsum(x * x for x in xs)
        worst = max(worst, abs(got[t] - want) / abs(want))
    assert worst < 1e-12


def test_lambda_is_none_without_flow_variation_and_validates_inputs() -> None:
    close = [100.0 + i for i in range(40)]
    assert kyle_lambda_bars(close, [0.0] * 40, window=10)[-1] is None
    with pytest.raises(ValueError, match="equal length"):
        kyle_lambda_bars(close, [1.0] * 39)
    with pytest.raises(ValueError):
        amihud_lambda(close, [1.0] * 40, window=2)
    with pytest.raises(ValueError, match="non-negative"):
        hasbrouck_lambda(close, [-1.0] * 40)


def test_vpin_buckets_match_a_hand_computed_example() -> None:
    close = [10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0]  # tick signs + - + - + -
    volume = [0.0, 3.0, 5.0, 4.0, 4.0, 2.0, 6.0]
    buckets = volume_buckets(close, volume, 4.0, bvc=False)
    assert [(b.bar, b.buy, b.sell) for b in buckets] == [
        (2, 3.0, 1.0),
        (2, 0.0, 4.0),
        (3, 4.0, 0.0),
        (4, 0.0, 4.0),
        (6, 2.0, 2.0),
        (6, 0.0, 4.0),
    ]
    assert [b.imbalance for b in buckets] == [2.0, 4.0, 4.0, 4.0, 0.0, 4.0]
    out = vpin(close, volume, 4.0, window=2, bvc=False)
    assert out == pytest.approx([None, None, 0.75, 1.0, 1.0, 1.0, 0.5]) or out[:2] == [None, None]
    assert out[2:] == pytest.approx([0.75, 1.0, 1.0, 1.0, 0.5])


def test_vpin_bulk_volume_classification_closed_form() -> None:
    # one bar with dp = sigma: buy fraction Phi(1); window 1, bucket = volume => erf(1/sqrt 2)
    out = vpin([10.0, 10.5], [0.0, 100.0], 100.0, window=1, sigma=0.5)
    assert out[1] == pytest.approx(math.erf(1 / math.sqrt(2)), rel=1e-12)
    # no price change: split 50/50 -> zero imbalance
    assert vpin([10.0] * 6, [0.0] + [10.0] * 5, 10.0, window=2)[-1] == pytest.approx(0.0)
    # steady one-way flow (zero dispersion of changes) classifies as all buys
    ramp = [10.0 + i for i in range(8)]
    assert vpin(ramp, [0.0] + [5.0] * 7, 10.0, window=2)[-1] == pytest.approx(1.0)


def test_vpin_is_causal_and_bounded() -> None:
    rng = random.Random(8)
    close = [100.0]
    for _ in range(300):
        close.append(close[-1] + rng.gauss(0, 1))
    volume = [0.0] + [rng.uniform(50, 150) for _ in range(300)]
    full = vpin(close, volume, 300.0, window=10)
    cut = vpin(close[:200], volume[:200], 300.0, window=10)
    assert full[:199] == pytest.approx(cut[:199]) or all(
        (a is None and b is None) or abs(a - b) < 1e-12
        for a, b in zip(full[:199], cut[:199], strict=True)
    )
    vals = [v for v in full if v is not None]
    assert vals and all(0.0 <= v <= 1.0 for v in vals)


def test_vpin_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="bucket_volume"):
        vpin([1.0, 2.0], [1.0, 1.0], 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        vpin([1.0, 2.0], [1.0, -1.0], 1.0)
    with pytest.raises(ValueError, match="sigma"):
        vpin([1.0, 2.0], [1.0, 1.0], 1.0, sigma=-1.0)


# ------------------------------------------------------------------ entropy


@pytest.mark.parametrize("k", [2, 4, 8])
def test_plugin_entropy_of_uniform_symbols_is_log2_k(k: int) -> None:
    msg = list(range(k)) * 50
    assert plugin_entropy(msg) == pytest.approx(math.log2(k), abs=1e-12)
    pairs = [(i, j) for i in range(k) for j in range(k)] * 5
    flat = [s for pair in pairs for s in pair]
    # word-2 blocks of a fully enumerated message: overlapping words are near-uniform
    assert plugin_entropy(flat, 2) == pytest.approx(math.log2(k), abs=0.1)


def test_plugin_entropy_known_distribution_and_degenerate_cases() -> None:
    msg = ["a"] * 6 + ["b"] * 2  # p = (3/4, 1/4)
    assert plugin_entropy(msg) == pytest.approx(-(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)))
    assert plugin_entropy([1] * 20) == 0.0
    with pytest.raises(ValueError):
        plugin_entropy([1, 2], word=3)


def test_estimators_separate_random_from_periodic_messages() -> None:
    rng = random.Random(1)
    rnd = [rng.randrange(2) for _ in range(3000)]
    per = [0, 1, 1, 0] * 750
    assert plugin_entropy(rnd) == pytest.approx(1.0, abs=0.01)
    assert plugin_entropy(per, 4) == pytest.approx(0.5, abs=0.01)  # 4 equiprobable words / 4 bits
    assert lempel_ziv_entropy(per) < lempel_ziv_entropy(rnd) / 3
    assert kontoyiannis_entropy(per) < 0.05
    assert kontoyiannis_entropy(rnd) == pytest.approx(0.9, abs=0.12)
    assert kontoyiannis_entropy(per[:1000], window=100) < 0.1
    assert kontoyiannis_entropy(rnd[:1000], window=100) > 0.7


def test_windowed_kontoyiannis_uses_the_afml_log_term() -> None:
    # 0101010101 with window 2 (AFML snippet 18.4 by hand): positions 2..8, each matches the
    # two symbols before it, so L_i = 3 and every term is log2(2 + 1) / 3.
    msg = [0, 1] * 5
    assert kontoyiannis_entropy(msg, window=2) == pytest.approx(math.log2(3) / 3, rel=1e-12)


def test_lempel_ziv_phrase_count_matches_hand_parsing() -> None:
    # 1 | 0 | 11 | 01 | 010 | 00 | 10 -> LZ78 phrases of 1011010100010
    assert lempel_ziv_complexity([int(c) for c in "1011010100010"]) == 7
    assert lempel_ziv_complexity("aaaa") == 3  # a | aa | a (incomplete)
    assert lempel_ziv_complexity([]) == 0


def test_entropy_dispatch_and_rejections() -> None:
    msg = [0, 1] * 20
    assert entropy(msg) == plugin_entropy(msg)
    assert entropy(msg, "lz") == lempel_ziv_entropy(msg)
    assert entropy(msg, "kontoyiannis", window=5) == kontoyiannis_entropy(msg, 5)
    with pytest.raises(ValueError):
        entropy(msg, "shannon")
    with pytest.raises(ValueError):
        kontoyiannis_entropy([1, 2])
    with pytest.raises(ValueError):
        lempel_ziv_entropy([1])


def test_encoders() -> None:
    assert encode_binary([0.1, -0.2, 0.0, 0.0, 0.3, -1.0]) == [1, 0, 0, 0, 1, 0]
    assert encode_binary([0.0, 0.0, 1.0]) == [0, 0, 1]
    values = [float(i) for i in range(100)]
    q = encode_quantile(values, 4)
    assert sorted(set(q)) == [0, 1, 2, 3] and all(q.count(s) in (24, 25, 26) for s in range(4))
    assert q == sorted(q)
    assert encode_quantile([60.0], 4, reference=values) == [2]  # causal: thresholds from reference
    s = encode_sigma([0.0, 1.0, 2.5, 4.0], step=1.0)
    assert s == [0, 1, 2, 4]
    rng = random.Random(2)
    gauss = [rng.gauss(0, 1) for _ in range(2000)]
    symbols = encode_sigma(gauss)  # bins of one standard deviation
    assert 4 <= len(set(symbols)) <= 9
    with pytest.raises(ValueError):
        encode_sigma([1.0, 1.0])
    with pytest.raises(ValueError):
        encode_quantile([1.0], 1)
    with pytest.raises(ValueError):
        encode_binary([float("nan")])


def test_rolling_entropy_is_causal_and_aligned() -> None:
    rng = random.Random(3)
    x = [rng.gauss(0, 1) for _ in range(80)]
    full = rolling_entropy(x, 40)
    cut = rolling_entropy(x[:60], 40)
    assert full[:39] == [None] * 39 and full[39] is not None
    assert full[:60] == cut
    assert all(0.0 <= v <= 1.0 for v in full[39:])  # binary alphabet
    noise = [rng.gauss(0, 1) for _ in range(200)]
    alt = rolling_entropy([1.0, -1.0] * 100, 100, kind="lz")
    assert alt[-1] < 0.7 * rolling_entropy(noise, 100, kind="lz")[-1]
    assert rolling_entropy([1.0] * 30, 10, encoder="sigma")[-1] == 0.0  # constant window
    with pytest.raises(ValueError):
        rolling_entropy(x, 40, encoder="hex")


# ------------------------------------------------------------------ turbulence


def test_mahalanobis_sq_equals_d_squared_under_known_covariance() -> None:
    cov = [[4.0, 0.0], [0.0, 1.0]]
    mean = [1.0, 2.0]
    d = 3.0
    # a point d standard deviations away along the first axis (sd 2) -> d^2
    assert mahalanobis_sq([1.0 + d * 2.0, 2.0], mean, cov) == pytest.approx(d * d)
    # correlated case against the explicit inverse
    cov2 = [[2.0, 0.6], [0.6, 1.0]]
    det = 2.0 * 1.0 - 0.36
    inv = [[1.0 / det, -0.6 / det], [-0.6 / det, 2.0 / det]]
    x = [0.5, -1.5]
    expected = sum(x[i] * inv[i][j] * x[j] for i in range(2) for j in range(2))
    assert mahalanobis_sq(x, [0.0, 0.0], cov2) == pytest.approx(expected)
    assert mahalanobis_sq([0.0, 0.0], [0.0, 0.0], cov2) == 0.0


def test_mahalanobis_sq_singular_needs_ridge() -> None:
    cov = [[1.0, 1.0], [1.0, 1.0]]
    with pytest.raises(ValueError, match="ridge"):
        mahalanobis_sq([1.0, 0.0], [0.0, 0.0], cov)
    assert mahalanobis_sq([1.0, 0.0], [0.0, 0.0], cov, ridge=0.1) > 0
    with pytest.raises(ValueError):
        mahalanobis_sq([1.0], [0.0, 0.0], cov)
    with pytest.raises(ValueError):
        mahalanobis_sq([1.0, 0.0], [0.0, 0.0], cov, ridge=-1.0)


def _gauss_rows(t: int, n: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 0.01 * (j + 1)) for j in range(n)] for _ in range(t)]


def test_turbulence_matches_brute_force_trailing_window() -> None:
    np = pytest.importorskip("numpy")
    rows = _gauss_rows(120, 4, seed=1)
    rows[100] = [0.08, -0.06, 0.10, -0.12]  # a shock
    out = turbulence(rows, window=40)
    assert out[:40] == [None] * 40
    arr = np.asarray(rows)
    for t in (40, 77, 100, 119):
        hist = arr[t - 40 : t]  # strictly previous rows
        mu, cov = hist.mean(axis=0), np.cov(hist.T, ddof=1)
        d = arr[t] - mu
        assert out[t] == pytest.approx(float(d @ np.linalg.solve(cov, d)), rel=1e-7)
    assert out[100] == max(v for v in out if v is not None)  # the shock is the turbulent day


def test_turbulence_excludes_the_scored_day_and_is_causal() -> None:
    rows = _gauss_rows(100, 3, seed=2)
    full = turbulence(rows, window=30)
    cut = turbulence(rows[:70], window=30)
    assert full[:70] == pytest.approx(cut, nan_ok=True) or all(
        (a is None) == (b is None) and (a is None or abs(a - b) < 1e-9)
        for a, b in zip(full[:70], cut, strict=True)
    )
    changed = [list(r) for r in rows]
    changed[50] = [1.0, 1.0, 1.0]  # a wild day affects later references, never its own past
    other = turbulence(changed, window=30)
    assert other[:50] == full[:50]


def test_turbulence_calibration_is_chi_square_like() -> None:
    rows = _gauss_rows(1500, 5, seed=3)
    vals = [v for v in turbulence(rows, window=250) if v is not None]
    assert sum(vals) / len(vals) == pytest.approx(5.0, rel=0.1)  # E chi2(N) = N


def test_turbulence_singular_history_and_validation() -> None:
    rows = [[0.01 * i, 0.02 * i] for i in range(30)] + [[0.5, -0.5]]
    with pytest.raises(ValueError, match="ridge"):
        turbulence(rows, window=20)
    assert turbulence(rows, window=20, ridge=1e-6)[-1] is not None
    with pytest.raises(ValueError):
        turbulence([[1.0, 2.0], [1.0]], window=3)
    with pytest.raises(ValueError):
        turbulence([[float("nan")]] * 5, window=3)
    with pytest.raises(ValueError, match="min_periods"):
        turbulence(_gauss_rows(20, 2, 1), window=5, min_periods=9)


def test_absorption_ratio_matches_numpy_eigenvalues_and_extremes() -> None:
    np = pytest.importorskip("numpy")
    rows = _gauss_rows(150, 6, seed=4)
    out = absorption_ratio(rows, window=60, n_components=2)
    assert out[:59] == [None] * 59
    arr = np.asarray(rows)
    for t in (59, 100, 149):
        w, _ = np.linalg.eigh(np.cov(arr[t - 59 : t + 1].T, ddof=1))
        assert out[t] == pytest.approx(float(w[-2:].sum() / w.sum()), rel=1e-7)
    # one common factor drives everything: the first eigenvector absorbs almost all variance
    rng = random.Random(5)
    common = []
    for _ in range(200):
        f = rng.gauss(0, 1)
        common.append([f + 0.01 * rng.gauss(0, 1) for _ in range(5)])
    assert absorption_ratio(common, window=100, n_components=1)[-1] > 0.99
    # independent equal-variance assets: n components absorb n / N
    iid = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(3000)]
    assert absorption_ratio(iid, window=2500, n_components=1, standardize=True)[
        -1
    ] == pytest.approx(0.2, abs=0.03)


def test_absorption_ratio_step_carries_forward_and_validates() -> None:
    rows = _gauss_rows(120, 4, seed=6)
    every = absorption_ratio(rows, window=40, fraction=0.5)
    sparse = absorption_ratio(rows, window=40, fraction=0.5, step=10)
    assert sparse[39] == pytest.approx(every[39])
    assert sparse[45] == sparse[39] and sparse[49] == pytest.approx(every[49])
    with pytest.raises(ValueError, match="fraction"):
        absorption_ratio(rows, window=40, fraction=0.0)
    with pytest.raises(ValueError, match="exceeds"):
        absorption_ratio(rows, window=40, n_components=9)
    with pytest.raises(ValueError):
        absorption_ratio(rows, window=40, step=0)
