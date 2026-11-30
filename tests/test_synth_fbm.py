"""Fractional Gaussian noise / fBm samplers and Hurst estimators."""

from __future__ import annotations

import math
import random
import warnings

import pytest

import vietquant.synth.fbm as fbm
from vietquant.stats.directional import hurst_exponent
from vietquant.synth.fbm import (
    CirculantEmbeddingError,
    circulant_min_eigenvalue,
    fbm_paths,
    fgn_autocovariance,
    fgn_paths,
    fgn_spectral_density,
    hurst_aggregated_variance,
    hurst_whittle,
)
from vietquant.synth.rough import roughness_exponent


def _mean_se(values: list[float]) -> tuple[float, float]:
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return m, math.sqrt(var / len(values))


def _lag_cov(path: list[float], k: int) -> float:
    return sum(path[i] * path[i + k] for i in range(len(path) - k)) / (len(path) - k)


# ---------------------------------------------------------------- exact moments


def test_autocovariance_closed_form() -> None:
    g = fgn_autocovariance(0.75, 4)
    assert g[0] == 1.0
    assert g[1] == pytest.approx(2**0.5 - 1.0, abs=1e-15)  # (2^{2H} − 2 + 0)/2 at H = ¾
    assert g[2] == pytest.approx(0.5 * (3**1.5 - 2 * 2**1.5 + 1.0), abs=1e-15)
    assert fgn_autocovariance(0.5, 5)[1:] == [0.0, 0.0, 0.0, 0.0]
    assert fgn_autocovariance(0.2, 2)[1] < 0.0 < fgn_autocovariance(0.8, 2)[1]
    # sum of γ over the full Toeplitz block gives Var(B_n) = n^{2H}
    h, n = 0.7, 9
    g = fgn_autocovariance(h, n)
    var = n * g[0] + 2.0 * sum((n - k) * g[k] for k in range(1, n))
    assert var == pytest.approx(n ** (2 * h), rel=1e-12)


def test_circulant_embedding_nonnegative_for_all_h() -> None:
    for h in (0.05, 0.3, 0.5, 0.8, 0.95):
        assert circulant_min_eigenvalue(h, 64) >= -1e-12
    assert circulant_min_eigenvalue(0.5, 32) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("method", ["davies-harte", "cholesky", "hosking"])
@pytest.mark.parametrize("hurst", [0.3, 0.7])
def test_sample_autocovariance_matches_exact_within_se(method: str, hurst: float) -> None:
    rng = random.Random(11)
    n, n_paths = (48, 160) if method != "davies-harte" else (128, 200)
    paths = fgn_paths(n, n_paths, rng, hurst=hurst, method=method)
    gamma = fgn_autocovariance(hurst, 4)
    for k in range(4):
        m, se = _mean_se([_lag_cov(p, k) for p in paths])
        assert abs(m - gamma[k]) < 4.0 * se, (method, hurst, k, m, gamma[k], se)


def test_half_hurst_is_iid_standard_normal() -> None:
    rng = random.Random(5)
    paths = fgn_paths(200, 100, rng, hurst=0.5)
    flat = [v for p in paths for v in p]
    m = sum(flat) / len(flat)
    var = sum(v * v for v in flat) / len(flat)
    n = len(flat)
    assert abs(m) < 4.0 / math.sqrt(n)
    assert abs(var - 1.0) < 4.0 * math.sqrt(2.0 / n)
    m1, se1 = _mean_se([_lag_cov(p, 1) for p in paths])
    assert abs(m1) < 4.0 * se1


def test_methods_agree_in_distribution() -> None:
    # Var(B_T) = T^{2H} and E[ΔB_1 ΔB_2] are the same for all three exact samplers.
    h, n, n_paths = 0.65, 24, 400
    for method in ("davies-harte", "cholesky", "hosking"):
        rng = random.Random(21)
        paths = fbm_paths(n, n_paths, rng, hurst=h, horizon=2.0, method=method)
        m, se = _mean_se([p[-1] ** 2 for p in paths])
        assert abs(m - 2.0 ** (2 * h)) < 4.0 * se, method
        scale = (2.0 / n) ** (2 * h)
        c, ce = _mean_se([(p[1] - p[0]) * (p[2] - p[1]) for p in paths])
        assert abs(c - scale * fgn_autocovariance(h, 2)[1]) < 4.0 * ce, method


def test_fbm_paths_shape_scaling_and_reproducibility() -> None:
    a = fbm_paths(16, 5, random.Random(3), hurst=0.4, horizon=0.25)
    b = fbm_paths(16, 5, random.Random(3), hurst=0.4, horizon=0.25)
    assert a == b and len(a) == 5 and all(len(p) == 17 and p[0] == 0.0 for p in a)
    assert fbm_paths(16, 5, random.Random(4), hurst=0.4, horizon=0.25) != a
    odd = fgn_paths(15, 3, random.Random(1), hurst=0.6)  # odd path count uses half an FFT
    assert len(odd) == 3 and len(odd[0]) == 15


def test_davies_harte_negative_eigenvalue_is_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad(gamma: list[float], n: int) -> list[float]:
        return [1.0] * (2 * n - 1) + [-1.0]

    monkeypatch.setattr(fbm, "_circulant_eigenvalues", bad)
    with pytest.raises(CirculantEmbeddingError, match="negative eigenvalue"):
        fgn_paths(8, 2, random.Random(1), hurst=0.7)
    with pytest.warns(RuntimeWarning, match="falling back to Cholesky"):
        out = fgn_paths(8, 2, random.Random(1), hurst=0.7, fallback=True)
    assert len(out) == 2 and len(out[0]) == 8
    # explicit non-DH methods never touch the embedding and never warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fgn_paths(8, 2, random.Random(1), hurst=0.7, method="cholesky")


# -------------------------------------------------------------------- estimators


def test_spectral_density_reproduces_autocovariance() -> None:
    # γ(k) = (1/π) ∫_0^π cos(kλ) f(λ) dλ for the normalisation of fgn_spectral_density
    # (Beran 1994, §2.1: f = 2 c_f (1 − cos λ) Σ_j |2πj + λ|^{-2H-1}, ∫_{-π}^{π} f = γ(0)).
    m = 20000
    for h in (0.2, 0.35, 0.5):
        gamma = fgn_autocovariance(h, 3)
        for k in range(3):
            total = sum(
                math.cos(k * lam) * fgn_spectral_density(lam, h)
                for lam in (math.pi * (i + 0.5) / m for i in range(m))
            )
            assert total / m == pytest.approx(gamma[k], abs=2e-4), (h, k)
    assert fgn_spectral_density(1.3, 0.5) == pytest.approx(1.0, abs=1e-5)  # white noise: flat


def test_whittle_recovers_hurst_and_stderr_is_calibrated() -> None:
    rng = random.Random(31)
    for h in (0.3, 0.55, 0.8):
        x = fgn_paths(1024, 1, rng, hurst=h)[0]
        fit = hurst_whittle(x)
        assert abs(fit.hurst - h) < 4.0 * fit.stderr, (h, fit)
        assert 0.01 < fit.stderr < 0.05
    # empirical dispersion of the MLE across seeds vs the asymptotic standard error
    paths = fgn_paths(256, 24, random.Random(32), hurst=0.6)
    fits = [hurst_whittle(p) for p in paths]
    m, se = _mean_se([f.hurst for f in fits])
    sd = se * math.sqrt(len(fits))
    mean_stderr = sum(f.stderr for f in fits) / len(fits)
    assert abs(m - 0.6) < 4.0 * se + 0.01
    assert 0.6 * mean_stderr < sd < 1.6 * mean_stderr


def test_aggregated_variance_recovers_hurst() -> None:
    rng = random.Random(41)
    # estimator sd ≈ 0.024 at n = 8192 (12-seed calibration), slight downward bias at high H
    for h, tol in ((0.3, 0.08), (0.5, 0.08), (0.75, 0.08)):
        x = fgn_paths(8192, 1, rng, hurst=h)[0]
        assert abs(hurst_aggregated_variance(x) - h) < tol


def test_gjr_variogram_and_dfa_recover_hurst() -> None:
    # Gatheral–Jaisson–Rosenbaum estimator on an fBm level series (the "log volatility").
    rng = random.Random(51)
    for h in (0.1, 0.3):
        path = fbm_paths(1500, 1, rng, hurst=h)[0]
        est = roughness_exponent(path, lags=list(range(1, 21)))
        assert abs(est.hurst - h) < 0.04
    x = fgn_paths(2048, 1, rng, hurst=0.7)[0]
    assert abs(hurst_exponent(x, method="dfa", min_window=10) - 0.7) < 0.1


# ----------------------------------------------------------------- rejected input


@pytest.mark.parametrize(
    "bad",
    [
        lambda: fgn_paths(8, 1, random.Random(1), hurst=0.0),
        lambda: fgn_paths(8, 1, random.Random(1), hurst=1.0),
        lambda: fgn_paths(8, 1, random.Random(1), hurst=float("nan")),
        lambda: fgn_paths(0, 1, random.Random(1), hurst=0.5),
        lambda: fgn_paths(8, 0, random.Random(1), hurst=0.5),
        lambda: fgn_paths(8, 1, random.Random(1), hurst=0.5, method="fft"),
        lambda: fbm_paths(8, 1, random.Random(1), hurst=0.5, horizon=0.0),
        lambda: fgn_autocovariance(0.5, 0),
        lambda: fgn_spectral_density(0.0, 0.5),
        lambda: hurst_whittle([0.1] * 10),
        lambda: hurst_whittle([1.0] * 100),
        lambda: hurst_aggregated_variance([0.0, 1.0] * 10),
        lambda: hurst_aggregated_variance([1.0] * 100),
        lambda: hurst_aggregated_variance([float("inf")] * 100),
    ],
)
def test_rejects_bad_input(bad) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        bad()
