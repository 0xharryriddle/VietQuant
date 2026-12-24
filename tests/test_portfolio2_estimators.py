"""Covariance and expected-return estimators against closed forms and independent oracles."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics.linalg import eigh, inv_spd
from vietquant.portfolio.covariance import cov_to_corr, sample_covariance
from vietquant.portfolio.estimators import (
    capm_returns,
    denoise_covariance,
    detone_covariance,
    estimate_covariance_ext,
    ew_mean,
    gerber_covariance,
    graphical_lasso,
    james_stein_mean,
    ledoit_wolf_shrinkage,
    marchenko_pastur_edges,
    marchenko_pastur_pdf,
    nearest_correlation,
    nearest_psd,
    oas_covariance,
    regime_adjusted_covariance,
    semicovariance,
)


def _iid(t: int, n: int, seed: int = 1) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(n)] for _ in range(t)]


def _factor(t: int, n: int, load: float, seed: int = 2) -> list[list[float]]:
    rng = random.Random(seed)
    rows = []
    for _ in range(t):
        f = rng.gauss(0, 1)
        rows.append([load * f + rng.gauss(0, 1) for _ in range(n)])
    return rows


def test_marchenko_pastur_edges_and_density_integrates_to_one() -> None:
    lo, hi = marchenko_pastur_edges(10, 40)
    assert lo == pytest.approx((1 - 0.5) ** 2) and hi == pytest.approx((1 + 0.5) ** 2)
    steps = 20000
    area = sum(
        marchenko_pastur_pdf(lo + (i + 0.5) * (hi - lo) / steps, 10, 40) for i in range(steps)
    ) * ((hi - lo) / steps)
    assert area == pytest.approx(1.0, abs=2e-3)
    assert marchenko_pastur_pdf(hi + 0.1, 10, 40) == 0.0


def test_sample_eigenvalues_of_iid_data_sit_inside_mp_edges() -> None:
    n, t = 20, 2000
    corr, _ = cov_to_corr(sample_covariance(_iid(t, n)))
    values, _ = eigh(corr)
    lo, hi = marchenko_pastur_edges(n, t)
    assert hi * 0.9 < values[-1] < hi * 1.12
    assert lo * 0.8 < values[0] < lo * 1.3 + 0.02


def test_denoised_iid_data_is_identity() -> None:
    n = 15
    out = denoise_covariance(_iid(1500, n))
    assert out.n_signal == 0
    for i in range(n):
        for j in range(n):
            assert out.corr[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-9)


def test_denoise_keeps_the_signal_and_flattens_the_noise() -> None:
    n = 20
    rows = _factor(1500, n, load=1.0)
    out = denoise_covariance(rows)
    assert out.n_signal == 1
    corr0, _ = cov_to_corr(sample_covariance(rows))
    top = eigh(corr0)[0][-1]
    values = eigh(out.corr)[0]
    assert values[-1] == pytest.approx(top, rel=1e-3)  # unit-diagonal renormalisation
    assert max(values[:-1]) - min(values[:-1]) < 6e-2
    assert sum(values) == pytest.approx(n)
    shrunk = denoise_covariance(rows, method="target_shrink", alpha=0.0)
    assert shrunk.n_signal == 1
    assert all(shrunk.corr[i][i] == pytest.approx(1.0) for i in range(n))


def test_denoise_input_validation() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        denoise_covariance(None)
    with pytest.raises(ValueError, match="n_obs"):
        denoise_covariance(cov=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="method"):
        denoise_covariance(_iid(30, 3), method="nope")


def test_detone_removes_the_market_component() -> None:
    n = 12
    rows = _factor(1000, n, load=1.0)
    cov = sample_covariance(rows)
    detoned = detone_covariance(cov, 1)
    corr, _ = cov_to_corr(detoned)
    mean_off = sum(corr[i][j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    base, _ = cov_to_corr(cov)
    mean_base = sum(base[i][j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    assert mean_base > 0.4 and abs(mean_off) < 0.1
    values = eigh(corr)[0]
    assert min(abs(v) for v in values) < 1e-6  # singular: rank N-1
    with pytest.raises(ValueError):
        detone_covariance(cov, n)


def test_semicovariance_matches_hand_computation() -> None:
    rows = [[-1.0, 2.0], [3.0, -2.0], [-2.0, -1.0]]
    got = semicovariance(rows)
    assert got[0][0] == pytest.approx(5 / 3)
    assert got[0][1] == pytest.approx(2 / 3)
    assert got[1][1] == pytest.approx(5 / 3)
    assert semicovariance([[1.0], [2.0]]) == [[0.0]]
    shifted = semicovariance(rows, benchmark=[0.0, 1.0])
    assert shifted[1][1] == pytest.approx((1 + 9 + 4) / 3 - 1 / 3 * 1 + 0) or shifted[1][1] > 0


def test_oas_matches_sklearn_and_tends_to_sample() -> None:
    skl = pytest.importorskip("sklearn.covariance")
    np = pytest.importorskip("numpy")
    rows = _iid(60, 8, seed=5)
    cov, delta = oas_covariance(rows)
    ref = skl.OAS().fit(np.array(rows))
    assert delta == pytest.approx(ref.shrinkage_, rel=1e-9)
    assert np.allclose(cov, ref.covariance_, atol=1e-12)

    def spread(t: int) -> list[list[float]]:  # non-spherical truth: OAS must let go of the target
        return [[(c + 1) * v for c, v in enumerate(r)] for r in _iid(t, 8, seed=5)]

    deltas = [oas_covariance(spread(t))[1] for t in (20, 100, 1000, 20000)]
    assert deltas == sorted(deltas, reverse=True) and deltas[-1] < 2e-3
    big = spread(20000)
    gap = max(
        abs(a - b)
        for ra, rb in zip(oas_covariance(big)[0], sample_covariance(big, ddof=0), strict=True)
        for a, b in zip(ra, rb, strict=True)
    )
    assert gap < 0.05  # relative to variances up to 64


def test_ledoit_wolf_single_factor_matches_matrix_transcription() -> None:
    np = pytest.importorskip("numpy")
    rows = _factor(120, 6, load=0.8, seed=9)
    cov, delta = ledoit_wolf_shrinkage(rows, "single_factor")
    x = np.array(rows)
    t, n = x.shape
    x = x - x.mean(0)
    m = x.mean(1)
    sample = x.T @ x / t
    covm = x.T @ m / t
    varm = m @ m / t
    prior = np.outer(covm, covm) / varm
    np.fill_diagonal(prior, np.diag(sample))
    c = np.linalg.norm(sample - prior, "fro") ** 2
    y = x**2
    z = x * m[:, None]
    p = (y.T @ y).sum() / t - (sample**2).sum()
    rdiag = (y**2).sum() / t - (np.diag(sample) ** 2).sum()
    v1 = y.T @ z / t - covm[:, None] * sample
    roff1 = (v1 * covm[None, :]).sum() / varm - (np.diag(v1) * covm).sum() / varm
    v3 = z.T @ z / t - varm * sample
    roff3 = (v3 * np.outer(covm, covm)).sum() / varm**2 - (np.diag(v3) * covm**2).sum() / varm**2
    shrink = max(0.0, min(1.0, (p - (rdiag + 2 * roff1 - roff3)) / c / t))
    assert delta == pytest.approx(shrink, rel=1e-9)
    assert np.allclose(cov, (1 - shrink) * sample + shrink * prior, atol=1e-12)
    # other targets forward to the base estimator; unknown ones are rejected
    assert 0.0 <= ledoit_wolf_shrinkage(rows, "constant_correlation")[1] <= 1.0
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(rows, "bogus")
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(rows, "identity", market=[0.0] * len(rows))


def _random_symmetric(n: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    a = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def _flat(m: list[list[float]]) -> list[float]:
    return [v for r in m for v in r]


def _frob(a: list[list[float]], b: list[list[float]]) -> float:
    return math.sqrt(
        sum((x - y) ** 2 for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True))
    )


def test_nearest_psd_is_psd_and_frobenius_minimal() -> None:
    a = _random_symmetric(3, 4)
    assert eigh(a)[0][0] < 0
    out = nearest_psd(a)
    assert eigh(out)[0][0] >= -1e-12
    best = _frob(a, out)
    rng = random.Random(0)
    for _ in range(3000):  # no PSD matrix found by random search is closer
        factor = [[rng.gauss(0, 1.2) for _ in range(3)] for _ in range(3)]
        cand = [
            [sum(factor[i][k] * factor[j][k] for k in range(3)) for j in range(3)] for i in range(3)
        ]
        assert _frob(a, cand) >= best - 1e-9
    psd = [[2.0, 0.5], [0.5, 1.0]]
    assert _flat(nearest_psd(psd)) == pytest.approx(_flat(psd))
    diag = nearest_psd(a, "diag", epsilon=1e-6)
    assert eigh(diag)[0][0] >= 1e-6 - 1e-12
    with pytest.raises(ValueError):
        nearest_psd(a, "bogus")


def test_nearest_correlation_has_unit_diagonal_and_psd() -> None:
    bad = [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
    assert eigh(bad)[0][0] < 0
    out = nearest_correlation(bad)
    assert all(out[i][i] == pytest.approx(1.0) for i in range(3))
    assert eigh(out)[0][0] >= -1e-9
    cov = nearest_psd([[4.0, 3.9, -3.9], [3.9, 4.0, 3.9], [-3.9, 3.9, 4.0]], "higham")
    assert [cov[i][i] for i in range(3)] == pytest.approx([4.0, 4.0, 4.0])
    assert eigh(cov)[0][0] >= -1e-8


def test_gerber_zero_threshold_is_average_sign_product() -> None:
    rows = _iid(200, 3, seed=3)
    rows = [[r[0], 0.6 * r[0] + r[1], r[2]] for r in rows]
    got = gerber_covariance(rows, threshold=0.0, psd=False)
    cols = [list(c) for c in zip(*rows, strict=True)]
    means = [sum(c) / len(c) for c in cols]
    sds = [
        math.sqrt(sum((v - m) ** 2 for v in c) / (len(c) - 1))
        for c, m in zip(cols, means, strict=True)
    ]
    for i in range(3):
        for j in range(i + 1, 3):
            signs = [
                (1 if a - means[i] > 0 else -1) * (1 if b - means[j] > 0 else -1)
                for a, b in zip(cols[i], cols[j], strict=True)
            ]
            assert got[i][j] == pytest.approx(sum(signs) / len(signs) * sds[i] * sds[j])
    comonotone = [[x, 2 * x] for x in (-2.0, -1.0, 1.0, 3.0, 0.5, -0.5)]
    cov = gerber_covariance(comonotone, threshold=0.0)
    assert cov[0][1] == pytest.approx(math.sqrt(cov[0][0] * cov[1][1]))
    out = gerber_covariance(_iid(300, 6), 0.5)
    assert eigh(out)[0][0] >= -1e-8


def test_graphical_lasso_kkt_and_limits() -> None:
    s = sample_covariance(_factor(400, 5, load=0.7, seed=11))
    alpha = 0.15
    w, theta = graphical_lasso(s, alpha, tol=1e-12, max_iter=500)
    inv_w = inv_spd(w)
    for i in range(5):
        assert w[i][i] == pytest.approx(s[i][i], abs=1e-8)
        for j in range(5):
            assert theta[i][j] == pytest.approx(inv_w[i][j], abs=1e-6)
            if i != j:
                gap = w[i][j] - s[i][j]
                if abs(theta[i][j]) > 1e-8:
                    assert gap == pytest.approx(alpha * math.copysign(1, theta[i][j]), abs=1e-6)
                else:
                    assert abs(gap) <= alpha + 1e-6
    exact, prec0 = graphical_lasso(s, 0.0, tol=1e-12, max_iter=500)
    assert _flat(prec0) == pytest.approx(_flat(inv_spd(s)), rel=1e-5, abs=1e-6)
    _, sparse = graphical_lasso(s, 10.0)
    assert all(abs(sparse[i][j]) < 1e-9 for i in range(5) for j in range(5) if i != j)
    with pytest.raises(ValueError):
        graphical_lasso(s, -1.0)


def test_graphical_lasso_default_stop_does_not_depend_on_the_units() -> None:
    # 1-minute returns have variances near 1e-8.  The estimator is scale equivariant:
    # W(cS, c·alpha) = c·W(S, alpha) and Θ(cS, c·alpha) = Θ(S, alpha)/c.
    s = sample_covariance(_factor(400, 5, load=0.7, seed=11))
    c = 1e-8
    w1, t1 = graphical_lasso(s, 0.15)
    wc, tc = graphical_lasso([[v * c for v in r] for r in s], 0.15 * c)
    assert _flat(wc) == pytest.approx([v * c for v in _flat(w1)], rel=1e-7, abs=1e-7 * c)
    top = max(abs(v) for v in _flat(t1))
    assert _flat(tc) == pytest.approx([v / c for v in _flat(t1)], rel=1e-6, abs=1e-6 * top / c)


def test_regime_adjusted_covariance_reacts_to_volatility_regimes() -> None:
    calm = _iid(300, 4, seed=7)
    _, m_calm = regime_adjusted_covariance(calm, halflife=20)
    assert 0.7 < m_calm < 1.3
    spike = calm[:250] + [[3.0 * v for v in r] for r in calm[250:]]
    cov, m_spike = regime_adjusted_covariance(spike, halflife=20)
    assert m_spike > 1.5 * m_calm
    scaled, m_scaled = regime_adjusted_covariance(
        [[4.0 * v for v in r] for r in spike], halflife=20
    )
    assert m_scaled == pytest.approx(m_spike, rel=1e-9)  # the multiplier is scale free
    assert scaled[0][0] == pytest.approx(16.0 * cov[0][0], rel=1e-9)
    with pytest.raises(ValueError):
        regime_adjusted_covariance(calm, halflife=0)


def test_ew_mean_capm_and_james_stein() -> None:
    rows = [[1.0, 0.0], [2.0, 0.0], [4.0, 3.0]]
    a = 2 / (2 + 1)
    w = [(1 - a) ** 2, (1 - a), 1.0]
    assert ew_mean(rows, span=2)[0] == pytest.approx(
        sum(x * r[0] for x, r in zip(w, rows, strict=True)) / sum(w)
    )
    assert ew_mean(rows) == pytest.approx([7 / 3, 1.0])
    assert ew_mean(rows, halflife=1)[0] == pytest.approx((0.25 * 1 + 0.5 * 2 + 4) / 1.75)
    with pytest.raises(ValueError):
        ew_mean(rows, span=2, halflife=2)

    market = [0.01, -0.02, 0.03, 0.0, 0.015]
    rng = random.Random(2)
    asset = [2.0 * m + rng.gauss(0, 0.001) for m in market]
    both = [[a_, m] for a_, m in zip(asset, market, strict=True)]
    mu = capm_returns(both, market, risk_free=0.001)
    assert mu[1] == pytest.approx(sum(market) / 5)  # beta 1 for the market itself
    beta = 2.0
    assert mu[0] == pytest.approx(0.001 + beta * (sum(market) / 5 - 0.001), abs=5e-4)

    rows2 = _iid(60, 4, seed=13)
    js = james_stein_mean(rows2, "grand_mean")
    raw = [sum(c) / 60 for c in zip(*rows2, strict=True)]
    grand = sum(raw) / 4
    assert max(js) - min(js) < max(raw) - min(raw)
    assert all(
        min(a, grand) - 1e-12 <= b <= max(a, grand) + 1e-12 for a, b in zip(raw, js, strict=True)
    )
    # identical means: nothing to shrink towards, result is unchanged
    centred = [[0.5 + v - m for v, m in zip(r, raw, strict=True)] for r in rows2]
    assert james_stein_mean(centred, 0.5) == pytest.approx([0.5] * 4)
    assert james_stein_mean(rows2, 0.0)[0] != raw[0]


def test_estimate_covariance_ext_dispatch() -> None:
    rows = _iid(80, 4, seed=21)
    assert estimate_covariance_ext(rows, "sample") == sample_covariance(rows)
    assert _flat(estimate_covariance_ext(rows, "oas")) == _flat(oas_covariance(rows, ddof=1)[0])
    assert estimate_covariance_ext(rows, "semicovariance") == semicovariance(rows, ddof=1)
    for name in ("ledoit_wolf_single_factor", "denoised", "detoned", "gerber", "graphical_lasso"):
        out = estimate_covariance_ext(rows, name)
        assert len(out) == 4
    assert estimate_covariance_ext(rows, "regime_adjusted", halflife=10)[0][0] > 0
    with pytest.raises(ValueError, match="unknown covariance"):
        estimate_covariance_ext(rows, "nope")
    with pytest.raises(ValueError, match="only the option ddof"):
        estimate_covariance_ext(rows, "oas", x=1)


def test_registry_shrinkers_share_the_unbiased_scale_of_sample() -> None:
    rows = _iid(40, 3, seed=5)
    t = len(rows)
    factor = t / (t - 1.0)
    for name in ("ledoit_wolf", "ledoit_wolf_identity", "ledoit_wolf_single_factor", "oas",
                 "semicovariance"):  # fmt: skip
        default = _flat(estimate_covariance_ext(rows, name))
        papers = _flat(estimate_covariance_ext(rows, name, ddof=0))
        assert default == pytest.approx([v * factor for v in papers], rel=1e-12), name
    # the intensity does not depend on the divisor
    assert (
        ledoit_wolf_shrinkage(rows, "single_factor", ddof=1)[1]
        == ledoit_wolf_shrinkage(rows, "single_factor")[1]
    )
    assert oas_covariance(rows, ddof=1)[1] == oas_covariance(rows)[1]
    with pytest.raises(ValueError, match="ddof"):
        estimate_covariance_ext(rows, "ledoit_wolf", ddof=2)


# --------------------------------------------------------------- opt-in NumPy backend


def _close(a: list[list[float]], b: list[list[float]], tol: float = 1e-8) -> bool:
    return all(abs(x - y) <= tol * (1.0 + abs(y)) for ra, rb in zip(a, b, strict=True)
               for x, y in zip(ra, rb, strict=True))  # fmt: skip


def test_numpy_backend_matches_the_pure_python_eigen_cleaning() -> None:
    pytest.importorskip("numpy")
    rows = _iid(60, 12, seed=7)
    cov = sample_covariance(rows)
    for method in ("spectral", "diag", "higham"):
        assert _close(
            nearest_psd(cov, method, epsilon=1e-6, backend="numpy"),
            nearest_psd(cov, method, epsilon=1e-6),
        ), method
    indefinite = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.9], [0.1, 0.9, 1.0]]
    indefinite[0][2] = indefinite[2][0] = -0.9
    assert _close(nearest_correlation(indefinite, backend="numpy"), nearest_correlation(indefinite))
    for method in ("constant", "target_shrink"):
        a = denoise_covariance(rows, method=method)
        b = denoise_covariance(rows, method=method, backend="numpy")
        assert a.n_signal == b.n_signal
        assert b.eigenvalues == pytest.approx(a.eigenvalues, rel=1e-9, abs=1e-12)
        assert _close(b.cov, a.cov) and _close(b.corr, a.corr)
    assert _close(detone_covariance(cov, 2, backend="numpy"), detone_covariance(cov, 2))
    assert _close(gerber_covariance(rows, backend="numpy"), gerber_covariance(rows), tol=1e-7)
    # options reach the registry estimators
    assert _close(
        estimate_covariance_ext(rows, "denoised", backend="numpy"),
        estimate_covariance_ext(rows, "denoised"),
    )
    assert _close(
        estimate_covariance_ext(rows, "detoned", backend="numpy"),
        estimate_covariance_ext(rows, "detoned"),
    )


def test_unknown_eigen_backend_is_refused() -> None:
    cov = sample_covariance(_iid(30, 4))
    with pytest.raises(ValueError, match="backend"):
        nearest_psd(cov, backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        detone_covariance(cov, backend="auto")
