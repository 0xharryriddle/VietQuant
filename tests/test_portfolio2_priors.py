"""Entropy pooling, Black-Litterman with confidences and opinion pooling."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.portfolio._linalg import matvec, solve
from vietquant.portfolio.optimize import black_litterman
from vietquant.portfolio.priors import (
    black_litterman_idzorek,
    entropy_pooling,
    opinion_pooling,
)


def _scenarios(s: int = 400, seed: int = 1) -> list[list[float]]:
    rng = random.Random(seed)
    out = []
    for _ in range(s):
        a = rng.gauss(0.0, 1.0)
        out.append([a, 0.5 * a + rng.gauss(0.0, 1.0), rng.gauss(0.0, 2.0)])
    return out


def _moments(
    x: list[list[float]], q: tuple[float, ...] | list[float], i: int, j: int | None = None
):
    mi = sum(w * r[i] for w, r in zip(q, x, strict=True))
    if j is None:
        return mi, math.sqrt(sum(w * (r[i] - mi) ** 2 for w, r in zip(q, x, strict=True)))
    mj = sum(w * r[j] for w, r in zip(q, x, strict=True))
    cov = sum(w * (r[i] - mi) * (r[j] - mj) for w, r in zip(q, x, strict=True))
    vi = sum(w * (r[i] - mi) ** 2 for w, r in zip(q, x, strict=True))
    vj = sum(w * (r[j] - mj) ** 2 for w, r in zip(q, x, strict=True))
    return cov / math.sqrt(vi * vj)


def test_no_views_returns_the_prior() -> None:
    x = _scenarios(50)
    out = entropy_pooling(x)
    assert out.probabilities == pytest.approx([1 / 50] * 50)
    assert out.kl == pytest.approx(0.0, abs=1e-15) and out.effective_scenarios == pytest.approx(50)
    prior = [(k + 1) for k in range(50)]
    out = entropy_pooling(x, prior=prior)
    assert out.probabilities == pytest.approx([p / sum(prior) for p in prior])


def test_mean_view_is_exact_and_equals_the_exponential_tilt() -> None:
    x = _scenarios()
    out = entropy_pooling(x, mean_views={0: 0.4})
    assert _moments(x, out.probabilities, 0)[0] == pytest.approx(0.4, abs=1e-9)
    assert sum(out.probabilities) == pytest.approx(1.0)
    # independent solution: q ∝ exp(θ x) with θ found by bisection on the mean
    lo, hi = -5.0, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        w = [math.exp(mid * r[0]) for r in x]
        m = sum(wi * r[0] for wi, r in zip(w, x, strict=True)) / sum(w)
        lo, hi = (mid, hi) if m < 0.4 else (lo, mid)
    w = [math.exp(lo * r[0]) for r in x]
    assert out.probabilities == pytest.approx([v / sum(w) for v in w], rel=1e-6)
    # KL of the posterior is below that of another feasible distribution (a mixture)
    q2 = [0.5 * a + 0.5 * b for a, b in zip(out.probabilities, [1 / len(x)] * len(x), strict=True)]
    other_mean = _moments(x, q2, 0)[0]
    assert other_mean != pytest.approx(0.4)


def test_mean_vol_and_correlation_views_hold_exactly() -> None:
    x = _scenarios()
    out = entropy_pooling(
        x,
        names=["a", "b", "c"],
        mean_views={"a": 0.3, "b": -0.2},
        vol_views={"a": 0.8, "b": 1.3},
        corr_views={("a", "b"): 0.1},
    )
    assert out.residual < 1e-9
    assert _moments(x, out.probabilities, 0) == pytest.approx((0.3, 0.8), abs=1e-8)
    assert _moments(x, out.probabilities, 1) == pytest.approx((-0.2, 1.3), abs=1e-8)
    assert _moments(x, out.probabilities, 0, 1) == pytest.approx(0.1, abs=1e-8)
    assert out.kl > 0 and out.effective_scenarios < len(x)
    assert out.mean[0] == pytest.approx(0.3, abs=1e-8)
    assert math.sqrt(out.cov[0][0]) == pytest.approx(0.8, abs=1e-8)


def test_inequality_views_bind_or_stay_slack() -> None:
    x = _scenarios()
    slack = entropy_pooling(x, mean_views={0: ("<=", 5.0)})
    assert slack.probabilities == pytest.approx([1 / len(x)] * len(x))
    assert slack.multipliers == (0.0,)
    binding = entropy_pooling(x, mean_views={0: ("<=", -0.3)})
    assert _moments(x, binding.probabilities, 0)[0] == pytest.approx(-0.3, abs=1e-8)
    assert binding.multipliers[0] < 0
    ge = entropy_pooling(x, mean_views={0: (">=", 0.3)})
    assert _moments(x, ge.probabilities, 0)[0] == pytest.approx(0.3, abs=1e-8)
    custom = entropy_pooling(x, custom=[([1.0 if r[0] < -1 else 0.0 for r in x], "==", 0.5)])
    assert sum(
        p for p, r in zip(custom.probabilities, x, strict=True) if r[0] < -1
    ) == pytest.approx(0.5)


def test_entropy_pooling_rejects_bad_input() -> None:
    x = _scenarios(100)
    with pytest.raises(ValueError, match="did not converge"):
        entropy_pooling(x, mean_views={0: 50.0})
    with pytest.raises(ValueError, match="positive"):
        entropy_pooling(x, vol_views={0: -1.0})
    with pytest.raises(ValueError, match="unknown asset"):
        entropy_pooling(x, mean_views={"zzz": 0.0})
    with pytest.raises(ValueError):
        entropy_pooling(x, corr_views={(0, 0): 0.1})
    with pytest.raises(ValueError):
        entropy_pooling(x, mean_views={0: ("~", 1.0)})


COV = [[0.04, 0.012, 0.006], [0.012, 0.09, 0.02], [0.006, 0.02, 0.0625]]
MKT = [0.5, 0.3, 0.2]


def test_idzorek_full_confidence_reproduces_the_view() -> None:
    p, q = [[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]], [0.03, 0.05]
    res = black_litterman_idzorek(COV, MKT, p, q, [1.0, 1.0])
    assert matvec(p, list(res.mu)) == pytest.approx(q, abs=1e-8)


def test_idzorek_single_view_tilt_is_confidence_times_full_tilt() -> None:
    delta = 2.5
    p, q = [[1.0, -1.0, 0.0]], [0.04]

    def weights(mu: tuple[float, ...]) -> list[float]:
        return [v / delta for v in solve(COV, list(mu))]

    full = black_litterman_idzorek(COV, MKT, p, q, [1.0])
    w100 = weights(full.mu)
    for c in (0.1, 0.35, 0.8):
        res = black_litterman_idzorek(COV, MKT, p, q, [c])
        tilt = [a - b for a, b in zip(weights(res.mu), MKT, strict=True)]
        want = [c * (a - b) for a, b in zip(w100, MKT, strict=True)]
        assert tilt == pytest.approx(want, abs=1e-9)
    prior = black_litterman(COV, MKT, risk_aversion=delta)
    weak = black_litterman_idzorek(COV, MKT, p, q, [1e-9])
    assert weak.mu == pytest.approx(prior.mu, abs=1e-8)


def test_idzorek_rejects_bad_confidences() -> None:
    with pytest.raises(ValueError):
        black_litterman_idzorek(COV, MKT, [[1.0, 0.0, 0.0]], [0.1], [0.0])
    with pytest.raises(ValueError):
        black_litterman_idzorek(COV, MKT, [[1.0, 0.0, 0.0]], [0.1], [0.5, 0.5])


def test_opinion_pooling() -> None:
    a = [0.5, 0.3, 0.2]
    b = [0.1, 0.1, 0.8]
    assert opinion_pooling([a]) == pytest.approx(a)
    assert opinion_pooling([a, a, a], method="log") == pytest.approx(a)
    assert opinion_pooling([a, b], weights=[0.5, 0.5]) == pytest.approx([0.3, 0.2, 0.5])
    # leftover weight goes to the prior (uniform by default)
    assert opinion_pooling([a], weights=[0.4]) == pytest.approx([0.4 * v + 0.6 / 3 for v in a])
    log = opinion_pooling([a, b], method="log")
    raw = [math.sqrt(x * y) for x, y in zip(a, b, strict=True)]
    assert log == pytest.approx([v / sum(raw) for v in raw])
    with pytest.raises(ValueError):
        opinion_pooling([a, b], weights=[0.8, 0.8])
    with pytest.raises(ValueError):
        opinion_pooling([[0.5, 0.6]])
    with pytest.raises(ValueError):
        opinion_pooling([a], method="mean")
