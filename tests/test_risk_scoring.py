"""Pinball and FZ0 scores: hand values, minimisers, homogeneity and the DM comparison."""

import math
import random

import pytest

from vietquant.numerics import normal_ppf
from vietquant.risk.scoring import (
    compare_forecasts,
    fz0_loss,
    mean_fz0_loss,
    mean_pinball_loss,
    pinball_loss,
)
from vietquant.stats.forecast import dm_test

LEVEL = 0.95
Z = normal_ppf(LEVEL)
ES_Z = math.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi) / (1.0 - LEVEL)  # normal ES multiple


def _sample(n, seed):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def test_pinball_loss_hand_values():
    # alpha = 0.1, quantile forecast v = -var = -2.
    # y = -3 (violation): (1 - alpha) (v - y) = 0.9 * 1 = 0.9
    # y = 1: alpha (y - v) = 0.1 * 3 = 0.3;  y = -2 (on the quantile): 0
    losses = pinball_loss([-3.0, 1.0, -2.0, 5.0], [2.0, 2.0, 2.0, None], 0.9)
    assert losses == pytest.approx([0.9, 0.3, 0.0], abs=1e-15)
    assert mean_pinball_loss([-3.0, 1.0, -2.0], [2.0, 2.0, 2.0], 0.9) == pytest.approx(
        0.4, abs=1e-15
    )


def test_fz0_loss_hand_values():
    # Patton, Ziegel and Chen (2019), FZ0 loss, with v = -var, e = -es, alpha = 0.1:
    # L = -1{y <= v} (v - y) / (alpha e) + v / e + ln(-e) - 1
    # y = -3, v = -2, e = -2.5: 1 / (0.1 * 2.5) + 0.8 + ln 2.5 - 1 = 3.8 + ln 2.5
    # y = 1: 0.8 + ln 2.5 - 1
    losses = fz0_loss([-3.0, 1.0], [2.0, 2.0], [2.5, 2.5], 0.9)
    assert losses[0] == pytest.approx(3.8 + math.log(2.5), abs=1e-12)
    assert losses[1] == pytest.approx(-0.2 + math.log(2.5), abs=1e-12)
    assert mean_fz0_loss([-3.0, 1.0], [2.0, 2.0], [2.5, 2.5], 0.9) == pytest.approx(
        1.8 + math.log(2.5), abs=1e-12
    )


def test_scores_are_minimised_at_the_true_quantile_and_es():
    # population experiment: 60,000 standard normal returns, constant forecasts on a grid of
    # multiples of the true 95% VaR (1.645) and ES (2.063).  The true pair must score best.
    y = _sample(60_000, 17)
    n = len(y)
    grid = (0.7, 0.85, 1.0, 1.15, 1.3)
    pin = {k: mean_pinball_loss(y, [k * Z] * n, LEVEL) for k in grid}
    assert min(pin, key=pin.get) == 1.0
    fz = {
        (kv, ke): mean_fz0_loss(y, [kv * Z] * n, [ke * ES_Z] * n, LEVEL)
        for kv in grid
        for ke in grid
        if ke * ES_Z >= kv * Z
    }
    assert min(fz, key=fz.get) == (1.0, 1.0)
    # the expected pinball loss at the true normal quantile is phi(z), by direct integration:
    # E[(1{y<v} - alpha)(v - y)] = phi(z); standard error about 0.33 / sqrt(60000) = 0.0014
    phi = math.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi)
    assert pin[1.0] == pytest.approx(phi, abs=0.005)


def test_sample_minimisers_are_the_empirical_quantile_and_tail_mean():
    y = _sample(2000, 3)
    n = len(y)
    alpha = 1.0 - LEVEL
    # exact property: a sample alpha-quantile minimises the average pinball loss
    q = sorted(y)[int(alpha * n) - 1]  # 100th smallest of 2000
    best = mean_pinball_loss(y, [-q] * n, LEVEL)
    for shift in (-0.3, -0.05, -0.01, 0.01, 0.05, 0.3):
        assert mean_pinball_loss(y, [-q + shift] * n, LEVEL) >= best
    # for a fixed VaR, dL/d(es) = 0 at es = var + mean(shortfall) / alpha (first-order condition
    # of FZ0); the average loss is larger on both sides
    var = -q
    shortfall = sum(max(-var - r, 0.0) for r in y) / n
    es_star = var + shortfall / alpha
    at = mean_fz0_loss(y, [var] * n, [es_star] * n, LEVEL)
    assert mean_fz0_loss(y, [var] * n, [1.02 * es_star] * n, LEVEL) > at
    assert mean_fz0_loss(y, [var] * n, [0.98 * es_star] * n, LEVEL) > at


def test_fz0_differences_are_homogeneous_of_degree_zero():
    # Patton, Ziegel and Chen (2019): scaling returns and forecasts by c > 0
    # leaves FZ0 loss differences unchanged (each loss shifts by ln c)
    y = _sample(300, 9)
    n = len(y)
    a = (
        mean_fz0_loss(y, [Z] * n, [ES_Z] * n, LEVEL),
        mean_fz0_loss(y, [2.0] * n, [2.6] * n, LEVEL),
    )
    c = 250.0
    yc = [c * r for r in y]
    b = (
        mean_fz0_loss(yc, [c * Z] * n, [c * ES_Z] * n, LEVEL),
        mean_fz0_loss(yc, [c * 2.0] * n, [c * 2.6] * n, LEVEL),
    )
    assert b[0] - b[1] == pytest.approx(a[0] - a[1], abs=1e-10)
    assert b[0] - a[0] == pytest.approx(math.log(c), abs=1e-10)
    # the pinball loss is homogeneous of degree one
    assert mean_pinball_loss(yc, [c * Z] * n, LEVEL) == pytest.approx(
        c * mean_pinball_loss(y, [Z] * n, LEVEL), rel=1e-12
    )


def test_compare_forecasts_uses_the_existing_dm_test():
    rng = random.Random(23)
    n = 1500
    sigma = [1.0 + 0.6 * math.sin(i / 20.0) for i in range(n)]
    y = [s * rng.gauss(0.0, 1.0) for s in sigma]
    good_var = [Z * s for s in sigma]
    good_es = [ES_Z * s for s in sigma]
    flat_var = [Z * 1.1] * n  # ignores the volatility cycle
    flat_es = [ES_Z * 1.1] * n
    res = compare_forecasts(y, good_var, flat_var, LEVEL)
    assert res.loss == "pinball" and res.n == n
    assert res.mean_a == pytest.approx(mean_pinball_loss(y, good_var, LEVEL), abs=1e-15)
    assert res.mean_b == pytest.approx(mean_pinball_loss(y, flat_var, LEVEL), abs=1e-15)
    diff = [
        a - b
        for a, b in zip(
            pinball_loss(y, good_var, LEVEL), pinball_loss(y, flat_var, LEVEL), strict=True
        )
    ]
    assert res.dm == dm_test(diff, 1, "pinball")
    assert res.dm.mean_diff == pytest.approx(res.mean_a - res.mean_b, abs=1e-12)
    # the volatility-aware forecast scores better, and significantly so
    assert res.mean_a < res.mean_b and res.dm.statistic < 0.0 and res.dm.pvalue < 0.01
    # swapping the forecasts flips the sign and keeps the p-value
    swapped = compare_forecasts(y, flat_var, good_var, LEVEL)
    assert swapped.dm.statistic == pytest.approx(-res.dm.statistic, rel=1e-12)
    assert swapped.dm.pvalue == pytest.approx(res.dm.pvalue, rel=1e-9)
    joint = compare_forecasts(y, good_var, flat_var, LEVEL, es_a=good_es, es_b=flat_es, horizon=2)
    assert joint.loss == "fz0" and joint.dm.horizon == 2 and joint.dm.loss == "fz0"
    assert joint.mean_a == pytest.approx(mean_fz0_loss(y, good_var, good_es, LEVEL), abs=1e-13)
    assert joint.mean_a < joint.mean_b and joint.dm.pvalue < 0.01
    # periods where any series is None are dropped for both forecasts
    holes = list(flat_var)
    holes[:100] = [None] * 100
    assert compare_forecasts(y, good_var, holes, LEVEL).n == n - 100


def test_scoring_validation():
    y, var, es = [0.01, -0.03, 0.0, -0.01], [0.02] * 4, [0.03] * 4
    with pytest.raises(ValueError, match="var must be positive"):
        pinball_loss(y, [0.02, -0.02, 0.02, 0.02], 0.99)
    with pytest.raises(ValueError, match="es must be positive"):
        fz0_loss(y, var, [0.03, 0.0, 0.03, 0.03], 0.99)
    with pytest.raises(ValueError, match="es >= var"):
        fz0_loss(y, var, [0.01] * 4, 0.99)
    with pytest.raises(ValueError, match="equal length"):
        mean_pinball_loss(y, var[:3], 0.99)
    with pytest.raises(ValueError, match="equal length"):
        mean_fz0_loss(y, var, es[:3], 0.99)
    for level in (0.5, 0.01, 1.0):
        with pytest.raises(ValueError, match="level must be"):
            pinball_loss(y, var, level)
        with pytest.raises(ValueError, match="level must be"):
            fz0_loss(y, var, es, level)
        with pytest.raises(ValueError, match="level must be"):
            compare_forecasts(y, var, [0.025] * 4, level)
    with pytest.raises(ValueError, match="both es_a and es_b"):
        compare_forecasts(y, var, [0.025] * 4, 0.99, es_a=es)
    with pytest.raises(ValueError, match="es_b must be at least"):
        compare_forecasts(y, var, [0.025] * 4, 0.99, es_a=es, es_b=[0.02] * 4)
    with pytest.raises(ValueError, match="horizon must be"):
        compare_forecasts(y, var, [0.025] * 4, 0.99, horizon=0)
    with pytest.raises(ValueError, match="at least 3 scored periods"):
        compare_forecasts(y[:2], var[:2], [0.025] * 2, 0.99)
    with pytest.raises(ValueError, match="zero variance"):
        compare_forecasts(y, var, var, 0.99)
