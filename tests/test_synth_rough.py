"""Rough Bergomi simulation and the Gatheral–Jaisson–Rosenbaum roughness estimator."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.synth import rough_bergomi_paths, roughness_exponent


def test_log_variance_has_the_rough_bergomi_moments() -> None:
    eta, hurst, xi = 1.5, 0.1, 0.04
    _, variances = rough_bergomi_paths(
        50, 3000, random.Random(1), dt=1 / 50, hurst=hurst, eta=eta, xi0=xi
    )
    logs = [math.log(v[-1] / xi) for v in variances]  # t = 1
    mean = sum(logs) / len(logs)
    var = sum((x - mean) ** 2 for x in logs) / (len(logs) - 1)
    assert mean == pytest.approx(-0.5 * eta**2, abs=0.1)
    assert var == pytest.approx(eta**2, rel=0.1)
    assert all(v[0] == xi for v in variances)


def test_prices_are_martingales_and_reproducible() -> None:
    prices, _ = rough_bergomi_paths(30, 2000, random.Random(2), dt=1 / 252, s0=100.0)
    terminal = [p[-1] for p in prices]
    mean = sum(terminal) / len(terminal)
    sd = math.sqrt(sum((x - mean) ** 2 for x in terminal) / (len(terminal) - 1))
    assert abs(mean - 100.0) < 3 * sd / math.sqrt(len(terminal))
    again, _ = rough_bergomi_paths(30, 2000, random.Random(2), dt=1 / 252, s0=100.0)
    assert again == prices


def test_negative_rho_makes_returns_and_variance_moves_anticorrelated() -> None:
    prices, variances = rough_bergomi_paths(200, 20, random.Random(3), rho=-0.9)
    pairs = [
        (math.log(p[i + 1] / p[i]), math.log(v[i + 1] / v[i]))
        for p, v in zip(prices, variances, strict=True)
        for i in range(1, 199)
    ]
    mx = sum(a for a, _ in pairs) / len(pairs)
    my = sum(b for _, b in pairs) / len(pairs)
    cov = sum((a - mx) * (b - my) for a, b in pairs)
    assert cov < 0


def test_roughness_exponent_recovers_brownian_and_rough_paths() -> None:
    rng = random.Random(4)
    walk, x = [], 0.0
    for _ in range(5000):
        x += rng.gauss(0.0, 1.0)
        walk.append(x)
    assert roughness_exponent(walk).hurst == pytest.approx(0.5, abs=0.05)
    _, variances = rough_bergomi_paths(3000, 1, random.Random(5), hurst=0.1)
    rough = roughness_exponent([0.5 * math.log(v) for v in variances[0]])
    assert rough.hurst < 0.25
    assert rough.table.columns == ("q", "zeta", "r2")


def test_input_validation() -> None:
    with pytest.raises(ValueError, match="hurst"):
        rough_bergomi_paths(10, 1, random.Random(0), hurst=0.5)
    with pytest.raises(ValueError, match="xi0"):
        rough_bergomi_paths(10, 1, random.Random(0), xi0=[0.04, 0.04])
    with pytest.raises(ValueError, match="too short"):
        roughness_exponent([0.0, 1.0, 0.5])
