"""CNN-transformer statistical arbitrage allocator (Guijarro-Ordonez, Pelger and Zanotti)."""

from __future__ import annotations

import random

import pytest

pytest.importorskip("torch")

from vietquant.rl.deep_statarb import deep_statarb  # noqa: E402
from vietquant.synth.models import factor_residual_returns  # noqa: E402

OPTIONS = {"train_end": 150, "window": 40, "lookback": 15, "epochs": 40, "lr": 3e-3, "seed": 1}


def market(seed: int = 3, steps: int = 220) -> list[list[float]]:
    return factor_residual_returns(6, steps, random.Random(seed), kappa=0.2)


def test_training_improves_the_net_sharpe_and_weights_are_normalised() -> None:
    result = deep_statarb(market(), **OPTIONS)
    assert result.loss[-1] < result.loss[0]
    assert result.summary["train"]["sharpe_net"] > 0
    perf = result.performance
    assert set(perf["sample"]) == {"train", "test"}
    assert perf["t"][0] >= 40 - 1 + 15 - 1  # a full PCA window, then a full lookback
    by_bar: dict[int, float] = {}
    for t, w in zip(result.weights["t"], result.weights["weight"], strict=True):
        by_bar[t] = by_bar.get(t, 0.0) + abs(w)
    assert all(v == pytest.approx(1.0, abs=1e-9) for v in by_bar.values())
    assert result.summary["benchmark_test"]["periods"] == result.summary["test"]["periods"]
    assert all(
        n == pytest.approx(g - c)
        for g, c, n in zip(perf["gross"], perf["cost"], perf["net"], strict=True)
    )


def test_is_deterministic_and_causal() -> None:
    base = market()
    first = deep_statarb(base, **OPTIONS)
    assert deep_statarb(base, **OPTIONS).weights.to_dict() == first.weights.to_dict()
    changed = [list(r) for r in base]
    for t in range(180, len(changed)):
        changed[t] = [-v for v in changed[t]]
    other = deep_statarb(changed, **OPTIONS)
    assert other.loss == first.loss  # training bars end before bar 150

    def before(result, cut: int) -> list[tuple[int, int, float]]:  # noqa: ANN001
        w = result.weights
        return [r for r in zip(w["t"], w["asset"], w["weight"], strict=True) if r[0] < cut]

    assert before(other, 180) == before(first, 180)
    assert before(other, len(base)) != before(first, len(base))


def test_validates_its_input() -> None:
    with pytest.raises(ValueError, match="divisible"):
        deep_statarb(market(), **{**OPTIONS, "filters": 6})
    with pytest.raises(ValueError, match="10 tradable bars"):
        deep_statarb(market(), **{**OPTIONS, "train_end": 55})
    with pytest.raises(ValueError, match="lookback"):
        deep_statarb(market(), **{**OPTIONS, "lookback": 3})
