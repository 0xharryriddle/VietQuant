"""Cost-aware learned portfolio policy (Jensen, Kelly, Malamud and Pedersen, RFS 2026)."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.portfolio import learn_portfolio
from vietquant.portfolio.learned import _build, _moments, _z_path
from vietquant.tables import Table

START = datetime(2020, 1, 1, tzinfo=UTC)
TRAIN_END = START + timedelta(days=250)


def panel(seed: int = 1, periods: int = 400, assets: int = 30) -> Table:
    """``fast`` predicts strongly but is redrawn each period; ``slow`` is persistent and weaker."""
    rng = random.Random(seed)
    slow = [rng.gauss(0, 1) for _ in range(assets)]
    cols: dict[str, list[object]] = {
        "symbol": [],
        "ts": [],
        "fast": [],
        "slow": [],
        "fwd_ret_1": [],
    }
    for t in range(periods):
        slow = [0.97 * s + math.sqrt(1 - 0.97**2) * rng.gauss(0, 1) for s in slow]
        fast = [rng.gauss(0, 1) for _ in range(assets)]
        for i in range(assets):
            cols["symbol"].append(f"S{i:02d}")
            cols["ts"].append(START + timedelta(days=t))
            cols["fast"].append(fast[i])
            cols["slow"].append(slow[i])
            cols["fwd_ret_1"].append(0.004 * fast[i] + 0.002 * slow[i] + rng.gauss(0, 0.02))
    return Table(cols)


def test_costs_shift_weight_to_the_persistent_signal_and_beat_the_cost_blind_policy() -> None:
    data = panel()
    costly = learn_portfolio(data, ["fast", "slow"], train_end=TRAIN_END, cost=0.5, risk_aversion=5)
    free = learn_portfolio(data, ["fast", "slow"], train_end=TRAIN_END, cost=0.0, risk_aversion=5)
    ratio_costly = costly.beta["slow"] / costly.beta["fast"]
    ratio_free = free.beta["slow"] / free.beta["fast"]
    assert ratio_costly > 3 * ratio_free
    assert costly.speed < 1.0
    test, blind = costly.summary["test"], costly.summary["cost_blind_test"]
    assert test["mean_utility"] > blind["mean_utility"]
    assert test["mean_turnover"] < blind["mean_turnover"]
    importance = dict(
        zip(costly.importance["signal"], costly.importance["utility_loss"], strict=True)
    )
    assert importance["slow"] > importance["fast"]
    assert set(costly.performance["sample"]) == {"train", "test"}


def test_beta_maximises_the_training_objective() -> None:
    data = panel(seed=2, periods=200, assets=12)
    end = START + timedelta(days=150)
    fit = learn_portfolio(
        data, ["fast", "slow"], train_end=end, cost=0.2, speeds=(0.5,), ridges=(1e-4,)
    )
    built = _build(data, ["fast", "slow"], "fwd_ret_1", True)
    z = _z_path(built, 0.5)
    m, second, cost = _moments(z, built.returns, list(range(150)), built.cost_scale)
    beta = list(fit.beta.values())

    def objective(b: list[float]) -> float:
        quad = sum(
            b[p] * (10.0 * second[p][q] + 0.2 * cost[p][q] + (2e-4 if p == q else 0.0)) * b[q]
            for p in range(3)
            for q in range(3)
        )
        return sum(x * y for x, y in zip(b, m, strict=True)) - 0.5 * quad

    best = objective(beta)
    for j in range(3):
        for step in (-1e-3, 1e-3):
            moved = list(beta)
            moved[j] += step * max(1.0, abs(beta[j]))
            assert objective(moved) < best


def test_weights_are_causal() -> None:
    data = panel(seed=3, periods=300, assets=10)
    base = learn_portfolio(data, ["fast", "slow"], train_end=TRAIN_END, importance=False)
    cut = START + timedelta(days=280)
    changed = Table(
        {
            **{c: list(data[c]) for c in data.columns},
            "fast": [
                v if ts < cut else 10.0 for v, ts in zip(data["fast"], data["ts"], strict=True)
            ],
            "fwd_ret_1": [
                y if ts < TRAIN_END else -y
                for y, ts in zip(data["fwd_ret_1"], data["ts"], strict=True)
            ],
        }
    )
    other = learn_portfolio(changed, ["fast", "slow"], train_end=TRAIN_END, importance=False)
    assert other.beta == base.beta

    def before(result) -> list[tuple[object, object, object]]:  # noqa: ANN001
        w = result.weights
        return [r for r in zip(w["ts"], w["symbol"], w["weight"], strict=True) if r[0] < cut]

    assert before(other) == before(base)


def test_unknown_last_label_and_input_validation() -> None:
    data = panel(seed=4, periods=120, assets=8)
    labels = list(data["fwd_ret_1"])
    labels[-8:] = [None] * 8
    open_end = Table({**{c: list(data[c]) for c in data.columns}, "fwd_ret_1": labels})
    result = learn_portfolio(
        open_end, ["fast", "slow"], train_end=START + timedelta(days=80), importance=False
    )
    assert result.performance["net"][-1] is None
    assert result.summary["test"]["periods"] == 39
    with pytest.raises(ValueError, match="missing"):
        learn_portfolio(data, ["nope"], train_end=TRAIN_END)
    with pytest.raises(ValueError, match="speeds"):
        learn_portfolio(data, ["fast"], train_end=TRAIN_END, speeds=(0.0,))
    with pytest.raises(ValueError, match="too few"):
        learn_portfolio(data, ["fast"], train_end=START + timedelta(days=3))
    with pytest.raises(ValueError, match="label"):
        learn_portfolio(data, ["fwd_ret_1"], train_end=TRAIN_END)
    with pytest.raises(ValueError, match="random_features"):
        learn_portfolio(data, ["fast"], train_end=TRAIN_END, random_features=-1)
    with pytest.raises(ValueError, match="cost_scale"):
        learn_portfolio(data, ["fast"], train_end=TRAIN_END, cost_scale="adv")


def test_random_features_learn_a_non_linear_signal() -> None:
    rng = random.Random(7)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "fast": [], "fwd_ret_1": []}
    for t in range(300):
        for i in range(30):
            x = rng.gauss(0, 1)
            cols["symbol"].append(f"S{i:02d}")
            cols["ts"].append(START + timedelta(days=t))
            cols["fast"].append(x)
            # extremes in either direction pay: invisible to a linear rule in the rank
            cols["fwd_ret_1"].append(0.01 * (x * x - 1.0) + rng.gauss(0, 0.02))
    data = Table(cols)
    options = {"train_end": TRAIN_END, "cost": 0.0, "speeds": (1.0,), "ridges": (1e-6,)}
    linear = learn_portfolio(data, ["fast"], **options)
    rff = learn_portfolio(data, ["fast"], random_features=4, seed=1, **options)
    assert set(rff.beta) == {
        "fast",
        "market",
        *(f"rff_{k}_{p}" for p in range(4) for k in ("sin", "cos")),
    }
    assert rff.summary["test"]["mean_utility"] > linear.summary["test"]["mean_utility"] + 1e-4
    assert rff.summary["test"]["mean_gross"] > 0 and "random Fourier" in rff.notes[0]
    again = learn_portfolio(data, ["fast"], random_features=4, seed=1, **options)
    assert again.beta == rff.beta


def test_cost_scale_column_multiplies_the_cost_per_asset() -> None:
    data = panel(seed=5, periods=260, assets=12)
    options = {"train_end": TRAIN_END, "risk_aversion": 5, "importance": False}
    doubled = Table({**{c: list(data[c]) for c in data.columns}, "c": [2.0] * len(data["ts"])})
    scaled = learn_portfolio(doubled, ["fast", "slow"], cost=0.1, cost_scale="c", **options)
    plain = learn_portfolio(data, ["fast", "slow"], cost=0.2, **options)
    assert scaled.beta == pytest.approx(plain.beta, rel=1e-9)
    assert scaled.performance["cost"] == pytest.approx(plain.performance["cost"], rel=1e-9)
    # a per-asset multiplier is carried into the panel the learner and the evaluation share
    illiquid = {f"S{i:02d}" for i in range(6)}
    mixed = Table(
        {
            **{c: list(data[c]) for c in data.columns},
            "c": [10.0 if s in illiquid else 1.0 for s in data["symbol"]],
        }
    )
    fit = learn_portfolio(mixed, ["fast", "slow"], cost=0.1, cost_scale="c", **options)
    assert "scaled per asset" in fit.notes[2]
    built = _build(mixed, ["fast", "slow"], "fwd_ret_1", True, cost_scale="c")
    assert built.cost_scale[0][0] == 10.0 and built.cost_scale[0][-1] == 1.0
    uniform = learn_portfolio(data, ["fast", "slow"], cost=0.1, **options)
    assert fit.beta != uniform.beta
