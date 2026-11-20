from __future__ import annotations

import itertools
import random
from datetime import datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar, from_ns
from vietquant.data.bars import MarketData
from vietquant.regimes import ewm_features, jump_regimes
from vietquant.stats import JumpModel

BLOCKS = [(250, 0.004), (150, 0.03), (250, 0.004), (150, 0.03), (200, 0.004)]


def two_regime_market(
    blocks: list[tuple[int, float]] = BLOCKS, seed: int = 11, tail_shift: int | None = None
) -> tuple[MarketData, list[int]]:
    """Calm / wild blocks of bars and the true state per bar (1 = wild)."""
    rng = random.Random(seed)
    price, bars, truth, day = 100.0, [], [], 0
    for n, vol in blocks:
        for _ in range(n):
            new = price * (1.0 + rng.gauss(0.0, vol))
            if tail_shift is not None and day >= tail_shift:
                new = price * (1.0 + rng.gauss(0.0, 0.05))
            bars.append(
                Bar(
                    "IDX",
                    day * NS_PER_DAY,
                    Decimal(f"{price:.4f}"),
                    Decimal(f"{max(price, new):.4f}"),
                    Decimal(f"{min(price, new):.4f}"),
                    Decimal(f"{new:.4f}"),
                    Decimal(1000),
                )
            )
            truth.append(int(vol > 0.01))
            price, day = new, day + 1
    return MarketData.from_bars(bars), truth


def accuracy(states: list[int], truth: list[int]) -> float:
    return sum(a == b for a, b in zip(states, truth, strict=True)) / len(truth)


def _objective(rows: list[list[float]], centers: list[list[float]], path: list[int], lam: float):
    fit = sum(
        0.5 * sum((x - c) ** 2 for x, c in zip(r, centers[s], strict=True))
        for r, s in zip(rows, path, strict=True)
    )
    return fit + lam * sum(a != b for a, b in zip(path, path[1:], strict=False))


def _sample(n: int = 9, seed: int = 3) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(n)]


def test_state_assignment_is_the_exact_minimiser_of_the_penalised_objective() -> None:
    rows = _sample()
    centers = [[-0.5, 0.2], [0.8, -0.1], [0.0, 1.0]]
    for lam in (0.0, 0.7, 3.0):
        model = JumpModel(3, lam)
        path, value = model._e_step(rows, centers)
        brute = min(
            _objective(rows, centers, list(p), lam)
            for p in itertools.product(range(3), repeat=len(rows))
        )
        assert value == pytest.approx(brute)
        assert _objective(rows, centers, path, lam) == pytest.approx(brute)


def test_zero_penalty_assigns_each_row_to_its_nearest_centroid() -> None:
    rows = _sample(40)
    model = JumpModel(2, 0.0, seed=1).fit(rows)
    centers = model.centers
    assert centers is not None

    def dist(r: list[float], k: int) -> float:
        return sum((x - c) ** 2 for x, c in zip(r, centers[k], strict=True))

    nearest = [min(range(2), key=lambda k, r=r: dist(r, k)) for r in rows]
    assert model.labels == nearest
    assert model.predict(rows, online=False) == nearest


def test_larger_penalty_gives_fewer_switches() -> None:
    data, _ = two_regime_market()
    switches = []
    for lam in (0.0, 10.0, 200.0):
        states = list(jump_regimes(data, "IDX", jump_penalty=lam, kinds=("dd_log",)).table["state"])
        switches.append(sum(a != b for a, b in zip(states, states[1:], strict=False)))
    assert switches[0] > switches[1] > switches[2]


@pytest.mark.parametrize("continuous", [False, True])
def test_recovers_volatility_regimes_and_orders_states_by_volatility(continuous: bool) -> None:
    data, truth = two_regime_market()
    result = jump_regimes(
        data, "IDX", jump_penalty=20.0, kinds=("dd_log",), halflives=(3, 10), continuous=continuous
    )
    table = result.table
    assert table.columns == ("ts", "ret", "state", "p_state_0", "p_state_1")
    offset = len(truth) - len(table)
    assert accuracy(list(table["state"]), truth[offset:]) > 0.85
    vols = result.states["vol"]
    assert vols[0] < vols[1]
    for p0, p1 in zip(table["p_state_0"], table["p_state_1"], strict=True):
        assert p0 + p1 == pytest.approx(1.0)
        if not continuous:
            assert {p0, p1} == {0.0, 1.0}
    assert sum(result.states["n_train"]) == result.n_train == len(table)


def test_online_labels_ignore_the_future_and_whole_sample_path_is_flagged() -> None:
    blocks = [(250, 0.004), (150, 0.03), (250, 0.004)]
    data, _ = two_regime_market(blocks)
    changed, _ = two_regime_market(blocks, tail_shift=500)
    train_end = from_ns(400 * 86_400_000_000_000)
    kwargs = {"train_end": train_end, "kinds": ("dd_log",), "jump_penalty": 20.0}
    a = jump_regimes(data, "IDX", **kwargs)
    b = jump_regimes(changed, "IDX", **kwargs)
    keep = [i for i, ts in enumerate(a.table["ts"]) if ts < from_ns(500 * 86_400_000_000_000)]
    assert keep and [a.table["state"][i] for i in keep] == [b.table["state"][i] for i in keep]
    assert not a.look_ahead
    assert jump_regimes(data, "IDX", online=False, **kwargs).look_ahead


def test_continuous_model_reports_grid_probabilities() -> None:
    rows = _sample(60, seed=5)
    model = JumpModel(2, 5.0, continuous=True, grid=4, seed=2).fit(rows)
    assert len(model.candidates) == 5
    for p in model.predict_proba(rows):
        assert sum(p) == pytest.approx(1.0)
        assert all(round(v * 4, 9) == int(round(v * 4)) for v in p)
    assert JumpModel(3, 1.0, continuous=True, grid=10).candidates.__len__() == 66


def test_fit_is_deterministic_for_a_seed() -> None:
    rows = _sample(80, seed=9)
    one = JumpModel(2, 2.0, seed=4).fit(rows)
    two = JumpModel(2, 2.0, seed=4).fit(rows)
    assert one.centers == two.centers and one.labels == two.labels


def test_ewm_features_are_causal_and_named() -> None:
    returns = [0.01, -0.02, 0.005, -0.01, 0.02, 0.0, -0.005]
    names, rows = ewm_features(returns, (2, 4), kinds=("ret", "dd_log"))
    assert names == ("ret_2", "dd_log_2", "ret_4", "dd_log_4")
    assert rows[0] is None  # no negative return yet
    _, prefix = ewm_features(returns[:4], (2, 4), kinds=("ret", "dd_log"))
    assert rows[:4] == prefix


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_states": 1}, "n_states"),
        ({"jump_penalty": -1.0}, "jump_penalty"),
        ({"kinds": ("vol",)}, "kinds"),
        ({"halflives": ()}, "halflives"),
        ({"train_end": datetime(2000, 1, 1)}, "timezone"),
        ({"online": "yes"}, "online"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs: dict, match: str) -> None:
    data, _ = two_regime_market()
    with pytest.raises(ValueError, match=match):
        jump_regimes(data, "IDX", **kwargs)


def test_estimator_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="call fit"):
        JumpModel().predict([[0.0]])
    with pytest.raises(ValueError, match="finite"):
        JumpModel().fit([[0.0], [float("nan")]])
    model = JumpModel(2, 1.0).fit(_sample(10))
    with pytest.raises(ValueError, match="feature"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="permutation"):
        model.reorder([0, 0])
