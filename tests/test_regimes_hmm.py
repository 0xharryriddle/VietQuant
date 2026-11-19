from __future__ import annotations

import random
from datetime import datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar, from_ns
from vietquant.data.bars import MarketData
from vietquant.regimes import hmm_regimes

CALM, WILD = 0.004, 0.03
BLOCKS = [(250, CALM), (150, WILD), (250, CALM), (150, WILD), (200, CALM)]
RET_ABS = ("ret", "abs_ret")  # one row per return, so rows align with bars 1..n


def two_regime_market(
    blocks: list[tuple[int, float]] = BLOCKS, seed: int = 11, tail_shift: int | None = None
) -> tuple[MarketData, list[int]]:
    """Bars from alternating calm / wild blocks; also returns the true state per bar."""
    rng = random.Random(seed)
    price, bars, truth, day = 100.0, [], [], 0
    for n, vol in blocks:
        for _ in range(n):
            new = price * (1.0 + rng.gauss(0.0, vol))
            if tail_shift is not None and day >= tail_shift:
                new = price * 1.0001  # a very different future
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
            truth.append(int(vol == WILD))
            price, day = new, day + 1
    return MarketData.from_bars(bars), truth


def accuracy(states: list[int], truth: list[int]) -> float:
    return sum(a == b for a, b in zip(states, truth, strict=True)) / len(truth)


def test_hmm_recovers_two_separated_regimes() -> None:
    data, truth = two_regime_market()
    result = hmm_regimes(data, "IDX", features=RET_ABS, seed=1)
    table = result.table
    assert table.columns == ("ts", "state", "p_state_0", "p_state_1")
    assert result.n_states == 2 and not result.look_ahead
    assert len(table) == len(truth) - 1  # first bar has no return
    assert accuracy(list(table["state"]), truth[1:]) > 0.9
    variances = result.model.variances
    assert variances[0][0] < variances[1][0]  # state 1 is the volatile one
    for p0, p1 in zip(table["p_state_0"], table["p_state_1"], strict=True):
        assert p0 + p1 == pytest.approx(1.0)


def test_filtered_probabilities_never_use_future_data() -> None:
    data, _ = two_regime_market()
    cut = 600
    train_end = from_ns(cut * NS_PER_DAY)
    base = hmm_regimes(data, "IDX", features=RET_ABS, train_end=train_end, seed=2)
    altered_data, _ = two_regime_market(tail_shift=cut + 1)
    altered = hmm_regimes(altered_data, "IDX", features=RET_ABS, train_end=train_end, seed=2)
    n = cut  # rows with ts <= train_end: bars 1..cut
    for k in range(2):
        col = f"p_state_{k}"
        assert base.table[col][: n - 1] == altered.table[col][: n - 1]
    assert base.n_train == altered.n_train == cut
    # beyond the training window the two futures differ
    assert base.table["p_state_1"][cut + 10 :] != altered.table["p_state_1"][cut + 10 :]


def test_smoothed_probabilities_do_use_future_data() -> None:
    data, _ = two_regime_market()
    cut = 600
    train_end = from_ns(cut * NS_PER_DAY)
    base = hmm_regimes(data, "IDX", train_end=train_end, probabilities="smoothed", seed=2)
    altered_data, _ = two_regime_market(tail_shift=cut + 1)
    altered = hmm_regimes(
        altered_data, "IDX", train_end=train_end, probabilities="smoothed", seed=2
    )
    assert base.look_ahead
    assert base.table["p_state_1"][: cut - 1] != altered.table["p_state_1"][: cut - 1]


def test_smoothed_is_at_least_as_accurate_as_filtered_on_average() -> None:
    data, truth = two_regime_market()
    filtered = hmm_regimes(data, "IDX", features=RET_ABS, seed=1)
    smoothed = hmm_regimes(data, "IDX", features=RET_ABS, probabilities="smoothed", seed=1)
    assert accuracy(list(smoothed.table["state"]), truth[1:]) >= (
        accuracy(list(filtered.table["state"]), truth[1:]) - 0.01
    )


def test_train_end_limits_fitting_rows_and_is_deterministic() -> None:
    data, _ = two_regime_market()
    train_end = from_ns(500 * NS_PER_DAY)
    a = hmm_regimes(data, "IDX", features=RET_ABS, train_end=train_end, seed=3)
    b = hmm_regimes(data, "IDX", features=RET_ABS, train_end=train_end, seed=3)
    assert a.n_train == 500 and a.table == b.table
    assert a.train_end == train_end


def test_vol_feature_and_three_states() -> None:
    data, _ = two_regime_market()
    result = hmm_regimes(data, "IDX", features=("vol",), seed=0)
    assert len(result.table) == len(data.timeline) - 20
    three = hmm_regimes(data, "IDX", n_states=3, features=("ret", "abs_ret"), seed=0)
    assert three.table.columns[-1] == "p_state_2"


def test_default_features_are_causal_and_persistent() -> None:
    data, truth = two_regime_market()
    cut = 600
    train_end = from_ns(cut * NS_PER_DAY)
    base = hmm_regimes(data, "IDX", train_end=train_end, seed=2)
    altered = hmm_regimes(
        two_regime_market(tail_shift=cut + 1)[0], "IDX", train_end=train_end, seed=2
    )
    known = [i for i, ts in enumerate(base.table["ts"]) if ts <= train_end]
    assert known and [base.table["p_state_1"][i] for i in known] == [
        altered.table["p_state_1"][i] for i in known
    ]
    assert base.features == ("ret", "vol")
    assert min(base.model.transmat[0][0], base.model.transmat[1][1]) > 0.9


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"n_states": 1}, "n_states"),
        ({"n_states": True}, "n_states"),
        ({"features": ("ret", "ret")}, "features"),
        ({"features": ("volume",)}, "features"),
        ({"features": ()}, "features"),
        ({"probabilities": "viterbi"}, "probabilities"),
        ({"train_end": datetime(2020, 1, 1)}, "train_end"),
        ({"train_end": from_ns(10 * NS_PER_DAY)}, "training rows"),
    ],
)
def test_hmm_regimes_rejects_bad_arguments(kwargs: dict, needle: str) -> None:
    data, _ = two_regime_market()
    with pytest.raises(ValueError, match=needle):
        hmm_regimes(data, "IDX", **kwargs)


def test_hmm_regimes_rejects_unknown_symbol() -> None:
    data, _ = two_regime_market()
    with pytest.raises(ValueError, match="unknown symbol"):
        hmm_regimes(data, "ZZZ")
