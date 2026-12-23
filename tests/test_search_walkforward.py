"""Splitter invariants and walk-forward optimisation oracles."""

from __future__ import annotations

import random
import statistics
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from vietquant.research.optimize import OptimizeError, walk_forward_optimize
from vietquant.research.search import Int, Space
from vietquant.research.splitter import Fold, Splitter, SplitterError
from vietquant.research.study import Study

N_BARS = 1500
N_PARAMS = 12
PLANTED = 7


def _series(k: int, drift: float) -> list[float]:
    rng = random.Random(f"world/{k}")
    return [rng.gauss(drift if k == PLANTED else 0.0, 0.01) for _ in range(N_BARS)]


PLANTED_WORLD = {k: _series(k, 0.003) for k in range(N_PARAMS)}
NOISE_WORLD = {k: _series(k, 0.0) for k in range(N_PARAMS)}


def planted(params: dict, window: tuple[int, int]) -> dict:
    lo, hi = window
    return {"returns": PLANTED_WORLD[params["k"]][lo + 1 : hi]}


def noise(params: dict, window: tuple[int, int]) -> dict:
    lo, hi = window
    return {"returns": NOISE_WORLD[params["k"]][lo + 1 : hi]}


SPACE = Space({"k": Int(0, N_PARAMS - 1)})


def test_rolling_splitter_geometry_purge_embargo() -> None:
    folds = Splitter.rolling(100, 20, step=20, purge=5, embargo=3).split(400)
    assert folds[0] == Fold(0, (0, 95), (103, 123))
    for a, b in zip(folds, folds[1:], strict=False):
        assert b.train[0] - a.train[0] == 20 and b.test[0] - a.test[0] == 20
    for f in folds:
        assert f.train[1] < f.test[0]  # purge + embargo leave a gap
        assert f.test[1] <= 400
        assert f.warm == (f.train[0], f.test[1])
    assert len(folds) == (400 - 100 - 3 - 20) // 20 + 1  # closed form


def test_expanding_and_anchored_keep_the_train_start() -> None:
    expanding = Splitter.expanding(100, 50).split(400)
    assert [f.train for f in expanding] == [
        (0, 100),
        (0, 150),
        (0, 200),
        (0, 250),
        (0, 300),
        (0, 350),
    ]
    anchored = Splitter.rolling(100, 50, anchored=True).split(400)
    assert [f.train for f in anchored] == [f.train for f in expanding]
    unanchored = Splitter.rolling(100, 50).split(400)
    assert unanchored[2].train == (100, 200)


def test_test_windows_tile_without_overlap_and_never_precede_train() -> None:
    folds = Splitter.rolling(120, 30).split(1000)
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test[1] == b.test[0]
    assert all(f.train[1] <= f.test[0] for f in folds)


def test_calendar_splitter_follows_months() -> None:
    start = datetime(2021, 1, 1, tzinfo=UTC)
    days = [start + timedelta(days=i) for i in range(365 * 2)]
    ts = [int(d.timestamp()) * 1_000_000_000 for d in days]
    folds = Splitter.calendar("quarter", train_periods=4, test_periods=1).split(ts)
    assert len(folds) == 4  # 8 quarters -> 4 train + 1 test windows sliding by one quarter
    first = folds[0]
    assert days[first.train[0]] == datetime(2021, 1, 1, tzinfo=UTC)
    assert days[first.test[0]] == datetime(2022, 1, 1, tzinfo=UTC)
    assert days[first.test[1] - 1] == datetime(2022, 3, 31, tzinfo=UTC)
    with pytest.raises(SplitterError, match="timestamps"):
        Splitter.calendar("month").split(100)


def test_splitter_rejects_bad_input() -> None:
    for bad in (
        lambda: Splitter.rolling(1, 10),
        lambda: Splitter.rolling(10, 1),
        lambda: Splitter.rolling(10, 5, purge=10),
        lambda: Splitter.calendar("decade"),
    ):
        with pytest.raises(SplitterError):
            bad()
    with pytest.raises(SplitterError, match="too short"):
        Splitter.rolling(100, 50).split(120)


def test_wfo_recovers_planted_parameter_and_stitches_oos() -> None:
    splitter = Splitter.rolling(300, 100)
    result = walk_forward_optimize(
        planted,
        SPACE,
        splitter,
        timestamps=N_BARS,
        sampler="grid",
        n_trials=N_PARAMS,
        objective="sharpe",
    )
    assert len(result.folds) == (N_BARS - 300) // 100
    assert all(f.params == {"k": PLANTED} for f in result.folds)
    assert result.stability["k"]["stability"] == 1.0 and result.stability["k"]["change_rate"] == 0.0
    assert result.selection_percentile > 0.9
    # stitched OOS = exactly the test-window returns of the planted series, in order
    expected = [r for f in result.folds for r in PLANTED_WORLD[PLANTED][f.test[0] : f.test[1]]]
    assert list(result.oos_returns) == expected
    assert len(result.oos_equity) == len(expected) + 1 and result.oos_equity[0] == 1.0
    assert result.oos_metrics["sharpe"] > 3
    assert result.n_trials == len(result.folds) * N_PARAMS


def test_wfo_on_pure_noise_has_median_selection_percentile() -> None:
    """Fixed seed, wide tolerance: picking the best train Sharpe predicts nothing."""
    splitter = Splitter.rolling(150, 75)
    result = walk_forward_optimize(
        noise,
        SPACE,
        splitter,
        timestamps=N_BARS,
        sampler="grid",
        n_trials=N_PARAMS,
        objective="sharpe",
    )
    assert len(result.folds) >= 15
    assert 0.3 < result.selection_percentile < 0.7
    assert abs(result.oos_metrics["sharpe"]) < 1.5
    train = [f.train_score for f in result.folds]
    test = [f.test_score for f in result.folds]
    assert sum(train) / len(train) > sum(test) / len(test) + 0.5  # selection bias is visible


def test_wfo_counts_every_search_trial_in_the_study(tmp_path: Path) -> None:
    study = Study.open("wfo", path=tmp_path / "s.db")
    result = walk_forward_optimize(
        planted, SPACE, Splitter.expanding(400, 200), timestamps=N_BARS, sampler="random",
        n_trials=9, study=study, seed=2,
    )  # fmt: skip
    assert study.n_trials == len(result.folds) * 9 == result.n_recorded == result.n_trials


def test_wfo_on_lab_config_uses_warm_test_windows(tmp_path: Path) -> None:
    config = {
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 360, "seed": 4}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    }
    space = Space({"fast": Int(3, 10), "slow": Int(12, 40)})
    study = Study.open("lab", path=tmp_path / "s.db")
    result = walk_forward_optimize(
        config, space, Splitter.rolling(160, 60), sampler="random", n_trials=6, seed=1, study=study
    )
    assert len(result.folds) == 3
    assert study.n_trials == 18
    first = result.folds[0]
    assert first.test_ts[0] > first.train_ts[1]
    assert len(result.oos_returns) == sum(f.test[1] - f.test[0] for f in result.folds)
    assert result.table().rows()


def test_walk_forward_hurdle_affects_scores_not_equity():
    config = {
        "data": {"synthetic": {"symbols": ["AAA"], "periods": 280, "seed": 8}},
        "strategy": {"name": "buy_and_hold"},
        "analysis": {"risk_free": 0.06, "periods_per_year": 12},
    }
    space = Space({"costs.commission_bps": Int(1, 2)})
    result = walk_forward_optimize(
        config, space, Splitter.rolling(120, 60), n_trials=2, sampler="grid"
    )
    r = result.oos_returns
    assert result.oos_metrics["sharpe"] == pytest.approx(
        (statistics.mean(r) - 0.005) / statistics.stdev(r) * 12**0.5
    )
    assert result.oos_metrics["total_return"] == pytest.approx(
        result.oos_equity[-1] / result.oos_equity[0] - 1
    )


def test_wfo_on_a_sealed_study_splits_only_the_bars_before_the_seal(tmp_path: Path) -> None:
    synthetic = {"symbols": ["AAA", "BBB"], "periods": 400, "seed": 4}
    config = {
        "data": {"synthetic": {**synthetic, "start": "2020-01-01T00:00:00Z"}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    }
    study = Study.open("sealed", path=tmp_path / "s.db")
    seal = study.seal(date(2020, 12, 1))  # bar 335 of 400
    space = Space({"fast": Int(3, 10)})
    result = walk_forward_optimize(
        config, space, Splitter.rolling(150, 50), sampler="random", n_trials=3, seed=1, study=study
    )
    assert len(result.folds) == 3 and result.folds[-1].test_ts[1] < seal
    assert result.oos_timestamps[-1] < seal
    assert study.n_trials == result.n_recorded == 9
    assert all(t.timestamps[-1] < seal for t in study.trials())
    calls: list[tuple[int, int]] = []

    def peek(params: dict, window: tuple[int, int]) -> dict:
        calls.append(window)
        return planted(params, window)

    with pytest.raises(OptimizeError, match="sealed"):
        walk_forward_optimize(
            peek, SPACE, Splitter.rolling(300, 100), timestamps=N_BARS, n_trials=2, study=study
        )
    assert calls == [] and study.n_trials == 9


def test_wfo_validates_evaluator_contract() -> None:
    with pytest.raises(OptimizeError, match="timestamps"):
        walk_forward_optimize(planted, SPACE, Splitter.rolling(100, 50), n_trials=3)
    with pytest.raises(OptimizeError, match="window"):
        walk_forward_optimize(
            lambda p: 1.0, SPACE, Splitter.rolling(100, 50), timestamps=500, n_trials=3
        )
