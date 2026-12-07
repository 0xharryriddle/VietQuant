from __future__ import annotations

import math
import os
import random
import statistics
import time
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.research.validation import (
    FilterFamily,
    Holdout,
    HoldoutUsedError,
    evaluate_filter,
    filter_mask,
    random_filter_benchmark,
    random_masks,
    select_threshold,
    walk_forward_filter,
)
from vietquant.tables import Table

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))


def _stamps(n: int) -> list[datetime]:
    start = datetime(2015, 1, 1, tzinfo=UTC)
    return [start + timedelta(days=k) for k in range(n)]


def _banded_series(n: int = 8000, seed: int = 1) -> tuple[list[float], list[float]]:
    """Scores iid U(0,1); the return after a bar depends on the score band of the bar before."""
    rng = random.Random(seed)
    score = [rng.random() for _ in range(n)]

    def band_mean(s: float) -> float:
        if 0.25 < s <= 0.30:
            return -0.06  # including this band hurts
        if 0.30 < s <= 0.35:
            return 0.04  # an isolated, fragile gain
        if s > 0.35:
            return 0.004  # broad, modest edge
        return -0.003

    returns = [0.0] + [band_mean(score[t - 1]) + 0.01 * rng.gauss(0, 1) for t in range(1, n)]
    return returns, score


# ------------------------------------------------------------------ mask / evaluate


def test_filter_mask_hand_case() -> None:
    score = [None, 0.2, 0.6, 0.55, 0.4, 0.9]
    assert filter_mask(score, q=0.5) == [False, False, True, True, False, True]
    assert filter_mask(score, q=0.5, sign=-1) == [False, True, False, False, True, False]


def test_filter_mask_hysteresis_and_min_duration() -> None:
    score = [0.4, 0.56, 0.52, 0.48, 0.44, 0.7]
    # enter above 0.55, exit below 0.45
    assert filter_mask(score, q=0.5, hysteresis=0.05) == [False, True, True, True, False, True]
    # without hysteresis, a one-bar blip flips the state every bar
    blip = [0.4, 0.6, 0.4, 0.6, 0.4, 0.4]
    assert filter_mask(blip, q=0.5) == [False, True, False, True, False, False]
    # min_duration=3 holds each entered state for three bars
    assert filter_mask(blip, q=0.5, min_duration=3) == [False, True, True, True, False, False]


def test_filter_mask_is_causal() -> None:
    rng = random.Random(3)
    score = [rng.random() for _ in range(300)]
    full = filter_mask(score, q=0.5, hysteresis=0.1, min_duration=4)
    changed = score[:200] + [1.0 - s for s in score[200:]]
    after = filter_mask(changed, q=0.5, hysteresis=0.1, min_duration=4)
    assert full[:200] == after[:200]
    assert full != after


def test_evaluate_filter_matches_hand_computation() -> None:
    returns = [0.01, -0.01, 0.02, 0.01]
    score = [None, 1.0, 1.0, 0.0]  # mask F,T,T,F -> positions (shift 1) F,F,T,T
    out = evaluate_filter(returns, score, q=0.5)
    filtered = [0.0, 0.0, 0.02, 0.01]
    expected = statistics.mean(filtered) / statistics.stdev(filtered) * math.sqrt(252)
    assert out["sharpe"] == pytest.approx(expected)
    assert out["ann_return"] == pytest.approx(0.0075 * 252)
    assert out["exposure"] == 0.5
    assert out["n_switches"] == 1
    # shift=0 trades the very bar the mask is known on (look-ahead if the score uses that bar)
    assert evaluate_filter(returns, score, q=0.5, shift=0)["exposure"] == 0.5
    assert evaluate_filter(returns, score, q=0.5, shift=0)["sharpe"] != out["sharpe"]


def test_evaluate_filter_rejects_bad_inputs() -> None:
    good = {"returns": [0.01, 0.02, -0.01], "score": [0.2, 0.9, 0.5]}
    with pytest.raises(ValueError, match="equal length"):
        evaluate_filter([0.1, 0.2], [0.5], q=0.5)
    with pytest.raises(ValueError, match="finite"):
        evaluate_filter([0.1, math.nan, 0.2], good["score"], q=0.5)
    with pytest.raises(ValueError, match="score"):
        evaluate_filter(good["returns"], [0.2, 1.5, 0.5], q=0.5)
    with pytest.raises(ValueError, match="sign"):
        evaluate_filter(good["returns"], good["score"], q=0.5, sign=2)
    with pytest.raises(ValueError, match="q must"):
        evaluate_filter(good["returns"], good["score"], q=1.5)
    with pytest.raises(ValueError, match="min_duration"):
        evaluate_filter(good["returns"], good["score"], q=0.5, min_duration=0)
    with pytest.raises(ValueError, match="empty"):
        evaluate_filter([], [], q=0.5)


def test_filter_family_delegates() -> None:
    returns, score = _banded_series(500)
    family = FilterFamily(score, hysteresis=0.02, min_duration=2)
    assert family.evaluate(returns, sign=1, q=0.4) == evaluate_filter(
        returns, score, sign=1, q=0.4, hysteresis=0.02, min_duration=2
    )
    assert len(family.mask(sign=1, q=0.4)) == 500
    assert family.select(returns, qs=[0.3, 0.4, 0.5])["q"] in (0.3, 0.4, 0.5)


# ------------------------------------------------------------------ selection


def test_plateau_selection_prefers_broad_plateau_over_isolated_spike() -> None:
    returns, score = _banded_series()
    qs = [round(0.1 + 0.05 * k, 2) for k in range(17)]
    naive = select_threshold(returns, score, qs=qs, signs=(1,), plateau=0)
    assert naive["q"] == 0.3  # the spike has the best raw Sharpe
    robust = select_threshold(returns, score, qs=qs, signs=(1,), plateau=1)
    assert robust["q"] != 0.3
    assert 0.35 <= robust["q"] <= 0.6
    curve = robust["curve"]
    assert isinstance(curve, Table)
    assert curve.columns == ("sign", "q", "sharpe", "smoothed")
    assert len(curve) == len(qs)
    sharpes = list(curve["sharpe"])
    k = qs.index(0.4)
    assert curve["smoothed"][k] == pytest.approx(sum(sharpes[k - 1 : k + 2]) / 3)
    assert curve["smoothed"][0] == pytest.approx(sum(sharpes[:2]) / 2)  # edge: one neighbour


def test_select_threshold_chooses_the_right_sign() -> None:
    rng = random.Random(5)
    score = [rng.random() for _ in range(3000)]
    # returns are high after LOW scores
    returns = [0.0] + [(0.004 if score[t - 1] < 0.4 else -0.001) + 0.01 * rng.gauss(0, 1)
                       for t in range(1, 3000)]  # fmt: skip
    chosen = select_threshold(returns, score, qs=[0.3, 0.4, 0.5, 0.6, 0.7])
    assert chosen["sign"] == -1
    assert set(chosen["curve"]["sign"]) == {1, -1}


def test_select_threshold_rejects_bad_inputs() -> None:
    returns, score = _banded_series(100)
    with pytest.raises(ValueError, match="qs"):
        select_threshold(returns, score, qs=[])
    with pytest.raises(ValueError, match="signs"):
        select_threshold(returns, score, signs=(0,))
    with pytest.raises(ValueError, match="plateau"):
        select_threshold(returns, score, plateau=-1)
    with pytest.raises(ValueError, match="equal length"):
        select_threshold(returns[:-1], score)


# ------------------------------------------------------------------ walk-forward


def test_walk_forward_structure() -> None:
    returns, score = _banded_series(1000)
    ts = _stamps(1000)
    wf = walk_forward_filter(returns, score, ts, first_is_end=400, step=200, qs=[0.3, 0.4, 0.5])
    folds = wf.folds
    assert folds.columns == (
        "fold", "is_start", "is_end", "oos_start", "oos_end", "sign", "q", "is_sharpe",
        "oos_sharpe",
    )  # fmt: skip
    assert len(folds) == 3
    assert folds["is_start"] == (ts[0],) * 3
    assert folds["is_end"] == (ts[399], ts[599], ts[799])  # anchored, expanding
    assert folds["oos_start"] == (ts[400], ts[600], ts[800])
    assert folds["oos_end"] == (ts[599], ts[799], ts[999])
    assert len(wf.oos_returns) == 600 and wf.oos_ts == ts[400:]
    assert set(wf.threshold_stability) >= {"q_mean", "q_std", "q_range", "sign_agreement"}
    assert math.isfinite(wf.stitched_sharpe)


def test_walk_forward_selection_never_uses_oos_returns() -> None:
    returns, score = _banded_series(1200)
    ts = _stamps(1200)
    kwargs = {"first_is_end": 500, "step": 250, "qs": [0.2, 0.3, 0.4, 0.5, 0.6]}
    base = walk_forward_filter(returns, score, ts, **kwargs)
    last_is_end = 1000  # the last fold's IS window is [0, 1000); its OOS is [1000, 1200)
    rng = random.Random(9)
    perturbed = returns[:last_is_end] + [rng.gauss(0, 0.5) for _ in range(1200 - last_is_end)]
    other = walk_forward_filter(perturbed, score, ts, **kwargs)
    assert base.folds["sign"] == other.folds["sign"]
    assert base.folds["q"] == other.folds["q"]
    assert base.folds["is_sharpe"] == other.folds["is_sharpe"]
    assert base.folds["oos_sharpe"][-1] != other.folds["oos_sharpe"][-1]
    # perturbing everything from the first OOS bar changes no *first-fold* selection
    all_oos = returns[:500] + [rng.gauss(0, 0.5) for _ in range(700)]
    third = walk_forward_filter(all_oos, score, ts, **kwargs)
    assert (third.folds["sign"][0], third.folds["q"][0]) == (
        base.folds["sign"][0],
        base.folds["q"][0],
    )


def test_walk_forward_holdout_is_untouched() -> None:
    returns, score = _banded_series(1000)
    ts = _stamps(1000)
    kwargs = {"first_is_end": 400, "step": 150, "holdout_start": 800, "qs": [0.3, 0.4, 0.5]}
    base = walk_forward_filter(returns, score, ts, **kwargs)
    assert max(base.oos_ts) < ts[800] and len(base.oos_returns) == 400
    rng = random.Random(2)
    wrecked = returns[:800] + [rng.gauss(0, 1) for _ in range(200)]
    scrambled = score[:800] + [rng.random() for _ in range(200)]
    other = walk_forward_filter(wrecked, scrambled, ts, **kwargs)
    assert base.folds == other.folds
    assert base.oos_returns == other.oos_returns
    by_ts = walk_forward_filter(returns, score, ts, **{**kwargs, "holdout_start": ts[800]})
    assert by_ts.folds == base.folds


def test_walk_forward_rejects_bad_inputs() -> None:
    returns, score = _banded_series(300)
    ts = _stamps(300)
    with pytest.raises(ValueError, match="equal length"):
        walk_forward_filter(returns, score, ts[:-1], first_is_end=100, step=50)
    with pytest.raises(ValueError, match="step"):
        walk_forward_filter(returns, score, ts, first_is_end=100, step=0)
    with pytest.raises(ValueError, match="30 bars"):
        walk_forward_filter(returns, score, ts, first_is_end=10, step=50)
    with pytest.raises(ValueError, match="out-of-sample"):
        walk_forward_filter(returns, score, ts, first_is_end=300, step=50)
    with pytest.raises(ValueError, match="out-of-sample"):
        walk_forward_filter(returns, score, ts, first_is_end=200, step=50, holdout_start=200)


# ------------------------------------------------------------------ random benchmark


def _spell_lengths(mask: list[bool]) -> list[int]:
    out, run = [], 1
    for a, b in zip(mask, mask[1:], strict=False):
        if a == b:
            run += 1
        else:
            out.append(run)
            run = 1
    return [*out, run]


def _persistent_mask(n: int, seed: int) -> list[bool]:
    rng = random.Random(seed)
    mask: list[bool] = []
    state = False
    while len(mask) < n:
        mask.extend([state] * rng.randint(8, 40))
        state = not state
    return mask[:n]


def test_random_masks_preserve_exposure_exactly() -> None:
    real = _persistent_mask(1500, 4)
    for preserve in ("exposure", "spells"):
        masks = list(random_masks(real, n=50, seed=1, preserve=preserve))
        assert len(masks) == 50
        assert all(len(m) == len(real) and sum(m) == sum(real) for m in masks)
        assert any(m != real for m in masks)
    assert list(random_masks(real, n=3, seed=7)) == list(random_masks(real, n=3, seed=7))


def test_random_masks_spells_preserve_persistence_exposure_does_not() -> None:
    real = _persistent_mask(3000, 4)
    real_mean = statistics.mean(_spell_lengths(real))
    spells = [
        statistics.mean(_spell_lengths(m)) for m in random_masks(real, n=40, preserve="spells")
    ]
    plain = [
        statistics.mean(_spell_lengths(m)) for m in random_masks(real, n=40, preserve="exposure")
    ]
    assert statistics.mean(spells) == pytest.approx(real_mean, rel=0.1)
    assert statistics.mean(plain) < real_mean / 3  # iid permutation shreds the spells


def test_random_benchmark_detects_skill_and_noise() -> None:
    rng = random.Random(11)
    n = 1500
    mask = _persistent_mask(n, 8)
    skilled = [(0.004 if m else -0.004) + 0.01 * rng.gauss(0, 1) for m in mask]
    out = random_filter_benchmark(skilled, mask, n=300, seed=1)
    assert out["percentile"] > 99 and out["p_value"] < 0.02
    assert out["real_exposure"] == pytest.approx(sum(mask) / n)
    table = out["random"]
    assert table.columns == ("i", "sharpe", "exposure")
    assert len(table) == 300
    assert all(e == sum(mask) / n for e in table["exposure"])
    noise = [0.01 * rng.gauss(0, 1) for _ in range(n)]
    result = random_filter_benchmark(noise, mask, n=300, seed=1, preserve="exposure")
    assert result["p_value"] > 0.02
    assert result == random_filter_benchmark(noise, mask, n=300, seed=1, preserve="exposure") | {
        "random": result["random"]
    }


def test_random_benchmark_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="preserve"):
        random_filter_benchmark([0.1, 0.2], [True, False], preserve="x")
    with pytest.raises(ValueError, match="equal length"):
        random_filter_benchmark([0.1, 0.2], [True])
    with pytest.raises(ValueError, match="n must"):
        random_filter_benchmark([0.1, 0.2], [True, False], n=0)


def test_random_benchmark_speed_for_twenty_years_daily() -> None:
    rng = random.Random(0)
    returns = [0.01 * rng.gauss(0, 1) for _ in range(5000)]
    mask = _persistent_mask(5000, 1)
    started = time.perf_counter()
    out = random_filter_benchmark(returns, mask, n=1000, seed=0)
    assert len(out["random"]) == 1000
    assert time.perf_counter() - started < 10.0 * _TIME_SCALE


# ------------------------------------------------------------------ holdout


def test_holdout_refuses_second_use() -> None:
    returns, score = _banded_series(600, seed=101)
    ts = _stamps(600)
    holdout = Holdout(returns, score, ts, start=450)
    assert not holdout.used and holdout.result is None
    result = holdout.evaluate(sign=1, q=0.4)
    assert holdout.used and holdout.result == result
    assert result["n_bars"] == 150
    with pytest.raises(HoldoutUsedError):
        holdout.evaluate(sign=1, q=0.5)
    with pytest.raises(HoldoutUsedError):  # a fresh object over the same data cannot bypass it
        Holdout(returns, score, ts, start=ts[450]).evaluate(sign=-1, q=0.3)
    assert holdout.result == result  # the first result is what stays recorded
    other_returns, other_score = _banded_series(600, seed=102)
    Holdout(other_returns, other_score, ts, start=450).evaluate(sign=1, q=0.4)  # different data


def test_holdout_matches_manual_segment_and_validates() -> None:
    returns, score = _banded_series(700, seed=103)
    ts = _stamps(700)
    result = Holdout(returns, score, ts, start=500).evaluate(
        sign=1, q=0.45, hysteresis=0.02, min_duration=2
    )
    mask = filter_mask(score, q=0.45, hysteresis=0.02, min_duration=2)
    pos = [False, *mask[:-1]][500:]
    seg = [r if p else 0.0 for r, p in zip(returns[500:], pos, strict=True)]
    assert result["sharpe"] == pytest.approx(
        statistics.mean(seg) / statistics.stdev(seg) * math.sqrt(252)
    )
    assert result["exposure"] == pytest.approx(sum(pos) / 200)
    with pytest.raises(ValueError, match="start"):
        Holdout(returns, score, ts, start=700)
    with pytest.raises(ValueError, match="equal length"):
        Holdout(returns, score[:-1], ts, start=10)
