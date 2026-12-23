"""Adaptive conformal inference, Kupiec test, R²_oos, Diebold–Mariano and panel comparison."""

from __future__ import annotations

import importlib.util
import math
import random
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest

from vietquant.ml import compare_predictions, conformal_prediction_intervals
from vietquant.stats import (
    adaptive_conformal_intervals,
    adaptive_conformal_var,
    diebold_mariano,
    kupiec_test,
    oos_r2,
)
from vietquant.stats.conformal import _quantile, aci_run
from vietquant.tables import Table

START = datetime(2020, 1, 1, tzinfo=UTC)


def shifting_series(n: int = 1200, seed: int = 4) -> tuple[list[float], list[float]]:
    """A forecast whose error variance triples halfway: split conformal under-covers."""
    rng = random.Random(seed)
    pred = [rng.gauss(0, 1) for _ in range(n)]
    actual = [p + rng.gauss(0, 0.5 if t < n // 2 else 1.5) for t, p in enumerate(pred)]
    return pred, actual


def test_conformal_quantile_uses_the_finite_sample_rank() -> None:
    scores = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert _quantile(scores, 0.5) == 3.0  # ceil(0.5 * 6) = 3rd smallest
    assert _quantile(scores, 0.9) == math.inf  # ceil(0.9 * 6) = 6 > 5 scores
    assert _quantile(scores, 0.0) == -math.inf


def test_aci_meets_its_long_run_bound_where_split_conformal_fails() -> None:
    pred, actual = shifting_series()
    alpha, gamma = 0.1, 0.02
    aci = adaptive_conformal_intervals(pred, actual, alpha=alpha, gamma=gamma, window=200)
    split = adaptive_conformal_intervals(pred, actual, alpha=alpha, gamma=0.0, window=1000)
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * aci.n_scored)
    assert aci.coverage is not None and split.coverage is not None
    assert abs((1 - aci.coverage) - alpha) <= bound
    assert split.coverage < aci.coverage - 0.05
    assert aci.target == pytest.approx(0.9)
    # the working level drops below alpha after the shift, widening the intervals
    assert min(aci.table["alpha_t"][700:]) < alpha


def test_intervals_are_causal() -> None:
    pred, actual = shifting_series(400)
    base = adaptive_conformal_intervals(pred, actual, gamma=0.01)
    changed = adaptive_conformal_intervals(pred, actual[:300] + [50.0] * 100, gamma=0.01)
    for col in ("lower", "upper", "alpha_t"):
        assert base.table[col][:301] == changed.table[col][:301]  # row 300 sees rows <= 299
    assert list(base.table["lower"][:30]) == [None] * 30  # warm-up: 30 scores by default


def test_delay_withholds_unrealised_outcomes() -> None:
    pred, actual = shifting_series(200)
    result = adaptive_conformal_intervals(pred, actual, warmup=10, delay=5)
    lower = list(result.table["lower"])
    assert lower[13] is None and lower[14] is not None  # rows 0..9 are known at t = 9 + 5


def test_release_times_generalise_the_delay_and_withhold_late_outcomes() -> None:
    pred, actual = shifting_series(200, seed=2)
    times = [r // 2 for r in range(200)]  # two rows per time
    run = partial(aci_run, alpha=0.1, gamma=0.01, delay=3, window=40, warmup=10, one_sided=False)
    on_time = [t + 3 for t in times]
    assert run(pred, actual, times, release=on_time) == run(pred, actual, times)
    late = list(on_time)
    late[20] = 80  # row 20 (time 10) is realised only at time 80
    held = run(pred, actual, times, release=late)
    never = run(pred, [None if r == 20 else y for r, y in enumerate(actual)], times, release=late)
    first = times.index(80)
    for got, ref in zip(held[:3], never[:3], strict=True):  # lower, upper, alpha_t
        assert got[:first] == ref[:first]
    assert held[2][first:] != never[2][first:]  # its miss moves alpha at time 80


def test_conformal_var_tracks_its_level_and_reports_kupiec() -> None:
    rng = random.Random(8)
    returns = [rng.gauss(0, 0.01 if t < 1000 else 0.03) for t in range(2000)]
    aci = adaptive_conformal_var(returns, level=0.95, gamma=0.01, window=250, warmup=250)
    hist = adaptive_conformal_var(returns, level=0.95, gamma=0.0, window=1000, warmup=250)
    assert aci.expected == pytest.approx(0.05)
    assert aci.exceed_rate is not None and hist.exceed_rate is not None
    assert abs(aci.exceed_rate - 0.05) < abs(hist.exceed_rate - 0.05)
    assert aci.kupiec_pvalue is not None and aci.kupiec_pvalue > 0.05
    assert hist.kupiec_pvalue is not None and hist.kupiec_pvalue < 0.01


def test_kupiec_matches_the_textbook_value() -> None:
    lr, p = kupiec_test(5, 250, 0.01)
    assert lr == pytest.approx(1.9568, abs=1e-3)
    assert p == pytest.approx(0.1619, abs=1e-3)
    lr0, _ = kupiec_test(0, 250, 0.01)
    assert lr0 == pytest.approx(-2 * 250 * math.log(0.99))


def test_oos_r2_is_against_zero_by_default() -> None:
    y = [0.01, -0.02, 0.03, 0.0]
    assert oos_r2(y, [0.0] * 4) == pytest.approx(0.0)
    assert oos_r2(y, y) == pytest.approx(1.0)
    mean = sum(y) / 4
    assert oos_r2(y, [mean] * 4, benchmark=[mean] * 4) == pytest.approx(0.0)


def test_diebold_mariano_matches_a_hand_computation_and_is_antisymmetric() -> None:
    rng = random.Random(2)
    y = [rng.gauss(0, 1) for _ in range(300)]
    good = [v + rng.gauss(0, 0.5) for v in y]
    bad = [v + rng.gauss(0, 1.0) for v in y]
    test = diebold_mariano(y, good, bad)
    d = [(v - g) ** 2 - (v - b) ** 2 for v, g, b in zip(y, good, bad, strict=True)]
    n, mean = len(d), sum(d) / len(d)
    var = sum((x - mean) ** 2 for x in d) / n
    expected = mean / math.sqrt(var / n) * math.sqrt((n + 1 - 2 + 0) / n)
    assert test.statistic == pytest.approx(expected)
    assert test.mean_diff < 0 and test.pvalue < 1e-6
    assert diebold_mariano(y, bad, good).statistic == pytest.approx(-test.statistic)
    with pytest.raises(ValueError, match="identical"):
        diebold_mariano(y, good, good)


def _predictions(noise: float, seed: int, symbols: int = 5, n: int = 120) -> Table:
    rng = random.Random(seed)
    truth = random.Random(99)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "prediction": [], "fwd_ret_1": []}
    for i in range(n):
        for s in range(symbols):
            y = truth.gauss(0, 0.02)
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(START + timedelta(days=i))
            cols["prediction"].append(y + rng.gauss(0, noise))
            cols["fwd_ret_1"].append(y)
    return Table(cols)


def test_compare_predictions_averages_losses_per_timestamp() -> None:
    good, bad = _predictions(0.005, 1), _predictions(0.03, 2)
    result = compare_predictions(good, bad, "fwd_ret_1")
    assert result.n_rows == 600 and result.n_periods == 120
    assert result.r2_oos_a > 0.5 > result.r2_oos_b
    assert result.dm.mean_diff < 0 and result.dm.pvalue < 1e-6
    assert set(result.to_dict()) >= {"dm_statistic", "r2_oos_a"}
    with pytest.raises(ValueError, match="missing"):
        compare_predictions(Table({"symbol": [], "ts": []}), bad, "fwd_ret_1")


def test_panel_conformal_intervals_use_only_realised_labels() -> None:
    table = _predictions(0.01, 3)
    labels = list(table["fwd_ret_1"])
    labels[-5:] = [None] * 5  # the last timestamp is not realised yet
    table = Table({**{c: list(table[c]) for c in table.columns}, "fwd_ret_1": labels})
    result = conformal_prediction_intervals(table, "fwd_ret_1", alpha=0.2, warmup=50)
    rows = result.table
    assert rows["covered"][-1] is None and rows["upper"][-1] is not None
    # 50 residuals need 10 timestamps of 5 symbols, released one bar later
    assert rows["lower"][49] is None and rows["lower"][50] is not None
    assert result.coverage is not None and abs(result.coverage - 0.8) < 0.08


def _halted_predictions(n: int = 120, symbols: int = 5, seed: int = 8) -> Table:
    """Daily predictions of a one-bar label with its ``label_end_1``; S1 is halted on days
    40-59, so its day-39 label closes on day 60.  Each symbol's last label is not realised."""
    rng = random.Random(seed)
    names = ("symbol", "ts", "prediction", "fwd_ret_1", "label_end_1")
    cols: dict[str, list[object]] = {name: [] for name in names}
    for s in range(symbols):
        own = [d for d in range(n) if not (s == 1 and 40 <= d < 60)]
        for k, day in enumerate(own):
            y = rng.gauss(0, 0.02)
            end = own[k + 1] if k + 1 < len(own) else None
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(START + timedelta(days=day))
            cols["prediction"].append(y + rng.gauss(0, 0.01))
            cols["fwd_ret_1"].append(None if end is None else y)
            cols["label_end_1"].append(None if end is None else START + timedelta(days=end))
    return Table(cols)


def _renamed(table: Table, old: str, new: str) -> Table:
    return Table({(new if c == old else c): list(table[c]) for c in table.columns})


def test_panel_conformal_releases_a_halted_label_only_once_it_closes() -> None:
    table = _halted_predictions()
    run = partial(conformal_prediction_intervals, label="fwd_ret_1", alpha=0.2, warmup=30)
    bare = Table({c: list(table[c]) for c in table.columns if c != "label_end_1"})
    with pytest.raises(ValueError, match="'S1' has no row at"):
        run(bare)
    cut = START + timedelta(days=50)
    moved = table.to_dict()
    for k, end in enumerate(moved["label_end_1"]):
        if end is not None and end > cut:  # outcomes that close after the cut
            moved["fwd_ret_1"][k] = 1.0
    base, after = run(table).table, run(Table(moved)).table
    upto = sum(1 for t in base["ts"] if t <= cut)
    assert base["lower"][upto - 1] is not None
    for col in ("lower", "upper", "alpha_t"):
        assert list(base[col][:upto]) == list(after[col][:upto])
    assert list(base["upper"]) != list(after["upper"])


def test_panel_conformal_reads_label_ends_from_the_named_or_generic_column() -> None:
    table = _halted_predictions()
    run = partial(conformal_prediction_intervals, label="fwd_ret_1", alpha=0.2, warmup=30)
    base = run(table).table.to_dict()
    named = run(_renamed(table, "label_end_1", "known_at"), label_end="known_at")
    assert named.table.to_dict() == base
    assert run(_renamed(table, "label_end_1", "label_end")).table.to_dict() == base
    cols = table.to_dict()
    cols["label_end_1"][0] = None  # S0's first label is realised
    with pytest.raises(ValueError, match="row 0 has a 'fwd_ret_1' label but no 'label_end_1'"):
        run(Table(cols))
    # without a halt the label ends change nothing
    dense = _predictions(0.01, 3)
    ends = [t + timedelta(days=1) for t in dense["ts"]]  # type: ignore[operator]
    with_ends = Table({**{c: list(dense[c]) for c in dense.columns}, "label_end_1": ends})
    assert run(with_ends).table.to_dict() == run(dense).table.to_dict()


needs_numpy = pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None, reason="numpy is not installed"
)


@needs_numpy
def test_per_symbol_training_fits_one_model_per_symbol() -> None:
    import numpy as np

    from vietquant.ml import fit_predict_walk_forward

    class Least:
        def fit(self, x, y):
            self.coef = np.linalg.lstsq(x, y, rcond=None)[0]
            return self

        def predict(self, x):
            return x @ self.coef

    rng = random.Random(5)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "x": [], "fwd_ret_1": []}
    for i in range(200):
        for s, beta in (("UP", 1.0), ("DOWN", -1.0)):
            x = rng.gauss(0, 1)
            cols["symbol"].append(s)
            cols["ts"].append(START + timedelta(days=i))
            cols["x"].append(x)
            cols["fwd_ret_1"].append(beta * x)
    panel = Table(cols)
    kwargs = {"min_train": 50, "test_size": 50, "min_rows": 20}
    pooled = fit_predict_walk_forward(panel, ["x"], "fwd_ret_1", Least, **kwargs)
    per = fit_predict_walk_forward(panel, ["x"], "fwd_ret_1", Least, pooled=False, **kwargs)
    comparison = compare_predictions(per.predictions, pooled.predictions, "fwd_ret_1")
    assert comparison.r2_oos_a == pytest.approx(1.0)
    assert comparison.r2_oos_b < 0.1
    with pytest.raises(ValueError, match="pooled"):
        fit_predict_walk_forward(panel, ["x"], "fwd_ret_1", Least, pooled="no", **kwargs)
