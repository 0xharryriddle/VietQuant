"""ML kit: purged CV, walk-forward causality, model factories, evaluation, ML strategy."""

from __future__ import annotations

import importlib.util
import os
import random
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from vietquant import layers
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.core.domain import from_ns, to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import compute_features
from vietquant.ml import (
    MLSignalStrategy,
    OnlineManager,
    RollingPlan,
    available_models,
    evaluate_predictions,
    feature_importance,
    fit_predict_walk_forward,
    model_factory,
    purged_kfold,
    sample_windows,
    walk_forward_splits,
)
from vietquant.ml import models as models_module
from vietquant.ml.strategy import register_ml_signal
from vietquant.ml.torch_models import TORCH_MODELS
from vietquant.plugins import PluginError
from vietquant.tables import Table

H = 5
START = datetime(2020, 1, 1, tzinfo=UTC)

needs_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="the [ml] extra is not installed"
)
needs_lightgbm = pytest.mark.skipif(
    importlib.util.find_spec("lightgbm") is None, reason="the [ml] extra is not installed"
)


def make_panel(n: int = 160, symbols: int = 4, seed: int = 1, h: int = H) -> Table:
    """x1 predicts fwd_ret_h (plus noise); x2 is noise.  Rows by symbol then time."""
    rng = random.Random(seed)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "x1": [], "x2": [], f"fwd_ret_{h}": []}
    for s in range(symbols):
        for i in range(n):
            x1, x2 = rng.gauss(0, 1), rng.gauss(0, 1)
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(START + timedelta(days=i))
            cols["x1"].append(x1)
            cols["x2"].append(x2)
            cols[f"fwd_ret_{h}"].append(0.02 * x1 + rng.gauss(0, 0.01))
    return Table(cols)


# ------------------------------------------------------------------ cross-validation


def test_purged_kfold_never_trains_on_overlapping_labels() -> None:
    panel = make_panel()
    windows = sample_windows(panel, horizon=H)
    splits = purged_kfold(panel, n_splits=5, horizon=H, embargo=3)
    assert len(splits) == 5
    covered: list[int] = []
    for sp in splits:
        covered += sp.test
        assert sp.train and sp.test
        assert not set(sp.train) & set(sp.test)
        last = sp.test_end + H  # last label end of the test block (horizon rule)
        for i in sp.train:
            # label window [start, end] must not touch the test interval or any test label ...
            assert windows.end[i] < sp.test_start or windows.start[i] > last
            # ... and rows right after the last test label are embargoed
            assert not (sp.test_end < windows.start[i] <= last + 3)
        # every excluded row really is overlapping or embargoed (nothing purged needlessly)
        excluded = set(range(len(panel))) - set(sp.train) - set(sp.test)
        assert len(excluded) == sp.purged + sp.embargoed
        for i in excluded:
            overlaps = windows.start[i] <= last and windows.end[i] >= sp.test_start
            embargoed = last < windows.start[i] <= last + 3
            assert overlaps or embargoed
    assert sorted(covered) == list(range(len(panel)))  # each row tested exactly once
    # naive (no purge) would leak: the block right before each test block has overlap
    assert all(sp.purged >= H * 4 for sp in splits[1:])  # H timestamps x 4 symbols


def test_purged_kfold_label_end_column_overrides_horizon() -> None:
    panel = make_panel(n=40, symbols=2)
    ends = [t + timedelta(days=10) for t in panel["ts"]]  # type: ignore[operator]
    wide = Table({**panel.to_dict(), "known_at": ends})
    a = purged_kfold(wide, 4, label_end="known_at")
    b = purged_kfold(wide, 4, horizon=10)
    assert [s.train for s in a] == [s.train for s in b]


def test_walk_forward_splits_respect_purge_embargo_and_rolling() -> None:
    panel = make_panel(n=100, symbols=3)
    windows = sample_windows(panel, horizon=H)
    splits = list(walk_forward_splits(panel, min_train=40, test_size=20, horizon=H, embargo=2))
    assert [(s.test_start, s.test_end) for s in splits] == [(40, 59), (60, 79), (80, 99)]
    for sp in splits:
        assert all(windows.end[i] < sp.test_start - 2 for i in sp.train)
        assert all(sp.test_start <= windows.start[i] <= sp.test_end for i in sp.test)
    rolling = list(walk_forward_splits(panel, min_train=40, test_size=20, horizon=H, train_size=30))
    assert all(windows.start[i] >= sp.test_start - 30 for sp in rolling for i in sp.train)
    assert len(rolling[-1].train) < len(splits[-1].train)


def test_cv_rejects_bad_arguments() -> None:
    panel = make_panel(n=20, symbols=2)
    with pytest.raises(ValueError, match="n_splits"):
        purged_kfold(panel, 1, horizon=2)
    with pytest.raises(ValueError, match="horizon is required"):
        purged_kfold(panel, 3)
    with pytest.raises(ValueError, match="embargo"):
        purged_kfold(panel, 3, horizon=2, embargo=-1)
    with pytest.raises(ValueError, match="cannot form"):
        purged_kfold(panel, 50, horizon=2)
    with pytest.raises(ValueError, match="min_train"):
        list(walk_forward_splits(panel, min_train=20, test_size=5, horizon=2))
    with pytest.raises(ValueError, match="missing column 'ts'"):
        purged_kfold(Table({"a": [1, 2, 3]}), 2, horizon=1)


# ------------------------------------------------------------------ walk-forward


def _fit(panel: Table, **kw: object):  # type: ignore[no-untyped-def]
    args: dict[str, object] = {"min_train": 60, "test_size": 20, "embargo": 0, "min_rows": 20}
    args.update(kw)
    return fit_predict_walk_forward(
        panel,
        ["x1", "x2"],
        f"fwd_ret_{H}",
        model_factory("ridge", alpha=1.0),
        **args,  # type: ignore[arg-type]
    )


@needs_sklearn
def test_walk_forward_predictions_are_oos_and_informative() -> None:
    panel = make_panel()
    result = _fit(panel)
    preds = result.predictions
    assert preds.columns == ("symbol", "ts", "fold", "prediction", f"fwd_ret_{H}")
    assert min(preds["ts"]) == START + timedelta(days=60)  # nothing predicted before min_train
    assert len(preds) == 4 * 100
    ev = evaluate_predictions(preds, f"fwd_ret_{H}", quantiles=2)
    assert ev.ic_pooled is not None and ev.ic_pooled > 0.5
    assert ev.hit_rate is not None and ev.hit_rate > 0.7
    assert ev.ic_cross_sectional is not None and ev.ic_cross_sectional > 0.4
    assert ev.long_short_return is not None and ev.long_short_return > 0
    assert result.importance is not None and result.importance["feature"][0] == "x1"
    assert all(result.folds["trained"])


@needs_sklearn
def test_walk_forward_has_no_lookahead_when_the_future_is_perturbed() -> None:
    panel = make_panel()
    base = _fit(panel).predictions
    cutoff = 100  # timeline ordinal T
    ts = panel["ts"]
    label = f"fwd_ret_{H}"
    rng = random.Random(99)
    cols = panel.to_dict()
    for i, t in enumerate(ts):
        ordinal = (t - START).days  # type: ignore[operator]
        if ordinal > cutoff:  # the future: features change
            cols["x1"][i] = rng.gauss(0, 5)
            cols["x2"][i] = rng.gauss(0, 5)
        if ordinal + H > cutoff:  # labels realised after the cutoff change
            cols[label][i] = rng.gauss(0, 1)
    perturbed = _fit(Table(cols)).predictions
    stamp = START + timedelta(days=cutoff)

    def upto(table: Table) -> dict[tuple[object, object], float]:
        return {
            (s, t): p
            for s, t, p in zip(table["symbol"], table["ts"], table["prediction"], strict=True)
            if t <= stamp  # type: ignore[operator]
        }

    before, after = upto(base), upto(perturbed)
    assert before and before == after
    # sanity: the perturbation is visible after the cutoff, so the test can fail
    assert [p for t, p in zip(base["ts"], base["prediction"], strict=True) if t > stamp] != [
        p for t, p in zip(perturbed["ts"], perturbed["prediction"], strict=True) if t > stamp
    ]


@needs_sklearn
def test_walk_forward_embargo_and_gaps_in_features() -> None:
    panel = make_panel(n=120, symbols=3)
    cols = panel.to_dict()
    cols["x2"][70] = None  # one test row without a feature gets no prediction
    result = _fit(Table(cols), embargo=4)
    assert len(result.predictions) == 3 * 60 - 1
    assert (
        result.folds["train_rows"][0] < _fit(Table(cols)).folds["train_rows"][0]
    )  # embargo drops rows
    with pytest.raises(ValueError, match="no fold had enough"):
        _fit(panel, min_rows=10_000)
    with pytest.raises(ValueError, match="missing column"):
        fit_predict_walk_forward(
            panel, ["nope"], f"fwd_ret_{H}", model_factory("ridge"), min_train=60, test_size=20
        )
    with pytest.raises(ValueError, match="cannot infer"):
        fit_predict_walk_forward(
            Table({**panel.to_dict(), "y": panel[f"fwd_ret_{H}"]}),
            ["x1"],
            "y",
            model_factory("ridge"),
            min_train=60,
            test_size=20,
        )


class _Constant:
    def fit(self, x: Any, y: Any, **_: Any) -> _Constant:
        return self

    def predict(self, x: Any) -> list[float]:
        return [0.0] * len(x)


def test_a_horizon_shorter_than_the_label_window_is_refused() -> None:
    # fwd_ret_5 needs 5 bars of purging; horizon=1 would train on labels that overlap the test.
    panel = make_panel(n=60, symbols=1)
    with pytest.raises(ValueError, match="horizon 1 is shorter than the 5-bar window"):
        fit_predict_walk_forward(
            panel, ["x1"], f"fwd_ret_{H}", _Constant, min_train=20, test_size=10, horizon=1
        )
    pytest.importorskip("numpy")
    options: dict[str, Any] = dict(
        label_end=None, min_rows=1, pooled=True, scaler=None, sample_weight=None,
        recency_half_life=None, available_at=None,
    )  # fmt: skip
    for horizon in (None, H, H + 2):
        run = models_module._Run(
            panel, ["x1"], f"fwd_ret_{H}", _Constant, horizon=horizon, **options
        )
        assert run.windows.end[0] - run.windows.start[0] == (horizon or H)


# ------------------------------------------------------------------ models


@needs_lightgbm
@needs_sklearn
def test_model_factories_fit_and_report_importance() -> None:
    panel = make_panel(n=120, symbols=3)
    x = [[a, b] for a, b in zip(panel["x1"], panel["x2"], strict=True)]
    y = list(panel[f"fwd_ret_{H}"])
    assert set(available_models()) >= {"ridge", "lasso", "random_forest", "lightgbm"}
    ridge = model_factory("ridge", alpha=0.1)()
    ridge.fit(x, y)
    imp = feature_importance(ridge, ["x1", "x2"])
    assert imp["feature"][0] == "x1" and imp["importance"][0] > 5 * imp["importance"][1]
    assert model_factory("ridge")() is not model_factory("ridge")()  # a fresh model each call

    gbm_factory = model_factory("lightgbm", n_estimators=20, num_leaves=4, min_child_samples=5)
    first, second = gbm_factory(), gbm_factory()
    first.fit(x, y)
    second.fit(x, y)
    assert list(first.predict(x)) == list(second.predict(x))  # deterministic
    gbm_imp = feature_importance(first, ["x1", "x2"])
    assert gbm_imp["feature"][0] == "x1"

    with pytest.raises(ValueError, match="unknown sklearn model"):
        model_factory("alchemy")
    with pytest.raises(ValueError, match="invalid parameters"):
        model_factory("ridge", bogus=1)
    with pytest.raises(ValueError, match="neither"):
        feature_importance(object(), ["x1"])


@needs_lightgbm
def test_lightgbm_walk_forward_end_to_end() -> None:
    result = fit_predict_walk_forward(
        make_panel(n=120, symbols=3),
        ["x1", "x2"],
        f"fwd_ret_{H}",
        model_factory("lightgbm", n_estimators=15, num_leaves=4, min_child_samples=5),
        min_train=60,
        test_size=30,
        min_rows=20,
    )
    ev = evaluate_predictions(result.predictions, f"fwd_ret_{H}")
    assert ev.ic_pooled is not None and ev.ic_pooled > 0.3


def test_evaluate_rejects_unlabelled_predictions() -> None:
    table = Table({"symbol": ["A"], "ts": [START], "prediction": [0.1], "fwd_ret_5": [None]})
    with pytest.raises(ValueError, match="no prediction has a realised label"):
        evaluate_predictions(table, "fwd_ret_5")
    with pytest.raises(ValueError, match="missing column"):
        evaluate_predictions(Table({"symbol": ["A"]}), "fwd_ret_5")


def test_hit_rate_of_a_classifier_uses_the_half_threshold() -> None:
    stamps = [START] * 3 + [START + timedelta(days=1)] * 3
    symbols = ["A", "B", "C"] * 2

    def hit(pred: list[float], label: list[float]) -> float | None:
        table = Table({"symbol": symbols, "ts": stamps, "prediction": pred, "y": label})
        return evaluate_predictions(table, "y", horizon=1).hit_rate

    # P(up) against 0/1 labels, hits counted by hand: 0.9/1 yes, 0.2/1 no, 0.6/0 no, 0.4/0 yes,
    # 0.7/1 yes, 0.1/0 yes.  The sign rule would call every row with label 1 a hit (1.0).
    assert hit([0.9, 0.2, 0.6, 0.4, 0.7, 0.1], [1, 1, 0, 0, 1, 0]) == pytest.approx(4 / 6)
    # Returns keep the sign rule: + vs + yes, - vs + no, + vs - no; zero rows are skipped.
    assert hit([0.5, -0.2, 0.3, 0.0, 0.1, 0.4], [0.01, 0.02, -0.03, 0.05, 0.0, 0.02]) == (
        pytest.approx(2 / 4)
    )


# ------------------------------------------------------------------ halted and suspended symbols

HALTED_DAYS = {
    "S0": list(range(150)),
    "S1": [d for d in range(150) if not 60 <= d < 90],  # suspended for 30 days
    "S2": [d for d in range(150) if (d // 5) % 2 == 0],  # halted 5 days in every 10
}
EMBARGO = 2
Row = tuple[str, datetime, datetime | None]


def _halted_panel() -> tuple[Table, dict[float, Row]]:
    """A panel shaped like ``compute_features`` output (every bar, unlabelled tails kept) and,
    keyed by the row's unique ``x1``, its symbol, time and the close ``H`` own bars later."""
    rng = random.Random(7)
    label, end_col = f"fwd_ret_{H}", f"label_end_{H}"
    cols: dict[str, list[object]] = {k: [] for k in ("symbol", "ts", "x1", "x2", label, end_col)}
    rows: dict[float, Row] = {}
    for symbol, own in HALTED_DAYS.items():
        for i, day in enumerate(own):
            ts = START + timedelta(days=day)
            end = START + timedelta(days=own[i + H]) if i + H < len(own) else None
            x1 = rng.gauss(0, 1)
            cols["symbol"].append(symbol)
            cols["ts"].append(ts)
            cols["x1"].append(x1)
            cols["x2"].append(rng.gauss(0, 1))
            cols[label].append(None if end is None else 0.02 * x1 + rng.gauss(0, 0.01))
            cols[end_col].append(end)
            rows[x1] = (symbol, ts, end)
    return Table(cols), rows


def _spy(np: Any) -> tuple[type, list[Any]]:
    """A model class recording the ``x1`` of the rows each instance is fitted on and scores."""
    made: list[Any] = []

    class Spy:
        def __init__(self) -> None:
            self.train: list[float] = []
            self.test: list[float] = []
            made.append(self)

        def fit(self, X: Any, y: Any) -> Spy:
            self.train = [float(v) for v in np.asarray(X)[:, 0]]
            return self

        def predict(self, X: Any) -> Any:
            self.test.extend(float(v) for v in np.asarray(X)[:, 0])
            return np.asarray(X, dtype=float)[:, 0]

    return Spy, made


def _assert_labels_known_before_each_block(made: list[Any], rows: dict[float, Row]) -> None:
    """Oracle: every training label closed ``EMBARGO`` days before its model's first test day
    (S0 trades every day, so timeline ordinals are days)."""
    fitted = [m for m in made if m.train and m.test]
    assert len(fitted) >= 4
    stretched = 0
    for m in fitted:
        opens = min(rows[x][1] for x in m.test)
        cutoff = opens - timedelta(days=EMBARGO)
        for x in m.train:
            _, ts, end = rows[x]
            assert ts < opens and end is not None and end < cutoff
        # rows that H panel timestamps would wrongly call known: the check above can fail
        stretched += sum(
            1 for _, ts, end in rows.values() if end and ts + timedelta(days=H) < cutoff <= end
        )
    assert stretched > 0
    assert {rows[x][0] for m in fitted for x in m.train} == set(HALTED_DAYS)


def test_walk_forward_trains_halted_symbols_only_on_labels_known_before_the_block() -> None:
    np = pytest.importorskip("numpy")
    panel, rows = _halted_panel()
    spy, made = _spy(np)
    fit_predict_walk_forward(
        panel, ["x1", "x2"], f"fwd_ret_{H}", spy, min_train=40, test_size=20, embargo=EMBARGO,
        min_rows=20,
    )  # fmt: skip
    _assert_labels_known_before_each_block(made, rows)


def test_online_routine_trains_halted_symbols_only_on_labels_known_before_the_block() -> None:
    np = pytest.importorskip("numpy")
    panel, rows = _halted_panel()
    spy, made = _spy(np)
    plan = RollingPlan(train_window=40, step=20, horizon=H, embargo=EMBARGO)
    manager = OnlineManager(plan, panel, ["x1", "x2"], f"fwd_ret_{H}", spy, min_rows=20)
    for day in range(150):  # one bar at a time, as in live use
        manager.routine(START + timedelta(days=day))
    _assert_labels_known_before_each_block(made, rows)


def test_walk_forward_refuses_label_windows_it_cannot_know() -> None:
    np = pytest.importorskip("numpy")
    panel, _ = _halted_panel()
    spy, _ = _spy(np)
    args: dict[str, Any] = {"min_train": 40, "test_size": 20, "min_rows": 20}
    bare = Table({c: panel[c] for c in panel.columns if c != f"label_end_{H}"})
    with pytest.raises(ValueError, match="'S1' has no row at"):
        fit_predict_walk_forward(bare, ["x1", "x2"], f"fwd_ret_{H}", spy, **args)
    plan = RollingPlan(train_window=40, step=20, horizon=H)
    with pytest.raises(ValueError, match="'S1' has no row at"):
        OnlineManager(plan, bare, ["x1", "x2"], f"fwd_ret_{H}", spy, min_rows=20)
    cols = panel.to_dict()
    cols[f"label_end_{H}"][0] = None  # the first row of S0 keeps its label
    with pytest.raises(ValueError, match="row 0 has a 'fwd_ret_5' label but no 'label_end_5'"):
        fit_predict_walk_forward(Table(cols), ["x1", "x2"], f"fwd_ret_{H}", spy, **args)


def test_walk_forward_reads_a_generic_label_end_for_a_custom_label() -> None:
    np = pytest.importorskip("numpy")
    panel, rows = _halted_panel()
    cols = panel.to_dict()
    cols["y"], cols["label_end"] = cols.pop(f"fwd_ret_{H}"), cols.pop(f"label_end_{H}")
    spy, made = _spy(np)
    fit_predict_walk_forward(
        Table(cols), ["x1", "x2"], "y", spy, horizon=H, min_train=40, test_size=20,
        embargo=EMBARGO, min_rows=20,
    )  # fmt: skip
    _assert_labels_known_before_each_block(made, rows)
    cols["label_end"][0] = None  # the first row of S0 keeps its label
    with pytest.raises(ValueError, match="row 0 has a 'y' label but no 'label_end'"):
        fit_predict_walk_forward(
            Table(cols), ["x1", "x2"], "y", spy, horizon=H, min_train=40, test_size=20,
            min_rows=20,
        )  # fmt: skip


# ------------------------------------------------------------------ strategy


def _universe(n_symbols: int = 3, periods: int = 160) -> tuple[MarketData, dict]:  # type: ignore[type-arg]
    instruments, bars = synthetic_universe(
        [f"S{i}" for i in range(n_symbols)], start=START, periods=periods, seed=5
    )
    return MarketData.from_bars(bars), instruments


def _predictions(data: MarketData, seed: int = 4) -> Table:
    rng = random.Random(seed)
    rows: dict[str, list[object]] = {"symbol": [], "ts": [], "prediction": []}
    for symbol in data.symbols:
        for ts_ns in data.series(symbol, "close")[0]:
            rows["symbol"].append(symbol)
            rows["ts"].append(from_ns(ts_ns))
            rows["prediction"].append(rng.gauss(0, 1))
    return Table(rows)


def test_ml_signal_strategy_trades_and_is_causal() -> None:
    data, instruments = _universe()
    config = BacktestConfig(initial_cash=Decimal(100_000))
    preds = _predictions(data)
    base = run_backtest(
        data,
        instruments,
        MLSignalStrategy(preds, mode="rank", top=1, bottom=1, long_only=False),
        config,
    )
    assert base.fills

    # Perturb every prediction stamped after T; the equity curve up to T must not change
    # (orders fill on the next bar, so equity at T already depends only on predictions <= T-1).
    cutoff_ns = data.timeline[100]
    cols = preds.to_dict()
    for i, t in enumerate(cols["ts"]):
        if to_ns(t) > cutoff_ns:  # type: ignore[arg-type]
            cols["prediction"][i] = -float(cols["prediction"][i])  # type: ignore[arg-type]
    other = run_backtest(
        data,
        instruments,
        MLSignalStrategy(Table(cols), mode="rank", top=1, bottom=1, long_only=False),
        config,
    )
    upto = sum(1 for t in base.timestamps if t <= cutoff_ns)
    assert upto > 50
    assert base.equity[:upto] == other.equity[:upto]
    assert base.equity != other.equity  # and the perturbation does matter afterwards


def test_ml_signal_ignores_predictions_without_a_bar_and_uses_exact_stamp() -> None:
    data, instruments = _universe(1, 60)
    config = BacktestConfig(initial_cash=Decimal(100_000))
    off_grid = Table(
        {
            "symbol": ["S0", "S0"],
            "ts": [START + timedelta(hours=7), START + timedelta(days=3, hours=1)],
            "prediction": [5.0, 5.0],
        }
    )
    result = run_backtest(data, instruments, MLSignalStrategy(off_grid), config)
    assert not result.fills  # stamps match no bar close, so nothing is ever traded

    on_grid = Table({"symbol": ["S0"], "ts": [START + timedelta(days=10)], "prediction": [1.0]})
    result = run_backtest(data, instruments, MLSignalStrategy(on_grid), config)
    assert len(result.fills) == 1
    assert result.fills[0].ts_ns > to_ns(START + timedelta(days=10))  # executes on a later bar


def test_ml_signal_validation_and_registration(tmp_path) -> None:  # type: ignore[no-untyped-def]
    good = Table({"symbol": ["A"], "ts": [START], "prediction": [0.1]})
    with pytest.raises(ValueError, match="exactly one"):
        MLSignalStrategy()
    with pytest.raises(ValueError, match="exactly one"):
        MLSignalStrategy(good, predictions_file="x.csv")
    with pytest.raises(ValueError, match="mode"):
        MLSignalStrategy(good, mode="vote")
    with pytest.raises(ValueError, match="finite"):
        MLSignalStrategy(Table({"symbol": ["A"], "ts": [START], "prediction": [float("nan")]}))
    with pytest.raises(ValueError, match="duplicate"):
        MLSignalStrategy(
            Table({"symbol": ["A", "A"], "ts": [START, START], "prediction": [1.0, 2.0]})
        )
    with pytest.raises(ValueError, match="missing column 'prediction'"):
        MLSignalStrategy(Table({"symbol": ["A"], "ts": [START]}))

    csv_path = tmp_path / "p.csv"
    csv_path.write_text("symbol,ts,prediction\nS0,2020-01-05T00:00:00Z,0.5\n")
    strategy = MLSignalStrategy(predictions_file=str(csv_path))
    assert strategy.params["predictions_file"] == str(csv_path)
    assert len(str(strategy.params["predictions_sha256"])) == 64

    from vietquant import lab
    from vietquant.plugins import strategies

    register_ml_signal()
    register_ml_signal()  # idempotent
    try:
        run = lab.run_backtest_config(
            {
                "data": {"synthetic": {"symbols": ["S0"], "periods": 40, "seed": 2}},
                "strategy": {"name": "ml_signal", "params": {"predictions_file": str(csv_path)}},
            }
        )
        assert run.summary["strategy"]["name"] == "ml_signal"
    finally:
        if "ml_signal" in strategies._registered:
            strategies.unregister("ml_signal")


@needs_sklearn
def test_features_panel_integration() -> None:
    data, _ = _universe(4, 220)
    panel = compute_features(data, ["returns:1", "rsi:14", "momentum:20:1"], horizons=[1, 5])
    result = fit_predict_walk_forward(
        panel,
        ["returns_1", "rsi_14", "momentum_20_1"],
        "fwd_ret_5",
        model_factory("ridge", alpha=10.0),
        min_train=100,
        test_size=40,
        embargo=1,
        min_rows=50,
    )
    assert min(result.predictions["ts"]) == from_ns(data.timeline[100])
    ev = evaluate_predictions(result.predictions, "fwd_ret_5")
    assert ev.n == len([y for y in result.predictions["fwd_ret_5"] if y is not None])


class Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def fit(self, X: object, y: object) -> Constant:
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        return [self.value] * len(X)


def constant_builder(value: float = 0.0):
    return lambda: Constant(value)


def test_ml_models_slot_lists_the_builtin_names_without_importing_them() -> None:
    registry = layers.slot("ml_models")
    assert registry is models_module.models
    old = (
        *models_module._SKLEARN,
        *models_module._BOOSTED,
        *models_module._QUANTILE,
        *models_module._ENSEMBLES,
        *TORCH_MODELS,
    )
    assert len(old) == 33 and registry.known() == set(old)
    code = (
        "import sys\n"
        "from vietquant.ml.models import available_models, models\n"
        "assert len(models.names()) == len(list(models.describe())) == 33\n"
        f"assert available_models() == {old!r}\n"
        "loaded = {m.split('.')[0] for m in sys.modules}\n"
        "assert not loaded & {'sklearn', 'lightgbm', 'xgboost', 'catboost', 'torch'}, loaded\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("VIETQUANT_")}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr


def test_plugged_model_is_built_by_model_factory(monkeypatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("ml_models", "constant_model", constant_builder)
    try:
        assert available_models()[-1] == "constant_model"
        factory = model_factory("constant_model", value=2.5)
        assert factory() is not factory()
        assert factory().fit([[0.0]], [1.0]).predict([[0.0], [1.0]]) == [2.5, 2.5]
        with pytest.raises(TypeError):
            model_factory("constant_model", bogus=1)
    finally:
        layers.unplug("ml_models", "constant_model")
    with pytest.raises(ValueError, match="unknown sklearn model"):
        model_factory("constant_model")


@pytest.mark.parametrize(
    ("name", "package", "missing"),
    [
        ("ridge", "sklearn", "scikit-learn is required"),
        ("quantile_gbr", "sklearn", "scikit-learn is required"),
        ("lightgbm_clf", "lightgbm", "lightgbm is required"),
        ("gru", "torch", "torch is required"),
    ],
)
def test_switched_off_model_is_refused_until_enabled(monkeypatch, name, package, missing) -> None:
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("ml_models", name)
    try:
        assert name not in available_models()
        with pytest.raises(PluginError, match="switched off"):
            model_factory(name)
        if name == "ridge":
            with pytest.raises(PluginError, match="switched off"):
                models_module.sklearn_factory(name)
    finally:
        layers.enable("ml_models", name)
    assert name in available_models()
    if importlib.util.find_spec(package) is None:
        with pytest.raises(ModuleNotFoundError, match=missing):
            model_factory(name)
    else:
        assert callable(model_factory(name))


def test_ml_models_slot_refuses_objects_that_are_not_builders(monkeypatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    for value in (3, "ridge", Constant(1.0)):
        with pytest.raises(PluginError, match="is not a callable builder"):
            layers.plug("ml_models", "wrong_model", value)
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("ml_models", "gru", constant_builder)
    assert "wrong_model" not in available_models()
