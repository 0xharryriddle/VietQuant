"""OnlineManager parity with the walk-forward, causality of routine(), the model registry."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from mlmodels_support import START, H, make_panel

from vietquant.ml import (
    ModelRegistry,
    OnlineManager,
    RollingPlan,
    fit_predict_walk_forward,
    model_factory,
)
from vietquant.tables import Table

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
LABEL = f"fwd_ret_{H}"
FEATURES = ["x1", "x2"]
PLAN = RollingPlan(train_window=60, step=20, horizon=H, embargo=2)


def _wf(panel: Table, factory: Any, **extra: Any) -> Any:
    return fit_predict_walk_forward(
        panel, FEATURES, LABEL, factory, min_train=60, test_size=20, train_size=60, embargo=2,
        min_rows=20, **extra,
    )  # fmt: skip


def _manager(panel: Any, factory: Any, **extra: Any) -> OnlineManager:
    return OnlineManager(PLAN, panel, FEATURES, LABEL, factory, min_rows=20, **extra)


def _columns(table: Table) -> list[tuple[Any, ...]]:
    return list(zip(*(table[c] for c in table.columns), strict=True))


def _replay(manager: OnlineManager, panel: Table) -> Table:
    out: dict[str, list[Any]] = {}
    for now in sorted(set(panel["ts"])):  # type: ignore[type-var]
        signals = manager.routine(now)  # type: ignore[arg-type]
        for c in signals.columns:
            out.setdefault(c, []).extend(signals[c])
    return Table(out)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"scaler": "standard"},
        {"scaler": "robust", "recency_half_life": 15.0},
        {"pooled": False},
    ],
)
def test_simulate_equals_walk_forward_bitwise(extra: dict[str, Any]) -> None:
    panel = make_panel(n=160, symbols=4)
    wf = _wf(panel, model_factory("ridge"), **extra)
    sim = _manager(panel, model_factory("ridge"), **extra).simulate()
    assert sim.predictions.columns == wf.predictions.columns
    assert _columns(sim.predictions) == _columns(wf.predictions)  # exact floats, same order
    assert list(sim.folds["train_rows"]) == list(wf.folds["train_rows"])
    assert len(sim.predictions) > 300


def test_simulate_equals_walk_forward_for_a_nonlinear_model_and_weights() -> None:
    pytest.importorskip("lightgbm")
    panel = make_panel(n=140, symbols=3)
    weights = [1.0 + (i % 5) for i in range(len(panel))]
    panel = Table({**panel.to_dict(), "w": weights})
    factory = model_factory("lightgbm", n_estimators=15, num_leaves=4, min_child_samples=5)
    wf = _wf(panel, factory, sample_weight="w")
    sim = _manager(panel, factory, sample_weight="w").simulate()
    assert _columns(sim.predictions) == _columns(wf.predictions)


def test_routine_replay_reproduces_the_walk_forward_one_bar_at_a_time() -> None:
    panel = make_panel(n=150, symbols=4)
    wf = _wf(panel, model_factory("ridge"), scaler="standard")
    live = _replay(_manager(panel, model_factory("ridge"), scaler="standard"), panel)
    assert _columns(live) == _columns(wf.predictions)
    manager = _manager(panel, model_factory("ridge"))
    last = max(panel["ts"])  # type: ignore[type-var]
    assert len(manager.routine(last)) > 0
    assert len(manager.routine(last)) == 0  # nothing new on a repeated call


def test_routine_only_uses_data_available_at_now() -> None:
    panel = make_panel(n=150, symbols=3)
    cut = START + timedelta(days=100)

    def scrambled(now: Any) -> Table:
        """The honest panel up to ``now``, garbage afterwards, and unknown labels masked."""
        cols = panel.to_dict()
        for i, t in enumerate(cols["ts"]):
            if t > now:
                cols["x1"][i] = 1e6
                cols[LABEL][i] = 1e6
            elif t + timedelta(days=H) > now:
                cols[LABEL][i] = None  # a live label is unknown until its horizon has passed
        return Table(cols)

    honest = _replay(_manager(panel, model_factory("ridge")), panel)
    manager = _manager(scrambled, model_factory("ridge"))
    out: dict[str, list[Any]] = {}
    for now in sorted(set(panel["ts"])):  # type: ignore[type-var]
        if now > cut:  # type: ignore[operator]
            break
        for c, v in manager.routine(now).to_dict().items():  # type: ignore[arg-type]
            out.setdefault(c, []).extend(v)
    n = len(out["prediction"])
    assert n > 0
    assert out["prediction"] == list(honest["prediction"])[:n]
    assert out["ts"] == list(honest["ts"])[:n]


def test_available_at_gates_training_rows_and_matches_replay() -> None:
    panel = make_panel(n=150, symbols=3)
    lag = timedelta(days=2)
    panel = Table({**panel.to_dict(), "avail": [t + lag for t in panel["ts"]]})  # type: ignore[operator]
    sim = _manager(panel, model_factory("ridge"), available_at="avail").simulate()
    live = OnlineManager(
        PLAN, panel, FEATURES, LABEL, model_factory("ridge"), min_rows=20, available_at="avail"
    )
    out: dict[str, list[Any]] = {}
    for now in sorted(set(panel["avail"])):  # type: ignore[type-var]
        for c, v in live.routine(now).to_dict().items():  # type: ignore[arg-type]
            out.setdefault(c, []).extend(v)
    assert out["ts"] == list(sim.predictions["ts"])
    assert out["prediction"] == list(sim.predictions["prediction"])
    # rows available only after a block opens must not train it: nothing is trainable here
    late = Table({**panel.to_dict(), "avail": [t + timedelta(days=400) for t in panel["ts"]]})  # type: ignore[operator]
    stale = OnlineManager(
        PLAN, late, FEATURES, LABEL, model_factory("ridge"), min_rows=20, available_at="avail"
    )
    assert len(stale.routine(max(late["avail"]))) == 0  # type: ignore[arg-type]


def test_simulate_range_trims_and_skips_untouched_blocks() -> None:
    panel = make_panel(n=160, symbols=3)
    full = _manager(panel, model_factory("ridge")).simulate()
    start, end = START + timedelta(days=90), START + timedelta(days=119)
    part = _manager(panel, model_factory("ridge")).simulate(start, end)
    expected = [
        r
        for r in _columns(full.predictions)
        if start <= r[1] <= end  # type: ignore[operator]
    ]
    assert _columns(part.predictions) == expected
    assert len(part.folds) < len(full.folds)  # blocks outside the range were never trained
    # data after `end` cannot matter
    cols = panel.to_dict()
    for i, t in enumerate(cols["ts"]):
        if t > end:  # type: ignore[operator]
            cols["x1"][i] = -999.0
    again = _manager(Table(cols), model_factory("ridge")).simulate(start, end)
    assert _columns(again.predictions) == expected


def test_registry_is_content_addressed_and_persistent(tmp_path: Any) -> None:
    panel = make_panel(n=140, symbols=3)
    registry = ModelRegistry(tmp_path / "models")
    first = _manager(panel, model_factory("ridge"), registry=registry).simulate()
    fits = registry.fits
    assert fits == len(first.folds) and registry.hits == 0
    again = _manager(panel, model_factory("ridge"), registry=registry).simulate()
    assert registry.fits == fits and registry.hits == fits  # same data and recipe: cache hits
    assert _columns(again.predictions) == _columns(first.predictions)
    # a different recipe (alpha) or scaler is a different model
    _manager(panel, model_factory("ridge", alpha=5.0), registry=registry).simulate()
    assert registry.fits == 2 * fits
    # a fresh process-like registry reads the pickles back and gets bitwise-equal predictions
    reopened = ModelRegistry(tmp_path / "models")
    assert reopened.keys() == registry.keys()
    third = _manager(panel, model_factory("ridge"), registry=reopened).simulate()
    assert reopened.fits == 0 and reopened.hits == fits
    assert _columns(third.predictions) == _columns(first.predictions)
    entries = reopened.entries()
    assert len(entries) == 2 * fits and set(entries["train_rows"]) <= set(range(1, 10_000))
    meta = reopened.meta(registry.keys()[0])
    assert meta["features"] == FEATURES and meta["label"] == LABEL and "train_start" in meta
    # tampering with a stored model is detected
    key = registry.keys()[0]
    (tmp_path / "models" / f"{key}.pkl").write_bytes(b"garbage")
    with pytest.raises(ValueError, match="corrupt"):
        ModelRegistry(tmp_path / "models").get(key)
    with pytest.raises(KeyError):
        reopened.get("0" * 64)


def test_plan_and_input_validation() -> None:
    with pytest.raises(ValueError, match="train_window"):
        RollingPlan(0, 5, 1)
    with pytest.raises(ValueError, match="horizon"):
        RollingPlan(10, 5, -1)
    assert PLAN.block_start(59) is None and PLAN.block_start(60) == 60
    assert PLAN.block_start(79) == 60 and PLAN.block_start(80) == 80
    panel = make_panel(n=100, symbols=2)
    with pytest.raises(ValueError, match="missing column"):
        OnlineManager(PLAN, panel, ["nope"], LABEL, model_factory("ridge"))
    provider = OnlineManager(PLAN, lambda now: panel, FEATURES, LABEL, model_factory("ridge"))
    with pytest.raises(ValueError, match="needs a time"):
        provider.simulate()
    empty = _manager(panel, model_factory("ridge")).routine(START)  # before the first block
    assert len(empty) == 0
