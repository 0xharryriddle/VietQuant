from __future__ import annotations

import copy
import json
from bisect import bisect_right
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.backtest.strategy import BuyAndHold, Context, Strategy
from vietquant.core.domain import to_ns
from vietquant.lab import LabConfigError, backtest_config, run_backtest_config
from vietquant.regimes import REGIME_LABELS, RegimeGatedStrategy, RegimeSpec, classify_regimes
from vietquant.viz.dashboard import validate_payload

SPEC = {
    "vol_window": 10,
    "dir_window": 10,
    "percentile_window": 60,
    "vol_quantile": 0.5,
    "dir_quantile": 0.5,
    "hysteresis": 0.05,
    "min_duration": 3,
}
BASE: dict[str, Any] = {
    "data": {"synthetic": {"symbols": ["IDX", "TECH"], "periods": 600, "seed": 7}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 30}},
    "benchmark": "IDX",
    "regime": {
        "symbol": "IDX",
        "spec": SPEC,
        "mode": "filter",
        "allow": ["trend_quiet", "trend_volatile"],
    },
}
ALLOWED = {"trend_quiet", "trend_volatile"}


def config(**regime: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(BASE)
    cfg["regime"].update(regime)
    return cfg


def gross(run: Any) -> list[float]:
    return [sum(abs(w) for w in weights.values()) for weights in run.result.weights]


def known_labels(run: Any) -> list[str | None]:
    """Regime known at the close of each result timestamp (shift 1: orders fill next bar)."""
    result = classify_regimes(run.data, "IDX", RegimeSpec.from_dict(SPEC))
    by_ts = {to_ns(t): label for t, label in zip(result.table["ts"], result.labels, strict=True)}
    return [by_ts[t] for t in run.result.timestamps]


@pytest.fixture(scope="module")
def filtered() -> Any:
    return run_backtest_config(config())


def test_run_exposes_market_data(filtered: Any) -> None:
    assert filtered.data.symbols == ("IDX", "TECH")
    assert len(filtered.data.timeline) == 600


def test_filter_mode_is_flat_one_bar_after_regime_turns(filtered: Any) -> None:
    labels, exposure = known_labels(filtered), gross(filtered)
    blocked = [i for i in range(1, len(labels)) if labels[i - 1] not in ALLOWED]
    assert len(blocked) > 50 and len(blocked) < len(labels) - 100  # both states are exercised
    assert all(exposure[i] == 0.0 for i in blocked)
    assert any(exposure[i] > 0.0 for i in range(1, len(labels)) if labels[i - 1] in ALLOWED)


def test_filter_mode_never_adds_exposure_in_disallowed_regimes(filtered: Any) -> None:
    labels = known_labels(filtered)
    stamp_index = {t: i for i, t in enumerate(filtered.result.timestamps)}
    for fill in filtered.result.fills:
        i = stamp_index[fill.ts_ns]
        if i >= 1 and labels[i - 1] not in ALLOWED:
            assert fill.side.value == "sell"  # long-only book: only reductions


def test_gated_strategy_trades_less_than_the_unfiltered_one(filtered: Any) -> None:
    summary = filtered.summary["regime"]
    exposure = summary["exposure"]
    assert exposure["gated_time_in_market"] < exposure["unfiltered_time_in_market"]
    assert exposure["gated_mean_gross"] < exposure["unfiltered_mean_gross"]
    assert summary["mode"] == "filter" and summary["allow"] == sorted(ALLOWED)
    assert sum(summary["time_share"].values()) == pytest.approx(1.0)
    perf = {row["regime"]: row for row in summary["performance"]}
    assert set(perf) <= set(REGIME_LABELS)
    assert sum(row["bars"] for row in perf.values()) > 400
    json.dumps(filtered.summary, allow_nan=False)


def test_gated_run_differs_from_plain_run_and_reports_wrapper_name(filtered: Any) -> None:
    plain_cfg = copy.deepcopy(BASE)
    del plain_cfg["regime"]
    plain = run_backtest_config(plain_cfg)
    assert plain.result.equity != filtered.result.equity
    assert filtered.result.strategy_name == "sma_crossover+regime"
    assert filtered.result.strategy_params["mode"] == "filter"
    assert "regime" not in plain.payload and "regime" not in plain.summary


def test_regime_payload_is_valid(filtered: Any) -> None:
    payload = filtered.payload["regime"]
    validate_payload(filtered.payload)
    assert payload["symbol"] == "IDX" and payload["labels"] == list(REGIME_LABELS)
    assert len(payload["t"]) == len(payload["regime"]) == len(payload["vol_pct"]) == 600
    json.dumps(filtered.payload, allow_nan=False)
    broken = copy.deepcopy(filtered.payload)
    broken["regime"]["dir_pct"] = broken["regime"]["dir_pct"][:-1]
    with pytest.raises(ValueError, match="regime"):
        validate_payload(broken)
    broken = copy.deepcopy(filtered.payload)
    broken["regime"]["regime"][3] = 5
    with pytest.raises(ValueError, match="regime"):
        validate_payload(broken)


def test_size_mode_scales_gross_exposure() -> None:
    plain_cfg = copy.deepcopy(BASE)
    del plain_cfg["regime"]
    plain = run_backtest_config(plain_cfg)
    half = run_backtest_config(_size_config(0.5))
    labels = known_labels(half)
    ratios = sorted(
        g / p
        for i, (g, p) in enumerate(zip(gross(half), gross(plain), strict=True))
        if i >= 1 and labels[i - 1] is not None and p > 0 and g > 0
    )
    assert len(ratios) > 100
    median = ratios[len(ratios) // 2]
    assert 0.4 < median < 0.6
    assert max(gross(half)) <= max(gross(plain)) * 0.65
    assert half.summary["regime"]["mode"] == "size"


def _size_config(size: float) -> dict[str, Any]:
    cfg = copy.deepcopy(BASE)
    cfg["regime"] = {
        "symbol": "IDX",
        "spec": SPEC,
        "mode": "size",
        "sizes": dict.fromkeys(REGIME_LABELS, size),
    }
    return cfg


def test_size_mode_with_full_size_matches_plain_after_warmup() -> None:
    full = run_backtest_config(_size_config(1.0))
    plain_cfg = copy.deepcopy(BASE)
    del plain_cfg["regime"]
    plain = run_backtest_config(plain_cfg)
    labels = known_labels(full)
    first = next(i for i, x in enumerate(labels) if x is not None) + 2
    # after warm-up the gate holds the same intent as the unfiltered strategy
    assert gross(full)[-1] == pytest.approx(gross(plain)[-1], rel=0.05)
    assert first < 600


def test_size_mode_sizes_by_regime() -> None:
    sizes = {"trend_quiet": 1.0, "trend_volatile": 0.5, "range_quiet": 0.25, "range_volatile": 0.0}
    cfg = copy.deepcopy(BASE)
    cfg["regime"] = {"symbol": "IDX", "spec": SPEC, "mode": "size", "sizes": sizes}
    run = run_backtest_config(cfg)
    labels, exposure = known_labels(run), gross(run)
    for i in range(1, len(labels)):
        if labels[i - 1] == "range_volatile":
            assert exposure[i] == 0.0
    assert max(exposure) > 0


def test_gate_restores_inner_intent_when_regime_returns(filtered: Any) -> None:
    # exposure resumes after being blocked even though SMA crossover only trades on signal change
    labels, exposure = known_labels(filtered), gross(filtered)
    resumed = [
        i
        for i in range(2, len(labels))
        if labels[i - 1] in ALLOWED and labels[i - 2] not in ALLOWED and exposure[i] > 0
    ]
    assert resumed


# ----------------------------------------------------------------------------- config errors


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda c: c["regime"].update(bogus=1), "bogus"),
        (lambda c: c["regime"].update(symbol="NOPE"), "regime.symbol"),
        (lambda c: c["regime"].update(mode="scale"), "regime.mode"),
        (lambda c: c["regime"].pop("allow"), "regime.allow"),
        (lambda c: c["regime"].update(allow=[]), "regime.allow"),
        (lambda c: c["regime"].update(allow=["sideways"]), "regime.allow"),
        (lambda c: c["regime"].update(sizes={"trend_quiet": 1}), "regime.sizes"),
        (lambda c: c["regime"]["spec"].update(vol_quantile=2.0), "vol_quantile"),
        (lambda c: c["regime"]["spec"].update(nonsense=1), "nonsense"),
        (lambda c: c["regime"]["spec"].update(shift=0), "shift"),
        (lambda c: c["regime"].update(spec=[1]), "regime.spec"),
        (lambda c: c.update(sweep={"x": {"param": "fast", "values": [5]}}), "sweep"),
        (lambda c: c.update(regime="filter"), "regime must be an object"),
    ],
)
def test_invalid_regime_config_names_the_field(mutate: Any, needle: str) -> None:
    cfg = copy.deepcopy(BASE)
    mutate(cfg)
    with pytest.raises(LabConfigError, match=needle):
        run_backtest_config(cfg)


@pytest.mark.parametrize(
    ("sizes", "needle"),
    [
        ({**dict.fromkeys(REGIME_LABELS, 1.0), "range_quiet": 1.5}, "regime.sizes.range_quiet"),
        ({**dict.fromkeys(REGIME_LABELS, 1.0), "range_quiet": "big"}, "regime.sizes.range_quiet"),
        ({**dict.fromkeys(REGIME_LABELS, 1.0), "chop": 1.0}, "unknown keys"),
    ],
)
def test_invalid_sizes_rejected(sizes: dict, needle: str) -> None:
    cfg = copy.deepcopy(BASE)
    cfg["regime"] = {"symbol": "IDX", "spec": SPEC, "mode": "size", "sizes": sizes}
    with pytest.raises(LabConfigError, match=needle):
        run_backtest_config(cfg)


def test_allow_and_sizes_are_mode_specific() -> None:
    cfg = copy.deepcopy(BASE)
    cfg["regime"]["sizes"] = dict.fromkeys(REGIME_LABELS, 1.0)
    with pytest.raises(LabConfigError, match="regime.sizes"):
        run_backtest_config(cfg)
    cfg = _size_config(1.0)
    cfg["regime"]["allow"] = ["trend_quiet"]
    with pytest.raises(LabConfigError, match="regime.allow"):
        run_backtest_config(cfg)


def test_full_sample_spec_is_allowed_but_warns() -> None:
    cfg = copy.deepcopy(BASE)
    cfg["regime"]["spec"]["full_sample"] = True
    run = run_backtest_config(cfg)
    assert run.summary["regime"]["look_ahead"] is True
    assert any("look-ahead" in w for w in run.summary["warnings"])
    assert run.payload["regime"]["look_ahead"] is True


# ----------------------------------------------------------------------------- wrapper


def test_wrapper_rejects_bad_arguments() -> None:
    inner = BuyAndHold()
    ts, labels = [0, 1], ["trend_quiet", None]
    with pytest.raises(ValueError, match="shift"):
        RegimeGatedStrategy(inner, ts, labels, allow=["trend_quiet"], shift=0)
    with pytest.raises(ValueError, match="mode"):
        RegimeGatedStrategy(inner, ts, labels, mode="half")
    with pytest.raises(ValueError, match="allow"):
        RegimeGatedStrategy(inner, ts, labels, allow=["nope"])
    with pytest.raises(ValueError, match="equal length"):
        RegimeGatedStrategy(inner, ts, labels[:1], allow=["trend_quiet"])
    with pytest.raises(ValueError, match="sizes"):
        RegimeGatedStrategy(inner, ts, labels, mode="size", sizes={"trend_quiet": 1.0})
    with pytest.raises(ValueError, match="sizes"):
        RegimeGatedStrategy(
            inner, ts, labels, mode="size", sizes={**dict.fromkeys(REGIME_LABELS, 2.0)}
        )


def test_wrapper_regime_lookup_uses_closed_bar_and_shift() -> None:
    inner = BuyAndHold()
    ts = [10, 20, 30]
    labels = ["trend_quiet", "range_quiet", "trend_volatile"]
    gate = RegimeGatedStrategy(inner, ts, labels, allow=["trend_quiet"], shift=1)
    assert gate.regime_at(5) is None
    assert gate.regime_at(10) == "trend_quiet"
    assert gate.regime_at(25) == "range_quiet"
    assert gate.scale_for("trend_quiet") == 1.0 and gate.scale_for("range_quiet") == 0.0
    assert gate.scale_for(None) == 0.0
    lagged = RegimeGatedStrategy(inner, ts, labels, allow=["trend_quiet"], shift=2)
    assert lagged.regime_at(20) == "trend_quiet"  # one extra bar of lag


def test_wrapper_gates_buy_and_hold_orders() -> None:
    # BuyAndHold issues one target; the gate defers it until the regime allows it.
    from datetime import UTC, datetime

    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.data.bars import MarketData, synthetic_universe

    instruments, bars = synthetic_universe(
        ["IDX"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=40, seed=2
    )
    data = MarketData.from_bars(bars)
    stamps = list(data.timeline)
    labels = ["range_quiet"] * 20 + ["trend_quiet"] * 20
    gate = RegimeGatedStrategy(BuyAndHold(), stamps, labels, allow=["trend_quiet"])
    result = run_backtest(data, instruments, gate, BacktestConfig())
    gross_exposure = [sum(abs(w) for w in weights.values()) for weights in result.weights]
    assert all(g == 0.0 for g in gross_exposure[:21])
    assert gross_exposure[-1] > 0.5
    assert result.fills and result.fills[0].ts_ns == stamps[21]


class _NotionalTargets(Strategy):
    """Targets a notional per symbol, sent only when the wanted notional changes; ``scale``
    (``None`` for the inner strategy) multiplies it by the gate's scale, applied by hand."""

    name = "notional_targets"

    def __init__(self, scale: Any = None) -> None:
        super().__init__()
        self._scale = scale

    def on_start(self, ctx: Context) -> None:
        self._bar, self._sent = 0, {}

    def on_bar(self, ctx: Context) -> None:
        self._bar += 1
        factor = 1.0 if self._scale is None else self._scale(ctx.ts_ns)
        for symbol, period, notional in (("IDX", 7, 45_000), ("TECH", 11, 30_000)):
            wanted = Decimal(notional if (self._bar // period) % 2 else notional // 3)
            if self._scale is None:
                if self._sent.get(symbol) != wanted:
                    ctx.order_target_value(symbol, wanted)
                self._sent[symbol] = wanted
            else:
                key = (wanted, factor)
                if self._sent.get(symbol) != key:  # the inner target or the scale moved
                    ctx.order_target_value(symbol, wanted * Decimal(str(factor)))
                self._sent[symbol] = key


@pytest.mark.parametrize("mode", ["filter", "size"])
def test_gated_notional_targets_equal_the_same_scale_applied_by_hand(mode: str) -> None:
    # a target value stays a value: after the regime blocks and allows again, the gate sends
    # value x scale, not the percent of equity the value was when the inner strategy set it
    from vietquant.backtest.engine import run_backtest
    from vietquant.data.spec import load_data

    loaded = load_data({"synthetic": {"symbols": ["IDX", "TECH"], "periods": 500, "seed": 7}})
    regimes = classify_regimes(loaded.data, "IDX", RegimeSpec.from_dict(SPEC))
    stamps = [to_ns(t) for t in regimes.table["ts"]]
    sizes = {"trend_quiet": 1.0, "trend_volatile": 0.5, "range_quiet": 0.25, "range_volatile": 0.0}
    gate = RegimeGatedStrategy(
        _NotionalTargets(), stamps, regimes.labels, mode=mode, allow=sorted(ALLOWED), sizes=sizes
    )

    def scale(ts_ns: int) -> float:
        label = regimes.labels[bisect_right(stamps, ts_ns) - 1]
        if label is None:
            return 0.0
        return (1.0 if label in ALLOWED else 0.0) if mode == "filter" else sizes[label]

    config = backtest_config({}, ["IDX", "TECH"])
    gated = run_backtest(loaded.data, loaded.instruments, gate, config)
    by_hand = run_backtest(loaded.data, loaded.instruments, _NotionalTargets(scale), config)
    assert len(gated.fills) > 60
    assert gated.equity == by_hand.equity
    assert [(f.symbol, f.quantity) for f in gated.fills] == [
        (f.symbol, f.quantity) for f in by_hand.fills
    ]


def test_example_config_runs() -> None:
    path = Path(__file__).resolve().parent.parent / "examples" / "lab" / "backtest_regime.json"
    run = run_backtest_config(json.loads(path.read_text(encoding="utf-8")))
    validate_payload(run.payload)
    assert run.summary["regime"]["mode"] == "filter"
    assert run.summary["regime"]["look_ahead"] is False
