"""The ``regime`` block: classify a symbol and gate the strategy by regime."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from vietquant import analytics as va
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.result import BacktestResult
from vietquant.core.domain import to_ms, to_ns
from vietquant.core.spec import LabConfigError, _number, _object
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData
from vietquant.lab.summary import _clean, _equity_curve

# --------------------------------------------------------------------------- regimes


def _regime_config(value: object, data: MarketData, benchmark: str | None) -> dict[str, Any]:
    """Parse the ``regime`` block and classify the regime symbol (causal unless the spec says
    ``full_sample``).  Returns the parsed fields plus the ``RegimeResult``."""
    from vietquant.regimes import REGIME_LABELS, RegimeSpec, classify_regimes

    value = _object(
        value,
        "regime",
        required=set(),
        optional={"symbol", "spec", "mode", "allow", "sizes"},
    )
    symbols = data.symbols
    symbol = value.get("symbol", benchmark or symbols[0])
    if symbol not in symbols:
        raise LabConfigError("regime.symbol must be one of the data symbols")
    mode = value.get("mode", "filter")
    if mode not in ("filter", "size"):
        raise LabConfigError("regime.mode must be filter or size")
    allow: list[str] = []
    sizes: dict[str, float] = {}
    if mode == "filter":
        if "sizes" in value:
            raise LabConfigError("regime.sizes applies only to mode size")
        allow = value.get("allow")  # type: ignore[assignment]
        if (
            not isinstance(allow, list)
            or not allow
            or not all(isinstance(x, str) and x in REGIME_LABELS for x in allow)
        ):
            raise LabConfigError(
                f"regime.allow must be a non-empty list from {list(REGIME_LABELS)}"
            )
    else:
        if "allow" in value:
            raise LabConfigError("regime.allow applies only to mode filter")
        raw = _object(
            value.get("sizes"), "regime.sizes", required=set(REGIME_LABELS), optional=set()
        )
        sizes = {label: _number(raw[label], f"regime.sizes.{label}", 0.0, 1.0) for label in raw}
    try:
        spec = RegimeSpec.from_dict(value.get("spec", {}))
    except ValueError as exc:
        raise LabConfigError(f"regime.spec: {exc}") from None
    if spec.shift < 1:
        raise LabConfigError("regime.spec.shift must be at least 1 (the engine trades next bar)")
    try:
        result = classify_regimes(data, symbol, spec)
    except ValueError as exc:
        raise LabConfigError(f"regime: {exc}") from None
    return {
        "symbol": symbol,
        "spec": spec,
        "mode": mode,
        "allow": allow,
        "sizes": sizes,
        "result": result,
    }


def _run_regime_gated(
    regime: Mapping[str, Any], loaded: LoadedData, inner: Any, config: BacktestConfig
) -> tuple[BacktestResult, Any]:
    """Run ``inner`` wrapped in :class:`~vietquant.regimes.RegimeGatedStrategy`."""
    from vietquant.regimes.gating import RegimeGatedStrategy

    table = regime["result"].table
    try:
        gate = RegimeGatedStrategy(
            inner,
            [to_ns(t) for t in table["ts"]],
            table["regime"],
            mode=regime["mode"],
            allow=regime["allow"],
            sizes=regime["sizes"],
            shift=regime["spec"].shift,
        )
    except ValueError as exc:
        raise LabConfigError(f"regime: {exc}") from None
    return run_backtest(loaded.data, loaded.instruments, gate, config), gate


def _gross_weights(result: BacktestResult) -> list[float]:
    return [sum(abs(w) for w in weights.values()) for weights in result.weights]


def _regime_summary(
    regime: Mapping[str, Any],
    gate: Any,
    gated: BacktestResult,
    unfiltered: BacktestResult,
    analysis: Mapping[str, Any],
    risk_free: float | Sequence[float],
) -> dict[str, Any]:
    """Time share per regime, per-regime performance of the *unfiltered* strategy, exposure."""
    from vietquant.regimes import regime_performance

    ppy = analysis["periods_per_year"]
    stamps = list(unfiltered.timestamps)
    returns = va.simple_returns(_equity_curve(unfiltered))
    # return k spans stamps[k] -> stamps[k+1]; it is earned under the regime known at stamps[k].
    labels = [gate.regime_at(t) for t in stamps[:-1]]
    performance = regime_performance(returns, labels, periods_per_year=ppy, risk_free=risk_free)
    result = regime["result"]
    gated_gross, free_gross = _gross_weights(gated), _gross_weights(unfiltered)

    def headline(run: BacktestResult) -> dict[str, Any]:
        perf = va.performance_summary(
            list(run.timestamps), _equity_curve(run), periods_per_year=ppy, risk_free=risk_free
        )
        return {k: perf.get(k) for k in ("total_return", "cagr", "sharpe", "max_drawdown")}

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "symbol": regime["symbol"],
        "mode": regime["mode"],
        "allow": list(regime["allow"]),
        "sizes": dict(regime["sizes"]),
        "spec": regime["spec"].to_dict(),
        "look_ahead": result.look_ahead,
        "n_switches": result.n_switches,
        "time_share": result.share(),
        "performance": [
            {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in row.items()
            }
            for row in performance.rows()
        ],
        "exposure": {
            "gated_mean_gross": mean(gated_gross),
            "unfiltered_mean_gross": mean(free_gross),
            "gated_time_in_market": mean([1.0 if g > 1e-9 else 0.0 for g in gated_gross]),
            "unfiltered_time_in_market": mean([1.0 if g > 1e-9 else 0.0 for g in free_gross]),
        },
        "gated": headline(gated),
        "unfiltered": headline(unfiltered),
    }


def _regime_payload(regime: Mapping[str, Any]) -> dict[str, Any]:
    """The ``regime`` dashboard section: label and percentile series of the regime symbol."""
    from vietquant.regimes import REGIME_LABELS

    result = regime["result"]
    table = result.table
    spec = regime["spec"]
    return {
        "symbol": regime["symbol"],
        "mode": regime["mode"],
        "look_ahead": result.look_ahead,
        "labels": list(REGIME_LABELS),
        "t": [to_ms(to_ns(t)) for t in table["ts"]],
        "regime": list(table["regime"]),
        "vol_pct": _clean(list(table["vol_pct"])),
        "dir_pct": _clean(list(table["dir_pct"])),
        "thresholds": {
            "vol_quantile": spec.vol_quantile,
            "dir_quantile": spec.dir_quantile,
            "hysteresis": spec.hysteresis,
        },
    }
