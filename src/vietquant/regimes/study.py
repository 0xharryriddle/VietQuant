"""One-config regime study: the whole "market regime detection" workflow as tables and a dashboard.

:func:`run_regime_study` takes a JSON-style config (see ``examples/lab/regime_study.json``) and
returns a :class:`RegimeStudy` with a JSON-safe ``summary``, a dict of :class:`Table` objects and
a ``kind = "regime"`` dashboard ``payload``.

Config (unknown keys are rejected with the field name)::

    {"title": str, "data": {<same forms as lab backtests>}, "symbol": str, "seed": int,
     "periods_per_year": int,
     "spec": {<RegimeSpec fields>},                  # shift >= 1 and full_sample false
     "acf": {"nlags": 40} | null,
     "indicators": ["realized_vol", "atr_pct", "garch", "efficiency_ratio", "adx",
                    "variance_ratio", "hurst", "regression_r2"],
     "hmm": {"n_states": 2, "features": ["ret", "vol"], "train_end": ISO} | null,
     "jump": {"n_states": 2, "jump_penalty": 50, "kinds": ["ret", "dd_log", "sortino"],
              "halflives": [5, 20, 60], "continuous": false, "train_end": ISO} | null,
     "strategies": {key: {"name": str, "params": {...}, "allow": [regime, ...],
                          "sizes": {regime: 0..1}, "adapt": {regime: params}, "allow_short": bool}},
     "trades": {"risk": "atr:14", "indicators": {name: feature spec}, "bins": 5,
                "heatmap": [x, y], "n_boot": 1000, "snooping": {..} | false} | null,
     "validation": {"indicator": feature spec, "percentile_window": 252, "qs": [...],
                    "first_is_end": ISO, "step": 252, "holdout_start": ISO | null,
                    "strategy": key, "random": {"n": 1000, "preserve": "spells"} | null,
                    "hysteresis": float, "min_duration": int} | null}

Strategy keys ``trend`` and ``reversion`` default ``allow`` to the trending / ranging regimes;
any other key must give ``allow``.  ``sizes`` defaults to 1 in allowed regimes and 0.25 elsewhere.
The ``market`` (buy-and-hold of the symbol) is always analysed next to the strategies and is
allowed in the two quiet regimes.

Causality
---------
Every section is causal unless it is explicitly labelled look-ahead: the ``lookahead`` section
(full-sample percentiles, same-bar regimes, HMM smoothed probabilities, the back-tracked
jump-model path), ``acf`` (a whole-sample descriptive statistic), and any HMM or jump model
fitted without ``train_end`` (parameters see all data).  The
validation holdout is evaluated once per process; a repeat with identical inputs and filter
returns the recorded result.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietquant import lab, plugins
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import to_ms, to_ns
from vietquant.core.spec import (
    LabConfigError,
    _int,
    _number,
    _object,
    _text,
    _timestamp,
)
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData, load_data
from vietquant.regimes.classify import (
    DIRECTION_INDICATORS,
    REGIME_LABELS,
    VOLATILITY_INDICATORS,
    RegimeResult,
    RegimeSpec,
    apply_hysteresis,
    classify_regimes,
)
from vietquant.regimes.hmm import _feature_rows, hmm_regimes
from vietquant.regimes.jump import FEATURE_KINDS, jump_regimes
from vietquant.regimes.performance import apply_regime, regime_performance
from vietquant.regimes.persistence import indicator_lag, regime_persistence
from vietquant.tables import Table

__all__ = ["DEMO_REGIME_STUDY", "RegimeStudy", "run_regime_study"]

LOOK_AHEAD_NOTE = "Look-ahead, for teaching only: these variants use information from the future."
_KEYS = {
    "title",
    "data",
    "symbol",
    "spec",
    "acf",
    "indicators",
    "hmm",
    "jump",
    "strategies",
    "trades",
    "validation",
    "seed",
    "periods_per_year",
}
_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
_LAG_KIND = {
    "realized_vol": "rolling_mean",
    "atr_pct": "wilder",
    "garch": "ema",
    "efficiency_ratio": "rolling_mean",
    "adx": "wilder",
    "variance_ratio": "rolling_mean",
    "hurst": "rolling_mean",
    "regression_r2": "rolling_mean",
}
_DEFAULT_ALLOW = {
    "trend": ("trend_quiet", "trend_volatile"),
    "reversion": ("range_quiet", "range_volatile"),
}
_MARKET_ALLOW = ("trend_quiet", "range_quiet")
_HMM_FEATURES = ("ret", "abs_ret", "vol")
_JUMP_KEYS = {"n_states", "jump_penalty", "kinds", "halflives", "continuous", "train_end"}
_MAX_STRATEGIES = 4
_DEFAULT_QS = tuple(round(0.1 + 0.05 * k, 2) for k in range(17))
_GAP = 0.25

# Mirrors examples/lab/regime_study.json (a test keeps them equal); served to the app.
DEMO_REGIME_STUDY: dict[str, Any] = {
    "title": "Market regime study · synthetic index",
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 3000, "seed": 21, "jump_intensity": 3}},
    "symbol": "IDX",
    "seed": 7,
    "spec": {
        "volatility": "realized_vol",
        "vol_window": 20,
        "direction": "efficiency_ratio",
        "dir_window": 20,
        "percentile_window": 252,
        "vol_quantile": 0.7,
        "dir_quantile": 0.55,
        "hysteresis": 0.05,
        "min_duration": 5,
        "shift": 1,
    },
    "acf": {"nlags": 40},
    "indicators": [
        "realized_vol",
        "atr_pct",
        "garch",
        "efficiency_ratio",
        "adx",
        "variance_ratio",
        "hurst",
        "regression_r2",
    ],
    "hmm": {"n_states": 2, "features": ["ret", "vol"], "train_end": "2022-12-31T00:00:00Z"},
    "jump": {"n_states": 2, "jump_penalty": 50, "train_end": "2022-12-31T00:00:00Z"},
    "strategies": {
        "trend": {
            "name": "sma_crossover",
            "params": {"fast": 10, "slow": 40},
            "adapt": {
                "trend_quiet": {"fast": 20, "slow": 60},
                "range_volatile": {"fast": 5, "slow": 20},
            },
        },
        "reversion": {
            "name": "zscore_reversion",
            "params": {"window": 20, "entry": 1.5, "exit": 0.3, "long_only": True},
        },
    },
    "trades": {
        "risk": "atr:14",
        "indicators": {
            "er": "efficiency_ratio:20",
            "vol": "realized_volatility:20",
            "adx": "adx:14",
        },
        "bins": 5,
        "heatmap": ["vol", "er"],
    },
    "validation": {
        "indicator": "efficiency_ratio:20",
        "percentile_window": 252,
        "first_is_end": "2022-06-30T00:00:00Z",
        "step": 252,
        "holdout_start": "2025-06-30T00:00:00Z",
        "strategy": "trend",
        "random": {"n": 1000, "preserve": "spells"},
        "hysteresis": 0.05,
        "min_duration": 5,
    },
}


@dataclass(frozen=True, slots=True)
class RegimeStudy:
    """``summary`` (JSON-safe), ``tables`` by name, and the ``kind = "regime"`` ``payload``."""

    summary: dict[str, Any]
    tables: dict[str, Table]
    payload: dict[str, Any]

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()


# --------------------------------------------------------------------------- config


def _section(
    value: object, name: str, optional: set[str], required: set[str] | None = None
) -> dict:
    return _object(value, name, required=required or set(), optional=optional)


def _strategy_entry(key: str, value: object, symbols_ok: bool) -> dict[str, Any]:
    where = f"strategies.{key}"
    spec = _section(
        value,
        where,
        {"params", "allow", "sizes", "adapt", "allow_short"},
        {"name"},
    )
    name = _text(spec["name"], f"{where}.name")
    if name not in plugins.strategies:
        raise LabConfigError(f"{where}.name must be one of {plugins.strategies.names()}")
    params = spec.get("params", {})
    if not isinstance(params, dict):
        raise LabConfigError(f"{where}.params must be an object")
    allow = spec.get("allow")
    if allow is None:
        if key not in _DEFAULT_ALLOW:
            raise LabConfigError(
                f"{where}.allow is required for strategy keys other than {sorted(_DEFAULT_ALLOW)}"
            )
        allow = list(_DEFAULT_ALLOW[key])
    if (
        not isinstance(allow, list)
        or not allow
        or not all(isinstance(x, str) and x in REGIME_LABELS for x in allow)
    ):
        raise LabConfigError(f"{where}.allow must be a non-empty list from {list(REGIME_LABELS)}")
    sizes_raw = spec.get("sizes")
    if sizes_raw is None:
        sizes = {r: 1.0 if r in allow else _GAP for r in REGIME_LABELS}
    else:
        raw = _object(sizes_raw, f"{where}.sizes", required=set(REGIME_LABELS), optional=set())
        sizes = {r: _number(raw[r], f"{where}.sizes.{r}", 0.0, 1.0) for r in REGIME_LABELS}
    adapt: dict[str, dict[str, Any]] = {}
    if spec.get("adapt") is not None:
        raw = _object(spec["adapt"], f"{where}.adapt", required=set(), optional=set(REGIME_LABELS))
        for regime, extra in raw.items():
            if not isinstance(extra, dict):
                raise LabConfigError(f"{where}.adapt.{regime} must be an object of parameters")
            adapt[regime] = {**params, **extra}
    short = spec.get("allow_short", False)
    if not isinstance(short, bool):
        raise LabConfigError(f"{where}.allow_short must be a boolean")
    return {
        "name": name,
        "params": dict(params),
        "allow": list(allow),
        "sizes": sizes,
        "adapt": adapt,
        "allow_short": short,
    }


def _parse(config: object, base_dir: Path | None) -> dict[str, Any]:
    spec = _object(config, "config", required={"data"}, optional=_KEYS)
    loaded = load_data(spec["data"], base_dir=base_dir)
    symbols = loaded.data.symbols
    symbol = spec.get("symbol", symbols[0])
    if not isinstance(symbol, str) or symbol not in symbols:
        raise LabConfigError(f"symbol must be one of the data symbols {list(symbols)}")
    try:
        rspec = RegimeSpec.from_dict(spec.get("spec") or {})
    except ValueError as exc:
        raise LabConfigError(f"spec: {exc}") from None
    if rspec.shift < 1:
        raise LabConfigError("spec.shift must be at least 1 (same-bar regimes are look-ahead)")
    if rspec.full_sample:
        raise LabConfigError(
            "spec.full_sample must be false (the full-sample variant is the lookahead section)"
        )
    out: dict[str, Any] = {
        "title": _text(spec.get("title"), "title", f"Regime study · {symbol}"),
        "loaded": loaded,
        "symbol": symbol,
        "spec": rspec,
        "seed": _int(spec.get("seed", 0), "seed", 0, 2**32 - 1),
        "ppy": _int(spec.get("periods_per_year", 252), "periods_per_year", 1, 1_000_000),
    }
    out["acf"] = None
    if "acf" not in spec:
        out["acf"] = 40
    elif spec["acf"] is not None:
        node = _section(spec["acf"], "acf", {"nlags"})
        out["acf"] = _int(node.get("nlags", 40), "acf.nlags", 1, 250)
    names = spec.get("indicators", [rspec.volatility, rspec.direction])
    allowed = (*VOLATILITY_INDICATORS, *DIRECTION_INDICATORS)
    if (
        not isinstance(names, list)
        or not all(isinstance(x, str) and x in allowed for x in names)
        or len(set(names)) != len(names)
    ):
        raise LabConfigError(f"indicators must be unique names from {list(allowed)}")
    out["indicators"] = list(dict.fromkeys([rspec.volatility, rspec.direction, *names]))
    out["hmm"] = None
    if spec.get("hmm") is not None:
        node = _section(spec["hmm"], "hmm", {"n_states", "features", "train_end"})
        features = node.get("features", ["ret", "vol"])
        if (
            not isinstance(features, list)
            or not features
            or len(set(features)) != len(features)
            or not all(f in _HMM_FEATURES for f in features)
        ):
            raise LabConfigError(f"hmm.features must be distinct names from {list(_HMM_FEATURES)}")
        out["hmm"] = {
            "n_states": _int(node.get("n_states", 2), "hmm.n_states", 2, 6),
            "features": features,
            "train_end": None
            if node.get("train_end") is None
            else _timestamp(node["train_end"], "hmm.train_end"),
        }
    out["jump"] = None
    if spec.get("jump") is not None:
        out["jump"] = _parse_jump(spec["jump"])
    raw_strategies = spec.get("strategies") or {}
    if not isinstance(raw_strategies, dict) or len(raw_strategies) > _MAX_STRATEGIES:
        raise LabConfigError(f"strategies must be an object with at most {_MAX_STRATEGIES} entries")
    out["strategies"] = {}
    for key, value in raw_strategies.items():
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key) or key == "market":
            raise LabConfigError(
                f"strategies key {key!r} must match {_KEY_RE.pattern} and not be 'market'"
            )
        out["strategies"][key] = _strategy_entry(key, value, True)
    out["trades"] = _parse_trades(spec.get("trades"), out["strategies"])
    out["validation"] = _parse_validation(spec.get("validation"), rspec, out["strategies"])
    return out


def _parse_jump(value: object) -> dict[str, Any]:
    node = _section(value, "jump", _JUMP_KEYS)
    kinds = node.get("kinds", list(FEATURE_KINDS))
    if (
        not isinstance(kinds, list)
        or not kinds
        or len(set(kinds)) != len(kinds)
        or not all(k in FEATURE_KINDS for k in kinds)
    ):
        raise LabConfigError(f"jump.kinds must be distinct names from {list(FEATURE_KINDS)}")
    halflives = node.get("halflives", [5, 20, 60])
    if not isinstance(halflives, list) or not 1 <= len(halflives) <= 6:
        raise LabConfigError("jump.halflives must be a list of 1 to 6 numbers")
    continuous = node.get("continuous", False)
    if not isinstance(continuous, bool):
        raise LabConfigError("jump.continuous must be true or false")
    return {
        "n_states": _int(node.get("n_states", 2), "jump.n_states", 2, 4),
        "jump_penalty": _number(node.get("jump_penalty", 50.0), "jump.jump_penalty", 0.0, 1e6),
        "kinds": kinds,
        "halflives": [_number(h, "jump.halflives[]", 1.0, 1000.0) for h in halflives],
        "continuous": continuous,
        "train_end": None
        if node.get("train_end") is None
        else _timestamp(node["train_end"], "jump.train_end"),
    }


def _parse_trades(value: object, strategies: Mapping[str, Any]) -> dict[str, Any] | None:
    if value is None:
        return None
    if not strategies:
        raise LabConfigError("trades requires at least one entry in strategies")
    node = _section(
        value, "trades", {"risk", "indicators", "bins", "heatmap", "n_boot", "snooping"}
    )
    risk = _text(node.get("risk", "atr:14"), "trades.risk")
    indicators = node.get("indicators", {})
    if (
        not isinstance(indicators, dict)
        or len(indicators) > 8
        or not all(
            isinstance(k, str) and _KEY_RE.fullmatch(k) and isinstance(v, str)
            for k, v in indicators.items()
        )
    ):
        raise LabConfigError("trades.indicators must map up to 8 names to feature spec strings")
    heatmap = node.get("heatmap")
    if heatmap is not None and (
        not isinstance(heatmap, list)
        or len(heatmap) != 2
        or not all(h in indicators for h in heatmap)
    ):
        raise LabConfigError("trades.heatmap must be two names from trades.indicators")
    snooping: dict[str, int] | None = {"n_bins": 50, "n_trials": 100, "n_obs": 500}
    if "snooping" in node:
        if node["snooping"] is False:
            snooping = None
        else:
            sn = _section(node["snooping"], "trades.snooping", {"n_bins", "n_trials", "n_obs"})
            snooping = {
                "n_bins": _int(sn.get("n_bins", 50), "trades.snooping.n_bins", 1, 500),
                "n_trials": _int(sn.get("n_trials", 100), "trades.snooping.n_trials", 1, 2000),
                "n_obs": _int(sn.get("n_obs", 500), "trades.snooping.n_obs", 15, 10_000),
            }
    return {
        "risk": risk,
        "indicators": dict(indicators),
        "bins": _int(node.get("bins", 5), "trades.bins", 2, 20),
        "heatmap": None if heatmap is None else list(heatmap),
        "n_boot": _int(node.get("n_boot", 1000), "trades.n_boot", 100, 20_000),
        "snooping": snooping,
    }


def _parse_validation(
    value: object, rspec: RegimeSpec, strategies: Mapping[str, Any]
) -> dict[str, Any] | None:
    if value is None:
        return None
    node = _section(
        value,
        "validation",
        {
            "percentile_window",
            "qs",
            "step",
            "holdout_start",
            "random",
            "hysteresis",
            "min_duration",
            "strategy",
        },
        {"indicator", "first_is_end"},
    )
    indicator = _text(node["indicator"], "validation.indicator")
    if not indicator:
        raise LabConfigError("validation.indicator must be a feature spec string")
    qs = node.get("qs", list(_DEFAULT_QS))
    if (
        not isinstance(qs, list)
        or not qs
        or not all(isinstance(q, int | float) and not isinstance(q, bool) and 0 < q < 1 for q in qs)
    ):
        raise LabConfigError("validation.qs must be a non-empty list of numbers in (0, 1)")
    strategy = node.get("strategy")
    if strategy is not None and strategy != "market" and strategy not in strategies:
        raise LabConfigError("validation.strategy must be 'market' or a key of strategies")
    rnd: dict[str, Any] | None = {"n": 1000, "preserve": "spells"}
    if "random" in node:
        if node["random"] is None:
            rnd = None
        else:
            r = _section(node["random"], "validation.random", {"n", "preserve"})
            preserve = r.get("preserve", "spells")
            if preserve not in ("spells", "exposure"):
                raise LabConfigError("validation.random.preserve must be 'spells' or 'exposure'")
            rnd = {"n": _int(r.get("n", 1000), "validation.random.n", 10, 20_000),
                   "preserve": preserve}  # fmt: skip
    return {
        "indicator": indicator,
        "percentile_window": _int(
            node.get("percentile_window", 252), "validation.percentile_window", 10, 10_000
        ),
        "qs": [float(q) for q in qs],
        "first_is_end": _timestamp(node["first_is_end"], "validation.first_is_end"),
        "step": _int(node.get("step", 252), "validation.step", 1, 100_000),
        "holdout_start": None
        if node.get("holdout_start") is None
        else _timestamp(node["holdout_start"], "validation.holdout_start"),
        "strategy": strategy,
        "random": rnd,
        "hysteresis": _number(
            node.get("hysteresis", rspec.hysteresis), "validation.hysteresis", 0.0, 0.499
        ),
        "min_duration": _int(
            node.get("min_duration", rspec.min_duration), "validation.min_duration", 1, 1000
        ),
    }


# --------------------------------------------------------------------------- helpers


def _fin(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _fins(values: Sequence[object]) -> list[float | None]:
    return [_fin(v) for v in values]


def _safe(value: Any) -> Any:
    """JSON-safe copy: tuples become lists, datetimes ISO strings, non-finite floats ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_safe(v) for v in value]
    if isinstance(value, datetime):
        return _iso(value)
    return value


def _ms(moment: datetime) -> int:
    return to_ms(to_ns(moment))


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _lagged(labels: Sequence[str | None], shift: int) -> list[str | None]:
    return [None] * shift + list(labels[: len(labels) - shift]) if shift else list(labels)


def _perf(returns: Sequence[float | None], exposure: Sequence[float] | None, ppy: int) -> dict:
    r = [0.0 if x is None else float(x) for x in returns[1:]]
    n = len(r)
    mean = math.fsum(r) / n if n else 0.0
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in r) / (n - 1)) if n > 1 else 0.0
    equity = peak = 1.0
    worst = 0.0
    for x in r:
        equity *= 1.0 + x
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1.0)
    return {
        "sharpe": mean / sd * math.sqrt(ppy) if sd > 1e-15 else None,
        "ann_return": mean * ppy,
        "ann_vol": sd * math.sqrt(ppy) if n > 1 else None,
        "max_drawdown": worst,
        "exposure": None if exposure is None else math.fsum(exposure[1:]) / max(1, n),
    }


def _equity(returns: Sequence[float | None]) -> list[float]:
    out, level = [], 1.0
    for x in returns:
        level *= 1.0 + (0.0 if x is None else x)
        out.append(level)
    return out


def _single(data: MarketData, symbol: str) -> MarketData:
    stamps, _ = data.series(symbol, "close")
    return MarketData.from_bars(data.bar(symbol, t) for t in stamps)


def _classified(data: MarketData, symbol: str, spec: RegimeSpec) -> RegimeResult:
    try:
        return classify_regimes(data, symbol, spec)
    except ValueError as exc:
        raise LabConfigError(f"regime classification: {exc}") from None


def _perf_row(**kw: Any) -> dict[str, Any]:
    return {k: (_fin(v) if isinstance(v, float) else v) for k, v in kw.items()}


# --------------------------------------------------------------------------- sections


def _acf_section(ret: list[float], nlags: int) -> tuple[Table, dict[str, Any]]:
    from vietquant.stats import acf_table

    if len(ret) <= nlags + 2:
        raise LabConfigError(f"acf.nlags={nlags} needs more than {nlags + 2} bars")
    rows: list[dict[str, object]] = []
    summary: dict[str, Any] = {"nlags": nlags, "look_ahead": False, "whole_sample": True}
    for series, values in (("returns", ret), ("abs_returns", [abs(x) for x in ret])):
        table = acf_table(values, nlags)
        for row in table.rows():
            rows.append({"series": series, **row})
        last = list(table.rows())[-1]
        first = next(iter(table.rows()))
        outside = sum(1 for r in table.rows() if not r["lower"] <= r["acf"] <= r["upper"])
        summary[series] = {
            "lag1": _fin(first["acf"]),
            "ljung_box_q": _fin(last["q_stat"]),
            "ljung_box_p": _fin(last["p_value"]),
            "lags_outside_band": outside,
        }
    cols = ["series", "lag", "acf", "lower", "upper", "q_stat", "p_value"]
    return Table.from_rows(rows, cols, name="acf"), summary


def _window_of(name: str, spec: RegimeSpec) -> int:
    """Window the study uses for ``name`` (the Hurst exponent needs at least 32 bars)."""
    if name in VOLATILITY_INDICATORS:
        return spec.vol_window
    if name == spec.direction:
        return spec.dir_window
    return max(spec.dir_window, 32) if name == "hurst" else spec.dir_window


def _indicator_section(
    data: MarketData, symbol: str, spec: RegimeSpec, base: RegimeResult, names: list[str]
) -> tuple[dict[str, Table], dict[str, Any], dict[str, dict[str, list[float | None]]]]:
    values: dict[str, list[float | None]] = {}
    pcts: dict[str, list[float | None]] = {}
    for name in names:
        if name in VOLATILITY_INDICATORS:
            result = (
                base
                if name == spec.volatility
                else _classified(data, symbol, replace(spec, volatility=name))
            )
            values[name] = _fins(result.table["vol"])
            pcts[name] = _fins(result.table["vol_pct"])
        else:
            result = (
                base
                if name == spec.direction
                else _classified(
                    data, symbol, replace(spec, direction=name, dir_window=_window_of(name, spec))
                )
            )
            values[name] = _fins(result.table["direction"])
            pcts[name] = _fins(result.table["dir_pct"])
    columns: dict[str, list[object]] = {"ts": list(base.table["ts"])}
    for name in names:
        columns[name] = values[name]
        columns[f"{name}_pct"] = pcts[name]
    lag_rows = []
    for name in names:
        window = _window_of(name, spec)
        kind = _LAG_KIND[name]
        lag_rows.append(
            {
                "indicator": name,
                "axis": "volatility" if name in VOLATILITY_INDICATORS else "direction",
                "window": window,
                "kind": kind,
                "lag": indicator_lag(
                    window, kind=kind, min_duration=spec.min_duration, shift=spec.shift
                ),
            }
        )
    corr_rows = []
    from vietquant.research.trades import correlation_report

    pair_table = Table({n: values[n] for n in names}, name="indicator_values")
    for a in names:
        for b in names:
            try:
                rep = correlation_report(pair_table, a, b)
            except ValueError:
                rep = {"pearson": None, "spearman": None, "n": 0}
            corr_rows.append(
                {
                    "a": a,
                    "b": b,
                    "pearson": _fin(rep["pearson"]),
                    "spearman": _fin(rep["spearman"]),
                    "n": rep["n"],
                }
            )
    tables = {
        "indicators": Table(columns, name="indicators"),
        "indicator_lags": Table.from_rows(
            lag_rows, ["indicator", "axis", "window", "kind", "lag"], name="indicator_lags"
        ),
        "indicator_correlation": Table.from_rows(
            corr_rows, ["a", "b", "pearson", "spearman", "n"], name="indicator_correlation"
        ),
    }
    summary = {
        "names": names,
        "lags": {r["indicator"]: r["lag"] for r in lag_rows},
        "look_ahead": False,
    }
    return tables, summary, {"values": values, "pct": pcts}  # type: ignore[dict-item]


def _single_threshold(base: RegimeResult) -> list[str | None]:
    """Same percentiles, one threshold per axis, no hysteresis, no minimum duration."""
    spec = base.spec
    high = apply_hysteresis(
        list(base.table["vol_pct"]), enter=spec.vol_quantile, exit=spec.vol_quantile,
        min_duration=1,
    )  # fmt: skip
    trend = apply_hysteresis(
        list(base.table["dir_pct"]), enter=spec.dir_quantile, exit=spec.dir_quantile,
        min_duration=1,
    )  # fmt: skip
    out: list[str | None] = []
    for hv, tr in zip(high, trend, strict=True):
        out.append(
            None if hv is None or tr is None
            else ("trend" if tr else "range") + ("_volatile" if hv else "_quiet")
        )  # fmt: skip
    return out


def _switches(labels: Sequence[str | None]) -> int:
    return sum(
        1
        for a, b in zip(labels, labels[1:], strict=False)
        if a is not None and b is not None and a != b
    )


def _regime_section(
    base: RegimeResult, single: list[str | None], spec: RegimeSpec, lags: Mapping[str, float]
) -> tuple[dict[str, Table], dict[str, Any]]:
    ts = list(base.table["ts"])
    labels = base.labels
    decision_lag = max(lags[spec.volatility], lags[spec.direction])
    table = base.table
    regimes = Table(
        {
            "ts": ts,
            "close": table["close"],
            "ret": _fins(table["ret"]),
            "vol_pct": _fins(table["vol_pct"]),
            "dir_pct": _fins(table["dir_pct"]),
            "high_vol": table["high_vol"],
            "trending": table["trending"],
            "regime": labels,
            "regime_single_threshold": single,
        },
        name="regimes",
    )
    pers = regime_persistence(labels, ts=ts)
    pers_single = regime_persistence(single, ts=ts)
    share = base.share()
    n_defined = sum(1 for x in labels if x is not None)
    share_table = Table.from_rows(
        [
            {"regime": r, "bars": round(share[r] * n_defined), "share": share[r]}
            for r in REGIME_LABELS
        ],
        ["regime", "bars", "share"],
        name="regime_share",
    )

    def short_share(p: Any) -> float | None:
        lengths = list(p.spells["length"])
        return sum(1 for x in lengths if x < decision_lag) / len(lengths) if lengths else None

    def mean_spell(p: Any) -> float | None:
        lengths = list(p.spells["length"])
        return math.fsum(lengths) / len(lengths) if lengths else None

    whip = Table.from_rows(
        [
            {
                "variant": "single_threshold",
                "n_switches": _switches(single),
                "spells": len(pers_single.spells),
                "mean_spell": mean_spell(pers_single),
                "share_shorter_than_lag": short_share(pers_single),
            },
            {
                "variant": "hysteresis",
                "n_switches": base.n_switches,
                "spells": len(pers.spells),
                "mean_spell": mean_spell(pers),
                "share_shorter_than_lag": short_share(pers),
            },
        ],
        ["variant", "n_switches", "spells", "mean_spell", "share_shorter_than_lag"],
        name="whipsaw",
    )
    w = list(whip.rows())
    tables = {
        "regimes": regimes,
        "regime_share": share_table,
        "persistence_transition": pers.transition,
        "persistence_durations": pers.durations,
        "persistence_spells": pers.spells,
        "whipsaw": whip,
    }
    summary = {
        "share": share,
        "n_switches": base.n_switches,
        "n_switches_single_threshold": w[0]["n_switches"],
        "whipsaw_ratio": (w[0]["n_switches"] / base.n_switches if base.n_switches else None),
        "decision_lag_bars": decision_lag,
        "mean_spell": w[1]["mean_spell"],
        "share_spells_shorter_than_lag": w[1]["share_shorter_than_lag"],
        "share_spells_shorter_than_lag_single_threshold": w[0]["share_shorter_than_lag"],
        "look_ahead": False,
    }
    return tables, summary


# --------------------------------------------------------------------------- strategies


@dataclass
class _Subject:
    """A return stream under study: the market or one strategy."""

    key: str
    returns: list[float | None]
    exposure: list[float]
    allow: list[str]
    sizes: dict[str, float]
    result: Any = None
    cfg: Mapping[str, Any] | None = None


def _run_one(
    single: MarketData,
    loaded: LoadedData,
    symbol: str,
    key: str,
    name: str,
    params: Mapping[str, Any],
    allow_short: bool,
) -> tuple[Any, list[float | None], list[float]]:
    try:
        strategy = build_strategy(name, dict(params))
        config = lab.backtest_config({"account": {"allow_short": allow_short}}, [symbol])
        result = run_backtest(single, {symbol: loaded.instruments[symbol]}, strategy, config)
    except LabConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"strategies.{key}: {exc}") from None
    stamps, _ = single.series(symbol, "close")
    equity = {t: float(e) for t, e in zip(result.timestamps, result.equity, strict=True)}
    weights = {t: w for t, w in zip(result.timestamps, result.weights, strict=True)}
    returns: list[float | None] = [None]
    for prev, cur in zip(stamps, stamps[1:], strict=False):
        returns.append(equity[cur] / equity[prev] - 1.0 if equity.get(prev) else 0.0)
    exposure = [abs(float(weights.get(t, {}).get(symbol, 0.0))) for t in stamps]
    return result, returns, exposure


def _uses_section(
    subjects: list[_Subject],
    labels: list[str | None],
    spec: RegimeSpec,
    ts: list[datetime],
    single: MarketData,
    loaded: LoadedData,
    symbol: str,
    ppy: int,
) -> tuple[dict[str, Table], dict[str, Any], list[dict[str, Any]]]:
    """The four uses of regimes per strategy: filter, size, adapt, allocate."""
    n = len(ts)
    shift = spec.shift
    series: list[dict[str, Any]] = []
    columns: dict[str, list[object]] = {"ts": ts}

    def add(key: str, strategy: str, use: str, returns: list[float | None], exposure: list[float]):
        columns[key] = [0.0 if x is None else x for x in returns]
        p = _perf(returns, exposure, ppy)
        series.append({"key": key, "strategy": strategy, "use": use, **p})

    produced: dict[str, dict[str, list[float | None]]] = {}
    for s in subjects:
        allow_mask = [None if x is None else x in s.allow for x in labels]
        weights = [None if x is None else s.sizes[x] for x in labels]
        w_f = [0.0 if m is None else float(m) for m in allow_mask]
        w_s = [0.0 if w is None else w for w in weights]
        out = {
            "base": s.returns,
            "filter": apply_regime(s.returns, allow_mask, shift=shift),
            "size": apply_regime(s.returns, weights, shift=shift),
        }
        add(f"{s.key}_base", s.key, "base", s.returns, s.exposure)
        add(
            f"{s.key}_filter", s.key, "filter", out["filter"],
            [e * (w_f[t - shift] if t >= shift else 0.0) for t, e in enumerate(s.exposure)],
        )  # fmt: skip
        add(
            f"{s.key}_size", s.key, "size", out["size"],
            [e * (w_s[t - shift] if t >= shift else 0.0) for t, e in enumerate(s.exposure)],
        )  # fmt: skip
        if s.cfg and s.cfg["adapt"]:
            runs = {
                regime: _run_one(
                    single, loaded, symbol, s.key, s.cfg["name"], params, s.cfg["allow_short"]
                )
                for regime, params in s.cfg["adapt"].items()
            }
            ad_r: list[float | None] = []
            ad_e: list[float] = []
            for t in range(n):
                regime = labels[t - shift] if t >= shift else None
                if regime in runs:
                    _, r, e = runs[regime]
                else:
                    r, e = s.returns, s.exposure
                ad_r.append(r[t])
                ad_e.append(e[t])
            out["adapt"] = ad_r
            add(f"{s.key}_adapt", s.key, "adapt", ad_r, ad_e)
        produced[s.key] = out

    portfolio: dict[str, Any] | None = None
    if len(subjects) >= 2:
        static = [
            math.fsum(0.0 if s.returns[t] is None else s.returns[t] for s in subjects)
            / len(subjects)
            for t in range(n)
        ]
        static_exp = [math.fsum(s.exposure[t] for s in subjects) / len(subjects) for t in range(n)]
        add("portfolio_static", "portfolio", "allocation_static", static, static_exp)
        alloc_r: list[float | None] = []
        alloc_e: list[float] = []
        for t in range(n):
            regime = labels[t - shift] if t >= shift else None
            active = [s for s in subjects if regime is not None and regime in s.allow]
            w = 1.0 / len(active) if active else 0.0
            alloc_r.append(math.fsum(w * (s.returns[t] or 0.0) for s in active))
            alloc_e.append(math.fsum(w * s.exposure[t] for s in active))
        add("portfolio_regime", "portfolio", "allocation_regime", alloc_r, alloc_e)
        portfolio = {"strategies": [s.key for s in subjects]}
    tables = {
        "uses_returns": Table(columns, name="uses_returns"),
        "uses_summary": Table.from_rows(
            series,
            ["key", "strategy", "use", "sharpe", "ann_return", "ann_vol", "max_drawdown",
             "exposure"],
            name="uses_summary",
        ),
    }  # fmt: skip
    summary = {
        "series": {r["key"]: {k: _fin(r[k]) for k in ("sharpe", "ann_return", "exposure")}
                   for r in series},
        "portfolio": portfolio,
        "look_ahead": False,
    }  # fmt: skip
    return tables, summary, series


def _lookahead_section(
    data: MarketData,
    symbol: str,
    spec: RegimeSpec,
    base: RegimeResult,
    subjects: list[_Subject],
    hmm_info: dict[str, Any] | None,
    jump_info: dict[str, Any] | None,
    ts: list[datetime],
    ppy: int,
) -> tuple[dict[str, Table], dict[str, Any]]:
    full = _classified(data, symbol, replace(spec, full_sample=True))
    causal = base.labels
    both = [(a, b) for a, b in zip(causal, full.labels, strict=True) if a and b]
    agreement = sum(1 for a, b in both if a == b) / len(both) if both else None
    ahead = Table(
        {"ts": ts, "regime_causal": causal, "regime_full_sample": full.labels},
        name="lookahead_labels",
    )
    shift = spec.shift
    rows: list[dict[str, Any]] = []
    index = {t: i for i, t in enumerate(ts)}

    def hmm_mask(table: Table) -> list[bool | None]:
        mask: list[bool | None] = [None] * len(ts)
        for t, state in zip(table["ts"], table["state"], strict=True):
            mask[index[t]] = state == 0
        return mask

    for s in subjects:
        variants: list[tuple[str, str, bool, list[float]]] = []
        causal_mask = [None if x is None else x in s.allow for x in causal]
        full_mask = [None if x is None else x in s.allow for x in full.labels]
        variants.append(("rule_causal", "rule-based, trailing percentiles, lagged one bar",
                         False, apply_regime(s.returns, causal_mask, shift=shift)))  # fmt: skip
        variants.append(("rule_full_sample", "rule-based, percentiles over the whole sample",
                         True, apply_regime(s.returns, full_mask, shift=shift)))  # fmt: skip
        variants.append(("rule_same_bar", "rule-based, regime of the same bar (shift 0)",
                         True, apply_regime(s.returns, causal_mask, shift=0)))  # fmt: skip
        if hmm_info is not None:
            variants.append(("hmm_filtered", "HMM calm state, filtered probabilities",
                             False, apply_regime(s.returns, hmm_mask(hmm_info["filtered"]),
                                                 shift=shift)))  # fmt: skip
            variants.append(("hmm_smoothed", "HMM calm state, smoothed probabilities",
                             True, apply_regime(s.returns, hmm_mask(hmm_info["smoothed"]),
                                                shift=shift)))  # fmt: skip
        if jump_info is not None:
            variants.append(("jump_online", "jump model calm state, online labels",
                             False, apply_regime(s.returns, hmm_mask(jump_info["online"]),
                                                 shift=shift)))  # fmt: skip
            variants.append(("jump_insample", "jump model calm state, back-tracked path",
                             True, apply_regime(s.returns, hmm_mask(jump_info["insample"]),
                                                shift=shift)))  # fmt: skip
        reference: dict[str, float | None] = {"rule": None, "hmm": None, "jump": None}
        for variant, label, look, returns in variants:
            p = _perf(returns, None, ppy)
            held = sum(1 for x in returns[1:] if x != 0.0) / max(1, len(returns) - 1)
            row = {
                "strategy": s.key,
                "variant": variant,
                "label": label,
                "look_ahead": look,
                "sharpe": _fin(p["sharpe"]),
                "ann_return": _fin(p["ann_return"]),
                "active_share": held,
            }
            family = variant.split("_", 1)[0]
            if not look:
                reference[family] = row["sharpe"]
            row["sharpe_vs_causal"] = (
                None
                if look is False or row["sharpe"] is None or reference[family] is None
                else row["sharpe"] - reference[family]
            )
            rows.append(row)
    cols = ["strategy", "variant", "label", "look_ahead", "sharpe", "ann_return", "active_share",
            "sharpe_vs_causal"]  # fmt: skip
    summary = {
        "look_ahead": True,
        "note": LOOK_AHEAD_NOTE,
        "label_agreement": agreement,
        "rows": [{k: r[k] for k in ("strategy", "variant", "look_ahead", "sharpe",
                                    "sharpe_vs_causal")} for r in rows],
    }  # fmt: skip
    return {
        "lookahead": Table.from_rows(rows, cols, name="lookahead"),
        "lookahead_labels": ahead,
    }, summary


def _hmm_section(
    data: MarketData, symbol: str, cfg: Mapping[str, Any], seed: int
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    try:
        filtered = hmm_regimes(
            data, symbol, n_states=cfg["n_states"], features=cfg["features"],
            train_end=cfg["train_end"], probabilities="filtered", seed=seed,
        )  # fmt: skip
    except ValueError as exc:
        raise LabConfigError(f"hmm: {exc}") from None
    model = filtered.model
    stamps, rows = _feature_rows(data, symbol, filtered.features)
    probs = model.smooth(rows)
    k = filtered.n_states
    smooth_cols: dict[str, list[Any]] = {
        "ts": list(filtered.table["ts"]),
        "state": [max(range(k), key=p.__getitem__) for p in probs],
    }
    for j in range(k):
        smooth_cols[f"p_state_{j}"] = [p[j] for p in probs]
    smoothed = Table(smooth_cols, name="hmm_smoothed")
    params = []
    for j in range(k):
        row: dict[str, Any] = {"state": j}
        for f, m, v in zip(filtered.features, model.means[j], model.variances[j], strict=True):
            row[f"mean_{f}"] = _fin(m)
            row[f"var_{f}"] = _fin(v)
        params.append(row)
    pcols = ["state"] + [f"{p}_{f}" for f in filtered.features for p in ("mean", "var")]
    trans = [
        {"from": i, "to": j, "prob": _fin(model.transmat[i][j])} for i in range(k) for j in range(k)
    ]
    tables = {
        "hmm": filtered.table,
        "hmm_smoothed": smoothed,
        "hmm_params": Table.from_rows(params, pcols, name="hmm_params"),
        "hmm_transition": Table.from_rows(trans, ["from", "to", "prob"], name="hmm_transition"),
    }
    in_sample = cfg["train_end"] is None
    summary = {
        "n_states": k,
        "features": list(filtered.features),
        "train_end": None if cfg["train_end"] is None else _iso(cfg["train_end"]),
        "n_train": filtered.n_train,
        "loglik": _fin(model.loglik),
        "parameters_in_sample": in_sample,
        "look_ahead": False,
        "warnings": (
            ["hmm.train_end is not set: parameters are fitted on the whole sample, so even "
             "filtered probabilities are in-sample."] if in_sample else []
        ),
    }  # fmt: skip
    info = {"filtered": filtered.table, "smoothed": smoothed, "model": model, "result": filtered}
    return tables, summary, info


def _jump_section(
    data: MarketData, symbol: str, cfg: Mapping[str, Any], seed: int
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    options = {
        "n_states": cfg["n_states"],
        "jump_penalty": cfg["jump_penalty"],
        "continuous": cfg["continuous"],
        "halflives": cfg["halflives"],
        "kinds": cfg["kinds"],
        "train_end": cfg["train_end"],
        "seed": seed,
    }
    try:
        online = jump_regimes(data, symbol, online=True, **options)
        insample = jump_regimes(data, symbol, online=False, **options)
    except ValueError as exc:
        raise LabConfigError(f"jump: {exc}") from None
    k = online.n_states
    matrix = online.model.transition_matrix()
    trans = [{"from": i, "to": j, "prob": _fin(matrix[i][j])} for i in range(k) for j in range(k)]
    back = Table({c: list(insample.table[c]) for c in insample.table.columns}, name="jump_insample")
    pairs = list(zip(online.table["state"], insample.table["state"], strict=True))
    agreement = sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None
    tables = {
        "jump": online.table,
        "jump_insample": back,
        "jump_states": online.states,
        "jump_transition": Table.from_rows(trans, ["from", "to", "prob"], name="jump_transition"),
    }
    in_sample = cfg["train_end"] is None
    summary = {
        "n_states": k,
        "jump_penalty": cfg["jump_penalty"],
        "continuous": cfg["continuous"],
        "features": list(online.features),
        "train_end": None if cfg["train_end"] is None else _iso(cfg["train_end"]),
        "n_train": online.n_train,
        "objective": _fin(online.model.objective),
        "label_agreement": agreement,
        "parameters_in_sample": in_sample,
        "look_ahead": False,
        "states": [
            {key: _fin(v) if isinstance(v, float) else v for key, v in row.items()}
            for row in online.states.rows()
        ],
        "warnings": (
            ["jump.train_end is not set: centroids are fitted on the whole sample, so even "
             "online labels are in-sample."] if in_sample else []
        ),
    }  # fmt: skip
    return tables, summary, {"online": online.table, "insample": back}


# --------------------------------------------------------------------------- trades


def _trades_section(
    trades_cfg: Mapping[str, Any],
    subject: _Subject,
    single: MarketData,
    loaded: LoadedData,
    labels: list[str | None],
    ts_ns: list[int],
    seed: int,
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    from vietquant.research.trades import (
        binned_analysis,
        correlation_report,
        heatmap_analysis,
        trade_analysis,
    )

    key = subject.key
    run = lab.BacktestRun(subject.result, {}, {}, {k: v for k, v in loaded.instruments.items()
                                                   if k in single.symbols}, single)  # fmt: skip
    try:
        table = trade_analysis(run, risk=trades_cfg["risk"], indicators=trades_cfg["indicators"])
    except ValueError as exc:
        raise LabConfigError(f"trades: {exc}") from None
    regimes: list[str | None] = []
    for entry in table["entry_ts"]:
        i = bisect_right(ts_ns, to_ns(entry)) - 1  # type: ignore[arg-type]
        regimes.append(labels[i - 1] if i >= 1 else None)
    cols = table.to_dict()
    cols["regime_entry"] = regimes
    full = Table(cols, name=f"trades_{key}")
    ind_cols = [c for c in full.columns if c.endswith("_entry") and c != "regime_entry"]
    r_values = _fins(full["r_multiple"])
    n_r = sum(1 for v in r_values if v is not None)
    out_tables: dict[str, Table] = {f"trades_{key}": full}
    info: dict[str, Any] = {
        "name": key,
        "n": len(full),
        "n_with_r": n_r,
        "indicators": ind_cols,
        "x": {c: _fins(full[c]) for c in ind_cols},
        "r": r_values,
        "regime": regimes,
        "mae_r": _fins(full["mae_r"]),
        "mfe_r": _fins(full["mfe_r"]),
        "binned": [],
        "correlation": [],
        "heatmap": None,
    }
    summary: dict[str, Any] = {
        "trades": len(full),
        "with_r_multiple": n_r,
        "mean_r": (math.fsum(v for v in r_values if v is not None) / n_r) if n_r else None,
        "look_ahead": False,
        "notes": [],
    }
    bins = trades_cfg["bins"]
    if n_r < max(bins, 8):
        summary["notes"].append(
            f"only {n_r} trades with an R-multiple; need {max(bins, 8)} for binned analysis"
        )
        return out_tables, summary, info
    binned_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    for c in ind_cols:
        name = c[: -len("_entry")]
        try:
            corr = correlation_report(full, c, "r_multiple")
            corr_rows.append({"strategy": key, "indicator": name,
                              **{k: _fin(v) if isinstance(v, float) else v
                                 for k, v in corr.items()}})  # fmt: skip
            b = binned_analysis(full, c, "r_multiple", bins=bins,
                                n_boot=trades_cfg["n_boot"], seed=seed)  # fmt: skip
        except ValueError as exc:
            summary["notes"].append(f"{name}: {exc}")
            continue
        rows = [{"strategy": key, "indicator": name, **r} for r in b.rows()]
        binned_rows.extend(rows)
        info["binned"].append({"indicator": name, "rows": rows})
        info["correlation"].append(corr_rows[-1])
    ccols = ["strategy", "indicator", "pearson", "spearman", "n", "p_value", "spearman_p_value"]
    bcols = ["strategy", "indicator", "bin", "lo", "hi", "n", "mean", "ci_low", "ci_high",
             "p_value", "significant_bh"]  # fmt: skip
    out_tables["trade_correlation"] = Table.from_rows(corr_rows, ccols, name="trade_correlation")
    out_tables["trade_binned"] = Table.from_rows(binned_rows, bcols, name="trade_binned")
    summary["significant_bins"] = sum(1 for r in binned_rows if r["significant_bh"])
    summary["tested_bins"] = len(binned_rows)
    hm = trades_cfg["heatmap"]
    if hm is not None:
        hb = (min(4, bins), min(4, bins))
        try:
            heat = heatmap_analysis(full, f"{hm[0]}_entry", f"{hm[1]}_entry", "r_multiple",
                                    bins=hb, min_count=3)  # fmt: skip
        except (ValueError, KeyError) as exc:
            summary["notes"].append(f"heatmap: {exc}")
        else:
            hrows = [{"strategy": key, **r} for r in heat.rows()]
            out_tables["trade_heatmap"] = Table.from_rows(
                hrows, ["strategy", *heat.columns], name="trade_heatmap"
            )
            info["heatmap"] = {"x": hm[0], "y": hm[1], "rows": list(heat.rows())}
    groups: dict[str, list[int]] = {}
    for i, g in enumerate(regimes):
        if g is not None:
            groups.setdefault(g, []).append(i)
    mm_rows = []
    for g in REGIME_LABELS:
        idx = groups.get(g, [])
        if not idx:
            continue

        def mean(col: str, idx: list[int] = idx) -> float | None:
            v = [x for x in (_fin(full[col][i]) for i in idx) if x is not None]
            return math.fsum(v) / len(v) if v else None

        mm_rows.append(
            {
                "strategy": key,
                "regime": g,
                "trades": len(idx),
                "mean_mae": mean("mae"),
                "mean_mfe": mean("mfe"),
                "mean_mae_r": mean("mae_r"),
                "mean_mfe_r": mean("mfe_r"),
                "mean_r": mean("r_multiple"),
            }  # fmt: skip
        )
    out_tables["trade_mae_mfe"] = Table.from_rows(
        mm_rows,
        [
            "strategy",
            "regime",
            "trades",
            "mean_mae",
            "mean_mfe",
            "mean_mae_r",
            "mean_mfe_r",
            "mean_r",
        ],
        name="trade_mae_mfe",
    )
    info["mae_mfe"] = mm_rows
    return out_tables, summary, info


# --------------------------------------------------------------------------- validation


def _validation_section(
    cfg: Mapping[str, Any],
    single: MarketData,
    symbol: str,
    spec: RegimeSpec,
    subject: _Subject,
    ts: list[datetime],
    seed: int,
    ppy: int,
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    from vietquant.features.panel import PERCENTILE_RANK, FeatureSpec, compute_features
    from vietquant.research import validation as val
    from vietquant.stats import rolling_percentile_rank

    try:
        fspec = FeatureSpec.parse(cfg["indicator"])
        panel = compute_features(single, [fspec], horizons=(1,))
    except ValueError as exc:
        raise LabConfigError(f"validation.indicator: {exc}") from None
    if len(fspec.columns) != 1:
        raise LabConfigError("validation.indicator must be a single-output indicator")
    raw = _fins(panel[fspec.columns[0]])
    window = cfg["percentile_window"]
    score = (
        raw
        if fspec.function == PERCENTILE_RANK
        else rolling_percentile_rank(raw, window, min_periods=max(2, window // 2))
    )
    returns = [0.0 if x is None else x for x in subject.returns]
    n = len(returns)
    shift = spec.shift
    hy, md = cfg["hysteresis"], cfg["min_duration"]
    holdout_at = (
        n if cfg["holdout_start"] is None
        else next((i for i, t in enumerate(ts) if t >= cfg["holdout_start"]), n)
    )  # fmt: skip
    common = dict(hysteresis=hy, min_duration=md, shift=shift, periods_per_year=ppy)
    try:
        chosen = val.select_threshold(returns[:holdout_at], score[:holdout_at], qs=cfg["qs"],
                                      **common)  # fmt: skip
        wf = val.walk_forward_filter(
            returns, score, ts, first_is_end=cfg["first_is_end"], step=cfg["step"],
            holdout_start=cfg["holdout_start"], qs=cfg["qs"], **common,
        )  # fmt: skip
    except ValueError as exc:
        raise LabConfigError(f"validation: {exc}") from None
    index = {t: i for i, t in enumerate(ts)}
    oos_pos: list[bool] = []
    for row in wf.folds.rows():
        start, stop = index[row["oos_start"]], index[row["oos_end"]] + 1
        mask = val.filter_mask(score[:stop], sign=row["sign"], q=row["q"], hysteresis=hy,
                               min_duration=md)  # fmt: skip
        pos = ([False] * shift + mask)[:stop]
        oos_pos.extend(pos[start:stop])
    oos_returns = list(wf.oos_returns)
    base_oos = [returns[index[t]] for t in wf.oos_ts]
    first_oos = index[wf.oos_ts[0]]
    oos_raw = [returns[i] for i in range(first_oos, first_oos + len(oos_returns))]
    tables: dict[str, Table] = {
        "threshold_curve": chosen["curve"],
        "walk_forward_folds": wf.folds,
        "walk_forward_oos": Table(
            {"ts": wf.oos_ts, "filtered_return": oos_returns, "unfiltered_return": base_oos,
             "position": oos_pos},
            name="walk_forward_oos",
        ),
        "threshold_stability": Table.from_rows(
            [wf.threshold_stability],
            ["q_mean", "q_std", "q_range", "sign_agreement", "n_changes"],
            name="threshold_stability",
        ),
    }  # fmt: skip
    assert len(oos_raw) == len(oos_returns)
    base_perf = _perf([None, *base_oos], None, ppy)
    info: dict[str, Any] = {
        "indicator": cfg["indicator"],
        "strategy": subject.key,
        "curve": chosen["curve"].to_dict(),
        "chosen": {k: _fin(chosen[k]) if k not in ("sign", "curve") else chosen[k]
                   for k in ("sign", "q", "sharpe", "smoothed")},
        "stitched": {"t": [_ms(t) for t in wf.oos_ts],
                     "filtered": _equity(oos_returns), "unfiltered": _equity(base_oos)},
        "folds": wf.folds.to_dict(),
        "random": None,
        "holdout": None,
    }  # fmt: skip
    summary: dict[str, Any] = {
        "indicator": cfg["indicator"],
        "strategy": subject.key,
        "chosen": info["chosen"],
        "walk_forward": {
            "folds": len(wf.folds),
            "stitched_sharpe": _fin(wf.stitched_sharpe),
            "unfiltered_oos_sharpe": _fin(base_perf["sharpe"]),
            "stability": {k: _fin(v) for k, v in wf.threshold_stability.items()},
        },
        "look_ahead": False,
        "random": None,
        "holdout": None,
    }
    if cfg["random"] is not None:
        bench = val.random_filter_benchmark(
            oos_returns, oos_pos, n=cfg["random"]["n"], seed=seed,
            preserve=cfg["random"]["preserve"], periods_per_year=ppy,
        )  # fmt: skip
        tables["random_benchmark"] = bench["random"]
        sharpes = list(bench["random"]["sharpe"])
        info["random"] = {
            "sharpes": _fins(sharpes),
            "real_sharpe": _fin(bench["real_sharpe"]),
            "percentile": _fin(bench["percentile"]),
            "p_value": _fin(bench["p_value"]),
            "real_exposure": _fin(bench["real_exposure"]),
            "preserve": cfg["random"]["preserve"],
            "n": cfg["random"]["n"],
        }
        summary["random"] = {k: v for k, v in info["random"].items() if k != "sharpes"}
        summary["random"]["basis"] = "walk_forward_oos"
    if cfg["holdout_start"] is not None:
        holdout = val.Holdout(returns, score, ts, start=cfg["holdout_start"])
        hp = dict(sign=chosen["sign"], q=chosen["q"], **common)
        cached = False
        try:
            res = holdout.evaluate(**hp)
        except val.HoldoutUsedError:
            res = holdout.result
            cached = True
            if res is None or (res["sign"], res["q"]) != (chosen["sign"], chosen["q"]):
                raise LabConfigError(
                    "validation.holdout_start: this holdout was already evaluated in this "
                    "process with a different filter; a holdout can be used once"
                ) from None
        seg = returns[holdout_at:]
        unfiltered = _perf([None, *seg], None, ppy)
        info["holdout"] = {
            **{k: _fin(v) if isinstance(v, float) else v for k, v in res.items()},
            "start": _ms(ts[holdout_at]) if holdout_at < n else None,
            "unfiltered_sharpe": _fin(unfiltered["sharpe"]),
            "already_evaluated": cached,
        }
        summary["holdout"] = info["holdout"]
        tables["holdout"] = Table.from_rows(
            [info["holdout"]], list(info["holdout"]), name="holdout"
        )
    return tables, summary, info


# --------------------------------------------------------------------------- payload


def _metric(key: str, label: str, value: Any, fmt: str) -> dict[str, Any]:
    return {"key": key, "label": label, "value": _fin(value), "format": fmt}


def _table_cols(table: Table, columns: Sequence[str]) -> dict[str, list[Any]]:
    return {c: [_fin(v) if isinstance(v, float) else v for v in table[c]] for c in columns}


def _build_payload(ctx: dict[str, Any]) -> dict[str, Any]:
    cfg, base, spec = ctx["cfg"], ctx["base"], ctx["spec"]
    tables, summary = ctx["tables"], ctx["summary"]
    ts = [_ms(t) for t in base.table["ts"]]
    reg = summary["regimes"]
    metrics = [
        _metric("bars", "Bars", len(ts), "int"),
        _metric("switches", "Switches", reg["n_switches"], "int"),
        _metric("switches_single", "Switches (raw)", reg["n_switches_single_threshold"], "int"),
        _metric("mean_spell", "Mean spell", reg["mean_spell"], "periods"),
        _metric("indicator_lag", "Decision lag", reg["decision_lag_bars"], "periods"),
        _metric("short_spells", "Spells < lag", reg["share_spells_shorter_than_lag"], "pct"),
    ]  # fmt: skip
    if "acf" in summary:
        metrics += [
            _metric("acf_ret", "ACF(1) returns", summary["acf"]["returns"]["lag1"], "ratio"),
            _metric("acf_abs", "ACF(1) |returns|", summary["acf"]["abs_returns"]["lag1"], "ratio"),
        ]
    for key, row in summary.get("uses", {}).get("series", {}).items():
        if key.endswith("_base"):
            name = key[:-5].replace("_", " ").capitalize()
            metrics.append(_metric(f"sharpe_{key}", f"{name} Sharpe", row["sharpe"], "ratio"))
        elif key.endswith("_filter"):
            name = key[:-7].replace("_", " ").capitalize() + " Sharpe, gated"
            metrics.append(_metric(f"sharpe_{key}", name, row["sharpe"], "ratio"))
    v = summary.get("validation")
    if v:
        wf = v["walk_forward"]["stitched_sharpe"]
        metrics.append(_metric("wf_sharpe", "Walk-forward Sharpe", wf, "ratio"))
        if v.get("random"):
            pct = v["random"]["percentile"]
            share = None if pct is None else pct / 100
            metrics.append(_metric("random_pct", "Beats random", share, "pct"))
            p_value = v["random"]["p_value"]
            metrics.append(_metric("random_p", "Random p-value", p_value, "ratio"))
        if v.get("holdout"):
            hold = v["holdout"]["sharpe"]
            metrics.append(_metric("holdout_sharpe", "Holdout Sharpe", hold, "ratio"))
    payload: dict[str, Any] = {
        "kind": "regime",
        "title": cfg["title"],
        "subtitle": (
            f"{cfg['symbol']} · {spec.volatility} × {spec.direction} · {len(ts)} bars · "
            f"{ctx['loaded'].source}"
        ),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": list(summary["warnings"]),
        "metrics": metrics,
        "price": {
            "symbol": cfg["symbol"],
            "labels": list(REGIME_LABELS),
            "t": ts,
            "close": [float(x) for x in base.table["close"]],
            "regime": base.labels,
            "regime_single": list(tables["regimes"]["regime_single_threshold"]),
        },
    }
    ind = ctx["indicator_values"]
    panels = []
    for name in cfg["indicators"]:
        is_vol = name in VOLATILITY_INDICATORS
        q = spec.vol_quantile if is_vol else spec.dir_quantile
        main = name in (spec.volatility, spec.direction)
        panels.append(
            {
                "name": name,
                "axis": "volatility" if is_vol else "direction",
                "values": ind["values"][name],
                "pct": ind["pct"][name],
                "enter": q + spec.hysteresis if main else None,
                "exit": q - spec.hysteresis if main else None,
                "quantile": q if main else None,
                "lag": summary["indicators"]["lags"][name],
            }
        )
    names = cfg["indicators"]
    corr = {(r["a"], r["b"]): r["pearson"] for r in tables["indicator_correlation"].rows()}
    payload["indicators"] = {
        "panels": panels,
        "correlation": {"names": names, "matrix": [[_fin(corr[(a, b)]) for b in names]
                                                    for a in names]},
    }  # fmt: skip
    if "acf" in tables:
        t = tables["acf"]
        sel = {}
        for series in ("returns", "abs_returns"):
            idx = [i for i, s in enumerate(t["series"]) if s == series]
            sel[series] = {
                c: [(_fin(t[c][i]) if c != "lag" else int(t[c][i])) for i in idx]
                for c in ("lag", "acf", "lower", "upper", "p_value")
            }
            sel[series]["ljung_box_p"] = summary["acf"][series]["ljung_box_p"]
        payload["acf"] = sel
    labels_present = [r for r in REGIME_LABELS]
    pt = tables["persistence_transition"]
    tm = {(r["from"], r["to"]): _fin(r["prob"]) for r in pt.rows()}
    present = [r for r in labels_present if any(k[0] == r for k in tm)]
    spells = tables["persistence_spells"]
    payload["persistence"] = {
        "labels": present,
        "matrix": [[tm.get((a, b)) for b in present] for a in present],
        "spell_regime": list(spells["regime"]),
        "spell_length": [int(x) for x in spells["length"]],
        "lag": reg["decision_lag_bars"],
    }
    payload["whipsaw"] = _table_cols(
        tables["whipsaw"], ["variant", "n_switches", "spells", "mean_spell",
                            "share_shorter_than_lag"]
    )  # fmt: skip
    perf = tables["regime_performance"]
    subjects = list(dict.fromkeys(perf["subject"]))
    payload["performance"] = {
        "subjects": [
            {
                "name": s,
                **_table_cols(
                    Table({c: [v for v, sub in zip(perf[c], perf["subject"], strict=True)
                               if sub == s] for c in perf.columns}),
                    ["regime", "bars", "share", "ann_return", "ann_vol", "sharpe", "hit_rate",
                     "max_drawdown"],
                ),
            }
            for s in subjects
        ]
    }  # fmt: skip
    if "uses_returns" in tables:
        ur = tables["uses_returns"]
        payload["uses"] = {
            "t": ts,
            "series": [
                {
                    "key": r["key"],
                    "strategy": r["strategy"],
                    "use": r["use"],
                    "equity": _equity(list(ur[r["key"]])),
                    "sharpe": _fin(r["sharpe"]),
                    "ann_return": _fin(r["ann_return"]),
                    "max_drawdown": _fin(r["max_drawdown"]),
                    "exposure": _fin(r["exposure"]),
                }
                for r in tables["uses_summary"].rows()
            ],
        }
    la = tables["lookahead"]
    payload["lookahead"] = {
        "note": LOOK_AHEAD_NOTE,
        "label_agreement": summary["lookahead"]["label_agreement"],
        **_table_cols(la, ["strategy", "variant", "label", "look_ahead", "sharpe", "ann_return",
                           "sharpe_vs_causal"]),
    }  # fmt: skip
    if ctx["hmm_info"] is not None:
        f = ctx["hmm_info"]["filtered"]
        s = ctx["hmm_info"]["smoothed"]
        k = summary["hmm"]["n_states"]
        feats = summary["hmm"]["features"]
        hp = tables["hmm_params"]
        payload["hmm"] = {
            "t": [_ms(x) for x in f["ts"]],
            "filtered": [list(f[f"p_state_{j}"]) for j in range(k)],
            "smoothed": [list(s[f"p_state_{j}"]) for j in range(k)],
            "features": feats,
            "means": [[_fin(hp[f"mean_{x}"][j]) for x in feats] for j in range(k)],
            "variances": [[_fin(hp[f"var_{x}"][j]) for x in feats] for j in range(k)],
            "transition": [
                [_fin(r["prob"]) for r in tables["hmm_transition"].rows() if r["from"] == i]
                for i in range(k)
            ],
            "in_sample": summary["hmm"]["parameters_in_sample"],
        }
    if ctx["jump_info"] is not None:
        on, back = ctx["jump_info"]["online"], ctx["jump_info"]["insample"]
        js = summary["jump"]
        k = js["n_states"]
        payload["jump"] = {
            "t": [_ms(x) for x in on["ts"]],
            "online": [_fins(list(on[f"p_state_{j}"])) for j in range(k)],
            "insample": [_fins(list(back[f"p_state_{j}"])) for j in range(k)],
            "states": js["states"],
            "transition": [
                [_fin(r["prob"]) for r in tables["jump_transition"].rows() if r["from"] == i]
                for i in range(k)
            ],
            "features": js["features"],
            "jump_penalty": js["jump_penalty"],
            "label_agreement": js["label_agreement"],
            "in_sample": js["parameters_in_sample"],
        }
    if ctx["trade_info"]:
        payload["trades"] = {"strategies": list(ctx["trade_info"].values())}
    if "snooping" in summary:
        payload["snooping"] = summary["snooping"]
    if ctx["validation_info"] is not None:
        vi = dict(ctx["validation_info"])
        folds = vi["folds"]
        vi["folds"] = {
            "fold": folds["fold"],
            "oos_start": [_ms(x) for x in folds["oos_start"]],
            "oos_end": [_ms(x) for x in folds["oos_end"]],
            "sign": folds["sign"],
            "q": _fins(folds["q"]),
            "is_sharpe": _fins(folds["is_sharpe"]),
            "oos_sharpe": _fins(folds["oos_sharpe"]),
        }
        vi["curve"] = {k: _fins(v) if k != "sign" else v for k, v in vi["curve"].items()}
        vi["stability"] = summary["validation"]["walk_forward"]["stability"]
        vi["stitched_sharpe"] = summary["validation"]["walk_forward"]["stitched_sharpe"]
        payload["validation"] = vi
    return payload


# --------------------------------------------------------------------------- entry point


def run_regime_study(config: Mapping[str, Any], *, base_dir: Path | None = None) -> RegimeStudy:
    """Run every section of the config and return summary, tables and dashboard payload."""
    cfg = _parse(config, base_dir)
    loaded: LoadedData = cfg["loaded"]
    symbol, spec, ppy, seed = cfg["symbol"], cfg["spec"], cfg["ppy"], cfg["seed"]
    data = loaded.data
    base = _classified(data, symbol, spec)
    ts = list(base.table["ts"])
    ts_ns = [to_ns(t) for t in ts]
    labels = base.labels
    tables: dict[str, Table] = {}
    summary: dict[str, Any] = {
        "title": cfg["title"],
        "symbol": symbol,
        "bars": len(ts),
        "spec": spec.to_dict(),
        "seed": seed,
        "warnings": [lab.SIMULATION_WARNING] if loaded.source == "synthetic" else [],
    }
    ret = [float(x) for x in base.table["ret"][1:]]
    if cfg["acf"] is not None:
        tables["acf"], summary["acf"] = _acf_section(ret, cfg["acf"])
    ind_tables, summary["indicators"], ind_values = _indicator_section(
        data, symbol, spec, base, cfg["indicators"]
    )
    tables.update(ind_tables)
    single_labels = _single_threshold(base)
    reg_tables, summary["regimes"] = _regime_section(
        base, single_labels, spec, summary["indicators"]["lags"]
    )
    tables.update(reg_tables)

    hmm_info = None
    if cfg["hmm"] is not None:
        hmm_tables, summary["hmm"], hmm_info = _hmm_section(data, symbol, cfg["hmm"], seed)
        tables.update(hmm_tables)
        summary["warnings"].extend(summary["hmm"]["warnings"])
    jump_info = None
    if cfg["jump"] is not None:
        jump_tables, summary["jump"], jump_info = _jump_section(data, symbol, cfg["jump"], seed)
        tables.update(jump_tables)
        summary["warnings"].extend(summary["jump"]["warnings"])

    single = _single(data, symbol)
    market_returns: list[float | None] = [None if x is None else float(x)
                                          for x in base.table["ret"]]  # fmt: skip
    subjects = [
        _Subject(
            "market",
            market_returns,
            [1.0] * len(ts),
            list(_MARKET_ALLOW),
            {r: 1.0 if r in _MARKET_ALLOW else _GAP for r in REGIME_LABELS},
        )  # fmt: skip
    ]
    strategies: list[_Subject] = []
    for key, sc in cfg["strategies"].items():
        result, returns, exposure = _run_one(
            single, loaded, symbol, key, sc["name"], sc["params"], sc["allow_short"]
        )
        strategies.append(_Subject(key, returns, exposure, sc["allow"], sc["sizes"], result, sc))
    subjects.extend(strategies)

    perf_rows: list[dict[str, Any]] = []
    for s in subjects:
        table = regime_performance(s.returns, _lagged(labels, spec.shift), periods_per_year=ppy)
        perf_rows.extend({"subject": s.key, **r} for r in table.rows())
    pcols = ["subject", "regime", "bars", "share", "ann_return", "ann_vol", "sharpe", "hit_rate",
             "max_drawdown"]  # fmt: skip
    tables["regime_performance"] = Table.from_rows(perf_rows, pcols, name="regime_performance")
    summary["performance"] = {
        s.key: {r["regime"]: {"sharpe": _fin(r["sharpe"]), "bars": r["bars"]}
                for r in perf_rows if r["subject"] == s.key}
        for s in subjects
    }  # fmt: skip

    if strategies:
        uses_tables, summary["uses"], _ = _uses_section(
            strategies, labels, spec, ts, single, loaded, symbol, ppy
        )
        tables.update(uses_tables)
    look_tables, summary["lookahead"] = _lookahead_section(
        data, symbol, spec, base, subjects, hmm_info, jump_info, ts, ppy
    )
    tables.update(look_tables)

    trade_info: dict[str, Any] = {}
    if cfg["trades"] is not None:
        parts: dict[str, list[Table]] = {}
        summary["trades"] = {}
        for s in strategies:
            t_tables, t_summary, info = _trades_section(
                cfg["trades"], s, single, loaded, labels, ts_ns, seed
            )
            summary["trades"][s.key] = t_summary
            trade_info[s.key] = info
            for name, table in t_tables.items():
                parts.setdefault(name, []).append(table)
        for name, items in parts.items():
            if name.startswith("trades_"):
                tables[name] = items[0]
            else:
                merged = {c: [v for t in items for v in t[c]] for c in items[0].columns}
                tables[name] = Table(merged, name=name)
        sn = cfg["trades"]["snooping"]
        if sn is not None:
            from vietquant.research.trades import snooping_experiment

            summary["snooping"] = snooping_experiment(seed=seed, **sn)
            tables["snooping"] = Table.from_rows(
                [summary["snooping"]], list(summary["snooping"]), name="snooping"
            )

    validation_info = None
    if cfg["validation"] is not None:
        vcfg = cfg["validation"]
        pick = vcfg["strategy"] or (strategies[0].key if strategies else "market")
        subject = next(s for s in subjects if s.key == pick)
        v_tables, summary["validation"], validation_info = _validation_section(
            vcfg, single, symbol, spec, subject, ts, seed, ppy
        )
        tables.update(v_tables)

    payload = _build_payload(
        {
            "cfg": cfg, "base": base, "spec": spec, "loaded": loaded, "tables": tables,
            "summary": summary, "indicator_values": ind_values, "hmm_info": hmm_info,
            "jump_info": jump_info,
            "trade_info": trade_info, "validation_info": validation_info,
        }
    )  # fmt: skip
    if summary["lookahead"]["look_ahead"]:
        summary["warnings"].append(LOOK_AHEAD_NOTE + " See the look-ahead comparison.")
    payload["warnings"] = list(summary["warnings"])
    return RegimeStudy(_safe(summary), tables, _safe(payload))
