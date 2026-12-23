"""The regime study config: its strict parser and the bundled demo config."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vietquant import plugins
from vietquant.core.spec import (
    LabConfigError,
    _int,
    _number,
    _object,
    _text,
    _timestamp,
)
from vietquant.data.spec import load_data
from vietquant.regimes.classify import (
    DIRECTION_INDICATORS,
    REGIME_LABELS,
    VOLATILITY_INDICATORS,
    RegimeSpec,
)
from vietquant.regimes.jump import FEATURE_KINDS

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
        # None: inferred from the symbol's bars in run_regime_study
        "ppy": None
        if spec.get("periods_per_year") is None
        else _int(spec["periods_per_year"], "periods_per_year", 1, 1_000_000),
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
