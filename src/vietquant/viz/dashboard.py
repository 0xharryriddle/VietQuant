"""Self-contained HTML dashboards for the Lab layer.

Pages inline ``assets/dashboard.css``/``assets/dashboard.js`` and the JSON payload, so they open
from ``file://`` with no network.  This module only validates and embeds plain dicts (the schemas
are enforced by :func:`validate_payload`); it imports nothing from the engine or book modules.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import cache
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Any

from vietquant.viz.provenance import DATA_SOURCES

__all__ = [
    "METRIC_FORMATS",
    "render_dashboard",
    "render_index",
    "render_live_page",
    "validate_payload",
    "write_dashboard",
]

METRIC_FORMATS = frozenset({"pct", "ratio", "num", "int", "money", "bps", "periods"})
_KINDS = (
    "backtest", "orderbook", "dataset", "regime", "rl", "portfolio", "runtime", "markets",
    "rl_walk_forward", "rl_tune", "rl_offline", "marl",
    "optimization", "factor", "hft", "event_study", "portfolio_opt",
)  # fmt: skip
_SIDES = frozenset({"buy", "sell"})
_SEVERITIES = ("info", "warning", "error")
_DIRECTIONS = frozenset({"long", "short"})


@cache
def _asset(name: str) -> str:
    return files("vietquant.viz").joinpath("assets", name).read_text(encoding="utf-8")


# ---------------------------------------------------------------- validation


def _fail(message: str) -> ValueError:
    return ValueError(f"invalid dashboard payload: {message}")


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _require(mapping: Mapping[str, Any], keys: Sequence[str], where: str) -> None:
    for key in keys:
        if key not in mapping:
            raise _fail(f"{where} missing key {key!r}")


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{where} must be an object")
    return value


def _list(value: object, where: str) -> Sequence[Any]:
    if not isinstance(value, list | tuple):
        raise _fail(f"{where} must be an array")
    return value


def _numbers(value: object, where: str, *, nullable: bool = False) -> Sequence[Any]:
    items = _list(value, where)
    for item in items:
        if item is None and nullable:
            continue
        if not _is_number(item):
            raise _fail(f"{where} must contain only finite numbers")
    return items


def _same_length(arrays: Mapping[str, Sequence[Any]], where: str) -> None:
    if len({len(a) for a in arrays.values()}) > 1:
        raise _fail(f"{where} arrays must have equal length")


def _columns(
    obj: Mapping[str, Any], required: Sequence[str], optional: Sequence[str], where: str
) -> Mapping[str, Sequence[Any]]:
    """Validates parallel numeric columns; optional ones may be null or contain nulls."""
    _require(obj, required, where)
    cols = {k: _numbers(obj[k], f"{where}.{k}") for k in required}
    for key in optional:
        if obj.get(key) is not None:
            cols[key] = _numbers(obj[key], f"{where}.{key}", nullable=True)
    _same_length(cols, where)
    return cols


def _check_metrics(metrics: object) -> None:
    for i, m in enumerate(_list(metrics, "metrics")):
        entry = _mapping(m, f"metrics[{i}]")
        _require(entry, ("key", "label", "value", "format"), f"metrics[{i}]")
        if not isinstance(entry["key"], str) or not isinstance(entry["label"], str):
            raise _fail(f"metrics[{i}] key and label must be strings")
        if entry["format"] not in METRIC_FORMATS:
            raise _fail(f"metrics[{i}] has unknown format {entry['format']!r}")
        if entry["value"] is not None and not _is_number(entry["value"]):
            raise _fail(f"metrics[{i}] value must be a finite number or null")


def _check_matrix(matrix: object, rows: int, cols: int, where: str) -> None:
    data = _list(matrix, where)
    if len(data) != rows:
        raise _fail(f"{where} must have {rows} rows")
    for row in data:
        if len(_numbers(row, where, nullable=True)) != cols:
            raise _fail(f"{where} rows must have {cols} columns")


def _strings(value: object, where: str) -> Sequence[Any]:
    items = _list(value, where)
    if not all(isinstance(item, str) for item in items):
        raise _fail(f"{where} must contain only strings")
    return items


def _table(obj: object, where: str, spec: Mapping[str, str]) -> int:
    """Parallel columns of equal length; kinds: ``str``, ``num``, ``num?`` (nullable), ``dir``."""
    cols = _mapping(obj, where)
    _require(cols, tuple(spec), where)
    lengths: set[int] = set()
    for key, kind in spec.items():
        if kind == "str":
            items = _strings(cols[key], f"{where}.{key}")
        elif kind == "dir":
            items = _strings(cols[key], f"{where}.{key}")
            if not all(item in _DIRECTIONS for item in items):
                raise _fail(f"{where}.{key} must be long or short")
        else:
            items = _numbers(cols[key], f"{where}.{key}", nullable=kind == "num?")
        lengths.add(len(items))
    if len(lengths) > 1:
        raise _fail(f"{where} columns must have equal length")
    return lengths.pop()


def _check_backtest_extras(p: Mapping[str, Any]) -> None:
    """Optional analysis sections; each is validated strictly when present."""
    for i, entry in enumerate(_list(p.get("drawdowns") or [], "drawdowns")):
        item = _mapping(entry, f"drawdowns[{i}]")
        _require(item, ("start", "trough", "recovery", "depth", "length"), f"drawdowns[{i}]")
        for key in ("start", "trough", "depth"):
            if not _is_number(item[key]):
                raise _fail(f"drawdowns[{i}].{key} must be a finite number")
        if item["recovery"] is not None and not _is_number(item["recovery"]):
            raise _fail(f"drawdowns[{i}].recovery must be a finite number or null")
        if not (isinstance(item["length"], int) and not isinstance(item["length"], bool)):
            raise _fail(f"drawdowns[{i}].length must be an integer")
    if p.get("annual_returns") is not None:
        annual = _mapping(p["annual_returns"], "annual_returns")
        spec = {"years": "num", "strategy": "num?"}
        if annual.get("benchmark") is not None:
            spec["benchmark"] = "num?"
        _table(annual, "annual_returns", spec)
        if not all(isinstance(y, int) for y in annual["years"]):
            raise _fail("annual_returns.years must be integers")
    if p.get("allocation") is not None:
        _check_weights(_mapping(p["allocation"], "allocation"))
    if p.get("contribution") is not None:
        _table(p["contribution"], "contribution", {"symbols": "str", "pnl": "num"})
    if p.get("trades") is not None:
        _table(
            p["trades"],
            "trades",
            {
                "symbol": "str",
                "direction": "dir",
                "entry": "num",
                "exit": "num",
                "holding": "num",
                "pnl": "num",
                "ret": "num",
            },
        )
    if p.get("qq") is not None:
        _table(p["qq"], "qq", {"theoretical": "num", "sample": "num"})
    if p.get("regime") is not None:
        _check_regime(_mapping(p["regime"], "regime"))


def _check_regime(r: Mapping[str, Any]) -> None:
    """Regime section: ``regime[i]`` is the label (or null) known at the close of ``t[i]``."""
    _require(r, ("t", "regime", "vol_pct", "dir_pct"), "regime")
    times = _numbers(r["t"], "regime.t")
    labels = _list(r["regime"], "regime.regime")
    if not all(x is None or isinstance(x, str) for x in labels):
        raise _fail("regime.regime must contain strings or null")
    percentiles = {
        key: _numbers(r[key], f"regime.{key}", nullable=True) for key in ("vol_pct", "dir_pct")
    }
    _same_length({"t": times, "regime": labels, **percentiles}, "regime")


def _check_backtest(p: Mapping[str, Any]) -> None:
    _require(
        p,
        ("series", "returns", "monthly_returns", "prices", "fills", "weights", "correlation"),
        "payload",
    )
    series = _mapping(p["series"], "series")
    _columns(
        series,
        ("t", "equity", "drawdown"),
        (
            "benchmark",
            "rolling_sharpe",
            "rolling_vol",
            "gross_exposure",
            "net_exposure",
            "rolling_beta",
            "rolling_corr",
            "turnover",
            "cum_fees",
        ),
        "series",
    )
    _numbers(p["returns"], "returns")
    for i, m in enumerate(_list(p["monthly_returns"], "monthly_returns")):
        entry = _mapping(m, f"monthly_returns[{i}]")
        _require(entry, ("year", "month", "value"), f"monthly_returns[{i}]")
        if not (isinstance(entry["year"], int) and isinstance(entry["month"], int)):
            raise _fail(f"monthly_returns[{i}] year and month must be integers")
        if not 1 <= entry["month"] <= 12:
            raise _fail(f"monthly_returns[{i}] month must be 1-12")
        if entry["value"] is not None and not _is_number(entry["value"]):
            raise _fail(f"monthly_returns[{i}] value must be a finite number or null")
    for symbol, bars in _mapping(p["prices"], "prices").items():
        _columns(
            _mapping(bars, f"prices.{symbol}"),
            ("t", "o", "h", "l", "c", "v"),
            (),
            f"prices.{symbol}",
        )
    for i, f in enumerate(_list(p["fills"], "fills")):
        fill = _mapping(f, f"fills[{i}]")
        _require(fill, ("t", "symbol", "side", "qty", "price", "fee"), f"fills[{i}]")
        if fill["side"] not in _SIDES or not isinstance(fill["symbol"], str):
            raise _fail(f"fills[{i}] needs a string symbol and side buy/sell")
        for key in ("t", "qty", "price", "fee"):
            if not _is_number(fill[key]):
                raise _fail(f"fills[{i}].{key} must be a finite number")
    _check_weights(_mapping(p["weights"], "weights"))
    corr = _mapping(p["correlation"], "correlation")
    _require(corr, ("symbols", "matrix"), "correlation")
    size = len(_list(corr["symbols"], "correlation.symbols"))
    _check_matrix(corr["matrix"], size, size, "correlation.matrix")
    if p.get("factor") is not None:
        _check_factor(_mapping(p["factor"], "factor"))
    if p.get("sweep") is not None:
        _check_sweep(_mapping(p["sweep"], "sweep"))
    _check_backtest_extras(p)


def _check_weights(w: Mapping[str, Any]) -> None:
    """``values`` is time-major: ``values[i][k]`` is the weight of ``symbols[k]`` at ``t[i]``."""
    _require(w, ("t", "symbols", "values"), "weights")
    times = _numbers(w["t"], "weights.t")
    symbols = _list(w["symbols"], "weights.symbols")
    _check_matrix(w["values"], len(times), len(symbols), "weights.values")


def _check_factor(f: Mapping[str, Any]) -> None:
    _require(f, ("name", "ic", "quantiles"), "factor")
    _columns(_mapping(f["ic"], "factor.ic"), ("t", "value"), (), "factor.ic")
    q = _mapping(f["quantiles"], "factor.quantiles")
    _require(q, ("labels", "mean_return"), "factor.quantiles")
    labels = _list(q["labels"], "factor.quantiles.labels")
    if len(labels) != len(
        _numbers(q["mean_return"], "factor.quantiles.mean_return", nullable=True)
    ):
        raise _fail("factor.quantiles arrays must have equal length")

    if f.get("decay") is not None:
        _table(
            _mapping(f["decay"], "factor.decay"), "factor.decay", {"horizons": "num", "ic": "num?"}
        )


def _check_sweep(s: Mapping[str, Any]) -> None:
    _require(s, ("x_param", "y_param", "x_values", "y_values", "metric", "matrix"), "sweep")
    _check_matrix(
        s["matrix"],
        len(_list(s["y_values"], "sweep.y_values")),
        len(_list(s["x_values"], "sweep.x_values")),
        "sweep.matrix",
    )


def _check_levels(levels: object, where: str) -> None:
    for level in _list(levels, where):
        if not (
            isinstance(level, list | tuple)
            and len(level) == 2
            and all(_is_number(x) for x in level)
        ):
            raise _fail(f"{where} must be [price, size] pairs of finite numbers")


def _check_orderbook(p: Mapping[str, Any]) -> None:
    _require(p, ("instrument", "frames", "trades"), "payload")
    instrument = _mapping(p["instrument"], "instrument")
    _require(instrument, ("symbol", "tick_size"), "instrument")
    if not (_is_number(instrument["tick_size"]) and instrument["tick_size"] > 0):
        raise _fail("instrument.tick_size must be a positive finite number")
    for i, f in enumerate(_list(p["frames"], "frames")):
        frame = _mapping(f, f"frames[{i}]")
        _require(frame, ("t", "bids", "asks"), f"frames[{i}]")
        if not _is_number(frame["t"]):
            raise _fail(f"frames[{i}].t must be a finite number")
        _check_levels(frame["bids"], f"frames[{i}].bids")
        _check_levels(frame["asks"], f"frames[{i}].asks")
        for key in ("mid", "microprice", "spread", "imbalance", "ofi", "last_price", "volume"):
            if frame.get(key) is not None and not _is_number(frame[key]):
                raise _fail(f"frames[{i}].{key} must be a finite number or null")
    for i, tr in enumerate(_list(p["trades"], "trades")):
        trade = _mapping(tr, f"trades[{i}]")
        _require(trade, ("t", "price", "qty", "side"), f"trades[{i}]")
        if trade["side"] not in _SIDES or not all(
            _is_number(trade[k]) for k in ("t", "price", "qty")
        ):
            raise _fail(f"trades[{i}] needs finite t/price/qty and side buy/sell")
    if p.get("agent") is not None:
        _check_agent(_mapping(p["agent"], "agent"))
    if p.get("volume_profile") is not None:
        _table(p["volume_profile"], "volume_profile", {"price": "num", "buy": "num", "sell": "num"})
    if p.get("spread_hist") is not None:
        _table(p["spread_hist"], "spread_hist", {"ticks": "num", "count": "num"})
    if p.get("stylised") is not None:
        _check_stylised(_mapping(p["stylised"], "stylised"))


def _check_stylised(s: Mapping[str, Any]) -> None:
    """Optional ``stylised`` section of an agent-based order-book run (return statistics)."""
    _require(s, ("horizon_s", "returns", "acf_returns", "acf_abs", "white_noise_band"), "stylised")
    if not (_is_number(s["horizon_s"]) and s["horizon_s"] > 0):
        raise _fail("stylised.horizon_s must be a positive finite number")
    if len(_numbers(s["returns"], "stylised.returns")) < 2:
        raise _fail("stylised.returns needs at least two returns")
    lags = len(_numbers(s["acf_returns"], "stylised.acf_returns"))
    if not lags or len(_numbers(s["acf_abs"], "stylised.acf_abs")) != lags:
        raise _fail("stylised.acf_returns and stylised.acf_abs must be nonempty and equal length")
    if not (_is_number(s["white_noise_band"]) and s["white_noise_band"] > 0):
        raise _fail("stylised.white_noise_band must be a positive finite number")
    for key in ("return_std", "skewness", "kurtosis", "hill_alpha"):
        _nullable_number(s.get(key), f"stylised.{key}")


def _check_agent(a: Mapping[str, Any]) -> None:
    _columns(a, ("t", "inventory", "pnl"), ("bid", "ask", "spread_pnl", "inventory_pnl"), "agent")
    for i, f in enumerate(_list(a.get("fills", []), "agent.fills")):
        fill = _mapping(f, f"agent.fills[{i}]")
        _require(fill, ("t", "price", "qty", "side"), f"agent.fills[{i}]")
        if fill["side"] not in _SIDES or not all(
            _is_number(fill[k]) for k in ("t", "price", "qty")
        ):
            raise _fail(f"agent.fills[{i}] needs finite t/price/qty and side buy/sell")


def _check_dataset(p: Mapping[str, Any]) -> None:
    _require(
        p,
        ("summary", "symbol_stats", "coverage", "issues", "prices", "returns", "correlation"),
        "payload",
    )
    summary = _mapping(p["summary"], "summary")
    _require(summary, ("ok", "frequency", "start", "end"), "summary")
    if not isinstance(summary["ok"], bool):
        raise _fail("summary.ok must be a boolean")
    if summary["frequency"] is not None and not isinstance(summary["frequency"], str):
        raise _fail("summary.frequency must be a string or null")
    for key in ("start", "end"):
        if summary[key] is not None and not _is_number(summary[key]):
            raise _fail(f"summary.{key} must be a finite number or null")
    stats = _mapping(p["symbol_stats"], "symbol_stats")
    _table(
        stats,
        "symbol_stats",
        {
            "symbol": "str",
            "rows": "num?",
            "first": "num?",
            "last": "num?",
            "missing": "num?",
            "duplicates": "num?",
            "invalid_ohlc": "num?",
            "zero_volume": "num?",
            "outliers": "num?",
            "stale": "num?",
            "coverage": "num?",
        },
    )
    cov = _mapping(p["coverage"], "coverage")
    _require(cov, ("symbols", "periods", "expected", "present"), "coverage")
    symbols = _strings(cov["symbols"], "coverage.symbols")
    periods = _strings(cov["periods"], "coverage.periods")
    for key in ("expected", "present"):
        _check_matrix(cov[key], len(symbols), len(periods), f"coverage.{key}")
        for row in cov[key]:
            if any(v is None or v < 0 for v in row):
                raise _fail(f"coverage.{key} must be non-negative numbers")
    issues = _mapping(p["issues"], "issues")
    _require(issues, ("total", "kinds", "rows"), "issues")
    if not (isinstance(issues["total"], int) and not isinstance(issues["total"], bool)):
        raise _fail("issues.total must be an integer")
    for kind, count in _mapping(issues["kinds"], "issues.kinds").items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise _fail(f"issues.kinds.{kind} must be a non-negative integer")
    for i, row in enumerate(_list(issues["rows"], "issues.rows")):
        entry = _mapping(row, f"issues.rows[{i}]")
        _require(entry, ("symbol", "t", "kind", "severity", "detail"), f"issues.rows[{i}]")
        if not all(isinstance(entry[k], str) for k in ("symbol", "kind", "detail")):
            raise _fail(f"issues.rows[{i}] symbol, kind and detail must be strings")
        if entry["severity"] not in _SEVERITIES:
            raise _fail(f"issues.rows[{i}].severity must be one of {', '.join(_SEVERITIES)}")
        if entry["t"] is not None and not _is_number(entry["t"]):
            raise _fail(f"issues.rows[{i}].t must be a finite number or null")
    for symbol, bars in _mapping(p["prices"], "prices").items():
        _columns(
            _mapping(bars, f"prices.{symbol}"),
            ("t", "o", "h", "l", "c", "v"),
            (),
            f"prices.{symbol}",
        )
    _numbers(p["returns"], "returns")
    corr = _mapping(p["correlation"], "correlation")
    _require(corr, ("symbols", "matrix"), "correlation")
    size = len(_strings(corr["symbols"], "correlation.symbols"))
    _check_matrix(corr["matrix"], size, size, "correlation.matrix")


def _sized(value: object, n: int, where: str, *, nullable: bool = True) -> Sequence[Any]:
    items = _numbers(value, where, nullable=nullable)
    if len(items) != n:
        raise _fail(f"{where} must have {n} entries")
    return items


def _flags(value: object, where: str) -> Sequence[Any]:
    items = _list(value, where)
    if not all(isinstance(x, bool) or x in (0, 1) and not isinstance(x, float) for x in items):
        raise _fail(f"{where} must contain only booleans")
    return items


def _nullable_number(value: object, where: str) -> None:
    if value is not None and not _is_number(value):
        raise _fail(f"{where} must be a finite number or null")


def _regime_names(value: object, allowed: Sequence[str], where: str, n: int) -> None:
    items = _list(value, where)
    if len(items) != n:
        raise _fail(f"{where} must have {n} entries")
    if not all(x is None or x in allowed for x in items):
        raise _fail(f"{where} must contain only known regime names or null")


def _check_regime_indicators(ind: Mapping[str, Any], n: int) -> None:
    for i, entry in enumerate(_list(ind.get("panels", []), "indicators.panels")):
        where = f"indicators.panels[{i}]"
        panel = _mapping(entry, where)
        _require(panel, ("name", "axis", "values", "pct"), where)
        if not isinstance(panel["name"], str) or panel["axis"] not in ("volatility", "direction"):
            raise _fail(f"{where} needs a string name and axis volatility/direction")
        _sized(panel["values"], n, f"{where}.values")
        _sized(panel["pct"], n, f"{where}.pct")
        for key in ("enter", "exit", "quantile", "lag"):
            _nullable_number(panel.get(key), f"{where}.{key}")
    if ind.get("correlation") is not None:
        corr = _mapping(ind["correlation"], "indicators.correlation")
        _require(corr, ("names", "matrix"), "indicators.correlation")
        size = len(_strings(corr["names"], "indicators.correlation.names"))
        _check_matrix(corr["matrix"], size, size, "indicators.correlation.matrix")


def _check_regime_validation(v: Mapping[str, Any]) -> None:
    _require(v, ("indicator", "curve", "chosen", "stitched", "folds"), "validation")
    if not isinstance(v["indicator"], str):
        raise _fail("validation.indicator must be a string")
    _columns(_mapping(v["curve"], "validation.curve"), ("sign", "q", "sharpe", "smoothed"), (),
             "validation.curve")  # fmt: skip
    chosen = _mapping(v["chosen"], "validation.chosen")
    _require(chosen, ("sign", "q"), "validation.chosen")
    st = _mapping(v["stitched"], "validation.stitched")
    _require(st, ("t", "filtered", "unfiltered"), "validation.stitched")
    count = len(_numbers(st["t"], "validation.stitched.t"))
    _sized(st["filtered"], count, "validation.stitched.filtered", nullable=False)
    _sized(st["unfiltered"], count, "validation.stitched.unfiltered", nullable=False)
    _table(v["folds"], "validation.folds",
           {"fold": "num", "oos_start": "num", "oos_end": "num", "sign": "num", "q": "num",
            "is_sharpe": "num?", "oos_sharpe": "num?"})  # fmt: skip
    _nullable_number(v.get("stitched_sharpe"), "validation.stitched_sharpe")
    rnd = v.get("random")
    if rnd is not None:
        rnd = _mapping(rnd, "validation.random")
        _require(rnd, ("sharpes", "real_sharpe", "percentile", "p_value"), "validation.random")
        _numbers(rnd["sharpes"], "validation.random.sharpes", nullable=True)
        for key in ("real_sharpe", "percentile", "p_value"):
            _nullable_number(rnd[key], f"validation.random.{key}")
    hold = v.get("holdout")
    if hold is not None:
        hold = _mapping(hold, "validation.holdout")
        _require(hold, ("sharpe", "exposure", "n_bars"), "validation.holdout")
        for key in ("sharpe", "exposure", "n_bars"):
            _nullable_number(hold[key], f"validation.holdout.{key}")


def _check_regime_trades(strategies: object) -> None:
    for i, entry in enumerate(_list(strategies, "trades.strategies")):
        where = f"trades.strategies[{i}]"
        t = _mapping(entry, where)
        _require(t, ("name", "indicators", "x", "r", "regime", "mae_r", "mfe_r"), where)
        if not isinstance(t["name"], str):
            raise _fail(f"{where}.name must be a string")
        names = _strings(t["indicators"], f"{where}.indicators")
        count = len(_numbers(t["r"], f"{where}.r", nullable=True))
        _regime_names(t["regime"], REGIME_NAMES, f"{where}.regime", count)
        _sized(t["mae_r"], count, f"{where}.mae_r")
        _sized(t["mfe_r"], count, f"{where}.mfe_r")
        x = _mapping(t["x"], f"{where}.x")
        for name in names:
            if name not in x:
                raise _fail(f"{where}.x missing indicator {name!r}")
            _sized(x[name], count, f"{where}.x.{name}")
        for j, b in enumerate(_list(t.get("binned", []), f"{where}.binned")):
            bw = f"{where}.binned[{j}]"
            bin_ = _mapping(b, bw)
            _require(bin_, ("indicator", "rows"), bw)
            for k, row in enumerate(_list(bin_["rows"], f"{bw}.rows")):
                rw = f"{bw}.rows[{k}]"
                r = _mapping(row, rw)
                _require(r, ("bin", "lo", "hi", "n", "mean", "ci_low", "ci_high",
                             "significant_bh"), rw)  # fmt: skip
                for key in ("bin", "lo", "hi", "n"):
                    if not _is_number(r[key]):
                        raise _fail(f"{rw}.{key} must be a finite number")
                for key in ("mean", "ci_low", "ci_high"):
                    _nullable_number(r[key], f"{rw}.{key}")
                if not isinstance(r["significant_bh"], bool):
                    raise _fail(f"{rw}.significant_bh must be a boolean")
        heat = t.get("heatmap")
        if heat is not None:
            hw = f"{where}.heatmap"
            heat = _mapping(heat, hw)
            _require(heat, ("x", "y", "rows"), hw)
            for k, row in enumerate(_list(heat["rows"], f"{hw}.rows")):
                r = _mapping(row, f"{hw}.rows[{k}]")
                _require(r, ("x_bin", "y_bin", "x_lo", "x_hi", "y_lo", "y_hi", "n", "mean"),
                         f"{hw}.rows[{k}]")  # fmt: skip
        for j, row in enumerate(_list(t.get("mae_mfe", []), f"{where}.mae_mfe")):
            r = _mapping(row, f"{where}.mae_mfe[{j}]")
            _require(r, ("regime", "trades", "mean_mae_r", "mean_mfe_r"), f"{where}.mae_mfe[{j}]")


REGIME_NAMES = ("trend_quiet", "trend_volatile", "range_quiet", "range_volatile")


def _check_regime_study(p: Mapping[str, Any]) -> None:
    """``kind = "regime"``: a price series with regime labels plus optional study panels."""
    _require(p, ("price",), "payload")
    price = _mapping(p["price"], "price")
    _require(price, ("t", "close", "regime"), "price")
    n = len(_numbers(price["t"], "price.t"))
    _sized(price["close"], n, "price.close", nullable=False)
    _regime_names(price["regime"], REGIME_NAMES, "price.regime", n)
    if price.get("regime_single") is not None:
        _regime_names(price["regime_single"], REGIME_NAMES, "price.regime_single", n)
    if p.get("indicators") is not None:
        _check_regime_indicators(_mapping(p["indicators"], "indicators"), n)
    if p.get("acf") is not None:
        acf = _mapping(p["acf"], "acf")
        for series in ("returns", "abs_returns"):
            node = _mapping(acf.get(series), f"acf.{series}")
            cols = _columns(node, ("lag", "acf", "lower", "upper"), ("p_value",),
                            f"acf.{series}")  # fmt: skip
            if not cols["lag"]:
                raise _fail(f"acf.{series} must not be empty")
    if p.get("persistence") is not None:
        pers = _mapping(p["persistence"], "persistence")
        _require(pers, ("labels", "matrix", "spell_regime", "spell_length"), "persistence")
        size = len(_strings(pers["labels"], "persistence.labels"))
        _check_matrix(pers["matrix"], size, size, "persistence.matrix")
        _strings(pers["spell_regime"], "persistence.spell_regime")
        _sized(pers["spell_length"], len(pers["spell_regime"]), "persistence.spell_length",
               nullable=False)  # fmt: skip
        _nullable_number(pers.get("lag"), "persistence.lag")
    if p.get("whipsaw") is not None:
        _table(p["whipsaw"], "whipsaw", {"variant": "str", "n_switches": "num", "spells": "num",
               "mean_spell": "num?", "share_shorter_than_lag": "num?"})  # fmt: skip
    if p.get("performance") is not None:
        for i, s in enumerate(_list(_mapping(p["performance"], "performance").get("subjects", []),
                                    "performance.subjects")):  # fmt: skip
            where = f"performance.subjects[{i}]"
            node = _mapping(s, where)
            if not isinstance(node.get("name"), str):
                raise _fail(f"{where}.name must be a string")
            _table(node, where, {"regime": "str", "bars": "num", "share": "num",
                                 "ann_return": "num?", "ann_vol": "num?", "sharpe": "num?",
                                 "hit_rate": "num?", "max_drawdown": "num?"})  # fmt: skip
    if p.get("uses") is not None:
        uses = _mapping(p["uses"], "uses")
        _require(uses, ("t", "series"), "uses")
        count = len(_numbers(uses["t"], "uses.t"))
        for i, s in enumerate(_list(uses["series"], "uses.series")):
            where = f"uses.series[{i}]"
            node = _mapping(s, where)
            _require(node, ("key", "strategy", "use", "equity", "sharpe", "exposure"), where)
            if not all(isinstance(node[k], str) for k in ("key", "strategy", "use")):
                raise _fail(f"{where} key, strategy and use must be strings")
            _sized(node["equity"], count, f"{where}.equity", nullable=False)
            for key in ("sharpe", "ann_return", "max_drawdown", "exposure"):
                _nullable_number(node.get(key), f"{where}.{key}")
    if p.get("lookahead") is not None:
        la = _mapping(p["lookahead"], "lookahead")
        _require(la, ("note", "look_ahead"), "lookahead")
        if not isinstance(la["note"], str):
            raise _fail("lookahead.note must be a string")
        _flags(la["look_ahead"], "lookahead.look_ahead")
        _nullable_number(la.get("label_agreement"), "lookahead.label_agreement")
        _table(la, "lookahead", {"strategy": "str", "variant": "str", "label": "str",
                                 "sharpe": "num?", "sharpe_vs_causal": "num?"})  # fmt: skip
        if len(la["look_ahead"]) != len(la["variant"]):
            raise _fail("lookahead columns must have equal length")
    if p.get("hmm") is not None:
        hmm = _mapping(p["hmm"], "hmm")
        _require(hmm, ("t", "filtered"), "hmm")
        count = len(_numbers(hmm["t"], "hmm.t"))
        states = _list(hmm["filtered"], "hmm.filtered")
        for key in ("filtered", "smoothed"):
            if hmm.get(key) is not None:
                arrays = _list(hmm[key], f"hmm.{key}")
                if len(arrays) != len(states):
                    raise _fail(f"hmm.{key} must have one array per state")
                for arr in arrays:
                    _sized(arr, count, f"hmm.{key}", nullable=False)
        if hmm.get("transition") is not None:
            _check_matrix(hmm["transition"], len(states), len(states), "hmm.transition")
    if p.get("jump") is not None:
        jump = _mapping(p["jump"], "jump")
        _require(jump, ("t", "online", "states"), "jump")
        count = len(_numbers(jump["t"], "jump.t"))
        states = _list(jump["online"], "jump.online")
        for key in ("online", "insample"):
            if jump.get(key) is not None:
                arrays = _list(jump[key], f"jump.{key}")
                if len(arrays) != len(states):
                    raise _fail(f"jump.{key} must have one array per state")
                for arr in arrays:
                    _sized(arr, count, f"jump.{key}", nullable=False)
        if len(_list(jump["states"], "jump.states")) != len(states):
            raise _fail("jump.states must have one row per state")
        if jump.get("transition") is not None:
            _check_matrix(jump["transition"], len(states), len(states), "jump.transition")
        _nullable_number(jump.get("label_agreement"), "jump.label_agreement")
    if p.get("trades") is not None:
        _check_regime_trades(_mapping(p["trades"], "trades").get("strategies", []))
    if p.get("snooping") is not None:
        sn = _mapping(p["snooping"], "snooping")
        _require(sn, ("false_positive_rate", "raw_any_rate", "bh_any_rate"), "snooping")
        for key in ("false_positive_rate", "raw_any_rate", "bh_any_rate", "n_bins", "n_trials"):
            if key in sn and not _is_number(sn[key]):
                raise _fail(f"snooping.{key} must be a finite number")
    if p.get("validation") is not None:
        _check_regime_validation(_mapping(p["validation"], "validation"))


def _check_rl(p: Mapping[str, Any]) -> None:
    """``kind = "rl"``: environment card, optional learning curve, out-of-sample comparison."""
    _require(p, ("env", "agent", "evaluation", "rollout", "actions", "comparison"), "payload")
    env = _mapping(p["env"], "env")
    _require(env, ("id", "observation", "action", "reward"), "env")
    if not isinstance(env["id"], str) or not isinstance(env["reward"], str):
        raise _fail("env.id and env.reward must be strings")
    obs = _mapping(env["observation"], "env.observation")
    _require(obs, ("size", "names"), "env.observation")
    if len(_strings(obs["names"], "env.observation.names")) != obs["size"]:
        raise _fail("env.observation.names must have env.observation.size entries")
    action = _mapping(env["action"], "env.action")
    _require(action, ("type", "names"), "env.action")
    if action["type"] not in ("discrete", "box"):
        raise _fail("env.action.type must be discrete or box")
    _strings(action["names"], "env.action.names")
    agent = _mapping(p["agent"], "agent")
    _require(agent, ("name", "params", "episodes_done"), "agent")
    if not isinstance(agent["name"], str):
        raise _fail("agent.name must be a string")
    _mapping(agent["params"], "agent.params")
    _nullable_number(agent["episodes_done"], "agent.episodes_done")

    ev = _mapping(p["evaluation"], "evaluation")
    _require(ev, ("policies", "reference", "mean", "ci_low", "ci_high", "returns"), "evaluation")
    names = _strings(ev["policies"], "evaluation.policies")
    count = len(names)
    if not count or ev["reference"] not in names or "agent" not in names:
        raise _fail("evaluation.policies must include agent and the reference policy")
    _sized(ev["mean"], count, "evaluation.mean", nullable=False)
    for key in ("ci_low", "ci_high"):  # None: every test episode replayed one path
        _sized(ev[key], count, f"evaluation.{key}")
    returns = _list(ev["returns"], "evaluation.returns")
    if len(returns) != count:
        raise _fail("evaluation.returns must have one array per policy")
    for arr in returns:
        _numbers(arr, "evaluation.returns")

    if p.get("learning") is not None:
        lc = _mapping(p["learning"], "learning")
        cols = _columns(lc, ("episode", "reward", "reward_smoothed"), (), "learning")
        if not cols["episode"]:
            raise _fail("learning must not be empty")
        _columns(lc, ("valid_episode", "valid_return"), ("valid_low", "valid_high"), "learning")
    roll = _mapping(p["rollout"], "rollout")
    _require(roll, ("series",), "rollout")
    series = _list(roll["series"], "rollout.series")
    if [s.get("policy") if isinstance(s, Mapping) else None for s in series] != list(names):
        raise _fail("rollout.series must hold one entry per evaluation policy, in order")
    for i, s in enumerate(series):
        where = f"rollout.series[{i}]"
        node = _mapping(s, where)
        _require(node, ("policy", "step", "cumulative"), where)
        n = len(_numbers(node["step"], f"{where}.step"))
        _sized(node["cumulative"], n, f"{where}.cumulative", nullable=False)
        for key in ("equity", "state", "action"):
            if node.get(key) is not None:
                _sized(node[key], n, f"{where}.{key}")
    acts = _mapping(p["actions"], "actions")
    _require(acts, ("labels", "policies"), "actions")
    labels = len(_strings(acts["labels"], "actions.labels"))
    for i, entry in enumerate(_list(acts["policies"], "actions.policies")):
        node = _mapping(entry, f"actions.policies[{i}]")
        _require(node, ("name", "share"), f"actions.policies[{i}]")
        _sized(node["share"], labels, f"actions.policies[{i}].share", nullable=False)
    rows = _table(
        p["comparison"], "comparison",
        {"policy": "str", "kind": "str", "episodes": "num", "mean_return": "num",
         "ci_low": "num?", "ci_high": "num?", "diff_mean": "num?", "diff_pvalue": "num?",
         "agent_diff_mean": "num?", "agent_diff_pvalue": "num?"},
    )  # fmt: skip
    if rows != count:
        raise _fail("comparison must have one row per evaluation policy")


def _check_rl_walk_forward(p: Mapping[str, Any]) -> None:
    """``kind = "rl_walk_forward"``: per-fold metrics, stitched out-of-sample equity, comparison."""
    _require(p, ("policies", "reference", "config", "folds", "stitched", "comparison"), "payload")
    names = list(_strings(p["policies"], "policies"))
    if not names:
        raise _fail("policies must not be empty")
    if p["reference"] is not None and p["reference"] not in names:
        raise _fail("reference must be null or one of policies")
    _mapping(p["config"], "config")
    folds = _mapping(p["folds"], "folds")
    n = _table(
        folds, "folds",
        {"fold": "num", "policy": "str", "train_start": "str", "train_end": "str",
         "test_start": "str", "test_end": "str", "episode_return": "num?", "total_return": "num?",
         "sharpe": "num?", "max_drawdown": "num?", "turnover": "num?", "cost_pct": "num?",
         "steps": "num?"},
    )  # fmt: skip
    if not n or not set(folds["policy"]) <= set(names):
        raise _fail("folds must be non-empty and refer to listed policies")
    st = _mapping(p["stitched"], "stitched")
    _require(st, ("t", "series"), "stitched")
    times = None if st["t"] is None else _numbers(st["t"], "stitched.t")
    series = _list(st["series"], "stitched.series")
    if [s.get("policy") if isinstance(s, Mapping) else None for s in series] != names:
        raise _fail("stitched.series must hold one entry per policy, in order")
    for i, s in enumerate(series):
        equity = _numbers(
            _require_key(s, "equity", f"stitched.series[{i}]"), f"stitched.series[{i}].equity"
        )
        if times is not None and len(equity) != len(times):
            raise _fail("stitched.series equity must match stitched.t in length")
    cmp = _mapping(p["comparison"], "comparison")
    rows = _table(
        cmp, "comparison",
        {"policy": "str", "folds": "num", "mean_fold_return": "num?", "std_fold_return": "num?",
         "mean_fold_sharpe": "num?", "mean_max_drawdown": "num?", "total_turnover": "num?",
         "total_cost_pct": "num?", "stitched_return": "num?", "stitched_sharpe": "num?",
         "stitched_max_drawdown": "num?", "diff_mean": "num?", "diff_ci_low": "num?",
         "diff_ci_high": "num?", "diff_pvalue": "num?", "win_rate": "num?"},
    )  # fmt: skip
    if list(cmp["policy"]) != names or rows != len(names):
        raise _fail("comparison must have one row per policy, in order")


def _require_key(value: object, key: str, where: str) -> Any:
    node = _mapping(value, where)
    _require(node, (key,), where)
    return node[key]


def _check_rl_tune(p: Mapping[str, Any]) -> None:
    """``kind = "rl_tune"``: every evaluation, the chosen trial and the selection-bias report."""
    _require(p, ("method", "maximize", "trials", "best", "selection"), "payload")
    if not isinstance(p["method"], str) or not isinstance(p["maximize"], bool):
        raise _fail("method must be a string and maximize a boolean")
    trials = _mapping(p["trials"], "trials")
    n = _table(
        trials, "trials",
        {"trial": "num", "config": "num", "bracket": "num", "rung": "num", "budget": "num",
         "score": "num", "seconds": "num?", "params": "str"},
    )  # fmt: skip
    if not n:
        raise _fail("trials must not be empty")
    best = _record(
        p["best"], "best",
        {"trial": "num", "config": "num", "budget": "num", "score": "num"},
    )  # fmt: skip
    if best["trial"] not in trials["trial"]:
        raise _fail("best.trial must be one of trials.trial")
    _mapping(best.get("params"), "best.params")
    for key, value in _mapping(best.get("metrics"), "best.metrics").items():
        _nullable_number(value, f"best.metrics.{key}")
    selection = _record(
        p["selection"], "selection",
        {"n_configs": "num", "best_score": "num", "score_std_across_configs": "num?",
         "expected_max_null": "num?", "sharpe": "num?", "psr_zero": "num?", "dsr": "num?",
         "bootstrap_optimism": "num?", "corrected_score": "num?", "pvalue_bonferroni": "num?"},
    )  # fmt: skip
    for key in ("sharpe_basis", "corrected_score_reason"):
        if selection.get(key) is not None and not isinstance(selection[key], str):
            raise _fail(f"selection.{key} must be a string or null")


def _check_rl_offline(p: Mapping[str, Any]) -> None:
    """``kind = "rl_offline"``: off-policy estimates per policy and method plus the logged data."""
    _require(p, ("summary", "estimates", "dataset"), "payload")
    summary = _mapping(p["summary"], "summary")
    _require(summary, ("policies", "methods", "dataset"), "summary")
    policies = list(_strings(summary["policies"], "summary.policies"))
    _strings(summary["methods"], "summary.methods")
    _record(
        summary["dataset"], "summary.dataset",
        {"episodes": "num", "transitions": "num", "mean_return": "num?"},
    )  # fmt: skip
    for key in ("best_online", "env_id"):
        if summary.get(key) is not None and not isinstance(summary[key], str):
            raise _fail(f"summary.{key} must be a string or null")
    if summary.get("ope_ranking_agrees") is not None and not isinstance(
        summary["ope_ranking_agrees"], bool
    ):
        raise _fail("summary.ope_ranking_agrees must be a boolean or null")
    est = _mapping(p["estimates"], "estimates")
    n = _table(
        est, "estimates",
        {"policy": "str", "method": "str", "estimate": "num?", "ci_low": "num?",
         "ci_high": "num?", "ess_fraction": "num?", "n_episodes": "num?"},
    )  # fmt: skip
    if not n or not set(est["policy"]) <= {*policies, "behaviour"}:
        raise _fail("estimates must be non-empty and refer to summary.policies or behaviour")
    _table(p["dataset"], "dataset", {"episode": "num", "return": "num", "steps": "num"})
    if p.get("fit") is not None:
        fit = _mapping(p["fit"], "fit")
        _require(fit, ("agent", "iteration"), "fit")
        extra = {k: "num?" for k in fit if k not in ("agent", "iteration")}
        _table(fit, "fit", {"agent": "str", "iteration": "num", **extra})


def _check_marl(p: Mapping[str, Any]) -> None:
    """``kind = "marl"``: ``MARLResult.payload()`` (summary, generic tables, series specs)."""
    _require(p, ("method", "summary", "tables", "series"), "payload")
    if not isinstance(p["method"], str):
        raise _fail("method must be a string")
    _mapping(p["summary"], "summary")
    tables = _mapping(p["tables"], "tables")
    if not tables:
        raise _fail("tables must not be empty")
    columns: dict[str, list[str]] = {}
    for name, table in tables.items():
        where = f"tables.{name}"
        node = _mapping(table, where)
        _require(node, ("columns", "rows"), where)
        cols = list(_strings(node["columns"], f"{where}.columns"))
        columns[name] = cols
        for r, row in enumerate(_list(node["rows"], f"{where}.rows")):
            cells = _list(row, f"{where}.rows[{r}]")
            if len(cells) != len(cols):
                raise _fail(f"{where}.rows[{r}] must have {len(cols)} cells")
            for cell in cells:
                if cell is not None and not isinstance(cell, str | bool) and not _is_number(cell):
                    raise _fail(f"{where}.rows[{r}] cells must be finite numbers, strings or null")
    for name, spec in _mapping(p["series"], "series").items():
        where = f"series.{name}"
        node = _mapping(spec, where)
        _require(node, ("x", "y"), where)
        source = name if name in tables else "training"
        if source not in columns:
            raise _fail(f"{where} refers to no table")
        wanted = [node["x"], *_strings(node["y"], f"{where}.y")]
        if not isinstance(node["x"], str) or any(c not in columns[source] for c in wanted):
            raise _fail(f"{where} names columns missing from table {source!r}")


def _record(value: object, where: str, spec: Mapping[str, str]) -> Mapping[str, Any]:
    """One object whose keys have the given kinds: ``str``, ``num``, ``num?``, ``bool``, ``dec``
    (a string holding a finite decimal number)."""
    node = _mapping(value, where)
    _require(node, tuple(spec), where)
    for key, kind in spec.items():
        item, here = node[key], f"{where}.{key}"
        if kind == "str":
            if not isinstance(item, str):
                raise _fail(f"{here} must be a string")
        elif kind == "bool":
            if not isinstance(item, bool):
                raise _fail(f"{here} must be a boolean")
        elif kind == "dec":
            try:
                ok = isinstance(item, str) and Decimal(item).is_finite()
            except InvalidOperation:
                ok = False
            if not ok:
                raise _fail(f"{here} must be a string holding a finite decimal number")
        elif kind == "num?":
            _nullable_number(item, here)
        elif not _is_number(item):
            raise _fail(f"{here} must be a finite number")
    return node


def _indices(value: object, count: int, where: str) -> None:
    for item in _list(value, where):
        if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < count:
            raise _fail(f"{where} must hold integer indices below {count}")


def _check_portfolio(p: Mapping[str, Any]) -> None:
    """``kind = "portfolio"``: weights, risk contributions, frontier, correlations, factors."""
    _require(p, ("assets", "portfolios", "frontier", "correlation", "periods_per_year"), "payload")
    assets = _list(p["assets"], "assets")
    n = len(assets)
    if n < 2:
        raise _fail("assets must list at least two assets")
    names = [
        _record(a, f"assets[{i}]", {"name": "str", "volatility": "num", "expected_return": "num"})[
            "name"
        ]
        for i, a in enumerate(assets)
    ]
    portfolios = _list(p["portfolios"], "portfolios")
    if not portfolios:
        raise _fail("portfolios must not be empty")
    for i, entry in enumerate(portfolios):
        where = f"portfolios[{i}]"
        node = _record(
            entry, where,
            {"name": "str", "volatility": "num", "expected_return": "num", "sharpe": "num?",
             "effective_n": "num?", "converged": "bool"},
        )  # fmt: skip
        _sized(node.get("weights"), n, f"{where}.weights", nullable=False)
        _sized(node.get("risk_contributions"), n, f"{where}.risk_contributions", nullable=False)
    frontier = _mapping(p["frontier"], "frontier")
    _columns(frontier, ("volatility", "return"), (), "frontier")
    corr = _mapping(p["correlation"], "correlation")
    _require(corr, ("assets", "matrix"), "correlation")
    if sorted(_strings(corr["assets"], "correlation.assets")) != sorted(names):
        raise _fail("correlation.assets must be a permutation of the asset names")
    _check_matrix(corr["matrix"], n, n, "correlation.matrix")
    if p.get("factor") is not None:
        factor = _mapping(p["factor"], "factor")
        _require(factor, ("factors", "assets", "exposures", "r_squared", "portfolios"), "factor")
        k = len(_strings(factor["factors"], "factor.factors"))
        if list(_strings(factor["assets"], "factor.assets")) != names:
            raise _fail("factor.assets must equal the asset names in order")
        _check_matrix(factor["exposures"], n, k, "factor.exposures")
        _sized(factor["r_squared"], n, "factor.r_squared", nullable=False)
        entries = _list(factor["portfolios"], "factor.portfolios")
        if len(entries) != len(portfolios):
            raise _fail("factor.portfolios must have one entry per portfolio")
        for i, entry in enumerate(entries):
            where = f"factor.portfolios[{i}]"
            node = _record(
                entry, where, {"name": "str", "factor_share": "num", "specific_share": "num"}
            )
            _sized(
                node.get("factor_contributions"), k, f"{where}.factor_contributions", nullable=False
            )
            _sized(node.get("exposures"), k, f"{where}.exposures", nullable=False)


def _check_runtime(p: Mapping[str, Any]) -> None:
    """``kind = "runtime"``: a node run's equity, orders, fills, positions, risk events."""
    _require(
        p,
        ("run", "instruments", "equity", "orders", "order_states", "order_events", "fills",
         "prices", "positions", "events"),
        "payload",
    )  # fmt: skip
    _record(p["run"], "run", {"mode": "str", "events": "num", "killed": "bool"})
    count = len(_strings(p["instruments"], "instruments"))
    _table(p["equity"], "equity", {"t": "num", "value": "num"})
    orders = p["orders"]
    _table(
        orders, "orders",
        {"id": "str", "instrument": "num", "side": "str", "type": "str", "quantity": "num",
         "price": "num?", "t_submit": "num", "t_end": "num", "state": "str", "filled": "num",
         "reason": "str"},
    )  # fmt: skip
    _indices(orders["instrument"], count, "orders.instrument")
    if not all(s in _SIDES for s in orders["side"]):
        raise _fail("orders.side must be buy or sell")
    states = _mapping(p["order_states"], "order_states")
    _require(states, ("states", "counts"), "order_states")
    known = _strings(states["states"], "order_states.states")
    _sized(states["counts"], len(known), "order_states.counts", nullable=False)
    _table(p["order_events"], "order_events", {"t": "num", "state": "str"})
    if not all(s in known for s in p["order_events"]["state"]) or not all(
        s in known for s in orders["state"]
    ):
        raise _fail("order states must be listed in order_states.states")
    fills = p["fills"]
    _table(
        fills, "fills",
        {"t": "num", "instrument": "num", "side": "str", "price": "num", "quantity": "num",
         "fee": "num"},
    )  # fmt: skip
    _indices(fills["instrument"], count, "fills.instrument")
    if not all(s in _SIDES for s in fills["side"]):
        raise _fail("fills.side must be buy or sell")
    prices = _mapping(p["prices"], "prices")
    _require(prices, ("source", "series"), "prices")
    if prices["source"] not in ("supplied", "fills"):
        raise _fail("prices.source must be supplied or fills")
    for i, s in enumerate(_list(prices["series"], "prices.series")):
        where = f"prices.series[{i}]"
        node = _mapping(s, where)
        _require(node, ("instrument", "t", "price"), where)
        _indices([node["instrument"]], count, f"{where}.instrument")
        _columns(node, ("t", "price"), (), where)
    pos = _mapping(p["positions"], "positions")
    _require(pos, ("t", "series"), "positions")
    n_t = len(_numbers(pos["t"], "positions.t"))
    for i, s in enumerate(_list(pos["series"], "positions.series")):
        where = f"positions.series[{i}]"
        node = _mapping(s, where)
        _require(node, ("instrument", "quantity"), where)
        _indices([node["instrument"]], count, f"{where}.instrument")
        _sized(node["quantity"], n_t, f"{where}.quantity", nullable=False)
    for i, e in enumerate(_list(p["events"], "events")):
        node = _record(
            e, f"events[{i}]",
            {"t": "num", "level": "str", "source": "str", "kind": "str", "message": "str"},
        )  # fmt: skip
        if node["kind"] not in ("kill", "reject", "log"):
            raise _fail(f"events[{i}].kind must be kill, reject or log")
    if p.get("latency") is not None:
        lat = _mapping(p["latency"], "latency")
        _require(lat, ("ack_ms", "fill_ms"), "latency")
        _numbers(lat["ack_ms"], "latency.ack_ms")
        _numbers(lat["fill_ms"], "latency.fill_ms")


_PHASES = (
    "pre_open", "opening_auction", "continuous", "break", "closing_auction", "post_close", "closed"
)  # fmt: skip
_CALENDAR_KINDS = ("holiday", "early", "special")


def _check_sessions(value: object, where: str) -> None:
    for i, s in enumerate(_list(value, where)):
        node = _record(s, f"{where}[{i}]", {"phase": "str", "start": "num", "end": "num"})
        if node["phase"] not in _PHASES:
            raise _fail(f"{where}[{i}].phase must be one of {', '.join(_PHASES)}")
        if not 0 <= node["start"] < node["end"] <= 24 * 60:
            raise _fail(f"{where}[{i}] must satisfy 0 <= start < end <= 1440 minutes")


def _check_markets(p: Mapping[str, Any]) -> None:
    """``kind = "markets"``: calendar of one year, session phases, tick ladder, price band."""
    _require(p, ("market", "calendar", "sessions", "prices"), "payload")
    market = _record(
        p["market"], "market",
        {"id": "str", "name": "str", "currency": "str", "timezone": "str"},
    )  # fmt: skip
    _strings(market.get("notes", []), "market.notes")
    cal = _record(p["calendar"], "calendar", {"year": "num", "source": "str"})
    year = cal["year"]
    if not isinstance(year, int):
        raise _fail("calendar.year must be an integer")
    for day in _numbers(cal.get("weekmask"), "calendar.weekmask"):
        if day not in range(7):
            raise _fail("calendar.weekmask must hold weekdays 0..6")
    for i, e in enumerate(_list(cal.get("exceptions"), "calendar.exceptions")):
        node = _record(
            e, f"calendar.exceptions[{i}]", {"date": "str", "kind": "str", "label": "str"}
        )
        if node["kind"] not in _CALENDAR_KINDS:
            raise _fail(
                f"calendar.exceptions[{i}].kind must be one of {', '.join(_CALENDAR_KINDS)}"
            )
        try:
            when = date.fromisoformat(node["date"])
        except ValueError:
            raise _fail(f"calendar.exceptions[{i}].date must be an ISO date") from None
        if when.year != year:
            raise _fail(f"calendar.exceptions[{i}].date must fall in {year}")
    sessions = _mapping(p["sessions"], "sessions")
    _require(sessions, ("regular", "special"), "sessions")
    _check_sessions(sessions["regular"], "sessions.regular")
    for i, s in enumerate(_list(sessions["special"], "sessions.special")):
        where = f"sessions.special[{i}]"
        node = _mapping(s, where)
        _require(node, ("label", "dates", "sessions"), where)
        _strings(node["dates"], f"{where}.dates")
        _check_sessions(node["sessions"], f"{where}.sessions")
    prices = _record(p["prices"], "prices", {"reference": "dec", "currency": "str"})
    steps = _list(prices.get("steps"), "prices.steps")
    if not steps:
        raise _fail("prices.steps must not be empty")
    for i, s in enumerate(steps):
        _record(s, f"prices.steps[{i}]", {"from": "dec", "tick": "dec"})
    band = prices.get("band")
    if band is not None:
        node = _record(
            band, "prices.band",
            {"pct": "num?", "floor": "dec", "ceiling": "dec", "ticks_to_ceiling": "num",
             "ticks_to_floor": "num"},
        )  # fmt: skip
        for item in _list(node.get("tick_boundaries"), "prices.band.tick_boundaries"):
            _record({"v": item}, "prices.band.tick_boundaries", {"v": "dec"})
    for i, row in enumerate(_list(prices.get("ladder"), "prices.ladder")):
        _record(
            row, f"prices.ladder[{i}]",
            {"price": "dec", "tick": "dec", "kind": "str", "outside_band": "bool"},
        )  # fmt: skip


def validate_payload(payload: Mapping[str, Any]) -> None:
    """Raises ``ValueError`` unless ``payload`` satisfies the documented viz schema."""
    from vietquant.viz.checks_research import CHECKS

    data = _mapping(payload, "payload")
    kind = data.get("kind")
    if kind not in _KINDS:
        raise _fail(f"kind must be one of {', '.join(_KINDS)}")
    _require(data, ("title",) if kind == "marl" else ("title", "metrics"), "payload")
    if not isinstance(data["title"], str):
        raise _fail("title must be a string")
    _check_metrics(data.get("metrics", []))
    if not all(isinstance(w, str) for w in _list(data.get("warnings", []), "warnings")):
        raise _fail("warnings must be strings")
    if data.get("data_provenance") is not None:
        _check_data_provenance(data["data_provenance"])
    {
        "backtest": _check_backtest,
        "orderbook": _check_orderbook,
        "dataset": _check_dataset,
        "regime": _check_regime_study,
        "rl": _check_rl,
        "portfolio": _check_portfolio,
        "runtime": _check_runtime,
        "markets": _check_markets,
        "rl_walk_forward": _check_rl_walk_forward,
        "rl_tune": _check_rl_tune,
        "rl_offline": _check_rl_offline,
        "marl": _check_marl,
        **CHECKS,
    }[kind](data)


def _check_data_provenance(value: object) -> None:
    block = _mapping(value, "data_provenance")
    if set(block) - {"source", "seed", "name"}:
        raise _fail("data_provenance holds only source, seed and name")
    if block.get("source") not in DATA_SOURCES:
        raise _fail(f"data_provenance.source must be one of {', '.join(DATA_SOURCES)}")
    seed = block.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise _fail("data_provenance.seed must be a non-negative integer")
    if "seed" in block and block["source"] != "synthetic":
        raise _fail("data_provenance.seed belongs to synthetic data")
    name = block.get("name")
    if name is not None and (not isinstance(name, str) or not name):
        raise _fail("data_provenance.name must be a non-empty string")


# ---------------------------------------------------------------- rendering


def _text(value: str) -> str:
    """HTML-escapes ``value``; line separators become entities so the page stays plain."""
    return escape(value).replace("\u2028", "&#8232;").replace("\u2029", "&#8233;")


def _embed_json(value: object) -> str:
    """JSON safe inside ``<script>``: no ``</``, ``<!--`` or U+2028/2029 can terminate it."""
    text = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return (
        text.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


PAGE_LANGUAGES = ("en", "vi")


def _page(title: str, config: object, lang: str = "en") -> str:
    if lang not in PAGE_LANGUAGES:
        raise ValueError(f"lang must be one of {', '.join(PAGE_LANGUAGES)}")
    script = _asset("dashboard.js")
    if "</script" in script.lower():
        raise ValueError("dashboard script must not contain a closing script tag")
    return (
        f'<!doctype html>\n<html lang="{lang}">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        '<meta name="theme-color" content="#f4f8f6" media="(prefers-color-scheme: light)">\n'
        '<meta name="theme-color" content="#141715" media="(prefers-color-scheme: dark)">\n'
        f"<title>{_text(title)} \u00b7 VietQuant Lab</title>\n"
        f"<style>\n{_asset('dashboard.css')}</style>\n</head>\n<body>\n"
        '<main id="app"></main>\n'
        f'<script type="application/json" id="vq-data">{_embed_json(config)}</script>\n'
        f"<script>\n{script}</script>\n</body>\n</html>\n"
    )


def render_dashboard(payload: Mapping[str, Any], *, lang: str = "en") -> str:
    """Validates ``payload`` and returns a single self-contained HTML document.

    ``lang="vi"`` marks the page Vietnamese, so the dashboard translates its labels and notes when
    it opens, as it does inside the app; numbers are the computed ones in both languages."""
    validate_payload(payload)
    return _page(payload["title"], payload, lang)


def write_dashboard(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Renders ``payload`` to ``path`` (UTF-8), creating parent directories."""
    html = render_dashboard(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def render_live_page(*, title: str, stream_path: str = "/stream") -> str:
    """Live order-book page fed by ``EventSource(stream_path)`` (events ``meta`` then ``frame``)."""
    if not stream_path or "://" in stream_path or stream_path.strip() != stream_path:
        raise ValueError("stream_path must be a non-empty relative or absolute path")
    return _page(title, {"kind": "live", "title": title, "stream_path": stream_path})


_SAFE_HREF = re.compile(r"[A-Za-z0-9._~/-]+(?:#[A-Za-z0-9._~-]*)?")


def _safe_href(href: str) -> str:
    """Allow-list relative paths only; anything with a scheme, authority or control
    character (``java\\tscript:``, ``//host``) is rejected rather than sanitized."""
    if not _SAFE_HREF.fullmatch(href) or href.startswith("//"):
        raise ValueError("index entry href must be a relative or same-origin path")
    return href


def render_index(entries: Sequence[Mapping[str, str]], title: str) -> str:
    """Landing page: a card per entry (``title``, ``href``; optional ``kind``/``description``)."""
    cards: list[str] = []
    for entry in entries:
        if "title" not in entry or "href" not in entry:
            raise ValueError("index entries need 'title' and 'href'")
        kind = escape(entry.get("kind", "dashboard"))
        description = escape(entry.get("description", ""))
        cards.append(
            f'<a class="vq-card" href="{escape(_safe_href(entry["href"]), quote=True)}">'
            f'<div class="k">{kind}</div><div class="t">{escape(entry["title"])}</div>'
            f'<div class="d">{description}</div></a>'
        )
    body = "\n".join(cards) if cards else '<div class="vq-empty">No dashboards yet.</div>'
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        '<meta name="theme-color" content="#f4f8f6" media="(prefers-color-scheme: light)">\n'
        '<meta name="theme-color" content="#141715" media="(prefers-color-scheme: dark)">\n'
        f"<title>{_text(title)} \u00b7 VietQuant Lab</title>\n"
        f"<style>\n{_asset('dashboard.css')}</style>\n</head>\n<body>\n"
        '<main class="vq-app">\n<header class="vq-head">'
        f'<h1 class="vq-title">{_text(title)}</h1></header>\n'
        f'<div class="vq-cards">\n{body}\n</div>\n</main>\n</body>\n</html>\n'
    )
