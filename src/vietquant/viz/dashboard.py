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
from functools import cache
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Any

__all__ = [
    "METRIC_FORMATS",
    "render_dashboard",
    "render_index",
    "render_live_page",
    "validate_payload",
    "write_dashboard",
]

METRIC_FORMATS = frozenset({"pct", "ratio", "num", "int", "money", "bps", "periods"})
_KINDS = ("backtest", "orderbook", "dataset")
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


def validate_payload(payload: Mapping[str, Any]) -> None:
    """Raises ``ValueError`` unless ``payload`` satisfies the documented viz schema."""
    data = _mapping(payload, "payload")
    kind = data.get("kind")
    if kind not in _KINDS:
        raise _fail(f"kind must be one of {', '.join(_KINDS)}")
    _require(data, ("title", "metrics"), "payload")
    if not isinstance(data["title"], str):
        raise _fail("title must be a string")
    _check_metrics(data["metrics"])
    if not all(isinstance(w, str) for w in _list(data.get("warnings", []), "warnings")):
        raise _fail("warnings must be strings")
    {"backtest": _check_backtest, "orderbook": _check_orderbook, "dataset": _check_dataset}[kind](
        data
    )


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


def _page(title: str, config: object) -> str:
    script = _asset("dashboard.js")
    if "</script" in script.lower():
        raise ValueError("dashboard script must not contain a closing script tag")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_text(title)} \u00b7 VietQuant Lab</title>\n"
        f"<style>\n{_asset('dashboard.css')}</style>\n</head>\n<body>\n"
        '<div id="app"></div>\n'
        f'<script type="application/json" id="vq-data">{_embed_json(config)}</script>\n'
        f"<script>\n{script}</script>\n</body>\n</html>\n"
    )


def render_dashboard(payload: Mapping[str, Any]) -> str:
    """Validates ``payload`` and returns a single self-contained HTML document."""
    validate_payload(payload)
    return _page(payload["title"], payload)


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
        f"<title>{_text(title)} \u00b7 VietQuant Lab</title>\n"
        f"<style>\n{_asset('dashboard.css')}</style>\n</head>\n<body>\n"
        '<div class="vq-app">\n<div class="vq-head"><div>'
        '<div class="vq-brand">VietQuant Lab</div>\n'
        f'<h1 class="vq-title">{_text(title)}</h1></div></div>\n'
        f'<div class="vq-cards">\n{body}\n</div>\n</div>\n</body>\n</html>\n'
    )
