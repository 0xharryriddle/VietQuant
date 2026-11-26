"""Qlib's Alpha158 feature set in pure Python, with the same names, order and formulas.

``alpha158(data)`` returns the long panel ``symbol, ts, KMID, ..., VSUMD60`` (158 feature
columns).  The definitions are those of ``qlib.contrib.data.loader.Alpha158DL`` and the operator
semantics those of ``qlib.data.ops`` (Qlib 0.9.7), which this module reproduces exactly:

* every rolling operator is evaluated with ``min_periods=1``: at bar ``i`` the window is
  ``x[max(0, i - w + 1) : i + 1]`` with NaN and ``+-inf`` values skipped (pandas turns infinities
  into NaN before rolling), so features are defined (from a
  shorter window) before ``w`` bars exist and a column is ``None`` only where Qlib gives NaN
  (for example ``Std`` of one observation, ``Slope`` of one point, ``Ref`` before bar ``d``);
* ``Std`` and ``Corr`` use ``ddof=1`` (pandas), ``Rank`` is the average-tie percentile
  ``rank / n`` of the last value among the window, ``Quantile`` interpolates linearly,
  ``IdxMax`` / ``IdxMin`` are the 1-based position of the first maximum / minimum in the window;
* ``Slope`` / ``Resi`` / ``Rsquare`` regress on ``1..n`` (``Resi`` is the residual at the last
  point); ``Rsquare`` and ``Corr`` are NaN where the rolling standard deviation of an input is
  ``<= 2e-5`` (Qlib's ``np.isclose(std, 0, atol=2e-5)`` guard, an absolute threshold in input
  units);
* ``$close > Ref($close, 1)`` is ``False`` (0) at bar 0 because comparisons with NaN are false;
  ``Greater`` / ``Less`` propagate NaN;
* the ``1e-12`` epsilons are kept verbatim; division follows IEEE (``x / 0`` is ``inf`` or NaN).

Differences by design
---------------------
* Qlib works on a shared trading calendar where a missing day is NaN.  Here each symbol's own
  bar sequence is the series, so a symbol with gaps is windowed over its own bars.
* Qlib's ``$vwap`` is a data field (``amount / volume``).  Bars carry no turnover, so pass
  ``vwap={symbol: {ts_ns: value}}`` for the exact feature; without it the typical price
  ``(high + low + close) / 3`` stands in (an approximation: ``OPEN0`` ... ``VWAP0`` is the only
  column family that uses it).
* Inputs are converted from ``Decimal`` to ``float``; Qlib stores float32, so agreement with
  Qlib is to float32 precision (see ``docs/alpha158.md``).

Causality: every feature at ``ts`` uses bars at or before ``ts``.  The optional ``LABEL0``
column, ``Ref($close, -2) / Ref($close, -1) - 1``, uses bars strictly after ``ts`` and is a
target, never an input.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.tables import Table

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "kbar": {},
    "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]},
    "rolling": {},
}
"""Qlib's default Alpha158 configuration (9 + 4 + 29 * 5 = 158 features)."""

LABEL_NAME = "LABEL0"
"""Name of Qlib's default label ``Ref($close, -2) / Ref($close, -1) - 1``."""

_NAN = math.nan
_INF = math.inf
_EPS = 1e-12
_STD_ATOL = 2e-5
_DEFAULT_WINDOWS = (5, 10, 20, 30, 60)
_PRICE_FIELDS = ("open", "high", "low", "close", "vwap")
_KBAR = ("KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2")
# Qlib's rolling operators, in its order.  ``include`` / ``exclude`` use these keys ("LOW" is the
# key of the ``MIN<d>`` columns).
_ROLLING = (
    "ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "LOW", "QTLU", "QTLD", "RANK", "RSV",
    "IMAX", "IMIN", "IMXD", "CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD",
    "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD",
)  # fmt: skip
_ROLLING_PREFIX = {"LOW": "MIN"}

Floats = list[float]


# ------------------------------------------------------------------ elementwise (IEEE)
def _div(a: float, b: float) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0:
            return _NAN
        return _INF if (a > 0) == (math.copysign(1.0, b) > 0) else -_INF


def _log(x: float) -> float:
    if x != x or x < 0:
        return _NAN
    return -_INF if x == 0 else math.log(x)


def _vdiv(a: Floats, b: Floats) -> Floats:
    return [_div(x, y) for x, y in zip(a, b, strict=True)]


def _vdiv_eps(a: Floats, b: Floats) -> Floats:
    """``a / (b + 1e-12)``."""
    return [_div(x, y + _EPS) for x, y in zip(a, b, strict=True)]


def _ref(x: Floats, d: int) -> Floats:
    """``Ref(x, d)``: ``x`` shifted ``d`` bars into the past (``d < 0``: the future)."""
    n = len(x)
    if d >= 0:
        return [_NAN] * min(d, n) + x[: max(n - d, 0)]
    return x[-d:] + [_NAN] * min(-d, n)


def _greater0(x: Floats) -> Floats:
    """``Greater(x, 0)`` (``np.maximum``: NaN propagates)."""
    return [v if v != v else (v if v > 0 else 0.0) for v in x]


# ------------------------------------------------------------------ rolling (min_periods=1)
def _roll(x: Floats, w: int, fn: Callable[[Floats], float]) -> Floats:
    out: Floats = []
    for i in range(len(x)):
        vals = [v for v in x[max(0, i - w + 1) : i + 1] if math.isfinite(v)]
        out.append(fn(vals) if vals else _NAN)
    return out


def _mean(vals: Floats) -> float:
    return math.fsum(vals) / len(vals)


def _std(vals: Floats) -> float:
    n = len(vals)
    if n < 2:
        return _NAN
    m = math.fsum(vals) / n
    return math.sqrt(math.fsum((v - m) ** 2 for v in vals) / (n - 1))


def _quantile(q: float) -> Callable[[Floats], float]:
    def fn(vals: Floats) -> float:
        s = sorted(vals)
        pos = q * (len(s) - 1)
        lo = int(pos)
        frac = pos - lo
        if frac == 0:
            return s[lo]
        return s[lo] + (s[lo + 1] - s[lo]) * frac

    return fn


def _rank(vals: Floats) -> float:
    last = vals[-1]
    less = sum(1 for v in vals if v < last)
    equal = sum(1 for v in vals if v == last)
    return (less + (equal + 1) / 2) / len(vals)


def _idxmax(vals: Floats) -> float:
    return float(vals.index(max(vals)) + 1)


def _idxmin(vals: Floats) -> float:
    return float(vals.index(min(vals)) + 1)


def _regression(vals: Floats) -> tuple[int, float, float, float, float]:
    """``(n, slope, fitted last point, Sxy, Syy)`` of ``vals`` regressed on ``0..n-1``."""
    n = len(vals)
    xm = (n - 1) / 2
    ym = math.fsum(vals) / n
    sxx = n * (n * n - 1) / 12
    sxy = math.fsum((i - xm) * (v - ym) for i, v in enumerate(vals))
    syy = math.fsum((v - ym) ** 2 for v in vals)
    slope = sxy / sxx
    return n, slope, ym + slope * (n - 1 - xm), sxy, syy


def _slope(vals: Floats) -> float:
    return _regression(vals)[1] if len(vals) > 1 else _NAN


def _resi(vals: Floats) -> float:
    return vals[-1] - _regression(vals)[2] if len(vals) > 1 else _NAN


def _rsquare(vals: Floats) -> float:
    if len(vals) < 2:
        return _NAN
    n, _, _, sxy, syy = _regression(vals)
    sxx = n * (n * n - 1) / 12
    return _div(sxy * sxy, sxx * syy)


def _corr(x: Floats, y: Floats, w: int) -> Floats:
    """Rolling pandas ``corr`` (``min_periods=1``, pairwise-complete, ``ddof`` cancels)."""
    out: Floats = []
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        pairs = [
            (a, b)
            for a, b in zip(x[lo : i + 1], y[lo : i + 1], strict=True)
            if math.isfinite(a) and math.isfinite(b)
        ]
        n = len(pairs)
        if n < 2:
            out.append(_NAN)
            continue
        mx = math.fsum(a for a, _ in pairs) / n
        my = math.fsum(b for _, b in pairs) / n
        sxy = math.fsum((a - mx) * (b - my) for a, b in pairs)
        sxx = math.fsum((a - mx) ** 2 for a, _ in pairs)
        syy = math.fsum((b - my) ** 2 for _, b in pairs)
        out.append(_div(sxy, math.sqrt(sxx * syy)))
    return out


def _mask_flat(result: Floats, *inputs: Floats, w: int) -> Floats:
    """NaN where any input's rolling std is within ``2e-5`` of 0 (Qlib's ``np.isclose`` guard)."""
    stds = [_roll(x, w, _std) for x in inputs]
    return [
        _NAN if any(abs(s[i]) <= _STD_ATOL for s in stds) else r  # NaN std: comparison is False
        for i, r in enumerate(result)
    ]


# ------------------------------------------------------------------ per-symbol context
class _Series:
    """One symbol's raw fields plus memoised derived series."""

    def __init__(self, fields: dict[str, Floats]) -> None:
        self.f = fields
        self.n = len(fields["close"])
        self._memo: dict[tuple[object, ...], Floats] = {}

    def memo(self, *key: object, make: Callable[[], Floats]) -> Floats:
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def roll(self, name: str, w: int, fn: Callable[[Floats], float], tag: str) -> Floats:
        return self.memo(tag, name, w, make=lambda: _roll(self.f[name], w, fn))

    def diff(self, name: str) -> Floats:
        x = self.f[name]
        return self.memo(
            "diff", name, make=lambda: [a - b for a, b in zip(x, _ref(x, 1), strict=True)]
        )

    def pos(self, name: str) -> Floats:
        return self.memo("pos", name, make=lambda: _greater0(self.diff(name)))

    def neg(self, name: str) -> Floats:
        # Greater(Ref(x, 1) - x, 0)
        return self.memo("neg", name, make=lambda: _greater0([-d for d in self.diff(name)]))

    def absdiff(self, name: str) -> Floats:
        return self.memo("abs", name, make=lambda: [abs(d) for d in self.diff(name)])

    def rsum(self, key: str, name: str, w: int) -> Floats:
        source = {"pos": self.pos, "neg": self.neg, "abs": self.absdiff}[key](name)
        return self.memo("rsum", key, name, w, make=lambda: _roll(source, w, math.fsum))

    def sum_ratio(self, name: str, w: int, kind: str) -> Floats:
        p, n, a = (self.rsum(k, name, w) for k in ("pos", "neg", "abs"))
        if kind == "P":
            top = p
        elif kind == "N":
            top = n
        else:
            top = [x - y for x, y in zip(p, n, strict=True)]
        return _vdiv_eps(top, a)

    def up_down(self, up: bool, w: int) -> Floats:
        c = self.f["close"]
        prev = _ref(c, 1)
        ind = self.memo(
            "ind",
            up,
            make=lambda: [float(a > b if up else a < b) for a, b in zip(c, prev, strict=True)],
        )
        return self.memo("cnt", up, w, make=lambda: _roll(ind, w, _mean))

    def wvma_input(self) -> Floats:
        c, v = self.f["close"], self.f["volume"]
        prev = _ref(c, 1)
        return self.memo(
            "wv", make=lambda: [abs(_div(a, b) - 1) * q for a, b, q in zip(c, prev, v, strict=True)]
        )


def _kbar(s: _Series, name: str) -> Floats:
    o, h, lo, c = (s.f[k] for k in ("open", "high", "low", "close"))
    rng = [a - b for a, b in zip(h, lo, strict=True)]
    if name == "KMID":
        return _vdiv([a - b for a, b in zip(c, o, strict=True)], o)
    if name == "KLEN":
        return _vdiv(rng, o)
    if name == "KMID2":
        return _vdiv_eps([a - b for a, b in zip(c, o, strict=True)], rng)
    top = [a - max(b, d) for a, b, d in zip(h, o, c, strict=True)]
    if name == "KUP":
        return _vdiv(top, o)
    if name == "KUP2":
        return _vdiv_eps(top, rng)
    bottom = [min(b, d) - a for a, b, d in zip(lo, o, c, strict=True)]
    if name == "KLOW":
        return _vdiv(bottom, o)
    if name == "KLOW2":
        return _vdiv_eps(bottom, rng)
    sft = [2 * a - b - d for a, b, d in zip(c, h, lo, strict=True)]
    return _vdiv(sft, o) if name == "KSFT" else _vdiv_eps(sft, rng)


def _rolling(s: _Series, op: str, w: int) -> Floats:  # noqa: C901 - one branch per Qlib operator
    f, close = s.f, s.f["close"]
    if op == "ROC":
        return _vdiv(_ref(close, w), close)
    if op == "MA":
        return _vdiv(s.roll("close", w, _mean, "mean"), close)
    if op == "STD":
        return _vdiv(s.roll("close", w, _std, "std"), close)
    if op == "BETA":
        return _vdiv(s.roll("close", w, _slope, "slope"), close)
    if op == "RSQR":
        return _mask_flat(s.roll("close", w, _rsquare, "rsq"), close, w=w)
    if op == "RESI":
        return _vdiv(s.roll("close", w, _resi, "resi"), close)
    if op == "MAX":
        return _vdiv(s.roll("high", w, max, "max"), close)
    if op == "LOW":
        return _vdiv(s.roll("low", w, min, "min"), close)
    if op in ("QTLU", "QTLD"):
        q = 0.8 if op == "QTLU" else 0.2
        return _vdiv(s.memo("q", q, w, make=lambda: _roll(close, w, _quantile(q))), close)
    if op == "RANK":
        return s.roll("close", w, _rank, "rank")
    if op == "RSV":
        lo, hi = s.roll("low", w, min, "min"), s.roll("high", w, max, "max")
        return [_div(c - a, b - a + _EPS) for c, a, b in zip(close, lo, hi, strict=True)]
    if op in ("IMAX", "IMIN", "IMXD"):
        imax = s.roll("high", w, _idxmax, "idxmax")
        imin = s.roll("low", w, _idxmin, "idxmin")
        if op == "IMAX":
            return [x / w for x in imax]
        if op == "IMIN":
            return [x / w for x in imin]
        return [(a - b) / w for a, b in zip(imax, imin, strict=True)]
    if op == "CORR":
        logv = s.memo("logv1", make=lambda: [_log(v + 1) for v in f["volume"]])
        return _mask_flat(_corr(close, logv, w), close, logv, w=w)
    if op == "CORD":
        ratio = s.memo("cratio", make=lambda: _vdiv(close, _ref(close, 1)))
        vol = f["volume"]
        lv = s.memo("lvratio", make=lambda: [_log(x + 1) for x in _vdiv(vol, _ref(vol, 1))])
        return _mask_flat(_corr(ratio, lv, w), ratio, lv, w=w)
    if op == "CNTP":
        return s.up_down(True, w)
    if op == "CNTN":
        return s.up_down(False, w)
    if op == "CNTD":
        return [a - b for a, b in zip(s.up_down(True, w), s.up_down(False, w), strict=True)]
    if op in ("SUMP", "SUMN", "SUMD"):
        return s.sum_ratio("close", w, op[-1])
    if op in ("VSUMP", "VSUMN", "VSUMD"):
        return s.sum_ratio("volume", w, op[-1])
    vol = f["volume"]
    if op == "VMA":
        return _vdiv_eps(s.roll("volume", w, _mean, "mean"), vol)
    if op == "VSTD":
        return _vdiv_eps(s.roll("volume", w, _std, "std"), vol)
    if op == "WVMA":
        x = s.wvma_input()
        sd = s.memo("wvstd", w, make=lambda: _roll(x, w, _std))
        mn = s.memo("wvmean", w, make=lambda: _roll(x, w, _mean))
        return _vdiv_eps(sd, mn)
    raise AssertionError(op)  # pragma: no cover


# ------------------------------------------------------------------ configuration
def _checked_windows(value: Any, where: str, *, allow_zero: bool) -> tuple[int, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence | range):
        raise ValueError(f"{where}: windows must be a sequence of integers")
    out = tuple(value)
    floor = 0 if allow_zero else 1
    if not out or any(isinstance(d, bool) or not isinstance(d, int) or d < floor for d in out):
        raise ValueError(f"{where}: windows must be integers >= {floor}")
    return out


def _plan(config: Mapping[str, Any] | None) -> list[tuple[str, str, tuple[Any, ...]]]:
    """Column plan ``(name, kind, args)`` in Qlib's ``get_feature_config`` order."""
    cfg = DEFAULT_CONFIG if config is None else config
    unknown = sorted(set(cfg) - {"kbar", "price", "volume", "rolling"})
    if unknown:
        raise ValueError(f"unknown alpha158 config section(s): {', '.join(unknown)}")
    plan: list[tuple[str, str, tuple[Any, ...]]] = []
    if "kbar" in cfg:
        plan += [(k, "kbar", (k,)) for k in _KBAR]
    if "price" in cfg:
        windows = _checked_windows(cfg["price"].get("windows", range(5)), "price", allow_zero=True)
        fields = cfg["price"].get("feature", ["OPEN", "HIGH", "LOW", "CLOSE", "VWAP"])
        for field in fields:
            if field.lower() not in _PRICE_FIELDS:
                raise ValueError(f"price: unknown field {field!r}; use {_PRICE_FIELDS}")
            plan += [(field.upper() + str(d), "price", (field.lower(), d)) for d in windows]
    if "volume" in cfg:
        windows = _checked_windows(
            cfg["volume"].get("windows", range(5)), "volume", allow_zero=True
        )
        plan += [("VOLUME" + str(d), "volume", (d,)) for d in windows]
    if "rolling" in cfg:
        spec = cfg["rolling"]
        windows = _checked_windows(
            spec.get("windows", _DEFAULT_WINDOWS), "rolling", allow_zero=False
        )
        include, exclude = spec.get("include"), spec.get("exclude", [])
        bad = sorted((set(include or ()) | set(exclude)) - set(_ROLLING))
        if bad:
            raise ValueError(f"rolling: unknown operator(s) {', '.join(bad)}; use {_ROLLING}")
        for op in _ROLLING:
            if op not in exclude and (include is None or op in include):
                prefix = _ROLLING_PREFIX.get(op, op)
                plan += [(prefix + str(d), "rolling", (op, d)) for d in windows]
    names = [p[0] for p in plan]
    if len(set(names)) != len(names):
        raise ValueError("alpha158 config yields duplicate feature names")
    return plan


def alpha158_names(config: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """Feature column names in Qlib's order (158 for the default config)."""
    return tuple(p[0] for p in _plan(config))


def _column(s: _Series, kind: str, args: tuple[Any, ...]) -> Floats:
    if kind == "kbar":
        return _kbar(s, args[0])
    if kind == "rolling":
        return _rolling(s, *args)
    close = s.f["close"]
    if kind == "price":
        field, d = args
        x = s.f[field]
        return _vdiv(_ref(x, d) if d else x, close)
    vol = s.f["volume"]
    d = args[0]
    return _vdiv_eps(_ref(vol, d) if d else vol, vol)


def _label(close: Floats) -> Floats:
    """``Ref($close, -2) / Ref($close, -1) - 1``."""
    return [_div(a, b) - 1 for a, b in zip(_ref(close, -2), _ref(close, -1), strict=True)]


def _vwap_series(
    symbol: str,
    stamps: list[int],
    highs: Floats,
    lows: Floats,
    closes: Floats,
    vwap: Mapping[str, Mapping[int, Any]] | None,
) -> Floats:
    if vwap is None:
        return [(h + low + c) / 3 for h, low, c in zip(highs, lows, closes, strict=True)]
    table = vwap.get(symbol, {})
    return [float(table[t]) if t in table else _NAN for t in stamps]


def alpha158(
    data: MarketData,
    *,
    symbols: Sequence[str] | None = None,
    config: Mapping[str, Any] | None = None,
    vwap: Mapping[str, Mapping[int, Decimal | float]] | None = None,
    label: bool = False,
) -> Table:
    """Qlib Alpha158 as a long panel ``symbol, ts, <features...>`` (rows by symbol then time).

    ``config`` has Qlib's ``Alpha158DL.get_feature_config`` shape (``kbar``, ``price``,
    ``volume``, ``rolling`` with ``windows`` / ``feature`` / ``include`` / ``exclude``); ``None``
    is the default 158 features.  ``vwap`` maps ``symbol -> {ts_ns: value}`` and supplies Qlib's
    ``$vwap`` field; without it the typical price stands in (module docstring).  ``label=True``
    appends ``LABEL0``, a target that looks two bars ahead and must never be an input.

    The warm-up and degenerate cells Qlib leaves NaN are ``None``.  The result composes with
    :mod:`vietquant.features.panel`: it uses the same ``symbol`` / ``ts`` keys, so
    :func:`~vietquant.features.panel.restrict_to_universe` applies directly.
    """
    plan = _plan(config)
    chosen = tuple(data.symbols if symbols is None else symbols)
    unknown = sorted(set(chosen) - set(data.symbols))
    if unknown:
        raise ValueError(f"unknown symbols: {', '.join(unknown)}")
    names = [p[0] for p in plan]
    if label:
        names.append(LABEL_NAME)
    out: dict[str, list[object]] = {k: [] for k in ("symbol", "ts", *names)}
    for symbol in chosen:
        stamps, closes = data.series(symbol, "close")
        fields = {"close": [float(x) for x in closes]}
        for name in ("open", "high", "low", "volume"):
            fields[name] = [float(x) for x in data.series(symbol, name)[1]]
        fields["vwap"] = _vwap_series(
            symbol, stamps, fields["high"], fields["low"], fields["close"], vwap
        )
        series = _Series(fields)
        out["symbol"].extend([symbol] * series.n)
        out["ts"].extend(from_ns(t) for t in stamps)
        for name, kind, args in plan:
            out[name].extend(_none_nan(_column(series, kind, args)))
        if label:
            out[LABEL_NAME].extend(_none_nan(_label(fields["close"])))
    return Table(out, name="alpha158")


def _none_nan(values: Floats) -> list[float | None]:
    return [None if v != v else v for v in values]
