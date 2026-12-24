"""Rule-based regime classification: directionality × volatility.

A regime is one cell of a 2×2 matrix.  Volatility is *high* or *quiet*, directionality is
*trending* or *ranging*, giving ``trend_quiet``, ``trend_volatile``, ``range_quiet`` and
``range_volatile``.  Each axis is an indicator turned into a percentile score and then into a
boolean with hysteresis and a minimum spell length (see :func:`apply_hysteresis`).

Causality
---------
Everything here is causal by default: the value at bar ``t`` uses only data up to and
including the close of ``t``.  The percentile of an indicator is its rank within a *trailing*
window (:func:`vietquant.stats.rolling_percentile_rank`), never against the whole sample.
``RegimeSpec(full_sample=True)`` ranks against the whole sample instead, which uses the
future and exists only to *demonstrate* that look-ahead trap; the result is flagged with
``RegimeResult.look_ahead``.

A regime computed at the close of ``t`` can drive orders for bar ``t + 1`` and no earlier;
``spec.shift`` (default 1) is how many bars :meth:`RegimeResult.mask` lags the regime before
it is applied to returns.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any

from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.tables import Table

REGIME_LABELS = ("trend_quiet", "trend_volatile", "range_quiet", "range_volatile")
VOLATILITY_INDICATORS = ("realized_vol", "atr_pct", "garch")
DIRECTION_INDICATORS = ("efficiency_ratio", "adx", "variance_ratio", "hurst", "regression_r2")

_GARCH_REFIT = 126
_GARCH_MIN_FIT = 250
_GARCH_MAX_FIT = 1_500
# smallest window each direction indicator accepts (rolling_hurst, variance_ratio with q = 2,
# rolling_regression); the others take 2
_DIR_WINDOW_MIN = {"hurst": 32, "variance_ratio": 4, "regression_r2": 3}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class RegimeSpec:
    """How the two regime axes are measured and thresholded.

    ``vol_quantile`` / ``dir_quantile`` are percentile thresholds in ``(0, 1)``: the market is
    *high-vol* when the volatility percentile enters above ``vol_quantile + hysteresis`` and
    stays so until it falls below ``vol_quantile - hysteresis`` (same for *trending*).
    ``min_duration`` is the minimum spell length in bars.  ``shift`` is the decision lag used
    when the regime is applied to returns (1 = trade the bar after the close that set it).
    ``full_sample=True`` is a look-ahead variant for teaching only.
    """

    volatility: str = "realized_vol"
    vol_window: int = 20
    direction: str = "efficiency_ratio"
    dir_window: int = 20
    percentile_window: int = 252
    vol_quantile: float = 0.7
    dir_quantile: float = 0.55
    hysteresis: float = 0.05
    min_duration: int = 5
    shift: int = 1
    full_sample: bool = False

    def __post_init__(self) -> None:
        if self.volatility not in VOLATILITY_INDICATORS:
            raise ValueError(f"volatility must be one of {VOLATILITY_INDICATORS}")
        if self.direction not in DIRECTION_INDICATORS:
            raise ValueError(f"direction must be one of {DIRECTION_INDICATORS}")
        for name, low in (
            ("vol_window", 2),
            ("dir_window", _DIR_WINDOW_MIN.get(self.direction, 2)),
            ("percentile_window", 10),
            ("min_duration", 1),
        ):
            value = getattr(self, name)
            if not _is_int(value) or value < low:
                suffix = f" for direction {self.direction!r}" if name == "dir_window" else ""
                raise ValueError(f"{name} must be an integer >= {low}{suffix}")
        if not _is_int(self.shift) or self.shift < 0:
            raise ValueError("shift must be an integer >= 0")
        for name in ("vol_quantile", "dir_quantile"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be a number in (0, 1)")
        if not _is_number(self.hysteresis) or not 0.0 <= self.hysteresis < 0.5:
            raise ValueError("hysteresis must be a number in [0, 0.5)")
        if not isinstance(self.full_sample, bool):
            raise ValueError("full_sample must be a boolean")

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> RegimeSpec:
        """Strict parse: unknown keys and bad values raise ``ValueError`` naming the field."""
        if not isinstance(mapping, Mapping):
            raise ValueError("spec must be an object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown field {unknown[0]!r}; allowed: {sorted(known)}")
        return cls(**dict(mapping))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_hysteresis(
    score: Sequence[float | None], *, enter: float, exit: float, min_duration: int
) -> list[bool | None]:
    """Turn a score into an on/off state without whipsaw.

    The state turns on when ``score > enter`` and off when ``score < exit`` (``exit <= enter``;
    equal values give a plain single threshold).  Between the two it keeps its state.  After
    any switch (and from the first defined value) the state is held for at least
    ``min_duration`` bars.  The first state is ``score > (enter + exit) / 2``.  ``None`` scores
    yield ``None`` and leave the state untouched.  Causal: element ``i`` uses ``score[:i+1]``.
    """
    if not _is_number(enter) or not _is_number(exit):
        raise ValueError("enter and exit must be finite numbers")
    if exit > enter:
        raise ValueError("exit must not exceed enter")
    if not _is_int(min_duration) or min_duration < 1:
        raise ValueError("min_duration must be an integer >= 1")
    out: list[bool | None] = []
    state: bool | None = None
    held = 0
    for value in score:
        if value is None:
            out.append(None)
            continue
        if state is None:
            state = value > (enter + exit) / 2
            held = 1
        else:
            held += 1
            if held > min_duration:
                if not state and value > enter:
                    state, held = True, 1
                elif state and value < exit:
                    state, held = False, 1
        out.append(state)
    return out


@dataclass(frozen=True, slots=True)
class RegimeResult:
    """Output of :func:`classify_regimes`; ``table`` is causal unless ``look_ahead``."""

    table: Table
    spec: RegimeSpec
    n_switches: int
    symbol: str = ""

    @property
    def look_ahead(self) -> bool:
        """True when the spec used full-sample percentiles (not usable for decisions)."""
        return self.spec.full_sample

    @property
    def labels(self) -> list[str | None]:
        return list(self.table["regime"])  # type: ignore[arg-type]

    def share(self) -> dict[str, float]:
        """Fraction of classified bars in each regime."""
        labels = [x for x in self.table["regime"] if x is not None]
        return {r: labels.count(r) / len(labels) if labels else 0.0 for r in REGIME_LABELS}

    def mask(self, allow: Sequence[str], *, shift: int | None = None) -> list[bool | None]:
        """``True`` where the regime known ``shift`` bars earlier is in ``allow``.

        ``shift`` defaults to ``spec.shift``; the first ``shift`` entries are ``None`` (all of them
        when ``shift`` is at least the number of bars).
        """
        unknown = sorted(set(allow) - set(REGIME_LABELS))
        if unknown:
            raise ValueError(f"unknown regime {unknown[0]!r}; allowed: {REGIME_LABELS}")
        lag = self.spec.shift if shift is None else shift
        if not _is_int(lag) or lag < 0:
            raise ValueError("shift must be an integer >= 0")
        labels = self.labels
        # a shift past the end leaves every bar without a known regime: all None, same length
        shifted = [None] * min(lag, len(labels)) + labels[: max(len(labels) - lag, 0)]
        return [None if x is None else x in allow for x in shifted]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe: timestamps as ISO-8601 strings, non-finite floats as ``None``."""
        columns: dict[str, list[Any]] = {}
        for name, values in self.table.to_dict().items():
            columns[name] = [
                v.isoformat() if isinstance(v, datetime) else None if _nan(v) else v for v in values
            ]
        return {
            "symbol": self.symbol,
            "spec": self.spec.to_dict(),
            "look_ahead": self.look_ahead,
            "n_switches": self.n_switches,
            "share": self.share(),
            "table": columns,
        }


def _nan(value: object) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def _clean(values: Sequence[float | None]) -> list[float | None]:
    return [None if v is None or not math.isfinite(v) else float(v) for v in values]


def _volatility(
    spec: RegimeSpec,
    high: list[float],
    low: list[float],
    close: list[float],
    ret: list[float | None],
) -> list[float | None]:
    n = len(close)
    window = spec.vol_window
    if spec.volatility == "realized_vol":
        from vietquant.features.indicators import realized_volatility

        return _clean(realized_volatility(close, window, 1))
    if spec.volatility == "atr_pct":
        from vietquant.features.indicators import atr

        values = atr(high, low, close, window)
        return [None if a is None else a / c for a, c in zip(values, close, strict=True)]
    return _garch_next_vol(ret, n)


def _garch_next_vol(ret: list[float | None], n: int) -> list[float | None]:
    """Causal GARCH(1,1) one-step-ahead sigma known at each close.

    Fit on returns up to the last refit point (expanding, capped at the most recent
    ``_GARCH_MAX_FIT`` bars, refitted every ``_GARCH_REFIT`` bars once ``_GARCH_MIN_FIT``
    returns exist); value at ``t`` is ``sqrt(omega + alpha*(r_t-mu)^2 + beta*s_t^2)`` — the
    forecast for ``t + 1`` using data ``<= t`` only.
    """
    from vietquant.stats import fit_garch

    rets = [r for r in ret if r is not None]
    offset = n - len(rets)
    out: list[float | None] = [None] * n
    start = _GARCH_MIN_FIT
    while start < len(rets):
        end = min(start + _GARCH_REFIT, len(rets))
        model = fit_garch(rets[max(0, start - _GARCH_MAX_FIT) : start])
        sigma = model.filter(rets[:end])
        for i in range(start, end):
            eps = rets[i] - model.mu
            variance = model.omega + model.alpha * eps * eps + model.beta * sigma[i] ** 2
            out[offset + i] = math.sqrt(variance)
        start = end
    return out


def _direction(
    spec: RegimeSpec,
    high: list[float],
    low: list[float],
    close: list[float],
    ret: list[float | None],
) -> list[float | None]:
    import vietquant.stats as stats

    window = spec.dir_window
    kind = spec.direction
    if kind == "efficiency_ratio":
        return _clean(stats.efficiency_ratio(close, window))
    if kind == "adx":
        return _clean(stats.adx(high, low, close, window)[0])
    if kind == "regression_r2":
        logs = [math.log(c) for c in close]
        return _clean(stats.rolling_regression(logs, window)[1])
    if kind == "variance_ratio":
        return _clean(stats.variance_ratio(ret, max(2, min(5, window // 2)), window))
    return _clean(stats.rolling_hurst(ret, window))


def _percentile(
    values: list[float | None], window: int, *, full_sample: bool
) -> list[float | None]:
    if not full_sample:
        from vietquant.stats import rolling_percentile_rank

        return rolling_percentile_rank(values, window, min_periods=max(2, window // 2))
    # Look-ahead: rank against the whole sample (uses the future).
    ordered = sorted(v for v in values if v is not None)
    if len(ordered) < 2:
        return [None] * len(values)
    return [None if v is None else bisect_right(ordered, v) / len(ordered) for v in values]


def classify_regimes(data: MarketData, symbol: str, spec: RegimeSpec | None = None) -> RegimeResult:
    """Label every bar of ``symbol`` with a directionality × volatility regime.

    The table has columns ``ts, close, ret, vol, direction, vol_pct, dir_pct, high_vol,
    trending, regime``; ``regime`` is ``None`` during warm-up.  The row at ``t`` is what is
    known at the close of ``t`` — to trade on it, lag by ``spec.shift`` (see
    :meth:`RegimeResult.mask` and :func:`vietquant.regimes.apply_regime`).
    """
    spec = spec or RegimeSpec()
    if symbol not in data.symbols:
        raise ValueError(f"unknown symbol {symbol!r}")
    stamps, closes = data.series(symbol, "close")
    _, highs = data.series(symbol, "high")
    _, lows = data.series(symbol, "low")
    close = [float(c) for c in closes]
    high = [float(h) for h in highs]
    low = [float(x) for x in lows]
    n = len(close)
    if n < 3:
        raise ValueError(f"{symbol!r} needs at least 3 bars")
    if min(close) <= 0:
        raise ValueError(f"{symbol!r} has non-positive closes")
    ret: list[float | None] = [None] + [close[i] / close[i - 1] - 1.0 for i in range(1, n)]

    vol = _volatility(spec, high, low, close, ret)
    direction = _direction(spec, high, low, close, ret)
    vol_pct = _percentile(vol, spec.percentile_window, full_sample=spec.full_sample)
    dir_pct = _percentile(direction, spec.percentile_window, full_sample=spec.full_sample)
    h = spec.hysteresis
    high_vol = apply_hysteresis(
        vol_pct, enter=spec.vol_quantile + h, exit=spec.vol_quantile - h,
        min_duration=spec.min_duration,
    )  # fmt: skip
    trending = apply_hysteresis(
        dir_pct, enter=spec.dir_quantile + h, exit=spec.dir_quantile - h,
        min_duration=spec.min_duration,
    )  # fmt: skip
    regime: list[str | None] = []
    for hv, tr in zip(high_vol, trending, strict=True):
        if hv is None or tr is None:
            regime.append(None)
        else:
            regime.append(("trend" if tr else "range") + ("_volatile" if hv else "_quiet"))
    switches = sum(
        1
        for a, b in zip(regime, regime[1:], strict=False)
        if a is not None and b is not None and a != b
    )
    table = Table(
        {
            "ts": [from_ns(t) for t in stamps],
            "close": close,
            "ret": ret,
            "vol": vol,
            "direction": direction,
            "vol_pct": vol_pct,
            "dir_pct": dir_pct,
            "high_vol": high_vol,
            "trending": trending,
            "regime": regime,
        },
        name="regimes",
    )
    return RegimeResult(table, spec, switches, symbol)
