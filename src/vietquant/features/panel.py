"""Long-format feature panels with explicit forward-return labels.

Leakage contract
----------------
* A **feature** in row ``(symbol, ts)`` is computed from that symbol's bars with close time
  ``<= ts`` only (every indicator is causal; see :mod:`vietquant.features.indicators`).
* A **label** ``fwd_ret_<h>`` is the simple return from the close at ``ts`` to the close ``h``
  bars later, ``close[i + h] / close[i] - 1``: it uses closes strictly *after* ``ts`` and is
  ``None`` for the last ``h`` bars of each symbol.  Labels are targets, never inputs.
* ``label_end_<h>`` is the timestamp of that closing bar (``None`` where the label is), so a
  label's span is ``[ts, label_end_<h>]``.
* ``h`` counts bars of the symbol's own series, so symbols with gaps have different calendar
  spans for the same ``h``: when a symbol misses timestamps that other symbols trade (a halted
  or suspended symbol), its label ends more than ``h`` panel timestamps after ``ts``.  Only
  ``label_end_<h>`` records that.  :mod:`vietquant.ml.cv` (``horizon=h``) and
  :func:`train_test_split_time` therefore purge by these columns when the panel has them, and
  refuse a horizon-only purge on a panel with such a symbol when it does not.

Because a label at ``ts`` reaches ``h`` bars ahead, train/test splits must leave an embargo of
at least ``max(horizons)`` bars between them; :func:`train_test_split_time` defaults its ``gap``
to the largest ``fwd_ret_<h>`` horizon in the table and also drops the training rows whose
``label_end_<h>`` reaches the test period.  Cross-sectional transforms
(:func:`winsorize`, :func:`cross_sectional_rank`) pool over whatever rows they are given: run
them after the split, or per date (``by="ts"``), so test-period values never set a threshold.

Point-in-time inputs
--------------------
* ``universe=`` (with optional ``index=``) keeps, per date, only the symbols listed (or members
  of the index) on that calendar date.  Indicators are still computed from each symbol's full
  history; only rows of non-members are left out, so a delisted symbol appears up to its
  delisting and never after, and cross-sectional steps see that date's members only.  Labels
  stay inside one security: they cross a venue transfer, whose shares the bar engine carries,
  but not the end of a security (:meth:`~vietquant.data.universe.Universe.ends`: a payoff, a
  successor, the final ``end``) nor an unexplained listing gap
  (:meth:`~vietquant.data.universe.Universe.gaps`); such a label is ``None``, except that in
  the last bars before a ``delist_value`` it is the return to that payoff (``-1.0`` for a total
  loss), ending at the first bar of the data dated on or after the listing's end, where the bar
  engine pays it.
* ``fundamentals=`` joins, per row, the value of the latest fiscal period announced at or before
  the row's ``ts`` (``FundamentalStore.asof``); a restatement is seen only from its own
  announcement.  Fields with nothing announced yet are ``None``.
"""

from __future__ import annotations

import inspect
import math
import re
import warnings
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, tzinfo
from typing import Any, NamedTuple

from vietquant.analytics import _quantile
from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.data.fundamentals import FundamentalStore
from vietquant.data.universe import Universe
from vietquant.features import entropy as _entropy
from vietquant.features import indicators as ind
from vietquant.features import microstructure as _micro
from vietquant.features import patterns as _patterns
from vietquant.features import ta
from vietquant.plugins import PluginError, Registry
from vietquant.stats.rolling import rolling_percentile_rank
from vietquant.tables import Table


def _return_entropy(
    close: Sequence[float],
    window: int,
    encoder: str = "binary",
    kind: str = "plugin",
    word: int = 1,
    n_symbols: int = 10,
) -> list[float | None]:
    """:func:`vietquant.features.entropy.rolling_entropy` of the 1-bar log returns of ``close``."""
    returns = ind.log_returns(close)[1:]
    out = _entropy.rolling_entropy(
        returns, window, encoder=encoder, kind=kind, word=word, n_symbols=n_symbols
    )
    return [None, *out]


# name -> (function, input series, output suffixes; "" = single output)
_FWD_RET = re.compile(r"fwd_ret_(\d+)")
_GENERIC_LABEL_END = "label_end"
_SOURCES = ("open", "high", "low", "close", "volume", "ret", "dollar_volume", "signed_volume")
PERCENTILE_RANK = "percentile_rank"
_REGISTRY: dict[str, tuple[Callable[..., Any], tuple[str, ...], tuple[str, ...]]] = {
    "returns": (ind.returns, ("close",), ()),
    "log_returns": (ind.log_returns, ("close",), ()),
    "sma": (ind.sma, ("close",), ()),
    "ema": (ind.ema, ("close",), ()),
    "wma": (ind.wma, ("close",), ()),
    "rolling_zscore": (ind.rolling_zscore, ("close",), ()),
    "rsi": (ind.rsi, ("close",), ()),
    "macd": (ind.macd, ("close",), ("line", "signal", "hist")),
    "bollinger": (ind.bollinger, ("close",), ("mid", "upper", "lower", "pct_b")),
    "atr": (ind.atr, ("high", "low", "close"), ()),
    "true_range": (ind.true_range, ("high", "low", "close"), ()),
    "stochastic": (ind.stochastic, ("high", "low", "close"), ("k", "d")),
    "obv": (ind.obv, ("close", "volume"), ()),
    "vwap_rolling": (ind.vwap_rolling, ("close", "volume"), ()),
    "momentum": (ind.momentum, ("close",), ()),
    "realized_volatility": (ind.realized_volatility, ("close",), ()),
    "parkinson_volatility": (ind.parkinson_volatility, ("high", "low"), ()),
    "garman_klass_volatility": (ind.garman_klass_volatility, ("open", "high", "low", "close"), ()),
    "drawdown": (ind.drawdown, ("close",), ()),
    "amihud_illiquidity": (ind.amihud_illiquidity, ("ret", "dollar_volume"), ()),
    "atr_pct": (ind.atr_pct, ("high", "low", "close"), ()),
    "efficiency_ratio": (ind.efficiency_ratio, ("close",), ()),
    "adx": (ind.adx, ("high", "low", "close"), ()),
    "variance_ratio": (ind.variance_ratio, ("close",), ()),
    "hurst": (ind.hurst, ("close",), ()),
    "regression_slope": (ind.regression_slope, ("close",), ()),
    "regression_r2": (ind.regression_r2, ("close",), ()),
    "garch_vol": (ind.garch_vol, ("close",), ()),
}
_HLC = ("high", "low", "close")
_HLCV = ("high", "low", "close", "volume")
_REGISTRY.update(
    {
        "roc": (ta.roc, ("close",), ()),
        "rocp": (ta.rocp, ("close",), ()),
        "williams_r": (ta.williams_r, _HLC, ()),
        "cci": (ta.cci, _HLC, ()),
        "aroon": (ta.aroon, ("high", "low"), ("up", "down")),
        "aroon_osc": (ta.aroon_osc, ("high", "low"), ()),
        "stoch_rsi": (ta.stoch_rsi, ("close",), ("k", "d")),
        "ultimate_oscillator": (ta.ultimate_oscillator, _HLC, ()),
        "trix": (ta.trix, ("close",), ()),
        "kst": (ta.kst, ("close",), ("line", "signal")),
        "coppock": (ta.coppock, ("close",), ()),
        "fisher": (ta.fisher, ("high", "low"), ("fisher", "trigger")),
        "dpo": (ta.dpo, ("close",), ()),
        "dema": (ta.dema, ("close",), ()),
        "tema": (ta.tema, ("close",), ()),
        "t3": (ta.t3, ("close",), ()),
        "kama": (ta.kama, ("close",), ()),
        "hma": (ta.hma, ("close",), ()),
        "zlema": (ta.zlema, ("close",), ()),
        "vwma": (ta.vwma, ("close", "volume"), ()),
        "alma": (ta.alma, ("close",), ()),
        "linreg": (ta.linreg, ("close",), ()),
        "linreg_slope": (ta.linreg_slope, ("close",), ()),
        "linreg_intercept": (ta.linreg_intercept, ("close",), ()),
        "linreg_angle": (ta.linreg_angle, ("close",), ()),
        "standard_error_bands": (
            ta.standard_error_bands,
            ("close",),
            ("mid", "upper", "lower"),
        ),
        "ad_line": (ta.ad_line, _HLCV, ()),
        "chaikin_osc": (ta.chaikin_osc, _HLCV, ()),
        "cmf": (ta.cmf, _HLCV, ()),
        "mfi": (ta.mfi, _HLCV, ()),
        "pvt": (ta.pvt, ("close", "volume"), ()),
        "force_index": (ta.force_index, ("close", "volume"), ()),
        "ease_of_movement": (ta.ease_of_movement, ("high", "low", "volume"), ()),
        "vortex": (ta.vortex, _HLC, ("plus", "minus")),
        "mass_index": (ta.mass_index, ("high", "low"), ()),
        "donchian": (ta.donchian, ("high", "low"), ("upper", "middle", "lower")),
        "keltner": (ta.keltner, _HLC, ("mid", "upper", "lower")),
        "choppiness": (ta.choppiness, _HLC, ()),
        "elder_ray": (ta.elder_ray, _HLC, ("bull", "bear")),
        "supertrend": (ta.supertrend, _HLC, ("line", "direction")),
        "psar": (ta.psar, ("high", "low"), ("sar", "direction")),
        "ichimoku": (ta.ichimoku, _HLC, ("tenkan", "kijun", "senkou_a", "senkou_b")),
        "pivot_points": (
            ta.pivot_points,
            _HLC,
            ("pp", "r1", "r2", "r3", "s1", "s2", "s3"),
        ),
        "ht_dcperiod": (ta.ht_dcperiod, ("close",), ()),
        "ht_trendline": (ta.ht_trendline, ("close",), ()),
    }
)
_REGISTRY.update(
    {
        "roll_spread": (_micro.roll_spread, ("close",), ()),
        "corwin_schultz": (_micro.corwin_schultz, ("high", "low"), ()),
        "becker_parkinson_vol": (_micro.becker_parkinson_vol, ("high", "low"), ()),
        "kyle_lambda_bars": (_micro.kyle_lambda_bars, ("close", "signed_volume"), ()),
        "amihud_lambda": (_micro.amihud_lambda, ("close", "dollar_volume"), ()),
        "hasbrouck_lambda": (_micro.hasbrouck_lambda, ("close", "dollar_volume"), ()),
        "vpin": (_micro.vpin, ("close", "volume"), ()),
        "rolling_entropy": (_return_entropy, ("close",), ()),
    }
)
_REGISTRY.update(
    {
        f"cdl_{name}": (getattr(_patterns, f"cdl_{name}"), ("open", "high", "low", "close"), ())
        for name in _patterns.PATTERNS
    }
)


class Feature(NamedTuple):
    """An indicator a :class:`FeatureSpec` can name.

    ``function(*series, **params)`` receives one list of floats per name in ``inputs`` (the
    symbol's bars, oldest first; any of ``open, high, low, close, volume, ret, dollar_volume,
    signed_volume``) and returns a list of the same length with ``None`` where the value is
    undefined.  It must be causal: the value at bar ``i`` reads bars ``<= i`` only.  With
    ``outputs`` it returns one such list per suffix, and the columns are ``<name>_<suffix>``.
    Every argument after the series is a parameter of the feature.
    """

    function: Callable[..., Any]
    inputs: tuple[str, ...] = ("close",)
    outputs: tuple[str, ...] = ()


_FEATURES: dict[str, Feature] = {name: Feature(*row) for name, row in _REGISTRY.items()}


def _is_feature(value: object) -> bool:
    return (
        isinstance(value, Feature)
        and callable(value.function)
        and isinstance(value.inputs, tuple)
        and bool(value.inputs)
        and all(s in _SOURCES for s in value.inputs)
        and isinstance(value.outputs, tuple)
        and all(isinstance(s, str) and s for s in value.outputs)
    )


features: Registry[Feature] = Registry(
    "feature",
    "vietquant.features",
    _is_feature,
    "a vietquant.features.panel.Feature(function, inputs, outputs): function(*series, **params) "
    "-> list of float | None per bar (one list per output suffix), inputs named from "
    f"{', '.join(_SOURCES)}",
    lambda: _FEATURES,
    usage='FeatureSpec(N, params) or "N:p1:p2" in compute_features(data, [...]) and in any '
    'config "features" list',
)


def feature_names() -> tuple[str, ...]:
    """Indicator names usable in a :class:`FeatureSpec`: the built-ins in table order, then
    the plugged-in ones.  Names that are switched off are left out."""
    live = features.names()
    on = set(live)
    return (*(n for n in _FEATURES if n in on), *(n for n in live if n not in _FEATURES))


def _feature(function: object) -> Feature:
    if isinstance(function, str):
        try:
            return features.get(function)
        except PluginError:
            if features.is_disabled(function) or function in features.known():
                raise
    raise ValueError(f"unknown feature {function!r}; choose from {', '.join(feature_names())}")


def _param_names(function: str) -> list[str]:
    func, sources, _ = _feature(function)
    return list(inspect.signature(func).parameters)[len(sources) :]


def _scalar(text: str) -> int | float:
    try:
        return int(text)
    except ValueError:
        return float(text)


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """One feature column: an indicator ``function`` with ``params``.

    ``name`` is the output column (multi-output indicators append ``_<output>``).  It defaults
    to ``<function>_<param values>`` such as ``rsi_14`` or ``momentum_126_21``.  Parameters
    omitted from ``params`` take the indicator's default.
    """

    function: str
    params: Mapping[str, Any] = field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        if self.function == PERCENTILE_RANK:
            inner, window = _percentile_parts(self.params)
            object.__setattr__(
                self, "params", {"feature": self.params["feature"], "window": window}
            )
            if not self.name:
                object.__setattr__(
                    self, "name", f"{PERCENTILE_RANK}_{inner.columns[0]}_{_label(window)}"
                )
            return
        allowed = _param_names(self.function)
        unknown = sorted(set(self.params) - set(allowed))
        if unknown:
            raise ValueError(
                f"{self.function}: unknown parameter(s) {', '.join(unknown)}; "
                f"accepted: {', '.join(allowed) or 'none'}"
            )
        params = dict(self.params)
        object.__setattr__(self, "params", params)
        if not self.name:
            parts = [self.function, *(_label(params[p]) for p in allowed if p in params)]
            object.__setattr__(self, "name", "_".join(parts))

    @classmethod
    def parse(cls, spec: FeatureSpec | str | Mapping[str, Any]) -> FeatureSpec:
        """Build from a spec, a ``"function:p1:p2"`` string or a mapping.

        Mapping keys: ``function`` (required), ``name``, and either a ``params`` mapping or the
        parameters directly as the remaining keys.
        """
        if isinstance(spec, FeatureSpec):
            return spec
        if isinstance(spec, str):
            function, *args = spec.strip().split(":")
            if function == PERCENTILE_RANK:
                if len(args) < 2:
                    raise ValueError(
                        f"{spec!r}: use percentile_rank:<feature>[:<feature params>]:<window>"
                    )
                try:
                    window = _scalar(args[-1])
                except ValueError:
                    raise ValueError(f"{spec!r}: window must be a number") from None
                return cls(function, {"feature": ":".join(args[:-1]), "window": window})
            names = _param_names(function)
            if len(args) > len(names):
                raise ValueError(f"{spec!r}: {function} takes at most {len(names)} parameter(s)")
            try:
                values = [_scalar(a) for a in args]
            except ValueError:
                raise ValueError(f"{spec!r}: parameters must be numbers") from None
            return cls(function, dict(zip(names, values, strict=False)))
        if isinstance(spec, Mapping):
            body = dict(spec)
            function = body.pop("function", None)
            if not isinstance(function, str):
                raise ValueError("feature mapping needs a 'function' string")
            name = body.pop("name", "")
            params = body.pop("params", None)
            if params is None:
                params = body
            elif body:
                raise ValueError(f"unexpected keys alongside 'params': {', '.join(body)}")
            return cls(function, dict(params), name)
        raise ValueError(f"feature spec must be FeatureSpec, str or mapping, got {type(spec)}")

    @property
    def columns(self) -> tuple[str, ...]:
        if self.function == PERCENTILE_RANK:
            return (self.name,)
        suffixes = _feature(self.function).outputs
        return tuple(f"{self.name}_{s}" for s in suffixes) if suffixes else (self.name,)


def _label(value: float | str) -> str:
    if isinstance(value, str):
        return value
    return str(int(value)) if float(value).is_integer() else str(value).replace(".", "p")


def _percentile_parts(params: Mapping[str, Any]) -> tuple[FeatureSpec, int]:
    unknown = sorted(set(params) - {"feature", "window"})
    if unknown or set(params) != {"feature", "window"}:
        raise ValueError(
            f"{PERCENTILE_RANK}: needs exactly 'feature' and 'window' (bad: {', '.join(unknown)})"
        )
    feature, window = params["feature"], params["window"]
    if isinstance(window, bool) or not isinstance(window, int | float) or window < 1:
        raise ValueError(f"{PERCENTILE_RANK}: window must be a positive integer")
    if not float(window).is_integer():
        raise ValueError(f"{PERCENTILE_RANK}: window must be a positive integer")
    inner = FeatureSpec.parse(feature)
    if inner.function == PERCENTILE_RANK or len(inner.columns) != 1:
        raise ValueError(f"{PERCENTILE_RANK}: feature must be a single-column, non-rank feature")
    return inner, int(window)


def _check_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    out = tuple(horizons)
    if not out or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in out):
        raise ValueError("horizons must be a non-empty sequence of positive integers")
    if len(set(out)) != len(out):
        raise ValueError("horizons must be unique")
    return out


def _check_universe(universe: Universe | None, index: str | None) -> None:
    if universe is not None and not isinstance(universe, Universe):
        raise TypeError("universe must be a vietquant.data.universe.Universe")
    if index is not None:
        if universe is None:
            raise ValueError("index= needs a universe")
        universe.members(index, date.min)  # raises for an unknown index


def _in_universe(universe: Universe, index: str | None, symbol: str, day: date) -> bool:
    if index is None:
        return universe.is_listed(symbol, day)
    return universe.was_member(index, symbol, day)


class _Spells(NamedTuple):
    """The securities one symbol's bars belong to: ``stop[i]`` is one past the last bar of bar
    ``i``'s security (``i + 1`` for a bar outside every listing); ``payoff[i]`` is the ``(cash
    per share, instant paid)`` that ends it, or ``None`` when none is paid within the data."""

    stop: list[int]
    payoff: list[tuple[float, datetime] | None]


def _spells(
    universe: Universe, symbol: str, days: Sequence[date], timeline: Sequence[int], tz: tzinfo
) -> _Spells | None:
    """The securities of ``symbol``'s bars dated ``days`` (``None`` when the universe lists no
    spell of the symbol).  Consecutive listing spells are one security, as the bar engine carries
    the shares across them (a venue transfer, bars in between included), unless the earlier one
    ends the security (:meth:`Universe.ends`: a payoff, a successor, the final end) or an
    unexplained gap (:meth:`Universe.gaps`) separates them.  A ``delist_value`` is paid at the
    first ``timeline`` bar dated on or after the spell's end, as the bar engine pays it; a spell
    ending after the data pays none."""
    spells = universe.listings(symbol)
    if not spells:
        return None
    closing = set(universe.ends(symbol)) | {a for a, _ in universe.gaps(symbol)}
    security: list[int] = []  # per spell
    paid: dict[int, tuple[float, datetime] | None] = {}
    count = 0
    for spell in spells:
        security.append(count)
        if spell.delist_value is not None:
            assert spell.end is not None  # a Listing with a payoff has an end
            k = bisect_left(timeline, spell.end, key=lambda t: _to_date(from_ns(t), tz))
            paid[count] = (
                None if k == len(timeline) else (float(spell.delist_value), from_ns(timeline[k]))
            )
        if spell in closing:
            count += 1
    starts = [s.start for s in spells]
    owner: list[int] = []  # security of each bar, -1 outside every one
    for day in days:
        j = bisect_right(starts, day) - 1
        inside = j >= 0 and (
            spells[j].covers(day) or (j + 1 < len(spells) and spells[j] not in closing)
        )
        owner.append(security[j] if inside else -1)
    n = len(days)
    stop = [n] * n
    for i in range(n - 2, -1, -1):
        same = owner[i] >= 0 and owner[i + 1] == owner[i]
        stop[i] = stop[i + 1] if same else i + 1
    return _Spells(stop, [paid.get(j) for j in owner])


def _spell_labels(
    spells: _Spells, closes: Sequence[float], ts_ns: Sequence[int], h: int
) -> tuple[list[float | None], list[datetime | None]]:
    """``fwd_ret_<h>`` and ``label_end_<h>`` that never cross a spell: past its last bar a
    spell's payoff, if any, ends the label."""
    labels: list[float | None] = []
    ends: list[datetime | None] = []
    for i, close in enumerate(closes):
        if i + h < spells.stop[i]:
            labels.append(closes[i + h] / close - 1.0)
            ends.append(from_ns(ts_ns[i + h]))
            continue
        payoff = spells.payoff[i]
        if payoff is None:
            labels.append(None)
            ends.append(None)
        else:
            labels.append(payoff[0] / close - 1.0)
            ends.append(payoff[1])
    return labels, ends


def _to_date(ts: object, tz: tzinfo) -> date:
    if not isinstance(ts, datetime):
        raise ValueError(f"ts must be a datetime to apply a universe, got {ts!r}")
    return (ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)).astimezone(tz).date()


def restrict_to_universe(
    table: Table,
    universe: Universe | None,
    *,
    index: str | None = None,
    tz: tzinfo = UTC,
    symbol_col: str = "symbol",
    ts_col: str = "ts",
) -> Table:
    """Rows of ``table`` whose symbol is listed (or an ``index`` member) on its ``ts`` date.

    ``tz`` maps timestamps to the venue's calendar date.  ``universe=None`` returns ``table``
    unchanged.  Symbols the universe has never heard of raise rather than vanish silently
    (unless ``index`` is given, where non-members are the point).
    """
    _check_universe(universe, index)
    if universe is None:
        return table
    symbols, stamps = _column(table, symbol_col), _column(table, ts_col)
    if index is None:
        unknown = sorted({str(s) for s in symbols if not universe.knows(s)})  # type: ignore[arg-type]
        if unknown:
            raise ValueError(f"symbols unknown to the universe: {', '.join(unknown)}")
    keep = [
        i
        for i in range(len(table))
        if _in_universe(universe, index, symbols[i], _to_date(stamps[i], tz))  # type: ignore[arg-type]
    ]
    if len(keep) == len(table):
        return table
    return take_rows(table, keep)


def compute_features(
    data: MarketData,
    specs: Sequence[FeatureSpec | str | Mapping[str, Any]],
    *,
    horizons: Sequence[int] = (1, 5, 21),
    dropna: bool = False,
    universe: Universe | None = None,
    index: str | None = None,
    tz: tzinfo = UTC,
    fundamentals: FundamentalStore | None = None,
    fundamental_fields: Sequence[str] = (),
) -> Table:
    """Long panel ``symbol, ts, <features...>, fwd_ret_<h>..., label_end_<h>...`` (rows by symbol
    then time).

    See the module docstring for the leakage contract.  With ``dropna=True`` every row that has
    a ``None`` in any feature *or* label column is dropped (use it for model training, not for
    scoring the latest bar, whose labels are necessarily missing).

    ``universe`` keeps only rows whose symbol is listed on the row's date in ``tz`` (or, with
    ``index``, a member of that index then) and keeps the labels inside one security (a
    ``delist_value`` becomes the last labels' payoff); data symbols the universe does not know
    raise.
    ``fundamentals`` + ``fundamental_fields`` add one float column per field holding the value
    announced at or before each row's ``ts`` (``None`` before the first announcement).
    """
    _check_universe(universe, index)
    if bool(fundamental_fields) != (fundamentals is not None):
        raise ValueError("fundamentals and fundamental_fields must be given together")
    fund_fields = tuple(fundamental_fields)
    if len(set(fund_fields)) != len(fund_fields) or isinstance(fundamental_fields, str):
        raise ValueError("fundamental_fields must be a sequence of distinct field names")
    if fundamentals is not None and not isinstance(fundamentals, FundamentalStore):
        raise TypeError("fundamentals must be a FundamentalStore")
    parsed = [FeatureSpec.parse(s) for s in specs]
    if not parsed:
        raise ValueError("at least one feature spec is required")
    horizons = _check_horizons(horizons)
    columns = [c for spec in parsed for c in spec.columns]
    labels = [f"fwd_ret_{h}" for h in horizons]
    label_ends = [f"label_end_{h}" for h in horizons]
    all_columns = [*columns, *fund_fields]
    reserved = {"symbol", "ts", *labels, *label_ends}
    if len(set(all_columns)) != len(all_columns) or set(all_columns) & reserved:
        raise ValueError(f"feature column names must be unique, got {all_columns}")
    if universe is not None and index is None:
        unknown = sorted(set(data.symbols) - set(universe.symbols))
        if unknown:
            raise ValueError(f"data symbols unknown to the universe: {', '.join(unknown)}")

    out: dict[str, list[object]] = {
        k: [] for k in ("symbol", "ts", *all_columns, *labels, *label_ends)
    }
    for symbol in data.symbols:
        ts_ns, closes = data.series(symbol, "close")
        n = len(ts_ns)
        src: dict[str, list[float]] = {"close": [float(c) for c in closes]}

        def source(name: str, symbol: str = symbol, src: dict[str, list[float]] = src) -> Any:
            if name not in src:
                if name == "ret":
                    src[name] = ind.returns(src["close"])  # type: ignore[assignment]
                elif name == "signed_volume":
                    src[name] = _micro.signed_volume(src["close"], source("volume"))
                elif name == "dollar_volume":
                    vol = source("volume")
                    src[name] = [c * v for c, v in zip(src["close"], vol, strict=True)]
                else:
                    src[name] = [float(v) for v in data.series(symbol, name)[1]]
            return src[name]

        series: dict[str, Sequence[object]] = {}
        for spec in parsed:
            if spec.function == PERCENTILE_RANK:
                inner, window = _percentile_parts(spec.params)
                func, sources, _ = _feature(inner.function)
                base = func(*(source(s) for s in sources), **inner.params)
                series[spec.name] = rolling_percentile_rank(base, window)
                continue
            func, sources, suffixes = _feature(spec.function)
            result = func(*(source(s) for s in sources), **spec.params)
            if suffixes:
                series.update(zip(spec.columns, result, strict=True))
            else:
                series[spec.name] = result
        closes_f = src["close"]
        days: list[date] = []
        spells: _Spells | None = None
        if universe is not None:
            days = [_to_date(from_ns(t), tz) for t in ts_ns]
            spells = _spells(universe, symbol, days, data.timeline, tz)
        for h in horizons:
            if spells is not None:
                series[f"fwd_ret_{h}"], series[f"label_end_{h}"] = _spell_labels(
                    spells, closes_f, ts_ns, h
                )
                continue
            series[f"fwd_ret_{h}"] = [
                closes_f[i + h] / closes_f[i] - 1.0 if i + h < n else None for i in range(n)
            ]
            series[f"label_end_{h}"] = [
                from_ns(ts_ns[i + h]) if i + h < n else None for i in range(n)
            ]

        if fundamentals is not None:
            stamps = [from_ns(t) for t in ts_ns]
            for fund in fund_fields:
                series[fund] = [
                    None if r is None else float(r.value)
                    for r in fundamentals.asof_many(symbol, fund, stamps)
                ]

        keep = range(n)
        if universe is not None:
            keep = [i for i in keep if _in_universe(universe, index, symbol, days[i])]
        if dropna:
            keep = [i for i in keep if all(series[c][i] is not None for c in series)]
        out["symbol"].extend([symbol] * len(keep))
        out["ts"].extend(from_ns(ts_ns[i]) for i in keep)
        for key, values in series.items():
            out[key].extend(values[i] for i in keep)
    return Table(out, name="features")


# --------------------------------------------------------------------------- transforms


def _column(table: Table, column: str) -> tuple[object, ...]:
    if column not in table:
        raise ValueError(f"unknown column {column!r}; columns: {', '.join(table.columns)}")
    return table[column]


def _groups(table: Table, by: str | None) -> dict[object, list[int]]:
    keys = _column(table, by) if by else [None] * len(table)
    groups: dict[object, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    return groups


def _finite_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks with ties sharing their mean rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def cross_sectional_rank(
    table: Table,
    column: str,
    *,
    by: str = "ts",
    output: str | None = None,
    universe: Universe | None = None,
    index: str | None = None,
    tz: tzinfo = UTC,
) -> Table:
    """Add ``<column>_rank``: percentile rank in ``(0, 1]`` within each ``by`` group (per date).

    Ties share their mean rank; ``None``/non-finite entries stay ``None`` and do not count.
    With ``universe`` (and ``index``) only that date's listed symbols (index members) are kept
    and ranked; the others' rows are dropped (see :func:`restrict_to_universe`).
    """
    table = restrict_to_universe(table, universe, index=index, tz=tz)
    values = _column(table, column)
    output = output or f"{column}_rank"
    if output in table:
        raise ValueError(f"column {output!r} already exists")
    ranked: list[float | None] = [None] * len(table)
    for rows in _groups(table, by).values():
        idx = [i for i in rows if _finite_number(values[i])]
        ranks = average_ranks([values[i] for i in idx])  # type: ignore[misc]
        for i, r in zip(idx, ranks, strict=True):
            ranked[i] = r / len(idx)
    return Table({**table.to_dict(), output: ranked}, name=table.name)


def winsorize(
    table: Table,
    column: str,
    lower: float = 0.01,
    upper: float = 0.99,
    *,
    by: str | None = None,
    universe: Universe | None = None,
    index: str | None = None,
    tz: tzinfo = UTC,
) -> Table:
    """Clip ``column`` to its ``lower``/``upper`` quantiles (pooled, or per ``by`` group).

    The default ``by=None`` pools **every row of the table over all time**: the thresholds come
    from the whole sample, so run it on the training rows only (split first) or the test period
    leaks into the clip levels.  For cross-sectional use pass ``by="ts"``: each date is clipped
    by its own quantiles and no other date has any influence.

    With ``universe`` (and ``index``) the quantiles come from, and the result holds, only rows
    whose symbol is listed (an index member) on the row's date.
    """
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError("require 0 <= lower < upper <= 1")
    table = restrict_to_universe(table, universe, index=index, tz=tz)
    values = _column(table, column)
    clipped = list(values)
    for rows in _groups(table, by).values():
        idx = [i for i in rows if _finite_number(values[i])]
        if not idx:
            continue
        ordered = sorted(values[i] for i in idx)  # type: ignore[type-var]
        lo, hi = _quantile(ordered, lower), _quantile(ordered, upper)
        for i in idx:
            clipped[i] = min(max(values[i], lo), hi)  # type: ignore[type-var]
    return Table({**table.to_dict(), column: clipped}, name=table.name)


def take_rows(table: Table, rows: Sequence[int]) -> Table:
    """New table holding the given row indices, in order."""
    return Table({c: [table[c][i] for i in rows] for c in table.columns}, name=table.name)


def _label_horizons(table: Table) -> list[int]:
    """The ``h`` of every ``fwd_ret_<h>`` column of the table, in column order."""
    found = (_FWD_RET.fullmatch(c) for c in table.columns)
    return [int(m.group(1)) for m in found if m]


def _symbol_gap(symbols: Sequence[object], ordinals: Sequence[int]) -> tuple[object, int] | None:
    """First symbol (in row order) without a row at some timeline ordinal strictly between its
    first and last rows, with the earliest such ordinal; ``None`` when no symbol has a gap.

    ``ordinals`` index the table's sorted distinct timestamps.  On a table without such a gap,
    ``h`` timestamps after a row are ``h`` rows of its own symbol later.
    """
    held: dict[object, set[int]] = {}
    for symbol, ordinal in zip(symbols, ordinals, strict=True):
        held.setdefault(symbol, set()).add(ordinal)
    for symbol, seen in held.items():
        lo, hi = min(seen), max(seen)
        if hi - lo + 1 != len(seen):
            return symbol, next(k for k in range(lo, hi + 1) if k not in seen)
    return None


def train_test_split_time(
    table: Table, *, test_size: float | int, gap: int | None = None, ts_col: str = "ts"
) -> tuple[Table, Table]:
    """Chronological split with an embargo; never shuffles.

    Distinct timestamps are sorted; the last ``test_size`` of them form the test set (a float
    in ``(0, 1)`` is a fraction of the timestamps, an int is a count), the ``gap`` timestamps
    before them are discarded, and everything earlier is train.

    ``gap=None`` (the default) discards as many timestamps as the largest ``fwd_ret_<h>``
    horizon in the table (``0`` when there is no label column).  ``h`` counts bars of each
    symbol's own series, so the label of a symbol that misses timestamps other symbols have (a
    halted or suspended symbol) reaches further than ``h`` timestamps.  Whenever ``gap`` is at
    least the largest horizon, a training row is therefore also dropped when, for some
    ``fwd_ret_<h>`` with a ``label_end_<h>`` column, its label is known and its
    ``label_end_<h>`` is missing or not before the first test timestamp: no training label
    reaches into the test period.  If such a symbol exists and a label has no ``label_end_<h>``
    column, a generic ``label_end`` column stands in for it; without one, the default ``gap``
    raises ``ValueError`` and an explicit one emits a ``UserWarning``.  An explicit ``gap``
    below the largest horizon leaks and emits a ``UserWarning``; pass it only when you purge by
    ``label_end`` instead (see :mod:`vietquant.ml.cv`).
    """
    stamps = sorted({t for t in _column(table, ts_col) if t is not None})  # type: ignore[type-var]
    n = len(stamps)
    horizons = _label_horizons(table)
    horizon = max(horizons, default=0)
    explicit = gap is not None
    if gap is None:
        gap = horizon
    elif isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ValueError("gap must be a non-negative integer")
    elif gap < horizon:
        warnings.warn(
            f"gap={gap} is below the largest label horizon ({horizon} bars): training labels "
            "overlap the test period; use gap=None or purge by label_end",
            UserWarning,
            stacklevel=2,
        )
    if isinstance(test_size, bool):
        raise ValueError("test_size must be a fraction in (0, 1) or a positive int")
    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError("a float test_size must be in (0, 1)")
        n_test = max(1, round(n * test_size))
    elif isinstance(test_size, int) and test_size >= 1:
        n_test = test_size
    else:
        raise ValueError("test_size must be a fraction in (0, 1) or a positive int")
    n_train = n - n_test - gap
    if n_train < 1:
        raise ValueError(
            f"{n} timestamps cannot hold test_size={test_size}, gap={gap} and a training set"
        )
    train_end, test_start = stamps[n_train - 1], stamps[n - n_test]
    ts = table[ts_col]
    train = [i for i, t in enumerate(ts) if t is not None and t <= train_end]
    test = [i for i, t in enumerate(ts) if t is not None and t >= test_start]
    if horizons and gap >= horizon:
        train = _purge_label_ends(table, train, horizons, stamps, test_start, ts_col, explicit)
    return take_rows(table, train), take_rows(table, test)


def _purge_label_ends(
    table: Table,
    train: list[int],
    horizons: Sequence[int],
    stamps: Sequence[Any],
    test_start: Any,
    ts_col: str,
    explicit: bool,
) -> list[int]:
    """``train`` without the rows whose known label ends at or after ``test_start``.

    A label is paired with its ``label_end_<h>``; on a table with a symbol gap, a label without
    one is paired with a generic ``label_end`` column, and without that the split is refused.
    """
    pairs = [
        (table[f"fwd_ret_{h}"], table[f"label_end_{h}"])
        for h in horizons
        if f"label_end_{h}" in table
    ]
    unpaired = [h for h in horizons if f"label_end_{h}" not in table]
    if unpaired and "symbol" in table:
        ts = table[ts_col]
        ordinal = {t: k for k, t in enumerate(stamps)}
        rows = [i for i, t in enumerate(ts) if t is not None]
        found = _symbol_gap([table["symbol"][i] for i in rows], [ordinal[ts[i]] for i in rows])
        if found is not None and _GENERIC_LABEL_END in table:
            pairs.extend((table[f"fwd_ret_{h}"], table[_GENERIC_LABEL_END]) for h in unpaired)
        elif found is not None:
            message = (
                f"symbol {found[0]!r} has no row at {stamps[found[1]]} between its first and "
                "last rows, so its labels reach further than the gap; keep the label_end_<h> "
                "column of every fwd_ret_<h> label (compute_features adds them) or a "
                "label_end column"
            )
            if not explicit:
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=3)
    if not pairs:
        return train

    def before_test(end: object) -> bool:
        return isinstance(end, datetime) and end < test_start

    return [
        i
        for i in train
        if all(not _finite_number(lab[i]) or before_test(end[i]) for lab, end in pairs)
    ]
