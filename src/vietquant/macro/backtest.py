"""Macro data inside backtests: a point-in-time feed for ``Context.macro`` and a gating strategy.

``MacroFeed`` answers ``value(name, ts_ns)`` with the value of a stored series that was public at
``ts_ns`` (``macro.panel.align`` does the replay, so a revision published after a bar never
reaches back to it).  ``BacktestConfig.macro`` takes any object with ``value`` and ``names``;
the engine does not import this package.  Lookups served by ``estimated`` rows (a publication
lag guessed by the store, see ``docs/macro.md``) are counted so a report can say how much of a
result rests on them; ``strict=True`` ignores those rows altogether.

``MacroFilterStrategy`` (lab name ``macro_filter``) runs an inner strategy only while a macro
condition holds, the same way :class:`~vietquant.regimes.RegimeGatedStrategy` does for regimes.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.backtest.strategy import Context, Strategy, build_strategy
from vietquant.core.domain import from_ns
from vietquant.macro.model import MacroError
from vietquant.macro.panel import TRANSFORMS, aligned_table
from vietquant.macro.store import MacroStore
from vietquant.regimes.gating import RegimeGatedStrategy

__all__ = [
    "CONDITION_OPS",
    "MacroFeed",
    "MacroFilterStrategy",
    "aligned_floats",
    "parse_condition",
]

_SPEC_KEYS = {"name", "series", "transform", "strict"}


def aligned_floats(
    store: MacroStore,
    series: str,
    instants: Sequence[Any],
    *,
    transform: str = "level",
    strict: bool = False,
) -> list[tuple[float | None, str | None]]:
    """``(value, pit)`` of ``series`` visible at each instant (aware datetimes), ``None`` when
    nothing was.  ``pit`` is ``"estimated"`` when an estimated row was used."""
    if not instants:
        return []
    table = aligned_table(
        store, [{"name": "v", "series": series, "transform": transform}], instants, strict=strict
    )
    values, pits = table["v"], table["v_pit"]
    return [(None if v is None else float(v), p) for v, p in zip(values, pits, strict=True)]


class MacroFeed:
    """Point-in-time macro values by name, for ``BacktestConfig.macro``.

    ``specs`` is a list of ``{"name", "series", "transform"="level", "strict"=<feed strict>}``;
    ``series`` is ``"provider:code"`` in ``store``.  Values are floats.  Lookups are cached by
    timestamp; :meth:`prepare` fills the cache for a whole timeline in one replay, which is what
    the lab does.  :meth:`coverage` reports how many lookups hit missing or ``estimated`` rows.
    """

    def __init__(
        self, store: MacroStore, specs: Sequence[Mapping[str, Any]], *, strict: bool = False
    ) -> None:
        if not isinstance(strict, bool):
            raise MacroError("strict must be a boolean")
        if isinstance(specs, (str, bytes)) or not specs:
            raise MacroError("specs must be a non-empty list of mappings")
        self._store = store
        self._specs: dict[str, tuple[str, str, bool]] = {}
        for spec in specs:
            if not isinstance(spec, Mapping) or not {"name", "series"} <= spec.keys():
                raise MacroError("each macro spec needs 'name' and 'series'")
            unknown = set(spec) - _SPEC_KEYS
            if unknown:
                raise MacroError(f"unknown macro spec keys {sorted(unknown)}")
            name, series = spec["name"], spec["series"]
            if not isinstance(name, str) or not name or name in self._specs:
                raise MacroError(f"macro spec name {name!r} is empty or duplicated")
            transform = spec.get("transform", "level")
            if transform not in TRANSFORMS:
                raise MacroError(f"transform must be one of {TRANSFORMS}, not {transform!r}")
            spec_strict = spec.get("strict", strict)
            if not isinstance(spec_strict, bool):
                raise MacroError(f"macro spec {name!r}: strict must be a boolean")
            store.meta(series)  # unknown series fail here, not mid-run
            self._specs[name] = (series, transform, spec_strict)
        self._cache: dict[tuple[str, int], tuple[float | None, str | None]] = {}
        self._counts: dict[str, list[int]] = {name: [0, 0, 0] for name in self._specs}

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def prepare(self, ts_ns: Sequence[int]) -> None:
        """Fill the cache for every timestamp in one replay per series."""
        for name in self._specs:
            self._fill(name, [t for t in dict.fromkeys(ts_ns) if (name, t) not in self._cache])

    def value(self, name: str, ts_ns: int) -> float | None:
        """The value of ``name`` visible at ``ts_ns`` (``None`` if nothing was published)."""
        if name not in self._specs:
            raise KeyError(f"unknown macro series {name!r}; available: {list(self._specs)}")
        key = (name, ts_ns)
        if key not in self._cache:
            self._fill(name, [ts_ns])
        value, pit = self._cache[key]
        counts = self._counts[name]
        counts[0] += 1
        if value is None:
            counts[1] += 1
        elif pit == "estimated":
            counts[2] += 1
        return value

    def _fill(self, name: str, stamps: list[int]) -> None:
        series, transform, strict = self._specs[name]
        found = aligned_floats(
            self._store, series, [from_ns(t) for t in stamps], transform=transform, strict=strict
        )
        for t, item in zip(stamps, found, strict=True):
            self._cache[(name, t)] = item

    def reset_coverage(self) -> None:
        """Zero the lookup counters (the cache stays)."""
        for counts in self._counts.values():
            counts[:] = [0, 0, 0]

    def coverage(self) -> dict[str, dict[str, Any]]:
        """Per name: ``lookups``, ``missing`` (nothing visible), ``estimated`` (served by an
        ``estimated`` row), ``estimated_share`` (of the lookups that had a value), plus the
        spec's ``series``, ``transform`` and ``strict``."""
        out: dict[str, dict[str, Any]] = {}
        for name, (series, transform, strict) in self._specs.items():
            lookups, missing, estimated = self._counts[name]
            have = lookups - missing
            out[name] = {
                "series": series,
                "transform": transform,
                "strict": strict,
                "lookups": lookups,
                "missing": missing,
                "estimated": estimated,
                "estimated_share": estimated / have if have else 0.0,
            }
        return out


CONDITION_OPS = ("<", "<=", ">", ">=", "rising", "falling")


def parse_condition(value: object) -> dict[str, Any]:
    """Validate ``{"name", "op", "value"?, "lookback_periods"?}`` and return a plain dict."""
    if not isinstance(value, Mapping):
        raise ValueError("condition must be an object")
    unknown = set(value) - {"name", "op", "value", "lookback_periods"}
    if unknown:
        raise ValueError(f"unknown condition keys {sorted(unknown)}")
    name, op = value.get("name"), value.get("op")
    if not isinstance(name, str) or not name:
        raise ValueError("condition.name must be a non-empty string")
    if op not in CONDITION_OPS:
        raise ValueError(f"condition.op must be one of {list(CONDITION_OPS)}")
    out: dict[str, Any] = {"name": name, "op": op}
    if op in ("rising", "falling"):
        if "value" in value:
            raise ValueError(f"condition.value does not apply to {op!r}")
        lookback = value.get("lookback_periods", 1)
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
            raise ValueError("condition.lookback_periods must be an integer >= 1")
        out["lookback_periods"] = lookback
    else:
        if "lookback_periods" in value:
            raise ValueError("condition.lookback_periods applies only to rising / falling")
        threshold = value.get("value")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, int | float)
            or not math.isfinite(threshold)
        ):
            raise ValueError(f"condition.value must be a finite number for {op!r}")
        out["value"] = float(threshold)
    return out


class MacroFilterStrategy(RegimeGatedStrategy):
    """Trade ``inner`` only while a macro condition holds (lab name ``macro_filter``).

    ``inner`` is a strategy or ``{"name", "params"}``.  ``condition`` is
    ``{"name": <MacroFeed name>, "op": "<" | "<=" | ">" | ">=" | "rising" | "falling",
    "value": x, "lookback_periods": n}``: the comparison ops test the macro value visible at
    the bar's close against ``value``; ``rising`` / ``falling`` test it against the value visible
    ``lookback_periods`` *bars* earlier (default 1; with monthly data on daily bars pick the
    number of bars that spans the macro periods you care about).  A missing value, or too few
    bars for the lookback, means the condition does not hold.

    ``when_off="flat"`` (default) closes the inner positions while the condition is false and
    blocks new ones; ``"hold"`` keeps the positions as they are and blocks the inner strategy's
    changes (its intent is remembered and applied when the condition holds again).  Orders go out
    at the bar close and execute on the next bar, so the macro value never reaches back in time.
    Needs ``BacktestConfig.macro`` with the condition's name.
    """

    name = "macro_filter"

    def __init__(
        self,
        inner: Strategy | Mapping[str, object],
        condition: Mapping[str, object],
        *,
        when_off: str = "flat",
    ) -> None:
        if isinstance(inner, Mapping):
            if "name" not in inner:
                raise ValueError("inner spec needs a 'name'")
            inner = build_strategy(str(inner["name"]), dict(inner.get("params", {})))  # type: ignore[call-overload]
        if not isinstance(inner, Strategy):
            raise ValueError("inner must be a Strategy or a {'name', 'params'} mapping")
        if when_off not in ("flat", "hold"):
            raise ValueError("when_off must be 'flat' or 'hold'")
        cond = parse_condition(condition)
        Strategy.__init__(
            self,
            inner={"name": inner.name, "params": inner.params},
            condition=cond,
            when_off=when_off,
        )
        self.name = f"{inner.name}+macro"  # type: ignore[misc]
        self.inner = inner
        self.mode = "filter"
        self.when_off = when_off
        self.condition = cond
        self._shift = 1
        self._ts: list[int] = []
        self._labels: list[str | None] = []
        self._allow = frozenset()
        self._sizes: dict[str, float] = {}
        self.scale = 0.0
        self.regime: str | None = None
        self.intent = {}
        self.touched = set()
        self.pre_touched = set()
        self._sent = {}
        self._last_scale = None
        self._reset_macro()

    def _reset_macro(self) -> None:
        self._history: deque[float | None] = deque(
            maxlen=self.condition.get("lookback_periods", 0) + 1
        )
        self._last_ts: int | None = None
        self._state: str = "off"
        self._by_ts: dict[int, str] = {}
        self.transitions: list[tuple[int, str]] = []

    def on_start(self, ctx: Context) -> None:
        self._reset_macro()
        super().on_start(ctx)

    def regime_at(self, ts_ns: int) -> str | None:
        """``"on"`` / ``"off"`` for a bar this run has seen, else ``None``."""
        return self._by_ts.get(ts_ns)

    def _set_regime(self, ctx: Context) -> None:
        if ctx.ts_ns != self._last_ts:
            self._last_ts = ctx.ts_ns
            self._state = "on" if self._holds(ctx) else "off"
            self._by_ts[ctx.ts_ns] = self._state
            if not self.transitions or self.transitions[-1][1] != self._state:
                self.transitions.append((ctx.ts_ns, self._state))
        self.regime = self._state
        self.scale = 1.0 if self._state == "on" else 0.0

    def _holds(self, ctx: Context) -> bool:
        cond = self.condition
        now = ctx.macro(cond["name"])
        op = cond["op"]
        if op in ("rising", "falling"):
            self._history.append(now)
            if len(self._history) < self._history.maxlen:  # type: ignore[operator]
                return False
            then = self._history[0]
            if now is None or then is None:
                return False
            return now > then if op == "rising" else now < then
        if now is None:
            return False
        limit = cond["value"]
        return {"<": now < limit, "<=": now <= limit, ">": now > limit, ">=": now >= limit}[op]

    def _send(self, ctx: Context, symbol: str) -> None:
        if self.when_off == "hold" and self.scale == 0.0:
            return  # keep what is held; the remembered intent is sent when the condition holds
        super()._send(ctx, symbol)
