"""Expression-based universe filters, evaluated point in time.

``screen(data, "$close * $volume > 5e9")`` marks, for every symbol and bar, whether the symbol
passes the filter *as known at that bar's close*: the expression is a causal feature of
:mod:`vietquant.features.expr` (it reads bars at or before ``ts``; cross-sectional operators
read the other symbols' values at the same ``ts``), so membership never uses the future.

* Liquidity floor in VND: ``"Mean($close * $volume, 20) > 5e9"``.
* Top-N by traded value: ``"CSRankDesc(Mean($close * $volume, 20)) <= 100"`` (``CSRankDesc`` ranks
  1 = largest; ``CSRank`` is the ascending percentile, so ``"CSRank(x) >= 0.9"`` is the top decile).
* Combine with ``&`` / ``|``: ``"($close > 10000) & (Mean($volume, 20) > 1e5)"``.

``universe=`` (a :class:`~vietquant.data.universe.Universe`, optionally with ``index=``) makes the
screen point-in-time with respect to listings: only symbols listed (or index members) on the
bar's date can pass, **and** they are the only ones cross-sectional ranks see, so
``CSRankDesc(...) <= 100`` means "top 100 among the names then eligible".

``lag=1`` shifts membership by one bar of the symbol, so a decision at bar ``i`` uses the screen
computed at bar ``i - 1``; use it when the screen is evaluated on the same close you trade at.

Limits: a missing value (NaN) fails a screen; an unknown symbol in ``universe`` raises; the
membership of a symbol with no bar at a timestamp is read from its latest earlier bar by
:meth:`ScreenResult.members` (``asof=True``), not rolled forward past a delisting.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Any

from vietquant.core.domain import from_ns, to_ns
from vietquant.data.universe import Universe
from vietquant.features.expr import EvalContext, Expr, compile_expr
from vietquant.tables import Table

__all__ = ["ScreenResult", "screen"]


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """Per symbol and bar: did the symbol pass the screen?"""

    expression: str
    symbols: tuple[str, ...]
    ts_ns: tuple[tuple[int, ...], ...]
    member: tuple[tuple[bool, ...], ...]

    def is_member(self, symbol: str, ts: datetime | int) -> bool:
        """Membership of ``symbol`` at the latest bar at or before ``ts`` (False before its
        first bar)."""
        i = self.symbols.index(symbol)
        stamp = to_ns(ts) if isinstance(ts, datetime) else int(ts)
        j = bisect_right(self.ts_ns[i], stamp)
        return bool(j and self.member[i][j - 1])

    def members(self, ts: datetime | int, *, asof: bool = True) -> tuple[str, ...]:
        """Symbols passing at ``ts``: with ``asof`` the latest bar at or before ``ts`` counts,
        otherwise only a bar closing exactly at ``ts``."""
        stamp = to_ns(ts) if isinstance(ts, datetime) else int(ts)
        out = []
        for s, stamps, flags in zip(self.symbols, self.ts_ns, self.member, strict=True):
            j = bisect_right(stamps, stamp)
            if j and flags[j - 1] and (asof or stamps[j - 1] == stamp):
                out.append(s)
        return tuple(out)

    def eligible(self) -> dict[str, list[bool]]:
        """``{symbol: [bool per bar]}``: pass as ``eligible=`` to restrict cross-sectional
        operators of a later expression to the screened names."""
        return {s: list(f) for s, f in zip(self.symbols, self.member, strict=True)}

    def to_table(self) -> Table:
        sym: list[object] = []
        ts: list[object] = []
        flag: list[object] = []
        for s, stamps, flags in zip(self.symbols, self.ts_ns, self.member, strict=True):
            sym.extend([s] * len(stamps))
            ts.extend(from_ns(t) for t in stamps)
            flag.extend(flags)
        return Table({"symbol": sym, "ts": ts, "member": flag}, name="screen")

    def filter(self, table: Table) -> Table:
        """Rows of a ``symbol, ts`` table (a feature panel) whose symbol passes at that ``ts``."""
        for need in ("symbol", "ts"):
            if need not in table:
                raise ValueError(f"table is missing column {need!r}")
        lookup = {
            (s, t): f
            for s, stamps, flags in zip(self.symbols, self.ts_ns, self.member, strict=True)
            for t, f in zip(stamps, flags, strict=True)
        }
        keep = [
            i
            for i, (s, t) in enumerate(zip(table["symbol"], table["ts"], strict=True))
            if lookup.get((s, to_ns(t)), False)  # type: ignore[arg-type]
        ]
        return Table({c: [table[c][i] for i in keep] for c in table.columns}, name=table.name)

    def counts(self) -> dict[int, int]:
        """Number of passing symbols per timestamp (ns) among bars closing exactly then."""
        out: dict[int, int] = {}
        for stamps, flags in zip(self.ts_ns, self.member, strict=True):
            for t, f in zip(stamps, flags, strict=True):
                out[t] = out.get(t, 0) + int(f)
        return dict(sorted(out.items()))


def _eligible(
    data: Any, symbols: Sequence[str], universe: Universe, index: str | None, tz: tzinfo
) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = {}
    for s in symbols:
        if not universe.knows(s):
            raise ValueError(f"data symbol {s!r} is unknown to the universe")
        stamps = data.series(s, "close")[0]
        days = [from_ns(t).astimezone(tz).date() for t in stamps]
        if index is None:
            out[s] = [universe.is_listed(s, d) for d in days]
        else:
            out[s] = [universe.was_member(index, s, d) for d in days]
    return out


def screen(
    data: Any,
    expression: Expr | str,
    *,
    symbols: Sequence[str] | None = None,
    universe: Universe | None = None,
    index: str | None = None,
    tz: tzinfo = UTC,
    lag: int = 0,
    vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
    factor: Mapping[str, Mapping[int, Any]] | None = None,
    groups: Mapping[str, Mapping[str, str]] | None = None,
    engine: str = "auto",
) -> ScreenResult:
    """Evaluate a boolean-valued expression on every bar; see the module docstring.

    ``expression`` is a feature expression (a label is rejected: it reads the future); the
    value is "true" when it is finite and nonzero.  ``data`` is ``MarketData`` (a ``Table`` input
    cannot be combined with ``universe``).
    """
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
        raise ValueError("lag must be an integer >= 0")
    if index is not None and universe is None:
        raise ValueError("index requires universe")
    expr = compile_expr(expression) if isinstance(expression, str) else expression
    if expr.is_label or expr.lookahead:
        raise ValueError("a screen must not read the future; labels are not allowed")
    names = (
        tuple(data.symbols if symbols is None else symbols) if not isinstance(data, Table) else None
    )
    eligible = None
    if universe is not None:
        if names is None:
            raise ValueError("universe filtering needs MarketData input")
        eligible = _eligible(data, names, universe, index, tz)
    ctx = EvalContext(
        data, symbols, vwap=vwap, factor=factor, groups=groups, eligible=eligible, engine=engine
    )
    values = ctx.values(expr)
    member: list[tuple[bool, ...]] = []
    for i, vals in enumerate(values):
        flags = [math.isfinite(v) and v != 0.0 for v in vals]
        if lag:
            flags = [False] * min(lag, len(flags)) + flags[: max(len(flags) - lag, 0)]
        if eligible is not None:  # listing status is read at the decision bar, not lagged
            flags = [f and e for f, e in zip(flags, eligible[ctx.symbols[i]], strict=True)]
        member.append(tuple(flags))
    return ScreenResult(
        expr.text,
        ctx.symbols,
        tuple(tuple(t) for t in ctx.ts_ns),
        tuple(member),
    )
