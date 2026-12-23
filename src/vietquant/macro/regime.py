"""Growth / inflation quadrants from two macro series, point in time.

The four-way split of the macro environment by the direction of growth and of inflation follows
Hedgeye's GIP model ("Quads"; Hedgeye Risk Management, https://app.hedgeye.com/education and
https://app.hedgeye.com/insights/81549-risk-report-a-quad-4-investing-playbook, read
2026-11-27), which defines them on the rate of change of growth and inflation: Quad 1 growth
accelerating / inflation slowing, Quad 2 both accelerating, Quad 3 growth slowing / inflation
accelerating, Quad 4 both slowing.  The cell names below are this module's own, chosen to match
common usage for those four cells; Hedgeye itself calls the cells Quad 1 to Quad 4:

=============  ==========  ============  ========  =============================
label          growth      inflation     Hedgeye   reading
=============  ==========  ============  ========  =============================
goldilocks     rising      falling       Quad 1    expansion, no price pressure
reflation      rising      rising        Quad 2    expansion with price pressure
stagflation    falling     rising        Quad 3    slowdown with price pressure
deflation      falling     falling       Quad 4    slowdown, no price pressure
=============  ==========  ============  ========  =============================

Do not confuse these names with Merrill Lynch's *Investment Clock* (Greetham and Hartnett,
2004), which uses the same growth / inflation grid, measured against trend, with other labels:
Reflation (growth sluggish, inflation low, i.e. **growth down and inflation down**), Recovery
(growth up, inflation low), Overheat (both high) and Stagflation (growth slowing, inflation
high).  Here "reflation" is growth up and inflation up, the Clock's Overheat; the Clock's
Reflation is this module's "deflation".  The Clock's phases were checked against a secondary
summary (https://macro-ops.com/the-investment-clock, read 2026-11-27); the 2004 report itself
was not read.  [unverified] Bridgewater's All Weather grid is a similar four-environment
framing but was not checked and is not used for the naming.

"Rising / falling" needs a reference, and a level has none, so each series is compared with its
own past: ``method="median"`` against the median of the previous ``window`` values, or
``method="change"`` against the value ``window`` instants ago.  Ties give no label.  Values
come from :func:`vietquant.macro.panel.align`, which uses only what was published at each
instant, including for revisions; ``strict=True`` also ignores ``estimated`` rows.

The unit of ``window`` is the *instant*: pass one instant per observation period (month ends
for monthly data), otherwise a daily grid repeats each value and the "median of 12" is twelve
days of one month.  Labels are strings in the shape :func:`vietquant.regimes.regime_performance`
takes (``None`` where unknown), so the regimes package needs no macro import.
"""

from __future__ import annotations

import statistics
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from vietquant.core.domain import from_ns
from vietquant.macro.model import MacroError
from vietquant.macro.panel import align
from vietquant.macro.store import MacroStore
from vietquant.tables import Table

__all__ = ["METHODS", "QUADRANTS", "QuadrantRegimes", "macro_quadrants", "quadrant_labels"]

QUADRANTS = ("goldilocks", "reflation", "stagflation", "deflation")
METHODS = ("median", "change")

_CELL = {
    (True, False): "goldilocks",
    (True, True): "reflation",
    (False, True): "stagflation",
    (False, False): "deflation",
}


def _directions(
    values: Sequence[float | None], method: str, window: int, min_periods: int
) -> list[bool | None]:
    """``True`` rising, ``False`` falling, ``None`` unknown or tied, per instant."""
    out: list[bool | None] = []
    for i, now in enumerate(values):
        if now is None or i < window:
            out.append(None)
            continue
        if method == "change":
            then = values[i - window]
            ref = then
        else:
            past = [v for v in values[i - window : i] if v is not None]
            ref = statistics.median(past) if len(past) >= min_periods else None
        if ref is None or now == ref:
            out.append(None)
        else:
            out.append(now > ref)
    return out


def quadrant_labels(
    growth: Sequence[float | None],
    inflation: Sequence[float | None],
    *,
    method: str = "median",
    window: int = 12,
    min_periods: int | None = None,
) -> list[str | None]:
    """Quadrant label per position from two aligned value lists (pure, causal: position ``i``
    uses positions ``<= i`` only).  ``min_periods`` (default ``window``) is how many non-missing
    past values the median needs."""
    if len(growth) != len(inflation):
        raise ValueError("growth and inflation must have equal length")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be an integer >= 1")
    need = window if min_periods is None else min_periods
    if isinstance(need, bool) or not isinstance(need, int) or not 1 <= need <= window:
        raise ValueError("min_periods must be an integer in [1, window]")
    g = _directions(growth, method, window, need)
    p = _directions(inflation, method, window, need)
    return [None if a is None or b is None else _CELL[(a, b)] for a, b in zip(g, p, strict=True)]


@dataclass(frozen=True, slots=True)
class QuadrantRegimes:
    """Quadrant labels at ascending decision instants."""

    instants: tuple[datetime, ...]
    labels: tuple[str | None, ...]
    growth: tuple[float | None, ...]
    inflation: tuple[float | None, ...]
    method: str
    window: int

    def at(self, instant: datetime) -> str | None:
        """Label of the latest instant at or before ``instant`` (``None`` before the first)."""
        i = bisect_right(self.instants, instant.astimezone(UTC)) - 1
        return self.labels[i] if i >= 0 else None

    def labels_for(self, ts_ns: Sequence[int]) -> list[str | None]:
        """Labels for engine timestamps (UTC nanoseconds): each takes the label of the latest
        instant at or before it, so the result is usable as a regime label list as is."""
        return [self.at(from_ns(t)) for t in ts_ns]

    def table(self) -> Table:
        """``instant, growth, inflation, regime`` as a :class:`~vietquant.tables.Table`."""
        return Table(
            {
                "instant": list(self.instants),
                "growth": list(self.growth),
                "inflation": list(self.inflation),
                "regime": list(self.labels),
            },
            name="macro_quadrants",
        )

    def shares(self) -> dict[str, float]:
        """Share of labelled instants in each quadrant (empty when none is labelled)."""
        known = [x for x in self.labels if x is not None]
        return {q: known.count(q) / len(known) for q in QUADRANTS} if known else {}

    def performance(
        self,
        returns: Sequence[float | None],
        stamps_ns: Sequence[int],
        *,
        periods_per_year: int | None = None,
    ) -> Table:
        """Per-quadrant performance of period ``returns`` (``returns[k]`` spans ``stamps_ns[k]``
        to ``stamps_ns[k + 1]``, so ``len(stamps_ns) == len(returns) + 1``), through
        :func:`vietquant.regimes.regime_performance`.  Each return is attributed to the quadrant
        known at the start of its period.  ``periods_per_year=None`` infers the clock from
        ``stamps_ns`` (:func:`vietquant.analytics.resolve_periods_per_year`; daily stamps on
        every day of the week get 252 and a :class:`UserWarning`)."""
        from vietquant.analytics import resolve_periods_per_year, warn_annualization
        from vietquant.regimes import regime_performance

        if len(stamps_ns) != len(returns) + 1:
            raise ValueError("stamps_ns must have one more entry than returns")
        ppy = warn_annualization(resolve_periods_per_year(stamps_ns, periods_per_year))
        return regime_performance(returns, self.labels_for(stamps_ns[:-1]), periods_per_year=ppy)


def _series(spec: Mapping[str, Any], role: str) -> tuple[str, str]:
    if not isinstance(spec, Mapping) or "series" not in spec:
        raise MacroError(f"{role} needs {{'series': 'provider:code', 'transform': ...}}")
    unknown = set(spec) - {"series", "transform"}
    if unknown:
        raise MacroError(f"{role}: unknown keys {sorted(unknown)}")
    return spec["series"], spec.get("transform", "level")


def macro_quadrants(
    store: MacroStore,
    instants: Sequence[datetime],
    *,
    growth: Mapping[str, Any],
    inflation: Mapping[str, Any],
    method: str = "median",
    window: int = 12,
    min_periods: int | None = None,
    strict: bool = False,
) -> QuadrantRegimes:
    """Classify each instant (ascending, aware datetimes) from a growth and an inflation series.

    ``growth`` / ``inflation`` are ``{"series": "provider:code", "transform": "level"}`` (for
    example ``yoy`` of CPI, or ``level`` of a PMI).  See the module docstring for the method and
    the meaning of ``window``.
    """
    stamps = [m.astimezone(UTC) for m in instants]
    if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise MacroError("instants must be strictly ascending")
    g_id, g_tf = _series(growth, "growth")
    p_id, p_tf = _series(inflation, "inflation")
    g = [
        None if v is None else float(v)
        for v in align(store, g_id, stamps, transform=g_tf, strict=strict)
    ]
    p = [
        None if v is None else float(v)
        for v in align(store, p_id, stamps, transform=p_tf, strict=strict)
    ]
    try:
        labels = quadrant_labels(g, p, method=method, window=window, min_periods=min_periods)
    except ValueError as exc:
        raise MacroError(str(exc)) from None
    return QuadrantRegimes(tuple(stamps), tuple(labels), tuple(g), tuple(p), method, window)
