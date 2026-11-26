"""Single-factor evaluation: rank IC, quantile spreads and turnover.

Input is a long panel such as :func:`vietquant.features.compute_features` returns, with columns
``ts``, ``symbol``, the factor and one ``fwd_ret_<h>`` label per horizon.  Everything is computed
per date across symbols (cross-sectionally) and then aggregated over dates.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Any

from vietquant.data.universe import Universe
from vietquant.features.panel import (
    _check_horizons,
    _finite_number,
    average_ranks,
    restrict_to_universe,
)
from vietquant.tables import Table

_MIN_IC_NAMES = 3


@dataclass(frozen=True, slots=True)
class FactorReport:
    """Result of :func:`factor_report`.

    ``ic``: ``ts, horizon, ic``.  ``ic_summary``: ``horizon, mean_ic, std_ic, ic_ir, t_stat,
    hit_rate, n_dates``.  ``quantile_returns``: ``horizon, quantile, mean_return, count``
    (quantile 1 = lowest factor values).  ``turnover``: ``ts, quantile, turnover`` (share of
    the quantile's names that were not in it on the previous date).
    """

    factor: str
    ic: Table
    ic_summary: Table
    quantile_returns: Table
    turnover: Table
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form: the summary plus every table as columns (timestamps as ISO text)."""

        def plain(table: Table) -> dict[str, list[object]]:
            return {
                k: [v.isoformat() if isinstance(v, datetime) else v for v in col]
                for k, col in table.to_dict().items()
            }

        return {
            "factor": self.factor,
            "summary": self.summary,
            "ic": plain(self.ic),
            "ic_summary": plain(self.ic_summary),
            "quantile_returns": plain(self.quantile_returns),
            "turnover": plain(self.turnover),
        }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation (average ranks for ties); ``None`` if either side is constant."""
    if len(xs) != len(ys):
        raise ValueError("series must have equal length")
    return _pearson(average_ranks(xs), average_ranks(ys))


def _bucket(rank: float, n: int, quantiles: int) -> int:
    return min(quantiles, int((rank - 1.0) / n * quantiles) + 1)


def factor_report(
    table: Table,
    factor: str,
    *,
    horizons: Sequence[int] = (1, 5, 21),
    quantiles: int = 5,
    universe: Universe | None = None,
    index: str | None = None,
    tz: tzinfo = UTC,
) -> FactorReport:
    """Evaluate ``factor`` against the ``fwd_ret_<h>`` labels in ``table``.

    Dates with fewer than 3 usable names (or fewer than ``quantiles`` for the quantile tables)
    are skipped.  Quantile membership uses the factor's average rank, so tied values always land
    in the same bucket.  ``quantile_returns.mean_return`` averages the per-date bucket mean
    return; ``count`` is the number of observations behind it.

    With ``universe`` (and ``index``) only rows whose symbol is listed (an index member) on the
    row's date enter the ICs and quantile buckets; use it when the panel was built without one.
    """
    table = restrict_to_universe(table, universe, index=index, tz=tz)
    horizons = _check_horizons(horizons)
    if isinstance(quantiles, bool) or not isinstance(quantiles, int) or quantiles < 2:
        raise ValueError("quantiles must be an integer >= 2")
    needed = ["ts", "symbol", factor, *(f"fwd_ret_{h}" for h in horizons)]
    missing = [c for c in needed if c not in table]
    if missing:
        raise ValueError(f"table is missing column(s): {', '.join(missing)}")

    ts_col, sym_col, f_col = table["ts"], table["symbol"], table[factor]
    by_date: dict[Any, list[int]] = defaultdict(list)
    for i, t in enumerate(ts_col):
        if t is not None and _finite_number(f_col[i]):
            by_date[t].append(i)
    dates = sorted(by_date)

    ic_ts: list[object] = []
    ic_h: list[object] = []
    ic_val: list[object] = []
    sums: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # sum,dates,n
    for h in horizons:
        ret = table[f"fwd_ret_{h}"]
        for t in dates:
            rows = [i for i in by_date[t] if _finite_number(ret[i])]
            if len(rows) < _MIN_IC_NAMES:
                continue
            factor_values = [f_col[i] for i in rows]
            return_values = [ret[i] for i in rows]
            ic = spearman(factor_values, return_values)  # type: ignore[arg-type]
            if ic is not None:
                ic_ts.append(t)
                ic_h.append(h)
                ic_val.append(ic)
            if len(rows) >= quantiles:
                ranks = average_ranks(factor_values)  # type: ignore[arg-type]
                per_bucket: dict[int, list[float]] = defaultdict(list)
                for r, v in zip(ranks, return_values, strict=True):
                    per_bucket[_bucket(r, len(rows), quantiles)].append(v)  # type: ignore[arg-type]
                for q, vals in per_bucket.items():
                    acc = sums[(h, q)]
                    acc[0] += math.fsum(vals) / len(vals)
                    acc[1] += 1.0
                    acc[2] += len(vals)

    ic_table = Table({"ts": ic_ts, "horizon": ic_h, "ic": ic_val}, name="ic")
    summary_rows = [_ic_summary_row(h, ic_h, ic_val) for h in horizons]
    ic_summary = Table.from_rows(
        [r for r in summary_rows],
        ["horizon", "mean_ic", "std_ic", "ic_ir", "t_stat", "hit_rate", "n_dates"],
        name="ic_summary",
    )
    q_rows = [
        {
            "horizon": h,
            "quantile": q,
            "mean_return": sums[(h, q)][0] / sums[(h, q)][1] if (h, q) in sums else None,
            "count": int(sums[(h, q)][2]) if (h, q) in sums else 0,
        }
        for h in horizons
        for q in range(1, quantiles + 1)
    ]
    quantile_returns = Table.from_rows(
        q_rows, ["horizon", "quantile", "mean_return", "count"], name="quantile_returns"
    )
    turnover = _turnover(by_date, dates, sym_col, f_col, quantiles)

    return FactorReport(
        factor=factor,
        ic=ic_table,
        ic_summary=ic_summary,
        quantile_returns=quantile_returns,
        turnover=turnover,
        summary=_summary(factor, horizons, quantiles, dates, summary_rows, q_rows, turnover),
    )


def _ic_summary_row(h: int, ic_h: Sequence[object], ic_val: Sequence[object]) -> dict[str, Any]:
    ics = [v for hh, v in zip(ic_h, ic_val, strict=True) if hh == h]
    n = len(ics)
    row: dict[str, Any] = {
        "horizon": h,
        "mean_ic": None,
        "std_ic": None,
        "ic_ir": None,
        "t_stat": None,
        "hit_rate": None,
        "n_dates": n,
    }
    if n == 0:
        return row
    mean = math.fsum(ics) / n  # type: ignore[arg-type]
    row["mean_ic"] = mean
    row["hit_rate"] = sum(1 for v in ics if v > 0) / n  # type: ignore[operator]
    if n > 1:
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in ics) / (n - 1))  # type: ignore[operator]
        row["std_ic"] = std
        if std > 0.0:
            row["ic_ir"] = mean / std
            row["t_stat"] = mean / (std / math.sqrt(n))
    return row


def _turnover(
    by_date: dict[Any, list[int]],
    dates: Sequence[Any],
    sym_col: Sequence[object],
    f_col: Sequence[object],
    quantiles: int,
) -> Table:
    ts_out: list[object] = []
    q_out: list[object] = []
    t_out: list[object] = []
    previous: dict[int, set[object]] | None = None
    for t in dates:
        rows = by_date[t]
        if len(rows) < quantiles:
            previous = None
            continue
        ranks = average_ranks([f_col[i] for i in rows])  # type: ignore[arg-type]
        members: dict[int, set[object]] = defaultdict(set)
        for i, r in zip(rows, ranks, strict=True):
            members[_bucket(r, len(rows), quantiles)].add(sym_col[i])
        if previous is not None:
            for q in range(1, quantiles + 1):
                now, before = members.get(q), previous.get(q)
                if now and before:
                    ts_out.append(t)
                    q_out.append(q)
                    t_out.append(1.0 - len(now & before) / len(now))
        previous = members
    return Table({"ts": ts_out, "quantile": q_out, "turnover": t_out}, name="turnover")


def _summary(
    factor: str,
    horizons: Sequence[int],
    quantiles: int,
    dates: Sequence[Any],
    ic_rows: Sequence[dict[str, Any]],
    q_rows: Sequence[dict[str, Any]],
    turnover: Table,
) -> dict[str, Any]:
    by_q = {(r["horizon"], r["quantile"]): r["mean_return"] for r in q_rows}
    spread: dict[str, float | None] = {}
    for h in horizons:
        top, bottom = by_q[(h, quantiles)], by_q[(h, 1)]
        spread[str(h)] = None if top is None or bottom is None else top - bottom
    turn = turnover["turnover"]
    return {
        "factor": factor,
        "horizons": list(horizons),
        "quantiles": quantiles,
        "n_dates": len(dates),
        "mean_ic": {str(r["horizon"]): r["mean_ic"] for r in ic_rows},
        "ic_ir": {str(r["horizon"]): r["ic_ir"] for r in ic_rows},
        "long_short_return": spread,
        "mean_turnover": math.fsum(turn) / len(turn) if turn else None,  # type: ignore[arg-type]
    }
