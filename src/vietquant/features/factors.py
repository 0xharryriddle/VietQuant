"""Single-factor evaluation: rank IC, quantile spreads and turnover.

Input is a long panel such as :func:`vietquant.features.compute_features` returns, with columns
``ts``, ``symbol``, the factor and one ``fwd_ret_<h>`` label per horizon.  Everything is computed
per date across symbols (cross-sectionally) and then aggregated over dates.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from statistics import NormalDist
from typing import Any

from vietquant.data.universe import Universe
from vietquant.features.panel import (
    _check_horizons,
    _finite_number,
    average_ranks,
    restrict_to_universe,
)
from vietquant.stats import t_sf
from vietquant.tables import Table

_MIN_IC_NAMES = 3
_OPTIONAL_TABLES = (
    "ic_by_group",
    "ic_monthly",
    "rank_autocorr",
    "factor_returns",
    "factor_alpha_beta",
    "spread_ci",
)


@dataclass(frozen=True, slots=True)
class FactorReport:
    """Result of :func:`factor_report`.

    ``ic``: ``ts, horizon, ic``.  ``ic_summary``: ``horizon, mean_ic, std_ic, ic_ir, t_stat,
    hit_rate, n_dates``.  ``quantile_returns``: ``horizon, quantile, mean_return, count``
    (quantile 1 = lowest factor values).  ``turnover``: ``ts, quantile, turnover`` (share of
    the quantile's names that were not in it on the previous date).  ``ic_summary`` also has
    ``p_value, skew, kurtosis`` of the per-date ICs.

    The optional tables are ``None`` unless requested from :func:`factor_report`:
    ``ic_by_group`` (``groups``), ``ic_monthly``, ``rank_autocorr``, ``factor_returns``,
    ``spread_ci`` and ``factor_alpha_beta`` (``extended=True``, the last with ``market_returns``).
    """

    factor: str
    ic: Table
    ic_summary: Table
    quantile_returns: Table
    turnover: Table
    summary: dict[str, Any]
    ic_by_group: Table | None = None
    ic_monthly: Table | None = None
    rank_autocorr: Table | None = None
    factor_returns: Table | None = None
    factor_alpha_beta: Table | None = None
    spread_ci: Table | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form: the summary plus every table as columns (timestamps as ISO text)."""

        def plain(table: Table) -> dict[str, list[object]]:
            return {
                k: [v.isoformat() if isinstance(v, datetime) else v for v in col]
                for k, col in table.to_dict().items()
            }

        out: dict[str, Any] = {
            "factor": self.factor,
            "summary": self.summary,
            "ic": plain(self.ic),
            "ic_summary": plain(self.ic_summary),
            "quantile_returns": plain(self.quantile_returns),
            "turnover": plain(self.turnover),
        }
        for name in _OPTIONAL_TABLES:
            table = getattr(self, name)
            if table is not None:
                out[name] = plain(table)
        return out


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


def _assign_buckets(
    rows: Sequence[int],
    f_col: Sequence[object],
    quantiles: int,
    group_of: Sequence[object] | None,
) -> dict[int, int]:
    """Row index -> quantile (1 = lowest); within groups when ``group_of`` is given.

    Dates (or groups) with fewer names than ``quantiles`` get no buckets.
    """
    if group_of is None:
        parts: list[Sequence[int]] = [rows]
    else:
        by_group: dict[object, list[int]] = defaultdict(list)
        for i in rows:
            if group_of[i] is not None:
                by_group[group_of[i]].append(i)
        parts = list(by_group.values())
    out: dict[int, int] = {}
    for part in parts:
        if len(part) < quantiles:
            continue
        ranks = average_ranks([f_col[i] for i in part])  # type: ignore[arg-type]
        for i, r in zip(part, ranks, strict=True):
            out[i] = _bucket(r, len(part), quantiles)
    return out


def _demean_by_group(
    rows: Sequence[int], values: Sequence[float], group_of: Sequence[object]
) -> tuple[list[int], list[float]]:
    """Subtract each group's mean; rows of unlisted or singleton groups are dropped."""
    members: dict[object, list[int]] = defaultdict(list)
    for k, i in enumerate(rows):
        if group_of[i] is not None:
            members[group_of[i]].append(k)
    keep: list[int] = []
    out: list[float] = []
    for ks in members.values():
        if len(ks) < 2:
            continue
        mean = math.fsum(values[k] for k in ks) / len(ks)
        for k in ks:
            keep.append(k)
            out.append(values[k] - mean)
    order = sorted(range(len(keep)), key=keep.__getitem__)
    return [rows[keep[o]] for o in order], [out[o] for o in order]


def _ic(method: str, xs: Sequence[float], ys: Sequence[float]) -> float | None:
    return _pearson(xs, ys) if method == "pearson" else spearman(xs, ys)


def _moments(values: Sequence[float]) -> tuple[float | None, float | None]:
    """Population skewness and excess kurtosis; ``None`` for fewer than 3 or constant values."""
    n = len(values)
    if n < 3:
        return None, None
    mean = math.fsum(values) / n
    m2 = math.fsum((v - mean) ** 2 for v in values) / n
    if m2 <= 0.0:
        return None, None
    m3 = math.fsum((v - mean) ** 3 for v in values) / n
    m4 = math.fsum((v - mean) ** 4 for v in values) / n
    return m3 / m2**1.5, m4 / m2**2 - 3.0


def _month_key(t: object, tz: tzinfo) -> str:
    if isinstance(t, datetime):
        return t.astimezone(tz).strftime("%Y-%m")
    return str(t)


def factor_report(
    table: Table,
    factor: str,
    *,
    horizons: Sequence[int] = (1, 5, 21),
    quantiles: int = 5,
    universe: Universe | None = None,
    index: str | None = None,
    tz: tzinfo = UTC,
    groups: Mapping[str, str] | None = None,
    demean: bool = False,
    group_neutral: bool = False,
    ic_method: str = "spearman",
    max_loss: float | None = None,
    extended: bool = False,
    autocorr_periods: Sequence[int] = (1,),
    market_returns: Mapping[Any, float] | Mapping[int, Mapping[Any, float]] | None = None,
) -> FactorReport:
    """Evaluate ``factor`` against the ``fwd_ret_<h>`` labels in ``table``.

    Dates with fewer than 3 usable names (or fewer than ``quantiles`` for the quantile tables)
    are skipped.  Quantile membership uses the factor's average rank, so tied values always land
    in the same bucket.  ``quantile_returns.mean_return`` averages the per-date bucket mean
    return; ``count`` is the number of observations behind it.

    With ``universe`` (and ``index``) only rows whose symbol is listed (an index member) on the
    row's date enter the ICs and quantile buckets; use it when the panel was built without one.

    Alphalens-style options (all off by default, so results are unchanged):

    * ``groups`` maps symbol to group (sector).  It enables ``ic_by_group``.
    * ``demean`` subtracts the per-date cross-sectional mean from the forward returns before the
      quantile means (ICs are unaffected).
    * ``group_neutral`` demeans factor and returns within each group per date and forms the
      quantiles inside each group, so the report measures within-sector skill only.  Rows without
      a group (or alone in their group) are dropped.  Needs ``groups``.
    * ``ic_method`` is ``"spearman"`` (rank IC) or ``"pearson"``.
    * ``max_loss``: raise ``ValueError`` when more than this share of rows with a factor value
      cannot enter the IC of some horizon (missing returns, too-small dates, ungrouped names).
      The shares are always reported in ``summary["data_loss"]``.
    * ``extended=True`` adds ``ic_monthly``, ``rank_autocorr`` (Spearman of the cross-sectional
      ranks at ``t`` versus ``t - p`` for each ``p`` in ``autocorr_periods``), ``factor_returns``
      (per-date return of a dollar-neutral portfolio weighted by the demeaned factor, gross 1)
      and ``spread_ci`` (top-minus-bottom spread with a Newey-West standard error using
      ``horizon - 1`` lags, because forward returns of horizon ``h`` overlap).  With
      ``market_returns`` (``{ts: return}``, or ``{horizon: {ts: return}}``) it also fills
      ``factor_alpha_beta``.

    ``ic_summary`` additionally carries ``p_value`` (two-sided t-test of mean IC = 0), ``skew``
    and ``kurtosis`` of the per-date ICs.
    """
    table = restrict_to_universe(table, universe, index=index, tz=tz)
    horizons = _check_horizons(horizons)
    if isinstance(quantiles, bool) or not isinstance(quantiles, int) or quantiles < 2:
        raise ValueError("quantiles must be an integer >= 2")
    if ic_method not in ("spearman", "pearson"):
        raise ValueError("ic_method must be 'spearman' or 'pearson'")
    if group_neutral and groups is None:
        raise ValueError("group_neutral requires groups")
    if max_loss is not None and not 0.0 <= max_loss <= 1.0:
        raise ValueError("max_loss must be in [0, 1]")
    periods = _check_horizons(autocorr_periods)
    needed = ["ts", "symbol", factor, *(f"fwd_ret_{h}" for h in horizons)]
    missing = [c for c in needed if c not in table]
    if missing:
        raise ValueError(f"table is missing column(s): {', '.join(missing)}")

    ts_col, sym_col, f_col = table["ts"], table["symbol"], table[factor]
    group_of = [None if groups is None else groups.get(str(s)) for s in sym_col]
    by_date: dict[Any, list[int]] = defaultdict(list)
    for i, t in enumerate(ts_col):
        if t is not None and _finite_number(f_col[i]):
            by_date[t].append(i)
    dates = sorted(by_date)
    n_factor_rows = sum(len(v) for v in by_date.values())

    ic_ts: list[object] = []
    ic_h: list[object] = []
    ic_val: list[object] = []
    grp_ic: dict[tuple[str, int], list[float]] = defaultdict(list)
    fret_rows: list[dict[str, object]] = []
    spreads: dict[int, list[float]] = defaultdict(list)
    used_rows: dict[int, int] = defaultdict(int)
    sums: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # sum,dates,n
    for h in horizons:
        ret = table[f"fwd_ret_{h}"]
        for t in dates:
            rows = [i for i in by_date[t] if _finite_number(ret[i])]
            if len(rows) < _MIN_IC_NAMES:
                continue
            fvals = [float(f_col[i]) for i in rows]  # type: ignore[arg-type]
            rvals = [float(ret[i]) for i in rows]  # type: ignore[arg-type]
            if group_neutral:
                assert groups is not None
                fn_rows, fvals = _demean_by_group(rows, fvals, group_of)
                rn_rows, rvals = _demean_by_group(rows, rvals, group_of)
                rows = fn_rows
                if len(rows) < _MIN_IC_NAMES or fn_rows != rn_rows:
                    continue
            elif demean:
                mean = math.fsum(rvals) / len(rvals)
                rvals = [v - mean for v in rvals]
            used_rows[h] += len(rows)
            ic = _ic(ic_method, fvals, rvals)
            if ic is not None:
                ic_ts.append(t)
                ic_h.append(h)
                ic_val.append(ic)
            if groups is not None:
                _group_ics(grp_ic, rows, fvals, rvals, group_of, ic_method, h)
            if extended:
                weight = _factor_weights(rows, fvals, group_of if group_neutral else None)
                if weight is not None:
                    raw = {i: float(ret[i]) for i in rows}  # type: ignore[arg-type]
                    fret_rows.append(
                        {
                            "ts": t,
                            "horizon": h,
                            "factor_return": math.fsum(w * raw[i] for i, w in weight.items()),
                        }
                    )
            buckets = _assign_buckets(rows, f_col, quantiles, group_of if group_neutral else None)
            if buckets:
                value_of = dict(zip(rows, rvals, strict=True))
                per_bucket: dict[int, list[float]] = defaultdict(list)
                for i, q in buckets.items():
                    per_bucket[q].append(value_of[i])
                for q, vals in per_bucket.items():
                    acc = sums[(h, q)]
                    acc[0] += math.fsum(vals) / len(vals)
                    acc[1] += 1.0
                    acc[2] += len(vals)
                if quantiles in per_bucket and 1 in per_bucket:
                    spreads[h].append(
                        math.fsum(per_bucket[quantiles]) / len(per_bucket[quantiles])
                        - math.fsum(per_bucket[1]) / len(per_bucket[1])
                    )

    data_loss = {
        str(h): (1.0 - used_rows[h] / n_factor_rows) if n_factor_rows else None for h in horizons
    }
    if max_loss is not None:
        for h in horizons:
            loss = data_loss[str(h)]
            if loss is not None and loss > max_loss:
                raise ValueError(
                    f"horizon {h}: {loss:.1%} of factor rows are unusable (max_loss {max_loss:.1%})"
                )

    ic_table = Table({"ts": ic_ts, "horizon": ic_h, "ic": ic_val}, name="ic")
    summary_rows = [_ic_summary_row(h, ic_h, ic_val) for h in horizons]
    ic_summary = Table.from_rows(
        summary_rows,
        ["horizon", "mean_ic", "std_ic", "ic_ir", "t_stat", "hit_rate", "n_dates"]
        + ["p_value", "skew", "kurtosis"],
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
    turnover = _turnover(
        by_date, dates, sym_col, f_col, quantiles, group_of if group_neutral else None
    )
    summary = _summary(factor, horizons, quantiles, dates, summary_rows, q_rows, turnover)
    summary["data_loss"] = data_loss

    extras: dict[str, Table | None] = {}
    if groups is not None:
        extras["ic_by_group"] = _ic_by_group_table(grp_ic)
    if extended:
        extras["ic_monthly"] = _ic_monthly(ic_ts, ic_h, ic_val, horizons, tz)
        auto = _rank_autocorr(by_date, dates, sym_col, f_col, periods)
        extras["rank_autocorr"] = auto
        extras["factor_returns"] = Table.from_rows(
            fret_rows, ["ts", "horizon", "factor_return"], name="factor_returns"
        )
        extras["spread_ci"] = _spread_ci(spreads, horizons)
        if market_returns is not None:
            extras["factor_alpha_beta"] = _alpha_beta_table(fret_rows, horizons, market_returns)
        summary["mean_rank_autocorr"] = {str(p): _mean_where(auto, p) for p in periods}
        summary["mean_turnover_by_quantile"] = _turnover_by_quantile(turnover, quantiles)

    return FactorReport(
        factor=factor,
        ic=ic_table,
        ic_summary=ic_summary,
        quantile_returns=quantile_returns,
        turnover=turnover,
        summary=summary,
        **extras,  # type: ignore[arg-type]
    )


def _group_ics(
    out: dict[tuple[str, int], list[float]],
    rows: Sequence[int],
    fvals: Sequence[float],
    rvals: Sequence[float],
    group_of: Sequence[object],
    method: str,
    horizon: int,
) -> None:
    members: dict[str, list[int]] = defaultdict(list)
    for k, i in enumerate(rows):
        if group_of[i] is not None:
            members[str(group_of[i])].append(k)
    for group, ks in members.items():
        if len(ks) >= _MIN_IC_NAMES:
            ic = _ic(method, [fvals[k] for k in ks], [rvals[k] for k in ks])
            if ic is not None:
                out[(group, horizon)].append(ic)


def _factor_weights(
    rows: Sequence[int], fvals: Sequence[float], group_of: Sequence[object] | None
) -> dict[int, float] | None:
    """Dollar-neutral weights ``(f - mean) / sum|f - mean|`` (demeaned per group if given)."""
    if group_of is None:
        mean = math.fsum(fvals) / len(fvals)
        centred = [v - mean for v in fvals]
    else:
        centred = list(fvals)  # already group-demeaned by the caller
    gross = math.fsum(abs(v) for v in centred)
    if gross <= 0.0:
        return None
    return {i: v / gross for i, v in zip(rows, centred, strict=True)}


def _ic_by_group_table(grp_ic: dict[tuple[str, int], list[float]]) -> Table:
    rows = []
    for (group, h), ics in sorted(grp_ic.items()):
        row = _ic_stats(ics)
        rows.append({"group": group, "horizon": h, **row})
    return Table.from_rows(
        rows,
        ["group", "horizon", "mean_ic", "std_ic", "t_stat", "p_value", "n_dates"],
        name="ic_by_group",
    )


def _ic_stats(ics: Sequence[float]) -> dict[str, Any]:
    n = len(ics)
    out: dict[str, Any] = {
        "mean_ic": None,
        "std_ic": None,
        "t_stat": None,
        "p_value": None,
        "n_dates": n,
    }
    if n == 0:
        return out
    mean = math.fsum(ics) / n
    out["mean_ic"] = mean
    if n > 1:
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in ics) / (n - 1))
        out["std_ic"] = std
        if std > 0.0:
            t = mean / (std / math.sqrt(n))
            out["t_stat"] = t
            out["p_value"] = min(1.0, 2.0 * t_sf(abs(t), n - 1))
    return out


def _ic_monthly(
    ic_ts: Sequence[object],
    ic_h: Sequence[object],
    ic_val: Sequence[object],
    horizons: Sequence[int],
    tz: tzinfo,
) -> Table:
    acc: dict[tuple[str, int], list[float]] = defaultdict(list)
    for t, h, v in zip(ic_ts, ic_h, ic_val, strict=True):
        acc[(_month_key(t, tz), h)].append(v)  # type: ignore[arg-type]
    rows = [
        {"month": m, "horizon": h, "mean_ic": math.fsum(v) / len(v), "n_dates": len(v)}
        for (m, h), v in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    ]
    return Table.from_rows(rows, ["month", "horizon", "mean_ic", "n_dates"], name="ic_monthly")


def _rank_autocorr(
    by_date: dict[Any, list[int]],
    dates: Sequence[Any],
    sym_col: Sequence[object],
    f_col: Sequence[object],
    periods: Sequence[int],
) -> Table:
    ranked: list[dict[object, float]] = []
    for t in dates:
        rows = by_date[t]
        ranks = average_ranks([f_col[i] for i in rows])  # type: ignore[arg-type]
        ranked.append({sym_col[i]: r for i, r in zip(rows, ranks, strict=True)})
    ts_out: list[object] = []
    p_out: list[object] = []
    v_out: list[object] = []
    for p in periods:
        for k in range(p, len(dates)):
            now, before = ranked[k], ranked[k - p]
            common = [s for s in now if s in before]
            if len(common) < _MIN_IC_NAMES:
                continue
            corr = _pearson([now[s] for s in common], [before[s] for s in common])
            if corr is not None:
                ts_out.append(dates[k])
                p_out.append(p)
                v_out.append(corr)
    return Table({"ts": ts_out, "period": p_out, "autocorr": v_out}, name="rank_autocorr")


def _mean_where(table: Table, period: int) -> float | None:
    vals = [v for p, v in zip(table["period"], table["autocorr"], strict=True) if p == period]
    return math.fsum(vals) / len(vals) if vals else None  # type: ignore[arg-type]


def _turnover_by_quantile(turnover: Table, quantiles: int) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for q in range(1, quantiles + 1):
        vals = [
            v for qq, v in zip(turnover["quantile"], turnover["turnover"], strict=True) if qq == q
        ]
        out[str(q)] = math.fsum(vals) / len(vals) if vals else None  # type: ignore[arg-type]
    return out


def _newey_west_se(values: Sequence[float], lags: int) -> float | None:
    """Standard error of the mean with Bartlett-weighted autocovariances up to ``lags``."""
    n = len(values)
    if n < 2:
        return None
    mean = math.fsum(values) / n
    dev = [v - mean for v in values]
    lags = min(lags, n - 1)
    var = math.fsum(d * d for d in dev) / n
    for lag in range(1, lags + 1):
        cov = math.fsum(dev[i] * dev[i - lag] for i in range(lag, n)) / n
        var += 2.0 * (1.0 - lag / (lags + 1)) * cov
    return math.sqrt(max(var, 0.0) / n)


def _spread_ci(spreads: dict[int, list[float]], horizons: Sequence[int]) -> Table:
    z = NormalDist().inv_cdf(0.975)
    rows = []
    for h in horizons:
        vals = spreads.get(h, [])
        n = len(vals)
        mean = math.fsum(vals) / n if n else None
        se = _newey_west_se(vals, h - 1)
        row: dict[str, Any] = {
            "horizon": h,
            "mean_spread": mean,
            "se": se,
            "t_stat": None,
            "p_value": None,
            "ci_low": None,
            "ci_high": None,
            "n_dates": n,
        }
        if mean is not None and se is not None and se > 0.0:
            t = mean / se
            row["t_stat"] = t
            row["p_value"] = min(1.0, 2.0 * t_sf(abs(t), n - 1))
            row["ci_low"], row["ci_high"] = mean - z * se, mean + z * se
        rows.append(row)
    return Table.from_rows(
        rows,
        ["horizon", "mean_spread", "se", "t_stat", "p_value", "ci_low", "ci_high", "n_dates"],
        name="spread_ci",
    )


def factor_alpha_beta(
    factor_returns: Sequence[float], market_returns: Sequence[float]
) -> dict[str, float | int | None]:
    """OLS of factor-portfolio returns on market returns: per-period ``alpha`` and ``beta``.

    Returns ``alpha, beta, alpha_t, beta_t, alpha_p, beta_p, r2, n`` (classical standard errors,
    two-sided t p-values with ``n - 2`` degrees of freedom); entries are ``None`` when undefined.
    """
    if len(factor_returns) != len(market_returns):
        raise ValueError("factor_returns and market_returns must have equal length")
    n = len(factor_returns)
    out: dict[str, float | int | None] = dict.fromkeys(
        ("alpha", "beta", "alpha_t", "beta_t", "alpha_p", "beta_p", "r2"), None
    )
    out["n"] = n
    if n < 3:
        return out
    mx = math.fsum(market_returns) / n
    my = math.fsum(factor_returns) / n
    sxx = math.fsum((x - mx) ** 2 for x in market_returns)
    if sxx <= 0.0:
        return out
    sxy = math.fsum(
        (x - mx) * (y - my) for x, y in zip(market_returns, factor_returns, strict=True)
    )
    beta = sxy / sxx
    alpha = my - beta * mx
    resid = [y - alpha - beta * x for x, y in zip(market_returns, factor_returns, strict=True)]
    sse = math.fsum(r * r for r in resid)
    syy = math.fsum((y - my) ** 2 for y in factor_returns)
    s2 = sse / (n - 2)
    se_beta = math.sqrt(s2 / sxx)
    se_alpha = math.sqrt(s2 * (1.0 / n + mx * mx / sxx))
    out.update(alpha=alpha, beta=beta, r2=(1.0 - sse / syy) if syy > 0.0 else None)
    if se_beta > 0.0:
        out["beta_t"] = beta / se_beta
        out["beta_p"] = min(1.0, 2.0 * t_sf(abs(beta / se_beta), n - 2))
    if se_alpha > 0.0:
        out["alpha_t"] = alpha / se_alpha
        out["alpha_p"] = min(1.0, 2.0 * t_sf(abs(alpha / se_alpha), n - 2))
    return out


def _alpha_beta_table(
    fret_rows: Sequence[dict[str, object]],
    horizons: Sequence[int],
    market_returns: Mapping[Any, Any],
) -> Table:
    nested = bool(market_returns) and all(isinstance(v, Mapping) for v in market_returns.values())
    rows = []
    for h in horizons:
        market = market_returns.get(h, {}) if nested else market_returns
        pairs = [
            (float(r["factor_return"]), float(market[r["ts"]]))  # type: ignore[arg-type]
            for r in fret_rows
            if r["horizon"] == h and r["ts"] in market
        ]
        fit = factor_alpha_beta([p[0] for p in pairs], [p[1] for p in pairs])
        rows.append({"horizon": h, **fit})
    return Table.from_rows(
        rows,
        ["horizon", "alpha", "beta", "alpha_t", "beta_t", "alpha_p", "beta_p", "r2", "n"],
        name="factor_alpha_beta",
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
        "p_value": None,
        "skew": None,
        "kurtosis": None,
    }
    if n == 0:
        return row
    mean = math.fsum(ics) / n  # type: ignore[arg-type]
    row["mean_ic"] = mean
    row["hit_rate"] = sum(1 for v in ics if v > 0) / n  # type: ignore[operator]
    row["skew"], row["kurtosis"] = _moments(ics)  # type: ignore[arg-type]
    if n > 1:
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in ics) / (n - 1))  # type: ignore[operator]
        row["std_ic"] = std
        if std > 0.0:
            row["ic_ir"] = mean / std
            row["t_stat"] = mean / (std / math.sqrt(n))
            row["p_value"] = min(1.0, 2.0 * t_sf(abs(row["t_stat"]), n - 1))
    return row


def _turnover(
    by_date: dict[Any, list[int]],
    dates: Sequence[Any],
    sym_col: Sequence[object],
    f_col: Sequence[object],
    quantiles: int,
    group_of: Sequence[object] | None = None,
) -> Table:
    ts_out: list[object] = []
    q_out: list[object] = []
    t_out: list[object] = []
    previous: dict[int, set[object]] | None = None
    for t in dates:
        rows = by_date[t]
        buckets = _assign_buckets(rows, f_col, quantiles, group_of)
        if not buckets:
            previous = None
            continue
        members: dict[int, set[object]] = defaultdict(set)
        for i, q in buckets.items():
            members[q].add(sym_col[i])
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
