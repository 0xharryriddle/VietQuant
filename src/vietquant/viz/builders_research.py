"""Dashboard payload builders for the research outputs: search, factors, HFT, events, allocations.

Each function maps the result object of another VietQuant module onto the plain-dict schema that
:func:`vietquant.viz.dashboard.validate_payload` checks and the dashboard script renders:

* :func:`optimization_payload`: ``kind = "optimization"`` from
  :func:`vietquant.research.optimize.optimize` and/or
  :func:`~vietquant.research.optimize.walk_forward_optimize` plus the study's DSR/PBO;
* :func:`factor_payload`: ``kind = "factor"`` from a :class:`vietquant.features.FactorReport`;
* :func:`hft_payload`: ``kind = "hft"`` from a :class:`vietquant.hft.HftResult`;
* :func:`event_study_payload`: ``kind = "event_study"`` from an
  :class:`vietquant.research.event_study.EventStudyResult`;
* :func:`portfolio_opt_payload`: ``kind = "portfolio_opt"`` from returns and
  :class:`vietquant.portfolio.Allocation` objects.

The engine modules are imported inside the functions, so ``import vietquant.viz`` stays light.
Times are epoch milliseconds (UTC); money and sizes are floats for plotting only.  Everything is
deterministic in its inputs apart from ``generated_at``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypeGuard

from vietquant.viz.builders import (
    _frontier,
    _frontier_targets,
    _json_safe,
    _metric,
    _never_falling,
    _opt,
    _stamp,
)

if TYPE_CHECKING:
    from vietquant.features.factors import FactorReport
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.stats import HftResult
    from vietquant.research.event_study import EventStudyResult
    from vietquant.research.optimize import OptimizeResult, WalkForwardResult
    from vietquant.tables import Table

__all__ = [
    "event_study_payload",
    "factor_payload",
    "hft_payload",
    "optimization_payload",
    "portfolio_opt_payload",
    "study_eligibility",
]

SEARCH_WARNING = (
    "Parameters were chosen by searching the same history the scores are measured on: the best "
    "score is optimistic. Read the deflated Sharpe, the probability of backtest overfitting and "
    "the walk-forward result before trusting it."
)
FACTOR_WARNING = (
    "Rank correlations and quantile returns are measured on the supplied panel: they are not "
    "tradable returns (no costs, no capacity, no price-limit constraints)."
)
HFT_WARNING = (
    "Simulated fills on recorded or synthetic events. Queue position, latency and market impact "
    "follow the chosen models; the result is not evidence of live execution quality."
)
EVENT_WARNING = (
    "Abnormal returns depend on the expected-return model and the event dates; confidence "
    "intervals resample whole events and assume they are independent."
)
ALLOCATION_WARNING = (
    "Allocations are fitted in sample on the supplied returns: they are not forecasts. Risk "
    "numbers use the historical scenarios of the same sample."
)
LEGACY_ELIGIBILITY_REASON = (
    "This study report predates eligibility labels, so its verdict is read as limited."
)
_NS_PER_MS = 1_000_000
MAX_BINS = 5


# ---------------------------------------------------------------------------- shared helpers


def _ms(value: Any) -> int | None:
    """Epoch milliseconds of an aware datetime, or of integer nanoseconds."""
    if value is None:
        return None
    if isinstance(value, datetime):
        stamp = value if value.tzinfo else value.replace(tzinfo=UTC)
        return int(stamp.timestamp() * 1000)
    if isinstance(value, int) and not isinstance(value, bool):
        return value // _NS_PER_MS
    raise TypeError(f"cannot convert {value!r} to epoch milliseconds")


def _col(table: Table, name: str) -> list[Any]:
    return list(table[name])


def _opt_list(values: Sequence[Any]) -> list[float | None]:
    return [_opt(v) for v in values]


def _fmt_count(value: int) -> str:
    return f"{value:,}"


def _span_label(t0: int | None, t1: int | None) -> str:
    if t0 is None or t1 is None:
        return ""
    day = "%Y-%m-%d"
    a, b = (datetime.fromtimestamp(t / 1000, UTC).strftime(day) for t in (t0, t1))
    return f"{a} to {b}"


# ---------------------------------------------------------------------------- optimisation


def _is_number(value: Any) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _bins(values: Sequence[Any], kind: str) -> list[list[int]]:
    """Index groups: one per category, one per distinct number (up to ``MAX_BINS``) or
    equal-count bins that never split equal values."""
    if kind == "cat":
        groups: dict[str, list[int]] = {}
        for i, v in enumerate(values):
            groups.setdefault(str(v), []).append(i)
        return list(groups.values())
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    distinct = sorted({values[i] for i in order})
    if len(distinct) <= MAX_BINS + 1:
        return [[i for i in order if values[i] == v] for v in distinct]
    target = len(order) / MAX_BINS
    out: list[list[int]] = [[]]
    for i in order:
        cur = out[-1]
        if len(cur) >= target and values[i] != values[cur[-1]] and len(out) < MAX_BINS:
            out.append([])
        out[-1].append(i)
    return out


def _effects(
    params: Mapping[str, Sequence[Any]],
    kinds: Mapping[str, str],
    scores: Sequence[float | None],
    budgets: Sequence[float],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Main-effect importance (share of score variance explained by one parameter's bins) and
    the mean score per bin, on the trials at the highest budget that have a score."""
    scored = [i for i, s in enumerate(scores) if s is not None]
    if not scored:
        return [], {}
    top = max(budgets[i] for i in scored)
    use = [i for i in scored if budgets[i] == top]
    y = [float(scores[i]) for i in use]  # type: ignore[arg-type]
    grand = math.fsum(y) / len(y)
    total = math.fsum((v - grand) ** 2 for v in y)
    importance: list[dict[str, Any]] = []
    marginal: dict[str, dict[str, Any]] = {}
    for name, column in params.items():
        values = [column[i] for i in use]
        keep = [j for j, v in enumerate(values) if v is not None]
        if len(keep) < 2:
            continue
        kind = kinds[name]
        groups = _bins([values[j] for j in keep], kind)
        means = [math.fsum(y[keep[j]] for j in g) / len(g) for g in groups]
        between = math.fsum(len(g) * (m - grand) ** 2 for g, m in zip(groups, means, strict=True))
        eta = between / total if total > 0 else 0.0
        if kind == "cat":
            x: list[Any] = [str(values[keep[g[0]]]) for g in groups]
        else:
            x = [math.fsum(values[keep[j]] for j in g) / len(g) for g in groups]
        importance.append({"param": name, "importance": min(1.0, max(0.0, eta)), "n": len(keep)})
        marginal[name] = {"kind": kind, "x": x, "y": means, "n": [len(g) for g in groups]}
    importance.sort(key=lambda e: (-e["importance"], e["param"]))
    return importance, marginal


def _param_columns(
    trials: Sequence[Any],
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    names = list(dict.fromkeys(k for t in trials for k in t.params))
    columns: dict[str, list[Any]] = {}
    kinds: dict[str, str] = {}
    for name in names:
        raw = [t.params.get(name) for t in trials]
        numeric = all(v is None or _is_number(v) for v in raw)
        kinds[name] = "num" if numeric else "cat"
        columns[name] = raw if numeric else [None if v is None else str(v) for v in raw]
    return columns, kinds


def study_eligibility(report: Mapping[str, Any]) -> tuple[str, list[str]]:
    """``(eligibility, reasons)`` of a study report's dict: ``blocked``, ``limited`` or
    ``eligible_within_record`` says how far the numerical ``verdict`` may be relied on.  A report
    written before eligibility labels existed reads as ``limited``, with a reason saying so."""
    eligibility = report.get("eligibility")
    if eligibility is None:
        return "limited", [LEGACY_ELIGIBILITY_REASON]
    return str(eligibility), [str(r) for r in report.get("eligibility_reasons") or ()]


def _study_block(study: Any) -> dict[str, Any] | None:
    """The study's search-adjusted figures; ``verdict`` stays the report's numerical label and
    ``eligibility`` with its reasons sits next to it (:func:`study_eligibility`)."""
    if study is None:
        return None
    report = study.report() if hasattr(study, "report") else study
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    best = data.get("best") or {}
    eligibility, reasons = study_eligibility(data)
    return {
        "name": str(data.get("name", "")),
        "n_trials": int(data["n_trials"]),
        "n_unique_configs": int(data["n_unique_configs"]),
        "deflated_sharpe": _opt(data.get("deflated_sharpe")),
        "expected_max_sharpe": _opt(data.get("expected_max_sharpe")),
        "best_sharpe": _opt(best.get("annualized_sharpe")),
        "pbo": _opt(data.get("pbo")),
        "pbo_reason": data.get("pbo_reason"),
        "verdict": str(data["verdict"]),
        "eligibility": eligibility,
        "eligibility_reasons": reasons,
        "notes": [str(n) for n in data.get("notes", [])],
    }


def _walk_forward_block(wf: WalkForwardResult) -> dict[str, Any]:
    folds = wf.folds
    names = list(dict.fromkeys(k for f in folds for k in f.params))
    kinds = {
        n: "num"
        if all(_is_number(f.params.get(n)) or f.params.get(n) is None for f in folds)
        else "cat"
        for n in names
    }
    stab = {
        n: {
            "kind": kinds[n],
            "stability": _opt(wf.stability.get(n, {}).get("stability")),
            "change_rate": _opt(wf.stability.get(n, {}).get("change_rate")),
        }
        for n in names
    }
    return {
        "stitched": {
            "t": [_ms(t) for t in wf.oos_timestamps],
            "equity": [float(v) for v in wf.oos_equity[1:]],
            "initial": float(wf.oos_equity[0]),
        },
        "folds": {
            "fold": [f.index for f in folds],
            "train_start": [_ms(f.train_ts[0]) for f in folds],
            "train_end": [_ms(f.train_ts[1]) for f in folds],
            "test_start": [_ms(f.test_ts[0]) for f in folds],
            "test_end": [_ms(f.test_ts[1]) for f in folds],
            "train_score": _opt_list([f.train_score for f in folds]),
            "test_score": _opt_list([f.test_score for f in folds]),
            "test_return": _opt_list([f.test_metrics.get("total_return") for f in folds]),
            "percentile": _opt_list([f.selection_percentile for f in folds]),
            "n_candidates": [f.n_candidates for f in folds],
            "params": {
                n: [
                    None
                    if f.params.get(n) is None
                    else f.params[n]
                    if kinds[n] == "num"
                    else str(f.params[n])
                    for f in folds
                ]
                for n in names
            },
        },
        "param_kinds": kinds,
        "stability": stab,
        "selection_percentile": _opt(wf.selection_percentile),
        "oos_metrics": {k: _opt(v) for k, v in wf.oos_metrics.items()},
    }


def optimization_payload(
    result: OptimizeResult | None = None,
    *,
    walk_forward: WalkForwardResult | None = None,
    study: Any = None,
    title: str = "Parameter search",
    subtitle: str | None = None,
) -> dict[str, Any]:
    """The ``kind = "optimization"`` payload of a search and/or a walk-forward optimisation.

    ``result`` is what :func:`vietquant.research.optimize.optimize` returns (trials table,
    objective against trial, parameter importance, marginal mean score, parallel coordinates and
    2-D slices in the page); ``walk_forward`` is the result of ``walk_forward_optimize`` (stitched
    out-of-sample equity, chosen parameters per fold, selection percentile).  ``study`` is a
    :class:`~vietquant.research.study.Study` or its ``StudyReport``: the deflated Sharpe ratio and
    the probability of backtest overfitting shown next to the winner.  At least one of ``result``
    and ``walk_forward`` is required.  Parameter importance is the share of the score variance
    that one parameter's bins explain on the trials at the highest budget (main effects only:
    interactions are not separated).
    """
    if result is None and walk_forward is None:
        raise ValueError("pass an OptimizeResult, a WalkForwardResult or both")
    metrics: list[dict[str, Any]] = []
    payload: dict[str, Any] = {"kind": "optimization"}
    warnings = [SEARCH_WARNING]
    parts: list[str] = []
    trials_block = best = None
    importance: list[dict[str, Any]] = []
    marginal: dict[str, dict[str, Any]] = {}
    objective = sampler = None
    if result is not None:
        trials = result.trials
        columns, kinds = _param_columns(trials)
        scores = _opt_list([t.score for t in trials])
        metric_names = list(
            dict.fromkeys(
                k for t in trials for k, v in t.metrics.items() if v is None or _is_number(v)
            )
        )
        trials_block = {
            "trial": [t.index for t in trials],
            "budget": [float(t.budget) for t in trials],
            "score": scores,
            "cached": [bool(t.cached) for t in trials],
            "params": columns,
            "metrics": {m: _opt_list([t.metrics.get(m) for t in trials]) for m in metric_names},
        }
        payload["param_kinds"] = kinds
        importance, marginal = _effects(columns, kinds, scores, [float(t.budget) for t in trials])
        best = {
            "trial": result.best_index,
            "score": float(result.best_score),
            "params": _json_safe(result.best_params),
            "metrics": {k: _opt(v) for k, v in result.best_metrics.items()},
        }
        objective, sampler = result.objective, result.sampler
        metrics += [
            _metric("best_score", f"Best {result.objective}", result.best_score, "num"),
            _metric("n_trials", "Trials", result.n_trials, "int"),
            _metric("n_evaluated", "Evaluated", result.n_evaluated, "int"),
            _metric("n_cached", "Cached", result.n_cached, "int"),
            _metric("n_invalid", "Invalid", result.n_invalid, "int"),
        ]
        parts += [
            f"{result.sampler} sampler",
            f"seed {result.seed}",
            f"{_fmt_count(result.n_trials)} trials ({_fmt_count(result.n_cached)} cached)",
            f"{result.elapsed:.1f} s",
        ]
        if result.timed_out:
            warnings.append("The time limit stopped the search early: fewer trials were run.")
        if result.n_invalid:
            warnings.append(
                f"{result.n_invalid} parameter sets were rejected by the engine and are not "
                "study trials."
            )
    block = _study_block(study)
    if block is not None:
        metrics += [
            _metric("dsr", "Deflated Sharpe", block["deflated_sharpe"], "ratio"),
            _metric("pbo", "Prob. of overfitting", block["pbo"], "ratio"),
        ]
    wf_block = None
    if walk_forward is not None:
        wf_block = _walk_forward_block(walk_forward)
        objective = objective or walk_forward.objective
        sampler = sampler or walk_forward.sampler
        om = walk_forward.oos_metrics
        metrics += [
            _metric("oos_return", "Out-of-sample return", om.get("total_return"), "pct"),
            _metric("oos_sharpe", "Out-of-sample Sharpe", om.get("sharpe"), "ratio"),
            _metric(
                "oos_max_drawdown", "Out-of-sample max drawdown", om.get("max_drawdown"), "pct"
            ),
            _metric("folds", "Folds", len(walk_forward.folds), "int"),
            _metric(
                "selection_percentile",
                "Selection percentile",
                walk_forward.selection_percentile,
                "ratio",
            ),
        ]
        if result is None:
            parts += [
                f"{walk_forward.sampler} sampler",
                f"{_fmt_count(walk_forward.n_trials)} trials over {len(walk_forward.folds)} folds",
            ]
        else:
            parts.append(f"walk-forward over {len(walk_forward.folds)} folds")
        t = wf_block["stitched"]["t"]
        parts.append(f"out of sample {_span_label(t[0], t[-1])}")
    payload.update(
        {
            "title": title,
            "subtitle": subtitle or " \u00b7 ".join([f"objective {objective}", *parts]),
            "generated_at": _stamp(),
            "warnings": warnings,
            "metrics": metrics,
            "objective": objective,
            "sampler": sampler,
            "trials": trials_block,
            "best": best,
            "importance": importance,
            "marginal": marginal,
            "study": block,
            "walk_forward": wf_block,
        }
    )
    return payload


# ---------------------------------------------------------------------------- factors


def _month_matrix(ic: Table, tz: Any) -> dict[str, list[Any]]:
    acc: dict[tuple[str, int], list[float]] = defaultdict(list)
    for t, h, v in zip(_col(ic, "ts"), _col(ic, "horizon"), _col(ic, "ic"), strict=True):
        if v is None:
            continue
        stamp = t if isinstance(t, datetime) else datetime.fromtimestamp(t / 1e9, UTC)
        acc[(stamp.astimezone(tz).strftime("%Y-%m"), int(h))].append(float(v))
    keys = sorted(acc, key=lambda k: (k[1], k[0]))
    return {
        "month": [k[0] for k in keys],
        "horizon": [k[1] for k in keys],
        "mean_ic": [math.fsum(acc[k]) / len(acc[k]) for k in keys],
        "n_dates": [len(acc[k]) for k in keys],
    }


def _cumulative_quantiles(
    table: Table, factor: str, horizons: Sequence[int], quantiles: int, report_dates: int
) -> list[dict[str, Any]]:
    """Per horizon: compounded mean return of each factor quantile on every ``h``-th date, so the
    overlapping ``h``-period forward returns never count twice."""
    from vietquant.features.factors import _assign_buckets

    ts_col, f_col = table["ts"], table[factor]
    by_date: dict[Any, list[int]] = defaultdict(list)
    for i, t in enumerate(ts_col):
        v = f_col[i]
        if t is not None and _is_number(v):
            by_date[t].append(i)
    dates = sorted(by_date)
    bucket_of = {t: _assign_buckets(by_date[t], f_col, quantiles, None) for t in dates}
    out = []
    for h in horizons:
        ret = table[f"fwd_ret_{h}"]
        picked = dates[::h]
        stamps: list[int] = []
        sums: list[list[float | None]] = [[] for _ in range(quantiles)]
        level = [1.0] * quantiles
        for t in picked:
            per: dict[int, list[float]] = defaultdict(list)
            for i, q in bucket_of[t].items():
                r = ret[i]
                if _is_number(r):
                    per[q].append(float(r))
            if len(per) < quantiles:
                continue
            stamps.append(_ms(t) or 0)
            for q in range(1, quantiles + 1):
                level[q - 1] *= 1.0 + math.fsum(per[q]) / len(per[q])
                sums[q - 1].append(level[q - 1] - 1.0)
        out.append(
            {
                "horizon": int(h),
                "t": stamps,
                "quantiles": [{"quantile": q + 1, "values": sums[q]} for q in range(quantiles)],
            }
        )
    return out


def _plain_table(table: Table | None, ts: Sequence[str] = ()) -> dict[str, list[Any]] | None:
    if table is None:
        return None
    out: dict[str, list[Any]] = {}
    for name in table.columns:
        col = _col(table, name)
        if name in ts:
            out[name] = [_ms(v) for v in col]
        else:
            out[name] = [_opt(v) if isinstance(v, float) else v for v in col]
    return out


def factor_payload(
    report: FactorReport,
    *,
    table: Table | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    tz: Any = UTC,
) -> dict[str, Any]:
    """The ``kind = "factor"`` payload of a :func:`vietquant.features.factor_report` result.

    The IC series, summary, quantile returns and turnover are always present; the monthly IC
    table is rebuilt from the IC series when the report was made without ``extended=True``; the
    other tables (``ic_by_group``, ``rank_autocorr``, ``factor_returns``, ``spread_ci``,
    ``factor_alpha_beta``) appear when the report has them.  Pass the panel ``table`` the report
    was computed from to add cumulative quantile returns (compounded on every ``h``-th date for
    horizon ``h``).
    """
    horizons = [int(h) for h in report.summary["horizons"]]
    quantiles = int(report.summary["quantiles"])
    ic = report.ic
    mean_ic = report.summary["mean_ic"]
    first = str(horizons[0])
    long_short = report.summary["long_short_return"].get(first)
    monthly = (
        _plain_table(report.ic_monthly) if report.ic_monthly is not None else _month_matrix(ic, tz)
    )
    cumulative = (
        _cumulative_quantiles(table, report.factor, horizons, quantiles, report.summary["n_dates"])
        if table is not None
        else None
    )
    summary_rows = list(report.ic_summary.rows())
    first_row = next(r for r in summary_rows if int(r["horizon"]) == horizons[0])
    metrics = [
        _metric("mean_ic", f"Mean IC, {first}-period", mean_ic.get(first), "num"),
        _metric(
            "ic_ir",
            f"IC information ratio, {first}-period",
            report.summary["ic_ir"].get(first),
            "ratio",
        ),
        _metric("spread", f"Top-minus-bottom return, {first}-period", long_short, "pct"),
        _metric("turnover", "Mean turnover", report.summary.get("mean_turnover"), "pct"),
        _metric(
            "hit_rate",
            f"Share of dates with IC > 0, {first}-period",
            first_row.get("hit_rate"),
            "pct",
        ),
        _metric("t_stat", f"IC t-statistic, {first}-period", first_row.get("t_stat"), "ratio"),
        _metric("n_dates", "Dates", report.summary["n_dates"], "int"),
    ]
    stamps = [s for t in _col(ic, "ts") if (s := _ms(t)) is not None]
    span = _span_label(min(stamps), max(stamps)) if stamps else ""
    loss = report.summary.get("data_loss") or {}
    warnings = [FACTOR_WARNING]
    worst = max((v for v in loss.values() if v is not None), default=0.0)
    if worst > 0.1:
        warnings.append(f"{worst:.0%} of the rows with a factor value could not enter an IC.")
    return {
        "kind": "factor",
        "title": title or f"Factor {report.factor}",
        "subtitle": subtitle
        or " \u00b7 ".join(
            [
                f"{report.factor}",
                f"{quantiles} quantiles",
                f"horizons {', '.join(map(str, horizons))}",
                f"{report.summary['n_dates']} dates",
                *([span] if span else []),
            ]
        ),
        "generated_at": _stamp(),
        "warnings": warnings,
        "metrics": metrics,
        "factor": report.factor,
        "horizons": horizons,
        "quantiles": quantiles,
        "ic": {
            "t": stamps,
            "horizon": [int(h) for h in _col(ic, "horizon")],
            "ic": _opt_list(_col(ic, "ic")),
        },
        "summary": _plain_table(report.ic_summary),
        "quantile_returns": _plain_table(report.quantile_returns),
        "cumulative": cumulative,
        "turnover": {
            "t": [_ms(t) for t in _col(report.turnover, "ts")],
            "quantile": [int(q) for q in _col(report.turnover, "quantile")],
            "turnover": _opt_list(_col(report.turnover, "turnover")),
        },
        "ic_monthly": monthly,
        "rank_autocorr": _plain_table(report.rank_autocorr, ts=("ts",)),
        "ic_by_group": _plain_table(report.ic_by_group),
        "factor_returns": _plain_table(report.factor_returns, ts=("ts",)),
        "spread_ci": _plain_table(report.spread_ci),
        "factor_alpha_beta": _plain_table(report.factor_alpha_beta),
    }


# ---------------------------------------------------------------------------- HFT


def hft_payload(
    result: HftResult,
    asset: HftAsset,
    *,
    title: str = "High-frequency backtest",
    subtitle: str | None = None,
    currency: str = "",
) -> dict[str, Any]:
    """The ``kind = "hft"`` payload of a :class:`vietquant.hft.HftResult`.

    ``asset`` is the :class:`~vietquant.hft.HftAsset` of the run: it converts ticks to prices and
    lots to shares.  Equity is the exchange-truth mark at the recording interval; fills are
    plotted on the mid price of the same samples; order rows give entry latency (local send to
    exchange arrival), queue ahead on arrival and wait from resting to the first fill.
    """
    if not result.samples:
        raise ValueError("the result has no equity samples: set record_interval_ns on the run")
    from vietquant.hft.orders import Status

    tick, lot = asset.tick_size, asset.lot_size
    samples = result.samples
    equity = {
        "t": [s[0] // _NS_PER_MS for s in samples],
        "value": [float(e) for e in result.equity],
        "position": [float(s[1] * lot) for s in samples],
        "mid": [None if s[3] is None else float(s[3]) for s in samples],
    }
    fills = result.fills
    fill_block = {
        "t": [f.exch_ts // _NS_PER_MS for f in fills],
        "side": ["buy" if f.side > 0 else "sell" for f in fills],
        "price": [float(Decimal(f.price) * tick) for f in fills],
        "qty": [float(f.qty * lot) for f in fills],
        "maker": [bool(f.maker) for f in fills],
        "fee": [float(f.fee) for f in fills],
        "order_id": [int(f.order_id) for f in fills],
    }
    rows = result.orders
    order_block = {
        "order_id": [int(r[0]) for r in rows],
        "side": ["buy" if r[1] > 0 else "sell" for r in rows],
        "status": [Status(r[5]).name.lower() for r in rows],
        "qty": [float(r[3] * lot) for r in rows],
        "executed": [float(r[4] * lot) for r in rows],
        "sent_ms": [r[6] / _NS_PER_MS for r in rows],
        "entry_latency_us": [
            (r[7] - r[6]) / 1_000 if r[7] >= 0 and r[6] >= 0 else None for r in rows
        ],
        "queue_ahead": [_opt(r[11]) if r[8] >= 0 else None for r in rows],
        "wait_ms": [(r[9] - r[8]) / _NS_PER_MS if r[8] >= 0 and r[9] >= 0 else None for r in rows],
    }
    stats = {
        k: float(v) if isinstance(v, Decimal) else v
        for k, v in result.stats.items()
        if not isinstance(v, bool)
    }
    s = result.stats
    metrics = [
        _metric("pnl", "Profit and loss", float(s["pnl"]), "money"),
        _metric("return", "Return on initial cash", s.get("return"), "pct"),
        _metric("sharpe", "Sharpe", s.get("sharpe"), "ratio"),
        _metric("max_drawdown", "Max drawdown", float(s["max_drawdown"]), "money"),
        _metric("fills", "Fills", s["num_fills"], "int"),
        _metric("maker_fills", "Maker fills", s["maker_fills"], "int"),
        _metric("fill_ratio", "Orders with a fill", s.get("fill_ratio"), "pct"),
        _metric("qty_fill_ratio", "Size filled", s.get("qty_fill_ratio"), "pct"),
        _metric("fees", "Fees (negative = rebate)", float(s["fees"]), "money"),
        _metric("max_position", "Peak position", float(s["max_abs_position_lots"] * lot), "num"),
    ]
    t0, t1 = equity["t"][0], equity["t"][-1]
    seconds = (t1 - t0) / 1000
    return {
        "kind": "hft",
        "title": title,
        "subtitle": subtitle
        or " \u00b7 ".join(
            [
                asset.symbol,
                f"tick {tick.normalize():f}",
                f"{_fmt_count(int(s['events_processed']))} events",
                f"{seconds:,.1f} s of market time",
                f"{_fmt_count(len(samples))} equity samples",
            ]
        ),
        "generated_at": _stamp(),
        "warnings": [HFT_WARNING],
        "metrics": metrics,
        "run": {
            "symbol": asset.symbol,
            "tick_size": float(tick),
            "lot_size": float(lot),
            "multiplier": float(asset.multiplier),
            "currency": currency,
            "events": int(s["events_processed"]),
            "start_ms": int(s["start_ts"]) // _NS_PER_MS,
            "end_ms": int(s["end_ts"]) // _NS_PER_MS,
        },
        "equity": equity,
        "fills": fill_block,
        "orders": order_block,
        "stats": {k: _json_safe(v) for k, v in stats.items()},
    }


# ---------------------------------------------------------------------------- event study


def event_study_payload(
    result: EventStudyResult,
    *,
    model: str | None = None,
    title: str = "Event study",
    subtitle: str | None = None,
) -> dict[str, Any]:
    """The ``kind = "event_study"`` payload of a :func:`vietquant.research.event_study.event_study`
    result: per group the mean cumulative abnormal return with its bootstrap interval by offset,
    the average abnormal return, and the distribution of event-level CARs.  ``model`` names the
    expected-return model for the provenance line (the result does not store it)."""
    table = result.table
    groups: dict[str, dict[str, list[Any]]] = {}
    cols = (
        "offset",
        "avg_ar",
        "ar_t_stat",
        "car",
        "se",
        "t_stat",
        "p_value",
        "ci_low",
        "ci_high",
        "n",
    )
    for row in table.rows():
        g = groups.setdefault(str(row["group"]), {c: [] for c in cols})
        for c in cols:
            g[c].append(int(row[c]) if c in ("offset", "n") else _opt(row[c]))
    if not groups:
        raise ValueError("the event study has no rows")
    group_list = [{"name": name, **data} for name, data in groups.items()]
    events = result.events
    event_block = {
        "symbol": [str(v) for v in _col(events, "symbol")],
        "t": [_ms(v) for v in _col(events, "ts")],
        "group": [str(v) for v in _col(events, "group")],
        "car": _opt_list(_col(events, "car")),
    }
    offsets = group_list[0]["offset"]
    lo, hi = min(offsets), max(offsets)
    metrics: list[dict[str, Any]] = [
        _metric("events", "Events used", len(event_block["car"]), "int"),
        _metric("skipped", "Events skipped", len(result.skipped), "int"),
        _metric("groups", "Groups", len(group_list), "int"),
    ]
    main = group_list[0]
    last = len(main["offset"]) - 1
    metrics += [
        _metric("car_end", f"CAR at offset {main['offset'][last]}", main["car"][last], "pct"),
        _metric(
            "t_end",
            f"CAR t-statistic at offset {main['offset'][last]}",
            main["t_stat"][last],
            "ratio",
        ),
        _metric(
            "p_end", f"CAR p-value at offset {main['offset'][last]}", main["p_value"][last], "ratio"
        ),
    ]
    skipped = [
        [str(s), str(_ms(t)) if not isinstance(t, datetime) else t.isoformat(), str(r)]
        for s, t, r in result.skipped
    ]
    warnings = [EVENT_WARNING]
    if result.skipped:
        reasons = sorted({s[2] for s in skipped})
        warnings.append(f"{len(skipped)} events could not be measured ({'; '.join(reasons)}).")
    return {
        "kind": "event_study",
        "title": title,
        "subtitle": subtitle
        or " \u00b7 ".join(
            [
                *([f"{model} model"] if model else []),
                f"window {lo} to {hi} bars",
                f"{_fmt_count(len(event_block['car']))} events",
                f"{len(group_list)} group{'s' if len(group_list) != 1 else ''}",
            ]
        ),
        "generated_at": _stamp(),
        "warnings": warnings,
        "metrics": metrics,
        "model": model,
        "window": [lo, hi],
        "groups": group_list,
        "events": event_block,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------- allocations

DEFAULT_ALLOCATIONS = (
    "equal_weight",
    "inverse_volatility",
    "min_variance",
    "risk_parity",
    "hrp",
    "herc",
    "nco",
)
FRONTIER_MEASURES = ("variance", "cvar", "mad", "semi_variance")
MEASURE_LABELS = {
    "variance": "volatility",
    "cvar": "CVaR 95%",
    "mad": "mean absolute deviation",
    "semi_variance": "semi-variance",
}


def _scenario_frontier(
    rows: Sequence[Sequence[float]],
    mu: Sequence[float],
    measure: str,
    constraints: Any,
    points: int,
    periods: float,
    names: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    """Minimum-risk portfolios for ``points`` return targets from the minimum-risk portfolio to the
    highest return the constraints allow; risk in per-period units of the measure."""
    from vietquant.portfolio import sample_covariance
    from vietquant.portfolio.meanrisk import mean_risk
    from vietquant.portfolio.riskmeasures import portfolio_risk

    label = MEASURE_LABELS[measure]
    base = mean_risk(rows, measure, "min_risk", mu=mu, constraints=constraints, names=names)
    lo = sum(w * m for w, m in zip(base.weights, mu, strict=True))
    # a tracking-error limit of a scenario measure is about the scenario covariance
    targets, top = _frontier_targets(sample_covariance(rows), mu, constraints, lo, points, names)
    warnings: list[str] = []
    if top < max(mu) - 1e-9 * abs(max(mu)):
        warnings.append(
            f"The {label} frontier ends at {top * periods:.1%} expected return, the highest the "
            "constraints allow."
        )
    risk: list[float] = []
    ret: list[float] = []
    failed = ""
    for target in targets:
        try:
            alloc = mean_risk(
                rows, measure, "min_risk", mu=mu, min_return=target, constraints=constraints,
                names=names,
            )  # fmt: skip
        except ValueError as exc:
            failed = str(exc)
            continue
        if not alloc.converged:
            failed = "; ".join(alloc.notes) or "the solver did not converge"
            continue
        risk.append(portfolio_risk(measure, alloc.weights, rows))
        ret.append(sum(w * m for w, m in zip(alloc.weights, mu, strict=True)))
    if failed:
        warnings.append(
            f"The {label} frontier: {len(targets) - len(ret)} of {len(targets)} points could not "
            f"be computed: {failed}"
        )
    _never_falling(risk, ret)
    return {"risk": risk, "return": [r * periods for r in ret]}, warnings


def portfolio_opt_payload(
    returns: Any,
    allocations: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    covariance: str = "ledoit_wolf",
    mu: Sequence[float] | None = None,
    frontier_measures: Sequence[str] = ("variance", "cvar"),
    frontier_points: int = 15,
    linkage_method: str = "ward",
    constraints: Any = None,
    periods_per_year: int = 252,
    title: str = "Portfolio optimisation",
    subtitle: str | None = None,
) -> dict[str, Any]:
    """The ``kind = "portfolio_opt"`` payload: allocations, risk contributions, frontiers, tree.

    ``returns`` is anything :func:`vietquant.portfolio.as_returns` accepts.  ``allocations`` are
    :class:`~vietquant.portfolio.Allocation` objects (a mapping gives them display names; a
    sequence uses each ``method``); by default the optimisers of :data:`DEFAULT_ALLOCATIONS`
    run on ``returns``.  Every allocation's weights, Euler risk contributions under its own
    measure family (volatility here) and annualised volatility/return are reported.  A frontier is
    drawn per measure in ``frontier_measures`` (``variance``, ``cvar``, ``mad``,
    ``semi_variance``); ``cvar`` and the others are per-period figures.  The asset tree
    (Pearson distance, ``linkage_method``) is always attached for the dendrogram and the
    seriated correlation matrix, and shown with HERC/NCO cluster cuts when present.
    """
    from vietquant.portfolio import (
        cov_to_corr,
        mean_returns,
        optimize,
        portfolio_volatility,
        risk_contributions,
    )
    from vietquant.portfolio.covariance import as_returns
    from vietquant.portfolio.estimators import estimate_covariance_ext
    from vietquant.portfolio.hierarchical import (
        cut_tree,
        distance_matrix,
        herc,
        leaf_order,
        linkage,
        nco,
    )
    from vietquant.portfolio.riskmeasures import portfolio_risk

    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year < 1
    ):
        raise ValueError("periods_per_year must be a positive integer")
    if frontier_points < 2:
        raise ValueError("frontier_points must be at least 2")
    unknown = sorted(set(frontier_measures) - set(FRONTIER_MEASURES))
    if unknown:
        raise ValueError(f"frontier_measures must come from {FRONTIER_MEASURES}, got {unknown}")
    names, rows = as_returns(returns)
    n = len(names)
    if n < 3:
        raise ValueError("a portfolio optimisation dashboard needs at least three assets")
    cov = estimate_covariance_ext(rows, covariance)
    mean = list(mu) if mu is not None else mean_returns(rows)
    if len(mean) != n:
        raise ValueError("mu must have one value per asset")
    ppy = float(periods_per_year)

    if allocations is None:
        built = []
        for method in DEFAULT_ALLOCATIONS:
            if method == "herc":
                built.append(herc(rows, names=names, linkage_method=linkage_method))
            elif method == "nco":
                built.append(nco(rows, names=names))
            else:
                built.append(optimize(method, cov, mu=mean, constraints=constraints, names=names))
        items = [(a.method, a) for a in built]
    elif isinstance(allocations, Mapping):
        items = [(str(k), v) for k, v in allocations.items()]
    else:
        items = [(a.method, a) for a in allocations]
    if not items or len({k for k, _ in items}) != len(items):
        raise ValueError("allocations must be non-empty with distinct names")
    for label, alloc in items:
        if tuple(alloc.names) != tuple(names):
            raise ValueError(f"allocation {label!r} is not over the return columns {list(names)}")

    entries = []
    for label, alloc in items:
        w = [float(v) for v in alloc.weights]
        vol = portfolio_volatility(w, cov) * math.sqrt(ppy)
        entries.append(
            {
                "name": label,
                "method": alloc.method,
                "weights": w,
                "risk_contributions": [float(v) for v in risk_contributions(w, cov)],
                "volatility": vol,
                "expected_return": sum(a * b for a, b in zip(w, mean, strict=True)) * ppy,
                "effective_n": 1.0 / sum(v * v for v in w) if any(w) else None,
                "converged": bool(alloc.converged),
                "notes": [str(x) for x in alloc.notes],
            }
        )

    frontiers = []
    warnings = [ALLOCATION_WARNING]
    for measure in frontier_measures:
        if measure == "variance":
            line, notes = _frontier(cov, mean, constraints, frontier_points, ppy, names)
            line = {"risk": line["volatility"], "return": line["return"]}
            points = [(e["name"], e["volatility"], e["expected_return"]) for e in entries]
        else:
            try:
                line, notes = _scenario_frontier(
                    rows, mean, measure, constraints, frontier_points, ppy, names
                )
            except ValueError as exc:
                warnings.append(
                    f"The {MEASURE_LABELS[measure]} frontier could not be computed: {exc}"
                )
                continue
            points = [
                (
                    label,
                    portfolio_risk(measure, alloc.weights, rows),
                    sum(a * b for a, b in zip(alloc.weights, mean, strict=True)) * ppy,
                )
                for label, alloc in items
            ]
        warnings += notes
        if not line["risk"]:
            continue
        frontiers.append(
            {
                "measure": measure,
                "label": MEASURE_LABELS[measure],
                "annualised": measure == "variance",
                **line,
                "points": [{"name": n_, "risk": r, "return": g} for n_, r, g in points],
            }
        )

    dist = distance_matrix(rows, "pearson")
    merges = linkage(dist, linkage_method)
    order = leaf_order(merges, n)
    cut_k = next((int(a.info["n_clusters"]) for _, a in items if "n_clusters" in a.info), None)
    cut_from = next((label for label, a in items if "n_clusters" in a.info), None)
    cut = cut_tree(merges, n, max(1, min(n, cut_k))) if cut_k else None
    corr, vols = cov_to_corr(cov)
    calm = min(entries, key=lambda e: e["volatility"])
    metrics = [
        _metric("assets", "Assets", n, "int"),
        _metric("observations", "Observations", len(rows), "int"),
        _metric("allocations", "Allocations", len(entries), "int"),
        _metric("min_volatility", "Lowest volatility", calm["volatility"], "pct"),
        _metric(
            "max_weight", "Largest single weight", max(max(e["weights"]) for e in entries), "pct"
        ),
        _metric("clusters", "Clusters cut", cut_k, "int"),
    ]
    return {
        "kind": "portfolio_opt",
        "title": title,
        "subtitle": subtitle
        or " \u00b7 ".join(
            [
                f"{n} assets",
                f"{len(rows)} periods",
                f"{covariance} covariance",
                f"{linkage_method} linkage on correlation distance",
                f"annualised with {periods_per_year} periods",
            ]
        ),
        "generated_at": _stamp(),
        "warnings": warnings,
        "metrics": metrics,
        "assets": list(names),
        "periods_per_year": periods_per_year,
        "covariance": covariance,
        "allocations": entries,
        "frontiers": frontiers,
        "tree": {
            "linkage": linkage_method,
            "distance": "pearson",
            "order": order,
            "merges": [
                {"left": m.left, "right": m.right, "height": float(m.height), "size": m.size}
                for m in merges
            ],
            "clusters": cut,
            "clusters_from": cut_from,
        },
        "correlation": {
            "assets": [names[i] for i in order],
            "matrix": [[float(corr[i][j]) for j in order] for i in order],
        },
        "volatility": [float(v) * math.sqrt(ppy) for v in vols],
    }
