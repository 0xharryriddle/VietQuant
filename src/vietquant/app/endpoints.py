"""Research and tick-level runs of the local app: optimise, factors, portfolios and HFT.

Each function takes the :class:`~vietquant.app.server.AppServer` (for the workspace and the heavy
job gate) and a JSON configuration, validates it against the limits below, and returns
``{"summary": ..., "payload": ...}`` (the dashboard payload plus the figures the page quotes in its
run statement).  Expected failures raise :class:`ApiError` with a message the page can show.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant import analytics as va
from vietquant import lab
from vietquant.app.errors import ApiError
from vietquant.data.spec import load_data
from vietquant.distribution import AgentsNotInstalled, needs_agents
from vietquant.viz.provenance import attach_data_provenance

if TYPE_CHECKING:
    from vietquant.app.server import AppServer

MAX_OPT_TRIALS = 200
MAX_OPT_WORKERS = 4
MAX_OPT_DIMS = 8
MAX_OPT_SECONDS = 120.0
MAX_OPT_WORK = 400  # trials summed over walk-forward folds
MAX_OPT_PERIODS = 5_000
MAX_OPT_SYMBOLS = 16
MAX_FACTOR_PERIODS = 5_000
MAX_FACTOR_SYMBOLS = 64
MAX_MINE_CANDIDATES = 400  # rounds x batch
MAX_PORTFOLIO_PERIODS = 5_000
MAX_PORTFOLIO_SYMBOLS = 40
MAX_PORTFOLIO_LOOKBACK = 1_000
MAX_HFT_DURATION_S = 300.0
MAX_HFT_DEPTH = 50
MIN_HFT_SNAPSHOT_MS = 10
MIN_HFT_RECORD_NS = 10_000_000

_STUDY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,63}")

SAMPLER_INFO: dict[str, str] = {
    "grid": "Tries every combination of the levels you give. Thorough, but the count multiplies.",
    "random": "Draws parameter sets at random. A strong baseline for any number of settings.",
    "lhs": "Latin hypercube: random draws spread evenly over each range, none wasted in a clump.",
    "halving": "Successive halving: tries many sets on little data, then keeps the best on more.",
    "hyperband": "Hyperband: runs several halving schedules, so it neither over- nor under-prunes.",
    "tpe": "Tree-structured Parzen estimator: favours regions where earlier trials scored well.",
    "gp": "Gaussian process: fits a smooth model of the score and tries the most promising point.",
    "genetic": "Genetic: keeps the best sets, mixes and mutates them into the next generation.",
    "cmaes": "CMA-ES: adapts a search distribution to the score surface. Suits smooth ranges.",
}
SAMPLER_ORDER = ("grid", "random", "lhs", "tpe", "gp", "hyperband", "genetic", "cmaes", "halving")


def _sampler_names() -> list[str]:
    """Samplers the optimize page offers: the built-ins in display order, then plugged-in ones."""
    from vietquant.research.search import SAMPLERS, samplers

    live = samplers.names()
    return [*(n for n in SAMPLER_ORDER if n in live), *(n for n in live if n not in SAMPLERS)]


def _sampler_summary(name: str) -> str:
    from vietquant.research.search import samplers

    if name in SAMPLER_INFO:
        return SAMPLER_INFO[name]
    doc = (samplers.get(name).__doc__ or "").strip()
    return doc.splitlines()[0] if doc else f"Plugged-in sampler {name}."


OBJECTIVE_METRICS = (
    "sharpe",
    "sortino",
    "calmar",
    "cagr",
    "total_return",
    "max_drawdown",
    "volatility",
    "profit_factor",
    "win_rate",
    "expectancy",
)
FACTOR_PROPOSERS = {
    "grammar_random": "Builds new expressions at random from the operator grammar.",
    "mutate": "Edits the best expressions found so far, swapping operators, windows and fields.",
}
FACTOR_METRICS = {
    "rank_ic": "Mean rank correlation between the factor and the next return.",
    "ic_ir": "Mean rank IC divided by its standard deviation across dates.",
    "sharpe": "Sharpe ratio of the long-short quantile portfolio.",
}
PORTFOLIO_METHODS = {
    "min_variance": "Minimum variance: the lowest-volatility mix under the constraints.",
    "mean_risk": "Mean-risk: minimises a chosen risk measure on historical scenarios.",
    "risk_parity": "Risk parity: every asset contributes equally to total risk.",
    "hrp": "Hierarchical risk parity: splits weight down a tree of similar assets.",
    "herc": "HERC: equal risk contribution between clusters of similar assets.",
    "nco": "Nested clustered optimisation: optimises inside clusters, then between them.",
}
PORTFOLIO_MEASURES = (
    "cvar",
    "mad",
    "cdar",
    "semi_mad",
    "variance",
    "std",
    "semi_variance",
    "worst",
    "mdd",
    "add",
    "ulcer",
    "gmd",
    "evar",
    "flpm",
    "slpm",
)
HFT_QUEUES = {
    "risk_averse": "Risk averse: the order is behind everything resting at its price.",
    "front": "Front: the order moves up the queue with every cancel at the price.",
    "strict": "Strict: the order fills only when the price trades through its level.",
    "prob": "Probabilistic: cancels ahead are shared with the order by a probability rule.",
    "l3": "Level 3 FIFO: follows individual orders; needs a market-by-order tape.",
}
HFT_LATENCIES = {
    "constant": "Constant: the same delay on the way to the exchange and back.",
    "feed": "From the feed: delay scales with the feed's own latency in a rolling window.",
    "cubic": "Cubic: a floor plus seeded jitter that grows in busy moments.",
}
HFT_EXCHANGES = {
    "no_partial": "No partial fills: an order fills only when its whole size can trade.",
    "partial": "Partial fills: an order takes whatever size has traded at its price.",
    "partial_capped": "Partial, capped: partial fills limited to the size traded at the price.",
}


def _portfolio_choices() -> tuple[dict[str, str], list[str], list[str]]:
    """Methods, risk measures and covariance estimators the portfolio page accepts: the tables
    above without the names that are switched off, plus plugged-in optimizers and covariance
    estimators.  Plugged-in risk measures are left out because the page uses the measure only
    in ``mean_risk``, which needs a built-in one."""
    from vietquant.portfolio.estimators import COVARIANCE_METHODS_EXT, covariance_estimators
    from vietquant.portfolio.meanrisk import SCENARIO_OPTIMIZERS
    from vietquant.portfolio.optimize import OPTIMIZERS, optimizers
    from vietquant.portfolio.riskmeasures import risk_measures

    on = optimizers.names()
    methods = {n: s for n, s in PORTFOLIO_METHODS.items() if n in ("herc", "nco") or n in on}
    builtin = {*OPTIMIZERS, *SCENARIO_OPTIMIZERS, *PORTFOLIO_METHODS}
    methods.update({n: "Plug-in optimiser." for n in on if n not in builtin})
    on = risk_measures.names()
    measures = [n for n in PORTFOLIO_MEASURES if n in on]
    on = covariance_estimators.names()
    covariance = [n for n in COVARIANCE_METHODS_EXT if n in on]
    covariance += [n for n in on if n not in COVARIANCE_METHODS_EXT]
    return methods, measures, covariance


def catalog_extras() -> dict[str, Any]:
    """Names and one-line explanations the new pages build their controls from."""
    from vietquant.backtest.boards import OMS_MODES
    from vietquant.backtest.orders import INTRABAR_POLICIES, TRAIL_UPDATES
    from vietquant.portfolio.hierarchical import LINKAGES
    from vietquant.research.mining import METRICS
    from vietquant.research.search import LOSSES

    samplers = _sampler_names()
    methods, measures, covariance = _portfolio_choices()
    return {
        "intrabar_policies": list(INTRABAR_POLICIES),
        "trail_updates": list(TRAIL_UPDATES),
        "oms_modes": list(OMS_MODES),
        "fill_policies": [
            {"name": "touch", "params": {}},
            {"name": "through", "params": {"through_ticks": 1}},
            {"name": "prob", "params": {"p": 0.5, "seed": 0}},
            {"name": "queue", "params": {"queue_ratio": 1, "perc": 1}},
        ],
        "participation_types": ["market", "limit", "at_open", "at_close", "mtl"],
        "optimize": {
            "samplers": [{"name": n, "summary": _sampler_summary(n)} for n in samplers],
            "metrics": list(OBJECTIVE_METRICS),
            "losses": [n for n in LOSSES if n not in OBJECTIVE_METRICS],
        },
        "factor": {
            "proposers": [{"name": n, "summary": s} for n, s in FACTOR_PROPOSERS.items()],
            "metrics": [{"name": n, "summary": FACTOR_METRICS[n]} for n in METRICS],
        },
        "portfolio": {
            "methods": [{"name": n, "summary": s} for n, s in methods.items()],
            "measures": measures,
            "covariance": covariance,
            "linkages": list(LINKAGES),
            "allocation_methods": ["greedy", "lp", "exact"],
        },
        "hft": {
            "queues": [{"name": n, "summary": s} for n, s in HFT_QUEUES.items()],
            "latencies": [{"name": n, "summary": s} for n, s in HFT_LATENCIES.items()],
            "exchanges": [{"name": n, "summary": s} for n, s in HFT_EXCHANGES.items()],
        },
    }


def limits() -> dict[str, Any]:
    return {
        "opt_max_trials": MAX_OPT_TRIALS,
        "opt_max_workers": MAX_OPT_WORKERS,
        "opt_max_dims": MAX_OPT_DIMS,
        "opt_max_seconds": MAX_OPT_SECONDS,
        "opt_max_work": MAX_OPT_WORK,
        "factor_max_candidates": MAX_MINE_CANDIDATES,
        "portfolio_max_symbols": MAX_PORTFOLIO_SYMBOLS,
        "portfolio_max_lookback": MAX_PORTFOLIO_LOOKBACK,
        "hft_max_duration_s": MAX_HFT_DURATION_S,
        "hft_max_depth": MAX_HFT_DEPTH,
        "hft_min_snapshot_ms": MIN_HFT_SNAPSHOT_MS,
        "ask_max_chars": MAX_ASK_CHARS,
        "ask_max_trials": MAX_ASK_TRIALS,
    }


# ---------------------------------------------------------------------------- validation helpers


def _invalid(message: str, field: str | None = None) -> ApiError:
    return ApiError(400, "invalid_config", message, field)


def _object(value: object, name: str, allowed: set[str], required: set[str] = frozenset()) -> dict:  # type: ignore[assignment]
    if not isinstance(value, dict):
        raise _invalid(f"{name} must be a JSON object.")
    extra = sorted(set(value) - allowed)
    if extra:
        raise _invalid(f"{name} has unknown settings {extra}; allowed: {sorted(allowed)}.")
    missing = sorted(required - set(value))
    if missing:
        raise _invalid(f"{name} needs {missing}.")
    return value


def _number(
    obj: Mapping[str, Any],
    key: str,
    default: float | int | None,
    low: float,
    high: float,
    *,
    integer: bool = False,
    where: str = "",
) -> Any:
    value = obj.get(key, default)
    label = f"{where}{key}"
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _invalid(f"{label} must be a number.", label)
    if integer and (isinstance(value, float) and not value.is_integer()):
        raise _invalid(f"{label} must be a whole number.", label)
    if not math.isfinite(value) or not low <= value <= high:
        shown = f"{low:g} to {high:g}"
        raise _invalid(
            f"{label} must be {'a whole number ' if integer else ''}from {shown}.", label
        )
    return int(value) if integer else float(value)


def _title(body: Mapping[str, Any], default: str) -> str:
    title = body.get("title", default)
    if not isinstance(title, str) or len(title) > 160:
        raise _invalid("title must be text of at most 160 characters.", "title")
    return title.strip() or default


def _choice(obj: Mapping[str, Any], key: str, default: str, options: Any, where: str = "") -> str:
    value = obj.get(key, default)
    if not isinstance(value, str) or value not in options:
        raise _invalid(f"{where}{key} must be one of {sorted(options)}.", f"{where}{key}")
    return value


def _study_name(body: Mapping[str, Any], key: str = "study") -> str | None:
    name = body.get(key)
    if name is None or name == "":
        return None
    if not isinstance(name, str) or not _STUDY_RE.fullmatch(name):
        raise _invalid(
            "study must be 1 to 64 letters, digits, spaces, dots, dashes or underscores.", key
        )
    return name


def open_study(app: AppServer, name: str, hypothesis: str) -> Any:
    from vietquant.research.study import Study

    return Study.open(name, path=app.studies_path, hypothesis=hypothesis)


def _resolve_csv(app: AppServer, data: dict) -> None:
    try:
        app.resolve_csv({"data": data})
    except lab.LabConfigError as exc:
        raise _invalid(str(exc), "data") from None


def _check_data(app: AppServer, data: object, *, max_periods: int, max_symbols: int) -> dict:
    """A ``{"synthetic": ...}`` or ``{"csv": name}`` data spec inside the app's limits."""
    spec = _object(data, "data", {"synthetic", "csv"})
    if len(spec) != 1:
        raise _invalid("data needs exactly one of synthetic or csv.", "data")
    _resolve_csv(app, spec)
    synthetic = spec.get("synthetic")
    if synthetic is not None:
        if not isinstance(synthetic, dict):
            raise _invalid("data.synthetic must be a JSON object.", "data")
        periods = synthetic.get("periods")
        if isinstance(periods, int) and periods > max_periods:
            raise _invalid(
                f"The app runs at most {max_periods:,} synthetic bars here.",
                "data.synthetic.periods",
            )
        symbols = synthetic.get("symbols")
        if isinstance(symbols, list) and len(symbols) > max_symbols:
            raise _invalid(
                f"The app runs at most {max_symbols} symbols here.", "data.synthetic.symbols"
            )
    return spec


def _load(app: AppServer, spec: dict) -> Any:
    return load_data(spec, base_dir=app.workspace)


def _expected(exc: Exception) -> ApiError:
    return _invalid(str(exc))


def _research_errors() -> tuple[type[Exception], ...]:
    from vietquant.experiments import ExperimentError
    from vietquant.research.optimize import OptimizeError
    from vietquant.research.search import SearchError
    from vietquant.research.splitter import SplitterError
    from vietquant.research.study import StudyError

    return (OptimizeError, SearchError, SplitterError, StudyError, ExperimentError)


# ---------------------------------------------------------------------------- optimise


def _space_names(space: object) -> list[str]:
    if not isinstance(space, dict) or not space:
        raise _invalid("space must list at least one parameter to search.", "space")
    from vietquant.research.search import SearchError, check_untrusted_spec

    try:
        check_untrusted_spec(space)
    except SearchError as exc:
        raise _invalid(str(exc), "space") from None
    dims = space.get("params") if isinstance(space.get("params"), dict) else space
    if not 1 <= len(dims) <= MAX_OPT_DIMS:
        raise _invalid(f"Search 1 to {MAX_OPT_DIMS} parameters at a time.", "space")
    derived = space.get("derived") if isinstance(space.get("params"), dict) else None
    for name in [*dims, *(derived if isinstance(derived, dict) else ())]:
        try:
            lab.check_search_name(name)
        except lab.LabConfigError:
            raise _invalid(
                f"{name!r} cannot be searched; data, files and studies are fixed.", "space"
            ) from None
    return list(dims)


def optimize_run(app: AppServer, config: object) -> dict[str, Any]:
    """Parameter search, or a walk-forward optimisation when ``walk_forward`` is given."""
    from vietquant.research.optimize import (
        LabEvaluator,
        apply_params,
        optimize,
        walk_forward_optimize,
    )
    from vietquant.research.search import Space, make_objective, samplers
    from vietquant.research.splitter import Splitter
    from vietquant.viz import optimization_payload

    body = _object(
        config,
        "optimize",
        {
            "title", "config", "space", "sampler", "trials", "workers", "seed", "objective",
            "min_trades", "walk_forward", "study",
        },
        {"config", "space"},
    )  # fmt: skip
    base = body["config"]
    if not isinstance(base, dict) or "data" not in base or "strategy" not in base:
        raise _invalid("config must be a backtest configuration with data and strategy.", "config")
    base = {k: v for k, v in base.items() if k not in ("sweep", "study")}
    _check_data(app, base["data"], max_periods=MAX_OPT_PERIODS, max_symbols=MAX_OPT_SYMBOLS)
    try:
        safe_base = app.guard_config(base)
    except lab.LabConfigError as exc:
        raise _invalid(str(exc), "config") from None
    names = _space_names(body["space"])
    sampler = _choice(body, "sampler", "random", samplers.names())
    trials = _number(body, "trials", 40, 1, MAX_OPT_TRIALS, integer=True)
    workers = _number(body, "workers", 1, 1, MAX_OPT_WORKERS, integer=True)
    seed = _number(body, "seed", 0, 0, 2**32 - 1, integer=True)
    min_trades = _number(body, "min_trades", None, 0, 100_000, integer=True) or None
    objective = body.get("objective", "sharpe")
    if not isinstance(objective, str) or not 1 <= len(objective) <= 40:
        raise _invalid("objective must be a metric or loss name.", "objective")
    walk = body.get("walk_forward")
    title = _title(body, "Parameter search")
    study_name = _study_name(body)
    study = None if study_name is None else open_study(app, study_name, "vietquant app optimize")

    def build() -> dict[str, Any]:
        try:
            Space.from_spec(body["space"])
            make_objective(objective, min_trades=min_trades)
            evaluator = LabEvaluator(safe_base, base_dir=app.workspace, guard=app.search_guard())
            common: dict[str, Any] = {
                "sampler": sampler,
                "n_trials": trials,
                "objective": objective,
                "workers": workers,
                "engine": "process" if workers > 1 else "serial",
                "study": study,
                "seed": seed,
                "timeout": MAX_OPT_SECONDS,
                "min_trades": min_trades,
            }
            result = walk_result = None
            if walk is not None:
                spec = _object(
                    walk, "walk_forward", {"train", "test", "step", "anchored", "purge", "embargo"},
                    {"train", "test"},
                )  # fmt: skip
                anchored = spec.get("anchored", False)
                if not isinstance(anchored, bool):
                    raise _invalid("walk_forward.anchored must be true or false.")
                splitter = Splitter.rolling(
                    _number(spec, "train", None, 2, 100_000, integer=True, where="walk_forward."),
                    _number(spec, "test", None, 1, 100_000, integer=True, where="walk_forward."),
                    _number(spec, "step", None, 1, 100_000, integer=True, where="walk_forward."),
                    purge=_number(spec, "purge", 0, 0, 10_000, integer=True, where="walk_forward."),
                    embargo=_number(
                        spec, "embargo", 0, 0, 10_000, integer=True, where="walk_forward."
                    ),
                    anchored=anchored,
                )  # fmt: skip
                folds = len(splitter.split(list(evaluator.timeline())))
                if folds * trials > MAX_OPT_WORK:
                    raise _invalid(
                        f"{folds} folds of {trials} trials is {folds * trials} backtests; the app "
                        f"runs at most {MAX_OPT_WORK}. Lower the trials or widen the test window."
                    )
                walk_result = walk_forward_optimize(evaluator, body["space"], splitter, **common)
                last = walk_result.folds[-1].params
            else:
                result = optimize(evaluator, body["space"], **common)
                last = result.best_params
        except _research_errors() as exc:
            raise _expected(exc) from None
        payload = optimization_payload(result, walk_forward=walk_result, study=study, title=title)
        attach_data_provenance(payload, base["data"])
        best_config = apply_params(base, last)
        summary: dict[str, Any] = {
            "objective": payload["objective"],
            "sampler": payload["sampler"],
            "parameters": names,
            "study": payload["study"],
            "best_config": best_config,
            "best_params": last,
            "walk_forward": walk_result is not None,
        }
        if result is not None:
            summary |= {
                "best_score": result.best_score,
                "n_trials": result.n_trials,
                "n_evaluated": result.n_evaluated,
                "n_cached": result.n_cached,
                "n_invalid": result.n_invalid,
                "timed_out": result.timed_out,
                "elapsed": result.elapsed,
            }
        else:
            assert walk_result is not None
            summary |= {
                "n_trials": walk_result.n_trials,
                "folds": len(walk_result.folds),
                "selection_percentile": walk_result.selection_percentile,
                "oos_sharpe": walk_result.oos_metrics.get("sharpe"),
                "oos_return": walk_result.oos_metrics.get("total_return"),
            }
        return {"summary": summary, "payload": payload}

    return app.run_heavy(build)


# ---------------------------------------------------------------------------- factors


def _horizons(body: Mapping[str, Any]) -> list[int]:
    raw = body.get("horizons", [1, 5, 21])
    if not isinstance(raw, list) or not 1 <= len(raw) <= 5:
        raise _invalid("horizons must list 1 to 5 whole numbers of bars.", "horizons")
    out = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= 252:
            raise _invalid("Each period must be a whole number from 1 to 252.", "horizons")
        out.append(item)
    if len(set(out)) != len(out):
        raise _invalid("Periods must be distinct.", "horizons")
    return out


def _groups(raw: object) -> dict[str, str] | None:
    if raw in (None, {}):
        return None
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
    ):
        raise _invalid("groups must map each symbol to a group name.", "groups")
    return dict(raw)


def check_expression(expression: object, *, label: bool = False) -> dict[str, Any]:
    """Parse an expression; ``{"ok": false, "message": ...}`` carries the parser's own message."""
    from vietquant.features.expr import ExprError, compile_expr, compile_label

    if not isinstance(expression, str) or len(expression) > 2_000:
        return {"ok": False, "message": "Enter an expression of at most 2,000 characters."}
    try:
        expr = (compile_label if label else compile_expr)(expression)
    except ExprError as exc:
        return {"ok": False, "message": str(exc)}
    except RecursionError:
        return {"ok": False, "message": "The expression is nested too deeply."}
    lookback = expr.lookback
    return {
        "ok": True,
        "canonical": expr.canonical,
        "lookback": None if math.isinf(lookback) else int(lookback),
        "lookahead": int(expr.lookahead),
        "fields": sorted(expr.fields),
    }


def factor_check(config: object) -> dict[str, Any]:
    body = _object(config, "factor check", {"expression", "label"}, {"expression"})
    return check_expression(body["expression"], label=bool(body.get("label")))


def factor_table(data: Any, expr: Any, name: str, horizons: list[int], label: Any | None) -> Any:
    """Panel ``symbol, ts, <name>, fwd_ret_<h>...`` for ``factor_report``."""
    from vietquant.features.panel import compute_features
    from vietquant.tables import Table

    base = compute_features(data, ["returns:1"], horizons=horizons)
    values = {(r["symbol"], r["ts"]): r["value"] for r in expr.evaluate(data).rows()}
    columns: dict[str, list[Any]] = {
        "symbol": list(base["symbol"]),
        "ts": list(base["ts"]),
        name: [values.get(k) for k in zip(base["symbol"], base["ts"], strict=True)],
    }
    if label is None:
        for h in horizons:
            columns[f"fwd_ret_{h}"] = list(base[f"fwd_ret_{h}"])
    else:
        target = {(r["symbol"], r["ts"]): r["value"] for r in label.evaluate(data).rows()}
        columns[f"fwd_ret_{horizons[0]}"] = [
            target.get(k) for k in zip(base["symbol"], base["ts"], strict=True)
        ]
    return Table(columns, name="factor")


def _factor_report(app: AppServer, body: Mapping[str, Any], expression: str) -> dict[str, Any]:
    from vietquant.features import factor_report
    from vietquant.features.expr import compile_expr, compile_label
    from vietquant.viz import factor_payload

    quantiles = _number(body, "quantiles", 5, 2, 10, integer=True)
    horizons = _horizons(body)
    label_text = body.get("label")
    if label_text in ("", None):
        label_text = None
    elif not isinstance(label_text, str):
        raise _invalid("label must be an expression.", "label")
    if label_text is not None and len(horizons) != 1:
        raise _invalid(
            "With a label expression enter one period: the bars the label looks ahead.", "horizons"
        )
    groups = _groups(body.get("groups"))
    check = check_expression(expression)
    if not check["ok"]:
        raise _invalid(check["message"], "expression")
    if label_text is not None:
        got = check_expression(label_text, label=True)
        if not got["ok"]:
            raise _invalid(got["message"], "label")
    spec = _check_data(
        app, body.get("data"), max_periods=MAX_FACTOR_PERIODS, max_symbols=MAX_FACTOR_SYMBOLS
    )
    data = _load(app, spec).data
    if len(data.symbols) < max(3, quantiles):
        raise _invalid(
            f"{quantiles} quantiles need at least {max(3, quantiles)} symbols; the data has "
            f"{len(data.symbols)}.",
            "quantiles",
        )
    if groups is not None:
        unknown = sorted(set(groups) - set(data.symbols))
        if unknown:
            raise _invalid(f"groups name symbols that are not in the data: {unknown}.", "groups")
    expr = compile_expr(expression)
    label = None if label_text is None else compile_label(label_text)
    table = factor_table(data, expr, expression, horizons, label)
    try:
        report = factor_report(
            table, expression, horizons=horizons, quantiles=quantiles, groups=groups, extended=True
        )
    except ValueError as exc:
        raise _invalid(str(exc)) from None
    payload = factor_payload(report, table=table, title=_title(body, f"Factor {expression}"))
    attach_data_provenance(payload, spec)
    summary = report.summary
    first = str(horizons[0])
    return {
        "summary": {
            "expression": check["canonical"],
            "symbols": len(data.symbols),
            "n_dates": summary["n_dates"],
            "horizon": horizons[0],
            "mean_ic": summary["mean_ic"].get(first),
            "ic_ir": summary["ic_ir"].get(first),
            "spread": summary["long_short_return"].get(first),
            "turnover": summary.get("mean_turnover"),
        },
        "payload": payload,
    }


def factor_eval(app: AppServer, config: object) -> dict[str, Any]:
    body = _object(
        config,
        "factor",
        {"title", "expression", "label", "data", "quantiles", "horizons", "groups"},
        {"expression", "data"},
    )
    expression = body["expression"]
    if not isinstance(expression, str):
        raise _invalid("Enter an expression.", "expression")
    return app.run_heavy(lambda: _factor_report(app, body, expression))


def factor_mine(app: AppServer, config: object) -> dict[str, Any]:
    from vietquant.research.mining import GrammarRandom, Mutator, mine
    from vietquant.viz.builders_research import study_eligibility

    body = _object(
        config,
        "mining",
        {
            "title", "data", "study", "proposer", "seed", "rounds", "batch", "depth", "metric",
            "horizon", "holdout", "min_names", "top", "groups",
        },
        {"data", "study"},
    )  # fmt: skip
    proposer_name = _choice(body, "proposer", "grammar_random", FACTOR_PROPOSERS)
    metric = _choice(body, "metric", "rank_ic", FACTOR_METRICS)
    seed = _number(body, "seed", 0, 0, 2**32 - 1, integer=True)
    rounds = _number(body, "rounds", 10, 1, MAX_MINE_CANDIDATES, integer=True)
    batch = _number(body, "batch", 8, 1, 16, integer=True)
    depth = _number(body, "depth", 3, 1, 4, integer=True)
    horizon = _number(body, "horizon", 1, 1, 60, integer=True)
    holdout = _number(body, "holdout", None, 0.05, 0.5)
    min_names = _number(body, "min_names", 5, 3, 64, integer=True)
    top = _number(body, "top", 10, 1, 25, integer=True)
    if rounds * batch > MAX_MINE_CANDIDATES:
        raise _invalid(
            f"{rounds} rounds of {batch} proposals is {rounds * batch} expressions; the app "
            f"scores at most {MAX_MINE_CANDIDATES}.",
            "rounds",
        )
    study_name = _study_name(body)
    if study_name is None:
        raise _invalid("Name the study that counts every expression tried.", "study")
    spec = _check_data(
        app, body["data"], max_periods=MAX_FACTOR_PERIODS, max_symbols=MAX_FACTOR_SYMBOLS
    )

    def build() -> dict[str, Any]:
        loaded = _load(app, spec)
        data = loaded.data
        # the app knows whether the bars are synthetic; mine() alone could not tell
        clock = va.resolve_periods_per_year(data.timeline, synthetic=loaded.source == "synthetic")
        study = open_study(app, study_name, "vietquant app factor mining")
        generator = GrammarRandom(seed, depth=depth, batch=batch)
        proposer = (
            generator
            if proposer_name == "grammar_random"
            else Mutator(
                seed,
                batch=batch,
                generator=GrammarRandom(seed + 1, depth=min(depth, 2), batch=batch),
            )
        )
        try:
            result = mine(
                study, data, proposer, rounds=rounds, metric=metric, horizon=horizon,
                holdout=holdout, min_names=min_names, top=top,
                periods_per_year=clock.periods_per_year,
            )  # fmt: skip
        except ValueError as exc:
            raise _invalid(str(exc)) from None
        report = result.report.to_dict()
        eligibility, eligibility_reasons = study_eligibility(report)
        rows = [dict(r) for r in result.leaderboard.rows()]
        best_payload = None
        if rows:
            try:
                best_payload = _factor_report(
                    app,
                    {
                        "data": spec,
                        "horizons": [horizon],
                        "quantiles": min(5, len(data.symbols)),
                        "groups": body.get("groups"),
                        "title": f"Best mined factor: {rows[0]['expr']}",
                    },
                    rows[0]["expr"],
                )["payload"]
            except ApiError:
                best_payload = None
        summary = {
            "study": study_name,
            "metric": metric,
            "proposer": proposer_name,
            "rounds": rounds,
            "n_recorded": result.n_recorded,
            "n_invalid": result.n_invalid,
            "n_duplicates": result.n_duplicates,
            "n_trials": result.n_trials,
            # the numerical label; eligibility says how far it may be relied on
            "verdict": report["verdict"],
            "eligibility": eligibility,
            "eligibility_reasons": eligibility_reasons,
            "deflated_sharpe": report.get("deflated_sharpe"),
            "pbo": report.get("pbo"),
            "holdout": holdout,
            "notes": list(result.notes) + list(report.get("notes", [])),
        }
        return {
            "summary": summary,
            "leaderboard": rows,
            "payload": best_payload,
        }

    return app.run_heavy(build)


# ---------------------------------------------------------------------------- portfolio


def _returns(
    data: Any, lookback: int | None
) -> tuple[list[str], list[list[float]], dict[str, float], list[int]]:
    """Simple returns on the dates every symbol has a bar, the last close per symbol and those
    dates (the clock of the returns)."""
    closes: dict[str, dict[int, float]] = {}
    for symbol in data.symbols:
        stamps, values = data.series(symbol, "close")
        closes[symbol] = {int(t): float(v) for t, v in zip(stamps, values, strict=True)}
    common = sorted(set.intersection(*(set(c) for c in closes.values())))
    if len(common) < 30:
        raise _invalid(
            f"Only {len(common)} dates have a bar for every symbol; the portfolio needs 30 or more."
        )
    names = list(data.symbols)
    rows = [
        [closes[s][common[i]] / closes[s][common[i - 1]] - 1.0 for s in names]
        for i in range(1, len(common))
    ]
    if lookback is not None:
        rows = rows[-lookback:]
    last = {s: closes[s][common[-1]] for s in names}
    return names, rows, last, common


def _group_lines(raw: object, names: list[str]) -> tuple[dict[str, list[str]], dict[str, float]]:
    groups: dict[str, list[str]] = {}
    caps: dict[str, float] = {}
    if raw in (None, [], {}):
        return groups, caps
    if not isinstance(raw, dict) or not all(isinstance(v, dict) for v in raw.values()):
        raise _invalid("groups must map a name to {symbols, max}.", "constraints.groups")
    for name, spec in raw.items():
        item = _object(spec, f"group {name}", {"symbols", "max"}, {"symbols", "max"})
        members = item["symbols"]
        if (
            not isinstance(members, list)
            or not members
            or not all(isinstance(m, str) for m in members)
        ):
            raise _invalid(f"Group {name} needs a list of symbols.", "constraints.groups")
        unknown = sorted(set(members) - set(names))
        if unknown:
            raise _invalid(
                f"Group {name} names symbols that are not in the data: {unknown}.",
                "constraints.groups",
            )
        cap = _number(item, "max", None, 0.0, 1.0, where=f"Group {name} ")
        groups[str(name)] = members
        caps[str(name)] = cap
    return groups, caps


def portfolio_run(app: AppServer, config: object) -> dict[str, Any]:
    from vietquant.portfolio.discrete import discrete_allocation
    from vietquant.portfolio.estimators import estimate_covariance_ext
    from vietquant.portfolio.hierarchical import herc, nco
    from vietquant.portfolio.optimize import Constraints, equal_weight, optimize
    from vietquant.viz import portfolio_opt_payload

    body = _object(
        config,
        "portfolio",
        {
            "title", "data", "method", "measure", "objective", "covariance", "lookback",
            "constraints", "allocation", "periods_per_year",
        },
        {"data"},
    )  # fmt: skip
    methods, measures, estimators = _portfolio_choices()
    method = _choice(body, "method", "min_variance", methods)
    measure = _choice(body, "measure", "cvar", measures)
    objective = _choice(body, "objective", "min_risk", ("min_risk", "ratio"))
    covariance = _choice(body, "covariance", "ledoit_wolf", estimators)
    lookback = _number(body, "lookback", 252, 30, MAX_PORTFOLIO_LOOKBACK, integer=True)
    ppy = _number(body, "periods_per_year", None, 1, 1_000_000, integer=True)
    cons = _object(
        body.get("constraints", {}), "constraints", {"max_weight", "max_assets", "groups"}
    )
    max_weight = _number(cons, "max_weight", None, 0.01, 1.0, where="constraints.")
    max_assets = _number(
        cons, "max_assets", None, 1, MAX_PORTFOLIO_SYMBOLS, integer=True, where="constraints."
    )
    alloc_spec = body.get("allocation")
    if alloc_spec is not None:
        alloc_spec = _object(alloc_spec, "allocation", {"cash", "lot_size", "method"}, {"cash"})
        cash = alloc_spec["cash"]
        try:
            cash_value = Decimal(str(cash))
            if isinstance(cash, bool) or not cash_value.is_finite() or cash_value <= 0:
                raise ArithmeticError
        except (ArithmeticError, ValueError):
            raise _invalid(
                "allocation.cash must be a positive amount.", "allocation.cash"
            ) from None
        lot = _number(alloc_spec, "lot_size", 100, 1, 1_000_000, integer=True, where="allocation.")
        allocation_method = _choice(
            alloc_spec, "method", "greedy", ("greedy", "lp", "exact"), "allocation."
        )
    title = _title(body, "Portfolio optimisation")
    spec = _check_data(
        app, body["data"], max_periods=MAX_PORTFOLIO_PERIODS, max_symbols=MAX_PORTFOLIO_SYMBOLS
    )

    def build() -> dict[str, Any]:
        loaded = _load(app, spec)
        names, rows, last, common = _returns(loaded.data, lookback)
        clock = va.resolve_periods_per_year(common, ppy, synthetic=loaded.source == "synthetic")
        if len(names) < 3:
            raise _invalid("The portfolio dashboard needs at least three symbols.", "data")
        groups, caps = _group_lines(cons.get("groups"), names)
        try:
            positions = {g: [names.index(m) for m in members] for g, members in groups.items()}
            constraints = Constraints(
                upper=max_weight,
                max_assets=max_assets,
                groups=positions or None,
                group_bounds={g: (None, c) for g, c in caps.items()} or None,
            )
            cov = estimate_covariance_ext(rows, covariance)
            if method == "mean_risk":
                chosen = optimize(
                    "mean_risk", returns=rows, measure=measure, objective=objective,
                    constraints=constraints, names=names,
                )  # fmt: skip
            elif method in ("herc", "nco"):
                if max_weight is not None or max_assets is not None or groups:
                    raise _invalid(
                        f"{method.upper()} takes no constraints; remove the max weight, "
                        "max assets and group limits, or choose another method.",
                        "constraints",
                    )
                chosen = (herc if method == "herc" else nco)(rows, cov=cov, names=names)
            else:
                chosen = optimize(method, cov, constraints=constraints, names=names, returns=rows)
            allocations = {method: chosen, "equal_weight": equal_weight(names)}
            frontier = (
                ("variance", measure)
                if method == "mean_risk" and measure in ("cvar", "mad", "semi_variance")
                else ("variance",)
            )
            plain = Constraints(
                upper=max_weight,
                groups=positions or None,
                group_bounds={g: (None, c) for g, c in caps.items()} or None,
            )
            payload = portfolio_opt_payload(
                {n: [r[i] for r in rows] for i, n in enumerate(names)},
                allocations,
                covariance=covariance,
                constraints=plain,
                frontier_measures=frontier,
                frontier_points=8,
                periods_per_year=clock.periods_per_year,
                title=title,
            )
            attach_data_provenance(payload, spec)
            lots = None
            if alloc_spec is not None:
                weights = {
                    n: max(0.0, w) for n, w in zip(names, chosen.weights, strict=True) if w > 1e-9
                }
                total = sum(weights.values())
                if total > 1.0:
                    weights = {n: w / total for n, w in weights.items()}
                result = discrete_allocation(
                    weights, {s: last[s] for s in weights}, cash_value, lot, allocation_method
                )
                lots = {
                    "method": allocation_method,
                    "lot_size": lot,
                    "cash": str(result.cash),
                    "spent": str(result.spent),
                    "leftover": str(result.leftover),
                    "tracking_gap": result.tracking_gap,
                    "optimal": result.optimal,
                    "notes": list(result.notes),
                    "rows": [
                        {
                            "symbol": s,
                            "price": last[s],
                            "lots": result.lots[s],
                            "shares": result.shares[s],
                            "notional": str(result.notional[s]),
                            "target_weight": weights[s],
                            "weight": result.weights[s],
                        }
                        for s in sorted(weights, key=lambda k: -weights[k])
                    ],
                }
        except ValueError as exc:
            raise _invalid(str(exc)) from None
        entry = payload["allocations"][0]
        held = sorted(
            ((n, w) for n, w in zip(names, chosen.weights, strict=True) if w > 1e-6),
            key=lambda p: -p[1],
        )
        return {
            "summary": {
                "method": method,
                "measure": measure if method == "mean_risk" else None,
                "covariance": covariance,
                "assets": len(names),
                "observations": len(rows),
                "held": [[n, w] for n, w in held],
                "volatility": entry["volatility"],
                "expected_return": entry["expected_return"],
                "effective_n": entry["effective_n"],
                "notes": list(chosen.notes),
            },
            "payload": payload,
            "allocation": lots,
        }

    return app.run_heavy(build)


# ---------------------------------------------------------------------------- tick level

_HFT_TOP = {
    "title", "data", "asset", "latency", "queue", "exchange", "fees", "initial_cash",
    "record_interval_ns", "strategy",
}  # fmt: skip
_HFT_STRATEGY = {
    "half_spread_ticks", "qty_lots", "max_position", "interval_ns",
    "skew_ticks_per_lot", "post_only",
}  # fmt: skip


def _hft_config(app: AppServer, body: Mapping[str, Any]) -> dict[str, Any]:
    """The library's HFT config for an app request: no paths, plugins or callables."""
    data = dict(
        _object(
            body.get("data", {}),
            "data",
            {
                "source",
                "seed",
                "duration_s",
                "initial_price",
                "depth",
                "snapshot_interval_ms",
                "feed_latency_ns",
                "feed_jitter_ns",
                "file",
                "flow",
            },
        )
    )
    source = data.get("source", "synthetic")
    if source == "csv":
        extra = set(data) - {"source", "file"}
        if extra or "file" not in data:
            raise _invalid("A tape needs data.file, the name of a workspace CSV.", "data.file")
        _resolve_csv(app, {"csv": data["file"]})
        data = {"source": "csv", "path": str(app.workspace / data["file"])}
    elif source == "synthetic":
        if "file" in data:
            raise _invalid("data.file belongs to a tape; remove it or choose a tape.", "data.file")
        # written back so the dashboard records the seed the tape was generated with
        data["seed"] = _number(data, "seed", 0, 0, 2**32 - 1, integer=True, where="data.")
        _number(data, "duration_s", 60.0, 1, MAX_HFT_DURATION_S, where="data.")
        _number(data, "depth", 10, 1, MAX_HFT_DEPTH, integer=True, where="data.")
        _number(
            data,
            "snapshot_interval_ms",
            10,
            MIN_HFT_SNAPSHOT_MS,
            60_000,
            integer=True,
            where="data.",
        )
        _number(data, "feed_latency_ns", 1_000_000, 0, 10**10, integer=True, where="data.")
        _number(data, "feed_jitter_ns", 0, 0, 10**10, integer=True, where="data.")
    else:
        raise _invalid("data.source must be 'synthetic' or 'csv'.", "data.source")
    out: dict[str, Any] = {"data": data}
    if "asset" in body:
        out["asset"] = _object(
            body["asset"], "asset", {"symbol", "tick_size", "lot_size", "multiplier"}
        )
    strategy = _object(
        body.get("strategy", {"name": "market_maker"}), "strategy", {"name", *_HFT_STRATEGY}
    )
    if strategy.get("name", "market_maker") != "market_maker":
        raise _invalid("strategy.name must be market_maker.", "strategy.name")
    _number(strategy, "half_spread_ticks", 2.0, 0.0, 1_000, where="strategy.")
    _number(strategy, "qty_lots", 1, 1, 10_000, integer=True, where="strategy.")
    _number(strategy, "max_position", 5, 1, 100_000, integer=True, where="strategy.")
    _number(
        strategy, "interval_ns", 100_000_000, 1_000_000, 60 * 10**9, integer=True, where="strategy."
    )
    _number(strategy, "skew_ticks_per_lot", 0.5, 0.0, 1_000, where="strategy.")
    if not isinstance(strategy.get("post_only", True), bool):
        raise _invalid("strategy.post_only must be true or false.", "strategy.post_only")
    out["strategy"] = strategy
    if "latency" in body:
        latency = body["latency"]
        model = latency.get("model") if isinstance(latency, dict) else None
        if model not in HFT_LATENCIES:
            raise _invalid(
                f"latency.model must be one of {sorted(HFT_LATENCIES)}.", "latency.model"
            )
        out["latency"] = _object(
            latency, "latency",
            {
                "model", "entry_ns", "response_ns", "mul_entry", "mul_resp", "offset_entry_ns",
                "offset_resp_ns", "window_ns", "min_entry_ns", "min_response_ns", "jitter",
                "jitter_clip", "jitter_unit", "seed",
            },
        )  # fmt: skip
    for key in ("queue", "exchange"):
        if key in body:
            value = body[key]
            name = value.get("model") if isinstance(value, dict) else value
            allowed = HFT_QUEUES if key == "queue" else HFT_EXCHANGES
            if name not in allowed:
                raise _invalid(f"{key} must be one of {sorted(allowed)}.", key)
            if isinstance(value, dict):
                _object(value, key, {"model", "fn", "n"})
            out[key] = value
    if "fees" in body:
        out["fees"] = _object(
            body["fees"], "fees", {"maker_bps", "taker_bps", "sell_tax_bps", "per_lot"}
        )
    if "initial_cash" in body:
        out["initial_cash"] = body["initial_cash"]
    record = _number(
        body, "record_interval_ns", 1_000_000_000, MIN_HFT_RECORD_NS, 3_600 * 10**9, integer=True
    )
    out["record_interval_ns"] = record
    return out


def run_hft_config(cfg: Mapping[str, Any]) -> tuple[Any, Any]:
    """Run a ``vietquant.hft.config`` mapping; returns the result and the run's asset."""
    from vietquant.hft import config as hc
    from vietquant.hft.strategies import make_strategy

    backtest, asset = hc.build_backtest(dict(cfg))
    make_strategy(cfg.get("strategy", {"name": "market_maker"}))(backtest)
    return backtest.finish(), asset


def hft_run(app: AppServer, config: object) -> dict[str, Any]:
    from vietquant.viz import hft_payload

    body = _object(config, "tick-level", _HFT_TOP)
    title = _title(body, "High-frequency backtest")
    cfg = _hft_config(app, body)

    def build() -> dict[str, Any]:
        try:
            result, asset = run_hft_config(cfg)
            payload = attach_data_provenance(hft_payload(result, asset, title=title), cfg["data"])
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            if isinstance(exc, ApiError):
                raise
            raise _invalid(f"The tick-level run could not start: {exc}") from None
        stats = result.stats
        return {
            "summary": {
                "events": int(stats["events_processed"]),
                "fills": int(stats["num_fills"]),
                "maker_fills": int(stats["maker_fills"]),
                "pnl": float(stats["pnl"]),
                "source": cfg["data"]["source"],
                "symbol": asset.symbol,
            },
            "payload": payload,
        }

    return app.run_heavy(build)


# ---------------------------------------------------------------------------- ask a question

MAX_ASK_CHARS = 2_000
MAX_ASK_TRIALS = 200
ASK_LANGS = ("vi", "en")
_CATEGORY_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,39}")


@contextmanager
def _agents_feature(feature: str) -> Iterator[None]:
    """Imports of the ``vietquant-agents`` distribution: without it the page gets a 501 that
    names the distribution and the install command instead of a crash."""
    try:
        with needs_agents(feature):
            yield
    except AgentsNotInstalled as exc:
        raise ApiError(501, "unavailable", str(exc)) from None


def _ask_engine() -> Any:
    """The ask engine module."""
    with _agents_feature("the ask engine"):
        import vietquant.ask as ask
    return ask


def _ask_request(body: object) -> tuple[str, str | None, dict]:
    obj = _object(body, "ask", {"question", "lang", "seed", "max_trials"}, {"question"})
    question = obj["question"]
    if not isinstance(question, str) or not question.strip():
        raise _invalid("question must be a non-empty text.", "question")
    if len(question) > MAX_ASK_CHARS:
        raise _invalid(f"question must be at most {MAX_ASK_CHARS} characters.", "question")
    lang = obj.get("lang")
    if lang is not None and lang not in ASK_LANGS:
        raise _invalid(f"lang must be one of {list(ASK_LANGS)}.", "lang")
    return question.strip(), lang, obj


def _not_understood(exc: Exception) -> ApiError:
    suggestions = [str(s) for s in getattr(exc, "suggestions", ()) or ()][:8]
    return ApiError(400, "not_understood", str(exc), "question", {"suggestions": suggestions})


def _plan(ask: Any, body: object) -> Any:
    question, lang, obj = _ask_request(body)
    seed = _number(obj, "seed", None, 0, 2**32 - 1, integer=True)
    trials = _number(obj, "max_trials", None, 1, MAX_ASK_TRIALS, integer=True)
    try:
        return ask.plan_question(question, lang=lang, seed=seed, max_trials=trials)
    except ask.AskError as exc:
        raise _not_understood(exc) from None


def ask_plan(body: object) -> dict[str, Any]:
    """What a question would run, shown before anything runs."""
    return {"plan": _plan(_ask_engine(), body).to_dict()}


def ask_run(app: AppServer, body: object) -> dict[str, Any]:
    """Run a question end to end.  The plan is rebuilt here from the question text, never taken
    from the client, so a request cannot ask for steps the planner would not produce."""
    ask = _ask_engine()
    with _agents_feature("the card endpoint"):
        from vietquant.card.badge import assess
        from vietquant.card.render import _findings, to_html, to_markdown

    plan = _plan(ask, body)

    def build() -> Any:
        # A fresh study per run (study_dir=None): the card is self-contained and its command
        # repeats it, so nothing is kept in the workspace.
        try:
            return ask.run_plan(plan, roots=(app.workspace,))
        except ask.AskError as exc:
            raise _invalid(str(exc)) from None

    result = app.run_heavy(build)
    card = result.card if result.card.card_sha256 else result.card.sealed()
    return {
        "plan": result.plan.to_dict(),
        "card": card.to_dict(),
        "assessment": assess(card).to_dict(),
        "findings": _findings(card),
        "transcript": list(result.transcript),
        "outputs": list(result.outputs),
        "exports": {"json": card.to_json(), "html": to_html(card), "md": to_markdown(card)},
    }


def _pair(value: object) -> dict[str, str]:
    """A recipe's text in both languages (``{"vi": ..., "en": ...}``)."""
    if not isinstance(value, Mapping) or not all(k in value for k in ASK_LANGS):
        raise TypeError("recipe text must carry both 'vi' and 'en'")
    return {k: str(value[k]) for k in ASK_LANGS}


def recipe_list(query: Mapping[str, list[str]]) -> dict[str, Any]:
    """Example questions (the recipe library), optionally for one category."""
    with _agents_feature("the recipe library"):
        import vietquant.recipes as recipes
    category = query.get("category", [""])[0] or None
    if category is not None and not _CATEGORY_RE.fullmatch(category):
        raise _invalid("category must be a short lowercase name.", "category")
    try:
        found = recipes.list_recipes(category)
    except (KeyError, ValueError) as exc:
        raise _invalid(str(exc), "category") from None
    return {
        "recipes": [
            {
                "id": r.id,
                "category": r.category,
                "title": _pair(r.title),
                "question": _pair(r.question),
            }
            for r in found
        ]
    }
