"""Run a backtest config (and its parameter sweep) end to end."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from vietquant import analytics as va
from vietquant import diagnostics as diag
from vietquant.backtest.config import BacktestConfig, research_view_config
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.exits import ExitRules
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import Instrument
from vietquant.core.spec import LabConfigError, _object, _text, resolve_file_params
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData, load_data
from vietquant.experiments import fingerprint
from vietquant.lab.config import (
    _BACKTEST_KEYS,
    _analysis,
    _exit_rules,
    _with_exits,
    backtest_config,
    strategy_spec,
    with_market_instruments,
)
from vietquant.lab.macro import (
    _attach_macro_coverage,
    _open_macro_feed,
    _report_currency,
    _risk_free_rates,
)
from vietquant.lab.regime import _regime_config, _regime_payload, _regime_summary, _run_regime_gated
from vietquant.lab.summary import _equity_curve, backtest_payload, summarize
from vietquant.research.study import Study
from vietquant.tables import Table
from vietquant.viz.provenance import attach_data_provenance

_MAX_SWEEP_TRIALS = 400


# Run stages that no other module times; the engine times the run itself.
_LOAD_DATA = diag.probe("vietquant.lab", "load_data")
_SUMMARIZE = diag.probe("vietquant.lab", "summarize")
_PAYLOAD = diag.probe("vietquant.lab", "payload")


@dataclass(frozen=True, slots=True)
class BacktestRun:
    """A completed run with its analytics and the dashboard payload.

    In Jupyter, VS Code and Colab the run renders as the full interactive dashboard.
    """

    result: BacktestResult
    summary: dict[str, Any]
    payload: dict[str, Any]
    instruments: dict[str, Instrument]
    data: MarketData

    def tables(self) -> dict[str, Table]:
        """Equity, weights, orders, fills, trades and positions as :class:`Table` objects."""
        from vietquant.backtest.tables import result_tables

        return result_tables(self.result, self.instruments)

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()

    def tearsheet(self) -> str:
        """A standalone, printable HTML report (no JavaScript needed)."""
        from vietquant.viz.svg import tearsheet

        return tearsheet(self)


def run_backtest_config(
    spec: object,
    *,
    base_dir: Path | None = None,
    title: str | None = None,
    study: Any = None,
) -> BacktestRun:
    """Run one backtest (and an optional parameter sweep) described by a JSON config.

    ``study`` (a :class:`~vietquant.research.study.Study`) or the config key ``study`` (a name
    or ``{"name", "path", "hypothesis"}``) records the run -- and every sweep grid point -- as a
    trial, so the search effort behind a reported result is counted.  Giving both is an error.
    If the study has a sealed lockbox, the run only sees the bars before it
    (:meth:`~vietquant.research.study.Study.research_view`).  Every recorded trial carries the
    :func:`vietquant.experiments.fingerprint` of the bars the run saw.

    The ``macro`` block opens a point-in-time macro store for ``Context.macro`` (and the
    ``macro_filter`` strategy); ``analysis.risk_free`` and ``analysis.report_currency`` read
    macro series too (see ``docs/configuration.md``).
    """
    with ExitStack() as stack:
        return _run_backtest_config(spec, base_dir, title, study, stack)


def _run_backtest_config(
    spec: object, base_dir: Path | None, title: str | None, study: Any, stack: ExitStack
) -> BacktestRun:
    """Body of :func:`run_backtest_config`; macro stores opened on ``stack`` close with it."""
    spec = _object(spec, "config", required={"data", "strategy"}, optional=_BACKTEST_KEYS)
    if spec.get("study") is not None:
        if study is not None:
            raise LabConfigError("pass the study as an argument or as config 'study', not both")
        study = Study.from_config(spec["study"], base_dir)
    with _LOAD_DATA:
        loaded = load_data(spec["data"], base_dir=base_dir)
    symbols = loaded.data.symbols
    cut = False
    if study is not None and study.sealed_start_ns is not None:
        cut = True
        view = study.research_view(loaded.data)
        kept = {s: loaded.instruments[s] for s in view.symbols}
        loaded = replace(loaded, data=view, instruments=kept)
    name, params = strategy_spec(spec["strategy"])
    params = resolve_file_params(params, base_dir)
    # checked against every data symbol; what the research view hides is then dropped
    config = research_view_config(
        backtest_config(spec, symbols, base_dir=base_dir),
        symbols,
        loaded.data,
        cut=cut,
    )
    if config.detail is not None:
        problems = config.detail.validate(
            bar for symbol in loaded.data.symbols for bar in loaded.data.rows(symbol)
        )
        if problems:
            raise LabConfigError(
                "detail bars disagree with the main bars: " + "; ".join(problems[:5])
            )
    exits = _exit_rules(spec.get("exits"))
    if config.markets:
        loaded = replace(
            loaded, instruments=with_market_instruments(loaded.instruments, config.markets)
        )
    feed = None
    if spec.get("macro") is not None:
        feed = _open_macro_feed(spec["macro"], base_dir, stack)
        feed.prepare(loaded.data.timeline)
        config = replace(config, macro=feed)
    analysis = _analysis(spec.get("analysis"))
    regime = None
    if spec.get("regime") is not None:
        if spec.get("sweep") is not None:
            raise LabConfigError("regime cannot be combined with sweep")
        regime = _regime_config(spec["regime"], loaded.data, config.benchmark)
    try:
        strategy = _with_exits(build_strategy(name, params), exits)
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"invalid strategy params: {exc}") from None
    if feed is not None:
        feed.reset_coverage()
    result = run_backtest(loaded.data, loaded.instruments, strategy, config)
    coverage = None if feed is None else feed.coverage()
    clock = va.resolve_periods_per_year(
        result.timestamps, analysis["periods_per_year"], synthetic=loaded.source == "synthetic"
    )
    analysis = {**analysis, "periods_per_year": clock.periods_per_year}
    risk_free, rf_info = _risk_free_rates(analysis, result.timestamps, base_dir)
    with _SUMMARIZE:
        summary = summarize(
            result,
            loaded.instruments,
            periods_per_year=clock,
            risk_free=risk_free,
            config=config,
        )
    # One hash of the bars the run saw (after the research view) for every trial it records.
    data_print = None if study is None else fingerprint(loaded.data)
    sweep = None
    if spec.get("sweep") is not None:
        sweep = run_sweep(
            spec["sweep"],
            loaded,
            name,
            params,
            config,
            analysis,
            study=study,
            study_config={k: v for k, v in spec.items() if k not in ("study", "sweep")},
            risk_free=risk_free,
            rate_timestamps=result.timestamps,
            data_fingerprint=data_print,
            exits=exits,
        )
        summary["sweep"] = {k: v for k, v in sweep.items() if k != "matrix"}
    if regime is not None:
        unfiltered = result
        if feed is not None:
            feed.reset_coverage()
        result, gate = _run_regime_gated(
            regime, loaded, _with_exits(build_strategy(name, params), exits), config
        )
        if feed is not None:
            coverage = feed.coverage()
        with _SUMMARIZE:
            summary = summarize(
                result,
                loaded.instruments,
                periods_per_year=clock,
                risk_free=risk_free,
                config=config,
            )
        summary["regime"] = _regime_summary(regime, gate, result, unfiltered, analysis, risk_free)
        if regime["result"].look_ahead:
            summary["warnings"].append(
                "regime.spec.full_sample=true ranks indicators against the whole sample: "
                "look-ahead, for teaching only."
            )
    if feed is not None:
        _attach_macro_coverage(summary, coverage)
    if rf_info is not None:
        summary["risk_free"] = rf_info
        summary["warnings"].extend(rf_info.get("warnings", ()))
    report = None
    if analysis["report_currency"] is not None:
        report = _report_currency(
            analysis["report_currency"], result, config.base_currency, base_dir, analysis
        )
        summary["report_currency"] = report[0]
        summary["warnings"].extend(report[0].get("warnings", ()))
    with _PAYLOAD:
        payload = backtest_payload(
            result,
            loaded,
            summary,
            analysis,
            title=title or _text(spec.get("title"), "title", f"{name} backtest"),
            sweep=sweep,
            risk_free=risk_free,
        )
    attach_data_provenance(payload, spec["data"])
    if result.benchmark_equity is not None:
        payload["benchmark_method"] = "symbol" if config.benchmark else "equal_weight_no_costs"
    if regime is not None:
        payload["regime"] = _regime_payload(regime)
    if report is not None:
        payload["report_currency"] = report[1]
    if study is not None:
        study.record_backtest(
            result,
            config={k: v for k, v in spec.items() if k != "study"},
            label=title or _text(spec.get("title"), "title", f"{name} backtest"),
            periods_per_year=analysis["periods_per_year"],
            risk_free=risk_free,
            data_fingerprint=data_print,
        )
    return BacktestRun(result, summary, payload, loaded.instruments, loaded.data)


def _grid_axis(spec: object, name: str) -> tuple[str, list[Any]]:
    spec = _object(spec, name, required={"param", "values"}, optional=set())
    values = spec["values"]
    if (
        not isinstance(spec["param"], str)
        or not isinstance(values, list)
        or not 1 <= len(values) <= 40
    ):
        raise LabConfigError(f"{name} needs a param name and 1-40 values")
    return spec["param"], values


def run_sweep(
    spec: object,
    loaded: LoadedData,
    name: str,
    params: Mapping[str, Any],
    config: BacktestConfig,
    analysis: Mapping[str, Any],
    study: Any = None,
    study_config: object = None,
    exits: ExitRules | None = None,
    *,
    risk_free: float | Sequence[float] | None = None,
    rate_timestamps: Sequence[int] | None = None,
    data_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Grid search with a deflated Sharpe ratio for the selected trial.

    With a ``study`` every evaluated grid point is recorded as a ``sweep`` trial, so the study's
    report deflates for the whole grid (this function's own DSR covers this grid only); each
    trial stores ``data_fingerprint`` (:func:`run_backtest_config` passes the
    :func:`vietquant.experiments.fingerprint` of ``loaded.data``).  An
    ``analysis.periods_per_year`` of ``None`` is inferred from the data's timeline
    (:func:`vietquant.analytics.resolve_periods_per_year`).
    """
    spec = _object(spec, "sweep", required={"x"}, optional={"y", "metric"})
    x_param, x_values = _grid_axis(spec["x"], "sweep.x")
    y_param, y_values = _grid_axis(spec["y"], "sweep.y") if "y" in spec else (None, [None])
    metric = spec.get("metric", "sharpe")
    if metric not in {"sharpe", "sortino", "cagr", "calmar", "total_return"}:
        raise LabConfigError("sweep.metric must be sharpe, sortino, cagr, calmar or total_return")
    if len(x_values) * len(y_values) > _MAX_SWEEP_TRIALS:
        raise LabConfigError(f"sweep exceeds {_MAX_SWEEP_TRIALS} trials")
    ppy = va.resolve_periods_per_year(
        loaded.data.timeline, analysis["periods_per_year"], synthetic=loaded.source == "synthetic"
    ).periods_per_year
    if risk_free is None:
        risk_free = analysis.get("risk_free", 0.0)
    if isinstance(risk_free, Mapping) or risk_free is None:
        raise LabConfigError("pass the resolved risk_free series to run_sweep")
    matrix: list[list[float | None]] = []
    trials: list[tuple[float, dict[str, Any], Sequence[float], float]] = []
    for y_value in y_values:
        row: list[float | None] = []
        for x_value in x_values:
            trial = {**params, x_param: x_value}
            if y_param is not None:
                trial[y_param] = y_value
            try:
                strategy = _with_exits(build_strategy(name, trial), exits)
            except (TypeError, ValueError):
                row.append(None)
                continue
            result = run_backtest(loaded.data, loaded.instruments, strategy, config)
            equity = _equity_curve(result)
            if (
                not isinstance(risk_free, int | float)
                and rate_timestamps is not None
                and result.timestamps != rate_timestamps
            ):
                raise LabConfigError("sweep timestamps differ from the risk-free timeline")
            score = va.performance_summary(
                list(result.timestamps), equity, periods_per_year=ppy, risk_free=risk_free
            ).get(metric)
            row.append(score)
            returns = va.simple_returns(equity)
            excess = va._excess_over(returns, risk_free, ppy)
            per_period = va.sharpe_ratio(excess, periods_per_year=1)
            if score is not None and per_period is not None:
                trials.append((score, trial, excess, per_period))
            if study is not None and len(returns) >= 2:
                study.record(
                    returns,
                    config={"strategy": name, "params": trial, "fixed_config": study_config},
                    kind="sweep",
                    source="sweep",
                    label=", ".join(f"{k}={v}" for k, v in trial.items()),
                    periods_per_year=ppy,
                    timestamps=list(result.timestamps)[1:],
                    risk_free=risk_free,
                    data_fingerprint=data_fingerprint,
                )
        matrix.append(row)
    best = max(trials, key=lambda item: item[0], default=None)
    deflated = None
    if best is not None and len(trials) > 1:
        variance = statistics.variance(t[3] for t in trials)
        deflated = va.dsr(best[2], len(trials), variance)
    return {
        "x_param": x_param,
        "y_param": y_param or "",
        "x_values": [float(v) if isinstance(v, int | float) else str(v) for v in x_values],
        "y_values": [float(v) if isinstance(v, int | float) else str(v) for v in y_values]
        if y_param
        else [""],
        "metric": metric,
        "matrix": matrix,
        "periods_per_year": ppy,
        "return_basis": va._sharpe_basis(risk_free),
        "trials": len(x_values) * len(y_values),
        "best": None if best is None else {"score": best[0], "params": best[1]},
        "deflated_sharpe": deflated,
    }


# --------------------------------------------------------------------------- payloads
