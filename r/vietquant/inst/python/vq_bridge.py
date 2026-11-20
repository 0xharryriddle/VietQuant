"""Glue between the R package and the ``vietquant`` Python package.

Everything that has to look at many Python values at once lives here so that R only
receives plain, homogeneous columns: ``table_columns`` describes a table column by
column, and ``table_from_json`` / ``bars_from_json`` rebuild Python objects from the JSON
that R produces.  Nothing in this module is part of the public API.
"""

from __future__ import annotations

import importlib
import json
import math
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

_NUMBER = (int, float, Decimal)


def has(module: str, attr: str | None = None) -> bool:
    """True when ``module`` imports and (optionally) exposes ``attr``."""
    try:
        mod = importlib.import_module(module)
    except Exception:
        return False
    if attr is None:
        return True
    try:
        return hasattr(mod, attr)
    except Exception:
        return False


def _kind(values: list[Any]) -> str:
    present = [v for v in values if v is not None]
    if not present:
        return "logical"
    if all(isinstance(v, bool) for v in present):
        return "logical"
    if all(isinstance(v, datetime) for v in present):
        return "datetime"
    if all(isinstance(v, _NUMBER) and not isinstance(v, bool) for v in present):
        return "numeric"
    return "character"


def _epoch(value: datetime) -> float:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.timestamp()


def _number(value: Any) -> float:
    number = float(value)
    return number if math.isfinite(number) else math.nan


def column(values: Any) -> dict[str, Any]:
    """One column as ``kind``, ``values`` (None replaced by a filler) and ``na`` (0-based)."""
    items = list(values)
    kind = _kind(items)
    na = [i for i, v in enumerate(items) if v is None]
    fill: Any
    if kind == "datetime":
        fill, convert = 0.0, _epoch
    elif kind == "numeric":
        fill, convert = math.nan, _number
    elif kind == "logical":
        fill, convert = False, bool
    else:
        fill, convert = "", str
    return {
        "kind": kind,
        "values": [fill if v is None else convert(v) for v in items],
        "na": na,
    }


def table_columns(table: Any) -> dict[str, dict[str, Any]]:
    """Describe a :class:`vietquant.tables.Table` (or mapping of columns) for R."""
    columns = table.to_dict() if hasattr(table, "to_dict") else dict(table)
    return {name: column(values) for name, values in columns.items()}


def records(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """A list of flat dicts as columns (union of keys, first-seen order)."""
    names: list[str] = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    return {name: column([row.get(name) for row in rows]) for name in names}


def _parse(value: Any) -> Any:
    if value is None:
        return None
    return datetime.fromisoformat(value)


def table_from_json(text: str, datetime_cols: list[str] | None = None, name: str = "") -> Any:
    """Build a Table from a JSON object of equally long arrays."""
    from vietquant.tables import Table

    columns = json.loads(text)
    for key in datetime_cols or []:
        columns[key] = [_parse(v) for v in columns[key]]
    return Table(columns, name=name)


def bars_from_json(text: str) -> Any:
    """MarketData from a JSON object of bar columns (``ts`` as ISO-8601 text)."""
    from vietquant.data.frames import market_data_from_frame

    return market_data_from_frame(json.loads(text))


def synthetic_bars(symbols: list[str], periods: int, seed: int, start: str, options: dict) -> Any:
    from vietquant.data.bars import MarketData, synthetic_universe
    from vietquant.data.frames import bars_table

    _, bars = synthetic_universe(
        symbols, start=_parse(start), periods=periods, seed=seed, **options
    )
    return bars_table(MarketData.from_bars(bars))


def run_backtest(config_json: str, base_dir: str | None) -> dict[str, Any]:
    """Run a config; returns the ``BacktestRun`` and its result tables."""
    from pathlib import Path

    from vietquant import lab
    from vietquant.backtest.tables import result_tables

    config = json.loads(config_json)
    base = None if base_dir is None else Path(base_dir)
    run = lab.run_backtest_config(config, base_dir=base)
    loaded = lab.load_data(config["data"], base_dir=base)
    return {"run": run, "tables": result_tables(run.result, loaded.instruments)}


def book_tables(payload: dict[str, Any]) -> dict[str, Any]:
    """Frames, trades and agent traces of an order-book payload as Tables."""
    from vietquant.tables import Table

    def when(ms: list[int]) -> list[datetime]:
        return [datetime.fromtimestamp(t / 1000, UTC) for t in ms]

    frames = payload["frames"]
    out = {
        "frames": Table(
            {
                "t": when([f["t"] for f in frames]),
                "bid": [f["bids"][0][0] if f["bids"] else None for f in frames],
                "ask": [f["asks"][0][0] if f["asks"] else None for f in frames],
                **{
                    key: [f[key] for f in frames]
                    for key in ("mid", "microprice", "spread", "imbalance", "ofi", "last_price", "volume")
                },
            }
        ),
        "trades": Table(
            {
                "t": when([t["t"] for t in payload["trades"]]),
                "price": [t["price"] for t in payload["trades"]],
                "qty": [t["qty"] for t in payload["trades"]],
                "side": [t["side"] for t in payload["trades"]],
            }
        ),
    }
    agent = payload.get("agent")
    if agent:
        out["agent"] = Table(
            {
                "t": when(agent["t"]),
                "inventory": agent["inventory"],
                "pnl": agent["pnl"],
                "bid": agent["bid"],
                "ask": agent["ask"],
            }
        )
    return out


def run_book(config_json: str, seed: int | None, duration: float | None) -> dict[str, Any]:
    from vietquant import lab

    config = json.loads(config_json) or {}
    if seed is not None:
        config["seed"] = seed
    if duration is not None:
        config["duration_s"] = duration
    spec = lab.book_spec(config)
    payload = lab.book_payload(spec, lab.run_book(spec))
    return {"payload": payload, "tables": book_tables(payload)}


def inspect(data: Any, frequency: str | None) -> Any:
    from vietquant.data.inspect import inspect_bars

    return inspect_bars(data, frequency=frequency)


def dataset_dashboard(report: Any, data: Any, title: str) -> dict[str, Any]:
    from vietquant import lab

    return lab.dataset_payload(report, data, title=title)


def render(payload_json: str) -> str:
    from vietquant.viz.dashboard import render_dashboard

    return render_dashboard(json.loads(payload_json))


def acf_table(values_json: str, nlags: int, alpha: float) -> Any:
    from vietquant.stats import acf_table as _acf_table

    values = [v for v in json.loads(values_json) if v is not None]
    return _acf_table(values, nlags, alpha=alpha)


def regimes(data: Any, symbol: str, spec_json: str) -> Any:
    from vietquant.regimes import RegimeSpec, classify_regimes

    spec = json.loads(spec_json) or {}
    return classify_regimes(data, symbol, RegimeSpec(**spec))


def hmm(
    data: Any,
    symbol: str,
    n_states: int,
    features: list[str],
    train_end: str | None,
    probabilities: str,
    seed: int,
) -> Any:
    from vietquant.regimes import hmm_regimes

    return hmm_regimes(
        data,
        symbol,
        n_states=n_states,
        features=tuple(features),
        train_end=_parse(train_end),
        probabilities=probabilities,
        seed=seed,
    )


def hmm_model(result: Any) -> dict[str, Any]:
    """Fitted HMM parameters as plain nested lists."""
    model = result.model
    return {
        "means": [list(map(float, row)) for row in model.means],
        "variances": [list(map(float, row)) for row in model.variances],
        "transmat": [list(map(float, row)) for row in model.transmat],
        "loglik": float(model.loglik),
    }


def persistence(labels_json: str) -> Any:
    from vietquant.regimes import regime_persistence

    return regime_persistence(json.loads(labels_json))


def performance(returns_json: str, labels_json: str, periods: int) -> Any:
    from vietquant.regimes import regime_performance

    return regime_performance(
        json.loads(returns_json), json.loads(labels_json), periods_per_year=periods
    )


def trades(run: Any, risk: str, indicators_json: str) -> Any:
    from vietquant.research.trades import trade_analysis

    return trade_analysis(run, risk=risk, indicators=json.loads(indicators_json) or None)


def binned(table: Any, x: str, y: str, bins: int, seed: int) -> Any:
    from vietquant.research.trades import binned_analysis

    return binned_analysis(table, x, y, bins=bins, seed=seed)


def random_filter(
    returns_json: str, mask_json: str, n: int, preserve: str, seed: int
) -> dict[str, Any]:
    from vietquant.research.validation import random_filter_benchmark

    out = random_filter_benchmark(
        json.loads(returns_json), json.loads(mask_json), n=n, preserve=preserve, seed=seed
    )
    summary = {k: v for k, v in out.items() if k != "random"}
    return {"summary": summary, "random": out["random"]}


def regime_study(config_json: str, base_dir: str | None) -> Any:
    from pathlib import Path

    from vietquant.regimes.study import run_regime_study

    base = None if base_dir is None else Path(base_dir)
    return run_regime_study(json.loads(config_json), base_dir=base)


def study_tables(study: Any) -> dict[str, Any]:
    return dict(study.tables)


def rl_envs() -> dict[str, dict[str, Any]]:
    """One column per field of the registered RL environments, for ``vq_rl_envs``."""
    import vietquant.rl as rl

    rows = []
    for env_id, summary in rl.list_envs().items():
        described = rl.make(env_id).describe()
        action = described["action"]
        discrete = action["type"] == "discrete"
        rows.append(
            {
                "id": env_id,
                "summary": summary,
                "observation_size": int(described["observation"]["size"]),
                "action_type": action["type"],
                "n_actions": int(action["n"]) if discrete else len(action["low"]),
            }
        )
    return records(rows)


def rl_experiment(config_json: str, base_dir: str | None) -> Any:
    from pathlib import Path

    from vietquant.rl.experiment import run_rl_experiment

    base = None if base_dir is None else Path(base_dir)
    return run_rl_experiment(json.loads(config_json), base_dir=base)


def rl_tables(experiment: Any) -> dict[str, Any]:
    return dict(experiment.tables)


def rl_agent_json(experiment: Any) -> str:
    return json.dumps(experiment.agent.to_dict())


def rl_compare(
    env_id: str, config_json: str, policies: list[str] | None, episodes: int, seed: int
) -> Any:
    import vietquant.rl as rl
    from vietquant.lab import LabConfigError
    from vietquant.rl.evaluate import compare_policies
    from vietquant.rl.experiment import _baseline_entry, _baseline_policy, default_baselines

    names = list(policies) if policies else default_baselines(env_id)
    if len(set(names)) != len(names):
        raise LabConfigError("policies must not repeat")
    entries = [_baseline_entry(name, i, env_id) for i, name in enumerate(names)]
    env = rl.make(env_id, json.loads(config_json) or {})
    chosen = {e["label"]: _baseline_policy(env, e, seed + 17) for e in entries}
    return compare_policies(env, chosen, episodes=episodes, seed=seed)


def rl_agents() -> dict[str, dict[str, Any]]:
    """One row per known agent (name, family, installed) for ``vq_rl_agents``."""
    from vietquant.rl import agents

    installed = set(agents.agent_names())
    families = {name: "core" for name in agents.AGENTS}
    families.update({name: "extra" for name in agents.EXTRA_AGENTS})
    families.update({name: "sb3" for name in agents.SB3_AGENTS})
    families.update({name: "torch" for name in agents.TORCH_AGENTS})
    rows = [
        {"name": name, "family": families[name], "installed": name in installed}
        for name in sorted(families)
    ]
    return records(rows)


def _config_errors(run: Any, config_json: str, *args: Any) -> Any:
    """Run ``run(config, *args)``; a plain ``ValueError`` becomes a ``LabConfigError``."""
    from vietquant.lab import LabConfigError

    try:
        return run(json.loads(config_json), *args)
    except LabConfigError:
        raise
    except ValueError as exc:
        raise LabConfigError(str(exc)) from exc


def rl_walk_forward(config_json: str, base_dir: str | None) -> dict[str, Any]:
    from pathlib import Path

    from vietquant.rl.validation import run_walk_forward

    base = None if base_dir is None else Path(base_dir)
    res = _config_errors(run_walk_forward, config_json, base)
    return {
        "folds": records(res.folds),
        "comparison": table_columns(res.comparison),
        "stitched": {name: list(values) for name, values in res.stitched.items()},
        "stitched_ts": list(res.stitched_ts),
    }


def rl_tune(config_json: str) -> dict[str, Any]:
    from vietquant.rl.tune import run_tune

    res = _config_errors(run_tune, config_json)
    best = res.best
    return {
        "method": res.method,
        "maximize": res.maximize,
        "n_evaluations": res.n_evaluations,
        "n_configs": res.n_configs,
        "total_budget": res.total_budget,
        "trials": table_columns(res.table()),
        "best": {
            "trial": best.id,
            "config": best.config,
            "budget": best.budget,
            "score": best.score,
            "params": dict(best.params),
        },
        "selection": dict(res.selection),
    }


def rl_marl(config_json: str) -> dict[str, Any]:
    from vietquant.rl.marl import train_marl

    res = _config_errors(train_marl, config_json)
    return {
        "method": res.method,
        "summary": dict(res.summary),
        "tables": {name: table_columns(t) for name, t in res.tables.items()},
    }


def _table(
    names: list[str], rows: list[list[Any]], kinds: dict[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    """Columns with a fixed schema: an empty result keeps its names and (declared) types."""
    out = {}
    for i, name in enumerate(names):
        if rows or kinds is None or name not in kinds:
            out[name] = column([row[i] for row in rows])
        else:
            out[name] = {"kind": kinds[name], "values": [], "na": []}
    return out


def markets_table() -> dict[str, dict[str, Any]]:
    """One row per venue profile for ``vq_markets``."""
    from vietquant.markets import get_market, list_markets

    rows = []
    for market_id in list_markets():
        m = get_market(market_id)
        rows.append(
            {
                "id": m.id,
                "name": m.name,
                "currency": m.currency,
                "timezone": str(m.calendar.tz),
                "min_tick": m.ticks.steps[0][1],
                "lot_size": m.lot_size,
                "odd_lot_allowed": m.odd_lot_allowed,
                "band_pct": None if m.band is None else m.band.pct,
                "settlement_days": m.settlement_days,
                "allow_short": m.allow_short,
                "commission_bps": m.fees.commission_bps,
                "sell_tax_bps": m.fees.sell_tax_bps,
                "multiplier": m.multiplier,
                "margin": m.margin,
                "order_types": ",".join(m.order_types),
            }
        )
    return records(rows)


def market_describe(market_id: str) -> dict[str, Any]:
    from vietquant.markets import get_market

    return get_market(market_id).describe()


def price_limits(market_id: str, reference: str) -> dict[str, float]:
    from vietquant.markets import get_market

    rules = get_market(market_id)
    limits = rules.limits(Decimal(reference))
    if limits is None:
        raise ValueError(f"market {market_id!r} has no daily price band")
    return {"floor": float(limits[0]), "ceiling": float(limits[1])}


def trading_days(market_id: str, start: str, end: str) -> list[str]:
    from datetime import date

    from vietquant.markets import get_market

    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if last < first:
        raise ValueError("end must not be before start")
    return [d.isoformat() for d in get_market(market_id).calendar.trading_days(first, last)]


def _options(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn``; an unknown option name (a TypeError) is reported as a ValueError."""
    try:
        return fn(*args, **kwargs)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def covariance(returns_json: str, method: str, options_json: str) -> dict[str, Any]:
    from vietquant.portfolio import as_returns, estimate_covariance

    names, rows = as_returns(json.loads(returns_json))
    cov = _options(estimate_covariance, rows, method, **(json.loads(options_json) or {}))
    return {"names": list(names), "cov": cov}


def _mu(raw: Any, names: tuple[str, ...]) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        unknown = sorted(set(raw) - set(names))
        missing = [n for n in names if n not in raw]
        if unknown or missing:
            raise ValueError(
                f"mu names must match the return columns (unknown {unknown}, missing {missing})"
            )
        return [raw[n] for n in names]
    return list(raw)


def optimize(
    returns_json: str,
    method: str,
    mu_json: str,
    cov_method: str,
    cov_options_json: str,
    constraints_json: str,
    options_json: str,
) -> dict[str, Any]:
    from vietquant.portfolio import Constraints, as_returns, estimate_covariance
    from vietquant.portfolio import optimize as run

    names, rows = as_returns(json.loads(returns_json))
    cov = _options(estimate_covariance, rows, cov_method, **(json.loads(cov_options_json) or {}))
    constraints = json.loads(constraints_json)
    alloc = _options(
        run,
        method,
        cov,
        mu=_mu(json.loads(mu_json), names),
        constraints=Constraints(**constraints) if constraints else None,
        names=names,
        **(json.loads(options_json) or {}),
    )
    return {
        "names": list(alloc.names),
        "weights": list(alloc.weights),
        "method": alloc.method,
        "budget": alloc.budget,
        "cash": alloc.cash,
        "objective": alloc.objective,
        "converged": alloc.converged,
        "kkt": alloc.kkt,
        "iterations": alloc.iterations,
        "info": dict(alloc.info),
    }


def risk_contributions(
    returns_json: str, weights_json: str, cov_method: str, cov_options_json: str
) -> dict[str, Any]:
    from vietquant.portfolio import (
        as_returns,
        component_risk,
        estimate_covariance,
        marginal_risk,
        portfolio_volatility,
    )
    from vietquant.portfolio import risk_contributions as contributions

    names, rows = as_returns(json.loads(returns_json))
    cov = _options(estimate_covariance, rows, cov_method, **(json.loads(cov_options_json) or {}))
    weights = _mu(json.loads(weights_json), names)
    if weights is None:
        raise ValueError("weights are required")
    table = _table(
        ["asset", "weight", "marginal", "component", "contribution"],
        [
            list(row)
            for row in zip(
                names,
                weights,
                marginal_risk(weights, cov),
                component_risk(weights, cov),
                contributions(weights, cov),
                strict=True,
            )
        ],
    )
    return {"table": table, "volatility": portfolio_volatility(weights, cov)}


def _ns(value: int) -> datetime:
    from datetime import timedelta

    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=value // 1000)


def node_run(config_json: str, base_dir: str | None) -> dict[str, Any]:
    """Run a trading-node config as a backtest (never paper or live)."""
    from pathlib import Path

    from vietquant.runtime.node import TradingNode

    node = TradingNode(
        json.loads(config_json),
        base_dir=None if base_dir is None else Path(base_dir),
        mode="backtest",
    )
    result = node.run()
    fills = _table(
        ["ts", "client_order_id", "instrument", "side", "price", "quantity", "fee", "liquidity"],
        [
            [
                _ns(f.ts_event),
                f.client_order_id,
                f.instrument,
                f.side.value,
                f.price,
                f.quantity,
                f.fee,
                f.liquidity,
            ]
            for f in result.fills
        ],
        {"ts": "datetime", "price": "numeric", "quantity": "numeric", "fee": "numeric"},
    )
    equity = _table(
        ["ts", "equity"],
        [[_ns(ts), eq] for ts, eq in result.equity_curve],
        {"ts": "datetime", "equity": "numeric"},
    )
    return {"summary": result.summary(), "fills": fills, "equity": equity}


def experiments(path: str | None, filters_json: str, limit: int | None) -> dict[str, Any]:
    """Registry listing for ``vq_experiments``; a missing registry is empty, not created."""
    from vietquant.experiments import ExperimentStore, search

    store = ExperimentStore(path)
    runs = (
        search(json.loads(filters_json) or None, store=store, limit=limit)
        if store.path.exists()
        else []
    )
    metric_names: list[str] = []
    for run in runs:
        metric_names.extend(k for k in run.metrics if k not in metric_names)
    base = ["id", "name", "kind", "created", "status", "tags", "config_hash", "code_version",
            "data_fingerprint", "duration_s", "error"]
    rows = [
        [
            r.id, r.name, r.kind, datetime.fromisoformat(r.created), r.status, ",".join(r.tags),
            r.config_hash, r.code_version, r.data_fingerprint, r.duration_s, r.error,
            *[r.metrics.get(k) for k in metric_names],
        ]
        for r in runs
    ]
    return _table(
        base + [f"metric.{k}" for k in metric_names],
        rows,
        {**dict.fromkeys(base, "character"), "created": "datetime", "duration_s": "numeric"},
    )


def experiment(path: str | None, run_id: str) -> dict[str, Any]:
    from vietquant.experiments import ExperimentStore

    store = ExperimentStore(path)
    if not store.path.exists():
        raise ValueError(f"no experiment registry at {store.path}")
    return store.get(run_id).to_dict()


# --------------------------------------------------------------------------- research methods


def jump(
    data: Any,
    symbol: str,
    n_states: int,
    jump_penalty: float,
    continuous: bool,
    train_end: str | None,
    online: bool,
    seed: int,
) -> dict[str, Any]:
    from vietquant.regimes import jump_regimes

    result = jump_regimes(
        data,
        symbol,
        n_states=n_states,
        jump_penalty=jump_penalty,
        continuous=continuous,
        train_end=_parse(train_end),
        online=online,
        seed=seed,
    )
    return {
        "table": table_columns(result.table),
        "states": table_columns(result.states),
        "transition": [list(map(float, row)) for row in result.model.transition_matrix()],
        "features": list(result.features),
        "n_train": result.n_train,
        "look_ahead": result.look_ahead,
    }


def conformal_var(
    returns_json: str, level: float, gamma: float, window: int | None, warmup: int
) -> dict[str, Any]:
    from vietquant.stats import adaptive_conformal_var

    res = adaptive_conformal_var(
        json.loads(returns_json), level=level, gamma=gamma, window=window, warmup=warmup
    )
    return {
        "table": table_columns(res.table),
        "exceed_rate": res.exceed_rate,
        "expected": res.expected,
        "n_scored": res.n_scored,
        "kupiec_lr": res.kupiec_lr,
        "kupiec_pvalue": res.kupiec_pvalue,
    }


def conformal_intervals(
    predictions_json: str,
    actuals_json: str,
    alpha: float,
    gamma: float,
    window: int | None,
    warmup: int,
    delay: int,
) -> dict[str, Any]:
    from vietquant.stats import adaptive_conformal_intervals

    res = adaptive_conformal_intervals(
        json.loads(predictions_json),
        json.loads(actuals_json),
        alpha=alpha,
        gamma=gamma,
        window=window,
        warmup=warmup,
        delay=delay,
    )
    return {
        "table": table_columns(res.table),
        "coverage": res.coverage,
        "target": res.target,
        "n_scored": res.n_scored,
        "mean_width": res.mean_width,
    }


def forecast_compare(
    actual_json: str, a_json: str, b_json: str, horizon: int, loss: str
) -> dict[str, Any]:
    from vietquant.stats import diebold_mariano, oos_r2

    y, a, b = json.loads(actual_json), json.loads(a_json), json.loads(b_json)
    dm = diebold_mariano(y, a, b, horizon=horizon, loss=loss)
    return {
        "oos_r2_a": oos_r2(y, a),
        "oos_r2_b": oos_r2(y, b),
        "statistic": dm.statistic,
        "pvalue": dm.pvalue,
        "mean_diff": dm.mean_diff,
        "n": dm.n,
    }


def double_selection(
    assets_json: str, candidates_json: str, controls_json: str, options_json: str
) -> dict[str, Any]:
    from vietquant.portfolio import double_selection as run

    res = _options(
        run,
        json.loads(assets_json),
        json.loads(candidates_json),
        json.loads(controls_json),
        **(json.loads(options_json) or {}),
    )
    return {
        "table": table_columns(res.table),
        "inference": res.inference,
        "lags": res.lags,
        "n_periods": res.n_periods,
    }


def learn_portfolio(
    panel: Any, signals: list[str], label: str, train_end: str, options_json: str
) -> dict[str, Any]:
    from vietquant.portfolio import learn_portfolio as run

    fit = _options(
        run,
        panel,
        list(signals),
        label,
        train_end=_parse(train_end),
        **(json.loads(options_json) or {}),
    )
    return {
        "beta": dict(fit.beta),
        "speed": fit.speed,
        "ridge": fit.ridge,
        "summary": json.loads(json.dumps(fit.summary, default=str)),
        "performance": table_columns(fit.performance),
        "weights": table_columns(fit.weights),
        "importance": None if fit.importance is None else table_columns(fit.importance),
        "notes": list(fit.notes),
    }


def rough_bergomi(
    n_steps: int,
    n_paths: int,
    seed: int,
    dt: float,
    hurst: float,
    eta: float,
    rho: float,
    xi0: float,
    s0: float,
) -> dict[str, Any]:
    import random

    from vietquant.synth import rough_bergomi_paths

    prices, variances = rough_bergomi_paths(
        n_steps, n_paths, random.Random(seed), dt=dt, hurst=hurst, eta=eta, rho=rho, xi0=xi0,
        s0=s0,
    )  # fmt: skip
    rows = [
        [p, i, i * dt, s, v]
        for p, (ps, vs) in enumerate(zip(prices, variances, strict=True))
        for i, (s, v) in enumerate(zip(ps, vs, strict=True))
    ]
    return _table(["path", "step", "t", "price", "variance"], rows)


def roughness(log_vol_json: str, lags: list[int]) -> dict[str, Any]:
    from vietquant.synth import roughness_exponent

    res = roughness_exponent(json.loads(log_vol_json), lags=tuple(int(v) for v in lags))
    return {"hurst": res.hurst, "table": table_columns(res.table)}
