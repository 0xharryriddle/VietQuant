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
# R integers are 32-bit and reticulate wraps a larger Python int silently (2**40 arrives as 0).
_R_INT_MAX = 2**31 - 1
_R_SAFE = (float, str, bool, type(None))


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


def r_safe(value: Any) -> Any:
    """``value`` with every int outside R's integer range as a float, recursively in dicts,
    lists and tuples, so that ``py_to_r`` cannot wrap it.  A float keeps integers exactly up
    to 2**53; nanosecond timestamps (about 1.7e18) keep a precision of 128 ns."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if -_R_INT_MAX <= value <= _R_INT_MAX else float(value)
    if isinstance(value, dict):
        return {k: r_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [v if type(v) in _R_SAFE else r_safe(v) for v in value]
    return value


def records(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """A list of flat dicts as columns (union of keys, first-seen order)."""
    names: list[str] = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    return {name: column([row.get(name) for row in rows]) for name in names}


def _parse(value: Any) -> Any:
    """ISO-8601 text as an aware datetime; text without an offset is UTC."""
    if value is None:
        return None
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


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
    """Run a config; returns the ``BacktestRun`` and its result tables (built with the run's
    own instruments, so venue multipliers apply)."""
    from pathlib import Path

    from vietquant import lab

    base = None if base_dir is None else Path(base_dir)
    run = lab.run_backtest_config(json.loads(config_json), base_dir=base)
    return {"run": run, "tables": run.tables()}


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
                    for key in (
                        "mid",
                        "microprice",
                        "spread",
                        "imbalance",
                        "ofi",
                        "last_price",
                        "volume",
                    )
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
    from vietquant.market.spec import book_spec

    config = json.loads(config_json) or {}
    if seed is not None:
        config["seed"] = seed
    if duration is not None:
        config["duration_s"] = duration
    spec = book_spec(config)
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
    returns_json: str, mask_json: str, n: int, preserve: str, seed: int, periods_per_year: int
) -> dict[str, Any]:
    from vietquant.research.validation import random_filter_benchmark

    out = random_filter_benchmark(
        json.loads(returns_json),
        json.loads(mask_json),
        n=n,
        preserve=preserve,
        seed=seed,
        periods_per_year=periods_per_year,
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
    """One row per venue profile for ``vq_markets``, with its trading status (``suspended``,
    ``suspended_from``, ``halt_reason``): ``vn.hnx`` says its share market ended."""
    from vietquant.markets import get_market, get_rulebook, list_markets
    from vietquant.markets.rulebook import halt_status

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
                **halt_status(get_rulebook(market_id)),
            }
        )
    return records(rows)


def market_describe(market_id: str) -> dict[str, Any]:
    from vietquant.markets import get_market, get_rulebook
    from vietquant.markets.rulebook import halt_status

    return {**get_market(market_id).describe(), **halt_status(get_rulebook(market_id))}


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


def _by_name(raw: Any, names: tuple[str, ...], what: str) -> Any:
    """A per-asset value: a dict (an R named vector) is put in the order of ``names``, and an
    unknown or missing name is an error; anything else (a list or a scalar) is returned as is."""
    if not isinstance(raw, dict):
        return raw
    unknown = sorted(set(raw) - set(names))
    missing = [n for n in names if n not in raw]
    if unknown or missing:
        raise ValueError(
            f"{what} names must match the assets (unknown {unknown}, missing {missing})"
        )
    return [raw[n] for n in names]


def optimize(
    returns_json: str,
    method: str,
    mu_json: str,
    cov_method: str,
    cov_options_json: str,
    constraints_json: str,
    options_json: str,
) -> dict[str, Any]:
    from vietquant.portfolio import as_returns, estimate_covariance
    from vietquant.portfolio import optimize as run

    names, rows = as_returns(json.loads(returns_json))
    cov = _options(estimate_covariance, rows, cov_method, **(json.loads(cov_options_json) or {}))
    options = json.loads(options_json) or {}
    if "budgets" in options:
        options["budgets"] = _by_name(options["budgets"], names, "budgets")
    alloc = _options(
        run,
        method,
        cov,
        mu=_by_name(json.loads(mu_json), names, "mu"),
        constraints=_constraints(constraints_json, names),
        names=names,
        **options,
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
    weights = _by_name(json.loads(weights_json), names, "weights")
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
    base = [
        "id",
        "name",
        "kind",
        "created",
        "status",
        "tags",
        "config_hash",
        "code_version",
        "data_fingerprint",
        "duration_s",
        "error",
    ]
    rows = [
        [
            r.id,
            r.name,
            r.kind,
            datetime.fromisoformat(r.created),
            r.status,
            ",".join(r.tags),
            r.config_hash,
            r.code_version,
            r.data_fingerprint,
            r.duration_s,
            r.error,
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


# --------------------------------------------------------------------------- research wave C
# Every function below takes JSON text (what R produces) and returns plain Python values or
# column dictionaries (``table_columns``) that ``py_to_r`` turns into R lists.


def _cols(text: str) -> dict[str, list[Any]]:
    """Bar columns from ``df_to_json`` with ``ts`` parsed to datetimes."""
    cols = json.loads(text)
    if "ts" in cols:
        cols["ts"] = [_parse(v) for v in cols["ts"]]
    return cols


def _rows_of(cols: dict[str, list[Any]], symbol: str | None) -> dict[str, list[Any]]:
    if symbol is None:
        return cols
    keep = [i for i, s in enumerate(cols["symbol"]) if s == symbol]
    return {k: [v[i] for i in keep] for k, v in cols.items()}


def _floats(values: list[Any], name: str) -> list[float]:
    if any(v is None for v in values):
        raise ValueError(f"{name} must not contain missing values")
    return [float(v) for v in values]


def _nums(values: Any) -> list[float]:
    """Floats with ``None`` replaced by NaN (R reads them back as ``NA``)."""
    return [math.nan if v is None else float(v) for v in values]


def _plain(value: Any) -> Any:
    """Recursively JSON-safe: Decimal to float, datetimes to ISO text, tuples to lists."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def search_optimize(
    config_json: str,
    space_json: str,
    options_json: str,
    base_dir: str | None,
    study: str | None,
    study_path: str | None,
    walk_forward_json: str | None,
) -> dict[str, Any]:
    from pathlib import Path

    from vietquant.research.optimize import optimize, walk_forward_optimize
    from vietquant.research.splitter import Splitter
    from vietquant.research.study import Study

    options = json.loads(options_json)
    study_obj = (
        None
        if study is None
        else Study.open(study, path=study_path, hypothesis="vietquant R search")
    )
    config = json.loads(config_json)
    space = json.loads(space_json)
    base = None if base_dir is None else Path(base_dir)
    if walk_forward_json is None:
        result = _options(optimize, config, space, study=study_obj, base_dir=base, **options)
        out = {"summary": _plain(result.to_dict()), "trials": table_columns(result.table())}
    else:
        spec = json.loads(walk_forward_json)
        kind = spec.pop("kind", "rolling")
        if kind not in ("rolling", "expanding", "calendar"):
            raise ValueError("splitter kind must be rolling, expanding or calendar")
        splitter = _options(getattr(Splitter, kind), **spec)
        result = _options(
            walk_forward_optimize,
            config,
            space,
            splitter,
            study=study_obj,
            base_dir=base,
            **options,
        )
        out = {
            "summary": _plain(result.to_dict()),
            "folds": table_columns(result.table()),
            "oos": column_table(
                {"ts_ns": list(result.oos_timestamps), "returns": _nums(result.oos_returns)}
            ),
            "oos_equity": _nums(result.oos_equity),
        }
    if study_obj is not None:
        out["study"] = {"name": study_obj.name, "trials": study_obj.n_trials}
    return out


def triple_barrier(bars_json: str, symbol: str, options_json: str) -> dict[str, Any]:
    from vietquant.features.events import daily_vol
    from vietquant.features.labels import triple_barrier as run

    cols = _rows_of(_cols(bars_json), symbol)
    close = _floats(cols["close"], "close")
    ts = cols["ts"]
    o = json.loads(options_json)
    events = o.pop("events", None)
    if events is not None:
        events = [_parse(e) if isinstance(e, str) else int(e) for e in events]
    target = o.pop("target", None)
    span = o.pop("vol_span", 100)
    if target is None:
        target = daily_vol(close, ts, span=int(span))
    elif isinstance(target, list):
        target = _nums(target)
    market = o.pop("market", None)
    if market is not None:
        from vietquant.markets import get_market

        o["rules"] = get_market(market)
    if o.pop("use_ohlc", True):
        for name in ("open", "high", "low"):
            if name in cols:
                o[name] = _floats(cols[name], name)
    pt, sl = o.pop("pt", 1.0), o.pop("sl", 1.0)
    side = o.pop("side", None)
    if isinstance(side, list):
        side = _nums(side)
    table = _options(
        run, close, ts, events, target=target, pt_sl=(pt, sl), side=side, symbol=symbol, **o
    )
    return table_columns(table)


def cusum_events(values_json: str, threshold_json: str, log: bool) -> list[int]:
    from vietquant.features.events import cusum_events as run

    threshold = json.loads(threshold_json)
    return list(run(_floats(json.loads(values_json), "values"), threshold, log=log))


def information_bars(
    trades_json: str, kind: str, threshold_json: str, symbol: str | None, options_json: str
) -> dict[str, Any]:
    from vietquant.data.consolidate import information_bars as run

    cols = json.loads(trades_json)
    ts_key = "ts" if "ts" in cols else None
    if ts_key:
        cols["ts"] = [_parse(v) for v in cols["ts"]]
    from vietquant.tables import Table

    threshold = json.loads(threshold_json)
    table = _options(run, Table(cols), kind, threshold, symbol=symbol, **json.loads(options_json))
    return table_columns(table)


def frac_diff(x_json: str, d: float, thres: float | None, method: str) -> list[float]:
    from vietquant.features.fracdiff import frac_diff, frac_diff_ffd

    x = _floats(json.loads(x_json), "x")
    if method == "ffd":
        out = frac_diff_ffd(x, d, 1e-5 if thres is None else thres)
    elif method == "expanding":
        out = frac_diff(x, d, 0.01 if thres is None else thres)
    else:
        raise ValueError("method must be 'ffd' or 'expanding'")
    return _nums(out)


def _need_ml(model: str) -> None:
    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"model {model!r} needs numpy and scikit-learn: install vietquant[ml]"
        ) from exc


def _metric(name: str, label: list[float]) -> Any:
    def corr(a: list[float], b: list[float]) -> float:
        n = len(a)
        ma, mb = math.fsum(a) / n, math.fsum(b) / n
        sa = math.sqrt(math.fsum((x - ma) ** 2 for x in a))
        sb = math.sqrt(math.fsum((y - mb) ** 2 for y in b))
        return (
            math.nan
            if sa == 0 or sb == 0
            else math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (sa * sb)
        )

    def metric(rows: Any, predictions: Any) -> float:
        pairs = [
            (p, label[i])
            for i, p in zip(rows, predictions, strict=True)
            if p is not None and label[i] is not None
        ]
        if not pairs:
            return math.nan
        preds, ys = [p for p, _ in pairs], [float(y) for _, y in pairs]
        if name == "ic":
            return corr(preds, ys)
        if name == "sign_accuracy":
            return sum((p > 0) == (y > 0) for p, y in pairs) / len(pairs)
        if name == "neg_mse":
            return -math.fsum((p - y) ** 2 for p, y in pairs) / len(pairs)
        raise ValueError("metric must be 'ic', 'sign_accuracy' or 'neg_mse'")

    return metric


def cpcv(
    panel_json: str, datetime_cols: list[str], features: list[str], label: str, options_json: str
) -> dict[str, Any]:
    from vietquant.ml.cv import cpcv_evaluate, model_fit_predict
    from vietquant.ml.models import model_factory

    o = json.loads(options_json)
    model = o.pop("model", "linear")
    params = o.pop("model_params", None) or {}
    metric_name = o.pop("metric", "ic")
    if metric_name not in ("ic", "sign_accuracy", "neg_mse"):
        raise ValueError("metric must be 'ic', 'sign_accuracy' or 'neg_mse'")
    _need_ml(model)
    panel = table_from_json(panel_json, datetime_cols, "panel")
    y = list(panel[label])
    factory = model_factory(model, **params)
    result = _options(
        cpcv_evaluate,
        panel,
        model_fit_predict(panel, features, label, factory),
        _metric(metric_name, y),
        **o,
    )
    return {
        "summary": _plain(result.to_dict()),
        "paths": column_table(
            {
                "path": [p.index for p in result.paths],
                "metric": _nums([p.metric for p in result.paths]),
                "n_rows": [len(p.rows) for p in result.paths],
            }
        ),
    }


def feature_importance(
    panel_json: str, datetime_cols: list[str], features: list[str], label: str, options_json: str
) -> dict[str, Any]:
    from vietquant.ml.cv import purged_kfold
    from vietquant.ml.importance import mda
    from vietquant.ml.models import model_factory

    o = json.loads(options_json)
    model = o.pop("model", "linear")
    params = o.pop("model_params", None) or {}
    n_splits = int(o.pop("n_splits", 5))
    horizon = o.pop("horizon", None)
    embargo = int(o.pop("embargo", 0))
    _need_ml(model)
    panel = table_from_json(panel_json, datetime_cols, "panel")
    splits = purged_kfold(panel, n_splits, horizon=horizon, embargo=embargo)
    table = _options(
        mda, panel, features, label, model_factory(model, **params), splits=splits, **o
    )
    return table_columns(table)


def expr_eval(
    data_json: str, exprs_json: str, symbols: list[str] | None, options_json: str
) -> dict[str, Any]:
    from vietquant.data.frames import market_data_from_frame
    from vietquant.features.expr import compile_expr, compile_label, evaluate_many

    o = json.loads(options_json)
    named = json.loads(exprs_json)
    label = bool(o.pop("label", False))
    data = market_data_from_frame(json.loads(data_json))
    vwap = o.pop("vwap", None)
    compile_ = compile_label if label else compile_expr
    compiled = {k: compile_(v) for k, v in named.items()}
    info = [
        {
            "name": k,
            "canonical": str(e),
            "hash": e.hash(),
            "lookback": None if math.isinf(e.lookback) else e.lookback,
            "lookahead": e.lookahead,
        }
        for k, e in compiled.items()
    ]
    if len(compiled) == 1:
        ((name, expr),) = compiled.items()
        table = _options(expr.evaluate, data, symbols, vwap=vwap, **o)
        cols = table_columns(table)
        cols[name] = cols.pop("value")
    else:
        if label:
            raise ValueError("label expressions are evaluated one at a time")
        table = _options(evaluate_many, compiled, data, symbols, vwap=vwap, **o)
        cols = table_columns(table)
    return {"table": cols, "info": info}


def alpha360_table(
    data_json: str, symbols: list[str] | None, window: int, vwap: str, label: bool, engine: str
) -> dict[str, Any]:
    from vietquant.data.frames import market_data_from_frame
    from vietquant.features.alpha360 import alpha360

    data = market_data_from_frame(json.loads(data_json))
    table = alpha360(data, symbols=symbols, window=window, vwap=vwap, label=label, engine=engine)
    return table_columns(table)


def factor_mine(data_json: str, options_json: str, study: str, study_path: str) -> dict[str, Any]:
    from vietquant.data.frames import market_data_from_frame
    from vietquant.research.mining import make_proposer, mine
    from vietquant.research.study import Study

    o = json.loads(options_json)
    proposer_spec = {"name": o.pop("proposer", "grammar_random")}
    for key in ("depth", "batch"):
        if o.get(key) is not None:
            proposer_spec[key] = o.pop(key)
        else:
            o.pop(key, None)
    seed = int(o.pop("seed", 0))
    if isinstance(o.get("holdout"), str):
        o["holdout"] = _parse(o["holdout"])
    data = market_data_from_frame(json.loads(data_json))
    proposer = make_proposer(proposer_spec, seed=seed)
    st = Study.open(study, path=study_path, hypothesis="vietquant R factor mining")
    result = _options(mine, st, data, proposer, **o)
    return {
        "leaderboard": table_columns(result.leaderboard),
        "summary": {
            "n_recorded": result.n_recorded,
            "n_invalid": result.n_invalid,
            "n_duplicates": result.n_duplicates,
            "n_trials": result.n_trials,
            "rounds": result.rounds,
            "verdict": result.report.verdict,
            "notes": list(result.notes),
            "train_range": [t.isoformat() for t in result.train_range],
            "holdout_range": None
            if result.holdout_range is None
            else [t.isoformat() for t in result.holdout_range],
        },
    }


def indicator(name: str, bars_json: str, symbol: str | None, options_json: str) -> dict[str, Any]:
    import inspect

    from vietquant.features import ta

    fn = getattr(ta, name, None) if name in ta.__all__ else None
    if fn is None:
        raise ValueError(f"unknown indicator {name!r}; choose from {', '.join(ta.__all__)}")
    cols = _rows_of(_cols(bars_json), symbol)
    o = json.loads(options_json)
    args: dict[str, Any] = {}
    for pname in inspect.signature(fn).parameters:
        if pname in cols and pname not in o and pname not in ("symbol", "ts"):
            args[pname] = _floats(cols[pname], pname)
    result = _options(fn, **args, **o)
    outputs = list(result) if isinstance(result, tuple) else [result]
    out: dict[str, list[Any]] = {"ts": cols["ts"]}
    if "symbol" in cols:
        out["symbol"] = cols["symbol"]
    if len(outputs) == 1:
        out[name] = _nums(outputs[0])
    else:
        for i, values in enumerate(outputs, 1):
            out[f"{name}_{i}"] = _nums(values)
    return column_table(out)


def column_table(columns: dict[str, list[Any]]) -> dict[str, dict[str, Any]]:
    return {k: column(v) for k, v in columns.items()}


def patterns(bars_json: str, symbol: str | None, names: list[str] | None) -> dict[str, Any]:
    from vietquant.features.patterns import detect_all

    cols = _rows_of(_cols(bars_json), symbol)
    found = detect_all(
        _floats(cols["open"], "open"),
        _floats(cols["high"], "high"),
        _floats(cols["low"], "low"),
        _floats(cols["close"], "close"),
        names,
    )
    out: dict[str, list[Any]] = {"ts": cols["ts"]}
    if "symbol" in cols:
        out["symbol"] = cols["symbol"]
    out.update({k: [int(v) for v in vals] for k, vals in found.items()})
    return column_table(out)


def _allocation(alloc: Any) -> dict[str, Any]:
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
        "info": _plain(dict(alloc.info)),
        "notes": list(alloc.notes),
    }


def _constraints(text: str, names: tuple[str, ...]) -> Any:
    from vietquant.portfolio import Constraints

    raw = json.loads(text)
    if not raw:
        return None
    for key in ("lower", "upper", "current"):
        if key in raw:
            raw[key] = _by_name(raw[key], names, key)
    for key in ("group_bounds", "net_bounds"):
        if key in raw and isinstance(raw[key], dict):
            raw[key] = {k: tuple(v) for k, v in raw[key].items()}
        elif key in raw and isinstance(raw[key], list):
            raw[key] = tuple(raw[key])
    return _options(Constraints, **raw)


def mean_risk(
    returns_json: str,
    measure: str,
    objective: str,
    mu_json: str,
    constraints_json: str,
    options_json: str,
) -> dict[str, Any]:
    from vietquant.portfolio import as_returns
    from vietquant.portfolio import mean_risk as run

    names, rows = as_returns(json.loads(returns_json))
    alloc = _options(
        run,
        rows,
        measure,
        objective,
        mu=_by_name(json.loads(mu_json), names, "mu"),
        constraints=_constraints(constraints_json, names),
        names=names,
        **json.loads(options_json),
    )
    return _allocation(alloc)


def hierarchical(method: str, returns_json: str, mu_json: str, options_json: str) -> dict[str, Any]:
    from vietquant.portfolio import as_returns
    from vietquant.portfolio.hierarchical import herc, nco

    names, rows = as_returns(json.loads(returns_json))
    o = json.loads(options_json)
    if isinstance(o.get("clusters"), list) and all(isinstance(c, str) for c in o["clusters"]):
        o["clusters"] = dict(zip(names, o["clusters"], strict=True))
    if method == "herc":
        alloc = _options(herc, rows, names=names, **o)
    elif method == "nco":
        alloc = _options(nco, rows, names=names, mu=_by_name(json.loads(mu_json), names, "mu"), **o)
    else:
        raise ValueError("method must be 'herc' or 'nco'")
    return _allocation(alloc)


def discrete_allocation(
    weights_json: str, prices_json: str, cash: str, lots_json: str, method: str, options_json: str
) -> dict[str, Any]:
    from vietquant.portfolio import discrete_allocation as run

    weights = json.loads(weights_json)
    lots = json.loads(lots_json)
    if isinstance(lots, dict):  # an R named vector: matched by name, extra names are unused
        missing = [s for s in weights if s not in lots]
        if missing:
            raise ValueError(f"no lot size for {', '.join(missing)}")
    result = _options(
        run,
        weights,
        {k: Decimal(str(v)) for k, v in json.loads(prices_json).items()},
        Decimal(cash),
        lots,
        method,
        **json.loads(options_json),
    )
    symbols = list(result.lots)
    cols = column_table(
        {
            "symbol": symbols,
            "lots": [int(result.lots[s]) for s in symbols],
            "shares": [int(result.shares[s]) for s in symbols],
            "notional": [float(result.notional[s]) for s in symbols],
            "fees": [float(result.fees[s]) for s in symbols],
            "target": [float(result.targets[s]) for s in symbols],
        }
    )
    return {
        "table": cols,
        "summary": {
            "method": result.method,
            "cash": float(result.cash),
            "spent": float(result.spent),
            "leftover": float(result.leftover),
            "gap": float(result.gap),
            "tracking_gap": result.tracking_gap,
            "optimal": result.optimal,
            "notes": list(result.notes),
        },
    }


def event_study(
    events_json: str, prices_json: str, benchmark_json: str | None, options_json: str
) -> dict[str, Any]:
    from vietquant.core.domain import to_ns
    from vietquant.research.event_study import event_study as run
    from vietquant.tables import Table

    def series(rows: dict[str, list[Any]]) -> tuple[list[int], list[float]]:
        """``(ns, close)`` in time order: the event study bisects and differences the series."""
        pairs = sorted(
            zip([to_ns(t) for t in rows["ts"]], _floats(rows["close"], "close"), strict=True)
        )
        return [t for t, _ in pairs], [c for _, c in pairs]

    cols = _cols(prices_json)
    prices = {symbol: series(_rows_of(cols, symbol)) for symbol in dict.fromkeys(cols["symbol"])}
    benchmark = None if benchmark_json is None else series(_cols(benchmark_json))
    ev = json.loads(events_json)
    ev["ts"] = [_parse(v) for v in ev["ts"]]
    o = json.loads(options_json)
    for key in ("window", "estimation"):
        if key in o:
            o[key] = tuple(int(v) for v in o[key])
    res = _options(run, Table(ev, name="events"), prices, benchmark=benchmark, **o)
    skipped = [
        [s, t.isoformat() if isinstance(t, datetime) else str(t), r] for s, t, r in res.skipped
    ]
    return {
        "table": table_columns(res.table),
        "events": table_columns(res.events),
        "skipped": skipped,
    }


def montecarlo(returns_json: str, options_json: str) -> dict[str, Any]:
    from vietquant.analytics import montecarlo as run

    returns = _floats(json.loads(returns_json), "returns")
    return _plain(_options(run, returns, **json.loads(options_json)))


def hft_run(config_json: str) -> dict[str, Any]:
    from vietquant.hft.config import run_config

    payload = run_config(json.loads(config_json)).to_dict()
    equity = payload["equity"]
    fills = payload["fills"]
    return {
        "stats": _plain(payload["stats"]),
        "equity": column_table(
            {
                "ts_ns": [str(e["ts_ns"]) for e in equity],
                "position": [float(e["position"]) for e in equity],
                "equity": [float(e["equity"]) for e in equity],
            }
        ),
        "fills": column_table(
            {
                "ts_ns": [str(f["exch_ts"]) for f in fills],
                "order_id": [f["order_id"] for f in fills],
                "side": [f["side"] for f in fills],
                "price_ticks": [f["price_ticks"] for f in fills],
                "qty_lots": [f["qty_lots"] for f in fills],
                "maker": [bool(f["maker"]) for f in fills],
                "fee": [float(f["fee"]) for f in fills],
            }
        ),
    }


def audit_lookahead(config_json: str, base_dir: str | None, options_json: str) -> dict[str, Any]:
    from pathlib import Path

    from vietquant import lab
    from vietquant.backtest.strategy import build_strategy
    from vietquant.core.spec import resolve_file_params
    from vietquant.data.spec import load_data
    from vietquant.research.lookahead import audit_lookahead as run

    spec = json.loads(config_json)
    if not isinstance(spec, dict) or "data" not in spec or "strategy" not in spec:
        raise ValueError("config must be an object with 'data' and 'strategy'")
    base = None if base_dir is None else Path(base_dir)
    loaded = load_data(spec["data"], base_dir=base)
    name, params = lab.strategy_spec(spec["strategy"])
    params = resolve_file_params(params, base)
    config = lab.backtest_config(spec, loaded.data.symbols, base_dir=base)
    instruments = loaded.instruments
    if config.markets:
        instruments = lab.with_market_instruments(instruments, config.markets)

    def factory(_data: Any) -> Any:
        return build_strategy(name, params)

    report = _options(run, factory, loaded.data, instruments, config, **json.loads(options_json))
    return _plain(report.to_dict())


def continuous_futures(contracts_json: str, options_json: str) -> dict[str, Any]:
    from datetime import date

    from vietquant.data.continuous import ContractBar, ContractSeries, continuous_series

    cols = json.loads(contracts_json)
    o = json.loads(options_json)
    n = len(cols["symbol"])
    by_symbol: dict[str, list[ContractBar]] = {}
    expiry: dict[str, date | None] = {}
    for i in range(n):
        symbol = cols["symbol"][i]
        by_symbol.setdefault(symbol, []).append(
            ContractBar(
                date.fromisoformat(str(cols["day"][i])[:10]),
                *(Decimal(str(cols[k][i])) for k in ("open", "high", "low", "close")),
                Decimal(str(cols["volume"][i])) if "volume" in cols else Decimal(0),
                Decimal(str(cols["open_interest"][i])) if "open_interest" in cols else Decimal(0),
            )
        )
        if "expiry" in cols and cols["expiry"][i] is not None:
            expiry[symbol] = date.fromisoformat(str(cols["expiry"][i])[:10])
    series = []
    for symbol, bars in by_symbol.items():
        if symbol in expiry:
            series.append(ContractSeries(symbol, expiry[symbol], tuple(bars)))
        else:
            series.append(ContractSeries.vn30f(symbol, bars))
    result = _options(continuous_series, series, **o)
    return {
        "series": table_columns(result.to_table()),
        "rolls": table_columns(result.roll_table()),
        "roll": result.roll,
        "adjust": result.adjust,
    }


def vn30f_settlement(kind: str, data_json: str, options_json: str) -> str:
    from datetime import date, time

    from vietquant.markets.vn30f import daily_settlement_price, final_settlement_price

    cols = json.loads(data_json)
    o = json.loads(options_json)
    if kind == "final":
        ticks = [
            (_parse(t), Decimal(str(v))) for t, v in zip(cols["ts"], cols["value"], strict=True)
        ]
        if o.get("day") is not None:
            o["day"] = date.fromisoformat(o["day"])
        for key in ("window_start", "continuous_end", "window_end"):
            if key in o:
                o[key] = time.fromisoformat(o[key])
        return str(_options(final_settlement_price, ticks, **o))
    if kind == "daily":
        n = len(cols["price"])
        trades = [
            (
                Decimal(str(cols["price"][i])),
                int(cols["volume"][i]),
                bool(cols["opening_auction"][i]) if "opening_auction" in cols else False,
                bool(cols["negotiated"][i]) if "negotiated" in cols else False,
            )
            for i in range(n)
        ]
        return str(_options(daily_settlement_price, trades, **o))
    raise ValueError("kind must be 'final' or 'daily'")
