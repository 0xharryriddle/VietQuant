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
