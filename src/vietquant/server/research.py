"""Research endpoints: search, walk-forward, factors, HFT, portfolio optimisation, audits.

Every endpoint is ``POST`` with the ``trader`` role (like ``/backtest``), validates its body
strictly (unknown keys, wrong types and out-of-range numbers are ``400``), runs on the job pool
(``?async=1`` returns ``202`` and a job id) and answers ``{"job", "result", "evidence"}``.  The
``evidence`` block carries the SHA-256 of the canonical request (``config_hash``), the data
fingerprint (``data_hash``), the server limits that applied and, for searches, the report of a
throw-away study that counted every trial (deflated Sharpe, PBO), so a result can be checked and
reproduced.

Data is restricted exactly as for ``/backtest``: ``synthetic`` or a workspace-relative ``csv``.
Work is bounded by size caps (bars, symbols, trials, folds, HFT duration) and by the server
limits ``max_trials``, ``max_workers`` and ``research_timeout_s`` (:class:`ServerConfig`).  A
timeout is soft: a search stops asking for new trials once it is exceeded and says so
(``timed_out``).  Jobs cannot be cancelled once admitted, as for every other job; the queue is
bounded by ``max_jobs`` and ``max_queue``.
"""

from __future__ import annotations

import copy
import math
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vietquant.server.routes import (
    ApiError,
    Request,
    Response,
    RouteTable,
    _config_object,
    _json_ready,
    _run,
    lab_guard,
    restrict_data,
    restrict_lab_files,
    workspace_file,
)

__all__ = ["register_research_routes"]

MAX_BARS = 100_000  # symbols x bars of one data set
MAX_PERIODS = 5_000
MAX_SYMBOLS = 30
MAX_FOLDS = 20
MAX_SPACE_PARAMS = 16
MAX_EXPRESSION_CHARS = 1_000
MAX_TABLE_ROWS = 1_000
MAX_PORTFOLIO_ASSETS = 30
MAX_MEAN_RISK_ASSETS = 15
MAX_MEAN_RISK_SCENARIOS = 250
MAX_HIERARCHICAL_SCENARIOS = 2_000
MAX_AUDIT_SAMPLES = 40
MAX_HFT_DURATION_S = 300.0
MAX_HFT_DEPTH = 20
MAX_HFT_RATE = 200.0
MAX_HFT_SNAPSHOTS = 50_000
MAX_HFT_TAPE_BYTES = 32 << 20
MAX_HFT_ROWS = 1_000
MIN_HFT_RECORD_NS = 100_000_000
_LAB_FORBIDDEN = ("study", "sweep")
_NOTE = " Pass ?async=1 to get 202 and a job id instead of waiting."


# ------------------------------------------------------------------------------ validation


def _bad(message: str) -> ApiError:
    return ApiError(400, "invalid_config", message)


def _only(body: dict[str, Any], required: set[str], optional: set[str], where: str) -> None:
    missing = sorted(required - set(body))
    if missing:
        raise _bad(f"{where} is missing {missing}.")
    extra = sorted(set(body) - required - optional)
    if extra:
        raise _bad(f"{where} has unknown keys {extra}.")


def _object(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _bad(f"{where} must be an object.")
    return value


def _int(body: dict[str, Any], key: str, default: int | None, low: int, high: int) -> int:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _bad(f"{key} must be an integer between {low} and {high}.")
    return value


def _number(
    body: dict[str, Any], key: str, default: float | None, low: float, high: float
) -> float:
    value = body.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise _bad(f"{key} must be a number between {low:g} and {high:g}.")
    return float(value)


def _choice(body: dict[str, Any], key: str, default: str, choices: tuple[str, ...]) -> str:
    value = body.get(key, default)
    if not isinstance(value, str) or value not in choices:
        raise _bad(f"{key} must be one of {list(choices)}.")
    return value


def _flag(body: dict[str, Any], key: str, default: bool) -> bool:
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise _bad(f"{key} must be true or false.")
    return value


def _text(body: dict[str, Any], key: str, limit: int = 200) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise _bad(f"{key} must be a non-empty string of at most {limit} characters.")
    return value


def _workspace(req: Request) -> str | None:
    return req.server.config.workspace


def _base_dir(req: Request) -> Path | None:
    workspace = _workspace(req)
    return Path(workspace) if workspace else None


def _data_spec(value: object, req: Request, where: str = "data") -> dict[str, Any]:
    """A ``data`` section: synthetic (size-capped) or one workspace csv."""
    spec = _object(value, where)
    restrict_data(spec, _workspace(req), where)
    synthetic = spec.get("synthetic")
    if isinstance(synthetic, dict):
        periods, symbols = synthetic.get("periods"), synthetic.get("symbols")
        if isinstance(periods, int) and not isinstance(periods, bool) and periods > MAX_PERIODS:
            raise _bad(f"{where}.synthetic.periods is limited to {MAX_PERIODS}.")
        if isinstance(symbols, list) and len(symbols) > MAX_SYMBOLS:
            raise _bad(f"{where}.synthetic.symbols is limited to {MAX_SYMBOLS}.")
    return spec


def _load(spec: dict[str, Any], req: Request) -> Any:
    """Load a (guarded) data spec through the lab and enforce the size cap."""
    from vietquant.data.spec import load_data

    loaded = load_data(spec, base_dir=_base_dir(req))
    data = loaded.data
    if len(data.symbols) > MAX_SYMBOLS or len(data.symbols) * len(data.timeline) > MAX_BARS:
        raise _bad(f"the data is limited to {MAX_SYMBOLS} symbols and {MAX_BARS} bars in total.")
    return loaded


def _lab_config(value: object, req: Request, where: str = "config") -> dict[str, Any]:
    """A lab backtest config for a search or audit: guarded files, no study/sweep, capped data."""
    config = _object(value, where)
    for key in _LAB_FORBIDDEN:
        if key in config:
            raise _bad(f"{where}.{key} is not accepted here: the server keeps its own study.")
    # the client's data path is checked as given; restrict_lab_files then makes it absolute
    _data_spec(config.get("data"), req, f"{where}.data")
    return restrict_lab_files(config, _workspace(req))


def _evaluator(config: dict[str, Any], req: Request) -> Any:
    """The lab evaluator of a search: every trial's spec is re-checked against the workspace
    after the search parameters were applied (they rewrite the config past the first check)."""
    from vietquant.research.optimize import LabEvaluator

    return LabEvaluator(config, base_dir=_base_dir(req), guard=lab_guard(_workspace(req)))


def _space(value: object) -> dict[str, Any]:
    """A search space whose parameter and derived names pass the shared allowlist."""
    from vietquant import lab
    from vietquant.research.search import SearchError, check_untrusted_spec

    space = _object(value, "space")
    try:
        check_untrusted_spec(space)
    except SearchError as exc:
        raise _bad(str(exc)) from None
    params = space.get("params") if isinstance(space.get("params"), dict) else space
    if not 1 <= len(params) <= MAX_SPACE_PARAMS:
        raise _bad(f"space needs 1 to {MAX_SPACE_PARAMS} parameters.")
    derived = space.get("derived") if isinstance(space.get("params"), dict) else None
    names = [*params, *(derived if isinstance(derived, dict) else ())]
    try:
        for name in names:
            lab.check_search_name(name)
    except lab.LabConfigError as exc:
        raise _bad(str(exc)) from None
    return space


def _sampler(body: dict[str, Any]) -> str | dict[str, Any]:
    from vietquant.research.search import samplers

    value = body.get("sampler", "random")
    name = value.get("name") if isinstance(value, dict) else value
    if not isinstance(name, str) or name.lower() not in samplers:
        raise _bad(f"sampler must be one of {samplers.names()} or an object with a name.")
    return value


@contextmanager
def _invalid() -> Iterator[None]:
    """Library validation errors inside a job are client errors, not ``run_failed``."""
    try:
        yield
    except ApiError:
        raise
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
        message = str(exc) or type(exc).__name__
        raise _bad(message[:500]) from None
    except OSError:
        raise _bad("A file referenced by the request could not be read.") from None


def _evidence(
    req: Request,
    endpoint: str,
    body: dict[str, Any],
    *,
    data: Any = None,
    study: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    from vietquant.experiments.registry import config_hash, fingerprint

    cfg = req.server.config
    out: dict[str, Any] = {
        "endpoint": endpoint,
        "config_hash": config_hash(body),
        "data_hash": None if data is None else fingerprint(data),
        "limits": {
            "max_trials": cfg.max_trials,
            "max_workers": cfg.max_workers,
            "timeout_s": cfg.research_timeout_s,
        },
        "study": study,
    }
    out.update(extra)
    return out


def _search_options(body: dict[str, Any], req: Request) -> dict[str, Any]:
    cfg = req.server.config
    workers = _int(body, "workers", 1, 1, cfg.max_workers)
    trials = _int(body, "n_trials", min(50, cfg.max_trials), 1, cfg.max_trials)
    objective = body.get("objective")
    if objective is not None and (not isinstance(objective, str) or len(objective) > 64):
        raise _bad("objective must be a metric or loss name.")
    min_trades = body.get("min_trades")
    if min_trades is not None:
        min_trades = _int(body, "min_trades", None, 0, 1_000_000)
    timeout = _number(body, "timeout", cfg.research_timeout_s, 0.001, cfg.research_timeout_s)
    return {
        "sampler": _sampler(body),
        "n_trials": trials,
        "objective": objective,
        "workers": workers,
        "engine": "thread" if workers > 1 else "serial",
        "seed": _int(body, "seed", 0, 0, 2**31 - 1),
        "timeout": timeout,
        "min_trades": min_trades,
        "base_dir": _base_dir(req),
    }


_SEARCH_KEYS = {
    "sampler", "n_trials", "objective", "workers", "seed", "timeout", "min_trades",
}  # fmt: skip


@contextmanager
def _study(name: str, hypothesis: str) -> Iterator[Any]:
    """A throw-away study in a temp directory: it counts the trials, nothing persists."""
    from vietquant.research.study import Study

    with tempfile.TemporaryDirectory(prefix="vq-study-") as tmp:
        yield Study.open(name, path=Path(tmp) / "study.db", hypothesis=hypothesis)


# ------------------------------------------------------------------------------ /optimize


async def _optimize(req: Request) -> dict | Response:
    body = _config_object(req)
    _only(body, {"config", "space"}, _SEARCH_KEYS, "body")
    config = _lab_config(body["config"], req)
    space = _space(body["space"])
    options = _search_options(body, req)

    def job() -> dict[str, Any]:
        from vietquant.research.optimize import optimize

        with _invalid():
            loaded = _load(config["data"], req)
            with _study("optimize", "POST /optimize") as study:
                result = optimize(_evaluator(config, req), space, study=study, **options)
                report = study.report().to_dict()
            payload = result.to_dict()
            payload["trials"] = result.table().to_dict()
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(
                _evidence(req, "optimize", body, data=loaded.data, study=report)
            ),
        }

    return await _run(req, "optimize", job)


# ------------------------------------------------------------------------------ /walk-forward


async def _walk_forward(req: Request) -> dict | Response:
    body = _config_object(req)
    _only(
        body,
        {"config", "space", "splitter"},
        _SEARCH_KEYS | {"test_objective", "rank_candidates"},
        "body",
    )
    config = _lab_config(body["config"], req)
    space = _space(body["space"])
    options = _search_options(body, req)
    split = _object(body["splitter"], "splitter")
    _only(split, {"train", "test"}, {"step", "purge", "embargo", "anchored"}, "splitter")
    train = _int(split, "train", None, 2, MAX_BARS)
    test = _int(split, "test", None, 2, MAX_BARS)
    step = _int(split, "step", test, 1, MAX_BARS)
    purge = _int(split, "purge", 0, 0, MAX_BARS)
    embargo = _int(split, "embargo", 0, 0, MAX_BARS)
    anchored = _flag(split, "anchored", False)
    test_objective = body.get("test_objective")
    if test_objective is not None and (
        not isinstance(test_objective, str) or len(test_objective) > 64
    ):
        raise _bad("test_objective must be a metric or loss name.")
    rank = _flag(body, "rank_candidates", True)

    def job() -> dict[str, Any]:
        from vietquant.research.optimize import walk_forward_optimize
        from vietquant.research.splitter import Splitter

        with _invalid():
            loaded = _load(config["data"], req)
            splitter = Splitter.rolling(
                train, test, step, purge=purge, embargo=embargo, anchored=anchored
            )
            n_folds = len(splitter.split(list(range(len(loaded.data.timeline)))))
            if n_folds > MAX_FOLDS:
                raise _bad(f"the splitter makes {n_folds} folds; the limit is {MAX_FOLDS}.")
            with _study("walk-forward", "POST /walk-forward") as study:
                result = walk_forward_optimize(
                    _evaluator(config, req),
                    space,
                    splitter,
                    test_objective=test_objective,
                    rank_candidates=rank,
                    study=study,
                    **options,
                )
                report = study.report().to_dict()
            payload = result.to_dict()
            payload["oos_equity"] = list(result.oos_equity)
            payload["n_folds"] = len(result.folds)
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(
                _evidence(req, "walk-forward", body, data=loaded.data, study=report)
            ),
        }

    return await _run(req, "walk-forward", job)


# ------------------------------------------------------------------------------ /factor


_ENGINES = ("auto", "python", "numpy")


def _tail(table: Any, n: int) -> dict[str, list[object]]:
    columns = table.to_dict()
    return {name: values[-n:] for name, values in columns.items()}


async def _factor_eval(req: Request) -> dict | Response:
    body = _config_object(req)
    _only(
        body,
        {"expression", "data"},
        {"symbols", "label", "vwap", "engine", "tail"},
        "body",
    )
    expression = _text(body, "expression", MAX_EXPRESSION_CHARS)
    data_spec = _data_spec(body["data"], req)
    symbols = body.get("symbols")
    if symbols is not None and (
        not isinstance(symbols, list)
        or not 1 <= len(symbols) <= MAX_SYMBOLS
        or not all(isinstance(s, str) and s for s in symbols)
    ):
        raise _bad(f"symbols must be a list of 1 to {MAX_SYMBOLS} names.")
    label = _flag(body, "label", False)
    vwap = _choice(body, "vwap", "none", ("none", "typical"))
    engine = _choice(body, "engine", "auto", _ENGINES)
    tail = _int(body, "tail", 20, 1, MAX_TABLE_ROWS)

    def job() -> dict[str, Any]:
        from vietquant.features.expr import compile_expr, compile_label

        with _invalid():
            loaded = _load(data_spec, req)
            expr = (compile_label if label else compile_expr)(expression)
            table = expr.evaluate(
                loaded.data,
                symbols,
                vwap="typical" if vwap == "typical" else None,
                engine=engine,
            )
            values = [
                v
                for column in table.columns
                if column not in ("ts", "symbol")
                for v in table[column]
                if isinstance(v, int | float) and math.isfinite(v)
            ]
            payload = {
                "expression": expr.canonical,
                "hash": expr.hash(),
                "label": label,
                "n_rows": len(table),
                "n_finite": len(values),
                "mean": math.fsum(values) / len(values) if values else None,
                "columns": list(table.columns),
                "tail": _tail(table, tail),
            }
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(_evidence(req, "factor/eval", body, data=loaded.data)),
        }

    return await _run(req, "factor-eval", job)


async def _factor_mine(req: Request) -> dict | Response:
    from vietquant.research.mining import METRICS

    body = _config_object(req)
    _only(
        body,
        {"data"},
        {
            "proposer", "seed", "rounds", "batch", "depth", "metric", "horizon", "holdout",
            "min_names", "top", "engine",
        },
        "body",
    )  # fmt: skip
    cap = req.server.config.max_trials
    data_spec = _data_spec(body["data"], req)
    proposer = _choice(body, "proposer", "grammar_random", ("grammar_random", "mutate"))
    seed = _int(body, "seed", 0, 0, 2**31 - 1)
    rounds = _int(body, "rounds", min(10, cap), 1, cap)
    batch = _int(body, "batch", 8, 1, 32)
    if rounds * batch > cap:
        raise _bad(f"rounds x batch is {rounds * batch}; the server limit is {cap} candidates.")
    depth = _int(body, "depth", 3, 1, 4)
    metric = _choice(body, "metric", "rank_ic", tuple(METRICS))
    horizon = _int(body, "horizon", 1, 1, 60)
    holdout = body.get("holdout")
    if holdout is not None:
        holdout = _number(body, "holdout", None, 0.05, 0.5)
    min_names = _int(body, "min_names", 5, 3, MAX_SYMBOLS)
    top = _int(body, "top", 10, 1, 50)
    engine = _choice(body, "engine", "auto", _ENGINES)

    def job() -> dict[str, Any]:
        from vietquant.analytics import resolve_periods_per_year
        from vietquant.research.mining import GrammarRandom, Mutator, mine

        with _invalid():
            loaded = _load(data_spec, req)
            if proposer == "grammar_random":
                source: Any = GrammarRandom(seed, depth=depth, batch=batch)
            else:
                source = Mutator(
                    seed,
                    batch=batch,
                    generator=GrammarRandom(seed + 1, depth=min(depth, 2), batch=batch),
                )
            # the request names its data source; mine() alone could not tell synthetic bars
            clock = resolve_periods_per_year(
                loaded.data.timeline, synthetic=loaded.source == "synthetic"
            )
            with _study("factor-mine", "POST /factor/mine") as study:
                result = mine(
                    study,
                    loaded.data,
                    source,
                    rounds=rounds,
                    metric=metric,
                    horizon=horizon,
                    holdout=holdout,
                    min_names=min_names,
                    top=top,
                    engine=engine,
                    periods_per_year=clock.periods_per_year,
                )
            payload = result.to_dict()
            report = payload.pop("report")
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(
                _evidence(req, "factor/mine", body, data=loaded.data, study=report)
            ),
        }

    return await _run(req, "factor-mine", job)


# ------------------------------------------------------------------------------ /hft


_HFT_TOP = {
    "data", "asset", "latency", "queue", "exchange", "fees", "initial_cash",
    "record_interval_ns", "strategy",
}  # fmt: skip


def _hft_config(body: dict[str, Any], req: Request) -> tuple[dict[str, Any], Path | None]:
    """A copy of the hft config with workspace files resolved and every size bounded."""
    unknown = sorted(set(body) - _HFT_TOP)
    if unknown:
        raise _bad(f"body has unknown keys {unknown}.")
    cfg = copy.deepcopy(body)
    data = _object(cfg.setdefault("data", {}), "data")
    source = data.get("source", "synthetic")
    tape: Path | None = None
    if source == "synthetic":
        _only(
            data,
            set(),
            {
                "source", "seed", "duration_s", "initial_price", "depth",
                "snapshot_interval_ms", "feed_latency_ns", "feed_jitter_ns", "flow",
            },
            "data",
        )  # fmt: skip
        duration = _number(data, "duration_s", 60.0, 0.001, MAX_HFT_DURATION_S)
        _int(data, "depth", 10, 1, MAX_HFT_DEPTH)
        interval = _int(data, "snapshot_interval_ms", 10, 1, 3_600_000)
        _int(data, "seed", 0, 0, 2**31 - 1)
        if duration * 1000.0 / interval > MAX_HFT_SNAPSHOTS:
            raise _bad(f"data would sample more than {MAX_HFT_SNAPSHOTS} book snapshots.")
        flow = _object(data.get("flow", {}), "data.flow")
        _int(flow, "levels", 10, 1, MAX_HFT_DEPTH)
        for key in ("limit_rate", "market_rate", "cancel_rate"):
            _number(flow, key, 1.0, 0.0, MAX_HFT_RATE)
    elif source == "csv":
        _only(data, {"path"}, {"source"}, "data")
        tape = workspace_file(data["path"], _workspace(req), "data.path")
        if tape.stat().st_size > MAX_HFT_TAPE_BYTES:
            raise _bad(f"data.path is larger than {MAX_HFT_TAPE_BYTES >> 20} MiB.")
        data["path"] = str(tape)
    else:
        raise _bad("the server accepts only 'synthetic' or workspace 'csv' tapes.")
    latency = cfg.get("latency")
    if isinstance(latency, dict) and latency.get("model") == "intp":
        latency["table"] = str(
            workspace_file(latency.get("table"), _workspace(req), "latency.table")
        )
    strategy = cfg.get("strategy")
    if strategy is not None:
        strategy = _object(strategy, "strategy")
        if "callable" in strategy:
            raise _bad("strategy.callable is not accepted: use a built-in strategy name.")
    _int(cfg, "record_interval_ns", 1_000_000_000, MIN_HFT_RECORD_NS, 10**12)
    return cfg, tape


def _downsample(rows: list[Any], limit: int) -> list[Any]:
    if len(rows) <= limit:
        return rows
    step = math.ceil(len(rows) / limit)
    return rows[::step]


async def _hft(req: Request) -> dict | Response:
    body = _config_object(req)
    cfg, tape = _hft_config(body, req)

    def job() -> dict[str, Any]:
        from vietquant.experiments.registry import file_sha256
        from vietquant.hft.config import run_config

        with _invalid():
            payload = run_config(cfg).to_dict()
            fills, equity = payload["fills"], payload["equity"]
            payload["n_fills"] = len(fills)
            payload["n_equity_samples"] = len(equity)
            payload["fills"] = fills[:MAX_HFT_ROWS]
            payload["equity"] = _downsample(equity, MAX_HFT_ROWS)
            payload["truncated"] = len(fills) > MAX_HFT_ROWS or len(equity) > MAX_HFT_ROWS
            tape_hash = None if tape is None else file_sha256(tape)
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(_evidence(req, "hft", body, tape_sha256=tape_hash)),
        }

    return await _run(req, "hft", job)


# ------------------------------------------------------------------------------ /portfolio


_PORTFOLIO_METHODS = ("mean_risk", "herc", "nco")
_HERC_MEASURES = ("variance", "cvar", "mad")
_LINKAGES = ("single", "complete", "average", "ward")
_DISTANCES = ("pearson", "spearman", "vi")  # kendall / dcorr are O(T^2) per pair


def _clusters(params: dict[str, Any], n_assets: int) -> int | str:
    value = params.get("n_clusters", "gap")
    if isinstance(value, str):
        return _choice(params, "n_clusters", "gap", ("gap", "silhouette"))
    return _int(params, "n_clusters", None, 1, n_assets)


def _price_rows(data: Any, symbols: list[str]) -> tuple[list[int], list[list[float]]]:
    base: list[int] | None = None
    columns = []
    for symbol in symbols:
        stamps, close = data.series(symbol, "close")
        if base is None:
            base = stamps
        elif stamps != base:
            raise _bad("portfolio symbols must share the same timestamps.")
        columns.append([float(c) for c in close])
    assert base is not None
    return base, [list(row) for row in zip(*columns, strict=True)]


async def _portfolio_optimize(req: Request) -> dict | Response:
    body = _config_object(req)
    _only(body, {"data", "method"}, {"symbols", "lookback", "params", "constraints"}, "body")
    data_spec = _data_spec(body["data"], req)
    from vietquant.portfolio.optimize import optimizers

    methods = tuple(m for m in _PORTFOLIO_METHODS if m != "mean_risk" or m in optimizers)
    method = _choice(body, "method", "mean_risk", methods)
    symbols = body.get("symbols")
    if symbols is not None and (
        not isinstance(symbols, list)
        or not 2 <= len(symbols) <= MAX_PORTFOLIO_ASSETS
        or not all(isinstance(s, str) and s for s in symbols)
        or len(set(symbols)) != len(symbols)
    ):
        raise _bad(f"symbols must be 2 to {MAX_PORTFOLIO_ASSETS} distinct names.")
    max_rows = MAX_MEAN_RISK_SCENARIOS if method == "mean_risk" else MAX_HIERARCHICAL_SCENARIOS
    lookback = _int(body, "lookback", max_rows, 20, max_rows)
    params = _object(body.get("params", {}), "params")
    constraints = _object(body.get("constraints", {}), "constraints")
    if constraints and method != "mean_risk":
        raise _bad("constraints apply to method 'mean_risk' only.")

    def build_run(names: list[str]) -> Callable[[list[list[float]]], Any]:
        n = len(names)
        if method == "mean_risk":
            return _mean_risk_runner(params, constraints, names)
        if method == "herc":
            _only(
                params, set(),
                {"measure", "linkage_method", "distance", "n_clusters", "max_clusters", "alpha"},
                "params",
            )  # fmt: skip
            options: dict[str, Any] = {
                "measure": _choice(params, "measure", "variance", _HERC_MEASURES),
                "linkage_method": _choice(params, "linkage_method", "ward", _LINKAGES),
                "distance": _choice(params, "distance", "pearson", _DISTANCES),
                "n_clusters": _clusters(params, n),
                "alpha": _number(params, "alpha", 0.05, 0.001, 0.5),
            }
            if "max_clusters" in params:
                options["max_clusters"] = _int(params, "max_clusters", None, 1, n)
            from vietquant.portfolio import herc

            return lambda rows: herc(rows, names=names, **options)
        _only(
            params, set(),
            {"inner", "outer", "linkage_method", "distance", "n_clusters", "max_clusters"},
            "params",
        )  # fmt: skip
        from vietquant.portfolio import OPTIMIZERS, SCENARIO_OPTIMIZERS, mean_returns, nco

        on = optimizers.names()
        solvers = tuple(m for m in OPTIMIZERS if m in on) + tuple(
            m for m in on if m not in OPTIMIZERS and m not in SCENARIO_OPTIMIZERS
        )
        options = {
            "inner": _choice(params, "inner", "min_variance", solvers),
            "outer": _choice(params, "outer", "min_variance", solvers),
            "linkage_method": _choice(params, "linkage_method", "ward", _LINKAGES),
            "distance": _choice(params, "distance", "pearson", _DISTANCES),
            "n_clusters": _clusters(params, n),
        }
        if "max_clusters" in params:
            options["max_clusters"] = _int(params, "max_clusters", None, 1, n)
        return lambda rows: nco(rows, names=names, mu=mean_returns(rows), **options)

    def job() -> dict[str, Any]:
        from vietquant.portfolio import returns_from_prices

        with _invalid():
            loaded = _load(data_spec, req)
            data = loaded.data
            names = list(symbols) if symbols is not None else list(data.symbols)
            unknown = sorted(set(names) - set(data.symbols))
            if unknown:
                raise _bad(f"symbols not in the data: {unknown}.")
            limit = MAX_MEAN_RISK_ASSETS if method == "mean_risk" else MAX_PORTFOLIO_ASSETS
            if not 2 <= len(names) <= limit:
                raise _bad(f"{method} needs 2 to {limit} assets (got {len(names)}).")
            run = build_run(names)
            stamps, prices = _price_rows(data, names)
            rows = returns_from_prices(prices[-(lookback + 1) :])
            allocation = run(rows)
            weights = list(allocation.weights)
            series = [sum(w * r for w, r in zip(weights, row, strict=True)) for row in rows]
            mean = math.fsum(series) / len(series)
            var = math.fsum((x - mean) ** 2 for x in series) / max(len(series) - 1, 1)
            payload = {
                "method": allocation.method,
                "weights": allocation.as_dict(),
                "cash": allocation.cash,
                "objective": allocation.objective,
                "converged": allocation.converged,
                "info": dict(allocation.info),
                "notes": list(allocation.notes),
                "n_assets": len(names),
                "n_observations": len(rows),
                "period": [stamps[-len(rows) - 1], stamps[-1]],
                "in_sample": {"mean_return": mean, "volatility": math.sqrt(var)},
            }
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(_evidence(req, "portfolio/optimize", body, data=data)),
        }

    return await _run(req, "portfolio-optimize", job)


def _mean_risk_runner(
    params: dict[str, Any], constraints: dict[str, Any], names: list[str]
) -> Callable[[list[list[float]]], Any]:
    from vietquant.portfolio import MEASURES, OBJECTIVES, Constraints, optimize
    from vietquant.portfolio.riskmeasures import risk_measures

    _only(
        params, set(),
        {"measure", "objective", "level", "risk_aversion", "risk_limit", "min_return",
         "risk_free", "target"},
        "params",
    )  # fmt: skip
    options: dict[str, Any] = {
        "measure": _choice(
            params, "measure", "cvar", tuple(m for m in MEASURES if m in risk_measures)
        ),
        "objective": _choice(params, "objective", "min_risk", tuple(OBJECTIVES)),
        "level": _number(params, "level", 0.95, 0.5, 0.999),
        "risk_aversion": _number(params, "risk_aversion", 1.0, 1e-6, 1e6),
        "risk_free": _number(params, "risk_free", 0.0, -1.0, 1.0),
        "max_cuts": 100,
    }
    for key, low, high in (
        ("risk_limit", 1e-9, 10.0),
        ("min_return", -1.0, 1.0),
        ("target", -1.0, 1.0),
    ):
        if key in params:
            options[key] = _number(params, key, None, low, high)
    _only(constraints, set(), {"long_only", "lower", "upper", "budget", "max_gross"}, "constraints")
    spec: dict[str, Any] = {}
    if "long_only" in constraints:
        spec["long_only"] = _flag(constraints, "long_only", True)
    for key, low, high in (
        ("lower", -10.0, 10.0),
        ("upper", -10.0, 10.0),
        ("budget", 0.001, 10.0),
        ("max_gross", 0.001, 10.0),
    ):
        if key in constraints:
            spec[key] = _number(constraints, key, None, low, high)
    options["constraints"] = Constraints(**spec)
    return lambda rows: optimize("mean_risk", returns=rows, names=names, **options)


# ------------------------------------------------------------------------------ /audit


async def _audit_lookahead(req: Request) -> dict | Response:
    body = _config_object(req)
    _only(
        body,
        {"config"},
        {"n_signals", "n_quiet", "min_signals", "seed", "tolerance"},
        "body",
    )
    config = _lab_config(body["config"], req)
    for key in ("data", "strategy"):
        if key not in config:
            raise _bad(f"config is missing {[key]}.")
    limit = min(MAX_AUDIT_SAMPLES, req.server.config.max_trials)
    n_signals = _int(body, "n_signals", max(1, min(20, limit * 4 // 5)), 1, MAX_AUDIT_SAMPLES)
    n_quiet = _int(
        body, "n_quiet", max(0, min(max(1, n_signals // 4), limit - n_signals)), 0, limit
    )
    if n_signals + n_quiet > limit:
        raise _bad(f"n_signals + n_quiet is limited to {limit} backtests.")
    min_signals = _int(body, "min_signals", 5, 0, MAX_AUDIT_SAMPLES)
    seed = _int(body, "seed", 0, 0, 2**31 - 1)
    tolerance = _number(body, "tolerance", 1e-9, 0.0, 1.0)

    def job() -> dict[str, Any]:
        from vietquant import lab
        from vietquant.backtest.strategy import build_strategy
        from vietquant.core.spec import resolve_file_params
        from vietquant.lab.config import _BACKTEST_KEYS, _exit_rules
        from vietquant.research.lookahead import audit_lookahead

        with _invalid():
            unknown = sorted(set(config) - _BACKTEST_KEYS)
            if unknown:
                raise _bad(f"config has unknown keys {unknown}.")
            loaded = _load(config["data"], req)
            base = _base_dir(req)
            name, params = lab.strategy_spec(config["strategy"])
            params = resolve_file_params(params, base)
            bt_config = lab.backtest_config(config, loaded.data.symbols, base_dir=base)
            instruments = loaded.instruments
            if bt_config.markets:
                instruments = lab.with_market_instruments(instruments, bt_config.markets)
            exits = _exit_rules(config.get("exits"))

            def factory(_data: Any) -> Any:
                from vietquant.lab.config import _with_exits

                return _with_exits(build_strategy(name, params), exits)

            report = audit_lookahead(
                factory,
                loaded.data,
                instruments,
                bt_config,
                n_signals=n_signals,
                n_quiet=n_quiet,
                min_signals=min_signals,
                seed=seed,
                tolerance=tolerance,
            )
            payload = report.to_dict()
        return {
            "result": _json_ready(payload),
            "evidence": _json_ready(
                _evidence(req, "audit/lookahead", body, data=loaded.data, status=payload["status"])
            ),
        }

    return await _run(req, "audit-lookahead", job)


# ------------------------------------------------------------------------------ registration


def _schema(properties: dict[str, Any], required: tuple[str, ...], text: str) -> dict[str, Any]:
    return {
        "type": "object",
        "description": text,
        "required": list(required),
        "properties": properties,
        "additionalProperties": False,
    }


_OBJ: dict[str, Any] = {"type": "object", "additionalProperties": True}
_DATA = {**_OBJ, "description": "synthetic or a workspace csv, as for /backtest"}
_SEARCH_PROPS: dict[str, Any] = {
    "config": {**_OBJ, "description": "lab backtest config (docs/configuration.md)"},
    "space": {**_OBJ, "description": "search space (docs/optimization.md)"},
    "sampler": {"type": ["string", "object"]},
    "n_trials": {"type": "integer", "minimum": 1, "description": "capped by the server"},
    "objective": {"type": "string"},
    "workers": {"type": "integer", "minimum": 1, "description": "capped by the server"},
    "seed": {"type": "integer", "minimum": 0},
    "timeout": {"type": "number", "exclusiveMinimum": 0},
    "min_trades": {"type": "integer", "minimum": 0},
}


def register_research_routes(table: RouteTable) -> None:
    """Add the research endpoints; called by :func:`register_builtin_routes`."""
    query = (("async", "1 returns 202 and a job to poll or follow on /ws instead of waiting"),)
    result = {"$ref": "#/components/schemas/ResearchResult"}
    splitter = _schema(
        {
            "train": {"type": "integer"}, "test": {"type": "integer"},
            "step": {"type": "integer"}, "purge": {"type": "integer"},
            "embargo": {"type": "integer"}, "anchored": {"type": "boolean"},
        },
        ("train", "test"),
        "walk-forward windows in bars",
    )  # fmt: skip
    routes = (
        (
            "/optimize", _optimize, "Search strategy parameters over a lab backtest config",
            _schema(_SEARCH_PROPS, ("config", "space"), "search request"),
        ),
        (
            "/walk-forward", _walk_forward, "Walk-forward optimisation",
            _schema(
                {
                    **_SEARCH_PROPS, "splitter": splitter,
                    "test_objective": {"type": "string"}, "rank_candidates": {"type": "boolean"},
                },
                ("config", "space", "splitter"), "walk-forward request",
            ),
        ),
        (
            "/factor/eval", _factor_eval, "Evaluate a factor expression",
            _schema(
                {
                    "expression": {"type": "string"}, "data": _DATA,
                    "symbols": {"type": "array", "items": {"type": "string"}},
                    "label": {"type": "boolean"}, "vwap": {"enum": ["none", "typical"]},
                    "engine": {"enum": list(_ENGINES)}, "tail": {"type": "integer"},
                },
                ("expression", "data"), "factor evaluation request",
            ),
        ),
        (
            "/factor/mine", _factor_mine, "Mine factor expressions with trial accounting",
            _schema(
                {
                    "data": _DATA, "proposer": {"enum": ["grammar_random", "mutate"]},
                    "seed": {"type": "integer"}, "rounds": {"type": "integer"},
                    "batch": {"type": "integer"}, "depth": {"type": "integer"},
                    "metric": {"type": "string"}, "horizon": {"type": "integer"},
                    "holdout": {"type": "number"}, "min_names": {"type": "integer"},
                    "top": {"type": "integer"}, "engine": {"enum": list(_ENGINES)},
                },
                ("data",), "factor mining request; rounds x batch is capped by the server",
            ),
        ),
        (
            "/hft", _hft, "Run a tick/L2 backtest on a synthetic or workspace tape",
            {**_OBJ, "description": "hft config (docs/hft.md); data.source is synthetic or csv, "
             "no callable strategies"},
        ),
        (
            "/portfolio/optimize", _portfolio_optimize,
            "Optimise portfolio weights (mean_risk, herc, nco) on workspace or synthetic prices",
            _schema(
                {
                    "data": _DATA, "method": {"enum": list(_PORTFOLIO_METHODS)},
                    "symbols": {"type": "array", "items": {"type": "string"}},
                    "lookback": {"type": "integer"}, "params": _OBJ, "constraints": _OBJ,
                },
                ("data", "method"), "portfolio request (docs/portfolio.md)",
            ),
        ),
        (
            "/audit/lookahead", _audit_lookahead, "Audit a strategy config for look-ahead bias",
            _schema(
                {
                    "config": _OBJ, "n_signals": {"type": "integer"},
                    "n_quiet": {"type": "integer"}, "min_signals": {"type": "integer"},
                    "seed": {"type": "integer"}, "tolerance": {"type": "number"},
                },
                ("config",), "audit request (docs/strategy-audit.md)",
            ),
        ),
    )  # fmt: skip
    for path, handler, label, request in routes:
        table.add(
            "POST", path, handler, role="trader", summary=label + "." + _NOTE,
            tags=("research",), request=request, response=result, query=query,
        )  # fmt: skip
