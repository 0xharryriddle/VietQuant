"""Parameter optimisation and walk-forward optimisation with every trial counted.

:func:`optimize` searches a :class:`~vietquant.research.search.Space` with any sampler of
:mod:`vietquant.research.search`, evaluating each point by running a lab backtest config
(``vietquant.lab`` public functions on the bar engine), a fast-engine signal
(:class:`FastEvaluator`) or any callable.  Evaluations may run in threads or processes; the
sampler only ever sees results in submission order and proposes in batches that do not depend on
the worker count, so a parallel run returns exactly the trials of the serial run.  Finished
evaluations are memoised in a content-addressed :class:`ResultCache` (config hash + data
fingerprint + the digest of a corporate-actions file; an evaluation reading any other file is
never reused).  Given a :class:`~vietquant.research.study.Study`, every trial (cache hits
included) is recorded, so the deflated Sharpe and PBO use the true number of configurations
tried.  On a sealed study the search runs on the bars before the lockbox only, so it needs an
evaluator whose bars can be cut there (a lab config or a :class:`FastEvaluator` with market
timestamps); anything else is refused before it runs.

:func:`walk_forward_optimize` optimises on each train window of a
:class:`~vietquant.research.splitter.Splitter`, runs the chosen parameters over the train+test
window (warm start, only the test bars count), stitches the out-of-sample returns and reports
how the chosen parameters rank among all candidates on the test window and how stable they are.
"""

from __future__ import annotations

import bisect
import contextvars
import copy
import hashlib
import inspect
import json
import math
import pickle
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from vietquant.data.spec import LoadedData, load_data
from vietquant.experiments import canonical_json, config_hash, file_sha256
from vietquant.experiments import fingerprint as data_fingerprint
from vietquant.research.search import (
    Categorical,
    Objective,
    Sampler,
    SearchTrial,
    Space,
    Suggestion,
    make_objective,
    make_sampler,
)
from vietquant.research.splitter import Fold, Splitter
from vietquant.tables import Table

__all__ = [
    "CallableEvaluator",
    "Evaluation",
    "Evaluator",
    "FastEvaluator",
    "FoldResult",
    "LabEvaluator",
    "OptimizeError",
    "OptimizeResult",
    "ResultCache",
    "WalkForwardResult",
    "apply_params",
    "metrics_from_returns",
    "optimize",
    "walk_forward_optimize",
]

ENGINES = ("auto", "serial", "thread", "process")
_CHUNK = 32  # evaluations per round of a non-adaptive sampler (independent of workers)


class OptimizeError(ValueError):
    """The search could not run or produced nothing usable."""


# ----------------------------------------------------------------------- evaluations


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Outcome of evaluating one parameter set.

    ``metrics`` are finite floats (or ``None``); ``returns`` are the per-period simple returns
    behind them at ``timestamps`` (ts_ns); ``error`` is set (and metrics empty) when the
    parameters are invalid for the strategy/engine."""

    metrics: dict[str, float | None]
    returns: tuple[float, ...] | None = None
    timestamps: tuple[int, ...] | None = None
    periods_per_year: int = 252
    error: str | None = None
    risk_free: float | tuple[float, ...] = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "returns": None if self.returns is None else list(self.returns),
            "timestamps": None if self.timestamps is None else list(self.timestamps),
            "ppy": self.periods_per_year,
            "risk_free": self.risk_free,
            "error": self.error,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Evaluation:
        rate = raw.get("risk_free", 0.0)
        return cls(
            dict(raw["metrics"]),
            None if raw["returns"] is None else tuple(raw["returns"]),
            None if raw["timestamps"] is None else tuple(raw["timestamps"]),
            int(raw["ppy"]),
            raw["error"],
            tuple(rate) if isinstance(rate, list) else rate,
        )


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def metrics_from_returns(
    returns: Sequence[float],
    periods_per_year: int = 252,
    *,
    risk_free: float | Sequence[float] = 0.0,
) -> dict[str, float | None]:
    """Headline metrics of a per-period return series (``vietquant.analytics`` formulas):
    ``total_return, cagr, volatility, sharpe, sortino, calmar, max_drawdown, hit_rate,
    profit_factor`` (sum of gains over sum of losses per period), ``periods``."""
    from vietquant import analytics as va

    if len(returns) < 2:
        raise OptimizeError("metrics need at least 2 returns")
    equity = [1.0]
    for r in returns:
        equity.append(equity[-1] * (1.0 + r))
    summary = va.performance_summary(
        list(range(len(equity))), equity, periods_per_year=periods_per_year, risk_free=risk_free
    )
    keep = (
        "total_return", "cagr", "volatility", "sharpe", "sortino", "calmar", "max_drawdown",
        "hit_rate", "periods",
    )  # fmt: skip
    out: dict[str, float | None] = {k: _finite(summary[k]) for k in keep}
    gains = math.fsum(r for r in returns if r > 0)
    losses = -math.fsum(r for r in returns if r < 0)
    out["profit_factor"] = gains / losses if losses > 0 else None
    return out


def apply_params(config: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Deep copy of a lab config with ``params`` set.  A bare name sets
    ``strategy.params.<name>``; a dotted name (``"costs.bps"``, ``"account.initial_cash"``)
    sets that path from the config root, creating objects as needed.  ``data`` paths are
    rejected (the data is loaded once and fingerprinted)."""
    out = copy.deepcopy(dict(config))
    for key, value in params.items():
        path = key.split(".") if "." in key else ["strategy", "params", key]
        if path[0] == "data":
            raise OptimizeError(f"parameter {key!r}: the data section cannot be searched")
        if path[0] == "analysis" and path[1] in {"risk_free", "periods_per_year"}:
            raise OptimizeError("the Sharpe clock and risk_free must be fixed before searching")
        node: Any = out
        for part in path[:-1]:
            if isinstance(node, list):
                node = node[int(part)]
            else:
                nxt = node.get(part)
                if nxt is None:
                    nxt = node[part] = {}
                node = nxt
        if isinstance(node, list):
            node[int(path[-1])] = value
        else:
            node[path[-1]] = value
    return out


# ----------------------------------------------------------------------- evaluators


class Evaluator:
    """Base class: ``__call__(params, budget=1.0, window=None) -> Evaluation``.

    ``window=(lo, hi)`` restricts the run to timeline bars ``lo..hi-1``; ``budget`` in
    ``(0, 1]`` keeps that fraction of the window (a prefix, so no future data leaks in).
    Returned ``returns`` are aligned with ``timestamps`` (equity changes at those bars)."""

    supports_budget = True
    supports_window = True
    default_objective = "sharpe"

    def timeline(self) -> Sequence[int] | None:
        return None

    def fingerprint(self) -> str | None:
        return None

    def cache_key(
        self, params: Mapping[str, Any], budget: float, window: tuple[int, int] | None
    ) -> Any:
        """JSON-able identity of one evaluation (combined with :meth:`fingerprint`)."""
        raise NotImplementedError

    def _input_digests(self, params: Mapping[str, Any]) -> dict[str, str] | None:
        """Content digests of what one evaluation reads besides the fingerprinted data: ``{}``
        for nothing, ``None`` when it reads something no digest identifies (its result is then
        never stored in or served from a :class:`ResultCache`)."""
        return {}

    def __call__(
        self,
        params: Mapping[str, Any],
        budget: float = 1.0,
        window: tuple[int, int] | None = None,
    ) -> Evaluation:
        raise NotImplementedError

    def configure(self, objective: Objective) -> None:
        """Hook: learn which metrics the objective needs."""

    @staticmethod
    def span(
        n: int, budget: float, window: tuple[int, int] | None, minimum: int = 3
    ) -> tuple[int, int]:
        lo, hi = window if window is not None else (0, n)
        if not 0 <= lo < hi <= n:
            raise OptimizeError(f"window {window} is outside the timeline of {n} bars")
        if not 0 < budget <= 1:
            raise OptimizeError("budget must be in (0, 1]")
        if budget < 1:
            hi = lo + min(hi - lo, max(minimum, math.ceil(budget * (hi - lo))))
        return lo, hi


_LAB_LOCK = threading.Lock()


class LabEvaluator(Evaluator):
    """Runs a lab backtest config (``vietquant.lab`` bar engine) with parameters applied.

    The data section is loaded once per search; without ``analysis.periods_per_year`` the clock
    is inferred once from its timeline (:func:`vietquant.analytics.resolve_periods_per_year`),
    so every window and budget shares it.  Metrics are ``lab.summarize`` performance
    (``sharpe, sortino, calmar, cagr, total_return, max_drawdown, ...``) plus, when the
    objective needs them, trade statistics (``trades, win_rate, profit_factor, expectancy,
    fees, turnover``) and ``n_fills``.  Invalid parameters give ``Evaluation.error``.

    ``guard`` is for configs from untrusted callers: it runs on the spec of every evaluation
    right after the search parameters were applied (they can write any dotted path, past a check
    made on the base config) and either raises ``LabConfigError`` (the trial is an error) or
    returns the spec to run (``None`` keeps it).  It must be picklable for process engines."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        base_dir: Path | str | None = None,
        trading: bool = True,
        guard: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> None:
        if "data" not in config or "strategy" not in config:
            raise OptimizeError("a lab config needs 'data' and 'strategy'")
        self.config = dict(config)
        self.guard = guard
        self.base_dir = None if base_dir is None else Path(base_dir)
        self.trading = trading
        self._snapshot: LoadedData | None = None
        # the data's symbols before a research view hid some of them, and the view's seal
        self._symbols: tuple[str, ...] | None = None
        self._seal: int | None = None
        self._slices: dict[tuple[int, int], Any] = {}
        self._print: str | None = None
        self._ppy: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_slices"], state["_print"] = {}, None
        return state

    def configure(self, objective: Objective) -> None:
        self.trading = objective.needs_trading

    def _loaded(self) -> LoadedData:
        if self._snapshot is None:
            self._snapshot = load_data(self.config["data"], base_dir=self.base_dir)
        return self._snapshot

    def timeline(self) -> Sequence[int]:
        return self._loaded().data.timeline

    def _periods_per_year(self) -> int:
        """The clock when the config gives none, inferred once from the whole timeline so that
        every window and budget of a search annualizes alike.  The config names its data source,
        so real daily bars on every day of the week get 365 and synthetic ones 252, as in the
        lab."""
        if self._ppy is None:
            from vietquant import analytics as va

            loaded = self._loaded()
            self._ppy = va.resolve_periods_per_year(
                loaded.data.timeline, synthetic=loaded.source == "synthetic"
            ).periods_per_year
        return self._ppy

    def fingerprint(self) -> str:
        if self._print is None:
            self._print = data_fingerprint(self._loaded().data)
        return self._print

    def cache_key(
        self, params: Mapping[str, Any], budget: float, window: tuple[int, int] | None
    ) -> Any:
        # trading: whether the trade statistics (profit_factor, trades, ...) are computed
        return {
            "spec": apply_params(self.config, params),
            "budget": budget,
            "window": window,
            "trading": self.trading,
        }

    def _input_digests(self, params: Mapping[str, Any]) -> dict[str, str] | None:
        spec = apply_params(self.config, params)
        if self.guard is not None:
            try:
                spec = self.guard(spec) or spec  # the paths the evaluation will open
            except (ValueError, TypeError, KeyError):
                return None  # the evaluation fails the same way; nothing to reuse
        return _spec_inputs(spec, self.base_dir)

    def _sliced(self, lo: int, hi: int) -> Any:
        from vietquant.data.bars import MarketData

        loaded = self._loaded()
        if (lo, hi) == (0, len(loaded.data.timeline)):
            return loaded.data
        with _LAB_LOCK:
            if (lo, hi) not in self._slices:
                timeline = loaded.data.timeline
                first, last = timeline[lo], timeline[hi - 1]
                self._slices[(lo, hi)] = MarketData(
                    {
                        s: [b for b in loaded.data.rows(s) if first <= b.ts_ns <= last]
                        for s in loaded.data.symbols
                    }
                )
            return self._slices[(lo, hi)]

    def __call__(
        self,
        params: Mapping[str, Any],
        budget: float = 1.0,
        window: tuple[int, int] | None = None,
    ) -> Evaluation:
        if self.guard is not None:
            from vietquant.data.io import untrusted_sql

            with untrusted_sql():
                return self._evaluate(params, budget, window)
        return self._evaluate(params, budget, window)

    def _evaluate(
        self, params: Mapping[str, Any], budget: float, window: tuple[int, int] | None
    ) -> Evaluation:
        from contextlib import ExitStack

        from vietquant import lab
        from vietquant.backtest.config import research_view_config
        from vietquant.backtest.engine import run_backtest
        from vietquant.backtest.strategy import build_strategy
        from vietquant.core.spec import resolve_file_params
        from vietquant.lab.config import _analysis, _exit_rules, _with_exits
        from vietquant.lab.macro import _open_macro_feed, _risk_free_rates
        from vietquant.lab.regime import _regime_config, _run_regime_gated
        from vietquant.lab.summary import _equity_curve

        loaded = self._loaded()
        lo, hi = self.span(len(loaded.data.timeline), budget, window, minimum=10)
        spec = apply_params(self.config, params)
        data = self._sliced(lo, hi)
        try:
            # the lab's own steps (run_backtest_config): exits, macro feed, regime gate
            with ExitStack() as stack:
                if self.guard is not None:
                    spec = self.guard(spec) or spec
                name, strategy_params = lab.strategy_spec(spec["strategy"])
                strategy_params = resolve_file_params(strategy_params, self.base_dir)
                # checked against every symbol of the data, run on those of the view or window;
                # a window that ends before the data (or a sealed view) learns no later listing end
                full = self._symbols or loaded.data.symbols
                config = research_view_config(
                    lab.backtest_config(spec, full, base_dir=self.base_dir),
                    full,
                    data,
                    cut=self._seal is not None or hi < len(loaded.data.timeline),
                )
                exits = _exit_rules(spec.get("exits"))
                instruments = loaded.instruments
                if config.markets:
                    instruments = lab.with_market_instruments(instruments, config.markets)
                if spec.get("macro") is not None:
                    feed = _open_macro_feed(spec["macro"], self.base_dir, stack)
                    feed.prepare(data.timeline)
                    config = replace(config, macro=feed)
                strategy = _with_exits(build_strategy(name, strategy_params), exits)
                analysis = _analysis(spec.get("analysis"))
                if analysis["periods_per_year"] is None:
                    analysis["periods_per_year"] = self._periods_per_year()
                ppy = analysis["periods_per_year"]
                if spec.get("regime") is not None:
                    regime = _regime_config(spec["regime"], data, config.benchmark)
                    view = LoadedData(instruments, data, loaded.source)
                    result, _ = _run_regime_gated(regime, view, strategy, config)
                else:
                    result = run_backtest(data, instruments, strategy, config)
                rate, info = _risk_free_rates(analysis, result.timestamps, self.base_dir)
            if info is not None and info["missing"]:
                raise OptimizeError(
                    "cannot rank candidates on a risk_free series with missing rates"
                )
        except (lab.LabConfigError, ValueError, TypeError, KeyError) as exc:
            return Evaluation({}, error=f"{type(exc).__name__}: {exc}")
        if self.trading:
            summary = lab.summarize(result, instruments, periods_per_year=ppy, risk_free=rate)
            metrics = {**summary["performance"], **summary["trading"], "n_fills": summary["fills"]}
        else:
            from vietquant import analytics as va

            metrics = dict(
                va.performance_summary(
                    result.timestamps, _equity_curve(result), periods_per_year=ppy, risk_free=rate
                )
            )
        return Evaluation(
            {k: _finite(v) for k, v in metrics.items()},
            tuple(result.returns()),
            result.timestamps[1:],
            ppy,
            risk_free=tuple(rate) if isinstance(rate, list) else rate,
        )


class _ResearchViewEvaluator(LabEvaluator):
    """A lab search on an already loaded, session-scoped research view."""

    def __init__(
        self,
        config: dict[str, Any],
        view: LoadedData,
        digest: str,
        guard: Any,
        symbols: Sequence[str],
        seal: int | None,
    ) -> None:
        super().__init__(config, guard=guard)
        self._snapshot = view
        self._symbols = tuple(symbols)
        self._seal = seal
        self._print = digest


class FastEvaluator(Evaluator):
    """Runs a fast-engine signal (built-in name or ``fn(panel, **params) -> (T, N)`` weights)
    through :func:`vietquant.fast.backtest`; needs NumPy (``[fast]`` extra).

    ``fixed`` params are passed to every call; cost arguments are those of ``fast.backtest``.
    Without ``periods_per_year`` the clock is inferred from the panel's market timestamps
    (:meth:`vietquant.fast.panel.Panel.periods_per_year`, which warns for daily bars on every
    day of the week); a panel stamped with row numbers has no clock and gets 252.  Metrics are
    the fast engine's performance summary plus ``annual_turnover``.

    A Python ``signal`` function is not identified by its name: its results enter a
    :class:`ResultCache` only with ``signal_fingerprint``, a string the caller changes whenever
    the function's code or captured values change.  Without one a search still evaluates each
    parameter set once, but stores and reuses nothing across searches."""

    def __init__(
        self,
        prices: Any,
        signal: str | Callable[..., Any],
        *,
        fixed: Mapping[str, Any] | None = None,
        initial_cash: float = 1_000_000.0,
        costs_bps: float = 0.0,
        slippage_bps: float = 0.0,
        sell_tax_bps: float = 0.0,
        periods_per_year: int | None = None,
        stops: Any = None,
        sim_engine: str = "numpy",
        signal_fingerprint: str | None = None,
    ) -> None:
        from vietquant import analytics as va
        from vietquant.fast.panel import as_panel
        from vietquant.fast.signals import SIGNALS

        self.panel = as_panel(prices)
        periods_per_year = va.warn_annualization(self.panel._annualization(periods_per_year))
        if isinstance(signal, str) and signal not in SIGNALS:
            raise OptimizeError(f"unknown signal {signal!r}; choose from {sorted(SIGNALS)}")
        if isinstance(signal, str) and signal_fingerprint is not None:
            raise OptimizeError("signal_fingerprint is for a Python signal function, not a name")
        self.signal = signal
        self.signal_fingerprint = signal_fingerprint
        self.fixed = dict(fixed or {})
        if sim_engine not in ("numpy", "numba", "auto"):
            raise OptimizeError("sim_engine must be 'numpy', 'numba' or 'auto'")
        if sim_engine != "numpy":
            from vietquant.fast import portfolio

            sim_engine = portfolio._resolve_engine(sim_engine)
            if sim_engine == "numba":
                portfolio._numba_kernel()
        self.sim_engine = sim_engine  # "numpy" | "numba": numba runs the compiled order core
        self.stops = stops  # static StopSpec (scalars); sl/tp/tsl/... params override per call
        self.sim = {
            "initial_cash": initial_cash,
            "costs_bps": costs_bps,
            "slippage_bps": slippage_bps,
            "sell_tax_bps": sell_tax_bps,
            "periods_per_year": periods_per_year,
        }
        self._slices: dict[tuple[int, int], Any] = {}
        self._print: str | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_slices"] = {}
        return state

    def timeline(self) -> Sequence[int]:
        return [int(t) for t in self.panel.ts_ns]

    def _stops_id(self) -> Any:
        if self.stops is None:
            return None
        return {
            k: getattr(self.stops, k)
            for k in ("sl", "tp", "tsl", "tsl_activation", "time_bars", "delta")
        }

    def _name(self) -> str:
        return (
            self.signal
            if isinstance(self.signal, str)
            else getattr(self.signal, "__qualname__", "fn")
        )

    def fingerprint(self) -> str:
        if self._print is None:
            p = self.panel
            digest = hashlib.sha256()
            digest.update(
                canonical_json(
                    [
                        list(p.symbols),
                        self._name(),
                        self.fixed,
                        self.sim,
                        self._stops_id(),
                        self.sim_engine,
                    ]
                ).encode()
            )
            for arr in (p.ts_ns, p.open, p.close, p.high, p.low):
                if arr is not None:
                    digest.update(arr if arr.flags.c_contiguous else arr.tobytes())
            self._print = digest.hexdigest()
        return self._print

    def cache_key(
        self, params: Mapping[str, Any], budget: float, window: tuple[int, int] | None
    ) -> Any:
        return {"params": dict(params), "budget": budget, "window": window}

    def _input_digests(self, params: Mapping[str, Any]) -> dict[str, str] | None:
        if isinstance(self.signal, str):
            return {}
        # a function is identified only by the fingerprint its caller gives, never by its name
        return None if self.signal_fingerprint is None else {"signal": self.signal_fingerprint}

    def _sliced(self, lo: int, hi: int) -> Any:
        from vietquant.fast.panel import Panel

        if (lo, hi) not in self._slices:
            p = self.panel
            part = slice(lo, hi)
            self._slices[(lo, hi)] = Panel.from_arrays(
                p.open[part],
                p.close[part],
                p.symbols,
                p.ts_ns[part],
                None if p.high is None else p.high[part],
                None if p.low is None else p.low[part],
            )
        return self._slices[(lo, hi)]

    def __call__(
        self,
        params: Mapping[str, Any],
        budget: float = 1.0,
        window: tuple[int, int] | None = None,
    ) -> Evaluation:
        from vietquant.fast.engine import backtest
        from vietquant.fast.signals import SIGNALS

        lo, hi = self.span(self.panel.shape[0], budget, window)
        panel = self._sliced(lo, hi)
        fn = SIGNALS[self.signal] if isinstance(self.signal, str) else self.signal
        try:
            import numpy as np

            from vietquant.fast.grid import make_stop_spec, split_stop_params

            signal_params, stop_params = split_stop_params(params)
            weights = fn(panel, **self.fixed, **signal_params)
            stops = None
            if stop_params or self.stops is not None:
                stops = make_stop_spec(self.stops, [stop_params])
                stops = type(stops)(
                    **{
                        k: None
                        if getattr(stops, k) is None
                        else float(np.ravel(getattr(stops, k))[0])
                        for k in ("sl", "tp", "tsl", "tsl_activation", "time_bars")
                    },
                    delta=stops.delta,
                )
            if self.sim_engine == "numpy":
                result = backtest(panel, weights, stops=stops, **self.sim)
            else:
                from vietquant.fast.portfolio import run_weights

                result = run_weights(
                    panel, weights, stops=stops, engine=self.sim_engine, **self.sim
                ).fast(0)
        except ValueError as exc:
            return Evaluation({}, error=f"{type(exc).__name__}: {exc}")
        metrics = {k: _finite(v) for k, v in result.stats.items()}
        return Evaluation(
            metrics,
            tuple(float(x) for x in result.returns),
            tuple(int(t) for t in panel.ts_ns[1:]),
            int(self.sim["periods_per_year"]),
        )


class CallableEvaluator(Evaluator):
    """Wraps ``fn(params[, budget][, window]) -> float | Mapping | Evaluation``.

    A float is the metric ``value``; a mapping holds metrics and optionally ``returns`` (and
    ``timestamps`` / ``periods_per_year``).  ``budget``/``window`` are passed only when ``fn``
    declares them.  For walk-forward runs ``fn`` must accept ``window`` and return the
    per-period ``returns`` of bars ``lo+1 .. hi-1``.  ``timestamps`` (the timeline) lets
    walk-forward align returns; ``fingerprint`` identifies the data and the version of ``fn``
    for the result cache (a function's name does not identify it: change the fingerprint when
    the function changes)."""

    default_objective = "value"

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        timeline: Sequence[int] | None = None,
        fingerprint: str | None = None,
    ) -> None:
        self.fn = fn
        self._timeline = None if timeline is None else [int(t) for t in timeline]
        self._print = fingerprint
        try:
            sig = inspect.signature(fn).parameters
            self.supports_budget = "budget" in sig
            self.supports_window = "window" in sig
        except (TypeError, ValueError):
            self.supports_budget = self.supports_window = False

    def timeline(self) -> Sequence[int] | None:
        return self._timeline

    def fingerprint(self) -> str | None:
        return self._print

    def cache_key(
        self, params: Mapping[str, Any], budget: float, window: tuple[int, int] | None
    ) -> Any:
        module = getattr(self.fn, "__module__", "")
        name = f"{module}.{getattr(self.fn, '__qualname__', repr(self.fn))}"
        return {"fn": name, "params": dict(params), "budget": budget, "window": window}

    def __call__(
        self,
        params: Mapping[str, Any],
        budget: float = 1.0,
        window: tuple[int, int] | None = None,
    ) -> Evaluation:
        kwargs: dict[str, Any] = {}
        if self.supports_budget:
            kwargs["budget"] = budget
        if self.supports_window and window is not None:
            kwargs["window"] = window
        try:
            raw = self.fn(dict(params), **kwargs)
        except (ValueError, ArithmeticError) as exc:
            return Evaluation({}, error=f"{type(exc).__name__}: {exc}")
        return self._normalise(raw, window)

    def _normalise(self, raw: Any, window: tuple[int, int] | None) -> Evaluation:
        if isinstance(raw, Evaluation):
            return raw
        if isinstance(raw, Mapping):
            body = dict(raw)
            returns = body.pop("returns", None)
            stamps = body.pop("timestamps", None)
            ppy = int(body.pop("periods_per_year", 252))
            metrics = {str(k): _finite(v) for k, v in body.items()}
        else:
            returns, stamps, ppy, metrics = None, None, 252, {"value": _finite(raw)}
        if returns is not None:
            returns = tuple(float(x) for x in returns)
            if stamps is None and self._timeline is not None:
                first = (window[0] if window else 0) + 1
                stamps = self._timeline[first : first + len(returns)]
            if "sharpe" not in metrics and len(returns) >= 2:
                metrics = {**metrics_from_returns(returns, ppy), **metrics}
        return Evaluation(
            metrics, returns, None if stamps is None else tuple(int(t) for t in stamps), ppy
        )


def _make_evaluator(
    config: Any, base_dir: Any, fingerprint: str | None, timestamps: Sequence[int] | int | None
) -> Evaluator:
    if type(config) is LabEvaluator:
        # A previous search (or timeline inspection) must not pin a file by its path.
        evaluator = copy.copy(config)
        evaluator._snapshot = evaluator._symbols = evaluator._seal = None
        return evaluator
    if isinstance(config, Evaluator):
        return config
    if isinstance(config, Mapping):
        return LabEvaluator(config, base_dir=base_dir)
    if callable(config):
        timeline = list(range(timestamps)) if isinstance(timestamps, int) else timestamps
        return CallableEvaluator(config, timeline=timeline, fingerprint=fingerprint)
    raise OptimizeError("config must be a lab config dict, an Evaluator or a callable")


# ----------------------------------------------------------------------- cache


def _names_files(node: Any, keys: frozenset[str]) -> bool:
    """Whether a config fragment names a file or store anywhere (a ``*_file`` key or one of
    ``keys`` holding a value)."""
    if isinstance(node, Mapping):
        return any(
            (isinstance(k, str) and v is not None and (k in keys or k.endswith("_file")))
            or _names_files(v, keys)
            for k, v in node.items()
        )
    if isinstance(node, list | tuple):
        return any(_names_files(v, keys) for v in node)
    return False


def _spec_inputs(spec: Mapping[str, Any], base_dir: Path | None) -> dict[str, str] | None:
    """Content identity of what a lab spec reads besides its fingerprinted ``data`` bars.

    ``{}`` when it reads nothing else; ``{"corporate_actions.path": sha256}`` for a corporate
    actions file and ``{"universe.listings_file": sha256, "universe.memberships_file": sha256}``
    for universe files, resolved as the engine resolves them (against ``base_dir``); ``None``
    when such a file cannot be read or the spec names any other file or store
    (``statuses.path``, ``*_file`` parameters, intrabar ``detail`` bars, ...), whose content no
    key covers.  The top-level ``study`` block is bookkeeping, never read by an evaluation."""
    from vietquant.backtest.spec import _config_path
    from vietquant.lab.untrusted import UNTRUSTED_FORBIDDEN_KEYS, UNTRUSTED_PATH_KEYS

    rest = {k: v for k, v in spec.items() if k not in ("data", "study")}
    out: dict[str, str] = {}
    for block, keys in (
        ("corporate_actions", ("path",)),
        ("universe", ("listings_file", "memberships_file")),
    ):
        section = rest.get(block)
        if not isinstance(section, Mapping):
            continue
        read = [k for k in keys if section.get(k) is not None]
        try:
            for key in read:
                name = f"{block}.{key}"
                out[name] = file_sha256(_config_path(section[key], name, base_dir))
        except (OSError, ValueError):
            return None
        rest[block] = {k: v for k, v in section.items() if k not in read}
    return None if _names_files(rest, UNTRUSTED_PATH_KEYS | UNTRUSTED_FORBIDDEN_KEYS) else out


#: Part of every result-cache key.  Raise it whenever the same config and data would score
#: differently (a metric formula, the periods-per-year rule, the undefined-Sharpe rule), so a
#: cache written by older code is never served.  3: periods per year inferred from the bars
#: when not given; no Sharpe ratio for a practically constant return series.
SCORING_VERSION = 3


class ResultCache:
    """Content-addressed store of :class:`Evaluation` results.

    Keys are the hash of the evaluation identity (applied config, budget, window), the data
    fingerprint, :data:`SCORING_VERSION` and the SHA-256 of each file :func:`_spec_inputs` reads
    (``corporate_actions.path``, ``universe.listings_file``, ``universe.memberships_file``), so
    changed data, actions, universe files or code-relevant config never hit.  An evaluation
    that reads any other file (``statuses``, ``*_file`` parameters, intrabar detail) is neither
    stored nor served: no key identifies that content.  With ``path`` the cache is a JSON-lines
    file appended on every miss and reloaded on open."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = None if path is None else Path(path)
        self._items: dict[str, Evaluation] = {}
        self._lock = threading.Lock()
        self.hits = 0
        if self.path is not None and self.path.exists():
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self._items[row["key"]] = Evaluation.from_json(row["value"])

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: str) -> Evaluation | None:
        value = self._items.get(key)
        if value is not None:
            self.hits += 1
        return value

    def put(self, key: str, value: Evaluation) -> None:
        with self._lock:
            if key in self._items:
                return
            self._items[key] = value
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": key, "value": value.to_json()}) + "\n")


# ----------------------------------------------------------------------- execution

_EVALUATORS: dict[str, Evaluator] = {}


def _pool_eval(
    eid: str,
    blob: bytes,
    tasks: list[tuple[dict[str, Any], float, tuple[int, int] | None]],
    untrusted: bool = False,
) -> list[Evaluation]:
    """Process-pool task: evaluate a group of tasks (the evaluator is unpickled once per worker
    and search, then cached, so data loaded by a ``LabEvaluator`` stays warm).  ``untrusted`` is
    the caller's :func:`~vietquant.data.io.untrusted_sql` state, which workers do not inherit."""
    evaluator = _EVALUATORS.get(eid)
    if evaluator is None:
        _EVALUATORS.clear()
        evaluator = _EVALUATORS[eid] = pickle.loads(blob)
    if not untrusted:
        return [evaluator(*task) for task in tasks]
    from vietquant.data.io import untrusted_sql

    with untrusted_sql():
        return [evaluator(*task) for task in tasks]


class _Runner:
    """Evaluates tasks in order on the chosen engine; results are in submission order.

    ``engine="auto"`` (the default with ``workers > 1``) times the first evaluation in this
    process and only fans out to the persistent process pool when the remaining work is long
    enough to beat the pool's start-up; ``"process"`` always uses the pool, ``"thread"`` a thread
    pool (the GIL makes it slower than serial for pure-Python evaluators)."""

    def __init__(
        self,
        evaluator: Evaluator,
        engine: str,
        workers: int,
        deadline: float | None,
    ) -> None:
        self.evaluator, self.engine, self.workers, self.deadline = (
            evaluator,
            engine,
            workers,
            deadline,
        )
        self.pool: Executor | None = None
        self.calls = 0  # evaluations actually executed (cache hits excluded)
        self.per_eval: float | None = None  # seconds per evaluation measured in this process
        self.blob: bytes | None = None
        self.eid = uuid.uuid4().hex

    def _pickled(self, required: bool) -> bytes | None:
        if self.blob is None:
            try:
                self.blob = pickle.dumps(self.evaluator)
            except Exception as exc:
                if required:
                    raise OptimizeError(
                        "engine='process' needs a picklable evaluator (a module-level function, "
                        f"not a lambda or closure); use engine='thread' instead: {exc}"
                    ) from None
                self.engine = "serial"  # auto: an unpicklable evaluator just runs serially
        return self.blob

    def __enter__(self) -> _Runner:
        if self.engine == "process":
            self._pickled(True)
        elif self.engine == "thread":
            self.pool = ThreadPoolExecutor(self.workers)
        return self

    def __exit__(self, *exc: object) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    def _inline(self, tasks: list[Any], out: list[Evaluation]) -> None:
        for task in tasks:
            if self.expired() and out:
                break
            started = time.perf_counter()
            out.append(self.evaluator(*task))
            self.calls += 1
            elapsed = time.perf_counter() - started
            self.per_eval = (
                elapsed if self.per_eval is None else 0.7 * self.per_eval + 0.3 * elapsed
            )

    def run(
        self, tasks: list[tuple[dict[str, Any], float, tuple[int, int] | None]]
    ) -> list[Evaluation]:
        """Evaluations of ``tasks`` in order; fewer than asked only when the deadline hits
        (inline execution, between evaluations)."""
        from vietquant.research import _pool

        out: list[Evaluation] = []
        if not tasks:
            return out
        engine = self.engine
        if engine == "auto":
            if self._pickled(False) is None or len(tasks) < 2:
                self._inline(tasks, out)
                return out
            if self.per_eval is None:
                self._inline(tasks[:1], out)
                tasks = tasks[1:]
            assert self.per_eval is not None  # _inline always runs the first task
            if not tasks or not _pool.worth_parallel(self.per_eval * len(tasks), self.workers):
                self._inline(tasks, out)
                return out
            engine = "process"
        if engine == "serial" or (len(tasks) == 1 and engine != "process"):
            self._inline(tasks, out)
            return out
        self.calls += len(tasks)
        if engine == "thread":
            assert self.pool is not None
            # pool threads start with an empty context: run each task in a copy of the caller's,
            # so context-bound locks (untrusted_sql) hold inside parallel trials
            context = contextvars.copy_context()
            return out + list(
                self.pool.map(lambda t: context.copy().run(self.evaluator, *t), tasks)
            )
        blob = self._pickled(True)
        assert blob is not None
        count = _pool.n_tasks((self.per_eval or 0.1) * len(tasks), self.workers)
        size = max(1, math.ceil(len(tasks) / count))
        pool = _pool.get_pool(self.workers)
        from vietquant.data.io import sql_untrusted

        untrusted = sql_untrusted()
        futures = [
            pool.submit(_pool_eval, self.eid, blob, tasks[lo : lo + size], untrusted)
            for lo in range(0, len(tasks), size)
        ]
        try:
            for future in futures:
                out.extend(future.result())
        except BrokenProcessPool:
            _pool.drop_pool(self.workers)
            raise
        finally:
            for future in futures:
                future.cancel()
        return out


def _derive_seed(seed: int, index: int) -> int:
    return int(hashlib.sha256(f"{seed}/{index}".encode()).hexdigest()[:8], 16)


def _label(params: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


# ----------------------------------------------------------------------- result types


@dataclass(frozen=True, slots=True)
class OptimizeResult:
    """Outcome of :func:`optimize`.

    ``trials`` are all evaluations in order (``score`` is the maximised objective value, so
    losses appear negated).  ``best_params`` / ``best_score`` / ``best_metrics`` belong to the
    best trial at the highest budget evaluated.  ``n_evaluated`` counts evaluations actually run
    (``n_trials - n_cached``); ``n_invalid`` those whose parameters the engine rejected (not
    study trials, no returns exist).  ``n_recorded`` is how many trials were written to the
    study."""

    best_params: dict[str, Any]
    best_score: float
    best_metrics: dict[str, Any]
    best_index: int
    trials: tuple[SearchTrial, ...]
    objective: str
    sampler: str
    seed: int
    n_trials: int
    n_evaluated: int
    n_cached: int
    n_invalid: int
    n_recorded: int
    timed_out: bool
    elapsed: float = field(compare=False)

    def table(self, metrics: Sequence[str] = ("sharpe", "total_return", "max_drawdown")) -> Table:
        """One row per trial: index, budget, score, cached, parameters, selected metrics."""
        names = list(dict.fromkeys(k for t in self.trials for k in t.params))
        columns: dict[str, list[Any]] = {
            "trial": [t.index for t in self.trials],
            "budget": [t.budget for t in self.trials],
            "score": [t.score for t in self.trials],
            "cached": [t.cached for t in self.trials],
        }
        for name in names:
            columns[name] = [t.params.get(name) for t in self.trials]
        for metric in metrics:
            if any(metric in t.metrics for t in self.trials):
                columns[f"m_{metric}"] = [t.metrics.get(metric) for t in self.trials]
        return Table(columns, name="optimize")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary (no per-trial detail)."""
        return {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "best_metrics": self.best_metrics,
            "best_index": self.best_index,
            "objective": self.objective,
            "sampler": self.sampler,
            "seed": self.seed,
            "n_trials": self.n_trials,
            "n_evaluated": self.n_evaluated,
            "n_cached": self.n_cached,
            "n_invalid": self.n_invalid,
            "n_recorded": self.n_recorded,
            "timed_out": self.timed_out,
        }


def _pick_best(trials: Sequence[SearchTrial], multi_fidelity: bool) -> SearchTrial | None:
    scored = [t for t in trials if t.score is not None]
    if not scored:
        return None
    if multi_fidelity:
        top = max(t.budget for t in scored)
        scored = [t for t in scored if t.budget == top]
    return max(scored, key=lambda t: (t.score, -t.index))  # type: ignore[type-var,return-value]


# ----------------------------------------------------------------------- driver


class _Search:
    """Shared state for one or many consecutive searches (walk-forward reuses it)."""

    def __init__(
        self,
        evaluator: Evaluator,
        objective: Objective,
        runner: _Runner,
        cache: ResultCache | None,
        study: Any,
        limit: int | None = None,
    ) -> None:
        self.evaluator, self.objective, self.runner = evaluator, objective, runner
        self.cache, self.study = cache, study
        self.limit = limit  # lockbox start (ts_ns) of a sealed study: no evaluation may reach it
        self.memo: dict[str, Evaluation] = {}
        self.fingerprint = evaluator.fingerprint()
        # A lab evaluator's fingerprint hashes only its bars (vietquant.experiments.fingerprint),
        # so it is the trials' data provenance; a fast evaluator's also hashes the signal and
        # costs, and a callable's is whatever string its caller passed.
        self.data_print = self.fingerprint if isinstance(evaluator, LabEvaluator) else None
        self._convention: tuple[int, float | str] | None = None

    def key(
        self, params: Mapping[str, Any], budget: float, window: tuple[int, int] | None
    ) -> tuple[str, dict[str, str] | None]:
        """Key of one evaluation and the digests of its other inputs (``None``: unidentified, so
        the result cache is bypassed; the memo of this run still dedupes it)."""
        inputs = self.evaluator._input_digests(params)
        identity: dict[str, Any] = {
            "id": self.evaluator.cache_key(params, budget, window),
            "data": self.fingerprint,
            "scoring_version": SCORING_VERSION,
        }
        if inputs:
            identity["inputs"] = inputs
        return config_hash(identity), inputs

    def _admits(self, ev: Evaluation) -> bool:
        """Whether ``ev`` may be used on a sealed study: errors carry no returns, anything else
        must be stamped and end before the lockbox."""
        if self.limit is None or ev.error is not None:
            return True
        stamps = ev.timestamps
        return stamps is not None and len(stamps) > 0 and max(stamps) < self.limit

    def evaluate(
        self,
        suggestions: Sequence[Any],
        window: tuple[int, int] | None,
        *,
        use_cache: bool = True,
    ) -> list[tuple[Evaluation, bool]]:
        """``(evaluation, cached)`` per suggestion, in order (shorter on timeout)."""
        keyed = [self.key(s.params, s.budget, window) for s in suggestions]
        todo: dict[str, int] = {}
        found: dict[str, Evaluation] = {}
        for i, (key, inputs) in enumerate(keyed):
            if key in found or key in todo:
                continue
            hit = self.memo.get(key)
            if hit is None and use_cache and inputs is not None and self.cache is not None:
                hit = self.cache.get(key)
            if hit is not None and self._admits(hit):
                found[key] = hit
            else:
                todo[key] = i
        fresh_keys = list(todo)
        results = self.runner.run(
            [
                (dict(suggestions[todo[k]].params), suggestions[todo[k]].budget, window)
                for k in fresh_keys
            ]
        )
        fresh: dict[str, Evaluation] = {}
        for key, evaluation in zip(fresh_keys, results, strict=False):
            if not self._admits(evaluation):
                raise OptimizeError(
                    "the study is sealed but an evaluation returned no timestamps or reached the "
                    "lockbox; the search stopped before recording it"
                )
            fresh[key] = evaluation
            suggestion, inputs = suggestions[todo[key]], keyed[todo[key]][1]
            if inputs and self.evaluator._input_digests(suggestion.params) != inputs:
                continue  # an input file changed while it ran: neither the memo nor the cache
            self.memo[key] = evaluation
            if self.cache is not None and inputs is not None and evaluation.error is None:
                self.cache.put(key, evaluation)
        out: list[tuple[Evaluation, bool]] = []
        seen_fresh: set[str] = set()
        for key, _ in keyed:
            if key in found:
                out.append((found[key], True))
            elif key in fresh:
                out.append((fresh[key], key in seen_fresh))
                seen_fresh.add(key)
            else:
                break  # timed out before this one ran
        for ev, _ in out:
            if ev.error is None and ev.returns is not None:
                convention = (
                    ev.periods_per_year,
                    "series" if isinstance(ev.risk_free, tuple) else ev.risk_free,
                )
                if self._convention is not None and self._convention != convention:
                    raise OptimizeError(
                        "cannot rank trials with different clocks or risk_free bases"
                    )
                self._convention = convention
        return out

    def record(
        self,
        trials: Sequence[SearchTrial],
        evaluations: Sequence[Evaluation],
        window: tuple[int, int] | None,
        source: str,
    ) -> int:
        if self.study is None:
            return 0
        rows = []
        for trial, ev in zip(trials, evaluations, strict=True):
            if ev.error is not None:
                continue
            if ev.returns is None or len(ev.returns) < 2:
                raise OptimizeError(
                    "recording to a Study needs per-period returns; the evaluator returned none "
                    "(return a mapping with 'returns', or use a lab/fast evaluator)"
                )
            rows.append(
                {
                    "returns": list(ev.returns),
                    "config": self.evaluator.cache_key(trial.params, trial.budget, window),
                    "kind": "sweep",
                    "source": source,
                    "label": _label(trial.params),
                    "periods_per_year": ev.periods_per_year,
                    "risk_free": ev.risk_free,
                    "timestamps": None if ev.timestamps is None else list(ev.timestamps),
                    "data_fingerprint": self.data_print,
                }
            )
        return int(self.study.record_batch(rows)) if rows else 0

    def run(
        self,
        space: Space,
        sampler: Sampler,
        n_trials: int,
        seed: int,
        window: tuple[int, int] | None,
    ) -> tuple[list[SearchTrial], dict[str, Any]]:
        previous, space.deadline = space.deadline, self.runner.deadline
        try:
            return self._run(space, sampler, n_trials, seed, window)
        finally:
            space.deadline = previous

    def _run(
        self,
        space: Space,
        sampler: Sampler,
        n_trials: int,
        seed: int,
        window: tuple[int, int] | None,
    ) -> tuple[list[SearchTrial], dict[str, Any]]:
        if sampler.multi_fidelity and not self.evaluator.supports_budget:
            raise OptimizeError(
                f"sampler {sampler.name!r} needs an evaluator that accepts a 'budget' argument"
            )
        sampler.setup(space, n_trials, seed)
        trials: list[SearchTrial] = []
        recorded = timed_out = 0
        source = f"optimize:{sampler.name}"
        while len(trials) < n_trials:
            # soft deadline: checked only after the first batch, so a search always has a result
            if trials and self.runner.expired():
                timed_out = 1
                break
            remaining = n_trials - len(trials)
            limit = (
                remaining
                if sampler.adaptive
                else min(remaining, max(_CHUNK, 4 * self.runner.workers))
            )
            suggestions = sampler.ask(limit)[:remaining]
            if not suggestions:
                break
            done = self.evaluate(suggestions, window)
            batch = []
            for offset, (s, (ev, cached)) in enumerate(zip(suggestions, done, strict=False)):
                score = None if ev.error else self.objective(ev.metrics)
                batch.append(
                    SearchTrial(
                        len(trials) + offset,
                        s.params,
                        s.budget,
                        score,
                        ev.metrics,
                        cached,
                        ev.error,
                    )
                )
            recorded += self.record(batch, [d[0] for d in done], window, source)
            trials.extend(batch)
            sampler.tell(batch)
            if len(done) < len(suggestions):
                timed_out = 1
                break
        return trials, {"recorded": recorded, "timed_out": bool(timed_out)}


def _sealed(study: Any, evaluator: Evaluator) -> tuple[int | None, int | None]:
    """``(lockbox start, bars before it)`` of a search recorded to ``study``.

    ``(None, None)`` when there is no sealed study; the bar count is ``None`` when every bar
    precedes the seal.  A sealed search runs on the bars before the lockbox only (what
    :meth:`~vietquant.research.study.Study.research_view` keeps), so its evaluator must run on a
    timeline of market data that can be cut there: a lab config (:class:`LabEvaluator`) or a
    :class:`FastEvaluator` whose panel has market timestamps.  A callable or custom evaluator
    could read anything and row numbers say nothing about the calendar: both are refused
    before anything is evaluated or read from a cache."""
    if study is None:
        return None, None
    start = study.sealed_start_ns
    if start is None:
        return None, None
    sealed = f"study {study.name!r} is sealed"
    if type(evaluator) not in (LabEvaluator, FastEvaluator, _ResearchViewEvaluator):
        raise OptimizeError(
            f"{sealed}: a search on it needs a lab config or a FastEvaluator, whose bars are cut "
            "at the seal; a callable or custom evaluator could read the lockbox"
        )
    if isinstance(evaluator, FastEvaluator) and evaluator.panel._uses_row_numbers():
        raise OptimizeError(
            f"{sealed} but the panel's timestamps are row numbers, not market time; build "
            "it from MarketData or pass ts_ns"
        )
    timeline = evaluator.timeline()
    assert timeline is not None
    cut = bisect.bisect_left(timeline, start)
    if cut == 0:
        raise OptimizeError(f"{sealed}: no bars before the lockbox start; nothing to research on")
    if cut == len(timeline):
        return start, None
    if isinstance(evaluator, LabEvaluator):
        loaded = evaluator._loaded()
        view = study.research_view(loaded.data)
        evaluator._symbols = tuple(loaded.data.symbols)
        evaluator._seal = start
        evaluator._snapshot = replace(
            loaded, data=view, instruments={s: loaded.instruments[s] for s in view.symbols}
        )
        evaluator._print = None
    return start, cut


def _resolve(
    config: Any,
    objective: Any,
    base_dir: Any,
    fingerprint: str | None,
    timestamps: Any,
    min_trades: int | None,
    study: Any,
) -> tuple[Evaluator, Objective, tuple[int | None, int | None]]:
    evaluator = _make_evaluator(config, base_dir, fingerprint, timestamps)
    if objective is None and isinstance(evaluator, CallableEvaluator):
        # the returned scalar, else the Sharpe ratio of returned per-period returns
        objective = Objective(
            "value", lambda m: m.get("value", m.get("sharpe")), ("value", "sharpe")
        )
    obj = make_objective(
        evaluator.default_objective if objective is None else objective, min_trades=min_trades
    )
    sealed = _sealed(study, evaluator)  # before any hook of the evaluator runs
    if isinstance(evaluator, LabEvaluator):
        evaluator._loaded()  # freeze the same bars before workers or cache readers can start
    evaluator.configure(obj)
    return evaluator, obj, sealed


def _engine(engine: str | None, workers: int) -> str:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise OptimizeError("workers must be a positive integer")
    if engine is None:
        engine = "auto" if workers > 1 else "serial"
    if engine not in ENGINES:
        raise OptimizeError(f"engine must be one of {ENGINES}")
    return engine


def _cache(
    cache: ResultCache | str | Path | bool | None, evaluator: Evaluator
) -> ResultCache | None:
    if cache is None or cache is False:
        return None
    if evaluator.fingerprint() is None:
        raise OptimizeError(
            "caching needs a data fingerprint: pass fingerprint='...' with a callable evaluator"
        )
    if cache is True:
        return ResultCache()
    return cache if isinstance(cache, ResultCache) else ResultCache(cache)


def optimize(
    config: Mapping[str, Any] | Callable[..., Any] | Evaluator,
    space: Space | Mapping[str, Any],
    *,
    sampler: str | Mapping[str, Any] | Sampler = "random",
    n_trials: int = 50,
    objective: Any = None,
    workers: int = 1,
    engine: str | None = None,
    study: Any = None,
    seed: int = 0,
    cache: ResultCache | str | Path | bool | None = None,
    timeout: float | None = None,
    base_dir: Path | str | None = None,
    fingerprint: str | None = None,
    min_trades: int | None = None,
    window: tuple[int, int] | None = None,
) -> OptimizeResult:
    """Search ``space`` for the parameters that maximise ``objective``.

    ``config`` is a lab backtest config (parameters are applied with :func:`apply_params`), a
    :class:`FastEvaluator`/:class:`Evaluator`, or a callable ``fn(params[, budget][, window]) ->
    float | mapping`` (see :class:`CallableEvaluator`).  ``sampler`` is a name from
    :data:`vietquant.research.search.SAMPLERS`, ``{"name": "tpe", "n_startup": 20}`` or an
    instance.  ``n_trials`` is the total number of evaluations (halving/hyperband spend it over
    budgets).  ``objective`` defaults to ``"sharpe"`` (callables: the returned ``value``); see
    :func:`~vietquant.research.search.make_objective`.

    ``workers > 1`` fans evaluations out to a persistent process pool.  The default
    ``engine="auto"`` times the first evaluation and stays serial when the remaining work is too
    short to repay the pool start-up; ``"process"`` always uses the pool (callables must be
    picklable), ``"thread"`` threads (slower than serial for Python-heavy evaluators).  Results
    equal the serial run exactly.
    ``study`` records every trial -- cache hits included -- as a ``sweep`` trial, so the study's
    DSR/PBO use the true count; configurations the engine rejects as invalid have no returns and
    are not recorded.  Trials of a lab config carry the :func:`vietquant.experiments.fingerprint`
    of the bars searched (after the research view); other evaluators leave it empty.
    ``cache`` (``True`` for in-memory, a path for a JSON-lines file, or a
    :class:`ResultCache`) skips evaluations already done on identical data.  ``timeout``
    (seconds) stops asking for new evaluations once exceeded; the result is flagged
    ``timed_out``.  ``window=(lo, hi)`` restricts the run to timeline bars ``lo..hi-1``.

    A sealed ``study`` limits the search to the bars before its lockbox, as
    ``lab.run_backtest_config(..., study=)`` does: the default window ends at the seal, a
    ``window`` reaching it is refused, and only a lab config or a :class:`FastEvaluator` with
    market timestamps is accepted (a callable or custom evaluator is refused before it runs).
    A cached result is reused only if it ends before the seal.  A lab config's
    ``corporate_actions.path`` file is part of the cache key (its SHA-256, the path resolved
    against ``base_dir``); evaluations reading any other file bypass the cache.
    """
    started = time.monotonic()
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise OptimizeError("n_trials must be a positive integer")
    space = Space.from_spec(space)
    engine = _engine(engine, workers)
    evaluator, obj, (limit, cut) = _resolve(
        config, objective, base_dir, fingerprint, None, min_trades, study
    )
    if cut is not None:
        if window is None:
            window = (0, cut)  # the research view: the bars before the lockbox
        elif window[1] > cut:
            raise OptimizeError(
                f"window {tuple(window)} reaches the sealed lockbox, which starts at bar {cut}"
            )
    sampler_obj = make_sampler(sampler)
    store = _cache(cache, evaluator)
    deadline = None if timeout is None else started + float(timeout)
    with _Runner(evaluator, engine, workers, deadline) as runner:
        search = _Search(evaluator, obj, runner, store, study, limit)
        trials, info = search.run(space, sampler_obj, n_trials, seed, window)
        evaluated = runner.calls
    best = _pick_best(trials, sampler_obj.multi_fidelity)
    if best is None:
        errors = [t.error for t in trials if t.error]
        detail = f" (first error: {errors[0]})" if errors else ""
        raise OptimizeError(f"no trial produced a usable score{detail}")
    return OptimizeResult(
        best_params=best.params,
        best_score=float(best.score),  # type: ignore[arg-type]
        best_metrics=best.metrics,
        best_index=best.index,
        trials=tuple(trials),
        objective=obj.name,
        sampler=sampler_obj.name,
        seed=seed,
        n_trials=len(trials),
        n_evaluated=evaluated,
        n_cached=sum(t.cached for t in trials),
        n_invalid=sum(t.error is not None for t in trials),
        n_recorded=info["recorded"],
        timed_out=info["timed_out"],
        elapsed=time.monotonic() - started,
    )


# ----------------------------------------------------------------------- walk-forward


@dataclass(frozen=True, slots=True)
class FoldResult:
    """One walk-forward fold: windows, the chosen parameters and how they did out of sample.

    ``selection_percentile`` is the mid-rank of the chosen set's test score among all
    candidates' test scores (``0.5`` = median; ``None`` without ``rank_candidates``)."""

    index: int
    train: tuple[int, int]
    test: tuple[int, int]
    train_ts: tuple[int, int]
    test_ts: tuple[int, int]
    params: dict[str, Any]
    train_score: float
    test_score: float | None
    test_metrics: dict[str, float | None]
    selection_percentile: float | None
    n_candidates: int
    n_trials: int


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Walk-forward optimisation outcome.

    ``oos_returns``/``oos_timestamps``/``oos_equity`` are the stitched out-of-sample series
    (``oos_equity`` starts at ``initial_equity`` and has one more point than the returns).
    ``selection_percentile`` is the mean of the folds' percentiles; ``stability[name]`` holds
    each searched parameter's dispersion across folds and a 0..1 ``stability`` score (1 = the
    same value every fold).  ``n_trials`` is the number of search trials over all folds
    (what a Study received)."""

    folds: tuple[FoldResult, ...]
    oos_returns: tuple[float, ...]
    oos_timestamps: tuple[int, ...]
    oos_equity: tuple[float, ...]
    oos_metrics: dict[str, float | None]
    selection_percentile: float | None
    stability: dict[str, dict[str, Any]]
    n_trials: int
    n_recorded: int
    objective: str
    sampler: str

    def table(self) -> Table:
        names = list(dict.fromkeys(k for f in self.folds for k in f.params))
        columns: dict[str, list[Any]] = {
            "fold": [f.index for f in self.folds],
            "train_start": [f.train_ts[0] for f in self.folds],
            "train_end": [f.train_ts[1] for f in self.folds],
            "test_start": [f.test_ts[0] for f in self.folds],
            "test_end": [f.test_ts[1] for f in self.folds],
            "train_score": [f.train_score for f in self.folds],
            "test_score": [f.test_score for f in self.folds],
            "percentile": [f.selection_percentile for f in self.folds],
        }
        for name in names:
            columns[name] = [f.params.get(name) for f in self.folds]
        return Table(columns, name="walk_forward")

    def to_dict(self) -> dict[str, Any]:
        return {
            "folds": [
                {
                    "index": f.index,
                    "train": list(f.train),
                    "test": list(f.test),
                    "params": f.params,
                    "train_score": f.train_score,
                    "test_score": f.test_score,
                    "selection_percentile": f.selection_percentile,
                    "n_candidates": f.n_candidates,
                }
                for f in self.folds
            ],
            "oos_metrics": self.oos_metrics,
            "selection_percentile": self.selection_percentile,
            "stability": self.stability,
            "n_trials": self.n_trials,
            "n_recorded": self.n_recorded,
            "objective": self.objective,
            "sampler": self.sampler,
        }


def _slice_oos(
    ev: Evaluation, fold: Fold, timeline: Sequence[int]
) -> tuple[list[float], list[int], float | tuple[float, ...]]:
    """Returns of ``ev`` (a run over the fold's warm window) that fall on test bars."""
    if ev.returns is None:
        raise OptimizeError(
            "walk-forward needs per-period returns from the evaluator "
            "(return a mapping with 'returns')"
        )
    stamps = ev.timestamps
    if stamps is None:
        first = fold.warm[0] + 1
        stamps = tuple(timeline[first : first + len(ev.returns)])
    lo, hi = timeline[fold.test[0]], timeline[fold.test[1] - 1]
    if len(stamps) != len(ev.returns):
        raise OptimizeError("walk-forward requires one timestamp per return")
    rate = ev.risk_free
    if isinstance(rate, tuple):
        if len(rate) != len(stamps):
            raise OptimizeError("walk-forward requires one risk-free rate per return")
        rate = tuple(f for f, t in zip(rate, stamps, strict=True) if lo <= t <= hi)
    keep = [(r, t) for r, t in zip(ev.returns, stamps, strict=True) if lo <= t <= hi]
    return [r for r, _ in keep], [t for _, t in keep], rate


def _stability(space: Space, chosen: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    root12 = 1 / math.sqrt(12)
    for name, dim in space.dims.items():
        values = [p[name] for p in chosen]
        changes = sum(a != b for a, b in zip(values, values[1:], strict=False))
        entry: dict[str, Any] = {
            "values": values,
            "change_rate": changes / (len(values) - 1) if len(values) > 1 else 0.0,
        }
        if isinstance(dim, Categorical):
            counts = {repr(v): values.count(v) for v in values}
            mode = max(counts.values()) / len(values)
            entry["mode_share"] = mode
            base = 1 / dim.size
            entry["stability"] = 1.0 if dim.size == 1 else max(0.0, (mode - base) / (1 - base))
        else:
            units = [dim.to_unit(v) for v in values]
            mean = sum(units) / len(units)
            std = math.sqrt(sum((u - mean) ** 2 for u in units) / len(units))
            entry.update(
                mean=sum(values) / len(values),
                std=math.sqrt(
                    sum((v - sum(values) / len(values)) ** 2 for v in values) / len(values)
                ),
                unit_std=std,
                stability=max(0.0, 1.0 - std / root12),
            )
        out[name] = entry
    return out


def walk_forward_optimize(
    config: Mapping[str, Any] | Callable[..., Any] | Evaluator,
    space: Space | Mapping[str, Any],
    splitter: Splitter,
    *,
    timestamps: Sequence[int] | int | None = None,
    sampler: str | Mapping[str, Any] | Sampler = "random",
    n_trials: int = 50,
    objective: Any = None,
    test_objective: Any = None,
    workers: int = 1,
    engine: str | None = None,
    study: Any = None,
    seed: int = 0,
    cache: ResultCache | str | Path | bool | None = None,
    timeout: float | None = None,
    base_dir: Path | str | None = None,
    fingerprint: str | None = None,
    min_trades: int | None = None,
    rank_candidates: bool = True,
    initial_equity: float = 1.0,
) -> WalkForwardResult:
    """Walk-forward optimisation.

    For each fold of ``splitter`` (see :class:`~vietquant.research.splitter.Splitter`; rolling
    windows are unanchored, expanding/``anchored=True`` ones anchored) the search of
    :func:`optimize` runs on the train window only (seed derived from ``seed`` and the fold);
    the winner is then run over the fold's train+test window and only the returns on test bars
    are kept, so indicators are warm yet no test bar influenced the choice.  With
    ``rank_candidates`` every distinct candidate of the fold is also run on the test window and
    the winner's mid-rank percentile among them is reported (about 0.5 when selection carries no
    information; near 1 when train rank predicts test rank).

    ``test_objective`` (default ``objective``) scores the out-of-sample returns; it can use any
    return-based metric (``sharpe, sortino, calmar, cagr, total_return, max_drawdown,
    profit_factor, ...``), not trade statistics.  Callables must accept ``window`` and return
    ``returns`` (bars ``lo+1..hi-1``); ``timestamps`` (a timeline or a bar count) is then
    required.  Every search trial of every fold is recorded to ``study``; the out-of-sample
    confirmation runs are not (they re-run configurations the study already holds).
    ``timeout`` bounds the whole run.  On a sealed ``study`` the folds split only the bars
    before the lockbox and the evaluator rules of :func:`optimize` apply.
    """
    started = time.monotonic()
    space = Space.from_spec(space)
    engine = _engine(engine, workers)
    evaluator, obj, (limit, cut) = _resolve(
        config, objective, base_dir, fingerprint, timestamps, min_trades, study
    )
    if not evaluator.supports_window:
        raise OptimizeError("walk-forward needs an evaluator that accepts a 'window' argument")
    timeline = evaluator.timeline()
    if timeline is None:
        raise OptimizeError("pass timestamps=(timeline or bar count) for a callable evaluator")
    timeline = list(timeline if cut is None else timeline[:cut])  # cut: the research view
    folds = splitter.split(timeline)
    test_obj = obj if test_objective is None else make_objective(test_objective)
    store = _cache(cache, evaluator)
    deadline = None if timeout is None else started + float(timeout)
    fold_results: list[FoldResult] = []
    stitched_r: list[float] = []
    stitched_t: list[int] = []
    stitched_rates: list[float] = []
    rate: float | tuple[float, ...] = 0.0
    total_trials = recorded = 0
    sampler_name = ""
    ppy = 252
    with _Runner(evaluator, engine, workers, deadline) as runner:
        search = _Search(evaluator, obj, runner, store, study, limit)
        for fold in folds:
            if runner.expired():
                break
            sampler_obj = make_sampler(
                copy.deepcopy(sampler) if isinstance(sampler, Sampler) else sampler
            )
            sampler_name = sampler_obj.name
            trials, info = search.run(
                space, sampler_obj, n_trials, _derive_seed(seed, fold.index), fold.train
            )
            total_trials += len(trials)
            recorded += info["recorded"]
            best = _pick_best(trials, sampler_obj.multi_fidelity)
            if best is None:
                raise OptimizeError(f"fold {fold.index}: no trial produced a usable score")
            candidates = [best.params]
            if rank_candidates:
                top = best.budget if sampler_obj.multi_fidelity else None
                final = [
                    t for t in trials if t.score is not None and (top is None or t.budget == top)
                ]
                for t in final:
                    if t.params not in candidates:
                        candidates.append(t.params)
            suggestions = [Suggestion(p) for p in candidates]
            done = search.evaluate(suggestions, fold.warm, use_cache=False)
            if len(done) < len(suggestions):
                break  # timeout hit while ranking; drop the incomplete fold
            scored = []
            for ev, _ in done:
                r, t, rate = _slice_oos(ev, fold, timeline)
                metrics = (
                    metrics_from_returns(r, ev.periods_per_year, risk_free=rate)
                    if len(r) >= 2 and ev.error is None
                    else {}
                )
                scored.append((test_obj(metrics) if metrics else None, r, t, ev, rate, metrics))
            chosen_score, oos_r, oos_t, chosen_ev, rate, chosen_metrics = scored[0]
            if len(oos_r) < 2:
                raise OptimizeError(
                    f"fold {fold.index}: the chosen parameters produced no test returns"
                )
            ppy = chosen_ev.periods_per_year
            percentile = None
            if rank_candidates and chosen_score is not None:
                others = [s[0] for s in scored if s[0] is not None]
                less = sum(s < chosen_score for s in others)
                equal = sum(s == chosen_score for s in others)
                percentile = (less + 0.5 * equal) / len(others)
            fold_results.append(
                FoldResult(
                    fold.index,
                    fold.train,
                    fold.test,
                    (timeline[fold.train[0]], timeline[fold.train[1] - 1]),
                    (timeline[fold.test[0]], timeline[fold.test[1] - 1]),
                    best.params,
                    float(best.score),  # type: ignore[arg-type]
                    chosen_score,
                    chosen_metrics,
                    percentile,
                    len(candidates),
                    len(trials),
                )
            )
            last = stitched_t[-1] if stitched_t else None
            for index, (ret, stamp) in enumerate(zip(oos_r, oos_t, strict=True)):
                if last is None or stamp > last:
                    stitched_r.append(ret)
                    stitched_t.append(stamp)
                    if isinstance(rate, tuple):
                        stitched_rates.append(rate[index])
    if not fold_results:
        raise OptimizeError("no fold completed (timeout too short?)")
    equity = [float(initial_equity)]
    for r in stitched_r:
        equity.append(equity[-1] * (1.0 + r))
    pcts = [f.selection_percentile for f in fold_results if f.selection_percentile is not None]
    return WalkForwardResult(
        folds=tuple(fold_results),
        oos_returns=tuple(stitched_r),
        oos_timestamps=tuple(stitched_t),
        oos_equity=tuple(equity),
        oos_metrics=metrics_from_returns(
            stitched_r, ppy, risk_free=stitched_rates if isinstance(rate, tuple) else rate
        ),
        selection_percentile=sum(pcts) / len(pcts) if pcts else None,
        stability=_stability(space, [f.params for f in fold_results]),
        n_trials=total_trials,
        n_recorded=recorded,
        objective=obj.name,
        sampler=sampler_name,
    )
