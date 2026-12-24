"""Batch parameter sweeps: thousands of weight sets per second through one engine loop.

``sweep`` generates the weights of every parameter set, stacks them on a leading parameter
axis and runs :func:`vietquant.fast.engine.simulate` once per memory-bounded chunk, so the
Python loop over time is shared by the whole chunk.  Selection bias is priced with the
Bailey-Lopez de Prado deflated Sharpe ratio (:func:`vietquant.analytics.deflated_sharpe_ratio`).
Limit: the DSR treats the evaluated sets as ``n_trials`` independent trials; neighbouring
parameter sets are highly correlated, so it is conservative when the grid is dense.
"""

from __future__ import annotations

import itertools
import math
import pickle
import random
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vietquant import analytics
from vietquant.fast._np import np
from vietquant.fast.engine import _check_costs, check_weights, simulate
from vietquant.fast.panel import as_panel
from vietquant.fast.signals import SIGNALS, sma_crossover_batch, sma_windows
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.research.study import Study
_FLAT = 1e-12  # same flat-series guard as vietquant.analytics

METRICS = (
    "final_equity",
    "total_return",
    "cagr",
    "volatility",
    "sharpe",
    "max_drawdown",
    "annual_turnover",
    "ruined",
    "dsr",
)


@dataclass(frozen=True, slots=True, eq=False)
class SweepResult:
    """``table`` has one row per parameter set (params, then :data:`METRICS`).

    ``dsr`` is the deflated Sharpe probability of each set given ``n_trials`` sets whose
    non-annualised Sharpe ratios have variance ``sr_variance`` (``expected_max_sharpe`` is the
    benchmark they are deflated against).  ``sets`` lists the evaluated parameter dicts in
    row order; ``skipped`` those rejected by the signal when ``skip_invalid`` was set.
    """

    table: Table
    sets: tuple[dict[str, Any], ...]
    n_trials: int
    sr_variance: float
    expected_max_sharpe: float
    skipped: tuple[dict[str, Any], ...]

    def best(self, metric: str = "sharpe") -> dict[str, Any]:
        """The row with the highest finite ``metric``."""
        if metric not in self.table:
            raise ValueError(f"unknown metric {metric!r}")
        rows = [r for r in self.table.rows() if r[metric] is not None]
        if not rows:
            raise ValueError(f"no parameter set has a defined {metric}")
        return max(rows, key=lambda r: r[metric])  # type: ignore[no-any-return,return-value]


def expand_grid(grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]]) -> list[dict]:
    """Cartesian product of a ``{name: values}`` grid (first key varies slowest), or the
    explicit list of parameter dicts passed in."""
    if isinstance(grid, Mapping):
        if not grid:
            return [{}]
        for name, values in grid.items():
            if isinstance(values, str) or not isinstance(values, Sequence) or not len(values):
                raise ValueError(f"grid[{name!r}] must be a nonempty sequence")
        return [dict(zip(grid, combo, strict=True)) for combo in itertools.product(*grid.values())]
    sets = [dict(g) for g in grid]
    if not sets:
        raise ValueError("param_grid must not be empty")
    return sets


#: grid/search keys routed to the stop rules (:class:`vietquant.fast.stops.StopSpec`) instead of
#: the signal function
STOP_KEYS = frozenset({"sl", "tp", "tsl", "tsl_activation", "time_bars"})


def split_stop_params(params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(signal params, stop params)`` of one parameter set."""
    signal = {k: v for k, v in params.items() if k not in STOP_KEYS}
    return signal, {k: v for k, v in params.items() if k in STOP_KEYS}


def make_stop_spec(static: Any, sets: Sequence[Mapping[str, Any]]) -> Any:
    """One :class:`~vietquant.fast.stops.StopSpec` for ``sets`` of stop parameters.

    Each rule becomes a length-``len(sets)`` array (a set that lacks the key keeps the scalar of
    ``static``, a ``StopSpec`` of scalars, or ``NaN`` = rule off), so the whole chunk runs through
    one simulation.  ``static``'s ``delta`` applies to all sets.  Invalid values raise
    ``ValueError`` from :class:`StopSpec`."""
    from vietquant.fast.stops import StopSpec

    fields: dict[str, Any] = {}
    for name in sorted(STOP_KEYS):
        default = None if static is None else getattr(static, name)
        if default is not None and np.ndim(default) != 0:
            raise ValueError(f"the static stops.{name} must be a scalar when sweeping")
        if not any(name in s for s in sets):
            fields[name] = default
            continue
        fill = np.nan if default is None else float(default)
        fields[name] = np.array([float(s.get(name, fill)) for s in sets])
    return StopSpec(**fields, delta="percent" if static is None else static.delta)


def _sma_grid(panel: Any, base: Mapping[str, Any], sets: Sequence[Mapping[str, Any]]) -> bool:
    """Whether ``sma_crossover`` sets differ only in their windows, so the whole grid can run
    through :func:`~vietquant.fast.signals.sma_crossover_batch` (anything else, including
    invalid ``gross``/``symbols``, takes the per-set path with its per-set errors)."""
    if not set(base) <= {"fast", "slow", "symbols", "gross"}:
        return False
    if any(not set(params) - STOP_KEYS <= {"fast", "slow"} for params in sets):
        return False
    try:
        gross = base.get("gross", 0.95)
        return math.isfinite(gross) and gross > 0 and bool(panel.select(base.get("symbols")).any())
    except (ValueError, TypeError):
        return False


def _metrics(equity: Any, turnover: Any, ppy: int) -> dict[str, Any]:
    """Vectorised twins of the :mod:`vietquant.analytics` formulas for ``(P, T)`` equity.

    Sample (``ddof=1``) standard deviation, the analytics flat-series rule, the analytics
    near-constant rule for the Sharpe ratio (undefined when the standard deviation is at most
    :data:`vietquant.analytics.NEAR_CONSTANT` times the absolute mean) and ``NaN`` where
    analytics returns ``None`` (reported as ``None`` by :func:`_opt`); a path that touches zero
    equity is additionally marked undefined.  ``tests/test_metrics_conventions.py`` pins the
    parity with :func:`vietquant.analytics.sharpe_ratio` and ``max_drawdown``.
    """
    periods = equity.shape[1] - 1
    ruined = equity.min(axis=1) <= 0
    with np.errstate(all="ignore"):
        r = equity[:, 1:] / equity[:, :-1] - 1.0
        mean = r.mean(axis=1)
        std = r.std(axis=1, ddof=1) if periods > 1 else np.full(len(r), np.nan)
        flat = std <= _FLAT * np.maximum(np.abs(mean), _FLAT)
        std = np.where(flat | ruined, np.nan, std)
        sr = np.where(std <= analytics.NEAR_CONSTANT * np.abs(mean), np.nan, mean / std)
        growth = equity[:, -1] / equity[:, 0]
        peak = np.maximum.accumulate(equity, axis=1)
        centred = r - mean[:, None]
        squared = centred * centred
        m2 = squared.mean(axis=1)
        out = {
            "final_equity": equity[:, -1],
            "total_return": growth - 1.0,
            "cagr": np.where(growth > 0, np.abs(growth) ** (ppy / periods) - 1.0, np.nan),
            "volatility": std * math.sqrt(ppy),
            "sharpe": sr * math.sqrt(ppy),
            "max_drawdown": (equity / peak - 1.0).min(axis=1),
            "annual_turnover": turnover.mean(axis=1) * ppy,
            "ruined": ruined,
            "_sr": sr,
            "_skew": np.where(m2 > 0, (squared * centred).mean(axis=1) / m2**1.5, np.nan),
            "_kurt": np.where(m2 > 0, (squared * squared).mean(axis=1) / m2**2, np.nan),
        }
    return out


def _opt(value: Any) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _plain(value: Any) -> Any:
    """JSON-friendly copy: numpy scalars become Python numbers, callables their name."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        return value.item()
    if callable(value):
        return getattr(value, "__name__", repr(value))
    return value


def _check_sealed(panel: Any, study: Study | None) -> None:
    """A sweep recorded to a sealed ``study`` may only see bars before its lockbox.

    The panel must carry market timestamps (row numbers always look earlier than the seal) and
    end before the seal; otherwise the sweep is refused before any signal, condition or
    simulation runs.  It is not cut silently: pass ``study.research_view(data)`` instead."""
    if study is None:
        return
    start = study.sealed_start_ns
    if start is None:
        return
    from vietquant.research.study import _iso

    sealed = f"study {study.name!r} is sealed from {_iso(start)}"
    if panel._uses_row_numbers():
        raise ValueError(
            f"{sealed} but the panel's timestamps are row numbers, not market time; build it "
            "from MarketData or pass ts_ns"
        )
    if int(panel.ts_ns[-1]) >= start:
        raise ValueError(
            f"{sealed} and the panel has bars at or after the seal; sweep "
            "study.research_view(data) (the bars before the lockbox) instead"
        )


def _record_trials(
    study: Study,
    panel: Any,
    equity: Any,
    kept: Sequence[Mapping[str, Any]],
    signal: str,
    base: Mapping[str, Any],
    sim: Mapping[str, Any],
    ppy: int,
) -> None:
    """Record each row of the ``(P, T)`` equity matrix as a sweep trial."""
    with np.errstate(all="ignore"):
        r = np.where(equity[:, :-1] > 0, equity[:, 1:] / equity[:, :-1] - 1.0, 0.0)
    r = np.where(np.isfinite(r), r, 0.0)
    stamps = [int(t) for t in panel.ts_ns[1:]]
    study.record_batch(
        [
            {
                "returns": row.tolist(),
                "config": {
                    "signal": signal,
                    "params": _plain({**base, **params}),
                    "sim": dict(sim),
                },
                "kind": "sweep",
                "source": "sweep",
                "label": ", ".join(f"{k}={_plain(v)}" for k, v in params.items()),
                "periods_per_year": ppy,
                "timestamps": stamps,
            }
            for row, params in zip(r, kept, strict=True)
        ]
    )


def _run_chunk(ctx: Mapping[str, Any], batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Weights, simulation and metrics of one chunk of parameter sets (thread/process safe)."""
    panel, base, sim = ctx["panel"], ctx["base"], ctx["sim"]
    fn = SIGNALS[ctx["signal"]] if isinstance(ctx["signal"], str) else ctx["signal"]
    skip_invalid = ctx["skip_invalid"]
    skipped: list[dict[str, Any]] = []
    pairs_in = [(dict(s), split_stop_params(s)[0]) for s in batch]
    if ctx["batched"]:
        keys = list(pairs_in[0][1])
        if not keys:
            raise ValueError("batched sweeps need at least one signal parameter in the grid")
        if any(list(sig) != keys for _, sig in pairs_in):
            raise ValueError("batched sweeps need every set to define the same parameters")
        arrays = {k: np.array([sig[k] for _, sig in pairs_in]) for k in keys}
        w = check_weights(fn(panel, **base, **arrays), panel.shape, batched=True)
        if w.shape[0] != len(batch):
            raise ValueError("batched signal must return one weight matrix per set")
        kept: list[dict[str, Any]] = [params for params, _ in pairs_in]
    elif ctx["grid_sma"]:
        pairs, kept = [], []
        for params, sig in pairs_in:
            merged = {**base, **sig}
            try:
                pairs.append(sma_windows(merged.get("fast", 20), merged.get("slow", 50)))
            except ValueError as exc:
                if not skip_invalid:
                    raise ValueError(f"parameter set {params}: {exc}") from None
                skipped.append(dict(params))
                continue
            kept.append(dict(params))
        if not pairs:
            return {"kept": [], "skipped": skipped}
        fast_w, slow_w = np.array(pairs).T
        w = sma_crossover_batch(panel, fast_w, slow_w, base.get("symbols"), ctx["gross"])
    else:
        stack, kept = [], []
        for params, sig in pairs_in:
            try:
                stack.append(check_weights(fn(panel, **base, **sig), panel.shape))
            except ValueError as exc:
                if not skip_invalid:
                    raise ValueError(f"parameter set {params}: {exc}") from None
                skipped.append(dict(params))
                continue
            kept.append(dict(params))
        if not stack:
            return {"kept": [], "skipped": skipped}
        w = np.stack(stack)
    stop_sets = [split_stop_params(k)[1] for k in kept]
    if (
        ctx["stops"] is not None
        or ctx["tradable"] is not None
        or any(stop_sets)
        or ctx["sim_engine"] != "numpy"
    ):
        good = []
        for i, (params, rules) in enumerate(zip(kept, stop_sets, strict=True)):
            try:
                make_stop_spec(ctx["stops"], [rules])
            except ValueError as exc:
                if not skip_invalid:
                    raise ValueError(f"parameter set {params}: {exc}") from None
                skipped.append(params)
                continue
            good.append(i)
        if not good:
            return {"kept": [], "skipped": skipped}
        kept = [kept[i] for i in good]
        equity, turnover = _simulate_stops(ctx, w[good], kept, [stop_sets[i] for i in good])
    else:
        equity, turnover, _ = simulate(panel, w, **sim)
    return {
        "kept": kept,
        "skipped": skipped,
        "metrics": _metrics(equity, turnover, ctx["ppy"]),
        "equity": equity if ctx["keep_equity"] else None,
    }


def _simulate_stops(
    ctx: Mapping[str, Any],
    w: Any,
    kept: list[dict[str, Any]],
    stop_sets: list[dict[str, Any]],
) -> tuple[Any, Any]:
    """Run weights ``(P, T, N)`` with per-set stop rules through the order-driven core."""
    from vietquant.fast import portfolio

    sim = ctx["sim"]
    spec = make_stop_spec(ctx["stops"], stop_sets)
    common = portfolio._common(
        ctx["panel"],
        fees=sim["costs_bps"] / 1e4,
        slippage=sim["slippage_bps"] / 1e4,
        sell_tax=sim["sell_tax_bps"] / 1e4,
        tradable=ctx["tradable"],
        cash_flows=None,
        init_cash=sim["initial_cash"],
        stops=spec,
        leverage=None,
    )
    run = portfolio._build_spec(
        "weights",
        ctx["panel"],
        common,
        mode_p=len(kept),
        periods_per_year=ctx["ppy"],
        stops=spec,
        weights=w,
    )
    result = portfolio._run(
        run, max_chunk_mb=ctx["max_chunk_mb"], keep_weights=False, engine=ctx["sim_engine"]
    )
    return result.equity, result.turnover


def _sweep_task(
    token: str,
    descriptor: Mapping[str, Any],
    symbols: tuple[str, ...],
    light: Mapping[str, Any],
    batch: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Process-pool task: attach the shared panel (cached per sweep) and run one chunk."""
    from vietquant.fast.panel import Panel
    from vietquant.research._pool import attach_arrays

    cached = _PANELS.get(token)
    if cached is None:
        _PANELS.clear()  # release the previous sweep's views before its segments are closed
        arrays = attach_arrays(token, dict(descriptor))
        cached = _PANELS[token] = Panel(
            symbols,
            arrays["ts_ns"],
            arrays["open"],
            arrays["close"],
            arrays.get("high"),
            arrays.get("low"),
        )
    return _run_chunk({**light, "panel": cached}, batch)


_PANELS: dict[str, Any] = {}


def _select_sets(
    sets: list[dict[str, Any]],
    search: str,
    n: int | None,
    seed: int,
    condition: Callable[[Mapping[str, Any]], Any] | str | None,
) -> list[dict[str, Any]]:
    """Apply ``condition`` then, for ``search="random"``, a seeded size-``n`` subset (kept in
    grid order)."""
    if search not in ("grid", "random"):
        raise ValueError("search must be 'grid' or 'random'")
    if condition is not None:
        from vietquant.research.search import compile_expression

        check = compile_expression(condition) if isinstance(condition, str) else condition
        sets = [s for s in sets if check(s)]
        if not sets:
            raise ValueError("condition rejected every parameter set")
    if search == "grid":
        if n is not None:
            raise ValueError("n is only valid with search='random'")
        return sets
    if n is None or isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("search='random' needs a positive integer n")
    if n > len(sets):
        raise ValueError(f"n={n} exceeds the {len(sets)} candidate parameter sets")
    rng = random.Random(f"sweep/{seed}")
    return [sets[i] for i in sorted(rng.sample(range(len(sets)), n))]


_PROBES = (8, 32)  # sets of the two timing probes run in the parent
_AUTO_MIN_CELLS = 2e7  # sets x bars x symbols below which ``engine="auto"`` stays serial
_AUTO_MIN_CELLS_NUMBA = 5e6  # the same floor with sim_engine="numba" (threads, no start-up)
_MIN_TASK_S = 0.1  # smallest worthwhile task: shorter ones are dominated by dispatch cost


def _pays(parallel_s: float, serial_s: float) -> bool:
    """Whether the estimated parallel time is clearly (25 %) below the serial one."""
    return parallel_s < 0.75 * serial_s


def _parallel(
    ctx: dict[str, Any],
    sets: list[dict[str, Any]],
    chunk: int,
    workers: int,
    engine: str,
    signal_fn: Any,
    consume: Callable[[dict[str, Any]], None],
    serial_chunks: Callable[[list[dict[str, Any]]], None],
) -> None:
    """Fan a sweep out to ``workers`` processes (or threads) when that can pay.

    A chunk's cost is ``a + b * n`` (``a``: the Python loop over orders shared by the chunk,
    ``b``: per set), so small chunks are far less efficient than one big one.  Two probe chunks
    of different size run here first and fit ``a`` and ``b``; with ``engine="auto"`` the rest runs
    serially unless start-up plus the parallel time beats 75 % of the serial time.  Tasks are sized
    to about 100 ms or more, at most 4 per worker.  Rows are independent, so any split gives the
    serial result bit for bit."""
    import time

    from vietquant.research import _pool

    if engine == "process" and not isinstance(signal_fn, str):
        try:
            pickle.dumps(signal_fn)
        except Exception as exc:
            raise ValueError(
                f"engine='process' needs a picklable signal function ({exc}); "
                "use a module-level function or engine='thread'"
            ) from None
    t_len, n_sym = ctx["panel"].shape
    compiled = ctx["sim_engine"] == "numba"  # the kernel releases the GIL: threads are free
    floor = _AUTO_MIN_CELLS_NUMBA if compiled else _AUTO_MIN_CELLS
    if engine == "auto" and (len(sets) < sum(_PROBES) * 2 or len(sets) * t_len * n_sym < floor):
        serial_chunks(sets)  # a fan-out cannot repay its start-up on a sweep this small
        return
    times: list[tuple[int, float]] = []
    done = 0
    for size in _PROBES:
        probe = sets[done : done + size]
        if not probe:
            break
        started = time.perf_counter()
        consume(_run_chunk(ctx, probe))
        times.append((len(probe), time.perf_counter() - started))
        done += len(probe)
    rest = sets[done:]
    if not rest:
        return
    (n1, t1), (n2, t2) = times[0], times[-1]
    per_set = max((t2 - t1) / (n2 - n1), 0.1 * t2 / n2) if n2 > n1 else t2 / n2
    fixed = max(t2 - per_set * n2, 0.0)
    work = per_set * len(rest)
    tasks = max(1, min(workers * 4, int(work / max(_MIN_TASK_S - fixed, 0.02))))
    if engine == "auto":
        if compiled:
            start = _pool.WARM_START_S
        else:
            start = _pool.WARM_START_S if _pool.pool_is_warm(workers) else _pool.COLD_START_S
        rounds = math.ceil(tasks / workers)
        parallel_s = start + rounds * (fixed + work / tasks)
        serial_s = fixed + work
        if tasks < 2 or not _pays(parallel_s, serial_s):
            serial_chunks(rest)
            return
        engine = "thread" if compiled else "process"
    size = max(1, min(chunk, math.ceil(len(rest) / tasks)))
    batches = [rest[lo : lo + size] for lo in range(0, len(rest), size)]
    if engine == "thread":
        with ThreadPoolExecutor(workers) as pool:
            for out in pool.map(lambda b: _run_chunk(ctx, b), batches):
                consume(out)
        return
    import uuid

    panel = ctx["panel"]
    arrays = {"ts_ns": panel.ts_ns, "open": panel.open, "close": panel.close}
    if panel.high is not None:
        arrays["high"], arrays["low"] = panel.high, panel.low
    light = {k: v for k, v in ctx.items() if k != "panel"}
    token = uuid.uuid4().hex
    pool = _pool.get_pool(workers)
    futures = []
    try:
        with _pool.SharedArrays(arrays) as shared:
            futures = [
                pool.submit(_sweep_task, token, shared.descriptor, panel.symbols, light, b)
                for b in batches
            ]
            for future in futures:
                consume(future.result())
    except BrokenProcessPool:
        _pool.drop_pool(workers)
        raise
    finally:
        for future in futures:
            future.cancel()


def sweep(
    prices: Any,
    signal_fn: str | Callable[..., Any],
    param_grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    *,
    batched: bool = False,
    fixed: Mapping[str, Any] | None = None,
    initial_cash: float = 1_000_000.0,
    costs_bps: float = 0.0,
    slippage_bps: float = 0.0,
    sell_tax_bps: float = 0.0,
    periods_per_year: int | None = None,
    skip_invalid: bool = False,
    max_chunk_mb: float = 256.0,
    study: Study | None = None,
    sim_engine: str = "numpy",
    stops: Any = None,
    tradable: Any = None,
    search: str = "grid",
    n: int | None = None,
    seed: int = 0,
    condition: Callable[[Mapping[str, Any]], Any] | str | None = None,
    workers: int = 1,
    engine: str | None = None,
) -> SweepResult:
    """Evaluate every parameter set of ``param_grid`` on ``prices``.

    ``signal_fn`` is a built-in name (see :data:`vietquant.fast.signals.SIGNALS`) or
    ``fn(panel, **params) -> (T, N)`` weights (``NaN`` = no order).  With ``batched=True`` it
    is called once per chunk with each parameter as a length-``P`` array and must return
    ``(P, T, N)`` (built-in ``zscore_reversion`` supports this and is much faster).
    ``fixed`` params are passed to every call.  Invalid sets raise ``ValueError`` naming the
    set, or are listed in ``skipped`` with ``skip_invalid=True`` (not available with
    ``batched``).  Costs, timing and the ``periods_per_year`` of the statistics (``None``
    infers it from the panel's timestamps) are those of :func:`vietquant.fast.backtest`.

    ``condition`` (a callable ``params -> bool`` or an expression such as ``"fast < slow"``)
    drops parameter sets before anything runs.  ``search="random"`` with ``n`` evaluates a
    seeded random subset of ``n`` of the remaining sets (``seed``), kept in grid order; the
    default ``search="grid"`` evaluates them all.  ``workers > 1`` splits the sets into chunks
    run on ``engine="thread"`` (NumPy releases the GIL in array operations) or ``engine="process"``
    (the default with workers; ``fn`` must then be picklable, built-in names always are); rows
    and metrics are identical to the serial run.

    ``sim_engine`` picks the simulator: ``"numpy"`` (default; the dense target-weight engine,
    or the order-driven NumPy core when stops are present), ``"numba"`` (the compiled order-driven
    kernel; needs the ``jit`` extra) or ``"auto"`` (numba when installed).  Anything but
    ``"numpy"`` runs every set through the order-driven core, which equals the dense engine to
    rounding error (1e-12 relative on equity).  ``engine`` is separate: it distributes chunks
    over workers.

    Grid keys ``sl``, ``tp``, ``tsl``, ``tsl_activation`` and ``time_bars`` are stop rules, not
    signal parameters: each set gets its own :class:`~vietquant.fast.stops.StopSpec` entry (the
    ``stops`` argument gives static rules and the ``delta`` mode; ``tradable`` is a
    :func:`vietquant.fast.backtest` mask) and the chunk runs through the order-driven core, so a
    set equals ``fast.backtest(..., stops=StopSpec(...))`` for the same values.  Stops need a
    Panel with high/low.

    ``study`` (a :class:`vietquant.research.study.Study`) records every evaluated parameter
    set as a trial (``source="sweep"``, ``label`` = the params), so repeated sweeps accumulate
    in one ledger.  ``SweepResult.dsr`` deflates only for the sets of *this* call; the study's
    report deflates for all sweeps and every other recorded trial.  Rejected (skipped) sets are
    not trials, and the trials carry no ``data_fingerprint``: hashing the bars would cost about
    as much as a small sweep.  Equity that hits zero contributes ``0.0`` returns after ruin.  A
    sealed study needs a panel with market timestamps that ends before the seal
    (``study.research_view``); anything else is refused before any set runs.
    """
    panel = as_panel(prices)
    _check_sealed(panel, study)
    _check_costs(
        initial_cash=initial_cash,
        costs_bps=costs_bps,
        slippage_bps=slippage_bps,
        sell_tax_bps=sell_tax_bps,
    )
    if initial_cash <= 0 or max_chunk_mb <= 0:
        raise ValueError("initial_cash and max_chunk_mb must be positive")
    periods_per_year = analytics.warn_annualization(panel._annualization(periods_per_year))
    if batched and skip_invalid:
        raise ValueError("skip_invalid is not available with batched=True")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if engine is None:
        engine = "auto" if workers > 1 else "serial"
    if engine not in ("auto", "serial", "thread", "process"):
        raise ValueError("engine must be 'auto', 'serial', 'thread' or 'process'")
    if sim_engine not in ("numpy", "numba", "auto"):
        raise ValueError("sim_engine must be 'numpy', 'numba' or 'auto'")
    if sim_engine != "numpy":
        from vietquant.fast import portfolio

        sim_engine = portfolio._resolve_engine(sim_engine)
        if sim_engine == "numba":
            portfolio._numba_kernel()
    if isinstance(signal_fn, str):
        if signal_fn not in SIGNALS:
            raise ValueError(f"unknown signal {signal_fn!r}; choose from {sorted(SIGNALS)}")
    signal_name = signal_fn if isinstance(signal_fn, str) else getattr(signal_fn, "__name__", "fn")
    base = dict(fixed or {})
    sets = _select_sets(expand_grid(param_grid), search, n, seed, condition)
    if len(sets) < 2:
        raise ValueError("a sweep needs at least two parameter sets (use backtest for one)")
    t_len, n_sym = panel.shape
    chunk = max(1, int(max_chunk_mb * 1e6 // (t_len * n_sym * 8)))

    sim = {
        "initial_cash": initial_cash,
        "costs_bps": costs_bps,
        "slippage_bps": slippage_bps,
        "sell_tax_bps": sell_tax_bps,
    }
    ctx = {
        "panel": panel,
        "signal": signal_fn,
        "base": base,
        "sim": sim,
        "batched": batched,
        "skip_invalid": skip_invalid,
        "grid_sma": signal_fn == "sma_crossover" and not batched and _sma_grid(panel, base, sets),
        "gross": base.get("gross", 0.95),
        "ppy": periods_per_year,
        "keep_equity": study is not None,
        "stops": stops,
        "sim_engine": sim_engine,
        "tradable": tradable,
        "max_chunk_mb": max_chunk_mb,
    }
    evaluated: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []

    def consume(out: dict[str, Any]) -> None:
        skipped.extend(out["skipped"])
        if not out["kept"]:
            return
        parts.append(out["metrics"])
        if study is not None:
            _record_trials(
                study, panel, out["equity"], out["kept"], signal_name, base, sim, periods_per_year
            )
        evaluated.extend(out["kept"])

    def serial_chunks(rest: list[dict[str, Any]]) -> None:
        for lo in range(0, len(rest), chunk):
            consume(_run_chunk(ctx, rest[lo : lo + chunk]))

    if engine == "serial" or workers == 1:
        serial_chunks(sets)
    else:
        _parallel(ctx, sets, chunk, workers, engine, signal_fn, consume, serial_chunks)
    if len(evaluated) < 2:
        raise ValueError("fewer than two valid parameter sets")

    m = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    usable = np.isfinite(m["_sr"])
    n_trials = int(usable.sum())
    sr_var = float(np.var(m["_sr"][usable], ddof=1)) if n_trials > 1 else 0.0
    n_obs = t_len - 1
    dsr: list[float | None] = []
    for sr, skew, kurt, ok in zip(m["_sr"], m["_skew"], m["_kurt"], usable, strict=True):
        if not ok or not (math.isfinite(skew) and math.isfinite(kurt)):
            dsr.append(None)
        else:
            dsr.append(
                analytics.deflated_sharpe_ratio(
                    float(sr), n_obs, float(skew), float(kurt), n_trials, sr_var
                )
            )
    columns: dict[str, list[Any]] = {}
    for key in dict.fromkeys(k for s in evaluated for k in s):
        columns[key] = [s.get(key) for s in evaluated]
    for name in METRICS:
        if name == "dsr":
            columns[name] = dsr
        elif name == "ruined":
            columns[name] = [bool(x) for x in m[name]]
        else:
            columns[name] = [_opt(x) for x in m[name]]
    benchmark = analytics.expected_max_sharpe(n_trials, sr_var) if n_trials else 0.0
    return SweepResult(
        Table(columns, name="fast_sweep"),
        tuple(evaluated),
        n_trials,
        sr_var,
        benchmark,
        tuple(skipped),
    )
