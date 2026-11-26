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
from collections.abc import Callable, Mapping, Sequence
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


def _sma_grid(panel: Any, base: Mapping[str, Any], sets: Sequence[Mapping[str, Any]]) -> bool:
    """Whether ``sma_crossover`` sets differ only in their windows, so the whole grid can run
    through :func:`~vietquant.fast.signals.sma_crossover_batch` (anything else, including
    invalid ``gross``/``symbols``, takes the per-set path with its per-set errors)."""
    if not set(base) <= {"fast", "slow", "symbols", "gross"}:
        return False
    if any(not set(params) <= {"fast", "slow"} for params in sets):
        return False
    try:
        gross = base.get("gross", 0.95)
        return math.isfinite(gross) and gross > 0 and bool(panel.select(base.get("symbols")).any())
    except (ValueError, TypeError):
        return False


def _metrics(equity: Any, turnover: Any, ppy: int) -> dict[str, Any]:
    """Vectorised twins of the :mod:`vietquant.analytics` formulas for ``(P, T)`` equity."""
    periods = equity.shape[1] - 1
    ruined = equity.min(axis=1) <= 0
    with np.errstate(all="ignore"):
        r = equity[:, 1:] / equity[:, :-1] - 1.0
        mean = r.mean(axis=1)
        std = r.std(axis=1, ddof=1) if periods > 1 else np.full(len(r), np.nan)
        flat = std <= _FLAT * np.maximum(np.abs(mean), _FLAT)
        std = np.where(flat | ruined, np.nan, std)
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
            "sharpe": mean / std * math.sqrt(ppy),
            "max_drawdown": (equity / peak - 1.0).min(axis=1),
            "annual_turnover": turnover.mean(axis=1) * ppy,
            "ruined": ruined,
            "_sr": mean / std,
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
    periods_per_year: int = 252,
    skip_invalid: bool = False,
    max_chunk_mb: float = 256.0,
    study: Study | None = None,
) -> SweepResult:
    """Evaluate every parameter set of ``param_grid`` on ``prices``.

    ``signal_fn`` is a built-in name (see :data:`vietquant.fast.signals.SIGNALS`) or
    ``fn(panel, **params) -> (T, N)`` weights (``NaN`` = no order).  With ``batched=True`` it
    is called once per chunk with each parameter as a length-``P`` array and must return
    ``(P, T, N)`` (built-in ``zscore_reversion`` supports this and is much faster).
    ``fixed`` params are passed to every call.  Invalid sets raise ``ValueError`` naming the
    set, or are listed in ``skipped`` with ``skip_invalid=True`` (not available with
    ``batched``).  Costs and timing are those of :func:`vietquant.fast.backtest`.

    ``study`` (a :class:`vietquant.research.study.Study`) records every evaluated parameter
    set as a trial (``source="sweep"``, ``label`` = the params), so repeated sweeps accumulate
    in one ledger.  ``SweepResult.dsr`` deflates only for the sets of *this* call; the study's
    report deflates for all sweeps and every other recorded trial.  Rejected (skipped) sets are
    not trials.  Equity that hits zero contributes ``0.0`` returns after ruin.
    """
    panel = as_panel(prices)
    _check_costs(
        initial_cash=initial_cash,
        costs_bps=costs_bps,
        slippage_bps=slippage_bps,
        sell_tax_bps=sell_tax_bps,
    )
    if initial_cash <= 0 or periods_per_year < 1 or max_chunk_mb <= 0:
        raise ValueError("initial_cash, periods_per_year and max_chunk_mb must be positive")
    if batched and skip_invalid:
        raise ValueError("skip_invalid is not available with batched=True")
    if isinstance(signal_fn, str):
        try:
            fn = SIGNALS[signal_fn]
        except KeyError:
            raise ValueError(
                f"unknown signal {signal_fn!r}; choose from {sorted(SIGNALS)}"
            ) from None
    else:
        fn = signal_fn
    signal_name = signal_fn if isinstance(signal_fn, str) else getattr(signal_fn, "__name__", "fn")
    base = dict(fixed or {})
    sets = expand_grid(param_grid)
    if len(sets) < 2:
        raise ValueError("a sweep needs at least two parameter sets (use backtest for one)")
    t_len, n = panel.shape
    chunk = max(1, int(max_chunk_mb * 1e6 // (t_len * n * 8)))

    evaluated: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    sim = {
        "initial_cash": initial_cash,
        "costs_bps": costs_bps,
        "slippage_bps": slippage_bps,
        "sell_tax_bps": sell_tax_bps,
    }
    gross = base.get("gross", 0.95)
    grid_sma = signal_fn == "sma_crossover" and not batched and _sma_grid(panel, base, sets)
    for lo in range(0, len(sets), chunk):
        batch = sets[lo : lo + chunk]
        if batched:
            keys = list(batch[0])
            if any(list(s) != keys for s in batch):
                raise ValueError("batched sweeps need every set to define the same parameters")
            arrays = {k: np.array([s[k] for s in batch]) for k in keys}
            w = check_weights(fn(panel, **base, **arrays), panel.shape, batched=True)
            if w.shape[0] != len(batch):
                raise ValueError("batched signal must return one weight matrix per set")
            kept = batch
        elif grid_sma:
            pairs, kept = [], []
            for params in batch:
                merged = {**base, **params}
                try:
                    pairs.append(sma_windows(merged.get("fast", 20), merged.get("slow", 50)))
                except ValueError as exc:
                    if not skip_invalid:
                        raise ValueError(f"parameter set {params}: {exc}") from None
                    skipped.append(params)
                    continue
                kept.append(params)
            if not pairs:
                continue
            fast_w, slow_w = np.array(pairs).T
            w = sma_crossover_batch(panel, fast_w, slow_w, base.get("symbols"), gross)
        else:
            stack, kept = [], []
            for params in batch:
                try:
                    stack.append(check_weights(fn(panel, **base, **params), panel.shape))
                except ValueError as exc:
                    if not skip_invalid:
                        raise ValueError(f"parameter set {params}: {exc}") from None
                    skipped.append(params)
                    continue
                kept.append(params)
            if not stack:
                continue
            w = np.stack(stack)
        equity, turnover, _ = simulate(panel, w, **sim)
        parts.append(_metrics(equity, turnover, periods_per_year))
        if study is not None:
            _record_trials(study, panel, equity, kept, signal_name, base, sim, periods_per_year)
        evaluated.extend(kept)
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
