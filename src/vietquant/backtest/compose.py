"""Multi-strategy composition: stack finished backtests and allocate across them.

:func:`stack` aligns several :class:`~vietquant.backtest.result.BacktestResult` objects on one
timeline (:class:`MultiResult`: equity, returns, a trades table with a ``strategy`` column).
:func:`apply_weights` then treats each strategy's equity curve as an asset price and simulates
a portfolio of strategies: static, inverse-volatility or optimised weights, a rebalance schedule
(none, every N bars, or a calendar rule), a drift trigger and proportional costs.
:func:`strategy_correlation` gives the correlation of strategy returns.

Model: strategy ``i`` is held as a dollar amount that grows with ``equity_i[t] / equity_i[t-1]``;
a rebalance moves the amounts to ``w_i · V'`` where ``V'`` is the equity after the cost
``costs_bps · Σ|trade|`` (solved exactly; the cost is on the traded notional including the
initial allocation).  Cash earns nothing.  Rebalances execute at the close of the bar that fired
(``execution="same_close"``) or of the next bar (``"next_close"``); weights are computed from
returns up to the deciding bar only.

Not modelled: the sleeves' own capital limits, margin interplay, financing of leveraged weights,
and any liquidity limit when moving money between strategies; each strategy's result is taken as
given, so a combined run does not re-simulate their fills.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant import analytics
from vietquant.backtest.result import BacktestResult
from vietquant.core.domain import from_ns
from vietquant.core.schedule import Schedule, date_rule_from
from vietquant.portfolio.covariance import sample_covariance
from vietquant.portfolio.estimators import covariance_estimators, estimate_covariance_ext
from vietquant.portfolio.optimize import Constraints, optimize, optimizers
from vietquant.portfolio.schedule import DriftTrigger
from vietquant.tables import Table

__all__ = [
    "ComposedResult",
    "MultiResult",
    "apply_weights",
    "stack",
    "strategy_correlation",
]

_FIXED_RULES = ("equal", "inverse_vol", "herc", "nco", "schur")


@dataclass(frozen=True, slots=True, eq=False)
class MultiResult:
    """Several strategies on one timeline.

    ``equity[name]`` has ``T`` points, ``returns[name]`` has ``T - 1`` (``returns[k]`` spans bar
    ``k`` to ``k + 1``).  ``trades`` is one dict per fill across strategies with a ``strategy``
    key, in timestamp order.
    """

    names: tuple[str, ...]
    timestamps: tuple[int, ...]
    equity: dict[str, tuple[float, ...]]
    returns: dict[str, tuple[float, ...]]
    trades: tuple[dict[str, Any], ...]
    results: dict[str, BacktestResult] = field(repr=False)

    def to_table(self) -> Table:
        """Per-bar equity of every strategy (columns are strategy names)."""
        cols: dict[str, list[Any]] = {"ts": [from_ns(t) for t in self.timestamps]}
        for name in self.names:
            cols[name] = list(self.equity[name])
        return Table(cols, name="multi_equity")

    def trades_table(self) -> Table:
        """All fills with a ``strategy`` column."""
        keys = ("strategy", "ts", "symbol", "side", "quantity", "price", "fee")
        cols: dict[str, list[Any]] = {k: [] for k in keys}
        for row in self.trades:
            for k in keys:
                cols[k].append(row["ts_ns"] and from_ns(row["ts_ns"]) if k == "ts" else row[k])
        return Table(cols, name="multi_trades")


def stack(results: Mapping[str, BacktestResult], *, align: str = "inner") -> MultiResult:
    """Align backtest results on a common timeline.

    ``align="inner"`` keeps timestamps present in every result; ``"outer"`` takes the union and
    carries each equity curve forward (flat at its first value before it starts).  At least two
    timestamps must remain.
    """
    if not results:
        raise ValueError("give at least one result")
    if align not in ("inner", "outer"):
        raise ValueError("align must be 'inner' or 'outer'")
    names = tuple(results)
    sets = [set(r.timestamps) for r in results.values()]
    stamps = sorted(set.intersection(*sets) if align == "inner" else set.union(*sets))
    if len(stamps) < 2:
        raise ValueError("the results share fewer than two timestamps")
    equity: dict[str, tuple[float, ...]] = {}
    for name, res in results.items():
        by_ts = {t: float(e) for t, e in zip(res.timestamps, res.equity, strict=True)}
        last = float(res.equity[0])
        series = []
        for t in stamps:
            last = by_ts.get(t, last)
            series.append(last)
        if min(series) <= 0:
            raise ValueError(f"{name}: equity must stay positive to compose")
        equity[name] = tuple(series)
    returns = {
        n: tuple(b / a - 1.0 for a, b in zip(e, e[1:], strict=False)) for n, e in equity.items()
    }
    first, last_ts = stamps[0], stamps[-1]
    trades = [
        {
            "strategy": name,
            "ts_ns": f.ts_ns,
            "symbol": f.symbol,
            "side": f.side.value,
            "quantity": float(f.quantity),
            "price": float(f.price),
            "fee": float(f.fee),
        }  # fmt: skip
        for name, res in results.items()
        for f in res.fills
        if first <= f.ts_ns <= last_ts
    ]
    trades.sort(key=lambda r: (r["ts_ns"], r["strategy"]))
    return MultiResult(names, tuple(stamps), equity, returns, tuple(trades), dict(results))


def strategy_correlation(
    multi: MultiResult, kind: str = "returns"
) -> tuple[list[str], list[list[float | None]]]:
    """Pearson correlation of strategy ``returns`` (default) or ``equity`` levels; ``None`` where
    a series is constant."""
    if kind not in ("returns", "equity"):
        raise ValueError("kind must be 'returns' or 'equity'")
    series = multi.returns if kind == "returns" else multi.equity
    return analytics.correlation_matrix({n: list(series[n]) for n in multi.names})


@dataclass(frozen=True, slots=True, eq=False)
class ComposedResult:
    """A portfolio of strategies.  ``equity`` / ``turnover`` / ``fees`` have one entry per bar
    (``turnover[t]`` is the traded notional over the pre-trade equity); ``weights[t]`` are the
    end-of-bar weights; ``rebalances`` are the bars with a trade."""

    names: tuple[str, ...]
    timestamps: tuple[int, ...]
    equity: tuple[float, ...]
    returns: tuple[float, ...]
    weights: tuple[dict[str, float], ...]
    turnover: tuple[float, ...]
    fees: tuple[float, ...]
    rebalances: tuple[int, ...]
    stats: dict[str, float | int | None]

    def to_table(self) -> Table:
        return Table(
            {
                "ts": [from_ns(t) for t in self.timestamps],
                "equity": list(self.equity),
                "return": [0.0, *self.returns],
                "turnover": list(self.turnover),
                "fees": list(self.fees),
            },
            name="composed_equity",
        )


WeightRule = (
    str | Mapping[str, float] | Callable[[list[list[float]], Sequence[str]], Mapping[str, float]]
)


def _rule_weights(
    rule: WeightRule, rows: list[list[float]], names: Sequence[str], covariance: str,
    options: Mapping[str, Any],
) -> dict[str, float]:  # fmt: skip
    if callable(rule):
        out = dict(rule(rows, names))
    elif rule == "equal":
        out = dict.fromkeys(names, 1.0 / len(names))
    elif rule == "inverse_vol":
        cov = sample_covariance(rows)
        if any(cov[i][i] <= 0 for i in range(len(names))):
            raise ValueError("a strategy has zero return variance over the window")
        inv = [1.0 / math.sqrt(cov[i][i]) for i in range(len(names))]
        out = {n: v / sum(inv) for n, v in zip(names, inv, strict=True)}
    else:
        cov = estimate_covariance_ext(rows, covariance)
        if rule == "herc":
            from vietquant.portfolio.hierarchical import herc

            out = herc(rows, cov=cov, names=names, **options).as_dict()
        elif rule == "nco":
            from vietquant.portfolio.hierarchical import nco

            out = nco(rows, cov=cov, names=names, **options).as_dict()
        elif rule == "schur":
            from vietquant.portfolio.hierarchical import schur_complementary

            out = schur_complementary(cov, names=names, **options).as_dict()
        else:
            mu = [math.fsum(c) / len(rows) for c in zip(*rows, strict=True)]
            out = optimize(
                str(rule), cov, mu=mu, constraints=Constraints(long_only=True), names=names,
                returns=rows, **options,
            ).as_dict()  # fmt: skip
    unknown = sorted(set(out) - set(names))
    if unknown:
        raise ValueError(f"weights name unknown strategies: {', '.join(unknown)}")
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("weights must be finite")
    return {n: float(out.get(n, 0.0)) for n in names}


def _solve_equity(
    value: float, held: Sequence[float], target: Sequence[float], cost: float
) -> float:
    """``V' = V - cost · Σ|w_i V' - h_i|`` by fixed-point iteration."""
    v = value
    for _ in range(200):
        fee = cost * math.fsum(abs(w * v - h) for w, h in zip(target, held, strict=True))
        new = value - fee
        if abs(new - v) <= 1e-15 * max(1.0, abs(value)):
            return new
        v = new
    return v


def apply_weights(
    multi: MultiResult,
    weights: WeightRule = "equal",
    *,
    schedule: Schedule | Mapping[str, Any] | str | int | None = None,
    drift: DriftTrigger | None = None,
    costs_bps: float = 0.0,
    initial_cash: float = 1.0,
    lookback: int = 60,
    covariance: str = "sample",
    options: Mapping[str, Any] | None = None,
    calendar: object = None,
    execution: str = "same_close",
    periods_per_year: int | None = None,
) -> ComposedResult:
    """Simulate a portfolio whose assets are the strategies of ``multi``.

    ``weights``: a mapping (static target weights, may sum to less than 1 for a cash reserve),
    ``"equal"``, ``"inverse_vol"``, an optimiser name (any name of the
    ``optimizers`` slot, such as :data:`~vietquant.portfolio.optimize.OPTIMIZERS`, or ``herc``,
    ``nco``, ``schur``; the covariance
    comes from ``covariance`` over the last ``lookback`` strategy returns and ``options`` go to
    the optimiser) or a callable ``(rows, names) -> weights`` on the ``lookback`` x ``K`` return
    rows.  Dynamic rules need ``lookback`` returns and stay due until available.

    ``schedule``: ``None`` allocates once at the first bar; an int rebalances every N bars; a
    :class:`~vietquant.core.schedule.Schedule`, a rule name (``"M"``, ``"month_end"``) or a
    :func:`~vietquant.core.schedule.date_rule_from` mapping rebalances on those dates (on
    ``calendar``, default Monday-Friday).  ``drift`` adds a drift trigger (rebalance when held
    weights stray from the last target).  ``costs_bps`` is charged on the traded notional.
    ``periods_per_year`` annualizes ``stats``; ``None`` infers it from the strategies' timeline
    (:func:`vietquant.analytics.resolve_periods_per_year`; daily bars on every day of the week
    get 252 and a :class:`UserWarning`, since the runs do not say whether their bars are real).
    """
    if execution not in ("same_close", "next_close"):
        raise ValueError("execution must be 'same_close' or 'next_close'")
    if not (isinstance(costs_bps, int | float) and math.isfinite(costs_bps) and costs_bps >= 0):
        raise ValueError("costs_bps must be a nonnegative finite number")
    if not (
        isinstance(initial_cash, int | float) and math.isfinite(initial_cash) and initial_cash > 0
    ):
        raise ValueError("initial_cash must be positive and finite")
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 3:
        raise ValueError("lookback must be an integer >= 3")
    if covariance not in covariance_estimators:
        if isinstance(covariance, str):
            covariance_estimators.require_enabled(covariance)
        raise ValueError(f"covariance must be one of {covariance_estimators.names()}")
    if isinstance(weights, str) and weights not in _FIXED_RULES and weights not in optimizers:
        optimizers.require_enabled(weights)
        rules = [*_FIXED_RULES, *optimizers.names()]
        raise ValueError(f"weights must be a mapping, a callable or one of {rules}")
    opts = dict(options or {})
    names = multi.names
    k = len(names)
    n = len(multi.timestamps)
    static: dict[str, float] | None = None
    if isinstance(weights, Mapping):
        unknown = sorted(set(weights) - set(names))
        if unknown:
            raise ValueError(f"weights name unknown strategies: {', '.join(unknown)}")
        static = {s: float(weights.get(s, 0.0)) for s in names}
        if not all(math.isfinite(v) for v in static.values()):
            raise ValueError("weights must be finite")
    sched: Schedule | None
    every_bars: int | None = None
    if schedule is None:
        sched = None
    elif isinstance(schedule, Schedule):
        sched = schedule
    elif isinstance(schedule, int) and not isinstance(schedule, bool):
        if schedule < 1:
            raise ValueError("schedule must be a positive number of bars")
        sched, every_bars = None, schedule
    else:
        sched = Schedule(date_rule_from(schedule), None, calendar)
    cost = costs_bps / 1e4
    prices = [multi.equity[s] for s in names]
    held = [0.0] * k
    cash = float(initial_cash)
    target: dict[str, float] | None = None
    pending_due = True  # first bar allocates
    exec_queue: dict[str, float] | None = None
    since = 0
    equity: list[float] = []
    all_weights: list[dict[str, float]] = []
    turnover: list[float] = []
    fees: list[float] = []
    rebalances: list[int] = []

    def trailing_rows(t: int) -> list[list[float]] | None:
        if t < lookback:
            return None
        return [[multi.returns[s][j] for s in names] for j in range(t - lookback, t)]

    for t in range(n):
        if t > 0:
            held = [h * prices[i][t] / prices[i][t - 1] for i, h in enumerate(held)]
        value = cash + math.fsum(held)
        traded_now = None
        if exec_queue is not None:
            traded_now, exec_queue = exec_queue, None
        # decide
        if t > 0 or target is None:
            if every_bars is not None:
                since += 1
                if since >= every_bars:
                    pending_due = True
            if (
                sched is not None
                and t > 0
                and sched.fires(multi.timestamps[t - 1], multi.timestamps[t])
            ):
                pending_due = True
            if drift is not None and target is not None:
                cur = {s: held[i] / value for i, s in enumerate(names)}
                if drift(cur, target):
                    pending_due = True
        decided = None
        if pending_due:
            if static is not None:
                decided = dict(static)
            else:
                rows = trailing_rows(t)
                if rows is not None:
                    decided = _rule_weights(weights, rows, names, covariance, opts)  # type: ignore[arg-type]
            if decided is not None:
                pending_due = False
                since = 0
                target = decided
        if decided is not None and execution == "next_close" and t < n - 1:
            exec_queue, decided = decided, None
        execute = traded_now if traded_now is not None else decided
        fee = trade = 0.0
        if execute is not None:
            w = [execute[s] for s in names]
            new_value = _solve_equity(value, held, w, cost)
            targets = [wi * new_value for wi in w]
            trade = math.fsum(abs(a - b) for a, b in zip(targets, held, strict=True))
            fee = value - new_value
            turnover.append(trade / value)
            held = targets
            cash = new_value - math.fsum(held)
            value = new_value
            rebalances.append(t)
        else:
            turnover.append(0.0)
        fees.append(fee)
        equity.append(value)
        all_weights.append({s: held[i] / value for i, s in enumerate(names)})
        if value <= 0:
            raise ValueError("portfolio equity reached zero or below")
    rets = tuple(b / a - 1.0 for a, b in zip(equity, equity[1:], strict=False))
    ppy = analytics.warn_annualization(
        analytics.resolve_periods_per_year(multi.timestamps, periods_per_year)
    )
    stats = analytics.performance_summary(list(multi.timestamps), equity, periods_per_year=ppy)
    stats["annual_turnover"] = math.fsum(turnover) / n * ppy
    stats["total_fees"] = math.fsum(fees)
    return ComposedResult(
        names, multi.timestamps, tuple(equity), rets, tuple(all_weights), tuple(turnover),
        tuple(fees), tuple(rebalances), stats,
    )  # fmt: skip
