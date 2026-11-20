"""Vectorised target-weight backtester with the event engine's timing and accounting.

Model (identical to :mod:`vietquant.backtest.engine` for market orders sized by
``Context.order_target_percent``):

* The target weights in row ``t`` are decided at the close of bar ``t``.  The target share
  count is ``w * equity_t / close_t`` (equity marked at the closes, shares fractional).
* The difference to the shares held is traded at the **open of bar t+1** at
  ``open * (1 +- slippage_bps / 1e4)`` (adverse side; clamped into ``[low, high]`` when the
  panel has them), paying ``costs_bps`` of traded
  notional plus ``sell_tax_bps`` on sales.  The overnight gap is earned on the old shares,
  open-to-close on the new ones; between rebalances shares are constant, so weights drift.
* ``NaN`` in a weight row means *no order*: shares are held (the event strategies order only
  on signal changes or rebalance dates).  A row without ``NaN`` rebalances every bar.

Not modelled (the event engine does): lot rounding, tick rounding of slipped prices,
participation caps, the leverage/short risk checks (weights are taken
as given) and the ruin halt (a non-positive equity raises).  Everything is float64, so
equity agrees with the Decimal engine to rounding error when lots are fractional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vietquant import analytics
from vietquant.fast._np import np
from vietquant.fast.panel import Panel, as_panel
from vietquant.tables import Table


@dataclass(frozen=True, slots=True, eq=False)
class FastResult:
    """One backtest.  ``equity``/``turnover`` have length ``T``, ``returns`` ``T - 1``
    (``returns[k]`` spans bar ``k`` to ``k + 1``), ``weights`` is ``(T, N)`` and holds the
    realised end-of-bar weights.  ``turnover[t]`` is the notional traded at the open of bar
    ``t`` over the equity of the previous close."""

    symbols: tuple[str, ...]
    ts_ns: Any
    equity: Any
    returns: Any
    turnover: Any
    weights: Any
    stats: dict[str, float | int | None]

    def to_table(self) -> Table:
        """Equity, returns and turnover per bar (``ts`` is the bar close)."""
        from vietquant.core.domain import from_ns

        returns = [0.0, *self.returns.tolist()]
        return Table(
            {
                "ts": [from_ns(int(t)) for t in self.ts_ns],
                "equity": self.equity.tolist(),
                "return": returns,
                "turnover": self.turnover.tolist(),
            },
            name="fast_equity",
        )


def _check_costs(**values: float) -> None:
    for name, value in values.items():
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be a nonnegative finite number")


def check_weights(weights: Any, shape: tuple[int, int], *, batched: bool = False) -> Any:
    """Validate target weights: right shape, no infinities (``NaN`` means no order)."""
    array = np.asarray(weights, dtype=np.float64)
    if batched:
        if array.ndim != 3 or array.shape[1:] != shape:
            raise ValueError(f"weights must have shape (P, {shape[0]}, {shape[1]})")
    elif array.shape != shape:
        raise ValueError(f"weights must have shape {shape}, got {array.shape}")
    if np.isinf(array).any():
        raise ValueError("weights must not contain infinities")
    return array


def simulate(
    panel: Panel,
    weights: Any,
    *,
    initial_cash: float,
    costs_bps: float,
    slippage_bps: float,
    sell_tax_bps: float,
    keep_weights: bool = False,
) -> tuple[Any, Any, Any | None]:
    """Run ``P`` weight sets ``(P, T, N)`` at once; returns ``(equity, turnover, weights)``.

    ``equity``/``turnover`` are ``(P, T)``; ``weights`` is ``(P, T, N)`` end-of-bar weights when
    ``keep_weights`` else ``None``.  The loop is over time; every step is a numpy operation over
    the parameter and symbol axes.
    """
    open_, close = panel.open, panel.close
    p_count, t_len, n = weights.shape
    commission, slippage, tax = costs_bps / 1e4, slippage_bps / 1e4, sell_tax_bps / 1e4
    cash = np.full(p_count, float(initial_cash))
    held = np.zeros((p_count, n))
    equity = np.empty((p_count, t_len))
    turnover = np.zeros((p_count, t_len))
    kept = np.empty((p_count, t_len, n)) if keep_weights else None
    pending = None
    for t in range(t_len):
        if pending is not None:
            delta = np.where(np.isnan(pending), 0.0, pending - held)
            price = open_[t] * (1.0 + slippage * np.sign(delta))
            if slippage and panel.high is not None:
                price = np.minimum(np.maximum(price, panel.low[t]), panel.high[t])
            notional = delta * price
            traded = np.abs(notional)
            fees = commission * traded.sum(axis=1)
            if tax:
                fees += tax * np.where(delta < 0, traded, 0.0).sum(axis=1)
            cash -= notional.sum(axis=1) + fees
            held += delta
            turnover[:, t] = traded.sum(axis=1) / equity[:, t - 1]
        marked = held * close[t]
        equity[:, t] = cash + marked.sum(axis=1)
        if keep_weights:
            with np.errstate(divide="ignore", invalid="ignore"):
                kept[:, t] = marked / equity[:, t, None]  # type: ignore[index]
        row = weights[:, t]
        pending = row * equity[:, t, None] / close[t]
    return equity, turnover, kept


def backtest(
    prices: Any,
    weights: Any,
    *,
    initial_cash: float = 1_000_000.0,
    costs_bps: float = 0.0,
    slippage_bps: float = 0.0,
    sell_tax_bps: float = 0.0,
    periods_per_year: int = 252,
) -> FastResult:
    """Backtest target weights ``(T, N)`` decided at each close, executed at the next open.

    ``prices`` is a :class:`~vietquant.fast.panel.Panel`, :class:`~vietquant.data.bars.MarketData`
    or a mapping with ``open``/``close`` arrays.  See the module docstring for the model.
    """
    panel = as_panel(prices)
    _check_costs(
        initial_cash=initial_cash,
        costs_bps=costs_bps,
        slippage_bps=slippage_bps,
        sell_tax_bps=sell_tax_bps,
    )
    if initial_cash <= 0:
        raise ValueError("initial_cash must be positive")
    if isinstance(periods_per_year, bool) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    w = check_weights(weights, panel.shape)
    equity, turnover, kept = simulate(
        panel,
        w[None],
        initial_cash=initial_cash,
        costs_bps=costs_bps,
        slippage_bps=slippage_bps,
        sell_tax_bps=sell_tax_bps,
        keep_weights=True,
    )
    equity, turnover, kept = equity[0], turnover[0], kept[0]  # type: ignore[index]
    if equity.min() <= 0:
        raise ValueError("equity reached zero or below; account ruin is not modelled")
    curve = equity.tolist()
    stats = analytics.performance_summary(
        panel.ts_ns.tolist(), curve, periods_per_year=periods_per_year
    )
    stats["turnover_per_bar"] = float(turnover.mean())
    stats["annual_turnover"] = float(turnover.mean() * periods_per_year)
    return FastResult(
        panel.symbols,
        panel.ts_ns,
        equity,
        equity[1:] / equity[:-1] - 1.0,
        turnover,
        kept,
        stats,
    )
