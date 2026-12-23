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
from typing import TYPE_CHECKING, Any

from vietquant import analytics
from vietquant.fast._np import np
from vietquant.fast.panel import Panel, as_panel
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.fast.stops import StopSpec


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
    trades: Any = None

    # ``trades`` is a :class:`~vietquant.fast.portfolio.TradeRecords` for runs through the
    # order-driven core (stops, cash flows, ``from_signals``) and ``None`` otherwise.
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
    if values.get("slippage_bps", 0.0) >= 1e4:  # a sell would fill at a non-positive price
        raise ValueError("slippage_bps must be below 10000 (100 %)")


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
    ``keep_weights`` else ``None``.  When every set orders on at most ``1 / _SPARSE_RATIO`` of the
    bars the simulation steps over the orders, otherwise over the bars; both give the same bits.
    """
    p_count, t_len, n = weights.shape
    if t_len > 3:
        orders = (~np.isnan(weights)).any(axis=2)  # (P, T): a target is decided at this close
        orders[:, -1] = False  # an order decided on the last bar never executes
        if int(orders.sum(axis=1).max()) * _SPARSE_RATIO <= t_len:
            return _simulate_sparse(
                panel,
                weights,
                orders,
                initial_cash,
                costs_bps,
                slippage_bps,
                sell_tax_bps,
                keep_weights,
            )
    return _simulate_dense(
        panel, weights, initial_cash, costs_bps, slippage_bps, sell_tax_bps, keep_weights
    )


#: the order-driven path runs when no set orders on more than ``1 / _SPARSE_RATIO`` of the bars
_SPARSE_RATIO = 3


def _trade(
    panel: Panel,
    t: Any,
    pending: Any,
    held: Any,
    cash: Any,
    commission: float,
    slippage: float,
    tax: float,
) -> tuple[Any, Any]:
    """Fill ``pending`` shares at the open of bar ``t`` (``t`` may differ per parameter set).

    Updates ``held`` and ``cash`` in place; returns ``(traded_notional, delta)``."""
    delta = np.where(np.isnan(pending), 0.0, pending - held)
    price = panel.open[t] * (1.0 + slippage * np.sign(delta))
    if slippage and panel.high is not None:
        price = np.minimum(np.maximum(price, panel.low[t]), panel.high[t])
    notional = delta * price
    traded = np.abs(notional)
    total = traded.sum(axis=1)
    fees = commission * total
    if tax:
        fees += tax * np.where(delta < 0, traded, 0.0).sum(axis=1)
    cash -= notional.sum(axis=1) + fees
    held += delta
    return total, delta


def _simulate_dense(
    panel: Panel,
    weights: Any,
    initial_cash: float,
    costs_bps: float,
    slippage_bps: float,
    sell_tax_bps: float,
    keep_weights: bool,
) -> tuple[Any, Any, Any | None]:
    """One numpy step per bar over the parameter and symbol axes."""
    close = panel.close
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
            total, _ = _trade(panel, t, pending, held, cash, commission, slippage, tax)
            turnover[:, t] = total / equity[:, t - 1]
        marked = held * close[t]
        equity[:, t] = cash + marked.sum(axis=1)
        if keep_weights:
            with np.errstate(divide="ignore", invalid="ignore"):
                kept[:, t] = marked / equity[:, t, None]  # type: ignore[index]
        row = weights[:, t]
        pending = row * equity[:, t, None] / close[t]
    return equity, turnover, kept


def _simulate_sparse(
    panel: Panel,
    weights: Any,
    orders: Any,
    initial_cash: float,
    costs_bps: float,
    slippage_bps: float,
    sell_tax_bps: float,
    keep_weights: bool,
) -> tuple[Any, Any, Any | None]:
    """Same model as :func:`_simulate_dense`, stepping over order events instead of bars.

    Shares and cash only change at the open after an order bar, so each set's ``k``-th order is
    executed for all sets at once (sets with fewer orders idle), the post-trade state is
    recorded, and the equity of every bar follows from the state in force at that bar."""
    close = panel.close
    p_count, t_len, n = weights.shape
    commission, slippage, tax = costs_bps / 1e4, slippage_bps / 1e4, sell_tax_bps / 1e4
    rank = np.cumsum(orders, axis=1) - 1
    rows, bars = np.nonzero(orders)
    steps = int(orders.sum(axis=1).max())
    when = np.full((p_count, steps), -1, dtype=np.intp)  # bar of each set's k-th order
    when[rows, rank[rows, bars]] = bars
    sets = np.arange(p_count)
    cash = np.full(p_count, float(initial_cash))
    held = np.zeros((p_count, n))
    cash_after = np.empty((p_count, steps + 1))
    held_after = np.empty((p_count, steps + 1, n))
    cash_after[:, 0], held_after[:, 0] = cash, held
    turnover = np.zeros((p_count, t_len))
    for k in range(steps):
        t0 = when[:, k]
        live = t0 >= 0
        at = np.where(live, t0, 0)
        equity = cash + (held * close[at]).sum(axis=1)
        pending = weights[sets, at] * equity[:, None] / close[at]
        pending[~live] = np.nan
        total, _ = _trade(panel, at + 1, pending, held, cash, commission, slippage, tax)
        turnover[sets[live], t0[live] + 1] = total[live] / equity[live]
        cash_after[:, k + 1], held_after[:, k + 1] = cash, held
    executed = np.zeros((p_count, t_len), dtype=np.intp)
    executed[rows, bars + 1] = 1  # orders sit on bars < T - 1, so ``bars + 1`` is in range
    state = np.cumsum(executed, axis=1)  # number of fills so far, per set and bar
    equity = np.empty((p_count, t_len))
    kept = np.empty((p_count, t_len, n)) if keep_weights else None
    block = max(1, _BLOCK_ELEMENTS // (t_len * n))
    for lo in range(0, p_count, block):
        part = slice(lo, lo + block)
        index = state[part]
        shares = held_after[part][np.arange(index.shape[0])[:, None], index]  # (b, T, N)
        marked = shares * close
        equity[part] = np.take_along_axis(cash_after[part], index, axis=1) + marked.sum(axis=2)
        if kept is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                kept[part] = marked / equity[part, :, None]
    return equity, turnover, kept


_BLOCK_ELEMENTS = 4_000_000  # elements of one gathered (sets, T, N) share block


def backtest(
    prices: Any,
    weights: Any,
    *,
    initial_cash: float = 1_000_000.0,
    costs_bps: float = 0.0,
    slippage_bps: float = 0.0,
    sell_tax_bps: float = 0.0,
    periods_per_year: int | None = None,
    stops: StopSpec | None = None,
    cash_flows: Any = None,
    tradable: Any = None,
) -> FastResult:
    """Backtest target weights ``(T, N)`` decided at each close, executed at the next open.

    ``prices`` is a :class:`~vietquant.fast.panel.Panel`, :class:`~vietquant.data.bars.MarketData`
    or a mapping with ``open``/``close`` arrays.  See the module docstring for the model.

    ``stops`` (a :class:`~vietquant.fast.stops.StopSpec`), ``cash_flows`` (deposits credited at
    each close, ``(T,)``; the returns and statistics are then time-weighted) and ``tradable``
    (a boolean mask, or a ``(can_buy, can_sell)`` pair, of bars on which orders may fill) switch
    to the order-driven core of :mod:`vietquant.fast.portfolio`, which agrees with this engine
    to rounding error when none of them bites.  A stop-out leaves the position flat until the
    next non-``NaN`` weight row; ``FastResult.trades`` then holds the trade records.

    ``periods_per_year`` annualises the statistics; ``None`` infers it from the panel's
    timestamps (:meth:`~vietquant.fast.panel.Panel.periods_per_year`: 52 for weekly bars, 252
    for daily bars or a panel without timestamps).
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
    periods_per_year = analytics.warn_annualization(panel._annualization(periods_per_year))
    w = check_weights(weights, panel.shape)
    if stops is not None or cash_flows is not None or tradable is not None:
        from vietquant.fast.portfolio import run_weights

        result = run_weights(
            panel,
            w,
            initial_cash=initial_cash,
            costs_bps=costs_bps,
            slippage_bps=slippage_bps,
            sell_tax_bps=sell_tax_bps,
            periods_per_year=periods_per_year,
            stops=stops,
            cash_flows=cash_flows,
            tradable=tradable,
        )
        return result.fast(0)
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
