"""Backtest summaries and the ``kind = "backtest"`` dashboard payload."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from vietquant import analytics as va
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.execution import NoSlippage
from vietquant.backtest.result import BacktestResult
from vietquant.core.domain import Fill, Instrument, to_ms
from vietquant.core.payload import SIMULATION_WARNING, metric
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData
from vietquant.research.diagnostics import cash_interest_earned, diagnose
from vietquant.viz import insights


def _floats(values: Sequence[Decimal]) -> list[float]:
    return [float(value) for value in values]


def _equity_curve(result: BacktestResult) -> list[float]:
    """Equity as floats.  With external cash flows it is the time-weighted chain
    ``e[i] = e[i-1] * (1 + twr_return[i])``, so deposits and withdrawals are never performance."""
    equity = _floats(result.equity)
    if not any(result.flows):
        return equity
    chained = [equity[0]]
    for r in result.returns():
        chained.append(chained[-1] * (1.0 + r))
    return chained


def summarize(
    result: BacktestResult,
    instruments: Mapping[str, Instrument],
    *,
    periods_per_year: int | va.Annualization | None = None,
    risk_free: float | Sequence[float] = 0.0,
    config: BacktestConfig | None = None,
) -> dict[str, Any]:
    """Performance, statistical-significance and trading statistics for one run.

    ``periods_per_year`` is an explicit count, an :class:`~vietquant.analytics.Annualization`
    the caller resolved, or ``None`` to infer it from the run's timestamps
    (:func:`vietquant.analytics.resolve_periods_per_year`: 12 monthly, 52 weekly, the bars
    present in a day times the sessions a year intraday, 252 daily; a result does not say
    whether its bars are real, so daily bars on every day of the week get 252 and a warning,
    where :func:`vietquant.lab.run_backtest_config` knows the source and gives real ones 365).
    ``significance`` reports the value used and ``periods_per_year_inferred``; the
    resolution's warning joins ``warnings``.
    ``risk_free`` is an annual rate (a number) or one simple risk-free return per return period
    (a sequence, for a time-varying rate); it feeds Sharpe, Sortino, alpha and Sharpe inference.
    Pass the actual run's ``config`` to disclose omitted venue, margin and slippage models."""
    clock = (
        periods_per_year
        if isinstance(periods_per_year, va.Annualization)
        else va.resolve_periods_per_year(result.timestamps, periods_per_year)
    )
    periods_per_year = clock.periods_per_year
    equity = _equity_curve(result)
    benchmark = None if result.benchmark_equity is None else _floats(result.benchmark_equity)
    performance = va.performance_summary(
        list(result.timestamps),
        equity,
        benchmark,
        periods_per_year=periods_per_year,
        risk_free=risk_free,
    )
    returns = va._excess_over(va.simple_returns(equity), risk_free, periods_per_year)
    significance: dict[str, Any] = {
        "probabilistic_sharpe": None,
        "sharpe_ci": None,
        "periods_per_year": periods_per_year,
        "periods_per_year_inferred": clock.inferred,
        "return_basis": va._sharpe_basis(risk_free),
        "risk_free": risk_free if isinstance(risk_free, int | float) else None,
    }
    sr = va.sharpe_ratio(returns, periods_per_year=1) if len(returns) > 3 else None
    if sr is not None:
        significance["probabilistic_sharpe"] = va.psr(returns)
        significance["sharpe_ci"] = va.bootstrap_sharpe_interval(
            returns, n_boot=500, seed=0, block=5, periods_per_year=periods_per_year
        )
    fills = [_fill_dict(fill, instruments[fill.symbol]) for fill in result.fills]
    trading = dict(va.trade_statistics(va.round_trips(fills, result.event_rows(instruments))))
    trading["fees"] = sum(fill["fee"] for fill in fills)
    trading["turnover"] = va.turnover(
        fills, _floats(result.equity) if any(result.flows) else equity
    )
    warnings = [SIMULATION_WARNING, *result.warnings]
    if clock.warning is not None:
        warnings.append(clock.warning)
    if isinstance(risk_free, int | float) and risk_free == 0 and cash_interest_earned(result):
        warnings.append(
            "Idle cash earned interest (financing.cash_apr) but no risk-free rate is set, so "
            "Sharpe, Sortino and the probabilistic Sharpe count that interest as excess return. "
            "Set analysis.risk_free to the cash rate."
        )
    diagnostics = diagnose(
        result, instruments, risk_free=risk_free, periods_per_year=periods_per_year
    )
    if any(f["id"] == "costs_not_modelled" for f in diagnostics["findings"]):
        warnings.append(
            "No transaction fees were charged. Stress fees and slippage before comparing returns."
        )
    if config is not None:
        if len(instruments) > 1 and config.universe is None:
            warnings.append(
                "No dated universe supplied. Check membership and delistings for survivorship bias."
            )
        missing = sum(symbol not in config.markets for symbol in instruments)
        if missing:
            warnings.append(
                f"No venue rules for {missing} instrument(s). "
                "Price bands, trading sessions and share settlement are not enforced for them."
            )
        if fills and isinstance(config.slippage, NoSlippage) and not config.auction_bps:
            warnings.append("No slippage model. Fill prices do not include a slippage adjustment.")
        if config.margin is None and config.max_leverage > 1:
            warnings.append("A leverage cap is not a maintenance margin or liquidation model.")
    stamps = list(result.timestamps)
    out: dict[str, Any] = {
        "strategy": {"name": result.strategy_name, "params": result.strategy_params},
        "performance": performance,
        "significance": significance,
        "trading": trading,
        "drawdowns": insights.worst_drawdowns(stamps, equity),
        "annual_returns": insights.annual_returns(stamps, equity, benchmark),
        "fills": len(fills),
        "orders": len(result.orders),
        "warnings": warnings,
        "diagnostics": diagnostics,
    }
    if result.zero_volume_refused or result.volume_unknown:
        out["zero_volume"] = {
            "refused": dict(result.zero_volume_refused),
            "volume_unknown": list(result.volume_unknown),
        }
    return out


def _fill_dict(fill: Fill, instrument: Instrument) -> dict[str, Any]:
    return {
        "ts_ns": fill.ts_ns,
        "symbol": fill.symbol,
        "side": fill.side.value,
        "quantity": float(fill.quantity),
        "price": float(fill.price),
        "fee": float(fill.fee),
        "multiplier": float(instrument.multiplier),
    }


_PERFORMANCE_METRICS = (
    ("total_return", "Total return", "pct"),
    ("cagr", "CAGR", "pct"),
    ("volatility", "Volatility", "pct"),
    ("sharpe", "Sharpe", "ratio"),
    ("sortino", "Sortino", "ratio"),
    ("calmar", "Calmar", "ratio"),
    ("max_drawdown", "Max drawdown", "pct"),
    ("max_drawdown_duration", "Max DD length", "periods"),
    ("var_95", "VaR 95%", "pct"),
    ("cvar_95", "CVaR 95%", "pct"),
    ("hit_rate", "Hit rate", "pct"),
    ("beta", "Beta", "ratio"),
    ("alpha", "Alpha (ann.)", "pct"),
    ("information_ratio", "Information ratio", "ratio"),
)


_ALLOCATION_TOP = 8


def _clean(values: Sequence[float | None]) -> list[float | None]:
    return [None if v is None or not math.isfinite(v) else v for v in values]


def backtest_payload(
    result: BacktestResult,
    loaded: LoadedData,
    summary: Mapping[str, Any],
    analysis: Mapping[str, Any],
    *,
    title: str,
    sweep: Mapping[str, Any] | None = None,
    risk_free: float | Sequence[float] | None = None,
) -> dict[str, Any]:
    """Map a backtest onto the ``kind = "backtest"`` dashboard schema."""
    ts = [to_ms(t) for t in result.timestamps]
    equity = _equity_curve(result)
    returns = va.simple_returns(equity)
    window = analysis["rolling_window"]
    ppy = summary["significance"]["periods_per_year"]
    performance = summary["performance"]
    metrics = [
        metric(key, label, performance.get(key), fmt)
        for key, label, fmt in _PERFORMANCE_METRICS
        if key in performance
    ]
    significance = summary["significance"]
    metrics.append(metric("psr", "Prob. Sharpe > 0", significance["probabilistic_sharpe"], "pct"))
    trading = summary["trading"]
    metrics.append(metric("trades", "Round trips", trading.get("trades"), "int"))
    metrics.append(metric("profit_factor", "Profit factor", trading.get("profit_factor"), "ratio"))
    metrics.append(metric("turnover", "Turnover", trading.get("turnover"), "ratio"))
    metrics.append(metric("win_rate", "Win rate", trading.get("win_rate"), "pct"))
    metrics.append(metric("fees", "Fees paid", trading.get("fees"), "money"))
    if sweep is not None:
        metrics.append(metric("dsr", "Sweep winner DSR", sweep.get("deflated_sharpe"), "pct"))

    if risk_free is None:
        risk_free = analysis.get("risk_free", 0.0)
    if isinstance(risk_free, Mapping) or risk_free is None:
        raise ValueError("pass the resolved risk_free series to build the dashboard")
    excess = va._excess_over(returns, risk_free, ppy)
    rolling_sharpe = [None, *va.rolling_sharpe(excess, window, periods_per_year=ppy)]
    rolling_vol = [None, *va.rolling_volatility(returns, window, periods_per_year=ppy)]
    symbols = list(loaded.data.symbols)
    prices = {}
    for symbol in symbols:
        stamps, _ = loaded.data.series(symbol, "close")
        bars = [loaded.data.bar(symbol, t) for t in stamps]
        prices[symbol] = {
            "t": [to_ms(t) for t in stamps],
            "o": [float(b.open) for b in bars],
            "h": [float(b.high) for b in bars],
            "l": [float(b.low) for b in bars],
            "c": [float(b.close) for b in bars],
            "v": [float(b.volume) for b in bars],
        }
    closes = {symbol: prices[symbol]["c"] for symbol in symbols}
    # Pairwise-complete on timestamps: each pair uses the returns both symbols have in
    # common, so symbols with different listing dates or halts do not break the matrix.
    corr_symbols, corr = _pairwise_correlation(
        {
            symbol: dict(zip(prices[symbol]["t"][1:], va.simple_returns(values), strict=True))
            for symbol, values in closes.items()
            if len(values) > 2
        }
    )
    payload: dict[str, Any] = {
        "kind": "backtest",
        "title": title,
        "return_basis": va._sharpe_basis(risk_free),
        "periods_per_year": ppy,
        "subtitle": (
            f"{result.strategy_name} · {len(symbols)} instruments · {loaded.source} · "
            f"{len(ts)} periods"
        ),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": list(summary["warnings"]),
        "metrics": metrics,
        "series": {
            "t": ts,
            "equity": equity,
            "benchmark": None
            if result.benchmark_equity is None
            else _floats(result.benchmark_equity),
            "drawdown": va.drawdown_series(equity),
            "rolling_sharpe": _clean(rolling_sharpe),
            "rolling_vol": _clean(rolling_vol),
            "gross_exposure": _floats(result.gross_exposure),
            "net_exposure": _floats(result.net_exposure),
        },
        "returns": returns,
        "monthly_returns": va.monthly_returns(list(result.timestamps), equity),
        "prices": prices,
        "fills": [
            {
                "t": to_ms(fill.ts_ns),
                "symbol": fill.symbol,
                "side": fill.side.value,
                "qty": float(fill.quantity),
                "price": float(fill.price),
                "fee": float(fill.fee),
            }
            for fill in result.fills
        ],
        "weights": {
            "t": ts,
            "symbols": symbols,
            "values": [[weights.get(s, 0.0) for s in symbols] for weights in result.weights],
        },
        "correlation": {"symbols": list(corr_symbols), "matrix": corr},
        "factor": None,
        "sweep": None,
    }
    fill_rows = [_fill_dict(fill, loaded.instruments[fill.symbol]) for fill in result.fills]
    last_prices = {symbol: values[-1] for symbol, values in closes.items() if values}
    payload["drawdowns"] = (
        summary["drawdowns"]
        if "drawdowns" in summary
        else insights.worst_drawdowns(list(result.timestamps), equity)
    )
    payload["annual_returns"] = (
        summary["annual_returns"]
        if "annual_returns" in summary
        else insights.annual_returns(
            list(result.timestamps), equity, payload["series"]["benchmark"]
        )
    )
    payload["allocation"] = insights.allocation(
        ts, symbols, payload["weights"]["values"], top=_ALLOCATION_TOP
    )
    events = result.event_rows(loaded.instruments)
    payload["contribution"] = insights.symbol_contribution(fill_rows, last_prices, events)
    payload["trades"] = insights.trade_table(fill_rows, events=events)
    payload["qq"] = insights.qq_points(returns)
    series_out = payload["series"]
    series_out["turnover"], series_out["cum_fees"] = insights.cost_series(
        list(result.timestamps), equity, fill_rows
    )
    benchmark_equity = series_out["benchmark"]
    if benchmark_equity is not None and len(returns) >= window >= 2:
        bench_returns = va.simple_returns(benchmark_equity)
        beta, corr_to_bench = insights.rolling_beta_correlation(returns, bench_returns, window)
        series_out["rolling_beta"] = _clean(beta)
        series_out["rolling_corr"] = _clean(corr_to_bench)
    if analysis["factor"] is not None:
        payload["factor"] = momentum_factor_panel(loaded.data, **analysis["factor"])
    if sweep is not None:
        payload["sweep"] = {
            key: sweep[key]
            for key in ("x_param", "y_param", "x_values", "y_values", "metric", "matrix")
        }
    return payload


def momentum_factor_panel(data: MarketData, *, lookback: int, skip: int, horizon: int) -> dict:
    """Cross-sectional momentum: return from ``t-lookback`` to ``t-skip`` (both ≤ ``t``),
    ranked against the forward ``horizon`` return; reports rank IC and quantile means."""
    if not 0 <= skip < lookback:
        raise ValueError("momentum factor requires 0 <= skip < lookback")
    series = {}
    for symbol in data.symbols:
        stamps, closes = data.series(symbol, "close")
        series[symbol] = (stamps, [float(c) for c in closes])
    factor: dict[int, dict[str, float]] = {}
    for symbol, (stamps, closes) in series.items():
        for index in range(lookback, len(closes)):
            end = closes[index - skip]
            start = closes[index - lookback]
            factor.setdefault(stamps[index], {})[symbol] = end / start - 1.0
    forward = va.forward_returns(series, horizon)
    ic = va.information_coefficients(factor, forward)
    quantiles = 5 if len(data.symbols) >= 5 else max(2, len(data.symbols))
    means = va.quantile_returns(factor, forward, quantiles=quantiles)
    decay_horizons: list[int] = []
    decay_ic: list[float] = []
    longest = max((len(closes) for _, closes in series.values()), default=0)
    for h in sorted({1, 2, 5, 10, 21, 42, 63, horizon}):
        if h >= longest:
            continue
        values = [v for _, v in va.information_coefficients(factor, va.forward_returns(series, h))]
        if values:
            decay_horizons.append(h)
            decay_ic.append(statistics.fmean(values))
    return {
        "name": f"Momentum {lookback}-{skip} → {horizon}d forward",
        "ic": {"t": [to_ms(t) for t, _ in ic], "value": [value for _, value in ic]},
        "quantiles": {"labels": [f"Q{i + 1}" for i in range(len(means))], "mean_return": means},
        "decay": {"horizons": decay_horizons, "ic": decay_ic},
    }


def _pairwise_correlation(
    returns: Mapping[str, Mapping[int, float]],
) -> tuple[list[str], list[list[float | None]]]:
    names = list(returns)
    matrix: list[list[float | None]] = [[None] * len(names) for _ in names]
    for i, a in enumerate(names):
        for j in range(i, len(names)):
            common = sorted(returns[a].keys() & returns[names[j]].keys())
            value: float | None = None
            if len(common) >= 3:
                try:
                    value = statistics.correlation(
                        [returns[a][t] for t in common], [returns[names[j]][t] for t in common]
                    )
                except statistics.StatisticsError:
                    value = None
            matrix[i][j] = matrix[j][i] = value
    return names, matrix
