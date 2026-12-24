"""Trade model, performance and inference statistics, regimes and Vietnam rule checks."""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from vietquant.analytics import (
    bootstrap_sharpe_interval,
    dsr,
    infer_periods_per_year,
    kurtosis,
    max_drawdown,
    min_track_record_length,
    psr,
    sharpe_ratio,
    skewness,
    sortino_ratio,
)
from vietquant.core.domain import NS_PER_DAY
from vietquant.markets.base import FeeSchedule, MarketRules
from vietquant.markets.vn import hnx, hose, price_limits, upcom
from vietquant.studio.panel import MarketDataset
from vietquant.tables import Table

CHART_STEMS = ("equity", "drawdown", "sharpe_year", "cost", "card")
COST_MULTIPLES = (1, 2, 3)
BOOT_DRAWS = 1000
CONFIDENCE = 0.95
_EPOCH = date(1970, 1, 1)
_TOL = 1e-6
_DAILY_PPY = 252
_HARD_RULES = ("odd_lot", "outside_band", "outside_range", "early_exit", "short_sale")
_RULES = (*_HARD_RULES, "limit_fill")


@dataclass(frozen=True)
class _Trade:
    row: int
    symbol: str
    entry: date
    exit: date
    sign: int
    quantity: float
    p_in: float
    p_out: float
    fees: float | None


def _trade_list(table: Table) -> list[_Trade]:
    return [
        _Trade(
            i + 1,
            str(r["symbol"]),
            r["entry_date"],  # type: ignore[arg-type]
            r["exit_date"],  # type: ignore[arg-type]
            1 if r["side"] == "long" else -1,
            float(r["quantity"]),  # type: ignore[arg-type]
            float(r["entry_price"]),  # type: ignore[arg-type]
            float(r["exit_price"]),  # type: ignore[arg-type]
            None if r["fees"] is None else float(r["fees"]),  # type: ignore[arg-type]
        )
        for i, r in enumerate(table.rows())
    ]


def _cost_legs(trade: _Trade, fees: FeeSchedule, mult: float) -> tuple[float, float]:
    """Entry and exit costs as fractions of the entry notional, scaled by ``mult``."""
    comm = float(fees.commission_bps) / 1e4
    tax = float(fees.sell_tax_bps) / 1e4
    ratio = trade.p_out / trade.p_in
    if trade.sign > 0:  # buy then sell
        c_in, c_out = comm, (comm + tax) * ratio
    else:  # sell then buy back
        c_in, c_out = comm + tax, comm * ratio
    if trade.fees is None:
        return c_in * mult, c_out * mult
    given = trade.fees / (trade.quantity * trade.p_in)
    base = c_in + c_out
    if base <= 0:
        return given * mult / 2, given * mult / 2
    scale = given / base
    return c_in * scale * mult, c_out * scale * mult


def _gross(trade: _Trade) -> float:
    return trade.sign * (trade.p_out / trade.p_in - 1.0)


def _net(trade: _Trade, fees: FeeSchedule, mult: float) -> float:
    return _gross(trade) - sum(_cost_legs(trade, fees, mult))


@dataclass
class _Market:
    """Panel lookups used by the daily series and the rule checks."""

    dates: list[date]
    rows: dict[tuple[str, date], dict[str, Any]]
    venue: dict[str, str]

    @classmethod
    def build(cls, dataset: MarketDataset) -> _Market:
        rows: dict[tuple[str, date], dict[str, Any]] = {}
        last_close: dict[str, float] = {}
        venue: dict[str, str] = {}
        for row in dataset.panel.rows():
            symbol, day = str(row["symbol"]), row["date"]
            ref = row["ref"] if row["ref"] is not None else last_close.get(symbol)
            last_close[symbol] = float(row["close"])  # type: ignore[arg-type]
            venue[symbol] = str(row["venue"])
            rows[(symbol, day)] = {**row, "ref_eff": ref}  # type: ignore[index]
        return cls(dataset.dates(), rows, venue)


def _daily_series(
    trades: Sequence[_Trade], market: _Market, fees: FeeSchedule, mult: float
) -> tuple[list[date], list[float]]:
    """Equal-weight daily return of the open positions (cash earns zero)."""
    dates = market.dates
    spans = []
    for t in trades:
        lo = bisect.bisect_left(dates, t.entry)
        hi = bisect.bisect_right(dates, t.exit) - 1
        if lo <= hi and lo < len(dates):
            spans.append((t, lo, hi))
    if not spans:
        return [], []
    first = min(lo for _, lo, _ in spans)
    last = max(hi for _, _, hi in spans)
    total = [0.0] * (last - first + 1)
    count = [0] * (last - first + 1)
    for t, lo, hi in spans:
        c_in, c_out = _cost_legs(t, fees, mult)
        for k in range(lo, hi + 1):
            day = dates[k]
            row = market.rows.get((t.symbol, day))
            if day == t.entry and day == t.exit:
                ret = t.sign * (t.p_out / t.p_in - 1.0)
            elif day == t.entry:
                ret = t.sign * (row["close"] / t.p_in - 1.0) if row else 0.0
            elif day == t.exit:
                ret = t.sign * (t.p_out / row["ref_eff"] - 1.0) if row and row["ref_eff"] else 0.0
            else:
                ret = (
                    t.sign * (row["close"] / row["ref_eff"] - 1.0)
                    if row and row["ref_eff"]
                    else 0.0
                )
            if day == t.entry:
                ret -= c_in
            if day == t.exit:
                ret -= c_out
            total[k - first] += ret
            count[k - first] += 1
    returns = [s / c if c else 0.0 for s, c in zip(total, count, strict=True)]
    return dates[first : last + 1], returns


def _trade_series(
    trades: Sequence[_Trade], fees: FeeSchedule, mult: float
) -> tuple[list[date], list[float]]:
    ordered = sorted(trades, key=lambda t: (t.exit, t.row))
    return [t.exit for t in ordered], [_net(t, fees, mult) for t in ordered]


# --------------------------------------------------------------------------- statistics


def _infer_ppy(days: Sequence[date]) -> float:
    epoch = date(1970, 1, 1).toordinal()
    return float(infer_periods_per_year([(d.toordinal() - epoch) * NS_PER_DAY for d in days]))


def _longest_underwater(equity: Sequence[float]) -> int:
    longest = run = 0
    peak = equity[0]
    for value in equity:
        if value >= peak:
            peak, run = value, 0
        else:
            run += 1
            longest = max(longest, run)
    return longest


def _performance(returns: Sequence[float], ppy: float) -> dict[str, float | int | None]:
    n = len(returns)
    equity = [1.0]
    for r in returns:
        equity.append(equity[-1] * (1.0 + r))
    total = equity[-1] - 1.0
    years = n / ppy
    cagr = equity[-1] ** (1.0 / years) - 1.0 if equity[-1] > 0 and years > 0 else None
    sr_obs = sharpe_ratio(returns, 1)
    so_obs = sortino_ratio(returns, 1)
    sd = statistics.stdev(returns) if n > 1 else None
    depth = max_drawdown(equity)[0] if equity[0] > 0 else None
    skew = skewness(returns)
    kurt = kurtosis(returns)
    scale = math.sqrt(ppy)
    calmar = cagr / abs(depth) if cagr is not None and depth else None
    return {
        "total_return": total,
        "ann_return": cagr,
        "ann_vol": None if sd is None else sd * scale,
        "sharpe": None if sr_obs is None else sr_obs * scale,
        "sortino": None if so_obs is None else so_obs * scale,
        "max_dd": depth,
        "max_dd_obs": _longest_underwater(equity),
        "calmar": calmar,
        "skew": skew,
        "kurtosis": kurt,
    }


def _sharpe(returns: Sequence[float], ppy: float) -> float | None:
    value = sharpe_ratio(returns, 1)
    return None if value is None else value * math.sqrt(ppy)


def _inference(
    returns: Sequence[float],
    ppy: float,
    n_trials: int,
    block: int,
    seed: int,
    sr_variance: float | None,
) -> dict[str, float | int | None]:
    n = len(returns)
    sr = sharpe_ratio(returns, 1)
    skew, kurt = skewness(returns), kurtosis(returns)
    out: dict[str, float | int | None] = {
        "psr": None,
        "dsr": None,
        "boot_lo": None,
        "boot_hi": None,
        "min_trl_obs": None,
        "min_trl_years": None,
    }
    scale = math.sqrt(ppy)
    interval = bootstrap_sharpe_interval(
        returns,
        n_boot=BOOT_DRAWS,
        seed=seed,
        alpha=1.0 - CONFIDENCE,
        block=block,
        periods_per_year=1,
    )
    if interval is not None:
        out["boot_lo"], out["boot_hi"] = interval[0] * scale, interval[1] * scale
    if sr is None or skew is None or kurt is None:
        return out
    out["psr"] = psr(returns)
    # Without the real cross-trial dispersion, this series' own Sharpe sampling variance stands in.
    variance = sr_variance
    if variance is None:
        own = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
        variance = own / (n - 1) if own > 0 and n > 1 else None
    if variance is not None:
        out["dsr"] = dsr(returns, n_trials, variance)
    needed = min_track_record_length(sr, 0.0, skew, kurt, CONFIDENCE)
    if needed is not None:
        out["min_trl_obs"] = needed
        out["min_trl_years"] = needed / ppy
    return out


def _by_year(
    days: Sequence[date], returns: Sequence[float], ppy: float, min_obs: int
) -> list[dict[str, Any]]:
    groups: dict[int, list[float]] = {}
    for day, r in zip(days, returns, strict=True):
        groups.setdefault(day.year, []).append(r)
    rows = []
    for year in sorted(groups):
        values = groups[year]
        if len(values) < min_obs:
            continue
        rows.append(
            {
                "year": year,
                "obs": len(values),
                "sharpe": _sharpe(values, ppy),
                "total_return": math.prod(1.0 + r for r in values) - 1.0,
            }
        )
    return rows


# --------------------------------------------------------------------------- regimes


def _index_closes(dataset: MarketDataset) -> tuple[str, list[tuple[date, float]]]:
    names = sorted(set(dataset.indices["index"]))  # type: ignore[type-var]
    if not names:
        raise ValueError("dataset has no index rows")
    name = "VNINDEX" if "VNINDEX" in names else str(names[0])
    series = sorted(
        (d, float(c))  # type: ignore[arg-type]
        for d, i, c in zip(
            dataset.indices["date"], dataset.indices["index"], dataset.indices["close"], strict=True
        )
        if i == name and c is not None
    )
    return name, series


def _is_daily(days: Sequence[date]) -> bool:
    """Whether a return series is daily: its median gap is under three days (holes in it and
    weekends do not change that, as a count of dates per year would)."""
    return statistics.median((b - a).days for a, b in zip(days, days[1:], strict=False)) < 3


def _index_returns(series: Sequence[tuple[date, float]], days: Sequence[date]) -> dict[date, float]:
    """The index change over each period of a return series dated ``days``.

    A daily series (:func:`_is_daily`) is met date by date: each index session's change from the
    session before it, and no change on a date the index does not list, so the next change holds
    it whole.  Otherwise a period runs from the index close on or before the previous date to the
    close on or before its own, so weekly or monthly returns meet a weekly or monthly benchmark;
    the first date, and a date after a gap over 1.5 times the median one in calendar days, span
    an unknown number of the series' periods and get no benchmark.  Neither do dates outside the
    index history.
    """
    sessions = [d for d, _ in series]
    closes = [c for _, c in series]
    at = [bisect.bisect_right(sessions, d) - 1 for d in days]
    if _is_daily(days):
        return {
            d: closes[i] / closes[i - 1] - 1.0 if sessions[i] == d else 0.0
            for d, i in zip(days, at, strict=True)
            if i >= 0 and sessions[0] < d <= sessions[-1]
        }
    gaps = [(b - a).days for a, b in zip(days, days[1:], strict=False)]
    longest = 1.5 * statistics.median(gaps)
    return {
        days[k]: closes[at[k]] / closes[at[k - 1]] - 1.0
        for k in range(1, len(days))
        if at[k - 1] >= 0 and days[k] <= sessions[-1] and gaps[k - 1] <= longest
    }


def _regime_labels(series: Sequence[tuple[date, float]], seed: int) -> dict[date, str]:
    """Calm/turbulent label of each index date from a two-state jump model.

    The two states are fitted on the whole index history (no ``train_end``); only the assignment
    is online, so each date's label uses prices up to its close given those states.  The split
    describes the past and could not have been traded.
    """
    from vietquant.core.domain import NS_PER_DAY, Bar
    from vietquant.data.bars import MarketData
    from vietquant.regimes.jump import jump_regimes

    bars = []
    for day, close in series:
        price = Decimal(str(close))
        bars.append(Bar("INDEX", (day - _EPOCH).days * NS_PER_DAY, price, price, price, price))
    result = jump_regimes(MarketData.from_bars(bars), "INDEX", n_states=2, online=True, seed=seed)
    names = ("calm", "turbulent")
    return {
        ts.date(): names[int(state)]
        for ts, state in zip(result.table["ts"], result.table["state"], strict=True)  # type: ignore[attr-defined]
    }


def _lagged(labels: Mapping[date, str], days: Sequence[date]) -> list[str | None]:
    """Label of the previous index close for each date (the date's own move is not used)."""
    keys = sorted(labels)
    out: list[str | None] = []
    for day in days:
        k = bisect.bisect_left(keys, day) - 1
        out.append(labels[keys[k]] if k >= 0 else None)
    return out


# --------------------------------------------------------------------------- rule checks


def _rules_by_venue() -> dict[str, MarketRules]:
    return {"HOSE": hose(), "HNX": hnx(), "UPCOM": upcom()}


def _sessions_between(entry: date, exit_: date, market: _Market) -> int:
    return bisect.bisect_right(market.dates, exit_) - bisect.bisect_right(market.dates, entry)


def _rule_checks(
    trades: Sequence[_Trade], market: _Market
) -> tuple[dict[str, int], int, int, list[dict[str, Any]]]:
    """``(per-rule trade counts, trades flagged by a hard rule, unmatched trades, rows)``."""
    rules = _rules_by_venue()
    flagged: list[dict[str, Any]] = []

    def flag(t: _Trade, rule: str, detail: str) -> None:
        flagged.append(
            {
                "trade": t.row,
                "symbol": t.symbol,
                "entry_date": t.entry,
                "exit_date": t.exit,
                "rule": rule,
                "detail": detail,
            }
        )

    def limits(row: dict[str, Any]) -> tuple[float, float] | None:
        if row["ceiling"] is not None and row["floor"] is not None:
            return float(row["floor"]), float(row["ceiling"])
        if row["ref"] is None:
            return None
        floor, ceiling = price_limits(rules[row["venue"]], Decimal(str(row["ref"])))
        return float(floor), float(ceiling)

    unmatched = 0
    for t in trades:
        venue = market.venue.get(t.symbol)
        if venue in ("HOSE", "HNX"):
            lot = int(rules[venue].lot_size)
            if t.quantity % lot > _TOL and lot - t.quantity % lot > _TOL:
                flag(t, "odd_lot", f"quantity {t.quantity:g} is not a multiple of {lot} on {venue}")
        if t.sign < 0:
            flag(t, "short_sale", "short equity position (not allowed on the cash market)")
        else:
            gap = _sessions_between(t.entry, t.exit, market)
            if gap < 2:
                flag(t, "early_exit", f"exit {gap} session(s) after entry; shares settle at T+2")
        missing = False
        for leg, day, price in (("entry", t.entry, t.p_in), ("exit", t.exit, t.p_out)):
            row = market.rows.get((t.symbol, day))
            if row is None:
                missing = True
                continue
            band = limits(row)
            if band is not None:
                floor, ceiling = band
                if price < floor - _TOL or price > ceiling + _TOL:
                    flag(t, "outside_band", f"{leg} price {price:g} outside {floor:g}-{ceiling:g}")
                hard_side = ceiling if (leg == "entry") == (t.sign > 0) else floor
                if abs(price - hard_side) <= _TOL:
                    side = "ceiling" if hard_side == ceiling else "floor"
                    flag(
                        t,
                        "limit_fill",
                        f"{leg} fill at the {side} ({price:g}): queue, may not fill",
                    )
            if price < row["low"] - _TOL or price > row["high"] + _TOL:
                flag(t, "outside_range", f"{leg} price {price:g} outside day range")
        unmatched += missing
    counts = {rule: len({f["trade"] for f in flagged if f["rule"] == rule}) for rule in _RULES}
    hard = len({f["trade"] for f in flagged if f["rule"] in _HARD_RULES})
    return counts, hard, unmatched, flagged
