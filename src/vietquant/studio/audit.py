"""B2B strategy audit: a statistical review of a trade log or a return series.

A fund, a quant desk or a seller of retail strategies hands over executed or back-tested trades
(``symbol, entry_date, exit_date, side, quantity, entry_price, exit_price[, fees]``, prices in
VND) and/or a daily return series (``date, return[, benchmark]``, fractions).  :func:`audit`
returns a :class:`~vietquant.studio.facts.FactSheet` (kind ``"audit"``); :func:`audit_article`
writes a bilingual professional report from it, :func:`audit_charts` draws the evidence and
:func:`build_audit_report` packs a verified bundle.

What is measured
----------------
* Performance: total and annualised return, volatility, Sharpe, Sortino, maximum drawdown and
  its duration, Calmar, skewness and kurtosis.
* Trade statistics: count, hit rate, payoff ratio, profit factor, expectancy, holding sessions.
* Significance: probabilistic Sharpe ratio (PSR, against zero), deflated Sharpe ratio (DSR) for
  the declared ``n_trials``, stationary block-bootstrap Sharpe interval, minimum track record.
* Robustness: Sharpe by year, by market regime (online jump model on the index), cost
  sensitivity at 1x/2x/3x the fee schedule and the break-even cost multiple.
* Vietnam rule checks (needs ``dataset``): quantity multiple of the 100-share lot, price inside
  the day's floor-ceiling band and inside the day's low-high range, exit at least T+2 sessions
  after entry, fills on the hard side of a limit-locked price (buy at the ceiling, sell at the
  floor) flagged as possibly unfillable, short equity positions (not allowed on the cash market).

Return series used
------------------
1. ``returns`` given: used as is; the periods per year are inferred from the dates by
   :func:`vietquant.analytics.infer_periods_per_year` (monthly 12, weekly 52, daily 252, or 365
   when the dates include both Saturdays and Sundays, i.e. a 24/7 market; fewer than two
   dates fall back to 252).
2. Only ``trades`` plus ``dataset``: an equal-weight *daily* series.  Each open position gets
   weight ``1/N`` of the day; a day with no open position earns zero (cash).  Entry day return is
   ``close / entry_price - 1``, exit day ``exit_price / ref - 1``, other days ``close / ref - 1``
   (``ref`` is the exchange reference, already adjusted for ex-rights).  Fees are charged on the
   entry and exit days as a fraction of the position.
3. Only ``trades``: no daily series exists, so Sharpe-type statistics use per-trade net returns
   ordered by exit date, annualised by the observed trade frequency, and the equity curve
   compounds the trades sequentially.  The report says so.

Honest limits
-------------
* DSR needs the variance of Sharpe ratios across the trials, which a single log does not carry.
  Pass ``sr_variance`` (variance of the per-period Sharpe ratios of the tried variants) to use
  the real dispersion; without it the sampling variance of the reported Sharpe is used as an
  approximation and the report says so (fact ``dsr_basis``).  ``n_trials`` is the user's
  declaration: if it is understated, the DSR is overstated.
* Fees follow the venue schedule (commission per side, sale tax); a ``fees`` column in the
  trade log (VND, whole round trip) overrides it, scaled by the sensitivity multiple.  Minimum
  commissions, slippage and market impact are not modelled.
* The audit cannot verify that signals used only past information; the inputs are taken as given.
* The regime model is fitted on the whole index history of the dataset (labels are causal, the
  parameters are not).
"""

# ruff: noqa: E501  (bilingual report prose is kept on one line per sentence)
from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.analytics import (
    bootstrap_sharpe_interval,
    drawdown_series,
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
from vietquant.data.io import read_table
from vietquant.markets.base import FeeSchedule, MarketRules
from vietquant.markets.vn import EQUITY_FEES, hnx, hose, price_limits, upcom
from vietquant.studio.bundle import verify_bundle, write_bundle
from vietquant.studio.facts import FactSheet
from vietquant.studio.panel import MarketDataset
from vietquant.studio.textcheck import finalize_thread
from vietquant.studio.writer import Draft, article_markdown, render
from vietquant.tables import Table

TRADE_COLUMNS = (
    "symbol",
    "entry_date",
    "exit_date",
    "side",
    "quantity",
    "entry_price",
    "exit_price",
    "fees",
)
RETURN_COLUMNS = ("date", "return", "benchmark")
CHART_STEMS = ("equity", "drawdown", "sharpe_year", "cost", "card")
COST_MULTIPLES = (1, 2, 3)
BOOT_DRAWS = 1000
CONFIDENCE = 0.95
_EPOCH = date(1970, 1, 1)
_TOL = 1e-6
_DAILY_PPY = 252
_HARD_RULES = ("odd_lot", "outside_band", "outside_range", "early_exit", "short_sale")
_RULES = (*_HARD_RULES, "limit_fill")


# --------------------------------------------------------------------------- loading


def _source_table(source: Table | str | Path) -> Table:
    if isinstance(source, Table):
        return source
    if isinstance(source, (str, Path)):
        return read_table(source)
    raise TypeError(f"expected a Table or a CSV path, got {type(source).__name__}")


def _columns(table: Table, required: Sequence[str], optional: Sequence[str], what: str) -> dict:
    """Map canonical column name -> actual (case/space-insensitive) column name."""
    lookup = {str(c).strip().lower(): c for c in table.columns}
    missing = [c for c in required if c not in lookup]
    if missing:
        raise ValueError(
            f"{what}: missing column(s) {', '.join(missing)}; "
            f"found {', '.join(map(str, table.columns)) or 'none'}"
        )
    return {c: lookup[c] for c in (*required, *optional) if c in lookup}


def _parse_date(value: object, where: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = "" if value is None else str(value).strip()
    for pattern in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise ValueError(f"{where}: invalid date {value!r}; use YYYY-MM-DD or DD/MM/YYYY")


def _parse_float(value: object, where: str, *, percent: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{where}: invalid number {value!r}")
    try:
        if isinstance(value, str):
            text = value.strip().replace(",", "")
            if percent and text.endswith("%"):
                number = float(text[:-1]) / 100.0
            else:
                number = float(text)
        elif value is None:
            raise TypeError
        else:
            number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{where}: invalid number {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: number must be finite, got {value!r}")
    return number


def load_trades(path_or_table: Table | str | Path) -> Table:
    """Validated trade log as a table with :data:`TRADE_COLUMNS` (typed cells).

    Required columns ``symbol, entry_date, exit_date, side, quantity, entry_price, exit_price``;
    optional ``fees`` (VND, entry and exit together; empty cells are ``None``).  Dates are
    ``YYYY-MM-DD`` or ``DD/MM/YYYY``; ``side`` is ``long`` or ``short``; quantities and prices are
    positive; the exit is not before the entry.  Raises ``ValueError`` naming the row and column.
    """
    table = _source_table(path_or_table)
    cols = _columns(table, TRADE_COLUMNS[:-1], ("fees",), "trades")
    rows: list[dict[str, object]] = []
    for i in range(len(table)):
        where = f"trades row {i + 2}"

        def cell(name: str, i: int = i) -> object:
            return table[cols[name]][i]

        symbol = str(cell("symbol") or "").strip().upper()
        if not symbol:
            raise ValueError(f"{where}: symbol is empty")
        entry = _parse_date(cell("entry_date"), f"{where} entry_date")
        exit_ = _parse_date(cell("exit_date"), f"{where} exit_date")
        if exit_ < entry:
            raise ValueError(f"{where}: exit_date {exit_} is before entry_date {entry}")
        side = str(cell("side") or "").strip().lower()
        if side not in ("long", "short"):
            raise ValueError(f"{where}: side must be 'long' or 'short', got {cell('side')!r}")
        numbers = {}
        for name in ("quantity", "entry_price", "exit_price"):
            numbers[name] = _parse_float(cell(name), f"{where} {name}")
            if numbers[name] <= 0:
                raise ValueError(f"{where}: {name} must be positive, got {numbers[name]}")
        fees: float | None = None
        if "fees" in cols and cell("fees") not in (None, ""):
            fees = _parse_float(cell("fees"), f"{where} fees")
            if fees < 0:
                raise ValueError(f"{where}: fees must be non-negative, got {fees}")
        rows.append(
            {
                "symbol": symbol,
                "entry_date": entry,
                "exit_date": exit_,
                "side": side,
                "fees": fees,
                **numbers,
            }
        )
    if not rows:
        raise ValueError("trades: the table has no rows")
    return Table.from_rows(rows, TRADE_COLUMNS, name="trades")


def load_returns(path_or_table: Table | str | Path) -> Table:
    """Validated return series: columns ``date, return[, benchmark]`` sorted by date.

    Returns are fractions (``0.012`` or ``1.2%``).  Raises ``ValueError`` for a missing column,
    a bad cell, a duplicate date or fewer than two rows.
    """
    table = _source_table(path_or_table)
    cols = _columns(table, ("date", "return"), ("benchmark",), "returns")
    rows: list[dict[str, object]] = []
    for i in range(len(table)):
        where = f"returns row {i + 2}"
        row: dict[str, object] = {
            "date": _parse_date(table[cols["date"]][i], f"{where} date"),
            "return": _parse_float(table[cols["return"]][i], f"{where} return", percent=True),
        }
        if "benchmark" in cols:
            raw = table[cols["benchmark"]][i]
            row["benchmark"] = (
                None if raw in (None, "") else _parse_float(raw, f"{where} benchmark", percent=True)
            )
        rows.append(row)
    if len(rows) < 2:
        raise ValueError("returns: need at least 2 rows")
    rows.sort(key=lambda r: r["date"])  # type: ignore[arg-type,return-value]
    days = [r["date"] for r in rows]
    if len(set(days)) != len(days):
        raise ValueError("returns: duplicate dates")
    keep = RETURN_COLUMNS if "benchmark" in cols else RETURN_COLUMNS[:2]
    return Table.from_rows(rows, keep, name="returns")


# --------------------------------------------------------------------------- trades model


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


def _index_returns(series: Sequence[tuple[date, float]]) -> dict[date, float]:
    return {b[0]: b[1] / a[1] - 1.0 for a, b in zip(series, series[1:], strict=False)}


def _regime_labels(series: Sequence[tuple[date, float]], seed: int) -> dict[date, str]:
    """Calm/turbulent label *known at each date's close* from an online jump model."""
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
    """Label known at the previous index close for each date (no look-ahead)."""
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


# --------------------------------------------------------------------------- audit


def _label(key: str) -> tuple[str, str]:
    return _LABELS.get(key, (key, key))


_LABELS: dict[str, tuple[str, str]] = {
    "total_return": ("Tổng lợi suất", "Total return"),
    "ann_return": ("Lợi suất quy năm", "Annualised return"),
    "ann_vol": ("Biến động quy năm", "Annualised volatility"),
    "sharpe": ("Sharpe", "Sharpe ratio"),
    "sortino": ("Sortino", "Sortino ratio"),
    "max_dd": ("Sụt giảm tối đa", "Maximum drawdown"),
    "max_dd_obs": ("Thời gian sụt giảm dài nhất (quan sát)", "Longest drawdown (observations)"),
    "calmar": ("Calmar", "Calmar ratio"),
    "skew": ("Độ lệch", "Skewness"),
    "kurtosis": ("Độ nhọn", "Kurtosis"),
    "n_obs": ("Số quan sát", "Observations"),
    "n_trades": ("Số giao dịch", "Trades"),
    "hit_rate": ("Tỷ lệ thắng", "Hit rate"),
    "payoff": ("Tỷ lệ lãi/lỗ trung bình", "Payoff ratio"),
    "profit_factor": ("Hệ số lợi nhuận", "Profit factor"),
    "expectancy": ("Kỳ vọng mỗi giao dịch (ròng)", "Expectancy per trade (net)"),
    "avg_hold": ("Số phiên nắm giữ trung bình", "Average holding (sessions)"),
    "psr": ("PSR (Sharpe dương)", "PSR (positive Sharpe)"),
    "dsr": ("DSR (đã hiệu chỉnh số lần thử)", "DSR (adjusted for trials)"),
    "boot_lo": ("Cận dưới Sharpe (bootstrap)", "Sharpe lower bound (bootstrap)"),
    "boot_hi": ("Cận trên Sharpe (bootstrap)", "Sharpe upper bound (bootstrap)"),
    "min_trl_years": ("Thời gian theo dõi tối thiểu (năm)", "Minimum track record (years)"),
}


def audit(
    *,
    trades: Table | str | Path | None = None,
    returns: Table | str | Path | None = None,
    dataset: MarketDataset | None = None,
    n_trials: int = 1,
    sr_variance: float | None = None,
    fees: FeeSchedule = EQUITY_FEES,
    seed: int = 0,
) -> FactSheet:
    """Audit a trade log and/or a return series; returns a fact sheet of kind ``"audit"``.

    ``n_trials`` is the number of strategy variants tried before this one was chosen (DSR).
    ``sr_variance`` is the variance, across those variants, of their per-period (not annualised)
    Sharpe ratios; without it the DSR uses this series' own Sharpe sampling variance, an
    approximation the report labels (fact ``dsr_basis``).
    ``dataset`` enables the equal-weight daily series, the regime split, the benchmark and the
    Vietnam rule checks.  See the module docstring for how each input is used.
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if sr_variance is not None and not (math.isfinite(sr_variance) and sr_variance >= 0.0):
        raise ValueError("sr_variance must be a non-negative finite number")
    if trades is None and returns is None:
        raise ValueError("audit needs trades and/or returns")
    trade_table = load_trades(trades) if trades is not None else None
    return_table = load_returns(returns) if returns is not None else None
    tlist = _trade_list(trade_table) if trade_table is not None else []
    market = _Market.build(dataset) if dataset is not None else None
    notes: list[str] = []

    bench: dict[date, float] = {}
    bench_name = ""
    if return_table is not None:
        basis = "returns"
        days = list(return_table["date"])
        rets = [float(r) for r in return_table["return"]]  # type: ignore[arg-type]
        ppy = _infer_ppy(days)  # type: ignore[arg-type]
        if "benchmark" in return_table:
            bench = {
                d: float(b)  # type: ignore[arg-type]
                for d, b in zip(days, return_table["benchmark"], strict=True)
                if b is not None
            }
            bench_name = "benchmark"
    elif market is not None:
        basis = "daily"
        days, rets = _daily_series(tlist, market, fees, 1.0)
        if len(rets) < 2:
            raise ValueError("trades do not overlap the dataset dates; cannot build a series")
        ppy = float(_DAILY_PPY)
        notes.append(
            "Daily series: equal-weight over open positions, zero return when flat, "
            "fees charged on entry and exit days."
        )
    else:
        basis = "trade"
        days, rets = _trade_series(tlist, fees, 1.0)
        span = (max(t.exit for t in tlist) - min(t.entry for t in tlist)).days / 365.25
        ppy = len(rets) / span if span > 0 else float(len(rets))
        notes.append(
            "No dataset: Sharpe-type statistics use per-trade net returns annualised by trade "
            "frequency; the equity curve compounds trades in exit order."
        )
    if len(rets) < 2:
        raise ValueError("need at least 2 return observations")
    if basis != "trade" and dataset is not None:
        name, closes = _index_closes(dataset)
        if not bench:
            bench, bench_name = _index_returns(closes), name
    if trade_table is not None and return_table is not None:
        notes.append("Returns were supplied separately: cost sensitivity is skipped.")

    perf = _performance(rets, ppy)
    block = 1 if basis == "trade" else 5
    inference = _inference(rets, ppy, n_trials, block, seed, sr_variance)
    equity = [1.0]
    for r in rets:
        equity.append(equity[-1] * (1.0 + r))
    drawdowns = drawdown_series(equity[1:]) if equity[1] > 0 else [0.0] * len(rets)
    start = min(t.entry for t in tlist) if basis == "trade" else days[0]  # type: ignore[type-var]
    end = days[-1]  # type: ignore[index]
    years = (end - start).days / 365.25 if basis == "trade" else len(rets) / ppy
    # benchmark aligned to the series
    aligned = [(d, r, bench[d]) for d, r in zip(days, rets, strict=True) if d in bench]
    equity_rows = {
        "date": list(days),
        "equity": equity[1:],
        "drawdown": drawdowns,
        "benchmark": [None] * len(rets),
    }
    bench_perf: dict[str, float | int | None] = {}
    bench_corr = None
    if len(aligned) >= 30 and basis != "trade":
        b_rets = [b for _, _, b in aligned]
        bench_perf = _performance(b_rets, ppy)
        s_rets = [r for _, r, _ in aligned]
        if statistics.pstdev(b_rets) > 0 and statistics.pstdev(s_rets) > 0:
            bench_corr = statistics.correlation(s_rets, b_rets)
        level = 1.0
        by_day = {}
        for d, _, b in aligned:
            level *= 1.0 + b
            by_day[d] = level
        equity_rows["benchmark"] = [by_day.get(d) for d in days]

    sheet = FactSheet(
        "audit",
        end,  # type: ignore[arg-type]
        "Báo cáo đánh giá độc lập chiến lược định lượng",
        "Independent strategy review: quantitative statistical report",
    )

    def add(
        key: str, value: Any, kind: str, decimals: int = 2, labels: tuple[str, str] | None = None
    ) -> None:
        vi, en = labels if labels else _label(key)
        sheet.add(key, value, kind, label_vi=vi, label_en=en, decimals=decimals)

    # scope
    add("basis", basis, "text")
    synthetic = dataset is not None and dataset.meta.get("source") == "synthetic"
    add("synthetic", "yes" if synthetic else "no", "text")
    if synthetic:
        sheet.title_vi += " (dữ liệu mô phỏng)"
        sheet.title_en += " (synthetic data)"
    add("n_obs", len(rets), "int")
    add("period_start", start, "date")
    add("period_end", end, "date")
    add("years", years, "number", 1, ("Độ dài mẫu (năm)", "Sample length (years)"))
    add(
        "periods_per_year",
        ppy,
        "number",
        0 if basis != "trade" else 1,
        ("Số kỳ mỗi năm", "Periods per year"),
    )
    add("n_trials", n_trials, "int", labels=("Số lần thử khai báo", "Declared trials"))
    add(
        "dsr_basis",
        "supplied" if sr_variance is not None else "approximation",
        "text",
        labels=(
            "Phương sai Sharpe giữa các lần thử (DSR)",
            "Cross-trial Sharpe variance (DSR)",
        ),
    )
    add("conf", CONFIDENCE, "pct", 0, ("Mức tin cậy", "Confidence level"))
    add("boot_draws", BOOT_DRAWS, "int", labels=("Số lần bootstrap", "Bootstrap draws"))
    add("boot_block", block, "int", labels=("Độ dài khối trung bình", "Mean block length"))
    add(
        "fee_commission_bps",
        float(fees.commission_bps),
        "number",
        0,
        ("Phí môi giới (bps/chiều)", "Commission (bps per side)"),
    )
    add("fee_tax_bps", float(fees.sell_tax_bps), "number", 0, ("Thuế bán (bps)", "Sale tax (bps)"))
    # performance
    for key in ("total_return", "ann_return", "ann_vol"):
        add(key, perf[key], "pct")
    for key in ("sharpe", "sortino", "calmar", "skew", "kurtosis"):
        add(key, perf[key], "ratio")
    add("max_dd", perf["max_dd"], "pct")
    add("max_dd_obs", perf["max_dd_obs"], "int")
    add("bench_name", bench_name or None, "text", labels=("Benchmark", "Benchmark"))
    for key in ("total_return", "ann_return", "ann_vol", "max_dd"):
        add(f"bench_{key}", bench_perf.get(key), "pct", labels=_label(key))
    add("bench_sharpe", bench_perf.get("sharpe"), "ratio", labels=_label("sharpe"))
    add(
        "bench_corr",
        bench_corr,
        "ratio",
        labels=("Tương quan với benchmark", "Correlation with benchmark"),
    )
    # significance
    add("psr", inference["psr"], "pct")
    add("dsr", inference["dsr"], "pct")
    add("boot_lo", inference["boot_lo"], "ratio")
    add("boot_hi", inference["boot_hi"], "ratio")
    add(
        "min_trl_obs",
        inference["min_trl_obs"],
        "int",
        labels=("Số quan sát tối thiểu", "Minimum observations"),
    )
    add("min_trl_years", inference["min_trl_years"], "number", 1)

    # trade statistics
    nets = [_net(t, fees, 1.0) for t in tlist]
    grosses = [_gross(t) for t in tlist]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x <= 0]
    avg_win = statistics.fmean(wins) if wins else None
    avg_loss = statistics.fmean(losses) if losses else None
    loss_sum = -math.fsum(losses)
    hold: float | None = None
    if tlist:
        if market is not None:
            hold = statistics.fmean(_sessions_between(t.entry, t.exit, market) for t in tlist)
        else:
            from vietquant.markets.vn import hose as _hose

            calendar = _hose().calendar
            counts = []
            for t in tlist:
                counts.append(
                    sum(
                        calendar.is_trading_day(date.fromordinal(o))
                        for o in range(t.entry.toordinal() + 1, t.exit.toordinal() + 1)
                    )
                )
            hold = statistics.fmean(counts)
    have_trades = bool(tlist)
    add("n_trades", len(tlist) if have_trades else None, "int")
    add("hit_rate", len(wins) / len(nets) if have_trades else None, "pct")
    add("avg_win", avg_win, "pct", labels=("Lãi trung bình", "Average win"))
    add("avg_loss", avg_loss, "pct", labels=("Lỗ trung bình", "Average loss"))
    add(
        "payoff",
        avg_win / abs(avg_loss) if avg_win is not None and avg_loss else None,
        "ratio",
    )
    add(
        "profit_factor",
        math.fsum(wins) / loss_sum if have_trades and loss_sum > 0 else None,
        "ratio",
    )
    add("expectancy", statistics.fmean(nets) if have_trades else None, "pct")
    add("avg_hold", hold, "number", 1)

    # robustness: by year
    years_rows = _by_year(days, rets, ppy, 5 if basis == "trade" else 20)  # type: ignore[arg-type]
    add("n_years", len(years_rows), "int", labels=("Số năm đánh giá", "Years evaluated"))
    for k, row in enumerate(years_rows, 1):
        add(f"yr{k}_label", str(row["year"]), "text", labels=("Năm", "Year"))
        add(f"yr{k}_obs", row["obs"], "int", labels=("Số quan sát", "Observations"))
        add(f"yr{k}_sharpe", row["sharpe"], "ratio", labels=_label("sharpe"))
        add(f"yr{k}_return", row["total_return"], "pct", labels=_label("total_return"))
    negative = [r for r in years_rows if r["sharpe"] is not None and r["sharpe"] < 0]
    add(
        "n_neg_years",
        len(negative),
        "int",
        labels=("Số năm Sharpe âm", "Years with negative Sharpe"),
    )

    # robustness: regimes
    regime_rows: list[dict[str, Any]] = []
    regime_facts = {"calm": (None, None, None), "turbulent": (None, None, None)}
    if dataset is not None and basis != "trade":
        try:
            from vietquant.regimes.performance import regime_performance

            labels = _lagged(_regime_labels(closes, seed), days)  # type: ignore[arg-type]
            table = regime_performance(rets, labels, periods_per_year=int(round(ppy)))
            regime_rows = list(table.rows())
            for row in regime_rows:
                regime_facts[str(row["regime"])] = (row["share"], row["ann_return"], row["sharpe"])
        except ValueError as error:
            notes.append(f"Regime split skipped: {error}")
    for short, key in (("calm", "calm"), ("turb", "turbulent")):
        share, ann, sr = regime_facts[key]
        vi_name, en_name = ("yên tĩnh", "calm") if key == "calm" else ("biến động cao", "turbulent")
        add(
            f"reg_{short}_share",
            share,
            "pct",
            0,
            (f"Tỷ trọng pha {vi_name}", f"Share of {en_name} regime"),
        )
        add(
            f"reg_{short}_return",
            ann,
            "pct",
            labels=(f"Lợi suất pha {vi_name}", f"Return in {en_name} regime"),
        )
        add(
            f"reg_{short}_sharpe",
            sr,
            "ratio",
            labels=(f"Sharpe pha {vi_name}", f"Sharpe in {en_name} regime"),
        )

    # robustness: costs
    cost_rows: list[dict[str, Any]] = []
    if have_trades and basis in ("daily", "trade"):
        for mult in COST_MULTIPLES:
            if basis == "daily":
                _, series = _daily_series(tlist, market, fees, mult)  # type: ignore[arg-type]
            else:
                _, series = _trade_series(tlist, fees, mult)
            perf_m = _performance(series, ppy)
            cost_rows.append(
                {"multiple": mult, "sharpe": perf_m["sharpe"], "ann_return": perf_m["ann_return"]}
            )
    for k, mult in enumerate(COST_MULTIPLES):
        row = cost_rows[k] if cost_rows else {"sharpe": None, "ann_return": None}
        add(f"cost_mult_{mult}", mult, "int", labels=("Hệ số chi phí", "Cost multiple"))
        add(
            f"sharpe_cost_{mult}",
            row["sharpe"],
            "ratio",
            labels=("Sharpe theo chi phí", "Sharpe by cost level"),
        )
        add(
            f"ret_cost_{mult}",
            row["ann_return"],
            "pct",
            labels=("Lợi suất quy năm theo chi phí", "Annualised return by cost level"),
        )
    avg_cost = (
        statistics.fmean(g - n for g, n in zip(grosses, nets, strict=True)) if have_trades else None
    )
    gross_exp = statistics.fmean(grosses) if have_trades else None
    if avg_cost is None or avg_cost <= 0:
        breakeven = None
    else:
        breakeven = max(gross_exp / avg_cost, 0.0)  # type: ignore[operator]
    add(
        "gross_expectancy",
        gross_exp,
        "pct",
        labels=("Kỳ vọng mỗi giao dịch (gộp)", "Expectancy per trade (gross)"),
    )
    add(
        "avg_cost",
        avg_cost,
        "pct",
        labels=("Chi phí khứ hồi trung bình", "Average round-trip cost"),
    )
    add(
        "breakeven_mult",
        breakeven,
        "ratio",
        labels=("Hệ số chi phí hòa vốn", "Break-even cost multiple"),
    )

    # Vietnam rules
    rule_counts: dict[str, int] = {r: 0 for r in _RULES}
    hard = unmatched = 0
    violations: list[dict[str, Any]] = []
    checked = market is not None and have_trades
    if checked:
        rule_counts, hard, unmatched, violations = _rule_checks(tlist, market)  # type: ignore[arg-type]
    add("rules_checked", "yes" if checked else "no", "text")
    add("lot_size", 100, "int", labels=("Lô giao dịch (cổ phiếu)", "Board lot (shares)"))
    vi_rules = {
        "odd_lot": "Khối lượng không là bội số của lô",
        "outside_band": "Giá ngoài biên độ sàn–trần",
        "outside_range": "Giá ngoài khoảng thấp–cao trong ngày",
        "early_exit": "Bán trước T+2",
        "short_sale": "Bán khống",
        "limit_fill": "Khớp tại trần (mua) hoặc sàn (bán)",
    }
    en_rules = {
        "odd_lot": "Quantity not a multiple of the lot",
        "outside_band": "Price outside the floor-ceiling band",
        "outside_range": "Price outside the day's low-high range",
        "early_exit": "Exit before T+2",
        "short_sale": "Short sale",
        "limit_fill": "Fill at the ceiling (buy) or floor (sell)",
    }
    for rule in _RULES:
        add(
            f"v_{rule}",
            rule_counts[rule] if checked else None,
            "int",
            labels=(vi_rules[rule], en_rules[rule]),
        )
    add(
        "rule_violation_trades",
        hard if checked else None,
        "int",
        labels=("Giao dịch vi phạm quy tắc", "Trades breaking a rule"),
    )
    add(
        "rule_unmatched",
        unmatched if checked else None,
        "int",
        labels=("Giao dịch không có dữ liệu thị trường", "Trades without market data"),
    )

    # thresholds quoted in findings
    add("thr_trades", 30, "int")
    add("thr_obs", 250, "int")
    add("thr_dd", 0.25, "pct", 0)
    add("thr_kurt", 6, "int")
    add("thr_corr", 0.8, "ratio", 1)

    # verdict and findings
    sr, dsr, lo = perf["sharpe"], inference["dsr"], inference["boot_lo"]
    cost2 = sheet.value("sharpe_cost_2")
    if sr is None or sr <= 0 or dsr is None or dsr < 0.5:
        verdict = "not_supported"
    elif dsr >= CONFIDENCE and lo is not None and lo > 0 and (cost2 is None or cost2 > 0):
        verdict = "supported"
    else:
        verdict = "inconclusive"
    add("verdict", verdict, "text")
    add("exec_status", ("violations" if hard else "clean") if checked else "unchecked", "text")
    codes: list[tuple[str, str]] = []

    def find(code: str, level: str, condition: bool) -> None:
        if condition:
            codes.append((code, level))

    small = len(tlist) < 30 if basis == "trade" else len(rets) < 250
    find("sample_small", "warn", small)
    find("dsr_low", "warn", dsr is not None and dsr < CONFIDENCE)
    find("dsr_ok", "ok", dsr is not None and dsr >= CONFIDENCE)
    find("trials_single", "info", n_trials == 1)
    find("sharpe_nonpositive", "warn", sr is not None and sr <= 0)
    find("ci_zero", "warn", lo is not None and lo <= 0 < (sr or 0))
    find("ci_positive", "ok", lo is not None and lo > 0)
    find(
        "track_short",
        "warn",
        inference["min_trl_obs"] is not None and len(rets) < inference["min_trl_obs"],  # type: ignore[operator]
    )
    find("cost_fragile", "warn", cost2 is not None and cost2 <= 0)
    find("cost_ok", "ok", cost2 is not None and cost2 > 0)
    find(
        "cost_breakeven",
        "info",
        breakeven is not None and (gross_exp or 0) > 0 and (cost2 is None or cost2 > 0),
    )
    find("year_unstable", "warn", bool(negative))
    find("year_stable", "ok", not negative and len(years_rows) >= 2)
    turb_sr, calm_sr = regime_facts["turbulent"][2], regime_facts["calm"][2]
    find(
        "regime_gap", "warn", turb_sr is not None and calm_sr is not None and turb_sr < 0 <= calm_sr
    )
    find("drawdown_deep", "warn", perf["max_dd"] is not None and perf["max_dd"] < -0.25)  # type: ignore[operator]
    find("fat_tails", "info", perf["kurtosis"] is not None and perf["kurtosis"] > 6)  # type: ignore[operator]
    find(
        "bench_underperform",
        "warn",
        bool(bench_perf) and (perf["ann_return"] or 0) < (bench_perf["ann_return"] or 0),
    )  # type: ignore[operator]
    find("bench_corr_high", "info", bench_corr is not None and bench_corr > 0.8)
    find("rules_violated", "warn", checked and hard > 0)
    find("rules_clean", "ok", checked and hard == 0)
    find("limit_fills", "warn", checked and rule_counts["limit_fill"] > 0)
    find("rules_unchecked", "info", not checked)
    find("unmatched_trades", "info", checked and unmatched > 0)

    sheet.tables["findings"] = Table.from_rows(
        [{"code": c, "level": lv} for c, lv in codes], ("code", "level"), name="findings"
    )
    sheet.tables["equity"] = Table(equity_rows, name="equity")
    sheet.tables["by_year"] = Table.from_rows(
        years_rows, ("year", "obs", "sharpe", "total_return"), name="by_year"
    )
    sheet.tables["cost"] = Table.from_rows(
        cost_rows, ("multiple", "sharpe", "ann_return"), name="cost"
    )
    sheet.tables["regimes"] = Table.from_rows(
        regime_rows,
        ("regime", "bars", "share", "ann_return", "ann_vol", "sharpe", "hit_rate", "max_drawdown"),
        name="regimes",
    )
    sheet.tables["violations"] = Table.from_rows(
        violations[:500],
        ("trade", "symbol", "entry_date", "exit_date", "rule", "detail"),
        name="violations",
    )
    sheet.notes += [
        f"Seed {seed}; {BOOT_DRAWS} stationary block-bootstrap draws, mean block {block}.",
        "DSR uses the supplied cross-trial Sharpe variance."
        if sr_variance is not None
        else "DSR approximation: the cross-trial Sharpe variance is replaced by the sampling "
        "variance of the reported Sharpe; pass sr_variance for the real dispersion.",
        "Fees: commission per side plus sale tax from the venue schedule; minimum commission, "
        "slippage and market impact are not modelled.",
        "Inputs are taken as supplied by the client and were not independently verified.",
    ] + notes
    sheet.provenance.update(
        {
            "source": "client submission"
            if dataset is None
            else dataset.meta.get("source", "dataset"),
            "data_sha256": dataset.sha256()
            if dataset is not None
            else _inputs_sha256(trade_table, return_table),
            "inputs_sha256": _inputs_sha256(trade_table, return_table),
            "seed": seed,
        }
    )
    return sheet


def _inputs_sha256(trades: Table | None, returns: Table | None) -> str:
    import hashlib

    digest = hashlib.sha256()
    for table in (trades, returns):
        digest.update((table.to_csv() or "").encode("utf-8") if table is not None else b"-")
        digest.update(b"\x00")
    return digest.hexdigest()


# --------------------------------------------------------------------------- article

_VERDICT = {
    "supported": (
        "có bằng chứng thống kê về lợi thế sau chi phí và sau hiệu chỉnh số lần thử",
        "statistical evidence of an edge after costs and after adjusting for the number of trials",
    ),
    "inconclusive": (
        "chưa đủ bằng chứng thống kê để kết luận có lợi thế",
        "the evidence is not sufficient to conclude that an edge exists",
    ),
    "not_supported": (
        "không có bằng chứng thống kê về lợi thế sau chi phí và hiệu chỉnh",
        "no statistical evidence of an edge after costs and adjustment",
    ),
}
_EXEC = {
    "violations": (
        "{rule_violation_trades} trên {n_trades} giao dịch vi phạm quy tắc thị trường Việt Nam: "
        "kết quả này không thể tái lập trên thị trường thật.",
        "{rule_violation_trades} of {n_trades} trades break Vietnamese market rules: "
        "the result cannot be replicated on the live market.",
    ),
    "clean": (
        "Không phát hiện giao dịch nào vi phạm quy tắc thị trường Việt Nam đã kiểm tra.",
        "No trade breaks the Vietnamese market rules that were checked.",
    ),
    "unchecked": (
        "Quy tắc thị trường Việt Nam chưa được kiểm tra vì thiếu dữ liệu thị trường.",
        "Vietnamese market rules were not checked because no market data was supplied.",
    ),
}
_FINDINGS: dict[str, tuple[str, str]] = {
    "sample_small": (
        "Mẫu nhỏ: chỉ có {n_obs} quan sát và {n_trades} giao dịch; mọi ước lượng đều có sai số lớn "
        "(ngưỡng tham chiếu: {thr_trades} giao dịch hoặc {thr_obs} quan sát).",
        "Small sample: only {n_obs} observations and {n_trades} trades; every estimate carries a "
        "wide error (reference thresholds: {thr_trades} trades or {thr_obs} observations).",
    ),
    "dsr_low": (
        "DSR là {dsr}, thấp hơn mức tin cậy {conf}: sau khi tính {n_trials} lần thử, xác suất "
        "Sharpe thật dương chưa đủ cao (PSR chưa hiệu chỉnh là {psr}).",
        "DSR is {dsr}, below the {conf} confidence level: after accounting for {n_trials} trials, "
        "the probability that the true Sharpe exceeds zero is not high enough (unadjusted PSR is {psr}).",
    ),
    "dsr_ok": (
        "DSR là {dsr}, đạt mức tin cậy {conf} sau khi tính {n_trials} lần thử.",
        "DSR is {dsr}, meeting the {conf} confidence level after accounting for {n_trials} trials.",
    ),
    "trials_single": (
        "Chỉ khai báo {n_trials} lần thử. Nếu chiến lược được chọn từ nhiều biến thể, DSR bị đánh giá cao.",
        "Only {n_trials} trial was declared. If the strategy was picked from many variants, the DSR is overstated.",
    ),
    "sharpe_nonpositive": (
        "Sharpe là {sharpe}, không dương: mẫu không cho thấy lợi suất vượt rủi ro.",
        "Sharpe is {sharpe}, not positive: the sample shows no return above risk.",
    ),
    "ci_zero": (
        "Khoảng tin cậy {conf} của Sharpe, từ {boot_lo} đến {boot_hi}, chứa giá trị không: không loại trừ được "
        "việc Sharpe thật bằng không.",
        "The {conf} bootstrap interval of the Sharpe, from {boot_lo} to {boot_hi}, contains zero: "
        "a true Sharpe of zero cannot be ruled out.",
    ),
    "ci_positive": (
        "Khoảng tin cậy {conf} của Sharpe, từ {boot_lo} đến {boot_hi}, nằm hoàn toàn phía trên không.",
        "The {conf} bootstrap interval of the Sharpe, from {boot_lo} to {boot_hi}, lies entirely above zero.",
    ),
    "track_short": (
        "Cần ít nhất {min_trl_obs} quan sát (khoảng {min_trl_years} năm) để Sharpe này khác không ở mức "
        "tin cậy {conf}; mẫu hiện có {n_obs} quan sát.",
        "At least {min_trl_obs} observations (about {min_trl_years} years) are needed for this Sharpe "
        "to differ from zero at the {conf} level; the sample has {n_obs}.",
    ),
    "cost_fragile": (
        "Khi chi phí gấp {cost_mult_2} lần mức giả định, Sharpe còn {sharpe_cost_2}: kết quả nhạy với chi phí.",
        "At {cost_mult_2} times the assumed costs the Sharpe falls to {sharpe_cost_2}: the result is cost-sensitive.",
    ),
    "cost_ok": (
        "Khi chi phí gấp {cost_mult_2} lần mức giả định, Sharpe vẫn là {sharpe_cost_2}.",
        "At {cost_mult_2} times the assumed costs the Sharpe is still {sharpe_cost_2}.",
    ),
    "cost_breakeven": (
        "Chi phí hòa vốn bằng {breakeven_mult} lần mức giả định (kỳ vọng gộp {gross_expectancy} "
        "so với chi phí khứ hồi trung bình {avg_cost} mỗi giao dịch).",
        "Break-even cost is {breakeven_mult} times the assumed level (gross expectancy {gross_expectancy} "
        "against an average round-trip cost of {avg_cost} per trade).",
    ),
    "year_unstable": (
        "{n_neg_years} trên {n_years} năm có Sharpe âm: lợi suất không đều theo thời gian.",
        "{n_neg_years} of {n_years} years have a negative Sharpe: returns are not stable over time.",
    ),
    "year_stable": (
        "Sharpe dương ở cả {n_years} năm được đánh giá.",
        "The Sharpe is positive in all {n_years} years evaluated.",
    ),
    "regime_gap": (
        "Lợi thế biến mất ở pha biến động cao: Sharpe {reg_turb_sharpe} so với {reg_calm_sharpe} ở pha yên tĩnh.",
        "The edge disappears in the turbulent regime: Sharpe {reg_turb_sharpe} against {reg_calm_sharpe} in the calm regime.",
    ),
    "drawdown_deep": (
        "Sụt giảm tối đa {max_dd} vượt ngưỡng tham chiếu {thr_dd}, kéo dài {max_dd_obs} quan sát.",
        "Maximum drawdown of {max_dd} exceeds the {thr_dd} reference level and lasted {max_dd_obs} observations.",
    ),
    "fat_tails": (
        "Độ nhọn {kurtosis} (vượt {thr_kurt}): phân phối lợi suất có đuôi dày, Sharpe đánh giá thấp rủi ro đuôi.",
        "Kurtosis of {kurtosis} (above {thr_kurt}): returns have fat tails and the Sharpe understates tail risk.",
    ),
    "bench_underperform": (
        "Lợi suất quy năm {ann_return} thấp hơn benchmark {bench_name} ({bench_ann_return}).",
        "Annualised return of {ann_return} is below the {bench_name} benchmark ({bench_ann_return}).",
    ),
    "bench_corr_high": (
        "Tương quan với benchmark {bench_name} là {bench_corr} (trên {thr_corr}): phần lớn biến động "
        "có thể đến từ thị trường chung.",
        "Correlation with the {bench_name} benchmark is {bench_corr} (above {thr_corr}): much of the "
        "variation may come from the market itself.",
    ),
    "rules_violated": (
        "{rule_violation_trades} trên {n_trades} giao dịch vi phạm ít nhất một quy tắc cứng; chi tiết trong tệp rule_violations.csv.",
        "{rule_violation_trades} of {n_trades} trades break at least one hard rule; details are in rule_violations.csv.",
    ),
    "rules_clean": (
        "Mọi giao dịch có dữ liệu đều qua các kiểm tra lô, biên độ giá, T+2 và bán khống.",
        "Every trade with data passes the lot, price-band, T+2 and short-sale checks.",
    ),
    "limit_fills": (
        "{v_limit_fill} giao dịch khớp tại giá trần (khi mua) hoặc giá sàn (khi bán): lệnh có thể không khớp thực tế.",
        "{v_limit_fill} trades fill at the ceiling (buying) or the floor (selling): the order may not fill in practice.",
    ),
    "rules_unchecked": (
        "Chưa kiểm tra quy tắc thị trường Việt Nam do không có bộ dữ liệu thị trường.",
        "Vietnamese market rules were not checked because no market dataset was supplied.",
    ),
    "unmatched_trades": (
        "{rule_unmatched} giao dịch không có dòng dữ liệu cùng mã và ngày nên không kiểm tra được giá.",
        "{rule_unmatched} trades have no market row for their symbol and date, so prices could not be checked.",
    ),
}


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def audit_article(sheet: FactSheet, lang: str, *, charts: Sequence[str] = ()) -> str:
    """Professional audit report (Markdown) from an audit fact sheet; ``charts`` lists image names."""
    if sheet.kind != "audit":
        raise ValueError(f"expected an audit fact sheet, got kind {sheet.kind!r}")
    if lang not in ("vi", "en"):
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"

    def r(vi_text: str, en_text: str) -> str:
        return render(vi_text if vi else en_text, sheet, lang)

    def label(key: str) -> str:
        fact = sheet.facts[key]
        return fact.label_vi if vi else fact.label_en

    def has(key: str) -> bool:
        return key in sheet.facts and sheet.facts[key].value is not None

    basis = sheet.value("basis")
    verdict = _VERDICT[sheet.value("verdict")][0 if vi else 1]
    exec_text = r(*_EXEC[sheet.value("exec_status")])
    sections: list[tuple[str, str]] = []

    if sheet.value("synthetic") == "yes":
        sections.append(
            (
                "Lưu ý về dữ liệu" if vi else "Data notice",
                "> "
                + (
                    "Dữ liệu thị trường dùng trong báo cáo này là dữ liệu mô phỏng; kết quả chỉ minh họa quy trình."
                    if vi
                    else "The market data used in this report is synthetic; the results only illustrate the process."
                ),
            )
        )
    # 1. summary box
    head = "Kết luận thống kê" if vi else "Statistical verdict"
    box = [
        f"> **{head}:** {verdict}.",
        ">",
        f"> {exec_text}",
        ">",
        "> "
        + r(
            "Sharpe {sharpe}, PSR {psr}, DSR {dsr} (số lần thử khai báo: {n_trials}); sụt giảm tối đa {max_dd}.",
            "Sharpe {sharpe}, PSR {psr}, DSR {dsr} (declared trials: {n_trials}); maximum drawdown {max_dd}.",
        ),
        ">",
        "> "
        + r(
            "Đây là nhận định thống kê về dữ liệu quá khứ đã nộp, không phải dự báo hay khuyến nghị đầu tư.",
            "This is a statistical assessment of the submitted historical data, not a forecast or investment advice.",
        ),
    ]
    sections.append(("Tóm tắt" if vi else "Summary", "\n".join(box)))

    # 2. scope
    basis_text = {
        "returns": (
            "chuỗi lợi suất do khách hàng cung cấp",
            "a return series supplied by the client",
        ),
        "daily": (
            "chuỗi lợi suất ngày dựng từ nhật ký giao dịch (tỷ trọng đều giữa các vị thế đang mở, tiền mặt khi không có vị thế)",
            "a daily return series built from the trade log (equal weight across open positions, cash when flat)",
        ),
        "trade": (
            "lợi suất ròng từng giao dịch, quy năm theo tần suất giao dịch (không có chuỗi ngày)",
            "per-trade net returns annualised by trade frequency (no daily series available)",
        ),
    }[basis]
    scope = r(
        "Phạm vi: {n_obs} quan sát từ {period_start} đến {period_end} ({years} năm), dựa trên "
        + basis_text[0]
        + ". Chi phí giả định: phí {fee_commission_bps} bps mỗi chiều và thuế bán {fee_tax_bps} bps.",
        "Scope: {n_obs} observations from {period_start} to {period_end} ({years} years), based on "
        + basis_text[1]
        + ". Assumed costs: {fee_commission_bps} bps commission per side and {fee_tax_bps} bps sale tax.",
    )
    sections.append(("Dữ liệu và phạm vi" if vi else "Data and scope", scope))

    # 3. performance
    keys = ["total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_dd", "calmar"]
    show_bench = has("bench_total_return")
    header = [("Chỉ số" if vi else "Metric"), ("Chiến lược" if vi else "Strategy")]
    if show_bench:
        header.append(r("Benchmark ({bench_name})", "Benchmark ({bench_name})"))
    rows = []
    for key in keys:
        row = [label(key), sheet.fmt(key, lang)]
        if show_bench:
            bkey = "bench_sharpe" if key == "sharpe" else f"bench_{key}"
            row.append(sheet.fmt(bkey, lang) if bkey in sheet.facts else "—")
        rows.append(row)
    perf_body = [_md_table(header, rows), ""]
    perf_body.append(
        r(
            "Sụt giảm dài nhất kéo dài {max_dd_obs} quan sát; độ lệch {skew}, độ nhọn {kurtosis}.",
            "The longest drawdown lasted {max_dd_obs} observations; skewness {skew}, kurtosis {kurtosis}.",
        )
    )
    sections.append(("Hiệu quả đầu tư" if vi else "Performance", "\n".join(perf_body)))

    # 4. trades
    if has("n_trades"):
        trade_rows = [
            [label(k), sheet.fmt(k, lang)]
            for k in (
                "n_trades",
                "hit_rate",
                "avg_win",
                "avg_loss",
                "payoff",
                "profit_factor",
                "expectancy",
                "avg_hold",
            )
        ]
        sections.append(
            (
                "Thống kê giao dịch" if vi else "Trade statistics",
                _md_table(
                    [("Chỉ số" if vi else "Metric"), ("Giá trị" if vi else "Value")], trade_rows
                ),
            )
        )

    # 5. significance
    sig_rows = [
        [label(k), sheet.fmt(k, lang)]
        for k in ("psr", "dsr", "dsr_basis", "boot_lo", "boot_hi", "min_trl_years")
    ]
    sig_body = [
        r(
            "PSR là xác suất Sharpe thật dương khi tính đến độ lệch, độ nhọn và độ dài mẫu. "
            "DSR tính thêm việc đã thử {n_trials} biến thể. Khoảng bootstrap khối dùng mức tin cậy {conf}.",
            "PSR is the probability that the true Sharpe exceeds zero given skewness, kurtosis and sample length. "
            "DSR also accounts for having tried {n_trials} variants. The block-bootstrap interval uses the {conf} level.",
        ),
        "",
        _md_table([("Chỉ số" if vi else "Metric"), ("Giá trị" if vi else "Value")], sig_rows),
    ]
    sections.append(("Ý nghĩa thống kê" if vi else "Statistical significance", "\n".join(sig_body)))

    # 6. robustness
    rob: list[str] = []
    n_years = sheet.value("n_years")
    if n_years:
        year_rows = [
            [
                sheet.fmt(f"yr{k}_label", lang),
                sheet.fmt(f"yr{k}_obs", lang),
                sheet.fmt(f"yr{k}_sharpe", lang),
                sheet.fmt(f"yr{k}_return", lang),
            ]
            for k in range(1, n_years + 1)
        ]
        rob.append("**" + ("Theo năm" if vi else "By year") + "**\n")
        rob.append(
            _md_table(
                [
                    "Năm" if vi else "Year",
                    "Quan sát" if vi else "Observations",
                    "Sharpe",
                    "Lợi suất" if vi else "Return",
                ],
                year_rows,
            )
        )
        rob.append("")
    if has("reg_calm_sharpe") or has("reg_turb_sharpe"):
        rob.append("**" + ("Theo pha thị trường" if vi else "By market regime") + "**\n")
        rob.append(
            _md_table(
                [
                    "Pha" if vi else "Regime",
                    "Tỷ trọng" if vi else "Share",
                    "Lợi suất quy năm" if vi else "Annualised return",
                    "Sharpe",
                ],
                [
                    [
                        "Yên tĩnh" if vi else "Calm",
                        sheet.fmt("reg_calm_share", lang),
                        sheet.fmt("reg_calm_return", lang),
                        sheet.fmt("reg_calm_sharpe", lang),
                    ],
                    [
                        "Biến động cao" if vi else "Turbulent",
                        sheet.fmt("reg_turb_share", lang),
                        sheet.fmt("reg_turb_return", lang),
                        sheet.fmt("reg_turb_sharpe", lang),
                    ],
                ],
            )
        )
        rob.append(
            r(
                "Nhãn pha lấy từ mô hình nhảy thống kê trên chỉ số, chỉ dùng thông tin đến phiên trước.",
                "Regimes come from an online statistical jump model on the index, using information up to the previous session only.",
            )
        )
        rob.append("")
    if has("sharpe_cost_1"):
        rob.append("**" + ("Độ nhạy chi phí" if vi else "Cost sensitivity") + "**\n")
        rob.append(
            _md_table(
                [
                    "Hệ số chi phí" if vi else "Cost multiple",
                    "Sharpe",
                    "Lợi suất quy năm" if vi else "Annualised return",
                ],
                [
                    [
                        sheet.fmt(f"cost_mult_{m}", lang),
                        sheet.fmt(f"sharpe_cost_{m}", lang),
                        sheet.fmt(f"ret_cost_{m}", lang),
                    ]
                    for m in COST_MULTIPLES
                ],
            )
        )
        rob.append("")
    if has("breakeven_mult") and sheet.value("gross_expectancy") > 0:
        rob.append(
            r(
                "Chi phí hòa vốn: {breakeven_mult} lần mức giả định (kỳ vọng gộp {gross_expectancy}, chi phí khứ hồi trung bình {avg_cost} mỗi giao dịch).",
                "Break-even cost: {breakeven_mult} times the assumed level (gross expectancy {gross_expectancy}, average round-trip cost {avg_cost} per trade).",
            )
        )
    elif has("breakeven_mult"):
        rob.append(
            r(
                "Kỳ vọng mỗi giao dịch trước chi phí là {gross_expectancy}, không dương: không có mức chi phí hòa vốn.",
                "Expectancy per trade before costs is {gross_expectancy}, not positive: there is no break-even cost level.",
            )
        )
    if not rob:
        rob.append(
            r(
                "Không đủ dữ liệu để tính độ bền theo năm, pha thị trường hoặc chi phí.",
                "Not enough data for the by-year, regime or cost robustness checks.",
            )
        )
    sections.append(("Độ bền" if vi else "Robustness", "\n".join(rob).strip()))

    # 7. rules
    if sheet.value("rules_checked") == "yes":
        rule_rows = [[label(f"v_{rule}"), sheet.fmt(f"v_{rule}", lang)] for rule in _RULES]
        rule_body = [
            r(
                "Kiểm tra theo quy tắc sàn: lô {lot_size} cổ phiếu trên HOSE và HNX, giá trong biên độ sàn–trần "
                "của ngày, bán sau T+2, không bán khống. Số giao dịch bị gắn cờ theo từng quy tắc:",
                "Checks follow exchange rules: a {lot_size}-share lot on HOSE and HNX, a price inside the day's "
                "floor-ceiling band, sales no earlier than T+2, no short selling. Trades flagged per rule:",
            ),
            "",
            _md_table(
                [("Quy tắc" if vi else "Rule"), ("Số giao dịch" if vi else "Trades")], rule_rows
            ),
            "",
            r(
                "{rule_violation_trades} giao dịch vi phạm ít nhất một quy tắc cứng; {rule_unmatched} giao dịch thiếu dữ liệu thị trường.",
                "{rule_violation_trades} trades break at least one hard rule; {rule_unmatched} trades lack market data.",
            ),
        ]
        sections.append(
            (
                "Kiểm tra quy tắc thị trường Việt Nam" if vi else "Vietnam market rule checks",
                "\n".join(rule_body),
            )
        )
    else:
        sections.append(
            (
                "Kiểm tra quy tắc thị trường Việt Nam" if vi else "Vietnam market rule checks",
                r(*_FINDINGS["rules_unchecked"]),
            )
        )

    # 8. findings
    levels = {"warn": "⚠", "ok": "✓", "info": "•"}
    items = [
        f"- {levels[row['level']]} " + r(*_FINDINGS[str(row["code"])])  # type: ignore[index]
        for row in sheet.tables["findings"].rows()
    ]
    sections.append(("Phát hiện" if vi else "Findings", "\n".join(items) or "-"))

    # 9. method and limits
    method = [
        r(
            "Sharpe quy năm bằng căn bậc hai của {periods_per_year} kỳ mỗi năm; PSR và DSR theo Bailey và López de Prado.",
            "Sharpe is annualised with the square root of {periods_per_year} periods per year; PSR and DSR follow Bailey and López de Prado.",
        ),
        r(
            "DSR dùng phương sai lấy mẫu của chính Sharpe làm phương sai giữa các lần thử; nếu số lần thử khai báo thấp hơn thực tế, DSR bị đánh giá cao.",
            "DSR uses the sampling variance of the reported Sharpe as the variance across trials; if the declared number of trials is below the true one, the DSR is overstated.",
        ),
        r(
            "Khoảng tin cậy dùng bootstrap khối dừng với {boot_draws} lần lấy mẫu, độ dài khối trung bình {boot_block}.",
            "Intervals use a stationary block bootstrap with {boot_draws} draws and a mean block length of {boot_block}.",
        ),
        r(
            "Chi phí theo biểu phí sàn: phí môi giới mỗi chiều và thuế bán; không mô hình hóa phí tối thiểu, trượt giá hay tác động thị trường.",
            "Costs follow the exchange fee schedule: commission per side and sale tax; minimum fees, slippage and market impact are not modelled.",
        ),
        r(
            "Giới hạn: dữ liệu đầu vào do khách hàng cung cấp và không được xác minh độc lập; đánh giá này không thể xác nhận tín hiệu chỉ dùng thông tin quá khứ; "
            "kết quả quá khứ không dự báo kết quả tương lai.",
            "Limits: inputs are supplied by the client and not independently verified; the review cannot confirm that signals used only past information; "
            "past results do not predict future results.",
        ),
    ]
    sections.append(
        (
            "Phương pháp và giới hạn" if vi else "Method and limits",
            "\n".join(f"- {m}" for m in method),
        )
    )
    return article_markdown(sheet, lang, sections, charts=charts)


# --------------------------------------------------------------------------- charts


def audit_charts(
    sheet: FactSheet, *, brand: str = "VietQuant", langs: Sequence[str] = ("vi", "en")
) -> dict[str, bytes]:
    """PNG evidence charts named ``<stem>.<lang>`` (stems in :data:`CHART_STEMS`).

    Needs matplotlib (extra ``studio`` of vietquant-agents); raises ``ImportError`` otherwise.
    """
    from vietquant.studio import charts as ch

    equity = sheet.tables["equity"]
    by_year = sheet.tables["by_year"]
    cost = sheet.tables["cost"]
    days = list(equity["date"])
    source = str(sheet.provenance.get("source", "client submission"))
    sha = str(sheet.provenance.get("data_sha256") or "")
    out: dict[str, bytes] = {}
    for lang in langs:
        vi = lang == "vi"
        meta = ch.ChartMeta(lang, sheet.as_of, source, sha, brand)
        series = {("Vốn" if vi else "Equity"): list(zip(days, equity["equity"], strict=True))}
        if any(b is not None for b in equity["benchmark"]):
            pairs = [
                (d, b) for d, b in zip(days, equity["benchmark"], strict=True) if b is not None
            ]
            series[str(sheet.value("bench_name") or "Benchmark")] = pairs
        out[f"equity.{lang}"] = ch.line_chart(
            series,
            title="Đường vốn (gốc 1)" if vi else "Equity curve (start = 1)",
            subtitle="Sau chi phí" if vi else "Net of costs",
            meta=meta,
            hlines=[1.0],
        )
        out[f"drawdown.{lang}"] = ch.line_chart(
            {("Sụt giảm" if vi else "Drawdown"): list(zip(days, equity["drawdown"], strict=True))},
            title="Sụt giảm từ đỉnh" if vi else "Drawdown from peak",
            subtitle="Khoảng cách tới đỉnh gần nhất" if vi else "Distance below the running peak",
            meta=meta,
            value_kind="pct",
        )
        if len(by_year):
            out[f"sharpe_year.{lang}"] = ch.bar_chart(
                [str(y) for y in by_year["year"]],
                [0.0 if s is None else s for s in by_year["sharpe"]],
                title="Sharpe theo năm" if vi else "Sharpe by year",
                meta=meta,
                value_kind="number",
            )
        if len(cost):
            out[f"cost.{lang}"] = ch.bar_chart(
                [f"{m}×" for m in cost["multiple"]],
                [0.0 if s is None else s for s in cost["sharpe"]],
                title="Sharpe theo mức chi phí" if vi else "Sharpe by cost level",
                subtitle="Bội số của biểu phí giả định"
                if vi
                else "Multiples of the assumed fee schedule",
                meta=meta,
                value_kind="number",
            )
        rows = [
            (sheet.facts[k].label_vi if vi else sheet.facts[k].label_en, sheet.fmt(k, lang))
            for k in ("ann_return", "sharpe", "max_dd", "psr", "dsr")
        ]
        out[f"card.{lang}"] = ch.stat_card(
            "Đánh giá độc lập chiến lược" if vi else "Independent strategy review", rows, meta=meta
        )
    return out


# --------------------------------------------------------------------------- thread + bundle

_CASE_STUDY = {
    "vi": (
        "Đánh giá ẩn danh một chiến lược: Sharpe {sharpe}. Sau khi hiệu chỉnh cho {n_trials} lần thử, "
        "xác suất Sharpe thật dương (DSR) là {dsr}.",
        "Lợi suất quy năm {ann_return}, biến động {ann_vol}, sụt giảm tối đa {max_dd}; PSR {psr}.",
        "Chi phí là điểm yếu thường gặp: gấp {cost_mult_2} lần chi phí thì Sharpe còn {sharpe_cost_2}, "
        "gấp {cost_mult_3} lần còn {sharpe_cost_3}.",
        "Kiểm tra quy tắc thị trường (lô {lot_size} cổ phiếu, biên độ giá, T+2, không bán khống): "
        "{rule_violation_trades} trên {n_trades} giao dịch vi phạm.",
        "Phương pháp: PSR và DSR theo Bailey và López de Prado, bootstrap khối {boot_draws} lần, "
        "phí {fee_commission_bps} bps mỗi chiều cộng thuế bán {fee_tax_bps} bps.",
    ),
    "en": (
        "Reviewing an anonymised strategy: Sharpe {sharpe}. After adjusting for {n_trials} trials, "
        "the probability that the true Sharpe is positive (DSR) is {dsr}.",
        "Annualised return {ann_return}, volatility {ann_vol}, maximum drawdown {max_dd}; PSR {psr}.",
        "Costs are a common weak point: at {cost_mult_2} times the costs the Sharpe is {sharpe_cost_2}, "
        "at {cost_mult_3} times it is {sharpe_cost_3}.",
        "Market rule checks ({lot_size}-share lot, price band, T+2, no short selling): "
        "{rule_violation_trades} of {n_trades} trades break a rule.",
        "Method: PSR and DSR after Bailey and López de Prado, {boot_draws} block-bootstrap draws, "
        "{fee_commission_bps} bps commission per side plus {fee_tax_bps} bps sale tax.",
    ),
}
# Chart attached to each case-study post (by position), when it was drawn.
_CASE_STUDY_IMAGES = ("card", "equity", "cost", None, None)


def _case_study(sheet: FactSheet, lang: str, charts: Collection[str] = ()) -> list[str]:
    posts = []
    word = "ảnh" if lang == "vi" else "image"
    for i, template in enumerate(_CASE_STUDY[lang]):
        if i == 2 and not sheet.value("sharpe_cost_2") and sheet.value("sharpe_cost_1") is None:
            continue
        if i == 3 and sheet.value("rules_checked") != "yes":
            continue
        post = render(template, sheet, lang)
        stem = _CASE_STUDY_IMAGES[i]
        if stem is not None and f"{stem}.{lang}" in charts:
            post += f" [{word}: {stem}.{lang}]"
        posts.append(post)
    if sheet.value("synthetic") == "yes" and posts:
        posts[0] = ("[Dữ liệu mô phỏng] " if lang == "vi" else "[Synthetic data] ") + posts[0]
    return finalize_thread(posts, lang, sheet)


def build_audit_report(
    out_dir: str | Path,
    *,
    trades: Table | str | Path | None = None,
    returns: Table | str | Path | None = None,
    dataset: MarketDataset | None = None,
    n_trials: int = 1,
    sr_variance: float | None = None,
    client: str = "",
    langs: Sequence[str] = ("vi", "en"),
    brand: str = "VietQuant",
    seed: int = 0,
) -> Path:
    """Run the audit and write a verified bundle (articles, anonymised case-study thread, charts).

    ``client`` is shown in the report title only.  Without matplotlib the charts are skipped and
    the manifest notes say so.  The bundle also carries ``rule_violations.csv`` when trades broke
    a rule.  Raises ``ValueError`` if the finished bundle does not verify.
    """
    sheet = audit(
        trades=trades,
        returns=returns,
        dataset=dataset,
        n_trials=n_trials,
        sr_variance=sr_variance,
        seed=seed,
    )
    charts: dict[str, bytes] = {}
    try:
        charts = audit_charts(sheet, brand=brand, langs=langs)
    except ImportError:
        sheet.notes.append(
            "Charts skipped: matplotlib is not installed (pip install 'vietquant-agents[studio]')."
        )
    if client:
        sheet.add("client", client, "text", label_vi="Khách hàng", label_en="Client")
        sheet.title_vi = f"{sheet.title_vi} — {client}"
        sheet.title_en = f"{sheet.title_en} — {client}"
    threads: dict[str, list[str]] = {}
    articles: dict[str, str] = {}
    for lang in langs:
        names = [stem for stem in CHART_STEMS if f"{stem}.{lang}" in charts]
        articles[lang] = audit_article(sheet, lang, charts=[f"{n}.{lang}" for n in names])
        threads[lang] = _case_study(sheet, lang, charts)
    files: dict[str, bytes | str] = {}
    violations = sheet.tables["violations"]
    if len(violations):
        files["rule_violations.csv"] = violations.to_csv() or ""
    root = write_bundle(out_dir, sheet, Draft(threads, articles), charts=charts, files=files)
    problems = verify_bundle(root)
    if problems:
        raise ValueError("audit bundle failed verification: " + "; ".join(problems))
    return root
