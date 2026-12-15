"""The trade model and statistics of one myth check: ``run_myth`` and ``run_myths``."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from vietquant import analytics
from vietquant.markets.vn import EQUITY_FEES
from vietquant.stats.distributions import t_sf
from vietquant.studio.myth.signals import MYTHS, Myth, _build, _signal_marks, _Stock, _Universe
from vietquant.studio.panel import MarketDataset
from vietquant.tables import Table

MIN_HOLD = 3
MIN_FILLS = 30
ALPHA = 0.05
CI_BLOCK_BOOT = 1000

TRADE_COLUMNS = (
    "symbol",
    "signal_date",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "hold_sessions",
    "floor_rolls",
    "gross_return",
    "net_return",
    "excess_return",
    "raw_next_return",
)
DAILY_COLUMNS = (
    "date",
    "positions",
    "portfolio",
    "universe",
    "portfolio_equity",
    "universe_equity",
)


def _costs() -> tuple[float, float]:
    buy = float(EQUITY_FEES.commission_bps) / 10_000
    sell = float(EQUITY_FEES.commission_bps + EQUITY_FEES.sell_tax_bps) / 10_000
    return buy, sell


def _outcome(
    s: _Stock, i: int, hold: int, buy: float, sell: float
) -> tuple[str, int, int, int, float, float]:
    """``(status, entry, exit, rolls, gross, net)`` for a signal at row ``i``.

    status: ``filled``, ``unfilled`` (opens at the ceiling), ``no_next`` (no later session) or
    ``unresolved`` (exit would fall after the data ends).
    """
    e = i + 1
    if e >= s.n:
        return "no_next", e, e, 0, 0.0, 0.0
    ceiling = s.ceiling[e]
    if ceiling is not None and s.open[e] >= ceiling:
        return "unfilled", e, e, 0, 0.0, 0.0
    x = e + hold - 1
    rolls = 0
    while x < s.n and s.floor[x] is not None and s.close[x] <= s.floor[x]:  # type: ignore[operator]
        x += 1
        rolls += 1
    if x >= s.n:
        return "unresolved", e, x, rolls, 0.0, 0.0
    gross = s.close[e] / s.open[e] * math.exp(s.cum[x] - s.cum[e])
    return "filled", e, x, rolls, gross - 1.0, gross * (1.0 - sell) / (1.0 + buy) - 1.0


@dataclass(frozen=True)
class MythResult:
    """Outcome of one myth test.

    ``trades`` has one row per filled trade, ``daily`` the equal-weight signal portfolio vs the
    universe, ``random_means`` the permutation distribution of the mean net return, and
    ``universe_returns`` the net returns of all fillable entries on the signal dates.
    """

    myth: Myth
    trades: Table
    stats: dict[str, Any]
    random_means: list[float]
    daily: Table
    universe_returns: tuple[float, ...] = ()


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def _cluster_ci(
    sums: list[float], counts: list[int], *, block: int, rng: random.Random, level: float
) -> tuple[float, float]:
    """Moving-block bootstrap over signal dates of the per-trade mean."""
    m = len(sums)
    block = max(1, min(block, m))
    pieces = -(-m // block)
    starts = m - block + 1
    means: list[float] = []
    for _ in range(CI_BLOCK_BOOT):
        total = n = 0.0
        taken = 0
        for _ in range(pieces):
            start = rng.randrange(starts)
            take = min(block, m - taken)
            total += sum(sums[start : start + take])
            n += sum(counts[start : start + take])
            taken += take
        means.append(total / n)
    means.sort()
    return _quantile(means, (1 - level) / 2), _quantile(means, 1 - (1 - level) / 2)


def _sharpe_block(
    returns: list[float], universe: list[float], n_trials: int
) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {
        "sharpe": None,
        "psr": None,
        "dsr": None,
        "universe_sharpe": analytics.sharpe_ratio(universe) if len(universe) > 1 else None,
        "invested_days": len(returns),
    }
    sharpe = analytics.sharpe_ratio(returns) if len(returns) > 3 else None
    out["sharpe"] = sharpe
    if sharpe is None:
        return out
    n = len(returns)
    out["psr"] = analytics.psr(returns)
    out["dsr"] = analytics.dsr(returns, max(1, n_trials), 1.0 / (n - 1))
    return out


def _verdict(stats: dict[str, Any]) -> str:
    if stats["fills"] < MIN_FILLS or stats["p_value"] is None:
        return "insufficient"
    q = stats.get("q_value")
    p = q if q is not None else stats["p_value"]
    if p < ALPHA and stats["mean_excess"] < 0:
        return "contradicted"
    if p < ALPHA and stats["mean_net"] > 0 and stats["mean_excess"] > 0:
        return "supported"
    return "no_evidence"


def _as_myth(myth: str | Myth) -> Myth:
    if isinstance(myth, Myth):
        return myth
    try:
        return MYTHS[myth]
    except KeyError:
        raise ValueError(f"unknown myth {myth!r}; choose from {', '.join(sorted(MYTHS))}") from None


def run_myth(
    dataset: MarketDataset,
    name_or_myth: str | Myth,
    *,
    hold: int = 5,
    start: date | None = None,
    end: date | None = None,
    n_random: int = 500,
    seed: int = 0,
) -> MythResult:
    """Test one myth under the VN trade model described in the module docstring.

    ``start``/``end`` bound the *signal* days (exits may use later rows).  Deterministic for a
    given ``seed``.
    """
    if hold < MIN_HOLD:
        raise ValueError(f"hold must be >= {MIN_HOLD} sessions because shares settle T+2")
    if n_random < 1:
        raise ValueError("n_random must be at least 1")
    myth = _as_myth(name_or_myth)
    universe = _build(dataset)
    marks = _signal_marks(universe, dataset, myth, start, end)
    buy, sell = _costs()

    def in_window(day: date) -> bool:
        return (start is None or day >= start) and (end is None or day <= end)

    signals: list[tuple[_Stock, int]] = []
    for symbol, flagged in marks.items():
        stock = universe.stocks[symbol]
        signals.extend(
            (stock, i) for i, on in enumerate(flagged) if on and in_window(stock.dates[i])
        )
    signals.sort(key=lambda t: (t[0].dates[t[1]], t[0].symbol))

    counts = {"filled": 0, "unfilled": 0, "no_next": 0, "unresolved": 0}
    fills: list[tuple[_Stock, int, int, int, int, float, float]] = []
    raw_signals: list[tuple[date, float]] = []
    for stock, i in signals:
        status, e, x, rolls, gross, net = _outcome(stock, i, hold, buy, sell)
        counts[status] += 1
        if status != "no_next":
            raw_signals.append((stock.dates[i], stock.chain[i + 1] - 1.0))
        if status == "filled":
            fills.append((stock, i, e, x, rolls, gross, net))

    # same-day universe of fillable entries (for excess returns and random entries)
    needed = {stock.dates[i] for stock, i, *_ in fills} | {d for d, _ in raw_signals}
    pool: dict[date, list[float]] = defaultdict(list)
    raw_pool: dict[date, list[float]] = defaultdict(list)
    for stock in universe.stocks.values():
        for i in range(stock.n - 1):
            day = stock.dates[i]
            if day not in needed:
                continue
            raw_pool[day].append(stock.chain[i + 1] - 1.0)
            status, _, _, _, _, net = _outcome(stock, i, hold, buy, sell)
            if status == "filled":
                pool[day].append(net)
    pool_mean = {d: statistics.fmean(v) for d, v in pool.items()}
    raw_mean_by_day = {d: statistics.fmean(v) for d, v in raw_pool.items()}

    rows: list[dict[str, Any]] = []
    for stock, i, e, x, rolls, gross, net in fills:
        day = stock.dates[i]
        rows.append(
            {
                "symbol": stock.symbol,
                "signal_date": day,
                "entry_date": stock.dates[e],
                "exit_date": stock.dates[x],
                "entry_price": stock.open[e],
                "exit_price": stock.close[x],
                "hold_sessions": x - e + 1,
                "floor_rolls": rolls,
                "gross_return": gross,
                "net_return": net,
                "excess_return": net - pool_mean[day],
                "raw_next_return": stock.chain[i + 1] - 1.0,
            }
        )
    trades = Table.from_rows(rows, TRADE_COLUMNS, name="myth_trades")

    nets = [r["net_return"] for r in rows]
    stats: dict[str, Any] = {
        "name": myth.name,
        "hold": hold,
        "symbols": len(universe.stocks),
        "sessions": len(universe.dates),
        "signals": len(signals),
        "fills": counts["filled"],
        "unfilled": counts["unfilled"],
        "unresolved": counts["unresolved"],
        "no_next": counts["no_next"],
        "floor_rolls": sum(r["floor_rolls"] for r in rows),
        "fill_rate": counts["filled"] / len(signals) if signals else None,
        "buy_cost": buy,
        "sell_cost": sell,
        "n_random": n_random,
        "seed": seed,
        "ci_level": 1 - ALPHA,
        "n_trials": 1,
        "q_value": None,
        "start": signals[0][0].dates[signals[0][1]] if signals else None,
        "end": signals[-1][0].dates[signals[-1][1]] if signals else None,
    }
    none_keys = (
        "mean_net mean_gross median_net hit_rate mean_excess universe_mean t_stat t_p t_excess "
        "ci_low ci_high p_value random_mean raw_mean raw_hit raw_excess signal_dates"
    ).split()
    stats.update(dict.fromkeys(none_keys))
    stats["raw_n"] = len(raw_signals)
    if raw_signals:
        stats["raw_mean"] = statistics.fmean(r for _, r in raw_signals)
        stats["raw_hit"] = sum(1 for _, r in raw_signals if r > 0) / len(raw_signals)
        stats["raw_excess"] = statistics.fmean(r - raw_mean_by_day[d] for d, r in raw_signals)

    random_means: list[float] = []
    universe_returns: tuple[float, ...] = ()
    if rows:
        stats["mean_net"] = statistics.fmean(nets)
        stats["mean_gross"] = statistics.fmean(r["gross_return"] for r in rows)
        stats["median_net"] = statistics.median(nets)
        stats["hit_rate"] = sum(1 for v in nets if v > 0) / len(nets)
        stats["mean_excess"] = statistics.fmean(r["excess_return"] for r in rows)
        stats["universe_mean"] = statistics.fmean(pool_mean[r["signal_date"]] for r in rows)

        by_date: dict[date, list[float]] = defaultdict(list)
        excess_by_date: dict[date, list[float]] = defaultdict(list)
        for r in rows:
            by_date[r["signal_date"]].append(r["net_return"])
            excess_by_date[r["signal_date"]].append(r["excess_return"])
        days = sorted(by_date)
        stats["signal_dates"] = len(days)
        stats["t_stat"], stats["t_p"] = _clustered_t([statistics.fmean(by_date[d]) for d in days])
        stats["t_excess"], _ = _clustered_t([statistics.fmean(excess_by_date[d]) for d in days])
        stats["ci_low"], stats["ci_high"] = _cluster_ci(
            [sum(by_date[d]) for d in days],
            [len(by_date[d]) for d in days],
            block=hold,
            rng=random.Random(seed * 7919 + 1),
            level=1 - ALPHA,
        )
        rng = random.Random(seed)
        plan = [(pool[d], len(by_date[d])) for d in days]
        total = len(rows)
        random_means = [
            sum(sum(rng.sample(candidates, k)) for candidates, k in plan) / total
            for _ in range(n_random)
        ]
        observed = stats["mean_net"]
        upper = (1 + sum(1 for v in random_means if v >= observed)) / (n_random + 1)
        lower = (1 + sum(1 for v in random_means if v <= observed)) / (n_random + 1)
        stats["p_value"] = min(1.0, 2.0 * min(upper, lower))
        stats["random_mean"] = statistics.fmean(random_means)
        universe_returns = tuple(v for d in days for v in pool[d])

    daily = _daily_table(universe, fills, buy, sell)
    invested = [(p, u) for _, n, p, u in _daily_returns(daily) if n > 0]
    stats.update(_sharpe_block([p for p, _ in invested], [u for _, u in invested], 1))
    stats["yearly"] = _yearly(rows)
    stats["verdict"] = _verdict(stats)
    return MythResult(myth, trades, stats, random_means, daily, universe_returns)


def _clustered_t(values: list[float]) -> tuple[float | None, float | None]:
    m = len(values)
    if m < 3:
        return None, None
    sd = statistics.stdev(values)
    mean = statistics.fmean(values)
    if sd == 0.0:
        return None, None
    t = mean / (sd / math.sqrt(m))
    return t, min(1.0, 2.0 * t_sf(abs(t), m - 1))


def _daily_table(
    universe: _Universe,
    fills: list[tuple[_Stock, int, int, int, int, float, float]],
    buy: float,
    sell: float,
) -> Table:
    if not fills:
        return Table({c: [] for c in DAILY_COLUMNS}, name="myth_daily")
    total: dict[date, float] = defaultdict(float)
    count: dict[date, int] = defaultdict(int)
    for stock, _, e, x, _, _, _ in fills:
        for k in range(e, x + 1):
            r = stock.close[e] / stock.open[e] - 1.0 if k == e else stock.chain[k] - 1.0
            if k == e:
                r = (1.0 + r) / (1.0 + buy) - 1.0
            if k == x:
                r = (1.0 + r) * (1.0 - sell) - 1.0
            total[stock.dates[k]] += r
            count[stock.dates[k]] += 1
    first, last = min(count), max(count)
    rows: list[dict[str, Any]] = []
    port = uni = 1.0
    for day in universe.dates:
        if day < first or day > last:
            continue
        p = total[day] / count[day] if day in count else 0.0
        u = universe.universe_daily.get(day, 0.0)
        port *= 1.0 + p
        uni *= 1.0 + u
        rows.append(
            {
                "date": day,
                "positions": count.get(day, 0),
                "portfolio": p,
                "universe": u,
                "portfolio_equity": port,
                "universe_equity": uni,
            }
        )
    return Table.from_rows(rows, DAILY_COLUMNS, name="myth_daily")


def _daily_returns(daily: Table) -> list[tuple[date, int, float, float]]:
    return list(
        zip(daily["date"], daily["positions"], daily["portfolio"], daily["universe"], strict=True)
    )  # type: ignore[arg-type]


def _yearly(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_year[r["signal_date"].year].append(r)
    return [
        {
            "year": year,
            "trades": len(items),
            "mean_net": statistics.fmean(r["net_return"] for r in items),
            "mean_excess": statistics.fmean(r["excess_return"] for r in items),
            "hit_rate": sum(1 for r in items if r["net_return"] > 0) / len(items),
        }
        for year, items in sorted(by_year.items())
    ]


def _apply_batch(result: MythResult, q_value: float | None, n_trials: int) -> None:
    stats = result.stats
    stats["q_value"] = q_value
    stats["n_trials"] = n_trials
    invested = [(p, u) for _, n, p, u in _daily_returns(result.daily) if n > 0]
    stats.update(_sharpe_block([p for p, _ in invested], [u for _, u in invested], n_trials))
    stats["verdict"] = _verdict(stats)


def run_myths(
    dataset: MarketDataset, names: Sequence[str | Myth] | None = None, **kw: Any
) -> list[MythResult]:
    """Run several myths and add Benjamini-Hochberg q-values (and ``n_trials`` for the DSR)."""
    chosen = list(MYTHS) if names is None else list(names)
    results = [run_myth(dataset, name, **kw) for name in chosen]
    m = len(results)
    ps = [1.0 if r.stats["p_value"] is None else r.stats["p_value"] for r in results]
    order = sorted(range(m), key=ps.__getitem__)
    q = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, ps[i] * m / rank)
        q[i] = running
    for result, value in zip(results, q, strict=True):
        _apply_batch(result, value if result.stats["p_value"] is not None else None, m)
    return results
