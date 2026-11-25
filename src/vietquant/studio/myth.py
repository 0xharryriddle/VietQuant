"""Myth checks ("Kiểm chứng huyền thoại"): test popular Vietnamese trading beliefs honestly.

Each :class:`Myth` is a claim plus a signal that flags symbols at the close of day ``t`` using only
data up to ``t``.  :func:`run_myth` turns the flags into trades under Vietnamese market rules and
asks whether they beat entries chosen at random on the same days.

Trade model (per flagged symbol and day ``t``):

* **Entry** at the *next* session's open ``e``.  When that open equals (or exceeds) the ceiling the
  order sits in the limit-up queue and is counted **unfilled** (``unfilled``), not traded.
* **T+2**: shares can be sold only from the third session, so the earliest exit is the close of the
  ``hold``-th session *counting the entry day*; ``hold >= 3``, default 5.
* **Floor exit rolls**: if the exit close equals the floor nobody can sell, so the exit rolls to the
  next session's close (repeatedly; counted in ``floor_rolls``).  A trade that cannot exit before the
  data ends is ``unresolved`` and excluded.
* **Costs**: ``vietquant.markets.vn.EQUITY_FEES`` (commission both sides, personal income tax on
  sales): ``net = gross * (1 - sell_cost) / (1 + buy_cost) - 1`` with ``buy_cost`` = commission and
  ``sell_cost`` = commission + sale tax.  ``min_commission`` and ``per_contract`` are zero for equities.

Corporate actions: signals that need price *levels* (MA cross, RSI, breakouts) use
:func:`vietquant.studio.panel.adjusted_closes` (ref-chained).  Trade returns use the actual traded
open and close and chain day-to-day moves as ``close_k / ref_k`` (ref = exchange reference price, which
exchanges already adjust on ex-rights days; previous close when absent), so a dividend ex-date
never shows up as a fake loss.  Dividend cash itself is not credited (conservative).  Ceiling/floor
flags compare the actual close with the exchange band.

Statistics: mean/median net return per trade, hit rate, excess over the same-day equal-weight
universe of *all* fillable entries on that signal date (same rules and costs); a date-clustered t-stat
(average per signal date, then t over dates); a cluster block-bootstrap CI of the per-trade mean
(blocks of dates, length ``hold``); a same-date random-entry permutation p-value (two-sided, ``n_random``
draws with the same number of entries per signal date); Benjamini-Hochberg q-values across a
:func:`run_myths` batch; the daily equal-weight signal portfolio (net of costs) with Sharpe, PSR and
DSR from :mod:`vietquant.analytics` (Sharpe measured over sessions with at least one open position;
DSR uses ``n_trials`` = myths tested and the null Sharpe variance ``1 / (n - 1)``) and a yearly
breakdown.  The raw next-session close-to-close return addresses the literal claim; it is labelled
non-tradable (it needs buying at the signal close and T+2 forbids the matching sale).

Honest limits: overlapping holds make trades dependent (the clustering by date and the block
bootstrap only partly repair that); no market impact, queue position or slippage; a symbol's "next
session" is its own next row, so suspended days are skipped; fills at the open assume a limit order
at the opening price is matched.  Signals are flagged on the exact rows in the dataset: a
custom ``Myth`` that only supplies ``signal`` is evaluated with ``dataset.until(day)`` per day
(correct but slow, quadratic); built-ins supply an O(T) vectorised ``flags``.
"""

# ruff: noqa: E501  (bilingual post/article templates and fact labels read best unwrapped)

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from vietquant import analytics
from vietquant.markets.vn import EQUITY_FEES
from vietquant.stats.distributions import t_sf
from vietquant.studio.bundle import write_bundle
from vietquant.studio.carousel import TITLE_LIMIT, Carousel, Slide, finalize_caption, utf16_len
from vietquant.studio.facts import FactSheet
from vietquant.studio.llm import LLMConfig, polish
from vietquant.studio.panel import MarketDataset, adjusted_closes
from vietquant.studio.textcheck import DISCLAIMER, finalize_thread
from vietquant.studio.writer import Draft, article_markdown, render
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


# --------------------------------------------------------------------------- universe arrays


@dataclass(slots=True)
class _Stock:
    """Per-symbol arrays, oldest first (built once per run)."""

    symbol: str
    dates: list[date]
    open: list[float]
    close: list[float]
    ceiling: list[float | None]
    floor: list[float | None]
    adj: list[float]
    volume: list[float]
    foreign_net: list[float | None]
    chain: list[float]  # close_k / reference_k (previous close when the ref is missing); [0] = 1
    cum: list[float]  # cumulative log of chain

    @property
    def n(self) -> int:
        return len(self.dates)


@dataclass(slots=True)
class _Universe:
    stocks: dict[str, _Stock]
    dates: list[date]
    universe_daily: dict[date, float]  # equal-weight mean of chain - 1 over all symbols


def _build(dataset: MarketDataset) -> _Universe:
    panel = dataset.panel
    adj = adjusted_closes(panel)
    rows: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for item in zip(
        panel["date"],
        panel["symbol"],
        panel["open"],
        panel["close"],
        panel["ref"],
        panel["ceiling"],
        panel["floor"],
        panel["volume"],
        panel["foreign_buy_value"],
        panel["foreign_sell_value"],
        strict=True,
    ):
        rows[item[1]].append(item)  # type: ignore[index]
    sums: dict[date, float] = defaultdict(float)
    counts: dict[date, int] = defaultdict(int)
    stocks: dict[str, _Stock] = {}
    for symbol, items in rows.items():
        items.sort(key=lambda t: t[0])
        closes = [float(t[3]) for t in items]
        chain = [1.0] * len(items)
        cum = [0.0] * len(items)
        for k in range(1, len(items)):
            ref = items[k][4]
            base = float(ref) if ref is not None and ref > 0 else closes[k - 1]
            chain[k] = closes[k] / base
            cum[k] = cum[k - 1] + math.log(chain[k])
            sums[items[k][0]] += chain[k] - 1.0
            counts[items[k][0]] += 1
        levels = [level for _, level in adj[symbol]]
        stocks[symbol] = _Stock(
            symbol=symbol,
            dates=[t[0] for t in items],
            open=[float(t[2]) for t in items],
            close=closes,
            ceiling=[None if t[5] is None else float(t[5]) for t in items],
            floor=[None if t[6] is None else float(t[6]) for t in items],
            adj=levels,
            volume=[float(t[7]) for t in items],
            foreign_net=[
                None if t[8] is None or t[9] is None else float(t[8]) - float(t[9]) for t in items
            ],
            chain=chain,
            cum=cum,
        )
    return _Universe(
        stocks=stocks,
        dates=dataset.dates(),
        universe_daily={d: sums[d] / counts[d] for d in counts},
    )


# --------------------------------------------------------------------------- signals (O(T) each)

FlagFn = Callable[[_Universe], dict[str, list[bool]]]


def _per_stock(rule: Callable[[_Stock], list[bool]]) -> FlagFn:
    def flags(universe: _Universe) -> dict[str, list[bool]]:
        return {symbol: rule(stock) for symbol, stock in universe.stocks.items()}

    return flags


def _ceiling_close(s: _Stock) -> list[bool]:
    return [c is not None and px >= c for px, c in zip(s.close, s.ceiling, strict=True)]


def _floor_close(s: _Stock) -> list[bool]:
    return [f is not None and px <= f for px, f in zip(s.close, s.floor, strict=True)]


def _sma(prefix: list[float], i: int, window: int) -> float:
    return (prefix[i + 1] - prefix[i + 1 - window]) / window


def _golden_cross(s: _Stock) -> list[bool]:
    out = [False] * s.n
    if s.n < 201:
        return out
    prefix = [0.0]
    for px in s.adj:
        prefix.append(prefix[-1] + px)
    for i in range(200, s.n):
        out[i] = _sma(prefix, i, 50) > _sma(prefix, i, 200) and _sma(prefix, i - 1, 50) <= _sma(
            prefix, i - 1, 200
        )
    return out


def _rsi_oversold(s: _Stock, period: int = 14, level: float = 30.0) -> list[bool]:
    out = [False] * s.n
    if s.n <= period:
        return out
    gain = loss = 0.0
    for k in range(1, period + 1):
        change = s.adj[k] - s.adj[k - 1]
        gain += max(change, 0.0)
        loss += max(-change, 0.0)
    gain /= period
    loss /= period
    for k in range(period, s.n):
        if k > period:
            change = s.adj[k] - s.adj[k - 1]
            gain = (gain * (period - 1) + max(change, 0.0)) / period
            loss = (loss * (period - 1) + max(-change, 0.0)) / period
        rsi = 100.0 if loss == 0.0 else 100.0 - 100.0 / (1.0 + gain / loss)
        out[k] = rsi < level
    return out


def _foreign_streak(s: _Stock, length: int = 3) -> list[bool]:
    out = [False] * s.n
    run = 0
    for i, net in enumerate(s.foreign_net):
        run = run + 1 if net is not None and net > 0 else 0
        out[i] = run >= length
    return out


def _volume_breakout(s: _Stock, window: int = 20, multiple: float = 2.0) -> list[bool]:
    out = [False] * s.n
    prefix = [0.0]
    for v in s.volume:
        prefix.append(prefix[-1] + v)
    peak: deque[int] = deque()  # indices with decreasing adjusted closes
    for i, px in enumerate(s.adj):
        while peak and s.adj[peak[-1]] <= px:
            peak.pop()
        peak.append(i)
        while peak[0] <= i - window:
            peak.popleft()
        if i < window:
            continue
        average = (prefix[i] - prefix[i - window]) / window  # previous sessions only
        out[i] = peak[0] == i and s.volume[i] > multiple * average > 0.0
    return out


@dataclass(frozen=True)
class Myth:
    """A named belief: ``signal(history)`` returns the symbols flagged at the last day of ``history``.

    ``flags`` is an optional vectorised form (per-symbol booleans over the symbol's rows) that
    :func:`run_myth` prefers; it must be causal (flag at row ``i`` uses rows ``<= i`` only).
    """

    name: str
    claim_vi: str
    claim_en: str
    signal: Callable[[MarketDataset], list[str]]
    flags: FlagFn | None = None


def _builtin(name: str, claim_vi: str, claim_en: str, rule: Callable[[_Stock], list[bool]]) -> Myth:
    flags = _per_stock(rule)

    def signal(history: MarketDataset) -> list[str]:
        last = history.dates()[-1]
        universe = _build(history)
        return sorted(
            symbol
            for symbol, marks in flags(universe).items()
            if marks and universe.stocks[symbol].dates[-1] == last and marks[-1]
        )

    return Myth(name, claim_vi, claim_en, signal, flags)


MYTHS: dict[str, Myth] = {
    m.name: m
    for m in (
        _builtin(
            "ceiling_follow_through",
            "Đóng cửa tím trần thì phiên sau tăng tiếp",
            "A stock that closes at the ceiling keeps rising the next session",
            _ceiling_close,
        ),
        _builtin(
            "floor_rebound",
            "Mã nằm sàn sẽ bật lại",
            "A stock that closes at the floor will rebound",
            _floor_close,
        ),
        _builtin(
            "golden_cross",
            "Giao cắt vàng (MA50 cắt lên MA200) báo hiệu xu hướng tăng",
            "A golden cross (MA50 crossing above MA200) signals an uptrend",
            _golden_cross,
        ),
        _builtin(
            "rsi_oversold",
            "RSI14 dưới 30 (quá bán) thì giá sẽ hồi phục",
            "RSI14 below 30 (oversold) means the price will rebound",
            _rsi_oversold,
        ),
        _builtin(
            "foreign_buy_streak",
            "Khối ngoại mua ròng từ 3 phiên liên tiếp thì giá sẽ tăng",
            "Foreign net buying for 3 sessions in a row lifts the price",
            _foreign_streak,
        ),
        _builtin(
            "volume_breakout",
            "Vượt đỉnh 20 phiên với khối lượng gấp đôi trung bình thì giá chạy tiếp",
            "Breaking a 20-session high on double the average volume runs further",
            _volume_breakout,
        ),
    )
}


def _signal_marks(
    universe: _Universe, dataset: MarketDataset, myth: Myth, lo: date | None, hi: date | None
) -> dict[str, list[bool]]:
    if myth.flags is not None:
        return myth.flags(universe)
    marks = {symbol: [False] * stock.n for symbol, stock in universe.stocks.items()}
    index = {symbol: {d: i for i, d in enumerate(s.dates)} for symbol, s in universe.stocks.items()}
    for day in universe.dates:
        if (lo is not None and day < lo) or (hi is not None and day > hi):
            continue
        for symbol in myth.signal(dataset.until(day)):
            position = index.get(symbol, {}).get(day)
            if position is not None:
                marks[symbol][position] = True
    return marks


# --------------------------------------------------------------------------- trade model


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
    per_period = sharpe / math.sqrt(252)
    skew = analytics.skewness(returns) or 0.0
    kurtosis = (analytics.excess_kurtosis(returns) or 0.0) + 3.0
    out["psr"] = analytics.probabilistic_sharpe_ratio(per_period, 0.0, n, skew, kurtosis)
    out["dsr"] = analytics.deflated_sharpe_ratio(
        per_period, n, skew, kurtosis, max(1, n_trials), 1.0 / (n - 1)
    )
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


# --------------------------------------------------------------------------- facts

_VERDICT_TEXT = {
    "supported": (
        "có bằng chứng thống kê (sau chi phí, so với vào lệnh ngẫu nhiên)",
        "statistically supported (after costs, versus random entries)",
    ),
    "no_evidence": ("không có bằng chứng sau chi phí", "no evidence after costs"),
    "contradicted": (
        "ngược với niềm tin: tín hiệu kém hơn vào lệnh ngẫu nhiên có ý nghĩa thống kê",
        "contradicted: the signal did significantly worse than random entries",
    ),
    "insufficient": ("chưa đủ mẫu để kết luận", "sample too small to conclude"),
}

_SHORT_VERDICT = {
    "supported": ("có bằng chứng", "supported"),
    "no_evidence": ("không có bằng chứng", "no evidence"),
    "contradicted": ("ngược niềm tin", "contradicted"),
    "insufficient": ("chưa đủ mẫu", "sample too small"),
}


def myth_facts(
    result: MythResult, dataset: MarketDataset, *, n_trials: int | None = None
) -> FactSheet:
    """Fact sheet for one result; ``n_trials`` (default: the batch size) feeds the DSR."""
    stats = result.stats
    trials = max(1, n_trials if n_trials is not None else stats["n_trials"])
    if trials != stats["n_trials"]:
        invested = [(p, u) for _, n, p, u in _daily_returns(result.daily) if n > 0]
        stats.update(_sharpe_block([p for p, _ in invested], [u for _, u in invested], trials))
        stats["n_trials"] = trials
        stats["verdict"] = _verdict(stats)
    myth = result.myth
    dates = dataset.dates()
    synthetic = dataset.meta.get("source") == "synthetic"
    sheet = FactSheet(
        "myth",
        dates[-1],
        _SYNTHETIC_PREFIX["vi"] * synthetic + f"Kiểm chứng huyền thoại: {myth.claim_vi}",
        _SYNTHETIC_PREFIX["en"] * synthetic + f"Myth check: {myth.claim_en}",
    )
    add = sheet.add
    add("name", myth.name, "text")
    add("claim_vi", myth.claim_vi, "text", label_vi="Niềm tin", label_en="Claim")
    add("claim_en", myth.claim_en, "text", label_vi="Niềm tin", label_en="Claim")
    add("symbols", stats["symbols"], "int", label_vi="Số mã", label_en="Symbols")
    add("sessions", stats["sessions"], "int", label_vi="Số phiên", label_en="Sessions")
    add("start", stats["start"], "date", label_vi="Tín hiệu đầu tiên", label_en="First signal")
    add("end", stats["end"], "date", label_vi="Tín hiệu cuối cùng", label_en="Last signal")
    add("hold_min", MIN_HOLD, "int", label_vi="Giữ tối thiểu (T+2)", label_en="Minimum hold (T+2)")
    add("hold", stats["hold"], "int", label_vi="Số phiên giữ", label_en="Sessions held")
    add("buy_cost", stats["buy_cost"], "pct", label_vi="Chi phí mua", label_en="Buy cost")
    add(
        "sell_cost",
        stats["sell_cost"],
        "pct",
        label_vi="Chi phí bán + thuế",
        label_en="Sell cost + tax",
    )
    add("signals", stats["signals"], "int", label_vi="Số tín hiệu", label_en="Signals")
    add("fills", stats["fills"], "int", label_vi="Lệnh khớp", label_en="Filled trades")
    add(
        "fill_rate",
        stats["fill_rate"],
        "pct",
        decimals=1,
        label_vi="Tỷ lệ khớp",
        label_en="Fill rate",
    )
    add(
        "unfilled",
        stats["unfilled"],
        "int",
        label_vi="Không khớp (trần)",
        label_en="Unfilled (ceiling)",
    )
    add(
        "unresolved",
        stats["unresolved"],
        "int",
        label_vi="Chưa thoát được",
        label_en="Unresolved exits",
    )
    add(
        "dropped",
        stats["no_next"] + stats["unresolved"],
        "int",
        label_vi="Tín hiệu bị bỏ (quá gần cuối dữ liệu)",
        label_en="Signals dropped (too close to data end)",
    )
    add(
        "floor_rolls",
        stats["floor_rolls"],
        "int",
        label_vi="Lùi thoát vì sàn",
        label_en="Floor exit rolls",
    )
    add(
        "mean_net",
        stats["mean_net"],
        "pct",
        label_vi="Lợi suất ròng TB/lệnh",
        label_en="Mean net return per trade",
    )
    add("median_net", stats["median_net"], "pct", label_vi="Trung vị", label_en="Median net return")
    add("hit_rate", stats["hit_rate"], "pct", decimals=1, label_vi="Tỷ lệ lãi", label_en="Hit rate")
    add(
        "mean_excess",
        stats["mean_excess"],
        "pct",
        label_vi="Vượt thị trường cùng ngày",
        label_en="Excess vs same-day universe",
    )
    add(
        "ci_level",
        stats["ci_level"],
        "pct",
        decimals=0,
        label_vi="Mức tin cậy",
        label_en="Confidence level",
    )
    add("ci_low", stats["ci_low"], "pct", label_vi="CI dưới", label_en="CI low")
    add("ci_high", stats["ci_high"], "pct", label_vi="CI trên", label_en="CI high")
    add(
        "n_random",
        stats["n_random"],
        "int",
        label_vi="Số lần vào ngẫu nhiên",
        label_en="Random-entry draws",
    )
    add(
        "random_mean",
        stats["random_mean"],
        "pct",
        label_vi="TB vào ngẫu nhiên",
        label_en="Random-entry mean",
    )
    add(
        "p_value",
        stats["p_value"],
        "ratio",
        decimals=3,
        label_vi="p-value hoán vị",
        label_en="Permutation p-value",
    )
    add("t_stat", stats["t_stat"], "number", label_vi="t theo ngày", label_en="Date-clustered t")
    if stats.get("q_value") is not None:
        add(
            "q_value",
            stats["q_value"],
            "ratio",
            decimals=3,
            label_vi="q-value (BH)",
            label_en="BH q-value",
        )
    add(
        "raw_mean",
        stats["raw_mean"],
        "pct",
        label_vi="Đóng cửa phiên sau (không giao dịch được)",
        label_en="Next-close return (not tradable)",
    )
    add(
        "raw_excess",
        stats["raw_excess"],
        "pct",
        label_vi="Chênh lệch so với thị trường (không giao dịch được)",
        label_en="Next-close excess (not tradable)",
    )
    add(
        "raw_hit",
        stats["raw_hit"],
        "pct",
        decimals=1,
        label_vi="Tỷ lệ tăng phiên sau",
        label_en="Share rising next session",
    )
    add(
        "sharpe",
        stats["sharpe"],
        "number",
        label_vi="Sharpe danh mục tín hiệu",
        label_en="Signal portfolio Sharpe",
    )
    add(
        "universe_sharpe",
        stats["universe_sharpe"],
        "number",
        label_vi="Sharpe thị trường",
        label_en="Universe Sharpe",
    )
    add("psr", stats["psr"], "ratio", label_vi="PSR", label_en="PSR")
    add("dsr", stats["dsr"], "ratio", label_vi="DSR", label_en="DSR")
    add("n_trials", trials, "int", label_vi="Số giả thuyết đã thử", label_en="Hypotheses tested")
    verdict_vi, verdict_en = _VERDICT_TEXT[stats["verdict"]]
    add("verdict_vi", verdict_vi, "text", label_vi="Kết luận", label_en="Verdict")
    add("verdict_en", verdict_en, "text", label_vi="Kết luận", label_en="Verdict")
    if len(result.daily):
        equity = list(result.daily["portfolio_equity"])
        low = min(range(len(equity)), key=equity.__getitem__)
        add(
            "equity_end",
            equity[-1],
            "ratio",
            label_vi="Đường vốn tín hiệu",
            label_en="Signal equity",
        )
        add("equity_low", equity[low], "ratio", label_vi="Đáy đường vốn", label_en="Equity low")
        add("equity_low_date", result.daily["date"][low], "date")
        add(
            "universe_end",
            result.daily["universe_equity"][-1],
            "ratio",
            label_vi="Đường vốn toàn thị trường",
            label_en="Universe equity",
        )

    yearly = stats["yearly"]
    add("years_total", len(yearly), "int", label_vi="Số năm có lệnh", label_en="Years with trades")
    add(
        "years_pos",
        sum(1 for y in yearly if y["mean_net"] > 0),
        "int",
        label_vi="Số năm lãi ròng",
        label_en="Years with positive net return",
    )
    for n, y in enumerate(yearly, 1):
        add(f"yr{n}_label", str(y["year"]), "text")
        add(f"yr{n}_trades", y["trades"], "int")
        add(f"yr{n}_mean", y["mean_net"], "pct")
        add(f"yr{n}_excess", y["mean_excess"], "pct")
        add(f"yr{n}_hit", y["hit_rate"], "pct", decimals=1)
    sheet.tables["yearly"] = Table.from_rows(
        [{**y, "year": str(y["year"])} for y in yearly],
        ("year", "trades", "mean_net", "mean_excess", "hit_rate"),
        name="yearly",
    )
    sheet.notes += [
        f"Myth: {myth.name}. Signal flagged at the close of day t using data up to t.",
        "Entry at the next session's open; unfilled when that open equals the ceiling; "
        "T+2 so the exit is the close of the hold-th session counting the entry day "
        "(minimum 3); an exit close at the floor rolls to the next session.",
        "Costs: EQUITY_FEES, 15 bps commission per side plus 10 bps sale tax.",
        "Returns chain close/ref per day (ref adjusted on ex-rights days), so dividends do not "
        "create fake losses; signals needing price levels use ref-chained adjusted closes.",
        "Excess = net return minus the mean net return of all fillable entries on the same "
        "signal date. Permutation p-value: two-sided, same-date random entries, same count per day.",
        "Date-clustered t averages trades per signal date first; the CI is a block bootstrap "
        "over dates of the per-trade mean.",
        "Sharpe/PSR/DSR: equal-weight daily portfolio of open signal trades, net of costs, over "
        "sessions with at least one position; DSR deflates by the number of hypotheses tested.",
        "Next-session close-to-close return is shown for the literal claim only; it cannot be "
        "traded (T+2).",
        f"Seed {stats['seed']}; data source: {dataset.meta.get('source', 'unknown')}.",
    ]
    if dataset.meta.get("source") == "synthetic":
        sheet.notes.append(
            "The dataset is synthetic: results illustrate the method, not the market."
        )
    sheet.provenance.update(
        {
            "data_sha256": dataset.sha256(),
            "source": dataset.meta.get("source", ""),
            "verdict": stats["verdict"],
            "seed": stats["seed"],
        }
    )
    return sheet


# --------------------------------------------------------------------------- posts / article

_POSTS: dict[str, list[str]] = {
    "vi": [
        "Kiểm chứng huyền thoại: “{claim_vi}”.\n\nThử trên {symbols} mã, {sessions} phiên theo "
        "luật giao dịch thực tế của Việt Nam. Kết quả ở dưới. "
        "[ảnh: summary.vi]",
        "Cách thử: có tín hiệu cuối phiên thì vào lệnh ở giá mở cửa phiên sau. Nếu mở cửa đã "
        "ở giá trần thì tính là không khớp.",
        "Cổ phiếu về tài khoản theo T+2, nên giữ tối thiểu {hold_min} phiên (tính cả phiên vào "
        "lệnh). Ở đây giữ {hold} phiên rồi thoát ở giá đóng cửa; nằm sàn thì lùi sang phiên sau.",
        "Chi phí tính đủ: {buy_cost} khi mua, {sell_cost} khi bán (gồm thuế). {signals} tín "
        "hiệu: {fills} khớp ({fill_rate}), {unfilled} không khớp vì mở cửa ở trần, {dropped} bỏ vì quá gần cuối dữ liệu.",
        "Lợi suất ròng trung bình mỗi lệnh {mean_net:+}, trung vị {median_net:+}, tỷ lệ lệnh có "
        "lãi {hit_rate}. Khoảng tin cậy {ci_level}: {ci_low:+} đến {ci_high:+}. [ảnh: trades.vi]",
        "So với vào lệnh ngẫu nhiên cùng ngày, cùng số lệnh ({n_random} lần): trung bình ngẫu "
        "nhiên {random_mean:+}. Chênh lệch {mean_excess:+}, p-value hoán vị {p_value}, "
        "t theo ngày {t_stat}. [ảnh: random.vi]",
        "Còn nguyên văn niềm tin, tức đóng cửa phiên sau so với phiên tín hiệu? Trung bình "
        "{raw_mean:+}, {raw_hit} số mã tăng. Nhưng không giao dịch được: T+2 chặn việc bán ở phiên sau.",
        "Theo năm: {years_pos} trên {years_total} năm có lợi suất ròng trung bình dương. [ảnh: yearly.vi]",
        "Kết luận thống kê: {verdict_vi}. Danh mục tín hiệu có Sharpe {sharpe} (thị trường "
        "{universe_sharpe}), PSR {psr}, DSR {dsr} (số giả thuyết đã thử: {n_trials}). [ảnh: equity.vi]",
        "Giới hạn: tín hiệu chồng lấn nên mẫu độc lập ít hơn số lệnh; mô hình bỏ qua trượt giá "
        "và hàng chờ khớp; dữ liệu quá khứ không nói trước tương lai.",
    ],
    "en": [
        "Myth check: “{claim_en}”.\n\nTested on {symbols} stocks over {sessions} sessions "
        "under real Vietnamese trading rules. Results below. [image: summary.en]",
        "Design: a signal at the close means entering at the next session's open. If that open "
        "is already at the ceiling the order counts as unfilled.",
        "Shares settle T+2, so every trade is held at least {hold_min} sessions (entry day "
        "included). Here: {hold} sessions, exit at the close; a close at the floor rolls to the "
        "next session.",
        "Full costs: {buy_cost} to buy, {sell_cost} to sell (tax included). {signals} signals: "
        "{fills} filled ({fill_rate}), {unfilled} unfilled (open at ceiling), {dropped} dropped (too close to data end).",
        "Mean net return per trade {mean_net:+}, median {median_net:+}, hit rate {hit_rate}. "
        "{ci_level} confidence interval: {ci_low:+} to {ci_high:+}. [image: trades.en]",
        "Versus random entries on the same days, same number of trades ({n_random} draws): "
        "random mean {random_mean:+}. Gap {mean_excess:+}, permutation p-value {p_value}, "
        "date-clustered t {t_stat}. [image: random.en]",
        "And the literal claim, next close versus the signal day's close? Mean {raw_mean:+}, "
        "{raw_hit} of signals rose. Not tradable: T+2 does not let you sell right away.",
        "By year: net return was positive in {years_pos} of {years_total} years. "
        "[image: yearly.en]",
        "Statistical verdict: {verdict_en}. The signal portfolio has Sharpe {sharpe} (universe "
        "{universe_sharpe}), PSR {psr}, DSR {dsr} (hypotheses tested: {n_trials}). [image: equity.en]",
        "Caveats: signals overlap, so independent samples are fewer than trades; the model "
        "ignores slippage and queue position; past data does not predict the future.",
    ],
}
_Q_POST = {
    "vi": "Hiệu chỉnh nhiều giả thuyết (Benjamini-Hochberg): q-value {q_value}.",
    "en": "Multiple-testing adjustment (Benjamini-Hochberg): q-value {q_value}.",
}
_CHART_MARK = ("[ảnh:", "[image:")


def _with_charts(sheet: FactSheet) -> bool:
    return bool(sheet.provenance.get("charts", True))


def myth_posts(sheet: FactSheet, lang: str) -> list[str]:
    """Template posts (unfinalized): claim, design, result, versus random, verdict, caveats."""
    if lang not in _POSTS:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    posts = [render(template, sheet, lang) for template in _POSTS[lang]]
    if "q_value" in sheet.facts:
        posts.insert(-1, render(_Q_POST[lang], sheet, lang))
    if not _with_charts(sheet):
        posts = [_strip_marker(p) for p in posts]
    if sheet.provenance.get("source") == "synthetic":
        posts[0] = _SYNTHETIC_PREFIX[lang] + posts[0]
    return posts


_SYNTHETIC_PREFIX = {"vi": "[Dữ liệu mô phỏng] ", "en": "[Synthetic data] "}
_SYNTHETIC_SECTION = {
    "vi": (
        "Lưu ý về dữ liệu",
        "Dữ liệu trong bài là dữ liệu mô phỏng, không phải thị trường thật; kết quả chỉ minh họa "
        "phương pháp.",
    ),
    "en": (
        "Data notice",
        "The data in this article is synthetic, not the real market; results only illustrate the "
        "method.",
    ),
}


def _strip_marker(post: str) -> str:
    for mark in _CHART_MARK:
        if mark in post:
            post = post[: post.index(mark)]
    return post.rstrip()


_SECTIONS: dict[str, list[tuple[str, str]]] = {
    "vi": [
        ("Niềm tin cần kiểm chứng", "“{claim_vi}”. Bài này chỉ đo thống kê trên dữ liệu quá khứ."),
        (
            "Thiết kế phép thử",
            "Tín hiệu được xác định ở giá đóng cửa của một phiên, chỉ dùng dữ liệu đến hết phiên "
            "đó. Lệnh vào ở giá mở cửa phiên kế tiếp; nếu giá mở cửa đã bằng giá trần thì lệnh "
            "chờ mua không khớp và bị loại khỏi mẫu. Cổ phiếu về tài khoản theo T+2 nên mỗi lệnh "
            "giữ tối thiểu {hold_min} phiên tính cả phiên vào lệnh; ở đây giữ {hold} phiên và "
            "thoát ở giá đóng cửa. Nếu giá đóng cửa ngày thoát nằm sàn thì không bán được, lệnh "
            "thoát lùi sang phiên sau. Chi phí: {buy_cost} chiều mua, {sell_cost} chiều bán "
            "(gồm thuế thu nhập cá nhân). Lợi suất tính theo giá đóng cửa so với giá tham chiếu "
            "từng ngày nên ngày giao dịch không hưởng quyền không tạo ra lỗ hay lãi giả.",
        ),
        (
            "Dữ liệu và mẫu",
            "{symbols} mã, {sessions} phiên. Có {signals} tín hiệu từ {start} đến {end}: "
            "{fills} khớp ({fill_rate}), {unfilled} không khớp vì mở cửa ở giá trần, {dropped} "
            "bị bỏ vì quá gần cuối dữ liệu (chưa có phiên vào lệnh hoặc chưa thoát được). "
            "{floor_rolls} lần thoát phải lùi vì nằm sàn.",
        ),
        (
            "Kết quả sau chi phí",
            "Lợi suất ròng trung bình mỗi lệnh {mean_net:+}, trung vị {median_net:+}, tỷ lệ lệnh "
            "có lãi {hit_rate}. Khoảng tin cậy {ci_level} (bootstrap theo khối ngày) của mức "
            "trung bình: {ci_low:+} đến {ci_high:+}. So với toàn bộ thị trường cùng ngày tín "
            "hiệu, chênh lệch trung bình là {mean_excess:+}.",
        ),
        (
            "So với vào lệnh ngẫu nhiên",
            "Với cùng số lệnh mỗi ngày nhưng chọn mã ngẫu nhiên ({n_random} lần mô phỏng), lợi "
            "suất ròng trung bình là {random_mean:+}. p-value hoán vị hai phía: {p_value}. "
            "t-stat gom theo ngày tín hiệu: {t_stat}.",
        ),
        (
            "Còn nguyên văn niềm tin?",
            "Nếu chỉ đo đóng cửa phiên sau so với đóng cửa phiên tín hiệu: trung bình {raw_mean:+}, "
            "chênh lệch so với thị trường cùng ngày {raw_excess:+}, {raw_hit} số tín hiệu tăng. "
            "Đây là số không giao dịch được: phải mua đúng giá đóng cửa phiên tín hiệu và T+2 "
            "không cho bán ở phiên sau. Chỉ dùng để đối chiếu với câu chữ của niềm tin.",
        ),
        (
            "Theo từng năm",
            "{years_pos} trên {years_total} năm có lợi suất ròng trung bình dương.\n\n"
            "| Năm | Số lệnh | Lợi suất ròng | Vượt thị trường | Tỷ lệ lãi |\n|---|---|---|---|---|\n"
            "{year_rows}",
        ),
        (
            "Danh mục tín hiệu",
            "Danh mục chia đều cho các lệnh đang mở, đã trừ chi phí: Sharpe {sharpe} so với "
            "{universe_sharpe} của toàn thị trường trong cùng các phiên. PSR {psr}; DSR {dsr} "
            "(số giả thuyết đã thử: {n_trials}).{q_sentence}",
        ),
        ("Kết luận thống kê", "{verdict_vi}."),
        (
            "Giới hạn",
            "Các lệnh chồng lấn theo thời gian nên số mẫu độc lập ít hơn số lệnh. Mô hình không "
            "có trượt giá, hàng chờ khớp hay tác động giá; lệnh mở cửa được coi là khớp ở giá "
            "mở cửa. Cổ tức tiền mặt không được cộng vào lợi suất. Kết quả quá khứ chỉ mô tả "
            "dữ liệu đã có và không nói trước tương lai.",
        ),
    ],
    "en": [
        ("The claim", "“{claim_en}”. This article measures statistics on past data only."),
        (
            "Test design",
            "The signal is decided at one session's close using data up to that close. The "
            "order enters at the next session's open; if that open equals the ceiling the buy "
            "order sits in the queue, counts as unfilled and is dropped from the sample. Shares "
            "settle T+2, so each trade is held at least {hold_min} sessions counting the entry "
            "day; here {hold} sessions with the exit at the close. If the exit day closes at "
            "the floor nobody can sell, so the exit rolls to the next session. Costs: {buy_cost} "
            "to buy and {sell_cost} to sell (personal income tax included). Returns chain each "
            "day's close against its reference price, so ex-rights days create no fake gain or "
            "loss.",
        ),
        (
            "Data and sample",
            "{symbols} stocks, {sessions} sessions. {signals} signals from {start} to {end}: "
            "{fills} filled ({fill_rate}), {unfilled} unfilled because the open was at the "
            "ceiling, {dropped} dropped because they sit too close to the end of the data (no "
            "next session or no exit yet). {floor_rolls} exits rolled because of a floor close.",
        ),
        (
            "Results after costs",
            "Mean net return per trade {mean_net:+}, median {median_net:+}, hit rate "
            "{hit_rate}. The {ci_level} confidence interval of the mean (block bootstrap over "
            "dates): {ci_low:+} to {ci_high:+}. Against all stocks on the same signal days the "
            "mean gap is {mean_excess:+}.",
        ),
        (
            "Versus random entries",
            "With the same number of trades per day but random stocks ({n_random} simulations) "
            "the mean net return is {random_mean:+}. Two-sided permutation p-value: {p_value}. "
            "Date-clustered t-statistic: {t_stat}.",
        ),
        (
            "The literal claim",
            "Measuring only the next close against the signal day's close: mean {raw_mean:+}, "
            "gap to the same-day market {raw_excess:+}, {raw_hit} of signals rose. This number "
            "is not tradable: it would need a buy exactly at the signal close and T+2 forbids "
            "selling the next session. It only checks the wording of the claim.",
        ),
        (
            "By year",
            "Mean net return was positive in {years_pos} of {years_total} years.\n\n"
            "| Year | Trades | Net return | Excess | Hit rate |\n|---|---|---|---|---|\n"
            "{year_rows}",
        ),
        (
            "Signal portfolio",
            "Equal-weight portfolio of open trades, net of costs: Sharpe {sharpe} against "
            "{universe_sharpe} for the whole market over the same sessions. PSR {psr}; DSR {dsr} "
            "(hypotheses tested: {n_trials}).{q_sentence}",
        ),
        ("Statistical verdict", "{verdict_en}."),
        (
            "Caveats",
            "Trades overlap in time, so independent samples are fewer than trades. The model has "
            "no slippage, queue position or market impact; orders at the open are assumed "
            "filled at the open price. Cash dividends are not added to returns. Past results "
            "describe existing data and do not predict the future.",
        ),
    ],
}
_Q_SENTENCE = {
    "vi": " Sau hiệu chỉnh nhiều giả thuyết (Benjamini-Hochberg), q-value là {q_value}.",
    "en": " After multiple-testing adjustment (Benjamini-Hochberg) the q-value is {q_value}.",
}


def myth_article(sheet: FactSheet, lang: str) -> str:
    """Markdown article via :func:`vietquant.studio.writer.article_markdown`."""
    if lang not in _SECTIONS:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    rows = "\n".join(
        render(
            f"| {{yr{n}_label}} | {{yr{n}_trades}} | {{yr{n}_mean:+}} | {{yr{n}_excess:+}} "
            f"| {{yr{n}_hit}} |",
            sheet,
            lang,
        )
        for n in range(1, int(sheet.value("years_total")) + 1)
    )
    q_sentence = render(_Q_SENTENCE[lang], sheet, lang) if "q_value" in sheet.facts else ""
    sections = [
        (
            heading,
            render(
                body.replace("{year_rows}", rows).replace("{q_sentence}", q_sentence), sheet, lang
            ),
        )
        for heading, body in _SECTIONS[lang]
    ]
    if sheet.provenance.get("source") == "synthetic":
        sections.insert(0, _SYNTHETIC_SECTION[lang])
    made = sheet.provenance.get("charts")
    charts = (
        []
        if made is not None and not made
        else [n for n in (made or [f"{b}.{lang}" for b in _CHARTS]) if n.endswith(f".{lang}")]
    )
    return article_markdown(sheet, lang, sections, charts=charts)


# --------------------------------------------------------------------------- charts

_CHARTS = ("summary", "trades", "random", "equity", "yearly")


def myth_charts(
    result: MythResult,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, bytes]:
    """PNG charts named ``<base>.<lang>`` (file ``charts/<base>.<lang>.png``): summary card, trade-return histogram with the
    universe outline, random-entry means with the observed mean, equity curves and yearly bars.

    Raises ``ImportError`` (naming the ``studio`` extra) when matplotlib is missing.
    """
    from vietquant.studio import formats
    from vietquant.studio.charts import ChartMeta, bar_chart, histogram, stat_card

    stats = result.stats
    out: dict[str, bytes] = {}
    nets = list(result.trades["net_return"]) if len(result.trades) else []
    daily = result.daily
    for lang in langs:
        vi = lang == "vi"
        meta = ChartMeta(
            lang=lang,
            as_of=sheet.as_of,
            source=str(sheet.provenance.get("source", "")),
            data_sha256=str(sheet.provenance.get("data_sha256", "")),
            brand=brand,
        )
        claim = result.myth.claim_vi if vi else result.myth.claim_en
        verdict = _SHORT_VERDICT[sheet.provenance["verdict"]][0 if vi else 1]

        def f(key: str, signed: bool = False, _lang: str = lang) -> str:
            return sheet.fmt(key, _lang, signed=signed)

        rows = [
            (
                "Lợi suất ròng TB/lệnh" if vi else "Mean net return/trade",
                f("mean_net", True),
            ),
            ("Vào ngẫu nhiên" if vi else "Random entries", f("random_mean", True)),
            ("p-value hoán vị" if vi else "Permutation p-value", f("p_value")),
            ("Số lệnh khớp" if vi else "Filled trades", f("fills")),
            ("Kết luận" if vi else "Verdict", verdict),
        ]
        out[f"summary.{lang}"] = stat_card(
            claim, rows, subtitle="Kiểm chứng huyền thoại" if vi else "Myth check", meta=meta
        )
        if nets:
            out[f"trades.{lang}"] = histogram(
                nets,
                title="Lợi suất ròng mỗi lệnh" if vi else "Net return per trade",
                subtitle=claim,
                meta=meta,
                markers={("Trung bình" if vi else "Mean"): stats["mean_net"]},
                reference=list(result.universe_returns) or None,
            )
        if result.random_means:
            out[f"random.{lang}"] = histogram(
                result.random_means,
                title="Vào lệnh ngẫu nhiên cùng ngày" if vi else "Random entries on the same days",
                subtitle=(
                    "Phân phối lợi suất trung bình; vạch là tín hiệu thật"
                    if vi
                    else "Distribution of the mean return; the marker is the real signal"
                ),
                meta=meta,
                markers={("Tín hiệu" if vi else "Signal"): stats["mean_net"]},
            )
        if len(daily):
            dates = list(daily["date"])
            sig_name = "Danh mục tín hiệu" if vi else "Signal portfolio"
            uni_name = "Toàn thị trường" if vi else "Universe"
            out[f"equity.{lang}"] = formats.annotated_line(
                _frame(sheet, lang, brand, **_equity_titles(sheet, lang)),
                {
                    sig_name: list(zip(dates, daily["portfolio_equity"], strict=True)),
                    uni_name: list(zip(dates, daily["universe_equity"], strict=True)),
                },
                highlight=sig_name,
                annotations=[
                    formats.Annotation(
                        sheet.value("equity_low_date"),
                        ("Đáy " if vi else "Low ") + sheet.fmt("equity_low", lang),
                    )
                ],
                value_kind="ratio",
                hlines=[1.0],
            )
        yearly = stats["yearly"]
        if yearly:
            out[f"yearly.{lang}"] = bar_chart(
                [str(y["year"]) for y in yearly],
                [y["mean_net"] for y in yearly],
                title="Lợi suất ròng trung bình theo năm" if vi else "Mean net return by year",
                subtitle=claim,
                meta=meta,
            )
    return out


# --------------------------------------------------------------------------- formats helpers

_KICKER = {"vi": "KIỂM CHỨNG", "en": "MYTH CHECK"}
_NOTE = {
    "vi": "Thống kê phương pháp, không phải khuyến nghị",
    "en": "Method and statistics, not a recommendation",
}
_SHORT_BELIEF = {
    "ceiling_follow_through": (("Tăng tiếp", "Keeps rising")),
    "floor_rebound": (("Bật lại", "Rebounds")),
    "golden_cross": (("Xu hướng tăng", "Uptrend")),
    "rsi_oversold": (("Hồi phục", "Rebounds")),
    "foreign_buy_streak": (("Giá tăng", "Price rises")),
    "volume_breakout": (("Chạy tiếp", "Runs further")),
}


def _frame(sheet: FactSheet, lang: str, brand: str, **kw: str) -> Any:
    from vietquant.studio.formats import Frame

    kicker = kw.pop("kicker", _KICKER[lang])
    if sheet.provenance.get("source") == "synthetic":
        kicker = f"{_SYNTHETIC_PREFIX[lang]}{kicker}".strip()
    return Frame(
        lang=lang,
        as_of=sheet.as_of,
        source=str(sheet.provenance.get("source") or "dataset"),
        data_sha256=str(sheet.provenance.get("data_sha256", "")),
        brand=brand,
        kicker=kicker,
        **kw,
    )


def _equity_titles(sheet: FactSheet, lang: str) -> dict[str, str]:
    template = (
        "Đường vốn: tín hiệu {equity_end}, thị trường {universe_end}"
        if lang == "vi"
        else "Signal equity {equity_end} versus universe {universe_end}"
    )
    return {
        "title": render(template, sheet, lang),
        "subtitle": (sheet.value("claim_vi") if lang == "vi" else sheet.value("claim_en")),
        "note": _NOTE[lang],
    }


# --------------------------------------------------------------------------- carousel

_DESIGN_HEAD = {"vi": ("Bước", "Quy tắc"), "en": ("Step", "Rule")}
_DESIGN_ROWS = {
    "vi": (
        ("Tín hiệu", "cuối phiên t"),
        ("Vào lệnh", "mở cửa t+1; mở ở trần thì không khớp"),
        ("Giữ", "{hold} phiên, tối thiểu {hold_min} (T+2)"),
        ("Chi phí", "{buy_cost} mua, {sell_cost} bán và thuế"),
        ("Mẫu", "{signals} tín hiệu, {fills} khớp"),
    ),
    "en": (
        ("Signal", "close of day t"),
        ("Entry", "open of t+1; unfilled if it opens at the ceiling"),
        ("Hold", "{hold} sessions, at least {hold_min} (T+2)"),
        ("Costs", "{buy_cost} to buy, {sell_cost} to sell with tax"),
        ("Sample", "{signals} signals, {fills} filled"),
    ),
}
_TITLES = {
    "vi": {
        "design": "Thử theo luật giao dịch thật của Việt Nam",
        "random": "So với vào lệnh ngẫu nhiên cùng ngày",
        "yearly": "Lợi suất ròng trung bình theo năm",
        "verdict": "Kết luận thống kê",
        "closing": "Cách đọc kết quả",
    },
    "en": {
        "design": "Tested under real Vietnamese trading rules",
        "random": "Versus random entries on the same days",
        "yearly": "Mean net return by year",
        "verdict": "Statistical verdict",
        "closing": "How to read the result",
    },
}
_CLOSING = {
    "vi": (
        "Tín hiệu cuối phiên, vào lệnh ở giá mở cửa phiên sau",
        "T+2: giữ tối thiểu {hold_min} phiên; nằm sàn thì lùi thoát",
        "Chi phí: {buy_cost} mua, {sell_cost} bán và thuế",
        "Đối chứng: {n_random} lần vào lệnh ngẫu nhiên cùng ngày",
        "Dữ liệu quá khứ, không nói trước tương lai",
    ),
    "en": (
        "Signal at the close, entry at the next session's open",
        "T+2: held at least {hold_min} sessions; a floor close rolls the exit",
        "Costs: {buy_cost} to buy, {sell_cost} to sell with tax",
        "Control: {n_random} random-entry draws on the same days",
        "Past data does not predict the future",
    ),
}
_VERDICT_TONE = {
    "supported": "up",
    "no_evidence": "neutral",
    "contradicted": "down",
    "insufficient": "neutral",
}
_TAGS = {
    "vi": ("#chungkhoan", "#kiemchung", "#dulieu"),
    "en": ("#stocks", "#mythbusting", "#data"),
}


def myth_carousel(
    result: MythResult, sheet: FactSheet, lang: str, *, brand: str = "VietQuant"
) -> Carousel:
    """TikTok carousel (1080x1920 JPEG): versus cover, design, versus random, equity, yearly
    table, verdict, closing; caption gated by :func:`vietquant.studio.carousel.finalize_caption`.

    Raises ``ImportError`` (naming the ``studio`` extra) when matplotlib is missing.
    """
    from vietquant.studio import formats

    if lang not in _TITLES:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"
    story = formats.STORY
    claim = str(sheet.value("claim_vi" if vi else "claim_en"))
    verdict_key = str(sheet.provenance["verdict"])
    short_verdict = _SHORT_VERDICT[verdict_key][0 if vi else 1]
    belief = _SHORT_BELIEF.get(result.myth.name, ("Có lãi", "Profitable"))[0 if vi else 1]

    def f(key: str, signed: bool = False) -> str:
        return sheet.fmt(key, lang, signed=signed)

    def joined(*parts: str) -> str:
        return "\n".join(p for p in parts if p)

    titles = _TITLES[lang]
    plan: list[tuple[str, dict[str, str], Any, str]] = []

    left = ("Niềm tin" if vi else "Belief", belief, claim)
    right = (
        "Dữ liệu" if vi else "Data",
        f("mean_net", True),
        "lợi suất ròng TB/lệnh sau chi phí" if vi else "mean net return per trade after costs",
    )
    plan.append(
        (
            "cover",
            {"title": claim, "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.versus(
                fr, left=left, right=right, verdict=short_verdict, canvas=story, fmt="jpeg"
            ),
            joined(*left, *right, short_verdict),
        )
    )

    design_rows = [[a, render(b, sheet, lang)] for a, b in _DESIGN_ROWS[lang]]
    design_cols = [formats.Column(h, "text") for h in _DESIGN_HEAD[lang]]
    plan.append(
        (
            "design",
            {"title": titles["design"], "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.table_card(fr, design_cols, design_rows, canvas=story, fmt="jpeg"),
            joined(*_DESIGN_HEAD[lang], *(c for row in design_rows for c in row)),
        )
    )

    rleft = ("Tín hiệu" if vi else "Signal", f("mean_net", True), "TB/lệnh" if vi else "mean/trade")
    rright = (
        "Vào ngẫu nhiên" if vi else "Random entries",
        f("random_mean", True),
        "cùng ngày, cùng số lệnh" if vi else "same days, same trade count",
    )
    rverdict = ("p-value hoán vị " if vi else "Permutation p-value ") + f("p_value")
    plan.append(
        (
            "random",
            {"title": titles["random"], "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.versus(
                fr, left=rleft, right=rright, verdict=rverdict, canvas=story, fmt="jpeg"
            ),
            joined(*rleft, *rright, rverdict),
        )
    )

    daily = result.daily
    if len(daily):
        sig_name = "Danh mục tín hiệu" if vi else "Signal portfolio"
        uni_name = "Toàn thị trường" if vi else "Universe"
        dates = list(daily["date"])
        series = {
            sig_name: list(zip(dates, daily["portfolio_equity"], strict=True)),
            uni_name: list(zip(dates, daily["universe_equity"], strict=True)),
        }
        low = ("Đáy " if vi else "Low ") + f("equity_low")
        notes = [formats.Annotation(sheet.value("equity_low_date"), low)]
        plan.append(
            (
                "equity",
                _equity_titles(sheet, lang),
                lambda fr: formats.annotated_line(
                    fr,
                    series,
                    highlight=sig_name,
                    annotations=notes,
                    value_kind="ratio",
                    hlines=[1.0],
                    canvas=story,
                    fmt="jpeg",
                ),
                joined(sig_name, uni_name, low),
            )
        )

    years = int(sheet.value("years_total"))
    if years:
        head = (
            ("Năm", "Lệnh", "Ròng TB", "Vượt TT")
            if vi
            else ("Year", "Trades", "Net mean", "Excess")
        )
        ycols = [
            formats.Column(head[0], "text"),
            formats.Column(head[1], "int"),
            formats.Column(head[2], "pct", heat=True, decimals=2),
            formats.Column(head[3], "pct", heat=True, decimals=2),
        ]
        yrows = [
            [
                sheet.value(f"yr{n}_label"),
                sheet.value(f"yr{n}_trades"),
                sheet.value(f"yr{n}_mean"),
                sheet.value(f"yr{n}_excess"),
            ]
            for n in range(1, years + 1)
        ]
        ytext = [
            f"{sheet.fmt(f'yr{n}_label', lang)} {sheet.fmt(f'yr{n}_trades', lang)} "
            f"{sheet.fmt(f'yr{n}_mean', lang, signed=True)} "
            f"{sheet.fmt(f'yr{n}_excess', lang, signed=True)}"
            for n in range(1, years + 1)
        ]
        plan.append(
            (
                "yearly",
                {"title": titles["yearly"], "subtitle": claim, "note": _NOTE[lang]},
                lambda fr: formats.table_card(fr, ycols, yrows, canvas=story, fmt="jpeg"),
                joined(*head, *ytext),
            )
        )

    big = f("p_value")
    vcaption = f"p-value hoán vị; DSR {f('dsr')}" if vi else f"permutation p-value; DSR {f('dsr')}"
    verdict_text = str(sheet.value("verdict_vi" if vi else "verdict_en"))
    plan.append(
        (
            "verdict",
            {"title": verdict_text, "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.cover(
                fr,
                big=big,
                big_caption=vcaption,
                tone=_VERDICT_TONE[verdict_key],
                canvas=story,
                fmt="jpeg",
            ),
            joined(big, vcaption),
        )
    )

    lines = [render(line, sheet, lang) for line in _CLOSING[lang]]
    plan.append(
        (
            "closing",
            {"title": titles["closing"], "subtitle": "", "note": ""},
            lambda fr: formats.closing(fr, lines=lines, canvas=story, fmt="jpeg"),
            joined(*lines, DISCLAIMER[lang]),
        )
    )

    slides: list[Slide] = []
    for i, (name, kw, draw, extra) in enumerate(plan, 1):
        frame = _frame(sheet, lang, brand, page=f"{i}/{len(plan)}", **kw)
        slides.append(
            Slide(
                name,
                draw(frame),
                joined(frame.kicker, frame.title, frame.subtitle, frame.note, extra),
            )
        )

    synthetic = sheet.provenance.get("source") == "synthetic"
    prefix = _SYNTHETIC_PREFIX[lang] if synthetic else ""
    head_vi, head_en = "Kiểm chứng: ", "Myth check: "
    candidates = [prefix + (head_vi if vi else head_en) + claim, prefix + claim, claim]
    title = next((c for c in candidates if utf16_len(c) <= TITLE_LIMIT), claim)
    body = [
        f"{'Kết luận' if vi else 'Verdict'}: {sheet.value('verdict_vi' if vi else 'verdict_en')}.",
        (
            f"{f('fills')} lệnh khớp, lợi suất ròng TB/lệnh {f('mean_net', True)}, vào ngẫu "
            f"nhiên {f('random_mean', True)}, p-value hoán vị {f('p_value')}."
            if vi
            else f"{f('fills')} filled trades, mean net return per trade {f('mean_net', True)}, "
            f"random entries {f('random_mean', True)}, permutation p-value {f('p_value')}."
        ),
        (
            "Tính theo T+2, chi phí và luật trần/sàn của Việt Nam."
            if vi
            else "Modelled with T+2, costs and Vietnam's ceiling/floor rules."
        ),
    ]
    if synthetic:
        body.insert(0, _SYNTHETIC_PREFIX[lang].strip())
    title, description = finalize_caption(title, " ".join(body), lang, sheet, hashtags=_TAGS[lang])
    return Carousel(lang, title, description, tuple(slides))


def myth_carousels(
    result: MythResult,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, Carousel]:
    """:func:`myth_carousel` for each language."""
    return {lang: myth_carousel(result, sheet, lang, brand=brand) for lang in langs}


# --------------------------------------------------------------------------- report


def build_myth_report(
    dataset: MarketDataset,
    name: str | Myth,
    out_dir: str | Path,
    *,
    langs: Sequence[str] = ("vi", "en"),
    llm: LLMConfig | None = None,
    brand: str = "VietQuant",
    **run_kw: Any,
) -> Path:
    """Run a myth, then write a verified bundle (threads, articles, charts, trades and daily CSV).

    Without matplotlib charts are skipped, with a note in the method block.
    """
    result = run_myth(dataset, name, **run_kw)
    sheet = myth_facts(result, dataset)
    try:
        charts = myth_charts(result, sheet, brand=brand, langs=langs)
        carousels = myth_carousels(result, sheet, brand=brand, langs=langs)
    except ImportError as exc:
        charts, carousels = {}, {}
        sheet.notes.append(f"Images skipped: {exc}")
    sheet.provenance["charts"] = sorted(charts)
    threads: dict[str, list[str]] = {}
    for lang in langs:
        draft = myth_posts(sheet, lang)
        if llm is None:
            threads[lang] = finalize_thread(draft, lang, sheet)
        else:
            threads[lang], notes = polish(draft, sheet, lang, llm)
            sheet.notes.extend(f"LLM ({lang}): {note}" for note in notes)
    articles = {lang: myth_article(sheet, lang) for lang in langs}
    files = {
        "trades.csv": result.trades.to_csv() or "",
        "daily.csv": result.daily.to_csv() or "",
    }
    return write_bundle(
        out_dir, sheet, Draft(threads, articles), charts=charts, carousels=carousels, files=files
    )


__all__ = [
    "MYTHS",
    "Myth",
    "MythResult",
    "build_myth_report",
    "myth_article",
    "myth_charts",
    "myth_facts",
    "myth_posts",
    "run_myth",
    "run_myths",
]
