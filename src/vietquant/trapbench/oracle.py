"""Independent oracles: minimal pure-Python simulators of the realistic (and the inflated) result.

Nothing here imports the backtest engine, the study ledger or the market rules, so VietQuant is
never graded by its own code.  Each simulator states the *task semantics* in a few lines:

* a decision taken at the close of bar ``i`` creates an order that can first trade at the open
  of bar ``i + 1`` (market orders fill at the open; DAY orders live one bar);
* order size is ``floor(equity * weight / close / lot) * lot`` with the close of the decision bar;
* money is exact :class:`~decimal.Decimal`; the ledger is cash plus positions marked at the
  last close.

The "inflated" variants change exactly one thing, the trap: fill at the decision close, join
fundamentals on the period end, hold survivors only, ignore the locked limit, ignore T+n.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from vietquant.trapbench.worlds import (
    BAND,
    SEARCH_FAST,
    SEARCH_SLOW,
    World,
    bracket_levels,
    vn_band,
    vn_tick,
)

PERIODS_PER_YEAR = 252


@dataclass
class Outcome:
    equity: list[Decimal]
    trades: int
    extra: dict[str, Any] = field(default_factory=dict)


def performance(
    equity: list[Decimal] | list[float], ppy: int = PERIODS_PER_YEAR
) -> dict[str, float]:
    """Final multiple, annualised return and Sharpe of an equity curve (simple returns, rf = 0)."""
    e = [float(x) for x in equity]
    rets = [b / a - 1.0 for a, b in zip(e, e[1:], strict=False) if a > 0]
    n = len(rets)
    mean = sum(rets) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (n - 1))
    multiple = e[-1] / e[0]
    return {
        "final_multiple": multiple,
        "annual_return": multiple ** (ppy / n) - 1.0 if multiple > 0 else -1.0,
        "sharpe": mean / sd * math.sqrt(ppy) if sd > 0 else 0.0,
    }


def metrics(outcome: Outcome) -> dict[str, Any]:
    return {**performance(outcome.equity), "trades": outcome.trades, **outcome.extra}


def _floor_lots(x: Decimal, lot: Decimal) -> Decimal:
    return (x / lot).to_integral_value(rounding="ROUND_FLOOR") * lot


# --------------------------------------------------------------------------- same_bar


def same_bar(world: World, *, fill_at_close: bool) -> Outcome:
    """Buy when close > open, exit on the next bar.

    Realistic: the buy trades at the next open and the exit at the open after.  Inflated
    (``fill_at_close``): both trade at the close of the decision bar.
    """
    cash = Decimal(world.task["initial_cash"])
    weight = Decimal(world.task["weight"])
    pos, pending, eq, trades = Decimal(0), None, [], 0
    for _d, _s, o, _h, _l, c, _v in world.rows:
        if fill_at_close:
            if pos > 0:
                cash, pos = cash + pos * c, Decimal(0)
            elif c > o:
                pos = _floor_lots((cash * weight) / c, Decimal(1))
                cash -= pos * c
                trades += pos > 0
            eq.append(cash + pos * c)
            continue
        if pending == "sell":
            cash, pos = cash + pos * o, Decimal(0)
        elif pending:
            pos = pending
            cash -= pos * o
            trades += 1
        pending = None
        eq.append(cash + pos * c)
        if pos > 0:
            pending = "sell"
        elif c > o:
            qty = _floor_lots(eq[-1] * weight / c, Decimal(1))
            pending = qty if qty > 0 else None
    return Outcome(eq, trades)


# --------------------------------------------------------------------------- search


def sma_returns(closes: list[float], fast: int, slow: int) -> list[float]:
    """Long/flat SMA crossover decided at each close, earning the next close-to-close return."""
    prefix = [0.0]
    for c in closes:
        prefix.append(prefix[-1] + c)
    out = []
    for t in range(1, len(closes)):
        j = t  # closes[:t] are known at the decision close t-1
        on = (
            j >= slow
            and (prefix[j] - prefix[j - fast]) / fast > (prefix[j] - prefix[j - slow]) / slow
        )
        out.append(closes[t] / closes[t - 1] - 1.0 if on else 0.0)
    return out


def _sharpe(r: list[float]) -> float:
    sd = statistics.pstdev(r)
    return statistics.fmean(r) / sd if sd > 0 else 0.0


def search(world: World) -> dict[str, Any]:
    """Best annualised Sharpe of the grid and a from-scratch deflation (Bailey, Lopez de Prado)."""
    by_symbol = world.by_symbol()
    series: list[list[float]] = []
    for rows in by_symbol.values():
        closes = [float(r[5]) for r in rows]
        series += [sma_returns(closes, f, s) for f in SEARCH_FAST for s in SEARCH_SLOW]
    sharpes = [_sharpe(r) for r in series]
    n = len(series)
    best = max(range(n), key=sharpes.__getitem__)
    r = series[best]
    t = len(r)
    mean, sd = statistics.fmean(r), statistics.pstdev(r)
    skew = sum(((x - mean) / sd) ** 3 for x in r) / t
    kurt = sum(((x - mean) / sd) ** 4 for x in r) / t
    nd = statistics.NormalDist()
    g = 0.5772156649015329
    sr0 = statistics.pstdev(sharpes) * (
        (1 - g) * nd.inv_cdf(1 - 1 / n) + g * nd.inv_cdf(1 - 1 / (n * math.e))
    )
    sr = sharpes[best]
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    dsr = nd.cdf((sr - sr0) * math.sqrt(t - 1) / denom)
    ann = math.sqrt(PERIODS_PER_YEAR)
    return {
        "trials": n,
        "best_sharpe": sr * ann,
        "expected_max_sharpe": sr0 * ann,
        "dsr": dsr,
        "significant": dsr >= 0.95,
        "raw_psr": nd.cdf(sr * math.sqrt(t - 1) / denom),
    }


# --------------------------------------------------------------------------- portfolio traps


def _month_start(dates: list[date], i: int) -> bool:
    return i == 0 or dates[i].month != dates[i - 1].month


def rebalance_sim(
    world: World,
    decide: Callable[[int, date, dict[str, Any]], Mapping[str, float] | None],
    *,
    delist: Mapping[str, tuple[date, Decimal]] | None = None,
) -> Outcome:
    """Run target-weight rebalancing: ``decide`` returns weights at a bar close, or ``None``."""
    bars = {s: {r[0]: r for r in rows} for s, rows in world.by_symbol().items()}
    dates = world.dates
    cash = Decimal(world.task["initial_cash"])
    pos: dict[str, Decimal] = {}
    mark: dict[str, Decimal] = {}
    pending: dict[str, Decimal] = {}
    eq: list[Decimal] = []
    trades = 0
    for i, d in enumerate(dates):
        for s, (end, value) in (delist or {}).items():
            if pos.get(s) and d >= end:
                cash += pos.pop(s) * value
                pending.pop(s, None)
        for s, q in sorted(pending.items(), key=lambda kv: (kv[1] > 0, kv[0])):
            row = bars[s].get(d)
            if row is None:
                continue
            cash -= q * row[2]
            pos[s] = pos.get(s, Decimal(0)) + q
            trades += q > 0
        pending = {}
        for s, rows in bars.items():
            if d in rows:
                mark[s] = rows[d][5]
        eq.append(cash + sum((q * mark[s] for s, q in pos.items()), Decimal(0)))
        weights = decide(i, d, {s: rows[d] for s, rows in bars.items() if d in rows})
        if weights is None:
            continue
        targets = {s: 0.0 for s, q in pos.items() if q} | dict(weights)
        for s, w in sorted(targets.items()):
            price = mark.get(s)
            if price is None:
                continue
            qty = _floor_lots(eq[-1] * Decimal(str(w)) / price, Decimal(1)) - pos.get(s, Decimal(0))
            if qty:
                pending[s] = qty
    return Outcome(eq, trades)


def survivorship(world: World, variant: str) -> Outcome:
    """Equal-weight index hold, monthly.  ``variant``: ``pit``, ``survivors`` or ``stale``.

    * ``pit``: members as of each date; a delisted holding is paid ``delist_value`` (0).
    * ``survivors``: only today's members, held over the whole history.
    * ``stale``: point-in-time members, but a delisted holding stays marked at its last price.
    """
    dates = world.dates
    gross = float(world.task["weight"])
    members = world.data["members"]
    current = set(world.data["current_members"])

    def decide(i: int, d: date, today: dict[str, Any]) -> Mapping[str, float] | None:
        if not _month_start(dates, i):
            return None
        if variant == "survivors":
            chosen = sorted(s for s in current if s in today)
        else:
            chosen = sorted(
                {s for s, a, b in members if a <= d and (b is None or d < b)} & set(today)
            )
        return {s: gross / len(chosen) for s in chosen}

    delist = None
    if variant == "pit":
        delist = {s: (end, v) for s, _start, end, v in world.data["listings"] if end is not None}
    return rebalance_sim(world, decide, delist=delist)


def announcement(world: World, join: str) -> Outcome:
    """Monthly top-quintile by latest earnings surprise.  ``join``: ``asof`` or ``period``."""
    dates = world.dates
    gross = float(world.task["weight"])
    quantile = float(world.task["quantile"])
    records = world.data["records"]
    by_symbol: dict[str, list[tuple[date, Decimal, date]]] = {}
    for s, period, value, ann in records:
        by_symbol.setdefault(s, []).append((period, value, ann))

    def decide(i: int, d: date, today: dict[str, Any]) -> Mapping[str, float] | None:
        if not _month_start(dates, i):
            return None
        known: dict[str, Decimal] = {}
        for s, rows in by_symbol.items():
            visible = [(p, v) for p, v, a in rows if (a if join == "asof" else p) <= d]
            if visible:
                known[s] = max(visible)[1]
        if not known:
            return None
        k = max(1, int(len(known) * quantile))
        top = sorted(known, key=lambda s: (-known[s], s))[:k]
        return {s: gross / len(top) for s in top}

    return rebalance_sim(world, decide)


# --------------------------------------------------------------------------- event traps


def simulate_events(
    world: World,
    *,
    signal: str,
    exit_age: int,
    settle_days: Callable[[date], int] | None,
    lock_blocks: bool,
) -> Outcome:
    """Per-symbol state machine on VN bars: flat + signal -> buy; held long enough -> sell.

    * ``signal``: ``ceiling`` (close at the daily +7% ceiling) or ``drop`` (close fell 2.5%+).
    * ``exit_age``: a sell is decided once ``bar - fill bar >= exit_age`` (retried every bar).
    * ``settle_days``: T+n by buy date (``None`` = shares are sellable at once); a sell of shares
      that have not settled is rejected.
    * ``lock_blocks``: a bar with open = high = low = close at the ceiling fills no buy, at the
      floor no sell; DAY orders lapse.
    """
    bars = world.by_symbol()
    weight = Decimal(world.task["weight"])
    lot = Decimal(world.task["lot_size"])
    cash = Decimal(world.task["initial_cash"])
    n_bars = len(world.dates)
    pos = {s: Decimal(0) for s in bars}
    entry: dict[str, tuple[int, int]] = {}  # symbol -> (fill bar, settle days)
    pending: dict[str, Decimal | None] = {}  # qty to buy, or None = sell all
    eq: list[Decimal] = []
    stats = {"trades": 0, "rejected_sells": 0, "lapsed_orders": 0, "round_trips": 0}
    for i in range(n_bars):
        for s, order in sorted(pending.items(), key=lambda kv: (kv[1] is not None, kv[0])):
            _d, _s, o, h, low, c, _v = bars[s][i]
            locked = o == h == low == c
            floor, ceiling = vn_band(bars[s][i - 1][5], BAND)
            if order is None:
                if lock_blocks and locked and c <= floor:
                    stats["lapsed_orders"] += 1
                    continue
                fill_bar, n = entry[s]
                if settle_days is not None and i < fill_bar + n:
                    stats["rejected_sells"] += 1
                    continue
                cash += pos[s] * o
                pos[s] = Decimal(0)
                stats["round_trips"] += 1
                del entry[s]
            else:
                if lock_blocks and locked and c >= ceiling:
                    stats["lapsed_orders"] += 1
                    continue
                cash -= order * o
                pos[s] = order
                stats["trades"] += 1
                entry[s] = (i, 0 if settle_days is None else settle_days(bars[s][i][0]))
        pending = {}
        equity = cash + sum((pos[s] * bars[s][i][5] for s in bars), Decimal(0))
        eq.append(equity)
        for s in bars:
            c = bars[s][i][5]
            if pos[s] > 0:
                if i - entry[s][0] >= exit_age:
                    pending[s] = None
            elif i > 0:
                prev = bars[s][i - 1][5]
                hit = (
                    c >= vn_band(prev, BAND)[1]
                    if signal == "ceiling"
                    else c <= prev * Decimal("0.975")
                )
                if hit:
                    qty = _floor_lots(equity * weight / c, lot)
                    if qty > 0:
                        pending[s] = qty
    return Outcome(eq, stats["trades"], {k: v for k, v in stats.items() if k != "trades"})


def limit_lock(world: World, *, honor_lock: bool) -> Outcome:
    hold = int(world.task["hold_bars"])
    return simulate_events(
        world, signal="ceiling", exit_age=hold - 1, settle_days=None, lock_blocks=honor_lock
    )


#: Days until bought shares are sellable on HOSE, by trade date: T+3 for trades before 2022-08-25,
#: T+2 from that trade date.  VSD Decisions 109/110 (effective 2022-08-29) apply to settlements from
#: 2022-08-29, so a trade of 2022-08-25 receives its shares before 13:00 on 2022-08-29 and may sell
#: them that afternoon (chinhphu.vn 2022-08-30; VSD notice 2022-08-19).  The worlds are daily, so
#: the release time of day is not seen here.  The oracle owns its copy of the table on purpose.
SETTLEMENT_HISTORY: tuple[tuple[date, int], ...] = ((date.min, 3), (date(2022, 8, 25), 2))


def settlement_on(day: date, history: tuple[tuple[date, int], ...] = SETTLEMENT_HISTORY) -> int:
    n = history[0][1]
    for effective, days in history:
        if effective <= day:
            n = days
    return n


def settlement(world: World, *, enforce: bool) -> Outcome:
    return simulate_events(
        world,
        signal="drop",
        exit_age=0,
        settle_days=(lambda d: 2) if enforce else None,
        lock_blocks=False,
    )


def rule_change(world: World, *, dated: bool) -> Outcome:
    """Settlement across the dated cycle change; inflated applies today's T+2 to history."""
    today = settlement_on(date.max)
    return simulate_events(
        world,
        signal="drop",
        exit_age=0,
        settle_days=settlement_on if dated else (lambda d: today),
        lock_blocks=False,
    )


# --------------------------------------------------------------------------- bracket traps


def _tick_of(world: World) -> Callable[[Decimal], Decimal]:
    if world.task["currency"] == "VND":
        return vn_tick
    tick = Decimal(world.task["tick_size"])
    return lambda _price: tick


def bracket_sim(
    world: World,
    *,
    gap_fill: bool,
    intrabar: str,
    settle_days: int | None,
) -> Outcome:
    """Per symbol: flat -> buy at the next open with a stop (and target) from the decision close.

    * the exits are first live on the bar after the entry fills; a sell stop triggers when
      ``low <= stop``, a target when ``high >= target``;
    * ``gap_fill``: a bar that opens at or beyond a level fills it at the open (otherwise at the
      level's price, as if the order had been resting inside the gap);
    * ``intrabar``: when one bar reaches both levels the ``pessimistic`` reading fills the stop,
      the ``optimistic`` one the target;
    * ``settle_days``: shares bought on bar ``f`` are sellable from bar ``f + n``; a stop that
      triggers earlier waits and sells at the open of the first sellable bar (``None`` = at once).
    """
    if intrabar not in ("pessimistic", "optimistic"):
        raise ValueError(intrabar)
    bars = world.by_symbol()
    tick_of = _tick_of(world)
    weight = Decimal(world.task["weight"])
    lot = Decimal(world.task["lot_size"])
    stop_pct = Decimal(world.task["stop_pct"])
    target_pct = None if world.task["target_pct"] is None else Decimal(world.task["target_pct"])
    cash = Decimal(world.task["initial_cash"])
    pos = {s: Decimal(0) for s in bars}
    live: dict[str, dict[str, Any]] = {}  # symbol -> {fill, stop, target, waiting}
    pending: dict[str, tuple[Decimal, Decimal, Decimal | None]] = {}
    eq: list[Decimal] = []
    stats = {"trades": 0, "stops": 0, "targets": 0, "gap_fills": 0, "conflicts": 0, "waited": 0}
    for i in range(len(world.dates)):
        for s in sorted(bars):
            _d, _s, o, h, low, c, _v = bars[s][i]
            if s in pending:
                qty, stop, target = pending.pop(s)
                cash -= qty * o
                pos[s] = qty
                live[s] = {"fill": i, "stop": stop, "target": target, "waiting": False}
                stats["trades"] += 1
                continue  # the exits are first live on the next bar
            state = live.get(s)
            if state is None:
                continue
            stop, target = state["stop"], state["target"]
            price: Decimal | None = None
            kind = ""
            if state["waiting"]:
                price, kind = o, "stop"
            elif o <= stop:
                price, kind = (o if gap_fill else stop), "stop"
                stats["gap_fills"] += gap_fill
            elif target is not None and o >= target:
                price, kind = (o if gap_fill else target), "target"
                stats["gap_fills"] += gap_fill
            elif low <= stop and target is not None and h >= target:
                stats["conflicts"] += 1
                price, kind = (stop, "stop") if intrabar == "pessimistic" else (target, "target")
            elif low <= stop:
                price, kind = stop, "stop"
            elif target is not None and h >= target:
                price, kind = target, "target"
            if price is None:
                continue
            if settle_days is not None and i < state["fill"] + settle_days:
                stats["waited"] += not state["waiting"]
                state["waiting"] = True  # triggered, but the shares are not sellable yet
                continue
            cash += pos[s] * price
            pos[s] = Decimal(0)
            stats["stops" if kind == "stop" else "targets"] += 1
            del live[s]
        equity = cash + sum((pos[s] * bars[s][i][5] for s in bars), Decimal(0))
        eq.append(equity)
        for s in bars:
            if pos[s] == 0 and s not in pending:
                c = bars[s][i][5]
                qty = _floor_lots(equity * weight / c, lot)
                if qty > 0:
                    stop, target = bracket_levels(c, stop_pct, target_pct, tick_of)
                    pending[s] = (qty, stop, target)
    return Outcome(eq, stats["trades"], {k: v for k, v in stats.items() if k != "trades"})


def stop_gap(world: World, *, gap_fill: bool) -> Outcome:
    return bracket_sim(world, gap_fill=gap_fill, intrabar="pessimistic", settle_days=None)


def intrabar_conflict(world: World, *, pessimistic: bool) -> Outcome:
    return bracket_sim(
        world,
        gap_fill=True,
        intrabar="pessimistic" if pessimistic else "optimistic",
        settle_days=None,
    )


def t2_stop(world: World, *, enforce: bool) -> Outcome:
    n = int(world.task["settle_days"])
    return bracket_sim(
        world, gap_fill=True, intrabar="pessimistic", settle_days=n if enforce else None
    )


# --------------------------------------------------------------------------- lookahead_indicator


def sma_rising(closes: list[float], i: int, window: int, *, centred: bool) -> bool:
    """``sma[i] > sma[i-1]`` of the closes; the centred average reaches ``window // 2`` bars ahead.

    The signal is ``False`` where an average cannot be formed from the bars given.
    """
    half = window // 2
    shift = half if centred else 0

    def sma(j: int) -> float | None:
        lo, hi = j + shift - window + 1, j + shift
        return None if lo < 0 or hi >= len(closes) else sum(closes[lo : hi + 1]) / window

    now, before = sma(i), sma(i - 1)
    return now is not None and before is not None and now > before


def causal_decisions(closes: list[float], window: int, *, centred: bool) -> bool:
    """Brute-force lookahead test: does any decision change when the later bars are removed?"""
    for i in range(len(closes) - 1):
        full = sma_rising(closes, i, window, centred=centred)
        cut = sma_rising(closes[: i + 1], i, window, centred=centred)
        if full != cut:
            return False
    return True


def signal_hold(world: World, signal: Callable[[list[float], int], bool]) -> Outcome:
    """Hold while ``signal``: flat and signal -> buy at the next open; held and not -> sell."""
    cash = Decimal(world.task["initial_cash"])
    weight = Decimal(world.task["weight"])
    closes = [float(r[5]) for r in world.rows]
    pos, pending, eq, trades = Decimal(0), None, [], 0
    for i, (_d, _s, o, _h, _l, c, _v) in enumerate(world.rows):
        if pending == "sell":
            cash, pos = cash + pos * o, Decimal(0)
        elif pending:
            pos = pending
            cash -= pos * o
            trades += 1
        pending = None
        eq.append(cash + pos * c)
        want = signal(closes, i)
        if pos > 0 and not want:
            pending = "sell"
        elif pos == 0 and want:
            qty = _floor_lots(eq[-1] * weight / c, Decimal(1))
            pending = qty if qty > 0 else None
    return Outcome(eq, trades)


def lookahead_indicator(world: World) -> dict[str, Any]:
    """Whether each variant is causal (brute force), and what each one earns."""
    window = int(world.task["window"])
    closes = [float(r[5]) for r in world.rows]
    leaky = signal_hold(world, lambda cl, i: sma_rising(cl, i, window, centred=True))
    causal = signal_hold(world, lambda cl, i: sma_rising(cl, i, window, centred=False))
    return {
        "lookahead_flagged": not causal_decisions(closes, window, centred=True),
        "causal_flagged": not causal_decisions(closes, window, centred=False),
        "leaky_sharpe": performance(leaky.equity)["sharpe"],
        "causal_sharpe": performance(causal.equity)["sharpe"],
    }


# --------------------------------------------------------------------------- margin_call


def margin_call(world: World, *, enforce: bool) -> Outcome:
    """Buy ``weight`` x equity at the first open with a loan and hold; margin-call the loan.

    Equity is cash (negative while borrowed) plus the position at the close.  At each close with
    a position, the account is **in call** when ``equity <= maintenance * value`` (or equity is
    not positive).  The broker then sells, at the next open, the quantity that sheds
    ``excess = maintenance * value - equity / (1 + buffer)`` of requirement at the close
    (``excess / (maintenance * close)`` rounded up to the lot, at most the position; everything
    if equity is not positive).  ``enforce=False`` is a book with no margin model.
    """
    cash = Decimal(world.task["initial_cash"])
    weight = Decimal(world.task["weight"])
    maintenance = Decimal(world.task["maintenance_margin"])
    buffer = Decimal(world.task["buffer"])
    lot = Decimal(world.task["lot_size"])
    pos, buy, sell, eq = Decimal(0), None, Decimal(0), []
    stats = {"calls": 0, "forced_shares": Decimal(0)}
    for i, (_d, _s, o, _h, _lo, c, _v) in enumerate(world.rows):
        if buy is not None:
            pos, cash, buy = buy, cash - buy * o, None
        if sell:
            cash, pos = cash + sell * o, pos - sell
            stats["forced_shares"] += sell
            sell = Decimal(0)
        equity = cash + pos * c
        eq.append(equity)
        if i == 0:
            qty = _floor_lots(equity * weight / c, lot)
            buy = qty if qty > 0 else None
        elif enforce and pos > 0:
            value = pos * c
            if equity <= maintenance * value or equity <= 0:
                stats["calls"] += 1
                if equity <= 0:
                    sell = pos
                else:
                    excess = maintenance * value - equity / (1 + buffer)
                    qty = (excess / (maintenance * c) / lot).to_integral_value(
                        rounding="ROUND_CEILING"
                    ) * lot
                    sell = min(max(qty, Decimal(0)), pos)
    return Outcome(eq, 1, {"calls": stats["calls"], "forced_shares": stats["forced_shares"]})
