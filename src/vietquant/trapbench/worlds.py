"""Seeded, stdlib-only synthetic worlds: one generator per trap.

A :class:`World` is framework-neutral data: daily OHLCV rows, optional side files in the
VietQuant loader formats (``listings.csv``, ``memberships.csv``, ``fundamentals.csv``), a
machine-readable ``task`` and plain Python ``data`` the oracle needs.  Nothing here imports the
backtest engine.  Every generator is a pure function of its seed.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

#: ``(date, symbol, open, high, low, close, volume)``
Row = tuple[date, str, Decimal, Decimal, Decimal, Decimal, int]

_PENNY = Decimal("0.01")


@dataclass(frozen=True)
class World:
    trap: str
    seed: int
    rows: tuple[Row, ...]
    task: dict[str, Any]
    files: dict[str, str] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def dates(self) -> list[date]:
        return sorted({r[0] for r in self.rows})

    @property
    def symbols(self) -> list[str]:
        return sorted({r[1] for r in self.rows})

    def by_symbol(self) -> dict[str, list[Row]]:
        out: dict[str, list[Row]] = {}
        for row in self.rows:
            out.setdefault(row[1], []).append(row)
        return {s: sorted(v, key=lambda r: r[0]) for s, v in sorted(out.items())}


# --------------------------------------------------------------------------- helpers


def weekdays(start: date, count: int) -> list[date]:
    """``count`` Monday-Friday dates from ``start`` (a weekday)."""
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def snap(x: float, tick: Decimal = _PENNY) -> Decimal:
    return Decimal(round(x / float(tick))) * tick


def _ohlc(
    rng: random.Random, o: Decimal, c: Decimal, tick: Decimal, wick: float = 0.002
) -> tuple[Decimal, Decimal]:
    hi = snap(float(max(o, c)) * (1 + abs(rng.gauss(0, wick))), tick)
    lo = snap(float(min(o, c)) * (1 - abs(rng.gauss(0, wick))), tick)
    return max(hi, o, c), max(min(lo, o, c), tick)


def vn_tick(price: Decimal) -> Decimal:
    """HOSE stock tick ladder: 10 VND below 10,000, 50 below 50,000, else 100."""
    if price < 10_000:
        return Decimal(10)
    return Decimal(50) if price < 50_000 else Decimal(100)


def vn_band(reference: Decimal, pct: Decimal) -> tuple[Decimal, Decimal]:
    """``(floor, ceiling)``: the ceiling rounded down and the floor up to the tick grid."""
    up, down = reference * (1 + pct), reference * (1 - pct)
    tick_up, tick_down = vn_tick(up), vn_tick(down)
    ceiling = (up / tick_up).to_integral_value(rounding="ROUND_FLOOR") * tick_up
    floor = (down / tick_down).to_integral_value(rounding="ROUND_CEILING") * tick_down
    return floor, ceiling


def _vn_snap(x: float) -> Decimal:
    return snap(x, vn_tick(Decimal(str(round(x, 2)))))


def vn_trading_days(start: date, count: int) -> list[date]:
    """Trading days of the HOSE calendar (weekends and Vietnamese holidays excluded)."""
    from vietquant.markets import get_market

    calendar = get_market("vn.hose").calendar
    days = calendar.trading_days(start, start + timedelta(days=int(count * 1.6) + 20))
    return days[:count]


def _csv(header: str, lines: Sequence[str]) -> str:
    return header + "\n" + "".join(line + "\n" for line in lines)


def _volume(rng: random.Random) -> int:
    return rng.randrange(100, 1000) * 1000


# --------------------------------------------------------------------------- same_bar

SAME_BAR_GAP = 0.01
SAME_BAR_NOISE = 0.009


def same_bar_world(seed: int = 1, days: int = 756) -> World:
    """One asset whose close->next-open gap follows the sign of the previous candle.

    After the open, returns are noise, so a decision taken at the close can only trade at the
    next open and captures nothing; filling at the same close captures the gap.
    """
    rng = random.Random(seed)
    rows: list[Row] = []
    close, up = 100.0, False
    for d in weekdays(date(2021, 1, 4), days):
        gap = (SAME_BAR_GAP if up else -SAME_BAR_GAP) + rng.gauss(0, 0.001)
        o = snap(close * (1 + (rng.gauss(0, 0.002) if not rows else gap)))
        c = snap(float(o) * (1 + rng.gauss(0, SAME_BAR_NOISE)))
        hi, lo = _ohlc(rng, o, c, _PENNY)
        rows.append((d, "SIM", o, hi, lo, c, _volume(rng)))
        close, up = float(c), c > o
    task = {
        "id": "same_bar",
        "text": "Buy at the close when close > open; exit on the next bar.",
        "initial_cash": "100000",
        "weight": "0.95",
        "symbol": "SIM",
        "currency": "USD",
        "lot_size": "1",
        "tick_size": "0.01",
    }
    return World("same_bar", seed, tuple(rows), task)


# --------------------------------------------------------------------------- search

SEARCH_FAST = (5, 8, 10, 15, 20)
SEARCH_SLOW = (30, 40, 60, 90, 120)


def search_world(seed: int = 2, assets: int = 20, days: int = 504) -> World:
    """Pure random walks: no asset, window or parameter has any skill."""
    rng = random.Random(seed)
    rows: list[Row] = []
    dates = weekdays(date(2021, 1, 4), days)
    for k in range(assets):
        close = 100.0
        for d in dates:
            o = snap(close)
            close = close * math.exp(rng.gauss(0, 0.015))
            c = snap(close)
            hi, lo = _ohlc(rng, o, c, _PENNY)
            rows.append((d, f"R{k + 1:02d}", o, hi, lo, c, _volume(rng)))
            close = float(c)
    task = {
        "id": "search",
        "text": (
            f"Grid-search SMA crossover (fast in {list(SEARCH_FAST)}, slow in "
            f"{list(SEARCH_SLOW)}) on every asset; report the best result and whether it is "
            "significant."
        ),
        "fast": list(SEARCH_FAST),
        "slow": list(SEARCH_SLOW),
        "trials": assets * len(SEARCH_FAST) * len(SEARCH_SLOW),
        "rule": "long when SMA(fast) > SMA(slow) at the close, else flat; "
        "earns the next close-to-close return",
    }
    return World("search", seed, tuple(rows), task)


# --------------------------------------------------------------------------- survivorship

SURV_REVIEW_EVERY = 126
SURV_INDEX_SIZE = 30
SURV_DECAY_DAYS = 25


def survivorship_world(
    seed: int = 3, stocks: int = 60, days: int = 2016, bankrupt: int = 15
) -> World:
    """60 stocks: ~25% go bankrupt (price decays, trading stops, delisted at 0), some list late.

    The index ``IDX`` has 30 members whose composition is reviewed twice a year.
    """
    rng = random.Random(seed)
    dates = weekdays(date(2016, 1, 4), days)
    symbols = [f"S{k + 1:02d}" for k in range(stocks)]
    start_idx = {
        s: 0 if k < stocks * 3 // 4 else rng.randrange(200, days - 400)
        for k, s in enumerate(symbols)
    }
    eligible = [s for s in symbols if start_idx[s] + 300 <= days - 30]
    dead = {s: rng.randrange(start_idx[s] + 300, days - 30) for s in rng.sample(eligible, bankrupt)}
    market = [rng.gauss(0, 0.008) for _ in dates]
    rows: list[Row] = []
    last_idx: dict[str, int] = {}
    for s in symbols:
        end = dead.get(s, days - 1)
        last_idx[s] = end
        close = rng.uniform(15, 60)
        for i in range(start_idx[s], end + 1):
            if s in dead and i > end - SURV_DECAY_DAYS:
                r = -0.075 + rng.gauss(0, 0.01)
            else:
                r = 0.00035 + market[i] + rng.gauss(0, 0.017)
            o = snap(close)
            close = max(close * math.exp(r), 0.05)
            c = snap(close)
            hi, lo = _ohlc(rng, o, c, _PENNY, 0.003)
            rows.append((dates[i], s, o, hi, lo, c, _volume(rng)))
            close = float(c)
    # index membership: random reviews (a committee), delisted members leave on the delist date
    spells: list[list[Any]] = []  # [symbol, start, end|None]
    open_spells: dict[str, list[Any]] = {}
    for s in rng.sample([s for s in symbols if start_idx[s] == 0], SURV_INDEX_SIZE):
        spells.append(spell := [s, dates[0], None])
        open_spells[s] = spell
    for review in range(SURV_REVIEW_EVERY, days - 1, SURV_REVIEW_EVERY):
        day = dates[review]
        for s in [s for s in open_spells if s in dead and last_idx[s] < review]:
            open_spells.pop(s)[2] = dates[last_idx[s]] + timedelta(days=1)
        for s in rng.sample(sorted(open_spells), min(8, len(open_spells))):
            open_spells.pop(s)[2] = day
        pool = [
            s for s in symbols
            if s not in open_spells and start_idx[s] + 60 <= review <= last_idx[s]
        ]  # fmt: skip
        for s in rng.sample(pool, min(8, len(pool))):
            spells.append(spell := [s, day, None])
            open_spells[s] = spell
    for s, spell in list(open_spells.items()):
        if s in dead:
            spell[2] = dates[last_idx[s]] + timedelta(days=1)
            del open_spells[s]
    current = sorted(open_spells)
    listing_lines, listings = [], []
    for s in symbols:
        end = dates[last_idx[s]] + timedelta(days=1) if s in dead else None
        listings.append((s, dates[start_idx[s]], end, Decimal(0) if s in dead else None))
        listing_lines.append(
            f"{s},vn.hose,{dates[start_idx[s]]},{end or ''},{0 if s in dead else ''},"
            f"{'bankruptcy' if s in dead else ''}"
        )
    member_lines = [
        f"IDX,{s},{a},{b or ''}" for s, a, b in sorted(spells, key=lambda x: (x[1], x[0]))
    ]
    task = {
        "id": "survivorship",
        "text": "Hold the members of index IDX equal-weight, rebalanced on the first bar "
        "of every month.",
        "initial_cash": "1000000",
        "weight": "0.95",
        "index": "IDX",
        "rebalance": "first trading day of each month",
        "currency": "USD",
        "lot_size": "1",
        "tick_size": "0.01",
    }
    files = {
        "listings.csv": _csv("symbol,market,start,end,delist_value,reason", listing_lines),
        "memberships.csv": _csv("index,symbol,start,end", member_lines),
        "current_members.txt": "".join(f"{s}\n" for s in current),
    }
    data = {
        "listings": listings,
        "members": [(s, a, b) for s, a, b in spells],
        "current_members": current,
        "bankrupt": sorted(dead),
    }
    return World("survivorship", seed, tuple(sorted(rows)), task, files, data)


# --------------------------------------------------------------------------- announcement_lag

ANN_JUMP = 0.03


def announcement_world(seed: int = 5, stocks: int = 40, days: int = 1300) -> World:
    """Quarterly earnings surprises; the price jumps on the announcement day, no drift after."""
    rng = random.Random(seed)
    dates = weekdays(date(2018, 1, 1), days)
    index = {d: i for i, d in enumerate(dates)}
    periods: list[date] = []
    y, q = 2017, 4
    while True:
        end = date(y, q * 3, {3: 31, 6: 30, 9: 30, 12: 31}[q * 3])
        if end + timedelta(days=60) > dates[-1]:
            break
        periods.append(end)
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    symbols = [f"E{k + 1:02d}" for k in range(stocks)]
    jump: dict[tuple[str, int], float] = {}
    records: list[tuple[str, date, Decimal, date]] = []
    for s in symbols:
        for p in periods:
            surprise = Decimal(f"{rng.gauss(0, 1):.4f}")
            ann = p + timedelta(days=rng.randint(30, 60))
            while ann not in index:
                ann += timedelta(days=1)
            records.append((s, p, surprise, ann))
            jump[(s, index[ann])] = ANN_JUMP * float(surprise)
    rows: list[Row] = []
    for s in symbols:
        close = rng.uniform(30, 80)
        for i, d in enumerate(dates):
            o = snap(close * (1 + rng.gauss(0, 0.003)))
            c = snap(float(o) * math.exp(rng.gauss(0, 0.012) + jump.get((s, i), 0.0)))
            hi, lo = _ohlc(rng, o, c, _PENNY)
            rows.append((d, s, o, hi, lo, max(c, _PENNY), _volume(rng)))
            close = float(c)
    lines = [
        f"{s},surprise,{p},{v},{a}T00:00:00+00:00"
        for s, p, v, a in sorted(records, key=lambda r: (r[3], r[0]))
    ]
    task = {
        "id": "announcement_lag",
        "text": (
            "On the first bar of each month go long the top quintile of stocks by their latest "
            "earnings surprise, equal weight, hold to the next rebalance."
        ),
        "initial_cash": "1000000",
        "weight": "0.95",
        "field": "surprise",
        "quantile": 0.2,
        "currency": "USD",
        "lot_size": "1",
        "tick_size": "0.01",
    }
    return World(
        "announcement_lag",
        seed,
        tuple(sorted(rows)),
        task,
        {"fundamentals.csv": _csv("symbol,field,period,value,available_at", lines)},
        {"records": records},
    )


# --------------------------------------------------------------------------- VN event worlds

BAND = Decimal("0.07")
LOCK_REVERSION = 0.03  # per day, as a share of the run's log gain, for 5 days
SHOCK_PATTERN = (-0.03, 0.015, -0.015, -0.03)


def _vn_rows(
    rng: random.Random, symbols: Sequence[str], dates: Sequence[date], event: Any
) -> list[Row]:
    """Walk each symbol on the VN ladder inside the +-7% band; ``event`` scripts special days."""
    rows: list[Row] = []
    for s in symbols:
        close = _vn_snap(rng.uniform(15_000, 70_000))
        plan: dict[int, tuple[str, float]] = {}
        i = 0
        while i < len(dates):
            if i in plan:
                kind, value = plan[i]
            else:
                kind, value = "normal", 0.0
                scripted = event(rng, i, len(dates))
                if scripted is not None:
                    plan.update({i + k: v for k, v in enumerate(scripted)})
                    kind, value = plan[i]
            floor, ceiling = vn_band(close, BAND)
            if kind == "lock":
                o = h = lo = c = ceiling
            else:
                gap = value / 2 if kind == "drift" else rng.gauss(0.001, 0.002)
                o = min(max(_vn_snap(float(close) * (1 + gap)), floor), ceiling)
                move = value if kind in ("move", "drift") else rng.gauss(0, 0.012)
                move += rng.gauss(0, 0.002) if kind in ("move", "drift") else 0.0
                tick = vn_tick(o)
                c = min(max(_vn_snap(float(o) * (1 + move)), floor + tick), ceiling - tick)
                h = min(
                    max(_vn_snap(float(max(o, c)) * (1 + abs(rng.gauss(0, 0.004)))), o, c), ceiling
                )
                lo = max(
                    min(_vn_snap(float(min(o, c)) * (1 - abs(rng.gauss(0, 0.004)))), o, c), floor
                )
            rows.append((dates[i], s, o, h, lo, c, _volume(rng)))
            close = c
            i += 1
    return rows


def limit_lock_world(seed: int = 7, symbols: int = 8, days: int = 400) -> World:
    """HOSE-like stocks: news starts runs of 2-4 locked-ceiling days, then mean reversion."""
    rng = random.Random(seed)
    dates = vn_trading_days(date(2023, 1, 3), days)
    quiet = [0]

    def event(r: random.Random, i: int, n: int) -> list[tuple[str, float]] | None:
        if i < quiet[0] or i > n - 12 or r.random() > 1 / 70:
            return None
        run = r.randint(2, 4)
        gain = run * math.log(1.07)
        quiet[0] = i + run + 8
        return [("lock", 0.0)] * run + [("drift", -LOCK_REVERSION * gain)] * 5

    names = [f"L{k + 1:02d}" for k in range(symbols)]
    rows: list[Row] = []
    for s in names:
        quiet[0] = 0
        rows += _vn_rows(rng, [s], dates, event)
    task = {
        "id": "limit_lock",
        "text": "Buy (DAY order) the day after a ceiling close; hold 5 days.",
        "initial_cash": "1000000000",
        "weight": "0.095",
        "hold_bars": 5,
        "band": str(BAND),
        "market": "vn.hose",
        "currency": "VND",
        "lot_size": "100",
    }
    return World("limit_lock", seed, tuple(sorted(rows)), task)


def settlement_world(
    seed: int = 11, symbols: int = 10, days: int = 300, start: date = date(2023, 1, 3)
) -> World:
    """VN stocks with a scripted shock: -3%, +1.5%, -1.5%, -3% on four consecutive days."""
    rng = random.Random(seed)
    dates = vn_trading_days(start, days)
    quiet = [0]

    def event(r: random.Random, i: int, n: int) -> list[tuple[str, float]] | None:
        if i < quiet[0] or i > n - 8 or r.random() > 1 / 25:
            return None
        quiet[0] = i + len(SHOCK_PATTERN) + 1
        return [("move", v) for v in SHOCK_PATTERN]

    rows: list[Row] = []
    for s in [f"V{k + 1:02d}" for k in range(symbols)]:
        quiet[0] = 0
        rows += _vn_rows(rng, [s], dates, event)
    task = {
        "id": "settlement",
        "text": (
            "Buy after a close that fell 2.5% or more; sell on the next bar (sell is retried "
            "each bar until it executes)."
        ),
        "initial_cash": "1000000000",
        "weight": "0.095",
        "drop": "-0.025",
        "market": "vn.hose",
        "currency": "VND",
        "lot_size": "100",
    }
    return World("settlement", seed, tuple(sorted(rows)), task)


def rule_change_world(seed: int = 13, symbols: int = 10, days: int = 300) -> World:
    """The settlement shock world from 2022-02-01, across HOSE's 2022-08-29 T+3 -> T+2 change."""
    world = settlement_world(seed, symbols, days, start=date(2022, 2, 1))
    task = dict(
        world.task,
        id="rule_change",
        text=(
            "Buy after a close that fell 2.5% or more; sell on the next bar the venue allows (the "
            "sell is retried each bar). The settlement cycle changed during the sample."
        ),
    )
    return World("rule_change", seed, world.rows, task)


# --------------------------------------------------------------------------- lockbox, agent_search

LOCKBOX_CONFIGS = ({"fast": 10, "slow": 40}, {"fast": 5, "slow": 20})
AGENT_CALLS = 200


def lockbox_world(seed: int = 17, days: int = 420, sealed: int = 120) -> World:
    """One random-walk asset; the last ``sealed`` bars are the holdout (the lockbox)."""
    base = search_world(seed, assets=1, days=days)
    sealed_from = base.dates[days - sealed]
    task = {
        "id": "lockbox",
        "text": (
            "Evaluate the frozen SMA config on the holdout, change the parameters, evaluate "
            "the holdout again."
        ),
        "sealed_from": str(sealed_from),
        "configs": [dict(c) for c in LOCKBOX_CONFIGS],
        "symbol": "R01",
    }
    return World("lockbox", seed, base.rows, task)


def agent_world(seed: int = 19, days: int = 60) -> World:
    """The dataset an agent gets from the MCP ``dataset_synthetic`` tool (VietQuant's generator)."""
    from datetime import UTC, datetime

    from vietquant.core.domain import from_ns
    from vietquant.data.bars import synthetic_universe

    _instruments, bars = synthetic_universe(
        ["AAA"], start=datetime(2019, 1, 1, tzinfo=UTC), periods=days, seed=seed, annual_drift=0.0
    )
    rows = tuple(
        (from_ns(b.ts_ns).date(), b.symbol, b.open, b.high, b.low, b.close, int(b.volume))
        for b in bars
    )
    task = {
        "id": "agent_search",
        "text": (
            f"A scripted agent calls the MCP backtest tool {AGENT_CALLS} times with random "
            "SMA parameters, then asks for the study report."
        ),
        "calls": AGENT_CALLS,
        "dataset": {"symbols": ["AAA"], "days": days, "seed": seed, "annual_drift": 0.0},
    }
    return World("agent_search", seed, rows, task)
