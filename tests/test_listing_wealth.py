"""Listing changes keep wealth: the property test of renames, mergers, delistings and the rest.

Every world is a few companies of constant intrinsic value: a split halves the price, a reverse
split doubles it, a 25% bonus issue divides it by 1.25 and a cash dividend of 2 lowers it by 2.
Their tickers change on random days (renames, also into a ticker another company left, on the
same day or later), they merge into one another at the fair ratio of their prices or are paid
out at their last price, and their bars have random halts and whole tickers without any data.
The actions are filed either under every ticker of the company (its whole history, as vendors
file a renamed company's history under its current ticker) or under the ticker it traded as on
the ex-date.  A run that buys or shorts each company once must then keep its equity at the
initial cash on every bar, whatever happens to the tickers.

Not checked: an action dated while a company trades under a ticker without data.  The run has no
record of it under the ticker the shares are held as, and does not credit one filed under the
company's other tickers."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import NoSlippage, ZeroCost
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.data.universe import Listing, Universe

N_BARS = 45
DAYS = [d for d in (date(2026, 1, 5) + timedelta(i) for i in range(100)) if d.weekday() < 5]
LONG_AGO = date(2020, 1, 1)
CASH = D(10**8)
STAMPS = [to_ns(datetime.combine(d, time(21), tzinfo=UTC)) for d in DAYS[:N_BARS]]
# action -> (type, value, the price after it from the price before it)
EFFECTS = {
    "split": (ActionType.SPLIT, D(2), lambda p: p / 2),
    "reverse split": (ActionType.SPLIT, D("0.5"), lambda p: p * 2),
    "bonus": (ActionType.STOCK_DIVIDEND, D("0.25"), lambda p: p / D("1.25")),
    "dividend": (ActionType.CASH_DIVIDEND, D(2), lambda p: p - 2),
}


@dataclass
class Company:
    tickers: list[list]  # [ticker, first bar, bar its listing ends on or None]
    end: tuple[int, str, int | None] | None = None  # (bar, "merge" or "delist", target)
    actions: list[tuple[int, str]] = field(default_factory=list)  # (ex-date bar, action)
    hidden: set[int] = field(default_factory=set)  # tickers (by index) without data
    prices: list[D] = field(default_factory=list)  # intrinsic price per share on each bar
    payments: dict[int, date | None] = field(default_factory=dict)  # dividend bar -> pay date

    def ticker_on(self, bar: int) -> str:
        return next(n for n, a, b in self.tickers if a <= bar and (b is None or bar < b))


@dataclass
class World:
    bars: list[Bar]
    universe: Universe
    actions: tuple[CorporateAction, ...]
    orders: list[tuple[str, D]]
    multiplier: D


class BuyOnce(Strategy):
    name = "buy_once"

    def __init__(self, orders: list[tuple[str, D]]) -> None:
        super().__init__()
        self._orders = orders

    def on_bar(self, ctx: Context) -> None:
        if ctx.ts_ns == STAMPS[1]:
            for symbol, quantity in self._orders:
                ctx.order(symbol, quantity)


def _world(seed: int) -> World | None:
    """The world of ``seed``, or ``None`` when it has an action dated inside a ticker without
    data or the universe refuses its listings."""
    rng = random.Random(seed)
    hot = [rng.randint(5, N_BARS - 5) for _ in range(3)]  # days on which events pile up

    def day(lo: int, hi: int) -> int:
        piled = [h for h in hot if lo <= h <= hi]
        return rng.choice(piled) if piled and rng.random() < 0.5 else rng.randint(lo, hi)

    pool = [c * 3 for c in "ABCDEFGHIJKLMNOPQRSTUVW"]
    rng.shuffle(pool)
    companies = [Company([[pool.pop(), 0, None]]) for _ in range(rng.randint(2, 5))]
    events = [
        (day(4, N_BARS - 4), k, "rename")
        for k in range(len(companies))
        for _ in range(rng.choice([0, 1, 1, 2]))
    ]
    for k in range(1, len(companies)):
        x = rng.random()
        if x < 0.45:
            events.append((day(6, N_BARS - 3), k, "merge" if x < 0.25 else "delist"))
    events.sort(key=lambda e: (e[0], e[2] != "rename", rng.random()))
    same_day = rng.random() < 0.5
    freed: list[tuple[str, int, int]] = []  # (ticker, bar it was left on, company)
    for d, k, what in events:
        c = companies[k]
        if c.end is not None or (what == "rename" and d - c.tickers[-1][1] < 3):
            continue
        if what == "rename":
            reusable = [n for n, f, j in freed if (f < d or (same_day and f == d)) and j != k]
            name = rng.choice(reusable) if reusable and rng.random() < 0.6 else pool.pop()
            freed = [x for x in freed if x[0] != name]
            c.tickers[-1][2] = d
            freed.append((c.tickers[-1][0], d, k))
            c.tickers.append([name, d, None])
            continue
        alive = [j for j, t in enumerate(companies) if j != k and t.end is None]
        if what == "merge" and not alive:
            continue
        c.end = (d, what, rng.choice(alive) if what == "merge" else None)
        c.tickers[-1][2] = d
        freed.append((c.tickers[-1][0], d, k))
    for c in companies:  # a merger into a company that ended by then is a delisting
        if c.end is not None and c.end[1] == "merge":
            target = companies[c.end[2]]  # type: ignore[index]
            if target.end is not None and target.end[0] <= c.end[0]:
                c.end = (c.end[0], "delist", None)
    merged_into = {(c.end[2], c.end[0]) for c in companies if c.end and c.end[1] == "merge"}
    for k, c in enumerate(companies):
        last = c.end[0] if c.end else N_BARS
        for s in range(1, len(c.tickers)):
            if rng.random() < 0.2:
                c.hidden.add(s)
        for _ in range(rng.randint(0, 4)):
            d = day(3, last - 1)
            if d in dict(c.actions) or (k, d) in merged_into:
                continue
            c.actions.append((d, rng.choice(list(EFFECTS))))
            if c.actions[-1][1] == "dividend":
                later = DAYS[d] + timedelta(rng.randint(1, 9))
                c.payments[d] = rng.choice([None, later])
        c.actions.sort()
        price, todo = D(rng.choice([40, 64, 100])), dict(c.actions)
        for i in range(N_BARS):
            if i in todo:
                price = EFFECTS[todo[i]][2](price)
            c.prices.append(price)
    own_ticker = rng.random() < 0.5  # file each action under the ticker of its ex-date only
    bars: list[Bar] = []
    listings: list[tuple[str, date, dict]] = []
    filed: list[tuple[str, int, int, int]] = []  # (ticker, ex-date bar, company, first bar)
    for k, c in enumerate(companies):
        halts = {i for i in range(3, N_BARS) if rng.random() < 0.1}
        for _ in range(rng.randint(0, 2)):
            a = day(3, N_BARS - 1)
            halts |= set(range(max(3, a - rng.randint(0, 8)), a + rng.randint(0, 6)))
        for s, (name, a, b) in enumerate(c.tickers):
            span = range(a, N_BARS if b is None else b)
            shown = [] if s in c.hidden else [i for i in span if i not in halts]
            if not shown:
                c.hidden.add(s)
            if s in c.hidden and any(i in span for i, _ in c.actions):
                return None
            bars += [Bar(name, STAMPS[i], *[c.prices[i]] * 4, D(10**9)) for i in shown]
            fields: dict = {}
            if b is not None:
                if s + 1 < len(c.tickers):
                    fields = {"end": DAYS[b], "successor": c.tickers[s + 1][0]}
                elif c.end is not None and c.end[1] == "merge":
                    target = companies[c.end[2]]  # type: ignore[index]
                    ratio = c.prices[b] / target.prices[b]
                    fields = {"end": DAYS[b], "successor": target.ticker_on(b), "ratio": ratio}
                else:
                    fields = {"end": DAYS[b], "delist_value": c.prices[b]}
            listings.append((name, DAYS[a] if a else LONG_AGO, fields))
            filed += [(name, i, k, a) for i, _ in c.actions if not own_ticker or i in span]
    # a ticker used by two companies: each one's file covers its own time with the ticker
    users: dict[str, list[tuple[int, int | None, int]]] = {}
    for k, c in enumerate(companies):
        for name, a, b in c.tickers:
            users.setdefault(name, []).append((a, b, k))
    seen_with_bars = {b.symbol for b in bars}
    actions = []
    for name, i, k, a in filed:
        spells = sorted(users[name], key=lambda u: u[0])
        pos = spells.index(next(u for u in spells if u[2] == k and u[0] == a))
        if (pos > 0 and i < spells[pos - 1][1]) or (pos + 1 < len(spells) and i >= spells[pos][1]):
            continue
        if name not in seen_with_bars:
            continue
        kind, value, _ = EFFECTS[dict(companies[k].actions)[i]]
        pay = companies[k].payments.get(i)
        extra = {"payment_date": pay} if kind is ActionType.CASH_DIVIDEND and pay else {}
        actions.append(CorporateAction(name, DAYS[i], kind, value, **extra))
    try:
        universe = Universe([Listing(name, "m", start, **f) for name, start, f in listings])
    except ValueError:  # e.g. a ticker left on the day it was taken
        return None
    sizes = [100, 333, 1000, -777, 5001]
    orders = [(c.tickers[0][0], D(rng.choice(sizes))) for c in companies]
    bars += [Bar("ZZSPY", t, D(5), D(5), D(5), D(5), D(10)) for t in STAMPS]
    return World(bars, universe, tuple(actions), orders, rng.choice([D(1), D(10)]))


@pytest.mark.parametrize("first", range(0, 800, 200))
def test_listing_changes_keep_the_wealth_of_constant_value_companies(first: int) -> None:
    checked = 0
    for seed in range(first, first + 200):
        world = _world(seed)
        if world is None:
            continue
        data = MarketData.from_bars(world.bars)
        instruments = {s: Instrument(s, multiplier=world.multiplier) for s in data.symbols}
        config = BacktestConfig(
            initial_cash=CASH,
            cost=ZeroCost(),
            slippage=NoSlippage(),
            universe=world.universe,
            corporate_actions=world.actions,
            max_leverage=D(20),
        )
        result = run_backtest(data, instruments, BuyOnce(world.orders), config)
        off = [(i, e - CASH) for i, e in enumerate(result.equity) if abs(e - CASH) > D("1e-6")]
        assert not off, f"seed {seed}: equity off the initial cash at bar, by {off[0]}"
        checked += 1
    assert checked >= 100  # most worlds are checked
