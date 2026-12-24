"""Tutorial 21: a protective stop and bracket on HOSE under T+2 and price bands.

Run from the repository root:  python examples/orders/hose_bracket.py
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import vietquant as vq
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.markets import get_rulebook

# (open, high, low, close) on consecutive HOSE trading days from Mon 2025-03-03, bar time 15:00 ICT.
START = datetime(2025, 3, 3, 8, tzinfo=UTC)


def make_bars(rows):
    days = (START + timedelta(days=i) for i in range(2 * len(rows)))
    weekdays = [day for day in days if day.weekday() < 5]  # no bars on Saturday or Sunday
    return [
        Bar("AAA", to_ns(day), *(D(x) for x in row), D(1_000_000))
        for day, row in zip(weekdays, rows, strict=False)
    ]


class Protected(vq.Strategy):
    """Buy 1,000 shares on the first bar with a 5% stop and a 6% target."""

    name = "protected"

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.done = False

    def on_bar(self, ctx):
        if self.done:
            return
        price = ctx.price("AAA")
        self.ids = ctx.bracket(
            "AAA", D(1000), stop=price * D("0.95"), target=price * D("1.06"), **self.kwargs
        )
        self.done = True


def run(rows, **config):
    return run_backtest(
        vq.MarketData.from_bars(make_bars(rows)),
        {"AAA": Instrument("AAA", lot_size=D(100), currency="VND")},
        Protected(),
        BacktestConfig(
            initial_cash=D(100_000_000),
            base_currency="VND",
            markets={"AAA": get_rulebook("vn.hose")},
            **config,
        ),
    )


def show(result):
    for fill in result.fills:
        day = datetime.fromtimestamp(fill.ts_ns / 1e9, UTC).strftime("%a %m-%d")
        print(f"  {day}  {fill.side.value:4} {fill.quantity:>5} @ {fill.price}")
    for warning in result.warnings:
        print("  warning:", warning)


def history(result, order_id):
    record = next(r for r in result.orders if r.order.id == order_id)
    for update in record.history:
        print(f"  {update.status.value:9} {update.reason}")


if __name__ == "__main__":
    # A. Stop touched on T+1, but the shares are not sellable until T+2.
    print("A. stop touched on the first day after the entry (T+1)")
    result = run(
        [
            (25000, 25000, 25000, 25000),  # signal bar: close 25,000
            (25000, 25200, 24800, 25100),  # T   entry fills at the open
            (25000, 25100, 23700, 24000),  # T+1 low touches the 23,750 stop, shares not settled
            (24000, 24100, 23800, 23900),  # T+2 the pending stop sells at the open
            (23900, 24000, 23800, 23900),
        ]
    )
    show(result)
    print(" life of the stop (order 2)")
    history(result, 2)
    # B. Gap through the stop on T+3.
    print("B. gap through the stop")
    show(
        run(
            [
                (25000, 25000, 25000, 25000),
                (25000, 25200, 24800, 25100),
                (25100, 25300, 24900, 25000),
                (25000, 25200, 24900, 25100),
                (23600, 23900, 23400, 23800),  # opens below the 23,750 stop
                (23800, 24000, 23700, 23900),
            ]
        )
    )
    # C. One bar touches both the stop and the target.
    print("C. one bar touches both exits")
    rows = [
        (25000, 25000, 25000, 25000),
        (25000, 25200, 24800, 25100),
        (25100, 25300, 24900, 25000),
        (25000, 25200, 24900, 25100),
        (25100, 26600, 23700, 25000),  # high >= 26,500 target and low <= 23,750 stop
        (25000, 25100, 24900, 25000),
    ]
    for policy in ("pessimistic", "ohlc", "olhc", "nearest"):
        print(f" intrabar={policy}")
        show(run(rows, intrabar=policy))
