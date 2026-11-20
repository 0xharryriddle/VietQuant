"""Generate the synthetic HOSE-style daily bars used by tutorial 9.

Prices are in VND, sit on the HOSE tick grid and move at most +-7% between closes. Bars are
dated on HOSE trading days only. The series is raw (not adjusted): on each ex-date in ``ACTIONS``
the reference price is cut by the action's price factor, as a real exchange does. The same
actions are listed in ``examples/lab/backtest_vn_hose.json``. The output is deterministic, so the
committed CSV can be regenerated with:

    python examples/tutorials/make_vn_bars.py
"""

from __future__ import annotations

import csv
from datetime import UTC, date, datetime, time
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from pathlib import Path

import vietquant as vq
from vietquant.markets import get_market

SYMBOLS = {"VNA": Decimal("42000"), "VNB": Decimal("18500"), "VNC": Decimal("67000")}
PERIODS = 330
# symbol -> (ex-date, reference-price factor): VNA pays 1,000 VND per share (applied below as
# (P - 1000) / P); VNB issues 10% bonus shares (1 / 1.1).
ACTIONS = {
    "VNA": (date(2026, 3, 12), None),
    "VNB": (date(2026, 6, 15), Decimal(1) / Decimal("1.1")),
}
DIVIDEND = Decimal(1000)
OUT = Path(__file__).resolve().parents[1] / "lab" / "vn_hose_bars.csv"


def main() -> None:
    rules = get_market("vn.hose")
    days = rules.calendar.trading_days(date(2025, 9, 1), date(2026, 12, 31))[:PERIODS]
    _, raw = vq.synthetic_universe(
        list(SYMBOLS),
        start=datetime(2025, 9, 1, tzinfo=UTC),
        periods=PERIODS,
        seed=11,
        annual_vol=0.30,
    )
    by_symbol: dict[str, list[vq.Bar]] = {s: [] for s in SYMBOLS}
    for bar in raw:
        by_symbol[bar.symbol].append(bar)

    def snap(price: Decimal, up: bool) -> Decimal:
        tick = rules.ticks.tick(price)
        return (price / tick).to_integral_value(ROUND_UP if up else ROUND_DOWN) * tick

    rows = []
    for symbol, start in SYMBOLS.items():
        prev_raw, prev = by_symbol[symbol][0].close, start
        ex_date = ACTIONS.get(symbol, (None, None))[0]
        for day, bar in zip(days, by_symbol[symbol], strict=True):
            if day == ex_date:
                factor = ACTIONS[symbol][1] or (prev - DIVIDEND) / prev
                prev = snap(prev * factor, False)
            floor, ceiling = rules.limits(prev)
            scale = prev / prev_raw
            close = min(max(snap(bar.close * scale, False), floor), ceiling)
            open_ = min(max(snap(bar.open * scale, False), floor), ceiling)
            high = min(max(snap(bar.high * scale, True), open_, close), ceiling)
            low = max(min(snap(bar.low * scale, False), open_, close), floor)
            stamp = datetime.combine(day, time(8, 0), tzinfo=UTC)  # 15:00 in Ho Chi Minh City
            rows.append((symbol, stamp.isoformat(), open_, high, low, close, int(bar.volume)))
            prev_raw, prev = bar.close, close
    with OUT.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} bars to {OUT.relative_to(OUT.parents[2])}")


if __name__ == "__main__":
    main()
