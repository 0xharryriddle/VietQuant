---
id: costs_vn_rules
title: Costs and Vietnamese market rules
summary: Price bands, ticks, T+2 settlement and fees as VietQuant models them, and why costs decide results.
exercises: vn_band_hose, vn_tick_size, vn_round_trip_cost, vn_settlement_date, vn_trading_days
---
## What you will be able to do

- Compute daily floor and ceiling prices and the tick size on HOSE.
- Compute the settlement date and the cost of a round trip.
- Read the rules from `vietquant.markets` instead of memorising them.

## Why costs come first

A strategy that trades often earns its gross edge once and pays costs every time. A cost
assumption that is too low is a common reason that a backtest fails in practice. Model
commission, tax, slippage and the rules that stop a fill.

## Rules, as of the profiles bundled with VietQuant (late 2026)

Read them from the code, with their sources and history:

```bash
vietquant markets vn.hose
```

```python
from datetime import date
from decimal import Decimal

from vietquant.core.domain import Side
from vietquant.markets import get_market

hose = get_market("vn.hose")
ref = Decimal("25350")
print("tick at 25,350 VND:", hose.ticks.tick(ref))
print(
    "tick at 9,990 / 10,000 / 50,000:",
    [int(hose.ticks.tick(Decimal(p))) for p in ("9990", "10000", "50000")],
)
floor, ceiling = hose.limits(ref)
print("band +-7% around 25,350:", floor, ceiling)
print(
    "settlement of a buy on 2026-12-03 (T+2):",
    hose.calendar.add_trading_days(date(2026, 12, 3), hose.settlement_days),
)

qty = Decimal(1000)
buy = hose.fees.fee(Side.BUY, qty, Decimal(25000), Decimal(1))
sell = hose.fees.fee(Side.SELL, qty, Decimal(27000), Decimal(1))
print("fees on buying 1,000 at 25,000 and selling at 27,000:", buy, sell, "total", buy + sell)
```

```output
tick at 25,350 VND: 50
tick at 9,990 / 10,000 / 50,000: [10, 50, 100]
band +-7% around 25,350: 23600 27100
settlement of a buy on 2026-12-03 (T+2): 2026-12-07
fees on buying 1,000 at 25,000 and selling at 27,000: 37500 67500 total 105000
```

What the numbers show:

- **Band.** HOSE stocks may move at most ±7% from the reference price (UPCoM ±15%), rounded to
  the tick; a first listing day uses a wider band. The floor and ceiling are limits on where an
  order can match, not predictions. HNX (±10%) holds its last share session on 2026-12-23; its
  stocks are suspended for two days and trade on HOSE from 2026-12-28.
- **Tick.** On HOSE the tick is 10 VND below 10,000 VND, 50 VND from 10,000 to 49,950 VND and 100
  VND from 50,000 VND (ETFs and covered warrants differ).
- **Settlement.** Shares bought can be sold only after they settle, two trading days later
  (T+2), counting Vietnamese holidays; short selling of stocks is not allowed.
- **Fees.** The default schedule charges 15 bps commission each way (a broker default, not an
  exchange rule) and 10 bps tax on sales. Selling 27,000,000 VND of stock costs 67,500 VND; the
  round trip above costs 105,000 VND, 0.39% of the 27 million, before slippage.
- **Futures.** VN30F pays 100,000 VND per index point, marks to market daily and requires initial
  margin (17% in the bundled profile); its costs are per contract plus a small tax.

Rules change; `vietquant markets vn.hose --history` lists dated versions with sources, and
`--on DATE` shows the rules in force on a day. Use the version that applied when the trade
would have happened.

Do the exercises: `vietquant learn exercise costs_vn_rules`.
