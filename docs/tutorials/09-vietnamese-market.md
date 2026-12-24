---
description: "Backtest under HOSE rules: price bands, lots, T+2 settlement, ATC orders, taxes and corporate actions on synthetic data."
---

# Tutorial 9: The Vietnamese market

You backtest a strategy on synthetic Ho Chi Minh Stock Exchange (HOSE) stocks under the exchange's rules: tick grid, board lots, ±7% price band, T+2 settlement, closing-auction orders, the 0.1% sale tax, and a cash dividend plus a bonus-share issue. You compare each result with the same run without market rules, so you can see what each rule costs. The reference for the profiles is [Markets](../markets.md).

**Prerequisites:** `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (pandas is used to read tables) or an editable install of the repo. Run the commands from the repository root, because the example data and configs are read from `examples/`. About 30 minutes. All data is synthetic.

Run the numbered blocks in order, in one script or one session. Later blocks reuse names defined earlier.

## 1. Read the HOSE profile

A market profile is a `MarketRules` object. `describe()` returns it as plain data:

```python
from decimal import Decimal

from vietquant.markets import get_market, list_markets, vn

print(list_markets())
hose = get_market("vn.hose")
info = hose.describe()
for key in ("currency", "timezone", "lot_size", "odd_lot_allowed", "band_pct", "settlement_days", "sell_unsettled", "allow_short"):
    print(f"{key:16s}{info[key]}")
print("fees          ", info["fees"])
print("ticks         ", info["ticks"])
print("order types   ", info["order_types"])
for s in info["sessions"]:
    print(f"{s['phase']:16s}{s['start']} - {s['end']}")
```

```text
['crypto.perp', 'crypto.spot', 'futures.cme', 'fx.spot', 'us.equity', 'vn.hnx', 'vn.hose', 'vn.hose.etf', 'vn.upcom', 'vn.vn30f']
currency        VND
timezone        Asia/Ho_Chi_Minh
lot_size        100
odd_lot_allowed True
band_pct        0.07
settlement_days 2
sell_unsettled  False
allow_short     False
fees           {'commission_bps': '15', 'sell_tax_bps': '10', 'per_contract': '0'}
ticks          [['0', '10'], ['10000', '50'], ['50000', '100']]
order types    ['LO', 'ATO', 'ATC', 'MTL']
opening_auction 09:00:00 - 09:15:00
continuous      09:15:00 - 11:30:00
break           11:30:00 - 13:00:00
continuous      13:00:00 - 14:30:00
closing_auction 14:30:00 - 14:45:00
```

Prices are in VND. The tick is 10 VND below 10,000, 50 VND from 10,000 to 50,000 and 100 VND above. `ticks` lists the price at which each tick size starts. The two fee figures are defaults, not facts about your broker: 15 bps commission is a typical broker rate, and 10 bps is the personal income tax on every sale. Replace them with your own schedule through the `costs` block of a config.

## 2. Check orders against the rules

`limits(reference)` returns the floor and ceiling for a day, given the previous close. `check_order` returns the reason an order would be rejected, or `None`:

```python
ref = Decimal("26850")
print("limits:", hose.limits(ref))
print("first day:", vn.price_limits(hose, ref, first_day=True))
print("tick at 9,990 / 26,850 / 120,000:", [hose.ticks.tick(Decimal(p)) for p in (9990, 26850, 120000)])
orders = [
    ("buy", "100", "26850"),
    ("buy", "150", "26850"),
    ("buy", "100", "26855"),
    ("buy", "100", "28750"),
    ("sell", "100", "24950"),
    ("buy", "50", "26850"),
    ("buy", "600000", "26850"),
]
for side, qty, price in orders:
    print(side, qty, price, "->", hose.check_order(side, Decimal(qty), Decimal(price), ref))
```

```text
limits: (Decimal('25000'), Decimal('28700'))
first day: (Decimal('21500'), Decimal('32200'))
tick at 9,990 / 26,850 / 120,000: [Decimal('10'), Decimal('50'), Decimal('100')]
buy 100 26850 -> None
buy 150 26850 -> quantity 150 is neither a board lot (multiple of 100) nor an odd lot (1-99)
buy 100 26855 -> price 26855 is not on the tick grid (50)
buy 100 28750 -> price 28750 is outside the daily band [25000, 28700]
sell 100 24950 -> price 24950 is outside the daily band [25000, 28700]
buy 50 26850 -> None
buy 600000 26850 -> quantity 600000 exceeds the venue maximum 500000
```

The band is 7% of the reference, rounded inward to the tick grid: 26,850 × 1.07 = 28,729.5 becomes 28,700, and 26,850 × 0.93 = 24,970.5 becomes 25,000. A stock's first listing day and its return after a long suspension use a ±20% band, available through `vn.price_limits(..., first_day=True)`. Quantities are either whole board lots of 100 or an odd lot of 1 to 99 shares, so 150 is rejected and 50 is accepted. A single board-lot order is capped at 500,000 shares. This check does not know about sessions or settlement; the backtest engine adds those (sections 5 and 7).

## 3. Read the calendar

The calendar uses Ho Chi Minh City time, Monday to Friday, and the exchanges' announced holidays for 2023 to 2027. Outside those years it falls back to a computed baseline, as the source says. Tết 2026 starts on 17 February:

```python
from datetime import date

from vietquant.markets import vn_calendar

cal = hose.calendar
print("source of the 2026 list:", vn_calendar.holiday_source(2026), "| Tet 2026 (lunar new year):", vn_calendar.tet_date(2026))
print("2027 list:", vn_calendar.holiday_source(2027), "| Tet 2027:", vn_calendar.tet_date(2027))

closed = [d for d in vn_calendar.vn_holidays(2026) if d.month <= 2]
print("weekday closures Jan-Feb 2026:", *(d.isoformat() + d.strftime(" %a,") for d in sorted(closed)))
print("trading days 9-27 Feb 2026:", *(d.strftime("%d%a") for d in cal.trading_days(date(2026, 2, 9), date(2026, 2, 27))))

for bought in (date(2026, 2, 5), date(2026, 2, 12), date(2026, 2, 13)):
    print(f"bought {bought} ({bought:%a}) -> sellable from", cal.add_trading_days(bought, 2))
```

```text
source of the 2026 list: official | Tet 2026 (lunar new year): 2026-02-17
2027 list: official | Tet 2027: 2027-02-06
weekday closures Jan-Feb 2026: 2026-01-01 Thu, 2026-01-02 Fri, 2026-02-16 Mon, 2026-02-17 Tue, 2026-02-18 Wed, 2026-02-19 Thu, 2026-02-20 Fri,
trading days 9-27 Feb 2026: 09Mon 10Tue 11Wed 12Thu 13Fri 23Mon 24Tue 25Wed 26Thu 27Fri
bought 2026-02-05 (Thu) -> sellable from 2026-02-09
bought 2026-02-12 (Thu) -> sellable from 2026-02-23
bought 2026-02-13 (Fri) -> sellable from 2026-02-24
```

The exchanges close for the whole week of 16 to 20 February; the profile labels all five days Tết. The 2027 line says `official` because HOSE and HNX published the 2027 list in December 2026. Years without an announced list, such as 2028, say `computed`: they use a baseline built from the lunar calendar and the Labour Code. That baseline cannot know announced bridge days such as 2 January 2026, which is also in the closure list above. T+2 counts trading days, so shares bought on Thursday 12 February are not sellable until Monday 23 February. The backtest engine uses the same arithmetic.

## 4. Know the VN30 futures expiries

VN30F contracts expire on the third Thursday of the contract month, or on the previous trading day when the exchange is closed:

```python
for month in range(1, 5):
    expiry = vn.vn30f_expiry(2026, month)
    print(vn.vn30f_symbol(2026, month), expiry, expiry.strftime("%a"))
print("listed on 2026-02-02:", [vn.vn30f_symbol(y, m) for y, m in vn.vn30f_contract_months(date(2026, 2, 2))])
print("KRX-style code:", vn.vn30f_symbol(2026, 3, "krx"), "->", vn.parse_vn30f_symbol("41I1G3000"))
f30 = get_market("vn.vn30f")
print(f30.describe()["fees"], "band", f30.band.pct, "short", f30.allow_short)
```

```text
VN30F2601 2026-01-15 Thu
VN30F2602 2026-02-13 Fri
VN30F2603 2026-03-19 Thu
VN30F2604 2026-04-16 Thu
listed on 2026-02-02: ['VN30F2602', 'VN30F2603', 'VN30F2606', 'VN30F2609']
KRX-style code: 41I1G3000 -> (2026, 3)
{'commission_bps': '0.85', 'sell_tax_bps': '0', 'per_contract': '7250'} band 0.07 short True
```

The third Thursday of February 2026 is the 19th, inside the Tết closure, so the February contract expires on Friday 13 February. At any date four contracts are listed: the current and next month, then the next two quarter-end months. The per-contract fee is in VND. For futures, `commission_bps` carries the personal income tax on notional (see the profile's `notes`), not a broker commission. The bar engine accepts `vn.vn30f` like any other profile, but the tutorial's strategy trades stocks; see [Markets](../markets.md#vietnam) for the contract specification.

## 5. Generate synthetic HOSE data

`examples/lab/vn_hose_bars.csv` holds 330 daily bars for three stocks, `VNA`, `VNB` and `VNC`, from 3 September 2025. `examples/tutorials/make_vn_bars.py` writes it from the library's synthetic generator, rescaled to VND, snapped to the tick grid, and clipped to the daily band. Bars are stamped at 15:00 Ho Chi Minh City time on trading days only. The series is raw, not adjusted: on the two ex-dates used below, the reference price drops by the corporate action, as it does on a real exchange.

```python
import pandas as pd

bars = pd.read_csv("examples/lab/vn_hose_bars.csv", parse_dates=["timestamp"])
print(bars.head(3).to_string(index=False))
print(bars.groupby("symbol").close.agg(["count", "min", "max"]))

bars["date"] = bars.timestamp.dt.strftime("%Y-%m-%d")
bars["move"] = bars.groupby("symbol").close.pct_change()
ex_dates = {("VNA", "2026-03-12"), ("VNB", "2026-06-15")}
is_ex = [(s, d) in ex_dates for s, d in zip(bars.symbol, bars.date, strict=True)]
print("largest close-to-close move away from the ex-dates:", round(bars.move[[not x for x in is_ex]].abs().max(), 4))
print(bars[is_ex][["symbol", "date", "close", "move"]].to_string(index=False))
```

```text
symbol                 timestamp  open  high   low  close  volume
   VNA 2025-09-03 08:00:00+00:00 41150 42050 41100  42000 1213217
   VNA 2025-09-04 08:00:00+00:00 41950 42300 41900  42100  700747
   VNA 2025-09-05 08:00:00+00:00 41950 42400 41850  42250 1023696
        count    min     max
symbol                      
VNA       330  15000   44950
VNB       330   6170   22000
VNC       330  65500  102100
largest close-to-close move away from the ex-dates: 0.0619
symbol       date  close      move
   VNA 2026-03-12  25200 -0.030769
   VNB 2026-06-15   9170 -0.083000
```

## 6. Backtest with and without `market`

The lab config below holds the three stocks with an inverse-volatility allocation, rebalanced every 21 bars. It sets `"market": "vn.hose"`, a corporate-action list and a 5% dividend tax (the Vietnamese personal rate), and leaves out `costs`, so the venue's fee schedule applies.

<!-- file: examples/lab/backtest_vn_hose.json -->
```json
{
  "title": "Inverse-volatility allocation · synthetic HOSE stocks",
  "data": {"csv": "vn_hose_bars.csv"},
  "market": "vn.hose",
  "strategy": {"name": "inverse_volatility", "params": {"window": 60, "rebalance_every": 21}},
  "account": {"initial_cash": "1000000000"},
  "corporate_actions": {
    "actions": [
      {"symbol": "VNA", "ex_date": "2026-03-12", "type": "dividend", "value": "1000"},
      {"symbol": "VNB", "ex_date": "2026-06-15", "type": "bonus", "value": "0.1"}
    ],
    "dividend_tax": "0.05"
  },
  "benchmark": "VNA"
}
```

Run it with and without the `market` key:

```python
import json
from pathlib import Path

import vietquant as vq

path = Path("examples/lab/backtest_vn_hose.json")
cfg = json.loads(path.read_text())

hose_run = vq.run_backtest_config(cfg, base_dir=path.parent)
plain_run = vq.run_backtest_config({k: v for k, v in cfg.items() if k != "market"}, base_dir=path.parent)

for name, run in (("no market", plain_run), ("vn.hose", hose_run)):
    p, t = run.summary["performance"], run.summary["trading"]
    print(f"{name:10s} return={p['total_return']:+.2%}  fees={t['fees']:>12,.0f}  fills={run.summary['fills']}  warnings={len(run.result.warnings)}")
```

```text
no market  return=-14.55%  fees=           0  fills=39  warnings=0
vn.hose    return=-14.72%  fees=   2,437,319  fills=39  warnings=0
```

The same run works from the CLI: `vietquant lab backtest examples/lab/backtest_vn_hose.json --html vn.html`.

Without `market`, the engine treats the stocks as generic instruments with a lot size of 1, no fees and no settlement lag. With it, quantities are whole lots, every fill pays 15 bps and every sale a further 10 bps, and shares are locked for two trading days after a buy. This strategy rebalances monthly and never sells shares it has just bought, so the visible differences are the fees alone, about 0.24% of the starting capital.

## 7. Corporate actions

Two actions are in the config: `VNA` pays 1,000 VND per share on 2026-03-12, and `VNB` issues 10 bonus shares per 100 held on 2026-06-15. The engine applies each at the first bar dated on or after the ex-date. Check the dividend against the cash ledger. The cash dividend is credited net of the 5% tax:

```python
tables = hose_run.tables()
fills = tables["fills"].to_pandas()
equity = tables["equity"].to_pandas().set_index("ts")


def held(symbol, day):
    f = fills[(fills.symbol == symbol) & (fills.ts <= pd.Timestamp(day, tz="UTC"))]
    return f.quantity.where(f.side == "buy", -f.quantity).sum()


day, prev = pd.Timestamp("2026-03-12 08:00", tz="UTC"), pd.Timestamp("2026-03-11 08:00", tz="UTC")
qty = held("VNA", "2026-03-11 08:00")
print(f"VNA shares held on 2026-03-11: {qty:,.0f}")
print(f"cash change on the ex-date:    {equity.cash[day] - equity.cash[prev]:,.0f}")
print(f"1,000 VND x shares x (1 - 5%): {1000 * qty * 0.95:,.0f}")
```

```text
VNA shares held on 2026-03-11: 9,909
cash change on the ex-date:    9,413,550
1,000 VND x shares x (1 - 5%): 9,413,550
```

For the bonus shares, hold `VNB` from the start and compare runs with and without the action list:

```python
hold = {**cfg, "strategy": {"name": "buy_and_hold", "params": {"weights": {"VNB": 0.9}}}}
with_actions = vq.run_backtest_config(hold, base_dir=path.parent)
without = vq.run_backtest_config({k: v for k, v in hold.items() if k != "corporate_actions"}, base_dir=path.parent)

for name, run in (("without actions", without), ("with bonus 10%", with_actions)):
    pos = run.result.final_positions[0]
    print(f"{name:16s} {pos.symbol} shares={pos.quantity:>8}  avg cost={float(pos.avg_price):>10,.1f}  final equity={float(run.result.equity[-1]):>15,.0f}")
```

```text
without actions  VNB shares=   51300  avg cost=  18,400.0  final equity=    475,324,120
with bonus 10%   VNB shares=   56430  avg cost=  16,727.3  final equity=    517,390,120
```

The bonus issue adds 10% more shares at zero cost, so the average cost falls by 1/1.1, and fractional shares are paid in cash. The raw price series has already dropped by the same factor on the ex-date, so the position's value is continuous across the action. A backtest on raw prices that ignores the action list ends with 8% less equity here (475 million against 517 million VND): the shares are missing but the price drop remains. The same applies to dividends. Either supply the actions or backtest on adjusted prices, never raw prices alone.

## 8. Trade the closing auction with a custom strategy

On HOSE, an ATC order joins the closing auction at 14:30 to 14:45 and fills at the closing price; ATO does the same at the open. In the engine, `ctx.order(symbol, quantity, type="ATC")` fills at the close of the next trading bar, and `type="ATO"` at the open. Neither takes a limit price.

The strategy below buys at the ATC after a 4% fall over five bars and tries to sell at the next ATO. A sell that the venue rejects is simply sent again on the next bar. `examples/tutorials/vn_atc_dip.py`:

<!-- file: examples/tutorials/vn_atc_dip.py -->
```py
"""Tutorial 9 strategy: buy the closing auction after a dip, sell at the next opening auction."""

from decimal import Decimal

import vietquant as vq


class AtcDip(vq.Strategy):
    """Buy a symbol at the ATC after its close drops more than ``dip`` below the close
    ``lookback`` bars earlier, and try to sell it at the next ATO. A sell that the venue
    rejects is simply sent again on the next bar."""

    name = "atc_dip"

    def __init__(self, lookback: int = 5, dip: float = 0.04, weight: float = 0.25) -> None:
        if lookback < 2 or not 0 < dip < 1 or not 0 < weight <= 0.5:
            raise ValueError("need lookback >= 2, 0 < dip < 1 and 0 < weight <= 0.5")
        super().__init__(lookback=lookback, dip=dip, weight=weight)
        self.lookback, self.dip, self.weight = lookback, dip, weight

    def on_bar(self, ctx: vq.Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.history(symbol, self.lookback + 1)
            if len(closes) <= self.lookback or ctx.open_orders(symbol):
                continue
            held = ctx.portfolio.position(symbol).quantity
            if held > 0:
                ctx.order(symbol, -held, type="ATO")
            elif closes[-1] <= closes[0] * Decimal(1 - self.dip):
                shares = ctx.portfolio.equity * Decimal(self.weight) / closes[-1]
                ctx.order(symbol, shares, type="ATC")  # rounded down to whole 100-share lots
```

Backtest it three ways: without market rules; with the same fee schedule but no other rule (`costs` set explicitly), which isolates the fees; and under `vn.hose`:

```python
import sys
from collections import Counter

sys.path.insert(0, "examples/tutorials")
from vn_atc_dip import AtcDip

vq.register_strategy("atc_dip", AtcDip)

atc = {**cfg, "strategy": {"name": "atc_dip", "params": {}}}
no_market = {k: v for k, v in atc.items() if k != "market"}
costs_only = {**no_market, "costs": {"commission_bps": "15", "sell_tax_bps": "10"}}

runs = {
    "no market": vq.run_backtest_config(no_market, base_dir=path.parent),
    "costs only": vq.run_backtest_config(costs_only, base_dir=path.parent),
    "vn.hose": vq.run_backtest_config(atc, base_dir=path.parent),
}
for name, run in runs.items():
    status = Counter(o.status.value for o in run.result.orders)
    perf = run.summary["performance"]
    print(f"{name:11s} return={perf['total_return']:+.2%}  fees={run.summary['trading']['fees']:>12,.0f}  {dict(status)}")
```

```text
no market   return=-7.49%  fees=           0  {'filled': 232}
costs only  return=-17.63%  fees= 105,623,723  {'filled': 232}
vn.hose     return=-10.95%  fees=  87,643,732  {'filled': 190, 'rejected': 95}
```

Under `vn.hose`, 95 of 285 orders are rejected, and all for the same reason. Look at why, and at the first few orders:

```python
orders = runs["vn.hose"].tables()["orders"].to_pandas()
rejected = orders[orders.status == "rejected"]
generic = rejected.reason.str.replace(r"\d{4}-\d\d-\d\d", "<date>", regex=True).str.replace(r"selling \d+", "selling N", regex=True)
print(generic.value_counts().to_string())
print(orders.head(6)[["ts", "symbol", "side", "type", "quantity", "status", "filled_quantity"]].to_string())
print(rejected.iloc[0].reason)
```

```text
reason
selling N but only 0 shares are settled (T+2 on vn.hose, <date>; next shares sellable from <date>)    95
                         ts symbol  side      type  quantity    status  filled_quantity
0 2025-09-17 08:00:00+00:00    VNA   buy  at_close    5900.0    filled           5900.0
1 2025-09-18 08:00:00+00:00    VNA  sell   at_open    5900.0  rejected              0.0
2 2025-09-19 08:00:00+00:00    VNA  sell   at_open    5900.0    filled           5900.0
3 2025-09-22 08:00:00+00:00    VNA   buy  at_close    6100.0    filled           6100.0
4 2025-09-22 08:00:00+00:00    VNB   buy  at_close   12900.0    filled          12900.0
5 2025-09-23 08:00:00+00:00    VNA  sell   at_open    6100.0  rejected              0.0
selling 5900 but only 0 shares are settled (T+2 on vn.hose, 2025-09-19; next shares sellable from 2025-09-22)
```

The strategy signals a buy on 17 September, and the ATC order fills at the close of 18 September. Those shares settle on 22 September. The strategy's sell, sent on 18 September for the next open, arrives on 19 September, one trading day too early, and the engine rejects it with the number of shares that are settled (none), the cycle that locked them and the date they become sellable. The strategy sends it again on 19 September, and it fills at the open of 22 September. Every round trip is therefore one trading day longer than the strategy intends, and the rejection is visible in the order table instead of silently disappearing.

The three runs separate what each rule does. The cost-only run pays 105.6 million VND in fees over 116 round trips. Under `vn.hose` there are 95 round trips, roughly one rejected sell each, and 87.6 million VND of fees, because every position is held a day longer and the strategy has fewer chances to enter. The return ordering of the three runs belongs to this synthetic path and this strategy. Do not read it as a statement about T+2.

The fee schedule is exact in the fills. A buy pays the 15 bps commission, and a sell pays that plus 10 bps tax:

```python
fills = runs["vn.hose"].tables()["fills"].to_pandas()
for side in ("buy", "sell"):
    row = fills[fills.side == side].iloc[0]
    print(f"first {side}: notional={row.notional:>14,.0f}  fee={row.fee:>10,.1f}  fee/notional={row.fee / row.notional:.4f}")

bars_by_day = bars.set_index(["symbol", "date"]).close
first = fills.iloc[0]
print("first fill:", first.symbol, first.ts.strftime("%Y-%m-%d"), "price", first.price, "| that day's close", bars_by_day[first.symbol, first.ts.strftime("%Y-%m-%d")])
```

```text
first buy: notional=   247,505,000  fee= 371,257.5  fee/notional=0.0015
first sell: notional=   236,295,000  fee= 590,737.5  fee/notional=0.0025
first fill: VNA 2025-09-18 price 41950.0 | that day's close 41950
```

## 9. See the price band reject an order

A limit order outside the band never reaches the market. This strategy sends two limit buys on its third bar, one 10% above the last close and one at 7% above it:

```python
from decimal import Decimal


class BandProbe(vq.Strategy):
    """Send two limit buys on the third bar: one 10% above the close, one at 7% above."""

    name = "band_probe"

    def on_bar(self, ctx: vq.Context) -> None:
        if len(ctx.history("VNA", 5)) == 3:
            close = ctx.price("VNA")
            ctx.order("VNA", Decimal(100), limit=close * Decimal("1.10"))
            ctx.order("VNA", Decimal(100), limit=close * Decimal("1.07"))


vq.register_strategy("band_probe", BandProbe)
probe = vq.run_backtest_config({**cfg, "strategy": {"name": "band_probe", "params": {}}}, base_dir=path.parent)
print(probe.tables()["orders"].to_pandas()[["ts", "side", "type", "limit_price", "status", "avg_price", "reason"]].to_string())
```

```text
                         ts side   type  limit_price    status  avg_price                                                reason
0 2025-09-05 08:00:00+00:00  buy  limit      46450.0  rejected        NaN  price 46450 is outside the daily band [39300, 45200]
1 2025-09-05 08:00:00+00:00  buy  limit      45200.0    filled    42850.0
```

The reference is the previous trading day's close, so the first bar of a series has no band. The 7% order is snapped to the tick grid (45,207.5 becomes 45,200, down for a buy) and fills at the next open, well inside the band. A bar whose four prices are all at the ceiling is limit-locked: buys wait at the ceiling and do not fill, and sells at the floor behave the same way.

## What is and is not modelled

Modelled in the bar engine, from the `vn.hose` profile:

- Lot and odd-lot sizes, the tick grid, the maximum order size, and the ±7% band around the previous close, rescaled on ex-dates.
- Trading days from the announced 2023 to 2027 holiday lists, so orders wait through Tết and a T+2 lock counts trading days.
- T+2 share settlement with cash available immediately, and no short selling. Shares bought from 2022-08-25 are sellable from 13:00 on T+2 (the afternoon session), so on intraday bars a sell of them in the morning of T+2 is rejected; on daily bars the whole T+2 date counts. Shares bought up to 2022-08-24 were sellable from the open of T+3; [Markets](../markets.md) has the cut-over.
- ATO and ATC orders at the open and the close of the day, and limit-locked bars.
- Fees: commission and the 0.1% sale tax, as venue defaults or from `costs`. Cash dividends (with tax), bonus shares and splits. A bonus or split keeps every share's settlement lock: shares derived from unsettled ones stay locked with them (a fraction is never freed by rounding), and with a `listing_date` the new shares stay unsellable until it.

Not modelled:

- The auction mechanism itself: there is no matching price, imbalance or queue. An ATC order fills at the bar's close plus any slippage you configure.
- Intraday trading phases on daily data, the unmatched-order expiry at 14:45, odd-lot boards (odd lots trade as ordinary orders here), block trades, and the wider band on a stock's first day.
- Real bonus shares list weeks after the ex-date. The engine adds them on the ex-date and keeps them unsellable only if the action has a `listing_date`. A cash dividend without `payment_date` is credited as cash on the ex-date; with one it is a receivable, not cash, until that date.
- Broker margin, the exact fee schedule of your broker, and holidays announced after the official lists.
- The move of HNX shares to HOSE is not part of this `vn.hose` run. The last HNX share session was 2026-12-23: `markets.get_rulebook("vn.hnx")` refuses every order from 2026-12-24, and `vietquant.markets.vn_history.hnx_to_hose()` follows one moved stock across the date ([Markets](../markets.md)).
- The synthetic bars carry no information about any real stock. All figures here are simulations, not evidence about tradable performance.

## Next steps

- [Markets](../markets.md): every built-in profile, plus how to register your own.
- [Configuration](../configuration.md#markets): the `market` and `corporate_actions` blocks.
- [Tutorial 3: Write a strategy](03-write-a-strategy.md): packaging a strategy like `AtcDip` as a plugin.
- [Tutorial 10: Portfolio optimization](10-portfolio-optimization.md) and [Tutorial 11: A machine-learning pipeline](11-ml-pipeline.md): the next two tutorials.
- [Methodology](../methodology.md): the biases to avoid and how to report results.
