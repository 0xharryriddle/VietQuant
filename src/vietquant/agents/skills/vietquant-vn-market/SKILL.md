---
name: vietquant-vn-market
description: Apply Vietnamese market rules correctly (HOSE, HNX, UPCoM, VN30F) - price bands, tick sizes, board lots, T+2 settlement, trading sessions, holidays, fees and the VN30 futures contract. Use when a backtest, simulation or question involves Vietnamese stocks or futures, order validity, settlement dates or trading calendars.
license: Apache-2.0
compatibility: Needs the vietquant command. Rules are those of the installed VietQuant version; check them against the exchange before relying on them.
---

# Vietnamese market rules

The numbers below are generated from `vietquant.markets` when this skill is installed, so they match the installed version. Ask the registry, do not recall rules from memory.

```bash
vietquant markets                              # list venue profiles
vietquant markets vn.hose --json              # full rules of one venue
vietquant markets vn.hose --on 2021-06-01     # the rules in force on a date
vietquant markets vn.hose --history           # every dated rule version and its sources
```

<!-- vietquant:vn-rules-table -->

## Rules of thumb that decide backtests

- **Units.** Feeds quote stock prices in thousands of VND (25.35 means 25,350 VND). Convert before using ticks and bands; VN30F prices are index points.
- **Settlement.** Shares bought on day D are sellable from the settlement day in the table (trading days, holidays skipped). A sell of unsettled shares is rejected, not filled. Short selling is not allowed. A next-day round trip in a backtest is a bug.
- **Rules change.** HOSE settlement was one day longer before 2022-08-29, the board lot was 10 before 2021-01-04, and the odd-lot board opened on 2022-09-12. Use the rulebook version of each trade date (`--on`), never today's rules for old periods.
- **Bands and locks.** A stock that closes at the ceiling with open = high = low = close is locked: buys do not fill and day orders lapse. The first listing day and the return from a long suspension use the wide band.
- **Ticks are on the price, not the percentage.** Band limits round inward to the tick grid: the ceiling down, the floor up.
- **Costs.** Commission applies to both legs; the sale tax applies to sales only. VN30F pays a fixed fee per contract plus a small tax on each fill.
- **VN30F.** Contract value is index points times the multiplier; initial margin is a share of that value; the position is marked to market every day; the last trading day is the third Thursday of the month, or the previous trading day when it is a holiday.
- **Sessions.** An order outside its session is queued or rejected by the venue. HNX had an after-hours session at a fixed price; HOSE has none. Check the session table before simulating intraday fills.
- **HNX shares moved to HOSE.** The last HNX share session was 2026-12-23; the shares were suspended on 2026-12-24 and 2026-12-25 and trade on HOSE from 2026-12-28. `vn.hnx` describes HNX up to 2026-12-23 and refuses every order from 2026-12-24: use `vn.hose` for these shares now, and `vietquant.markets.vn_history.hnx_to_hose()` for a backtest across the date. UPCoM, bonds and VN30F stay with HNX.
- **Not law yet.** Short selling, securities lending and T+0 are only under study: do not backtest them as law.

## Checking an order in code

```python
from decimal import Decimal
from vietquant.core.domain import Side
from vietquant.markets import get_market
from vietquant.markets.vn import price_limits

hose = get_market("vn.hose")
floor, ceiling = price_limits(hose, Decimal("25350"))
reason = hose.check_order(Side.BUY, Decimal("100"), Decimal("25400"), Decimal("25350"))
```

`check_order` returns the reason an order would be rejected, or `None`. Through MCP, call `markets` for a profile and `backtest` with `market` or `markets` so the engine applies the rules.

## Honest limits

Broker commissions and VN30F per-contract fees are broker-specific defaults, not exchange rules. Negotiated trades and ex-rights-day bands are not modelled. The rules were read from public exchange and broker documents; `vietquant markets ID --history` lists the sources.
