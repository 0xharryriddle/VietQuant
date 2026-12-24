# Global markets: universe and data

`vietquant.fund.universe` and `vietquant.fund.data` give the fund layer its instruments and its data plumbing: a catalogue of CME Group futures, USD-quoted G10 FX majors, crypto perpetuals, US ETFs and Vietnam members wired to the existing [market profiles](markets.md); FX translation, calendar alignment, continuous futures, a seeded synthetic global universe and a Kenneth French Data Library parser. Standard library only.

## The catalogue

```python
from vietquant.fund.universe import FUTURES, PERPS, US_ETFS, FX_MAJORS

print(f"{'root':4} {'product':30} {'exch':6} {'sector':12} {'mult':>9} {'tick':>10} {'tick $':>7}  verified")
for f in FUTURES.values():
    print(f"{f.root:4} {f.name:30} {f.exchange:6} {f.sector:12} {float(f.multiplier):>9g} {float(f.tick):>10g} {float(f.tick_value):>7g}  {f.verified}")
print()
print("verified by a CME search snippet:", sum(1 for f in FUTURES.values() if f.verified), "of", len(FUTURES))
print("perpetuals:", sorted(PERPS), "| FX majors:", FX_MAJORS, "| ETFs:", sorted(US_ETFS))
```

```text
root product                        exch   sector            mult       tick  tick $  verified
ES   E-mini S&P 500                 CME    equity_index        50       0.25    12.5  search-snippet
NQ   E-mini Nasdaq-100              CME    equity_index        20       0.25       5  search-snippet
RTY  E-mini Russell 2000            CME    equity_index        50        0.1       5  search-snippet
YM   E-mini Dow ($5)                CBOT   equity_index         5          1       5  False
ZN   10-Year T-Note                 CBOT   rates             1000   0.015625  15.625  search-snippet
ZB   U.S. Treasury Bond             CBOT   rates             1000    0.03125   31.25  False
ZF   5-Year T-Note                  CBOT   rates             1000  0.0078125  7.8125  False
ZT   2-Year T-Note                  CBOT   rates             2000 0.00390625  7.8125  False
CL   WTI Crude Oil                  NYMEX  energy            1000       0.01      10  search-snippet
NG   Henry Hub Natural Gas          NYMEX  energy           10000      0.001      10  False
GC   Gold                           COMEX  metals             100        0.1      10  False
SI   Silver                         COMEX  metals            5000      0.005      25  search-snippet
HG   Copper                         COMEX  metals           25000     0.0005    12.5  search-snippet
ZC   Corn (cents/bu)                CBOT   agriculture         50       0.25    12.5  search-snippet
ZS   Soybeans (cents/bu)            CBOT   agriculture         50       0.25    12.5  False
ZW   Chicago SRW Wheat (cents/bu)   CBOT   agriculture         50       0.25    12.5  search-snippet
6E   Euro FX                        CME    fx              125000      5e-05    6.25  search-snippet
6J   Japanese Yen                   CME    fx            1.25e+07      5e-07    6.25  False
6B   British Pound                  CME    fx               62500     0.0001    6.25  False
6A   Australian Dollar              CME    fx              100000      5e-05       5  False
6C   Canadian Dollar                CME    fx              100000      5e-05       5  False
BTC  Bitcoin (5 BTC)                CME    crypto               5          5      25  False
MBT  Micro Bitcoin (0.1 BTC)        CME    crypto             0.1          5     0.5  False
ETH  Ether (50 ETH)                 CME    crypto              50        0.5      25  search-snippet

verified by a CME search snippet: 11 of 24
perpetuals: ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] | FX majors: ('EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD') | ETFs: ['DBC', 'EEM', 'EFA', 'GLD', 'IEF', 'IWM', 'QQQ', 'SPY', 'TLT', 'VNM']
```

### Verification status of the futures specifications

`verified="search-snippet"` means a cmegroup.com snippet returned by a web search (checked 2026-11-30) displayed the contract unit, and for some contracts the tick. Those are the 11 roots with `search-snippet` above. **The other 13 roots are the standard published figures but were not individually confirmed**; their multiplier, tick and tick value agree with the usual CME tables, but check each `source_url` before relying on one. Initial margins are sector placeholders (`SECTOR_MARGIN`, for example 6 % of notional for equity index and 2 % for rates) and the perpetual tick and lot sizes are placeholders of exchange symbol filters; neither is a margin or filter schedule. cmegroup.com blocks scripted fetches, so nothing is scraped. A `FutureSpec` is a frozen record with `root`, `name`, `exchange`, `sector`, `multiplier`, `tick`, `source_url`, `verified`, `currency` and `months`; `future_spec(root)`, `cme_rules`, `future_member`, `fx_member`, `perp_member`, `etf_member`, `vietnam_member` and `member(symbol)` turn catalogue entries into engine `Instrument` and `MarketRules` objects. `cme_rules` passes the spec's `sector` as the `group` of `futures.contract`, so each root gets its CME week and holiday rules (the grains their 19:00-07:45 and 08:30-13:20 week; see [markets](markets.md#crypto-fx-and-futures)).

## Synthetic global universe

`synthetic_global_universe(seed, start, periods, symbols, ...)` generates daily bars for any mix of catalogue symbols, together with annualised carry, perpetual funding, short rates, regimes and the generated returns:

```python
from datetime import date
from decimal import Decimal as D

from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Strategy
from vietquant.fund.data import synthetic_global_universe, target_correlation, quarterly_expiry

u = synthetic_global_universe(21, date(2026, 1, 5), 60, ("ES", "ZN", "GC", "6E", "BTCUSDT"))
print(u.data.symbols, len(u.timestamps), "valuation days")
print("ES carry, first 3 days:", u.carry["ES"][:3], "(q - r_USD, earned inside the back-adjusted price)")
print("BTCUSDT funding per day, first 2:", u.funding["BTCUSDT"][:2])


class Hold(Strategy):
    name = "hold"

    def __init__(self, book):
        super().__init__()
        self.book, self.done = book, False

    def on_start(self, ctx):
        self.done = False

    def on_bar(self, ctx):
        if not self.done:
            for sym, q in self.book.items():
                ctx.order(sym, q)
            self.done = True


book = {"ES": D(2), "ZN": D(-3), "GC": D(1), "6E": D(2), "BTCUSDT": D("0.5")}
result = run_backtest(u.data, u.instruments, Hold(book), u.backtest_config(initial_cash=D(1_000_000), cost=ZeroCost()))
print("final equity", result.equity[-1], "| fills", len(result.fills))
print("target correlation ES-ZN", target_correlation("ES", "ZN"), "| ESZ6 expiry", quarterly_expiry("ES", 2026, 12))
```

```text
('6E', 'BTCUSDT', 'ES', 'GC', 'ZN') 60 valuation days
ES carry, first 3 days: [-0.03278260309470478, -0.03297284253620797, -0.035465789268240296] (q - r_USD, earned inside the back-adjusted price)
BTCUSDT funding per day, first 2: [0.0003618743125040858, 0.00018226638407205182]
final equity 1025961.475000 | fills 5
target correlation ES-ZN -0.09000000000000001 | ESZ6 expiry 2026-12-18
```

Conventions:

- **`periods` is calendar days** from `start` (UTC). Each member has a bar only on the trade dates of its venue's calendar (`markets[symbol].calendar.is_trade_date`: CME Globex for futures, which books its US-holiday sessions on the next business day, the NYSE for ETFs, Monday to Friday for FX, every day for perps). The path is drawn on every weekday (every day for perps); a closed day gets no bar and its move shows in the next bar's return, so the remaining bars keep their random draws. Bars close at 22:00 UTC (`day_ns`, `CLOSE_UTC`): at or after the close of every catalogue venue (NYSE 16:00 New York, CME Globex 16:00 Chicago, the 17:00 New York FX roll, on either side of DST) and inside the same date in New York, Chicago and UTC, so each venue dates a bar on its own trading day; perp funding settles at the next 00:00, 08:00 and 16:00 UTC. Open equals the previous close (the first bar is flat). Panels (`carry`, `funding`, `rates`, `returns`) share `GlobalUniverse.timestamps` (days on which any member trades), `None` meaning the member was closed.
- **Model:** `r = sigma / sqrt(A) * c_s * (L.z + sqrt(1 - |L|^2) e) + carry_{t-1} / A` with `A` = 252 (365 for perps), five factors (equity, rates, commodity, USD weakness, crypto) and a two-state Markov regime (stress: volatility times 2, risk-off loadings, equity drift -0.1 sd) normalised so unconditional volatility equals the target (`regime=None` disables it). Each symbol's stream derives from `(seed, name)`, so its path does not depend on which others are requested; symbols on one underlying (ES and SPY, BTC and BTCUSDT) share idiosyncratic noise. Hard-coded dividend yields, volatilities and loadings are order-of-magnitude figures, not calibrated.
- **Carry in the price or in cash flows.** Futures bars are back-adjusted continuous prices, so annualised carry `(S - F) / S` is earned inside the price (`carry_in_price`). FX spot carry (the rate differential) and perp funding are cash flows outside the price: use `carry["EURUSD"]` as rollover and `funding_schedules(u)` (a daily rate becomes three 8-hour settlements) with `Financing(funding=...)`. Futures run margined (`futures=FuturesConfig()`, set by `u.backtest_config()`). The fund runner books the perp funding but no FX spot rollover; each pod reports what it books in its [carry scope](hedge-fund.md#carry-scope).
- **Weekends.** Weekday assets get no weekend return; crypto-versus-equity correlations are measured on common weekdays.

The fund runner uses this generator as its `synthetic_global` source and the equity-curve identity `sum(q * (last - fill) * multiplier)` is tested on a mixed ES, ZN, GC, 6E and BTC-perp book.

## FX translation

The engine has **one account currency**: every instrument's currency must equal the rules' currency and the account's. Only USD-quoted pairs are catalogued (EURUSD, GBPUSD, AUDUSD, NZDUSD); JPY and CAD exposure comes through `6J` and `6C` futures. To bring a local-currency series into a base currency use the exact identity `(1 + r_base) = (1 + r_local)(1 + r_fx)`, with `r_fx` the return of the base value of one local unit:

```python
from vietquant.fund.data import base_per_local, fx_identity_error, local_returns_from_base, to_base_returns

print("local +10%, currency +5%:", to_base_returns([0.10], [0.05]))
print("and back:", local_returns_from_base([0.155], [0.05]))
print("USDJPY quote 150 as USD per JPY:", base_per_local([150.0], "USDJPY", "JPY", "USD"))
print("identity error on a price path:", fx_identity_error([100, 101, 99.5], [0.0067, 0.0066, 0.0068]))
```

```text
local +10%, currency +5%: [0.15500000000000025]
and back: [0.10000000000000009]
USDJPY quote 150 as USD per JPY: [0.006666666666666667]
identity error on a price path: 0.0
```

Hedged returns, hedge costs and multi-currency accounts are out of scope. Vietnam (VN30F and HOSE equities, VND) is available through `vietnam_member` but belongs in a separate VND account.

## Calendar alignment

Crypto trades seven days a week and futures five; holidays differ by venue. `align_series` forward-fills causally onto a timeline with a staleness limit and flags every fill; `panel_returns` never turns a fill into a return; `compound_to_timeline` compounds a seven-day series onto weekdays.

```python
from vietquant.fund.data import FillPolicy, align_series, day_ns, panel_returns

fri, mon = day_ns(date(2026, 1, 9)), day_ns(date(2026, 1, 12))
sat, sun = fri + 86_400 * 10**9, fri + 2 * 86_400 * 10**9
panel = align_series({"ES": ([fri, mon], [100.0, 101.0]), "BTC": ([fri, sat, sun, mon], [50.0, 51.0, 52.0, 53.0])},
                     FillPolicy(max_staleness_days=3), [fri, sat, sun, mon])
print("ES values", panel.values["ES"], "stale", panel.stale["ES"], "age", panel.age_days["ES"])
print("ES returns", panel_returns(panel)["ES"])
```

```text
ES values [100.0, 100.0, 100.0, 101.0] stale [False, True, True, False] age [0, 1, 2, 0]
ES returns [None, None, None, 0.010000000000000009]
```

A fill carries a `stale` flag, and the return over the gap is booked once on the next real observation.

## Continuous futures

`quarterly_expiry(root, year, month)` gives the last trading day in exchange business days, which are weekdays on which the NYSE is open, so Good Friday, Juneteenth and the other NYSE holidays do not count:

- Equity-index futures: the third Friday, or the business day before it. ESM6 stopped on Thursday 2026-06-18 because 19 June was Juneteenth.
- FX: the second business day before the third Wednesday.
- ZN and ZB: the seventh business day before the last business day of the month.
- ZF and ZT: the last business day of the month.

The rules do not know an exchange's ad hoc change. Pass `expiry` explicitly to `ContractSeries` for one, or for any other product.

`first_position_day(root, year, month)` gives the start of a Treasury contract's delivery period: the second business day before the first business day of the delivery month (2024-02-28 for ZNH4). Equity-index and FX contracts return `None`.

`quarterly_contracts` lists the contracts. `continuous_front` wraps `vietquant.data.continuous`: `adjust="difference"` is P&L-faithful for a multiplier book, and `"ratio"` is percentage-faithful. A contract named with a Treasury symbol such as `ZNH4` is never held into its delivery period. The stitch ends it on the business day before its first position day, so `roll="expiry"` leaves it `days_before` sessions before that day, not near its last trading day.

`continuous_to_bars` makes engine bars. Signed prices are not supported: the engines refuse a price at or below zero, so a contract that settled below zero (WTI on 2020-04-20) cannot be simulated. A `difference` adjustment can push old prices below zero; use `"ratio"` for those series.

```python
from vietquant.fund.data import continuous_front, synthetic_contract_chain

chain = synthetic_contract_chain("ES", 3, date(2024, 1, 2), 420, spot0=4800.0, annual_vol=0.15, carry=0.03)
cont = continuous_front(chain, roll="expiry", days_before=2, adjust="ratio")
print(len(chain), "contracts,", len(cont.rows), "continuous rows,", len(cont.rolls), "rolls")
print("first roll:", cont.rolls[0])
```

```text
6 contracts, 300 continuous rows, 5 rolls
first roll: RollEvent(day=datetime.date(2024, 3, 13), gap_day=datetime.date(2024, 3, 12), from_contract='ESH4', to_contract='ESM4', reason='expiry', old_close=Decimal('5317.25'), new_close=Decimal('5274.50'))
```

## Kenneth French Data Library

`parse_french_csv` reads the library's comma-separated layout: a free-text preamble, blocks with a header line, monthly (`YYYYMM`), annual (`YYYY`) and daily (`YYYYMMDD`) periods, the sentinels -99.99 and -999 mapped to `None`, and percent converted to decimals. Cells that are not numbers raise `ValueError` naming the line. `format_french_csv` writes the same layout. The example uses a **synthetic** file in that layout:

```python
from vietquant.fund.data import format_french_csv, parse_french_csv

text = """Synthetic factors in the layout of the French library (not real data)

,Mkt-RF,SMB,HML,RF
202001,  1.50,  0.30, -0.20, 0.10
202002, -2.00,  0.10,  0.40, 0.10
202003, -99.99, 0.20,  0.10, 0.10

Synthetic footer line.
"""
parsed = parse_french_csv(text)
block = parsed.block("monthly")
print(block.columns, block.periods, block.dates[-1])
print(block.data["Mkt-RF"], "(percent / 100, sentinel to None)")
print(format_french_csv(parsed).splitlines()[2:5])
```

```text
('Mkt-RF', 'SMB', 'HML', 'RF') (202001, 202002, 202003) 2020-03-31
[0.015, -0.02, None] (percent / 100, sentinel to None)
[',Mkt-RF,SMB,HML,RF', '202001,1.50,0.30,-0.20,0.10', '202002,-2.00,0.10,0.40,0.10']
```

`download_french(dataset, cache_dir)` fetches `<dataset>_CSV.zip` from the library once into `cache_dir` (one request, hard timeout, 50 MB cap, no retries) and `load_french` parses it; the network is used only when you call them, and only when the cache file is missing. Pass the library file stem such as `F-F_Research_Data_Factors`. The fixed-width `.txt` layouts are not supported. Source: [Kenneth R. French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

## Licensing

- **Kenneth French library.** The parser ships; **the data do not**. You download them yourself under the library's terms (research use; do not redistribute or commit them). Tests use only a synthetic file. The library moved from CRSP legacy (FIZ/SIZ) to Flat File Format 2.0 (CIZ) around the January 2025 update, where monthly returns are compounded daily returns per the library's own notice, so history differs from older downloads: record the download date.
- **Binance Vision.** Its market data is licensed CC BY-NC-SA and its terms forbid use in hedge-fund tools, so VietQuant does **not** use it. Crypto perpetual examples are synthetic; if you use perp data, use your own licensed source.
- **Fung–Hsieh factors** are licensed for academic research and are not bundled; supply your own series to `fung_hsieh_regression` ([fund risk](fund-risk.md)).
- **CME Group** contract specifications are not scraped; the catalogue stores per-product `source_url` links and the verification status above.

## Pitfalls

- The synthetic generator's loadings, volatilities and yields are not calibrated; do not draw market conclusions from it.
- `difference` back-adjustment can make old prices negative; `Bar` rejects those. Use `ratio` when only returns matter.
- `quarterly_expiry` takes NYSE holidays as the exchange's closed days; an ad hoc change by the exchange needs `ContractSeries(expiry=...)`. The generic `vietquant.markets.futures.expiry_date` applies no holiday adjustment.
- Vietnam: price limits (about ±7 % on HOSE), foreign room, lot sizes and no practical short selling of cash equities change what a strategy can do; see [markets](markets.md) and [tutorial 9](tutorials/09-vietnamese-market.md).

## Validation

`tests/test_fund_data.py` and `test_fund_universe.py`: tick values against the published CME figures; volatility and correlation within four standard errors of their targets (`regime=None`, 4,200 days); the stress-to-calm volatility ratio near 2; the FX identity error below 1e-14; the roll ratio against the analytic `exp(-carry * dT)`; a mixed futures, FX and perp book's P&L against `sum(q * (last - fill) * multiplier)`; and a French synthetic-file round trip.

## References

Koijen, Moskowitz, Pedersen, Vrugt (2018), "Carry", *J. Financial Economics* 127(2); CME Group contract specifications (per-product `source_url`); Kenneth R. French Data Library.

See also: [hedge fund overview](hedge-fund.md), [markets](markets.md), [financing, margin and settlement](financing.md), [tutorial 30](tutorials/30-global-hedge-fund.md).
