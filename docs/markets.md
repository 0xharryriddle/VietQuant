# Markets

`vietquant.markets` describes the venues you trade on: trading calendar, sessions and auction phases, tick ladder, lot size, daily price band, settlement cycle, short-selling and fee schedule. One `MarketRules` object is shared by the bar backtest engine, the event runtime's simulated venue and the pre-trade risk engine, so a rule enforced in research is the same rule enforced in paper and live trading.

```python
from decimal import Decimal
from vietquant.markets import get_market, list_markets

list_markets()
# ['crypto.perp', 'crypto.spot', 'futures.cme', 'fx.spot', 'us.equity',
#  'vn.hnx', 'vn.hose', 'vn.upcom', 'vn.vn30f']

hose = get_market("vn.hose")
hose.limits(Decimal("26850"))          # (Decimal('25000'), Decimal('28700')) floor, ceiling
hose.check_order("buy", Decimal("150"), Decimal("26850"), Decimal("26850"))
# 'quantity 150 is neither a board lot (multiple of 100) nor an odd lot (1-99)'
```

Profiles are plain data. `rules.describe()` returns a JSON-friendly summary, and `vietquant.markets.register_market(id, factory)` adds your own.

## Built-in profiles

| Id | Venue | Band | Tick | Lot | Settlement | Short |
|---|---|---|---|---|---|---|
| `vn.hose` | HOSE stocks | ±7% | 10 / 50 / 100 VND by price (ETF/CW 10) | 100, odd lots 1–99 | T+2 | no |
| `vn.hnx` | HNX stocks | ±10% | 100 VND | 100, odd lots 1–99 | T+2 | no |
| `vn.upcom` | UPCoM | ±15% | 100 VND | 100, odd lots 1–99 | T+2 | no |
| `vn.vn30f` | VN30 index futures | ±7% | 0.1 point | 1 contract | daily mark-to-market | yes |
| `us.equity` | NYSE / Nasdaq | none (LULD as note) | $0.01, $0.0001 below $1 | 1 | T+1 | yes |
| `crypto.spot` | crypto spot | none | per symbol | per symbol | immediate | no |
| `crypto.perp` | crypto perpetuals | none | per symbol | per symbol | immediate | yes, margin |
| `fx.spot` | spot FX, 24/5 | none | 0.00001 (JPY 0.001) | 1 unit | T+2 (USD/CAD T+1) | yes |
| `futures.cme` | CME Globex (generic) | none | contract-specific | 1 contract | daily mark-to-market | yes |

Every profile carries its sources in `rules.notes`. Defaults that are broker-specific, such as the 15 bps Vietnamese commission or the CME per-contract fee, are marked as defaults there; replace them with your broker's schedule.

## Vietnam

- **Sessions.** HOSE: ATO 09:00–09:15, continuous 09:15–11:30 and 13:00–14:30, ATC 14:30–14:45. HNX: continuous from 09:00, ATC 14:30–14:45, post-close PLO 14:45–15:00. UPCoM: continuous 09:00–15:00 with the lunch break. VN30F: ATO 08:45–09:00.
- **Price limits.** The band is computed from the reference price and rounded inward to the tick grid. When rounding would collapse a band on a very low price, the exchanges' one-tick rule applies (`VNPriceBand`). First-day and after-suspension bands are available through `vn.price_limits(rules, reference, first_day=True)`.
- **Settlement.** Shares bought on day D become sellable on trading day D+2 (`sell_unsettled=False`); the backtest engine and the runtime both block sells of unsettled shares.
- **Taxes and fees.** 0.1% sale tax on stock sells. VN30F carries per-contract exchange, clearing and broker fees plus the personal income tax per fill.
- **Units.** Rules are in VND. SSI and DNSE feeds quote stocks in thousands of VND; the adapters convert with `vn.to_vnd`.
- **Calendar.** Asia/Ho_Chi_Minh, Monday to Friday. Exchange holidays for 2023–2026 come from the announced HOSE/HNX schedules (`vn_calendar.OFFICIAL_SOURCES`). Other years fall back to a computed baseline from a Vietnamese lunar calendar (Tết, Hùng Kings day) plus the fixed solar holidays; announced bridge days are not predictable and are missing there.
- **VN30F.** Expiry is the third Thursday of the contract month (rolled back if closed). `vn30f_contract_months`, `vn30f_symbol` and `parse_vn30f_symbol` handle both `VN30F2612` and KRX-style `41I1G2000` codes.

Not modelled: ex-rights-day bands, covered-warrant limits, periodic auctions for restricted stocks, block trades. The announced migration of HNX-listed stocks to HOSE (December 2026) is available as `vn_history.hnx_to_hose` rather than in the current profiles; see below.

## Rule history

Rules change. `get_rulebook("vn.hose")` returns a `Rulebook`: an ordered list of `RuleVersion(effective, rules, sources, summary)`. `rulebook.at(day)` gives the `MarketRules` in force on a date (a date before the first version raises `ValueError`), `rulebook.latest` the current rules, `rulebook.describe()` every version with a `changed` diff, and `Rulebook.single(rules)` wraps one profile. `get_market(id)` still returns the current `MarketRules`; `list_rulebooks()` lists ids.

`BacktestConfig.markets` accepts a `MarketRules` or a `Rulebook` per symbol. The engine resolves the version at each trading date, so a 2018 order is checked against 2018 lot, tick, band and settlement. The runtime risk engine and `SimulatedVenue` accept a `Rulebook` from `rules_of` too (`Runtime(rules=...)` still takes plain `MarketRules`). A new listing, and a stock back after 25 or more missed trading days, trade on the wider first-day band (`wide_band`, `wide_band_after_days`); it needs a reference close, so the very first bar of a series is never banded.

`settlement_days` is the day shares become *sellable*, not the legal settlement date.

Encoded changes (each read from the source listed; fields a version does not touch are carried from the current profile and are unverified for that era):

| Venue | Effective | Change | Source |
|---|---|---|---|
| HOSE | 2016-09-12 | first version: lot 10, ticks 10/50/100, order cap 500,000, band ±7%, sellable T+3, order type `MP` | [HOSE notice (PDF)](https://staticfile.hsx.vn/Uploads/LocalFiles/7224f772fb924fe2af4b3536a5fb6018/20160909_20160905_Don%20vi%20giao%20dich,%20don%20vi%20yet%20gia%20092016.pdf), [CafeF](https://cafef.vn/hose-dieu-chinh-buoc-gia-xuong-10-dong-tang-khoi-luong-dat-lenh-len-500000-co-phieu-ke-tu-12-9-2016-20160825111002197.chn) |
| HOSE | 2021-01-04 | lot 10 → 100 | [VnExpress](https://vnexpress.net/hose-chinh-thuc-tang-lo-giao-dich-tu-10-len-100-chung-khoan-4214248.html), [Báo Đầu tư](https://baodautu.vn/hose-tang-lo-giao-dich-tu-10-len-100-co-phieu-tu-dau-nam-2021-d135847.html) |
| HOSE, HNX, UPCoM | 2022-08-29 | shares sellable on the afternoon of T+2 (was T+3) | [Chinhphu](https://xaydungchinhsach.chinhphu.vn/chu-ky-thanh-toan-chung-khoan-chinh-thuc-rut-ngan-xuong-t2-119220829211822366.htm) |
| HOSE | 2022-09-12 | odd-lot board | [Công lý](https://baove.congly.vn/tu-ngay-12-9-nha-dau-tu-duoc-giao-dich-co-phieu-le-tren-hose-275288.html) |
| HOSE | 2025-05-05 | KRX go-live: `MP` → `MTL` | [PHS](https://www.phs.vn/tin-tuc/krx-chot-ngay-go-live-he-thong-moi-co-thay-doi-gi/6267422) |

HNX and UPCoM have a single version from 2022-08-29; VN30F has none (the 2026-07-01 personal-income-tax circular uses the formula already in the profile).

**HNX → HOSE transfer.** 299 HNX stocks move to HOSE with unified band, tick and order types: last HNX session 2026-12-23, first HOSE session 2026-12-28 ([Vietstock](https://vietstock.vn/2026/11/co-phieu-hnx-chuyen-sang-hose-thong-nhat-bien-do-gia-nghien-cuu-giao-dich-xuyen-trua-143-1516078.htm)). `vn_history.hnx_to_hose(symbol_id, on)` builds the symbol's rulebook; `venue_transfer(before, after, on)` is the generic form. T+0 is only under study and not encoded.

**Not encoded.** Sourced but not encodable: the 2013-01-15 band change (HOSE ±5→±7%, HNX ±7→±10%) because the surrounding rule set is unverified; the 2016-01-04 T+3→T+2 legal settlement (shares stayed sellable from T+3). Unverified: the pre-2016-09-12 tick ladder and order cap and the lot before it; UPCoM ±10→±15% (date not found); HNX/UPCoM before 2022-08-29; first-day wide-band history before 2026; KRX effects beyond `MP`→`MTL` (ATO/ATC priority, odd-lot hours, restricted-stock auctions); VN30F margin history. Add your own versions with `RuleVersion` and a source.

## Universe, delisting and futures margin

With `BacktestConfig.universe` set, orders on a symbol not listed that day are rejected, a delisting liquidates the position at `delist_value` (else the last close) with tag `delisting`, and strategies can call `ctx.is_listed`, `ctx.listed` and `ctx.members`. Bonus and split shares can be locked until a `listing_date`. For margined instruments (VN30F) the requirement is Σ|value| for unmargined plus margin × |value| for margined positions, rejected above `max_leverage × equity`.

## United States

NYSE holidays are computed by rule (including Good Friday from the Easter computus, Juneteenth from 2022, and the Saturday New Year exception) with early closes at 13:00. Phases: pre-open 04:00, opening auction 09:29–09:30, continuous 09:30–15:50, closing auction 15:50–16:00, after-hours to 20:00 ET. The closing auction window is a simplification; continuous trading in fact runs until 16:00. The SEC Section 31 fee is applied as a sell-side fee; the per-share FINRA TAF, Limit Up–Limit Down and market-wide circuit breakers are documented in `notes` but not enforced.

## Crypto, FX and futures

- `crypto.spot_for(tick, lot)` and `crypto.perpetual_for(tick, lot, margin=...)` build symbol-specific rules from exchange metadata (the crypto adapters return tick and lot sizes).
- `fx.pair("USD/JPY")` picks the pip size, and `fx.value_date(trade_date)` computes the spot value date; currency holidays are ignored.
- `futures.contract(symbol, multiplier, tick, margin)` builds a specific contract. Month codes (`F`…`Z`), `contract_symbol`, `parse_contract_symbol` and `expiry_date` cover common expiry rules. CME holiday halts are rule-based approximations.

## Using rules in a backtest

Add a `market` block to a lab config to enforce a profile in the bar engine; see [configuration](configuration.md#markets). Without it, the engine behaves exactly as before.
