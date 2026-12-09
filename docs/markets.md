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

Not modelled in the profiles: ex-rights-day bands and block trades. Covered warrants, ETFs, restricted-stock auctions and the VN30F lifecycle are in the sections [below](#vietnam-market-realism). The announced migration of HNX-listed stocks to HOSE (December 2026) is available as `vn_history.hnx_to_hose` rather than in the current profiles; see below.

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
| HOSE | 2025-05-05 | KRX go-live: `MP` → `MTL`; ATO/ATC no longer ahead of earlier ceiling/floor limits; LO amendable in continuous trading; odd-lot auctions; unfilled orders expire | [HOSE notice](https://www.phs.vn/cms/assets/0009fc3a-37d5-46b7-8e9e-ad64a28dead8), Decision 22/QĐ-HĐTV ([text](https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh-1222606.html)), [VNDirect](https://support.vndirect.com.vn/hc/vi/articles/46212519665689), [PHS](https://www.phs.vn/tin-tuc/krx-chot-ngay-go-live-he-thong-moi-co-thay-doi-gi/6267422) |

HNX and UPCoM have a single version from 2022-08-29; VN30F has none (the 2026-07-01 personal-income-tax circular uses the formula already in the profile).

**HNX → HOSE transfer.** 299 HNX stocks move to HOSE with unified band, tick and order types: last HNX session 2026-12-23, first HOSE session 2026-12-28 ([Vietstock](https://vietstock.vn/2026/11/co-phieu-hnx-chuyen-sang-hose-thong-nhat-bien-do-gia-nghien-cuu-giao-dich-xuyen-trua-143-1516078.htm)). `vn_history.hnx_to_hose(symbol_id, on)` builds the symbol's rulebook; `venue_transfer(before, after, on)` is the generic form. T+0 is only under study and not encoded.

**Not encoded.** Sourced but not encodable: the 2013-01-15 band change (HOSE ±5→±7%, HNX ±7→±10%) because the surrounding rule set is unverified; the 2016-01-04 T+3→T+2 legal settlement (shares stayed sellable from T+3). Unverified: the pre-2016-09-12 tick ladder and order cap and the lot before it; UPCoM ±10→±15% (date searched again 2026-11-27, not found); HNX/UPCoM before 2022-08-29; first-day wide-band history before 2026; KRX effects other than `MP`→`MTL` are described in the 2025-05-05 version's summary but are not fields of the rules (ATO/ATC priority lives in `market.auction`, restricted-stock auctions in `vn_status`; odd-lot auction hours and negotiated odd lots are not encoded); VN30F margin history before 2025-10-10. Add your own versions with `RuleVersion` and a source.

## Vietnam market realism

These modules hold data and rules that do not need the bar engine; engine wiring comes later. Every figure carries its source in the docstring; anything not read in a source is marked as not verified and is configurable.

### VN30F lifecycle (`vietquant.markets.vn30f`)

Sources: VSDC clearing rules, Decision 26/QĐ-HĐTV (2025-04-16, effective at the KRX go-live) and Decision 12/QĐ-HĐTV (2023-08-10) arts 5, 13, 22–23 and 26–29, Circular 58/2021/TT-BTC art. 9 ([summary](https://thuvienphapluat.vn/chinh-sach-phap-luat-moi/vn/ho-tro-phap-luat/tai-chinh/60819/quy-dinh-ve-gia-thanh-toan-cuoi-ngay-va-gia-thanh-toan-cuoi-cung-cua-hop-dong-tuong-lai-trong-giao-dich-chung-khoan-phai-sinh)) and the [VPBankS contract specification](https://hdsd.vpbanks.com.vn/phai-sinh/quy-dinh-giao-dich-phai-sinh/quy-dinh-ve-hdtl-chi-so-vn30). Full links are in the [sourced-rules table](#sourced-rules-and-dated-versions-wave-d).

| Function | What it does |
|---|---|
| `final_settlement_price(ticks, *, day=None, trim=3, digits=2)` | Mean of the VN30 index over 14:15–14:45 of the last trading day after dropping the 3 highest and 3 lowest *continuous-session* values (14:15–14:30), rounded half-up to 2 decimals. `ticks` are `(time_or_datetime, value)`. |
| `daily_settlement_price(trades, *, fallback=None)` | Volume-weighted price excluding ATO and negotiated trades (`SettlementTrade(price, volume, opening_auction, negotiated)`); `fallback` is VSDC's theoretical price (Decision 26 art. 23(2)). The method annex is not public and the exclusion comes from a secondary summary, so it is not verified against the source. |
| `variation_margin(prev_position, prev_settlement, settlement, fills, *, multiplier)` | One day's gain/loss in VND by the cash-flow identity; equals the four Circular 58 cases. Summed over a contract's life it is `qty × (FSP − entry) × multiplier`. |
| `vn30f_contract(year, month)` / `trading_days_to_expiry(on, year, month)` | Legacy and KRX codes, last trading day (third Thursday, rolled back if closed) and final settlement day (next business day). |
| `position_limit`, `check_position_limit(investor, count)`, `position_count(positions, *, omnibus=False)`, `position_limit_status(investor, count)` | Strictly below 5,000 / 10,000 / 20,000 contracts (individual / institution / professional). `positions` is `{expiry_month: (long, short)}`: an ordinary account counts `|long − short|` per month, an omnibus account `max(long, short)`, summed over months (Decision 26 art. 27). Status: `ok`, `warning1` from 80%, `warning2` from 90%, `breach` from 100% (art. 29). |
| `initial_margin`, `maintenance_margin`, `margin_usage`, `margin_status` | `IM = multiplier × contracts × price × rate`; `MR = IM + variation loss + delivery margin`; usage levels 80% / 90% / 100% are *reached* with `>=` (Decision 12 art. 13) and give `safe`, `warning`, `top_up`, `liquidate`. From 2025-05-05 VSDC compares collateral with required margin instead (Decision 26 art. 13); the parallel margin and the per-month minimum are not modelled. |
| `clearing_regime(on)` | The `ClearingRegime` in force: Decision 12 from 2023-08-10, Decision 26 from 2025-05-05; `RulebookDateError` before the first. |
| `vn30f_margin_rulebook(schedule=None, *, base=None)` | A `Rulebook` with one version per dated initial-margin entry; each version also updates the income-tax part of the fee (`10 bps × rate / 2`). Only 17% from 2025-10-10 is sourced, so earlier dates raise; supply your own `(date, rate, sources)` entries. It is not registered in `get_rulebook` because that would break earlier backtests. |

```python
from datetime import time
from decimal import Decimal
from vietquant.markets.vn30f import final_settlement_price, vn30f_contract, variation_margin

ticks = [(time(14, 15, i), 1000 + i) for i in range(8)] + [(time(14, 30), 1020), (time(14, 45), 1022)]
final_settlement_price(ticks)          # Decimal('1012.25'): mean of 1003, 1004, 1020, 1022
vn30f_contract(2026, 12).last_trading_day   # datetime.date(2026, 12, 17)
variation_margin(0, 1000, 1010, [(3, 1005)])  # Decimal('1500000'): 3 contracts × 5 points × 100,000
```

The bar engine models daily variation settlement, the expiry close at the final settlement price, the position limit and contract rolls (opt-in, see [Financing, margin and settlement](financing.md#futures-lifecycle)) and a margin-call model (`BacktestConfig.margin`). Limits: the profile's margin is a single flat 17%; broker margin on top of VSDC's and intraday margin calls are not modelled.

### Continuous futures (`vietquant.data.continuous`)

`continuous_series(contracts, *, roll="expiry"|"volume"|"oi", days_before=1, adjust="none"|"difference"|"ratio")` stitches `ContractSeries(symbol, expiry, bars)` (daily `ContractBar` rows; `ContractSeries.vn30f(code, bars)` fills the expiry; `load_contracts_csv` reads `symbol,expiry,date,open,high,low,close,volume[,open_interest]`). The result has `rows`, an exact `rolls` log (`RollEvent`: first session of the new contract, the session where the gap is read, both contracts, reason, both closes, `gap`, `ratio`) and `to_table()` / `roll_table()`. With `difference` the stitched price change equals the live contract's own change on every session including roll days; `ratio` does the same for percentage returns; `none` leaves the spread jump in. A roll needs both contracts to have a bar on the previous session. Volume and open interest are never adjusted.

### Stock status and restricted stocks (`vietquant.markets.vn_status`)

Source: [HOSE rulebook Feb 2026](https://staticfile.hsx.vn/Uploads/UploadDocuments/2453338/HTGD_Quy%20dinh%20can%20biet%20khi%20GDCK%20tren%20HOSE_T2.2026.pdf) sections 3 and 10, [VNDirect KRX list](https://support.vndirect.com.vn/hc/vi/articles/46212519665689) item 4, Vietnam Exchange Decision 22/QĐ-HĐTV arts 38 and 45 and annex III ([text](https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh-1222606.html)).

`Status` (`NORMAL`, `WARNING`, `CONTROL`, `RESTRICTED`, `CONTROL_RESTRICTED`, `SUSPENDED`, `DELISTING_PENDING`), `parse_status` (names or HOSE symbols `WID WFR WOV CTR RES C&R SUS SLS NWE NWN`), `StatusSpell`, `StatusTimeline.status_on(symbol, day)` (half-open spells), `load_status_csv` (`symbol,start,end,status[,code]`) and `StatusTimeline.rulebook(symbol, base_rules)`. `rules_for_status(rules, status)` returns `None` for suspended stocks, HOSE restricted-stock rules for `RESTRICTED`/`CONTROL_RESTRICTED` and the unchanged rules otherwise. Restricted stocks trade only whole lots by call auctions: opening 09:00–09:15 (LO, ATO), **15 periodic auctions of 15 minutes** (09:15–11:30 and 13:00–14:30, LO only), closing 14:30–14:45 (LO, ATC): 17 uncrossings a day; no edits or cancels in the opening and closing auctions or the last 5 minutes of a periodic one (`restricted_schedule()`, `can_amend(time)`).

```python
from datetime import time
from vietquant.markets import get_market
from vietquant.markets.vn_status import Status, restricted_schedule, rules_for_status

len([w for w in restricted_schedule() if w.kind == "periodic"])   # 15
rules_for_status(get_market("vn.hose"), Status.RESTRICTED).order_types   # ('LO', 'ATO', 'ATC')
```

Limits: the core `Phase` enum has no periodic-auction member, so the periodic windows use `Phase.OPENING_AUCTION`; odd lots of restricted stocks are refused (Decision 22 annex III 1(a): round lots by periodic auction only; negotiated trades of restricted stocks are not verified against the source); `DELISTING_PENDING` has no exchange symbol, a delisted stock keeps trading up to 30 days (art. 45(5)) and no rule change is applied (the last-day computation is not verified against the source); `CONTROL`/`WARNING` stocks trade normally.

### KRX auction priority (`vietquant.market.auction`)

`uncross(..., priority="legacy"|"krx")`. Default `"legacy"` is the unchanged pre-KRX behaviour (ATO/ATC ahead of every limit order; the Rust core serves it). `"krx"` (since 2025-05-05, [VNDirect item 1](https://support.vndirect.com.vn/hc/vi/articles/46212519665689)) ranks an ATO/ATC order as a limit at the ceiling (buy) or floor (sell), so an *earlier* limit buy at the ceiling or sell at the floor is filled first; it needs `ceiling`/`floor` when market orders are present and always runs on the Python implementation (`_native.uncross(..., priority="krx")`). Price, volume and imbalance are identical in both modes. `amend_keeps_priority(old_price, old_qty, new_price, new_qty)` encodes the amend rule: only a quantity decrease keeps priority; price and quantity cannot both change. Order lapse instead of auto-cancel and odd-lot auction hours are not modelled.

### ETFs and covered warrants (`vn.hose_etf`, `vietquant.markets.vn_cw`)

`vn.hose_etf()` (id `vn.hose.etf`): HOSE rules with a 10 VND tick at every price and a ±20% first-day band. Covered warrants: ceiling = reference + (ceiling_u − reference_u) / N, floor = reference − (reference_u − floor_u) / N (Decision 22/QĐ-HĐTV art. 30(2)(b), HOSE rulebook section 7; N warrants per share; a floor at or below zero becomes one tick), rounded inward to 10 VND (the rounding rule is written for stocks, not warrants; not verified against the source). The rules allow call warrants only (Circular 122/2025/TT-BTC art. 3(1)), so the put mirror is an assumption, not verified against the source.

```python
from decimal import Decimal as D
from vietquant.markets.vn_cw import warrant_limits, cw_theoretical, cw_break_even

warrant_limits(D(1000), D(20050), D(3))                   # (Decimal('540'), Decimal('1460'))
cw_theoretical(24000, 22000, 0.5, 0.04, 0.3, 4, q=0.01)   # Black-Scholes / ratio
cw_break_even(22000, 800, 4)                               # 25200
```

`hose_cw(ratio, *, kind, ...)` gives the per-warrant `MarketRules`; set the day's underlying reference with `dataclasses.replace(rules, band=rules.band.with_underlying(price))`. Helpers (floats): `cw_theoretical`, `cw_intrinsic`, `cw_break_even`, `cw_premium`, `cw_gearing`, `cw_effective_gearing`, `cw_cash_settlement`; `cw_settlement_price(closes)` (Decimal) is the mean of the five closes before expiry. Issuer market making is not modelled.

### Sourced rules and dated versions (wave D)

Every rule in the Vietnam modules that is not verified against the source was searched for in primary texts (SSC, MoF, Vietnam Exchange, HOSE, HNX, VSDC, 2026-11-27). What was found, and where:

| Rule | Finding | Source |
|---|---|---|
| VN30F position count | Ordinary account: opposite positions of one expiry month are netted, remaining quantities summed over months; omnibus account: `max(long, short)` per month, summed. Alert levels at 80% / 90% / 100% of the limit; 100% suspends the account. Limits 5,000 / 10,000 / 20,000 (VN30 and VN100) | VSDC Decision 26/QĐ-HĐTV arts 27–29, [text](https://hethongphapluat.com/quyet-dinh-26-qd-hdtv-nam-2025-ve-quy-che-bu-tru-va-thanh-toan-giao-dich-chung-khoan-phai-sinh-tai-tong-cong-ty-luu-ky-va-bu-tru-chung-khoan-viet-nam.html); Decision 12/QĐ-HĐTV arts 26–28, [text](https://caselaw.vn/van-ban-phap-luat/584743-quyet-dinh-so-12-qd-hdtv-ngay-10-08-2023-ve-quy-che-bu-tru-va-thanh-toan-giao-dich-chung-khoan-phai-sinh-tai-tong-cong-ty-luu-ky-va-bu-tru-chung-khoan-viet-nam); [SSI table 2026-11-02](https://www.ssi.com.vn/khach-hang-ca-nhan/thong-so-quan-ly-tai-khoan-giao-dich-chung-khoan-phai-sinh) |
| VSDC clearing regimes | Decision 12 (2023-08-10): limit notice 30 days, margin watched as a collateral *usage ratio* (80/90/100%). Decision 26 (2025-04-16, effective at the KRX go-live): notice 2 working days, collateral compared with required margin at 09:30 / 14:00 / 16:30. `clearing_regime(on)` | same texts; [HOSE go-live notice](https://www.phs.vn/cms/assets/0009fc3a-37d5-46b7-8e9e-ad64a28dead8) (2025-05-05) |
| VN30F FSP | Unchanged between the two decisions (art. 22 → art. 23): mean of the last 30 minutes, 3 highest and 3 lowest continuous values dropped, 2 decimals | VSDC Decisions 12 and 26 |
| VN30F KRX changes | Nine-character codes `41I1F8000` (old codes live until expiry); restricted accounts limited by market / product / contract with a `close out` parameter; overnight position fee replaced by a clearing fee of 2,550 VND per matched contract | [HNX note 2025-04-28](https://owa.hnx.vn/ftp//PORTALNEW/HEADER_IMAGES/20250428/Luu%20y%20NDT%20mot%20so%20quy%20dinh%20ve%20giao%20dich%20CKPS%20tren%20he%20thong%20moi.pdf); [VNDirect](https://support.vndirect.com.vn/hc/vi/articles/46212519665689) item 10 |
| Covered-warrant band | Formula given for **call** warrants on shares, first day and normal days alike; floor ≤ 0 → one tick. Only call warrants may be issued; no put formula exists | Vietnam Exchange Decision 22/QĐ-HĐTV art. 30(2)(b) (same text in Decision 17/QĐ-HĐTV, 2022-03-31), [text](https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh-1222606.html); MoF Circular 122/2025/TT-BTC art. 3(1), [text](https://lawplayer.com/vn/act/vn-vbpl-185863) |
| Covered-warrant settlement | Cash; mean of the underlying's closes over the 5 trading days before expiry (expiry day excluded), adjusted for ex-rights. Circular 122/2025/TT-BTC is effective 2026-02-06 and replaces 107/2016/TT-BTC | Circular 122/2025/TT-BTC art. 12(1) |
| Order types per board | HOSE: LO, ATO, ATC, MTL (no MOK/MAK); HNX: LO, MTL, MOK, MAK in continuous trading (09:00–14:30), LO/ATC 14:30–14:45, after-hours 14:45–15:00 with price-less limit orders (PLO); odd lots: limit orders only | Decision 22 art. 17, 32, annex III |
| Negotiated trades | HOSE ≥ 20,000 shares, HNX ≥ 5,000; not on a security's first day; inside the day's band; executed trades cannot be amended; both sides may initiate (KRX) | Decision 22 arts 24–25, annex III 1.1 and 2.1; VNDirect item 6 |
| Restricted stocks, delisting | Round lots only, by periodic auctions; restriction when audited annual or reviewed half-year statements are 45+ days overdue; a stock keeps trading up to 30 days after a mandatory delisting decision | Decision 22 art. 38, art. 45(5), annex III 1(a) |
| Filing deadlines | Quarterly 20 days (parent 30 from 2021), reviewed quarterly 45, half-year reviewed 45 (parent 60), annual audited 90 after period end; only the annual statement for public companies that are neither listed nor large-scale. Dated: 52/2012 (2012-06-01), 155/2015 (2016-01-01), 96/2020 (2021-01-01); the 2026-04-20 consolidated text keeps them. `vietquant.data.vn_disclosure.statement_deadline` | MoF Circulars 52/2012, 155/2015, 96/2020 (arts 7/10, 8/11, 10/14), [96/2020 PDF](http://static1.vietstock.vn/vietstock/2020/Thong-tu-so-96%20-huong-dan-CBTT-TTCK.pdf) |
| Accounting regime | `DN` forms: Circular 200/2014/TT-BTC (fiscal years from 2015), replaced by Circular 99/2025/TT-BTC for fiscal years starting 2026-01-01 (`vas.dn_regime`); all `DN` codes in `vas.py` read in the forms | [congbao](https://congbao.chinhphu.vn/van-ban/thong-tu-so-200-2014-tt-btc-6697.htm), [congbao](https://congbao.chinhphu.vn/van-ban/thong-tu-so-99-2025-tt-btc-46529.htm) |
| Foreign ownership limit | Decree 155/2020/NĐ-CP art. 139(1): treaty, else sector law, else conditional-access list (50% if it sets none), else unrestricted; Decree 245/2025/NĐ-CP (2025-09-11) repealed point (e). The old 49% default is not current | [art. 139](https://lawplayer.com/vn/article/vn-vbpl-146467/e0139) |

Still not verified after the search, with what was tried: the daily-settlement-price annex (annex 6 of Decision 26 / annex 8 of Decision 12 are not reproduced on thuvienphapluat.vn, caselaw.vn, vbma.org.vn or vsd.vn); the VN30F margin-rate history before 2025-10-10 (VSDC notices of 2022-12-13, 2025-05-16 and 2025-07-18 publish the figure as an image) and the parallel/minimum margin components (annex 2, not public); broker margin on top of VSDC's; whether an expired (not cancelled) buy order returns foreign room; the rounding of covered-warrant limits and settlement price; HNX and UPCoM rules before 2022-08-29; the UPCoM ±10% → ±15% date (searched again, not found); the pre-2016-09-12 HOSE tick and lot; borrow fees and locate rules for short selling (no text exists); the bank FOL cap of 30% and the pre-2021 FOL default (Decree 60/2015 not read).

### What-if scenarios (`vietquant.markets.vn_history`)

Short selling, securities lending and T+0 are only under study by the Ministry of Finance, so they are **not law** and never appear in `get_rulebook`. `scenario_rulebook("controlled_short" | "t0" | "controlled_short_t0", base_rulebook, effective=date, borrow_fee_apr="0.10")` returns a separate book whose last version is a `ScenarioRuleVersion` (`scenario=True`, summary starts `[SCENARIO - not law]`, `terms` hold the borrow fee and locate flag; the 10% fee is a placeholder, not verified against the source). `official_versions(book)` drops scenario versions and `borrow_fee(short_value, apr, days)` accrues `value × apr × days / 365`.

## Universe, delisting and futures margin

With `BacktestConfig.universe` set, orders on a symbol not listed that day are rejected, a delisting liquidates the position at `delist_value` (else the last close) with tag `delisting`, and strategies can call `ctx.is_listed`, `ctx.listed` and `ctx.members`. Bonus and split shares can be locked until a `listing_date`. For margined instruments (VN30F) the requirement is Σ|value| for unmargined plus margin × |value| for margined positions, rejected above `max_leverage × equity`.

## United States

NYSE holidays are computed by rule (including Good Friday from the Easter computus, Juneteenth from 2022, and the Saturday New Year exception) with early closes at 13:00. Phases: pre-open 04:00, opening auction 09:29–09:30, continuous 09:30–15:50, closing auction 15:50–16:00, after-hours to 20:00 ET. The closing auction window is a simplification; continuous trading in fact runs until 16:00. The SEC Section 31 fee is applied as a sell-side fee; the per-share FINRA TAF, Limit Up–Limit Down and market-wide circuit breakers are documented in `notes` but not enforced.

## Crypto, FX and futures

- `crypto.spot_for(tick, lot)` and `crypto.perpetual_for(tick, lot, margin=..., taker_bps=..., maker_bps=...)` build symbol-specific rules from exchange metadata (the crypto adapters return tick and lot sizes).
- `FeeSchedule.maker_bps`, when set, replaces `commission_bps` for fills that added liquidity (a resting limit order that was hit). The simulated and paper venues pass the fill's liquidity, so a maker strategy pays the maker rate; with `maker_bps=None` (the default of every profile) every fill pays `commission_bps`. The Hyperliquid and Binance USD-M adapters' `rules()` set both rates.
- `fx.pair("USD/JPY")` picks the pip size, and `fx.value_date(trade_date)` computes the spot value date; currency holidays are ignored.
- `futures.contract(symbol, multiplier, tick, margin)` builds a specific contract. Month codes (`F`…`Z`), `contract_symbol`, `parse_contract_symbol` and `expiry_date` cover common expiry rules. CME holiday halts are rule-based approximations.

## Using rules in a backtest

Add a `market` block to a lab config to enforce a profile in the bar engine; see [configuration](configuration.md#markets). Without it, the engine behaves exactly as before.
