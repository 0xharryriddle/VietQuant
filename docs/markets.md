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
| `vn.hnx` | HNX stocks (last session 2026-12-23) | ±10% | 100 VND | 100, odd lots 1–99 | T+2 | no |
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
- **Price limits.** The band is computed from the reference price and rounded inward to the tick grid. When rounding would collapse a band on a very low price, the exchanges' one-tick rule applies (`VNPriceBand`). First-day and after-suspension bands are available through `vn.price_limits(rules, reference, first_day=True)`. HOSE and HNX open the wide band after a suspension of 25 trading days or more; UPCoM after *more than* 25 trading days without a trade, so 26 (`wide_band_after_days`; [Decision 23/QĐ-HĐTV of 2026](https://hethongphapluat.com/quyet-dinh-23-qd-hdtv-nam-2026-ve-quy-che-dang-ky-va-quan-ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html), art. 19(2)(b), "trên 25 ngày giao dịch liên tiếp", the same words in every UPCoM rulebook since 2019). HOSE and HNX use the previous close as the reference. UPCoM uses the previous session's volume-weighted average matched price (`rules.reference_price == "average"`), which daily bars do not carry. The engines centre the UPCoM band on the previous close instead. The `vn.upcom` rulebook version lists this under `unsupported`, and a backtest or paper run that sends UPCoM orders adds one warning that names the symbols. Example: previous close 10,000 VND, previous average 10,800 VND. The exchange ceiling is 10,800 × 1.15 = 12,420, which rounds down to 12,400; the engine's ceiling is 11,500.
- **Calendar.** Asia/Ho_Chi_Minh, Monday to Friday. Exchange holidays for 2023–2027 come from the announced HOSE/HNX schedules (`vn_calendar.OFFICIAL_SOURCES`). The 2027 list ([HOSE notice 2356/TB-SGDHCM](https://static2.vietstock.vn/vietstock/2026/12/11/20261211___hose___thong_bao_thi_truong_ve_lich_nghi_giao_dich_nam_2027.pdf), [HNX notice](https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60024060.html)) adds War Invalids and Martyrs Day, 27 July, a public holiday from 2027 under Law 52/2026/QH16. Other years use a computed baseline from a Vietnamese lunar calendar (Tết, Hùng Kings day) plus the fixed solar holidays: 2 September only until 2020, and two National Day days from 2021. The baseline includes 24 November from 2026 and 27 July from 2027. `vn_calendar.holiday_source(year)` says which one a year uses. The baseline cannot predict announced bridge days; for example, 31 December 2018 and 29 April 2019 are missing from it. The National Day closures it gives for 2016–2022 were checked against the notices in the table after this list.
- **Settlement.** Shares bought on day D become sellable on trading day D+2 (`sell_unsettled=False`), from 13:00 local time for trades from 2022-08-25 (see [release of individual lots](#rule-history)); the backtest engine and the runtime both block sells of unsettled shares. Daily bars in the bar engine only see the date, so on them the whole D+2 date counts.
- **Taxes and fees.** 0.1% sale tax on stock sells. VN30F carries per-contract exchange, clearing and broker fees plus the personal income tax per fill.
- **Units.** Rules are in VND. SSI and DNSE feeds quote stocks in thousands of VND; the adapters convert with `vn.to_vnd`.
- **VN30F.** Expiry is the third Thursday of the contract month (rolled back if closed). `vn30f_contract_months`, `vn30f_symbol` and `parse_vn30f_symbol` handle both `VN30F2612` and KRX-style `41I1G2000` codes.

| Year | National Day closure (baseline) | Checked against |
|---|---|---|
| 2016 | Fri 2 Sep | [government schedule](https://thuvienphapluat.vn/chinh-sach-phap-luat-moi/vn/ho-tro-phap-luat/tu-van-phap-luat/13955/lich-nghi-le-quoc-khanh-nam-2016) (no exchange notice was read) |
| 2017 | Mon 4 Sep (for Sat 2 Sep) | [HOSE 2017 schedule](https://bnews.vn/hose-len-lich-nghi-giao-dich-nam-2017/16487.html) |
| 2018 | Mon 3 Sep (for Sun 2 Sep) | [MBS notice](https://www.mbs.com.vn/vi/goc-truyen-thong/tin-tuc-mbs/thong-bao-nghi-le-quoc-khanh-2-9/) |
| 2019 | Mon 2 Sep | [HNX 2019 schedule](https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60002874.html) |
| 2020 | Wed 2 Sep | [Yuanta notice](https://yuanta.com.vn/tin-tuc/thong-bao-nghi-le-quoc-khanh-02-09-2020) |
| 2021 | Thu 2 and Fri 3 Sep | [VSD notice, as reported](https://vietnambiz.vn/thi-truong-chung-khoan-nghi-hai-ngay-le-quoc-khanh-2-9-chi-giao-dich-3-ngay-trong-tuan-toi-2021082916011963.htm) |
| 2022 | Thu 1 and Fri 2 Sep | [BSC notice](https://www.bsc.com.vn/tin-tuc/tin-chi-tiet/31598-thong-bao-nghi-giao-dich-nhan-dip-quoc-khanh-2-9) |

The table is `vn_calendar.NATIONAL_DAY_SOURCES`.

Not modelled in the profiles: ex-rights-day bands and block trades. Covered warrants, ETFs, restricted-stock auctions and the VN30F lifecycle are in the sections [below](#vietnam-market-realism). The HNX share market has ended: every HNX-listed share moved to HOSE after the last HNX session of 2026-12-23, and `vn.hnx` takes no share order from 2026-12-24 (see [the transfer](#rule-history) below).

## Rule history

Rules change. `get_rulebook("vn.hose")` returns a `Rulebook`: an ordered list of `RuleVersion(effective, rules, sources, summary)`. `rulebook.at(day)` gives the version in force on a date (`.rules` is its `MarketRules`; a date before the first version raises `RulebookDateError`, a `ValueError`), `rulebook.in_force(day)` also a version that the engines cannot simulate, for reading its facts, `rulebook.latest` the current rules, `rulebook.describe()` every version with a `changed` diff, and `Rulebook.single(rules)` wraps one profile as a single unsourced version for every date. `get_market(id)` still returns the current `MarketRules`; `list_rulebooks()` lists ids.

Each version also records what its sources establish:

| Field | Meaning |
|---|---|
| `sources` | URLs the version was read in |
| `published` | date the source that fixes the version was published (`None` if not recorded) |
| `carried` | `MarketRules` fields whose value is not documented for the period: copied from another version, usually the current profile (`RuleVersion.partial(effective, rules, documented, sources)` fills it) |
| `unsupported` | rules of the period the engines cannot enforce, such as the treatment of unfilled orders from an outgoing venue |
| `simulable` | `False` for a version kept for its documented facts whose period cannot be simulated at all (`unsupported` says why) |

A version is *certified* (`version.certified`, `version.gaps()`) when it has sources, carries nothing, lists nothing unsupported and is not a what-if scenario. Certified is a coverage label of this library, not an attestation: it says no field of the version is declared undocumented against the sources recorded on it, as read on the dates given. `get_rulebook(id, policy=...)` chooses how dates are resolved:

| Policy | Behaviour |
|---|---|
| `"dated"` (default) | The recorded history. A date before the first version raises `RulebookDateError`; a version with `simulable=False` raises `RulebookCoverageError` (a subclass). Carried fields and unsupported rules are labelled on the version and accepted. |
| `"strict"` | The same history, but every version that is not certified raises `RulebookCoverageError`, so a strict run only covers dates whose rules are documented in full. A profile without history (a single unsourced version) is refused on every date. |
| `"current"` | Today's profile applied to every date (`Rulebook.single`): an explicit choice to simulate the current rules, never certified. |

In a lab config the `market` value (and `instruments.<symbol>.market`) is either an id, which uses `"dated"`, or an object such as `{"id": "vn.vn30f", "rules": "current"}`. The error raised before a profile's first version names the opt-in. Passing `get_market(id)` (plain `MarketRules`) to `BacktestConfig.markets` is the same choice as `"current"`.

`BacktestConfig.markets` accepts a `MarketRules` or a `Rulebook` per symbol. The engine resolves the version at each trading date, so a 2018 order is checked against 2018 lot, tick, band and settlement. Executors (`ExecutorStrategy`) size, round and date settlement with the rules the engine applies to the symbol on the same bar (dated version and stock status), so a 2019 HOSE entry of 650 shares stays 650 (lot 10) and is blocked until T+3. The runtime risk engine, `SimulatedVenue` and the runtime ledger (`Accounting`, through the event clock: margin rate, lot and calendar) accept a `Rulebook` from `rules_of` too (`Runtime(rules=...)` still takes plain `MarketRules`). A new listing, and a stock back after 25 or more missed trading days (more than 25 on UPCoM), trade on the wider first-day band (`wide_band`, `wide_band_after_days`); it needs a reference close, so the very first bar of a series is never banded.

`settlement_days` is the day shares become *sellable*, not the legal settlement date.

Encoded changes (each read from the source listed; fields a version does not touch are carried from the current profile and are unverified for that era):

| Venue | Effective | Change | Source |
|---|---|---|---|
| HOSE | 2016-09-12 | first version: lot 10, ticks 10/50/100, order cap 500,000, band ±7%, sellable T+3, order type `MP` | [HOSE notice (PDF)](https://staticfile.hsx.vn/Uploads/LocalFiles/7224f772fb924fe2af4b3536a5fb6018/20160909_20160905_Don%20vi%20giao%20dich,%20don%20vi%20yet%20gia%20092016.pdf), [CafeF](https://cafef.vn/hose-dieu-chinh-buoc-gia-xuong-10-dong-tang-khoi-luong-dat-lenh-len-500000-co-phieu-ke-tu-12-9-2016-20160825111002197.chn) |
| HOSE | 2021-01-04 | lot 10 → 100 | [VnExpress](https://vnexpress.net/hose-chinh-thuc-tang-lo-giao-dich-tu-10-len-100-chung-khoan-4214248.html), [Báo Đầu tư](https://baodautu.vn/hose-tang-lo-giao-dich-tu-10-len-100-co-phieu-tu-dau-nam-2021-d135847.html) |
| HOSE, HNX, UPCoM | 2022-08-29 | shares sellable on the afternoon of T+2 (was T+3) | [Chinhphu](https://xaydungchinhsach.chinhphu.vn/chu-ky-thanh-toan-chung-khoan-chinh-thuc-rut-ngan-xuong-t2-119220829211822366.htm) |
| UPCoM | 2022-08-29 | the same version: wide band after more than 25 trading days without a trade (the wording of every UPCoM rulebook since 2019) | [HNX Decision 634/QĐ-SGDHN](https://hethongphapluat.com/quyet-dinh-634-qd-sgdhn-nam-2019-ve-quy-che-to-chuc-va-quan-ly-thi-truong-giao-dich-chung-khoan-chua-niem-yet-tai-so-giao-dich-chung-khoan-ha-noi.html), VNX Decisions [34/2022](https://hethongphapluat.com/quyet-dinh-34-qd-hdtv-nam-2022-ve-quy-che-dang-ky-va-quan-ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html), [23/2025](https://hethongphapluat.com/quyet-dinh-23-qd-hdtv-nam-2025-ve-quy-che-dang-ky-va-quan-ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html), [23/2026](https://hethongphapluat.com/quyet-dinh-23-qd-hdtv-nam-2026-ve-quy-che-dang-ky-va-quan-ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html) |
| HOSE | 2022-09-12 | odd-lot board | [Công lý](https://baove.congly.vn/tu-ngay-12-9-nha-dau-tu-duoc-giao-dich-co-phieu-le-tren-hose-275288.html) |
| HOSE | 2025-05-05 | KRX go-live: `MP` → `MTL`; ATO/ATC no longer ahead of earlier ceiling/floor limits; LO amendable in continuous trading; odd-lot auctions; unfilled orders expire | [HOSE notice](https://www.phs.vn/cms/assets/0009fc3a-37d5-46b7-8e9e-ad64a28dead8), Decision 22/QĐ-HĐTV ([text](https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh-1222606.html)), [VNDirect](https://support.vndirect.com.vn/hc/vi/articles/46212519665689), [PHS](https://www.phs.vn/tin-tuc/krx-chot-ngay-go-live-he-thong-moi-co-thay-doi-gi/6267422) |

HNX and UPCoM start with a version of 2022-08-29 whose sources document the settlement change (and, for UPCoM, the wide-band rule) only: every other field is carried from the current profile, so `"strict"` refuses HNX and UPCoM on every date. HNX then ends with two `suspended` versions, 2026-12-24 and 2026-12-28 (below). The HOSE versions before 2025-05-05 likewise document only the fields their sources set (`carried` lists the rest), so `"strict"` accepts HOSE from 2025-05-05 on.

**Release of individual lots.** The effective date of the rulebook is not necessarily the
first trade date affected. Under the [VSD notice](https://vsdc.vn/vi/ad/152750) and the
[government transition example](https://xaydungchinhsach.chinhphu.vn/chu-ky-thanh-toan-chung-khoan-chinh-thuc-rut-ngan-xuong-t2-119220829211822366.htm),
the HOSE trade of 24 August 2022 first becomes sellable on 29 August; trades of 25, 26 and
29 August become sellable in the afternoon of 29, 30 and 31 August respectively. The trade
of the 25th still uses the pre-change rules for other fields. `vn_history.share_release`
applies the documented cycle per trade, not the rules in force when the sale is attempted.

For supported Vietnamese stock lots, intraday simulations release T+2 shares at the
13:00 local afternoon boundary. Already settled shares remain available in the morning.
Sale proceeds for the 25 and 26 August trades also settle on 29 and 30 August. Daily bars
and cash settlement use dates, not intraday credit times. Where there is no release-hour
evidence, generic T+n is only a date model. Custom
cycles do not inherit this historical exception. Splits rescale outstanding locks; a bonus
listing date can extend them. See [dividends and settlement](financing.md) for payment dates.

**VN30F** (`vn30f.vn30f_rulebook`, read by the 2026-12-18 review; sources in `vn30f.SOURCES`):

| Effective | Record | Simulable | Source |
|---|---|---|---|
| 2022-12-15 | VSDC initial margin 13% → 17% (published 2022-12-12) | no: before the KRX go-live the fees included a VSDC position-management fee of 2,550 VND per contract per account per day and a collateral-management fee, which `FeeSchedule` (per fill) cannot express | [VSDC](https://vsdc.vn/vi/ad/155124), [VPS schedule from 2023-04-03](https://images.vps.com.vn/2024/files/vps-bieu-phi-giao-dich-chung-khoan-phai-sinh-b7bd.pdf) |
| 2024-08-16 | VSDC initial margin 17% (table of 2024-08-14) | no, same reason | [VSDC](https://vsdc.vn/vi/ad/173906) |
| 2025-05-05 | KRX go-live: a clearing fee of 2,550 VND per matched contract replaces the position fee | no: the VSDC rate of the period is not documented (VSDC re-determines it on the 1st, 10th and 20th of each month; the notices of 2025-05-16 and 2025-07-18 were not read) | [HNX note](https://owa.hnx.vn/ftp//PORTALNEW/HEADER_IMAGES/20250428/Luu%20y%20NDT%20mot%20so%20quy%20dinh%20ve%20giao%20dich%20CKPS%20tren%20he%20thong%20moi.pdf), [VNDirect](https://support.vndirect.com.vn/hc/vi/articles/46212519665689) |
| 2026-12-18 | current profile, certified: 17% for every listed VN30/VN100 contract (table published 2026-12-16), per-contract fees after KRX, income tax `0.1% × margin / 2` per fill (Circular 87/2026/TT-BTC) | yes | [VSDC](https://vsdc.vn/vi/ad/204054) |

Before 2022-12-15 (13%) nothing is encoded. A VN30F backtest before 2026-12-18 therefore stops with a `RulebookDateError` or `RulebookCoverageError` that says why; run it on today's rules only by asking for them (`policy="current"`, lab `{"id": "vn.vn30f", "rules": "current"}`, or `get_market("vn.vn30f")`).

**US equities** (`us.equity_rulebook`, read 2026-12-18; sources in `us.HISTORY_SOURCES`). The settlement cycle changes on a *trade* date: a trade of Friday 2024-05-24 settles T+2 on Wednesday 2024-05-29 (Memorial Day between), and one of Tuesday 2024-05-28 settles T+1, also on 2024-05-29.

| Effective | Version | Source |
|---|---|---|
| 1995-06-07 | T+3, the first trade date under SEC Rule 15c6-1 (published 1995-04-01); earlier trades settled T+5 (T+4 on 1995-06-05/06), not encoded | [NASD Notice to Members 95-26](https://www.finra.org/rules-guidance/notices/95-26) |
| 2017-09-05 | T+2 (rule amended 2017-03-22) | [SEC press release 2017-68](https://www.sec.gov/newsroom/press-releases/2017-68-0) |
| 2024-05-28 | T+1 (rule amended 2023-02-15) | [FINRA Regulatory Notice 24-04](https://www.finra.org/rules-guidance/notices/24-04), [SEC investor bulletin](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/new-t1-settlement-cycle-what-investors-need-know-investor-bulletin), [FINRA Regulatory Notice 23-15](https://www.finra.org/rules-guidance/notices/23-15) |
| 2026-04-04 | current profile, certified: Section 31 fee $20.60 per $1M of sales, Rule 612 ladder as before its exempted 2024 amendment, T+1 | [FINRA Information Notice 2026-03-17](https://www.finra.org/rules-guidance/notices/information-notice-20260317), [SEC Release 34-105656](https://www.sec.gov/files/rules/exorders/2026/34-105656.pdf), [NYSE calendar](https://www.nyse.com/trade/hours-calendars) |

The first three versions document the settlement cycle only; every other field is carried from the current profile (the Section 31 rate is reset each fiscal year and those rates are not encoded), so `"dated"` accepts them with that label and `"strict"` starts on 2026-04-04. `crypto.*`, `fx.spot`, `futures.cme` and `vn.hose.etf` have no dated history: a single unsourced version under `"dated"`, refused under `"strict"`.

**HNX → HOSE transfer: the end of the HNX share market.** All 299 HNX-listed shares move to HOSE in one batch: last HNX session Wednesday 2026-12-23, no trading on 2026-12-24/25, first HOSE session Monday 2026-12-28 (VNX Decision 122/QĐ-SGDCKVN of 2026-12-22: [HNX notice](https://web.stockbiz.vn/News/2026/12/22/1934746/hnx-thong-bao-ve-vie-c-chuye-n-co-phie-u-niem-ye-t-tu-so-giao-dich-chung-khoan-ha-noi-sang-so-giao-dich-chung-khoan-thanh-pho-ho-chi-minh.aspx), [Government news](https://baochinhphu.vn/chuyen-niem-yet-co-phieu-tu-hnx-sang-hose-hoan-tat-giao-dich-tai-hnx-vao-ngay-23-12-2026-102261222172320516.htm); [HOSE notice of 2026-12-11](https://staticfile.hsx.vn/Uploads/UploadDocuments/2520516/20261211%20-%20Bai%20viet%20cac%20quy%20dinh%20giao%20dich.pdf), [SSI notice of 2026-12-15](https://www.ssi.com.vn/tin-tuc/tin-tuc-su-kien-ssi/thong-bao-chuyen-giao-dich-co-phieu-niem-yet-tu-hnx-sang-hose-tu-ngay-28122026)). No listed share stays on HNX: [Circular 139/2025/TT-BTC](https://english.luatvietnam.vn/circular-no-139-2025-tt-btc-dated-december-30-2025-of-the-ministry-of-finance-amending-and-supplementing-a-number-of-articles-of-the-minister-of-fin-423158-doc1.html), which amends Circular 57/2021/TT-BTC, has HNX complete "the transfer of stocks of listing institutions" to HOSE by 2026-12-31, and the [Ministry of Finance's newspaper](https://thoibaotaichinhvietnam.vn/tu-ngay-28-12-toan-bo-co-phieu-niem-yet-tai-hnx-chuyen-sang-hose-207439.html) calls 2026-12-23 the last session of "toàn bộ cổ phiếu niêm yết tại HNX". UPCoM (`vn.upcom`), bonds and VN30F futures (`vn.vn30f`) stay with HNX and do not change.

So `get_rulebook("vn.hnx")` ends: its versions of 2026-12-24 (the suspension) and 2026-12-28 (no shares left) are `suspended`. From 2026-12-24 the bar engine, `SimulatedVenue` (bars, ticks and book) and the runtime risk engine reject every order on `vn.hnx`, also one that was already waiting, with a reason that says what to do: trade the stock on HOSE (for example `HOSE:SHS` with `vn.hose`), or use `vn_history.hnx_to_hose()` for a run across the date (market id `"vn.hnx->vn.hose"` in lab, MCP and node configs, `data.market`, `vietquant markets` and `GET /markets/{id}`: `get_rulebook` gives its dated rules, `resolve_market` its current ones, and `list_rulebooks` lists it). A backtest lists these rejections in its warnings, so a run or a node that only meets the ended market says so instead of trading nothing. `rulebook.halt_reason` words the refusal and `rulebook.halt_on(rules, day)` returns it for a date (`None` while the market trades). `get_market("vn.hnx")` still returns the rules of the last HNX sessions, for a question or a run dated up to 2026-12-23; passing it as plain `MarketRules` applies those rules to every date, like `"current"`. Every page that shows a profile's rules carries `suspended`, `suspended_from` (the first day of the suspension) and `halt_reason` (`rulebook.halt_status(rules, day=None)`): `vietquant markets` (a `status` column in the listing, `[suspended]` in `--history`, the fields on a page and with `--on`, where 2026-12-23 still reads as trading), the MCP `markets` tool, `GET /markets` and `GET /markets/{id}`, and the market dashboard (a first warning). A recipe or `ask` answer read from a suspended profile, such as `vn-hnx-lot-size`, says from when no orders are taken and that the rules are those of its last session, and gives the rulebook's reason as its first limit. The `vietquant studio` DNSE panel files an `HNX:` share under HOSE, with the HOSE band, from 2026-12-28.

`vn_history.hnx_to_hose(symbol_id, on)` builds the rulebook of a mover, for its bars before and after the date: HNX rules until the day before; on the first HOSE session the reference is the last HNX close, the HOSE band (±7%, not the first-listing band), ticks and sessions apply and only board lots trade by order matching, so odd lots are refused (`odd_lot_allowed=False`), also an odd-lot order still waiting from the HNX sessions (a waiting order meets the board-lot rule again when the rules change), and the negotiated board refuses put-through orders (`matching_only=True`); full HOSE rules from the next trading day. The two days without trading (2026-12-24/25) come from the `vn.hnx` book: as through a stock-status suspension, an order for the mover waits through those days on the bar and paper venues, even if the data contains bars, a new one too, and trades from 2026-12-28; only a book that never trades again (`rulebook.resumes_on(rules, day)` is `None`, as for `vn.hnx`) rejects orders. The settlement calendar stays open. The fate of resting HNX orders is not modelled, so strict mode refuses the transition. `venue_transfer(before, after, on, first_session=...)` is the generic form. T+0 is only under study and not encoded.

**Not encoded.** Sourced but not encodable: the 2013-01-15 band change (HOSE ±5→±7%, HNX ±7→±10%) because the surrounding rule set is unverified; the 2016-01-04 T+3→T+2 legal settlement (shares stayed sellable from T+3). Unverified: the pre-2016-09-12 tick ladder and order cap and the lot before it; UPCoM ±10→±15% (date searched again 2026-11-27, not found); HNX/UPCoM before 2022-08-29; first-day wide-band history before 2026; KRX effects other than `MP`→`MTL` are described in the 2025-05-05 version's summary but are not fields of the rules (ATO/ATC priority lives in `market.auction`, restricted-stock auctions in `vn_status`; odd-lot auction hours and negotiated odd lots are not encoded); VN30F margin before 2022-12-15 and between the VSDC notices read; the Vietnam Exchange's Decision 22/QĐ-HĐTV of 2026-03-16, which replaced the 2025 decision cited above, is not a version because its annex III ([text](https://hethongphapluat.com/quyet-dinh-22-qd-hdtv-nam-2026-ve-quy-che-niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html), compared 2026-12-23) has the same hours, lots, ticks and bands. Add your own versions with `RuleVersion` and a source.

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
| `vn30f_margin_rulebook(schedule=None, *, base=None)` | A `Rulebook` with one version per dated initial-margin entry; each version also updates the income-tax part of the fee (`10 bps × rate / 2`) and keeps every other field of `base` (the current, post-KRX fees). The default schedule is 17% from 2026-12-18 (VSDC), so earlier dates raise; supply your own `(date, rate, sources)` entries and vouch for the fees of their period. `get_rulebook("vn.vn30f")` is `vn30f_rulebook` (see [Rule history](#rule-history)). |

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

`Status` (`NORMAL`, `WARNING`, `CONTROL`, `RESTRICTED`, `CONTROL_RESTRICTED`, `SUSPENDED`, `DELISTING_PENDING`), `parse_status` (names or HOSE symbols `WID WFR WOV CTR RES C&R SUS SLS NWE NWN`), `StatusSpell`, `StatusTimeline.status_on(symbol, day)` (half-open spells), `load_status_csv` (`symbol,start,end,status[,code]`) and `StatusTimeline.rulebook(symbol, base)` (`base` a profile or a dated rulebook such as `get_rulebook("vn.hose")`, whose coverage it keeps). Restricted-stock auctions exist from the KRX go-live (`PERIODIC_AUCTIONS_FROM`, 2025-05-05). Before it HOSE restricted stocks traded in the afternoon session only (from 2022-05-25, [VietnamPlus](https://www.vietnamplus.vn/hose-quy-dinh-thoi-gian-giao-dich-voi-co-phieu-thuoc-dien-bi-han-che-post792581.vnp); earlier arrangements not read), a schedule that is not encoded: `StatusTimeline.rulebook` marks such spells not simulable, and `rules_for_status(rules, status, on=day)` with an earlier `day` or pre-KRX HOSE rules (they list `MP`, not `MTL`) raises `RulebookCoverageError`, so a backtest that meets such a spell stops instead of trading the later auctions. `rules_for_status(rules, status)` returns `None` for suspended stocks, HOSE restricted-stock rules for `RESTRICTED`/`CONTROL_RESTRICTED` and the unchanged rules otherwise. Restricted stocks trade only whole lots by call auctions: opening 09:00–09:15 (LO, ATO), **15 periodic auctions of 15 minutes** (09:15–11:30 and 13:00–14:30, LO only), closing 14:30–14:45 (LO, ATC): 17 uncrossings a day; no edits or cancels in the opening and closing auctions or the last 5 minutes of a periodic one (`restricted_schedule()`, `can_amend(time)`).

```python
from datetime import time
from vietquant.markets import get_market
from vietquant.markets.vn_status import Status, restricted_schedule, rules_for_status

len([w for w in restricted_schedule() if w.kind == "periodic"])   # 15
rules_for_status(get_market("vn.hose"), Status.RESTRICTED).order_types   # ('LO', 'ATO', 'ATC')
```

Limits: the core `Phase` enum has no periodic-auction member, so the periodic windows use `Phase.OPENING_AUCTION`; odd lots of restricted stocks are refused (Decision 22 annex III 1(a): round lots by periodic auction only; negotiated trades of restricted stocks are not verified against the source); `DELISTING_PENDING` has no exchange symbol, a delisted stock keeps trading up to 30 days (art. 45(5)) and no rule change is applied (the last-day computation is not verified against the source); `CONTROL`/`WARNING` stocks trade normally.

### KRX call auctions (`vietquant.market.auction`)

`uncross(bids, asks, reference, tick=..., floor=..., ceiling=..., price_rule="vnx")` clears a call auction by the periodic-matching rule for listed stocks in Vietnam (Decision 22/QĐ-HĐTV art. 22.2, as worded in [HOSE's trading rules of 2025-04-29](https://staticfile.hsx.vn/Uploads/News/437a3bc734a845fc853283b0c627a593/20250429_20250429%20-%20HOSE%20-%20Quy%20dinh%20giao%20dich%20dang%20website%20HOSE.pdf) for the KRX system; its two worked examples are tests). The price is the one with the largest volume at which every better-priced order trades in full. Among several, prices at which waiting orders get at least part are preferred, then the one closest to the last executed price (the reference price in an opening call). ATO/ATC orders take part at the price the exchange records for them, one step beyond the best limit price of their side and inside the band, and rank with limit orders by price and time.

`price_rule="generic"` stays the default: maximum volume, then the smallest imbalance, then the price nearest to the reference. It can leave a better-priced order short, which the exchange rule forbids:

```python
from vietquant.market.auction import AuctionOrder as A, uncross

bids = [A(1, 1000, 9_900), A(2, 200, 10_100), A(3, 700, 9_800), A(4, 500, 10_400)]
asks = [A(5, 400, 9_600)]
uncross(bids, asks, 10_000, tick=50).price                       # 10150: order 4 gets 400 of 500
uncross(bids, asks, 10_000, tick=50, price_rule="vnx").price     # 10400
```

`tick` takes a flat tick or the venue's ladder (`get_market("vn.hose").ticks`). `OrderBook.uncross(..., price_rule="vnx")` and the order-flow simulator (`AuctionParams(price_rule="vnx")`) use the same rule. It always runs in Python, also when the Rust core is installed. Two prices at the same distance from the last price are not covered by the published text; the function then takes the higher one under buying pressure and the lower one otherwise. Auctions before 2025-05-05 followed earlier regulations, which were not read.

The options below change parts of the generic rule only.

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

"Decision 22" below is Vietnam Exchange Decision 22/QĐ-HĐTV of 2025-04-18, in force from the KRX go-live (2025-05-05) until 2026-03-16, when Vietnam Exchange Decision 22/QĐ-HĐTV of that date replaced it ([scan](https://stream.vnx.vn/VNX//Legal/2026031816145088VNX.Quy-che-niem-yet_QD22.pdf), effective on signing). Annex III of the 2026 text ([text](https://hethongphapluat.com/quyet-dinh-22-qd-hdtv-nam-2026-ve-quy-che-niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html)) was compared on 2026-12-23: the hours, order types, lots, negotiated minimums, ticks and bands below are the same. The article numbers below are those of the 2025 decision.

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

Still not verified after the search, with what was tried: the daily-settlement-price annex (annex 6 of Decision 26 / annex 8 of Decision 12 are not reproduced on thuvienphapluat.vn, caselaw.vn, vbma.org.vn or vsd.vn); the VN30F margin rate outside the VSDC notices read (2022-12-15, 2024-08-16, 2026-12-18; the notices of 2025-05-16 and 2025-07-18 were not read) and the parallel/minimum margin components (annex 2, not public); broker margin on top of VSDC's; whether an expired (not cancelled) buy order returns foreign room; the rounding of covered-warrant limits and settlement price; HNX and UPCoM rules before 2022-08-29; the UPCoM ±10% → ±15% date (searched again, not found); the pre-2016-09-12 HOSE tick and lot; borrow fees and locate rules for short selling (no text exists); the bank FOL cap of 30% and the pre-2021 FOL default (Decree 60/2015 not read).

### What-if scenarios (`vietquant.markets.vn_history`)

Short selling, securities lending and T+0 are only under study by the Ministry of Finance, so they are **not law** and never appear in `get_rulebook`. `scenario_rulebook("controlled_short" | "t0" | "controlled_short_t0", base_rulebook, effective=date, borrow_fee_apr="0.10")` returns a separate book whose versions from `effective` on are `ScenarioRuleVersion`s (`scenario=True`, summary starts `[SCENARIO - not law]`, `terms` hold the borrow fee and locate flag; the 10% fee is a placeholder, not verified against the source). Later versions of the base book stay, with the change applied, and keep `suspended` and `matching_only`, so a scenario on `vn.hnx` still ends the market on 2026-12-24. `official_versions(book)` drops scenario versions and `borrow_fee(short_value, apr, days)` accrues `value × apr × days / 365`.

## Universe, delisting and futures margin

With `BacktestConfig.universe` set, orders on a symbol not listed that day are rejected, a delisting liquidates the position at `delist_value` (else the last close) with tag `delisting`, a listing that names a `successor` moves the position to the new ticker without a fill ([data](data.md#point-in-time-universe-and-fundamentals)), and strategies can call `ctx.is_listed`, `ctx.listed` and `ctx.members`. Bonus and split shares can be locked until a `listing_date`. For margined instruments (VN30F) the requirement is Σ|value| for unmargined plus margin × |value| for margined positions, rejected above `max_leverage × equity`.

## United States

NYSE holidays are computed by rule (including Good Friday from the Easter computus, Juneteenth from 2022, and the Saturday New Year exception) with early closes at 13:00. Settlement is T+1; `get_rulebook("us.equity")` dates it (T+3 from 1995-06-07, T+2 from 2017-09-05, T+1 from 2024-05-28; see [Rule history](#rule-history)). Phases: pre-open 04:00, opening auction 09:29–09:30, continuous 09:30–15:50, closing auction 15:50–16:00, after-hours to 20:00 ET. The closing auction window is a simplification; continuous trading in fact runs until 16:00, so that session is marked `Session.book_matches` and `TradingCalendar.book_matches_at` counts it as a book that trades: a watched stop judges its quotes, and the runtime's risk engine takes market orders until 16:00. The SEC Section 31 fee is applied as a sell-side fee; the per-share FINRA TAF, Limit Up–Limit Down and market-wide circuit breakers are documented in `notes` but not enforced.

## Crypto, FX and futures

- `crypto.spot_for(tick, lot)` and `crypto.perpetual_for(tick, lot, margin=..., taker_bps=..., maker_bps=...)` build symbol-specific rules from exchange metadata (the crypto adapters return tick and lot sizes).
- `FeeSchedule.maker_bps`, when set, replaces `commission_bps` for fills that added liquidity (a resting limit order that was hit). The simulated and paper venues pass the fill's liquidity, so a maker strategy pays the maker rate; with `maker_bps=None` (the default of every profile) every fill pays `commission_bps`. The Hyperliquid and Binance USD-M adapters' `rules()` set both rates.
- `fx.pair("USD/JPY")` picks the pip size, and `fx.value_date(trade_date)` computes the spot value date; currency holidays are ignored.
- `futures.contract(symbol, multiplier, tick, margin, group=...)` builds a specific contract. Month codes (`F`…`Z`), `contract_symbol`, `parse_contract_symbol` and `expiry_date` cover common expiry rules.
- `group` picks the CME week and holiday rules: `equity_index` (the default, and the group of `futures.cme`), `rates`, `energy`, `metals`, `fx`, `crypto` or `agriculture` (the CBOT grains and oilseeds, which trade 19:00-07:45 and 08:30-13:20 Chicago time); another name raises `ValueError`. The rules follow CME's holiday notices: Good Friday, Christmas and New Year's Day are closed with no session the evening before (a Saturday Christmas is observed on the Friday, a Sunday holiday on the Monday, a Saturday New Year's Day not at all); a Good Friday with the jobs report trades a short morning for equity, rates, FX and crypto; US holidays halt equity and rates at 12:00, energy and metals at 12:00 and from 2022 at 13:30, FX and crypto at 12:00 until 2021 and not at all from 2022; December 24, the day after Thanksgiving and (for equity) July 3 close early by group; the 2012 Hurricane Sandy closures and the days of mourning 2018-12-05 and 2025-01-09 are the shortened sessions CME announced. The docstring of `vietquant.markets.futures` lists which facts CME's own text confirms and which come from secondary sources only (pandas_market_calendars, DTN, broker schedules). The rules were compared with these sources for 2015-2027 and other years apply them unchecked; CME finalises each holiday's hours about two weeks before it, so the 2026-2027 halt times are its plans. An hourly comparison with pandas_market_calendars 5.7.2 over 2015-2027 (every 15 minutes on holidays, run 2026-12-23) differs only where a CME notice or a secondary source disagrees with the package: the days of mourning, FX on Good Friday 2015, the 15:15 closes of 2015 before Monday holidays, the 12:00 close of the Friday holidays 2026-06-19, 2026-07-03 and 2027-06-18, rates on 2027-07-05, and the grains, which reopen at 08:30 the day after Independence Day, Thanksgiving, Christmas and New Year's Day.
- Each group's week changes on the dates of CME's notices: equity, energy and metals closed at 16:15 until trade date 2015-09-18; equity paused 15:15-15:30 (pre-open, `Phase.PRE_OPEN`) until 2021-06-25; grains closed at 13:15 (short days 12:00) until 2015-07-03; crypto trades around the clock from 2026-05-29, except Monday to Friday 16:00-16:02 and Saturday 02:00-04:00, and through every holiday. Hours before November 2012 (equity) and April 2013 (grains) are not modelled. `fx.WeeklyCalendar(..., changes=[(first_day, week), ...])` builds such a calendar.
- Sessions are calendar days in Chicago; daily bars are trade dates. The Sunday evening, each evening reopening and every session of a US holiday (a Friday holiday too) belong to the next business day, so `calendar.is_trading_day` counts those days and `calendar.is_trade_date`, `trade_dates(start, end)` and `next_trade_date(day)` do not: CME equity has about 251 trade dates a year, like the NYSE, and spot FX one per weekday. December 24, the day after Thanksgiving, July 3, a jobs-report Good Friday and the days of mourning keep their own trade date. `analytics.sessions_per_year`, `data.inspect.inspect_bars`, `data.sessions.normalize_daily`, the schedule rules, the lake's daily coverage and the bar engine's daily fills use trade dates.
- A session that runs until midnight (CME and FX evenings, every crypto day) ends at 24:00: its `end` is `time.max`, `Session.contains` holds the last instant of the day and `Session.ends_at(day, tz)` is the next midnight. The intraday bar that ends at 00:00 therefore trades like any other: it fills market orders, triggers stops, is in a DAY order's day and closes a `TimeBars` bucket at 00:00. A day that closes earlier (the FX Friday at 17:00, a CME early close before a holiday) has no such bar.
- On intraday bars, auction-type orders follow the trade date. An `at_open` order fills on the first bar of a trade date, which on CME and spot FX is the 17:00 reopening the evening before (the bar ending at 18:00 on hourly bars), not the first bar after midnight. An `at_close` order fills on the bar that holds the close of the trade date's own sessions (16:00 Chicago, 17:00 New York; on a half day 12:15 Chicago for equity index, 13:45 for energy and metals): the first bar stamped at or after that close and no later than the evening reopening, so on hourly bars the bar ending at 13:00 holds a 12:15 close. One sent on that bar or in the evening fills at the next trade date's close, never in the evening.

## Using rules in a backtest

Add a `market` block to a lab config to enforce a profile in the bar engine; see [configuration](configuration.md#markets). Without it, the engine behaves exactly as before.
