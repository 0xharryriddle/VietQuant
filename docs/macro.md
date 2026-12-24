# World macro and micro data

`vietquant.macro` connects to official statistical sources around the world. It keeps what it fetches in a local point-in-time store and joins that store to research and backtests without look-ahead. Coverage spans Vietnam, the United States, China, Japan, Korea, Hong Kong, Malaysia, ASEAN, the euro area and EU, Germany, the United Kingdom, Switzerland, Norway, Sweden, Canada, Australia, Brazil and Mexico, plus every country covered by the IMF, the World Bank, the OECD, the BIS, the ILO and DBnomics, and World Bank commodity prices. Company-level (micro) data comes from filings: SEC EDGAR, EDINET and ESEF. Most sources need no API key.

VietQuant ships connectors, not data. Values are downloaded to your machine under each provider's terms (see [Terms and licences](#terms-and-licences)). Nothing is bundled, and nothing is redistributed.

The runtime is stdlib-only. If the optional `certifi` package is installed, HTTPS also trusts its CA bundle, because some Python builds ship a CA file that lacks newer roots.

## Quick start

```bash
vietquant macro providers                                   # what is available, keys, what was verified
vietquant macro search worldbank "inflation consumer @VNM"  # find series codes
vietquant macro fetch worldbank:VNM.FP.CPI.TOTL.ZG imf:CPI/VNM.CPI._T.IX.M --start 2015
vietquant macro show imf:CPI/VNM.CPI._T.IX.M --as-of 2025-06-01   # what was public on that day
vietquant macro sync-concepts --basket asean --concepts cpi_yoy,policy_rate
vietquant macro world cpi_yoy --areas ASEAN,G20 --as-of 2025-06-01
vietquant macro watch vcb:USD/sell vn_sbv:central_rate_usd --once  # poll latest-only sources (cron)
vietquant filings sec-facts AAPL --concept revenue          # needs SEC_USER_AGENT="Name email@domain"
```

The store is `--store`, else `$VIETQUANT_MACRO`, else `~/.vietquant/macro.sqlite`. The app's **World data** page reads the same file when `$VIETQUANT_MACRO` is set.

## Why every value carries a date

An economic number is not known on the last day of its period. For example, CPI for March is published in April, and GDP for a quarter is revised months later. A backtest that uses March CPI on March 31, or a revised GDP figure on its first release day, sees the future. Each stored value therefore has an `available_at` instant and a `pit` kind that says how that instant was established. Every query (`asof`, panels, `Context.macro`, the app) shows only rows whose `available_at` is at or before the decision time.

## Point-in-time store

`vietquant.macro.store.MacroStore(path)` is one SQLite file (WAL). Rows are append-only: triggers reject `UPDATE`/`DELETE` on `observations` and `fetches`. One ingest is one `BEGIN IMMEDIATE` transaction, so concurrent writers queue and a failed ingest leaves nothing behind.

Every observation has `available_at` (UTC) and `pit`, the way that instant was established:

| `pit` | Meaning |
|---|---|
| `vintage` | The provider states when the value was published or revised (ALFRED, WEO edition, SEC acceptance time). |
| `release` | A sourced release calendar gives the date. |
| `captured` | First seen by one of our fetches; `available_at` is the fetch time. Point-in-time only from the first fetch on. |
| `estimated` | Period end plus a publication lag; approximate, and reports say so. |

Ingest decision table, per point of a fetch at `fetched_at`:

| Point | State of the period | Action |
|---|---|---|
| has `available_at` | no row at that instant | insert as given |
| has `available_at` | same instant, same value | unchanged |
| has `available_at` | same instant, other value | `MacroError`, nothing stored |
| none | never stored | `estimated` at `period_end + lag` if that is `<= fetched_at`, else `captured` at `fetched_at` |
| none | latest row has the same value | unchanged |
| none | latest row differs | new `captured` row at `fetched_at`, revision `captured-<n>` (`n` = ordinal of the row in the period, so the first one is `captured-2`) or the provider's label |

An `estimated` value with lag `L` is public from 00:00 UTC of day `period_end + L + 1`. The lag is chosen by `meta.frequency` (never by the period's shape; filings use day periods under `A`/`S`/`Q`).

Queries: `asof(series, at, start=, end=, strict=)` returns the latest revision of each period with `available_at <= at` (a row stamped exactly `at` is visible), the same selection as `vietquant.core.identity.latest_observations`. `strict=True` ignores `estimated` rows. `latest()` ignores time and is **look-ahead**. Also `revisions`, `history`, `fetch_log`, `meta`, `list_series`, `to_table` and `export_csv` (exact decimal text).

## Publication lags

`vietquant.macro.lags.default_lag(frequency)`: D 1, W 7, M 45, Q 100, S 120, A 365 days. They are deliberately conservative; each has its source (IMF SDDS, Eurostat and BLS/BEA release calendars) or a mark in the module saying the lag is a conservative bound, not verified against the source. A provider class may set `publication_lag = {"M": 30, ...}`, which `lag_for()` and the CLI prefer.

What an `estimated` date promises: the value is not visible before the compiling agency's regular first release of that period, as far as the release calendars cited next to each lag show (`test_estimated_dates_are_not_before_the_first_release` checks a table of releases of the Fed, Eurostat, BIS, BLS and BEA). It promises no more than that:

* The stored value is the latest revision the provider served when it was fetched, not the first print, so a test that reads it at the estimated date sees later revisions. Use a provider with vintages or `strict=True` to avoid that.
* The lag is measured from the national agency's release. An aggregator copy (IMF, World Bank, DBnomics, FRED without vintages) can appear there later than the estimated date.
* A delayed release breaks it. The 2025 US appropriations lapse moved releases past their lags: BLS employment for September 2025 came after 51 days (lag 45), BEA GDP for 2025-Q3 after 84 days (lag 35). For those periods use dated values (FRED with `all_vintages=True`, the Philadelphia Fed real-time data set) or `strict=True`.

## Providers

40 providers are registered and 33 of them need no key. The keyed ones are FRED, BEA, Banxico, BOK ECOS, e-Stat and EDINET, plus SEC, which needs only a contact User-Agent. Most concepts have keyless substitutes for them, and the concept chains try keyless sources first.

Every provider implements `search(query, limit=50)` and `fetch(code, start=None, end=None, vintage=None)` and is registered by name (`get_macro_provider(name)`, `list_macro_providers()`, `register_macro_provider(name, cls)` for your own). A series id is `"<provider>:<code>"`. Keys are read from environment variables only and never appear in errors, citations or stored rows. "Verified live" states what was run against the real service; a provider without it is tested on fixtures that copy the documented response shape.

| Group | Provider | Source | Key | Vintages | Verified live |
|---|---|---|---|---|---|
| International organisations (SDMX) | `imf` | IMF data portal (SDMX 3.0) | none | yes | keyless search, fetch and WEO vintages, 2026-11-27 (CPI VNM monthly 2025, 12 points; WEO NGDP_RPCH VNM by Apr 2026 and Oct 2025 vintage) |
| International organisations (SDMX) | `oecd` | OECD Data Explorer (SDMX 2.1) | none | no | keyless search and fetch, 2026-11-27 (DF_CLI JPN monthly 2025, 12 points) |
| International organisations (SDMX) | `bis` | BIS Data Portal (SDMX v2) | none | no | keyless search and fetch, 2026-11-27 (WS_CBPOL/D.US, 90 daily points) |
| International organisations (SDMX) | `ecb` | ECB Data Portal (SDMX 2.1) | none | no | keyless search and fetch, 2026-11-27 (EXR/D.USD.EUR.SP00.A, 63 daily points) |
| International organisations (SDMX) | `eurostat` | Eurostat dissemination API (SDMX 2.1) | none | no | keyless search and fetch, 2026-11-27 (prc_hicp_midx EA, 12 monthly points) |
| International organisations (SDMX) | `ilo` | ILOSTAT (SDMX 2.1) | none | no | keyless search and fetch, 2026-11-27 (unemployment rate VNM, 10 annual points) |
| International organisations (SDMX) | `abs` | ABS Data API (SDMX 2.1) | none | no | keyless search and fetch, 2026-11-27 (CPI/1.10001.10.50.Q, 8 quarterly points) |
| International organisations (SDMX) | `insee` | INSEE BDM time series (SDMX 2.1) | none | no | keyless search and fetch, 2026-11-27 (SERIES_BDM idbank 001769682, 12 points) |
| Global aggregators | `worldbank` | World Bank Indicators (WDI) | none | yes | keyless search and fetch (CPI for VNM, CHN, JPN) and archive vintage, 2026-11-27 |
| Global aggregators | `dbnomics` | DBnomics | none | yes | keyless search and fetch (NBS monthly, BOJ CGPI, IMF WEO vintages), 2026-11-27 |
| Global aggregators | `fred` | FRED / ALFRED (St. Louis Fed) | `FRED_API_KEY` | yes | no (fixture-tested only) |
| Global aggregators | `comtrade` | UN Comtrade | optional `COMTRADE_API_KEY` | no | keyless preview fetch, getDA releases, search, 2026-11-27; full API unverified |
| Global aggregators | `wb_commodities` | World Bank Commodity Price Data (Pink Sheet), monthly | none | no | keyless search and fetch, 2026-11-27 (71 columns; GOLD, CRUDE_BRENT) |
| United States | `bls` | US Bureau of Labor Statistics | optional `BLS_API_KEY` | no | keyless (v1) search and fetch, 2026-11-27 |
| United States | `bea` | US Bureau of Economic Analysis (NIPA) | `BEA_API_KEY` | no | no (fixture-tested only) |
| United States | `treasury` | US Treasury FiscalData | none | no | keyless search and fetch, 2026-11-27; daily par yield curve (10 Yr Nov 2026, 1.5 Month Feb-Mar 2025) fetched live |
| United States | `nyfed` | New York Fed reference rates | none | yes | keyless fetch, 2026-11-27 (SOFR 2160 daily points since 2018-04-02, EFFR:p25, SOFRAI:index; a same-day revision was not seen live, that path is fixture-tested) |
| United States | `fed` | Federal Reserve Board Data Download Program | none | no | keyless fetch and search, 2026-11-27 (H15 RIFSPFF_N.D and RIFLGFCY10_N.B, H10 RXI_N.B.JA, G17 CAPUTL.B50001.S, H8 B1001NCBAM, Z1 FL154090005.Q; search 'g17 durable' read the live G.17 packages; the DDP refuses some requests with an empty body, which the client retries once) |
| United States | `philfed` | Philadelphia Fed Real-Time Data Set for Macroeconomists | none | yes | keyless fetch, 2026-11-27 (all ten variables from the live workbooks; ROUTPUT full history of 2020-Q1..Q2 and as-of vintage 2020-06-30) |
| United States | `cboe` | Cboe index history (VIX family, SKEW) | none | no | keyless fetch, 2026-11-27 (VIX, VIX9D high, VIX3M, VVIX, SKEW; 18 points in November 2026) |
| Europe and the Americas | `boe` | Bank of England Statistical Interactive Database | none | no | keyless search and fetch, 2026-11-27 |
| Europe and the Americas | `snb` | Swiss National Bank data portal | none | no | keyless search and fetch, 2026-11-27 |
| Europe and the Americas | `bundesbank` | Deutsche Bundesbank time series database (SDMX) | none | no | keyless search, dimensions and fetch, 2026-11-27 (BBEX3/D.USD.EUR.BB.AC.000) |
| Europe and the Americas | `norges` | Norges Bank open data (SDMX) | none | no | keyless search, dimensions and fetch, 2026-11-27 (EXR spot, IR policy rate) |
| Europe and the Americas | `riksbank` | Sveriges Riksbank interest rates and exchange rates (SWEA) | none | no | keyless search and fetch, 2026-11-27 (SEKUSDPMI, SECBREPOEFF, SEGVB10YC) |
| Europe and the Americas | `boc` | Bank of Canada Valet API | none | no | keyless search, fetch and group, 2026-11-27 (FXUSDCAD, V39079, 10-year yield) |
| Europe and the Americas | `bcb` | Banco Central do Brasil, SGS time series | none | no | keyless search and fetch, 2026-11-27 |
| Europe and the Americas | `banxico` | Banco de México, SIE | `BANXICO_TOKEN` | no | no (fixture-tested only) |
| Asia | `boj` | Bank of Japan Time-Series Data Search | none | no | keyless search and fetch (daily, monthly, quarterly series), 2026-11-27 |
| Asia | `estat_jp` | e-Stat, portal site of official statistics of Japan | `ESTAT_APP_ID` | no | no (fixture-tested only) |
| Asia | `bok` | Bank of Korea ECOS Open API | `BOK_ECOS_KEY` | no | item search and monthly, quarterly and daily fetch with the public 'sample' key (10-row cap), 2026-11-27; a full key was not available |
| Asia | `hkma` | Hong Kong Monetary Authority open API | none | no | keyless fetch of curated monthly, daily and passthrough endpoints, 2026-11-27 |
| Asia | `bnm` | Bank Negara Malaysia OpenAPI | none | no | no (fixture-tested only) |
| Vietnam | `vn_sbv` | State Bank of Vietnam (NHNN) rates | none | yes | keyless fetch of central/reference/cross rates, policy and interbank rates and OMO results, 2026-11-27 (HTML pages; the firewall refuses some clients) |
| Vietnam | `vn_gso` | Vietnam National Statistics Office (NSO/GSO) | none | yes | keyless search and fetch of CPI, core CPI and IIP workbooks, 2026-11-27 (CPI releases 2024-02 to 2026-10, IIP 2025-09 to 2026-10 parse; some are refused) |
| Vietnam | `vn_hnx` | HNX government bond yield curve | none | no | keyless fetch of the curve, 2026-11-27, with the embedded GlobalSign intermediate certificate (hnx.vn omits it from its TLS chain); no environment setup |
| Vietnam | `vcb` | Vietcombank exchange rates (commercial bank quotes) | none | yes | keyless XML fetch and parse, 2026-11-27 |
| Company filings | `sec` | SEC EDGAR XBRL company facts | `SEC_USER_AGENT` | yes | keyless search, fetch, frames and acceptance instants, 2026-11-27 (before SEC_USER_AGENT became mandatory; the block-page mapping is fixture-tested only) |
| Company filings | `edinet` | Japan FSA EDINET (annual securities reports) | `EDINET_API_KEY` | yes | no (fixture-tested only) |
| Company filings | `esef` | ESEF annual reports (filings.xbrl.org) | none | yes | keyless search and fetch of one EU company, 2026-11-27 |

### International organisations over SDMX

All eight are keyless, stdlib-only and share one client (`vietquant.macro.sdmx`). Live-checked on
2026-11-27 (search and fetch for each).

| Provider | Coverage | Base URL | Code form | Vintages | Licence |
|---|---|---|---|---|---|
| `imf` | IMF CPI, BOP, GFS, national accounts, WEO | `api.imf.org/external/sdmx/3.0` | `[IMF.STA,]CPI/VNM.CPI._T.IX.M` | yes: WEO and other `*_VINTAGE` snapshots | IMF Copyright and Usage, special terms for statistical data (attribution, unaltered; no bulk or commercial reuse without permission) |
| `oecd` | OECD leading indicators, accounts, prices, labour | `sdmx.oecd.org/public/rest` | `OECD.SDD.STES,DSD_STES@DF_CLI/JPN.M.LI.IX._Z.AA...H` (agency required) | no | CC BY 4.0 for data published as of 2024-07-01 (page blocks fetches; see provider notes) |
| `bis` | policy rates, FX, credit gaps, property prices, debt service, liquidity | `stats.bis.org/api/v2` | `WS_CBPOL/D.US` | no | BIS terms of permitted use (cite BIS) |
| `ecb` | euro area and ECB statistics | `data-api.ecb.europa.eu/service` | `EXR/D.USD.EUR.SP00.A` | no | ESCB reuse policy (source quoted, unmodified) |
| `eurostat` | EU and member states | `ec.europa.eu/eurostat/api/dissemination/sdmx/2.1` | `prc_hicp_midx/M.I15.CP00.EA` | no | Eurostat copyright notice (non-EU/EFTA countries: non-commercial only) |
| `ilo` | labour statistics | `sdmx.ilo.org/rest` | `DF_UNE_DEAP_SEX_AGE_RT/VNM.A.UNE_DEAP_RT.SEX_T.AGE_YTHADULT_YGE15` | no | CC BY 4.0 for data from 2023-05-03 |
| `abs` | Australia | `data.api.abs.gov.au/rest` | `CPI/1.10001.10.50.Q` | no | CC BY 4.0 |
| `insee` | France (BDM) | `api.insee.fr/series/BDM` | `SERIES_BDM/001769682` (idbank) | no | Open Licence 2.0 (Etalab) |

#### Series codes

`[<agency>,]<flow>[,<version>]/<key>`. The agency and version default per provider (see the
Code form column); `oecd` needs the agency. The key has one position per dimension in
dataflow order, `.`-separated, `+` for alternatives and an empty position as wildcard. A key must
select exactly one series; otherwise the fetch fails with the number of matches.

```python
from vietquant.macro.providers.ecb import EcbProvider

ecb = EcbProvider()
ecb.search("exchange")                      # dataflow templates: "ECB,EXR,1.0/all"
ecb.dimensions("EXR")                       # FREQ, CURRENCY, CURRENCY_DENOM, EXR_TYPE, EXR_SUFFIX
ecb.codes("EXR", "CURRENCY")                # {"USD": "US dollar", ...}
ecb.fetch("EXR/D.USD.EUR.SP00.A", start="2025-01-01", end="2025-03-31")
```

`search()` matches every word of the query against dataflow ids and names (INSEE also matches the
French names) and returns templates whose key is the wildcard (`all`, `*` for the IMF). Build a
full key with `dimensions()` and `codes()` and fetch that.

#### Values and periods

Values are exact `Decimal`; empty, `NaN` and `NA` observations are dropped and counted in
`FetchResult.warnings`. `TIME_PERIOD` forms `2025`, `2025-A1`, `2025-S1`, `2025-Q1`, `2025-03`,
`2025-M03`, `2025-W07` (last day of the ISO week) and `2025-03-14` are accepted; business-day and
other forms raise `MacroError` quoting the raw value. `UNIT_MEASURE`/`UNIT` become `unit` and
`UNIT_MULT`/`SCALE` become `scale`. Country codes become `area` only when they are three capital
letters (BIS, ECB, Eurostat and INSEE use their own codes, so `area` stays empty there).
Responses above 30 MB are refused with advice to narrow the key or period.

#### Vintages

Only the IMF offers them. It publishes frozen snapshots as dataflows such as
`WEO_2026_APR_VINTAGE` (annotation `REF_PERIOD` `2026-04-14`). `fetch(code, vintage=t)` reads the
latest snapshot public by `t` and stamps each point with `pit="vintage"`, `available_at` = midnight
UTC after the reference day (end of month for month-stamped snapshots such as CPI) and
`revision` = the snapshot label. The other providers raise `AdapterError` for `vintage=`; the store
dates their points from the first fetch or from `publication_lag`.

#### Publication lags (used by `macro.store` when no instant is stated)

Each provider class carries `publication_lag` (days after the period end). Sourced: the ECB daily
lag (reference rates published about 16:00 CET each working day), Eurostat M 50 and Q 125
(industrial production on day 45-46 after the month, quarterly government debt after 113-114
days, release calendar read 2026-12-23) and BIS M 65 and Q 175 (property prices up to 61 days,
credit statistics 156-171 days after the quarter, BIS release calendar 2023-2027). All others
are marked as conservative bounds, not verified against the source.

#### Notes

* HTTPS also trusts the `certifi` bundle when installed; without it, a Python build whose CA file lacks newer roots fails on `api.imf.org` and `data-api.ecb.europa.eu` with `CERTIFICATE_VERIFY_FAILED` (install `certifi` or point `SSL_CERT_FILE` at a current bundle).
* The IMF terms prohibit bulk automated download; use targeted keys. The OECD may cap anonymous
  queries per hour, so its client waits 10 seconds per call.
* INSEE answered without a key when probed on 2026-11-27 (rate limit header: 100 per minute).

### Global aggregators: World Bank, DBnomics, FRED/ALFRED, UN Comtrade

#### World Bank

Code `"<AREA>.<INDICATOR>"` with an optional `"<source>/"` prefix (WDI, source 2, is the default):
`VNM.FP.CPI.TOTL.ZG`, `WLD.NY.GDP.MKTP.CD`, `2/CHN.SP.POP.TOTL`.

```
vietquant macro search worldbank "inflation consumer @VNM"   # codes for one area
vietquant macro fetch worldbank:VNM.FP.CPI.TOTL.ZG --start 2015 --end 2024
```

* `@ISO3` after the query returns concrete codes for that area; without it the codes use the placeholder `WLD`.
* The unit comes from the indicator's `unit` field; the API leaves it empty almost always, so the trailing
  parenthesis of the indicator name is used (`"annual %"`) and the series notes say so.
* **Vintages.** `vintage=t` queries the WDI Database Archives (source 57) and returns the newest edition
  whose publication month ended on or before `t`. The archive states only the month, so `available_at` is the
  last second of that month, `pit="vintage"`, `revision="YYYYMM"`. 144 editions exist from 1989.
  Editions before an indicator existed return no value for it.
* Licence CC BY 4.0, <https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets>.

#### DBnomics

Code `"<PROVIDER>/<DATASET>/<SERIES>"`: `NBS/M_A0205/A020501` (China, monthly), `BOJ/CGPI/1200000000`
(Japan producer prices), `IMF/WEO/VNM.NGDP_RPCH.pcent_change`.

* `search("china consumer price")` searches datasets and expands the best three into concrete series codes
  (`DBnomics(expand=0)` lists datasets only). `search("NBS/M_A0205 mining")` searches series inside one dataset.
* Periods map to the canonical forms; `2025-W07` becomes the last day (Sunday) of the ISO week; bimonthly
  `2025-B1` raises.
* `area` comes from the dataset's area dimension, else from the provider's country (NBS and SAFE: CHN, BOJ,
  STATJP, METI: JPN, BI: IDN, MOSPI: IND, ROSSTAT: RUS, TCMB: TUR, SARB: ZAF, INEGI: MEX, BCB: BRA, RBA: AUS).
  The upstream `provider_code` is in the series notes; `license` is the provider's terms URL.
* **IMF WEO vintages.** `IMF/WEO/<series>` with `vintage=t` returns the newest edition published on or before
  `t`; `IMF/WEO:2024-10/<series>` fixes the edition. Points carry `pit="vintage"`, `available_at` = the
  publication date on <https://www.imf.org/en/publications/weo> (end of that day UTC) and
  `revision="WEO-2024-10"`. Editions not listed on that page use the last day of the edition month and the fetch
  warns. DBnomics trails the IMF: it held editions up to 2025-04 on 2026-11-27.
* Other datasets have no publication instants; `vintage=` raises there.
* DBnomics responses can take 5-20 s.

#### FRED / ALFRED

Set `FRED_API_KEY` (free). Code = FRED series id (`CPIAUCSL`, `DGS10`, `GDPC1`).

* Units, frequency and seasonal adjustment come from `fred/series`; `area` stays empty.
* `fetch(code, vintage=t)`: values as known at `t`. `FredProvider(all_vintages=True)`: one point per
  (period, vintage) over the whole `1776-07-04`..`9999-12-31` window, `revision` = `realtime_start`.
* ALFRED dates have no time of day: `available_at` is the last second of the `realtime_start` day at UTC-5
  (conservative, also in daylight saving time). A vintage instant is mapped to the last ALFRED day that is
  completely over at UTC-5.
* The key is read from the environment at call time and never appears in errors, citations or reprs.

#### UN Comtrade

Code `"<type>/<freq>/<classification>/<reporter>/<partner>/<flow>/<commodity>"`.
Vietnam (704) total goods exports to the World, annual, HS: `C/A/HS/704/0/X/TOTAL`; monthly:
`C/M/HS/704/0/X/TOTAL`; imports: flow `M`.

* Without a key the public preview is used (500 records, **one period per request**, a polite 0.5 requests/s,
  one retry after HTTP 429). With `COMTRADE_API_KEY` the full API is used (12 periods per request; the key goes
  in a header only).
* Values are `primaryValue` in current USD; area is the response's `reporterISO`.
* `available_at` is the dataset's `lastReleased` timestamp from `/public/v1/getDA` (read as UTC),
  `pit="release"`. Periods missing there carry no instant. `vintage=` raises: earlier revisions are gone.
* `search("viet nam")` lists annual total exports and imports codes for matching reporters.
* Licence: <https://comtradeplus.un.org/LicenseAgreement>; fair-use policy
  <https://uncomtrade.org/docs/policy-on-use-and-re-dissemination>.

#### Publication lags (days after period end; used only for points without `available_at`)

All are conservative bounds, not verified against the source, with the sources noted in each module: World Bank `A` 548, `S` 270,
`Q` 150, `M` 90; DBnomics `A` 400, `S` 270, `Q` 120, `M` 60, `W` 21, `D` 7; FRED `D` 7, `W` 14, `M` 60, `Q` 120,
`S` 240, `A` 400; Comtrade `A` 365, `M` 120.

### National sources: Americas and Europe

Provider rows (module `vietquant.macro.providers.<name>`):

| Provider | Source | Key | Coverage | Code format | Verified |
| --- | --- | --- | --- | --- | --- |
| `bls` | US Bureau of Labor Statistics Public Data API | optional `BLS_API_KEY` | CPI, employment, wages, PPI, JOLTS, ECI | BLS series id: `CUSR0000SA0` | keyless (v1) search and fetch, 2026-11-27 |
| `bea` | US Bureau of Economic Analysis, NIPA | `BEA_API_KEY` | GDP, PCE prices, personal income | `<table>/<line or SeriesCode>/<A\|Q\|M>`: `T10101/A191RL/Q` | not verified (no key on 2026-11-27) |
| `treasury` | US Treasury FiscalData | none | debt to the penny, average interest rates, reporting rates of exchange (VND, CNY, JPY, EUR), DTS cash balance | `<endpoint>[?field=value&...]#<value field>[@<date field>]` | keyless search and fetch, 2026-11-27 |
| `boe` | Bank of England IADB | none | Bank Rate, SONIA, gilt yields, GBP rates, M4, mortgage rates | IADB series code: `IUDBEDR` | keyless search and fetch, 2026-11-27 |
| `snb` | Swiss National Bank data portal | none | policy rate, SARON, Confederation yields, CHF crosses | `<cube>/<D0(item)[,D1(item)]>`: `snboffzisa/D0(LZ)` | keyless search and fetch, 2026-11-27 |
| `bcb` | Banco Central do Brasil SGS | none | Selic, IPCA, IGP-M, unemployment, PTAX and other FX | SGS number: `432` | keyless search and fetch, 2026-11-27 |
| `banxico` | Banco de México SIE | `BANXICO_TOKEN` | target rate, FIX, INPC, TIIE | SIE id: `SF61745` | not verified (no token on 2026-11-27) |

None of these providers publishes vintages: `fetch(..., vintage=...)` raises `AdapterError`, and
no point carries `available_at`.  Each provider defines `publication_lag` (days after period
end), so `macro.store` dates points as `pit="estimated"` unless our own fetch first saw them
(`captured`).  The BLS (M 45, Q 45) and BEA (M 35, Q 35) lags were compared with the 2026
schedule of principal federal economic indicators, BEA's full schedule and the BLS page of
release dates moved by the 2025 and 2026 appropriations lapses (read 2026-12-23): they cover
the regular releases but not those moved by the 2025 lapse (see [Publication lags](#publication-lags)).
The other lags are marked in the source as conservative bounds, not verified against the source,
with the page that describes the release rhythm.  The BLS schedule pages and `bls.ics` answer
automated clients with HTTP 403, so no per-point release dates are used.

#### Usage

```python
from vietquant.macro import get_macro_provider

bls = get_macro_provider("bls")
bls.search("cpi")                                  # curated list, no network
bls.fetch("CUSR0000SA0", start="2020", end="2026-10").points

get_macro_provider("treasury").fetch(
    "v1/accounting/od/rates_of_exchange?country_currency_desc=Vietnam-Dong#exchange_rate"
)                                                  # quarterly VND per USD
get_macro_provider("snb").fetch("devkum/D0(M0),D1(EUR1)", start="2024")
get_macro_provider("bcb").fetch("1", start="2000")  # PTAX, chunked in 10-year windows
```

#### Provider notes

**bls.**  Without a key the client uses API v1 (25 queries a day, 10 years per query); with
`BLS_API_KEY` it uses v2 (500 queries a day, 20 years per query, catalog metadata).  Both allow
50 requests per 10 seconds.  The key is sent in the JSON body only.  Each window of years is one
query, so a request spanning more than five windows is refused.  `M01`..`M12`, `Q01`..`Q04`, `S01`/`S02`
and `A01` map to canonical periods; annual averages of sub-annual series (`M13`, `Q05`,
`S03`) are skipped.  Footnote `P` (preliminary) is reported in the result warnings.  BLS has
no search API, so `search` matches a curated list of headline series (CPI-U SA and NSA, core
CPI, unemployment rate, nonfarm payrolls, average hourly earnings, PPI final demand, JOLTS openings,
ECI), each listed on the BLS "most requested series" page for its survey.  BLS revises in place;
the API returns the latest values only.

**bea.**  Only the NIPA dataset.  `T10101/A191RL/Q` is table 1.1.1, SeriesCode `A191RL` (real
GDP growth), quarterly.  The second segment is the table's `LineNumber` (`1`) or its `SeriesCode`;
codes survive comprehensive revisions, line numbers may not.  `search` lists curated headline series and,
when `BEA_API_KEY` is set, NIPA tables from `GetParameterValues` (each as `<table>/1/A`).
Data values with thousands separators are parsed exactly; `---` entries are dropped.  BEA's
limits are 100 requests, 100 MB and 30 errors per minute.  The key travels as `UserID` in the
query string (BEA offers no header) and is kept out of errors, citations and reprs.

**treasury.**  Filters become `filter=<field>:eq:<value>`; they must leave one row per date,
otherwise the fetch fails and names the duplicate date.  `record_date` is the date the figure
describes; for `rates_of_exchange` it is the quarter end and usually equals `effective_date`.
An amendment (a currency that moved 10% or more during the quarter) adds a row with the same
`record_date` and a later `effective_date` (Argentina-Peso: 2023-03-31 and 2023-05-15), so that
currency fails with the default date field; read it with `@effective_date`.  Frequency follows
the dates (month ends: monthly, quarter ends: quarterly, other days: daily).  Values `null` are
dropped.  The DTS reports millions of dollars.

**boe.**  Dates are `02 Jan 2025`; monthly series are dated at month end; blank cells are
dropped.  An unknown code redirects to an HTML error page, reported as an error.  The IADB rejects
`Datefrom` earlier than 1963, so earlier starts are clamped.  The database is meant for
individual queries (one request per two seconds here); reuse terms are on
<https://www.bankofengland.co.uk/legal>.

**snb.**  The CSV is semicolon separated with a header block (`CubeId`, `PublishingDate`).
`PublishingDate` belongs to the whole cube, so it is recorded in the citation notes and not used
as an availability time.  Each code must select one series: a selection that leaves several
fails with the list of combinations.  Item names come from `/api/cube/<cube>/dimensions/en`.

**bcb.**  Dates are `dd/mm/yyyy`; monthly and quarterly values are stamped with the first day of
the period.  Daily series accept 10 years per request, so daily or unknown codes are split into
10-year windows (at most 8 windows; the default start is 2000-01-01 and the result says so).
Rows dated after today (the Selic target series 432 runs ahead) are dropped and counted in the
warnings; the value for the running month of a monthly series is flagged.  An unknown code answers
HTTP 200 with an HTML page, reported as an error.

**banxico.**  Series are fetched one code at a time through
`/series/<id>/datos[/<start>/<end>]` with the `Bmx-Token` header; `N/E` is dropped.  The frequency
is inferred from the dates unless the code is curated.  No token was available to verify the
curated ids or the live response; the fixtures follow the documented shape.

### Keyless US sources: NY Fed, Federal Reserve Board, Philadelphia Fed, Cboe, Treasury yield curve

No key is needed for any of these. Each provider sets `min_interval_s` (minimum seconds between two fetches of the same series, read by the watch loop) and `publication_lag`; every number is sourced in the module or marked as not verified.

#### `nyfed`

Code `<TYPE>[:<field>]`: `SOFR`, `TGCR`, `BGCR`, `EFFR`, `OBFR`, `SOFRAI`; field `rate` (default), `p1`, `p25`, `p75`, `p99`, `volume` (USD billions); `EFFR` also `target_low`, `target_high`; `SOFRAI` has `avg30`, `avg90`, `avg180`, `index`.

```python
from vietquant.macro.providers.nyfed import NyFedProvider
r = NyFedProvider().fetch("SOFR", start="2026-11-01")      # daily, pit="release"
NyFedProvider().fetch("EFFR:p25")
NyFedProvider().fetch("SOFR", vintage=t)                    # points public at or before t
```

Point in time: the NY Fed states SOFR, TGCR and BGCR are published at about 8:00 a.m. ET and EFFR and OBFR at about 9:00 a.m. ET on the next business day, with same-day revisions at about 2:30 p.m. ET; the SOFR averages and index appear on their value date. Because the times are approximate, `available_at` adds one hour (09:00 / 10:00 ET, revised 15:30 ET). The next business day skips weekends, US federal holidays (a Saturday holiday also closes the Friday) and Good Friday; it can be later than the true day, never earlier. Source: https://www.newyorkfed.org/markets/reference-rates/additional-information-about-reference-rates.

Terms (https://www.newyorkfed.org/privacy/termsofuse): use, copying and distribution are licensed, but anyone using or distributing reference-rate data must include the New York Fed notice ("The [NAME OF DATA] is subject to the Terms of Use posted at newyorkfed.org. The New York Fed is not responsible for publication of the [DATA NAME] by [NAME OF PUBLISHER], does not sanction or endorse any particular republication, and has no liability for your use."). SOFR and BGCR use DTCC Solutions LLC data.

#### `fed`

Code `<REL>/<NAME>` or `<REL>/<DATASET>/<NAME>` (the DDP unique identifier), `REL` in `H15`, `H10`, `G17`, `H8`, `Z1`. Examples: `H15/RIFSPFF_N.D` (federal funds effective, daily), `H15/RIFLGFCY10_N.B` (10-year constant maturity), `H10/RXI_N.B.JA` (yen per dollar), `G17/CAPUTL/CAPUTL.B50001.S`, `H8/B1001NCBAM`, `Z1/FL154090005.Q`. Units, scale and seasonal adjustment come from the file header. `search("g17 durable")` ranks a curated list and, when the query names a release, reads that release's preformatted DDP packages to list further series.

How it works: the `series` parameter is the MD5 digest of the unique identifier (it reproduces the hash of the "Treasury Constant Maturities" package). The DDP replies with an empty 200 body to requests it does not like, so one retry is made after 10 s; a single series must not carry `type=package`; the whole series is downloaded and the window applied locally. The Board retired its "Build Your Package" page on 2026-07-16; the `Output.aspx` links still worked on 2026-11-27 but may change.

Terms (https://www.federalreserve.gov/disclaimer.htm): public domain unless otherwise indicated; cite the Board as the source. Latest values only (no vintages): the G.17 annual revision of 2026-11-24 superseded earlier values.

Publication lags: D 11 days (H.10 publishes a week of noon rates at once; the longest wait in its release list since 2007 is 11 days), W 12 (H.8 after Christmas comes on a Monday, 12 days after the week), M 20, Q 85, A 100.

#### `philfed`

Code: `ROUTPUT`, `NOUTPUT`, `RCON`, `P`, `PCONX` (core PCE price index), `CPI`, `RUC` (unemployment rate), `M1`, `M2`, `EMPLOY`. Every non-missing (period, vintage) cell is a point with `pit="vintage"`, `revision` = the vintage label (`"2026Q4"`, `"2026M10"`) and `available_at` = the vintage date: the 15th of the vintage month (quarterly vintages: February, May, August, November; documented as "as close as possible to the 15th of the middle month of each quarter"), end of day New York time. `fetch(code, vintage=t)` returns, for each period, the latest vintage dated at or before `t`.

```python
PhilFedProvider().fetch("ROUTPUT", start="2019-Q4", end="2020-Q2",
                        vintage=datetime(2020, 6, 30, tzinfo=UTC))
```

`EMPLOY` (744 monthly vintages) gives about 390,000 points for the full history; narrow `start`/`end` or pass `vintage=`. The data set was assembled after the fact: `available_at` is when the agencies' data were public. The workbooks are parsed with the shared `Workbook` reader in `macro/providers/_common.py` (stdlib `zipfile` + `xml.etree`; DOCTYPE and entity declarations are refused; the workbook and each decompressed part are size capped). Sources: https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists and the general notes PDFs linked there. No licence is stated on the data pages; cite Croushore and Stark (2001) (not verified against the source).

#### `cboe`

Code `<INDEX>[:<field>]`: `VIX`, `VIX9D`, `VIX1D`, `VIX3M`, `VIX6M`, `VVIX`, `SKEW`, `VXN`, `RVX`, `VXEEM`, `OVX`, `GVZ`; field `close` (default), `open`, `high`, `low` where the file has them.

**Redistribution restriction.** Cboe states that "In order to use any Cboe logo, data, photo/image or other content contained in Cboe websites (collectively "Cboe Content"), you must receive approval in advance from Cboe" (https://www.cboe.com/use-of-content/) and that its content is owned by Cboe (https://www.cboe.com/copyright/). Use the series for internal research and do not republish them. cboe.com did not answer from the development network, so these two statements were read from search excerpts and the full terms are not verified against the source. VietQuant ships no Cboe data.

#### `treasury` daily par yield curve

Code `yield_curve/<tenor>` with tenor `1 Mo`, `1.5 Month`, `2 Mo`, `3 Mo`, `4 Mo`, `6 Mo`, `1 Yr`, `2 Yr`, `3 Yr`, `5 Yr`, `7 Yr`, `10 Yr`, `20 Yr`, `30 Yr` (for example `yield_curve/10 Yr`, concept `gov_bond_10y`). One CSV per year from 1990 (`daily-treasury-rates.csv/<year>/all?type=daily_treasury_yield_curve`); without `start` every year since 1990 is read, so pass `start` for a quick call. Treasury states the par yields derive from quotes "obtained by the Federal Reserve Bank of New York at approximately 3:30 PM each business day" (https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics); the posting time is not stated, so points carry no `available_at` and the provider's `publication_lag` D (2 days) applies.

### Keyless central banks and commodity prices (Canada, Germany, Norway, Sweden, World Bank Pink Sheet)

| Provider | Source | Coverage | Key | Licence / terms |
|---|---|---|---|---|
| `boc` | Bank of Canada Valet API | policy rate, CORRA, Government of Canada yields, daily FX, BCPI, CPI measures | none | Bank of Canada terms: free use with attribution and a note of changes; do not evade request limits ([terms](https://www.bankofcanada.ca/terms/)) |
| `bundesbank` | Deutsche Bundesbank SDMX web service | euro reference and other exchange rates, rates, money, banking, balance of payments | none | ESCB statistics reuse policy: free reuse, source quoted ([terms](https://www.bundesbank.de/en/homepage/user-information/terms-of-use-regarding-the-reuse-of-escb-statistics-621188)) |
| `norges` | Norges Bank open data (SDMX) | NOK exchange rates, policy rate, Nowa, government securities, liquidity | none | NLOD 2.0 (listed on [data.norge.no](https://data.norge.no/nb/datasets/23076ce8-b442-407c-817f-0d4ec3cbe744/api-for-apne-data)); attribute Norges Bank |
| `riksbank` | Sveriges Riksbank SWEA | policy rate, treasury bills, government bond yields, SEK exchange rates | none | free to use and adapt; "Source: Sveriges Riksbank" for unprocessed data; FX is indicative ([FAQ](https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/retrieving-interest-rates-and-exchange-rates-via-api/faq--the-api-for-interest-rates-and-exchange-rates)) |
| `wb_commodities` | World Bank Pink Sheet, monthly | energy, metals, agriculture, fertilizers, gold prices since 1960 | none | CC BY 4.0 ([World Bank dataset terms](https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets)) |

Verified keyless on 2026-11-27 (search and fetch for each).

#### Codes and usage

```bash
vietquant macro search boc "overnight rate"        # V39079 (target for the overnight rate)
vietquant macro fetch boc:FXUSDCAD                 # USD in CAD, daily
vietquant macro fetch boc:BD.CDN.10YR.DQ.YLD       # 10-year Government of Canada yield
vietquant macro fetch bundesbank:BBEX3/D.USD.EUR.BB.AC.000
vietquant macro fetch norges:EXR/B.USD.NOK.SP
vietquant macro fetch norges:IR/B.KPRA.SD.R        # policy rate
vietquant macro fetch riksbank:SEKUSDPMI
vietquant macro fetch riksbank:SECBREPOEFF         # policy rate
vietquant macro fetch wb_commodities:GOLD
vietquant macro fetch wb_commodities:CRUDE_BRENT
```

- **`boc`**: the code is the Valet series name. `search` reads `/lists/series/json` (3.7 MB, once per instance) and guesses the frequency from the code prefix (`A.`, `M.`); `fetch` reads the real frequency and unit from the series detail. `BocProvider().group("FX_RATES_DAILY")` lists the series of a group.
- **`bundesbank`**: the code is `<flow>/<key>`; the Bundesbank site's id `BBEX3.D.USD.EUR.BB.AC.000` becomes `BBEX3/D.USD.EUR.BB.AC.000`. The service wants the bare flow in the URL and a full key (no `*` outside one flow). The SDMX client reads its `;`-delimited SDMX-CSV; `.` values are missing.
- **`norges`**: `<flow>/<key>`, agency `NB`. Currencies quoted per 100 units (`UNIT_MULT` 2) get a unit such as `NOK per 100 HUF` and scale 0.
- **`riksbank`**: the code is the series id. Anonymous callers get 5 calls per minute and 1,000 per day per IP; the client waits 12.5 s between calls and the first fetch costs two calls (series list, then data). Units are inferred from the series group. Earlier values of some currencies were quoted per 100 units before 27 November 2023, so older FX values may not be comparable.
- **`wb_commodities`**: the code is the commodity column (`GOLD`, `CRUDE_BRENT`, `COPPER`, `WHEAT_US_HRW`, `PALM_OIL`; `search` lists all 71). The workbook link carries a release hash, so it is read from the [Commodity Markets page](https://www.worldbank.org/en/research/commodity-markets); the old link in circulation serves stale data. Units come from the sheet's unit row, `…` is dropped, and values are rounded to 12 significant digits (Excel stores binary doubles). Nominal USD only; the sheet's "Updated on" date is in the series notes.

None of these provide vintages: values are dated by the store from first capture or from the provider's `publication_lag`.

#### Polling (`min_interval_s`)

| Provider | `min_interval_s` | Basis |
|---|---|---|
| `boc` | 30 | `Cache-Control: max-age=30` on Valet replies |
| `bundesbank` | 180 | `cache-control: max-age=180` |
| `norges` | 60 | polite floor, no limit stated (not verified against the source) |
| `riksbank` | 120 | 1,000 calls/day anonymous limit (720/day at 120 s) |
| `wb_commodities` | 21600 | file changes monthly (not verified against the source) |

#### Publication lags

All are conservative; see each module for sources. Daily rates and FX: 1 day (BoC posts FX by 16:30 ET, Riksbank fixes at 16:15, ECB-based rates at 14:15 CET); Pink Sheet monthly: 7 days (the November 2026 file, dated 3 November, ends with October).

### National sources: Asia

Five providers for national statistics offices and central banks. Series codes are plain strings
after the provider name (`boj:FM01/STRDCLUCON`). All values are exact `Decimal`; missing cells are
dropped; units and the power-of-ten scale come from each source's own metadata.

| Provider | Source | Key | Coverage | Code format | Verified |
| --- | --- | --- | --- | --- | --- |
| `boj` | Bank of Japan Time-Series Data Search | none | rates, money market, FX, money stock, BOJ accounts, flow of funds, TANKAN, CGPI/SPPI, balance of payments | `<DB>/<SERIES>` e.g. `FM01/STRDCLUCON` | keyless search and fetch, 2026-11-27 |
| `estat_jp` | e-Stat (API 3.0), Japanese official statistics | `ESTAT_APP_ID` | all ministries' tables (CPI, labour force, industrial production, ...) | `<statsDataId>[/<dim>=<code>]...` e.g. `0003427113/cat01=100/area=00000` | not live (no app id); fixture-tested |
| `bok` | Bank of Korea ECOS Open API | `BOK_ECOS_KEY` | monetary, rates, FX, prices, national accounts, BoP | `<STAT>/<A\|S\|Q\|M\|D>/<ITEM1>[/<ITEM2>...]` e.g. `722Y001/M/0101000` | public `sample` key (10 rows), 2026-11-27 |
| `hkma` | HKMA open API | none | HIBOR, HKD forwards, effective FX, monetary base, EF yields, banking balance sheet, interbank liquidity | `<endpoint path>.<field>` e.g. `monthly-statistical-bulletin/er-ir/hkd-fer-endperiod.hkd_fer_spot` | keyless fetch, 2026-11-27 |
| `bnm` | Bank Negara Malaysia OpenAPI | none | OPR decisions, MYR exchange rates, KL USD reference rate, money-market rates | `opr`, `kl-usd-reference-rate`, `exchange-rate/<CCY>/<buying\|selling\|middle>`, `interest-rate/<product>/<tenor>` | blocked from urllib (see below); parser checked on live responses via curl |

#### Usage

```python
from vietquant.macro.provider import get_macro_provider

boj = get_macro_provider("boj")
boj.search("call rate overnight")                       # BOJ metadata API
boj.fetch("FM01/STRDCLUCON", start="2024-01", end="2024-06")

hk = get_macro_provider("hkma")
hk.fetch("monthly-statistical-bulletin/er-ir/hk-interbank-ir-daily.ir_overnight", start="2024-05")

# ECOS needs BOK_ECOS_KEY; e-Stat needs ESTAT_APP_ID (never passed as an argument)
bok = get_macro_provider("bok")
bok.search("722Y001")                                   # items of one table
bok.fetch("901Y009/M/0", start="2023-01")               # CPI, total
```

Bounds are canonical periods (`2024`, `2024-Q2`, `2024-05`, `2024-05-17`); a point is kept when its
period overlaps the range.

#### Provider notes

* **boj**: `<DB>/<SERIES_CODE>` because the API needs the database. `search` scans IR01, FM01,
  FM02, FM08, FM09, MD01, MD02, BS01 unless the query names databases (`BP01 current account`;
  CO, FF, PR01, BP01 metadata is megabytes). Fiscal-year and weekly series are refused: the
  canonical period has no fiscal year, and a fiscal year filed as a calendar year would be dated too
  early. Licence (BOJ notice, section 1): copying allowed with the BOJ credited, but **not for
  commercial purposes**. The API only states a series' last update, so points carry no
  `available_at`.
* **estat_jp**: e-Stat serves tables; one `statsDataId` holds many series. The code pins
  dimensions (`tab`, `cat01`..`cat15`, `area`); a code that leaves several series open is refused
  with the open dimensions and a few of their codes. Calendar year, half-year, quarter and month
  time codes map to canonical periods; fiscal-year codes are dropped with a warning. Licence:
  Government of Japan Standard Terms of Use 2.0 (CC BY 4.0 compatible).
* **bok**: the key is a URL path segment, so it is stripped from every error message and never
  appears in citations or `repr`. `sample` works only for tests (10 rows). `search` lists tables by
  name, or the items of one table when the query is a STAT_CODE (`722Y001`). Tables with several
  item groups need one item code per group.
* **hkma**: no machine-readable catalogue exists, so `search` covers a curated list of ~120 series
  (units copied from the HKMA documentation); any documented `endpoint.field` also works with an
  empty unit. Monthly Statistical Bulletin endpoints trail by weeks (daily series ended
  2026-10-30 when checked on 2026-11-27); the `daily-monetary-statistics` endpoint is current.
* **bnm**: daily series are read one month per request; without `start` only the last 24 months
  are fetched (a warning says so). OPR is a step series: one point per decision date, and
  `fetch(start=...)` also returns the decision still in force at `start`. The API sits
  behind Cloudflare: on 2026-11-27 Python's `urllib` got a managed challenge (HTTP 403) while `curl`
  from the same host got HTTP 200, so the provider may fail from some hosts and says so.

#### Publication lags (used by `macro.store` for `pit="estimated"`)

| Provider | D | M | Q | S | A | Basis |
| --- | --- | --- | --- | --- | --- | --- |
| `boj` | 3 | 45 | 100 | 150 | 200 | D observed (FM01 ended 2026-11-25, updated 2026-11-27); others conservative, not verified against the source |
| `estat_jp` | 3 | 60 | 100 | 150 | 240 | conservative, not verified against the source; each survey has its own calendar |
| `bok` | 1 | 45 | 100 | 150 | 210 | D observed (722Y001 daily ended 2026-11-26); others conservative, not verified against the source |
| `hkma` | 35 | 60 | 100 | - | 200 | D, M observed 2026-11-27 (bulletin endpoints lag weeks); Q, A not verified against the source. Too long for `daily-monetary-statistics`, which is next-day |
| `bnm` | 1 | - | - | - | - | observed `meta.last_updated` stamps on 2026-11-26/27 |

#### Sources checked and not implemented

| Source | Finding (2026-11-27) | Evidence |
| --- | --- | --- |
| MAS Singapore | No usable keyless API. The legacy datastore endpoint serves a maintenance page; the current MAS API portal (108 APIs, "Subscribe") needs a Corppass registration; the only open JSON path found is an undocumented SGS auction listing, not macro series. | `GET eservices.mas.gov.sg/api/action/datastore/search.json?resource_id=95932927-...` returned the MAS failover HTML ("saved from maintenance.mas.gov.sg"); `eservices.mas.gov.sg/apimg-gw/...` answered a SOAP Fault; portal `eservices.mas.gov.sg/apimg-portal/api-catalog`. |
| Bank of Thailand | Key required (BOT API portal registration); no key and no sample responses, so a parser could not be built or checked. | `GET gateway.api.bot.or.th/Stat-ReferenceRate/v2/DAILY_REF_RATE/...` returned HTTP 401 `{"error":"Authorization field missing"}`; docs at `portal.api.bot.or.th`. |
| ASEANstats data portal | No published API. The portal front end uses undocumented JSON endpoints (`/api/indicators`, `/api/indicator/<code>`), but Python TLS verification fails (incomplete certificate chain) while curl succeeds; using it would mean disabling verification. | `request(GET https://data.aseanstats.org/api/indicators)` raised `CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate`; curl returned 117 indicators. |
| ADB Key Indicators Database | Advertises an SDMX v3 API (annual data) at `kidb.adb.org/api`, but the page is rendered client side and no endpoint could be confirmed (guessed paths 404/403). Generic SDMX belongs to the SDMX provider family. | `kidb.adb.org/sdmx/v3/structure/dataflow` 404; `kidb.adb.org/sdmx/data/ADB,EO_NA/...` 403 (nginx). |
| Bangko Sentral ng Pilipinas | No official open API found. | `www.bsp.gov.ph/api` HTTP 404. |
| Bank Indonesia | No documented open API found; the web-service host did not answer. | `www.bi.go.id/biwebservice/wservice.svc`: no HTTP response. |
| China (NBS) | Not duplicated here; covered through DBnomics by another provider. | NBS returned HTTP 403 to a direct probe (per the slice brief). |

### Vietnam: SBV, NSO/GSO and HNX

#### Usage

```python
from vietquant.macro import get_macro_provider

sbv = get_macro_provider("vn_sbv")
sbv.fetch("central_rate_usd").points          # today's central rate, dated by its notice
sbv.fetch("policy_refinancing_rate").points   # step: effective date, known from the decision date
sbv.fetch("interbank_rate_on").points         # last published overnight average, % per annum

gso = get_macro_provider("vn_gso")
gso.fetch("cpi_yoy", start="2025-01", end="2026-10")
gso.fetch("iip_manufacturing_index", start="2026-06")   # restatements arrive as new vintages

hnx = get_macro_provider("vn_hnx")
hnx.fetch("yield_spot_10y", start="2026-11-01", end="2026-11-27")
```

`provider.search("cpi")` lists series; every series title is English and the Vietnamese name is in
`notes`.

#### Point-in-time dating

* **GSO**: each point carries the release page's publication instant (`pit="vintage"`, the page's
  `date_gmt` from the site's REST API), when that instant lies between the period end and 60 days
  after it.  The site was migrated in 2019 and older pages carry migration dates; those are
  ignored.  Otherwise the sourced release calendar gives a `pit="release"` instant
  (`vietquant.macro.vn_calendar.release_instant`), and periods outside the calendar are left for
  the store to estimate (`publication_lag = {"M": 8, "Q": 8}`, six days for the latest scheduled day
  plus a weekend roll).  The IIP workbook repeats every month of the year to date: a month is
  emitted again only when its value changed, with the release month as `revision`.
* **GSO calendar** (`vietquant.macro.vn_calendar`): the dates come from three decisions of the
  Statistics Office, `1367/QĐ-CTK` (calendar 2026), `03/QĐ-CTK` (adjusts January to March 2026 to
  the 6th) and `802/QĐ-CTK` (calendar 2027); see https://www.nso.gov.vn/lich-pho-bien-thong-tin/.
  Covered periods: 2025-12 to 2027-11 (monthly) and 2025-Q4 to 2027-Q3 (quarterly: GDP,
  unemployment).  `release_instant` returns the end of the release day in Indochina Time,
  moved to the next working day when the date is a weekend or an exchange holiday of
  `vietquant.markets.vn_calendar` (the statutory holidays and bridging days; the 2027 calendar
  schedules 3 May and 3 September, both closed).  The real release can precede the calendar
  (the December 2025 CPI appeared on 05/01/2026 for a scheduled 06/01/2026), which makes the
  end-of-day bound conservative.
* **SBV central rate and reference rates**: `available_at` is the end of the notice's issue date
  (`Ngày ban hành`), `pit="vintage"`.  Policy rates: `period` is the effective date, `available_at`
  the end of the decision's date, so a rate that took effect before it was decided is not visible
  earlier.  `fetch(start=...)` also returns the decision still in force at `start`, so a sync from
  2024 keeps the rate set in 2023.  Interbank, OMO and cross rates carry no publication time; the
  store stamps them.
* **HNX**: no publication time is stated; the store stamps the points (`publication_lag = {"D": 1}`,
  conservative, not verified against the source).

#### Units

* CPI, gold and USD price indices: `*_index` is the index with base year = 100 (the base year is in
  `revision`, e.g. `base-2024`); `*_mom`, `*_yoy`, `*_ytd`, `*_avg_yoy` are percentage changes
  against the previous month, the same month of the previous year, December of the previous year and
  the same year-to-date period of the previous year.  The workbook gives them as an index with the
  comparison period = 100; the provider stores `value - 100`.  Core inflation is published in percent.
* IIP: `*_index` is the index with the monthly average of the base year = 100 (the base year
  is not stated in recent files; rebasing breaks level comparisons, use `*_yoy`).
* SBV: VND per currency unit; rates in percent per annum; turnover and OMO volumes in VND with
  `scale=9` (the pages quote billions of VND).
* HNX: percent per annum.

#### What is fragile

* `vn_sbv` and `vn_hnx` read HTML; `vn_gso` reads Excel workbooks whose layout varies from month
  to month (quarter-end releases add columns, December and January differ, one August 2026 file
  mislabels a month).  Parsers identify columns by their header text and raise `AdapterError` on any
  header they do not recognise; GSO releases that fail are skipped with a warning, and a fetch where
  none parses raises.
* The SBV site sits behind a firewall that refuses some clients and bursts (HTTP 403 or a
  "Request Rejected" page).  The provider sends a `Mozilla/5.0 (compatible; vietquant; ...)`
  User-Agent, at most one request every five seconds, and keeps a page for 60 seconds.  If it
  answers 403, wait a minute.
* `hnx.vn` does not send its intermediate certificate, so Python cannot build the chain.  The
  provider embeds that public certificate (`_INTERMEDIATE_PEM` in `vn_bonds.py`: GlobalSign GCC R3 EV
  TLS CA 2025, issuer GlobalSign Root CA - R3, obtained from GlobalSign's repository
  http://secure.globalsign.com/cacert/gsgccr3evtlsca2025.crt, SHA-256
  `1B:29:28:02:1A:4B:89:CF:0F:57:2A:24:36:E9:14:E2:54:12:AD:58:ED:EE:22:1E:6C:7C:3C:54:37:17:9A:26`,
  notAfter 2027-07-16) and passes it as `extra_ca_pem=` on every request; verification is never
  switched off and no environment variable is needed.  The provider warns during the last 60 days
  before notAfter and raises a clear `AdapterError` after it: replace the constant from the URL above.
* GSO series start where the live scan found parsable workbooks (CPI 2024-02, IIP 2025-09);
  older releases were not tried.

#### What is not covered

* SBV history: the pages show the latest publication; history accumulates from your fetches.  Deposit
  rate caps, the overnight interbank electronic payment rate, historical central rates and the
  weekly PDF market reviews are not read (`data.sbv.gov.vn` is a JavaScript application whose API
  could not be reached; `dttktt.sbv.gov.vn` timed out; the chart page `/bieu-do-ty-gia-trung-tam` was
  refused by the firewall).  **CSV path**: export the series you hold (for example the SBV central
  rate history) to `period,value`, build a `FetchResult` with a `SeriesMeta` of your own provider
  name and `MacroPoint`s (leave `available_at` empty so the store dates them), and call
  `MacroStore.ingest`.
* GSO: GDP, retail sales, trade, FDI and the other releases are not parsed (there is no PX-Web
  API: `nso.gov.vn` has no `/api/v1`).  Their release dates are in the calendar module, so a CSV
  import can still use `release_instant("gdp", "2026-Q3")` to date its points
  (`pit="release"`).
* Vietnam Customs (`customs.gov.vn`): not implemented.  The portal is a JavaScript application
  (`/scripts/main.js`, pages by `index.jsp?pageId=`) whose trade statistics are published as news
  articles and attached documents; no JSON, CSV or table endpoint was found (checked
  2026-11-27, `robots.txt` allows all).  The monthly GSO trade release is the structured
  alternative; use the CSV path above for customs figures.
* VBMA (`vbma.org.vn`): its data pages are a login-gated calculator and its `robots.txt` carries
  content signals, so it is not read.
* HNX: only the yield curve; auction results and trading boards are not covered.

#### Access terms

* SBV: `https://www.sbv.gov.vn/robots.txt` allows all agents; no licence is stated on the pages
  read; credit "Ngân hàng Nhà nước Việt Nam".
* NSO: `robots.txt` blocks only named bulk downloaders and `/wp-admin/`; the site footer asks to cite
  "Cục Thống kê (www.gso.gov.vn)".  The provider makes about two requests per second at most.
* HNX: `https://hnx.vn/robots.txt` answers 404 (no rules published); no terms of use were read
  (not verified against the source).

## Company filings (micro data), point in time

Three keyless-or-keyed connectors read company financial statements from official filing systems.
Each point carries `available_at` (when the filing became known) and `revision` (the accession or
document id), so amendments and restatements are later revisions of the same period and joins
never see a value before its filing.

| Provider | Source | Key | `available_at` | Verified |
|---|---|---|---|---|
| `sec` | SEC EDGAR XBRL (`data.sec.gov`): company concepts, frames, submissions | `SEC_USER_AGENT` **required**, `"Name email@domain"` (validated; SEC blocks undeclared clients; max 10 req/s, throttle shared per process) | accession `acceptanceDateTime` (exact UTC instant); fallback filed date 23:59:59 ET, counted in a warning | keyless search, fetch, frames and acceptance instants, 2026-11-27, before the User-Agent became mandatory; HTTP 403/429 block pages map to a short error (fixture-tested only, no further live call made) |
| `edinet` | Japan FSA EDINET API v2 (annual reports, CSV-converted XBRL) | `EDINET_API_KEY` (required) | `submitDateTime`, read as JST | not live-checked (no key); fixture-tested only |
| `esef` | ESEF annual reports via `filings.xbrl.org` (XBRL International, a third-party index, not an official OAM) | none | `published`, else the index's `date_added` (read as UTC) | keyless search and fetch of one EU company, 2026-11-27 |

### Codes

- `sec`: `<CIK10|ticker>/<taxonomy>/<concept>/<unit>[/<A|S|Q>]`, e.g.
  `AAPL/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax/USD`. Per-share units use the
  SEC URL form `USD-per-shares`. The meta code holds the resolved CIK.
- `edinet`: `<edinetCode|securities code>/<NetSales|OperatingIncome|NetIncome|TotalAssets|Equity>`,
  e.g. `7203/NetSales`. EDINET has no listing endpoint: `fetch` scans the submission days of
  `[start, end]` (default the last 400 days), one request per day.
- `esef`: `<LEI>/<Revenue|ProfitLoss|Assets|Equity>`; only dimensionless facts of the IFRS taxonomy.

### Periods

Fiscal calendars do not match calendar quarters (Apple's year ends in late September), so filing
points use the **day period of the fact's end date** (`2023-09-30`); the meta frequency states the
span (`A` about 12 months, `S` 6, `Q` 3; balance-sheet instants are `Q`). SEC facts of other spans
(nine-month year-to-date figures) are dropped and counted in a warning. Nothing is relabelled.

### Fundamentals bridge

```python
from vietquant.macro.filings import collect_fundamentals, write_fundamentals_csv
from vietquant.macro.providers.sec import SecEdgar

store, results, notes = collect_fundamentals(
    SecEdgar(), ["AAPL", "MSFT"], ["revenue", "net_income", "total_assets"]
)
store.asof("AAPL", "revenue", at)       # latest period announced by `at`
write_fundamentals_csv(store, "fundamentals.csv")  # loads with load_fundamentals_csv
```

Canonical fields: `revenue`, `operating_income`, `net_income`, `total_assets`, `equity` (SEC tags are
tried in priority order; IFRS and EDINET names map to the same fields). Values stay in the filing's
currency (`meta.unit`); nothing is converted.

### CLI

```
vietquant filings sec-facts AAPL --concept revenue [--unit USD] [--duration A|S|Q] [--csv]
vietquant filings sec-frame Assets USD CY2023Q4I [--limit 20] [--csv]
vietquant filings edinet 7203 --item NetSales --start 2025-06-01 --end 2025-07-15
vietquant filings esef 549300CSLHPO6Y1AZN37 --concept Revenue [--list]
vietquant filings to-fundamentals sec AAPL MSFT --field revenue net_income --out fundamentals.csv
```

### Limits

- `sec` frames carry the accession but no acceptance instant, so frame rows have no `available_at`.
- `edinet` covers annual securities reports (types 120/130) only; element ids are from the EDINET
  taxonomy guide and not checked against a live key.
- `esef` coverage is whatever `filings.xbrl.org` indexed; `date_added` can be years after publication.
- Fixtures under `tests/fixtures/macro/filings/` have real shapes with made-up values; live checks
  run with `VIETQUANT_LIVE_MACRO=1`.

## Bring your own data

`vietquant macro import data.csv --series user-sbv:DEPOSIT --title "Deposit rate" --frequency M --unit percent` ingests a CSV for sources with no API (SBV history, customs releases, bank deposit rates, exports you are licensed to hold). Required columns are `period` (canonical; a day only for D/W series) and `value` (a plain decimal). Optional columns are `available_at` (ISO 8601 with a timezone; those rows are stored as `release`, dated by you, which VietQuant cannot verify) and `revision`. Rows without `available_at` are dated by the store (`estimated` or `captured`). `--calendar cpi|gdp|…` fills `available_at` from the sourced Vietnam statistics release calendar. The provider part of `--series` must not be a registered provider (use a `user-` prefix). Files are capped at 50 MB and 1,000,000 rows. The citation records only the file's base name and its SHA-256. In Python: `vietquant.macro.importer.read_csv(...)` returns a `FetchResult` for `MacroStore.ingest`.

## Near-real-time polling: `macro watch` and Vietcombank quotes

Latest-only sources keep no history: the SBV pages (`vn_sbv`) show today's central rate, reference rates and policy rates, and the Vietcombank feed (`vcb`) shows the current quote. Polling them into the point-in-time store builds the history yourself: every first-seen value is stored with its instant.

### `vcb`: Vietcombank exchange rates

Keyless XML feed `https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx`. Series `<CCY>/buy_cash`, `<CCY>/buy_transfer`, `<CCY>/sell` (VND per unit of currency), for example `vcb:USD/sell`, `vcb:EUR/buy_transfer`. Daily frequency, period is the quote's local (ICT) date.

- **Commercial bank quotes, not the SBV central rate.** For the central rate use `vn_sbv:central_rate_usd`.
- **Dating.** The feed's `<DateTime>` is the bank's own quote time (it stayed constant across fetches minutes apart), so each point is `pit="vintage"` with `available_at` = that instant (ICT converted to UTC) and `revision` = the instant as ISO text. A fetch of an unchanged quote is a no-op (same instant, same value). A newer quote instant adds a row even when the value is unchanged, so the store holds each re-publication.
- **Rate limit.** The feed states "Only one request every 5 minutes". The provider sets `min_interval_s = 300`, and a process-wide throttle serves any call within 300 s from the previous response, so many currencies or several provider objects cost one request.
- **Licence.** None stated; the body says "For reference only". Do not redistribute the data.
- Verified against the live feed 2026-11-27 (20 currencies; `Buy="-"` means banknotes are not bought and the series has no point).

### `macro watch`

```
vietquant macro watch SERIES_ID... | --basket FILE [--every 5m] [--iterations N] [--once] [--seed N] [--store DB]
```

- Each series is fetched no more often than `max(--every, provider.min_interval_s)`; with neither, every 5 minutes. `--every` takes `30s`, `5m`, `1h`.
- After each fetch the next one is due one interval later plus seeded jitter (up to 10 % of the interval, never shortening it).
- A provider error prints to stderr and backs off exponentially (interval × 2^failures, capped at 1 h), resetting on the next success.
- One line per fetch (points, new periods, revisions, unchanged, rows inserted by kind), then a summary per series on exit. Ctrl-C stops gracefully and prints the summary.
- `--iterations N` fetches each series N times, `--once` fetches each once with no sleep and no retry (for cron). Exit status 1 when a series never succeeded.
- A basket is a JSON list of series ids (as for `sync`); `start`/`end` objects are refused because a watch takes the latest publication.
- It writes nothing but the store (`--store`, `$VIETQUANT_MACRO`, or `~/.vietquant/macro.sqlite`).

```
vietquant macro watch vcb:USD/sell vn_sbv:central_rate_usd --once --store ~/.vietquant/macro.sqlite
```

Python: `vietquant.macro.watch.watch(store, ids, every=300, iterations=None, once=False, clock=..., sleep=..., now=..., on_event=..., stop=threading.Event(), seed=...)` is deterministic with a fake clock and sleep.

### Running it on a schedule

`--once` suits cron or launchd, which also survive reboots. Quote times are 24 h UTC in the log lines.

crontab (every 5 minutes; use the absolute path of your `vietquant`):

```
*/5 * * * * /Users/you/.venv/bin/vietquant macro watch vcb:USD/sell vcb:USD/buy_cash vcb:USD/buy_transfer --once >> $HOME/.vietquant/watch.log 2>&1
7 * * * * /Users/you/.venv/bin/vietquant macro watch vn_sbv:central_rate_usd vn_sbv:policy_refinancing_rate vn_sbv:interbank_rate_on --once >> $HOME/.vietquant/watch.log 2>&1
```

SBV rates change once a day, so hourly is plenty there; `vn_sbv` is polite-limited to 5 s between requests by the provider itself.

launchd, `~/Library/LaunchAgents/com.vietquant.watch.plist` (`launchctl load ~/Library/LaunchAgents/com.vietquant.watch.plist`):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.vietquant.watch</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/you/.venv/bin/vietquant</string>
    <string>macro</string><string>watch</string>
    <string>vcb:USD/sell</string><string>vn_sbv:central_rate_usd</string>
    <string>--once</string>
  </array>
  <key>StartInterval</key><integer>300</integer>
  <key>StandardOutPath</key><string>/Users/you/.vietquant/watch.log</string>
  <key>StandardErrorPath</key><string>/Users/you/.vietquant/watch.log</string>
</dict>
</plist>
```

Or run it in the foreground (a terminal, tmux, or launchd with `KeepAlive`) without `--once`; the loop sleeps between fetches and keeps the throttles. Do not run two watchers against one store with the same series at once.

The history is real only from the first run onward: rows are `captured` (SBV pages without a stated instant) or `vintage` (`vcb`, dated by the bank), so a backtest with `--strict` sees exactly what a watcher running then would have seen.

## Concepts, source chains, world panels and baskets

A **concept** is a country-level quantity with one unit convention (`cpi_yoy` is percent, `fx_usd` is
local currency units per US dollar, `gdp_nominal_usd` is whole US dollars). `vietquant.macro.concepts`
maps each concept to an ordered **chain** of series per country, fetches the first one that works
(`sync`) and reads one row per country back (`world_panel`).

```
vietquant macro concepts                       # 34 concepts and the named baskets
vietquant macro concepts --area VNM            # the candidate chain for one country
vietquant macro sync-concepts --basket asean --concepts cpi_yoy,policy_rate,fx_usd,gdp_real_growth --store m.sqlite
vietquant macro world cpi_yoy --areas ASEAN,G20 --as-of 2026-06-01 --strict --csv world.csv
```

```python
from vietquant.macro import concepts
from vietquant.macro.store import MacroStore

with MacroStore("m.sqlite") as store:
    report = concepts.sync(store, ["cpi_yoy"], ["ASEAN"], start="2020")   # SyncReport.rows
    table = concepts.world_panel(store, "cpi_yoy", ["ASEAN", "JPN"], as_of=None)
    table.missing        # ISO3 codes without data
```

### Vocabulary

| category | concepts |
|---|---|
| growth | `gdp_real_growth` (year on year), `gdp_nominal_usd`, `gdp_per_capita_usd`, `industrial_production_yoy`, `retail_sales_yoy` |
| prices | `cpi_yoy`, `cpi_index`, `core_cpi_yoy`, `core_cpi_index`, `ppi_yoy`, `ppi_index` |
| labour | `unemployment_rate` |
| rates | `policy_rate`, `overnight_rate`, `interbank_3m`, `gov_bond_10y`, `lending_rate` |
| money | `m2_growth`, `private_credit_gdp` |
| external | `fx_usd`, `fx_reer`, `reserves_usd`, `current_account_gdp`, `exports_usd`, `imports_usd`, `fdi_inflows_usd` |
| fiscal | `gov_debt_gdp`, `fiscal_balance_gdp` |
| population | `population`, `population_growth` |

No `pmi_manufacturing`: PMIs are S&P Global licensed and there is no official free source.
`SeriesMeta.concept` of every curated provider series is one of these ids or empty (a series that does
not match a concept's unit convention, such as the BEA annualised quarterly GDP growth or SNB CHF per
euro, is left empty).

### Candidates and transforms

`candidates(concept, "VNM")` returns `"provider:code"` ids, best first. A candidate may end in
`|transform`: `yoy` (percent change on the same period a year earlier), `pop`, `diff`, `inv`
(reciprocal: USD per GBP becomes GBP per USD) or `sub100` (value minus 100, for "previous year = 100"
statistics such as the NBS). `world_panel` computes transforms point in time with the same code as
`panel.align`: only revisions visible at `as_of` count, comparison period included; `available_at` is
the later of the two instants. `sync` fetches `yoy` candidates from a year before `start` (29 February
becomes 28 February). Stored values are multiplied by `10**scale` before use, so USD levels are always
whole dollars.

Euro-area series (ECB policy rate, Euribor, EUR per USD, M3) serve an area only while it is in the
euro area: `candidates(concept, area, on)` tests membership on `on` (default today), `world_panel` on the
day of `as_of` (today for the latest view) and `sync` on its `on`. Bulgaria (euro from 2026-01-01) gets
its lev series for mid-2025, not the euro rate.

US 12-month changes (`cpi_yoy`, `core_cpi_yoy`, `ppi_yoy`) come from the not seasonally adjusted
indexes, as BLS publishes them: `bls:CUUR0000SA0`, `CUUR0000SA0L1E`, `WPUFD4` (FRED `CPIAUCNS`,
`CPILFENS`, `PPIFID` with a key). The seasonally adjusted indexes differ by up to 0.08 point (August
2024: 2.61 against the published 2.5) and are revised every February. The `*_index` concepts keep the
seasonally adjusted series.

Chain order: national sources (keyless first: SBV/GSO/HNX for Vietnam; BLS for the US; BoE, SNB, BCB,
BoJ, HKMA, BNM, NBS via DBnomics), euro-area series (ECB) and Eurostat for EU members, national
sources that need a key (FRED, BEA, Banxico, BOK; skipped with the env var named when it is absent),
then global templates: IMF (CPI, PPI, FX, quarterly GDP), BIS (policy rates, credit, REER), OECD key
indicators for members, ILO, World Bank WDI. `sync` takes the first candidate that works. `world_panel`
and `world --prefer` choose among the candidates present in the store: `fresh` (default) picks the one
whose latest visible `period_end` is most recent, ties going to chain order; `chain` takes the first
in chain order. The `frequency` column shows whether a row is monthly or annual (a fresh annual value can
beat a stale monthly one). A step policy rate shows the date of its last change.

Coverage limits seen on 2026-11-27: BIS has no Vietnam, Singapore, Brunei, Cambodia, Laos, Myanmar or
Timor-Leste policy rate, so those rely on the SBV or are missing. `bnm:kl-usd-reference-rate` is refused by
Cloudflare from Python's urllib (the IMF monthly rate follows it in the chain). IMF levels (`IRFCL`,
`IMTS`, `QNEA` in currency) carry a `SCALE` attribute that does not match their values, so only ratios,
rates, indices and growth rates are taken from the IMF; USD levels come from the World Bank and OECD.
Estat Japan is not in the chains (no app id to verify a code).

### Baskets

`vietnam`, `asean` (members on the sync date; Timor-Leste from 2025-10-26), `east-asia`
(CHN, JPN, KOR, TWN, HKG, MNG), `us`, `europe` (euro area, GBR, CHE, NOR, SWE, DNK, ISL), `americas`,
`g20`, `world-core` (G20 + ASEAN, five headline concepts). `sync-concepts --basket NAME` accepts
`--concepts` and `--areas` to override either list.

### Sync and world panel contract

`sync(store, concept_ids, areas, *, start=None, on=None, progress=None)` returns
`SyncReport.rows = (concept, area, series_id | None, status, message)`; status is `ok`, `failed` (every
candidate failed; the message lists each error) or `skipped` (every candidate needs a missing key, or none
exist). Provider errors are caught per pair; a series fetched earlier in the run is not fetched twice
(euro-area series serve all members).
`world_panel(store, concept, areas, *, as_of=None, strict=False, on=None)` returns a table with columns
`area, name, series_id, period, period_end, value, unit, frequency, available_at, pit` and `table.missing`; keyword `prefer="fresh"|"chain"`; `areas`
mixes ISO3 codes and group names resolved on `on`. `as_of=None` is the look-ahead latest view.

### Keyless first (wave F)

No chain needs a key before a keyless candidate: key-needing sources (FRED, BEA, Banxico, BOK) are
always the **last** candidates and a test enforces it (first candidate keyless whenever any keyless one
exists, every keyed candidate after every keyless one). Added keyless sources:

| area | concept | source |
|---|---|---|
| USA | `policy_rate` | `nyfed:EFFR:target_high`: the **upper bound** of the FOMC target range (the target is a range; the BIS series is the next fallback) |
| USA | `overnight_rate` | `nyfed:EFFR` |
| USA | `gov_bond_10y` | `fed:H15/RIFLGFCY10_N.B`, then `treasury:yield_curve/10 Yr`, then Riksbank `USGVB10Y` |
| USA | `vix` | `cboe:VIX` (Cboe content is for internal research only; do not republish) |
| USA | `gdp_real_growth` | IMF `QNEA` level with `\|yoy`; BEA A191RL (annualised quarter on quarter) is **not** used |
| CAN | policy, overnight, 10y, `fx_usd` | `boc` V39079, AVG.INTWO, BD.CDN.10YR.DQ.YLD, FXUSDCAD |
| NOR | policy, 10y, `fx_usd` | `norges` |
| SWE | policy, 10y, `fx_usd` | `riksbank` SECBREPOEFF, SEGVB10YC, SEKUSDPMI |
| DEU | `gov_bond_10y` | `bundesbank` listed federal securities 10y, then Riksbank DEGVB10Y; FRA, NLD, FIN, DNK, GBR, JPN, NOR also fall back to Riksbank `<CC>GVB10Y` |
| JPN | `cpi_index`, `cpi_yoy` | `dbnomics:STATJP/CPIm/001` (one month fresher than the IMF) |
| JPN, CAN, KOR, CHN, IND, MEX, BRA, THA, SGP, TWN, CHE, MYS, ZAF | `fx_usd` | `fed:H10/RXI_N.B.<code>` daily noon rates (about a week behind) |
| VNM | `fx_usd_market` | `vcb:USD/sell`, a commercial bank quote (the SBV central rate stays `fx_usd`) |
| WLD | `gold_usd`, `brent_usd` | `wb_commodities` GOLD, CRUDE_BRENT (area `WLD`; basket `commodities`) |

Mexico uses the BIS policy rate and IMF CPI; Korea uses BIS, OECD and IMF (the BOK key is optional).
INEGI is not wired: the DBnomics provider raises on its series. With no keys in the environment the
`world-core` sync gave `cpi_yoy` 29 of 29 areas, `policy_rate` 23 of 29 and `gov_bond_10y` 16 of 29.

## Regions

`vietquant.macro.regions`: the World Bank country list (fetched 2026-11-27; 217 economies plus Taiwan, 79 aggregates) with region and income group. Those labels are today's classification, so they are look-ahead for past dates. `members(group, on)` gives dated membership for `ASEAN` (Timor-Leste from 2025-10-26), `ASEAN+3`, `EU` (UK out after 2020-01-31), `EA` (Bulgaria from 2026-01-01; `EA20` is the 20-member euro area), `G7`, `G20` (`include_blocs=True` adds EU and the African Union from 2023-09-09), `BRICS` (Saudi Arabia is flagged as disputed, see `disputed()`), `OECD`, `APEC`, `CPTPP`, `RCEP`, and the World Bank regions and income groups. Days that could not be verified are marked as such in the source. `resolve(codes_or_groups, on)` expands groups to ISO3 codes.

## Panels and alignment

`panel(store, series_ids, as_of=None, ...)` builds a long table (`series_id, area, concept, period, period_end, value, available_at, pit`); `as_of=None` is the look-ahead latest view. `align(store, series_id, instants, transform=)` returns, for each decision instant, the value of the latest visible period; transforms `level`, `yoy`, `pop`, `diff` use only rows visible at that instant, so later revisions never leak backwards. For a daily series `yoy` compares with the same day a year earlier or, when that day has no value (a weekend or a holiday), with the last value up to seven days before it; weekly series compare with 52 weeks (364 days) earlier, monthly, quarterly and half-yearly ones with the same period a year earlier. For filings with fiscal day periods under an `A`/`S`/`Q`/`M` meta, the comparison period is the stored period ending nearest 12 (`yoy`) or one frequency step of months earlier, within 15 days. `aligned_table(store, specs, instants)` adds a `coverage` summary with the share of values that relied on `estimated` rows.

## The `macro` command

```
vietquant macro providers [--json]
vietquant macro search PROVIDER QUERY [--limit N] [--json]
vietquant macro fetch SERIES_ID... [--start P] [--end P] [--store PATH]
vietquant macro sync BASKET.json [--store PATH]
vietquant macro show SERIES_ID [--as-of ISO] [--strict] [--store PATH]
vietquant macro revisions SERIES_ID PERIOD [--store PATH]
vietquant macro panel SERIES_ID... [--as-of ISO] [--strict] [--csv OUT] [--store PATH]
vietquant macro regions [GROUP] [--on DATE] [--json]
vietquant macro import CSV --series PROVIDER:CODE --title T --frequency F [--unit --area --concept --scale --source-url --license --calendar INDICATOR] [--store PATH]
vietquant macro concepts [--area ISO3] [--json]
vietquant macro world CONCEPT --areas A,B [--as-of ISO] [--strict] [--on DATE] [--prefer fresh|chain] [--csv OUT]
vietquant macro sync-concepts --basket NAME | --concepts C,... --areas A,... [--start P] [--on DATE] [--json]
```

The store is `--store`, else `$VIETQUANT_MACRO`, else `~/.vietquant/macro.sqlite`. A bare `--as-of` date means 00:00 UTC. `sync` takes a JSON list of series ids or `{"series", "start", "end"}` objects, continues past a failing series and exits 1 if any failed.

## Macro data in backtests

A backtest can read the point-in-time store (see "Point-in-time store" above) at every bar, without look-ahead.

```json
{
  "data": {"csv": "bars.csv"},
  "strategy": {
    "name": "macro_filter",
    "params": {
      "inner": {"name": "sma_crossover", "params": {"fast": 20, "slow": 50}},
      "condition": {"name": "vn_cpi_yoy", "op": "<", "value": 4.5},
      "when_off": "flat"
    }
  },
  "macro": {
    "store": "macro.sqlite",
    "series": [{"name": "vn_cpi_yoy", "series": "vn_gso:CPI", "transform": "yoy"}],
    "strict": false
  },
  "analysis": {
    "risk_free": {"series": "fred:DTB3", "store": "macro.sqlite", "unit": "percent_pa"},
    "report_currency": {"currency": "USD", "series": "fred:DEXVNUS", "quote": "VND per USD", "store": "macro.sqlite"}
  }
}
```

(Series ids are illustrative; use the ids your store holds.)

### `Context.macro` and `MacroFeed`

- `BacktestConfig.macro` takes any object with `value(name, ts_ns) -> float | None` and `names()`. The engine never imports the macro package. `Context.macro(name)` asks it at `ctx.ts_ns`, the bar close, the same instant `members()` uses for the universe. Unknown name: `KeyError` listing the names. No feed: `RuntimeError`.
- `vietquant.macro.backtest.MacroFeed(store, specs, *, strict=False)` is the store-backed feed: `specs` are `{name, series, transform, strict}`; values come from `macro.panel.align`, so a revision published after a bar is invisible at that bar. `strict=True` (per feed or per spec) ignores `estimated` rows. `coverage()` counts, per name, the lookups that found nothing (`missing`) and the ones served by `estimated` rows. The lab puts it in `summary["macro_coverage"]` and warns when any estimated row was used: those dates are guesses from a publication lag.
- `aligned_floats(store, series, instants, ...)` returns `(value, pit)` per instant for your own code.

### `macro_filter`

Wraps an inner strategy like `RegimeGatedStrategy` does. The condition is `{"name", "op", "value", "lookback_periods"}` with `op` one of `<`, `<=`, `>`, `>=` (compare the value public at the bar close with `value`) or `rising` / `falling` (compare it with the value `lookback_periods` bars earlier; bars, not macro periods). Missing data counts as "off". `when_off="flat"` closes the inner positions and blocks new ones; `"hold"` keeps positions and freezes the inner strategy until the condition holds again. Orders go out at the close and fill on the next bar. The strategy records `transitions` (`(ts_ns, "on"|"off")`) and `regime_at(ts_ns)`.

### Risk-free series and report currency

- `analysis.risk_free` accepts a number (annual rate, fraction) or a series. With a series, Sharpe and Sortino use `risk_free[k] = rate visible at the start of period k / periods_per_year`, via `analytics.sharpe_ratio_series` / `sortino_ratio_series` (a flat series reproduces the constant result exactly). `unit` is `percent_pa` (default) or `fraction_pa`.
- `analysis.report_currency` adds `summary["report_currency"]` and `payload["report_currency"]`: equity (and its returns) divided by the FX rate public at each bar, `fx_contribution` (return in the report currency minus return in the base currency) and `fx_effect` (the FX move over the window). It is presentation only: fills, fees and cash stay in the account currency, which must be the quote's other currency.

## Growth / inflation quadrants

`vietquant.macro.regime.macro_quadrants(store, instants, growth={"series": ...}, inflation={"series": ...}, method="median"|"change", window=12)` labels each instant `goldilocks` (growth up, inflation down), `reflation` (both up), `stagflation` (growth down, inflation up) or `deflation` (both down), by comparing each series with its trailing median or with its value `window` instants earlier. Pass one instant per observation period (month ends for monthly data). Values come from `align`, so every label uses only what was public at its instant. The names are this module's own for the four cells of Hedgeye's GIP "Quads" (Quad 1 growth accelerating / inflation slowing = goldilocks, Quad 2 both accelerating = reflation, Quad 3 growth slowing / inflation accelerating = stagflation, Quad 4 both slowing = deflation; source: <https://app.hedgeye.com/insights/81549-risk-report-a-quad-4-investing-playbook>, read 2026-11-27). They are **not** the Merrill Lynch Investment Clock's labels (Greetham and Hartnett, 2004): there "reflation" means growth down and inflation down, which is this module's `deflation`, and growth up / inflation up is called "overheat". Hedgeye measures the rate of change; `method="change"` is the closest match, `method="median"` compares a level with its trailing median (closer to the Clock's "against trend"). The Clock's phases were checked against a secondary summary only (see the module docstring). The result gives `labels_for(ts_ns)` (labels for engine timestamps, the shape `vietquant.regimes.regime_performance` accepts) and `performance(returns, stamps_ns)` which calls it:

```python
q = macro_quadrants(store, month_ends, growth={"series": "oecd:CLI"}, inflation={"series": "vn_gso:CPI", "transform": "yoy"},
                    method="change", window=3)
table = q.performance(run.result.returns(), list(run.result.timestamps))
```

## World data in the app

`vietquant app` has a **World data** page (Workspace section of the side bar) over the same point-in-time store as `vietquant macro`. It finds series at a provider, fetches them into the store, charts them as they were known on a date, and ranks countries for a concept.

### Getting started

1. Start the app: `vietquant app --workspace DIR`. The macro store is, in order of preference, `$VIETQUANT_MACRO` (the file `vietquant macro` uses too), then `vietquant-macro.sqlite` inside the workspace. The path is shown at the top of the page. The page never creates the file until you press Fetch.
2. **Find a series.** Pick a provider, type a keyword such as `GDP` or `inflation`, press Search. A provider that needs a key says which environment variable to set (`FRED_API_KEY`, for example); set it in the shell that starts the app and restart. Key values are never sent to the page, written to the store or shown in an error.
3. Press **Fetch** on a result. It runs as a background job with a progress bar; a series that fails (a network error, a missing key, a bad code) is listed with the provider's message and the others continue. Only one fetch job runs at a time.
4. **Series.** Choose a stored series. The chart shows the latest visible value of each period.
   - **As of** takes a date (00:00 UTC) and shows only what was public then; leave it empty for the latest values, which can include revisions that were not public at earlier dates (the page says so).
   - **First release vs latest** adds a dashed line with the first value ever stored for each period, so revisions are visible.
   - Each point carries how its date was set: **Vintage** (the provider states it, filled circle), **Release** (a sourced calendar, square), **Captured** (first seen by one of our fetches, diamond) or **Estimated** (period end plus a typical publication lag, hollow circle). The legend counts them. **Ignore estimated dates** hides estimated rows, the strict test.
   - Click a point, or use the arrow keys and Enter on the chart, to list every stored revision of that period. *Values as a table* and *Fetch log* (what was fetched, when, content hash) sit below.
   - **Export CSV** writes the current view (with exact decimal text), or all revisions when the first-release view is on.
5. **Regions.** Choose a concept, a region (ASEAN, EU, G20, Asia, Americas, World or a custom list of ISO3 codes and group names) and optionally an as-of date. The table lists one row per country: the latest value visible then, its period, when it became known, how it was dated and the source series; click a column to sort. A bar chart ranks the values and colours each bar by date kind. The summary line gives the number of countries, the share with estimated dates and the oldest period; countries without data are named. **Fetch this region** fetches the first working source for each country in the background (up to 60 countries per request); **Export CSV** writes the table. Groups are expanded on the as-of date, so ASEAN in 2020 has no Timor-Leste. Asia, Americas and World use today's World Bank regions, which are look-ahead for past dates.

Concept panels need `vietquant.macro.concepts`; without it the page says so and the Series section still works.

### JSON API (loopback only)

Every route lives under `/api/world/`; `POST` routes need the same `X-VietQuant: 1` and `application/json` headers as the rest of the app. Provider search is a `POST` because it spends network and key quota.

| Route | Purpose |
|---|---|
| `GET status` | store path, number of series, concepts available |
| `GET providers` | `list_macro_providers` with `key_present` flags (never values) |
| `POST search` | `{provider, query, limit <= 200}` |
| `GET series` | stored series, filters `provider area concept query` |
| `GET series/view` | `id`, `as_of`, `strict`, `limit`: meta, as-of rows, first-release rows, PIT counts |
| `GET series/revisions` | `id`, `period` |
| `GET series/fetches` | the fetch log |
| `GET series/export` | CSV, `revisions=1` for every revision |
| `GET concepts`, `GET regions` | concepts and the region presets with member counts on `on` |
| `GET panel`, `GET panel/export` | `concept`, `areas` (comma separated ISO3 or groups), `as_of`, `strict` |
| `POST fetch` | `{series: ["provider:code", ...], start, end}`, up to 20 series; returns a job |
| `POST sync` | `{concept, areas, start, as_of}`; returns a job |
| `GET job` | `id`: status, progress, one row per series with its message |

## Terms and licences

VietQuant downloads data on your behalf; each source's terms apply to what you fetch, keep and publish. Points to note, from the providers' own pages (details in each module):

- **IMF:** attribution; no bulk automated download or commercial reuse without permission. Keep calls targeted.
- **BOJ:** copying allowed with credit, **not for commercial purposes**.
- **Eurostat:** reuse allowed with acknowledgement, but data on non-EU/EFTA countries are for non-commercial use only.
- **SEC EDGAR:** fair access, at most 10 requests per second and a declared User-Agent with contact (`SEC_USER_AGENT`).
- **World Bank, ILO (from 2023-05-03), ABS and OECD (from 2024-07-01, not verified against the source):** CC BY 4.0. Cite the source.
- **DBnomics:** republishes other providers; their licence applies, given in each series' metadata.
- **Vietnam:** cite "Ngân hàng Nhà nước Việt Nam" and "Cục Thống kê (www.gso.gov.vn)". HNX publishes no terms (not verified against the source).

Stored rows keep their citation (source, endpoint, parameters, fetch time and content hash), so a published chart can name its source.

## Limits

- **Dating:** most providers state no publication instant. Their first fetch is dated `estimated` (period end plus a conservative lag) and later changes `captured`. A strict test (`strict=True`, "Ignore estimated dates") uses only `vintage`, `release` and `captured` rows.
  - True history before your first fetch exists only where a provider has vintages: ALFRED, WDI archive editions, IMF WEO snapshots, SEC acceptance times, GSO release pages and SBV notices.
- **Latest view:** `latest()` and `as_of=None` show today's revised values, which is look-ahead for past dates.
- **Region labels:** World Bank region and income-group labels are today's classification.
- **Fragile parsers:** SBV and HNX pages are parsed from HTML and GSO releases from Excel. A layout change makes them fail loudly rather than guess.
  - SBV shows only its latest publication, so its history builds up from repeated fetches.
- **Blocked or keyed sources:**
  - BNM refused Python's TLS client behind Cloudflare on 2026-11-27.
  - BEA, Banxico, FRED, e-Stat, EDINET and full-key ECOS were not verified live, because no key was available. Keyless substitutes cover most of their concepts: BEA NIPA through DBnomics, ALFRED vintages through the Philadelphia Fed Real-Time Data Set, Fed rates through `fed` and `nyfed`, Japanese CPI through DBnomics STATJP, and Mexico and Korea through BIS, IMF and OECD. EDINET has none.
  - The keyless FRED download page timed out from the development network on 2026-11-27, and Stooq, SJC gold, RBA and EIA refuse keyless automated clients.
- **Not covered:**
  - MAS Singapore, Bank of Thailand, Bangko Sentral ng Pilipinas, Bank Indonesia's own API, ASEANstats, ADB, Vietnam Customs and VBMA (evidence in the provider sections). Use DBnomics, the IMF or World Bank, or the CSV import for these.
  - Licensed data such as PMIs, Bloomberg and CEIC.
