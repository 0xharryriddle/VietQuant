---
description: "Use a point-in-time macro store in a backtest: a macro gate, risk-free and USD reporting, and growth-inflation quadrants."
---

# Tutorial 27: World macro data, point in time, in a backtest

A macro series is only useful for research if you know **when each value became public**. Vietnam's CPI for March is not known in March, and a figure that was revised in June must not appear in a May backtest. VietQuant keeps one SQLite store in which every observation carries its `available_at` instant and a `pit` kind that says how that instant was established, and it joins the store to a backtest so a strategy only ever sees what was public at the bar's close.

This tutorial has two halves. **Section 1 is live**: it needs network access, and its numbers will differ on any later day. **Sections 2 to 4 are offline and reproducible**: they run on a synthetic store with made-up values, and every output below was produced by the commands shown.

**Prerequisites:** [Tutorial 1](01-first-backtest.md) for lab backtest configs. About 25 minutes. Run from the repository root. The runtime is standard library only; the macro package imports no NumPy or pandas.

## 1. Live sources (network; output of 2026-11-27)

> **Live section.** Everything here was run on 2026-11-27 against the real services, into a throwaway store (`/tmp/vq27live.sqlite`). Provider pages change and statistics offices publish new releases, so on another day the numbers, the row counts and sometimes the exact wording will differ. The offline sections do not depend on this one.

The registry has 30 providers (statistics offices, central banks, international organisations and company-filing sources). `providers` lists what each covers and what was verified against the live service. The table is wide; this is the first rows cut to 92 columns:

```bash
vietquant macro providers | cut -c1-92 | head -6
```

```text
provider   access   pit       verified
abs        keyless            keyless search and fetch, 2026-11-27 (CPI/1.10001.10.50.Q, 8 q
banxico    key                not verified live
bcb        keyless            keyless search and fetch, 2026-11-27
bea        key                not verified live
bis        keyless            keyless search and fetch, 2026-11-27 (WS_CBPOL/D.US, 90 daily
```

`access` says whether a key is needed (`key` providers read it from an environment variable, never from a command line), and `pit` says whether the provider states publication instants itself (`vintages`). Search a catalogue, then fetch. Vietnam's CPI from the IMF, from the General Statistics Office (GSO) and the State Bank's refinancing rate:

```bash
vietquant macro search imf "CPI" --limit 6
vietquant macro search vn_gso "CPI" --limit 5
vietquant macro search vn_sbv "policy" --limit 8
```

```text
series                       freq  area  unit  title
imf:IMF.STA,CPI,5.0.0/*      A                 Consumer Price Index (CPI)
imf:IMF.STA,CPI_WCA,3.0.0/*  A                 Consumer Price Index (CPI), World and Country Aggregates (CPI_WCA)
imf:IMF.STA,PIP,5.0.0/*      A                 Portfolio Investment Positions by Counterpart Economy (formerly CPIS)
series              freq  area  unit                    title
vn_gso:cpi_index    M     VNM   index, base year = 100  Consumer price index index
vn_gso:cpi_mom      M     VNM   percent                 Consumer price index, change on the previous month
vn_gso:cpi_yoy      M     VNM   percent                 Consumer price index, change on the same month of the previous year
vn_gso:cpi_ytd      M     VNM   percent                 Consumer price index, change on December of the previous year
vn_gso:cpi_avg_yoy  M     VNM   percent                 Consumer price index, year-to-date average against the same period of the previous year
series                          freq  area  unit               title
vn_sbv:policy_refinancing_rate  D     VNM   percent per annum  SBV refinancing rate (lãi suất tái cấp vốn)
vn_sbv:policy_rediscount_rate   D     VNM   percent per annum  SBV rediscount rate (lãi suất tái chiết khấu)
```

An IMF code is `flow/key`: `CPI/VNM.CPI._T.IX.M` is the CPI dataflow, Vietnam, the all-items consumer price index, as an index, monthly. Fetch all three into one store:

```bash
vietquant macro fetch --store /tmp/vq27live.sqlite "imf:CPI/VNM.CPI._T.IX.M" vn_gso:cpi_yoy --start 2025-01
vietquant macro fetch --store /tmp/vq27live.sqlite vn_sbv:policy_refinancing_rate
```

```text
imf:CPI/VNM.CPI._T.IX.M: 21 points, 21 new periods, 0 revisions, 0 unchanged (captured 2, estimated 19)
vn_gso:cpi_yoy: 22 points, 22 new periods, 0 revisions, 0 unchanged (vintage 22)
vn_sbv:policy_refinancing_rate: 1 points, 1 new periods, 0 revisions, 0 unchanged (vintage 1)
```

SBV fetched without `--start`: the SBV page shows only the latest decision (a first try with `--start 2025-01` stored 0 points and warned that the page shows only 2023-03-19), so its history accumulates in the store as you fetch again.

The parenthesis is the lesson of this section. Each stored row has a **`pit` kind**:

| `pit` | How `available_at` was established |
|---|---|
| `vintage` | The provider states when the value was published or revised (GSO: the release page's time; ALFRED; IMF WEO vintages; an SEC acceptance time). |
| `release` | A sourced release calendar gives the date. |
| `captured` | Not stated; `available_at` is the time of **our own fetch**. Strictly point in time, but only from that fetch on. |
| `estimated` | Not stated; period end plus a conservative publication lag. Approximate, and reports say so. |

GSO states its release time, so all 22 rows are `vintage`. The IMF API gives no instants for the live flow, so 19 rows got a lag-based `estimated` date and the two newest, whose estimated date was still in the future, were `captured` at the fetch.

**Before and after a release date.** `show --as-of` returns the latest revision of each period that was public at that instant. A bare date means 00:00 UTC of that day. GSO published the August figure on 2026-09-03:

```bash
vietquant macro show vn_gso:cpi_yoy --store /tmp/vq27live.sqlite --as-of 2026-09-01 | tail -3
vietquant macro show vn_gso:cpi_yoy --store /tmp/vq27live.sqlite --as-of 2026-09-10 | tail -3
```

```text
2026-05  5.60113627222081  2026-06-03T01:59:40Z  vintage
2026-06  4.69152185812914  2026-07-03T02:00:39Z  vintage
2026-07  4.44952969000485  2026-08-03T02:01:03Z  vintage
2026-06  4.69152185812914  2026-07-03T02:00:39Z  vintage
2026-07  4.44952969000485  2026-08-03T02:01:03Z  vintage
2026-08  4.88831693511634  2026-09-03T02:01:50Z  vintage
```

On 1 September the newest known month is July; on 10 September it is August. The IMF series shows the other kind of date. Its latest view ends with the two `captured` rows, and asking as of the day before the fetch, `2026-11-26`, they are not there:

```bash
vietquant macro show "imf:CPI/VNM.CPI._T.IX.M" --store /tmp/vq27live.sqlite | tail -3
vietquant macro show "imf:CPI/VNM.CPI._T.IX.M" --store /tmp/vq27live.sqlite --as-of 2026-11-26 | tail -2
```

```text
2026-07  107.5              2026-10-30T00:00:00Z         estimated
2026-08  107.99             2026-11-27T08:23:57.125934Z  captured
2026-09  108.66             2026-11-27T08:23:57.125934Z  captured
2026-06  107.63             2026-09-29T00:00:00Z  estimated
2026-07  107.5              2026-10-30T00:00:00Z  estimated
```

The `estimated` date of 2026-09-29 for June is a deliberately late guess (period end plus about three months, not a date the IMF stated), so a backtest on those rows reacts later than the market did; the `captured` rows are exact from the moment you fetched. Add `--strict` to any command to ignore `estimated` rows altogether.

The SBV row shows what a provider-stated instant can look like: the decision applies from 2023-03-19, and the row carries the instant the provider reports for it, nearly three months later:

```bash
vietquant macro show vn_sbv:policy_refinancing_rate --store /tmp/vq27live.sqlite
```

```text
vn_sbv:policy_refinancing_rate  SBV refinancing rate (lãi suất tái cấp vốn)  [D, percent per annum, latest view (look-ahead)]
period      value  available_at          pit      revision
2023-03-19  4.500  2023-06-16T16:59:59Z  vintage
```

**One concept across countries.** The concepts module maps a canonical name (`cpi_yoy`, `policy_rate`, `fx_usd`, ...) to an ordered chain of candidate series per country, so one command can fill a store for a whole region. `sync-concepts` fetches the first candidate that works for each country, and `world` reads one row per country back out of the store *as known at an instant*:

```bash
vietquant macro sync-concepts --areas ASEAN --concepts cpi_yoy --start 2025-01 --store /tmp/vq27world.sqlite
```

```text
concept  area  series                              status  message
cpi_yoy  BRN   imf:CPI/BRN.CPI._T.YOY_PCH_PA_PT.M  ok      21 points, 21 new, 0 revised
cpi_yoy  IDN   imf:CPI/IDN.CPI._T.YOY_PCH_PA_PT.M  ok      22 points, 22 new, 0 revised
cpi_yoy  KHM   imf:CPI/KHM.CPI._T.YOY_PCH_PA_PT.M  ok      16 points, 16 new, 0 revised
cpi_yoy  LAO   imf:CPI/LAO.CPI._T.YOY_PCH_PA_PT.M  ok      22 points, 22 new, 0 revised
cpi_yoy  MMR                                       failed  imf:CPI/MMR.CPI._T.YOY_PCH_PA_PT.M: imf: no observations for 'CPI/MMR.CPI._T.YOY_PCH_PA_PT.M'; imf:CPI/MMR.CPI._T.IX.M: imf: no observations for 'CPI/MMR.CPI._T.IX.M'; worldbank:MMR.FP.CPI.TOTL.ZG: no observations
cpi_yoy  MYS   imf:CPI/MYS.CPI._T.YOY_PCH_PA_PT.M  ok      22 points, 22 new, 0 revised
cpi_yoy  PHL   imf:CPI/PHL.CPI._T.YOY_PCH_PA_PT.M  ok      21 points, 21 new, 0 revised
cpi_yoy  SGP   imf:CPI/SGP.CPI._T.YOY_PCH_PA_PT.M  ok      21 points, 21 new, 0 revised
cpi_yoy  THA   imf:CPI/THA.CPI._T.YOY_PCH_PA_PT.M  ok      20 points, 20 new, 0 revised
cpi_yoy  TLS   imf:CPI/TLS.CPI._T.YOY_PCH_PA_PT.M  ok      21 points, 21 new, 0 revised
cpi_yoy  VNM   imf:CPI/VNM.CPI._T.YOY_PCH_PA_PT.M  ok      21 points, 21 new, 0 revised

ok 10, failed 1, skipped 0
```

`ASEAN` is a group of 11 members as of today (Timor-Leste joined on 2025-10-26). Myanmar failed on all three candidates (the IMF CPI dataflow returns nothing for it, and neither does the World Bank), and the report says so rather than leaving a gap. Now the view as of 2026-11-26 (the line `missing: MMR` is printed first, on the error stream):

```bash
vietquant macro world cpi_yoy --areas ASEAN --store /tmp/vq27world.sqlite --as-of 2026-11-26
```

```text
missing: MMR
area  name               series_id                           period   period_end  value                unit     available_at          pit
BRN   Brunei Darussalam  imf:CPI/BRN.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  0.02305453700039169  percent  2026-10-30T00:00:00Z  estimated
IDN   Indonesia          imf:CPI/IDN.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  2.882136279926335    percent  2026-10-30T00:00:00Z  estimated
KHM   Cambodia           imf:CPI/KHM.CPI._T.YOY_PCH_PA_PT.M  2026-04  2026-04-30  5.78717929021355     percent  2026-07-30T00:00:00Z  estimated
LAO   Lao PDR            imf:CPI/LAO.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  7.609954769945208    percent  2026-10-30T00:00:00Z  estimated
MYS   Malaysia           imf:CPI/MYS.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  1.78173719376392     percent  2026-10-30T00:00:00Z  estimated
PHL   Philippines        imf:CPI/PHL.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  6.186374314800313    percent  2026-10-30T00:00:00Z  estimated
SGP   Singapore          imf:CPI/SGP.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  2.2389917070694      percent  2026-10-30T00:00:00Z  estimated
THA   Thailand           imf:CPI/THA.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  1.947079380928607    percent  2026-10-30T00:00:00Z  estimated
TLS   Timor-Leste        imf:CPI/TLS.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  0.4788507581803671   percent  2026-10-30T00:00:00Z  estimated
VNM   Viet Nam           imf:CPI/VNM.CPI._T.YOY_PCH_PA_PT.M  2026-07  2026-07-31  4.453203953928362    percent  2026-10-30T00:00:00Z  estimated

coverage: 10 of 11 areas
```

Each row is the newest period visible at that instant. Every date here is `estimated` (the IMF API states no release times), about three months after the period; Cambodia's latest point is April, three months behind its neighbours. `--as-of 2026-09-01` steps every country back to May (April for Cambodia), and `--strict` removes all of them, because nothing in this store has a provider-stated date:

```bash
vietquant macro world cpi_yoy --areas ASEAN --store /tmp/vq27world.sqlite --as-of 2026-09-01 | grep -E "^(VNM|coverage)"
vietquant macro world cpi_yoy --areas ASEAN --store /tmp/vq27world.sqlite --as-of 2026-09-01 --strict | tail -2
```

```text
VNM   Viet Nam           imf:CPI/VNM.CPI._T.YOY_PCH_PA_PT.M  2026-05  2026-05-31  5.595779630736349    percent  2026-08-30T00:00:00Z  estimated
coverage: 10 of 11 areas
area  name  series_id  period  period_end  value  unit  available_at  pit

coverage: 0 of 11 areas
```

Vietnam's CPI for May was 5.60% in this view, and 4.45% for July in the previous one, matching the GSO figures of section 1 (5.60 and 4.44). `--on 2025-01-01` expands the group as it was on that date: ASEAN then had 10 members, and `coverage:` reads `9 of 10 areas`.

## 2. Offline: a synthetic store, and a revision nobody could have seen

Everything from here on is synthetic and deterministic. `examples/macro/make_store.py` registers a fake provider named `demo` (a class with `info`, `search`, `fetch` and a `publication_lag`, which is all a provider is) and ingests four made-up Vietnam series into `macro.sqlite`, next to synthetic HOSE-style bars for two stocks and the lab configs:

```bash
python examples/macro/make_store.py /tmp/vq27
```

```text
wrote /tmp/vq27/macro.sqlite, /tmp/vq27/bars.csv and the lab configs
```

| Series | Frequency | What the provider states |
|---|---|---|
| `demo:VN_CPI_YOY` | monthly, % | release dates (`vintage`): the 6th of the next month, **plus one revision** of 2026-03 published on 2026-06-05 |
| `demo:VN_PMI` | monthly, index | nothing, so the store estimates it from `publication_lag = {"M": 3}` (`estimated`) |
| `demo:POLICY_RATE` | daily, % a year | one row per decision day (`release`) |
| `demo:VNDUSD` | daily, VND per USD | known at 01:00 UTC of each business day (`release`) |

**A revision is invisible before its `available_at`.** March 2026 CPI was first published as 1.98 on 2026-04-06 and revised to 1.53 on 2026-06-05. The same question at two instants:

```bash
export REPO=$PWD
cd /tmp/vq27
vietquant macro show demo:VN_CPI_YOY --store macro.sqlite --as-of 2026-05-01 | tail -3
vietquant macro show demo:VN_CPI_YOY --store macro.sqlite --as-of 2026-06-10 | tail -4
vietquant macro revisions demo:VN_CPI_YOY 2026-03 --store macro.sqlite
```

```text
2026-01  2.18   2026-02-06T00:00:00Z  vintage
2026-02  2.06   2026-03-06T00:00:00Z  vintage
2026-03  1.98   2026-04-06T00:00:00Z  vintage
2026-02  2.06   2026-03-06T00:00:00Z  vintage
2026-03  1.53   2026-06-05T00:00:00Z  vintage  2026-06
2026-04  1.95   2026-05-06T00:00:00Z  vintage
2026-05  2.25   2026-06-06T00:00:00Z  vintage
period   value  available_at          pit      revision
2026-03  1.98   2026-04-06T00:00:00Z  vintage
2026-03  1.53   2026-06-05T00:00:00Z  vintage  2026-06
```

On 1 May the value is 1.98; on 10 June it is 1.53. Both rows are stored, and rows are only ever added: the store rejects `UPDATE` and `DELETE`. The usual research mistake is the opposite one, reading the latest view (`show` without `--as-of`, or `MacroStore.latest`), which returns 1.53 for a decision made in May. That view is labelled "look-ahead" in the header for this reason.

The PMI has no release dates, so each row got `period end + 3 days + 1`:

```bash
vietquant macro show demo:VN_PMI --store macro.sqlite --as-of 2026-06-10 | tail -3
vietquant macro show demo:VN_PMI --store macro.sqlite --as-of 2026-06-10 --strict
```

```text
2026-03  52.56  2026-04-04T00:00:00Z  estimated
2026-04  52.88  2026-05-04T00:00:00Z  estimated
2026-05  53.25  2026-06-04T00:00:00Z  estimated
demo:VN_PMI  Synthetic Vietnam manufacturing PMI  [M, index, as of 2026-06-10T00:00:00Z]
period  value  available_at  pit  revision
```

With `--strict` there is nothing: every PMI row is an estimate. Keep that in mind for the next step.

## 3. A macro gate in a backtest, with and without `strict`

`examples/macro/gate_pmi.json` runs an SMA crossover on the two synthetic stocks **only while the PMI is above 50**:

```json
{
  "title": "SMA crossover gated by a PMI above 50 \u00b7 synthetic macro store",
  "data": {"csv": "bars.csv"},
  "market": "vn.hose",
  "account": {"initial_cash": "1000000000"},
  "strategy": {
    "name": "macro_filter",
    "params": {
      "inner": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
      "condition": {"name": "pmi", "op": ">", "value": 50},
      "when_off": "flat"
    }
  },
  "macro": {
    "store": "macro.sqlite",
    "series": [{"name": "pmi", "series": "demo:VN_PMI"}]
  }
}
```

The `macro` block opens the store for `Context.macro("pmi")`. The strategy reads the value public at each bar's close, and orders execute on the next bar, so a macro value never reaches back in time. `examples/macro/run_lab.py` runs a config and prints the macro-related part of the summary (`vietquant lab backtest CONFIG` prints all of it as one JSON line):

```bash
python $REPO/examples/macro/run_lab.py gate_pmi.json
python $REPO/examples/macro/run_lab.py gate_pmi_strict.json
```

(`$REPO` is the repository root, set at the start of the commands in section 2; the shell is in `/tmp/vq27`, where the configs and the store are.)

```text
fills 20  total_return 0.1882  sharpe 1.675
macro_coverage pmi: lookups 305 missing 0 estimated 305 (share 1.00) strict False
warning: macro: 305 of 305 lookups used estimated rows (pmi); their publication dates are assumed from a lag, not stated by the source. Set macro.strict to ignore them.
fills 0  total_return 0.0000  sharpe n/a
macro_coverage pmi: lookups 305 missing 305 estimated 0 (share 0.00) strict True
```

`gate_pmi_strict.json` is the same config with `"strict": true` in the macro block.

- **`macro_coverage` is the honesty line.** All 305 lookups were answered by `estimated` rows (share 1.00), and the run says so in a warning. The 18.8% total return rests entirely on the *assumed* publication lag of three days.
- **With `strict` nothing is answered.** Every PMI row is an estimate, so the series stays empty, the condition "PMI > 50" never holds (a missing value counts as off), and the strategy never trades: 0 fills, 305 missing lookups. This is the correct strict behaviour, not a bug: if the source never says when the PMI was published, a strict backtest cannot use it.
- With a series that carries real dates, such as `demo:VN_CPI_YOY` or the GSO CPI of section 1, `estimated` is 0 and `strict` changes nothing.
- The 18.8% is a property of a made-up random walk and a made-up PMI. It is not evidence that a PMI gate works.

## 4. Risk-free rate as a series, and a report in USD

`analysis.risk_free` and `analysis.report_currency` read the same store. `gate_pmi_usd.json` is the previous config plus:

```json
"analysis": {
  "risk_free": {"series": "demo:POLICY_RATE", "store": "macro.sqlite", "unit": "percent_pa"},
  "report_currency": {"currency": "USD", "series": "demo:VNDUSD", "quote": "VND per USD", "store": "macro.sqlite"}
}
```

```bash
python $REPO/examples/macro/run_lab.py gate_pmi_usd.json
```

```text
fills 20  total_return 0.1882  sharpe 1.166
macro_coverage pmi: lookups 305 missing 0 estimated 305 (share 1.00) strict False
risk_free demo:POLICY_RATE percent_pa: mean annual rate 0.0446, 304 periods, 0 missing, 0 estimated
report_currency {"base_currency": "VND", "currency": "USD", "estimated_rates": 0, "fx_contribution": -0.04545056429088312, "fx_effect": -0.03825261158594484, "note": "presentation only: fills, fees and equity of the run stay in the base currency", "performance": {"cagr": 0.11693667436846167, "max_drawdown": -0.06750951928166449, "sharpe": 1.283405263065138, "total_return": 0.14271835820911694, "volatility": 0.08927725425469155}, "quote": "VND per USD", "series": "demo:VNDUSD", "total_return": 0.14271835820911694, "total_return_base": 0.18816892250000006, "warnings": [], "window": [0, 304]}
warning: macro: 305 of 305 lookups used estimated rows (pmi); their publication dates are assumed from a lag, not stated by the source. Set macro.strict to ignore them.
```

- **Risk-free.** The Sharpe fell from 1.675 (a zero rate) to 1.166. For each return period the rate public at that period's start is divided by `periods_per_year`, so the policy cut of 2025-11-14 and the hike of 2026-06-15 enter on the day they were published, not on the day the series is stored. The mean annual rate over the 304 periods was 4.46%. `"estimated": 0` says no rate was a guess; a period with no public value would use 0 and warn.
- **Report currency.** Equity in VND, divided by the VND-per-USD rate public at each bar, gives a USD curve: the run is 18.8% in VND and 14.3% in USD, and `fx_effect` is the FX move over the window, -3.8%. This is **presentation only**. Fills, fees, cash and every other number stay in VND, which must be the quote's other currency; the dong's weakening is not something the strategy knew or traded.

## 5. Growth and inflation quadrants

`macro_quadrants` labels each decision instant by the direction of growth and of inflation, each against the median of its own previous 12 values, using only rows public at that instant. `examples/macro/quadrants.py` classifies the 10th of every month from 2024 to 2026 with the PMI as growth and the CPI as inflation:

```bash
python $REPO/examples/macro/quadrants.py macro.sqlite
```

```text
instants 35  labelled 23  unlabelled 12
goldilocks    7
reflation     5
stagflation   6
deflation     5
last six months:
  2026-06-10  pmi  53.25  cpi  2.25  goldilocks
  2026-07-10  pmi  52.88  cpi  2.42  goldilocks
  2026-08-10  pmi  52.61  cpi  2.76  reflation
  2026-09-10  pmi  52.22  cpi  3.11  reflation
  2026-10-10  pmi  51.68  cpi  3.55  stagflation
  2026-11-10  pmi  49.82  cpi  3.83  stagflation
```

The first 12 instants have no label: the median needs 12 earlier values. Growth rising and inflation falling is `goldilocks`, both rising `reflation`, growth falling with inflation rising `stagflation`, both falling `deflation`. The names are this module's own, following the four cells of Hedgeye's growth/inflation model; they are not the labels of the Merrill Lynch Investment Clock, whose "reflation" is the opposite corner (see the module docstring of `vietquant.macro.regime`). The window counts **instants**, so pass one instant per observation period, as here: on a daily grid a "median of 12" would be twelve days of one month.

`QuadrantRegimes.labels_for(timestamps)` gives a label per bar in the shape that `vietquant.regimes.regime_performance` takes, which lets you split a strategy's returns by quadrant.

## 6. Company filings (needs `SEC_USER_AGENT`)

Company filings are macro's micro side: each XBRL fact carries the instant the SEC accepted the filing, so a fundamental is dated by when it could be read, not by its fiscal period. The SEC requires a declared contact on every request, in the environment variable `SEC_USER_AGENT` (`"Name email@domain"`). It was **not set when this tutorial was written**, so there is no live output here and none is invented. With it set:

```bash
export SEC_USER_AGENT="Your Name you@example.com"
vietquant filings sec-facts AAPL --concept revenue --duration A --start 2022
```

prints one row per fiscal year and filing: value, `available_at` (the acceptance instant) and the filing that stated it as the revision. `vietquant filings to-fundamentals sec AAPL MSFT --field revenue net_income --out f.csv` writes the CSV that `load_fundamentals_csv` reads, so a fundamentals join as of a decision time cannot see a filing before it was accepted. EDINET (Japan) and ESEF (EU) work the same way; see [company filings](../macro.md#company-filings-micro-data-point-in-time).

## What is and is not modelled

- The synthetic store, its dates and the fake provider are mine. They show how the tools behave on a known world, nothing about Vietnam. Real GSO, IMF and SBV values appear only in section 1, as run on 2026-11-27.
- `estimated` dates are guesses by design: a lag chosen to be later than a typical release. They are fine for a first look and wrong for the last day of a precise test; use `--strict` or `"strict": true` for that.
- `captured` rows are point-in-time only from your first fetch. History you did not capture before the fact is `vintage` only when the provider states the dates (GSO, ALFRED, IMF and DBnomics vintages).
- The backtests are Simulated results on synthetic bars with the usual venue rules ([Tutorial 4](04-feature-research.md), [markets](../markets.md)); the PMI gate and the USD view change what you read, not what the engine fills.
- The macro lookups of a lab run are counted for the run reported; sweep trials are not counted.

## Next

- [World macro and micro data](../macro.md): every provider and its codes, the store, publication lags, regions, panels, concepts, the CLI.
- [Macro data in backtests](../macro.md#macro-data-in-backtests): `Context.macro`, `MacroFeed`, `macro_filter`, risk-free series and report currency.
- [Growth and inflation quadrants](../macro.md#growth-inflation-quadrants) and the [regimes guide](../regimes.md).
- [Publication lags](../macro.md#publication-lags): where each default comes from.
- [Configuration reference: `macro`](../configuration.md#macro).
