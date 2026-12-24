# Data engineering

This page shows how to move market data in and out of VietQuant, check its quality and export results. The core runs on the standard library. Parquet, SQL and DataFrame support needs the `data` extra:

```bash
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"   # pandas, polars, pyarrow, duckdb
```

## Tables

Every tabular input and output is a `vietquant.Table`: an immutable set of named columns holding plain values (`str`, `int`, `float`, `bool`, `None`, UTC `datetime`). Monetary values are exact `Decimal` inside the engine and become `float` in tables.

```python
import vietquant as vq

t = vq.bars_table(data)            # symbol, ts, open, high, low, close, volume
t.to_pandas(); t.to_polars(); t.to_arrow()
t.to_parquet("bars.parquet"); t.to_csv("bars.csv")
vq.Table.from_frame(df)            # pandas, polars, Arrow or a dict of lists
```

## Load bars

| Source | Python | Lab config `data` |
|---|---|---|
| CSV | `vq.read_bars("bars.csv")` | `{"csv": "bars.csv"}` |
| Parquet | `vq.read_bars("bars.parquet")` | `{"parquet": "bars.parquet"}` |
| DuckDB / SQL | `vq.read_bars_sql("SELECT ...", database="market.duckdb")` | `{"sql": {"query": "SELECT ...", "database": "market.duckdb"}}` |
| DataFrame | `vq.market_data_from_frame(df)` | Write the frame to Parquet first. |
| Anything else | A [data-source plugin](plugins.md) | `{"source": {"name": "...", "params": {}}}` |

Bars need the columns `symbol`, `ts` (or `timestamp`), `open`, `high`, `low`, `close` and, optionally, `volume`. A timestamp marks the bar's **close** and must carry a UTC offset. For a frame with naive timestamps, pass `market_data_from_frame(df, tz="Asia/Ho_Chi_Minh")`. Invalid rows raise `vq.DataError`, which names the row and the column.

SQL queries must be a single `SELECT`. A `database` file is opened read-only. Without one, the query runs in memory and can read files directly:

```sql
SELECT symbol, ts, open, high, low, close, volume
FROM read_parquet('lake/bars/*.parquet')
WHERE ts >= TIMESTAMPTZ '2020-01-01'
```

`vq.query_table(sql)` returns any query result as a `Table`.

### Daily bars and their trading date

A daily bar belongs to one trading date of its venue, but sources stamp it at different instants: the data pack at 15:00 Vietnam time, many vendors at the next local midnight (the bar's start plus 24 hours), a date column at the local midnight that opens the day, a date label at 00:00 UTC. The bar engine dates a daily bar by the venue-local date of its stamp, so a stamp on the wrong side of a midnight moves the bar to another day, often a weekend on which it never fills. Declare how your source stamps its bars, and VietQuant checks them and restamps them at the venue's daily close:

```python
md = vq.market_data_from_frame(df, session="end", market="vn.hose")       # 17:00 UTC stamps
md = vq.market_data_from_frame(df, tz="Asia/Ho_Chi_Minh", session="start", market="vn.hose")  # dates
```

| `session` | The stamp is | Friday 2026-01-09 on HOSE |
|---|---|---|
| `close` | inside the trading date in venue time, normally at the close | `2026-01-09T08:00Z` (15:00 in Vietnam) |
| `end` | the end of the vendor's day bar: its local-midnight start plus 24 hours, or the next local midnight | `2026-01-09T17:00Z` |
| `start` | the local midnight that opens the trading date | `2026-01-08T17:00Z` |
| `utc_date` | any time whose UTC date is the trading date | `2026-01-09T00:00Z` |

Each example becomes `2026-01-09T08:00Z`. The daily close is a time in the venue's zone, so it moves in UTC when the clocks change and never changes the date:

| `market` ids | Daily close |
|---|---|
| `vn`, `vn.*` | 15:00 Asia/Ho_Chi_Minh (08:00 UTC): every Vietnamese board has closed; the data pack's stamp |
| `us`, `us.*` | 16:00 America/New_York (21:00 UTC in winter, 20:00 UTC in summer) |
| `futures.cme`, `futures.cme.*` | 16:00 America/Chicago |
| `fx`, `fx.*` | 17:00 America/New_York, where the FX trade date rolls |
| `crypto`, `crypto.*` | 23:59:59.999999 UTC |

Other venues need `close=` (their local close time). `market` may also map each symbol to its venue. The lower-level functions are in `vietquant.data.sessions`: `normalize_daily(bars, label, market)` for a list of `Bar`, `session_date(ts_ns, label, tz)` and `daily_close(day, market)`.

CME daily bars are dated by trade date, so a stamp must name the trade date. A file stamped 00:00 UTC of the trade date (19:00 or 18:00 Chicago the evening before) loads with `session="utc_date"`; without a label the engine dates such a bar on the evening before, which is not a trade date, so Monday's bar never fills and the run warns. A file stamped at 17:00 Chicago the evening the trading day opens fits none of the four labels: restamp each bar to its trade date first, `daily_close_ns(rules.calendar.next_trade_date(local_date), rules)` with `local_date` the Chicago date of the stamp, and load the result with `session="close"`.

With `session`, these raise `vq.DataError`: a stamp the label cannot read (a `close` stamp at local midnight could open or end a day, so declare `start` or `end`); two bars of one symbol for one trading date; one series on two clocks (its stamps share neither one local nor one UTC time of day; the venue's own early close counts as its close, and a fixed UTC or a fixed local time both pass a DST change); and a date that is not a trade date of the venue (`calendar.is_trade_date`: CME books its Sunday evening and holiday sessions on the next business day; `off_calendar="keep"` restamps such a bar anyway, `"drop"` leaves it out). Without `session` the stamps are kept as written.

The SSI, DNSE (REST and WebSocket) and vnstock adapters stamp daily bars at 15:00 Vietnam time, Alpaca and Yahoo Finance (New York symbols) at 16:00 New York time, so their bars keep their trading date. Other daily feeds keep the vendor's stamp; declare it before a backtest. An older lake may hold SSI, DNSE or vnstock daily bars at 17:00 UTC (the next Vietnamese midnight); fetching the same range again adds 08:00 UTC rows for the same days. `inspect_bars(..., market="vn.hose")` reports such pairs as `multiple_bars_per_session`; normalize the old rows with `session="end"`.

The bar engine runs daily bars on one clock only. When every symbol is daily on its own but two stamps of the merged timeline are less than 20 hours apart (two sources of one venue, or venues that close at different hours), `run_backtest` raises `ValueError` instead of running the bars as intraday bars. A daily bar dated on a day that is not a trade date of its venue adds a line to `result.warnings`, and the engine does not fill it. In a run with intraday bars, a symbol whose own bars are daily keeps the daily reading: at least three bars, all at least 20 hours apart, at least one with a range (high above low), stamped on one clock (the venue's close or one venue-local time of day; without market rules one UTC time of day, which may move by an hour when the clocks change). A symbol that prints only now and then, or only at one price (a HOSE stock that trades only in the 14:45 closing auction), stays intraday. With `step` the shortest gap between two bars of the symbol, a daily bar stamped `s` holds the first trade date of its venue that has not closed by `s - step`, and began at that trade date's opening (09:29 New York for the NYSE, 17:00 the evening before for CME Globex and spot FX); without market rules it began at `s - step`. This reads a bar the same way whether it is stamped at the close, at the next local midnight, at 00:00 UTC, at 17:00 New York or at 23:59:59.999999, after a halt, and for weekly bars. An order fills only on a bar that began after it was sent, so it never fills at an open that came before it; bracket exits, baskets, margin calls and detail bars wait the same way. A DAY order on a daily symbol is for the first trade date that opens after it was sent: it fills on that day's bar or expires at that day's close, also when the symbol has no bar that day (a halt). A bar whose trade date would open after its stamp (a Saturday or a holiday) adds a line to `result.warnings` and does not fill, as in a run of daily bars.

A lab config declares the same in its `data` block, next to `csv`, `parquet`, `sql` or `source` (not `synthetic`, whose bars are generated on one clock):

```json
{
  "data": {"csv": "ssi_daily.csv", "session": "end", "market": "vn.hose"},
  "market": "vn.hose",
  "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 30}}
}
```

| `data` key | Value |
|---|---|
| `session` | `"close"`, `"end"`, `"start"` or `"utc_date"`; needs `market` |
| `market` | a market id, or an object `{"SYMBOL": "market id"}` |
| `close` | the venue's local daily close as `"HH:MM"`, for venues outside the table above |
| `off_calendar` | `"raise"` (default), `"keep"` or `"drop"` |
| `tz` | `csv` and `parquet` only: the IANA zone of naive timestamps, such as a date column (`{"csv": "dates.csv", "tz": "Asia/Ho_Chi_Minh", "session": "start", "market": "vn.hose"}`) |

The data `market` says how the file is stamped; the top-level `market` sets trading rules and is not read for stamps. A stamp the label cannot read, or any other error listed above, stops the config with a `data.session: ...` message. Without these keys the file is read exactly as before. On the command line the same flags are `--session`, `--market` and `--tz`: `vietquant data inspect` checks a file as declared, and `vietquant data convert` writes it restamped, so the converted file needs no declaration.

## Resample

```python
weekly = vq.resample_bars(daily, "1w")    # 5min, 15min, 1h, 1d, 1w, 1mo, …
```

Each output bar is labeled with its bucket's close time. A bar closing exactly on a bucket edge belongs to the bucket that ends there. Weeks end on Monday 00:00 UTC, and months are UTC calendar months.

## Check quality

```python
report = vq.inspect_bars(df)             # MarketData, Table, pandas, polars or Arrow
report.ok, report.summary["score"]       # False, 69.17
report.issues.to_pandas()                # symbol, ts, kind, severity, detail
vq.inspect_bars(df, market="vn.hose")                  # date daily bars on the HOSE calendar
vq.inspect_bars(df, market="vn.hose", session="end")   # ... as the source declares them
```

`inspect_bars` reads raw rows, so a broken row becomes an issue instead of an exception. It infers the bar frequency per symbol unless you pass `frequency=`. Naive timestamps are read as UTC unless you pass `tz=`. Without `market=` a daily bar closing at 00:00 UTC belongs to the previous UTC day and any other bar to its UTC day. With `market=` (an id, rules, or a mapping symbol to venue) daily bars are dated the way the bar engine dates them, by the venue-local date of the stamp, or by the [`session=` label](#daily-bars-and-their-trading-date), and gaps follow the venue calendar.

| Issue kind | Detected when |
|---|---|
| `duplicate`, `unsorted` | A `(symbol, ts)` pair repeats, or timestamps go backwards. |
| `invalid_ohlc`, `nonpositive_price`, `negative_volume` | High/low do not bound open/close, a price is missing or ≤ 0, or volume is negative. |
| `non_numeric_price` | An open, high, low or close cell holds text that is not a number (the detail quotes it). |
| `gap` | Bars are missing. Daily data assumes a Monday–Friday calendar unless the symbol trades on weekends, or the venue calendar with `market=`. Intraday data with `market=` (an id, rules or a `TradingCalendar`) expects one bar per slot of the venue's continuous-trading sessions, from the first bar to the last: the lunch break, auctions, the close-to-open hours, weekends and holidays expect none, a session ending at 23:59:59.999999 runs to midnight, and the whole series is read as stamped at the bar's open or at its close, whichever leaves fewer gaps (an auction bar fills only its own slot). Without `market=` a step longer than 1.5 bar intervals within one UTC day is a gap. |
| `outlier_return` | A log return is extreme against the symbol's own median absolute deviation, or exceeds 50%. |
| `stale_price`, `zero_volume` | A price repeats with no trading, or a bar has zero volume. |
| `naive_timestamp` | A raw timestamp has no UTC offset and no `tz=` was given: it is read as UTC, and the loader refuses it. |
| `multiple_bars_per_session` | A daily series has two bars for one trading date. |
| `mixed_clock` | Two bars of a daily series, or of two daily symbols, are less than 20 hours apart; with `market=`, a series whose stamps share neither one local nor one UTC time of day. The bar engine refuses such data. |
| `ambiguous_session`, `off_calendar` | With `market=`: a stamp the `session=` label cannot read, or a daily bar dated on a day that is not a trade date of the venue (the engine never fills it; a CME bar on a Sunday or a holiday is one). |

Every kind from `naive_timestamp` down is an error.

`report.symbols` and `report.coverage` give per-symbol and per-month summaries. The `dataset` dashboard (`--html`, or **Data → Inspect** in the app) puts them all on one page.

## CLI

```bash
vietquant data inspect bars.csv --html quality.html   # exit 1 if error-severity issues exist
vietquant data inspect ssi.csv --market vn.hose --session end --tz Asia/Ho_Chi_Minh
vietquant data convert bars.csv bars.parquet
vietquant data convert ssi.csv ssi_close.csv --session end --market vn.hose   # restamp at 15:00 Vietnam time
vietquant data resample bars.parquet weekly.parquet --rule 1w
vietquant data query "SELECT symbol, count(*) n FROM read_parquet('bars.parquet') GROUP BY 1"
vietquant data export-backtest examples/lab/backtest_trend.json --out results --format parquet
```

Use `inspect` as a pipeline gate: it exits `1` when it finds error-severity issues and `2` on unreadable input. Gaps are warnings; `--fail-on gap` (repeatable, any issue kind of the table above) also exits `1` when that kind is found and prints `vietquant: failing on gap: N found (--fail-on)` to stderr. An unknown kind exits `2`.

## Point-in-time universe and fundamentals

Two biases make most backtests look better than the strategy was:

- **Survivorship.** Picking symbols from today's listings or today's index members means the strategy never held a stock that later failed, was delisted or dropped out of the index. `vietquant.data.universe.Universe` answers "who was listed (or in the index) on this date?"; spells are half-open, `[start, end)`.
- **Announcement lag.** A quarter's earnings are known weeks after the period ends, and are sometimes restated later. Joining by period end hands the strategy numbers nobody had yet. `vietquant.data.fundamentals.FundamentalStore` returns only what had been announced by the decision time.

Listings CSV, `symbol,market,start` plus any of the optional columns `end`, `delist_value`, `reason`, `successor`, `ratio` (files with fewer columns read unchanged). `end` is the first day the symbol is *not* listed. A row with an `end` may say what a holder gets then: `delist_value`, the per-share cash (`0` = total loss), or `successor`, the symbol the shares become (a ticker change or share exchange), with `ratio` new shares per old share (default 1). A venue transfer is two rows with neither:

```csv
symbol,market,start,end,delist_value,reason,successor,ratio
AAA,vn.hose,2020-01-01,,,,,
BBB,vn.hose,2020-01-01,2024-02-01,0,bankrupt,,
CCC,vn.hnx,2020-01-01,2024-01-20,,transfer,,
CCC,vn.hose,2024-01-20,,,,,
OLD,vn.hose,2020-01-01,2024-03-01,,ticker change,NEW,
NEW,vn.hose,2024-03-01,,,,,
XYZ,vn.hose,2020-01-01,2023-06-01,0,bankrupt,,
XYZ,vn.hose,2024-05-02,,,new company,,
```

A row with a `delist_value` or a `successor`, and the final row of a symbol when it has an `end`, *ends the security* held under that ticker (`Universe.ends`): a later row of the same ticker is a new security (XYZ above). A gap between two other rows on the same market is unexplained (`Universe.gaps`): the shares carry over, but the ticker may now name another company. A `successor` must have a listing on or after the change.

Memberships CSV, `index,symbol,start[,end]`, same half-open spells. Load both with `universe_from_csv(listings, memberships)` (or `load_listings_csv` / `load_memberships_csv`; `parse_listing` / `parse_membership` build one record from a mapping of strings). Dates are ISO `YYYY-MM-DD`, values are `Decimal`, and a malformed row raises `ValueError` naming its line.

What a universe changes in a backtest (`BacktestConfig.universe`, JSON [`universe`](configuration.md#universe)):

- **Orders** for a symbol not listed on the bar's date are rejected.
- **End of a security.** At the first bar dated on or after the row's `end` (or at the end of the data, when `end` is later; the research view of a sealed study and a search window that ends before the data do not know an `end` after their last bar, see [studies](studies.md)), resting orders are cancelled and the position closes by a synthetic fill (tag `delisting`) at `delist_value`, or at the last close when none is given (with a warning that a 0% return was assumed). Actions of the security dated after its last bar and before `end` (a split or dividend during a final halt) are applied first, against its last close, so its holders receive them and the payoff counts the shares they make. Subscription rights paid on or before that bar are paid first and their shares close with the rest; rights paid later are sold for `delist_value` (else the last close) minus the subscription price under the `sell` policy and lapse with a warning under `subscribe`: no shares of an ended security are bought. Every row that ends a security settles, so the old shares of a relisted ticker are paid out and the new company's bars never revalue them. The end takes effect at the start of that bar, before its ex-dates and payments (an ex-date of the ended security on that day no longer applies), and the ends due on one bar run in the order of their dates (a chain `Z -> B -> C` with no bars in between ends in `C`). A row followed by another that ended before anything could be held under the ticker is history and changes nothing: before the later of the data's first date and the ticker's own first bar (the first date for a seeded position, the change date for shares converted into it).
- **Successor.** The position, its cost basis, hedge legs and unsettled (T+n) or unlisted shares move to the successor without a fill, fee or tax; a fraction of a share is paid in cash at the last price, as in a split. Subscription rights not yet paid move too (`ratio` times as many shares, whole shares, at the price divided by `ratio`); cash dividends not yet paid stay cash. A successor with no earlier bar continues the old ticker's last close (divided by `ratio`), so the change day has the normal price band, not a first-listing band, and its ex-dates have a reference price. The old ticker's actions dated after its last bar and before the change are applied first, as at the end of a security, and so are those of a successor that already trades (a merger): they belong to its own holders, and the converted shares join after them. A successor with nothing of its current security yet (no bar and no shares converted into it since an earlier company's listing of the ticker ended, if there was one) has its own actions dated before the change dropped: vendors file the company's history under its current ticker, and the old ticker's actions are what its holders received. A warning names the actions inside the run filed under only one of the two tickers, for a new successor and for a merger alike. The successor needs the same contract multiplier (else the run stops at the change). Ends dated on one day are applied together: every ticker ending that day is paid out or emptied first, and only then do the converted shares arrive, so a company taking over a ticker that day never mixes with the shares that leave it, and two tickers that swap, swap. A successor with no data in the run (the data end before its first bar, as in a study's research view, or it never traded) is not converted into: the position stays under the old ticker at its last price, with a warning, until the successor's own listing ends; then the shares follow that end (a further successor, the ratios multiplied, the old ticker itself included, or a payout). Meanwhile only the actions filed under the old ticker reach them (none when another security is listed under it later: they are that security's history); those filed under other tickers of the successor's company do not. When another security is listed under the old ticker before that end, the position is paid out at its last price at the change instead, with a warning. A change after the last bar is not applied and needs no successor data.
- **Trades.** `BacktestResult.position_events` records each change a position went through without a fill (seeded position, split, bonus, successor, rights subscribed, dividend reinvested); the trade table, the summary's `trading` block, the dashboard and `trade_analysis` pair trades across them, so a position bought under one ticker and sold under its successor is one trade.
- **Benchmark.** The equal-slice buy-and-hold benchmark follows the same events: a slice whose security ended is frozen at the payoff (a total loss takes it to 0), and a slice whose shares became a successor's follows the successor's closes.
- **Warnings** name each closed or converted position, every unexplained listing gap the symbol's bars span, and, once per symbol, bars dated before its first listing or on or after the end of its final one (without a successor). Such bars are not refused: orders on those days are rejected, but strategies see the prices, and the benchmark enters at the symbol's first bar even before its listing.

The [feature panel](features.md#point-in-time-inputs) uses the same rows for its labels: a label crosses a venue transfer, as the position does, but never the end of a security or an unexplained gap, and in the last bars before a `delist_value` it is the return to that payoff (`-1.0` for a total loss).

Fundamentals CSV, `symbol,field,period,value,available_at[,revision[,pit]]` (`pit` is described under ratios below): `period` is the fiscal period end, `available_at` the announcement instant as an ISO timestamp **with** a UTC offset, `value` an exact `Decimal`. A restatement is another row for the same period with a later `available_at`:

```csv
symbol,field,period,value,available_at,revision
AAA,eps,2024-03-31,1.50,2024-04-20T09:00:00+07:00,orig
AAA,eps,2024-03-31,1.10,2024-08-01T09:00:00+07:00,r1
```

```python
from vietquant.data.fundamentals import load_fundamentals_csv, audit_lookahead

store = load_fundamentals_csv("fundamentals.csv")
store.asof("AAA", "eps", at)      # record of the latest period announced at or before `at`, else None
store.history("AAA", "eps")        # every announcement, restatements included (hindsight view)
```

Semantics follow `vietquant.core.identity.latest_observations`: a record is visible when `available_at <= at`; per period the latest visible announcement wins, so a restatement replaces the original only from its own `available_at`. `asof` returns the newest *period* among visible records, so a late restatement of an old quarter never displaces a newer quarter. Two records of one period cannot share a `revision` or an `available_at`.

`audit_lookahead(rows, store=None)` checks decision rows `(symbol, ts, field, value, available_at[, period])` after the fact. It reports a `LookaheadViolation` for a value used before its source `available_at`. With `store=` it also flags `unsourced` rows whose value and `available_at` match no stored record (of that period, if given), and `superseded` rows already restated to a different value at decision time. `FundamentalStore(records, revision_order=(...))` refuses revisions announced out of the declared order.

Limits: the store trusts the `available_at` you supply; it cannot know whether a vendor back-filled announcement dates. Calendar dates in the universe are venue-local; pass `tz=` where timestamps are UTC. Feature-panel use is in [Features](features.md#point-in-time-inputs).

## Foreign room, VAS statements and fundamental ratios

**Foreign room (`vietquant.data.fol`).** `ForeignRoomRecord` is one symbol-day (foreign buy/sell volume and value, remaining `room` in shares, optional `listed_shares` and `fol_pct`); `load_foreign_csv` reads `symbol,date,buy_volume,sell_volume,buy_value,sell_value,room[,listed_shares,fol_pct]`, `to_table` returns a table. Legal FOL percentages vary by company and sector and are data you supply (none hard-coded). `RoomLedger(room, cap=None)` follows the KRX rules ([VNDirect item 8](https://support.vndirect.com.vn/hc/vi/articles/46212519665689)) in exact integers: `buy_order` takes room on entry and raises `RoomRejected` when `room < quantity`; `amend_order` returns or takes the difference; `cancel_order` returns the unfilled remainder; `sell` frees room only when `settle(day)` reaches its settlement date; `negotiated_buy`/`negotiated_sell` handle domestic and foreign counterparties; `check()` asserts `room == initial − reserved − consumed + released`. Unfilled orders lapsing at the end of the day is an assumption (not verified against the source).

```python
from datetime import date
from vietquant.data.fol import RoomLedger, RoomRejected

led = RoomLedger(1_000)
led.buy_order("a", 400)             # room 600
led.sell(300, settle_on=date(2026, 11, 18))
led.settle(date(2026, 11, 18))      # room 900
```

Flow features (`vietquant.features.vn_flow`, float sequences, no look-ahead, `None` warm-up): `foreign_net`, `foreign_net_ratio`, `room_pressure(room, limit)`, `room_change`, `active_buy_ratio(bu, sd, window)`, `active_net_flow`, `tick_rule_sides`, `active_volumes` (a tick-test estimate, not the vendors' aggressor flag).

**VAS statements (`vietquant.data.vas`).** `items(template)`, `item`, `by_code` give stable item ids (`BS_TOTAL_ASSETS`, `IS_NET_REVENUE`, ...) for templates `DN`, `TCTD`, `CTCK`, `DNPNT`; DN income-statement codes were read in form B02-DN of Circular 200/2014/TT-BTC, other codes and the TCTD/CTCK/DNPNT line items are not verified against the source. `check_identities(statement, template, tolerance=0)` tests the identities whose items are all present (e.g. `10 = 01 − 02`, `50 = 30 + 40`, `270 = 440`) and returns an `IdentityReport(checked, skipped, violations)`.

**Ratios (`vietquant.features.fundamental_ratios`).** Records store discrete quarters under the VAS item ids; `ytd_to_quarterly` converts cumulative statements. All functions take `(store, symbol, at)` and use only records with `available_at <= at`: `ttm`, `roe`, `roa`, `gross_margin`, `operating_margin`, `net_margin`, `debt_to_equity`, `leverage`, `current_ratio`, `interest_coverage`, `nim`, `eps_ttm`, `pe`, `pb`, `fundamentals_snapshot`, `ratio_series`. Without feed announcement dates, `build_records(rows)` assumes the legal deadline of Circular 96/2020/TT-BTC art. 14 (20 days after the quarter, 30 for parent companies, 45 reviewed, 90 audited annual; `FilingLags` is configurable, compliance per issuer (not verified against the source)). These records carry `pit="estimated"`: the date is safe against look-ahead but is not the observed announcement. `FundamentalRecord.pit` uses the macro labels (`vintage` by default, `release`, `captured`, `estimated`), and `load_fundamentals_csv` reads it from an optional `pit` column after `revision`.

```python
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from vietquant.data.fundamentals import FundamentalStore
from vietquant.features import fundamental_ratios as fr

qs = [date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31)]
store = FundamentalStore(fr.build_records([("AAA", "IS_NET_INCOME", q, D(10)) for q in qs]))
at = fr.statement_available_at(qs[-1]) + timedelta(days=1)
fr.ttm(store, "AAA", "IS_NET_INCOME", at)   # Decimal('40'); None one second before the 4th filing
```

Limits: no vendor ratios, no fiscal years that do not end on a calendar quarter, NIM defaults to a total-assets proxy.

## Provenance and point-in-time reference snapshots

**Citations (`vietquant.data.provenance`).** Tables returned by the SSI and DNSE adapters (bars, and every table of `SsiVnData` / `DnseVnData`, see [providers](providers.md#vietnam-reference-and-flow-data)) are `SourcedTable`s: a `Table` that also carries a `Citation`. `cite(table)` returns `source`, `endpoint`, `params`, `fetched_at` (UTC), `content_hash` (SHA-256 over column names and every value), `last_bar_partial`, `resampled_from` and `notes`; `.to_dict()` is JSON-safe. `Table.head()` and `select()` return plain tables without a citation; `derived(table, parent, step=...)` keeps the parent's citation, recomputes the hash and appends `step` to the notes.

- `last_bar_partial` is `True` when the last bar was fetched before it could be final. Intraday bars are partial while the bar's close stamp is after the fetch time; daily bars are partial until 15:00 Vietnam time of their last trading day (a weekly bar covers five days). 15:00 comes from the DNSE board list, whose post-close put-through board T3 runs 14:45-15:00; derivatives close earlier (not verified against the source), so the flag is conservative there. `last_bar_partial(last_ts, interval_seconds, fetched_at, session_close=...)` is the pure function; `sourced_bars` applies it.
- `require_complete(table, policy="raise" | "warn" | "allow")` is the check an engine or signal should make before treating the last bar as final: it raises `PartialBarError`, warns or passes. Tables without provenance pass.
- `mark_resampled(resampled, parent, "5m")` sets `resampled_from` and keeps the parent's partial flag.

```python
from datetime import UTC, datetime
from vietquant.data.provenance import PartialBarError, cite, require_complete, sourced_bars
from vietquant.tables import Table

bars = Table({"ts": [datetime(2026, 10, 12, 3, 5, tzinfo=UTC), datetime(2026, 10, 12, 3, 10, tzinfo=UTC)],
              "close": [25700.0, 25800.0]})
fetched = datetime(2026, 10, 12, 3, 7, tzinfo=UTC)          # between the two bar closes
table = sourced_bars(bars, 300, source="demo", endpoint="/bars", fetched_at=fetched)
print(cite(table).last_bar_partial)                          # True
try:
    require_complete(table)
except PartialBarError as exc:
    print("refused:", exc)
```

**Reference snapshots (`vietquant.lake.reference.ReferenceStore`).** SSI and DNSE serve index membership, listings and sector codes as of now only, so history exists only if you keep it. `ReferenceStore(root).write(name, table, key=...)` stores an immutable snapshot stamped with `available_at` (default: the newest value of the table's `available_at` column; a row newer than the stamp is refused) under `<root>/kind=reference/name=<name>/key=<key>/available_at=<UTC>/`, next to the table's `provenance.json`. `read(name, key=..., as_of=t)` returns the newest snapshot with `available_at <= t` (`None` before the first). Re-writing identical content is a no-op; different content under the same stamp is refused. Parquet needs the `vietquant[data]` extra; the bar and event lake ignores this directory.

```python
import tempfile
from datetime import UTC, datetime
from vietquant.lake.reference import ReferenceStore
from vietquant.tables import Table

def members(at, *symbols):
    n = len(symbols)
    return Table({"index": ["VN30"] * n, "symbol": list(symbols), "available_at": [at] * n})

t1, t2 = datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC)
store = ReferenceStore(tempfile.mkdtemp())
store.write("index_members", members(t1, "ACB", "SSI"), key="VN30")
store.write("index_members", members(t2, "ACB", "HPG"), key="VN30")
print(store.read("index_members", key="VN30", as_of=datetime(2026, 7, 15, tzinfo=UTC))["symbol"])  # ('ACB', 'SSI')
```

Limits: the citation proves where and when a table was fetched, not that the provider's numbers are right; a daily snapshot only starts the history on the day you first take it. `available_at` of daily flow rows is the close of the trading day plus a configurable `publication_lag`, because neither provider documents when daily figures are final (not verified against the source).

**Re-adjusted history in lake ingest.** When a range to fetch borders stored bars, `ingest_bars` asks the provider again for the last three stored bars before it and the first three after it (`OVERLAP_BARS`, each side within 31 days), so an appended range, a backfill and a filled hole are all checked. Only rows inside the requested range are stored, on a first ingest too; the re-asked rows are compared with the stored ones. When an open, high, low or close differs, the provider has re-adjusted its history (a split or dividend adjustment applied backwards): the run warns `SYMBOL: history re-adjusted: ...` and counts the differing rows in `SymbolReport.readjusted_rows`. The stored history is not rewritten; ingest the symbol again over its whole range with `refetch=True` (`vietquant lake ingest --refetch`) to replace it. When a returned row takes a stored bar's place under another stamp (less than 20 hours away for daily bars, which on one clock stay 23 to 25 hours apart; less than one bar interval for other bars), the provider now stamps its bars on another clock: the new bars would not line up with the stored ones. A returned row on a date the lake does not hold proves nothing (the provider may keep less history) and is only left out. Daily bars on another clock are refused (status `rejected`, nothing stored, `error` names both clock times such as `17:00:00 UTC stored, 08:00:00 UTC at the source now`), because one daily series on two clocks cannot be dated; rebuild the series by deleting its partitions and ingesting again. Intraday bars are stored from the new range on, with a warning naming both clock times. With `calendar=` (`vietquant lake ingest --calendar`), the quality check of each fetch uses that calendar: intraday gaps follow its trading sessions, and daily bars are dated one way for the whole fetch and the stored bars next to it: by their local day with a local midnight ending the session before (17:00 UTC for Vietnam), by their local day with a midnight opening the session, or by their UTC date, whichever puts them on the most distinct trading days with the fewest days skipped; the coverage record of the fetch uses the same reading (see [the lake](lake.md)).

**Partial last bar in lake ingest.** `ingest_bars(..., partial_last_bar=...)` and `vietquant lake ingest --partial-last-bar POLICY` act when a provider's table carries `last_bar_partial=True`. `warn` (the default) stores every row exactly as before and issues a warning; `allow` does the same silently; `drop` stores all but the last bar; `raise` raises `PartialBarError` before storing that fetch. Except for `raise`, the fetched range is not marked covered, so the next run fetches it again and the upsert replaces the forming bar with its final values. The per-symbol report has `partial_last_bar`. Providers without bars (`ssi-vn`, `dnse-vn`) are refused with a `LakeError`.

**Command line.** `vietquant vndata reference|flows PROVIDER METHOD [args] [--out F] [--format csv|json]` prints or writes a table (`--out F` also writes `F.cite.json`; a `.parquet` name writes Parquet); `vndata snapshot PROVIDER METHOD [args] --root DIR [--name N] [--key K]` stores a `ReferenceStore` snapshot; `vndata cite F` prints the stored citation and, for Parquet files and snapshot directories, checks the content hash. `PROVIDER` is `ssi-vn` or `dnse-vn`; dates are `YYYY-MM-DD`; `--on`, `--symbols` and `--board` cover `index_members`, `price_limits`, `status` and `volume_profile`. Usage errors exit 2, provider failures (including undocumented methods) exit 1.

## Export backtest results

```python
run = vq.run_backtest_config(config)
tables = run.tables()          # equity, weights, orders, fills, trades, positions
tables["equity"].to_parquet("equity.parquet")
```

| Table | Columns |
|---|---|
| `equity` | ts, equity, cash, benchmark, gross_exposure, net_exposure, returns, drawdown |
| `weights` | ts, symbol, weight (long format) |
| `orders`, `fills` | One row per order or fill, with status, prices, quantities and fees. |
| `trades` | Round trips: entry, exit, holding period, P&L; `entry_symbol` is the ticker the trade was opened in. Trades are paired across the run's `position_events` (seeded positions, splits, bonus issues, ticker changes, rights subscribed, dividends reinvested): prices are per share held at the exit, and cash paid for a fraction of a share counts in the trade's P&L. |
| `positions` | Open positions at the end of the run. |

`vietquant data export-backtest` writes the same tables from the command line.
