# Data engineering

This page shows how to move market data in and out of VietQuant, check its quality and export results. The core runs on the standard library. Parquet, SQL and DataFrame support needs the `data` extra:

```bash
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.2"   # pandas, polars, pyarrow, duckdb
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
```

`inspect_bars` reads raw rows, so a broken row becomes an issue instead of an exception. It infers the bar frequency per symbol unless you pass `frequency=`.

| Issue kind | Detected when |
|---|---|
| `duplicate`, `unsorted` | A `(symbol, ts)` pair repeats, or timestamps go backwards. |
| `invalid_ohlc`, `nonpositive_price`, `negative_volume` | High/low do not bound open/close, a price is ≤ 0, or volume is negative. |
| `gap` | Bars are missing. Daily data assumes a Monday–Friday calendar unless the symbol trades on weekends. |
| `outlier_return` | A log return is extreme against the symbol's own median absolute deviation, or exceeds 50%. |
| `stale_price`, `zero_volume` | A price repeats with no trading, or a bar has zero volume. |

`report.symbols` and `report.coverage` give per-symbol and per-month summaries. The `dataset` dashboard (`--html`, or **Data → Inspect** in the app) puts them all on one page.

## CLI

```bash
vietquant data inspect bars.csv --html quality.html   # exit 1 if error-severity issues exist
vietquant data convert bars.csv bars.parquet
vietquant data resample bars.parquet weekly.parquet --rule 1w
vietquant data query "SELECT symbol, count(*) n FROM read_parquet('bars.parquet') GROUP BY 1"
vietquant data export-backtest examples/lab/backtest_trend.json --out results --format parquet
```

Use `inspect` as a pipeline gate: it exits `1` when it finds error-severity issues and `2` on unreadable input.

## Point-in-time universe and fundamentals

Two biases make most backtests look better than the strategy was:

- **Survivorship.** Picking symbols from today's listings or today's index members means the strategy never held a stock that later failed, was delisted or dropped out of the index. `vietquant.data.universe.Universe` answers "who was listed (or in the index) on this date?"; spells are half-open, `[start, end)`.
- **Announcement lag.** A quarter's earnings are known weeks after the period ends, and are sometimes restated later. Joining by period end hands the strategy numbers nobody had yet. `vietquant.data.fundamentals.FundamentalStore` returns only what had been announced by the decision time.

Listings CSV, `symbol,market,start[,end[,delist_value[,reason]]]`. `end` is the first day the symbol is *not* listed; `delist_value` is the per-share cash paid at the final `end` (empty = last close, `0` = total loss). A venue transfer is two rows, and only the final row may carry `delist_value`:

```csv
symbol,market,start,end,delist_value,reason
AAA,vn.hose,2020-01-01,,,
BBB,vn.hose,2020-01-01,2024-02-01,0,bankrupt
CCC,vn.hnx,2020-01-01,2024-01-20,,transfer
CCC,vn.hose,2024-01-20,,,
```

Memberships CSV, `index,symbol,start[,end]`, same half-open spells. Load both with `universe_from_csv(listings, memberships)` (or `load_listings_csv` / `load_memberships_csv`). Dates are ISO `YYYY-MM-DD`, values are `Decimal`, and a malformed row raises `ValueError` naming its line.

Fundamentals CSV, `symbol,field,period,value,available_at[,revision]`: `period` is the fiscal period end, `available_at` the announcement instant as an ISO timestamp **with** a UTC offset, `value` an exact `Decimal`. A restatement is another row for the same period with a later `available_at`:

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

`audit_lookahead(rows, store=None)` checks decision rows `(symbol, ts, field, value, available_at)` after the fact and returns a `LookaheadViolation` for each value used before its source `available_at`. With `store=` it also flags `"unsourced"` rows whose value and `available_at` match no stored record.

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

**Ratios (`vietquant.features.fundamental_ratios`).** Records store discrete quarters under the VAS item ids; `ytd_to_quarterly` converts cumulative statements. All functions take `(store, symbol, at)` and use only records with `available_at <= at`: `ttm`, `roe`, `roa`, `gross_margin`, `operating_margin`, `net_margin`, `debt_to_equity`, `leverage`, `current_ratio`, `interest_coverage`, `nim`, `eps_ttm`, `pe`, `pb`, `fundamentals_snapshot`, `ratio_series`. Without feed announcement dates, `build_records(rows)` assumes the legal deadline of Circular 96/2020/TT-BTC art. 14 (20 days after the quarter, 30 for parent companies, 45 reviewed, 90 audited annual; `FilingLags` is configurable, compliance per issuer (not verified against the source)).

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
| `trades` | Round trips: entry, exit, holding period, P&L. |
| `positions` | Open positions at the end of the run. |

`vietquant data export-backtest` writes the same tables from the command line.
