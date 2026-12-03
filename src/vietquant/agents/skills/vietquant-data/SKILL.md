---
name: vietquant-data
description: Find, describe and use market data with VietQuant while respecting licences and point-in-time rules. Use when choosing a data source, loading or inspecting bars, building or verifying a data pack, fetching Vietnamese reference tables, or when a question involves restated, delisted or late-announced data.
license: Apache-2.0
compatibility: Needs the vietquant command. Provider commands need network access and credentials in environment variables.
---

# VietQuant data

VietQuant never ships licensed data and never writes credentials. Describe data by content hash, date it as it was known, and check the licence before you share anything.

## Pick a source

```bash
vietquant data catalog                      # every source: auth, terms, redistribution, dating
vietquant data catalog --kind prices        # filter by kind (prices, macro, filings, news, ...)
vietquant data catalog --source ssi-vn      # one entry in detail
vietquant data catalog --json
```

Read the entry before using a source: how values are dated point-in-time, the licence and terms URL, and whether redistribution is allowed (`check terms` means nobody has verified it; treat that as not allowed).

## Check a file before research

```bash
vietquant data inspect bars.csv --frequency 1d --json     # duplicates, gaps, bad bars; exit 1 on errors
vietquant data inspect bars.csv --frequency 1d --html quality.html
```

The file needs a `ts` (or `timestamp`) column plus `symbol`, `open`, `high`, `low`, `close` and `volume`. Fix or drop what it reports before any backtest. Do not silently forward-fill gaps.

## Packs: describe data by hash

A data pack (`pack.json`) lists files with SHA-256, rows, period, symbols and a licence per file. It describes data; it does not redistribute it.

```bash
vietquant data pack build my-pack bars/ --root . --source ssi-vn --redistribution "check terms" --out pack.json
vietquant data pack verify pack.json --root .            # exit 1 on mismatch or missing files
vietquant data pack show pack.json
vietquant data pack export pack.json --out share/ --skip-restricted   # copies only files whose licence allows it
```

Put the pack's `pack_sha256` in the Research Card (`provenance.pack`) so a reader can check they hold the same bytes.

## Vietnamese reference tables

```bash
vietquant vndata reference ssi-vn price_limits --on 2026-03-11 --symbols VNM HPG
vietquant vndata reference ssi-vn index_members --on 2020-06-30
vietquant vndata snapshot ssi-vn listing --root snapshots/
vietquant vndata cite snapshots/
```

`cite` prints the source and terms stored next to a table or snapshot; keep it with anything you publish. Providers need network access and credentials from environment variables; never paste a key into a file, a command line or a card.

## News as of a time

News items carry `published_at` and `captured_at`; a query "as of" a time sees only what had been captured by then, so a backtest cannot read a headline before it existed.

```bash
vietquant news ingest headlines.jsonl --db news.db --source vnexpress --lang vi --tz Asia/Ho_Chi_Minh
vietquant news query --db news.db --as-of 2026-12-03 --tickers VNM --json
vietquant news fetch https://example.com/feed.xml --db news.db
```

`news fetch` is the only command that uses the network: one explicit URL, with a timeout and a size cap. Use an item's `captured_at`, not its `published_at`, as the time you could have known it.

## Point-in-time rules

- **Membership as of the date.** A backtest of an index uses the members on each rebalance date, including stocks later removed or delisted. A delisted holding is closed at its delisting value (0 for bankruptcy), not dropped.
- **Announcement date, not period end.** Join fundamentals on the date the figure became public (`available_at`, an as-of join). Joining on the quarter end sees earnings weeks early.
- **Restatements.** Use the value as it was known at the decision time; keep revision history (`vietquant asof`, `vietquant replay`) rather than the latest figure.
- **Rules as of the date.** Settlement, lots and order types changed over time; use the dated rulebook (`vietquant markets vn.hose --on 2021-06-01`).
- **Price units.** Vietnamese feeds usually quote stocks in thousands of VND (25.35 means 25,350 VND). Convert before applying tick or band rules.
- **Adjustments.** Say whether prices are adjusted for splits and dividends, and keep the unadjusted series for rule checks (bands and ticks apply to the traded price).

## Licences and sharing

1. Read `data catalog --source NAME` for the terms and the redistribution status.
2. Share the pack, the code and the card; share raw files only when the licence says `allowed`.
3. Credit the source in the card's `sources` list and keep the licence text with the data.
4. Personal data, credentials and licensed data stay out of code, tests, logs and docs. Test fixtures are synthetic.
