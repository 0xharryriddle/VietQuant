# News and events

`vietquant.news` is a point-in-time news store, ingest from files, an event study that turns news into a [Research Card](research-cards.md), and a bridge to the [video](video.md) pipeline. Everything is standard library; examples here use synthetic data.

```bash
vietquant news ingest feed.xml items.jsonl --db news.db --lang vi --tz Asia/Ho_Chi_Minh
vietquant news fetch https://example.com/rss.xml --db news.db       # the only command that uses the network
vietquant news query --db news.db --as-of 2026-12-03 --tickers VNM
vietquant news stats --db news.db --as-of 2026-12-03
vietquant news event-study --db news.db --as-of 2026-12-03 --data bars.csv --out card.json
vietquant news brief --db news.db --series bars.csv --as-of 2026-12-03 --out brief.json
```

## The store

SQLite (`NewsStore`). Each item has `id`, `headline`, `summary`, `source`, `url`, `published_at`, `captured_at`, `tickers`, `lang` and `sha256`.

- **Two clocks.** `published_at` is when the publisher says the item appeared. `captured_at` is when it entered your store. `query(as_of=T)` returns only items with `captured_at <= T`, so an article indexed next week is invisible to a question asked today. An item cannot be captured before it was published. A bare date as `--as-of` means the end of that UTC day.
- **Dedupe.** Two items are duplicates when their *normalised headline* and *normalised source* match and they were published within `--dedupe-hours` (default 24) of each other. Normalisation is NFC, case folding, punctuation removal and whitespace collapsing; Vietnamese diacritics are kept, so different words stay different. The first capture wins; a later copy with a corrected summary is dropped, not merged. Ids are hashes of headline, source and publication time, so re-ingesting a file adds nothing.
- **`sha256`** hashes the content (not `captured_at`), so the same article captured on two machines has one hash.
- Times are stored as fixed-width UTC text (`2026-12-03T09:30:00.000000Z`). A time without a UTC offset is rejected unless you name the zone (`--tz Asia/Ho_Chi_Minh`).

The store cannot prove that a `captured_at` is true: it is the wall clock of the ingesting process, or the value you pass with `--captured-at` when loading an archive.

## Ingest

`news ingest FILE...` reads, by suffix or `--format`:

- **JSONL / CSV** rows: `headline` (alias `title`), `published_at` (aliases `published`, `date`), `source`, and optionally `summary` (`description`), `url` (`link`), `tickers` (a list, or text separated by commas, semicolons, `|` or spaces), `lang`, `captured_at`. Unknown fields are errors. The fields `id` and `sha256` are accepted and ignored, so `news query --json` output can be re-ingested.
- **RSS 2.0, RSS 1.0 and Atom 1.0** feed files. The source is `--source` or the feed title; HTML in titles and summaries is reduced to text. An entry without a publication date is rejected; the capture time is never used in its place.

Other options: `--tickers VNM,FPT` tags every item; `--match-tickers VNM,FPT` tags items whose headline or summary mention a ticker as a whole word; `--lang` is the default language, else the feed's declared language, else a documented heuristic (Vietnamese-only letters such as `đ`, `ơ`, `ư`, `ă` or a tone mark below or above the letter give `vi`, otherwise `en`). By default the first bad row aborts the run and nothing is stored, naming the row; `--skip-invalid` stores the valid rows and lists the rejected ones.

**XML safety.** A DOCTYPE declaration, and therefore every entity declaration, is refused before the document is interpreted, which closes entity-expansion attacks. `xml.etree` is used with a builder that raises on a DOCTYPE.

**Network.** Nothing reads the network except `vietquant news fetch URL`, which sends one `GET` to an `http://` or `https://` address with a timeout (`--timeout`, default 15 s), a size cap (`--max-bytes`, default 2 MiB; larger responses are refused, not truncated) and a `VietQuant-news/<version>` user agent, then ingests the feed. Error messages leave out the query string because it may hold a key. VietQuant does not crawl, schedule or log in; the publisher's terms govern what you may keep or share.

Feeds fetched with `news fetch` on 2026-12-04, all ingested with no rejected row: VnExpress Kinh doanh (`https://vnexpress.net/rss/kinh-doanh.rss`, 60 items), CafeF Thị trường chứng khoán (`https://cafef.vn/thi-truong-chung-khoan.rss`, 50), Vietstock Cổ phiếu (`https://vietstock.vn/830/chung-khoan/co-phieu.rss`, 20), MarketWatch Top Stories (10) and Federal Reserve press releases (`https://www.federalreserve.gov/feeds/press_all.xml`, 20). Publishers change their feeds without notice, so this is a record of one day, not a guarantee.

## Event study

`news event-study` asks whether events (news items) come with abnormal returns. For each event it fits an expected return on an estimation window, measures abnormal returns `AR = R - E[R]` in windows around day 0, sums them into cumulative abnormal returns (CAR) and tests whether the average CAR differs from zero.

```bash
vietquant news event-study --db news.db --as-of 2026-12-03 --data bars.csv \
    --market VNINDEX --windows 0:0,0:1,0:5 --out card.json
vietquant news event-study --events events.jsonl --data bars.csv --model mean --out card.md
vietquant news event-study --db news.db --as-of 2026-12-03 --pack pack.json --lang vi --out card.json
```

Events come from the store (each item with a ticker that is a symbol of the data, captured by `--as-of`, optionally filtered by `--tickers`) or from `--events FILE`, JSONL or CSV with `symbol`, `published_at` and optional `id`, `label`. `--as-of` is required with `--db`, and bars after it are cut off before anything is computed.

### Conventions

- **Event time is `published_at`.** Bars carry their close time; the return of a bar is its close-to-close return.
- **Day 0** follows `--convention`:
  - `next_close` (default): the first bar that closes strictly after `published_at`. A holder could have traded at that close. If the news appeared *during* that session, the day-0 return also contains the part of the session before the news; at daily resolution this cannot be separated. The result is exact for news published outside trading hours and diluted for intraday news.
  - `following_close`: the bar after that one. Day 0 starts from a close that is already after the news, so it is strictly tradable and free of pre-news movement, but the rest of the publication session is not measured.
- **Windows** `A:B` are trading days relative to day 0 (`0:0`, `0:5`, `-1:1`). A window that starts before 0 is a leakage diagnostic, not a tradable result, and the card says so.
- **Estimation window** is `--estimation` returns (default 120) ending `--gap` (default 10) returns before the earliest day of any event window, so event returns never enter the fit. At least `--min-estimation` (default 60) usable returns are needed.
- **Models.** `market` (default): OLS `R = alpha + beta * R_m`; `R_m` is the `--market` symbol, or the equal-weighted mean of all *other* symbols in the data. `mean`: the mean return of the estimation window.
- **Dropped events.** Unknown symbol, no bar after the news, not enough history, a window past the end of the data, too few estimation returns, a missing return, or a window overlapping an earlier event of the same symbol (the earliest is kept) are dropped with their reason listed in the card's evidence. Nothing is imputed.
- **Point-in-time audit.** For every used event the study checks that day 0 closes after `published_at` (and, for `following_close`, that its starting close does too) and that the estimation window ends before the event window; `evidence.lookahead_audit` is `pass` only if all hold.

### Tests

Per window, over the events kept:

- **cross-sectional t**: `mean(CAR) / (std(CAR) / sqrt(N))`, `N - 1` degrees of freedom, two-sided. It uses the dispersion of CARs across events, so it tolerates event-induced variance. It assumes independent events and ignores estimation error.
- **sign test**: exact two-sided binomial test of `P(CAR > 0) = 1/2`, CARs equal to zero dropped.
- **date-clustered t**: the same t-test on CARs averaged by day 0. Events of different stocks on the same day share market shocks; when many events cluster on few dates, trust this one over the plain t.

The verdict uses the primary window (the first one, or `--primary`): `inconclusive` with fewer than `--min-events` (default 20) events or an undefined t; `supported` when its p-value is below `--alpha` (default 0.05) divided by the number of windows (Bonferroni); otherwise `not_supported`. The card counts the windows as the trials (`evidence.trials.n`).

### The card

Kind `event_study`, Vietnamese or English (`--lang`). It carries the hypothesis and rejection rule stated before the result, the claim, metrics (events used, mean CAR per window, t, p, sign-test p, date-clustered t), evidence (events given, used and dropped with reasons; per-window statistics; average abnormal return path; findings such as few events, clustered dates, overlapping estimation windows), limits ("coincidence is not causation", overlapping and clustered events, daily-bar resolution, model assumptions), and provenance (data fingerprint and period, `events_sha256`, config hash, exact command, `pack` when `--pack` is used). Same inputs give the same `result_sha256`. The result is a statistic about past data, never advice or a forecast.

```python
from vietquant.news.events import run_event_study, event_study_card, events_from_items
from vietquant.news.store import NewsStore

with NewsStore("news.db", create=False) as store:
    items = store.query("2026-12-03")
events, _ = events_from_items(items, data.symbols)
card = event_study_card(run_event_study(data, events, market="VNINDEX"), lang="en",
                        command="vietquant news event-study ...")
card.write("card.json")
```

## Brief for the video pipeline

`news brief --series bars.csv --as-of 2026-12-03 --out brief.json` builds a [video brief](video.md) from stored news and a bars file, validated with `vietquant.video.brief.parse_brief` before it is written:

- bars are the daily closes up to `--as-of` (the UTC date of the bar close is its day; two bars on one date is an error, resample first), `--symbol` is the subject (default: the only symbol), `--benchmark` adds a second series, `--days N` keeps the last N bars;
- news is what was *captured* by the end of `--as-of`, published since the series starts, tagged with the subject (or `--tickers`, or `--any-ticker`), in the brief's language (or `--any-lang`), the most recent `--max-news` (default 10, at most 40). Headlines are cut to 300 characters and summaries to 1000;
- `--data-source` is what the video cites for the bars. VietQuant cannot tell whether the bars are real: write "Synthetic data" there when they are not.

## Python API

`vietquant.news.store` (`NewsStore`, `make_item`), `vietquant.news.ingest` (`ingest_file`, `ingest_bytes`, `fetch_feed`), `vietquant.news.events` (`run_event_study`, `event_study_card`, `events_from_items`, `events_from_file`) and `vietquant.news.brief` (`build_brief`). Errors are `NewsError` and `StudyError`, which name the row, field or setting.
