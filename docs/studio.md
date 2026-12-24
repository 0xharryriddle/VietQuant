# Studio: publishable market research

`vietquant.studio` turns VietQuant analyses into finished content about the Vietnamese stock market: X threads and articles in Vietnamese and English, charts sized for X, TikTok photo carousels, and the facts behind every number. It is a top layer built on the framework (the regime model, analytics, VN market rules and data tables), and it publishes nothing on its own. Each run writes a *bundle* directory that you review and post by hand.

Four report kinds ship with it:

| Report | Command | What it says |
|---|---|---|
| Daily market report | `vietquant studio market DATA` | Breadth, ceiling and floor hits, % of stocks above MA20/50/200, one-year highs and lows, liquidity against its 20-session average, foreign net flows, sector returns, index volatility and the jump-model regime. |
| Myth check | `vietquant studio myth DATA NAME` | Tests a popular trading belief under Vietnamese trading rules and costs against random entries on the same days. |
| Index history | `vietquant studio history DATA [--index VNINDEX]` | Past drawdowns of 10% or more with their depth and recovery time, the largest one-session moves, a calendar of monthly returns and the current distance from the peak: historical context, no forecast. |
| Independent strategy review | `vietquant studio audit --trades … / --returns …` | Performance, significance after the number of strategies tried, robustness by year, regime and cost, and VN rule checks for a strategy's trades. |

[Tutorial 19](tutorials/19-studio-reports.md) runs them on the synthetic demo dataset.

## Statistics, not advice

The State Securities Commission of Vietnam has warned (notice of 17 April 2026) that publishing unlicensed analysis with buy, sell or hold recommendations breaches article 12(4) of the Securities Law. Studio is designed so its output stays on the statistics side of that line:

- every number in a post or article must come from the report's fact sheet; `check_numbers` rejects any other number, so a rewrite cannot invent a price target;
- a compliance lint rejects advisory phrases in both languages ("nên mua", "điểm mua", "giá mục tiêu", "should buy", "price target", …);
- every thread ends with the disclaimer *"Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư."* / *"Historical statistics, not investment advice."*, and every chart carries a short version in its footer;
- symbols appear only as data (for example the largest foreign net buyers of the day) and are labelled as such.

These checks catch common mistakes. They are not legal advice, and a passing bundle is not a guarantee that publishing it is lawful. Read what you publish.

## Data

Every report reads a `MarketDataset`: a panel (one row per session and stock: OHLCV in VND, the exchange reference price, ceiling and floor, foreign buy and sell value, venue, sector) and an index table. A dataset directory holds `panel.csv`, `indices.csv` and a `manifest.json` of SHA-256 hashes, so each published number can be traced to the exact bytes it came from; the first eight hex digits of the dataset hash are printed on every chart.

```bash
vietquant studio data demo --out data/demo                    # synthetic, offline
vietquant studio data fetch --source ssi --index VN30 \
  --start 2023-01-01 --end 2026-03-31 --out data/vn30         # SSI FastConnect Data (your keys)
vietquant studio data fetch --source dnse --symbols FPT,HPG,VNM \
  --start 2023-01-01 --end 2026-03-31 --out data/dnse         # DNSE (your keys)
vietquant studio data import export.csv --indices index.csv \
  --price-unit thousand_vnd --out data/mine                   # your own CSV export
```

- **Returns are corporate-action safe when the reference price is present.** Vietnamese exchanges lower the reference price on ex-rights days, so the adjusted close is chained as `adj_t = adj_{t-1} · close_t / ref_t`. Without `ref` the fallback `close / previous close` shows a false drop on every ex-date.
- **SSI** (`SSI_API_KEY`, `SSI_API_SECRET`) uses the FastConnect Data endpoints `securitiesByBoard`, `securitiesSummary` and `indexSummary`. **DNSE** (`DNSE_API_KEY`, `DNSE_API_SECRET`) supplies OHLCV only; the reference price is the previous close, bands come from the venue rules, and foreign columns are empty. Both clients were written from the providers' SDKs and documentation and tested against recorded-shape responses; they have not been run against the live services in this repository.
- **Numbers in your own CSV.** A comma is read only as a thousands separator (`1,234,500`). A Vietnamese decimal comma such as `25,5` stops the import with the row and column named, rather than being read as 255; write `25.5`. A thousands group never starts with 0 (`0,012` is refused), a return column takes no comma at all, and with `--price-unit thousand_vnd` a price such as `25,500` without a decimal point is refused as ambiguous. A share count (`volume`, `foreign_room`, `listed_shares`, a trade's `quantity`) written as Vietnamese grouping (`25.000`) is refused rather than read as 25, unless another cell of the column shows that its point is a decimal one (`1234567.000`). `foreign_room`, `listed_shares` and `quantity` must be whole numbers; `volume` may hold a fraction, as adjusted feeds do. A VND price column that is entirely below 1,000 and holds a fraction (`25.5`) or dot grouping (`25.500`) is refused, while `900.0` is read; a panel in thousands of VND loads with `--price-unit thousand_vnd`, and a trade log given to `studio audit` must be in VND.
- **Data terms.** Check your provider's terms before you publish derived content commercially. Free scrapers whose licence forbids commercial use are deliberately not supported.
- **Synthetic data is labelled.** `demo_dataset` is a seeded random universe with Vietnamese mechanics (three venues, ±7/10/15% bands, the tick grid, 100-share lots, ex-dividend reference adjustments, foreign flows). Reports built from it begin with "[Dữ liệu mô phỏng]" / "[Synthetic data]" and say so in the article. Its numbers describe nothing real.

## Bundles

```text
out/
├── thread.vi.txt          # posts separated by "-----", each headed "[i/n] length/280"
├── thread.en.txt
├── article.vi.md          # long form, ends with a "Method and data" block
├── article.en.md
├── charts/<name>.<lang>.png   # 16:9 images for X, needs the `[studio]` extra of `vietquant-agents`
├── carousel/<lang>/NN-<name>.jpg  # 1080×1920 TikTok photo-mode slides, in posting order
├── carousel/<lang>/slides.json    # the text visible on each slide, re-checked by verify
├── caption.<lang>.txt     # TikTok title (first line) and description with hashtags
├── facts.json             # every number, with its kind, labels and provenance
├── manifest.json          # SHA-256 of every file, data hash, code version
└── *.csv                  # report-specific tables (trades, daily series, rule violations)
```

Post lengths follow X's weighted count (twitter-text v3: Vietnamese letters with diacritics in U+1EA0–U+1EF9 count 2, URLs count 23), so a 280-character post is accepted as typed. Posts reference their images with markers such as `[ảnh: breadth (vi)]` for `charts/breadth.vi.png`; attach that PNG and delete the marker when you post. The marker is not written `breadth.vi` because X would turn that into a link (`.vi` is a web domain). X also links any other bare `name.tld` in a post, a ticker or file name followed by a country domain included; the length check counts such a link as 23 characters only when it is written with `http://` or `https://`, so check the posted length if your own edits add one.

`vietquant studio verify out/` re-hashes every file and re-runs the length, number, compliance and disclaimer checks on the stored text, so a post edited by hand or a swapped image is caught before publishing. The manifest is not signed: the hashes detect accidental edits, not a forger who also rewrites the manifest.

## Formats that travel

The images follow what measurably spreads for finance data on X and what TikTok's photo mode needs. Each choice and its evidence:

| Choice | Evidence |
|---|---|
| The chart title states the finding ("38 up, 15 down: best breadth in 12 sessions"), not a label. | The title is the part of a chart people look at first and recall most (Borkin et al., [via Tableau](https://www.tableau.com/blog/6-tips-to-design-charts-for-social-media)); a narrative title with annotations beat minimal charts in the study cited by the FT's John Burn-Murdoch ([GIJN/iMEdD](https://lab.imedd.org/en/from-data-to-storytelling-concept-and-design-tips-from-the-financial-times-john-burn-murdoch)). |
| One highlighted series, the rest grey; labels on the lines instead of a legend; callouts on the key points. | Burn-Murdoch: "minimise distraction, maximise contrast"; the Kobeissi Letter's most-viewed charts are annotated lines (1.9M views, 8.1× its usual post, per [ViralChart](https://viral-chart.com/charts/kobeissi-letter/nasdaq-futures-2026-11/)). |
| Small multiples, treemap market maps, tables of historical episodes, ranked bars. | Kobeissi's small multiples drew 1.5M views (6.5× usual, [ViralChart](https://viral-chart.com/charts/kobeissi-letter/stock-price-trends-2026-10/)); Social Capital's treemap of US stock losses drew 20× its usual likes ([ViralChart](https://viral-chart.com/charts/social-capital/)); Charlie Bilello's correction tables put today's drop in historical context ("the 34th correction above 5% since 2009", [ViralChart](https://viral-chart.com/charts/charlie-bilello/sp-500-corrections-2026-11/)). |
| A big number first, then concrete follow-on numbers. | ViralChart's reading of Kobeissi's small-multiples post: a share-of-index statistic, then a named count, then a total in dollars. |
| Source, date, data hash and disclaimer printed on every image. | Reshared images lose their post text ([Tableau](https://www.tableau.com/blog/6-tips-to-design-charts-for-social-media)); ViralChart flags missing source lines as the part not to copy. |
| Vietnamese board colours in the market map: green up, red down, amber unchanged, purple at the ceiling, cyan at the floor; index points contributed per stock. | The colour convention of Vietnamese price boards; "top stocks by index points contributed" is a standard chart in Vietnamese market recaps ([FiinTrade 2025 recap](https://fiintrade.vn/upload/RECAP/FiinTrade_TTCK_2025_Recap.pdf)). |
| TikTok carousels: 1080×1920 JPEG, at most 35 slides, title ≤ 90 and description ≤ 4000 UTF-16 units; nothing but a faint brand line in the bottom quarter, a margin on the right for TikTok's buttons, and slide 1 designed as the cover. | TikTok's Content Posting API limits ([summary](https://adaptlypost.com/blog/tiktok-photo-mode)); the caption bar and the icon column cover the bottom quarter and the right edge ([Carouscale](https://www.carouscale.com/en/tiktok-carousel-size)). |
| Myth-busting, comparisons, lists and series. | Finance posts that are saved and shared most on TikTok take these angles ([Viryze, 2026](https://viryze.com/blog/tiktok-finance-trends-2026)). |

These sources describe what spread for other accounts, often helped by a hot topic and a large audience; they are design guidance, not a promise of reach.

## Myth checks

`vietquant studio myths` lists the built-in beliefs:

| Name | Claim |
|---|---|
| `ceiling_follow_through` | A stock that closes at the ceiling keeps rising the next session. |
| `floor_rebound` | A stock that closes at the floor will rebound. |
| `golden_cross` | MA50 crossing above MA200 signals an uptrend. |
| `rsi_oversold` | RSI14 below 30 means the price will rebound. |
| `foreign_buy_streak` | Foreign net buying for 3 sessions in a row lifts the price. |
| `volume_breakout` | A 20-session high on double the average volume runs further. |

The trade model follows Vietnamese rules: a signal at the close enters at the next session's open; an open already at the ceiling counts as unfilled; shares settle T+2, so a position is held at least 3 sessions including the entry day (5 by default) and exits at the close; an exit day closing at the floor rolls to the next session. Costs are `markets.vn.EQUITY_FEES` (0.15% commission each way plus 0.1% sale tax). The literal, untradable claim (next close against the signal close) is reported separately.

Results are compared with random entries on the same days and in the same number (`--n-random` draws, a permutation p-value), with a date-clustered t statistic, a date block-bootstrap interval, the probabilistic and deflated Sharpe ratio of the equal-weight signal portfolio, and a yearly breakdown. Running several myths with `run_myths` adds Benjamini–Hochberg q-values. The verdict is one of *no evidence after costs*, *statistically supported*, *contradicted* or *sample too small to conclude* (fewer than 30 filled trades): a statement about past data, not a forecast.

A myth is a plugin: pass your own `Myth(name, claim_vi, claim_en, signal)` to `run_myth` or `build_myth_report`. `signal(history)` receives the dataset up to the signal day and returns the flagged symbols; supply the optional vectorised `flags` for speed.

## Independent strategy review

`vietquant studio audit` takes a trade log (`symbol, entry_date, exit_date, side, quantity, entry_price, exit_price[, fees]`) or a return series (`date, return[, benchmark]`), plus `--n-trials`, the number of strategy variants tried before this one. With `--data` it also checks every trade against the panel (lot size on HOSE and HNX, price inside the day's floor–ceiling band and low–high range, exit before T+2, short sales, fills exactly at the ceiling when buying or the floor when selling) and splits performance by the index regime.

The report covers performance (annualised return and volatility, Sharpe, Sortino, maximum drawdown and its duration, Calmar), trade statistics, significance (PSR, DSR with the declared trials, a bootstrap Sharpe interval, minimum track-record length), robustness (Sharpe by year and by regime, cost sensitivity at 1×, 2× and 3× fees and the break-even cost) and a list of findings. Without a dataset, Sharpe-type statistics use per-trade returns and the report says so.

Without a `benchmark` column, a return series is compared with the index change over the same periods: from the index close on or before the previous date to the close on or before the date, so a weekly or monthly series meets a weekly or monthly benchmark. A daily series (a median gap between dates under three days) is met date by date, each against the index session before it; a date the index does not list counts as no change, so the next change holds it whole. A weekly or monthly series has no benchmark for its first date or for a date after a gap (over 1.5 times the median gap in calendar days, which a week closed for a holiday also makes), whose length in periods is unknown; the two are compared without those dates and the report also shows the strategy over just the compared periods. The regime split is a description of the past: the jump model's two states are fitted on the whole index history of the dataset, and each session is classed by the previous session's label, which uses prices up to that close. It could not have been traded.

The periods per year of a return series come from `analytics.infer_periods_per_year`: 12 for monthly dates, 52 for weekly, and for daily dates 365 when they include both Saturdays and Sundays (a 24/7 market) and 252 otherwise; fewer than two dates fall back to 252. The DSR needs the variance of the per-period Sharpe ratios across the variants tried. A single log does not carry it, so by default the audit uses the sampling variance of the reported Sharpe as an approximation and says so (fact `dsr_basis` is `approximation`, plus a note). Pass `audit(..., sr_variance=...)` (or `build_audit_report`) with the real dispersion and the basis becomes `supplied`; the command line has no such option.

## Narrative and the optional LLM

The default text comes from deterministic templates: identical facts give identical posts. `--llm` sends each thread to an OpenAI-compatible chat endpoint configured with `VIETQUANT_LLM_BASE_URL`, `VIETQUANT_LLM_API_KEY` and `VIETQUANT_LLM_MODEL` for a stylistic rewrite. The rewrite goes through the same length, number and compliance checks, and a thread built from synthetic data must keep its "[Dữ liệu mô phỏng]" / "[Synthetic data]" label; if it fails, the template draft is kept, and the command prints the reason and records it in `facts.json`, not in the article. The API key is sent only in the `Authorization` header.

## Python API

```python
from vietquant.studio.panel import demo_dataset, MarketDataset
from vietquant.studio.market import build_market_report, market_facts
from vietquant.studio.myth import MYTHS, run_myth, run_myths, build_myth_report
from vietquant.studio.history import build_history_report, drawdown_episodes
from vietquant.studio.audit import audit, build_audit_report, load_trades, load_returns
from vietquant.studio.bundle import verify_bundle

dataset = demo_dataset()                      # or MarketDataset.load("data/vn30")
path = build_market_report(dataset, "out/market")
assert verify_bundle(path) == []
```

Lower-level pieces are reusable for your own report kinds: `facts.FactSheet` holds typed, bilingual facts; `writer.render` fills `{key}` templates from it; `textcheck.finalize_thread` numbers posts, adds the disclaimer and enforces every check; `formats` draws takeaway-titled images on the X, portrait and TikTok canvases; `carousel.finalize_caption` checks a TikTok caption; `bundle.write_bundle` writes and hashes the result, threads, charts and carousels alike.

## Installation

Studio is part of the `vietquant-agents` distribution. The text, facts and checks are standard library only. Charts need matplotlib, the `studio` extra; install it with both distributions from the same ref (see [Getting started](getting-started.md#install)):

```bash
pip install \
  "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@main" \
  "vietquant-agents[studio] @ git+https://github.com/0xharryriddle/VietQuant.git@main#subdirectory=packages/vietquant-agents"
```

Without it, reports are written without images and the bundle notes that charts were skipped.
