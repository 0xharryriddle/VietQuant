# Learn: an eighteen-lesson course

`vietquant learn` is a course in quantitative research with VietQuant and the Vietnamese market, in **Vietnamese (the default) and English**: ten lessons on research hygiene and the Vietnamese market, then eight on the mathematics and the market-making practice behind them. Each lesson is a concise Markdown page with commands you can run and an exercise set whose numbers are seeded from your student id and graded by VietQuant's own verifier. Everything is local and offline, and the data is synthetic.

| # | Lesson id | Topic |
|---|---|---|
| 1 | `returns` | Returns and compounding |
| 2 | `risk_drawdown` | Risk and drawdown |
| 3 | `sharpe` | The Sharpe ratio and its pitfalls |
| 4 | `lookahead_survivorship` | Look-ahead and survivorship bias |
| 5 | `multiple_testing` | Multiple testing and the deflated Sharpe ratio |
| 6 | `costs_vn_rules` | Costs and Vietnamese market rules (bands, ticks, T+2, fees from `vietquant.markets`) |
| 7 | `backtest_card` | Backtesting with VietQuant and reading a Research Card |
| 8 | `portfolio` | Portfolio construction |
| 9 | `options_basics` | Options basics (and VN30 futures) |
| 10 | `product_compliance` | From research to product, and compliance |
| 11 | `math_foundations` | Maths foundations: the error of an average and Monte Carlo sizing, covariance matrices and Cholesky, principal components, least squares, Newton's method and Kelly |
| 12 | `time_series` | Returns, the ACF, ARMA and stationarity, GARCH(1,1) and its half-life |
| 13 | `stochastic_calculus` | Brownian motion, Itô's lemma, geometric Brownian motion, why the drift is hard to estimate, risk-neutral pricing |
| 14 | `microstructure` | Spread, weighted mid and micro-price, order-flow imbalance, the Roll spread |
| 15 | `market_making` | Making versus taking, Avellaneda–Stoikov and GLFT quotes, markouts and adverse selection, fees against spread |
| 16 | `optimal_execution` | The square-root impact law and Almgren–Chriss |
| 17 | `hft_engineering` | Jeff Yan's engineering principles: Python first, latency measurement with matching-engine timestamps, units, strict and loose problems |
| 18 | `ab_vs_simulation` | When a historical simulation is enough, what only a live A/B test can measure, and how many blocks a live test needs |

Lessons 11 to 18 follow the staged path of VietQuant's research notes. The first ten lessons are a retail-quant hygiene course; these add the stages the notes found missing:

| Stage | Topic | Lessons |
|---|---|---|
| 0 | Mathematics | 11 |
| 1 | Statistics and time series | 12 (and 5 for multiple testing) |
| 2 | Derivatives and stochastic calculus | 13 (and 9 for option basics) |
| 3 | Portfolio and factors | 3, 8 (entry level; Kelly sizing in 11) |
| 4 | Microstructure, execution and market making | 6 (Vietnamese rules), 14, 15, 16 |
| 5 | Machine learning and research methods | 4, 5, 7, 18 (entry level; labelling, purged validation and the rest are in the [tutorials](tutorials/18-research-methods.md)) |
| 6 | Production HFT engineering | 17, 18 |

Stages 3 and 5 are still entry level in the course; the library under them is much deeper than the lessons.

## Use

```bash
vietquant learn list                       # lessons with your progress (Vietnamese)
vietquant learn lesson sharpe --lang en    # print a lesson as Markdown; id or number
vietquant learn exercise returns --student ann
vietquant learn exercise returns 1 --student ann --solution   # worked steps; not counted
vietquant learn submit returns 1 --student ann --answer "12,15%"
vietquant learn submit returns 2 --student ann --answer=-3.2%   # a leading minus needs =
vietquant learn submit returns 3 --student ann --answer-file answer.txt
vietquant learn progress --student ann
```

All commands take `--lang vi|en` and `--dir DIR`; the ones that need a student take `--student` (default `me`). `submit` exits 0 when the answer is correct and 1 otherwise; invalid input exits 2.

A question from lesson 15, with its worked steps (`--solution` marks the exercise as revealed; the numbers belong to student `ann`):

```bash
vietquant learn exercise market_making 4 --student ann --lang en --solution
```

```text
[market_making #4] Your resting order is hit: you sold at 3,353.40 (book bid 3,353.00 / ask 3,353.40, mid 3,353.20). One second later the mid is 3,354.00. What is the 1-second markout in basis points of the fill price? Use s·(mid_later − fill) / fill with s = +1 for a buy and −1 for a sell.
1. Capture = s·(mid_before − fill) / fill = 0.60 bps.
2. Drift = s·(mid_after − mid_before) / fill = -2.39 bps.
3. Markout = capture + drift = -1.79 bps.

Final answer: -1.79 bps
Answer with one line 'Final answer: …' (or just write the answer).
```

## Exercises and grading

- An exercise is one generator of `vietquant.training.tasks` (`vietquant training list` shows them all). Its seed is `sha256(student 0x00 lesson 0x00 number 0x00 generator)` modulo 2³¹, so a student always gets the same questions, different students get different numbers, and the Vietnamese and English versions of a question share the numbers.
- A response is graded by `vietquant.training.verify`: numbers within a stated tolerance (either language's decimal convention, `%`, scale words), choices, JSON objects (partial credit per key) and dates. If the text has no `Final answer:` or `Đáp án:` line, the whole text is read as the final answer.
- A wrong answer shows what was read and why it failed, never the solution. A correct one prints the worked steps.
- `--solution` prints the steps and marks the exercise *revealed*: it no longer counts as done.

### The exercises of lessons 11 to 18

Twenty-six generators were added to the bank for these lessons, and five that no lesson used before are now taught: `kelly_discrete`, `kelly_leverage`, `parametric_var_vnd` (lesson 11), `weighted_mid` (14) and `almgren_chriss_first` (16). Every key is computed by a VietQuant function from the numbers the question shows, and the test-suite checks each against a separate computation:

| Generator | Lesson | Key computed by |
|---|---|---|
| `mc_standard_error` | 11 | `std / √n`, the standard error of a mean |
| `cholesky_entry`, `pca_first_share` | 11 | `numerics.cholesky`, `numerics.eigh` |
| `sample_acf_lag`, `arma11_acf` | 12 | `stats.acf`, `stats.arma_acf` |
| `garch_next_vol`, `garch_half_life` | 12 | `stats.volatility.GarchModel` (`forecast`, `half_life`) |
| `gbm_fit_drift` | 13 | `synth.calibrate.fit_gbm` |
| `gbm_prob_above`, `gbm_interval_upper` | 13 | `numerics.special.normal_cdf`; `S₀·exp((μ − σ²/2)T + 1.96·σ√T)` with the z the question states |
| `roll_spread_est` | 14 | `features.microstructure.roll_spread` |
| `ofi_event` | 14 | `market.micro.order_flow_imbalance` |
| `as_quotes` | 15 | `rl.analytic.as_quotes` |
| `glft_half_spread`, `glft_skewed_quote` | 15 | `optimal.glft_asymptotic` |
| `maker_markout`, `maker_net_edge` | 15 | `hft.markout.markouts`, `hft.markout.adverse_selection` on a small tape built from the question |
| `sqrt_impact_cost` | 16 | `optimal.sqrt_impact` |
| `feed_latency_quantile` | 17 | `hft.calibrate.LatencyStats` |
| `queue_backlog`, `notional_ticks_lots` | 17 | `(rate × service − 1) × T`, the wait of a message arriving `T` seconds after the start (the message processed at `T` is `T × (1 − 1/(rate × service))` old); exact `Decimal` arithmetic on ticks and lots |
| `concept_strict_loose`, `concept_timestamp` | 17 | curated multiple-choice items |
| `ab_welch_t`, `ab_blocks_needed` | 18 | `ask.analyses.welch`; `⌈2·(1.96 + 0.84)²·σ²/Δ²⌉` in exact arithmetic, with the z values the question states |
| `concept_ab_vs_sim` | 18 | a curated multiple-choice item |

In Vietnamese a whole number of 1 or more with exactly three decimals (`1,376`) reads as a thousands separator, so these generators use two or four decimals where the key can exceed 1.

## Sources of the later lessons

Lessons 11 to 13 point to publisher and course pages that describe the contents of the books; formulas in them are standard definitions, not quotations. Lessons 14 to 18 quote Jeff Yan's public threads (the threadreaderapp mirrors) word for word, with the thread URL and date, and cite the papers they use by their arXiv or author pages: the micro-price (Stoikov), the price impact of order book events (Cont, Kukanov and Stoikov), the market maker's dilemma (Albers et al.), Avellaneda–Stoikov, and Guéant–Lehalle–Fernandez-Tapia. They are one practitioner's view of crypto markets in 2023, not rules for Vietnamese stocks, and a test checks that every thread a lesson cites is one the research notes record as read. The code blocks use synthetic data with seeded generators, so they print the same numbers every time; the claims they illustrate (a micro-price adjustment that follows the imbalance, a negative markout drift) hold by construction in that data and are an empirical question on yours.

## Progress

One file, `progress.json`, in the directory you give with `--dir`, or in `~/.vietquant/learn` when you give none. For each student, lesson and exercise it stores the number of attempts, the best score, and whether the exercise was answered correctly or revealed. There are no timestamps, so equal histories give equal bytes. The file is written atomically, and a damaged file is reported, not reset.

## The lessons are tested

The code blocks in the lessons are executed by the test-suite, in order, in a temporary directory, as a student would run them. A block fenced as `output` right after a code block states what it prints and is compared exactly. Vietnamese lessons are checked to be NFC with full diacritics, and both languages are screened with `compliance_issues` (prose outside code blocks). Lessons ship as package data under `vietquant/learn/lessons/{vi,en}/NN-slug.md`, with a front matter of `id`, `title`, `summary` and `exercises` (a comma-separated list of generator names).

## Honest limits

The exercises check arithmetic and concepts, not judgement. The lessons teach method and the Vietnamese rules built into VietQuant as of late 2026, and simulation results are not live execution. This is education, not investment, tax or legal advice.
