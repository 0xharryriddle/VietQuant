---
title: "Quantitative research you can check"
description: "VietQuant is a Python toolkit for quantitative research that others can check. Each question ends in a sealed Research Card with its evidence, limits and two hashes."
hide:
  - navigation
---

<div class="vq-home" markdown>

# VietQuant

<p class="vq-lede">A Python toolkit for quantitative research that you can check. You ask a question; VietQuant
states a hypothesis and the rule that would reject it, runs the test, counts every configuration
it tried, and seals the answer in a <strong>Research Card</strong> with its evidence, its limits
and two hashes. Vietnamese market rules are built in, global markets are supported, and the
runtime uses the Python standard library only.</p>

<div class="vq-actions" markdown>
[Get started](getting-started.md){ .md-button .md-button--primary }
[Ask a question](ask.md){ .md-button }
[Research registry](https://0xharryriddle.github.io/VietQuant/research/){ .md-button }
[Evalbench leaderboard](https://0xharryriddle.github.io/VietQuant/leaderboard/){ .md-button }
[Tiếng Việt](vi.md){ .md-button }
</div>

</div>

## What an answer looks like

<div class="vq-example" markdown>
<p class="vq-example-label">Example verdict on one trading idea, not a status of VietQuant: the card printed by <code>vietquant quickstart</code></p>
<p class="vq-question">Question: Does the 20/50 SMA crossover work?</p>
<p class="vq-statement">On seeded synthetic data (seed 7, 756 days), SMA crossover 20/50 had a Sharpe
ratio of 0.72 and a maximum drawdown of −15.0%; after counting 3 trials, the deflated Sharpe
probability of the best configuration is 86% and the probability of backtest overfitting (PBO) is
88%, above the 50% bar, so the hypothesis is not supported.</p>
<p class="vq-verdict"><span class="vq-dot" aria-hidden="true"></span><strong>Verdict: the evidence does not
support this trading idea.</strong> Two bars were fixed before the run: a deflated Sharpe
probability of at least 95% after counting all 3 configurations, and a probability of backtest
overfitting (PBO) of at most 50%. This run reached 86% and 88%, so it fails both.</p>
<p class="vq-provenance">vietquant quickstart · recipe sma-20-50 · seed 7 · 756 days (755 daily returns) · 3 trials ·
result_sha256 71ca31929d39… · <a href="research/cards/recipe-71ca31929d39.html">open the full card</a></p>
</div>

The verdict is about the trading idea, not about VietQuant. A Sharpe ratio of 0.72 looks good
on its own, and a plain backtest report would stop there; once the three configurations tried
are counted, the evidence fails both bars written down in advance, so the card says so.
Every card ends in one of five verdicts: **supported** (the evidence meets the bars),
**not supported** (it fails them), **inconclusive** (the evidence cannot decide: the sample is
shorter than the minimum track record and only the deflated Sharpe bar is missed, there are too
few observations or events, or a required step did not run), **descriptive** (a measurement, no
hypothesis tested) or **refused** (a request for a buy, sell or hold recommendation or a price
forecast). Negative results are reported as plainly as positive ones; that is what makes the
positive ones worth reading.

## From a question to a card

```mermaid
flowchart LR
  Q["Question<br/>(Vietnamese or English)"] --> P["Plan<br/>hypothesis, data,<br/>rejection rule, steps"]
  P --> R["Run<br/>seeded data, your CSV<br/>or a data pack"]
  R --> C["Research Card<br/>claim, verdict, evidence,<br/>limits, cost, hashes"]
  C --> V["card verify<br/>card reproduce"]
  C --> G["registry, badges"]
  C --> D["products, signal feed"]
```

In text: a question becomes a plan, the plan runs on seeded data, your CSV or a data pack, and
the run ends in a Research Card that can be verified, reproduced, added to a registry or turned
into a product.

1. **Plan.** `vietquant ask` turns a question into a falsifiable hypothesis, the data it needs and
   a rejection rule, before anything runs. A rule-based planner does this offline; a language
   model can propose plans too, and VietQuant validates them strictly.
2. **Run.** The engine applies the market's rules (HOSE price bands, lots, T+2 settlement,
   fees and taxes, or the rules of a global venue), records every trial in a study, and audits
   for look-ahead.
3. **Seal.** The card holds the one-sentence claim built from the computed numbers, the verdict
   (`supported`, `not_supported`, `inconclusive`, `descriptive` or `refused`), the evidence, the
   limits and the cost. `result_sha256` covers what must reproduce exactly; `card_sha256` covers
   the whole card.
4. **Check and use.** Anyone can verify the hashes, rerun the command, add the card to a
   registry, or turn it into a thread, an article, a video brief or, for a backtest card, a
   paper-trading config.

<figure markdown>
![The Research Card from the quick start](assets/site/card-light.webp#only-light){ loading=lazy }
![The Research Card from the quick start](assets/site/card-dark.webp#only-dark){ loading=lazy }
<figcaption>The same card as a self-contained HTML page (<code>vietquant card render</code>). Every
number traces to the run, and the limits section says what the result does not show.</figcaption>
</figure>

## Quick start

VietQuant needs Python 3.11 or later. It is not on PyPI yet; install a release from GitHub.

=== "pip"

    ```bash
    pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
    vietquant quickstart --lang en --out quickstart   # writes quickstart/card.json, card.md, card.html
    vietquant card verify quickstart/card.json        # recomputes both hashes
    ```

=== "uv"

    ```bash
    uv tool install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
    vietquant ask "Is there a January effect?" --lang en --card january.html
    vietquant recipes list                  # 76 classic questions, ready to run
    ```

=== "Python"

    ```python
    from vietquant.ask import ask

    result = ask("Does momentum survive 30 bps of costs?", lang="en", seed=7)
    print(result.card.verdict, result.card.claim)
    result.card.write("momentum.html")
    ```

=== "AI agent (MCP)"

    ```bash
    vietquant mcp --study research --max-trials 200 --toolsets core,research,ask   # stdio MCP server for Claude, Codex, Cursor
    vietquant agent install --target claude      # playbooks that teach the agent the rules
    ```

    Every backtest an agent runs is a counted trial, the budget is enforced, and the lockbox
    stays sealed until opened once. See [AI agents (MCP)](mcp.md) and [agent skills](agent-skills.md).

Next: [Getting started](getting-started.md) installs the app and walks through the CLI, and
[Tutorial 1](tutorials/01-first-backtest.md) writes a first backtest config by hand.

## What is in the box

| Area | What you get | Start here |
|---|---|---|
| Research Cards | Claim, verdict, pre-registered rule, evidence, limits, cost and two hashes; render to text, Markdown, HTML, JSON; verify and reproduce | [Research Cards](research-cards.md) |
| Ask and recipes | Questions in Vietnamese or English to a checked plan and a card; 76 classic questions as data; `research-auto` keeps one budget across many hypotheses | [Ask](ask.md), [Recipes](recipes.md) |
| Honest backtesting | Bar and tick engines with HOSE, HNX, UPCoM and VN30F rules, global venues, costs, financing and settlement; diagnostics that rank what is wrong with a result | [Tutorial 9](tutorials/09-vietnamese-market.md), [Orders](orders.md), [Strategy audits](strategy-audit.md) |
| Tick level and crypto perpetuals | A tick, L2 and L3 simulator with two clocks, queue position and latency, calibrated from recordings; Hyperliquid and Binance USD-M feeds and testnet brokers with a kill switch; order-flow alpha studies; market making on one venue priced from another, paper-traded on live feeds and audited; a Telegram bot that runs, watches, tunes and A/B-tests sessions; a Rust quoting core | [HFT](hft.md), [Cross-venue](cross-venue.md), [Crypto alpha](crypto-alpha.md), [Telegram bot](bot.md) |
| Search accounting | Studies that count every trial, deflated Sharpe, PBO, Reality Check, SPA, a lockbox that opens once; the Trap Bench of fifteen known backtest traps | [Studies](studies.md), [Trap Bench](trapbench.md) |
| Data | Sources with licence and point-in-time notes, content-hashed data packs, a Parquet lake, macro series as of a date, a point-in-time news store and event studies | [Data catalog](data-catalog.md), [Data packs](data-packs.md), [News](news-events.md) |
| Models and features | Leakage-safe features, Alpha158 and Alpha360, labels, purged cross-validation, regimes, portfolio optimisers, reinforcement learning with 15 environments | [Features](features.md), [Model validation](model-validation.md), [RL](rl.md) |
| Quant mathematics | Option pricing by characteristic functions, SVI and SABR, realized volatility and jump tests, Hawkes processes, optimal market making and execution, copulas and tail risk, bonds and yield curves, short-rate models, credit risk, VaR backtests, exotic and FX options, ARIMA and VAR | [Quant mathematics](quant-math.md) |
| Hedge-fund simulation | Strategy pods, a platform with drawdown ladders, investor terms, fees, equalisation, gates, and an investor report | [Hedge fund](hedge-fund.md) |
| AI agents and data for models | An MCP server with 47 tools, agent skills, Evalbench, an LLM training-data builder, a fine-tune example, Hugging Face publishing | [MCP](mcp.md), [Evalbench](evalbench.md), [Training data](training-data.md) |
| Post-training and evals | 46 public quant, finance and business benchmarks with pass@k, paired checkpoint comparison and CI gates; one reward for TRL, verl, OpenRLHF and `verifiers`; rejection sampling; decontaminated RL data from benchmark train splits | [Post-training](post-training.md), [Evals](evals.md) |
| Products from evidence | Threads, articles, video briefs, paper configs and pitches made from a card; a hash-chained signal feed with a track record; four one-person business playbooks | [Products](products.md), [Signal feed](signal-feed.md) |
| Trust | A research registry with a static site, mechanical badges, a plugin index checked by hash and SSH signature | [Registry](registry.md), [Badges](badges.md), [Marketplace](marketplace.md) |
| Learning | An eighteen-lesson course in Vietnamese and English with graded exercises; 30 tutorials that run end to end | [Course](learn.md), [Tutorials](tutorials/01-first-backtest.md) |
| Strategy map and study path | Thirteen strategy families with formulas, sources, evidence on costs and decay, and where each lives in the layers; one practitioner's crypto HFT principles in his own words, mapped to tools; a seven-stage path from mathematics to production | [Atlas](atlas.md), [HFT playbook](hft-playbook.md), [Curriculum](curriculum.md) |
| Interfaces | A local web app in Vietnamese and English, offline HTML dashboards, Studio reports, an R package | [App](app-vietnamese.md), [Visualization](visualization.md), [R](r.md) |

## Facts, and where they come from

<div class="vq-facts" markdown>

| Fact | Value | Source |
|---|---|---|
| Tests passing in the release gate | 11,195 (484 skipped) | `./verify.sh` with the RL, data and R extras, macOS, 2026-12-04 |
| Runtime dependencies | 0 | `dependencies = []` in `pyproject.toml`; extras are optional |
| Recipes | 76 | `vietquant recipes list` |
| Cards in the public registry | 154 | `vietquant registry verify --registry public/registry` |
| MCP tools | 41 | `tools/list` of `vietquant mcp` |
| Evalbench v1 items | 316 | `vietquant evalbench info` |
| Data sources in the catalog | 76 | `vietquant data catalog` |
| Tutorials | 30 | this site |

</div>

The test count is a local run, and GitHub Actions now runs the same gate on Linux and macOS for
Python 3.11 to 3.13. Benchmarks against other frameworks are in the [Trap Bench](trapbench.md)
and [performance](performance.md) pages, with the commands that produce them.

## Published evidence

<div class="vq-pair" markdown>

<figure markdown>
[![The research registry](assets/site/registry-light.webp#only-light){ loading=lazy }![The research registry](assets/site/registry-dark.webp#only-dark){ loading=lazy }](https://0xharryriddle.github.io/VietQuant/research/)
<figcaption><a href="https://0xharryriddle.github.io/VietQuant/research/">Research registry</a>: 154 sealed
cards, re-hashed when the site is built. Most recipes end <em>not supported</em> on synthetic
data, and one calendar effect passes by chance: the registry is a lesson in multiple testing
(<a href="https://github.com/0xharryriddle/VietQuant/blob/main/public/README.md">why</a>).</figcaption>
</figure>

<figure markdown>
[![The Evalbench leaderboard](assets/site/leaderboard-light.webp#only-light){ loading=lazy }![The Evalbench leaderboard](assets/site/leaderboard-dark.webp#only-dark){ loading=lazy }](https://0xharryriddle.github.io/VietQuant/leaderboard/)
<figcaption><a href="https://0xharryriddle.github.io/VietQuant/leaderboard/">Evalbench leaderboard</a>:
316 graded items in Vietnamese and English. The tuned 0.5B model leads at 22.8%, but it was
trained on VietQuant's own exercise bank, so the gain is not general skill
(<a href="evalbench.md#published-results">details</a>).</figcaption>
</figure>

</div>

More pictures: the [gallery](gallery.md) of dashboards, charts and reports.

## What VietQuant is not

- **Not investment advice.** Cards and products state statistical results with their limits;
  advisory wording is linted out of everything VietQuant writes.
- **Not live execution by default.** Backtests and paper sessions are simulations. Live
  adapters exist, and the [live trading](live.md) guide says what they do and do not guarantee.
- **Not a sandbox.** Plugins are ordinary Python running in the VietQuant process.
- **Not a data vendor.** VietQuant does not redistribute licensed data; data packs describe
  files by hash and export only what a licence allows.

## All documentation

--8<-- "README.md:3:"

## Cite and license

VietQuant is released under the Apache License 2.0. To cite it, use
[`CITATION.cff`](https://github.com/0xharryriddle/VietQuant/blob/main/CITATION.cff). Changes are
listed in the [changelog](https://github.com/0xharryriddle/VietQuant/blob/main/CHANGELOG.md), and
releases are on [GitHub](https://github.com/0xharryriddle/VietQuant/releases).
