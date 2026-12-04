---
title: VietQuant
description: Quantitative research you can check. Every question ends in a sealed Research Card.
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

<p class="vq-statement">On seeded synthetic data (seed 7, 756 days), SMA crossover 20/50 had a Sharpe
ratio of 0.72 and a maximum drawdown of −15.0%; after counting 3 trials, the deflated Sharpe
probability of the best configuration is 86%, so the hypothesis is not supported.</p>
<p class="vq-verdict"><span class="vq-dot"></span>Verdict: not supported · rule fixed before the run: reject
below 95%</p>
<p class="vq-provenance">vietquant quickstart · recipe sma-20-50 · seed 7 · 755 observations · 3 trials ·
result_sha256 5e4b1fa4888c… · <a href="research/cards/recipe-5e4b1fa4888c.html">open this card</a></p>

<div class="vq-actions" markdown>
[Get started](getting-started.md){ .md-button .md-button--primary }
[Ask a question](ask.md){ .md-button }
[Research registry](https://0xharryriddle.github.io/VietQuant/research/){ .md-button }
[Evalbench leaderboard](https://0xharryriddle.github.io/VietQuant/leaderboard/){ .md-button }
[Tiếng Việt](vi.md){ .md-button }
</div>

</div>

The sentence above is the claim of a real card: the first thing `vietquant quickstart` prints. It
says *not supported* because the rule written before the run asked for a deflated Sharpe
probability of 95% after counting all three configurations, and the best one reached 86%. A
plain backtest report would have shown a Sharpe ratio of 0.72 and stopped there.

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
   registry, or turn it into a thread, an article, a video brief or a paper-trading config.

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
    pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.1"
    vietquant quickstart --lang en          # writes card.json, card.md, card.html
    vietquant card verify card.json         # recomputes both hashes
    ```

=== "uv"

    ```bash
    uv tool install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.1"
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
    vietquant mcp --toolsets core,research,ask   # stdio MCP server for Claude, Codex, Cursor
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
| Search accounting | Studies that count every trial, deflated Sharpe, PBO, Reality Check, SPA, a lockbox that opens once; the Trap Bench of ten known backtest traps | [Studies](studies.md), [Trap Bench](trapbench.md) |
| Data | Sources with licence and point-in-time notes, content-hashed data packs, a Parquet lake, macro series as of a date, a point-in-time news store and event studies | [Data catalog](data-catalog.md), [Data packs](data-packs.md), [News](news-events.md) |
| Models and features | Leakage-safe features, Alpha158 and Alpha360, labels, purged cross-validation, regimes, portfolio optimisers, reinforcement learning with 15 environments | [Features](features.md), [Model validation](model-validation.md), [RL](rl.md) |
| Quant mathematics | Option pricing by characteristic functions, SVI and SABR, realized volatility and jump tests, Hawkes processes, optimal market making and execution, copulas and tail risk | [Quant mathematics](quant-math.md) |
| Hedge-fund simulation | Strategy pods, a platform with drawdown ladders, investor terms, fees, equalisation, gates, and an investor report | [Hedge fund](hedge-fund.md) |
| AI agents and data for models | An MCP server with 41 tools, agent skills, Evalbench, an LLM training-data builder, a fine-tune example, Hugging Face publishing | [MCP](mcp.md), [Evalbench](evalbench.md), [Training data](training-data.md) |
| Products from evidence | Threads, articles, video briefs, paper configs and pitches made from a card; a hash-chained signal feed with a track record; four one-person business playbooks | [Products](products.md), [Signal feed](signal-feed.md) |
| Trust | A research registry with a static site, mechanical badges, a plugin index checked by hash and SSH signature | [Registry](registry.md), [Badges](badges.md), [Marketplace](marketplace.md) |
| Learning | A ten-lesson course in Vietnamese and English with graded exercises; 30 tutorials that run end to end | [Course](learn.md), [Tutorials](tutorials/01-first-backtest.md) |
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
