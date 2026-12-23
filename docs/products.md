# Products from a Research Card

A [Research Card](research-cards.md) answers one question with one sentence and the evidence behind it. `vietquant.products` turns that one record into five things you can publish or run:

| Product | Command | What you get |
|---|---|---|
| X thread | `vietquant product make card.json --as thread --out thread.txt` | Posts of at most 280 weighted characters with `(i/n)` counters and the disclaimer |
| Article | `--as article --out article.md` | Markdown: result, question and hypothesis, figures table, evidence, limits, method block |
| Video brief | `--as video-brief --out brief.json` | A `vietquant.video` brief (see [video](video.md)) built from the series stored with the card |
| Paper-trading config | `--as paper --out node.json` | A `vietquant live run` config that replays or paper-trades the card's strategy ([live](live.md)) |
| Research pitch | `--as pitch --out pitch.md` or `pitch.html` | Investor-style one-pager: claim first, evidence and trial count, limits, disclaimer |

The output format follows the `--out` suffix (`.json`, `.txt`, `.md`, `.html`); without `--out` the text is printed. The card must verify (`result_sha256` and `card_sha256` recomputed) or the command refuses.

```python
from vietquant.card import load_card
from vietquant.products import thread_from_card, article_from_card, pitch_markdown, pitch_html
from vietquant.products import video_brief_from_card, runtime_config_from_card, make_product

card = load_card("card.json")
posts = thread_from_card(card)            # list[str]
text = make_product(card, "pitch", fmt="html")
```

## What every product guarantees

- **Deterministic.** Equal card and options give equal bytes. No clock, no randomness, no network.
- **Numbers come from the card.** `fact_sheet_from_card` makes a Studio [`FactSheet`](studio.md): each metric and evidence figure is a typed fact (`pct`, `int`, `number`, `vnd`, ...), and each free text of the card (claim, question, hypothesis, labels, contexts, limits, finding titles, source names) is a text fact. The thread and article then pass the Studio number gate (`check_numbers`): a figure that is not a formatted fact of the card is rejected. The gate proves where a number comes from, not that the sentence around it is true, and a number written inside the card's own sentences (for example in the claim) is allowed because the card is hashed.
- **Compliance lint on every output.** `compliance_issues` runs on the thread, the article, the pitch, the video brief and the paper config. Advice or promise wording (`should buy`, `price target`, `guaranteed`, `nên mua`, `giá mục tiêu`, ...) raises `ProductError` listing each phrase; nothing is written.
- **Language.** The product language is the card's language (`vi` or `en`). `--lang` must equal it; a Vietnamese card gives Vietnamese products with `1.234,5` separators.
- **The disclaimer is always there.** Threads end with `Historical statistics, not investment advice.` (Vietnamese: `Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư.`), articles and pitches carry it too.

`as_of` (the data date shown in threads and articles) is the latest ISO date in `provenance.data.period`; pass `--as-of YYYY-MM-DD` when the card has no period. A card without either raises an error that names `as_of`.

## Thread and article

The thread has up to five blocks, each starting a new post: claim and verdict; headline figures with their context; evidence (trials counted, deflated Sharpe probability, probability of backtest overfitting, look-ahead audit, lockbox, observations, number of diagnostics); limits; the card id with the data date and the rerun command when it fits. Real output for the card made in [Making a card by hand](#making-a-card-by-hand):

```console
$ vietquant product make card.json --as thread
The crossover returned 39.1% over 249 bars; the benchmark returned 47.9%.
Verdict: Not supported. (1/5)

---

• Total return: 39.15% (benchmark 47.89%)
• Sharpe ratio: 2.11 (annualised)
• Maximum drawdown: −6.95% (2/5)

---

• Trials counted: 1
• Deflated Sharpe probability: not recorded
• Look-ahead audit: not run
• Lockbox: not used
• Observations: 249 (3/5)

---

Limits:
• Synthetic prices; no real market was tested.
• One configuration was run; no search. (4/5)

---

Card `backtest-4d5c7d2e954f` · Data to 6 Sep 2025
Rerun: `vietquant lab backtest lab.json`

Historical statistics, not investment advice. (5/5)
```

A figure the card does not record is printed as `not recorded`, never skipped. `--out thread.json` writes `{schema, card_id, card_sha256, lang, posts}`.

The article uses `studio.writer.article_markdown`, so it has the standard method block (card id, seed, config hash, data hash, code version) that the Studio bundle verifier does not number-check.

## Video brief

`video_brief_from_card` needs series to draw. It reads, in this order:

1. one artifact `{"kind": "brief", "data": {...}}` (a complete brief), or
2. artifacts `{"kind": "series", "id", "name", "unit", "role", "source", "points": [["2025-03-03", 100.0], ...]}`, where exactly one has `role: "subject"` (an optional `benchmark` is allowed), or `"path": "equity.csv"` (columns `date,value`) or a `.json` list of pairs, with an optional `sha256` that must match the file.

Relative paths resolve against the card's folder. A card with neither raises:

```console
$ vietquant product make card.json --as video-brief --out brief.json
vietquant: error: video brief: the card stores no series. Add artifacts of kind 'series' (id, name, role 'subject' for one of them, points [[YYYY-MM-DD, value], ...] or a CSV/JSON path) or one artifact of kind 'brief', or rerun the card's command with an option that stores the equity curve
```

The brief is validated by `parse_brief` (no look-ahead, sorted dates, known sources). When the card's data source says `synthetic`, the card's source is named `Synthetic data, Research Card …`, so the video says so. Options: `--template` (default `explainer`), `--platform`, `--theme`, `--target-seconds`.

## Paper-trading config

`runtime_config_from_card` needs a **backtest** card whose `provenance.config` is the lab config that produced it (`data`, `strategy {name, params}`, `account`, `costs`). It writes a node config for [`vietquant live run`](live.md):

- Without a provider it replays the card's `data.synthetic` or `data.csv` through the event runtime (`mode: backtest`, simulated venue). The strategy becomes `bar:<name>` with the same params, fees come from `costs`.
- With `--provider binance --symbols BTCUSDT --instruments BINANCE:BTCUSDT` it paper-trades that provider's public bars (`mode: paper`, simulated fills; see [providers](providers.md)).
- It never writes `mode: live` and never sets `i_understand_this_sends_real_orders`. The description says the fills are simulated.

The replay config reproduces the lab backtest. Running the card made below through both engines:

```console
$ vietquant product make card.json --as paper --out node.json
wrote node.json
$ vietquant live run node.json
mode: backtest   events: 750
orders: 20 {'accepted': 1, 'filled': 18, 'rejected': 1}   fills: 18
cash: 42870.42284   equity: 139145.67284   fees: 925.04716
```

These are the totals of [Tutorial 12](tutorials/12-paper-trading.md) (equity 139,145.67284 from 100,000), because the card carries that tutorial's config.

## Research pitch

The pitch is research material for a reader who decides whether to read further, not an offer. In order: title; the claim in large type; one line with the verdict and the **trials counted**; the disclaimer in a bordered notice; what was tested (the question and, when the card has one, the hypothesis, stated before the run); the headline figures with context; the evidence (trials, deflated Sharpe, PBO, audit, lockbox, diagnostics; `not recorded` plus a line saying the figures are unadjusted for multiple testing when the card does not count trials); **what this does not show** (the card's limits, before the recipe); the other figures; how to reproduce it and the two hashes; the disclaimer again.

The HTML page is one file: the design tokens of `viz/assets/dashboard.css` ([design](design.md)) in both themes, no script, no remote font, no image, every card text escaped. The verdict is a word, never a colour alone.

## Making a card by hand

Until your install writes cards from `vietquant ask` or `vietquant lab`, this script turns a real `lab backtest` summary into the card used above. It runs offline:

```python
# lab_card.py: python lab_card.py lab.json summary.json card.json
import json, sys
from vietquant.card import Metric, ResearchCard

lab = json.load(open(sys.argv[1]))
summary = json.load(open(sys.argv[2]))
perf = summary["performance"]
card = ResearchCard(
    kind="backtest",
    title="SMA 10/40 crossover on three synthetic stocks",
    question="Does a 10/40 moving-average crossover beat buy and hold on this data?",
    hypothesis="The crossover's total return exceeds the benchmark's.",
    claim=(f"The crossover returned {perf['total_return']:.1%} over {perf['periods']} bars; "
           f"the benchmark returned {perf['benchmark_return']:.1%}."),
    verdict="not_supported" if perf["total_return"] <= perf["benchmark_return"] else "inconclusive",
    metrics=(
        Metric("total_return", "Total return", perf["total_return"], "pct", 2,
               f"benchmark {perf['benchmark_return']:.2%}", True),
        Metric("sharpe", "Sharpe ratio", perf["sharpe"], "number", 2, "annualised", True),
        Metric("max_drawdown", "Maximum drawdown", perf["max_drawdown"], "pct", 2, "", True),
    ),
    evidence={"trials": {"n": 1, "budget": None}, "n_obs": perf["periods"],
              "lookahead_audit": "not_run", "lockbox": "not_used", "deflated_sharpe": None},
    limits=("Synthetic prices; no real market was tested.", "One configuration was run; no search."),
    provenance={"data": {"source": "synthetic (vietquant lab)", "fingerprint": "",
                         "period": "2025-01-01/2025-09-06"},
                "seed": 7, "command": "vietquant lab backtest lab.json", "config": lab},
).sealed()
card.write(sys.argv[3])
```

```bash
vietquant lab backtest lab.json > summary.json   # lab.json: the config of Tutorial 12
python lab_card.py lab.json summary.json card.json
```

## Honest limits

- A clean compliance lint does not make a text lawful. It is a phrase list (see [studio](studio.md)); the publisher remains responsible, and [the playbooks](playbooks/newsletter.md#compliance-in-vietnam) say what needs a licence.
- The number gate treats the card's own sentences as facts. If a card writer typed a wrong number into the claim, the product repeats it; a matching self-hash alone does not rule out editing and resealing.
- A paper-trading config is a simulation. Fills come from a model of the book, not an exchange.
- The pitch states what the card states. It cannot add evidence the card lacks.
