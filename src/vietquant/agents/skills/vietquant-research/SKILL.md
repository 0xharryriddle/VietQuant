---
name: vietquant-research
description: Run trustworthy quantitative research with VietQuant. Use when asked to test a trading idea, backtest or evaluate a strategy or factor, search parameters, or read deflated Sharpe, PBO, trial counts, look-ahead audits or the lockbox. Produces a verified Research Card and declines buy, sell or hold advice.
license: Apache-2.0
compatibility: Needs the vietquant command (Python 3.11+). Commands that need no network use synthetic or local data.
---

# VietQuant research loop

VietQuant makes research honest by counting every attempt. Your job is to keep it honest: ask, read the card, verify it, report what it says, and nothing more.

## Rules that never bend

1. **Never trust the best run.** A Sharpe ratio is the maximum over everything tried. Report it only with the trial count and the deflated Sharpe probability.
2. **State the hypothesis and the rejection rule before the first run.** Write them down, then run once per idea. A rule that is changed after seeing results is a new trial.
3. **Count everything.** Every backtest, sweep point, factor and agent iteration is a trial. Do not delete or rerun to hide trials.
4. **Respect the budget.** Set `--max-trials` (for example 200). When it is spent, stop and report.
5. **Lockbox discipline.** Seal the final data once (`--seal YYYY-MM-DD`), develop only on the research view, open the lockbox once with one frozen configuration. A second open is refused; `force=true` contaminates the study and must be reported as such.
6. **No advice.** Results are statistics on historical or simulated data. Never write buy, sell or hold, price targets or profit promises; decline such requests and offer the statistics instead.
7. **Say what is simulated.** Costs, fills and rules are models. Use the market rules of the venue (see `vietquant-vn-market`) and dated rules for old periods.

## The loop

1. Write the question, the hypothesis and the rejection rule in one sentence each.
2. Run it:

   ```bash
   vietquant ask "Does a 20/100 moving-average crossover beat buy-and-hold on VN30 after costs?" --card card.json
   vietquant ask "..." --plan                  # print the plan and stop; run nothing
   vietquant recipes list
   vietquant recipes run <recipe-id> --card card.json
   ```

   `ask` plans a falsifiable hypothesis with its rejection rule, runs it on seeded synthetic data (or a CSV under `--root`) under a trial budget (`--max-trials`) and writes a Research Card. A question it cannot understand is refused with suggestions; rephrase, do not guess. Use `--plan` first when the question is expensive or ambiguous.
3. Verify before you read: `vietquant card verify card.json`. Exit 1 means the card was edited or its hashes do not match. `vietquant card show card.json` prints the summary.
4. Read the evidence in the order of [references/reading-evidence.md](references/reading-evidence.md): trials, deflated Sharpe, PBO, look-ahead audit, diagnostics, lockbox, costs.
5. Reproduce when the result matters: `vietquant card reproduce card.json` reruns the recorded command and compares `result_sha256`.
6. Report with the template below.

## Through MCP

Start the harness once per study. Every `backtest` call is then recorded as a trial before its result is returned.

```bash
vietquant mcp --study my-idea --max-trials 200 --seal 2024-01-01 --root ./bars
```

| Step | Tool |
| --- | --- |
| Rules and strategies | `markets`, `strategies` |
| Data | `dataset_synthetic`, `dataset_load_csv` (needs `--root`) |
| Run | `backtest`, `optimize`, `walk_forward`, `factor_eval`, `factor_mine`, `portfolio_optimize` |
| Check | `audit_lookahead`, `labels`, `analytics`, `budget`, `study_report` |
| Final test | `lockbox_open` (once, frozen configuration) |

Call `budget` before a search, `study_report` before you write a claim, and `audit_lookahead` before you believe any strategy result. A tool that would run many trials reserves them first and refuses, running nothing, when they do not fit.

From the shell, the same study is read with `vietquant study report my-idea`, `vietquant study show my-idea` and `vietquant study seal my-idea --start 2024-01-01`.

## Report template

> **Question:** one sentence. **Hypothesis / rejection rule:** as written before the run.
> **Result:** the card's claim, verbatim. **Trials counted:** N of budget B.
> **Deflated Sharpe probability:** p. **PBO:** q. **Look-ahead audit:** pass, fail or not run.
> **Lockbox:** sealed, opened or not used. **Findings:** every high-severity item and its fix.
> **Limits:** from the card. Historical statistics, not investment advice.

If the deflated Sharpe probability is below 0.95, the verdict is `not_significant`: say that the result is consistent with luck, not that the strategy "almost works".
