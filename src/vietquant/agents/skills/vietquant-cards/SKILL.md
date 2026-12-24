---
name: vietquant-cards
description: Read, verify, reproduce and publish VietQuant Research Cards. Use when handed a card (.json, .md or .html), asked whether a result can be trusted, asked to rerun or compare a result, or asked to share findings in a registry or a report.
license: Apache-2.0
compatibility: Needs the vietquant command. Verification and reproduction run offline.
---

# Research Cards

A Research Card is the unit of output of VietQuant: one question, one claim, the hypothesis stated before the run, the verdict, headline figures with context, the evidence, the limits, the provenance and the cost. Cards are written as `.json`, `.md` or `.html`; the Markdown and HTML forms embed the JSON, so any of them can be verified.

## Read

```bash
vietquant card show card.html
```

`show` prints a terminal summary and whether the hashes are intact.

Read in this order: `claim` and `verdict`, then `hypothesis`, then `evidence` (trials, deflated Sharpe, PBO, look-ahead audit, lockbox, findings), then `limits`, then `provenance` and `cost`. The `vietquant-research` skill explains each evidence key. Quote the claim as written; do not strengthen it.

## Verify

```bash
vietquant card verify card.json
```

Two hashes make a card checkable:

- `result_sha256` covers everything that must reproduce exactly: question, hypothesis, claim, verdict, metrics, evidence and provenance (without `code_version` and `command`).
- `card_sha256` covers the whole card except `cost` (wall time varies by machine) and the hash fields.

A valid hash proves the card was not edited after it was sealed. It does not prove the claim or the method is right. In `.md` and `.html` files the hashes cover the embedded JSON, so `verify` also compares the visible title, claim and verdict with it and fails when they differ. A failed check (exit 1) means the card is unusable until it is regenerated; never repair hashes by hand. `verify` takes several files at once.

```bash
vietquant card check card.json
```

`check` runs nothing and reports each part on its own: integrity, whether the recorded command can be replayed (parsed, not run), whether the claim agrees with the card's figures where it uses a phrasing VietQuant writes (`contradicted`, `partly_checked` or `unchecked`; the rest of the wording is never checked), whether the evidence contradicts itself (more trials than the recorded budget, or a `supported` verdict with `evidence.eligibility` `blocked`), and the lockbox state the card reports about itself. It exits 1 for a self-contradicting card, which earns no badge at any level. Do not describe an `unchecked` or `partly_checked` claim as verified. Over MCP, `card_verify` returns the same report as `assessment`; its `ok` covers only the hashes and, for a `.md` or `.html` path, the visible text.

## Reproduce

```bash
vietquant card reproduce card.json
vietquant card render card.json --format html --out card.html
```

`reproduce` reads `provenance.command`, reruns it in process into a temporary directory and compares `result_sha256`. Only an allow-list of commands is rerun (`ask`, `recipes run`, `quickstart`, `lab backtest`, `fund run`, `fund demo`), never a shell; add `--root DIR` when the card read a CSV. A recorded `--seed` is used as written, `--seed 0` included. Exit 0 means the same inputs gave the same numbers; 1 means a different result or a tampered card, and the difference is the finding; 2 means the card cannot be rerun here. Other cards (for example a benchmark card) record their command so you can run it yourself; a recorded command is not evidence that it reproduces.

## Trust badges

`verified` (shown as *checked*): sealed, hashes valid, trials counted, a strategy card carries deflated Sharpe, PBO and a passed look-ahead audit, limits stated, no advisory wording, a command `card reproduce` can replay (parsed, not run), no contradiction between the claim and the card's figures where the claim uses a phrasing VietQuant writes, and no contradiction inside the evidence. It does not mean the claim is true or that anyone reran the card. `reproduced`: an independent rerun with a matching result hash is on record, on a card that does not contradict itself. `lockbox`: the sealed card reports that its one-shot lockbox was opened on a frozen configuration; the report is the card's own. A badge says what was checked mechanically. Indexes written before badge policy `vietquant.badges/2` keep their old badges; `vietquant registry policy` shows what the current policy would change.

## Publish

```bash
vietquant registry add card.json --registry cards-registry --by "your name"
vietquant registry verify --registry cards-registry
vietquant registry list --registry cards-registry --badge verified
vietquant registry site --registry cards-registry --out site
```

The registry is a git-hostable directory (`cards/<id>.json` plus `index.json`); `site` builds a static website with no server. Before you publish:

1. `card verify` passes and the card states its limits.
2. The text has no buy, sell or hold call, price target or profit promise anywhere.
3. Data is described by pack hash, not copied, unless its licence allows redistribution (see `vietquant-data`).
4. The card's `provenance.command` runs on a clean machine with only public inputs.
5. The disclaimer stays: statistics on historical or simulated data, not investment advice.

## Compare cards

Compare `result_sha256` for equality, then `trials`, `deflated_sharpe` and `pbo` for strength. Two cards with different trial counts are not comparable on Sharpe alone. A refused card (`verdict: refused`) is a valid result: say why it was refused.
