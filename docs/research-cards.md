---
description: "The Research Card: one self-checking record per question with a claim built from computed numbers, a verdict, the rule written before the run, evidence, limits and two hashes."
---

# Research Cards

A **Research Card** is the unit of output of VietQuant research: one self-checking record that answers one question
with one sentence and carries what a reader needs to trust or reject it. `vietquant ask`, `vietquant recipes run`,
`research-auto`, `lab backtest --card`, `fund run|demo --card`, `video export --card` and `training build --card` all
write cards ([ask.md](ask.md), [recipes.md](recipes.md)).

A card has:

* `claim`: one plain sentence in the question's language, made only of computed numbers;
* `verdict`: `supported`, `not_supported`, `inconclusive`, `descriptive` (no hypothesis was tested) or `refused`;
* `hypothesis` and, in `evidence.rejection_rule`, the rule that was stated before the run;
* `metrics`: at most four `headline` figures, each with its context, plus supporting ones;
* `evidence`, `limits`, `provenance`, `cost`, `artifacts`, `sources`, `tags`;
* two hashes, `result_sha256` and `card_sha256`.

## Schema (`vietquant.card/1`)

```json
{
  "schema": "vietquant.card/1",
  "id": "ask-d94189ed990c",
  "kind": "ask",
  "title": "[Synthetic data] Is there a January effect?",
  "lang": "en",
  "question": "Is there a January effect?",
  "hypothesis": "Mean daily return in January is higher than on all other days. Synthetic data only. This does not answer the question for any real security, sector or market named in it.",
  "claim": "On seeded synthetic data (seed 7, 1260 days), the mean daily return of “January” was 0.141% against 0.045% on all other days (p = 0.236 after adjusting for 1 bucket), so the hypothesis is not supported.",
  "verdict": "not_supported",
  "metrics": [
    {
      "key": "mean_inside",
      "label": "Mean return in bucket",
      "value": 0.00140825771990269,
      "unit": "pct",
      "decimals": 3,
      "context": "January",
      "headline": true
    },
    "…"
  ],
  "evidence": {
    "trials": {
      "n": 1,
      "budget": 1
    },
    "statistical_tests": 1,
    "deflated_sharpe": null,
    "pbo": null,
    "lookahead_audit": "not_run",
    "lockbox": "not_used",
    "n_obs": 1259,
    "findings": [],
    "rejection_rule": "Reject unless the one-sided Welch p-value (returns inside the bucket versus all other days) is below 0.05. Fewer than 10 observations in the bucket is inconclusive."
  },
  "provenance": {
    "data": {
      "source": "synthetic(seed=7)",
      "fingerprint": "b412b8c8bc5c5374665f6f935769afea37bf661b38b02265fac5bf4e396d0d60",
      "period": "2019-01-01 to 2022-06-13"
    },
    "dataset": "ds_b412b8c8bc",
    "seed": 7,
    "config_hash": "eac93743ee1d1b38775c12867d1ad65db94df9dfbf792902ce9b32201da99ba1",
    "code_version": "0.4.0",
    "command": "vietquant ask 'Is there a January effect?' --lang en --seed 7 --days 1260"
  },
  "result_sha256": "d94189ed990c0f7128113fd6ade1bc70a73f034bfd8e5ff0b6c6ac1b27a4a8f7",
  "card_sha256": "2f5c215e3c3ab75caefa1e717aec0aacd45c03f818bf8a45374501ccff74f31d"
}
```

(abridged; a real card lists every metric, limit and series.) The card above is the real output of
`vietquant ask "Is there a January effect?" --card january.json`.

| Field | Meaning |
| --- | --- |
| `kind` | `ask`, `recipe`, `study`, `backtest`, `fund`, `video`, `training`, `search`, `factor`, `portfolio`, `event_study`, `bench`, `feed` |
| `metrics[]` | `key`, `label`, `value`, `unit` (`pct` is a fraction: `0.0123` is 1.23%; also `pp`, `number`, `int`, `ratio`, `bps`, `vnd`, `usd`, `days`, `years`, `text`), `decimals`, `context`, `headline` |
| `evidence.trials` | `{"n": trials counted, "budget": limit or null}`; an `n` above the budget contradicts the card |
| `evidence.eligibility` | optional: `blocked`, `limited` or `eligible_within_record`; a `supported` verdict with `blocked` contradicts the card |
| `evidence.lookahead_audit` | `pass`, `fail` (the audit returned `biased`), `inconclusive` or `not_run`; absence of a test is not a pass |
| `evidence.lookahead_checked`, `lookahead_candidates`, `lookahead_scope` | optional; number checked, number eligible and `sampled`, `exhaustive` or `none`. Commission scenarios count separately. A pass does not cover unchecked or excluded times, hidden inputs or trial selection. |
| `evidence.deflated_sharpe`, `evidence.pbo`, `evidence.psr` | probabilities in `[0, 1]` or `null` |
| `evidence.deflated_sharpe_iid`, `autocorrelation`, `pbo_se`, `prob_oos_loss` | optional, on strategy cards of `ask` and recipes: the deflated Sharpe probability if returns were independent (`deflated_sharpe` is the lower of the two), the lag-1 autocorrelation the Sharpe tests used (0 when below 2/√T), the Monte Carlo standard error of `pbo` and the probability that the in-sample winner loses out of sample ([ask](ask.md)) |
| `evidence.lookahead_audit` | `pass`, `fail` or `not_run` |
| `evidence.lockbox` | `sealed`, `opened` or `not_used` |
| `evidence.findings[]` | `{id, severity: high\|medium\|low, title, fix}` from the backtest diagnostics |
| `evidence.n_obs`, `evidence.reproducible` | observations; `true`/`false` when a rerun was compared |
| `provenance` | `data` (`source`, `fingerprint`, `period`, and on a lab card that reads other files `inputs`: the SHA-256 of each, such as a corporate-actions or universe file, or `null` when one of them cannot be identified), `dataset`, `seed`, `config_hash`, `code_version`, `command`, `pack` and `pack_name` (data pack hash and name when a pack was used) |
| `provenance.config` | for backtests: the lab config (`data`, `strategy {name, params}`, `account`, `costs`) so a paper config can be rebuilt from the card |
| `cost` | wall and CPU seconds at millisecond precision in JSON, Markdown and HTML, `trials`, `llm_calls`, `llm_tokens` |
| `artifacts[]` | equity curves as `{"kind": "series", "id", "name", "unit", "role", "source", "points": [[iso_date, value], …]}` |

Floats are rounded to 12 significant digits and non-finite numbers are stored as `null`, so results hash the same on
every platform.

## Two hashes

* `result_sha256` covers everything that must **reproduce exactly**: kind, question, hypothesis, claim, verdict, metrics,
  evidence and provenance **without** `code_version` and `command`.
* `card_sha256` covers the whole card except `cost` (wall time varies between machines) and the hash fields.

The card `id` is `kind` plus the first 12 digits of `result_sha256`.

## Verify

```bash
vietquant card verify january.json january.html
```

```text
$ vietquant card verify jan.json
ok   jan.json
```

Editing any result field breaks both hashes; editing `command` or `code_version` breaks only `card_sha256`; `cost` is
free to differ.

In a `.md` or `.html` file the hashes cover the embedded JSON, not the text a reader sees. `verify` therefore also
compares the visible title, claim and verdict (and, in HTML, the page description) with the sealed card. A file that is
exactly this version's rendering says so; a file whose visible text differs elsewhere (a registry page, or a card
rendered by another version) passes with a note that the rest of the visible text is not checked; a visible title, claim,
verdict or description that differs from the sealed one fails:

```text
$ vietquant card verify edited.md   # the bold claim line was edited, the embedded JSON was not
FAIL edited.md: the visible claim differs from the sealed claim
# exit status 1
```

```text
$ vietquant card verify tampered.json   # the claim was edited
FAIL tampered.json: result_sha256 does not match the question, claim, metrics or evidence; card_sha256 does not match the card
# exit status 1
```

`verify` exits 0 when every card is intact and 1 when any was edited.

## Check

```bash
vietquant card check january.json
vietquant card check january.json january.html --json
```

`check` runs nothing. It reports each check on its own, as `vietquant.card.badge.assess` does:

* `integrity`: `sealed`, `unsealed` or `tampered`, and for `.md`/`.html` the `display` check above;
* `replay_supported`: whether `provenance.command` parses as one of the commands `reproduce` reruns (the command is
  parsed, never run), with `replay_inputs`, the local files a rerun would read;
* `claim`: `contradicted`, `partly_checked` or `unchecked`. Where the claim uses a phrasing VietQuant writes (a metric's
  label and figure, a figure against a bar, the verdict phrase), its numbers, signs, units, bars and verdict must agree
  with the card. The rest of the wording is never checked (`prose_unchecked` is always true);
* `evidence`: `contradictions` inside the evidence, comparing only fields the card records: more trials counted than
  the budget, impossible or inconsistent look-ahead counts, a pass with zero checks, or a `supported` verdict while `evidence.eligibility` is `blocked`;
* `contradicted`: whether the claim or the evidence contradicts the card. Such a card earns no badge at any level;
* `lockbox`: the state the card reports about itself, marked `self_reported`;
* the badges under the current policy ([Badges](badges.md)).

It exits 1 when a card is unsealed, tampered or contradicts itself, and 0 otherwise; a command that cannot be replayed
is reported, not treated as an error. The MCP tool `card_verify` returns the same report as `assessment`, next to the
hash check, and for a `.md` or `.html` path the `display` check; its `ok` covers the hashes and the display only.

## Reproduce

```bash
vietquant card reproduce january.json
```

`reproduce` first verifies the card, then reads `provenance.command` and reruns it **in-process** into a temporary
directory. It never runs a shell: the line is split with `shlex` and parsed by `vietquant.card.command.parse_command`,
the same parser `check` and the badges use, which accepts only

* `vietquant ask …`
* `vietquant recipes run ID …`
* `vietquant quickstart …`
* `vietquant lab backtest CONFIG …`
* `vietquant fund run SPEC …` and `vietquant fund demo …`

and compares `result_sha256` with the card's. Exit status: 0 same, 1 different or tampered, 2 unusable input.

The hash belongs to the code that made the card. A later version that corrects a statistic or rewords a sentence gives
another hash for the same command, and `problems` then names both versions; install the version in
`provenance.code_version` to compare like with like.

Options are passed on as recorded. A recorded `--seed` is used as written, `--seed 0` included; only a command without
`--seed` falls back to that command's default (7 for `recipes run` and `quickstart`). A card whose command is not on the
list, or carries an option the parser does not know, is refused before anything runs. That a command parses
(`replay_supported`) says the card can be rerun here; only `reproduce`, or a reproduction recorded in a
[registry](registry.md), says that a rerun gave the same result.

```text
$ vietquant card reproduce jan.json
{
  "ok": true,
  "result_sha256": "d94189ed990c0f7128113fd6ade1bc70a73f034bfd8e5ff0b6c6ac1b27a4a8f7",
  "expected": "d94189ed990c0f7128113fd6ade1bc70a73f034bfd8e5ff0b6c6ac1b27a4a8f7",
  "command": "vietquant ask 'Is there a January effect?' --lang en --seed 7 --days 1260",
  "problems": []
}
```

From Python: `vietquant.cli.card.reproduce_card(card)` returns `{"ok", "result_sha256", "expected", "command",
"problems"}`. A card that fails its own hash check is not rerun. `lab backtest` and `fund run` commands are rerun from
the current directory, so keep the config file where the card says it is. For `--csv` and `--pack` cards the current
directory is the allowed root (add more with `--root`), and the pack hash in `provenance.pack` is checked again because
the rerun loads the pack and records its hash in the result.

## Render

```bash
vietquant card render january.json --format html --out january.html   # or md, json
vietquant card show january.json                                       # terminal summary
```

Markdown embeds the card JSON in an HTML comment and the HTML page embeds it in a
`<script type="application/vnd.vietquant.card+json">` block, so `vietquant card verify` reads both and the hashes still
verify. The page uses the design tokens of `viz/assets/dashboard.css` ([design.md](design.md)): the claim opens the
page, recorded study eligibility appears by the verdict, at most four headline figures carry their context, no script runs
and nothing is fetched. Numbers use `1.234,5` in Vietnamese and `1,234.5` in English. The recorded command appears under
"Rerun command" only when `reproduce` can rerun it; any other command appears under "Recorded command (not rerun by
vietquant card reproduce)", and `card show` labels it the same way.

## `--card` on other commands

| Command | Card kind | Verdict |
| --- | --- | --- |
| `vietquant lab backtest CONFIG --card OUT` | `backtest` (equity and benchmark series, `provenance.config`) | `descriptive` |
| `vietquant fund run SPEC --card OUT`, `fund demo --card OUT` | `fund` (net performance, NAV series) | `descriptive` |
| `vietquant video export BRIEF --out DIR --card OUT` | `video` (scenes, duration, audit counts) | `descriptive` |
| `vietquant training build RECIPE --out DIR --card OUT` | `training` (records per family) | `descriptive` |

These cards describe a finished run: no hypothesis was tested, one configuration was run and nothing corrects for
overfitting, and they say so in `limits`. `OUT` ends in `.json`, `.md` or `.html`; `--lang vi` writes the card in Vietnamese
where the command has that option.

From Python: `vietquant.card.adapters.card_from_lab_payload`, `card_from_fund_report`, `card_from_video_bundle` and
`card_from_training_build`; `vietquant.card.Meter` measures wall time, CPU time, trials and language-model tokens.

## Honest limits

A matching self-hash checks consistency, not authorship: anyone can edit and reseal a card. Compare with a trusted earlier digest. Matching results are demonstrated only
by rerunning it, and only for the commands `reproduce` accepts. Neither proves that the claim's wording is right, that the
method is right, that the data is real, or that the result will hold. Cards of synthetic data say so in `limits`. Badges
derived from a card, and the report of what was and was not checked, live in `vietquant.card.badge`
([Badges](badges.md)).
