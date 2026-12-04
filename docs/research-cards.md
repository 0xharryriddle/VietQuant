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
  "id": "ask-c194f78d7870",
  "kind": "ask",
  "title": "Is there a January effect?",
  "lang": "en",
  "question": "Is there a January effect?",
  "hypothesis": "Mean daily return in January is higher than on all other days.",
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
      "fingerprint": "1fb1c4e41354ab8807183010fc8007f5c3ab3a910fec0015c4e5d24da0db2190",
      "period": "2019-01-01 to 2022-06-13"
    },
    "dataset": "ds_1fb1c4e413",
    "seed": 7,
    "config_hash": "cd12a3f9928ac258298525ea4e767c02bf6ed2d17488b735fb1c7a2f78e8f33a",
    "code_version": "0.3.1",
    "command": "vietquant ask 'Is there a January effect?' --lang en --seed 7 --days 1260"
  },
  "result_sha256": "c194f78d78701c81a18eb600a13fbf465e6f0701e9f6f9103c6364cce9ecd4de",
  "card_sha256": "c6251283d3f00cf212633b14d222097cb2d09e6387172b1307304324beaadc24"
}
```

(abridged; a real card lists every metric, limit and series.) The card above is the real output of
`vietquant ask "Is there a January effect?" --card january.json`.

| Field | Meaning |
| --- | --- |
| `kind` | `ask`, `recipe`, `study`, `backtest`, `fund`, `video`, `training`, `search`, `factor`, `portfolio`, `event_study`, `bench`, `feed` |
| `metrics[]` | `key`, `label`, `value`, `unit` (`pct` is a fraction: `0.0123` is 1.23%; also `pp`, `number`, `int`, `ratio`, `bps`, `vnd`, `usd`, `days`, `years`, `text`), `decimals`, `context`, `headline` |
| `evidence.trials` | `{"n": trials counted, "budget": limit or null}` |
| `evidence.deflated_sharpe`, `evidence.pbo`, `evidence.psr` | probabilities in `[0, 1]` or `null` |
| `evidence.lookahead_audit` | `pass`, `fail` or `not_run` |
| `evidence.lockbox` | `sealed`, `opened` or `not_used` |
| `evidence.findings[]` | `{id, severity: high\|medium\|low, title, fix}` from the backtest diagnostics |
| `evidence.n_obs`, `evidence.reproducible` | observations; `true`/`false` when a rerun was compared |
| `provenance` | `data` (`source`, `fingerprint`, `period`), `dataset`, `seed`, `config_hash`, `code_version`, `command`, `pack` and `pack_name` (data pack hash and name when a pack was used) |
| `provenance.config` | for backtests: the lab config (`data`, `strategy {name, params}`, `account`, `costs`) so a paper config can be rebuilt from the card |
| `cost` | wall and CPU seconds, `trials`, `llm_calls`, `llm_tokens` |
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

```text
$ vietquant card verify tampered.json   # the claim was edited
FAIL tampered.json: result_sha256 does not match the question, claim, metrics or evidence; card_sha256 does not match the card
# exit status 1
```

`verify` exits 0 when every card is intact and 1 when any was edited.

## Reproduce

```bash
vietquant card reproduce january.json
```

`reproduce` first verifies the card, then reads `provenance.command` and reruns it **in-process** into a temporary
directory. It never runs a shell: the line is split with `shlex` and parsed by a small parser that accepts only

* `vietquant ask …`
* `vietquant recipes run ID …`
* `vietquant quickstart …`
* `vietquant lab backtest CONFIG …`
* `vietquant fund run SPEC …` and `vietquant fund demo …`

and compares `result_sha256` with the card's. Exit status: 0 same, 1 different or tampered, 2 unusable input.

```text
$ vietquant card reproduce jan.json
{
  "ok": true,
  "result_sha256": "c194f78d78701c81a18eb600a13fbf465e6f0701e9f6f9103c6364cce9ecd4de",
  "expected": "c194f78d78701c81a18eb600a13fbf465e6f0701e9f6f9103c6364cce9ecd4de",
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
page, at most four headline figures carry their context, the verdict is a word and never a colour alone, no script runs
and nothing is fetched. Numbers use `1.234,5` in Vietnamese and `1,234.5` in English.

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

A valid hash proves that the card was not edited after it was written and that a rerun gives the same numbers. It does
not prove that the method is right, that the data is real, or that the result will hold. Cards of synthetic data say
so in `limits`. Badges derived from a card live in `vietquant.card.badge`.
