# Badges

A badge states what was checked mechanically on a Research Card. It is not a statement that the
claim is true, that the method is right, that the data is clean or that the result will hold on
new data. Three levels exist; each is a conjunction of named rules, and the rules are code
(`vietquant.card.badge.RULES`). This page embeds the rule tables generated from that code, and a
test keeps the two equal.

The rules belong to a versioned *badge policy*. `vietquant.badges/2` is current.
`vietquant.badges/1` is kept so that registry indexes written under it still read and verify
(see [Legacy policy](#legacy-policy-vietquantbadges1)).

## Rules

<!-- rules:start -->
| Level | Rule | Requirement |
|---|---|---|
| `verified` | `sealed` | The card is sealed and both of its hashes verify. |
| `verified` | `trials` | A card that tests a strategy counts its trials: `evidence.trials.n` is at least 1. |
| `verified` | `dsr_pbo` | A card that tests a strategy carries `deflated_sharpe` and `pbo`, both probabilities in [0, 1]. |
| `verified` | `lookahead` | A card that tests a strategy has `lookahead_audit` equal to `pass`. |
| `verified` | `limits` | `limits` has at least one non-empty statement. |
| `verified` | `no_advice` | Title, claim and limits contain no advisory or promise wording. |
| `verified` | `replay_command` | `provenance.command` parses as one of the commands `vietquant card reproduce` reruns. It is parsed, never run: this says the card can be rerun here, not that a rerun matched. |
| `verified` | `claim_consistent` | Where the claim uses a phrasing VietQuant writes (a metric's label and figure, a figure against a bar, the verdict phrase), it agrees with the card's metrics and verdict. The rest of the claim's wording is not checked. |
| `verified` | `evidence_consistent` | The evidence does not contradict itself: a whole-number `evidence.trials.n` is not above a whole-number `evidence.trials.budget`, and a `supported` verdict does not come with `evidence.eligibility` equal to `blocked`. Reported look-ahead counts must agree with the scope and a pass needs a nonempty check. Missing coverage is not inferred. |
| `reproduced` | `sealed_repro` | The card is sealed and both of its hashes verify. |
| `reproduced` | `consistent_repro` | The card does not contradict itself (the `claim_consistent` and `evidence_consistent` checks). A self-contradicting card earns no badge at any level, whatever else it passes, including a matching rerun or an opened lockbox. |
| `reproduced` | `reproductions` | At least one independent reproduction is recorded whose result hash equals the card's `result_sha256`; the reproducer is named and differs from the person who added the card. |
| `lockbox` | `sealed_lockbox` | Both hashes verify against this card, including its self-reported lockbox state. |
| `lockbox` | `consistent_lockbox` | The card does not contradict itself (the `claim_consistent` and `evidence_consistent` checks). A self-contradicting card earns no badge at any level, whatever else it passes, including a matching rerun or an opened lockbox. |
| `lockbox` | `lockbox_opened` | `evidence.lockbox` is `opened` and `provenance.config_hash` is set. This is the card's own report: the lockbox is one-shot in `vietquant.research.study`, but nothing here re-checks that it was opened once on a frozen configuration. |

What each level means:

- `verified`: Shown as *checked*. Mechanical checks of the card: its hashes, its trial accounting and honesty fields, a recorded command that `vietquant card reproduce` can rerun (parsed, not run), no contradiction between the claim and the card's own figures where the claim uses a phrasing VietQuant writes, and no contradiction inside its evidence. The rest of the claim's wording is not checked, and the level does not mean anyone reran the card.
- `reproduced`: Someone other than the author reran the card and got the same result hash, and the card does not contradict itself.
- `lockbox`: The sealed card, which does not contradict itself, reports that its held-out lockbox was opened once, on a configuration frozen beforehand. The report is the card's own and is not re-checked.
<!-- rules:end -->

The `verified` level keeps its name in files and commands (`registry list --badge verified`,
`by/badge-verified.html`), but pages and badge pictures show it as **checked** (`đã kiểm tra`),
because nothing in it verifies that the claim is true.

A card that does not test a strategy (a fund report, a video bundle, a training build) passes the
`dsr_pbo` and `lookahead` rules as not applicable. A card tests a strategy when its kind is
`backtest`, `study` or `search`, or when `evidence.strategy` is true.

## What is checked, and what is not

`vietquant card check` and `vietquant.card.badge.assess` report each part on its own instead of
folding it into a level. Nothing is run.

| Part | What it says | What it does not say |
|---|---|---|
| `integrity` | `sealed`: both hashes verify. `unsealed` or `tampered` otherwise. | That the content is right. In a `.md` or `.html` file the hashes cover the embedded JSON only; `display` compares the visible title, claim and verdict (and an HTML page's description) with it. |
| `replay_supported` | `provenance.command` parses as one of the commands `vietquant card reproduce` reruns, with options it knows. `replay_inputs` lists the local files a rerun reads. | That a rerun gives the same result, that a recipe id exists or that a file is present. The command is parsed, never run. |
| `reproductions` | Independent reruns on record in a registry whose result hash matched (`reproduced` badge). | Anything when no registry is consulted. |
| `claim` | `contradicted`, `partly_checked` or `unchecked`: where the claim uses a phrasing VietQuant writes, its figures, units, signs, bars and verdict phrase agree with the card (below). | The rest of the wording. `prose_unchecked` is always true: no claim is ever reported as verified, and no language model is asked. |
| `evidence` | `contradictions`: more trials counted than the recorded budget (`evidence.trials.n` above `evidence.trials.budget`, both whole numbers), inconsistent look-ahead coverage, or a `supported` verdict while `evidence.eligibility` is `blocked`. | That the trial count or the eligibility is right; a field the card does not record is not checked. |
| `contradicted` | True when the claim or the evidence contradicts the card. Such a card earns no badge at any level, whatever else it passes. | Anything about a card that does not contradict itself. |
| `lockbox` | The state the card itself reports (`not_used`, `sealed`, `opened`), with `self_reported: true`. The `lockbox` badge also needs the card sealed. | That the lockbox was opened once on a frozen configuration. Nothing outside the card records it. |

The claim check recognises three phrasings in English and Vietnamese and nothing else:

- a metric's label, where it first appears, followed by a number directly or after one or two
  linking words
  (`Sharpe ratio of 0.42`, `sụt giảm tối đa −19,2%`): the number must be that metric's value as
  displayed, with the same sign and unit (a `pct` metric is written with `%`), equal at the
  precision written;
- a number against a bar (`61%, above the 50% bar`, `86%, dưới ngưỡng 95%`): the two numbers as
  written must not break the stated relation (equal figures do not, since both are rounded), and
  when the number is a metric whose context names a bar (`bar 95%`), the bar must be that one;
- the verdict phrase (`so the hypothesis is not supported`, `nên giả thuyết không được ủng hộ`):
  it must name the card's verdict.

A claim such as "NAV increased by 20 percent." next to a metric labelled "Net return" follows none
of them and is reported as `unchecked`, whatever the metric says.

```bash
vietquant card check card.json card.html
vietquant card check card.json --json
```

`check` exits 1 when a card is unsealed or tampered, when its visible text contradicts its sealed
JSON, when its claim contradicts its own figures or when its evidence contradicts itself; replay
support and badges are reported, not enforced. The MCP tool `card_verify` returns the same report
as `assessment` next to its hash check, and for a `.md` or `.html` path the visible-text check as
`display`.

## What the registry adds

[The registry](registry.md) is where `reproduced` comes from. `vietquant registry reproduce`
reruns the card's command and appends the outcome to `reproductions.jsonl`: who, when, the
expected and the obtained `result_sha256`, and whether they matched. A reproduction counts once
per reproducer, and only when it is not by the person who added the card (`--by` of
`registry add`); that is what *independent* means here. The registry cannot check that a name is
a distinct person.

## Use in code

```python
from vietquant.card import load_card
from vietquant.card.badge import assess, badge_svg, evaluate

card = load_card("card.json")
badges = evaluate(card)
for level, badge in badges.items():
    print(level, badge.earned, badge.reasons)   # one reason per rule that failed

report = assess(card)
print(report.integrity, report.replay_supported, report.claim.status, report.lockbox)
print(report.contradicted, report.evidence_contradictions)   # claim or evidence against the card

svg = badge_svg("verified", earned=badges["verified"].earned, lang="en")
```

`evaluate(card, reproductions=..., added_by=..., policy=...)` takes the reproduction records of the
card and a policy (the current one by default); the registry passes them for you.
`assess(card, reproductions=..., added_by=...)` returns the report above, with `to_dict()` for
JSON.

## The picture

`badge_svg(level, earned=True, lang="en")` returns a small deterministic SVG, 22 px high. The
state is in the words (`checked` or `not checked`, `đã kiểm tra` or `chưa kiểm tra`; the lockbox
badge reads `lockbox opened, self-reported`), and an earned badge also has a filled right half and
a check mark, so colour is never the only cue. The file is self-contained and its colours are
fixed to the design tokens, because it is shown on pages VietQuant does not control.
`vietquant registry site` writes all six variants to `badges/`.

## Legacy policy (`vietquant.badges/1`)

Registry indexes written before `vietquant.badges/2` carry no `badge_policy` field and keep these
rules, so their bytes and badges stay as they were sealed and `vietquant registry verify` still
passes. The project's registry in `public/registry` is one of them. Eight of its cards earned
`verified` under this policy that the current policy withholds: the two benchmark cards record an
`evalbench run` command that `vietquant card reproduce` cannot rerun, and six recipe cards
(return autocorrelation, volatility clustering and the market volatility regime) count one trial
against a recorded budget of zero. `vietquant registry policy` previews such changes; `--apply`
rewrites only `index.json`. The site shows badges under the current policy.

<!-- legacy-rules:start -->
| Level | Rule | Requirement |
|---|---|---|
| `verified` | `sealed` | The card is sealed and both of its hashes verify. |
| `verified` | `trials` | A card that tests a strategy counts its trials: `evidence.trials.n` is at least 1. |
| `verified` | `dsr_pbo` | A card that tests a strategy carries `deflated_sharpe` and `pbo`, both probabilities in [0, 1]. |
| `verified` | `lookahead` | A card that tests a strategy has `lookahead_audit` equal to `pass`. |
| `verified` | `limits` | `limits` has at least one non-empty statement. |
| `verified` | `no_advice` | Title, claim and limits contain no advisory or promise wording. |
| `verified` | `command` | `provenance.command` is text that contains `vietquant`. It was neither parsed nor run, so a command `vietquant card reproduce` cannot rerun passed too. |
| `reproduced` | `sealed_repro` | The card is sealed and both of its hashes verify. |
| `reproduced` | `reproductions` | At least one independent reproduction is recorded whose result hash equals the card's `result_sha256`; the reproducer is named and differs from the person who added the card. |
| `lockbox` | `lockbox_opened` | `evidence.lockbox` is `opened` and `provenance.config_hash` is set, as the card itself reports. The card's hashes were not required, so an unsealed card could earn it. |

What each level means:

- `verified`: Mechanical checks of the card's hashes and fields. The command was not parsed and the claim's wording was not compared with the card's figures.
- `reproduced`: Someone other than the author reran the card and got the same result hash.
- `lockbox`: The card reports that its lockbox was opened; nothing re-checked the report, not even the card's hashes.
<!-- legacy-rules:end -->

## Honest limits

- `verified` (shown as *checked*) checks fields, hashes, the shape of the command and fixed
  phrasings of the claim. It cannot tell that a deflated Sharpe was computed correctly, only that
  a probability is present and the card was sealed.
- A claim that follows none of the phrasings is not checked at all; one that does is checked only
  where it does.
- The evidence check does not infer coverage for legacy cards. When counts are present, `0 ≤ checked ≤ candidates` and the scope must agree; a pass with zero checks is contradictory. A sampled pass is **not** an exhaustive check. No badge establishes freedom from look-ahead or independently confirms trial counts or eligibility.
- The lockbox badge trusts the card's own `evidence.lockbox`; the lockbox is one-shot in
  `vietquant.research.study`, but nothing outside the card proves it was used that way.
- Reasons are written in English; Vietnamese registry pages show the rule text in Vietnamese.
