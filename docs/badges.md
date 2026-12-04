# Badges

A badge states what was checked mechanically on a Research Card. It is not a
statement that the method is right, that the data is clean or that the result will hold on new
data. Three levels exist; each is a conjunction of named rules, and the rules are code
(`vietquant.card.badge.RULES`). This page embeds the rule table generated from that code, and a
test keeps the two equal.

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
| `verified` | `command` | `provenance.command` records the exact `vietquant` command that reruns the card. |
| `reproduced` | `sealed_repro` | The card is sealed and both of its hashes verify. |
| `reproduced` | `reproductions` | At least one independent reproduction is recorded whose result hash equals the card's `result_sha256`; the reproducer is named and differs from the person who added the card. |
| `lockbox` | `lockbox_opened` | `evidence.lockbox` is `opened` and `provenance.config_hash` is set. The lockbox is one-shot, so `opened` means it was opened once on a frozen configuration. |

What each level means:

- `verified`: A mechanical check of the card itself: integrity, accounting and honesty fields.
- `reproduced`: Someone other than the author reran the card and got the same result hash.
- `lockbox`: The held-out lockbox was opened once, on a configuration frozen beforehand.
<!-- rules:end -->

A card that does not test a strategy (a fund report, a video bundle, a training build) passes the
`dsr_pbo` and `lookahead` rules as not applicable. A card tests a strategy when its kind is
`backtest`, `study` or `search`, or when `evidence.strategy` is true.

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
from vietquant.card.badge import badge_svg, evaluate

badges = evaluate(load_card("card.json"))
for level, badge in badges.items():
    print(level, badge.earned, badge.reasons)   # one reason per rule that failed

svg = badge_svg("verified", earned=badges["verified"].earned, lang="en")
```

`evaluate(card, reproductions=..., added_by=...)` takes the reproduction records of the card; the
registry passes them for you.

## The picture

`badge_svg(level, earned=True, lang="en")` returns a small deterministic SVG, 22 px high. The
state is in the words (`verified` or `not verified`, `đã xác minh` or `chưa xác minh`), and an
earned badge also has a filled right half and a check mark, so colour is never the only cue. The
file is self-contained and its colours are fixed to the design tokens, because it is shown on pages
VietQuant does not control. `vietquant registry site` writes all six variants to `badges/`.

## Honest limits

- `verified` checks fields and hashes. It cannot tell that a deflated Sharpe was computed
  correctly, only that a probability is present and the card was sealed.
- The lockbox rule trusts the card's own `evidence.lockbox`; the lockbox is one-shot in
  `vietquant.research.study`, which is why `opened` means opened once.
- Reasons are written in English; Vietnamese registry pages show the rule text in Vietnamese.
