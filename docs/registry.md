# Research registry

A registry is a directory of verified Research Cards (`vietquant.card`) that you can host with git. It answers one question for a reader: *can I trust that this card is what its author sealed, and has anyone else rerun it?* There is no server, no database and no network access: everything is plain JSON, and `vietquant registry site` turns it into a static website.

The project keeps its own registry in `public/registry` (154 cards: every recipe in both languages and the published Evalbench runs) for the website at [0xharryriddle.github.io/VietQuant/research/](https://0xharryriddle.github.io/VietQuant/research/). Read its verdicts as a lesson in multiple testing; `public/README.md` explains why.

```text
registry/
  index.json            one entry per card, sorted by id, with the badges each earned
  cards/<id>.json       the sealed card, stored in one canonical form
  reproductions.jsonl   append-only record of reruns: who, when, expected and obtained hash
```

## Commands

```bash
vietquant registry add card.json --registry registry --by alice --at 2026-12-01
vietquant registry verify --registry registry
vietquant registry list --registry registry --badge verified
vietquant registry reproduce <card-id> --registry registry --by bob --at 2026-12-02
vietquant registry site --registry registry --out public --lang en
vietquant registry policy --registry registry          # preview badges under the current policy
```

`add` reads a card written as `.json`, or as `.md` or `.html` (both embed the JSON). `list` filters by `--kind`, `--verdict` and `--badge`, and prints JSON with `--json`. All commands exit 0 on success, 1 when a check fails (`verify` found problems, a reproduction did not match) and 2 on invalid input or a refusal, with `vietquant: error: …` on standard error.

`site` writes one language tree: the cards in that language plus the benchmark cards, with a verdict legend on the index and a link between the two language versions of a card. Build the English tree at the root and the Vietnamese one in `vi/`. `--base-url URL` (where the English tree is hosted) adds canonical, `hreflang` and Open Graph links; `--docs-url URL` sets the docs link and favicon (the VietQuant docs when only `--base-url` is given, the GitHub project otherwise); `--leaderboard-url URL` adds a Leaderboard link to every page, absolute or relative to the tree's `index.html`.

## What `add` refuses

- A card that is **unsealed** or whose `result_sha256` or `card_sha256` does not verify, so an edited card cannot enter.
- A card whose **title, claim or limits contain advisory or promise wording** (`vietquant.studio.textcheck.compliance_issues`, in the card's own language). The registry is for statistics, not recommendations.
- A `.md` or `.html` file whose **visible title, claim, verdict or page description differ from its embedded JSON** (see `vietquant card verify` in [Research Cards](research-cards.md)). Only the sealed JSON is stored.
- A card whose id is already taken by **different content**. Ids (`<kind>-<12 hex digits of result_sha256>`) never change meaning. Adding the same card again changes nothing.
- A malformed `--by` (1 to 80 printable characters) or `--at` (an ISO date or time such as `2026-12-01` or `2026-12-01T09:30Z`). No wall clock is read: who and when are always arguments, so the same inputs build the same bytes.

## What `verify` checks

It re-hashes everything and lists every problem: each card's two hashes, that the file is the card its name says, that the file is in canonical form and matches the `file_sha256` in the index (this also catches edits to fields the card hashes leave out, such as `cost`), that the index is sorted and agrees with the cards (title, verdict, badges under the index's badge policy, reproduction counts), that no stray file sits in `cards/`, and that every line of `reproductions.jsonl` is well formed, refers to an indexed card, carries that card's `result_sha256` as the expected hash, and says `match` exactly when the two hashes are equal.

## Badge policy

The badges in `index.json` are computed under one badge policy ([Badges](badges.md)), named by the index's `badge_policy` field. A new registry is written under the current policy, `vietquant.badges/2`. An index without the field was written under `vietquant.badges/1` and keeps it: adding cards or reproductions recomputes its badges under that policy, its bytes stay what they were, and `verify` checks them under it. The project's `public/registry` is such an index.

`vietquant registry policy --registry DIR` lists the cards whose badges would change under the current policy, with the rule each one would fail, and writes nothing. `--apply` rewrites `index.json` under the current policy; card files and `reproductions.jsonl` are never changed, so a policy move can be reviewed as a diff of one file and undone with git. `--json` prints the changes. From Python: `preview_badge_policy(root)`, `apply_badge_policy(root)` and `badge_policy(root)`; `list_cards(root, policy=...)` recomputes badges under a policy without writing.

## Reproductions

`reproduce` reruns a card's `provenance.command` with the same logic as `vietquant card reproduce` ([Research Cards](research-cards.md)) and appends the outcome, a match or a mismatch, to `reproductions.jsonl`. Only the commands `card reproduce` knows how to replay are rerun (`vietquant ask`, `vietquant recipes run`, `vietquant lab backtest` and the others listed there). Any other command, an unknown option, or a rerun that cannot start prints `not reproducible here` and records nothing: a rerun that cannot run is not a mismatch. A recorded seed is replayed as written, `--seed 0` included.

A card's own author can rerun it too; the record is kept, but the `reproduced` badge counts only a reproducer other than the person who added the card, once per name, with matching hashes (see [Badges](badges.md)). The registry cannot check that two names are two people.

## The static site

`site` builds from a registry that verifies, and refuses otherwise. The output is plain HTML and CSS with no scripts and no network use, so GitHub Pages or a file share can serve it:

- `index.html`: every card with its verdict (a word and a dot, never colour alone), badges and reproduction counts.
- `by/kind-*.html`, `by/verdict-*.html`, `by/badge-*.html`: the filters, as real pages linked from the index, so they work without JavaScript. A value nobody has gets no page.
- `cards/<id>.html`: the card as `vietquant.card.to_html` renders it, with a registry panel: the three badges, the reason for each rule not met, what was checked and what was not (hashes, whether the command can be rerun, whether the claim was checked against the card's figures, the lockbox state the card reports), the reproductions on record and who added the card. The embedded card JSON still verifies with `load_card`.
- `cards/<id>.json` and `badges/*.svg` for linking.

The pages show badges under the current badge policy, recomputed from the cards and reproductions when the site is built, whatever policy `index.json` is written under; `index.json` itself is not rewritten. The `verified` level is shown as *checked*.

Styles reuse the design tokens of `viz/assets/dashboard.css` ([design contract](design.md)): both themes follow the system, and pages work from 390 px wide. Index pages use `--lang`; each card page uses the card's own language. Equal registries build equal bytes.

## Python

```python
from vietquant.registry import add_card, card_report, verify_registry, record_reproduction
from vietquant.registry.site import build_site

add_card("registry", "card.json", by="alice", at="2026-12-01")
assert verify_registry("registry") == []
record_reproduction("registry", card_id, by="bob", at="2026-12-02")
print(card_report("registry", card_id).to_dict())   # every check on its own, nothing run
build_site("registry", "public")
```

`record_reproduction(..., rerun=fn)` takes a function from card to card (or hash) for custom reruns, such as a rerun that needs private data.

## Honest limits

A registry checks hashes and records whether reruns matched. A resealed edit needs an independently retained digest to detect it. It does not prove that the claim's wording is true, that the method is right, that the data is clean, or that a reproducer's name is who they say. A badge earned under `vietquant.badges/1` says less than its old wording suggested ([Badges](badges.md#legacy-policy-vietquantbadges1)). Anyone who can commit to the repository can add or remove a reproduction line; review changes to `reproductions.jsonl` as you would code. A reproduction needs the same data the card was made with.
