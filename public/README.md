# Public research data

What the project website publishes besides the documentation. `tools/build_site.sh OUT` turns
this directory into pages ([deployment](../docs/deployment.md#docs-site)).

## `registry/`: seed research registry

A [research registry](../docs/registry.md) of 154 sealed [Research Cards](../docs/research-cards.md):

- 152 recipe cards, every one of the 76 [recipes](../docs/recipes.md) in English and in
  Vietnamese, each made with `vietquant recipes run ID --lang LANG --seed 7 --card FILE` on seeded
  synthetic data;
- the two Evalbench cards described below.

Added with `vietquant registry add CARD --registry public/registry --by "VietQuant maintainers"
--at DATE`. The recipe cards were made again on 2026-12-24, after the fixes listed in the
[changelog](../CHANGELOG.md). Check the registry with `vietquant registry verify --registry
public/registry`, and rerun any recipe card with `vietquant registry reproduce ID --registry
public/registry --by NAME --at DATE`. No reproduction is recorded yet: the `reproduced` badge
needs someone other than the person who added the card.

Read the verdicts as a lesson in multiple testing, not as findings. The data is simulated, and
the simulator builds in volatility clustering and regimes but no calendar effect. Of the 76
English recipe cards, 49 are `not_supported`, 11 `supported`, 10 `descriptive` and 6
`inconclusive`. One `supported` card is the Friday effect (p = 0.015 against a 0.05 rule): with
nine seasonality questions on data that has no seasonality, about one false positive at that rule
is what chance gives. Each card's rule is honest for that one test; the registry as a whole is
not a single test.

## `evalbench/`: leaderboard results

Result files of `vietquant evalbench run`, merged into the leaderboard by `vietquant evalbench
leaderboard` ([Evalbench](../docs/evalbench.md)).
