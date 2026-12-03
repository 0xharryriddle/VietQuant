# Reading the evidence on a Research Card

Read in this order. A weak item early makes the later ones moot.

| Evidence key | What it says | How to read it |
| --- | --- | --- |
| `trials` = `{n, budget}` | how many attempts produced the best result | `n` must cover everything tried, including sweep points and agent iterations. `n = 1` after an obvious search means trials were hidden. |
| `n_obs` | observations behind the figures | Under about 250 daily observations, Sharpe ratios are very noisy; under 20 the study is `insufficient`. |
| `deflated_sharpe` | probability that the best trial's Sharpe exceeds the expected maximum of `n` unskilled trials | 0.95 or more: significant. Below: consistent with luck. `null`: not computed, so say so; do not substitute the raw Sharpe. More trials lower it. |
| `psr` | probability that the Sharpe exceeds a benchmark, with no search correction | Only meaningful for one pre-registered rule. After a search, use `deflated_sharpe`. |
| `pbo` | share of train/test splits in which the in-sample winner ranks below the median out of sample | About 0.5: selection picked luck. Above 0.5: the winner usually falls below median. Near 0: the edge persists. |
| `lookahead_audit` | `pass`, `fail` or `not_run`: decisions re-run on truncated data | `fail` voids the result. `not_run` means the result is unverified for look-ahead; say so. |
| `lockbox` | `sealed`, `opened` or `not_used` | `opened` is the only evidence out of sample. `sealed` means not yet tested. `not_used` means nothing separates tuning data from the final test. |
| `findings` | diagnostics: `{id, severity, title, fix}` | Read every `high` item. Severities are `high`, `medium`, `low` (backtest diagnostics use `high`, `warn`, `info`). Quote the `fix`. |
| `reproducible` | a rerun was compared | `true` means the same command gave the same `result_sha256`. |

## Provenance

`provenance.command` is the exact command that reruns the card. `data.fingerprint`, `config_hash`, `seed` and `code_version` say what produced it. A different code version can change a result; `result_sha256` ignores `code_version` and `command` so reruns on other versions are comparable.

## Verdicts

`supported`, `not_supported`, `inconclusive`, `descriptive` (no hypothesis tested) and `refused`. A `refused` card is a correct outcome: the question asked for something the data cannot support or for advice.

## Common misreadings

- "Sharpe 2.4, so it works." Judge it against the trial count; 300 noise variants produce an annualised 2.4.
- "The in-sample plateau is wide, so it is robust." Check `pbo` and the walk-forward result, not the in-sample surface.
- "Costs are small." Costs scale with turnover; a daily-trading strategy pays them about 252 times a year.
- "The holdout confirmed it." Only if it was opened once with a frozen configuration.
