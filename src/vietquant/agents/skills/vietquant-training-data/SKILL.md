---
name: vietquant-training-data
description: Build and verify training data for language models on quantitative finance and the Vietnamese market with VietQuant. Use when asked for SFT, RLVR, preference or tool-use datasets, a verifiable exercise bank, a cleaned pre-training corpus, or to grade model completions against computed answers.
license: Apache-2.0
compatibility: Needs the vietquant command. No network and no GPU; fine-tuning itself happens in your own trainer.
---

# VietQuant training data

`vietquant training` builds datasets whose answers are computed by VietQuant functions on seeded synthetic inputs. Nothing is written by hand at generation time, equal recipes give byte-identical files, and the data holds no real market history. It teaches methods and conventions, not market facts.

## Quick start

```bash
vietquant training list                                   # generators, defects, scenarios, corpus kinds
vietquant training sample vn_band_hose --seed 1 --lang vi --format chat
vietquant training recipe --out recipe.json               # a starter recipe covering every family
vietquant training build recipe.json --out quant-data
vietquant training verify quant-data                      # re-hash every file against manifest.json
```

`build` writes the families `sft`, `rlvr`, `preference`, `agentic` and `pretrain`, a Hugging Face style dataset card (`README.md`) and a manifest with SHA-256 per file. Edit the recipe (JSON) to choose `n`, domains, languages (`vi`, `en`), splits and defects; unknown fields are rejected with the field named.

## Rules

1. **Split by group.** Splits are assigned per problem group, so both languages of a problem and its preference pairs stay in one split. Never re-split by row.
2. **Hold out generators, not only rows.** Evaluate on generators the model did not train on, and on `vietquant evalbench` items, which use a held-out seed range and a fixed generator list.
3. **Decontaminate.** Add `"decontaminate": {"reference": ["my-eval.jsonl"], "n": 13}` to the recipe so no training row shares a 13-word n-gram with an evaluation file.
4. **Grade by answer, not by style.** The grader reads the last `Final answer:` or `Đáp án:` line (or `<answer>...</answer>`). Numbers are accepted in either language's separators, with `%`, `tỷ`/`bn`, `triệu`/`m`; dates ISO, day-first or `5 Jan 2027`.
5. **Licence every corpus source.** `vietquant training corpus docs --license Apache-2.0 --source my-docs --out corpus` requires an SPDX id or `proprietary`, scrubs emails, phone numbers, ID and card numbers, and removes near duplicates. Do not ingest text you may not redistribute.
6. **No advice in training text.** The preference data teaches the model to refuse buy/sell calls (`advice` defect); never add data that does the opposite.

## Grade completions

```bash
vietquant training score quant-data/rlvr/test.rlvr.jsonl completions.jsonl --json
```

`completions.jsonl` rows are `{"id": ..., "completion": ...}`. In Python, `vietquant.training.verify.trl_reward` and `format_reward` plug into TRL's `GRPOTrainer`.

## Publish

`vietquant publish hf-dataset quant-data --repo user/name` prints a dry-run plan (files, sizes, hashes) and sends nothing. Add `--yes` only after the manifest verifies and you checked the plan. The token comes from the environment variable named by `--token-env` (default `HF_TOKEN`), never from a file or the command line.

## Limits to state

Inputs are simulated; questions come from two phrasings per language per generator; rules follow the installed VietQuant version and change over time; the grader reads the final line, not the reasoning.
