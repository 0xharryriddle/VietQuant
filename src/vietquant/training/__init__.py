"""LLM training data for quantitative finance and the Vietnamese market.

Modules (stdlib-only; import the one you need):

* ``tasks``: the exercise bank, deterministic generators whose answer keys VietQuant computes.
* ``verify``: the grader for final answers, plus TRL-compatible reward functions.
* ``preference``: chosen/rejected pairs with one named defect in the rejected response.
* ``trajectories``: tool-use conversations whose MCP tool calls really ran.
* ``corpus`` / ``glossary`` / ``decontam``: the pre-training pipeline (built-in documents,
  ingestion, PII scrubbing, quality filters, near-duplicate removal, shards) and n-gram
  decontamination.
* ``records`` / ``export`` / ``build``: record types, output formats, the dataset card and the
  recipe-driven build behind ``vietquant training build``.

Inputs are simulated and nothing here is investment advice; see ``docs/training-data.md``.
"""
