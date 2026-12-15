"""Evalbench: a versioned evaluation benchmark for AI assistants.

``tasks`` builds the item set (computed quant exercises, research-method multiple choice, backtest
trap questions, Vietnamese market-rule items); ``runners`` produces responses (an answers file, an
OpenAI-compatible endpoint, baselines); ``score`` grades them with bootstrap intervals and writes
result files and Research Cards; ``leaderboard`` merges results into JSON, Markdown and HTML.
Nothing is imported until a submodule is.  See ``docs/evalbench.md``.
"""
