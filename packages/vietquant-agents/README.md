# vietquant-agents

The agents stack of [VietQuant](https://github.com/0xharryriddle/VietQuant): the second of its two distributions.

`vietquant` is the quant core: data, backtesting, order books, models, the runtime, the app, the API server and the chat bot. `vietquant-agents` adds what builds on it:

| Package | What it adds |
|---|---|
| `card` | The Research Card: a self-checking record of one result, rendered as text, Markdown, HTML and JSON |
| `ask`, `recipes` | `vietquant ask`: a question in Vietnamese or English becomes a pre-registered plan and a card; 76 classic research questions |
| `news`, `products`, `feed` | A point-in-time news store; threads, articles and video briefs made from a card; the signed signal feed |
| `registry`, `marketplace`, `sshsig` | A directory of sealed cards; an index of plugin packages; the one OpenSSH signature implementation both signing features use |
| `studio`, `video` | VN market datasets and publishable reports; material for explainer videos |
| `mcp` | The MCP server for AI agents |
| `agents` | Agent skills and the installers for Claude Code, Codex, Cursor and `AGENTS.md` |
| `training`, `evalbench`, `evals`, `learn`, `publish` | LLM training data, the evaluation benchmark, public benchmarks, the course and Hugging Face publishing |

It also installs the command-line modules of those commands (`vietquant ask`, `card`, `studio`, `mcp`, `evals`, ...). Both distributions install into the same `vietquant/` package directory, and no file belongs to both. Without this distribution, `vietquant --help` marks these commands and running one prints how to install it.

## Install

The distribution is not on PyPI yet, and no release contains it: release 0.4.0 is one distribution, `vietquant`, that already holds these packages (`pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`), and its tag has no `packages/vietquant-agents`. Do not install this distribution next to it.

From `main`, install it next to the core from the same ref, in one command, so the pinned core version and the sources are the ones of one tree:

```bash
pip install \
  "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@main" \
  "vietquant-agents @ git+https://github.com/0xharryriddle/VietQuant.git@main#subdirectory=packages/vietquant-agents"
```

To pin the pair, write one commit in place of `main` in both requirements. `vietquant-agents` requires exactly the same version of `vietquant`. The `studio` extra adds matplotlib for PNG charts; add `[studio]` to the second requirement.

## Build from the repository

The sources stay in the repository's `src/vietquant/`. A build hook (`hatch_build.py`) copies the packages and command modules listed in `pyproject.toml` into this wheel and sdist, so a build needs the checkout (or this sdist, which carries the copied sources):

```bash
uv build --package vietquant-agents --out-dir dist
```

Documentation: [docs](https://github.com/0xharryriddle/VietQuant/tree/main/docs). Licensed under Apache-2.0.
