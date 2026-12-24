---
description: "Install VietQuant from GitHub, write your first Research Card in one command, then use the app, the CLI, your own CSV data and the Python library."
---

# Getting started

## Install

VietQuant needs Python ≥ 3.11 and has no runtime dependencies. The current release is [0.4.0](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.4.0). It is not on PyPI yet, so install it from GitHub:

```bash
pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
# optional extras: [data] = pandas, polars, pyarrow, duckdb; [rl] = gymnasium; [all] = every extra of the core except drl and jit
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
# or the wheel attached to the release
pip install "https://github.com/0xharryriddle/VietQuant/releases/download/v0.4.0/vietquant-0.4.0-py3-none-any.whl"
```

Release 0.4.0 is one distribution, so these commands install all of it, the Research Card, `ask` and the MCP server included. Do not add `vietquant-agents` to it: that distribution was split out after the release, and the `v0.4.0` tag has no `packages/vietquant-agents`.

This guide follows `main`. There, the first Research Card below, `vietquant ask`, the MCP server, Studio and the other agent-facing commands belong to the second distribution, `vietquant-agents`, which installs into the same `vietquant/` package and needs the same version of the core. Install both from the same ref in one command:

```bash
pip install \
  "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@main" \
  "vietquant-agents @ git+https://github.com/0xharryriddle/VietQuant.git@main#subdirectory=packages/vietquant-agents"
```

The first requirement alone installs the core; to pin the pair, write one commit in place of `main` in both. With the core alone, `vietquant --help` lists every command and marks the ones that need `vietquant-agents`; running one prints one line with the command that installs both from the commit the core came from (or from `main`) and exits 2. See [architecture](architecture.md#two-distributions) for which packages are in which.

For R, see [R](r.md). To work from source, run `uv sync --group dev --group studio --extra all` instead (see [CONTRIBUTING](../CONTRIBUTING.md)). Check the install:

```bash
vietquant --version
vietquant doctor
```

## Your first Research Card

A Research Card is the answer VietQuant gives to a question: a claim built from computed numbers, a verdict, the rule that was written down before the run, the evidence, the limits and two hashes. Write one and check it:

```bash
vietquant quickstart --lang en --out quickstart   # writes quickstart/card.json, card.md, card.html
vietquant card verify quickstart/card.json        # recomputes both hashes
vietquant ask "Is there a January effect?" --lang en --card january.html
```

`ask` needs no network and no key; it plans the test, runs it on seeded synthetic data (or your CSV) and writes the card. Open `quickstart/card.html` in a browser. See [Ask a question](ask.md) and [Research Cards](research-cards.md).

## 1. Open the app

```bash
vietquant app --open                     # http://127.0.0.1:8700
vietquant app --workspace ~/data --port 8800   # ~/data must be an existing folder
```

The app runs entirely on your machine and listens on loopback only.

![The Backtest page of the app](assets/app-backtest.webp)

Every run page works the same way:
- **Settings (left).** A preset to start from, the settings in plain words with their units, and a run button that names the action. Run with ⌘/Ctrl + Enter. Settings are checked when you leave a field, and a run with an invalid field takes you to it.
- **Results (right).** Before the first run, a plain description of what the run will do. While it runs, the elapsed time and Cancel. After it, the dashboard and the exports: the standalone HTML report, the data as JSON and the configuration. If you change a setting afterwards, the page says the result is out of date.

| Section | What you do there |
|---|---|
| **Runs** | Start a run, or reopen or repeat one from this device. |
| **Ask a research question** | Write a question in Vietnamese or English, read the plan (hypothesis, rejection rule, data, trial budget, steps) before anything runs, then run it and get a Research Card you can export as JSON, HTML or Markdown. Example questions come from the recipe library. See [Vietnamese and English in the app](app-vietnamese.md). |
| **Backtest** | Pick data (synthetic, a workspace CSV or a plugin source), a strategy and its parameters, costs and slippage, and an optional parameter sweep. "Orders and exits" sets stop, take-profit, trailing and time exits and how stops trigger within a bar. "Fills and slippage" sets the limit-fill policy, any of the seven slippage models and participation caps. "Financing and margin" sets interest, borrow fees and margin. The structured strategies `pipeline` and `executor_controller` take their parameters as JSON, with presets to start from. |
| **Optimize** | Search a backtest's parameters with a chosen sampler and objective, optionally validated walk-forward, with a deflated-Sharpe verdict. Name a study to count trials across runs; studies are kept in `vietquant-studies.db` in the workspace. "Open best in Backtest" carries the winning parameters back. |
| **Factor lab** | Evaluate a factor expression (information coefficient, quantile returns, turnover, decay) or mine expressions into a leaderboard under a named study. A parser error appears at the field as you type. |
| **Portfolio** | Optimise weights (mean-risk, risk parity, HRP, HERC, NCO and others) with constraints, a risk measure and a covariance estimator, then read the frontier, risk contributions and a lots table. |
| **Regimes** | Classify market regimes, fit an HMM or a jump model, test strategies by regime, and validate the filter walk-forward against random filters. |
| **Reinforcement learning** | Pick an environment and an agent, train it, and compare it with baselines on out-of-sample episodes. |
| **Order book** | Simulate a limit order book with Hawkes order flow and an optional market maker, then explore depth, trades and the maker's P&L. |
| **Tick-level** | Replay a synthetic or workspace tape through the tick-level engine with queue position, latency and an exchange fill model. Upload only accepts bar CSVs, so copy a tape CSV into the workspace folder yourself. |
| **Live stream** | Stream a simulated book in real time, with speed control. |
| **Market making** | Compare the reference quoting policies on identical seeds. |
| **Data** | List, preview, upload and inspect CSV files in the workspace. |
| **World data** | Search macro and company-filing providers, fetch series into the point-in-time macro store, chart a series as it was known on a date (with first-release against latest values and how each date was set), and rank the countries of a region for a concept. See [World macro and micro data](macro.md#world-data-in-the-app). |

Press ⌘/Ctrl + K for the command palette. "Edit as JSON" switches any form to the same configuration the CLI accepts (see [configuration](configuration.md)). The theme follows the system unless you choose light or dark in the sidebar, and the language switch next to it changes the whole app between Vietnamese and English (see [Vietnamese and English in the app](app-vietnamese.md)). The design rules behind the app and the dashboards are in [Interface design](design.md).

## 2. Use the CLI

```bash
vietquant lab demo --out lab-demo --open                 # dashboard suite + index page
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html
vietquant lab book examples/lab/orderbook.json --html book.html
vietquant lab live --open                                # live book on 127.0.0.1:8765
vietquant lab synth --symbols AAA,BBB,CCC --out bars.csv # synthetic OHLCV CSV
vietquant lab strategies                                 # strategies and default params
vietquant lab mm-eval --episodes 5                       # market-making baselines
vietquant plugins                                        # installed extensions
```

`lab backtest` and `lab book` print a JSON summary to stdout. `--html` writes a self-contained dashboard that opens offline, and `--payload` writes the raw dashboard JSON. See the [CLI reference](cli.md) for every command.

## 3. Bring your own data

Export daily or intraday bars as CSV:

```text
symbol,timestamp,open,high,low,close,volume
AAA,2024-01-02T07:30:00+00:00,10.50,10.80,10.40,10.75,120000
```

Then reference the file from a config, `config.json`:

```json
{
  "data": {"csv": "bars.csv", "instruments": {"AAA": {"lot_size": "100", "currency": "VND"}}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
  "costs": {"commission_bps": "15", "sell_tax_bps": "10"}
}
```

To pull data from a vendor API or a database instead, write a [data-source plugin](plugins.md).

## 4. Use it as a library

```python
import vietquant as vq

run = vq.run_backtest_config({
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 500, "seed": 1}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
})
print(run.summary["performance"]["sharpe"])
vq.write_dashboard(run.payload, "report.html")
```

See the [Python API](python-api.md) for writing strategies, driving the engine directly and simulating order books.

## Read the results with care

Every result is a simulation on synthetic data or on data you supply. It is not evidence of tradable performance, venue rules or execution quality. Read [methodology](methodology.md) before you draw conclusions.

## Next steps

Work through the [tutorials](README.md#tutorials), starting with [your first backtest](tutorials/01-first-backtest.md). The [examples](../examples/README.md) folder has ready-made configs and notebooks.
