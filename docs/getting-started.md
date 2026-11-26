# Getting started

## Install

VietQuant needs Python ≥ 3.11 and has no runtime dependencies. The current release is [0.1.0](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.1.0). It is not on PyPI yet, so install it from GitHub:

```bash
pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.1.0"
# optional extras: [data] = pandas, polars, pyarrow, duckdb; [rl] = gymnasium; [all] = every extra except drl
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.1.0"
# or the wheel attached to the release
pip install "https://github.com/0xharryriddle/VietQuant/releases/download/v0.1.0/vietquant-0.1.0-py3-none-any.whl"
```

Drop `@v0.1.0` to install the latest `main`.

For R, see [R](r.md). To work from source, run `uv sync --group dev --extra all` instead (see [CONTRIBUTING](../CONTRIBUTING.md)). Check the install:

```bash
vietquant --version
vietquant doctor
```

## 1. Open the app

```bash
vietquant app --open                     # http://127.0.0.1:8700
vietquant app --workspace ~/data --port 8800
```

The app runs entirely on your machine and listens on loopback only.

![The Backtest page of the app](assets/app-backtest.webp)

Its sections:

| Section | What you do there |
|---|---|
| **Home** | Quick starts and your recent runs. |
| **Backtest** | Pick data (synthetic, a workspace CSV or a plugin source), a strategy and its parameters, costs and slippage, and an optional parameter sweep. Run with ⌘/Ctrl + Enter. Export a standalone HTML dashboard, the payload JSON or the config. |
| **Regimes** | Classify market regimes, fit an HMM, gate strategies by regime, and validate the filter with walk-forward and random-filter benchmarks. Export the regime dashboard. |
| **RL** | Pick an environment and an agent, train it, and compare it with baselines on out-of-sample episodes. Export the RL dashboard. |
| **Order book** | Simulate a limit order book with Hawkes order flow and an optional market maker, then explore depth, the 3D book, trades and the maker's P&L. |
| **Live** | Stream a simulated book in real time, with speed control. |
| **Market making** | Compare baseline quoting policies on the RL environment. |
| **Data** | List, preview, upload and inspect CSV files in the workspace. |

Press ⌘/Ctrl + K to open the command palette. Every form has a JSON view that edits the same config the CLI accepts (see [configuration](configuration.md)).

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

Then reference the file from a config:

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
