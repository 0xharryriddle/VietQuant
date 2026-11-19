# CLI reference

Every command prints JSON to stdout and errors to stderr. It exits with `0` on success and `2` on invalid input. Run `vietquant <command> --help` for the full list of options. All files named below are synthetic examples under [`examples/`](../examples).

## Kit

| Command | Purpose |
|---|---|
| `vietquant app [--port 8700] [--workspace DIR] [--open]` | The local web app (see [getting started](getting-started.md)). |
| `vietquant plugins [--json]` | List built-in and installed strategies, data sources, cost and slippage models, and market makers. Exits 1 if a plugin fails to load. |
| `vietquant data inspect FILE [--frequency F] [--json] [--html F]` | Audit a CSV or Parquet bars file. Exits 1 on error-severity issues ([data guide](data.md)). |
| `vietquant data convert IN OUT`, `data resample IN OUT --rule R` | Convert between CSV and Parquet, or aggregate to a coarser interval. |
| `vietquant data query SQL [--database DB] [--out F]` | Run one DuckDB `SELECT`; print CSV or write CSV/Parquet. |
| `vietquant data export-backtest CONFIG --out DIR [--format csv\|parquet]` | Run a backtest and write every result table. |
| `vietquant doctor [--json]` | Report runtime information for bug reports. |
| `vietquant lab backtest CONFIG [--html F] [--payload F]` | Run a backtest config ([reference](configuration.md#backtest-config)). |
| `vietquant lab book [CONFIG] [--seed N] [--duration S] [--html F] [--payload F]` | Simulate an order book ([reference](configuration.md#order-book-config)). |
| `vietquant lab live [CONFIG] [--port 8765] [--speed X] [--open]` | Stream a simulated book live in the browser. |
| `vietquant lab demo --out DIR [--open]` | Write the demo dashboards and an index page. |
| `vietquant lab synth --symbols A,B --out F [--periods N] [--seed N]` | Write a synthetic OHLCV CSV. |
| `vietquant lab strategies` | List strategies with their default parameters. |
| `vietquant lab mm-eval [--episodes N] [--seed N] [--episode-s S]` | Score baseline market-making policies. |
| `vietquant regime study CONFIG [--html F] [--json] [--export DIR --format csv\|parquet]` | Run the full regime workflow from one config ([guide](regimes.md)); write a dashboard, print the summary, or export every table. |
| `vietquant regime classify FILE --symbol S [--spec JSON] [--out F]` | Classify the regimes of one symbol in a CSV or Parquet bars file and write the labels as CSV. |
| `vietquant rl envs [--json]` | List the RL environments with their observation and action spaces ([guide](rl.md)). |
| `vietquant rl check ENV_ID [--config F]` | Assert the environment contract and report steps per second. |
| `vietquant rl run CONFIG [--html F] [--json] [--export DIR --format csv\|parquet] [--save-agent F]` | Train an agent and evaluate it out of sample against baselines. |
| `vietquant rl evaluate CONFIG --agent F [--json]` | Evaluate a saved agent without training. |

## Point-in-time research

These commands work on revision-aware observations. `asof`, `describe`, `split` and `replay` read observation CSVs (`kind,namespace,name,version,period,revision,available_at,value`). The other commands read temporal CSVs (`period,revision,effective_at,available_at,ingested_at,value`), which you can remap with `--column FIELD=CSV_COLUMN`. A decision at time `--at` only sees revisions available at or before that time.

```bash
vietquant asof examples/synthetic_observations.csv \
  --kind series --namespace synthetic --name CPI --version v1 --at 2025-01-06T00:00:00Z
vietquant research examples/synthetic_temporal.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-06T00:00:00Z --at 2025-01-08T00:00:00Z --test-size 1 --unit index
```

| Command | Purpose |
|---|---|
| `asof`, `describe`, `split`, `replay` | Select, summarize, split or replay revisions as of one or more cutoffs. |
| `research` | Build decision-time datasets with an ordered train/validation/test split. |
| `quality` | Check a temporal CSV for structural problems, optionally against a policy (`examples/synthetic_quality_policy.json`). |
| `backtest-csv`, `select-csv`, `walk-forward-csv` | Backtest, window selection and walk-forward selection on decision-time prices. |
| `research-run MANIFEST CSV` | Run a research request pinned to its content (`examples/synthetic_research_manifest.json`). |
| `folds FILE` | Purged walk-forward folds (`examples/synthetic_folds.json`). |

## Snapshot store

A private SQLite store of content-addressed snapshots. Research results can then cite exactly which input bytes they used.

| Command | Purpose |
|---|---|
| `store-init DB` | Create a store. |
| `store-put`, `store-put-batch`, `store-backfill` | Import one CSV, an atomic batch, or a resumable manifest (`examples/synthetic_backfill_manifest.json`). |
| `store-show`, `store-research`, `store-research-run` | Read a verified snapshot, or run research on one. |
| `store-backtest`, `store-select`, `store-walk-forward` | The CSV strategy commands, run against stored snapshots. |

## Quote-tape and stream simulation

| Command | Example input |
|---|---|
| `simulate FILE` | `examples/synthetic_scenario.json`, `examples/synthetic_expiry.json` |
| `backtest FILE`, `sensitivity FILE --cost FEE:SLIPPAGE …` | `examples/synthetic_backtest.json` |
| `select-backtest FILE`, `walk-forward FILE` | `examples/synthetic_selection.json`, `examples/synthetic_walk_forward.json` |
| `episode FILE` | `examples/synthetic_episode.json` |
| `stream-replay`, `stream-chunk` | `examples/synthetic_stream.json` |
| `stream-episode` | `examples/synthetic_stream_episode.json` |
| `stream-journal-init/append/show/get` | Durable, retry-safe processing of stream chunks. |
| `train-q FILE [--seeds 1,2,3]` | `examples/synthetic_training.json` (requires `[rl]`) |

## Local JSON tools

`vietquant tool` reads one request from stdin. `vietquant tool-session --allow METHOD … --max-attempts N` serves a bounded JSON-lines session. Both suit scripts and AI agents that should only reach an allow-listed set of methods.

```bash
echo '{"method": "lab_orderbook", "params": {"duration_s": 30}}' | vietquant tool
```

`lab_backtest` accepts synthetic data only. `lab_orderbook` limits a simulation to 600 seconds.
