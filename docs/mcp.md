# MCP server for AI agents

`vietquant mcp` lets an AI agent (Claude Code, Claude Desktop, Codex, any MCP client) do quant
research with VietQuant **without being able to fool itself**.

## Why

An agent that can run backtests will run hundreds of them and report the best one. That is
p-hacking at machine speed, and the single number it reports is meaningless without the count
of attempts behind it. The harness removes the choice:

- every `backtest` call is recorded as a trial (`source="agent"`) in a persistent
  [study](experiments.md) *before* the result is returned, so the deflated Sharpe and PBO in
  `study_report` account for the whole search; the search, walk-forward, factor and portfolio
  tools record one trial per evaluation the same way;
- `--max-trials N` caps the search; a spent budget refuses further backtests, and a tool that
  would run many trials reserves them first and refuses, running nothing, when they do not fit;
- `--seal DATE` hides everything from that date on: backtests only see the research view, and
  the sealed segment is evaluated once, by `lockbox_open`, with one frozen config;
- every result carries `evidence`: config hash, data fingerprint, code version, study, trial id(s),
  trial count so far and the sha256 of the canonical result.

## Run it

```bash
vietquant mcp --study demo [--db PATH] [--root DIR]... [--max-trials N] [--seal YYYY-MM-DD]
```

| Option | Meaning |
| --- | --- |
| `--study NAME` | study that counts every trial (reopening it keeps earlier trials) |
| `--db PATH` | study database (default: the experiment store) |
| `--root DIR` | directory `dataset_load_csv` may read; repeatable. Without it file loading is off |
| `--max-trials N` | study-wide budget, counting trials from earlier sessions |
| `--seal DATE` | lockbox start; a different date is refused once trials exist |
| `--hypothesis TEXT` | stored with a new study |

`python -m vietquant.mcp ...` is equivalent. The transport is stdio: JSON-RPC 2.0, one JSON
message per line, protocol versions `2025-06-18`, `2025-03-26` and `2024-11-05`. stdout carries
protocol messages only; logs go to stderr. Lines over 1 MiB are refused with `-32600`.

### Claude Code

```bash
claude mcp add vietquant -- vietquant mcp --study demo --max-trials 200
```

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "vietquant": {
      "command": "vietquant",
      "args": ["mcp", "--study", "demo", "--max-trials", "200",
               "--seal", "2024-01-01", "--root", "/path/to/bars"]
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.vietquant]
command = "vietquant"
args = ["mcp", "--study", "demo", "--max-trials", "200"]
```

## Tools

| Tool | Purpose |
| --- | --- |
| `markets` | list venue profiles or describe one (rulebook versions when available) |
| `strategies` | built-in strategy names, descriptions and default parameters |
| `dataset_synthetic` | seeded synthetic universe (`seed`, `symbols`, `days`, ...) to a dataset handle |
| `dataset_load_csv` | bars CSV under an allowed `--root` to a dataset handle |
| `backtest` | run through the lab engine; auto-recorded as a trial; returns metrics plus `evidence` |
| `study_report` | `Study.report()`: trial count, deflated Sharpe, PBO, verdict, lockbox, contamination |
| `lockbox_open` | evaluate one frozen config on the sealed segment, once; `force=true` is recorded and contaminates the study |
| `budget` | trials used and remaining, seal state |
| `optimize` | `research.optimize` over a strategy and a `space`; up to `n_trials` trials reserved first |
| `walk_forward` | `walk_forward_optimize` with a `splitter`; `folds x n_trials` trials reserved first |
| `factor_eval` | score `features.expr` expressions as cross-sectional factors; one trial per distinct expression |
| `factor_mine` | budgeted `research.mining` with a seeded proposer; one trial per valid new candidate |
| `audit_lookahead` | `research.lookahead` audit of one strategy; not a trial |
| `labels` | triple-barrier labels of one symbol; not a trial |
| `portfolio_optimize` | `mean_risk`, `herc` or `nco` weights from research-view returns; one trial |
| `analytics` | extended performance summary of a recorded trial (by `trial_id`); not a trial |

`backtest` takes `dataset`, `strategy`, `params`, `market` (every symbol) or `markets`
(per symbol), `costs`, `slippage`, `account`, `execution`, `benchmark`. Tool failures (budget
spent, unknown dataset, lockbox spent, path outside roots, bad config) return a normal result
with `isError: true` and a text explanation. Protocol faults return JSON-RPC errors: `-32700`
parse, `-32600` invalid request, `-32601` unknown method, `-32602` bad params. Results of the
`2025-06-18` protocol also carry `structuredContent` conforming to each tool's `outputSchema`.

When the study is sealed, `dataset_*` and `backtest` report the research view's period only, and
`backtest` evidence has `research_view: true`.

## Research tools

All of them work on the research view (a sealed lockbox is never read or returned), refuse
unknown properties, and bound their sizes; `timeout` (seconds, default 120, at most 900) is
checked between evaluations, so a single evaluation still runs to completion.

| Tool | Main arguments | Trials charged |
| --- | --- | --- |
| `optimize` | the `backtest` fields, `space`, `n_trials` (1-500, default 30), `sampler`, `objective`, `seed` | up to `n_trials`; invalid parameter sets are not recorded |
| `walk_forward` | as `optimize` plus `splitter` (`kind` rolling/expanding/calendar, `train`, `test`, `step`, `purge`, `embargo`) | up to `folds x n_trials` (at most 60 folds) |
| `factor_eval` | `expressions` (1-50), `metric`, `horizon`, `holdout`, `min_names`, `top` | one per distinct valid expression |
| `factor_mine` | `proposer` (`grammar_random`/`mutate`), `n_candidates` (1-500), `batch`, `depth`, `seed`, plus the factor options | up to `n_candidates` |
| `audit_lookahead` | the `backtest` fields, `n_signals` (1-40), `n_quiet`, `seed` | 0 (reports bias, not performance) |
| `labels` | `symbol`, `target` or `vol_span`, `pt`, `sl`, `vertical_bars`, `side`, `intrabar`, `entry`, `max_rows` | 0 |
| `portfolio_optimize` | `method`, `symbols` (2-40), `lookback` (30-1000), method options, `max_weight`, `long_only` | 1 |
| `analytics` | `trial_id`, `bootstrap`, `montecarlo_sims`, `top_drawdowns`, `risk_free` | 0 (reads an existing trial) |

A `space` maps a parameter name to a list of choices or to `{"type": "int"|"float", "low", "high",
"log", "step"}`; a dotted name such as `costs.commission_bps` sets that path of the run config.
`data.*` paths and `*_file` names are refused. Strategy and run options are those of `backtest`.

Charging happens before running: when `used + reserved` exceeds `--max-trials` the call returns
an error saying how many trials remain and nothing is evaluated. Whatever is actually recorded is
at most the reservation, and `evidence.trials_recorded` / `trial_ids` list exactly the trials the
call created (`study_report` counts them all). A call that fails midway keeps the trials it had
already recorded and says so.

Real session (sealed at 2020-06-01, `--max-trials 10`, long lines abbreviated):

```text
>> {"method":"tools/call","id":3,"params":{"name":"optimize","arguments":{"dataset":"ds_43dcf759d9",
       "strategy":"sma_crossover","space":{"fast":[5,10,15],"slow":[30,40]},"sampler":"grid","n_trials":6}}}
<< ... "best_params":{"fast":10,"slow":40},"best_score":2.94,"trials":{"requested":6,"evaluated":6,
       "cached":0,"invalid":0,"recorded":6},... "evidence":{"trials_reserved":6,"trials_recorded":6,
       "trial_ids":[...],"research_view":true,...}
>> {... "name":"optimize" ... "n_trials":5}
<< {"result":{"content":[{"type":"text","text":"trial budget: optimize needs up to 5 trial(s) but only 4 of 10 remain (6 used); nothing was run"}],"isError":true}}
```

## Transcript

A real run with `--seal 2020-06-01 --max-trials 200` (long lines abbreviated with `...`):

```text
>> {"method":"tools/call","id":2,"params":{"name":"dataset_synthetic","arguments":{"seed":7,"days":400,"start":"2020-01-01"}}}
<< ... "dataset":"ds_43dcf759d9","symbols":["AAA","BBB","CCC","DDD"],
       "period":{"start":"2020-01-01T00:00:00Z","end":"2020-05-31T00:00:00Z","bars":152},
       "research_view":true,"note":"period shows research-view bars only; the sealed lockbox is hidden"
>> {"method":"tools/call","id":3,"params":{"name":"backtest","arguments":{"dataset":"ds_43dcf759d9",
       "strategy":"sma_crossover","params":{"fast":10,"slow":40},"costs":{"commission_bps":"5"}}}}
<< ... "period":{"end":"2020-05-31T00:00:00Z",...},"metrics":{"performance":{"total_return":0.1916,...}},
       "evidence":{"config_hash":"9c556d18...","study":"demo","trial_id":1,"n_trials":1,"research_view":true,...}
>> {"method":"tools/call","id":5,"params":{"name":"lockbox_open","arguments":{... same config ...}}}
<< ... "lockbox":{"annualized_sharpe":0.3102,"n_obs":248,"forced":false},"contaminated":false,
       "config_previously_researched":true,...
>> {"method":"tools/call","id":6,"params":{"name":"lockbox_open","arguments":{... same config ...}}}
<< {"result":{"content":[{"type":"text","text":"the lockbox of study 'demo' was already opened; a second look is not out-of-sample (force=True records it and contaminates the study)"}],"isError":true}}
```

The backtest above ended before the seal (2020-06-01) although the dataset has 400 bars; the
lockbox then scored 248 bars the agent never saw. Its Sharpe (0.31) against the in-sample 2.9
is the gap the harness exists to expose.

## Limits

- **Not a sandbox.** The server runs in your process with your permissions. The guard rails
  (no network, shell or arbitrary paths; CSVs only under `--root`; strategy `*_file` parameters
  refused) constrain the tool surface, not a hostile client, and installed plugins are loaded
  as usual. Use it for trusted local work.
- The budget and the seal live in the study database; whoever can edit that file or restart the
  server with another `--db` or study name can reset them. The harness makes an honest agent's
  accounting automatic; it does not stop a determined one.
- The lockbox hides bars from tools, not from files an agent can read itself. Keep sealed data
  outside `--root`, or give the agent only the pre-seal file.
- Backtests and searches run synchronously on the server's single thread; a long run blocks the
  connection. Research-tool timeouts are cooperative (between evaluations), the search tools run
  serially (no worker pool), and `audit_lookahead` aborts when its deadline passes between its
  backtests.
- `audit_lookahead`, `labels` and `analytics` are not trials: they report bias, labels or
  statistics of existing results and select nothing. Training a model on `labels` and testing
  variants of it is still a search; record those as `backtest` or `factor_*` trials.
- `walk_forward` also re-runs each fold's candidates on the test window to rank the winner
  (`selection_percentile`); those confirmation runs are not new trials. Its out-of-sample
  metrics are the harness' own cross-check, not a lockbox.
- `factor_eval` and `factor_mine` score a research proxy (rank-weighted long-short at the
  close, no costs or market rules); `holdout` is read once per leaderboard row and is not the
  lockbox. `portfolio_optimize` reports in-sample metrics on the window it optimised.
- Reservations are an upper bound: duplicates and invalid candidates are not recorded, so the
  budget can end up less used than reserved, never more.
