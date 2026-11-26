# MCP server for AI agents

`vietquant mcp` lets an AI agent (Claude Code, Claude Desktop, Codex, any MCP client) do quant
research with VietQuant **without being able to fool itself**.

## Why

An agent that can run backtests will run hundreds of them and report the best one. That is
p-hacking at machine speed, and the single number it reports is meaningless without the count
of attempts behind it. The harness removes the choice:

- every `backtest` call is recorded as a trial (`source="agent"`) in a persistent
  [study](experiments.md) *before* the result is returned, so the deflated Sharpe and PBO in
  `study_report` account for the whole search;
- `--max-trials N` caps the search; a spent budget refuses further backtests;
- `--seal DATE` hides everything from that date on: backtests only see the research view, and
  the sealed segment is evaluated once, by `lockbox_open`, with one frozen config;
- every result carries `evidence`: config hash, data fingerprint, code version, study, trial id,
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

`backtest` takes `dataset`, `strategy`, `params`, `market` (every symbol) or `markets`
(per symbol), `costs`, `slippage`, `account`, `execution`, `benchmark`. Tool failures (budget
spent, unknown dataset, lockbox spent, path outside roots, bad config) return a normal result
with `isError: true` and a text explanation. Protocol faults return JSON-RPC errors: `-32700`
parse, `-32600` invalid request, `-32601` unknown method, `-32602` bad params. Results of the
`2025-06-18` protocol also carry `structuredContent` conforming to each tool's `outputSchema`.

When the study is sealed, `dataset_*` and `backtest` report the research view's period only, and
`backtest` evidence has `research_view: true`.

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
- Backtests run synchronously on the server's single thread; a long run blocks the connection.
