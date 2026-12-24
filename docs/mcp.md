# MCP server for AI agents

`vietquant mcp` lets an AI agent (Claude Code, Claude Desktop, Codex, Cursor, VS Code, any MCP
client) do quant research with VietQuant **with every attempt counted**: each backtest is a
recorded trial, the trial budget and the lockbox are enforced by the server, and the best result
is reported against the whole search. That makes an honest agent's accounting automatic; it does
not stop a determined one that edits the study database or reads sealed files (see
[Limits](#limits)). The agent can also read the data behind every result (datasets, run tables,
point-in-time macro series) and look at charts of it as PNG images.

## Why

An agent that can run backtests will run hundreds of them and report the best one. That is
p-hacking at machine speed, and the single number it reports is meaningless without the count
of attempts behind it. The harness removes the choice:

- every `backtest` call is recorded as a trial (`source="agent"`) in a persistent
  [study](experiments.md) *before* the result is returned, so the deflated Sharpe and PBO in
  `study_report` account for the recorded search; the search, walk-forward, factor and portfolio
  tools record one trial per evaluation the same way;
- `--max-trials N` caps the search; a spent budget refuses further backtests, and a tool that
  would run many trials reserves them first and refuses, running nothing, when they do not fit;
- `--seal DATE` hides everything from that date on: backtests only see the research view, and
  the sealed segment is evaluated once, by `lockbox_open`, with one frozen config;
- every result carries `evidence`: config hash, data fingerprint, code version, study, trial id(s),
  trial count so far and the sha256 of the canonical result.

## Run it

```bash
vietquant mcp --study demo [--db PATH] [--root DIR]... [--max-trials N] [--seal YYYY-MM-DD] \
    [--macro-store PATH] [--allow-network] [--http HOST:PORT]
```

| Option | Meaning |
| --- | --- |
| `--study NAME` | study that counts every trial (reopening it keeps earlier trials) |
| `--db PATH` | study database (default: the experiment store) |
| `--root DIR` | directory `dataset_load_csv` may read; repeatable. Without it file loading is off |
| `--max-trials N` | study-wide budget, counting trials from earlier sessions |
| `--seal DATE` | lockbox start; a different date is refused once trials exist |
| `--hypothesis TEXT` | stored with a new study |
| `--macro-store PATH` | [macro](macro.md) store the macro tools read, opened read-only (default `$VIETQUANT_MACRO`; otherwise none) |
| `--allow-network` | let `macro_fetch` download series from providers into the macro store (off by default) |
| `--max-runs N` | backtest runs kept in memory for tables and charts (default 32, oldest evicted) |
| `--toolsets A,B` | expose only these [toolsets](#toolsets) (default all; fallback `$VIETQUANT_MCP_TOOLSETS`; unknown name exits 2 listing the valid ones) |
| `--read-only` | expose only tools annotated `readOnlyHint: true` |
| `--http HOST:PORT` | serve [Streamable HTTP](#streamable-http) at `/mcp` instead of stdio |
| `--allow-origin URL` | extra browser Origin accepted over HTTP; repeatable |
| `--token-env NAME` | environment variable holding the bearer token HTTP clients must send; required off loopback |

`python -m vietquant.mcp ...` is equivalent. The default transport is stdio: JSON-RPC 2.0, one
JSON message per line. stdout carries protocol messages only, and logs go to stderr. Lines over
1 MiB are refused with `-32600`. Protocol versions are `2025-11-25` (latest), `2025-06-18`,
`2025-03-26` and `2024-11-05`. Fields newer than the negotiated version are dropped; for versions
before `2025-06-18`, `resource_link` blocks become text lines.

### Claude Code

```bash
claude mcp add vietquant -- vietquant mcp --study demo --max-trials 200
# over HTTP, with the server started separately (see Streamable HTTP)
claude mcp add --transport http vietquant http://127.0.0.1:8765/mcp
```

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "vietquant": {
      "command": "vietquant",
      "args": ["mcp", "--study", "demo", "--max-trials", "200",
               "--seal", "2024-01-01", "--root", "/path/to/bars",
               "--macro-store", "/path/to/macro.sqlite"]
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.vietquant]
command = "vietquant"
args = ["mcp", "--study", "demo", "--max-trials", "200"]

# or over HTTP
[mcp_servers.vietquant_http]
url = "http://127.0.0.1:8765/mcp"
bearer_token_env_var = "VQ_MCP_TOKEN"   # only when the server runs with --token-env
```

### Cursor (`.cursor/mcp.json`) and VS Code (`.vscode/mcp.json`)

```json
{ "mcpServers": { "vietquant": { "command": "vietquant", "args": ["mcp", "--study", "demo"] } } }
```

VS Code uses `"servers"` instead of `"mcpServers"` and takes `"type": "stdio"`, or
`"type": "http"` with a `"url"`.

## Tools

| Tool | Purpose |
| --- | --- |
| `markets` | list venue profiles or describe one (rulebook versions when available); with `on` (YYYY-MM-DD), the rules in force on that date and what their sources do not state |
| `strategies` | built-in strategy names, descriptions and default parameters |
| `dataset_synthetic` | seeded synthetic universe (`seed`, `symbols`, `days`, ...) to a dataset handle |
| `dataset_load_csv` | Bars CSV under an allowed `--root`. For daily bars declare `session` and `market` together, optionally `tz`, `close` and `off_calendar` ([daily labels](data.md)). |
| `backtest` | run through the lab engine; auto-recorded as a trial; returns metrics, `evidence` and links to the run's tables and charts |
| `study_report` | Read `eligibility` and `eligibility_reasons` first. `verdict` is a DSR diagnostic only. Inspect `cohorts`, trial count, PBO and lockbox. |
| `lockbox_open` | One final look per study outside the search budget. MCP does not allow forced reopening, even with budget left. Local Python overrides contaminate the study. |
| `budget` | trials used and remaining, seal state |
| `optimize` | `research.optimize` over a strategy and a `space`; up to `n_trials` trials reserved first |
| `walk_forward` | `walk_forward_optimize` with a `splitter`; `folds x n_trials` trials reserved first |
| `factor_eval` | score `features.expr` expressions as cross-sectional factors; one trial per distinct expression |
| `factor_mine` | budgeted `research.mining` with a seeded proposer; one trial per valid new candidate |
| `audit_lookahead` | `research.lookahead` audit of one strategy; not a trial |
| `labels` | triple-barrier labels of one symbol; not a trial |
| `portfolio_optimize` | `mean_risk`, `herc` or `nco` weights from research-view returns; one trial |
| `analytics` | extended performance summary of a recorded trial (by `trial_id`); not a trial |
| `runs`, `run_table` | [read](#reading-data) runs kept in memory and page their tables |
| `dataset_bars`, `dataset_stats` | page a dataset's bars; per-symbol statistics and return correlations |
| `macro_providers`, `macro_concepts`, `macro_regions`, `macro_search`, `macro_series`, `macro_world`, `macro_fetch` | [point-in-time macro data](#macro-data) |
| `chart` | a [chart](#charts-and-images) of a run, a dataset, a macro series or inline data, as PNG image content |
| `fund_run` | run a simulated hedge fund from a [fund spec](hedge-fund.md#the-fund-spec); one counted trial per pod; returns the report and a Markdown letter |
| `dashboard` | the interactive run [dashboard](#dashboard-view-mcp-apps) for MCP Apps hosts, with a PNG fallback |

A dataset handle stays bound to the bars it was issued for while the server runs. Loading the
same bars from the same source again returns that handle; other bars, or the same bars from
another file, get a new handle, even when their fingerprint shares the existing handle's prefix
or matches its full fingerprint. Treat handles as opaque names and identify data by the full
`data_fingerprint`.

`backtest` takes `dataset`, `strategy`, `params`, `market` (every symbol) or `markets`
(per symbol), `costs`, `slippage`, `account`, `execution`, `benchmark`. Tool failures (budget
spent, unknown dataset, lockbox spent, path outside roots, bad config) return a normal result
with `isError: true` and a text explanation. Protocol faults return JSON-RPC errors: `-32700`
parse, `-32600` invalid request, `-32601` unknown method, `-32602` bad params, `-32002` unknown
resource. From protocol `2025-06-18` on, results also carry `structuredContent` conforming to
each tool's `outputSchema`, and every tool declares `annotations` (`readOnlyHint`,
`openWorldHint`, ...) so a client can auto-approve the read-only ones.


### Toolsets

Fewer tools means fewer mis-selections, and lets an operator expose a narrow profile. Hidden tools are absent from `tools/list`, and `tools/call` on one returns the usual unknown-tool error. Resources and prompts are unchanged (prompts may still mention a hidden tool).

| Toolset | Tools |
| --- | --- |
| `core` | `markets`, `strategies`, `dataset_synthetic`, `dataset_load_csv`, `backtest`, `study_report`, `lockbox_open`, `budget` |
| `research` | `optimize`, `walk_forward`, `factor_eval`, `factor_mine`, `audit_lookahead`, `labels`, `portfolio_optimize`, `analytics` |
| `data` | `runs`, `run_table`, `dataset_bars`, `dataset_stats` |
| `macro` | every `macro_*` tool |
| `charts` | `chart`, `dashboard` |
| `fund` | `fund_run` |
| `video` | `video_brief_schema`, `video_guide`, `video_analyze`, `video_plan`, `video_check`, `video_frame` |
| `ask` | `ask_plan`, `ask_run`, `recipes_list`, `recipe_run`, `card_verify` |
| `evals` | `evals_list`, `evals_info`, `evals_items`, `evals_score`, `training_reward`, `evals_compare` |

`--read-only` keeps strictly the tools with `readOnlyHint: true`, and combines with `--toolsets` (both must allow a tool). It removes everything that registers a dataset, records a trial or fetches: `dataset_synthetic`, `dataset_load_csv`, `backtest`, `lockbox_open`, `optimize`, `walk_forward`, `factor_eval`, `factor_mine`, `portfolio_optimize`, `fund_run`, `macro_fetch`, `ask_run`, `recipe_run`. What remains: `markets`, `strategies`, `study_report`, `budget`, `audit_lookahead`, `labels`, `analytics`, `runs`, `run_table`, `dataset_bars`, `dataset_stats`, `chart`, `dashboard`, `ask_plan`, `recipes_list`, `card_verify`, the six `evals` tools and the six macro readers (`macro_providers`, `macro_concepts`, `macro_regions`, `macro_search`, `macro_series`, `macro_world`). Since no remaining tool creates a dataset or run, `audit_lookahead`, `labels`, `chart` and the data tools can only work with what already exists (earlier trials in the study, the macro store, inline data where the tool accepts it). Tools added by plugins belong to no toolset and are hidden once `--toolsets` is given.

## Reading data

Besides tools, the server exposes MCP resources (`resources/list`, `resources/templates/list`,
`resources/read`) and completion of their ids (`completion/complete`). Everything an agent can
read comes from the research view: a sealed lockbox is never served. Reading never records a
trial or touches the budget.

| URI | Content |
| --- | --- |
| `vietquant://guide`, `vietquant://guide/{topic}` | the [agent guide](#prompts-and-the-agent-guide) (Markdown) |
| `vietquant://study/report.json` | the search-adjusted study report |
| `vietquant://study/trials.csv` | one row per trial (id, seq, source, label, config hash, Sharpe, moments) |
| `vietquant://datasets/{dataset}/summary.json` | symbols, research-view period, fingerprint |
| `vietquant://datasets/{dataset}/bars.csv`, `.../bars/{symbol}.csv` | `symbol,timestamp,open,high,low,close,volume` |
| `vietquant://runs/{trial_id}/summary.json` | metrics, warnings, strategy, period, evidence |
| `vietquant://runs/{trial_id}/equity.csv`, `trades.csv`, `orders.csv`, `positions.csv` | run tables |
| `vietquant://runs/{trial_id}/dashboard.json` | the `kind="backtest"` [dashboard](visualization.md) payload |

A `backtest` result also carries `diagnostics`: up to 10 findings ranked `high`, `warn`, `info`, each with `id`, `title`, `evidence` (`count`, up to 5 `samples`) and a `fix`, plus `truncated` (see [Backtest diagnostics](strategy-audit.md#4-backtest-diagnostics)).

A `backtest` result lists these URIs in `resources` and as `resource_link` content blocks. Runs
live in memory for the server process (`--max-runs`, oldest evicted); an evicted run answers
`-32002` (resource not found). Resources over 200,000 rows are refused; use the tools to page
them instead:

- `runs`: runs in memory, newest first, with headline metrics and URIs.
- `run_table`: `table` (`equity`, `trades`, `orders`, `positions`, `returns`), `offset`, `limit`,
  `format` (`json` or `csv`). `every` or `max_points` thin the equity and returns tables.
- `dataset_bars`: `symbol`, `start`, `end`, `columns`, plus paging.
- `dataset_stats`: per-symbol bars, period, last close, total return, annualised volatility, max
  drawdown, mean volume and missing bars, plus a return correlation matrix. `ppy` sets the
  periods per year of the volatility; without it each symbol's value is inferred from the
  spacing of its own bars, reported per symbol as `periods_per_year` and flagged with
  `periods_per_year_inferred`. The top-level `periods_per_year` is the value every symbol
  shares, or `null` when they differ (for example a 5-minute and a daily symbol).

CSV is RFC 4180 with `\n` line endings and `YYYY-MM-DDTHH:MM:SSZ` timestamps, and decimals are
written as plain strings. Put `%2F` in place of a `/` inside an id.

## Macro data

The macro tools read the point-in-time [macro store](macro.md) named by `--macro-store` (or
`$VIETQUANT_MACRO`), opened read-only. Without a store, the store tools say how to configure
one. `macro_providers`, `macro_concepts` and `macro_regions` are static and work without a store.

| Tool | Arguments | Answer |
| --- | --- | --- |
| `macro_providers` | | providers, keyless or not, the env var a key needs and whether it is set (never its value) |
| `macro_concepts` | `area`, `category` | concept ids, units and provider chains |
| `macro_regions` | `group`, `on` | groups and their dated memberships |
| `macro_search` | `query`, `provider`, `country`, `region`, `frequency`, `concept`, `limit` | series in the store |
| `macro_series` | `series`, `as_of`, `start`, `end`, `strict`, `include` (`values` or `revisions`), `limit`, `format` | the series as known at `as_of` (default now), with `pit_kind` and `available` per point |
| `macro_world` | `concept` or `concepts`, `region`, `on`, `as_of`, `strict`, `prefer` | one row per country with the value, period, source series and publication lag, plus the countries missing |
| `macro_fetch` | `series`, or `concept` with `region`; `start`, `end` | downloads into the store; only with `--allow-network` |

A revision published after `as_of` is invisible, so a backtest-time question gets the
backtest-time answer. `strict=true` drops estimated rows. API keys are read from the server's
environment and scrubbed from error messages. Resources: `vietquant://macro/providers.json`,
`concepts.json`, `regions.json`, `catalog.json`, and `vietquant://macro/series/{series}.json`
or `.csv`.

## Charts and images

`chart` returns an MCP image block (PNG, which vision models see) and a text description with
the chart's numbers (first, last, min, max, period), so a model without vision still gets the
content. Links to the PNG and SVG files follow. The charts are the stdlib [SVG charts rendered
to PNG](visualization.md#png-output); no plotting package is needed.

| `source` | Names | Notes |
| --- | --- | --- |
| `run` | `equity`, `drawdown`, `returns`, `monthly`, `exposure`, `trades` | `trial_id` (default the latest run) |
| `dataset` | `prices`, `correlation`, `<SYMBOL>` | research view only |
| `macro` | the `series` id | `as_of`, `start`, `end` |
| `data` | `kind`: `line`, `area`, `bar`, `histogram`, `scatter`, `heatmap` | the agent's own numbers in `data`: at most 20 series, 10,000 points, heatmaps of 200 per side |

Options: `format` (`png`, `svg` or `both`), `scale` (1-3, default 2), `width`, `height`, `theme`
(`light` or `dark`), `title`. Output is capped at 6 megapixels. The same charts are resources:
`vietquant://runs/{trial_id}/charts/{name}`, `vietquant://datasets/{dataset}/charts/{name}` and
`vietquant://macro/charts/{series}`, where `name` ends in `.png` (served as a base64 `blob`) or
`.svg` (text). Charts with custom options are kept in memory at `vietquant://charts/{id}`
(64 entries). A chart never records a trial.

Outside MCP, `vietquant chart csv|macro|run|data ... --out FILE.png` draws the same charts from
the shell. This suits agents that read image files, such as Claude Code or Codex. `vietquant tool`
draws them with the `chart_render` method ([CLI](cli.md#local-json-tools)).

## Dashboard view (MCP Apps)

`dashboard` (`trial_id`, default the latest run) links the tool to `ui://vietquant/dashboard.html`
through `_meta.ui.resourceUri`. That resource is an [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview)
view (`text/html;profile=mcp-app`). Hosts that support the extension (`io.modelcontextprotocol/ui`)
show the full interactive backtest dashboard in the conversation:

- The view has no network access. The dashboard script and styles are inline.
- It follows the handshake: `ui/initialize`, then `ui/notifications/initialized`, then the host's
  `ui/notifications/tool-result`.
- It reports its height (`ui/notifications/size-changed`) and follows the host theme.

Hosts without MCP Apps get a short text summary and an equity PNG from the same call. The full
payload is in `structuredContent.payload`, not in the text, so it does not fill the model's
context.

## Prompts and the agent guide

`vietquant://guide` is a Markdown guide written for the agent. It covers the workflow, the tool
families, the URI scheme, the budget and lockbox rules, and how to cite evidence. Topics are at
`vietquant://guide/{workflow,data,macro,charts,evidence}`. Prompts (`prompts/list`,
`prompts/get`) start common tasks:

| Prompt | Arguments | Asks the agent to |
| --- | --- | --- |
| `research_plan` | `goal`, `dataset` | write one falsifiable hypothesis and a trial budget before running anything |
| `backtest_review` | `trial_id` (default latest) | read the run's tables and charts and check costs, PSR/DSR, turnover, concentration and the lockbox |
| `macro_brief` | `region`, `as_of` | brief a region from point-in-time series and charts, citing series ids |
| `chart_explain` | `uri` | explain a chart and check it against the underlying table |

## Streamable HTTP

```bash
vietquant mcp --study demo --http 127.0.0.1:8765
VQ_MCP_TOKEN=... vietquant mcp --study demo --http 0.0.0.0:8765 --token-env VQ_MCP_TOKEN
```

The server answers MCP's [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
transport at a single endpoint, `/mcp`:

- `POST` carries one JSON-RPC message and gets a JSON reply. Notifications get `202`.
- `GET` is `405`, and `DELETE` ends the session.
- `initialize` returns an `Mcp-Session-Id`. Later requests must send it: missing is `400`,
  unknown or ended is `404`. A `MCP-Protocol-Version` header naming an unsupported version is `400`.
- Every session shares one study and one set of dataset handles. Calls are serialised, because
  the study database has a single writer.

Security:

- The server binds to loopback unless told otherwise.
- A request whose `Origin` is not a loopback origin, or one added with `--allow-origin`, is
  refused with `403`. This blocks DNS rebinding from web pages.
- Without `--token-env` (loopback only) the `Host` header must also name a loopback address; a
  DNS-rebound page that sends no `Origin` gets `403`.
- Search dimensions are bounds-checked (finite numbers up to 1e15 in magnitude) and a grid above
  100,000 points is refused.
- Binding any other host needs `--token-env NAME`. Clients then send
  `Authorization: Bearer <token>`, and a wrong token gets `401`.
- Bodies over 4 MiB get `413`.
- Remote clients that require HTTPS, such as ChatGPT connectors, need a TLS reverse proxy in
  front. The server itself speaks plain HTTP.

Recorded session (`--seal 2021-01-01 --macro-store ... --allow-network`, driven with Python's
`urllib`, output abbreviated):

```text
initialize           -> 2025-11-25, capabilities completions logging prompts resources tools
tools/list           -> 47 tools
dataset_synthetic    -> ds_73b87b1be8, period end 2020-12-31 (research view)
backtest             -> trial 1; content: text + 4 resource_link
resources/read vietquant://runs/1/equity.csv -> text/csv, 580 rows
chart {"source":"run","name":"monthly"} -> image/png; "Monthly returns heatmap, 2019 to 2020,
                        19 months. Best +13.98% (2020-03), worst -9.54% (2020-02); 9 up months."
macro_fetch ["nyfed:EFFR","fed:H15/RIFLGFCY10_N.B"] -> 6633 and 16209 points ingested
macro_series nyfed:EFFR as_of 2025-06-30 -> last point 2025-06-26 = 4.33, available 2025-06-27T14:00:00Z
dashboard            -> text + image + 2 resource_link; structuredContent.payload
resources/read ui://vietquant/dashboard.html -> text/html;profile=mcp-app, 338951 bytes
```

## Fund simulation

The `fund` toolset has one tool, `fund_run`, which runs the simulated multi-strategy fund of [`vietquant.fund`](hedge-fund.md) from a spec. It does not read market data: the universe is the seeded `synthetic_global` source, and every number is a simulation.

| Argument | Meaning |
|---|---|
| `spec` | the fund spec, an object ([reference](hedge-fund.md#the-fund-spec), example [`examples/fund/global_multistrat.json`](../examples/fund/global_multistrat.json)): `universe`, `pods`, `fund`, optional `platform`, `risk`, `analysis`, `title`, `seed` |

Each pod backtest is recorded as one counted trial of the session study, so a fund assembled from many tries is priced into `study_report`; the call is refused if the remaining trial budget is smaller than the number of pods. The result has `structuredContent` with `title`, `disclaimer`, `warnings`, `meta`, `nav` (with a thinned `nav_path`), `fees`, `investors`, `transactions`, `monthly`, `pods`, `performance`, `risk`, `invariants`, `research` and an `evidence` block (config hash, code version, study, trial ids, seed), plus the Markdown letter and risk report as an embedded `vietquant://funds/<hash>/report.md` resource. `warnings` lists what the numbers leave out (for example a pod that borrowed without `financing.margin_apr`, or traded FX spot without rollover); the Markdown report prints them under the disclaimer, before the letter. The tool is not read-only (it records trials), so `--read-only` removes it.

Bounds, because an agent owns no machine: at most 8 pods, 2,000 calendar days of history and 50 investors; a spec may not contain `study`, `macro`, `store` or any `*_file` path key.

## Video material

The `video` toolset turns a brief (series, news items and sources an agent collected) into material for a finance or quant explainer video. `video_brief_schema` and `video_guide` return the brief's JSON Schema and the workflow guide; `video_analyze` returns facts and ranked insights; `video_plan` returns a storyboard for a template (`market_wrap`, `news_brief`, `explainer`, `deep_dive`); `video_check` audits a storyboard (advisory wording, numbers that trace to no fact, missing sources or disclaimer, pacing, fit, contrast, safe zones); `video_frame` draws one scene as a PNG image with its SVG and alt text. All six are read-only and write no file; the export bundle is `vietquant video export` ([guide](video.md)).

## Questions, recipes and cards

The `ask` toolset answers a research question with a [Research Card](research-cards.md). `ask_plan` turns a question into a checked plan (hypothesis, data, rejection rule, steps) without running anything; `ask_run` runs a plan; `recipes_list` and `recipe_run` list and run the [recipe library](recipes.md); `card_verify` checks the card's hashes and reports the scope of mechanical checks in `assessment` without rerunning commands. For local files, `display` reports the result of comparing selected rendered fields with the embedded card. A matching hash is not independent reproduction. `ask_run` and `recipe_run` run inside the session, so their trials count against the session study, its budget and its sealed lockbox; the other three are read-only. The CLI equivalents are `vietquant ask`, `vietquant recipes` and `vietquant card` ([guide](ask.md)).

## Eval tools

The `evals` toolset (all read only) gives an agent the post-training eval suite without running a model. `evals_list` filters the registry by `suite`, `domain` or `tier` (id, title, domain, family, tier, licence, `gated`, `commercial`); `evals_info` returns one benchmark's spec and the published scores with their source and date; `evals_items` returns up to 20 prompts (no targets) from the local cache and never downloads, so an unfetched benchmark is an error naming `vietquant evals fetch ID`; `evals_score` grades one response against a Target (the `judge` scorer needs a model endpoint and is refused); `training_reward` returns the reward and its breakdown for a completion and a ground truth, as the reward server does; `evals_compare` runs the paired bootstrap on two `vietquant.evals.result/1` files, which must lie under `--root`. Sampling a model is `vietquant evals run`, not a tool. See [Evalbench](evalbench.md) and [Training data](training-data.md).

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
| `audit_lookahead` | the `backtest` fields, `n_signals` (1-40), `n_quiet` (0-20), `seed`; returns `audit.status`, `scope` and `coverage` by order and quiet times | 0 (reports bias, not performance) |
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

Recorded session (sealed at 2020-06-01, `--max-trials 10`, long lines abbreviated):

```text
>> {"method":"tools/call","id":3,"params":{"name":"optimize","arguments":{"dataset":"ds_5462ee083f",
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
<< ... "dataset":"ds_5462ee083f","symbols":["AAA","BBB","CCC","DDD"],
       "period":{"start":"2020-01-01T00:00:00Z","end":"2020-05-31T00:00:00Z","bars":152},
       "research_view":true,"note":"period shows research-view bars only; the sealed lockbox is hidden"
>> {"method":"tools/call","id":3,"params":{"name":"backtest","arguments":{"dataset":"ds_5462ee083f",
       "strategy":"sma_crossover","params":{"fast":10,"slow":40},"costs":{"commission_bps":"5"}}}}
<< ... "period":{"end":"2020-05-31T00:00:00Z",...},"metrics":{"performance":{"total_return":0.1916,...}},
       "evidence":{"config_hash":"9c556d18...","study":"demo","trial_id":1,"n_trials":1,"research_view":true,...}
>> {"method":"tools/call","id":5,"params":{"name":"lockbox_open","arguments":{... same config ...}}}
<< ... "lockbox":{"annualized_sharpe":0.3102,"n_obs":248,"forced":false},"contaminated":false,
       "config_previously_researched":true,...
>> {"method":"tools/call","id":6,"params":{"name":"lockbox_open","arguments":{... same config ...}}}
<< {"result":{"content":[{"type":"text","text":"the lockbox was already opened; MCP cannot take a second look"}],"isError":true}}
```

The backtest above ended before the seal (2020-06-01) although the dataset has 400 bars; the
lockbox then scored 248 bars the agent never saw. Its Sharpe (0.31) against the in-sample 2.9
is the gap the harness exists to expose.

## Limits

- **Not a sandbox.** The server runs in your process with your permissions. The guard rails
  constrain the tool surface, not a hostile client:
  - no shell and no arbitrary paths;
  - CSVs only under `--root` (also inside run configs such as `execution.detail.bars`); SQL,
    `study`, `macro`, store and `*_file` keys are refused;
  - `optimize` and `walk_forward` accept only bare strategy parameters or dotted paths under the
    cost, execution, account and market sections, and re-check every trial's config;
  - no network and a read-only macro store, unless `--allow-network` lets `macro_fetch`
    download into the store;
  - strategy `*_file` parameters are refused.

  Installed plugins are loaded as usual. Use it for trusted local work.
- Over HTTP, the token is the only authentication, and the server speaks plain HTTP. Off
  loopback, put it behind TLS. A connection that sends nothing for 30 seconds is closed, at most
  64 connections are served at once (the rest are closed unanswered), and `Content-Length` must
  be ASCII digits.
- Runs, their tables and chart files live in memory and are lost when the server stops. The
  trials themselves stay in the study database.
- The budget and the seal live in the study database; whoever can edit that file or restart the
  server with another `--db` or study name can reset them. The harness makes an honest agent's
  accounting automatic; it does not stop a determined one.
- The lockbox hides bars from tools, not from files an agent can read itself. Keep sealed data
  outside `--root`, or give the agent only the pre-seal file.
- Backtests and searches run synchronously on the server's single thread; a long run blocks the
  connection. Research-tool timeouts are cooperative (between evaluations), the search tools run
  serially (no worker pool), and `audit_lookahead` aborts when its deadline passes between its
  backtests.
- `audit_lookahead` runs on the research view. `audit.status` is `biased` on a change, `inconclusive` for insufficient orders or no checked time, or `pass` otherwise. `audit.scope` is `none`, `sampled` or `exhaustive` over candidate times only. Read `audit.coverage.signals`, `.quiet` and `.not_checkable` before interpreting a pass.
- `backtest` includes the recorded trial's per-period Sharpe, skewness and non-excess kurtosis in `metrics.significance` (`trial_sharpe`, `trial_skew`, `trial_kurtosis`). The annualised Sharpe and excess kurtosis in `performance` are not direct inputs to the DSR formula. Check `warnings` for omitted venue, universe, margin and cost assumptions.
- Without a `periods_per_year` argument, `backtest`, `lockbox_open`, `optimize`, `walk_forward`, `factor_eval`, `factor_mine` and `portfolio_optimize` infer it from the bar timestamps by the rule in [methodology](methodology.md#annualization) (12 monthly, 52 weekly, 252 for daily bars on weekdays, 365 for real daily bars of a market that trades every day, the mean bars of a session day times those sessions intraday). `metrics.significance` of `backtest`, and the payloads of `optimize`, `walk_forward` and `portfolio_optimize`, report `periods_per_year` and `periods_per_year_inferred`. A `dataset_synthetic` dataset, and its research view, keeps 252 for its daily bars on every calendar day: the generator draws a 252-bar year by construction.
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
