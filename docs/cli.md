# CLI reference

Most commands print JSON to stdout and errors to stderr; `lake`, `exp`, `bench`, `markets`, `providers` and `live` print readable text and accept `--json`. A command exits with `0` on success and `2` on invalid input. The error is one line, `vietquant: error: …`. In `lab`, `data`, `regime`, `rl`, `fund`, `factor`, `hft`, `methods`, `news`, `studio`, `topn` and `vndata` it names the file and the cause: `cannot read nofile.jsn: No such file or directory`, the line and column of malformed JSON, or the line and column name of a CSV price that is not a number, with its text when short. `audit`, `agent`, `evalbench`, `evals`, `exp`, `learn`, `marketplace`, `registry` and `study` name the file and the cause too when a file cannot be read or written. A config can hold credentials, so these messages give positions and field names, not the text of the config; in `lab`, `data`, `regime study` and `rl` any other error, whose text could quote a config value, prints a fixed message such as `invalid lab input`. In `regime`, `fund`, `factor`, `hft`, `methods`, `news` and `video` an output flag that names one of the command's input files is refused (exit `2`), whatever the spelling, symlink or hard link (`video retime --out` may still write over its storyboard). Run `vietquant <command> --help` for the full list of options. `vietquant --help` lists every command from a table in `vietquant/cli/parser.py` without importing the commands' modules; running a command imports only that command's module. `vietquant mcp --help` shows the tool groups as a pointer: an unknown name for `--toolsets` lists the valid ones. All files named below are synthetic examples under [`examples/`](../examples).

## Two distributions

The commands `agent`, `ask`, `card`, `evalbench`, `evals`, `learn`, `marketplace`, `mcp`, `news`, `product`, `publish`, `quickstart`, `recipes`, `registry`, `research-auto`, `studio`, `training` and `video`, and the signal-feed subcommands of `feed` (`init`, `publish`, `close`, `sign`, `verify`, `track`, `show`), belong to the `vietquant-agents` distribution ([install](getting-started.md#install)). `vietquant --help` lists them all; with the core alone it marks them `[needs vietquant-agents]`, and running one prints a single line with the install command and exits 2. The options that write a Research Card from a core command (`lab backtest --card`, `fund … --card`, `hft study --card` and `--json`) do the same. `feed record` and `feed tail` are core commands.

## Kit

| Command | Purpose |
|---|---|
| `vietquant app [--port 8700] [--workspace DIR] [--open]` | The local web app (see [getting started](getting-started.md)). |
| `vietquant plugins [--json]` | List built-in and installed strategies, data sources, cost and slippage models, and market makers. Exits 1 if a plugin fails to load. |
| `vietquant layers [list\|show LAYER\|SLOT\|check\|profile] [--json]`, `layers disable\|enable SLOT:NAME … --profile FILE`, `layers top LAYER\|all --profile FILE` | The layer stack, the slots of each layer and their components; the import rules; the profile that switches components and upper layers off ([guide](layers.md)). Exit 1 when a check fails. |
| `vietquant layers doctor [--layer L] [--strict] [--json]`, `layers deps MODULE [--json]`, `layers extract MODULE… --out DIR [--deferred]` | Import every module of each layer, load every slot component and run its offline `selftest()`; list what a module needs; copy a module and its closure into another project and check that it imports ([guide](layers.md)). Exit 1 when something fails. |
| `vietquant diag run [--out F] -- ARGS…`, `diag report FILE [--top N] [--layer L] [--json]`, `diag compare A B` | Run a vietquant command with per-component timings, counters and errors collected, report them by layer, or compare two runs ([guide](diagnostics.md)). |
| `vietquant data inspect FILE [--frequency F] [--market M] [--session close\|end\|start\|utc_date] [--tz Z] [--fail-on KIND]… [--json] [--html F]` | Audit a CSV or Parquet bars file; `--market` dates daily bars on that venue's calendar and sets the sessions intraday bars should fill, `--session` reads them by the source's declared label, `--tz` localizes naive timestamps. Exits 1 on error-severity issues, and also on any issue of a `--fail-on` kind such as `gap` ([data guide](data.md#check-quality)). |
| `vietquant data convert IN OUT [--session L --market M] [--tz Z]`, `data resample IN OUT --rule R` | Convert between CSV and Parquet (with `--session` and `--market`, restamp daily bars at the venue's daily close; [data guide](data.md#daily-bars-and-their-trading-date)), or aggregate to a coarser interval. |
| `vietquant data query SQL [--database DB] [--out F]` | Run one DuckDB `SELECT`; print CSV or write CSV/Parquet. |
| `vietquant data export-backtest CONFIG --out DIR [--format csv\|parquet]` | Run a backtest and write every result table. |
| `vietquant doctor [--json]` | Report the versions of VietQuant (`0+source` when it runs from a source tree that was never installed) and `vietquant-agents` (`not installed`, or `null` in JSON, without it), Python and the system, for bug reports. |
| `vietquant lab backtest CONFIG [--html F] [--payload F] [--card OUT] [--lang vi\|en]` | Run a backtest config ([reference](configuration.md#backtest-config)). |
| `vietquant lab book [CONFIG] [--seed N] [--duration S] [--html F] [--payload F]` | Simulate an order book ([reference](configuration.md#order-book-config)). |
| `vietquant lab live [CONFIG] [--port 8765] [--speed X] [--open]` | Stream a simulated book live in the browser; served by the `vietquant app` server on `127.0.0.1`. |
| `vietquant lab demo --out DIR [--open]` | Write the demo dashboards and an index page. |
| `vietquant lab synth --symbols A,B --out F [--periods N] [--seed N]` | Write a synthetic OHLCV CSV, one bar per calendar day. Read back from the file, the bars count as real data: a year is 365 of them, where `"synthetic"` data in a config keeps 252. |
| `vietquant lab strategies` | List strategies with their default parameters. |
| `vietquant lab mm-eval [--episodes N] [--seed N] [--episode-s S]` | Score baseline market-making policies. |
| `vietquant regime study CONFIG [--html F] [--json] [--export DIR --format csv\|parquet]` | Run the full regime workflow from one config ([guide](regimes.md)); write a dashboard, print the summary, or export every table. |
| `vietquant regime classify FILE --symbol S [--spec JSON] [--out F]` | Classify the regimes of one symbol in a CSV or Parquet bars file and write the labels as CSV. |
| `vietquant regime jump FILE --symbol S [--n-states K] [--penalty λ] [--train-end ISO] [--continuous] [--insample] [--out F]` | Statistical-jump-model regimes of one symbol as CSV (`ts, ret, state, p_state_*`). Labels are online (causal) unless `--insample` back-tracks the whole-sample path, which warns on stderr ([research methods](research-methods.md#statistical-jump-models)). |
| `vietquant methods conformal-var FILE [--column ret] [--level 0.99] [--gamma 0.005] [--window N] [--out F]` | Adaptive conformal Value-at-Risk of a return column with a Kupiec backtest; prints the summary as JSON. |
| `vietquant methods forecast-compare FILE --actual Y --a A --b B [--horizon H] [--loss squared\|absolute]` | Out-of-sample `R²` (against zero) of two forecast columns and the Diebold–Mariano test. |
| `vietquant methods factor-test ASSETS --candidates F --controls F [--inference asymptotic\|bootstrap\|none] [--lags Q] [--out F]` | Feng–Giglio–Xiu double-selection test; each file holds one column of returns per asset or factor, rows are periods (an index column `ts`/`date` is ignored). |
| `vietquant methods learn-portfolio PANEL --signals A,B --train-end ISO [--label fwd_ret_1] [--cost K] [--random-features P] [--cost-scale COL] [--out F]` | Cost-aware learned portfolio from a long panel (`symbol, ts`, signals, label); prints `β` and the train/test summary. |
| `vietquant methods roughness FILE --column VOL [--log] [--max-lag 30]`, `methods rough-bergomi [--steps N] [--paths N] [--hurst H] [--out F]` | Estimate the roughness exponent `H` of a volatility series; simulate rough Bergomi paths as CSV. |
| `vietquant rl envs [--json]` | List the 15 RL environments with their observation and action spaces ([guide](rl.md)). |
| `vietquant rl check ENV_ID [--config F]` | Assert the environment contract and report steps per second. |
| `vietquant rl agents [--json]` | List every agent (core, extended, `sb3:*`, `torch:*`) and whether it is installed. |
| `vietquant rl run CONFIG [--html F] [--json] [--export DIR --format csv\|parquet] [--save-agent F]` | Train an agent and evaluate it out of sample against baselines. Bar environments and environments that replay fixed data need `split.train_end` ([guide](rl.md#experiments-from-one-config)). |
| `vietquant rl evaluate CONFIG --agent F [--json]` | Evaluate a saved agent without training. |
| `vietquant rl walk-forward CONFIG [--html F] [--json] [--export DIR]` | Retrain and test an agent over successive time folds; paired comparison with baselines and a stitched out-of-sample curve ([tutorial 15](tutorials/15-validating-rl-strategies.md)). |
| `vietquant rl tune CONFIG [--html F] [--json] [--export DIR]` | Grid, random, successive-halving or Hyperband search with a selection-bias report. |
| `vietquant rl offline CONFIG [--html F] [--json] [--export DIR --format csv\|parquet]` | Offline RL study: log or load data, fit offline agents, estimate their value off-policy and online ([tutorial 14](tutorials/14-offline-rl-and-ope.md)). |
| `vietquant rl marl CONFIG [--html F] [--json] [--export DIR --format csv\|parquet]` | Train learners together in the agent-based market: independent, fictitious play, league or centralised critic ([tutorial 16](tutorials/16-multi-agent-markets.md)). |
| `vietquant fund run SPEC [--seed N] [--json OUT] [--html OUT] [--markdown OUT] [--card OUT] [--lang vi\|en]`, `fund demo [--seed N] [...]` | Simulate a hedge fund from one JSON spec on a synthetic global universe: pods, platform, fees, investors, risk and report; `demo` runs the built-in example ([guide](hedge-fund.md), [reference](#vietquant-fund)). |
| `vietquant training list\|sample\|recipe\|build\|verify\|score\|overlap\|corpus\|reward-server\|from-evals\|decontam\|integrate\|rft …` | LLM training data: list the exercise generators, defects and scenarios; print a sample; build a dataset directory from a recipe; re-hash it; grade completions; clean and shard your own texts ([guide](training-data.md)); serve rewards, build RL data from benchmark train splits, decontaminate, write framework files and rejection-sample a model ([post-training](post-training.md)). |
| `vietquant training from-evals\|decontam\|rft\|integrate\|reward-server …` | Post-training: RL and SFT-prompt data from benchmark train splits, decontamination against eval splits, rejection sampling, framework files for TRL, verl, OpenRLHF, LLaMA-Factory, Axolotl and `verifiers`, and the OpenRLHF reward server ([guide](post-training.md)). |
| `vietquant video schema\|example\|analyze\|plan\|check\|frame\|export\|retime\|guide …` | Material for finance videos from an agent's brief: analysis, storyboard, audit, SVG/PNG frames, the export bundle (captions, voice-over script, animation components and spec, preview player) and retiming to measured voice-over ([guide](video.md)). |
| `vietquant studio data demo\|fetch\|import … --out DIR` | Build a hashed market dataset: synthetic demo, SSI or DNSE with your keys (`--source ssi\|dnse --start --end --index\|--symbols`), or your CSV export ([guide](studio.md)). |
| `vietquant studio market DATA --out DIR [--date ISO] [--lang vi,en] [--brand B] [--llm]` | Daily market report bundle: X threads, articles, charts, a TikTok carousel, facts and a hash manifest ([tutorial 19](tutorials/19-studio-reports.md)). |
| `vietquant studio myth DATA NAME --out DIR [--hold N] [--start ISO] [--end ISO] [--n-random N] [--seed N]`, `studio myths` | Test a popular trading belief under VN rules and costs against same-day random entries; list the built-in beliefs. |
| `vietquant studio history DATA --out DIR [--index VNINDEX] [--date ISO] [--threshold 0.10]` | An index in history: drawdown episodes at or beyond the threshold, the largest one-session moves and monthly returns. |
| `vietquant studio audit --trades F\|--returns F --out DIR [--data DIR] [--n-trials N] [--client NAME]` | Independent strategy review bundle with significance, robustness and VN rule checks. |
| `vietquant studio verify DIR` | Re-check a bundle's hashes, post lengths, numbers, wording and disclaimers; exits 1 on any problem. |
| `vietquant lake info\|ingest\|declare-closed\|query\|compact\|export` | Local Parquet data lake ([guide](lake.md), [reference](#vietquant-lake)). |
| `vietquant exp ls\|show\|compare\|reproduce\|rm` | Experiment registry ([guide](experiments.md), [reference](#vietquant-exp)). |
| `vietquant study [--db PATH] list\|show NAME\|report NAME [--json]\|seal NAME --start ISO` | Search accounting: list studies, show their trials, print the deflated-Sharpe and PBO verdict, seal a lockbox ([guide](studies.md)). |
| `vietquant mcp --study NAME [--db PATH] [--root DIR]… [--max-trials N] [--seal ISO] [--macro-store PATH] [--allow-network] [--max-runs N] [--http HOST:PORT [--allow-origin URL]… [--token-env NAME]]` | Serve VietQuant to AI agents over the Model Context Protocol (stdio or Streamable HTTP): tools, readable data and macro resources, PNG charts, prompts and an MCP Apps dashboard; every backtest is a counted trial ([guide](mcp.md)). |
| `vietquant chart csv FILE --y COL[,COL] [--x COL] [--kind line\|area\|bar\|scatter\|histogram]`, `chart macro SERIES [--store PATH] [--as-of ISO] [--start D] [--end D]`, `chart run PAYLOAD [--name equity\|drawdown\|returns\|monthly\|exposure\|trades]`, `chart data SPEC\|- [--kind K]`, each with `--out F.png\|F.svg [--scale 2] [--width W] [--height H] [--title T] [--theme light\|dark]` | Draw a chart as PNG or SVG from a CSV, a macro series, a `lab backtest --payload` file or a JSON data spec, and print a text description of its numbers ([guide](mcp.md#charts-and-images)). |
| `vietquant trapbench run [--profile guarded\|default] [--json] [--trap ID]…`, `trapbench export DIR` | Compare guarded or default settings with separately implemented reference cases from the same project. Report the direction of a miss, or export the worlds for other frameworks ([guide](trapbench.md)). |
| `vietquant optimize CONFIG --space JSON [--sampler grid\|random\|lhs\|halving\|hyperband\|tpe\|gp\|genetic\|cmaes\|NAME] [--trials 50] [--objective sharpe] [--min-trades N] [--workers N] [--engine serial\|thread\|process] [--seed N] [--timeout S] [--cache F] [--study DB --study-name NAME] [--wfo TRAIN,TEST[,STEP]] [--anchored] [--purge N] [--embargo N] [--json] [--html F]` | Search the parameters of a lab backtest config, optionally as walk-forward optimisation; every trial can be counted in a study ([guide](optimization.md)). `NAME` is any sampler of the `samplers` slot. |
| `vietquant factor eval EXPR --data F [--symbols A,B] [--label] [--engine auto\|python\|numpy] [--cache [DIR]] [--tail N] [--out F] [--html F]`, `factor mine --data F --study DB [--proposer grammar_random\|mutate] [--rounds N] [--batch N] [--metric rank_ic\|ic_ir\|sharpe] [--holdout F] [--json] [--html F]` | Evaluate one factor expression on a bars file, or propose, score and record candidate expressions with a deflated verdict ([guide](expressions.md)). |
| `vietquant hft run CONFIG [--json] [--out F] [--html F]`, `hft validate TAPE [--tick-size T] [--lot-size L]`, `hft synth OUT [--seed N] [--duration-s S]` | Tick-level backtest with queue position and two-clock latency; check or synthesise an L2 event tape ([guide](hft.md)). |
| `vietquant hft study [TAPE] --tick-size T [--instrument I] [--signal NAME]… [--horizons H] [--venue V] [--ref DIR --ref-instrument I --ref-tick-size T] [--card F] [--json F]` | Order-flow signals on a recorded tape (and `ref_lead` against another venue), out-of-sample tests, markouts and a Research Card ([guide](crypto-alpha.md)). |
| `vietquant hft calibrate TAPE [--instrument I] [--venue V] [--lake] [--out F] [--json]`, `hft divergence --orders REC --tape TAPE` | Feed and order latency, queue model and fees from a recording; simulated against real fills ([guide](hft-calibration.md)). |
| `vietquant audit lookahead CONFIG [--n-signals N] [--n-quiet N] [--min-signals N] [--seed N] [--tolerance X] [--json]`, `audit recursive CONFIG [--warmup N] [--indicator NAME:PARAM] [--feature MODULE:CALLABLE] [--json]` | Report changed decisions and checked versus candidate times on truncated data (0 pass, 1 biased, 3 inconclusive, 2 invalid), or features that depend on how much history they saw ([guide](strategy-audit.md)). |
| `vietquant calibrate impact --fills F --bars F [--model sqrt_impact\|almgren_chriss] [--reference open\|prev_close] [--json]` | Least-squares fit of market-impact coefficients from your own fills ([guide](orders.md)). |
| `vietquant vndata reference\|flows PROVIDER METHOD [args] [--on D] [--symbols S…] [--board B] [--out F] [--format csv\|json]`, `vndata snapshot PROVIDER METHOD [args] --root DIR [--name N] [--key K]`, `vndata cite FILE` | Fetch Vietnamese reference and flow tables from `ssi-vn` or `dnse-vn` with a citation written next to the output, store point-in-time snapshots, or check a stored citation and content hash ([guide](data.md)). |
| `vietquant macro providers\|search\|fetch\|sync\|import\|show\|revisions\|panel\|regions …`, `macro concepts`, `macro world CONCEPT --areas A,B [--as-of ISO] [--strict] [--prefer fresh\|chain] [--csv F]`, `macro sync-concepts --basket NAME [--concepts …] [--areas …]`, `macro watch SERIES… [--every 5m] [--iterations N] [--once]` | Find and fetch macro series from world providers into the point-in-time store (`--store`, `$VIETQUANT_MACRO`, `~/.vietquant/macro.sqlite`), import your own CSV, show a series as known on a date, list revisions, build panels, compare countries for a concept, and poll latest-only sources on a schedule ([guide](macro.md)). |
| `vietquant filings sec-facts\|sec-frame\|edinet\|esef\|to-fundamentals …` | Company financial statements from SEC EDGAR, EDINET and ESEF dated by filing acceptance, and export to the point-in-time fundamentals CSV ([guide](macro.md#company-filings-micro-data-point-in-time)). |
| `vietquant bench [--quick]` | Benchmark the engines ([guide](performance.md), [reference](#vietquant-bench)). |
| `vietquant markets [ID] [--json] [--history] [--on ISO] [--html F --year N --reference P]` | List market profiles, print one profile's rules, every dated version of them with sources (`--history`), the version in force on a date (`--on`), or write its calendar, session and price-band dashboard ([guide](markets.md)). |
| `vietquant providers [NAME] [--json]` | List data and broker providers with what they offer, whether they need a key and what was verified live, or describe one ([guide](providers.md)). |
| `vietquant live run CONFIG [--mode backtest\|paper\|testnet\|live] [--live] [--duration S] [--json] [--html F]` | Run a trading node. Exits 3 if the kill switch fired. Real orders need `--live` and the config acknowledgement ([guide](live.md)). |
| `vietquant live replay CONFIG [--json] [--html F]` | Run the config's replay section as a deterministic backtest. |
| `vietquant live kill CONFIG [--mode M] [--reason R]`, `live kill CONFIG [--mode M] --status\|--reset [--reason R]` | Trip the kill switch of the node that runs a config (it cancels every open order; a `testnet` or `live` session of the Telegram bot that runs the config is paused, see [bot](bot.md#safety)), show its state, or re-arm it; a reset first appends who (`cli:<login>`) and why to the node's kill-switch audit file and clears nothing when that fails (exit 1) ([guide](live-crypto.md#kill-switch)). |
| `vietquant live audit RECORDING… [--config CONFIG] [--provider-rules] [--fill-window S] [--json]` | Check every order, fill, position and account event of a recording against the rules, the market data and the config's limits; exit 1 on a violation ([guide](live.md#replay-and-recording)). |
| `vietquant bot telegram CONFIG [--env-file F] [--setup] [--drop-pending] [--allow-live] [--log-level L]`, `bot check CONFIG [--env-file F] [--online]`, `bot health CONFIG [--max-age S]` | Run the Telegram bot that starts, watches, tunes and stops trading sessions and runs research jobs from a chat, validate its config, or check that a running bot is alive (a container health check) ([guide](bot.md)). |
| `vietquant feed tail PROVIDER --symbols S [--channels C] [--limit N] [--duration S]` | Print a provider's normalised live events as JSON lines. |
| `vietquant feed record PROVIDER --symbols S --out DIR [--channels C] [--duration S] [--gzip] [--kinds K]` | Record a live feed to JSONL files that `live replay` can read. |
| `vietquant ask QUESTION`, `quickstart`, `research-auto QUESTION --out DIR` | Ask a question and get a Research Card ([reference](#research-cards-ask-and-recipes), [guide](ask.md)). |
| `vietquant card show\|verify\|render\|reproduce` | Read, re-hash, convert and rerun Research Cards ([reference](#research-cards-ask-and-recipes), [guide](research-cards.md)). |
| `vietquant recipes list\|show\|run` | 76 ready-made research questions ([guide](recipes.md)). |
| `vietquant data catalog`, `data pack build\|verify\|show\|export` | Data sources with their licences; content-hashed data packs ([catalog](data-catalog.md), [packs](data-packs.md)). |
| `vietquant news ingest\|fetch\|query\|stats\|event-study\|brief` | Point-in-time news and event studies ([guide](news-events.md)). |
| `vietquant feed init\|publish\|close\|sign\|verify\|track\|show` | A hash-chained signal log and its track record ([guide](signal-feed.md)). |
| `vietquant product make CARD --as thread\|article\|video-brief\|paper\|pitch` | Products from a card ([guide](products.md)). |
| `vietquant registry add\|verify\|list\|site\|reproduce` | A directory of sealed cards and its static site ([guide](registry.md)). |
| `vietquant agent skills\|show\|install\|mcp-config` | Agent skills and MCP configuration ([guide](agent-skills.md)). |
| `vietquant evalbench info\|export\|run\|score\|leaderboard` | The evaluation benchmark ([guide](evalbench.md)). |
| `vietquant evals list\|info\|fetch\|export\|run\|score\|import\|report\|leaderboard\|compare\|gate\|sweep` | Public quant, finance and business benchmarks: fetch pinned data, sample a model, grade, compare checkpoints, gate a release ([guide](evals.md)). |
| `vietquant publish hf-dataset\|hf-model` | Hugging Face publishing, a dry run unless `--yes` ([guide](publishing.md)). |
| `vietquant marketplace index\|verify\|list\|show\|install-plan` | A plugin index with hash and signature checks ([guide](marketplace.md)). |
| `vietquant learn list\|lesson\|exercise\|submit\|progress` | The Vietnamese and English course ([guide](learn.md)). |
| `vietquant serve [--host H] [--port 8800] [--tokens SPEC] [--workspace DIR] [--experiments-dir DIR] [--macro-store PATH] [--node CONFIG]… [--allow-live] [--max-trials 200] [--max-workers 2] [--research-timeout 120]` | The authenticated API server with backtest, research and read-only macro and chart endpoints; `--new-token` and `--hash-token` manage tokens ([guide](deployment.md)). |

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

## `vietquant fund`

Runs a simulated multi-strategy fund end to end and writes its report. The spec is strict JSON ([reference](hedge-fund.md#the-fund-spec)); [`examples/fund/global_multistrat.json`](../examples/fund/global_multistrat.json) is the example and `vietquant fund demo` runs the same fund without a file. Every result is a simulation on synthetic data.

```console
$ vietquant fund run SPEC [--seed N] [--json OUT] [--html OUT] [--markdown OUT]
$ vietquant fund demo [--seed N] [--json OUT] [--html OUT] [--markdown OUT]
```

| Option | Effect |
|---|---|
| `--seed N` | override the seed in the spec (`demo`: the example seed, 7) |
| `--json OUT` | write the report as JSON (the same object the MCP `fund_run` tool returns) |
| `--html OUT` | write a self-contained HTML investor report with inline charts |
| `--markdown OUT` | write the letter and risk report as Markdown |

With none of the three outputs the Markdown report is printed to stdout; with any of them the command prints one `wrote PATH` line per file. Relative `*_file` strategy parameters resolve against the spec's directory. A bad spec, an unknown symbol or an unreadable file exits with `2` and a one-line message that names the offending field:

```text
vietquant: error: pods[0].strategy.name must be one of ['buy_and_hold', 'carry', 'executor_controller', 'framework', 'inverse_volatility', 'macro_filter', 'ml_signal', 'multi_factor_blend', 'nested', 'optimized_portfolio', 'pairs_trading', 'pipeline', 'residual_momentum_ls', 'risk_parity_vol_target', 'sma_crossover', 'stat_arb_pca', 'trend_following', 'tsmom', 'value_momentum_ls', 'xs_momentum', 'xs_momentum_ls', 'zscore_reversion']
```

## Research Cards, ask and recipes

Every command here writes or reads a [Research Card](research-cards.md). A card path ending in `.json`, `.md` or `.html` picks the format. Results are statistics and simulations, never investment advice.

```console
$ vietquant ask QUESTION [--lang vi|en] [--seed N] [--days N] [--market ID] [--csv FILE | --pack DIR] [--root DIR] [--max-trials N] [--llm] [--plan] [--card OUT] [--json]
$ vietquant quickstart [--lang vi|en] [--out DIR] [--open]
$ vietquant research-auto QUESTION --out DIR [--budget 40] [--max-hypotheses N] [--min-trials 8] [--dsr-threshold P] [--pack DIR --root DIR] [--lang vi|en] [--seed N] [--days N] [--market ID]
```

| Command | Effect |
|---|---|
| `ask` | Plan a falsifiable hypothesis with its rejection rule, run it on seeded synthetic data (or a CSV or pack under `--root`) and print the card. `--plan` prints the plan and runs nothing; `--llm` lets a model propose the plan and needs the `VIETQUANT_LLM_*` variables ([guide](ask.md)). A `--market` that no profile registers is refused before planning (exit `2`, with the list of known ids), here and in `research-auto`. |
| `quickstart` | Run the SMA 20/50 recipe, write `card.json`, `card.md` and `card.html` into `--out` and print the next commands. |
| `research-auto` | Vary the question's family, count every trial in one study, stop at the budget or when the evidence stays insufficient, and write one card per hypothesis plus a summary card. |
| `card show CARD` | Print a terminal summary. |
| `card verify CARD …` | Re-hash cards and compare the visible title, claim and verdict of `.md`/`.html` files with their sealed JSON; exits 1 when a card was edited. |
| `card check CARD … [--json]` | Report integrity, replay support (parsed, not run), the structured claim check and the self-reported lockbox, each on its own; runs nothing and exits 1 for an unsealed, tampered or self-contradicting card ([guide](research-cards.md#check)). |
| `card render CARD --format md\|html\|json --out OUT` | Write a card in another format. |
| `card reproduce CARD [--root DIR]` | Rerun the card's command and compare hashes. |
| `recipes list [--category C] [--lang vi\|en] [--json]`, `recipes show ID [--lang L]` | List the 76 recipes or print one with the plan it runs. |
| `recipes run ID [--lang L] [--seed N] [--days N] [--market ID] [--pack DIR --root DIR] [--max-trials N] [--card OUT] [--json]` | Run one recipe and print its card. `--market` must be a registered market id, and `recipes run` refuses it for a recipe whose steps do not depend on the market (exit `2`). |

`--card OUT` also exists on `lab backtest`, `fund run`, `fund demo`, `video export`, `training build`, `evalbench run|score`. `news event-study` and `feed track` take `--out` for the card. Badges are described in [badges](badges.md).

## Data catalog and data packs

```console
$ vietquant data catalog [--json] [--kind KIND] [--source NAME]
$ vietquant data pack build NAME INPUT … [--out PATH] [--root DIR] [--description T] [--source NAME] [--licence T] [--redistribution allowed|"not allowed"|"check terms"] [--file-redistribution PATH=VALUE] [--file-licence PATH=TEXT] [--derived-from PATH=INPUT] [--note T]
$ vietquant data pack verify PACK [--root DIR] [--allow-missing] [--json]
$ vietquant data pack show PACK [--json]
$ vietquant data pack export PACK --out DIR [--root DIR] [--skip-restricted] [--dry-run]
```

`data catalog` lists each source with its authentication, licence, redistribution terms, point-in-time dating and what was verified ([guide](data-catalog.md)). `data pack build` records for each file its redistribution verdict, its licence text and the `basis` of the verdict (the data catalog, a lake's source, or a value you asserted); a looser verdict than the source's needs licence text (`--licence` or `--file-licence`), and a file made from other inputs (`--derived-from`) keeps the strictest verdict of its inputs unless you assert one. `data pack verify` re-hashes a local copy and exits 1 on a mismatch or a missing file. `data pack export` refuses, before copying anything, when a file may not be redistributed (not `allowed`, or `allowed` without a licence text); `--skip-restricted` leaves those files out instead and `--dry-run` only lists what would be copied ([guide](data-packs.md)).

## `vietquant news`

A point-in-time news store: a query as of a time sees only what had been captured by then. Only `news fetch` uses the network ([guide](news-events.md)).

| Command | Purpose |
|---|---|
| `news ingest FILE … --db DB [--format jsonl\|csv\|feed] [--source S] [--lang L] [--tickers T] [--match-tickers T] [--captured-at ISO] [--tz ZONE] [--dedupe-hours N] [--skip-invalid] [--json]` | Read JSONL, CSV or RSS/Atom files into the store. |
| `news fetch URL --db DB [--timeout S] [--max-bytes N] …` | Download one RSS/Atom feed and ingest it. |
| `news query --db DB [--as-of D] [--since D] [--tickers T] [--source S] [--lang L] [--limit N] [--tz ZONE] [--json]` | Items known at a time, oldest first. |
| `news stats --db DB [--as-of D]` | Counts and ranges of what is known at a time. |
| `news event-study (--db DB --as-of D \| --events F) (--data F \| --pack P) [--model market\|mean] [--windows A:B,…] [--primary W] [--alpha A] [--min-events N] [--lang L] [--label T] [--out CARD] [--detail-json F] [--json]` | Abnormal returns around events (CAR, t-test, sign test); writes a card. |
| `news brief --db DB --series F --as-of D --out brief.json [--symbol S] [--benchmark S] [--lang L] [--tickers T] [--platform P] [--template T] …` | A [video](video.md) brief from stored news and a bars file. |

## `vietquant feed` (signal log)

`feed record` and `feed tail` stream provider events (above). The other subcommands keep a pre-registered, hash-chained log of target exposures in [-1, 1] and turn it into a track record ([guide](signal-feed.md)).

| Command | Purpose |
|---|---|
| `feed init LOG --name N [--at ISO] [--lang L] [--description T]` | Create a log. |
| `feed publish LOG --id ID --instrument I --exposure X --horizon-days N --rationale T --card CARD [--at ISO]` | Append a signal tied to a card. |
| `feed close LOG --id ID --price P [--at ISO]` | Append the close of an open signal. |
| `feed sign LOG --key KEY` | Sign the chain head with `ssh-keygen -Y sign`. |
| `feed verify LOG [--expect-head HASH] [--allowed-signers F --principal P] [--json]` | Check the chain and the open and close rules; with `--allowed-signers`, exit 1 unless the signature is valid (a missing signature file fails too). |
| `feed track LOG --prices CSV [--out CARD]` | The realised track record as a card. |
| `feed show LOG [--json]` | Print the signals and the state. |

## Products, registry and publishing

| Command | Purpose |
|---|---|
| `product make CARD --as thread\|article\|video-brief\|paper\|pitch [--out F] [--lang L] [--as-of D] [--template T] [--platform P] [--theme T] [--target-seconds N] [--provider P] [--symbols S] [--instruments I] [--duration S]` | One product from one card, built from the card's numbers and checked for advisory wording ([guide](products.md)). |
| `registry add CARD --registry DIR [--by WHO] [--at WHEN]` | Verify a card and admit it ([guide](registry.md)). |
| `registry verify --registry DIR`, `registry list --registry DIR [--kind K] [--verdict V] [--badge B] [--json]`, `registry site --registry DIR --out DIR [--lang en\|vi] [--base-url URL] [--docs-url URL] [--leaderboard-url URL]` | Re-hash everything, list (and filter) the cards, build the static site. |
| `registry reproduce [ID] --registry DIR --by WHO --at WHEN` | Rerun a card's command and record whether the result hash matches. |
| `registry policy --registry DIR [--apply] [--json]` | Preview which badges would change under the current badge policy, and why; `--apply` rewrites only `index.json` ([guide](registry.md#badge-policy)). |
| `publish hf-dataset FOLDER --repo USER/NAME [--private] [--token-env VAR] [--revision B] [--endpoint URL] [--message T] [--dry-run] [--yes] [--json]`, `publish hf-model …` | Push to the Hugging Face Hub. It prints the plan unless `--yes` is given; the token comes from an environment variable ([guide](publishing.md)). |

## Agents, evalbench, marketplace and course

| Command | Purpose |
|---|---|
| `agent skills [--json]`, `agent show NAME [--file PATH]` | List the skills; print one as installed ([guide](agent-skills.md)). |
| `agent install --target claude\|codex\|cursor\|generic [--dir D] [--skills A,B] [--force] [--full] [--study S] [--max-trials N] [--seal YYYY-MM-DD]` | Write skills for a coding assistant; it refuses to overwrite files you edited unless `--force`. |
| `agent mcp-config --target T [--study S] [--max-trials N] [--seal D]` | Print the MCP server configuration. |
| `evalbench info [--json]`, `evalbench export --out F [--set v1] [--lang L] [--category C] [--limit N] [--prompts-only]` | Describe the task set; write the items as JSONL ([guide](evalbench.md)). |
| `evalbench run [--model M] [--label NAME] [--base-url URL] [--concurrency N] [--cache F] [--out F] [--card F] …` | Run an OpenAI-compatible endpoint or the baseline. |
| `evalbench score RESPONSES --model M [--out F] [--card F] …`, `evalbench leaderboard RESULT.json … [--json F] [--markdown F] [--html F] [--lang en\|vi] [--base-url URL] [--docs-url URL] [--registry-url URL]` | Grade a JSONL of `{id, response}` rows; merge results into a leaderboard. |
| `marketplace index ARTIFACT --index F --url URL --source URL [--author A] [--license L] [--signature S] [--principal P]` | Add a built wheel or sdist to an index ([guide](marketplace.md)). |
| `marketplace verify NAME --index F --artifact FILE [--version V] [--allowed-signers F] [--require-signature] [--json]`, `marketplace list --index F [--json]`, `marketplace show NAME --index F [--version V]`, `marketplace install-plan NAME --index F [--version V] [--installer uv\|pip\|both]` | Check a download against its entry; list and show entries; print the hash-pinned install commands. Nothing is downloaded or installed. |
| `learn list`, `learn lesson LESSON`, `learn exercise LESSON [N] [--solution] [--student ID]`, `learn submit LESSON N --answer A`, `learn progress` | The eighteen-lesson course; the language defaults to Vietnamese (`--lang en`) and progress is a local JSON file ([guide](learn.md)). |

## `vietquant evals` and post-training

The guides are [Evals](evals.md) and [Post-training](post-training.md). The API key is read from `VIETQUANT_LLM_API_KEY` only; the judge reads `VIETQUANT_JUDGE_BASE_URL` and `VIETQUANT_JUDGE_API_KEY` first.

| Command | Purpose |
|---|---|
| `evals list [--suite S] [--domain D] [--tier T] [--family F] [--json \| --markdown]`, `evals info BENCHMARK [--json]` | List the registry; show one benchmark with its source, licence, scorer and citation. |
| `evals fetch [BENCHMARK] [--suite S] [--offline] [--refresh]` | Download pinned data into the cache and write the SHA-256 manifest. |
| `evals export BENCHMARK --out FILE [--prompts-only] [--split S] [--sample N [--sample-seed S] \| --limit N] [--offline]` | Write the items as JSONL, with or without targets. |
| `evals run [BENCHMARK] [--suite S] --model M --out DIR [--label L] [--base-url URL] [--n N] [--temperature T] [--top-p P] [--max-tokens N] [--reasoning-effort LEVEL] [--seed S] [--concurrency N] [--timeout S] [--retries N] [--cache FILE] [--judge-model M] [--judge-base-url URL] [--judge-n N] [--judge-max-tokens N] [--split S] [--sample N [--sample-seed S] \| --limit N] [--card] [--date D] [--offline]` | Sample an OpenAI-compatible endpoint, grade, and write one result per benchmark. Exit 1 when a request failed. |
| `evals score BENCHMARK RESPONSES.jsonl --model M --out FILE [--label L] [--card FILE] [--ignore-unknown] [--cache F] [--judge-model M] [--judge-base-url URL] [--judge-n N] [--judge-max-tokens N] [--split S] [--sample N [--sample-seed S] \| --limit N] [--date D] [--offline]` | Grade responses sampled elsewhere. Exit 1 when the judge failed on an item. |
| `evals import BENCHMARK FILE --model M --out FILE [--label L]` | Bring in the result of an adapter-tier benchmark's own harness. |
| `evals report RESULT … [--html F] [--markdown F] [--json F]`, `evals leaderboard RESULT … [--html F] [--markdown F] [--json F] [--lang en\|vi] [--base-url URL] [--docs-url URL]` | One model's results; several models ranked, in English or Vietnamese. Results on different items are refused. |
| `evals compare A.json B.json [--json F]` | Paired comparison of two results on the same items, with a confidence interval and a two-sided `p_value`. |
| `evals gate RULES.json RESULT …` | Check results against rules. Exit 1 when a rule fails. |
| `evals sweep CHECKPOINTS.json --out DIR [--suite S] [--benchmark ID]` plus the sampling, judge and data options of `evals run` | Evaluate several checkpoints on the same items; a change is marked only when it stays significant after Holm's correction across the table. |
| `training from-evals --suite SUITE\|IDS --out DIR [--format F] [--parquet] [--allow-noncommercial] [--against SUITE\|IDS] [--no-decontam] [--n N\|auto] [--threshold T] [--scope question\|full] [--skip-unavailable] [--limit N] [--offline] [--force] [--name NAME] [--json]` | Build training data from benchmark train splits, with each licence recorded and eval items removed. |
| `training overlap RECIPE_OR_DIR [--against IDS] [--fail-on-overlap] [--json]` | Count exact exercise matches separately from related families. With `--fail-on-overlap`, an exact match exits 1. |
| `training decontam DATASET --against-suite SUITE\|IDS [--n N\|auto] [--threshold T] [--scope question\|full] [--skip-unavailable] [--offline] [--out F] [--fail-on-overlap] [--json]` | Find or drop training rows that overlap evaluation items. |
| `training rft PROMPTS … --model M --out DIR [--base-url URL] [--n N] [--temperature T] [--top-p P] [--max-tokens N] [--seed S] [--concurrency N] [--cache F] [--threshold T] [--keep K] [--pairs P] [--limit N] [--force]` | Rejection sampling from your own model: accepted completions as SFT rows, accepted-versus-rejected pairs as DPO rows. |
| `training integrate trl\|verl\|openrlhf\|llamafactory\|axolotl\|verifiers DATASET [--out DIR] [--name NAME] [--limit N] [--marker M]` | Write the files a training framework needs for a dataset. |
| `training reward-server [--host H] [--port P] [--token T] [--max-bytes N] [--marker M] [--format-weight W] [--length-weight W] [--length-target N] [--length-limit N] [--verbose]` | Serve the reward over HTTP for a trainer in another process. |

## `vietquant lake`

Inspect, fill, query, compact and export the local [data lake](lake.md). It needs the `data` extra (pyarrow and duckdb). Every subcommand takes `--root DIR`, which defaults to `$VIETQUANT_LAKE` or `~/.vietquant/lake`. An invalid request exits with `2` and a one-line message.

| Command | Purpose |
|---|---|
| `lake info [--hashes] [--coverage] [--json]` | List what the lake holds: one row per kind, interval, venue and symbol, with partitions, files, rows, first and last timestamp and size. `--hashes` adds a content hash per series; `--coverage` lists the recorded ranges instead, with `status` (what the range is evidence of: `complete`, `partial`, `unchecked`, `closed`, `unknown` or `conflict`), `source`, `licence_ref`, `basis`, `as_of` (the earliest fetch in the range) and `updated`. |
| `lake ingest PROVIDER --symbols S [S ...] --start T [--end T] [--interval 1d] [--venue V] [--calendar MARKET] [--strict] [--refetch] [--refresh-before T] [--partial-last-bar raise\|warn\|drop\|allow] [--json]` | Fetch the bars that the lake does not cover yet from a registered provider. `S` is `SYMBOL` or `VENUE:SYMBOL`; `T` is an ISO date or datetime (UTC without an offset); a bare `--end` date includes the whole day, and the default end is now. An empty answer is never recorded as covered, so it is asked again next run; with `--calendar` (for example `vn.hose`) an empty answer over weekends, holidays and lunch breaks is recorded `closed`, missing sessions are counted and a trading day stored under two timestamps is reported as conflicting. Each symbol line shows its status (`fetched`, `up_to_date`, `empty`, `rejected` or `failed`), the coverage of the requested range, changed rows, the stored bars the source has re-adjusted since (`readjusted N`, only when not zero) and the ranges still uncovered. `--strict` stores nothing when the audit finds an error-severity issue. `--refetch` ignores the coverage log; `--refresh-before T` asks again for recorded ranges first fetched before `T`. A last bar fetched before its session closed is still forming: by default (`warn`) it is stored with a warning and refetched on the next run. Exits `1` if any symbol failed or was rejected. |
| `lake declare-closed --symbols S [S ...] --start T --end T --basis TEXT [--interval 1d] [--venue V]` | Record a range in which no bar can exist (a suspension, a delisting) as `closed`, with the reason you give as its `basis`. Refused when the range already holds bars. |
| `lake query SQL [--format text\|csv\|json]` | Run DuckDB SQL over the views `bars`, `trades`, `quotes` and the other kinds. |
| `lake compact [--kind K] [--min-files 2] [--json]` | Merge small files per partition and verify that the content hash is unchanged. |
| `lake export OUT (--sql SQL \| --interval I --symbols S [S ...] [--venue V] [--start T] [--end T])` | Write a query result or a bar selection to a `.csv` or `.parquet` file. |

A session on a lake filled by an offline provider (see the [lake guide](lake.md#4-incremental-ingestion)):

```console
$ vietquant lake info
lake: /tmp/gd/lake
series: 2  files: 4  rows: 304  bytes: 27551
kind  interval  venue  symbol  partitions  files  rows  first                 last                  bytes
bars  1d        DEMO   AAA     1           2      152   2024-01-01T00:00:00Z  2024-05-31T00:00:00Z  13796
bars  1d        DEMO   BBB     1           2      152   2024-01-01T00:00:00Z  2024-05-31T00:00:00Z  13755
$ vietquant lake query "SELECT symbol, count(*) AS n, min(ts) AS first, max(ts) AS last, round(avg(close),2) AS mean_close FROM bars GROUP BY symbol ORDER BY symbol"
symbol  n    first                 last                  mean_close
AAA     152  2024-01-01T00:00:00Z  2024-05-31T00:00:00Z  71.04
BBB     152  2024-01-01T00:00:00Z  2024-05-31T00:00:00Z  41.63
$ vietquant lake query --format csv "SELECT symbol, ts, close FROM bars WHERE symbol='AAA' ORDER BY ts LIMIT 3"
symbol,ts,close
AAA,2024-01-01T00:00:00Z,71.49
AAA,2024-01-02T00:00:00Z,72.4
AAA,2024-01-03T00:00:00Z,70.75
$ vietquant lake compact
compacted 2 partitions: 4 -> 2 files, 304 rows, 0 duplicates removed
$ vietquant lake export aaa.csv --interval 1d --symbols DEMO:AAA --start 2024-05-01 --end 2024-05-03
wrote 3 rows to aaa.csv
$ vietquant lake query "SELECT nope FROM bars"
vietquant: error: query failed: Binder Error: Referenced column "nope" not found in FROM clause!
Candidate bindings: "open", "close", "source", "volume", "interval"

LINE 1: SELECT nope FROM bars
               ^
```

The last command exits with `2`. Query and export results pass through `float`, so a long decimal can print with a trailing digit error (`70.85000000000001`); read exact values through the Python API. The `ingest` command was not run for this reference, because every real provider needs a network. Use `--json` on `info`, `ingest` and `compact` for scripts.

## `vietquant exp`

Browse, compare, reproduce and delete the runs in the [experiment registry](experiments.md). `--db FILE` goes before the subcommand and defaults to `$VIETQUANT_EXPERIMENTS` or `~/.vietquant/experiments.db`. Runs are created from Python with `log_backtest`, `log_rl`, `log_regime` or `track`, not from this command, so a registry file that does not exist is an error (exit `2`) and is not created. Run ids can be abbreviated to any unambiguous prefix.

| Command | Purpose |
|---|---|
| `exp ls [--kind K] [--status S] [--tag T] [--name TEXT] [--metric EXPR] [--limit 50] [--json]` | List runs, newest first. `K` is `backtest`, `regime`, `rl`, `ml` or `custom`; `S` is `running`, `ok` or `failed`; `--tag` and `--metric` repeat, and all conditions must hold. `EXPR` looks like `sharpe>1`. |
| `exp show RUN_ID [--json]` | One run in full: config hash, code version, data fingerprint, parameters, metrics and artifacts. |
| `exp compare RUN_ID [RUN_ID ...] [--json]` | Side-by-side table of fields, parameters and metrics, with a `delta` column for two runs. |
| `exp reproduce RUN_ID [--rel-tol 1e-9] [--json]` | Re-run a backtest, RL or regime config and report every metric that differs. Exits `0` when all match and `1` when any differs; `2` for runs that cannot be re-run. |
| `exp rm RUN_ID [RUN_ID ...]` | Delete runs from the registry. Artifact files are kept. |

```console
$ vietquant exp ls
id            created (UTC)        kind      status  name                    sharpe    secs         tags
522530db519c  2026-12-22 04:32:59  custom    failed  broken run              -         4.08397e-06
48c25c52890a  2026-12-22 04:32:59  custom    ok      manual run              -         0.00113971   demo
c70a14b38207  2026-12-22 04:32:59  backtest  ok      portfolio risk_parity   0.410005  -            portfolio,demo
226d08b72b28  2026-12-22 04:32:59  backtest  ok      portfolio min_variance  0.490854  -            portfolio,demo
$ vietquant exp ls --tag portfolio --metric 'sharpe>0.45'
id            created (UTC)        kind      status  name                    sharpe    secs  tags
226d08b72b28  2026-12-22 04:32:59  backtest  ok      portfolio min_variance  0.490854  -     portfolio,demo
$ vietquant exp show 226d08b72b28
226d08b72b28  portfolio min_variance  [backtest, ok]
  created        2026-12-22T04:32:59.082462+00:00
  duration_s     -
  code_version   0.4.0
  config_hash    1b3f914e9ead7cc1e9854bc4552932d5301477ac076dd161e1ec2687af109cdb
  data           87596a488f90af92d3f97d3dd64abd6e7585347d1d5bdcbc48e706235b13858f
  tags           portfolio, demo
  params:
    strategy = optimized_portfolio
    strategy.confidence = 0.95
    strategy.covariance = ledoit_wolf
    …
  metrics:
    alpha = 0.028057
    …
$ vietquant exp reproduce 226d08b72b28
run 226d08b72b28: REPRODUCED
  metrics compared   35
  config hash match  True
  data match         True
$ vietquant exp reproduce 48c25c52890a
vietquant: error: cannot reproduce a 'custom' run: only backtest, rl and regime configs re-run
$ vietquant exp show nope
vietquant: error: invalid run id 'nope'
```

`exp ls` shows the `sharpe` metric when a run has one, and `secs` is the duration (empty when the logger did not record one; the values depend on the machine). `code_version` is `0.4.0` in an installed package and carries `+g<commit>` (and `.dirty` for local changes) in a git checkout. The runs above were logged by the snippets in the [experiments guide](experiments.md).

## `vietquant bench`

Benchmark the engines and components, and print a Markdown table (or JSON). See the [performance guide](performance.md#4-benchmarks) for what each row measures and for full results.

| Option | Meaning |
|---|---|
| `--quick` | Small sizes and one repeat: a few seconds. |
| `--only SUITE` | Run only this suite (repeatable): `event`, `fast`, `sweep`, `book`, `rl` or `runtime`. |
| `--repeats N` | Timed runs per benchmark, after one untimed warm-up; the best is reported. The default is 3, or 1 with `--quick`. |
| `--json` | Print the report as JSON instead of Markdown. |
| `--out DIR` | Also write `bench-<mode>.json` and `bench-<mode>.md` into `DIR`. |

```console
$ vietquant bench --quick --only event --only fast
# VietQuant benchmarks (quick, best of 1 after 1 warm-up)

Created <time> on Apple M4 (10 logical CPUs), macOS-26.5.1-arm64-arm-64bit, Python 3.11.15, numpy 2.4.6.
Code 0.4.0+g<sha12>; native core: <version or why it was not loaded>; load average <start> -> <end> (start -> end); collector frozen during event runs.

| benchmark | work | seconds | rate | notes |
|---|---:|---:|---:|---|
```

One row follows per engine and size (1, 10 and 50 symbols in the quick mode), with this machine's numbers. The header names the code version (with the git commit in a checkout), the native core and the load average, because they change the numbers.

The fast engine rows need the `fast` extra; without numpy they are reported as skipped, not faked. An unknown suite or `--repeats 0` exits with `2`. The same suite runs from `tools/bench/run.py`, which writes to `tools/bench/results/` by default.

## Local JSON tools

`vietquant tool` reads one request from stdin. `vietquant tool-session --allow METHOD … --max-attempts N` serves a bounded JSON-lines session. Both suit scripts and AI agents that should only reach an allow-listed set of methods.

```bash
echo '{"method": "lab_orderbook", "params": {"duration_s": 30}}' | vietquant tool
```

`lab_backtest` accepts synthetic data only and opens no file: a [`universe`](configuration.md#universe) is accepted inline (`listings`, `memberships`), while `listings_file` and `memberships_file` are refused like every other file key. `lab_orderbook` limits a simulation to 600 seconds. `chart_render` draws the agent's own numbers. Its `kind` is `line`, `area`, `bar`, `histogram`, `scatter` or `heatmap`, and `data` takes the same shape as the MCP [chart tool](mcp.md#charts-and-images). It returns `{png_base64, svg, alt, width, height}` and reads and writes no files:

```bash
echo '{"method": "chart_render", "params": {"kind": "bar", "data": {"categories": ["a", "b"], "values": [1, 2]}}}' | vietquant tool
```
