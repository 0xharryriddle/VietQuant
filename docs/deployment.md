# Deployment

VietQuant ships an API server for programmatic and multi-user access, a Docker image and a docs site configuration. The desktop app (`vietquant app`) stays a loopback-only tool for one user; the API server is the component you deploy.

## API server

```bash
vietquant serve                       # 127.0.0.1:8800, no tokens: every local client is a trader
vietquant serve --new-token           # print a fresh token and its sha256 digest
```

The server is stdlib-only asyncio: HTTP/1.1 REST and a WebSocket endpoint on one port, JSON everywhere. The OpenAPI 3.1 document at `/openapi.json` is generated from the route table.

### Authentication

Without tokens (loopback only) every request must carry a loopback `Host` header and no browser `Origin` other than the server itself or `--cors-origin`; this blocks cross-site requests and DNS rebinding against the open server. With tokens, the bearer token authenticates from any origin. Parallel search trials keep the request's DuckDB lockdown (thread and process engines).

Tokens are configured as sha256 digests, never in clear text, through `VIETQUANT_SERVER_TOKENS` or `--tokens` (comma-separated entries or a file path). An entry is `name:sha256` (role `read`) or `name:role:sha256` with role `read`, `trader` or `risk`.

```console
$ printf %s "$TOKEN" | vietquant serve --hash-token
85d35da9c6db00a7d7c61ffbb863b3b94a0b9c6c26f96f3ed4f62ac1b612069f
$ VIETQUANT_SERVER_TOKENS="alice:trader:85d35da9…" vietquant serve &
$ curl -s -o /dev/null -w "%{http_code}\n" localhost:8800/version
401
$ curl -s -H "Authorization: Bearer $TOKEN" localhost:8800/version
{"version":"0.4.0","python":"3.11.15","api":1}
```

- `GET` routes and WebSocket subscriptions need `read`; `POST` runs need `trader`. `/health` and `/openapi.json` are public.
- `risk` is the role that may undo a stop: it reads, halts and re-arms nodes, and nothing else (no jobs, no start or stop). `trader` may halt but never re-arm, so whoever trades cannot undo a kill switch set by a loss limit or by someone else. Without tokens every client is `trader`, so a server without tokens cannot re-arm over HTTP; local workflows that never re-arm need no token.
- Digests are compared in constant time. Failed authentication is rate-limited per client address, and every token has a request rate limit (`--rate-limit`).
- Binding to a non-loopback address without tokens is refused. `--host 0.0.0.0` prints a warning.
- `--cors-origin '*'` without tokens is refused (without tokens every client is `trader`, so any web page could drive the server); name the dashboard's origin instead. `--allow-live` with a `live` node config also needs tokens.
- The server speaks plain HTTP. Put it behind a TLS-terminating proxy before exposing it beyond the host.

### Endpoints

| Route | Role | Purpose |
|---|---|---|
| `GET /health`, `/openapi.json` | public | Liveness and the API description. |
| `GET /version`, `/markets`, `/markets/{id}`, `/providers`, `/strategies` | read | Package version, [market profiles](markets.md), data and broker [providers](providers.md), strategies. |
| `POST /backtest`, `/regime-study`, `/rl-experiment` | trader | Run a lab config; `?html=1` adds the dashboard, `?async=1` returns `202` and a job id. |
| `POST /optimize`, `/walk-forward`, `/factor/eval`, `/factor/mine`, `/hft`, `/portfolio/optimize`, `/audit/lookahead` | trader | [Research jobs](#research-endpoints): search, walk-forward, factors, tick backtests, portfolio weights, look-ahead audit. `?async=1` as above. |
| `GET /jobs`, `/jobs/{id}` | read | Jobs submitted by the caller. |
| `GET /experiments`, `/experiments/{id}` | read | Runs in the [experiment registry](experiments.md) under `--experiments-dir`. |
| `WS /ws` | read | `{"op": "subscribe", "topics": ["jobs"]}`; pushes `{"topic", "event"}` in the runtime event JSON form. |
| `GET /macro/providers`, `/macro/concepts`, `/macro/regions` | read | [Macro](macro.md) providers, concepts and regions (`?group=&on=` for dated memberships); no store needed. |
| `GET /macro/series`, `/macro/series/{id}`, `/macro/series/{id}/chart.png`, `chart.svg` | read | [Macro data for agents](#macro-data-and-charts-for-agents): search the store, read a series point in time (JSON or CSV), or draw it. |

```console
$ curl -s -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -X POST localhost:8800/backtest \
    -d '{"data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 7}},
         "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}}}'
{"job": …, "summary": {… "performance": {… "max_drawdown": -0.15582411920935957, … "sharpe": -0.5306845631488274, … "total_return": -0.08221680000000009, …}}}
```

Configs sent to the server may only use `synthetic` data or a `csv` path inside `--workspace` (the same holds for every file a config reads, in nested strategies too); `parquet`, `sql` and plugin sources are rejected, `study`, `macro` and store keys are refused, and any SQL that does run for a request executes with DuckDB external access disabled and without engine error text in the reply. Search spaces may only name bare strategy parameters or paths under the cost, execution, account and market sections, and every trial's config is re-checked after the search parameters are applied. Search spaces are size-checked before they run: at most 32 `conditions`, `pairs` and `derived` entries of at most 1,000 characters each, `max_tries` at most 10,000, a grid of at most 100,000 points (refused before it is enumerated) and a search deadline that also stops the sampling loops. Search expressions (`conditions`, `derived`) bound `*`, `**` and `%` (no string or list repetition or `%` string formatting, integer results of at most 4096 bits, exponent at most 64). Jobs run on a bounded thread pool (`--max-jobs`, `--max-queue`): the limits cap admission, not the run time of an admitted job.

### Research endpoints

The research endpoints take the same roles, rate limits, `?async=1` jobs (`202`, `Location: /jobs/{id}`, results on `GET /jobs/{id}` and the `jobs:{id}` WebSocket topic) and data restrictions as `/backtest`. They answer `{"job", "result", "evidence"}`; `evidence` holds `config_hash` (SHA-256 of the canonical request), `data_hash` (fingerprint of the bars; `tape_sha256` for a `csv` HFT tape), the server `limits` and, for searches and mining, the `study` report of a throw-away study that counted every trial (deflated Sharpe, PBO). Bodies are validated strictly: unknown keys, wrong types and out-of-range numbers are `400 invalid_config`.

| Endpoint | Body (required keys in bold) | Library call |
|---|---|---|
| `POST /optimize` | **`config`** (lab backtest config), **`space`**, `sampler`, `n_trials`, `objective`, `min_trades`, `workers`, `seed`, `timeout` | [`research.optimize`](optimization.md) |
| `POST /walk-forward` | as `/optimize` plus **`splitter`** `{train, test, step, purge, embargo, anchored}`, `test_objective`, `rank_candidates` | `research.walk_forward_optimize` |
| `POST /factor/eval` | **`expression`**, **`data`**, `symbols`, `label`, `vwap`, `engine`, `tail` | [`features.expr`](expressions.md) |
| `POST /factor/mine` | **`data`**, `proposer`, `seed`, `rounds`, `batch`, `depth`, `metric`, `horizon`, `holdout`, `min_names`, `top`, `engine` | `research.mining.mine` |
| `POST /hft` | an [hft config](hft.md): `data` (`synthetic` or `{"source": "csv", "path"}`), `asset`, `latency`, `queue`, `exchange`, `fees`, `strategy`, ... | `hft.config.run_config` |
| `POST /portfolio/optimize` | **`data`**, **`method`** (`mean_risk`, `herc`, `nco`), `symbols`, `lookback`, `params`, `constraints` (`mean_risk` only) | [`portfolio`](portfolio.md) |
| `POST /audit/lookahead` | **`config`** (lab backtest config), `n_signals`, `n_quiet`, `min_signals`, `seed`, `tolerance` | [`research.lookahead`](strategy-audit.md) |

```console
$ curl -s -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -X POST "localhost:8800/optimize?async=1" \
    -d '{"config": {"data": {"synthetic": {"symbols": ["AAA"], "periods": 300, "seed": 7}},
                    "strategy": {"name": "sma_crossover"}},
         "space": {"fast": {"type": "int", "low": 3, "high": 15},
                   "slow": {"type": "int", "low": 20, "high": 60}},
         "n_trials": 20, "seed": 1}'
```

Limits (all enforced before the job starts unless noted):

- `ServerConfig.max_trials` (default 200): `n_trials` per search, `rounds x batch` candidates of `/factor/mine`, and `n_signals + n_quiet` backtests of an audit (also capped at 40). `max_workers` (default 2) caps `workers` (threads). `research_timeout_s` (default 120) is the largest `timeout`; a search stops asking for new trials once it is exceeded and reports `timed_out`. The timeout is soft: a trial already running finishes. Jobs cannot be cancelled after admission, like every job; admission is bounded by `--max-jobs` and `--max-queue`.
- Data: at most 30 symbols, 5000 synthetic periods and 100000 bars in total; `/walk-forward` at most 20 folds. `/portfolio/optimize` takes 2 to 30 assets (`mean_risk`: 15 assets, 250 scenarios, `distance` limited to `pearson`, `spearman`, `vi`).
- `/hft`: synthetic tapes of at most 300 s, depth 20, flow rates 200 per second and 50000 book snapshots; `csv` tapes must be workspace files of at most 32 MiB; `strategy.callable`, `jsonl` sources and non-workspace latency tables are rejected. The response keeps at most 1000 fills and equity samples (`n_fills`, `n_equity_samples`, `truncated` say what was cut).
- Lab configs sent to `/optimize`, `/walk-forward` and `/audit/lookahead` may not carry `study` or `sweep` (the server keeps its own study in a temporary directory; nothing is persisted). Every file a lab config reads (`data`, `execution.detail.bars`, `corporate_actions.path`, `statuses.path`, `*_file` strategy parameters) must be a workspace file; the data is named by its path relative to the workspace (`{"csv": "bars.csv"}`), and an absolute path or one that leaves the workspace is refused with a 400. `/backtest` applies the same rule.

Not modelled: results are research evidence, not live performance; the deflated Sharpe in `evidence.study` counts only the trials of that one request.

### Macro data and charts for agents

Start the server with `--macro-store PATH` (default `$VIETQUANT_MACRO`) to serve a [macro store](macro.md) read-only. The store is opened with SQLite `mode=ro` for each request and never written.

| Route | Query | Answer |
|---|---|---|
| `GET /macro/series` | `query`, `provider`, `country`, `limit` (1-500, default 50) | `{series, total, truncated}` |
| `GET /macro/series/{id}` | `as_of`, `start`, `end`, `strict`, `format=json\|csv` | Points as known at `as_of` (`view`, `look_ahead`, and `pit` and `revision` per point); without `as_of` it is the latest-knowledge, look-ahead view. |
| `GET /macro/series/{id}/chart.png`, `chart.svg` | as above, plus `scale` (0.25-4, default 2; PNG only) | The same view as `image/png` or `image/svg+xml` |

URL-encode the series id (`/` becomes `%2F`). A bare `as_of` date means 00:00 UTC, as in the CLI. Without a store the series routes answer `409 macro_store_not_configured`; an unknown series is `404 not_found`. Binary and CSV answers carry `Content-Length` and `Cache-Control: no-store`, and every route is in `/openapi.json` with its media types.

```console
$ curl -s -H "Authorization: Bearer $TOKEN" -o rate.png \
    "localhost:8800/macro/series/fed%3AH15%2FRIFLGFCY10_N.B/chart.png?as_of=2025-06-30"
```

### Extending the server

`serve(config, extensions=[register_routes])` accepts functions that add routes and WebSocket topics. The trading node uses this to publish its control endpoints and live events; see [live trading](live.md).

### Trading nodes

`--node CONFIG` (repeatable) exposes a [node config](live.md) under `/nodes`. Configs are read from disk once at startup; there is no upload endpoint. A node is named by its config's `name` or the file stem. `--node-market-data-ms MS` additionally streams trades, quotes and bars (at most one per instrument per `MS` of event time).

```bash
vietquant serve --node examples/live/backtest_sma.json
curl -s -H "Authorization: Bearer $TOKEN" -X POST localhost:8800/nodes/backtest_sma/start
curl -s -H "Authorization: Bearer $TOKEN" localhost:8800/nodes/backtest_sma
```

```text
{"name":"backtest_sma","mode":"backtest","state":"queued","started":"2026-11-20T03:41:46+00:00","events":0,…}
{"name": "backtest_sma", "mode": "backtest", "state": "finished", "events": 750, "equity": "136328.94885", …}
```

| Endpoint | Role | Purpose |
|---|---|---|
| `GET /nodes` | read | name, mode, state, started, events processed, equity, kill state |
| `GET /nodes/{name}` | read | adds positions, orders by state, fill count, cash, risk limits, last log lines, final result |
| `GET /nodes/{name}/orders`, `/fills`, `/positions` | read | current or last run; `limit`, `offset`, and `state` (orders) |
| `POST /nodes/{name}/start` | trader | backtest nodes run to completion on the job pool; paper nodes run on the server's event loop |
| `POST /nodes/{name}/stop` | trader | graceful stop of a paper node (open orders are cancelled) |
| `POST /nodes/{name}/halt` | trader, risk | kill switch, body `{"reason": "…"}`: blocks new orders, cancels open ones, keeps feeds running |
| `POST /nodes/{name}/rearm` | risk | clear the kill switch, body `{"reason": "…"}` (optional): appends `api:<token name>` and the reason to the node's kill-switch audit file and syncs it first, writes a kill the state file does not hold yet, then removes every kill request file, then records `armed: false` in the state file, and only then clears the in-memory switch. When any of these disk steps fails the answer is `503 audit_failed` and the switch stays armed (in memory, and on disk in the state file or a request file left in place). A node without kill-switch files (a paper config without `killswitch.state_file`) answers `409 no_audit` |

States are `idle`, `queued`, `running`, `stopping`, `finished` and `failed`. A node cannot be started twice at once (409); starting a finished node builds it afresh. A running backtest cannot be stopped or halted. `/orders`, `/fills` and `/positions` reflect only the current or last run. `SIGUSR1` to `vietquant serve` halts every running node. Name every testnet or live config (`name`): its kill-switch files are then its own ([kill switch](live-crypto.md#kill-switch)).

WebSocket topic `node:<name>` carries the node's orders, fills, positions, account and log events as `event.to_dict()` JSON, plus server messages (`source: "server.nodes"`) for start, stop, rearm, finish and failure. A backtest streams through a bounded buffer; if a subscriber stalls the worker for more than five seconds, the node counts `events_dropped` in its summary rather than growing without limit.

### Webhook alerts

A node whose config has a `webhook` strategy (see [live trading](live.md)) accepts TradingView-style alerts on `POST /nodes/{name}/webhook`. The route is registered only when at least one loaded node has such a strategy; any other node, and unknown names, answer `404`. It takes **no bearer token** (a charting platform cannot send one): the alert authenticates itself with `X-VQ-Signature: sha256=<hex>` (`mode: "hmac"`, the HMAC-SHA256 of the raw body under the strategy's secret) or with the `secret` field of the body (`mode: "secret"`).

- Bodies over 16,384 bytes get `413` before they are read; the `Content-Type` must be `application/json` (`415`).
- The route is rate-limited per client address and node with the server's `--rate-limit` (`429`).
- The node must be running (`503 node_not_running` otherwise). The answer is the strategy's `{"status", "code", "message", "key"}` with that status: `200` means queued, not filled; refusals carry the strategy's own status (bad signature, replayed key, validation, rate limit). An accepted alert still goes through the node's risk checks.
- The server never logs bodies or headers. Send alerts over HTTPS (a TLS proxy); in `secret` mode the secret travels with every alert.

```python
import json, time, urllib.request
from vietquant.runtime.webhook import sign

SECRET = "webhook-shared-secret-123"
body = json.dumps({"symbol": "AAA", "side": "buy", "qty": "100", "id": "a1", "ts": int(time.time())}).encode()
request = urllib.request.Request(
    "http://127.0.0.1:8800/nodes/hooked/webhook", data=body, method="POST",
    headers={"Content-Type": "application/json", "X-VQ-Signature": "sha256=" + sign(SECRET, body)},
)
print(urllib.request.urlopen(request).read())
```

The same call with curl, with `SIG` set to the value `sign(SECRET, body)` returns:

```console
$ curl -s -X POST localhost:8800/nodes/hooked/webhook -H "Content-Type: application/json" \
    -H "X-VQ-Signature: sha256=$SIG" -d "$BODY"
{"status": 200, "code": "accepted", "message": "queued", "key": "a1"}
```

**Live nodes.** The server refuses a config with `"mode": "live"` at startup unless it is run with `--allow-live` and the config itself carries `"i_understand_this_sends_real_orders": true`. Without the flag, `vietquant serve` exits with status 2 naming the node. Backtest and paper nodes do not trade real money; simulation and paper results are not live results.

Programmatic use: `serve(config, extensions=[node_extension(load_node_specs(paths))])` from `vietquant.server.nodes`. The endpoints appear in `/openapi.json`.

## Docker

```bash
docker build -t vietquant .
vietquant serve --new-token            # keep the token, put the digest in the environment
VIETQUANT_SERVER_TOKENS="alice:trader:<sha256>" docker compose up --build
```

The image is multi-stage on `python:3.11-slim`, installs `vietquant[live,data]` (the quant core alone: the server's routes import nothing from `vietquant-agents`) with the versions of `uv.lock`, runs as an unprivileged user (uid 10001) and has a health check on `/health`. Compose publishes the port on `127.0.0.1` only, mounts a `/data` volume (`workspace`, `experiments`, `lake`), runs with a read-only root filesystem and drops all capabilities. Compose refuses to start without `VIETQUANT_SERVER_TOKENS`.

The same `Dockerfile` builds the [Telegram bot](bot.md#docker) (`--target bot`, 273 MB, the `live` extra and `vietquant-agents`, because the bot's `/ask`, `/recipes`, `/recipe` and `/study` commands run `vietquant ask`, `recipes` and `hft study --card` as jobs; the agents distribution has no third-party dependencies); `docker-compose.bot.yml` runs it with the same hardening, a health check and a graceful stop.

## Docs site

`mkdocs.yml` builds this documentation with Material for MkDocs:

```bash
uv sync --locked --group docs
uv run --locked --no-sync mkdocs build --strict -d site
```

Links from the docs to files outside `docs/` (examples, license, changelog) are rewritten by the docs hook to the matching GitHub URLs; a link from a page pulled in by a snippet (such as the home page's documentation list) must already be absolute.

Diagrams use mermaid. `tools/build_site.sh` downloads one pinned version from the npm registry, checks its SHA-512 integrity and ships it with the site, so published pages load no script from a CDN; under `mkdocs serve` that file is absent and Material falls back to its own CDN copy. The Vietnamese home page (`vi.md`) takes Material's Vietnamese interface strings through `overrides/partials/language.html`.

The public website at [0xharryriddle.github.io/VietQuant](https://0xharryriddle.github.io/VietQuant/) is the documentation plus two generated sections from `public/` (see `public/README.md`): the research registry at `research/` (`research/vi/` in Vietnamese) and the Evalbench leaderboard at `leaderboard/`. `tools/build_site.sh OUT` builds all of it; it verifies the registry first and stops if a card fails. GitHub Pages serves the `gh-pages` branch, which holds only the built files. The `Docs` workflow (`.github/workflows/docs.yml`) rebuilds it on every push to `main` that touches the docs, `public/`, the registry or leaderboard code, or the lock file, and can be started by hand (`gh workflow run docs.yml`). To publish from a machine instead:

```bash
tools/build_site.sh /tmp/site
git -C /tmp/site init -b gh-pages && git -C /tmp/site add -A
git -C /tmp/site commit -m "site: $(git rev-parse --short HEAD)"
git -C /tmp/site push --force https://github.com/0xharryriddle/VietQuant.git gh-pages
```

Crawlers read `robots.txt` only at the domain root, which a project site cannot serve. The repository [0xharryriddle/0xharryriddle.github.io](https://github.com/0xharryriddle/0xharryriddle.github.io) holds it, with the `Sitemap:` line pointing at this site's `sitemap.xml`, and redirects `/` to `/VietQuant/`.

## Distributions

One source tree, `src/vietquant/`, ships as two distributions that install into the same `vietquant/` package directory:

| Distribution | Project | Contents |
|---|---|---|
| `vietquant` | `pyproject.toml` | The quant core: everything except the packages below, with the `vietquant` command and its core commands. |
| `vietquant-agents` | `packages/vietquant-agents/pyproject.toml` | The packages `studio`, `card`, `ask`, `recipes`, `news`, `products`, `feed`, `registry`, `marketplace`, `sshsig`, `video`, `mcp`, `agents`, `training`, `evalbench`, `evals`, `learn` and `publish`, and the command modules that serve only those commands (`cli/agent.py`, `ask`, `card`, `evalbench`, `evals`, `feed`, `learn`, `marketplace`, `mcp`, `news`, `product`, `publish`, `registry`, `studio`, `training`, `video`), with their data files (agent skills, lessons). |

Both have the same version, and each pins the other: `vietquant-agents` requires `vietquant==X.Y.Z`, and the core's `agents` extra is `vietquant-agents==X.Y.Z`. The core wheel and sdist exclude the agents files (`exclude` rules in `pyproject.toml`); the agents project has a small build hook (`packages/vietquant-agents/hatch_build.py`) that copies the packages and command modules listed in its `pyproject.toml` from `../../src/vietquant`, or from `src/vietquant` inside its own sdist, so a wheel built from the sdist equals one built from the checkout. `src/vietquant/distribution.py` names the same lists, and `tests/test_distribution.py` keeps the three equal.

```bash
uv build --package vietquant --out-dir dist
uv build --package vietquant-agents --out-dir dist
uv run --locked --no-sync python tools/check_artifacts.py dist
```

`tools/check_artifacts.py` derives the expected files of both wheels and both sdists from `git ls-files` and the two project files and compares them exactly. It also requires that the wheels share no file, that together they hold every file of `src/vietquant`, and that the versions and pins agree. `./verify.sh` builds both, runs the check, installs the core wheel alone into a clean environment (the smoke scripts, plus `tools/smoke/core_only.py`: `vietquant --help` lists every command and marks the agents ones, an agents command prints one line with the command that installs both distributions from one ref and exits 2) and then both wheels into another (`tools/smoke/agents.py`). Each environment must pass `uv pip check`, so an example package that pins another core version fails the gate. In a development checkout the agents distribution is not installed, because its sources are the tree itself; the `studio` dependency group provides matplotlib for the Studio chart tests.

A core-only install keeps working: `vietquant layers` marks the slots that belong to `vietquant-agents` as not installed, `layers check` skips the deferred imports of modules that are absent, and a core feature that needs an agents module (`lab backtest --card`, `fund --card`, `hft study --card`, the app's Ask page and recipe list, the Trap Bench's `agent_search` trap) fails with the same one-line message.

## Continuous integration and releases

GitHub Actions runs two workflows from `.github/workflows/`: `ci.yml` (lint, the offline test suite with every extra, and the verification gate, which builds and checks both distributions and smoke-tests a core-only and a core-plus-agents install, on Linux and macOS, Python 3.11–3.13) on every pull request and every push to `main`, with the tests spread over the cores of the runner, and `docs.yml` (the website, above). `release.yml` (build both distributions on a tag and publish them through PyPI trusted publishing) stays in `.github/workflows-disabled/`: publishing to PyPI is the owner's decision and needs a trusted publisher and a `pypi` environment first. The local gate is still `./verify.sh` (see [CONTRIBUTING](../CONTRIBUTING.md)); CI does not replace it.

Releases are cut locally until PyPI publishing is enabled. For version `X.Y.Z`:

1. **Set the version.** Update `pyproject.toml` (the `agents` extra pin too), `packages/vietquant-agents/pyproject.toml` (its version and its `vietquant==X.Y.Z` dependency), then `uv lock`; also `CITATION.cff`, `r/vietquant/DESCRIPTION` and the `vq_install()` default source.
2. **Update the changelog.** Move `Unreleased` in `CHANGELOG.md` to `[X.Y.Z] - date`.
3. **Run the full gate.** `VIETQUANT_VERIFY_RL=1 VIETQUANT_VERIFY_DATA=1 VIETQUANT_VERIFY_R=1 ./verify.sh`.
4. **Build and check the artifacts.** Build both distributions into one directory, `uv build --package vietquant --out-dir dist` and `uv build --package vietquant-agents --out-dir dist`, then `uv run --locked --no-sync python tools/check_artifacts.py dist`.
5. **Tag and publish.** Push an annotated tag `vX.Y.Z`, then attach both wheels and both sdists to a GitHub release (`gh release create vX.Y.Z dist/*`). `vietquant-agents` installs from GitHub with `#subdirectory=packages/vietquant-agents`, at the same ref as the core (see [Getting started](getting-started.md#install)). An install command may name a tag with that subdirectory only when `git ls-tree vX.Y.Z packages/vietquant-agents/pyproject.toml` lists the file: the tags up to `v0.4.0` hold one distribution and have no `packages/`, so the docs install `vietquant-agents` from `main` until a release contains it.

0.1.0, 0.2.0, 0.3.0, 0.3.1, 0.3.2 and 0.4.0 were released this way, on GitHub only, not on PyPI.
