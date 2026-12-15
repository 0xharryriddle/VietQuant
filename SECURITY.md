# Security policy

## Supported versions

VietQuant is pre-1.0. Fixes land on `main` and ship in the next release; only the latest release (currently 0.4.0) and the latest commit on `main` are supported.

## Reporting a vulnerability

Email **ntconguit@gmail.com** with the subject `VietQuant security`. Do not open a public issue.

Include the affected version or commit, a minimal reproduction, and the impact you observed. Use synthetic data only; never send credentials, personal data or licensed market data.

You can expect an acknowledgement within 7 days. We will agree on a disclosure date with you once a fix is ready and credit you unless you prefer otherwise.

## Security model

VietQuant is a research and trading toolkit that you run on your own machines. Know its trust boundaries:

| Component | Boundary |
|---|---|
| `vietquant app`, `vietquant lab live` | Bind to `127.0.0.1`/`localhost` only and reject requests whose `Host` header is not loopback. The app also requires a custom request header on every write, sets a strict Content-Security-Policy, and confines CSV reads and uploads to its `--workspace` directory. Neither server has authentication, so do not expose either through a proxy or tunnel. |
| Plugins (`vietquant.*` entry points) | Run in-process with your privileges. Installing a plugin means trusting its code. Nothing in VietQuant sandboxes plugins. |
| Configs, CSV and JSON inputs | Parsed strictly with size limits. Files are read only from paths you pass explicitly. |
| `vietquant tool`, `vietquant tool-session` | Expose an allow-listed set of local methods over JSON. `lab_backtest` accepts synthetic data only, an explicit set of config keys, and refuses every file-bearing key (including `study`, `macro`, `*_file` and SQL forms). |
| Dashboards | Self-contained HTML. They make no network requests at view time, and payloads are escaped before embedding. |
| `vietquant serve` (API server) | Binds to loopback by default and refuses a non-loopback address without tokens. Tokens are stored as SHA-256 digests and compared in constant time; roles separate read access from runs and node control; requests are size- and rate-limited. It speaks plain HTTP: terminate TLS in front of it. Server configs may use synthetic data or CSV files inside `--workspace` only (search spaces and nested strategies included; DuckDB runs with external access off), without tokens (loopback mode) requests must carry a loopback `Host` and no foreign browser `Origin` (CSRF and DNS rebinding), and trading nodes are loaded from the command line, never uploaded. `--cors-origin '*'` and `--allow-live` with a live node config are refused without tokens. Search requests are size-checked (grid size, expression count and length, `max_tries`, `%` formatting) and bounded by a deadline, and parallel trials keep the DuckDB lockdown; the compose file sets memory and PID limits. |
| `vietquant mcp` (MCP server) | Not a sandbox, but file access is limited to `--root` CSVs and search spaces are allow-listed. Over HTTP it checks `Origin`, requires a loopback `Host` without a token (DNS rebinding), requires a bearer token off loopback, closes idle connections after 30 s and caps concurrent connections. |
| Adapter HTTP client | Redirects drop custom headers (API keys) when the host changes and never go from https to http; response bodies are capped at 256 MiB. |
| Adapters and brokers | Credentials are read from environment variables only and are never written to events, logs or files. Data adapters connect only to the endpoints you configure. A node routes orders to a real broker only in `live` mode with both `--live` and an acknowledgement in its config; Alpaca and OANDA adapters refuse non-paper endpoints. |
| `vietquant lake query` | Runs the SQL you pass through DuckDB with full access to local files. Do not pass untrusted SQL. |

Out of scope: losses from trading decisions, strategies or third-party venues and brokers, and the accuracy of results computed on your data. Simulated and paper results are not evidence of live performance.

## Data

Keep secrets, personal data and data you are not licensed to redistribute out of issues, pull requests, test fixtures and example files. All bundled examples are synthetic.
