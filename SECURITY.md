# Security policy

## Supported versions

VietQuant is pre-1.0. Only the latest commit on `main` receives fixes.

## Reporting a vulnerability

Email **ntconguit@gmail.com** with the subject `VietQuant security`. Do not open a public issue.

Include the affected version or commit, a minimal reproduction, and the impact you observed. Use synthetic data only; never send credentials, personal data or licensed market data.

You can expect an acknowledgement within 7 days. We will agree on a disclosure date with you once a fix is ready and credit you unless you prefer otherwise.

## Security model

VietQuant is a local research tool. Know its trust boundaries:

| Component | Boundary |
|---|---|
| `vietquant app`, `vietquant lab live` | Bind to `127.0.0.1`/`localhost` only and reject requests whose `Host` header is not loopback. The app also requires a custom request header on every write, sets a strict Content-Security-Policy, and confines CSV reads and uploads to its `--workspace` directory. Neither server has authentication, so do not expose either through a proxy or tunnel. |
| Plugins (`vietquant.*` entry points) | Run in-process with your privileges. Installing a plugin means trusting its code. Nothing in VietQuant sandboxes plugins. |
| Configs, CSV and JSON inputs | Parsed strictly with size limits. Files are read only from paths you pass explicitly. |
| `vietquant tool`, `vietquant tool-session` | Expose an allow-listed set of local methods over JSON. `lab_backtest` accepts synthetic data only and never opens caller-supplied paths. |
| Dashboards | Self-contained HTML. They make no network requests at view time, and payloads are escaped before embedding. |

Out of scope: live trading or brokerage connectivity (none exists), and the accuracy of results computed on your data.

## Data

Keep secrets, personal data and data you are not licensed to redistribute out of issues, pull requests, test fixtures and example files. All bundled examples are synthetic.
