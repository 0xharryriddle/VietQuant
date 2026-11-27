# Examples

Everything here is synthetic and exists to demonstrate and test VietQuant. None of it is real market data.

| Path | What it shows |
|---|---|
| `lab/backtest_momentum.json` | Cross-sectional momentum on 12 synthetic equities, with a factor panel and a 2-D parameter sweep. |
| `lab/backtest_trend.json` | SMA crossover with fixed-bps slippage, a benchmark and a fast/slow sweep. |
| `lab/backtest_csv.json` + `lab/synthetic_bars.csv` | Inverse-volatility allocation on bars from a CSV with custom lot sizes. |
| `lab/orderbook.json` | Hawkes order flow with an Avellaneda–Stoikov market maker. |
| `lab/backtest_regime.json` | SMA crossover that trades only in trending regimes of a synthetic index. |
| `lab/regime_study.json` | The full market-regime workflow for `vietquant regime study` ([guide](../docs/regimes.md)). |
| `lab/rl_trading.json`, `rl_portfolio.json`, `rl_execution.json`, `rl_market_making.json` | RL experiments for `vietquant rl run`: train a reference agent and compare it with baselines out of sample ([guide](../docs/rl.md)). |
| `agents/mcp_session.py` | A scripted MCP session over stdio: the tools, resources and PNG charts an AI agent gets ([tutorial 28](../docs/tutorials/28-ai-agents-data-and-charts.md)). |
| `macro/` | A synthetic point-in-time macro store with a revision, a `macro_filter` backtest with and without strict dating, a risk-free series, USD reporting and growth/inflation quadrants ([tutorial 27](../docs/tutorials/27-world-macro-data.md)). |
| `notebooks/` | Jupyter walk-throughs: data to backtest, feature research, market regimes, reinforcement learning. |
| `plugin_package/` | An installable plugin with one strategy, data source, cost model, slippage model and market maker ([guide](../docs/plugins.md)). |
| `declared_temporal_adapter/`, `custom_temporal_adapter.py` | Mapping vendor CSV layouts onto revision-aware observations. |
| `synthetic_snapshot_group_request.py` | Printing a snapshot-group strategy request for `vietquant tool`. |
| `synthetic_*.json`, `synthetic_*.csv` | Inputs for the research, store and simulation commands in the [CLI reference](../docs/cli.md). |

```bash
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html
pip install ./examples/plugin_package && vietquant plugins
```
