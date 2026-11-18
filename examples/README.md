# Examples

Everything here is synthetic and exists to demonstrate and test VietQuant. None of it is real market data.

| Path | What it shows |
|---|---|
| `lab/backtest_momentum.json` | Cross-sectional momentum on 12 synthetic equities, with a factor panel and a 2-D parameter sweep. |
| `lab/backtest_trend.json` | SMA crossover with fixed-bps slippage, a benchmark and a fast/slow sweep. |
| `lab/backtest_csv.json` + `lab/synthetic_bars.csv` | Inverse-volatility allocation on bars from a CSV with custom lot sizes. |
| `lab/orderbook.json` | Hawkes order flow with an Avellaneda–Stoikov market maker. |
| `plugin_package/` | An installable plugin with one strategy, data source, cost model, slippage model and market maker ([guide](../docs/plugins.md)). |
| `declared_temporal_adapter/`, `custom_temporal_adapter.py` | Mapping vendor CSV layouts onto revision-aware observations. |
| `synthetic_snapshot_group_request.py` | Printing a snapshot-group strategy request for `vietquant tool`. |
| `synthetic_*.json`, `synthetic_*.csv` | Inputs for the research, store and simulation commands in the [CLI reference](../docs/cli.md). |

```bash
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html
pip install ./examples/plugin_package && vietquant plugins
```
