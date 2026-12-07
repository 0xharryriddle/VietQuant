# Plugins

Extend VietQuant without forking it. A plugin is an ordinary Python package that declares [entry points](https://packaging.python.org/en/latest/specifications/entry-points/). Once the package is installed, its names work everywhere VietQuant reads a config: the CLI, `vietquant app`, the local JSON tools and `vietquant.run_backtest_config`.

The five extension points below are the ones a lab config reads. They are slots of the layer stack, and every other component kind (covariance estimators, optimisers, features, ML models, providers, markets, RL environments and agents, benchmarks, scorers, recipes, MCP toolsets and more) is a slot with the same rules: [Layers and slots](layers.md) lists them all, with what each name must resolve to, and shows how to switch a component off.

## Extension points

| Entry-point group | Object the name resolves to | Used in configs as |
|---|---|---|
| `vietquant.strategies` | a `vietquant.Strategy` subclass | `"strategy": {"name": N, "params": {...}}` |
| `vietquant.data_sources` | `factory(params) -> vietquant.MarketData` | `"data": {"source": {"name": N, "params": {...}}}` |
| `vietquant.cost_models` | `factory(params) -> CostModel` (has `fee(instrument, side, quantity, price) -> Decimal`) | `"costs": {"model": N, "params": {...}}` |
| `vietquant.slippage_models` | `factory(params) -> SlippageModel` (has `adjust(instrument, side, quantity, reference_price, bar) -> Decimal`) | `"slippage": {"model": N, "params": {...}}` |
| `vietquant.market_makers` | `factory(params, *, instrument, flow) -> MarketMaker` (has `name`, `refresh_s`, `quote(now_s, inventory, mid) -> Quote`) | order book `"agent": {"type": N, "params": {...}}` |

Names must match `[a-z][a-z0-9_]{0,47}`. Rules:

- A plugin cannot replace a built-in name.
- If two installed packages declare the same name, the name fails to resolve.
- A factory signals bad `params` by raising `ValueError` or `TypeError`. The error reaches the user as a `LabConfigError` that names the config field.

## Build one

The complete example lives in [`examples/plugin_package`](../examples/plugin_package) and provides one plugin of each kind.

```toml
# pyproject.toml
[project]
name = "my-vietquant-plugins"
dependencies = ["vietquant"]

[project.entry-points."vietquant.strategies"]
donchian_breakout = "my_plugins.strategies:DonchianBreakout"

[project.entry-points."vietquant.data_sources"]
my_feed = "my_plugins.data:load"
```

```python
# my_plugins/data.py
import vietquant as vq

def load(params: dict) -> vq.MarketData:
    bars = fetch_from_your_database(params["symbols"], params["start"])  # → list[vq.Bar]
    return vq.MarketData.from_bars(bars)
```

```bash
pip install -e ./my-vietquant-plugins
vietquant plugins            # each name with its source; exits 1 if a plugin fails to load
```

```json
{"data": {"source": {"name": "my_feed", "params": {"symbols": ["AAA"], "start": "2024-01-01"}}},
 "strategy": {"name": "donchian_breakout", "params": {"entry": 55, "exit": 20}}}
```

## Register in-process

For notebooks, scripts and tests, register a name without packaging anything:

```python
import vietquant as vq

vq.register_strategy("my_strategy", MyStrategy)
vq.register_data_source("my_feed", load)
vq.register_cost_model("my_fees", make_fees)
vq.register_slippage_model("my_slippage", make_slippage)
vq.register_market_maker("my_maker", make_maker)
```

Registrations last for the life of the process. `vietquant.plugins.<registry>.unregister(name)` removes one, which keeps tests isolated. `vietquant.layers.plug(slot, name, value)` and `vietquant.layers.unplug(slot, name)` do the same for any slot, by its id.

## Other extension seams

- **Temporal research adapters:** `vietquant.TemporalAdapterRegistry` and `NegotiatedTemporalAdapterRegistry` map vendor CSV layouts onto revision-aware observations. See [`examples/declared_temporal_adapter`](../examples/declared_temporal_adapter).
- **Dashboards:** `vietquant.render_dashboard(payload)` renders any payload that passes `vietquant.viz.validate_payload`, so your own pipelines can produce the same self-contained HTML reports.

## Trust

Plugins run inside your Python process with your permissions. VietQuant does not sandbox them, so install only plugins whose code you trust.
