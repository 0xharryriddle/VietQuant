---
description: "Write a z-score mean-reversion strategy as a Strategy subclass, test it and ship it as a VietQuant plugin."
---

# Tutorial 3: Write a strategy

You write a z-score mean-reversion strategy as a `vq.Strategy` subclass, run it from Python and from a config, record a custom series, and package it as a plugin so the CLI and the app can use it by name.

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` and a basic familiarity with [your first backtest](01-first-backtest.md). About 20 minutes.

## 1. Understand what a strategy sees

The engine calls `on_bar(ctx)` after each bar closes. `ctx` is a point-in-time view: `ctx.history(symbol, n)` returns the latest `n` closes up to and including the current bar, and nothing later. Orders you place execute on the next bar at the earliest, so the strategy cannot trade on information it did not have.

The parts of `Context` you use most:

| Member | Purpose |
|---|---|
| `ctx.symbols` | Symbols in the data. |
| `ctx.history(symbol, n, field="close")` | Up to `n` latest values as `Decimal`. Shorter during warm-up. |
| `ctx.price(symbol)` | Last close. |
| `ctx.portfolio` | Cash, equity and positions. |
| `ctx.order_target_percent(symbol, w)` | Move the position to a fraction `w` of equity. `0.0` closes it. |
| `ctx.order`, `order_target_quantity`, `order_target_value`, `rebalance` | Other ways to size orders. |
| `ctx.record(**values)` | Attach named float series to the current timestamp. |

Optional hooks are `on_start`, `on_fill` and `on_end`. The full list is in the [Python API](../python-api.md#write-a-strategy).

## 2. Write the strategy

Create a working directory and a file `zscore_dip.py`. The strategy buys a symbol when its close falls more than `entry` standard deviations below its rolling mean, and exits when the close is back at or above `-exit` standard deviations.

```python
# zscore_dip.py
from statistics import fmean, pstdev

import vietquant as vq


class ZScoreDip(vq.Strategy):
    """Go long when the close is far below its rolling mean; exit when it recovers."""

    name = "zscore_dip"

    def __init__(self, window: int = 20, entry: float = 1.5, exit: float = 0.0, gross: float = 0.95) -> None:
        if not isinstance(window, int) or window < 5:
            raise ValueError("window must be an integer >= 5")
        if not 0 <= exit < entry:
            raise ValueError("need 0 <= exit < entry")
        if not 0 < gross <= 1:
            raise ValueError("gross must be in (0, 1]")
        super().__init__(window=window, entry=entry, exit=exit, gross=gross)
        self.window, self.entry, self.exit, self.gross = window, entry, exit, gross
        self._long: set[str] = set()

    def on_start(self, ctx: vq.Context) -> None:
        self._long = set()  # reset per-run state

    def on_bar(self, ctx: vq.Context) -> None:
        weight = self.gross / len(ctx.symbols)
        for symbol in ctx.symbols:
            closes = [float(c) for c in ctx.history(symbol, self.window)]
            if len(closes) < self.window:
                continue
            sd = pstdev(closes)
            if sd == 0:
                continue
            z = (closes[-1] - fmean(closes)) / sd
            if symbol == ctx.symbols[0]:
                ctx.record(z_first=z)
            if symbol not in self._long and z < -self.entry:
                ctx.order_target_percent(symbol, weight)
                self._long.add(symbol)
            elif symbol in self._long and z > -self.exit:
                ctx.order_target_percent(symbol, 0.0)
                self._long.discard(symbol)
```

Three conventions matter here:

- Pass every constructor argument to `super().__init__(**params)`. `Strategy.params` reports them, and results carry them.
- Validate in `__init__` and raise `ValueError`. When the strategy is built from a config, the error is reported against the config field.
- Reset per-run state in `on_start`, so one instance can be reused.

## 3. Run it directly

`vq.run_backtest` takes market data, instruments, a strategy instance and a `BacktestConfig`. Save this as `run_direct.py`:

```python
from datetime import UTC, datetime
from decimal import Decimal

import vietquant as vq
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
from zscore_dip import ZScoreDip

instruments, bars = vq.synthetic_universe(
    ["AAA", "BBB", "CCC"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=500, seed=3
)
data = vq.MarketData.from_bars(bars)
config = vq.BacktestConfig(
    initial_cash=Decimal("1000000"),
    cost=BpsCommission(Decimal("3")),
    slippage=FixedBpsSlippage(Decimal("2")),
)
result = vq.run_backtest(data, instruments, ZScoreDip(), config)

print(result.strategy_name, result.strategy_params)
print("orders:", len(result.orders), "fills:", len(result.fills))
print("final equity:", result.equity[-1])
print("recorded series:", list(result.records))
print("first points:", result.records["z_first"][:2])
```

```console
$ python run_direct.py
zscore_dip {'window': 20, 'entry': 1.5, 'exit': 0.0, 'gross': 0.95}
orders: 59 fills: 59
final equity: 965870.657508
recorded series: ['z_first']
first points: ((1579478400000000000, -1.6089908516121247), (1579564800000000000, -1.9044603983115376))
```

`result.records` maps each name you passed to `ctx.record` to `(ts_ns, value)` pairs. Use it to inspect the signal next to the trades. Recording is optional and costs nothing when you do not call it.

The synthetic data and the cost settings are inputs. The result is a simulation of a rule on generated prices, not evidence that the rule would trade profitably.

## 4. Run it from a config

Configs, the CLI and the app address strategies by name. Register the class for the life of the process, then use `run_backtest_config`. Save this as `run_config.py`:

```python
import json
from pathlib import Path

import vietquant as vq
from zscore_dip import ZScoreDip

vq.register_strategy("zscore_dip", ZScoreDip)

config = {
    "title": "Z-score dip · synthetic",
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 500, "seed": 3,
                           "start": "2020-01-01T00:00:00Z"}},
    "strategy": {"name": "zscore_dip", "params": {"window": 20, "entry": 1.5}},
    "account": {"initial_cash": "1000000"},
    "costs": {"commission_bps": "3"},
}
Path("zscore.json").write_text(json.dumps(config, indent=2))

run = vq.run_backtest_config(config)
print(list(run.summary))
perf, trading = run.summary["performance"], run.summary["trading"]
print(f"total_return={perf['total_return']:.4f}  sharpe={perf['sharpe']:.3f}  "
      f"max_drawdown={perf['max_drawdown']:.4f}  trades={trading['trades']}")
vq.write_dashboard(run.payload, "zscore.html")
```

```console
$ python run_config.py
['strategy', 'performance', 'significance', 'trading', 'drawdowns', 'annual_returns', 'fills', 'orders', 'warnings', 'diagnostics']
total_return=-0.0301  sharpe=-0.101  max_drawdown=-0.1752  trades=29
```

Open `zscore.html` to see the same dashboard as in the first tutorial, now for your strategy. The configuration keys are documented in the [configuration reference](../configuration.md#backtest-config).

Registered names cannot replace a built-in. `vietquant lab strategies` lists the built-ins, and `zscore_reversion` is one of them, which is why this tutorial uses `zscore_dip`. Registering a duplicate raises `PluginError: strategy '…' is already defined`.

Registration lasts only for the process. `vietquant lab backtest zscore.json` in a fresh shell fails, because nothing registered the name there:

```console
$ vietquant lab backtest zscore.json
vietquant: error: strategy.name must be one of ['buy_and_hold', 'carry', 'executor_controller', 'framework', 'inverse_volatility', 'macro_filter', 'ml_signal', 'multi_factor_blend', 'nested', 'optimized_portfolio', 'pairs_trading', 'pipeline', 'residual_momentum_ls', 'risk_parity_vol_target', 'sma_crossover', 'stat_arb_pca', 'trend_following', 'tsmom', 'value_momentum_ls', 'xs_momentum', 'xs_momentum_ls', 'zscore_reversion']
```

The next step fixes that.

## 5. Package it as a plugin

A plugin is an ordinary Python package that declares an entry point in the `vietquant.strategies` group. Once installed, the name resolves everywhere VietQuant reads a config. Create this layout (it mirrors [`examples/plugin_package`](../../examples/plugin_package)):

```text
vq-zscore/
├── pyproject.toml
└── src/vq_zscore/
    ├── __init__.py          # empty
    └── strategies.py        # the contents of zscore_dip.py
```

```toml
# pyproject.toml
[build-system]
requires = ["hatchling>=1.26,<2"]
build-backend = "hatchling.build"

[project]
name = "vq-zscore"
version = "0.1.0"
description = "Z-score dip-buying strategy for VietQuant"
requires-python = ">=3.11"
dependencies = ["vietquant"]

[project.entry-points."vietquant.strategies"]
zscore_dip = "vq_zscore.strategies:ZScoreDip"

[tool.hatch.build.targets.wheel]
packages = ["src/vq_zscore"]
```

The entry-point name (`zscore_dip`) is the name used in configs. It must match `[a-z][a-z0-9_]{0,47}`. The value is `module:ClassName`. Other groups, for data sources, cost models, slippage models and market makers, work the same way; see [Plugins](../plugins.md).

## 6. Install and use it

Install the plugin into the environment that has VietQuant. Install it editable while you develop:

```bash
pip install -e ./vq-zscore
```

Check that VietQuant sees it. `vietquant plugins` lists every extension name and where it came from, and exits 1 if a plugin fails to load:

```console
$ vietquant plugins
strategy        buy_and_hold             builtin
…
strategy        zscore_reversion         builtin
strategy        zscore_dip               vq-zscore
…
```

Run the config from the CLI without any registration code:

```console
$ vietquant lab backtest zscore.json --html zscore.html > summary.json
$ python -c "import json; d = json.load(open('summary.json')); print(d['performance']['total_return'], d['trading']['trades'])"
-0.030074264914999982 29
```

The numbers equal the in-process run, because the config and seed are the same. The name also appears in `vietquant app`, so you can pick the strategy from the browser.

Plugins run in your Python process with your permissions and are not sandboxed. Install only code you trust.

## Next steps

- Prototype a signal before you trade it: [Feature research](04-feature-research.md).
- Condition a strategy on market state: [Market regimes](05-market-regimes.md).
- Load your own bars instead of synthetic ones: [Your own data](02-your-own-data.md).
- Reference: [Python API](../python-api.md), [Plugins](../plugins.md), [Configuration](../configuration.md).
