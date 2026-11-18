# VietQuant

**A local research kit for quantitative trading.** It provides multi-asset backtesting, limit-order-book simulation, performance analytics and interactive dashboards, and you can use it as a desktop-style app, a CLI or a Python library. It is pure Python with zero runtime dependencies and runs entirely on your machine.

[Tiếng Việt](README.vi.md) · [Docs](docs/README.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

![Backtest in the VietQuant app](docs/assets/app-backtest.webp)

## Features

- **Backtesting.** An event-driven, multi-asset bar engine. Orders fill no earlier than the next bar, with exact `Decimal` accounting, commissions, taxes, slippage and market-impact models, participation caps, and leverage and short limits.
- **Strategies.** Five built-ins (buy-and-hold, SMA crossover, cross-sectional momentum, z-score reversion, inverse volatility), plus a small API for writing your own.
- **Analytics.** Sharpe, Sortino, Calmar, drawdowns, VaR/CVaR, benchmark beta and alpha, trade statistics, factor information coefficients, and parameter sweeps that report a **deflated Sharpe ratio** so overfitting stays visible.
- **Market microstructure.** An L3 price-time-priority order book, a Hawkes order-flow simulator, an Avellaneda–Stoikov market maker, and microprice, order-flow imbalance and Kyle's λ.
- **Dashboards.** Self-contained HTML reports with a WebGL 3D order book. They work offline with no CDN.
- **App.** `vietquant app` is a fast local web UI built with vanilla JS, keyboard-first and with light and dark themes.
- **Extensible.** Strategies, data sources, cost and slippage models, and market makers can ship as plugin packages.
- **Research tooling.** Point-in-time (revision-aware) datasets, purged walk-forward folds, content-addressed snapshot stores, and a Gymnasium market-making environment (`[rl]` extra).

## Install

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"          # Python ≥ 3.11
pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git"  # + gymnasium
```

## Quick start

```bash
vietquant app --open                                   # the app at http://127.0.0.1:8700
vietquant lab demo --out lab-demo --open               # demo dashboards
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html
vietquant lab book examples/lab/orderbook.json --html book.html
```

The same config, in Python:

```python
import vietquant as vq

run = vq.run_backtest_config({
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
    "strategy": {"name": "xs_momentum", "params": {"lookback": 126, "top": 1}},
    "costs": {"commission_bps": "3"},
    "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
})
print(run.summary["performance"]["sharpe"])
vq.write_dashboard(run.payload, "report.html")
```

To use your own data, point `"data"` at a CSV (`symbol,timestamp,open,high,low,close,volume`) or at a [data-source plugin](docs/plugins.md).

| Order book | Live stream |
|---|---|
| ![Order book](docs/assets/app-orderbook.webp) | ![Live](docs/assets/app-live.webp) |

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, the app, the CLI, your own data |
| [Configuration](docs/configuration.md) | Every backtest and order-book config field |
| [CLI reference](docs/cli.md) · [Python API](docs/python-api.md) | Commands and library usage |
| [Plugins](docs/plugins.md) | Extending VietQuant through packages |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Design, invariants, limitations |

## Status and limitations

VietQuant is pre-1.0 (`0.0.0.dev0`) and the API may still change. It has **no broker or exchange connectivity and never places real orders.** Bundled data is synthetic, and the order-flow simulator is illustrative, not calibrated to any venue. Results are simulations, not evidence of tradable performance, and nothing here is investment advice. See [methodology](docs/methodology.md).

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). To report a vulnerability, follow [SECURITY](SECURITY.md).

## License

[Apache License 2.0](LICENSE) © 2026 Nguyen Thai Cong (Harry Riddle)
