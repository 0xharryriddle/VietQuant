# Python API

`import vietquant as vq` is cheap: names resolve lazily on first use, so importing the package never loads the simulators, the dashboard renderer or optional extras.

## Stability

| Surface | Promise |
|---|---|
| Names in `vietquant.__all__` | Public API. Changes are listed in [CHANGELOG](../CHANGELOG.md). Pre-1.0, so breaking changes remain possible but are always recorded. |
| Subpackage modules (`vietquant.backtest.engine`, …) | Importable for extension work. They may be reorganized between releases. |
| Names starting with `_` | Private. |

## Run configs

```python
import vietquant as vq

run = vq.run_backtest_config(config, base_dir=Path("configs"))  # → BacktestRun
run.result    # BacktestResult: equity curve, orders, fills, positions
run.summary   # JSON-ready analytics (performance, trading, significance, sweep)
run.payload   # dashboard payload
vq.write_dashboard(run.payload, "report.html")

spec = vq.book_spec({"duration_s": 60, "agent": {"type": "avellaneda_stoikov"}})
sim = vq.run_book(spec)                      # MarketSimulation
vq.write_dashboard(vq.book_payload(spec, sim), "book.html")
for frame in vq.stream_frames(spec):         # incremental frames, as served live
    ...
```

Invalid configs raise `vq.LabConfigError` (a `ValueError`).

## Write a strategy

Subclass `vq.Strategy` and implement `on_bar`. The engine calls it after each bar closes. Any order you place is filled on the next bar at the earliest, so a strategy can never trade on information it did not have.

```python
from decimal import Decimal
import vietquant as vq

class MeanReversion(vq.Strategy):
    """Buy after a 3-bar drop, sell after a 3-bar rise."""

    name = "mean_reversion_3"

    def __init__(self, size: int = 100) -> None:
        super().__init__(size=size)
        self.size = size

    def on_bar(self, ctx: vq.Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.history(symbol, 4)
            if len(closes) < 4:
                continue
            if closes[-1] < closes[-2] < closes[-3] < closes[-4]:
                ctx.order_target_quantity(symbol, Decimal(self.size))
            elif closes[-1] > closes[-2] > closes[-3] > closes[-4]:
                ctx.order_target_quantity(symbol, Decimal(0))
```

`Context` provides `symbols`, `history(symbol, n, field)`, `price(symbol)`, `portfolio`, and these order methods: `order`, `order_target_quantity`, `order_target_value`, `order_target_percent`, `rebalance(weights)`, `cancel`, `open_orders`. It also provides `record(**values)` for custom series. Optional hooks are `on_start`, `on_fill` and `on_end`.

To use the strategy from configs, the app and the CLI, register it or ship it as a [plugin](plugins.md):

```python
vq.register_strategy("mean_reversion_3", MeanReversion)
```

## Drive the engine directly

```python
from datetime import UTC, datetime
from decimal import Decimal
import vietquant as vq
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage

instruments, bars = vq.synthetic_universe(
    ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=500, seed=3
)
data = vq.MarketData.from_bars(bars)          # or vq.load_bars_csv(open("bars.csv"))
config = vq.BacktestConfig(
    initial_cash=Decimal("1000000"),
    cost=BpsCommission(Decimal("3")),
    slippage=FixedBpsSlippage(Decimal("2")),
)
result = vq.run_backtest(data, instruments, MeanReversion(), config)
```

`vietquant.analytics` contains the metrics used in summaries as plain functions over float sequences: Sharpe, Sortino, Calmar, drawdowns, VaR/CVaR, probabilistic and deflated Sharpe, bootstrap intervals, rolling statistics, information coefficients and quantile returns.

## Order books and microstructure

- `vq.OrderBook`: price-time-priority L3 book with limit, market, IOC, FOK and post-only orders, tick and lot validation, and snapshots.
- `vq.FlowParams`, `vq.simulate_market`, `vq.iter_market`: Hawkes order-flow simulator with an optional `vq.MarketMaker`.
- `vietquant.market.micro`: microprice, spreads, order-flow imbalance, depth imbalance, Kyle's λ, realized volatility, VWAP and impact curves.
- `vietquant.rl`: execution and market-making environments on this simulator (see below).

## Statistics, regimes and trade analysis

- `vietquant.stats`: ACF/PACF and Ljung–Box, rolling percentile ranks, efficiency ratio, ADX, variance-ratio test, Hurst exponent, GARCH(1,1) (`fit_garch`), a Gaussian HMM (`GaussianHMM`), bootstrap confidence intervals and Benjamini–Hochberg control. All functions take plain sequences.
- `vq.classify_regimes`, `vq.hmm_regimes`, `vq.regime_persistence`, `vq.regime_performance`, `vq.RegimeGatedStrategy`: classify regimes causally and use them in backtests.
- `vq.trade_analysis`, `vq.binned_analysis`, `vq.heatmap_analysis`: per-trade R-multiples, MAE/MFE and binned statistics with confidence intervals.
- `vq.walk_forward_filter`, `vq.random_filter_benchmark`, `vq.Holdout`: validate a filter without fooling yourself.
- `vq.run_regime_study(config)`: the whole workflow from one config, as a `RegimeStudy` with `summary`, `tables` and a dashboard `payload`.

See the [market regimes guide](regimes.md) and [tutorial 5](tutorials/05-market-regimes.md).

## Reinforcement learning

- `vietquant.rl.make(id, config)`, `list_envs()`, `check_env(env)`, `register(id, cls)`: the environment registry and contract.
- `TradingEnv`, `PortfolioEnv`, `ExecutionEnv`, `MarketMakingEnv`: the built-in environments, with plain-Python `reset` and `step`.
- `TimeLimit`, `FrameStack`, `NormalizeObservation`, `ScaleReward`, `ClipAction`, `DiscretizeAction`, `RecordEpisode`: wrappers.
- `make_agent(name, env, **params)`: reference agents (`q_learning`, `sarsa`, `linear_q`, `reinforce`, `cem`, `random`).
- `rollout`, `evaluate_policy`, `compare_policies`, `learning_curve`: evaluation on identical episodes.
- `vq.run_rl_experiment(config)`: train, evaluate out of sample and build the dashboard, as an `RLExperiment`.
- `vietquant.rl.gym`: `GymnasiumEnv`, `to_gymnasium`, `make_vec` and `register_envs` (`[rl]` extra).

See the [reinforcement learning guide](rl.md) and [tutorial 8](tutorials/08-reinforcement-learning.md).

## Research on point-in-time data

These lower-level APIs cover revision-aware temporal observations: `load_temporal_csv`, `latest_observations`, `research_run`, `decision_research`, `walk_forward_folds`, snapshot stores (`create_store`, `put_snapshot`, …) and stream journals. They back the research commands in the [CLI reference](cli.md). Custom temporal adapters plug in through `TemporalAdapterRegistry`; see [`examples/custom_temporal_adapter.py`](../examples/custom_temporal_adapter.py).
