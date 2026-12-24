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
import json
from pathlib import Path

import vietquant as vq

config = json.loads(Path("examples/lab/backtest_momentum.json").read_text())
run = vq.run_backtest_config(config, base_dir=Path("examples/lab"))  # → BacktestRun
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

`Context` provides `symbols`, `history(symbol, n, field)`, `price(symbol)`, `portfolio`, and these order methods: `order`, `order_target_quantity`, `order_target_value`, `order_target_percent`, `rebalance(weights)`, `cancel`, `open_orders`. Conditional and contingent orders: `stop`, `trailing_stop`, `bracket`, `exit_after`, `oco`, `ouo`, `modify`, `order_target_risk`, `order_exclusive`, and `order(type="stop"|"stop_limit"|"mit"|"lit"|"mtl"|"mok"|"mak", trigger=, trail=, expire=, post_only=, reduce_only=)`; see [orders](orders.md). It also provides `record(**values)` for custom series. Optional hooks are `on_start`, `on_fill` and `on_end`.

Time features, described in [strategies](strategies.md): `ctx.now`, `ctx.data` (a read-only view of the data up to now), `ctx.bar(symbol, timeframe=None, partial=False)`, `ctx.bars(symbol, n, timeframe=None)`, `ctx.history(symbol, n, field, timeframe=None)`, `ctx.position(symbol)` with `is_long`/`is_short`/`is_flat`, `ctx.consolidate(symbol, consolidator, handler)`, `ctx.warming_up`; on `Strategy`: `informative(timeframe, symbols=None, calendar=None, auctions="merge")`, `schedule(date_rule, time_rule, fn, calendar=None)`, `set_warmup(bars, timeframe=None)` / `warmup_bars`, `consolidate(...)`, and the hooks `on_warmup`, `on_open_position`, `on_close_position`, `on_increased`, `on_reduced`.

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

## Crypto perpetuals

- `vietquant.adapters.hyperliquid` (`HyperliquidData`, `HyperliquidBroker`) and `vietquant.adapters.binance_usdm` (`BinanceUsdmData`, `BinanceUsdmBroker`): books, trades, quotes and `FundingEvent`s over websockets, history over REST, testnet brokers ([Hyperliquid](hyperliquid.md), [Binance USD-M](binance-usdm.md)). The `*_wire` modules are the sans-IO cores; `vietquant.adapters.eth_sign` is standard-library Keccak-256, secp256k1 and EIP-712.
- `vietquant.hft.fees` (`fee_tier`, `fee_model`, `FundingSchedule`), `vietquant.hft.calibrate` (`calibrate`, `feed_latency`, `fit_queue`) and `vietquant.hft.divergence` (`diverge`) ([guide](hft-calibration.md)).
- `vietquant.hft.alpha` (`compute_signals`, `evaluate`) and `vietquant.hft.markout` (`markouts`, `adverse_selection`) ([guide](crypto-alpha.md)).
- `vietquant.hft.reference` (`RefFeed`, `load_ref_jsonl`, `synthetic_lead_lag`), `HftBacktest(refs=...)` and `vietquant.hft.strategies.CrossVenueMaker`: quoting one venue from another's prices ([guide](cross-venue.md)).
- `vietquant.hft.hotpath.make_hotpath`: the quoting hot path, native when built ([guide](hot-path.md)).
- `vietquant.runtime.killswitch` and `vietquant.runtime.reconcile`: the kill switch and reconciliation of a trading node ([guide](live-crypto.md)).

## Statistics, regimes and trade analysis

- `vietquant.stats`: ACF/PACF and Ljung–Box, rolling percentile ranks, efficiency ratio, ADX, variance-ratio test, Hurst exponent, GARCH(1,1) (`fit_garch`), a Gaussian HMM (`GaussianHMM`), statistical jump models (`JumpModel`), adaptive conformal intervals and VaR (`adaptive_conformal_intervals`, `adaptive_conformal_var`, `kupiec_test`), forecast comparison (`oos_r2`, `diebold_mariano`), the LASSO (`lasso`, `lasso_cv`), bootstrap confidence intervals and Benjamini–Hochberg control. All functions take plain sequences.
- `vq.classify_regimes`, `vq.hmm_regimes`, `vq.jump_regimes`, `vq.regime_persistence`, `vq.regime_performance`, `vq.RegimeGatedStrategy`: classify regimes causally and use them in backtests.
- `vq.trade_analysis`, `vq.binned_analysis`, `vq.heatmap_analysis`: per-trade R-multiples, MAE/MFE and binned statistics with confidence intervals.
- `vq.walk_forward_filter`, `vq.random_filter_benchmark`, `vq.Holdout`: validate a filter without fooling yourself.
- `vq.run_regime_study(config)`: the whole workflow from one config, as a `RegimeStudy` with `summary`, `tables` and a dashboard `payload`.

See the [market regimes guide](regimes.md) and [tutorial 5](tutorials/05-market-regimes.md).

## Reinforcement learning

- `vietquant.rl.make(id, config)`, `list_envs()`, `check_env(env)`, `register(id, cls)`: the environment registry and contract. 15 registered environments (`Trading`, `Portfolio`, `Execution`, `MarketMaking`, `MultiAgentMarket`, `Hedging`, `AmericanOption`, `Liquidation`, `OrderRouting`, `RuntimeTrading`, `Wealth`, `PairsTrading`, `StatArb`, `VNTrading`, `StrategySelection`).
- `TradingEnv`, `PortfolioEnv`, `ExecutionEnv`, `MarketMakingEnv`: the original environments, with plain-Python `reset` and `step`. The newer ones live in `vietquant.rl.hedging`, `optimal_stopping`, `liquidation`, `routing`, `runtime_env`, `wealth`, `pairs`, `statarb`, `vn_trading` and `bandits`, each with a `baseline_policies(env)` function.
- `TimeLimit`, `FrameStack`, `NormalizeObservation`, `ScaleReward`, `ClipAction`, `DiscretizeAction`, `RecordEpisode`: wrappers; `rewards.RewardWrapper` for shaped rewards (`dsr`, `dsr_downside`, `crra`, `cara`, `drawdown`, `cvar`, ...).
- `make_agent(name, env, **params)` and `agent_names()`: 47 agents, from tabular and policy-gradient learners to bandits, offline learners and the `sb3:*` and `torch:*` families (the last two need `[drl]`).
- `rollout`, `evaluate_policy`, `compare_policies`, `learning_curve`: evaluation on identical episodes.
- `vq.run_rl_experiment(config)`: train, evaluate out of sample and build the dashboard, as an `RLExperiment`.
- `vietquant.rl.validation`: `run_walk_forward`, `walk_forward`, `policy_returns`, `cscv`, `overfitting_report` (PBO and deflated Sharpe). `vietquant.rl.robustness`: `evaluate_robustness`, `random_scenarios`, `sensitivity_curve`, `adversarial_stress`, `regime_conditioned_metrics`, `DomainRandomization`, `LatencyWrapper`. `vietquant.rl.tune`: `grid_search`, `random_search`, `successive_halving`, `hyperband`, `run_tune`, `selection_report`.
- `vietquant.rl.offline`: `TransitionDataset`, `collect`, `from_runtime_recording`, behaviour policies. `vietquant.rl.ope`: `evaluate_offline`, `monte_carlo_value`. `vietquant.rl.offline_study.run_offline_study(config)`: the offline study as an `OfflineStudy`. `vietquant.rl.imitation`: `behaviour_cloning`, `dagger`.
- `vietquant.rl.vector`: `SyncVectorEnv`, `make_vec` (`backend="numpy"` needs `[fast]`), `BatchedTradingEnv`, `benchmark_throughput`. `vietquant.rl.marl`: `train_marl`, `MarketGame`, `play`, `empirical_game`, `nash_conv`, `rate_policies`.
- `vietquant.rl.runtime_env`: `RuntimeTradingEnv` and `PolicyStrategy`, the `rl_policy` runtime strategy.
- `vietquant.rl.gym`: `GymnasiumEnv`, `to_gymnasium`, `make_vec` and `register_envs` (`[rl]` extra).
- `vietquant.rl.deep_statarb.deep_statarb(returns, train_end=...)`: the CNN-transformer statistical-arbitrage allocator of Guijarro-Ordonez, Pelger and Zanotti, trained end to end on a return matrix (`[drl]` extra). See [Research methods](research-methods.md#the-cnn-transformer-allocator).

See the [reinforcement learning guide](rl.md) and tutorials [8](tutorials/08-reinforcement-learning.md), [13](tutorials/13-deep-hedging-and-derivatives.md), [14](tutorials/14-offline-rl-and-ope.md), [15](tutorials/15-validating-rl-strategies.md), [16](tutorials/16-multi-agent-markets.md) and [17](tutorials/17-rl-execution-and-deployment.md).

## Synthetic markets and derivatives

Both are standard-library only and are imported from their subpackages; the names are not attributes of `vq`.

- `vietquant.synth`: path generators (`gbm_paths`, `heston_paths`, `rough_bergomi_paths`, `merton_paths`, `ou_paths`, `garch_returns`, `regime_switching_returns`, `cointegrated_pair`, `factor_residual_returns`), `roughness_exponent`, block and stationary bootstraps, calibration (`fit_gbm`, `fit_ou`, `fit_garch`, `fit_merton`), stress scenarios (`preset`, `sample_scenario`, `PRESETS`) and `to_market_data` to build OHLCV bars from a path. See [Synthetic markets](synth.md).
- `vietquant.derivatives`: `bs_price`, `bs_delta`, `bs_gamma`, `bs_vega`, `implied_vol`, `merton_price`, `crr_tree`, `crr_price`, `lsm_fit` and `lsm_price` ([Derivatives pricing](derivatives.md)); characteristic-function models (`Heston`, `Bates`, `Kou`, `VarianceGamma`, `NIG`, `CGMY`) with `cos_price`, `carr_madan_price` and `lewis_price`, `HestonModel`, `calibrate_heston`, `heston_qe_paths`, SVI/SSVI (`svi_fit`, `ssvi_fit`, `svi_arbitrage_report`), SABR (`sabr_lognormal_vol`, `sabr_calibrate`), `dupire_local_vol`, Monte Carlo (`mc_european`, `mc_asian`, `mc_barrier`, `mc_greeks`, `mlmc_gbm`) and `rough_heston_price` ([Volatility models](volatility-models.md)).

## Quant mathematics

Standard-library only, imported from their subpackages; see the [overview](quant-math.md).

- `vietquant.numerics`: `brentq`, `solve`, `cholesky`, `eigh`, `lstsq`, `fft`, `quad`, `gauss_legendre`, `levenberg_marquardt`, `dawson`, `erfi`, `pde_price`, `Sobol`, `brownian_bridge` and the `aad` module ([Numerical core](numerics.md)).
- `vietquant.stats`: realized measures (`tsrv`, `msrv`, `realized_kernel`, `preaveraging_variance`, `hayashi_yoshida`, `session_segments`), jump tests (`bns_ratio_test`, `lee_mykland_test`), cointegration (`engle_granger`, `johansen`), state space (`kalman_filter`, `kalman_smoother`, `em_state_space`, `dynamic_hedge`), mean reversion (`fit_ou_mle`, `bertram_optimal_return`, `leung_li_thresholds`, `ou_sscore`), copulas (`Copula`, `fit_copula`, `select_copula`) and EVT (`fit_gpd`, `fit_pot`, `pot_var`, `pot_es`, `fit_gev`) ([HF econometrics](high-frequency-econometrics.md), [statistical arbitrage](statistical-arbitrage.md)).
- `vietquant.pointprocess`: `ExpHawkes`, `fit_exp_mle`, `fit_exp_em`, `MultiHawkes`, `fit_multivariate_em`, `simulate_exact` and `goodness_of_fit` ([HF econometrics](high-frequency-econometrics.md)).
- `vietquant.optimal`: `glft_asymptotic`, `glft_exact_depths`, `cjp_depths`, `fit_intensity`, `fit_microprice`, `cont_larrard_prob_up`, `almgren_chriss`, `ow_optimal_schedule`, `gss_optimal_strategy`, `CarteaJaimungalLiquidation`, `fit_propagator` and `solve_inventory_hjb` ([Market making and execution](market-making-and-execution.md)).
- `vietquant.synth.fbm_paths` / `fgn_paths` / `hurst_whittle` and `vietquant.features.signature` / `log_signature` / `signature_features`.
- `vietquant.rates`: `FixedCouponBond`, `yield_to_maturity`, `modified_duration`, `year_fraction`, `ZeroCurve`, `bootstrap_curve`, `fit_nelson_siegel`, `key_rate_durations`, `par_swap_rate`, `swap_value`, `black76_price`, `bachelier_price`, `cap_price`, `swaption_price`, `vasicek_bond_price`, `cir_calibrate` and `HullWhite` ([Fixed income and rates](fixed-income.md)).
- `vietquant.credit`: `merton_solve`, `HazardCurve`, `bootstrap_hazard_curve`, `cds_par_spread`, `basel_irb_capital`, `simulate_portfolio_loss` and `unilateral_cva` ([Credit risk](credit-risk.md)).
- `vietquant.risk`: `backtest_report`, `kupiec_pof`, `christoffersen_conditional_coverage`, `dynamic_quantile_test`, `basel_traffic_light`, `acerbi_szekely_test`, `fz0_loss`, `compare_forecasts`, `bangia_spread_cost` and `lvar_table` ([Market risk validation and liquidity](market-risk.md)).
- `vietquant.derivatives` (exotics, FX, forwards): `barrier_price`, `cash_or_nothing`, `one_touch`, `lookback_floating`, `asian_turnbull_wakeman`, `margrabe_exchange`, `kirk_spread`, `garman_kohlhagen`, `fx_strike_from_delta`, `quanto_option`, `forward_price` and `implied_repo_rate` ([Exotic options, FX and forwards](exotic-options.md)).
- `vietquant.stats` (time series): `fit_arima`, `select_arima_order`, `fit_var`, `select_var_order`, `kpss_test`, `phillips_perron` and `zivot_andrews` ([Time-series models](time-series.md)).

## Layers and slots

`vietquant.layers` holds the layer stack and every slot ([guide](layers.md)):

```python
from vietquant import layers

layers.slot_ids("models")                        # the slots of one layer
layers.slot("covariance_estimators").names()     # the components of a slot
layers.plug("day_counts", "ACT/364", lambda start, end: (end - start).days / 364.0)
layers.disable("covariance_estimators", "gerber")
```

`vietquant.devtools` checks and moves components (`doctor`, `deps`, `extract`), and `vietquant.diagnostics` records per-component timings, counters and errors by layer ([guide](diagnostics.md)):

```python
from vietquant import diagnostics as diag

diag.enable()
with diag.probe("my_project.signals", "compute"):
    ...
print(diag.report())
```

## Hedge fund simulation

`vietquant.fund` runs a hedge fund end to end on global markets (US equities and ETFs, CME futures, G10 FX, crypto perpetuals, Vietnam as one market) from one JSON spec. Its more than 300 public names resolve lazily from the package, so `import vietquant.fund` stays light. Every result is a simulation on synthetic data.

```python
from vietquant.fund import demo_spec, run_fund

sim = run_fund(demo_spec())                    # FundSimulation: deterministic per seed
print(sim.title, [p.name for p in sim.pods])
print(sorted(sim.report().to_dict())[:7])
```

```text
Global multi-strategy fund (simulation) ['tsmom_futures', 'carry_fx_futures', 'trend_following', 'crypto_risk_parity']
['disclaimer', 'fees', 'invariants', 'investors', 'meta', 'monthly', 'nav']
```

- `run_fund(spec, base_dir=None, *, study=None, seed=None)` runs a spec; `parse_fund_spec(spec)` validates it (`FundConfigError`, a `ValueError`, names the field); `demo_spec()` is the example fund; `register_universe_source` adds a data source. `FundSimulation.report()` returns a `FundReport` with `to_markdown()`, `to_html()` and `to_dict()`. See [hedge fund simulation](hedge-fund.md).
- Markets and data: `FUTURES`, `future_spec`, `member`, `synthetic_global_universe`, `to_base_returns`, `align_series`, `continuous_front`, `parse_french_csv` ([global markets](global-markets.md)).
- Strategies: `tsmom_weights`, `trend_weights`, `carry_weights`, `risk_parity_weights`, `backtest_weights`; the registered strategies `tsmom`, `trend_following`, `xs_momentum_ls`, `carry`, `risk_parity_vol_target`, `residual_momentum_ls`, `value_momentum_ls` and `multi_factor_blend`; `dynamic_momentum_weights`, `residual_momentum_scores`, `multi_factor_blend` (functions of `vietquant.fund.momentum`); `fama_french_factors`, `bab_factor`, `variance_swap_fair_strike`, `funding_rate` ([systematic strategies](systematic-strategies.md)).
- Platform: `Pod`, `AllocationRule`, `LadderRule`, `VolTarget`, `PlatformCosts`, `simulate_platform`, `compare_stops`, `net_positions` ([fund platform](fund-platform.md)).
- Accounting: `FeeTerms`, `management_fee`, `performance_fee`, `apply_fund_gate`, `lockup_redemption`, `FundAdministrator`, `Order` ([fund accounting](fund-accounting.md)). Money is `Decimal`.
- Analytics and risk: `fit_glo`, `lo_sharpe`, `drawdown_report`, `ols_hac`, `alpha_beta_hac`, `style_analysis`, `brinson_fachler`, `PositionBook`, `value_at_risk`, `stress_test`, `liquidity_profile`, `evaluate_limits`, `kelly_fraction` ([fund risk](fund-risk.md)).
- Command line: `vietquant fund run|demo` ([CLI](cli.md#vietquant-fund)); MCP: the `fund_run` tool of the `fund` toolset ([MCP](mcp.md#fund-simulation)). Walk-through: [tutorial 30](tutorials/30-global-hedge-fund.md).

## Markets

`vietquant.markets` holds the venue rules that the bar engine, the runtime and the risk checks share. The main names (`get_market`, `list_markets`, `register_market`, `MarketRules`, `TradingCalendar`) are also attributes of `vq`; import the rest from the subpackage.

```python
from decimal import Decimal
from vietquant.markets import get_market, list_markets

print(list_markets())
hose = get_market("vn.hose")
print(hose.limits(Decimal("26850")))       # floor and ceiling around a reference price
print(hose.check_order("buy", Decimal("150"), Decimal("26850"), Decimal("26850")))
```

```text
['crypto.perp', 'crypto.spot', 'futures.cme', 'fx.spot', 'us.equity', 'vn.hnx', 'vn.hose', 'vn.hose.etf', 'vn.upcom', 'vn.vn30f']
(Decimal('25000'), Decimal('28700'))
quantity 150 is neither a board lot (multiple of 100) nor an odd lot (1-99)
```

- `get_market(id)` returns a `MarketRules`; `list_markets()`, `register_market(rules)` and `unregister_market(id)` manage the registry. `MarketRules` has `limits`, `check_order`, `describe` and the pieces it is built from: `TradingCalendar`, `Session`, `Phase`, `TickLadder`, `PriceBand` and `FeeSchedule`.
- The venue modules `vn`, `us`, `crypto`, `fx` and `futures` also hold helpers, such as `fx.pair`, `futures.contract` and the VN30F symbol functions.

See the [markets guide](markets.md) and the [`market` block of the backtest config](configuration.md#markets).

## Portfolio construction and risk

`vietquant.portfolio` (standard library only) has covariance estimators (`sample_covariance`, `ewma_covariance`, `ledoit_wolf`), the optimisers `optimize(method, cov, ...)` with `Constraints`, `black_litterman`, risk analytics (`risk_contributions`, `historical_var`, `parametric_cvar`, ...), `fit_factor_model`, the cost-aware learned portfolio `learn_portfolio`, the double-selection factor test `double_selection` and, in `vietquant.portfolio.statarb`, out-of-sample PCA residuals and OU s-scores. See [Research methods](research-methods.md).

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.portfolio import Constraints, ledoit_wolf, optimize, returns_from_prices, risk_contributions

symbols = ["AAA", "BBB", "CCC"]
_, bars = vq.synthetic_universe(symbols, start=datetime(2020, 1, 1, tzinfo=UTC), periods=250, seed=3)
rows = returns_from_prices(list(zip(*([float(b.close) for b in bars if b.symbol == s] for s in symbols))))
cov, _ = ledoit_wolf(rows)
alloc = optimize("risk_parity", cov, names=symbols)
print(alloc.as_dict())
print([round(x, 3) for x in risk_contributions(alloc.weights, cov)])
capped = optimize("min_variance", cov, constraints=Constraints(upper=0.5), names=symbols)
print({k: round(v, 3) for k, v in capped.as_dict().items()})
```

```text
{'AAA': 0.2857345705966609, 'BBB': 0.4095078950925227, 'CCC': 0.3047575343108164}
[0.333, 0.333, 0.333]
{'AAA': 0.225, 'BBB': 0.5, 'CCC': 0.275}
```

The `optimized_portfolio` strategy runs the same pipeline inside a backtest (`vietquant.portfolio.strategy.OptimizedPortfolio`, registered by name for configs). See the [portfolio guide](portfolio.md).

## Experiments and machine learning

`vietquant.experiments` is the run registry: `ExperimentStore`, `track`, `log_backtest`, `log_rl`, `log_regime`, `search`, `compare` and `reproduce`.

```python
import vietquant as vq
from vietquant.experiments import ExperimentStore, log_backtest, reproduce, search

config = {"data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 1}},
          "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}}}
store = ExperimentStore("experiments-demo.db")
run = log_backtest(vq.run_backtest_config(config), config, tags=["demo"], store=store)
print(run.kind, run.status, len(search({"tag": "demo", "metrics": ["sharpe>-10"]}, store=store)))
print(reproduce(run.id, store=store).ok)
```

```text
backtest ok 1
True
```

`vietquant.ml` (`[ml]` extra for the models) has `purged_kfold` and `walk_forward_splits` for leakage-safe splits, `model_factory` and `available_models`, `fit_predict_walk_forward` (pooled or `pooled=False` per symbol), `evaluate_predictions`, `compare_predictions` (`R²_oos` against zero and a panel Diebold–Mariano test), `conformal_prediction_intervals`, `feature_importance` and the `ml_signal` strategy (`MLSignalStrategy`).

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.ml import fit_predict_walk_forward, model_factory, purged_kfold

_, bars = vq.synthetic_universe(["AAA", "BBB", "CCC", "DDD"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=400, seed=2)
panel = vq.compute_features(vq.MarketData.from_bars(bars), ["momentum:20:1", "rsi:14"], horizons=(5,))
folds = purged_kfold(panel, 4, horizon=5, embargo=2)          # train/test row indices by time block
print([(len(s.train), len(s.test), s.purged) for s in folds])
wf = fit_predict_walk_forward(panel, ["momentum_20_1", "rsi_14"], "fwd_ret_5",
                              model_factory("ridge"), min_train=200, test_size=50)
print(wf.predictions.columns, len(wf.predictions))
```

```text
[(1172, 400, 20), (1152, 400, 40), (1152, 400, 40), (1180, 400, 20)]
('symbol', 'ts', 'fold', 'prediction', 'fwd_ret_5') 800
```

See the [experiments and ML guide](experiments.md).

## Data lake

`vietquant.lake` (`[data]` extra) stores bars and events as partitioned Parquet and reads them through DuckDB: `Lake` (`write_bars`, `read_bars`, `write_events`, `events`, `query`, `catalog`, `coverage`, `compact`, `content_hash`), `ingest_bars` for incremental fetching from a provider, `declare_closed` for ranges in which no bar can exist, and `ParquetEventSink` for recording runtime events. `ingest_bars(..., calendar=, refresh_before=)` reports per symbol the `coverage` of the requested range (one of `COVERAGE_STATUSES`), the `uncovered` ranges, `missing_sessions`, `changed_rows` and `conflicting_sessions`; an empty answer is never recorded as covered. `Lake.coverage()` lists each recorded range with its `status`, `source`, `licence_ref`, `basis`, `as_of` and `updated`.

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.lake import Lake

lake = Lake("lake-demo")                                      # or $VIETQUANT_LAKE
_, bars = vq.synthetic_universe(["AAA"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=30, seed=1)
print(lake.write_bars(vq.MarketData.from_bars(bars), "DEMO", "1d").added)
print(lake.query("SELECT count(*) AS n FROM bars").to_dict())
market_data = lake.read_bars("DEMO:AAA", "1d", as_="market_data")   # exact Decimal bars for run_backtest
print(market_data.symbols, len(market_data.timeline))
```

```text
30
{'n': [30]}
('AAA',) 30
```

See the [data lake guide](lake.md).

Data packs (`vietquant.data.pack`) record each file's licence, redistribution verdict, `basis` and `derived_from`: `export_refusals(pack)` names every file that may not be copied and why, and `export_pack(..., dry_run=True)` makes every check without writing ([guide](data-packs.md)).

## Fast engine

`vietquant.fast` (`[fast]` extra) is a numpy backtester for target-weight strategies with the event engine's timing: `Panel`, `backtest`, `sweep`, `expand_grid` and the weight functions `signal`, `sma_crossover`, `xs_momentum`, `zscore_reversion` and `inverse_volatility`. Names resolve lazily, so importing the package needs no numpy.

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.fast import Panel, backtest, signal, sweep

_, bars = vq.synthetic_universe(["AAA", "BBB", "CCC"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=500, seed=4)
panel = Panel.from_market_data(vq.MarketData.from_bars(bars))
# synthetic bars fall on every calendar day but model a 252-day year: say so, or get a warning
weights = signal("xs_momentum", panel, lookback=60, skip=5, top=1)
result = backtest(panel, weights, costs_bps=5, periods_per_year=252)
print(round(result.stats["sharpe"], 3), result.equity.shape)
grid = sweep(panel, "sma_crossover", {"fast": [5, 10], "slow": [30, 60]}, periods_per_year=252)
print(grid.n_trials, grid.best()["fast"], grid.best()["slow"])
```

```text
0.458 (500,)
4 5 30
```

Use it to screen parameters, then confirm with `run_backtest`. See the [performance guide](performance.md) for what it does not model.

## Research on point-in-time data

These lower-level APIs cover revision-aware temporal observations: `load_temporal_csv`, `latest_observations`, `research_run`, `decision_research`, `walk_forward_folds`, snapshot stores (`create_store`, `put_snapshot`, …) and stream journals. They back the research commands in the [CLI reference](cli.md). Custom temporal adapters plug in through `TemporalAdapterRegistry`; see [`examples/custom_temporal_adapter.py`](../examples/custom_temporal_adapter.py).

## Verifiable research

A point-in-time `Universe` answers "what was listed, where, and in which index" as of a date, and a `Study` counts every trial so the best result is judged against the search that found it:

```python
import random
from datetime import date

import vietquant as vq

universe = vq.Universe(
    listings=[
        vq.Listing("AAA", "vn.hose", date(2020, 1, 2)),
        vq.Listing("BBB", "vn.hnx", date(2020, 1, 2), date(2026, 12, 28)),  # moved to HOSE
        vq.Listing("BBB", "vn.hose", date(2026, 12, 28)),
        vq.Listing("CCC", "vn.hose", date(2020, 1, 2), date(2023, 6, 1)),  # delisted
    ],
    memberships=[
        vq.Membership("IDX", "AAA", date(2020, 1, 2)),
        vq.Membership("IDX", "CCC", date(2020, 1, 2), date(2023, 1, 3)),
    ],
)
print(universe.members("IDX", date(2022, 6, 1)), universe.members("IDX", date(2024, 6, 1)))
print(universe.market_at("BBB", date(2027, 1, 4)))

study = vq.Study.open("noise-hunt", path="research.db")
rng = random.Random(7)
for k in range(200):  # 200 variants of pure noise
    returns = [rng.gauss(0, 0.01) for _ in range(500)]
    study.record(returns, config={"variant": k}, label=f"variant {k}")
report = study.report()
print(report.n_trials, round(report.best["annualized_sharpe"], 2),
      round(report.deflated_sharpe, 3), report.verdict)
```

```text
('AAA', 'CCC') ('AAA',)
vn.hose
200 2.13 0.647 not_significant
```

The best of 200 noise series has an annualised Sharpe of 2.13, and the study still calls it noise. Pass the universe to `BacktestConfig(universe=...)` and `compute_features(..., universe=...)`, fundamentals through `FundamentalStore`, and see [studies](studies.md), [Trap Bench](trapbench.md) and [AI agents](mcp.md).
