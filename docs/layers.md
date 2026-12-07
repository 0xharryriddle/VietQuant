---
description: "VietQuant's seven layers, the slots each layer owns, and how to plug a component in, switch one off, or run with the upper layers removed."
---

# Layers and slots

VietQuant is one package built in seven layers. Three rules make the layers manageable:

- **Imports point downward.** A module imports its own layer and the layers below it. `vietquant layers check` reads the source and fails on an import that points upward.
- **Every component kind is a slot.** Strategies, covariance estimators, benchmarks and the other kinds each have one registry. You list, add and remove components of any slot the same way.
- **Anything can be switched off.** A profile names the components that are off and the highest layer that is on. The rest keeps working, because nothing below depends on what was removed.

`vietquant.layers` holds the stack as data, and `vietquant layers` is its command.

## The stack

<!-- stack:start -->
| Layer | Id | Packages | Role |
|---|---|---|---|
| 1. Foundation | `foundation` | `core`, `tables`, `numerics`, `stats`, `analytics`, `_native`, `plugins`, `layers` | Domain types, table interchange, numerics, statistics, metrics, and the plug board itself |
| 2. Data, markets and stores | `data` | `data`, `markets`, `experiments` | Bars, universes, fundamentals, venue rules and calendars, the experiment registry |
| 3. Models and research methods | `models` | `features`, `regimes`, `ml`, `portfolio`, `research`, `derivatives`, `pointprocess`, `optimal`, `synth`, `rates`, `credit`, `risk`; bridge modules `data.screen`, `markets.vn_cw` | Features and factors, regimes, validated models, optimisers, pricing, optimal control, rates, credit and market-risk models |
| 4. Engines and connectivity | `engines` | `adapters`, `backtest`, `fast`, `market`, `rl`, `runtime`, `macro`, `fund`, `hft`, `sim`; bridge modules `data.stream_journal`, `ml.strategy`, `portfolio.strategy`, `regimes.gating`, `research.diagnostics`, `research.lookahead` | Event and vectorised backtests, order books, reinforcement learning, the live runtime and its adapters, macro data, fund simulation |
| 5. Runs, stores and reports | `runs` | `lab`, `trapbench`, `lake`, `studio`, `viz`, `app`, `server`, `live`, `tools`; bridge modules `regimes.study`, `research.optimize`, `rl.experiment`, `rl.offline_study` | Research runs from a config, the Trap Bench, the Parquet lake, reports, dashboards, the app and the API server |
| 6. Cards, products and the agent server | `cards` | `card`, `ask`, `recipes`, `news`, `products`, `feed`, `registry`, `marketplace`, `video`, `mcp` | Research Cards, questions and recipes, products made from a card, the signal feed, the registry, the marketplace and the MCP server |
| 7. Agents, training and the command line | `agents` | `agents`, `training`, `bench`, `evals`, `learn`, `publish`, `cli` | Agent skills, training data and rewards, Evalbench, public benchmarks, the course, publishing and the CLI |
<!-- stack:end -->

```bash
vietquant layers                 # layers, packages, slots and component counts
vietquant layers show engines    # one layer
vietquant layers check           # the import rules
```

```text
ok: no module imports a higher layer at module level; 36 deferred upward imports in 23 modules, all listed
```

Two kinds of upward import exist, and both are recorded in `vietquant.layers`:

- **Bridge modules.** A module can live in a lower package and belong to a higher layer. `vietquant.ml.strategy` is a backtest strategy, so it belongs to `engines` although `ml` is a `models` package. The package does not import its bridge modules when you import it: `import vietquant.ml` does not load the backtest engine, and `vietquant.ml.MLSignalStrategy` loads it on first use.
- **Deferred imports.** A function can import a higher layer when it runs. `vietquant.runtime.node` imports `vietquant.lake` only when a node records to the lake. Every such import is listed in `layers.DEFERRED`; it is a feature that stops when the higher layer is off.

The check fails when an import is in neither list, and when a listed import no longer exists. It reads `import` statements and literal `import_module("vietquant....")` calls. A module name built at run time is not visible to it.

## Slots

A slot is a named extension point backed by one `vietquant.plugins.Registry`. A registry merges three sources: built-ins, objects registered in the running process, and entry points of installed packages.

<!-- slots:start -->
| Slot | Layer | Built in | A name resolves to | Used as |
|---|---|---:|---|---|
| `data_sources` | `data` | 0 | a callable factory(params) -> MarketData | lab config: "data": {"source": {"name": N, "params": {...}}} |
| `markets` | `data` | 10 | a vietquant.markets.MarketRules, or a zero-argument callable returning one, whose 'id' equals the registered name | get_market(N); lab config "market": N; vietquant markets N |
| `universe_filters` | `data` | 7 | a vietquant.data.universe_filters.Filter subclass whose 'kind' is the registered name; it is built as cls(**params) from the other keys of the spec, passes its parameters to Filter.__init__ and implements select(symbols, env) -> list[str] | UniverseFilterChain(data, [{"method": N, ...params}]); build_filter({"method": N}) |
| `covariance_estimators` | `models` | 12 | a callable estimator(returns, **options) -> covariance matrix: returns[t][i] is the return of asset i in period t (newest last), the result an N x N list of rows of floats | estimate_covariance_ext(returns, method=N, **options); config "covariance": N of optimized_portfolio and of a pipeline weigh step; apply_weights(multi, ..., covariance=N) |
| `day_counts` | `models` | 4 | a callable day_count(start, end) -> float: the fraction of a year between two datetime.date values with start <= end | year_fraction(start, end, N); the convention argument of accrued_interest_dates and forward_rate_dates |
| `expr_operators` | `models` | 51 | the result of vietquant.features.expr.custom_op(N, fn, window=0, arity=1, version=''): fn(*values) -> float per bar when window=0, fn(window_values) -> float when rolling | N(...) inside any expression given to compile_expr / compile_label, e.g. "N($close)" |
| `feature_processors` | `models` | 9 | a vietquant.features.processors.Processor subclass that implements _apply(table, cols) (and _fit when stateful), get_state() and the classmethod from_state(state), registered under its class name | Pipeline.from_dict([{"type": N, "state": {...}}]); Pipeline.to_dict() writes the class name as N |
| `features` | `models` | 119 | a vietquant.features.panel.Feature(function, inputs, outputs): function(*series, **params) -> list of float | None per bar (one list per output suffix), inputs named from open, high, low, close, volume, ret, dollar_volume, signed_volume | FeatureSpec(N, params) or "N:p1:p2" in compute_features(data, [...]) and in any config "features" list |
| `ml_models` | `models` | 33 | a callable builder(**params) -> model factory, where the factory is a zero-argument callable returning a fresh estimator with fit(X, y) and predict(X) (predict_proba for a classifier) | model_factory(N, **params); a member of an ensemble ("models": [N, ...]); ml_signal strategy "model": N |
| `optimizers` | `models` | 17 | a callable optimizer(cov, *, mu, constraints, names, returns, **options) -> vietquant.portfolio.Allocation: cov is the N x N covariance (None when the caller has only scenarios), mu the expected returns or None, constraints a Constraints or None, names the asset names or None, returns the T x N return rows or None | optimize(N, cov, mu=..., constraints=..., names=..., returns=..., **options); config "optimizer": N of optimized_portfolio (a plugged-in optimizer gets the estimated covariance, the sample-mean mu, the lookback returns and the budget and bound constraints); apply_weights(multi, weights=N) |
| `risk_measures` | `models` | 15 | a callable measure(returns, *, level, target) -> float: the risk (larger is riskier) of a list of per-period portfolio returns; level is the confidence and target the threshold the caller passed (target may be None) | measure_value(N, r); portfolio_risk(N, weights, scenarios).  A plugged-in measure is a plain function without LP form or subgradient, so risk_gradient, euler_contributions, mean_risk, risk_budgeting and the strategy config "risk_measure" refuse it |
| `samplers` | `models` | 10 | a vietquant.research.search.Sampler subclass with a class attribute name, keyword-only options in __init__, and ask(limit) -> list of Suggestion (tell(trials) and _reset() when it learns from scores) | optimize(..., sampler=N) or sampler={"name": N, **options}; vietquant optimize --sampler N |
| `cost_models` | `engines` | 0 | a callable factory(params) -> CostModel | lab config: "costs": {"model": N, "params": {...}} |
| `macro_providers` | `engines` | 40 | a class with an 'info' attribute of type vietquant.macro.provider.MacroProviderInfo that implements the MacroProvider protocol (search(query, *, limit) -> list[SeriesMeta], fetch(code, *, start, end, vintage) -> FetchResult); it is built as cls(**options) | get_macro_provider(N, **options); vietquant macro fetch N:CODE; series 'N:CODE' |
| `market_makers` | `engines` | 1 | a callable factory(params, *, instrument, flow) -> MarketMaker | order-book config: "agent": {"type": N, "params": {...}} |
| `protections` | `engines` | 7 | a Protection subclass that overrides check_global, check_symbol or observe (each returns a Lock or None) and is built as cls(**spec) from the spec without its 'method' key | node config: "protections": [{"method": N, ...}]; ProtectedStrategy(inner, [...]); build_protection({...}) |
| `providers` | `engines` | 20 | a class with an 'info' attribute of type vietquant.adapters.ProviderInfo that implements the DataProvider and/or Broker protocol of vietquant.adapters.base; it is built as cls(**options) | get_provider(N, **options); vietquant live/lake/vn-data --provider N |
| `reward_shapers` | `engines` | 10 | a vietquant.rl.rewards.Shaper subclass: __init__ takes its parameters as keywords, __call__(period_return, info=None, prev_equity=None) returns the reward as a float, reset() forgets the episode | make_shaper(N, **params); RewardWrapper(env, reward=N, **params); shaped_returns(returns, reward=N) |
| `rl_agents` | `engines` | 47 | a vietquant.rl.agents.Agent subclass whose __init__(observation_space, action_space, *, ...) takes its parameters as keyword-only arguments | make_agent(N, env, **params); RL lab config: "agent": {"name": N, "params": {...}} |
| `rl_environments` | `engines` | 15 | a vietquant.rl.Env subclass with a from_config(config) classmethod; the first line of its docstring is the summary shown in listings | vietquant.rl.make(N, config); RL lab config: "env": {"id": N, "config": {...}} |
| `runtime_strategies` | `engines` | 5 | a vietquant.runtime.strategy.Strategy subclass built as cls(strategy_id=..., instruments=..., **params) | node config: "strategies": [{"name": N, "params": {...}, "instruments": [...]}]; make_strategy(N, params) |
| `sizers` | `engines` | 6 | a Sizer subclass that implements notional(ctx, symbol, price, stop) -> Decimal and is built as cls(**params) | sizer_from_spec(N) or sizer_from_spec({"name": N, **params}) |
| `slippage_models` | `engines` | 7 | a callable factory(params) -> SlippageModel | lab config: "slippage": {"model": N, "params": {...}} |
| `strategies` | `engines` | 17 | a Strategy subclass | lab config: "strategy": {"name": N, "params": {...}} |
| `universe_sources` | `engines` | 1 | a vietquant.fund.runner.UniverseSource(name, parse, build): parse(value, path) -> JSON-safe params holding an integer 'periods', build(params, seed) -> GlobalUniverse, deterministic in (params, seed) | fund spec: "universe": {N: {...params}} |
| `mcp_toolsets` | `cards` | 9 | a vietquant.mcp.tools.Toolset(patterns, install): patterns is a tuple of fnmatch globs that match its tool names and no other toolset's, install(session) adds the tools with session.add_tool(Tool(...)) | `vietquant mcp --toolsets N,...` or VIETQUANT_MCP_TOOLSETS=N,...; ResearchSession.restrict([N]) |
| `products` | `cards` | 5 | a callable adapter(card, *, fmt, as_of, base_dir, **options) -> str with a `formats` tuple of format names (first is the default; set it with @vietquant.products.adapters.product_formats('md', ...)); the text must pass the compliance lint | make_product(card, N, fmt=...); `vietquant product make CARD --as N` |
| `recipes` | `cards` | 76 | a vietquant.recipes.Recipe(id, category, title, question, intent, params, data) whose id is the registered name, with 'vi' and 'en' texts in title and question and an intent of vietquant.ask.intents.INTENTS | get_recipe(N), run_recipe(N); `vietquant recipes show\|run N`; MCP recipe_run id=N |
| `benchmarks` | `agents` | 46 | a vietquant.evals.registry.Benchmark(spec, adapter) named by spec.id: a BenchmarkSpec and adapter(raw_dir: Path, split: str) -> Iterable[EvalItem] (None for an adapter-tier spec) | vietquant evals list\|info\|export\|run N; registry.get(N); fetch.load_items(N) |
| `scorers` | `agents` | 12 | a callable scorer(target: Target, response: str) -> Score with Score.value in [0, 1] | Target(scorer=N, value=...) graded by score(); BenchmarkSpec(scorer=N) |
| `task_generators` | `agents` | 49 | a vietquant.training.tasks.Generator(name, domain, difficulty, description, fn) with fn(rng: random.Random) -> Draft | tasks.generate(N, seed=..., lang=...); vietquant training sample N; recipe "generators": [N] |
<!-- slots:end -->

```bash
vietquant layers show covariance_estimators
```

```text
slot covariance_estimators  (layer models)
a name resolves to: a callable estimator(returns, **options) -> covariance matrix: returns[t][i] is the return of asset i in period t (newest last), the result an N x N list of rows of floats
used as: estimate_covariance_ext(returns, method=N, **options); config "covariance": N of optimized_portfolio and of a pipeline weigh step; apply_weights(multi, ..., covariance=N)
entry-point group: vietquant.covariance_estimators
  denoised                   on   builtin      vietquant.portfolio.estimators:_denoised
  detoned                    on   builtin      vietquant.portfolio.estimators:_detoned
  ewma                       on   builtin      vietquant.portfolio.covariance:ewma_covariance
  gerber                     on   builtin      vietquant.portfolio.estimators:gerber_covariance
  graphical_lasso            on   builtin      vietquant.portfolio.estimators:_graphical_lasso
  ledoit_wolf                on   builtin      vietquant.portfolio.estimators:_ledoit_wolf
  ledoit_wolf_identity       on   builtin      vietquant.portfolio.estimators:_ledoit_wolf_identity
  ledoit_wolf_single_factor  on   builtin      vietquant.portfolio.estimators:_ledoit_wolf_single_factor
  oas                        on   builtin      vietquant.portfolio.estimators:_oas
  regime_adjusted            on   builtin      vietquant.portfolio.estimators:_regime_adjusted
  sample                     on   builtin      vietquant.portfolio.covariance:sample_covariance
  semicovariance             on   builtin      vietquant.portfolio.estimators:semicovariance
```

## Plug a component in

**In a process** (a notebook, a script, a test):

```python
from datetime import date

from vietquant import layers
from vietquant.portfolio import estimate_covariance_ext
from vietquant.rates import year_fraction


def diagonal(returns, **options):
    """Sample variances on the diagonal, zero covariances."""
    n, assets = len(returns), len(returns[0])
    means = [sum(row[i] for row in returns) / n for i in range(assets)]
    return [
        [
            sum((row[i] - means[i]) ** 2 for row in returns) / (n - 1) if i == j else 0.0
            for j in range(assets)
        ]
        for i in range(assets)
    ]


layers.plug("covariance_estimators", "diagonal", diagonal)
layers.plug("day_counts", "ACT/364", lambda start, end: (end - start).days / 364.0)

returns = [[0.01, 0.02], [-0.02, 0.01], [0.03, -0.01], [0.00, 0.02]]
print(estimate_covariance_ext(returns, method="diagonal"))
print(year_fraction(date(2026, 1, 5), date(2026, 7, 6), "ACT/364"))
print([info.name for info in layers.slot("day_counts").describe() if info.source != "builtin"])
```

```text
[[0.0004333333333333335, 0.0], [0.0, 0.00019999999999999998]]
0.5
['ACT/364']
```

`layers.plug(slot, name, value)` is `layers.slot(slot).register(name, value)`. The slot checks the object against the type in its "A name resolves to" column and refuses anything else. `layers.unplug(slot, name)` removes the registration.

**From an installed package**: declare an entry point in the slot's group, which is `vietquant.` followed by the slot id.

```toml
[project.entry-points."vietquant.covariance_estimators"]
my_shrinkage = "my_pkg.risk:my_shrinkage"

[project.entry-points."vietquant.benchmarks"]
my-desk-exam = "my_pkg.evals:BENCHMARK"
```

After `pip install`, the name works everywhere a built-in name works, and `vietquant layers show <slot>` lists it with the distribution it came from. [Plugins](plugins.md) has a complete example package, and the [marketplace](marketplace.md) checks a package's hash before you install it.

The rules are the same for every slot:

- A plugin cannot replace a built-in name.
- A name declared by two installed packages does not resolve.
- An entry point that fails to import is reported by `vietquant layers show` and `vietquant plugins`, and using it raises an error that names it.

## Switch a component off

```python
from vietquant import layers
from vietquant.portfolio import estimate_covariance_ext

returns = [[0.01, 0.02], [-0.02, 0.01], [0.03, -0.01], [0.00, 0.02]]
layers.disable("covariance_estimators", "gerber")
print("gerber" in layers.slot("covariance_estimators").names())
try:
    estimate_covariance_ext(returns, method="gerber")
except ValueError as error:
    print(error)
layers.enable("covariance_estimators", "gerber")
print("gerber" in layers.slot("covariance_estimators").names())
```

```text
False
covariance estimator 'gerber' is switched off (slot 'covariance_estimators'; see vietquant layers)
True
```

The slot's registry refuses a component that is off, so every place that resolves the name through the slot refuses it: configs, function arguments, command-line options and agent tools. Built-ins and plugins are switched the same way.

The same choice can be made outside the code:

```bash
export VIETQUANT_DISABLE="strategies:tsmom,benchmarks:finqa"
```

or kept in a profile file:

```bash
vietquant layers disable strategies:tsmom benchmarks:finqa --profile desk.json
vietquant layers enable benchmarks:finqa --profile desk.json
VIETQUANT_PROFILE=desk.json vietquant layers profile
```

```text
top layer: all
switched off in strategies: tsmom
```

A profile is a JSON document (`vietquant.layers.profile/1`) with `top_layer` and `disabled`. VietQuant reads a profile only from `VIETQUANT_PROFILE`. It never looks for one in the working directory or the home directory, so two runs with the same environment resolve the same names. `vietquant layers profile` exits 1 when the profile names a component that does not exist.

## Switch layers off

`top_layer` keeps the stack up to one layer and switches the layers above it off:

```bash
VIETQUANT_TOP_LAYER=models python - <<'EOF'
import vietquant.portfolio, vietquant.rates, vietquant.stats   # layers 1 to 3 work
import vietquant.backtest
EOF
```

```text
Traceback (most recent call last):
  ...
vietquant.layers.LayerOffError: cannot import vietquant.backtest: layer 'engines' is switched off (top layer is 'models')
```

Use this to run a process that must not carry the upper layers, for example a pricing or risk service without the agent, training and publishing code. For every layer the test suite imports all modules at or below it with the layers above switched off, so "the lower layers keep working" is checked, not assumed.

What is tested is importing. A function with a deferred import of a layer that is off raises `LayerOffError` when it is called; `layers.DEFERRED` lists those functions' modules.

The `vietquant` commands are part of the top layer, `agents`. With that layer off, `vietquant layers` still runs, so you can inspect the stack and the profile, and every other command exits 2 with a message that names the top layer. Use the Python API in such a process.

## Python API

| Call | Result |
|---|---|
| `layers.STACK`, `layers.layer(id)`, `layers.layer_of(module)` | The layers; one layer; the layer of a module or package. |
| `layers.SLOTS`, `layers.slot_ids(layer=None)`, `layers.slot(id)` | Slot ids with their layer and home; the registry of a slot. |
| `layers.plug(slot, name, value)`, `layers.unplug(slot, name)` | Register and remove an object in this process. |
| `layers.disable(slot, name)`, `layers.enable(slot, name)`, `layers.is_disabled(slot, name)` | Switch one component in this process; a switch wins over the profile. |
| `layers.profile()`, `layers.reload_profile()`, `layers.load_profile(path)`, `layers.save_profile(path, profile)` | The active profile; read the environment again; profile files. |
| `layers.is_off(layer)`, `layers.install_guard()` | Whether a layer is above the top layer; enforce the top layer on imports (`import vietquant` does this when a profile is set). |
| `layers.check_imports()`, `layers.scan_imports()`, `layers.DEFERRED` | Problems with the import rules; every import edge; the recorded deferred imports. |
| `layers.describe()` | The stack, slots and components as plain data (what `vietquant layers list --json` prints). |

A registry has `names()`, `known()`, `get(name)`, `register(name, value)`, `unregister(name)`, `describe()` and `require_enabled(name)`. `names()` leaves out what is switched off; `known()` includes it.

## Limits

- Switching off is configuration, not a security boundary. A plugin runs in your process with your permissions; nothing here is a sandbox.
- A profile changes which names resolve. Record the profile with a result when you need to reproduce it; a card does not record it.
- A slot covers the places that take a component **by name**. Code that imports a class directly and calls it is not affected by a switch.
- The check sees static imports. An import whose module name is computed at run time is covered only by the import guard of `top_layer`, when it executes.
- Order-book queue, latency and fill models of `vietquant.hft`, the framework alpha, portfolio, risk and execution models, the regime classifiers and the dashboard kinds are selected by name but are not slots yet.
- Two slots accept a plugged-in component in fewer places than a built-in one. A plugged-in risk measure has no LP form or subgradient, so the optimisers that need one refuse it. A plugged-in optimizer is called by `optimize` and the pipeline, but the agent server's portfolio tool accepts only the built-in methods.
