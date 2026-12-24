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

A layer is named by its id, the word in the first column.

<!-- stack:start -->
| Layer | Packages | Role |
|---|---|---|
| 1. foundation | `core`, `tables`, `numerics`, `stats`, `analytics`, `_native`, `plugins`, `layers`, `diagnostics`, `distribution` | **Foundation.** Domain types, table interchange, numerics, statistics, metrics, and the plug board itself |
| 2. data | `data`, `markets`, `experiments` | **Data, markets and stores.** Bars, universes, fundamentals, venue rules and calendars, the experiment registry |
| 3. models | `features`, `regimes`, `ml`, `portfolio`, `research`, `derivatives`, `pointprocess`, `optimal`, `synth`, `rates`, `credit`, `risk`; bridge modules `data.screen`, `markets.vn_cw` | **Models and research methods.** Features and factors, regimes, validated models, optimisers, pricing, optimal control, rates, credit and market-risk models |
| 4. engines | `adapters`, `backtest`, `fast`, `market`, `rl`, `runtime`, `macro`, `fund`, `hft`, `sim`; bridge modules `data.stream_journal`, `ml.strategy`, `ml.topn`, `portfolio.strategy`, `regimes.gating`, `research.diagnostics`, `research.lookahead` | **Engines and connectivity.** Event and vectorised backtests, order books, reinforcement learning, the live runtime and its adapters, macro data, fund simulation |
| 5. runs | `lab`, `trapbench`, `lake`, `studio`, `viz`, `app`, `server`, `localtool`, `devtools`; bridge modules `experiments.reproduction`, `regimes.study`, `research.optimize`, `rl.experiment`, `rl.offline_study` | **Runs, stores and reports.** Research runs from a config, the Trap Bench, the Parquet lake, reports, dashboards, the app and the API server |
| 6. cards | `card`, `ask`, `recipes`, `news`, `products`, `feed`, `registry`, `marketplace`, `video`, `mcp`, `sshsig`, `bot` | **Cards, products and the agent server.** Research Cards, questions and recipes, products made from a card, the signal feed, the registry, the marketplace, the MCP server and the chat bot |
| 7. agents | `agents`, `training`, `evalbench`, `evals`, `learn`, `publish`, `cli` | **Agents, training and the command line.** Agent skills, training data and rewards, Evalbench, public benchmarks, the course, publishing and the CLI |
<!-- stack:end -->

```bash
vietquant layers                 # layers, packages, slots and component counts
vietquant layers show engines    # one layer
vietquant layers check           # the import rules
```

```text
ok: no module imports a higher layer at module level; 27 deferred upward imports in 18 modules, all listed
```

Two kinds of upward import exist, and both are recorded in `vietquant.layers`:

- **Bridge modules.** A module can live in a lower package and belong to a higher layer. `vietquant.ml.strategy` is a backtest strategy, so it belongs to `engines` although `ml` is a `models` package. The package does not import its bridge modules when you import it: `import vietquant.ml` does not load the backtest engine, and `vietquant.ml.MLSignalStrategy` loads it on first use.
- **Deferred imports.** A function can import a higher layer when it runs. `vietquant.runtime.nodebuild` imports `vietquant.lake` only when a node records to the lake. Every such import is listed in `layers.DEFERRED`; it is a feature that stops when the higher layer is off.

The check fails when an import is in neither list, and when a listed import no longer exists. It reads absolute and relative `import` statements and literal `import_module("vietquant....")` and `__import__("vietquant....")` calls, and leaves out only the typing-only branch of `if TYPE_CHECKING:` (or the `else` of `if not TYPE_CHECKING:`). A module name built at run time is not visible to it.

## Layers and distributions

The stack is independent of how the code is packaged, but the code ships as two distributions: `vietquant` (the quant core, layers 1 to 5 and `bot`, `cli`, `distribution`) and `vietquant-agents` (`studio` of layer 5, the packages of layer 6 except `bot`, and the packages of layer 7 except `cli`). [Architecture](architecture.md#two-distributions) has the mapping. In a core-only install:

- `layers check` reads the source that is installed and skips the deferred imports of modules that are absent, so it stays clean.
- `layers` and `layers show` list the slots of absent packages (`recipes`, `products`, `mcp_toolsets`, `benchmarks`, `scorers`, `task_generators`) as `needs vietquant-agents` and show no components for them; `layers show SLOT` for one of them prints the install hint and exits 2; `layers doctor` reports them as skipped.
- A deferred import that points at an absent package is the feature that stops working: it fails with a message that names `vietquant-agents` and the install command (see `vietquant.distribution.needs_agents`).

## Checking and pulling out components

`vietquant layers doctor [--layer L] [--json]` imports every module of each layer, loads every component of every slot, and calls `selftest()` on those that define it (offline). It prints per layer how many modules and components are fine and lists each failure with its layer, module and the first line of the error. Layers and components that the profile switches off are reported as off. Exit code 1 when something failed.

`vietquant layers deps MODULE [--json]` lists what a module needs: its module-level and deferred VietQuant imports, the third-party packages with the extra that provides them, the layers it touches, files and lines.

`vietquant layers extract MODULE... --out DIR` copies the closure into `DIR/vietquant/` with empty package `__init__.py` files, writes `MANIFEST.json` (commit, files, sha256, requirements) and imports each module in `python -I`. To see which layer or component is slow or failing at run time, see [Diagnostics](diagnostics.md).

## Slots

A slot is a named extension point backed by one `vietquant.plugins.Registry`. A registry merges three sources: built-ins, objects registered in the running process, and entry points of installed packages. In the list, `N` stands for the name of a component.

<!-- slots:start -->
**Layer 2, data**

- `data_sources` (0 built in). A name resolves to a callable factory(params) -&gt; MarketData. Used as: lab config: "data": {"source": {"name": N, "params": {...}}}.
- `markets` (10 built in). A name resolves to a vietquant.markets.MarketRules, or a zero-argument callable returning one, whose 'id' equals the registered name. Used as: get\_market(N); lab config "market": N; vietquant markets N.
- `universe_filters` (7 built in). A name resolves to a vietquant.data.universe\_filters.Filter subclass whose 'kind' is the registered name; it is built as cls(\*\*params) from the other keys of the spec, passes its parameters to Filter.\_\_init\_\_ and implements select(symbols, env) -&gt; list\[str\]. Used as: UniverseFilterChain(data, \[{"method": N, ...params}\]); build\_filter({"method": N}).

**Layer 3, models**

- `covariance_estimators` (12 built in). A name resolves to a callable estimator(returns, \*\*options) -&gt; covariance matrix: returns\[t\]\[i\] is the return of asset i in period t (newest last), the result an N x N list of rows of floats. Used as: estimate\_covariance\_ext(returns, method=N, \*\*options); config "covariance": N of optimized\_portfolio and of a pipeline weigh step; apply\_weights(multi, ..., covariance=N).
- `day_counts` (4 built in). A name resolves to a callable day\_count(start, end) -&gt; float: the fraction of a year between two datetime.date values with start &lt;= end. Used as: year\_fraction(start, end, N); the convention argument of accrued\_interest\_dates and forward\_rate\_dates.
- `expr_operators` (51 built in). A name resolves to the result of vietquant.features.expr.custom\_op(N, fn, window=0, arity=1, version=''): fn(\*values) -&gt; float per bar when window=0, fn(window\_values) -&gt; float when rolling. Used as: N(...) inside any expression given to compile\_expr / compile\_label, e.g. "N($close)".
- `feature_processors` (9 built in). A name resolves to a vietquant.features.processors.Processor subclass that implements \_apply(table, cols) (and \_fit when stateful), get\_state() and the classmethod from\_state(state), registered under its class name. Used as: Pipeline.from\_dict(\[{"type": N, "state": {...}}\]); Pipeline.to\_dict() writes the class name as N.
- `features` (119 built in). A name resolves to a vietquant.features.panel.Feature(function, inputs, outputs): function(\*series, \*\*params) -&gt; list of float | None per bar (one list per output suffix), inputs named from open, high, low, close, volume, ret, dollar\_volume, signed\_volume. Used as: FeatureSpec(N, params) or "N:p1:p2" in compute\_features(data, \[...\]) and in any config "features" list.
- `ml_models` (33 built in). A name resolves to a callable builder(\*\*params) -&gt; model factory, where the factory is a zero-argument callable returning a fresh estimator with fit(X, y) and predict(X) (predict\_proba for a classifier). Used as: model\_factory(N, \*\*params); a member of an ensemble ("models": \[N, ...\]); ml\_signal strategy "model": N.
- `optimizers` (17 built in). A name resolves to a callable optimizer(cov, \*, mu, constraints, names, returns, \*\*options) -&gt; vietquant.portfolio.Allocation: cov is the N x N covariance (None when the caller has only scenarios), mu the expected returns or None, constraints a Constraints or None, names the asset names or None, returns the T x N return rows or None. Used as: optimize(N, cov, mu=..., constraints=..., names=..., returns=..., \*\*options); config "optimizer": N of optimized\_portfolio (a plugged-in optimizer gets the estimated covariance, the sample-mean mu, the lookback returns and the budget and bound constraints); apply\_weights(multi, weights=N).
- `quote_models` (3 built in). A name resolves to a callable (usually a class) built as cls(\*\*params) whose instances have depths(state: QuoteState) -&gt; (bid\_depth\_bps | None, ask\_depth\_bps | None): depths in bps of the fair value, None switches a side off. Used as: cross\_venue\_maker / hft CrossVenueMaker param "quote\_model": N or {"name": N, "params": {...}}; make\_quote\_model(N, \*\*params).
- `risk_measures` (15 built in). A name resolves to a callable measure(returns, \*, level, target) -&gt; float: the risk (larger is riskier) of a list of per-period portfolio returns; level is the confidence and target the threshold the caller passed (target may be None). Used as: measure\_value(N, r); portfolio\_risk(N, weights, scenarios).  A plugged-in measure is a plain function without LP form or subgradient, so risk\_gradient, euler\_contributions, mean\_risk, risk\_budgeting and the strategy config "risk\_measure" refuse it.
- `samplers` (10 built in). A name resolves to a vietquant.research.search.Sampler subclass with a class attribute name, keyword-only options in \_\_init\_\_, and ask(limit) -&gt; list of Suggestion (tell(trials) and \_reset() when it learns from scores). Used as: optimize(..., sampler=N) or sampler={"name": N, \*\*options}; vietquant optimize --sampler N.

**Layer 4, engines**

- `cost_models` (0 built in). A name resolves to a callable factory(params) -&gt; CostModel. Used as: lab config: "costs": {"model": N, "params": {...}}.
- `macro_providers` (40 built in). A name resolves to a class with an 'info' attribute of type vietquant.macro.provider.MacroProviderInfo that implements the MacroProvider protocol (search(query, \*, limit) -&gt; list\[SeriesMeta\], fetch(code, \*, start, end, vintage) -&gt; FetchResult); it is built as cls(\*\*options). Used as: get\_macro\_provider(N, \*\*options); vietquant macro fetch N:CODE; series 'N:CODE'.
- `market_makers` (1 built in). A name resolves to a callable factory(params, \*, instrument, flow) -&gt; MarketMaker. Used as: order-book config: "agent": {"type": N, "params": {...}}.
- `protections` (7 built in). A name resolves to a Protection subclass that overrides check\_global, check\_symbol or observe (each returns a Lock or None) and is built as cls(\*\*spec) from the spec without its 'method' key. Used as: node config: "protections": \[{"method": N, ...}\]; ProtectedStrategy(inner, \[...\]); build\_protection({...}).
- `providers` (24 built in). A name resolves to a class with an 'info' attribute of type vietquant.adapters.ProviderInfo that implements the DataProvider and/or Broker protocol of vietquant.adapters.base; it is built as cls(\*\*options). Used as: get\_provider(N, \*\*options); vietquant live/lake/vn-data --provider N.
- `reward_shapers` (10 built in). A name resolves to a vietquant.rl.rewards.Shaper subclass: \_\_init\_\_ takes its parameters as keywords, \_\_call\_\_(period\_return, info=None, prev\_equity=None) returns the reward as a float, reset() forgets the episode. Used as: make\_shaper(N, \*\*params); RewardWrapper(env, reward=N, \*\*params); shaped\_returns(returns, reward=N).
- `rl_agents` (47 built in). A name resolves to a vietquant.rl.agents.Agent subclass whose \_\_init\_\_(observation\_space, action\_space, \*, ...) takes its parameters as keyword-only arguments. Used as: make\_agent(N, env, \*\*params); RL lab config: "agent": {"name": N, "params": {...}}.
- `rl_environments` (15 built in). A name resolves to a vietquant.rl.Env subclass with a from\_config(config) classmethod; the first line of its docstring is the summary shown in listings. Used as: vietquant.rl.make(N, config); RL lab config: "env": {"id": N, "config": {...}}.
- `runtime_strategies` (6 built in). A name resolves to a vietquant.runtime.strategy.Strategy subclass built as cls(strategy\_id=..., instruments=..., \*\*params). Used as: node config: "strategies": \[{"name": N, "params": {...}, "instruments": \[...\]}\]; make\_strategy(N, params).
- `sizers` (8 built in). A name resolves to a Sizer subclass that implements notional(ctx, symbol, price, stop) -&gt; Decimal and is built as cls(\*\*params). Used as: sizer\_from\_spec(N) or sizer\_from\_spec({"name": N, \*\*params}).
- `slippage_models` (7 built in). A name resolves to a callable factory(params) -&gt; SlippageModel. Used as: lab config: "slippage": {"model": N, "params": {...}}.
- `strategies` (22 built in). A name resolves to a Strategy subclass. Used as: lab config: "strategy": {"name": N, "params": {...}}.
- `universe_sources` (1 built in). A name resolves to a vietquant.fund.runner.UniverseSource(name, parse, build): parse(value, path) -&gt; JSON-safe params holding an integer 'periods', build(params, seed) -&gt; GlobalUniverse, deterministic in (params, seed). Used as: fund spec: "universe": {N: {...params}}.

**Layer 6, cards**

- `mcp_toolsets` (9 built in). A name resolves to a vietquant.mcp.tools.Toolset(patterns, install): patterns is a tuple of fnmatch globs that match its tool names and no other toolset's, install(session) adds the tools with session.add\_tool(Tool(...)). Used as: `vietquant mcp --toolsets N,...` or VIETQUANT\_MCP\_TOOLSETS=N,...; ResearchSession.restrict(\[N\]).
- `products` (5 built in). A name resolves to a callable adapter(card, \*, fmt, as\_of, base\_dir, \*\*options) -&gt; str with a `formats` tuple of format names (first is the default; set it with @vietquant.products.adapters.product\_formats('md', ...)); the text must pass the compliance lint. Used as: make\_product(card, N, fmt=...); `vietquant product make CARD --as N`.
- `recipes` (76 built in). A name resolves to a vietquant.recipes.Recipe(id, category, title, question, intent, params, data) whose id is the registered name, with 'vi' and 'en' texts in title and question and an intent of vietquant.ask.intents.INTENTS. Used as: get\_recipe(N), run\_recipe(N); `vietquant recipes show|run N`; MCP recipe\_run id=N.

**Layer 7, agents**

- `benchmarks` (48 built in). A name resolves to a vietquant.evals.registry.Benchmark(spec, adapter) named by spec.id: a BenchmarkSpec and adapter(raw\_dir: Path, split: str) -&gt; Iterable\[EvalItem\] (None for an adapter-tier spec). Used as: vietquant evals list|info|export|run N; registry.get(N); fetch.load\_items(N).
- `scorers` (12 built in). A name resolves to a callable scorer(target: Target, response: str) -&gt; Score with Score.value in \[0, 1\]. Used as: Target(scorer=N, value=...) graded by score(); BenchmarkSpec(scorer=N).
- `task_generators` (75 built in). A name resolves to a vietquant.training.tasks.Generator(name, domain, difficulty, description, fn) with fn(rng: random.Random) -&gt; Draft. Used as: tasks.generate(N, seed=..., lang=...); vietquant training sample N; recipe "generators": \[N\].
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
  semicovariance             on   builtin      vietquant.portfolio.estimators:_semicovariance
```

## Plug a component in

**In a process** (a notebook, a script, a test):

```python
import statistics
from datetime import date

from vietquant import layers
from vietquant.portfolio import estimate_covariance_ext
from vietquant.rates import year_fraction


def diagonal(returns, **options):
    """Sample variances on the diagonal, zero covariances."""
    variances = [statistics.variance(column) for column in zip(*returns)]
    size = len(variances)
    return [[variances[i] if i == j else 0.0 for j in range(size)] for i in range(size)]


def act_364(start, end):
    return (end - start).days / 364.0


layers.plug("covariance_estimators", "diagonal", diagonal)
layers.plug("day_counts", "ACT/364", act_364)

returns = [[0.01, 0.02], [-0.02, 0.01], [0.03, -0.01], [0.00, 0.02]]
print(estimate_covariance_ext(returns, method="diagonal"))
print(year_fraction(date(2026, 1, 5), date(2026, 7, 6), "ACT/364"))
print(layers.slot("day_counts").names())
```

```text
[[0.0004333333333333333, 0.0], [0.0, 0.0002]]
0.5
['30/360', 'ACT/360', 'ACT/364', 'ACT/365F', 'ACT/ACT']
```

`layers.plug(slot, name, value)` is `layers.slot(slot).register(name, value)`. The slot checks the object against what the list above says a name resolves to, and refuses anything else. `layers.unplug(slot, name)` removes the registration.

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
