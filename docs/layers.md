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
<!-- stack:end -->

```bash
vietquant layers                 # layers, packages, slots and component counts
vietquant layers show engines    # one layer
vietquant layers check           # the import rules
```

```text
LAYERS_CHECK_OUTPUT
```

Two kinds of upward import exist, and both are recorded in `vietquant.layers`:

- **Bridge modules.** A module can live in a lower package and belong to a higher layer. `vietquant.ml.strategy` is a backtest strategy, so it belongs to `engines` although `ml` is a `models` package. The package does not import its bridge modules when you import it: `import vietquant.ml` does not load the backtest engine, and `vietquant.ml.MLSignalStrategy` loads it on first use.
- **Deferred imports.** A function can import a higher layer when it runs. `vietquant.runtime.node` imports `vietquant.lake` only when a node records to the lake. Every such import is listed in `layers.DEFERRED`; it is a feature that stops when the higher layer is off.

The check fails when an import is in neither list, and when a listed import no longer exists. It reads `import` statements and literal `import_module("vietquant....")` calls. A module name built at run time is not visible to it.

## Slots

A slot is a named extension point backed by one `vietquant.plugins.Registry`. A registry merges three sources: built-ins, objects registered in the running process, and entry points of installed packages.

<!-- slots:start -->
<!-- slots:end -->

```bash
vietquant layers show covariance_estimators
```

```text
SLOT_SHOW_OUTPUT
```

## Plug a component in

**In a process** (a notebook, a script, a test):

```python
PLUG_EXAMPLE
```

```text
PLUG_OUTPUT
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
SWITCH_EXAMPLE
```

```text
SWITCH_OUTPUT
```

A component that is off is refused wherever its name is accepted: configs, function arguments, command-line options and agent tools. Built-ins and plugins are switched the same way.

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
PROFILE_OUTPUT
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
TOP_OUTPUT
```

Use this to run a process that must not carry the upper layers, for example a pricing or risk service without the agent, training and publishing code. For every layer the test suite imports all modules at or below it with the layers above switched off, so "the lower layers keep working" is checked, not assumed.

What is tested is importing. A function with a deferred import of a layer that is off raises `LayerOffError` when it is called; `layers.DEFERRED` lists those functions' modules.

The `vietquant` command stays importable under a profile, and a command that needs a layer that is off exits with an error that names the layer. The command line itself needs the layers up to `runs`; below that, use the Python API.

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
