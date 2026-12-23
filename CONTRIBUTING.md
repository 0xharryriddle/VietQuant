# Contributing to VietQuant

Thanks for helping. This guide covers setup, the checks a change must pass, and what a good pull request contains. By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setup

Requirements: Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Optional: Node.js (for `node --check` on the dashboard and app scripts), and R ≥ 4.1 with pandoc (for the R package).

```bash
git clone https://github.com/0xharryriddle/VietQuant.git
cd VietQuant
uv sync --locked --group dev --group studio --extra all  # editable install + pytest, ruff, the extras
uv run vietquant --version
```

## Project layout

```text
src/vietquant/       the package (stdlib-only at runtime; see docs/architecture.md)
packages/vietquant-agents/  the second distribution: pyproject, README and the build hook that takes
                     its packages and CLI modules from src/vietquant/ (one tree, two wheels)
r/vietquant/         the R package (reticulate bindings)
tests/               pytest suites, one file per module or workflow
examples/            synthetic configs and data, notebooks, and two installable example packages
tools/               build, artifact and wheel smoke checks used by verify.sh
docs/                user and developer documentation
verify.sh            the full local gate
```

## Checks

Run these before you open a pull request:

```bash
uv run ruff check src tests tools examples packages
uv run ruff format --check src tests tools examples packages
uv run pytest -q
```

The type check compares [pyright](https://github.com/microsoft/pyright) (basic mode, configured in `[tool.pyright]`; the version is pinned in `tools/check_types.py`) with the known errors in `tools/types_baseline.json`. It needs `uvx` (shipped with uv) or `npx`, and takes about 30 s:

```bash
uv run python tools/check_types.py             # fails on a new error, lists the ones that are fixed
uv run python tools/check_types.py --update    # rewrite the baseline after you fixed errors
```

The baseline is keyed on file, rule and message with a count, not on line numbers, so moving code does not change it. A new error, or a count above the baseline, fails; fix it rather than update the baseline. After you fix errors, run `--update` and commit the smaller `tools/types_baseline.json`. Warnings and unresolved imports of optional third-party libraries are not tracked, and pyright runs against an empty environment so the result does not depend on the extras you installed. To raise the pyright version, change `PYRIGHT_VERSION` in the script and run `--update`.

While you iterate, leave out the slow tier: the tests that take more than about 5 s are marked `slow` (the list is in `tests/conftest.py`). The tests that need the optional Rust core (`vietquant_core`) are marked `native`; they skip themselves when it is not built, and `-m "not native"` leaves them out of the collection altogether.

```bash
uv run pytest -q -m "not slow and not native" -n 4 --dist loadfile    # inner loop
uv run pytest -q -m slow                               # only the slow tier
uv run pytest -q -m native                             # only the Rust-core tests
VIETQUANT_TEST_SHUFFLE=7 uv run pytest -q              # shuffle the tests within each file
VIETQUANT_TEST_SHARD=1/2 uv run pytest -q              # the first of two parts of the suite
```

`VIETQUANT_TEST_SHARD=i/n` runs the i-th of n parts of the selected tests (CI splits the macOS run in two). A test file is never split, so `--dist loadfile` and the test order inside a file hold; the parts are disjoint and together cover the whole selection. Unset or empty runs everything; a value that is not `i/n` with `1 <= i <= n` is a usage error.

The full gate builds both distributions (`vietquant`, the quant core, and `vietquant-agents`; see [Distributions](docs/deployment.md#distributions)), checks their wheels and sdists, installs the core wheel alone into a clean virtualenv without network access and runs end-to-end smokes against it (including the hint that an agents command prints without `vietquant-agents`), then installs both wheels into a second virtualenv and smoke-tests the agents commands. Both virtualenvs must pass `uv pip check` before the smokes run:

```bash
./verify.sh                                     # default gate; uninstalls the optional extras
VIETQUANT_VERIFY_RL=1 ./verify.sh               # also runs the gymnasium suites
VIETQUANT_VERIFY_DATA=1 ./verify.sh             # also runs the pandas/polars/Arrow/DuckDB smokes and notebooks
VIETQUANT_VERIFY_DATA=1 VIETQUANT_VERIFY_R=1 ./verify.sh   # also builds and checks the R package
VIETQUANT_VERIFY_NATIVE=1 ./verify.sh           # also tests, lints and builds the Rust core
VIETQUANT_VERIFY_EXTRAS=1 ./verify.sh           # install every optional extra for the test stage
```

Stage switches (`0` or `1`) and smoke parallelism:

| Variable | Effect |
|---|---|
| `VIETQUANT_VERIFY_SKIP_LINT=1` | skip the two `ruff` commands |
| `VIETQUANT_VERIFY_SKIP_TESTS=1` | skip the test stage; still build, check, install and smoke |
| `VIETQUANT_VERIFY_STOP_AFTER_TESTS=1` | stop with exit 0 once the test stage passed |
| `VIETQUANT_VERIFY_SMOKE_JOBS=N` | run the independent smoke scripts N at a time (default 3), each in its own directory with its own log; a failing script prints its log |

Unless `PYTEST_ADDOPTS` is set, `./verify.sh` runs the tests on half the cores when pytest-xdist is installed (nothing on a machine with fewer than four cores); set `PYTEST_ADDOPTS="-p no:xdist"` for a serial run. The test stage runs under `nice -n 10` where `nice` exists, so the rest of the machine stays responsive.

The artifact check (`tools/check_artifacts.py`) needs no list of files: it derives the expected contents of both wheels and both sdists from `git ls-files` (tracked files, plus untracked files that are not ignored) filtered by `[tool.hatch.build]` in `pyproject.toml` and by the package list of the build hook in `packages/vietquant-agents/pyproject.toml`, and compares them with the archives exactly. It also requires that the two wheels share no file and together hold every file of `src/vietquant`. A new module, test or example needs no edit there; a **new top-level package** or command module must be placed in a distribution: add it to the core's `exclude` rules and to the hook's lists in the agents `pyproject.toml` and `vietquant.distribution` if it belongs to the agents stack, otherwise leave it alone (`tests/test_distribution.py` fails when the three lists disagree). It also refuses non-regular members, duplicates, a second root, secret-looking or cache names (`.env`, `*.db`, `*.key`, `__pycache__`) and members over 2 MB.

`./verify.sh` must pass before a change is merged. GitHub Actions (`.github/workflows/ci.yml`) is not a substitute for a local run. On every pull request it runs:

- `lint`: `ruff check`, `ruff format --check` and the pyright baseline check (`tools/check_types.py`), once;
- `docs`: `mkdocs build --strict`, `vietquant registry verify --registry public/registry` and the Evalbench leaderboard build from `public/evalbench`;
- `verify` on seven cells, which cover six platforms (Ubuntu and macOS, Python 3.11 to 3.13; macOS 3.13 is split into two shards): each platform builds and checks both distributions once, installs the core wheel alone and then both wheels, and runs the smokes; the full test suite runs on Ubuntu 3.11 (with every optional extra), Ubuntu 3.13 and macOS 3.13.

Pushes to `main` and the weekly schedule add the Rust core with the `[rl]` and `[data]` wheel smokes and notebooks (`extended`) and the R package (`r-package`). The weekly run also runs the suite with each file's tests shuffled (`shuffle`; the seed is in the log header). CI runs the tests on all cores of the runner (`PYTEST_ADDOPTS="-n auto --dist loadfile"`; a test file stays on one worker, except the files named in `tests/conftest.py`). Hosted runners are slower than a laptop, so CI sets `VIETQUANT_TEST_TIME_SCALE=6`, which multiplies the few wall-clock budgets in the tests.

## Rules for code

- **The core never needs the agents stack.** A module outside the packages of `vietquant-agents` (`vietquant.distribution.AGENTS_PACKAGES`) must not import one at module level. Where a core feature really needs one (a `--card` option), import it inside the function under `with needs_agents("--card"):`, so a core-only install prints one line naming the distribution instead of a traceback; `tests/test_distribution.py` fails on an unguarded import.
- **Runtime stays dependency-free.** Only the standard library may be imported by `vietquant` at runtime. Optional dependencies live behind extras (`[data]`, `[rl]`) and are imported lazily, through `vietquant.tables.require` for the data libraries.
- **Public API.** Names in `vietquant.__all__` are the public surface. Adding, renaming or removing one is a user-visible change, so record it in `CHANGELOG.md`.
- **Determinism.** Simulations take explicit seeds, and equal inputs must produce equal outputs.
- **No silent fallbacks.** Invalid input raises a clear error (`LabConfigError` for configs). Never substitute defaults the caller did not ask for.
- **Honest outputs.** Results are simulations. Do not add wording that suggests tradable performance, venue accuracy or live execution.
- **Front-end.** Dashboards and the app use vanilla JS/CSS with no frameworks, CDNs or network calls at view time. Check scripts with `node --check`. Visual and interaction changes follow [docs/design.md](docs/design.md): use its tokens, check both themes and audit the page against its checklist.

## Tests

- Every behavior change comes with a test that fails without it. Cover both the accepted and the rejected input.
- Tests must be deterministic and isolated: no network, no wall-clock dependence, temporary directories only.
- Fixtures are synthetic. Never commit real market data, credentials or personal data.

## Documentation

- Public docs are written in English. `README.vi.md` mirrors `README.md` in Vietnamese; update both together.
- Guides live in `docs/`, step-by-step lessons in `docs/tutorials/`. Every command and code block in a tutorial must run as written, and any output shown must be real.
- The [visual tour](README.md#visual-tour) images in `docs/assets/gallery/` are panels exported from the dashboards that the README quick-start commands produce. Re-export the affected panels when a dashboard changes.
- Never claim a capability, benchmark or compatibility you did not run.

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat(lab): …`, `fix(book): …`, `docs: …`, `test: …`, `refactor: …`.
- Keep each pull request to one concern. Describe what changed and why, and paste the check output.
- Update the relevant docs and add an entry under `Unreleased` in `CHANGELOG.md` for user-visible changes.

## Extending without forking

New strategies, data sources, cost and slippage models, and market makers can ship as separate packages through entry points. See [docs/plugins.md](docs/plugins.md). Prefer a plugin when a feature is specific to one market, vendor or workflow.

## License

Contributions are licensed under the [Apache License 2.0](LICENSE), the project's license (section 5 of the license).
