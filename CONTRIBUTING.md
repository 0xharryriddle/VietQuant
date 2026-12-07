# Contributing to VietQuant

Thanks for helping. This guide covers setup, the checks a change must pass, and what a good pull request contains. By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setup

Requirements: Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Optional: Node.js (for `node --check` on the dashboard and app scripts), and R ≥ 4.1 with pandoc (for the R package).

```bash
git clone https://github.com/0xharryriddle/VietQuant.git
cd VietQuant
uv sync --locked --group dev --extra all  # editable install + pytest, ruff, data and rl extras
uv run vietquant --version
```

## Project layout

```text
src/vietquant/       the package (stdlib-only at runtime; see docs/architecture.md)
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
uv run ruff check src tests tools examples
uv run ruff format --check src tests tools examples
uv run pytest -q
```

The full gate builds the wheel and sdist, checks their contents against an allowlist, installs the wheel into a clean virtualenv without network access, and runs end-to-end smokes against it:

```bash
./verify.sh                                     # default gate; uninstalls the optional extras
VIETQUANT_VERIFY_RL=1 ./verify.sh               # also runs the gymnasium suites
VIETQUANT_VERIFY_DATA=1 ./verify.sh             # also runs the pandas/polars/Arrow/DuckDB smokes and notebooks
VIETQUANT_VERIFY_DATA=1 VIETQUANT_VERIFY_R=1 ./verify.sh   # also builds and checks the R package
```

`./verify.sh` must pass before a change is merged. GitHub Actions (`.github/workflows/ci.yml`) runs lint, the test suite with every extra, and the default gate on Linux and macOS for Python 3.11 to 3.13 on every pull request and every push to `main`; it does not replace a local run. CI runs the tests on all cores of the runner (`PYTEST_ADDOPTS="-n auto --dist loadfile"`, pytest-xdist; a test file stays on one worker, except the files named in `tests/conftest.py`), and the same variable speeds up a local `./verify.sh`. Hosted runners are slower than a laptop, so CI sets `VIETQUANT_TEST_TIME_SCALE=6`, which multiplies the few wall-clock budgets in the tests.

## Rules for code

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
