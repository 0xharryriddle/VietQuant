# Notes for coding agents

Follow [CONTRIBUTING.md](CONTRIBUTING.md). In addition:

- Read `docs/architecture.md` before changing module boundaries. The runtime stays stdlib-only; optional dependencies sit behind extras and lazy imports.
- The one source tree ships as two distributions, `vietquant` (the quant core) and `vietquant-agents` (cards, agents, media, products, MCP, training, evals; `packages/vietquant-agents`). Read "Two distributions" in `docs/architecture.md` before adding a package: a core module reaches an agents module only through a deferred import under `needs_agents` (`vietquant.distribution`), and a new agents package goes into the three lists that `tests/test_distribution.py` keeps equal.
- `import vietquant` must stay light. Top-level names resolve lazily from `_EXPORTS` in `src/vietquant/__init__.py`.
- Read `docs/design.md` before changing the app or the dashboards. Use its tokens and run its audit checklist on every page you touch, in both themes.
- Run `./verify.sh` before you report a change as verified, and quote its real output. Never claim a capability, benchmark or compatibility you did not run.
- Simulation and paper results are not live execution. In-process plugins are not a sandbox.
- Keep secrets, personal data and licensed data out of code, tests, logs and docs. Fixtures are synthetic.
- CI and the docs site run on GitHub Actions (`.github/workflows/`). Do not enable `release.yml` (`.github/workflows-disabled/`), add workflows, publish releases or push without the owner's request.
- Public docs are written in English, and `README.vi.md` mirrors `README.md` in Vietnamese. Messages to the owner are in Vietnamese.
