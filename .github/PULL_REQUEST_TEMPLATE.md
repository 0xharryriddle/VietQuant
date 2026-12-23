## What and why

<!-- One concern per pull request. Link the issue if there is one. -->

## Checks

- [ ] `uv run ruff check src tests tools examples packages` and `uv run ruff format --check src tests tools examples packages` pass
- [ ] `uv run pytest -q` passes
- [ ] `./verify.sh` passes (paste the final summary line)
- [ ] Tests cover the accepted and the rejected input
- [ ] Docs and the `CHANGELOG.md` `Unreleased` entry are updated for user-visible changes
- [ ] No real market data, credentials or personal data were added
