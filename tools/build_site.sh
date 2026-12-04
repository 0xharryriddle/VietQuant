#!/usr/bin/env bash
# Build the public website into one directory: the documentation (MkDocs), the research
# registry's static pages and the Evalbench leaderboard.  Publishing is a separate step
# (docs/deployment.md, "Docs site").
#
#   tools/build_site.sh OUT_DIR
set -euo pipefail

out="${1:?usage: tools/build_site.sh OUT_DIR}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

rm -rf "$out"
uv sync --locked --group docs --quiet
uv run --locked --no-sync mkdocs build --strict --quiet -d "$out"

uv run --locked --no-sync vietquant registry verify --registry public/registry
uv run --locked --no-sync vietquant registry site --registry public/registry --out "$out/research" --lang en
uv run --locked --no-sync vietquant registry site --registry public/registry --out "$out/research/vi" --lang vi

results=(public/evalbench/*.json)
uv run --locked --no-sync vietquant evalbench leaderboard "${results[@]}" \
  --html "$out/leaderboard/index.html" --json "$out/leaderboard/leaderboard.json"
uv run --locked --no-sync vietquant evalbench leaderboard "${results[@]}" --lang vi \
  --html "$out/leaderboard/vi.html"

touch "$out/.nojekyll"
printf 'site built in %s\n' "$out"
