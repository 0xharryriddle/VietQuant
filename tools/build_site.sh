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

base="https://0xharryriddle.github.io/VietQuant"

rm -rf "$out"
uv sync --locked --group docs --quiet
uv run --locked --no-sync mkdocs build --strict --quiet -d "$out"

# Diagrams: Material fetches mermaid from unpkg at view time unless the page already defines it.
# Ship one pinned, integrity-checked copy instead (mkdocs.yml lists it in extra_javascript).
uv run --locked --no-sync python - "$out/assets/javascripts/mermaid.min.js" <<'PY'
import base64
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

VERSION = "11.17.2"
INTEGRITY = "sha512-V6K3C8EBdEsPFZXSKMJe6ppQOENxuHARr9GvHX4hh47lAbhMRD9qf4oEK7LoaRQxULMa80/qt5gHO73aCleBBg=="
url = f"https://registry.npmjs.org/mermaid/-/mermaid-{VERSION}.tgz"
with urllib.request.urlopen(url, timeout=60) as response:
    blob = response.read()
digest = "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode()
if digest != INTEGRITY:
    sys.exit(f"mermaid {VERSION}: integrity mismatch ({digest})")
with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
    script = tar.extractfile("package/dist/mermaid.min.js").read()
target = Path(sys.argv[1])
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(script)
PY

uv run --locked --no-sync vietquant registry verify --registry public/registry
uv run --locked --no-sync vietquant registry site --registry public/registry --out "$out/research" --lang en \
  --base-url "$base/research/" --leaderboard-url ../leaderboard/
uv run --locked --no-sync vietquant registry site --registry public/registry --out "$out/research/vi" --lang vi \
  --base-url "$base/research/" --leaderboard-url ../../leaderboard/vi.html

results=(public/evalbench/*.json)
uv run --locked --no-sync vietquant evalbench leaderboard "${results[@]}" \
  --html "$out/leaderboard/index.html" --json "$out/leaderboard/leaderboard.json" \
  --base-url "$base/leaderboard/" --registry-url ../research/
uv run --locked --no-sync vietquant evalbench leaderboard "${results[@]}" --lang vi \
  --html "$out/leaderboard/vi.html" --base-url "$base/leaderboard/" --registry-url ../research/vi/

# MkDocs lists only its own pages; add the generated registry and leaderboard pages.
uv run --locked --no-sync python - "$out" "$base" <<'PY'
import gzip
import sys
from pathlib import Path
from xml.sax.saxutils import escape

out, base = Path(sys.argv[1]), sys.argv[2]
files = [*sorted((out / "research").rglob("*.html")), *sorted((out / "leaderboard").glob("*.html"))]
urls = [f"{base}/{f.relative_to(out).as_posix().removesuffix('index.html')}" for f in files]
sitemap = out / "sitemap.xml"
text = sitemap.read_text(encoding="utf-8")
entries = "".join(f"<url><loc>{escape(u)}</loc></url>" for u in urls)
sitemap.write_text(text.replace("</urlset>", entries + "</urlset>"), encoding="utf-8")
(out / "sitemap.xml.gz").write_bytes(gzip.compress(sitemap.read_bytes(), mtime=0))
PY

touch "$out/.nojekyll"
printf 'site built in %s\n' "$out"
