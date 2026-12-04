"""docs/evals.md embeds the benchmark catalog; it must match the registry."""

from __future__ import annotations

from pathlib import Path

from vietquant.evals import registry

DOC = Path(__file__).resolve().parents[1] / "docs" / "evals.md"


def test_catalog_in_docs_matches_the_registry() -> None:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("<!-- catalog:start -->\n") + len("<!-- catalog:start -->\n")
    block = text[start : text.index("<!-- catalog:end -->")].strip()
    assert block == registry.catalog_markdown().strip(), (
        "docs/evals.md catalog is stale; regenerate it from registry.catalog_markdown()"
    )


def test_counts_stated_in_docs_match_the_registry() -> None:
    specs = list(registry.BENCHMARKS.values())
    text = DOC.read_text(encoding="utf-8")
    assert f"{len(specs)} benchmarks, in three tiers" in text
    for tier in ("core", "extended", "adapter"):
        count = sum(s.tier == tier for s in specs)
        assert f"| `{tier}` | {count} |" in text
