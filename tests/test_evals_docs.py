"""docs/evals.md embeds the benchmark catalog; it must match the registry.  The commands shown
in the evals and post-training guides must be accepted by the real argument parser."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from vietquant.cli.main import build_parser
from vietquant.evals import registry

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "evals.md"
GUIDES = ("docs/evals.md", "docs/post-training.md", "README.md", "README.vi.md")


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


def _documented_commands() -> list[tuple[str, list[str]]]:
    found = []
    for name in GUIDES:
        text = (ROOT / name).read_text(encoding="utf-8")
        for block in re.findall(r"```(?:bash|sh|console)\n(.*?)```", text, re.S):
            for line in block.replace("\\\n", " ").splitlines():
                match = re.search(r"\bvietquant (evals|training) ", line)
                if match is None:
                    continue
                argv = shlex.split(line[match.start() :], comments=True)[1:]
                for stop in ("|", ">", "&&", ";", "2>&1"):
                    if stop in argv:
                        argv = argv[: argv.index(stop)]
                found.append((name, argv))
    return found


def test_documented_commands_parse(capsys) -> None:
    commands = _documented_commands()
    assert len(commands) >= 25  # the extraction itself still finds the guides' commands
    parser = build_parser()
    for name, argv in commands:
        try:
            parser.parse_args(argv)
        except SystemExit:
            reason = capsys.readouterr().err.strip().splitlines()[-1]
            pytest.fail(f"{name}: `vietquant {' '.join(argv)}`: {reason}")
