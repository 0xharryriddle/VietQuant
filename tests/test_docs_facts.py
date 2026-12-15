"""Numbers the docs state (tool, recipe, card, skill, benchmark counts) equal what the code says.

Each fact is computed from the code or the data files; every place that states it must match, and
must still be found, so a reworded sentence fails here instead of silently going unchecked.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORDS = {
    word: number
    for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
WORDS.update({"thirty": 30, "forty": 40, "fifty": 50})
NUMBER = r"(\d[\d,]*|" + "|".join(WORDS) + ")"


def _as_int(text: str) -> int:
    return WORDS[text.lower()] if text.lower() in WORDS else int(text.replace(",", ""))


def _mcp_tool_count(tmp_path: Path) -> int:
    import argparse

    from vietquant.mcp._args import add_arguments  # the CLI's own defaults
    from vietquant.mcp.server import run

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--study", "facts", "--db", str(tmp_path / "facts.db")])
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    out = io.BytesIO()
    assert run(args, io.BytesIO(request.encode()), out) == 0
    reply = json.loads(out.getvalue().splitlines()[0])["result"]
    assert "nextCursor" not in reply, "tools/list is paged; count every page"
    return len(reply["tools"])


def _recipe_count(tmp_path: Path) -> int:
    from vietquant import recipes

    return len(recipes.list_recipes())


def _registry_cards(tmp_path: Path) -> int:
    index = json.loads((ROOT / "public/registry/index.json").read_text(encoding="utf-8"))
    on_disk = len(list((ROOT / "public/registry/cards").glob("*.json")))
    assert len(index["cards"]) == on_disk
    return on_disk


def _evalbench_items(tmp_path: Path) -> int:
    from vietquant.evalbench import tasks

    return tasks.build("v1").counts()["items"]


def _data_sources(tmp_path: Path) -> int:
    from vietquant.data.catalog import build_catalog

    return len(build_catalog())


def _tutorials(tmp_path: Path) -> int:
    return len(list((ROOT / "docs/tutorials").glob("[0-9][0-9]-*.md")))


def _rl_environments(tmp_path: Path) -> int:
    from vietquant.rl.registry import list_envs

    return len(list_envs())


def _rl_agents(tmp_path: Path) -> int:
    """The whole catalogue, including the ``sb3:*`` and ``torch:*`` names that need the ``drl``
    extra; ``agent_names()`` lists only the ones usable in the current environment."""
    from vietquant.rl.agents import agents

    return len(agents.names())


def _traps(tmp_path: Path) -> int:
    from vietquant.trapbench.traps import TRAPS

    return len(TRAPS)


def _lessons(tmp_path: Path) -> int:
    from vietquant.learn.course import list_lessons

    return len(list_lessons("en"))


def _benchmarks(tmp_path: Path) -> int:
    from vietquant.evals import registry

    return len(registry.BENCHMARKS)


# fact -> (how to compute it, [(file, regex with the number as group 1)])
FACTS: dict[str, tuple[Callable[[Path], int], list[tuple[str, str]]]] = {
    "MCP tools": (
        _mcp_tool_count,
        [
            ("docs/index.md", rf"MCP server with {NUMBER} tools"),
            ("docs/index.md", rf"\| MCP tools \| {NUMBER} \|"),
            ("docs/mcp.md", rf"tools/list\s+-> {NUMBER} tools"),
            ("docs/llms.txt", rf"{NUMBER} tools including"),
            ("README.md", rf"MCP server for AI agents \({NUMBER} tools"),
            ("README.vi.md", rf"MCP server cho AI agent \({NUMBER} công cụ"),
        ],
    ),
    "recipes": (
        _recipe_count,
        [
            ("docs/index.md", rf"# {NUMBER} classic questions"),
            ("docs/index.md", rf"{NUMBER} classic questions as data"),
            ("docs/index.md", rf"\| Recipes \| {NUMBER} \|"),
            ("docs/architecture.md", rf"\| `recipes` \| {NUMBER} classic"),
            ("README.md", rf"# {NUMBER} ready-made research questions"),
            ("README.vi.md", rf"# {NUMBER} câu hỏi nghiên cứu"),
        ],
    ),
    "registry cards": (
        _registry_cards,
        [
            ("docs/index.md", rf"\| Cards in the public registry \| {NUMBER} \|"),
            ("docs/index.md", rf"Research registry</a>: {NUMBER} sealed"),
            ("docs/registry.md", rf"\({NUMBER} cards:"),
        ],
    ),
    "Evalbench items": (
        _evalbench_items,
        [
            ("docs/index.md", rf"\| Evalbench v1 items \| {NUMBER} \|"),
            ("docs/evalbench.md", rf"`v1` has {NUMBER} items"),
        ],
    ),
    "data sources": (
        _data_sources,
        [("docs/index.md", rf"\| Data sources in the catalog \| {NUMBER} \|")],
    ),
    "tutorials": (
        _tutorials,
        [
            ("docs/index.md", rf"\| Tutorials \| {NUMBER} \|"),
            ("docs/index.md", rf"{NUMBER} tutorials that run"),
        ],
    ),
    "RL environments": (
        _rl_environments,
        [
            ("docs/index.md", rf"reinforcement learning with {NUMBER} environments"),
            ("docs/rl.md", rf"It has {NUMBER} environments"),
            ("docs/README.md", rf"\| {NUMBER} environments \("),
        ],
    ),
    "RL agents": (
        _rl_agents,
        [
            ("docs/rl.md", rf"{NUMBER} agents from tabular learners"),
            ("docs/README.md", rf"\), {NUMBER} agents, reward shaping"),
            ("docs/python-api.md", rf"`agent_names\(\)`: {NUMBER} agents"),
            ("docs/layers.md", rf"`rl_agents` \({NUMBER} built in\)"),
        ],
    ),
    "traps": (
        _traps,
        [
            ("docs/index.md", rf"Trap Bench of {NUMBER} known"),
            ("README.md", rf"runs {NUMBER} research and execution traps"),
            ("README.md", rf"builds {NUMBER} seeded synthetic worlds"),
            ("docs/architecture.md", rf"synthetic worlds for {NUMBER} research traps"),
        ],
    ),
    "lessons": (
        _lessons,
        [
            ("docs/index.md", rf"An {NUMBER}-lesson course"),
            ("docs/learn.md", rf"an {NUMBER}-lesson course"),
            ("docs/architecture.md", rf"An {NUMBER}-lesson course"),
        ],
    ),
    "benchmarks": (
        _benchmarks,
        [
            ("docs/index.md", rf"\| Post-training and evals \| {NUMBER} public"),
            ("docs/evals.md", rf"{NUMBER} benchmarks, in three tiers"),
        ],
    ),
}


def _skill_rows() -> int:
    text = (ROOT / "docs/agent-skills.md").read_text(encoding="utf-8")
    table = text.split("## The skills", 1)[1].split("```", 1)[0]
    return len(re.findall(r"^\| `vietquant-[a-z-]+` \|", table, re.M))


def _in_fresh_interpreter(compute: Callable[[Path], int], tmp_path: Path) -> int:
    """Run a counter in a new interpreter: a test that ran earlier in this worker may have
    registered plugins (providers, tools, environments) that a shared process would count."""
    code = (
        "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "import test_docs_facts as facts; print(getattr(facts, sys.argv[2])(Path(sys.argv[3])))"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), *sys.path])}
    done = subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "tests"), compute.__name__, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return int(done.stdout.split()[-1])


@pytest.mark.parametrize("fact", list(FACTS))
def test_stated_numbers_match_the_code(fact: str, tmp_path: Path) -> None:
    compute, places = FACTS[fact]
    actual = _in_fresh_interpreter(compute, tmp_path)
    problems = []
    for name, pattern in places:
        text = (ROOT / name).read_text(encoding="utf-8")
        found = [_as_int(m.group(1)) for m in re.finditer(pattern, text, re.I)]
        if not found:
            problems.append(f"{name}: no statement matches /{pattern}/ (reworded? update the test)")
        problems += [f"{name}: says {n}, the code says {actual}" for n in found if n != actual]
    assert not problems, f"{fact}:\n" + "\n".join(problems)


def test_agent_skill_table_lists_every_shipped_skill(tmp_path: Path) -> None:
    from vietquant.agents import library

    names = sorted(p.name for p in (ROOT / "src/vietquant/agents/skills").iterdir() if p.is_dir())
    assert _skill_rows() == len(names)
    text = (ROOT / "docs/agent-skills.md").read_text(encoding="utf-8")
    for name in names:
        assert f"| `{name}` |" in text
    assert sorted(library.skill_names()) == names


def _importers(target: str) -> set[str]:
    """Top-level packages (and modules) of ``vietquant`` that import ``vietquant.<target>``."""
    import ast

    root = ROOT / "src" / "vietquant"
    found = set()
    for path in root.rglob("*.py"):
        package = path.relative_to(root).parts[0].removesuffix(".py")
        if package == target:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            if any(
                n == f"vietquant.{target}" or n.startswith(f"vietquant.{target}.") for n in names
            ):
                found.add(package)
    return found


@pytest.mark.parametrize("package", ["studio", "training"])
def test_architecture_names_exactly_the_importers_of_a_top_layer_package(package: str) -> None:
    text = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith(f"| `{package}` |"))
    match = re.search(r"It is imported by (.+?)(?:, mostly|\. \|)", row)
    assert match, f"the `{package}` row no longer says who imports it"
    stated = set(re.findall(r"`(\w+)`", match.group(1)))
    assert stated == _importers(package)
