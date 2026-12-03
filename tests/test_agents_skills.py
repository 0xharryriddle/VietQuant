"""Agent skills: format, commands that parse, MCP names, the generated rule table, the installer."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import re
import shlex
import tomllib
from decimal import Decimal
from importlib import resources
from pathlib import Path

import pytest

from vietquant.agents import install as installer
from vietquant.agents import library
from vietquant.agents.library import AgentSkillError, Skill, parse_front_matter, validate
from vietquant.cli.agent import add_agent_parser, run_agent_command
from vietquant.markets import get_market

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "vietquant-research",
    "vietquant-data",
    "vietquant-video",
    "vietquant-training-data",
    "vietquant-cards",
    "vietquant-vn-market",
}
#: Commands owned by sibling work that may not be registered in the parser yet.
PENDING = {"ask", "recipes", "card", "news"}


def scratch_parser(command: str) -> argparse.ArgumentParser | None:
    """A parser holding one command from its CLI module, for commands the shared parser does
    not register yet (the integrator wires them); None when the module is not written yet."""
    module_name = {"recipes": "ask", "quickstart": "ask", "research-auto": "ask"}.get(
        command, command
    )
    try:
        module = importlib.import_module(f"vietquant.cli.{module_name}")
    except ImportError:
        return None
    add = getattr(module, f"add_{module_name}_parser", None) or getattr(
        module, f"add_{module_name}_parsers", None
    )
    if add is None:
        return None
    parser = argparse.ArgumentParser(prog="vietquant")
    add(parser.add_subparsers(dest="command", required=True))
    return parser


# ------------------------------------------------------------------ format


def test_the_six_skills_exist_and_are_valid() -> None:
    skills = library.list_skills()
    assert {s.name for s in skills} == EXPECTED
    assert library.skill_names() == tuple(sorted(EXPECTED))
    for skill in skills:
        assert validate(skill, skill.name) == [], skill.name


def test_front_matter_of_the_packaged_files_follows_the_specification() -> None:
    base = resources.files("vietquant.agents").joinpath("skills")
    for folder in base.iterdir():
        if not folder.is_dir():
            continue
        text = folder.joinpath("SKILL.md").read_text(encoding="utf-8")
        assert text.startswith("---\n")
        head = text.split("\n---\n", 1)[0].splitlines()[1:]
        meta = dict(line.split(": ", 1) for line in head)
        assert meta["name"] == folder.name
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"]) and len(meta["name"]) <= 64
        assert 40 <= len(meta["description"]) <= 1024
        assert len(meta.get("compatibility", "")) <= 500
        assert set(meta) <= {"name", "description", "license", "compatibility"}
        assert text.count("\n") < 500
        # the description says what it does and when to use it
        assert "Use when" in meta["description"] or "Use it" in meta["description"]


@pytest.mark.parametrize(
    ("front", "fragment"),
    [
        ("name: Bad-Name\ndescription: x y", "lowercase"),
        ("name: bad--name\ndescription: x y", "lowercase"),
        ("name: -bad\ndescription: x y", "lowercase"),
        ("name: " + "a" * 65 + "\ndescription: x y", "longer than 64"),
        ("name: other\ndescription: x y", "must equal its folder"),
        ("name: folder", "description is required"),
        ("name: folder\ndescription: " + "d" * 1025, "longer than 1024"),
        ("name: folder\ndescription: ok\ncompatibility: " + "c" * 501, "longer than 500"),
        ("name: folder\ndescription: ok\ncolor: blue", "unknown front-matter key"),
    ],
)
def test_validation_rejects_malformed_skills(front: str, fragment: str) -> None:
    meta, body = parse_front_matter(f"---\n{front}\n---\nBody\n")
    skill = Skill(meta.get("name", ""), meta.get("description", ""), meta, body, {})
    assert any(fragment in problem for problem in validate(skill, "folder"))


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("no front matter", "must start with"),
        ("---\nname: a\ndescription: b\n", "not closed"),
        ("---\nname: a\ndescription: use it: now\n---\nx", "ambiguous YAML"),
        ("---\nname: a\ndescription: a # b\n---\nx", "ambiguous YAML"),
        ("---\nname: a\nname: b\n---\nx", "duplicate key"),
        ("---\nname a\n---\nx", "expected 'key: value'"),
        ('---\nname: a\ndescription: "broken\n---\nx', "invalid quoted value"),
    ],
)
def test_front_matter_reader_is_strict(text: str, fragment: str) -> None:
    with pytest.raises(AgentSkillError, match=fragment):
        parse_front_matter(text)


def test_quoted_values_may_hold_colons() -> None:
    meta, body = parse_front_matter('---\nname: a\ndescription: "use it: now # ok"\n---\n\nBody\n')
    assert meta["description"] == "use it: now # ok" and body == "Body\n"


def test_empty_body_and_unknown_skill_are_reported() -> None:
    skill = Skill("a", "d d", {"name": "a", "description": "d d"}, "  \n", {})
    assert "instructions are empty" in validate(skill, "a")
    with pytest.raises(AgentSkillError, match="unknown skill 'nope'; choose from vietquant-cards"):
        library.get_skill("nope")


def test_every_reference_link_resolves_inside_the_skill() -> None:
    for skill in library.list_skills():
        for match in re.finditer(r"\]\((references/[^)]+)\)", skill.body):
            assert match.group(1) in skill.files, (skill.name, match.group(1))
        for path in skill.references:
            assert path.startswith("references/") and path.endswith(".md")


# ------------------------------------------------------------------ commands parse


def fenced_commands(text: str) -> list[list[str]]:
    """Shell commands that start with ``vietquant`` in fenced bash blocks, as argv lists."""
    out: list[list[str]] = []
    for block in re.finditer(r"```(bash|sh|shell|console)?\n(.*?)```", text, re.S):
        if block.group(1) is None:
            continue
        lines, pending = [], ""
        for raw in block.group(2).splitlines():
            line = raw.strip()
            if pending or line.startswith("vietquant "):
                joined = pending + line
                if joined.endswith("\\"):
                    pending = joined[:-1] + " "
                    continue
                pending = ""
                lines.append(joined)
        for line in lines:
            argv = shlex.split(line, comments=True)
            if argv and argv[0] == "vietquant":
                out.append(argv)
    return out


def all_documents() -> dict[str, str]:
    docs = {}
    for skill in library.list_skills():
        for rel, text in library.render_files(skill).items():
            docs[f"{skill.name}/{rel}"] = text
    for name in ("agent-skills.md", "evalbench.md"):
        path = ROOT / "docs" / name
        if path.exists():
            docs[f"docs/{name}"] = path.read_text(encoding="utf-8")
    return docs


def test_every_vietquant_command_in_skills_and_docs_parses_with_the_real_parser() -> None:
    from vietquant.cli.parser import build_parser

    real = build_parser()
    registered = set(
        next(a for a in real._actions if isinstance(a, argparse._SubParsersAction)).choices
    )
    skipped: set[str] = set()
    checked = 0
    for where, text in all_documents().items():
        for argv in fenced_commands(text):
            command = argv[1]
            if command in registered:
                parser = real
            else:
                parser = scratch_parser(command)
                if parser is None:
                    skipped.add(command)
                    continue
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.suppress(SystemExit):
                parser.parse_args(argv[1:])
                checked += 1
                continue
            raise AssertionError(f"{where}: `{shlex.join(argv)}` does not parse: {err.getvalue()}")
    assert checked >= 30
    assert skipped <= PENDING, f"unknown commands in skills or docs: {skipped - PENDING}"
    print("commands not yet registered, not parsed:", sorted(skipped))


def test_commands_extractor_handles_continuations_comments_and_non_bash_blocks() -> None:
    text = (
        "```bash\nvietquant a b \\\n  --c d   # note\n$ other\n```\n"
        "```text\nvietquant not a command\n```\n```\nvietquant unlabeled\n```\n"
    )
    assert fenced_commands(text) == [["vietquant", "a", "b", "--c", "d"]]


# ------------------------------------------------------------------ MCP names


def mcp_tool_names(tmp_path: Path) -> set[str]:
    from vietquant.mcp.tools import ResearchSession
    from vietquant.research.study import Study

    return set(ResearchSession(Study.open("t", path=tmp_path / "s.db")).tools)


def test_mcp_tools_named_in_skills_exist(tmp_path: Path) -> None:
    tools = mcp_tool_names(tmp_path)
    prefixes = ("video_", "macro_", "dataset_", "study_", "lockbox_", "audit_", "factor_")
    for where, text in all_documents().items():
        for token in re.findall(r"`([a-z]+(?:_[a-z]+)+)`", text):
            if token.startswith(prefixes) or token in {"walk_forward", "fund_run"}:
                assert token in tools, f"{where}: `{token}` is not an MCP tool"
    for skill in library.list_skills():
        section = re.search(r"## Through MCP\n(.*?)(?:\n## |\Z)", skill.body, re.S)
        if section:
            names = set(re.findall(r"`([a-z]+(?:_[a-z]+)*)`", section.group(1)))
            assert names & tools, skill.name
            assert names - tools <= {"video"}, (skill.name, names - tools)


def test_the_research_skill_names_the_core_and_research_toolsets(tmp_path: Path) -> None:
    from vietquant.mcp.tools import TOOLSETS

    text = library.get_skill("vietquant-research").body
    for tool in (*TOOLSETS["core"], *TOOLSETS["research"]):
        assert f"`{tool}`" in text, tool


def test_the_video_skill_names_every_video_tool(tmp_path: Path) -> None:
    tools = {t for t in mcp_tool_names(tmp_path) if t.startswith("video_")}
    text = library.get_skill("vietquant-video").body
    assert tools and all(f"`{t}`" in text for t in tools)


# ------------------------------------------------------------------ generated Vietnamese rule table


def plain(value: Decimal) -> str:
    return format(value.normalize(), "f")


def table_rows(text: str) -> dict[str, list[str]]:
    rows = {}
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("| Rule") and "---" not in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[0]] = cells[1:]
    return rows


def test_vn_rules_table_matches_the_market_registry() -> None:
    skill = library.get_skill("vietquant-vn-market")
    assert (
        library.VN_RULES_MARKER in skill.files["SKILL.md"]
    )  # packaged without a copy of the numbers
    assert "| Daily price band" not in skill.files["SKILL.md"]
    rendered = library.render_files(skill)["SKILL.md"]
    assert library.VN_RULES_MARKER not in rendered
    rows = table_rows(rendered)
    ids = ("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f")
    rules = [get_market(i) for i in ids]
    assert rows["Daily price band"] == [f"±{plain(r.band.pct * 100)}%" for r in rules]
    assert rows["Wide band (first day, after a long suspension)"] == [
        f"±{plain(r.wide_band.pct * 100)}%" for r in rules
    ]
    assert rows["Lot size"] == [f"{r.lot_size:g}" for r in rules]
    assert rows["Settlement"][:3] == ["T+2"] * 3 == [f"T+{r.settlement_days}" for r in rules[:3]]
    assert rows["Settlement"][3] == "daily mark-to-market"
    assert rows["Max quantity per order"][0] == f"{rules[0].max_order_quantity:,}"
    assert rows["Max quantity per order"][3] == f"{rules[3].max_order_quantity:,}"
    assert rows["Short selling"] == ["not allowed"] * 3 + ["allowed"]
    assert (
        rows["Initial margin; multiplier"][3]
        == f"{plain(rules[3].margin * 100)}%; 100,000 VND per point"
    )
    for rule, cell in zip(rules, rows["Tick size (VND; index points for VN30F)"], strict=True):
        for bound, tick in rule.ticks.steps:
            assert f"{tick:g}" in cell
            if len(rule.ticks.steps) > 1:
                assert f"from {bound:,.0f}: {tick:g}" in cell
    for rule, cell in zip(rules, rows["Order types"], strict=True):
        assert cell == ", ".join(rule.order_types)
    hose_costs = rows["Default costs"][0]
    assert f"{rules[0].fees.commission_bps:g} bps commission" in hose_costs
    assert f"{rules[0].fees.sell_tax_bps:g} bps sale tax" in hose_costs
    assert "7,250 VND per contract" in rows["Default costs"][3]
    for rule in rules:
        for session in rule.calendar.regular:
            if session.phase.value != "break":
                assert f"{session.start:%H:%M}-{session.end:%H:%M}" in rendered


def test_rule_table_follows_a_changed_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from vietquant import markets
    from vietquant.markets.vn import VNPriceBand

    real = markets.get_market("vn.hose")
    changed = replace(real, band=VNPriceBand(pct=Decimal("0.05")))
    monkeypatch.setitem(markets._CACHE, "vn.hose", changed)
    assert table_rows(library.vn_rules_table())["Daily price band"][0] == "±5%"
    monkeypatch.setitem(markets._CACHE, "vn.hose", real)
    assert table_rows(library.vn_rules_table())["Daily price band"][0] == "±7%"


# ------------------------------------------------------------------ installer


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_claude_layout_and_content(tmp_path: Path) -> None:
    report = installer.install("claude", tmp_path)
    base = tmp_path / ".claude" / "skills"
    assert {p.parent.name for p in base.glob("*/SKILL.md")} == EXPECTED
    assert (base / "vietquant-research" / "references" / "reading-evidence.md").is_file()
    assert len(report.written) == 7 and not report.unchanged and not report.overwritten
    text = read(base / "vietquant-vn-market" / "SKILL.md")
    meta, body = parse_front_matter(text)  # still valid front matter with the marker after it
    assert meta["name"] == "vietquant-vn-market" and installer.file_state(text) == "ours"
    assert "| Daily price band | ±7% |" in text and library.VN_RULES_MARKER not in text
    assert body.startswith("<!-- vietquant-agent sha256=")


def test_codex_layout_uses_agents_skills(tmp_path: Path) -> None:
    installer.install("codex", tmp_path, skills=["vietquant-cards"])
    assert (tmp_path / ".agents" / "skills" / "vietquant-cards" / "SKILL.md").is_file()
    assert not (tmp_path / ".claude").exists() and not (tmp_path / ".cursor").exists()
    assert [p.name for p in (tmp_path / ".agents" / "skills").iterdir()] == ["vietquant-cards"]


def test_cursor_rules_have_matching_front_matter_and_inline_references(tmp_path: Path) -> None:
    installer.install("cursor", tmp_path)
    rules = tmp_path / ".cursor" / "rules"
    assert {p.name for p in rules.iterdir()} == {f"{n}.mdc" for n in EXPECTED}
    text = read(rules / "vietquant-research.mdc")
    head = text.split("\n---\n", 1)[0].splitlines()
    assert head[0] == "---" and head[2] == "alwaysApply: false"
    description = json.loads(head[1].removeprefix("description: "))
    assert description == library.get_skill("vietquant-research").description
    assert "## Reference: `references/reading-evidence.md`" in text
    assert (
        "](references/" not in text and "# Reading the evidence" in text
    )  # inlined, link replaced
    assert "| Daily price band | ±7%" in read(rules / "vietquant-vn-market.mdc")
    assert installer.file_state(text) == "ours"
    assert not list(rules.glob("*.md"))  # a plain .md would be ignored by Cursor


def test_generic_section_is_short_and_keeps_the_rest_of_the_file(tmp_path: Path) -> None:
    agents = tmp_path / "AGENTS.md"
    agents.write_text("# My project\n\nKeep this.\n", encoding="utf-8")
    installer.install("generic", tmp_path)
    text = read(agents)
    assert text.startswith("# My project\n\nKeep this.\n\n<!-- vietquant-agent:begin sha256=")
    assert text.rstrip().endswith("<!-- vietquant-agent:end -->")
    assert len(text.encode()) < 8_000 and all(f"`{n}`" in text for n in EXPECTED)
    assert "vietquant agent show NAME" in text
    # reinstall with fewer skills replaces only the section; edits around it survive
    agents.write_text(text.replace("Keep this.", "Keep this, edited.") + "\n## Footer\n", "utf-8")
    installer.install("generic", tmp_path, skills=["vietquant-data"])
    after = read(agents)
    assert "Keep this, edited." in after and after.rstrip().endswith("## Footer")
    assert "`vietquant-data`" in after and "`vietquant-video`" not in after
    assert after.count("vietquant-agent:begin") == 1 == after.count("vietquant-agent:end")


def test_generic_full_inlines_the_playbooks(tmp_path: Path) -> None:
    installer.install("generic", tmp_path, full=True)
    text = read(tmp_path / "AGENTS.md")
    assert (
        "### vietquant-research" in text
        and "#### Reference: `references/reading-evidence.md`" in text
    )
    assert "| Daily price band | ±7%" in text
    assert re.search(r"^# ", text, re.M) is None  # headings are demoted under the section
    with pytest.raises(AgentSkillError, match="generic target only"):
        installer.install("claude", tmp_path, full=True)


def test_install_is_idempotent_for_every_target(tmp_path: Path) -> None:
    for target in installer.TARGETS:
        first = installer.install(target, tmp_path)
        before = {
            p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()
        }
        second = installer.install(target, tmp_path)
        assert first.written and not second.written and not second.overwritten, target
        assert sorted(second.unchanged) == sorted(first.written), target
        after = {
            p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()
        }
        assert after == before, target  # nothing rewritten


def test_edited_file_is_protected_and_nothing_else_is_written(tmp_path: Path) -> None:
    installer.install("claude", tmp_path, skills=["vietquant-data"])
    target = tmp_path / ".claude/skills/vietquant-data/SKILL.md"
    target.write_text(read(target) + "\nMy own rule.\n", encoding="utf-8")
    assert installer.file_state(read(target)) == "edited"
    with pytest.raises(
        installer.InstallError, match=r"vietquant-data/SKILL\.md was edited"
    ) as info:
        installer.install("claude", tmp_path, skills=["vietquant-data", "vietquant-video"])
    assert "--force" in str(info.value)
    assert "My own rule." in read(target)
    assert not (tmp_path / ".claude/skills/vietquant-video").exists()  # all or nothing
    report = installer.install("claude", tmp_path, skills=["vietquant-data"], force=True)
    assert report.overwritten == [target] and "My own rule." not in read(target)
    assert installer.file_state(read(target)) == "ours"


def test_foreign_file_without_a_marker_is_protected(tmp_path: Path) -> None:
    mine = tmp_path / ".cursor/rules/vietquant-data.mdc"
    mine.parent.mkdir(parents=True)
    mine.write_text("---\ndescription: mine\n---\nuser rule\n", encoding="utf-8")
    with pytest.raises(installer.InstallError, match="has no vietquant marker"):
        installer.install("cursor", tmp_path, skills=["vietquant-data"])
    assert "user rule" in read(mine)
    installer.install("cursor", tmp_path, skills=["vietquant-data"], force=True)
    assert "user rule" not in read(mine)


def test_a_tampered_hash_is_detected() -> None:
    stamped = installer.stamp("---\nname: x\n---\nBody\n")
    assert installer.file_state(stamped) == "ours"
    assert installer.file_state(stamped.replace("Body", "Bodz")) == "edited"
    assert installer.file_state("---\nname: x\n---\nBody\n") == "foreign"
    assert installer.unstamp(stamped)[0] == "---\nname: x\n---\nBody\n"
    plain = installer.stamp("no front matter\n")
    assert (
        plain.startswith("<!-- vietquant-agent sha256=") and installer.file_state(plain) == "ours"
    )


def test_hand_edited_generic_section_is_refused_unless_forced(tmp_path: Path) -> None:
    installer.install("generic", tmp_path)
    agents = tmp_path / "AGENTS.md"
    edited = read(agents).replace("Never trust the best run", "Trust the best run")
    agents.write_text("Top\n\n" + edited + "\nBottom\n", encoding="utf-8")
    with pytest.raises(installer.InstallError, match="edited by hand"):
        installer.install("generic", tmp_path)
    installer.install("generic", tmp_path, force=True)
    after = read(agents)
    assert after.startswith("Top\n") and after.rstrip().endswith("Bottom")
    assert "Trust the best run" not in after and "Never trust the best run" in after


def test_broken_generic_markers_are_refused(tmp_path: Path) -> None:
    installer.install("generic", tmp_path)
    agents = tmp_path / "AGENTS.md"
    text = read(agents)
    agents.write_text(text.replace("<!-- vietquant-agent:end -->", ""), encoding="utf-8")
    with pytest.raises(installer.InstallError, match="no end marker"):
        installer.install("generic", tmp_path, force=True)
    agents.write_text(text + text, encoding="utf-8")
    with pytest.raises(installer.InstallError, match="more than one"):
        installer.install("generic", tmp_path, force=True)


def test_invalid_install_requests(tmp_path: Path) -> None:
    with pytest.raises(AgentSkillError, match="target must be one of"):
        installer.install("vim", tmp_path)
    with pytest.raises(AgentSkillError, match="unknown skill 'nope'"):
        installer.install("claude", tmp_path, skills=["vietquant-data", "nope"])
    with pytest.raises(AgentSkillError, match="at least one name"):
        installer.install("claude", tmp_path, skills=[])
    with pytest.raises(AgentSkillError, match="not an existing directory"):
        installer.install("claude", tmp_path / "missing")
    assert not (tmp_path / ".claude").exists()
    # duplicates are collapsed, order kept
    installer.install("claude", tmp_path, skills=["vietquant-video", "vietquant-video"])
    assert len(list((tmp_path / ".claude/skills").iterdir())) == 1


def test_install_writes_only_inside_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    project = tmp_path / "project"
    project.mkdir()
    for target in installer.TARGETS:
        installer.install(target, project)
    assert list(home.iterdir()) == []
    assert not any(
        p.name.startswith(".vietquant-") for p in project.rglob("*")
    )  # no temp files left


# ------------------------------------------------------------------ MCP snippets


def test_mcp_snippets_are_valid_and_carry_the_settings() -> None:
    for target in ("claude", "cursor", "generic"):
        text = installer.mcp_snippet(target, study="s1", max_trials=50, seal="2024-01-01")
        spec = json.loads(text[text.index("{") :])
        server = spec["mcpServers"]["vietquant"]
        assert server["command"] == "vietquant"
        assert server["args"] == [
            "mcp",
            "--study",
            "s1",
            "--max-trials",
            "50",
            "--seal",
            "2024-01-01",
        ]
    assert (
        "claude mcp add --scope project vietquant -- vietquant mcp --study s1"
        in installer.mcp_snippet("claude", study="s1")
    )
    toml = installer.mcp_snippet("codex", study="s1", max_trials=9)
    parsed = tomllib.loads(toml[toml.index("[mcp_servers") :])
    assert parsed["mcp_servers"]["vietquant"] == {
        "command": "vietquant",
        "args": ["mcp", "--study", "s1", "--max-trials", "9"],
    }


def test_mcp_snippet_arguments_are_validated() -> None:
    with pytest.raises(AgentSkillError, match="--study"):
        installer.mcp_snippet("claude", study="bad name; rm -rf /")
    with pytest.raises(AgentSkillError, match="--max-trials"):
        installer.mcp_snippet("claude", max_trials=0)
    with pytest.raises(AgentSkillError, match="--seal"):
        installer.mcp_snippet("claude", seal="2024/01/01")
    with pytest.raises(AgentSkillError, match="target"):
        installer.mcp_snippet("emacs")


def test_the_snippet_arguments_are_accepted_by_the_real_mcp_parser() -> None:
    from vietquant.cli.parser import build_parser

    text = installer.mcp_snippet("generic", study="s1", max_trials=50, seal="2024-01-01")
    args = json.loads(text[text.index("{") :])["mcpServers"]["vietquant"]["args"]
    ns = build_parser().parse_args(args)
    assert (ns.command, ns.study, ns.max_trials, ns.seal) == ("mcp", "s1", 50, "2024-01-01")


# ------------------------------------------------------------------ CLI


def cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="vietquant")
    add_agent_parser(parser.add_subparsers(dest="command", required=True))
    try:
        args = parser.parse_args(["agent", *argv])
    except SystemExit as exc:
        return int(exc.code or 0), "", capsys.readouterr().err
    code = run_agent_command(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_lists_and_shows_skills(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = cli(capsys, "skills")
    assert code == 0 and all(name in out for name in EXPECTED)
    code, out, _ = cli(capsys, "skills", "--json")
    rows = json.loads(out)
    assert [r["name"] for r in rows] == sorted(EXPECTED) and all(r["description"] for r in rows)
    code, out, _ = cli(capsys, "show", "vietquant-vn-market")
    assert (
        code == 0
        and out.startswith("---\nname: vietquant-vn-market")
        and "| Daily price band |" in out
    )
    code, out, _ = cli(
        capsys, "show", "vietquant-research", "--file", "references/reading-evidence.md"
    )
    assert code == 0 and out.startswith("# Reading the evidence")
    code, _, err = cli(capsys, "show", "vietquant-research", "--file", "nope.md")
    assert code == 2 and "has no file 'nope.md'" in err and err.startswith("vietquant: error:")
    code, _, err = cli(capsys, "show", "nope")
    assert code == 2 and "unknown skill" in err


def test_cli_install_prints_the_mcp_snippet_and_refuses_edits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = cli(
        capsys,
        "install",
        "--target",
        "codex",
        "--dir",
        str(tmp_path),
        "--skills",
        "vietquant-research, vietquant-cards",
        "--study",
        "demo",
        "--max-trials",
        "30",
    )
    assert code == 0
    assert "wrote .agents/skills/vietquant-research/SKILL.md" in out
    assert "wrote .agents/skills/vietquant-research/references/reading-evidence.md" in out
    assert "[mcp_servers.vietquant]" in out and '"--max-trials", "30"' in out
    assert "nothing outside the project was written" in out
    code, out, _ = cli(
        capsys,
        "install",
        "--target",
        "codex",
        "--dir",
        str(tmp_path),
        "--skills",
        "vietquant-research,vietquant-cards",
    )
    assert (
        code == 0
        and "unchanged .agents/skills/vietquant-cards/SKILL.md" in out
        and "wrote" not in out
    )
    skill = tmp_path / ".agents/skills/vietquant-cards/SKILL.md"
    skill.write_text(read(skill) + "x", encoding="utf-8")
    code, _, err = cli(
        capsys,
        "install",
        "--target",
        "codex",
        "--dir",
        str(tmp_path),
        "--skills",
        "vietquant-cards",
    )
    assert code == 2 and "was edited after install" in err
    code, out, _ = cli(
        capsys,
        "install",
        "--target",
        "codex",
        "--dir",
        str(tmp_path),
        "--skills",
        "vietquant-cards",
        "--force",
    )
    assert code == 0 and "replaced" in out


def test_cli_rejects_bad_arguments(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(capsys, "install", "--target", "vim")[0] == 2
    code, _, err = cli(capsys, "install", "--target", "claude", "--dir", str(tmp_path / "no"))
    assert code == 2 and "not an existing directory" in err
    code, _, err = cli(
        capsys, "install", "--target", "claude", "--dir", str(tmp_path), "--max-trials", "0"
    )
    assert code == 2 and "--max-trials" in err
    assert not (
        tmp_path / ".claude"
    ).exists()  # the snippet is validated before anything is written
    code, out, _ = cli(capsys, "mcp-config", "--target", "cursor", "--seal", "2024-05-01")
    assert code == 0 and "--seal" in out and ".cursor/mcp.json" in out
