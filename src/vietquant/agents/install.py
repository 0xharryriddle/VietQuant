"""Install the packaged skills where each coding assistant reads them.

==========  =====================================  =========================================
target      files written (under the project dir)   how the tool finds them
==========  =====================================  =========================================
claude      ``.claude/skills/<name>/SKILL.md``     Claude Code project skills
codex       ``.agents/skills/<name>/SKILL.md``     Codex repository skills (scanned from the
                                                   working directory up to the repo root)
cursor      ``.cursor/rules/<name>.mdc``           Cursor project rules, type "Apply
                                                   intelligently" (``description`` set,
                                                   ``alwaysApply: false``)
generic     one section of ``AGENTS.md``           any tool that reads AGENTS.md
==========  =====================================  =========================================

Optional files of a skill (``references/…``) are written next to ``SKILL.md`` for ``claude`` and
``codex``, and appended to the rule for ``cursor``.  Nothing under the user's home directory is
written: the MCP server configuration is *printed* by :func:`mcp_snippet`.

**Protecting edits.**  Every written file carries ``<!-- vietquant-agent sha256=… -->`` (the hash
of the file without that line); the ``generic`` section carries the hash of its body in its begin
marker.  Reinstalling replaces a file only when the hash still matches (the file is unedited) or
the content is identical.  A file without the marker, or whose content no longer matches its hash,
is refused unless ``force`` is set, and nothing is written when any file is refused.  The
``generic`` target replaces only the text between its markers and leaves the rest of
``AGENTS.md`` untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from vietquant.agents.library import (
    AgentSkillError,
    Skill,
    get_skill,
    list_skills,
    render_files,
)

__all__ = [
    "TARGETS",
    "InstallReport",
    "InstallError",
    "install",
    "mcp_snippet",
    "plan_install",
]

TARGETS = ("claude", "codex", "cursor", "generic")

_FILE_MARK = re.compile(r"^<!-- vietquant-agent sha256=([0-9a-f]{64}) -->\n", re.MULTILINE)
_BEGIN = re.compile(r"<!-- vietquant-agent:begin sha256=([0-9a-f]{64}) -->\n")
_END = "<!-- vietquant-agent:end -->"


class InstallError(AgentSkillError):
    """Installation was refused; nothing was written."""


@dataclass(frozen=True)
class PlannedFile:
    path: Path  # absolute
    content: str  # the full text of the file (generic: the whole AGENTS.md)
    section_only: bool = False  # generic: only the marked section is ours


@dataclass
class InstallReport:
    target: str
    directory: Path
    written: list[Path] = field(default_factory=list)
    unchanged: list[Path] = field(default_factory=list)
    overwritten: list[Path] = field(default_factory=list)  # edited or foreign files, with force

    def relative(self, path: Path) -> str:
        return path.relative_to(self.directory).as_posix()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------- per-file marker


def stamp(text: str) -> str:
    """``text`` with the integrity marker after its front matter (or first, without one)."""
    marker = f"<!-- vietquant-agent sha256={_sha(text)} -->\n"
    if text.startswith("---\n"):
        end = text.find("\n---\n", 3)
        if end != -1:
            cut = end + 5
            return text[:cut] + marker + text[cut:]
    return marker + text


def unstamp(text: str) -> tuple[str, str] | None:
    """``(content without the marker, claimed hash)``, or None when the file has no marker."""
    match = _FILE_MARK.search(text)
    if match is None:
        return None
    return text[: match.start()] + text[match.end() :], match.group(1)


def file_state(existing: str) -> str:
    """``foreign`` (no marker), ``edited`` (marker, hash differs) or ``ours`` (unedited)."""
    parsed = unstamp(existing)
    if parsed is None:
        return "foreign"
    content, claimed = parsed
    return "ours" if _sha(content) == claimed else "edited"


# ---------------------------------------------------------------------- rendering per target


def _demote(text: str, by: int = 1) -> str:
    """Markdown headings ``by`` levels deeper (fenced code is left alone)."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and re.match(r"^#{1,5} ", line):
            line = "#" * by + line
        out.append(line)
    return "\n".join(out)


def _inline_links(text: str) -> str:
    """Links to ``references/…`` become plain names (the files are inlined further down)."""
    return re.sub(r"\[([^\]]+)\]\((references/[^)]+)\)", r"\1 (section `\2` below)", text)


def _render_cursor(skill: Skill) -> str:
    files = render_files(skill)
    _, body = _split(files["SKILL.md"])
    parts = [_inline_links(body).rstrip() + "\n"]
    for path, text in files.items():
        if path != "SKILL.md":
            parts.append(f"\n## Reference: `{path}`\n\n{_demote(text.strip())}\n")
    head = (
        "---\n"
        f"description: {json.dumps(skill.description, ensure_ascii=False)}\n"
        "alwaysApply: false\n"
        "---\n"
    )
    return head + "".join(parts)


def _split(text: str) -> tuple[str, str]:
    end = text.find("\n---\n", 3)
    return text[: end + 5], text[end + 5 :].lstrip("\n")


_GENERIC_HEAD = """\
## VietQuant research playbooks

This project uses VietQuant for quantitative research. Follow these rules in every research task:

1. Never trust the best run. Report a result with its trial count, deflated Sharpe probability and
   PBO, and read the evidence on the Research Card before the headline number.
2. State the hypothesis and the rejection rule before the first run. Count every attempt; respect
   the trial budget.
3. Seal the final data and open the lockbox once, with one frozen configuration.
4. Use the venue's rules (bands, ticks, lots, settlement) from `vietquant markets ID`, dated for
   old periods. Never recall them from memory.
5. Verify a card (`vietquant card verify`) before quoting it. Results are statistics on historical
   or simulated data; never write buy, sell or hold advice, price targets or profit promises.

Playbooks (read one with `vietquant agent show NAME`):
"""


def _render_generic(skills: Sequence[Skill], full: bool) -> str:
    lines = [_GENERIC_HEAD]
    for skill in skills:
        lines.append(f"- `{skill.name}`: {skill.description}")
    if full:
        for skill in skills:
            files = render_files(skill)
            _, body = _split(files["SKILL.md"])
            lines.append(f"\n### {skill.name}\n\n{_demote(_inline_links(body).rstrip(), 2)}")
            for path, text in files.items():
                if path != "SKILL.md":
                    lines.append(f"\n#### Reference: `{path}`\n\n{_demote(text.strip(), 3)}")
    return "\n".join(lines).rstrip() + "\n"


def _generic_section(body: str) -> str:
    return f"<!-- vietquant-agent:begin sha256={_sha(body)} -->\n{body}{_END}\n"


def _merge_generic(existing: str | None, body: str, force: bool, path: Path) -> str:
    section = _generic_section(body)
    if existing is None:
        return section
    begins = list(_BEGIN.finditer(existing))
    if not begins:
        if not existing.strip():
            return section
        return existing + ("" if existing.endswith("\n") else "\n") + "\n" + section
    if len(begins) > 1:
        raise InstallError(f"{path}: more than one vietquant section; remove the extra markers")
    begin = begins[0]
    end = existing.find(_END, begin.end())
    if end == -1:
        raise InstallError(f"{path}: vietquant section has no end marker ({_END})")
    old_body = existing[begin.end() : end]
    if _sha(old_body) != begin.group(1) and not force:
        raise InstallError(
            f"{path}: the vietquant section was edited by hand; use --force to replace it "
            "(the rest of the file is kept either way)"
        )
    tail = end + len(_END)
    if existing[tail : tail + 1] == "\n":
        tail += 1
    return existing[: begin.start()] + section + existing[tail:]


# ---------------------------------------------------------------------- planning and writing


def _select(names: Sequence[str] | None) -> list[Skill]:
    if names is None:
        return list_skills()
    if not names:
        raise AgentSkillError("--skills needs at least one name")
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return [get_skill(name) for name in seen]


def plan_install(
    target: str,
    directory: Path | str,
    skills: Sequence[str] | None = None,
    *,
    full: bool = False,
    force: bool = False,
) -> list[PlannedFile]:
    """The files an install would write (no disk access except reading ``AGENTS.md``)."""
    if target not in TARGETS:
        raise AgentSkillError(f"target must be one of {', '.join(TARGETS)}, got {target!r}")
    root = Path(directory)
    selected = _select(skills)
    if full and target != "generic":
        raise AgentSkillError("--full applies to the generic target only")
    planned: list[PlannedFile] = []
    if target in ("claude", "codex"):
        base = root / (".claude" if target == "claude" else ".agents") / "skills"
        for skill in selected:
            for rel, text in render_files(skill).items():
                planned.append(PlannedFile(base / skill.name / rel, stamp(text)))
    elif target == "cursor":
        for skill in selected:
            planned.append(
                PlannedFile(
                    root / ".cursor" / "rules" / f"{skill.name}.mdc", stamp(_render_cursor(skill))
                )
            )
    else:
        path = root / "AGENTS.md"
        existing = path.read_text(encoding="utf-8") if path.exists() else None
        merged = _merge_generic(existing, _render_generic(selected, full), force, path)
        planned.append(PlannedFile(path, merged, section_only=True))
    return planned


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".vietquant-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def install(
    target: str,
    directory: Path | str = ".",
    *,
    skills: Sequence[str] | None = None,
    force: bool = False,
    full: bool = False,
) -> InstallReport:
    """Write the skills for ``target`` under ``directory``; see the module docstring."""
    root = Path(directory).resolve()
    if not root.is_dir():
        raise AgentSkillError(f"--dir {directory!s} is not an existing directory")
    planned = plan_install(target, root, skills, full=full, force=force)
    report = InstallReport(target, root)
    refused: list[str] = []
    todo: list[tuple[PlannedFile, bool]] = []  # (file, overwrites a user file)
    for item in planned:
        if not item.path.exists():
            todo.append((item, False))
            continue
        existing = item.path.read_text(encoding="utf-8")
        if existing == item.content:
            report.unchanged.append(item.path)
            continue
        if item.section_only:  # _merge_generic already refused hand-edited sections
            todo.append((item, False))
            continue
        state = file_state(existing)
        if state == "ours":
            todo.append((item, False))
        elif force:
            todo.append((item, True))
        else:
            why = "has no vietquant marker" if state == "foreign" else "was edited after install"
            refused.append(f"{report.relative(item.path)} {why}")
    if refused:
        raise InstallError(
            "refusing to overwrite: " + "; ".join(refused) + ". Use --force to replace "
            "these files, or move them away. Nothing was written."
        )
    for item, overwrites in todo:
        _write_atomic(item.path, item.content)
        (report.overwritten if overwrites else report.written).append(item.path)
    return report


# ---------------------------------------------------------------------- MCP configuration


def mcp_snippet(
    target: str, *, study: str = "research", max_trials: int = 200, seal: str | None = None
) -> str:
    """The MCP server configuration for ``target`` as text to print (never written)."""
    if target not in TARGETS:
        raise AgentSkillError(f"target must be one of {', '.join(TARGETS)}, got {target!r}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", study):
        raise AgentSkillError("--study must be 1-64 letters, digits, dots, hyphens or underscores")
    if isinstance(max_trials, bool) or max_trials < 1:
        raise AgentSkillError("--max-trials must be a whole number >= 1")
    if seal is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", seal):
        raise AgentSkillError("--seal must be YYYY-MM-DD")
    args = ["mcp", "--study", study, "--max-trials", str(max_trials)]
    if seal:
        args += ["--seal", seal]
    spec = {"mcpServers": {"vietquant": {"command": "vietquant", "args": args}}}
    as_json = json.dumps(spec, indent=2)
    shell = "vietquant " + " ".join(args)
    if target == "claude":
        return (
            "Add the server to Claude Code (project scope, shared through .mcp.json):\n\n"
            f"  claude mcp add --scope project vietquant -- {shell}\n\n"
            "or put this in .mcp.json:\n\n" + as_json + "\n"
        )
    if target == "codex":
        toml_args = ", ".join(json.dumps(a) for a in args)
        return (
            "Add to ~/.codex/config.toml (or a trusted project's .codex/config.toml):\n\n"
            "[mcp_servers.vietquant]\n"
            'command = "vietquant"\n'
            f"args = [{toml_args}]\n"
        )
    if target == "cursor":
        return "Put this in .cursor/mcp.json (project) or ~/.cursor/mcp.json:\n\n" + as_json + "\n"
    return "Configuration for any MCP client that takes an mcpServers block:\n\n" + as_json + "\n"
