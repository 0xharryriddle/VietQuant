"""``vietquant agent …``: VietQuant playbooks for AI coding assistants (Agent Skills format).

``skills`` lists them, ``show`` prints one, ``install`` writes them where Claude Code, Codex,
Cursor or an ``AGENTS.md`` reader looks for them and prints the MCP configuration (it never writes
a user-global file), ``mcp-config`` prints that configuration alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_agent_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``agent`` and its subcommands on the top-level parser."""
    from vietquant.agents.install import TARGETS

    agent = commands.add_parser(
        "agent",
        help="playbooks (skills) for AI coding assistants: list, show, install, MCP config",
        description=(
            "Skills in the open Agent Skills format: research loop, data, video, training data, "
            "Research Cards and Vietnamese market rules. 'install' writes them for Claude Code, "
            "Codex, Cursor or AGENTS.md and refuses to overwrite files you edited."
        ),
    )
    actions = agent.add_subparsers(dest="agent_command", required=True)

    skills = actions.add_parser("skills", help="list the skills")
    skills.add_argument("--json", action="store_true", help="print JSON")

    show = actions.add_parser("show", help="print one skill as it would be installed")
    show.add_argument("name")
    show.add_argument(
        "--file", default="SKILL.md", metavar="PATH", help="a file of the skill (default SKILL.md)"
    )

    install = actions.add_parser("install", help="write skills for a coding assistant")
    install.add_argument("--target", required=True, choices=TARGETS)
    install.add_argument(
        "--dir", type=Path, default=Path("."), help="project directory (default .)"
    )
    install.add_argument(
        "--skills", metavar="A,B", help="comma-separated skill names (default all)"
    )
    install.add_argument(
        "--force", action="store_true", help="overwrite files you edited or that are not ours"
    )
    install.add_argument(
        "--full", action="store_true", help="generic target: inline every playbook in AGENTS.md"
    )
    _mcp_options(install)

    mcp = actions.add_parser("mcp-config", help="print the MCP server configuration")
    mcp.add_argument("--target", required=True, choices=TARGETS)
    _mcp_options(mcp)


def _mcp_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--study", default="research", help="study name every trial is counted in")
    parser.add_argument("--max-trials", type=int, default=200, help="study-wide trial budget")
    parser.add_argument("--seal", metavar="YYYY-MM-DD", help="lockbox start date")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_agent_command(args: argparse.Namespace) -> int:
    """Dispatch an agent subcommand; invalid input exits 2 with a short message."""
    from vietquant.agents.library import AgentSkillError

    try:
        return _HANDLERS[args.agent_command](args)
    except AgentSkillError as exc:
        return _fail(str(exc))
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))


def _skills(args: argparse.Namespace) -> int:
    from vietquant.agents.library import list_skills

    skills = list_skills()
    if args.json:
        rows = [
            {"name": s.name, "description": s.description, "files": list(s.files)} for s in skills
        ]
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    width = max(len(s.name) for s in skills)
    for s in skills:
        first = s.description.split(". ")[0].rstrip(".")
        print(f"{s.name:<{width}}  {first}")
    return 0


def _show(args: argparse.Namespace) -> int:
    from vietquant.agents.library import AgentSkillError, get_skill, render_files

    files = render_files(get_skill(args.name))
    if args.file not in files:
        raise AgentSkillError(
            f"skill {args.name!r} has no file {args.file!r}; files: {', '.join(files)}"
        )
    sys.stdout.write(files[args.file])
    return 0


def _install(args: argparse.Namespace) -> int:
    from vietquant.agents import install as installer

    names = [n.strip() for n in args.skills.split(",") if n.strip()] if args.skills else None
    snippet = installer.mcp_snippet(
        args.target, study=args.study, max_trials=args.max_trials, seal=args.seal
    )
    report = installer.install(
        args.target, args.dir, skills=names, force=args.force, full=args.full
    )
    for label, paths in (
        ("wrote", report.written),
        ("replaced (edited or foreign file, --force)", report.overwritten),
        ("unchanged", report.unchanged),
    ):
        for path in paths:
            print(f"{label} {report.relative(path)}")
    print("\nMCP server configuration (printed only; nothing outside the project was written):\n")
    print(snippet, end="")
    return 0


def _mcp_config(args: argparse.Namespace) -> int:
    from vietquant.agents.install import mcp_snippet

    print(
        mcp_snippet(args.target, study=args.study, max_trials=args.max_trials, seal=args.seal),
        end="",
    )
    return 0


_HANDLERS = {
    "skills": _skills,
    "show": _show,
    "install": _install,
    "mcp-config": _mcp_config,
}
