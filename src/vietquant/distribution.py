"""The two distributions of the one ``vietquant`` package: the quant core and the agents stack.

The ``vietquant`` distribution is the quant core.  ``vietquant-agents`` adds the
Research Card, ask, recipes, news, products, feed, registry, marketplace, video, MCP, agent-skill,
training, Evalbench, evals, course and publish packages and the command-line modules that serve
them.  Both wheels install into the same ``vietquant/`` directory and no file belongs to both;
the source tree stays one ``src/vietquant``.

This module is the one place that names the split.  A core feature that reaches an agents
module wraps the import in :func:`needs_agents`, the command line asks :func:`is_installed`
before it imports a command module, and ``vietquant.<name>`` for a missing package raises the
same :class:`AgentsNotInstalled`, a ``ModuleNotFoundError`` whose message names the distribution
and the install command (the way ``vietquant.tables.require`` names an extra).  The package lists
below are checked against both ``pyproject.toml`` files by ``tests/test_distribution.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec

__all__ = [
    "AGENTS_CLI_MODULES",
    "AGENTS_DISTRIBUTION",
    "AGENTS_EXTRAS",
    "AGENTS_PACKAGES",
    "AgentsNotInstalled",
    "agents_message",
    "extra_install_command",
    "install_command",
    "is_agents_module",
    "is_installed",
    "needs_agents",
]

AGENTS_DISTRIBUTION = "vietquant-agents"
_REPOSITORY = "https://github.com/0xharryriddle/VietQuant.git"
_BRANCH = "main"
_SUBDIRECTORY = "packages/vietquant-agents"

# Top-level packages under ``vietquant`` that the agents distribution installs.
AGENTS_PACKAGES: tuple[str, ...] = (
    "agents",
    "ask",
    "card",
    "evalbench",
    "evals",
    "feed",
    "learn",
    "marketplace",
    "mcp",
    "news",
    "products",
    "publish",
    "recipes",
    "registry",
    "sshsig",
    "studio",
    "training",
    "video",
)

# Modules of ``vietquant.cli`` that serve only agents commands (``vietquant.cli.<name>``).
AGENTS_CLI_MODULES: tuple[str, ...] = (
    "agent",
    "ask",
    "card",
    "evalbench",
    "evals",
    "feed",
    "learn",
    "marketplace",
    "mcp",
    "news",
    "product",
    "publish",
    "registry",
    "studio",
    "training",
    "video",
)

# Optional extras of the agents distribution; every other extra is one of the core's.
AGENTS_EXTRAS: tuple[str, ...] = ("studio",)

_ROOT = "vietquant"


class AgentsNotInstalled(ModuleNotFoundError):
    """A feature needs a module of the ``vietquant-agents`` distribution, which is not installed."""


def _core_ref() -> str:
    """The installed core's commit if recorded for the official repository, else main.

    The commit in the core's install record (``direct_url.json``, PEP 610) when pip or uv
    installed it from git, else ``main``.  Never the tag of the core's version: the tags up to
    v0.4.0 hold one distribution and have no ``packages/vietquant-agents``, and ``main`` reports
    the version of the last release until the next one.
    """
    try:
        record = distribution("vietquant").read_text("direct_url.json")
    except PackageNotFoundError:
        record = None
    if not record:
        return _BRANCH
    try:
        source = json.loads(record)
    except json.JSONDecodeError:
        return _BRANCH
    # The hint is a shell command. Never echo a private URL, credentials or a free-form ref.
    if not isinstance(source, dict) or source.get("url") != _REPOSITORY:
        return _BRANCH
    vcs = source.get("vcs_info")
    if isinstance(vcs, dict) and vcs.get("vcs") == "git":
        commit = vcs.get("commit_id")
        if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            return commit
    return _BRANCH


def install_command() -> str:
    """The ``pip`` command that installs the agents distribution next to the installed core.

    Neither distribution is on PyPI yet, so the command installs both from git at one ref (see
    :func:`_core_ref`): the agents distribution pins the core's version, and only a pair from
    one tree is sure to hold the same sources.
    """
    return _pip("vietquant", AGENTS_DISTRIBUTION)


def extra_install_command(extra: str) -> str:
    """The ``pip`` command that adds the optional ``extra``, from the same ref as
    :func:`install_command`.

    ``extra`` is an extra of the core (``"data"``) or of the agents distribution (``"studio"``,
    see :data:`AGENTS_EXTRAS`); for the latter the command installs both distributions.
    """
    if extra in AGENTS_EXTRAS:
        return _pip("vietquant", f"{AGENTS_DISTRIBUTION}[{extra}]")
    return _pip(f"vietquant[{extra}]")


def _pip(core: str, agents: str | None = None) -> str:
    """``pip install`` of the core requirement and, if given, the agents one, from one ref."""
    source = f"git+{_REPOSITORY}@{_core_ref()}"
    command = f'pip install "{core} @ {source}"'
    if agents is None:
        return command
    return f'{command} "{agents} @ {source}#subdirectory={_SUBDIRECTORY}"'


def agents_message(what: str) -> str:
    """The one line that tells a user what to install for ``what``."""
    return (
        f"{what} needs {AGENTS_DISTRIBUTION}, which is not installed; "
        f"install it with: {install_command()}"
    )


def is_agents_module(name: str) -> bool:
    """Whether the dotted module ``name`` belongs to the agents distribution."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] != _ROOT:
        return False
    if parts[1] == "cli":
        return len(parts) > 2 and parts[2] in AGENTS_CLI_MODULES
    return parts[1] in AGENTS_PACKAGES


def is_installed(name: str) -> bool:
    """Whether the dotted module ``name`` can be imported (it is found, not imported)."""
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@contextmanager
def needs_agents(what: str) -> Iterator[None]:
    """Run an import of an agents module; a missing one raises :class:`AgentsNotInstalled`.

    ``what`` names the feature (``"the card endpoint"``).  An import error of anything else, a
    third-party dependency of an installed agents module included, passes through unchanged.
    """
    try:
        yield
    except AgentsNotInstalled:
        raise
    except ModuleNotFoundError as exc:
        if not exc.name or not is_agents_module(exc.name):
            raise
        raise AgentsNotInstalled(agents_message(what), name=exc.name) from None
