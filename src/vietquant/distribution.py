"""The two distributions of the one ``vietquant`` package: the quant core and the agents stack.

``pip install vietquant`` ships the quant core.  ``pip install vietquant-agents`` adds the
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

from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

__all__ = [
    "AGENTS_CLI_MODULES",
    "AGENTS_DISTRIBUTION",
    "AGENTS_PACKAGES",
    "AgentsNotInstalled",
    "agents_message",
    "install_command",
    "is_agents_module",
    "is_installed",
    "needs_agents",
]

AGENTS_DISTRIBUTION = "vietquant-agents"
_REPOSITORY = "https://github.com/0xharryriddle/VietQuant.git"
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

_ROOT = "vietquant"


class AgentsNotInstalled(ModuleNotFoundError):
    """A feature needs a module of the ``vietquant-agents`` distribution, which is not installed."""


def install_command() -> str:
    """The ``pip`` command that installs the agents distribution at the installed core's release.

    Neither distribution is on PyPI yet, so the command names the GitHub release (the tag of the
    installed core, or the latest ``main`` when the core's version is unknown).
    """
    try:
        ref = f"@v{version('vietquant')}"
    except PackageNotFoundError:
        ref = ""
    return (
        f'pip install "{AGENTS_DISTRIBUTION} @ git+{_REPOSITORY}{ref}#subdirectory={_SUBDIRECTORY}"'
    )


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
