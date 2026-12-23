"""The core wheel alone: every command is listed, and one that needs vietquant-agents says so.

Runs in an environment with only the ``vietquant`` wheel installed.  Takes the repository root as
its only argument.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from importlib import resources
from pathlib import Path

root = Path(sys.argv[1])
CLI = Path(sys.executable).with_name("vietquant")
AGENTS_COMMANDS = (
    "agent", "ask", "card", "evalbench", "evals", "learn", "marketplace", "mcp", "news",
    "product", "publish", "recipes", "registry", "studio", "training", "video",
)  # fmt: skip
CORE_COMMANDS = ("doctor", "lab", "backtest", "data", "fund", "hft", "live", "serve", "bot", "feed")
# The wheel is installed from a file, so its install record names no commit: the hint installs
# both distributions from ``main``, never from a release tag (v0.4.0 has no agents subdirectory).
MAIN = "git+https://github.com/0xharryriddle/VietQuant.git@main"
INSTALL = (
    f'pip install "vietquant @ {MAIN}" '
    f'"vietquant-agents @ {MAIN}#subdirectory=packages/vietquant-agents"'
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"core-only smoke: {message}")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(CLI), *args], capture_output=True, text=True, timeout=300)


def _hint(result: subprocess.CompletedProcess[str], what: str) -> None:
    lines = result.stderr.strip().splitlines()
    _require(result.returncode == 2, f"{what}: exit {result.returncode}, wanted 2")
    _require(not result.stdout, f"{what}: printed to stdout")
    _require(len(lines) == 1, f"{what}: wanted one line, got {lines}")
    _require(
        lines[0].startswith("vietquant: error: ")
        and "vietquant-agents" in lines[0]
        and lines[0].endswith(f"install it with: {INSTALL}"),
        f"{what}: the line does not name the distribution and the install command: {lines[0]}",
    )


def main() -> None:
    package = resources.files("vietquant")
    for name in ("card", "studio", "mcp", "evals", "training"):
        _require(not package.joinpath(name).is_dir(), f"{name} is in the core wheel")
    _require(importlib.util.find_spec("vietquant.sshsig") is None, "sshsig is in the core wheel")

    listing = _cli("--help")
    _require(listing.returncode == 0, "--help failed")
    rows: dict[str, str] = {}
    current = ""
    for line in listing.stdout.splitlines():
        if line.startswith("    ") and not line.startswith("     "):
            current = line.split()[0]
            rows[current] = line
        elif current and line.startswith("     ") and line.strip():
            rows[current] += " " + line.strip()  # a help text wrapped onto the next line
        else:
            current = ""
    for name in CORE_COMMANDS:
        _require(name in rows, f"--help does not list {name}")
        _require("vietquant-agents" not in rows[name], f"--help marks the core command {name}")
    for name in AGENTS_COMMANDS:
        _require(name in rows, f"--help does not list {name}")
        _require(rows[name].endswith("[needs vietquant-agents]"), f"--help does not mark {name}")

    _hint(_cli("studio", "--help"), "studio --help")
    _hint(_cli("card", "show", "none.json"), "card show")
    _hint(_cli("feed", "sign", "feed.jsonl", "--key", "none"), "feed sign")
    _require(_cli("feed", "tail", "--help").returncode == 0, "feed tail --help failed")
    config = root / "examples" / "lab" / "backtest_trend.json"
    _hint(_cli("lab", "backtest", str(config), "--card", "card.html"), "lab backtest --card")
    _require(not Path("card.html").exists(), "lab wrote a card without vietquant-agents")
    _require(_cli("doctor").returncode == 0, "doctor failed")
    layers = _cli("layers", "check")
    _require(layers.returncode == 0, f"layers check failed: {layers.stdout}{layers.stderr}")

    import vietquant

    _require(bool(vietquant.__version__), "import vietquant failed")
    try:
        vietquant.card  # noqa: B018
    except ModuleNotFoundError as exc:
        _require("vietquant-agents" in str(exc), f"vietquant.card: {exc}")
    else:
        raise SystemExit("core-only smoke: vietquant.card resolved without vietquant-agents")
    print("Core wheel alone: commands listed, agents hint exits 2 with one line: OK")


if __name__ == "__main__":
    main()
