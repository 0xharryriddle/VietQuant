"""The release version is written in several places; they must all say what pyproject.toml says."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
SEMVER = r"(\d+\.\d+\.\d+(?:[a-z]+\d*)?)"

# (file, regex with the version as group 1): each must match at least once
AGENTS = ROOT / "packages" / "vietquant-agents"
PLACES = [
    ("CITATION.cff", rf"^version: {SEMVER}$"),
    ("packages/vietquant-agents/pyproject.toml", rf'^version = "{SEMVER}"$'),
    ("packages/vietquant-agents/pyproject.toml", rf'^dependencies = \["vietquant=={SEMVER}"\]$'),
    ("packages/vietquant-agents/README.md", rf"VietQuant\.git@v{SEMVER}"),
    ("pyproject.toml", rf'^agents = \["vietquant-agents=={SEMVER}"\]$'),
    ("r/vietquant/DESCRIPTION", rf"^Version: {SEMVER}$"),
    ("r/vietquant/R/zzz.R", rf"VietQuant\.git@v{SEMVER}"),
    ("r/vietquant/man/vq_install.Rd", rf"VietQuant\.git@v{SEMVER}"),
    ("docs/r.md", rf"VietQuant@v{SEMVER}"),
    ("docs/r.md", rf"vietquant\[data\] {SEMVER}"),
    ("README.md", rf"current release is \[{SEMVER}\]"),
    ("README.md", rf"download/v[\d.]+/vietquant-{SEMVER}-py3-none-any\.whl"),
    ("README.md", rf"current release is `{SEMVER}`"),
    ("README.vi.md", rf"hiện tại là \[{SEMVER}\]"),
    ("README.vi.md", rf"download/v[\d.]+/vietquant-{SEMVER}-py3-none-any\.whl"),
    ("README.vi.md", rf"hiện tại là `{SEMVER}`"),
    ("SECURITY.md", rf"currently {SEMVER}\)"),
    ("docs/getting-started.md", rf"current release is \[{SEMVER}\]"),
    ("docs/getting-started.md", rf"download/v[\d.]+/vietquant-{SEMVER}-py3-none-any\.whl"),
    (
        "docs/getting-started.md",
        rf'"vietquant @ git\+https://github\.com/0xharryriddle/VietQuant\.git@v{SEMVER}"',
    ),
    ("docs/deployment.md", rf'\{{"version":"{SEMVER}"'),
    ("src/vietquant/__init__.py", rf"pre-1\.0 \(``{SEMVER}``\)"),
]
# anywhere in the shipped docs, a release tag or release asset names the current version
TAGGED = re.compile(rf"(?:@v|releases/tag/v|releases/download/v){SEMVER}")


@pytest.mark.parametrize(
    ("name", "pattern"), PLACES, ids=[f"{n}:{i}" for i, (n, _) in enumerate(PLACES)]
)
def test_version_is_the_pyproject_version(name: str, pattern: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    found = re.findall(pattern, text, re.M)
    assert found, f"{name}: no longer matches /{pattern}/ (reworded? update the test)"
    assert set(found) == {VERSION}, (
        f"{name} says {sorted(set(found))}, pyproject.toml says {VERSION}"
    )


def test_every_release_tag_or_asset_link_names_the_current_version() -> None:
    files = [
        *ROOT.glob("README*.md"),
        *ROOT.glob("*.md"),
        AGENTS / "README.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "r").rglob("*"),
        ROOT / "CITATION.cff",
    ]
    stale = []
    for path in sorted({p for p in files if p.is_file()}):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for match in TAGGED.finditer(text):
            if match.group(1) != VERSION and path.name != "CHANGELOG.md":
                stale.append(f"{path.relative_to(ROOT)}: {match.group(0)}")
    assert not stale, "\n".join(stale)
