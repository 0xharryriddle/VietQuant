"""Fail closed if the development distributions contain unexpected file paths.

VietQuant ships two distributions built from one source tree: ``vietquant`` (the quant core,
``pyproject.toml``) and ``vietquant-agents`` (``packages/vietquant-agents``, which installs the
card, agent, media and product packages listed in its build hook into the same ``vietquant/``
directory).  The expected contents are derived, not listed: ``git ls-files`` (tracked plus
untracked and not ignored files) filtered by the ``[tool.hatch.build]`` include and exclude rules
of the core's ``pyproject.toml``, and by the hook's package list for the agents distribution.
Each wheel and each sdist must equal its derived set exactly, the two wheels must share no file,
and together they must hold every file of ``src/vietquant``.  On top of that every member must be
a regular file, appear once under one root, carry a safe canonical path, stay under a size cap and
avoid secret-looking or cache names.
"""

from __future__ import annotations

import argparse
import configparser
import fnmatch
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

PACKAGE = "vietquant"
CORE = "vietquant"
AGENTS = "vietquant-agents"
DISTRIBUTIONS = (CORE, AGENTS)
ROOT = Path(__file__).resolve().parents[1]
# The agents distribution's project directory, relative to the repository root.
AGENTS_DIR = "packages/vietquant-agents"
# Files hatch adds to the sdist that no include rule names.
SDIST_GENERATED_FILES = (".gitignore", "PKG-INFO")
# The wheel's metadata directory of the core, relative to ``<name>-<version>.dist-info``.  A
# distribution without console scripts has no ``entry_points.txt``.
DIST_INFO_FILES = (
    "METADATA",
    "WHEEL",
    "entry_points.txt",
    "RECORD",
    "licenses/LICENSE",
    "licenses/NOTICE",
)
# Largest accepted member, in bytes.  The biggest shipped file is below 0.5 MB.
MAX_MEMBER_BYTES = 2 * 1024 * 1024
# Path components or suffixes that never belong in an archive.
FORBIDDEN_COMPONENTS = ("__pycache__", ".git", ".venv", ".env", ".env.*")
FORBIDDEN_SUFFIXES = (".db", ".key", ".pem", ".pyc", ".sqlite", ".sqlite3")


def _stem(dist: str) -> str:
    """The name in archive file names: ``vietquant_agents`` for ``vietquant-agents``."""
    return dist.replace("-", "_")


def project_dir(root: Path = ROOT, dist: str = CORE) -> Path:
    return root if dist == CORE else root / AGENTS_DIR


def load_pyproject(root: Path = ROOT, dist: str = CORE) -> dict:
    with (project_dir(root, dist) / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def project_version(root: Path = ROOT, dist: str = CORE) -> str:
    return str(load_pyproject(root, dist)["project"]["version"])


def check_versions(root: Path = ROOT) -> str:
    """Both projects carry one version, and each pins the other to it; returns the version."""
    version = project_version(root)
    if project_version(root, AGENTS) != version:
        raise ValueError(
            f"{AGENTS} is version {project_version(root, AGENTS)}, {CORE} is {version}"
        )
    core, agents = load_pyproject(root)["project"], load_pyproject(root, AGENTS)["project"]
    if core.get("optional-dependencies", {}).get("agents") != [f"{AGENTS}=={version}"]:
        raise ValueError(f"the agents extra of {CORE} must be exactly [{AGENTS}=={version}]")
    if agents.get("dependencies") != [f"{CORE}=={version}"]:
        raise ValueError(f"{AGENTS} must depend on exactly {CORE}=={version}")
    return version


def tracked_files(root: Path = ROOT) -> list[str]:
    """Files git tracks or would add (untracked, not ignored) that exist on disk."""
    try:
        out = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"Cannot list the files of {root}: the artifact check needs a git checkout"
        ) from exc
    names = sorted({n.decode() for n in out.split(b"\0") if n})
    return [n for n in names if (root / n).is_file()]


def _check_pattern(pattern: str) -> None:
    body = pattern[1:] if pattern.startswith("/") else pattern
    if (
        not body
        or "!" in pattern
        or "**" in pattern
        or (not pattern.startswith("/") and "/" in body)
    ):
        raise ValueError(f"Unsupported hatch pattern: {pattern!r}")


def _matches(rel: str, pattern: str) -> bool:
    """Anchored ``/path`` prefixes and unanchored per-component globs, as pyproject.toml uses."""
    _check_pattern(pattern)
    if pattern.startswith("/"):
        prefix = pattern[1:].rstrip("/")
        return rel == prefix or rel.startswith(prefix + "/")
    return any(fnmatch.fnmatchcase(part, pattern) for part in rel.split("/"))


def _hook_sources(root: Path, files: list[str], dist: str) -> set[str]:
    """Repository paths the agents build hook copies in: the listed packages (a directory or a
    ``<name>.py`` module of ``src/vietquant``) and the listed ``cli`` modules."""
    hook = load_pyproject(root, dist)["tool"]["hatch"]["build"]["hooks"]["custom"]
    base = "src/vietquant"
    wanted: set[str] = set()
    for name in hook["packages"]:
        found = {f for f in files if f.startswith(f"{base}/{name}/") or f == f"{base}/{name}.py"}
        if not found:
            raise ValueError(f"The build hook lists package {name!r}, which has no files")
        wanted |= found
    for name in hook["cli-modules"]:
        path = f"{base}/cli/{name}.py"
        if path not in files:
            raise ValueError(f"The build hook lists cli module {name!r}, which does not exist")
        wanted.add(path)
    return wanted


def expected_sdist_files(
    root: Path = ROOT, files: list[str] | None = None, dist: str = CORE
) -> set[str]:
    """Paths relative to the sdist root."""
    listed = tracked_files(root) if files is None else files
    sdist = load_pyproject(root, dist)["tool"]["hatch"]["build"]["targets"]["sdist"]
    include, exclude = sdist["include"], sdist.get("exclude", [])
    own = listed
    extra: set[str] = set()
    if dist != CORE:
        prefix = AGENTS_DIR + "/"
        own = [f[len(prefix) :] for f in listed if f.startswith(prefix)]
        extra = _hook_sources(root, listed, dist)
    chosen = {
        rel
        for rel in own
        if any(_matches(rel, p) for p in include) and not any(_matches(rel, p) for p in exclude)
    }
    return {*chosen, *extra, *SDIST_GENERATED_FILES}


def expected_wheel_package_files(
    root: Path = ROOT, files: list[str] | None = None, dist: str = CORE
) -> set[str]:
    """Paths relative to the wheel root: the package directory named by the wheel target (minus
    its ``exclude`` rules), or the files the agents build hook copies in."""
    listed = tracked_files(root) if files is None else files
    if dist != CORE:
        return {f[len("src/") :] for f in _hook_sources(root, listed, dist)}
    wheel = load_pyproject(root)["tool"]["hatch"]["build"]["targets"]["wheel"]
    exclude = wheel.get("exclude", [])
    out: set[str] = set()
    for package in wheel["packages"]:
        base = PurePosixPath(package)
        for rel in listed:
            path = PurePosixPath(rel)
            if path.is_relative_to(base) and not any(_matches(rel, p) for p in exclude):
                out.add(str(PurePosixPath(base.name) / path.relative_to(base)))
    return out


def dist_info_files(root: Path = ROOT, dist: str = CORE) -> tuple[str, ...]:
    """The metadata files of the wheel; ``entry_points.txt`` only with console scripts."""
    if load_pyproject(root, dist)["project"].get("scripts"):
        return DIST_INFO_FILES
    return tuple(name for name in DIST_INFO_FILES if name != "entry_points.txt")


def expected_wheel_files(
    root: Path = ROOT, files: list[str] | None = None, dist: str = CORE
) -> set[str]:
    info = f"{_stem(dist)}-{project_version(root, dist)}.dist-info"
    return {
        *expected_wheel_package_files(root, files, dist),
        *(f"{info}/{name}" for name in dist_info_files(root, dist)),
    }


def _safe_parts(name: str) -> tuple[str, ...]:
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or path.as_posix() != name
    ):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path.parts


def _check_member(name: str, size: int) -> None:
    parts = _safe_parts(name)
    for part in parts:
        if any(fnmatch.fnmatchcase(part, pattern) for pattern in FORBIDDEN_COMPONENTS):
            raise ValueError(f"Forbidden archive path: {name!r}")
    if parts[-1].endswith(FORBIDDEN_SUFFIXES):
        raise ValueError(f"Forbidden archive path: {name!r}")
    if size > MAX_MEMBER_BYTES:
        raise ValueError(f"Archive member over the {MAX_MEMBER_BYTES} byte cap: {name!r}")


def _compare(kind: str, names: set[str], expected: set[str]) -> None:
    if names != expected:
        raise ValueError(
            f"Unexpected {kind} files: missing={sorted(expected - names)}, "
            f"extra={sorted(names - expected)}"
        )


def _check_entry_points(text: str, scripts: dict[str, str]) -> None:
    parser = configparser.ConfigParser(delimiters=("=",))
    parser.read_string(text)
    found = dict(parser["console_scripts"]) if parser.has_section("console_scripts") else {}
    if {k: v.strip() for k, v in found.items()} != scripts:
        raise ValueError(f"Unexpected console scripts in entry_points.txt: {found}")


def validate_wheel(path: Path, root: Path = ROOT, dist: str = CORE) -> int:
    pyproject = load_pyproject(root, dist)
    version = str(pyproject["project"]["version"])
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        for member in members:
            if member.orig_filename != member.filename:
                raise ValueError("Unsafe wheel path: original name differs from normalized name")
        names = [member.filename for member in members]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate wheel paths")
        # ZipFile.open compares the local header's raw decoded name to the central name.
        # Opening checks that consistency without extracting or reading member contents.
        for member in members:
            with archive.open(member):
                pass
            if member.is_dir() or member.external_attr >> 28 not in (0, 0o10):
                raise ValueError(f"Non-regular wheel member: {member.filename!r}")
            _check_member(member.filename, member.file_size)
        info = f"{_stem(dist)}-{version}.dist-info"
        _compare("wheel", set(names), expected_wheel_files(root, dist=dist))
        roots = {_safe_parts(n)[0] for n in names}
        if roots != {PACKAGE, info}:
            raise ValueError(f"Unexpected wheel top-level entries: {sorted(roots)}")
        metadata = archive.read(f"{info}/METADATA").decode()
        lines = f"\n{metadata}"
        if f"\nName: {dist}\n" not in lines:
            raise ValueError(f"Wheel METADATA is not the metadata of {dist}")
        if f"\nVersion: {version}\n" not in lines:
            raise ValueError(f"Wheel METADATA does not carry version {version}")
        required = {
            line.removeprefix("Requires-Dist: ")
            for line in metadata.splitlines()
            if line.startswith("Requires-Dist: ") and "extra ==" not in line
        }
        if required != set(pyproject["project"].get("dependencies", [])):
            raise ValueError(f"Unexpected dependencies in wheel METADATA: {sorted(required)}")
        scripts = dict(pyproject["project"].get("scripts", {}))
        if scripts:
            _check_entry_points(archive.read(f"{info}/entry_points.txt").decode(), scripts)
    return len(names)


def validate_sdist(path: Path, root: Path = ROOT, dist: str = CORE) -> int:
    with tarfile.open(path, "r:gz") as archive:
        files = archive.getmembers()
    names = [m.name for m in files]
    if len(names) != len(set(names)) or any(not m.isfile() for m in files):
        raise ValueError("Duplicate paths or non-regular sdist members")
    parts = [_safe_parts(name) for name in names]
    roots = {p[0] for p in parts}
    expected_root = f"{_stem(dist)}-{project_version(root, dist)}"
    if roots != {expected_root}:
        raise ValueError(f"Expected one sdist root {expected_root!r}; got {sorted(roots)}")
    for member, part in zip(files, parts, strict=True):
        if len(part) < 2:
            raise ValueError(f"Unexpected sdist root entry: {member.name!r}")
        _check_member("/".join(part[1:]), member.size)
    _compare("sdist", {"/".join(p[1:]) for p in parts}, expected_sdist_files(root, dist=dist))
    return len(names)


def validate_split(core_wheel: Path, agents_wheel: Path, root: Path = ROOT) -> int:
    """The two wheels install disjoint files, and together every file of ``src/vietquant``."""
    members: list[set[str]] = []
    for path in (core_wheel, agents_wheel):
        with zipfile.ZipFile(path) as archive:
            members.append({n for n in archive.namelist() if n.startswith(PACKAGE + "/")})
    shared = members[0] & members[1]
    if shared:
        raise ValueError(f"Files in both wheels: {sorted(shared)}")
    source = {f[len("src/") :] for f in tracked_files(root) if f.startswith("src/vietquant/")}
    _compare("combined wheel", members[0] | members[1], source)
    return len(source)


def _find(directory: Path, suffix: str, dist: str) -> Path:
    prefix = _stem(dist) + "-"
    found = [p for p in directory.glob(f"{prefix}*{suffix}") if p.name[len(prefix)].isdigit()]
    if len(found) != 1:
        raise ValueError(f"Expected one {dist} {suffix} in {directory}; got {len(found)}")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    version = check_versions()
    stray = sorted(
        p.name
        for p in (*directory.glob("*.whl"), *directory.glob("*.tar.gz"))
        if not p.name.startswith(tuple(_stem(d) + "-" for d in DISTRIBUTIONS))
    )
    if stray:
        raise ValueError(f"Unexpected archives in {directory}: {stray}")
    counts = []
    wheels = {}
    for dist in DISTRIBUTIONS:
        wheels[dist] = _find(directory, ".whl", dist)
        sdist = _find(directory, ".tar.gz", dist)
        counts.append(
            f"{dist}: wheel={validate_wheel(wheels[dist], dist=dist)}, "
            f"sdist={validate_sdist(sdist, dist=dist)}"
        )
    total = validate_split(wheels[CORE], wheels[AGENTS])
    print(
        f"Archive contents match the repository rules at {version} ({'; '.join(counts)}); "
        f"the two wheels share no file and together hold all {total} files of src/vietquant"
    )


if __name__ == "__main__":
    main()
