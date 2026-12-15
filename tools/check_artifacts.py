"""Fail closed if the development distributions contain unexpected file paths.

The expected contents are derived, not listed: ``git ls-files`` (tracked plus untracked and not
ignored files) filtered by the ``[tool.hatch.build]`` include and exclude rules of
``pyproject.toml``.  The wheel and the sdist must equal the derived set exactly.  On top of that
every member must be a regular file, appear once under one root, carry a safe canonical path, stay
under a size cap and avoid secret-looking or cache names.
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
ROOT = Path(__file__).resolve().parents[1]
# Files hatch adds to the sdist that no include rule names.
SDIST_GENERATED_FILES = (".gitignore", "PKG-INFO")
# The wheel's metadata directory, relative to ``<name>-<version>.dist-info``.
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


def load_pyproject(root: Path = ROOT) -> dict:
    with (root / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def project_version(root: Path = ROOT) -> str:
    return str(load_pyproject(root)["project"]["version"])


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


def expected_sdist_files(root: Path = ROOT, files: list[str] | None = None) -> set[str]:
    """Paths relative to the sdist root."""
    sdist = load_pyproject(root)["tool"]["hatch"]["build"]["targets"]["sdist"]
    include, exclude = sdist["include"], sdist.get("exclude", [])
    chosen = {
        rel
        for rel in (tracked_files(root) if files is None else files)
        if any(_matches(rel, p) for p in include) and not any(_matches(rel, p) for p in exclude)
    }
    return {*chosen, *SDIST_GENERATED_FILES}


def expected_wheel_package_files(root: Path = ROOT, files: list[str] | None = None) -> set[str]:
    """Paths relative to the wheel root: the package directory named by the wheel target."""
    wheel = load_pyproject(root)["tool"]["hatch"]["build"]["targets"]["wheel"]
    out: set[str] = set()
    for package in wheel["packages"]:
        base = PurePosixPath(package)
        for rel in tracked_files(root) if files is None else files:
            path = PurePosixPath(rel)
            if path.is_relative_to(base):
                out.add(str(PurePosixPath(base.name) / path.relative_to(base)))
    return out


def expected_wheel_files(root: Path = ROOT, files: list[str] | None = None) -> set[str]:
    version = project_version(root)
    info = f"{PACKAGE}-{version}.dist-info"
    return {
        *expected_wheel_package_files(root, files),
        *(f"{info}/{name}" for name in DIST_INFO_FILES),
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


def validate_wheel(path: Path, root: Path = ROOT) -> int:
    pyproject = load_pyproject(root)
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
        info = f"{PACKAGE}-{version}.dist-info"
        _compare("wheel", set(names), expected_wheel_files(root))
        roots = {_safe_parts(n)[0] for n in names}
        if roots != {PACKAGE, info}:
            raise ValueError(f"Unexpected wheel top-level entries: {sorted(roots)}")
        metadata = archive.read(f"{info}/METADATA").decode()
        if f"\nVersion: {version}\n" not in f"\n{metadata}":
            raise ValueError(f"Wheel METADATA does not carry version {version}")
        _check_entry_points(
            archive.read(f"{info}/entry_points.txt").decode(),
            dict(pyproject["project"].get("scripts", {})),
        )
    return len(names)


def validate_sdist(path: Path, root: Path = ROOT) -> int:
    with tarfile.open(path, "r:gz") as archive:
        files = archive.getmembers()
    names = [m.name for m in files]
    if len(names) != len(set(names)) or any(not m.isfile() for m in files):
        raise ValueError("Duplicate paths or non-regular sdist members")
    parts = [_safe_parts(name) for name in names]
    roots = {p[0] for p in parts}
    expected_root = f"{PACKAGE}-{project_version(root)}"
    if roots != {expected_root}:
        raise ValueError(f"Expected one sdist root {expected_root!r}; got {sorted(roots)}")
    for member, part in zip(files, parts, strict=True):
        if len(part) < 2:
            raise ValueError(f"Unexpected sdist root entry: {member.name!r}")
        _check_member("/".join(part[1:]), member.size)
    _compare("sdist", {"/".join(p[1:]) for p in parts}, expected_sdist_files(root))
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    wheels = list(directory.glob("*.whl"))
    sdists = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError(f"Expected one wheel and one sdist; got {len(wheels)} and {len(sdists)}")
    wheel_count = validate_wheel(wheels[0])
    sdist_count = validate_sdist(sdists[0])
    print(f"Archive contents match the repository rules: wheel={wheel_count}, sdist={sdist_count}")


if __name__ == "__main__":
    main()
