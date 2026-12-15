"""Check the real archive admission path with deliberately malformed archives.

The expected contents are derived from the repository (``git ls-files`` filtered by the hatch
rules of ``pyproject.toml``), so a new module, test or example needs no edit here.  Independent
sanity assertions below pin the rules themselves.
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
SDIST_ROOT = f"vietquant-{VERSION}"
INFO = f"vietquant-{VERSION}.dist-info"


def _in_git_checkout() -> bool:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return out.strip() == "true"


needs_git = pytest.mark.skipif(not _in_git_checkout(), reason="needs a git checkout")


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    script = REPO / "tools" / "check_artifacts.py"
    spec = importlib.util.spec_from_file_location("vietquant_artifact_checker", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load artifact checker")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wheel_files(checker: ModuleType) -> tuple[str, ...]:
    return tuple(sorted(checker.expected_wheel_files()))


@pytest.fixture(scope="module")
def sdist_files(checker: ModuleType) -> tuple[str, ...]:
    return tuple(sorted(checker.expected_sdist_files()))


def _wheel_contents(names: list[str] | tuple[str, ...]) -> dict[str, bytes]:
    data = {name: b"synthetic" for name in names}
    if f"{INFO}/METADATA" in data:
        data[f"{INFO}/METADATA"] = (
            f"Metadata-Version: 2.4\nName: vietquant\nVersion: {VERSION}\n".encode()
        )
    if f"{INFO}/entry_points.txt" in data:
        data[f"{INFO}/entry_points.txt"] = b"[console_scripts]\nvietquant = vietquant.cli:main\n"
    return data


def write_wheel(path: Path, names: list[str] | tuple[str, ...]) -> None:
    """Write synthetic entries without extraction; the archive is not installable."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in _wheel_contents(names).items():
            archive.writestr(name, content)


def write_sdist(path: Path, names: list[str], *, size: int = 9) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            item = tarfile.TarInfo(name)
            item.size = size
            archive.addfile(item, io.BytesIO(b"x" * size))


def write_synthetic_archive(path: Path, names: list[str] | tuple[str, ...]) -> None:
    if path.suffix == ".whl":
        write_wheel(path, names)
    else:
        write_sdist(path, list(names))


def sdist_names(files: tuple[str, ...], *, without: str | None = None) -> list[str]:
    return [f"{SDIST_ROOT}/{name}" for name in files if name != without]


def sample(names: tuple[str, ...], prefix: str) -> list[str]:
    """First, middle and last file under ``prefix``: enough to catch an off-by-one in a rule."""
    chosen = [n for n in names if n.startswith(prefix)]
    assert len(chosen) >= 3, prefix
    return [chosen[0], chosen[len(chosen) // 2], chosen[-1]]


# --- the derivation rules ---------------------------------------------------------------------


@needs_git
def test_derived_wheel_set_is_the_package_plus_dist_info(
    wheel_files: tuple[str, ...], checker: ModuleType
) -> None:
    package = [n for n in wheel_files if n.startswith("vietquant/")]
    assert len(package) + len(checker.DIST_INFO_FILES) == len(wheel_files)
    assert len(package) > 500
    for name in (
        "vietquant/__init__.py",
        "vietquant/py.typed",
        "vietquant/viz/assets/dashboard.js",
        "vietquant/viz/assets/dashboard.css",
        "vietquant/app/static/index.html",
        "vietquant/app/static/app.js",
        "vietquant/app/static/app.css",
        f"{INFO}/licenses/LICENSE",
        f"{INFO}/licenses/NOTICE",
    ):
        assert name in wheel_files
    assert not any(n.startswith(("tests/", "tools/", "examples/", "r/")) for n in wheel_files)


@needs_git
def test_derived_sdist_set_follows_the_hatch_rules(sdist_files: tuple[str, ...]) -> None:
    for name in (
        "src/vietquant/__init__.py",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
        "PKG-INFO",
        ".gitignore",
        "tests/test_artifacts.py",
        "tools/check_artifacts.py",
        "examples/data/bars_clean.csv",
        "examples/notebooks/01_data_to_backtest.ipynb",
    ):
        assert name in sdist_files
    # local-runner tests need verify.sh, which the sdist does not ship
    for name in (
        "verify.sh",
        "tests/test_verify_preflight.py",
        "tests/test_verify_execution_guard.py",
    ):
        assert name not in sdist_files
    assert not any(n.startswith(("r/", "docs/", "rust/", "public/")) for n in sdist_files)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in sdist_files)


def test_rules_select_by_include_and_exclude(checker: ModuleType) -> None:
    files = [
        "src/vietquant/a.py",
        "src/other/b.py",
        "tests/test_x.py",
        "tests/test_verify_preflight.py",
        "tests/__pycache__/x.pyc",
        "docs/index.md",
        "verify.sh",
        "pyproject.toml",
    ]
    sdist = checker.expected_sdist_files(files=files)
    assert sdist == {
        "src/vietquant/a.py",
        "tests/test_x.py",
        "pyproject.toml",
        *checker.SDIST_GENERATED_FILES,
    }
    assert checker.expected_wheel_package_files(files=files) == {"vietquant/a.py"}


@pytest.mark.parametrize("pattern", ["a/**/b", "!x", "docs/x", "/"])
def test_unsupported_patterns_fail_closed(checker: ModuleType, pattern: str) -> None:
    with pytest.raises(ValueError, match="Unsupported hatch pattern"):
        checker._matches("docs/x", pattern)


def test_version_comes_from_pyproject(checker: ModuleType) -> None:
    assert checker.project_version() == VERSION


# --- wheel -------------------------------------------------------------------------------------


@needs_git
@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_canonical_complete_archive_is_accepted(
    tmp_path: Path,
    checker: ModuleType,
    wheel_files: tuple[str, ...],
    sdist_files: tuple[str, ...],
    kind: str,
) -> None:
    if kind == "wheel":
        path = tmp_path / "valid.whl"
        names: list[str] = list(wheel_files)
        validate = checker.validate_wheel
    else:
        path = tmp_path / "valid.tar.gz"
        names = sdist_names(sdist_files)
        validate = checker.validate_sdist
    write_synthetic_archive(path, names)
    assert validate(path) == len(names)


@needs_git
def test_wheel_rejects_unexpected_file(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    wheel = tmp_path / "bad.whl"
    write_wheel(wheel, [*wheel_files, "private/credentials.txt"])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(wheel)


@needs_git
@pytest.mark.parametrize(
    "stray",
    [
        "vietquant.py",
        "vq_core.py",
        "setup.py",
        "vietquant_x/__init__.py",
        "r/vietquant/DESCRIPTION",
        "vietquant/r/vietquant/NAMESPACE",
    ],
)
def test_wheel_rejects_any_stray_file(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...], stray: str
) -> None:
    wheel = tmp_path / "stray.whl"
    write_wheel(wheel, [*wheel_files, stray])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(wheel)


@needs_git
@pytest.mark.parametrize(
    "where", ["package-first", "package-middle", "package-last", "package-data"]
)
def test_wheel_rejects_a_missing_package_file(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...], where: str
) -> None:
    package = [n for n in wheel_files if n.startswith("vietquant/")]
    missing = {
        "package-first": package[0],
        "package-middle": package[len(package) // 2],
        "package-last": package[-1],
        "package-data": "vietquant/py.typed",
    }[where]
    path = tmp_path / "incomplete.whl"
    write_wheel(path, [n for n in wheel_files if n != missing])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(path)


@needs_git
@pytest.mark.parametrize(
    "name",
    ["METADATA", "WHEEL", "entry_points.txt", "RECORD", "licenses/LICENSE", "licenses/NOTICE"],
)
def test_wheel_rejects_missing_dist_info_file(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...], name: str
) -> None:
    path = tmp_path / "no-info.whl"
    write_wheel(path, [n for n in wheel_files if n != f"{INFO}/{name}"])
    with pytest.raises((ValueError, KeyError)):
        checker.validate_wheel(path)


@needs_git
def test_wheel_rejects_a_second_dist_info(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    path = tmp_path / "two-info.whl"
    write_wheel(path, [*wheel_files, "vietquant-0.0.1.dist-info/METADATA"])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(path)


@needs_git
def test_wheel_rejects_a_metadata_version_that_differs_from_pyproject(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    path = tmp_path / "version.whl"
    contents = _wheel_contents(wheel_files)
    contents[f"{INFO}/METADATA"] = b"Metadata-Version: 2.4\nName: vietquant\nVersion: 9.9.9\n"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="METADATA"):
        checker.validate_wheel(path)


@needs_git
def test_wheel_rejects_entry_points_that_differ_from_pyproject(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    path = tmp_path / "scripts.whl"
    contents = _wheel_contents(wheel_files)
    contents[f"{INFO}/entry_points.txt"] = b"[console_scripts]\nvietquant = evil.module:main\n"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="console scripts"):
        checker.validate_wheel(path)


@needs_git
def test_wheel_rejects_a_symlink_member(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    path = tmp_path / "link.whl"
    contents = _wheel_contents(wheel_files)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in contents.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (0o120777 if name == "vietquant/__init__.py" else 0o100644) << 16
            archive.writestr(info, data)
    with pytest.raises(ValueError, match="Non-regular"):
        checker.validate_wheel(path)


@needs_git
def test_wheel_rejects_raw_name_truncation_and_header_mismatch_samples(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    """Mutate actual ZIP header bytes; ZipInfo creation alone truncates NUL names."""
    for variant in ("nul_both", "nul_central", "nul_local", "local_mismatch"):
        path = tmp_path / f"{variant}.whl"
        target = b"vietquant/live.py"
        if variant in {"nul_both", "nul_central"}:
            original = target + b"_BAD"
            replacement = target + b"\x00BAD"
            names = [n.replace(target.decode(), original.decode()) for n in wheel_files]
        else:
            original = target
            replacement = (
                b"vietquant/liv\x00.py" if variant == "nul_local" else b"vietquant/livX.py"
            )
            names = list(wheel_files)
        write_wheel(path, names)
        data = path.read_bytes()
        assert len(original) == len(replacement)
        assert data.count(original) == 2
        if variant == "nul_both":
            mutated = data.replace(original, replacement)
        elif variant == "nul_central":
            position = data.rindex(original)
            mutated = data[:position] + replacement + data[position + len(original) :]
        else:
            mutated = data.replace(original, replacement, 1)
        path.write_bytes(mutated)

        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("vietquant/live.py")
            if variant in {"nul_both", "nul_central"}:
                assert "\x00" in info.orig_filename and "\x00" not in info.filename
            else:
                assert info.orig_filename == "vietquant/live.py"
        with pytest.raises((ValueError, zipfile.BadZipFile)):
            checker.validate_wheel(path)


@needs_git
def test_wheel_rejects_literal_duplicate_path(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...]
) -> None:
    path = tmp_path / "duplicate.whl"
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in _wheel_contents(wheel_files).items():
                archive.writestr(name, data)
            archive.writestr(wheel_files[0], b"again")
    with pytest.raises(ValueError, match="Duplicate"):
        checker.validate_wheel(path)


# --- sdist -------------------------------------------------------------------------------------


def test_sdist_rejects_symlink(tmp_path: Path, checker: ModuleType) -> None:
    sdist = tmp_path / "bad.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        item = tarfile.TarInfo(f"{SDIST_ROOT}/README.md")
        item.type = tarfile.SYMTYPE
        item.linkname = "/sensitive"
        archive.addfile(item)
    with pytest.raises(ValueError, match="non-regular"):
        checker.validate_sdist(sdist)


def test_sdist_rejects_path_traversal(tmp_path: Path, checker: ModuleType) -> None:
    sdist = tmp_path / "bad.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        item = tarfile.TarInfo(f"{SDIST_ROOT}/../../outside")
        data = b"fixture"
        item.size = len(data)
        archive.addfile(item, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe archive path"):
        checker.validate_sdist(sdist)


@needs_git
def test_sdist_rejects_a_second_root(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...]
) -> None:
    path = tmp_path / "roots.tar.gz"
    write_sdist(path, [*sdist_names(sdist_files), "other-1.0/README.md"])
    with pytest.raises(ValueError, match="one sdist root"):
        checker.validate_sdist(path)


@needs_git
def test_sdist_rejects_a_root_with_another_version(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...]
) -> None:
    path = tmp_path / "version.tar.gz"
    write_sdist(
        path, [n.replace(SDIST_ROOT, "vietquant-9.9.9", 1) for n in sdist_names(sdist_files)]
    )
    with pytest.raises(ValueError, match="one sdist root"):
        checker.validate_sdist(path)


@needs_git
@pytest.mark.parametrize(
    "missing",
    [
        "LICENSE",
        "NOTICE",
        "PKG-INFO",
        "README.md",
        "pyproject.toml",
        "src/vietquant/__init__.py",
        "src/vietquant/py.typed",
        "tests/test_artifacts.py",
        "tools/check_artifacts.py",
        "tools/smoke/wheel_api.py",
        "examples/data/bars_dirty.csv",
        "examples/notebooks/01_data_to_backtest.ipynb",
    ],
)
def test_sdist_refuses_missing_shipped_file(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...], missing: str
) -> None:
    path = tmp_path / "missing.tar.gz"
    write_sdist(path, sdist_names(sdist_files, without=missing))
    with pytest.raises(ValueError, match="Unexpected sdist files"):
        checker.validate_sdist(path)


@needs_git
@pytest.mark.parametrize("prefix", ["src/vietquant/", "tests/", "examples/", "tools/"])
def test_sdist_rejects_a_missing_file_in_each_tree(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...], prefix: str
) -> None:
    for missing in sample(sdist_files, prefix):
        path = tmp_path / "incomplete.tar.gz"
        write_sdist(path, sdist_names(sdist_files, without=missing))
        with pytest.raises(ValueError, match="Unexpected sdist files"):
            checker.validate_sdist(path)


@needs_git
@pytest.mark.parametrize(
    "extra",
    [
        "tests/test_verify_preflight.py",
        "tests/test_verify_execution_guard.py",
        "verify.sh",
        "src/vq_core.py",
        "r/vietquant/DESCRIPTION",
        "r/vietquant/R/zzz.R",
        "examples/data/bars_dirty.parquet",
        "docs/index.md",
    ],
)
def test_sdist_refuses_unlisted_file(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...], extra: str
) -> None:
    path = tmp_path / "extra.tar.gz"
    write_sdist(path, [*sdist_names(sdist_files), f"{SDIST_ROOT}/{extra}"])
    with pytest.raises(ValueError, match="Unexpected sdist files"):
        checker.validate_sdist(path)


@needs_git
def test_sdist_rejects_literal_duplicate_path(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...]
) -> None:
    path = tmp_path / "duplicate.tar.gz"
    names = sdist_names(sdist_files)
    write_sdist(path, [*names, names[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        checker.validate_sdist(path)


# --- both --------------------------------------------------------------------------------------


@needs_git
@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("mode", ["add", "replace"])
@pytest.mark.parametrize("alias", ["double-slash", "middle-dot", "leading-dot", "root-slash"])
def test_archive_rejects_noncanonical_path_aliases(
    tmp_path: Path,
    checker: ModuleType,
    wheel_files: tuple[str, ...],
    sdist_files: tuple[str, ...],
    kind: str,
    mode: str,
    alias: str,
) -> None:
    if kind == "wheel":
        path = tmp_path / "alias.whl"
        names = list(wheel_files)
        target = "vietquant/live.py"
        validate = checker.validate_wheel
    else:
        path = tmp_path / "alias.tar.gz"
        names = sdist_names(sdist_files)
        target = f"{SDIST_ROOT}/src/vietquant/live.py"
        validate = checker.validate_sdist
    if alias == "double-slash":
        mutated = target.replace("/live.py", "//live.py")
    elif alias == "middle-dot":
        mutated = target.replace("/live.py", "/./live.py")
    elif alias == "leading-dot":
        mutated = f"./{target}"
    else:
        mutated = f"/{target}"
    assert mutated != target
    if mode == "replace":
        names.remove(target)
    names.append(mutated)
    write_synthetic_archive(path, names)
    with pytest.raises(ValueError):
        validate(path)


@needs_git
@pytest.mark.parametrize(
    "stray",
    [
        "vietquant/.env",
        "vietquant/.env.local",
        "vietquant/state.db",
        "vietquant/secret.key",
        "vietquant/__pycache__/live.cpython-311.pyc",
        "vietquant/cache.pyc",
    ],
)
def test_wheel_rejects_secret_and_cache_names_even_when_derived_as_expected(
    tmp_path: Path, checker: ModuleType, wheel_files: tuple[str, ...], stray: str
) -> None:
    path = tmp_path / "secret.whl"
    write_wheel(path, [*wheel_files, stray])
    with pytest.raises(ValueError, match="Forbidden archive path"):
        checker.validate_wheel(path)


@needs_git
@pytest.mark.parametrize(
    "stray",
    [
        ".env",
        "src/vietquant/.env.production",
        "tests/state.db",
        "tools/id.key",
        "src/vietquant/__pycache__/lab.cpython-311.pyc",
        "examples/.ipynb_checkpoints/x.sqlite3",
    ],
)
def test_sdist_rejects_secret_and_cache_names(
    tmp_path: Path, checker: ModuleType, sdist_files: tuple[str, ...], stray: str
) -> None:
    path = tmp_path / "secret.tar.gz"
    write_sdist(path, [*sdist_names(sdist_files), f"{SDIST_ROOT}/{stray}"])
    with pytest.raises(ValueError, match="Forbidden archive path"):
        checker.validate_sdist(path)


@needs_git
def test_archives_reject_a_member_over_the_size_cap(
    tmp_path: Path,
    checker: ModuleType,
    wheel_files: tuple[str, ...],
    sdist_files: tuple[str, ...],
) -> None:
    too_big = checker.MAX_MEMBER_BYTES + 1
    wheel = tmp_path / "big.whl"
    contents = _wheel_contents(wheel_files)
    contents["vietquant/py.typed"] = b"x" * too_big
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="byte cap"):
        checker.validate_wheel(wheel)

    sdist = tmp_path / "big.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for name in sdist_names(sdist_files):
            size = too_big if name.endswith("/README.md") else 1
            item = tarfile.TarInfo(name)
            item.size = size
            archive.addfile(item, io.BytesIO(b"x" * size))
    with pytest.raises(ValueError, match="byte cap"):
        checker.validate_sdist(sdist)
