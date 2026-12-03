"""Build a wheel and an sdist from ``examples/plugin_package`` without network or a build tool."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_PROJECT = ROOT / "examples" / "plugin_package"
_EPOCH = (1980, 1, 1, 0, 0, 0)


def _metadata(project: dict) -> str:
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {project['name']}",
        f"Version: {project['version']}",
        f"Summary: {project['description']}",
        "Author: VietQuant examples",
        "License-Expression: MIT",
        f"Requires-Python: {project['requires-python']}",
    ]
    lines += [f"Requires-Dist: {dep}" for dep in project.get("dependencies", [])]
    return "\n".join(lines) + "\n"


def _entry_points(project: dict) -> str:
    out = []
    for group, names in project["entry-points"].items():
        out.append(f"[{group}]")
        out += [f"{k} = {v}" for k, v in names.items()]
        out.append("")
    return "\n".join(out)


def build_wheel(out_dir: Path, project_dir: Path = PLUGIN_PROJECT) -> Path:
    """A valid, byte-stable wheel of the example plugin package."""
    project = tomllib.loads((project_dir / "pyproject.toml").read_text())["project"]
    dist = project["name"].replace("-", "_")
    info = f"{dist}-{project['version']}.dist-info"
    files: dict[str, bytes] = {}
    src = project_dir / "src"
    for path in sorted(src.rglob("*.py")):
        files[path.relative_to(src).as_posix()] = path.read_bytes()
    files[f"{info}/METADATA"] = _metadata(project).encode()
    files[f"{info}/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: tests\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    files[f"{info}/entry_points.txt"] = _entry_points(project).encode()
    record = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={digest},{len(data)}")
    record.append(f"{info}/RECORD,,")
    files[f"{info}/RECORD"] = ("\n".join(record) + "\n").encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / f"{dist}-{project['version']}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zi = zipfile.ZipInfo(name, _EPOCH)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
    return wheel


def build_sdist(out_dir: Path, project_dir: Path = PLUGIN_PROJECT) -> Path:
    """A byte-stable sdist (PKG-INFO, pyproject.toml and sources)."""
    raw = (project_dir / "pyproject.toml").read_text()
    project = tomllib.loads(raw)["project"]
    top = f"{project['name'].replace('-', '_')}-{project['version']}"
    members = {
        f"{top}/PKG-INFO": _metadata(project).encode(),
        f"{top}/pyproject.toml": raw.encode(),
    }
    for path in sorted((project_dir / "src").rglob("*.py")):
        members[f"{top}/src/{path.relative_to(project_dir / 'src').as_posix()}"] = path.read_bytes()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{top}.tar.gz"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime = len(data), 0
            tf.addfile(ti, io.BytesIO(data))
    target.write_bytes(gzip.compress(buffer.getvalue(), mtime=0))
    return target
