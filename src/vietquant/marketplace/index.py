"""A JSON index of third-party VietQuant plugin packages, and the checks that go with it.

The index is a file you fetch yourself; nothing here touches the network or installs anything.
Each entry is one immutable release: name, version, the wheel or sdist (URL, file name, SHA-256,
size), the entry points it provides per :mod:`vietquant.plugins`, author, licence, source
repository and an optional OpenSSH signature (see :mod:`vietquant.marketplace.signing`).

:func:`make_entry` reads the metadata straight out of a built wheel or sdist (without
extracting or importing it) so an entry cannot disagree with its artifact, and
:func:`verify_artifact` re-checks a downloaded file against its entry: SHA-256, size, the
name, version and entry points inside the file, and the publisher signature.  :func:`install_plan`
turns an entry into a hash-pinned install command that the user runs, after the warning that
plugins run in this process with the user's full permissions.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import shlex
import tarfile
import tomllib
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from email.parser import Parser
from pathlib import Path
from typing import Any

from vietquant.marketplace.signing import (
    NAMESPACE,
    SignatureResult,
    check_armored,
    check_principal,
    verify_signature,
)

__all__ = [
    "SCHEMA",
    "WARNING",
    "MarketplaceError",
    "VerifyReport",
    "add_entry",
    "entry_points_of",
    "find_entry",
    "install_plan",
    "load_index",
    "make_entry",
    "plugin_groups",
    "read_artifact_metadata",
    "save_index",
    "validate_entry",
    "verify_artifact",
]

SCHEMA = "vietquant.marketplace/1"
WARNING = (
    "WARNING: a plugin is ordinary Python code. It runs inside the VietQuant process with all "
    "your permissions (files, network, environment variables, credentials). There is no sandbox. "
    "Install only plugins whose source you have read and whose publisher you trust."
)
_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")
_VERSION = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+!_-]{0,63}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")
_URL = re.compile(r"^https://[A-Za-z0-9._~:/?#\[\]@!$&()*+,;=%-]{1,500}$")
# a superset of the name rules of the slots; each registry applies its own rule on load
_EP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./:-]{0,95}$")
# what importlib.metadata reads as one entry-point value: module, optional :attr, optional [extras]
_EP_TARGET = re.compile(r"[\w.]+\s*(?::\s*[\w.]+\s*)?(?:\[[^\[\]\n]*\]\s*)?")
_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,200}\.(whl|tar\.gz)$")
_MAX_MEMBER = 1_048_576
_KEYS = (
    "name",
    "version",
    "summary",
    "author",
    "license",
    "source",
    "artifact",
    "entry_points",
    "requires_python",
    "requires_dist",
    "signature",
)


class MarketplaceError(ValueError):
    """An index, entry or artifact is invalid; the message names the field."""


def plugin_groups() -> tuple[str, ...]:
    """The entry-point groups VietQuant reads: one per slot of :mod:`vietquant.layers`."""
    from vietquant import layers

    return layers.slot_groups()


def normalize(name: str) -> str:
    """PEP 503 normalised project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


# ------------------------------------------------------------------------------ artifacts


def _sha256(path: Path) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _members(path: Path) -> dict[str, bytes]:
    """The small metadata files of a wheel or sdist, read in place (nothing is extracted)."""
    wanted: dict[str, bytes] = {}
    if path.name.endswith(".whl"):
        try:
            with zipfile.ZipFile(path) as zf:
                for info in zf.infolist():
                    parts = info.filename.split("/")
                    if (
                        len(parts) == 2
                        and parts[0].endswith(".dist-info")
                        and parts[1] in ("METADATA", "entry_points.txt")
                    ):
                        if info.file_size > _MAX_MEMBER:
                            raise MarketplaceError(f"{path.name}: {parts[1]} is too large")
                        wanted[parts[1]] = zf.read(info)
        except zipfile.BadZipFile:
            raise MarketplaceError(f"{path.name}: not a valid wheel") from None
    elif path.name.endswith(".tar.gz"):
        try:
            with tarfile.open(path, "r:gz") as tf:
                for member in tf:
                    parts = member.name.split("/")
                    if len(parts) == 2 and parts[1] in ("PKG-INFO", "pyproject.toml"):
                        if member.size > _MAX_MEMBER or not member.isfile():
                            raise MarketplaceError(f"{path.name}: {parts[1]} is not usable")
                        fh = tf.extractfile(member)
                        wanted[parts[1]] = fh.read() if fh else b""
        except tarfile.TarError:
            raise MarketplaceError(f"{path.name}: not a valid sdist") from None
    else:
        raise MarketplaceError(f"{path.name}: artifacts are wheels (.whl) or sdists (.tar.gz)")
    return wanted


def entry_points_of(path: Path | str) -> dict[str, dict[str, str]]:
    """``{group: {name: target}}`` for the groups VietQuant reads, from an artifact."""
    return _entry_points(Path(path), _members(Path(path)))


class _Metadata(importlib.metadata.Distribution):
    """The metadata files of an artifact as :mod:`importlib.metadata` sees an installed
    distribution: entry points are then read by the parser that loads plugins, line for line
    (an indented ``[group]`` is a new group there, not the continuation of a value)."""

    def __init__(self, members: Mapping[str, bytes]) -> None:
        self._members = members

    def read_text(self, filename: str) -> str | None:
        raw = self._members.get(filename)
        return None if raw is None else raw.decode("utf-8")

    def locate_file(self, path: Any) -> Any:
        raise NotImplementedError("an artifact read in place has no installed files")


def _entry_points(path: Path, members: Mapping[str, bytes]) -> dict[str, dict[str, str]]:
    groups = set(plugin_groups())
    found: dict[str, dict[str, str]] = {}
    if "entry_points.txt" in members or path.name.endswith(".whl"):
        try:
            points = _Metadata(members).entry_points
        except (UnicodeError, ValueError, TypeError):  # not UTF-8, or a line without "="
            raise MarketplaceError(f"{path.name}: entry_points.txt cannot be read") from None
        for point in points:
            if point.group not in groups:
                continue
            names = found.setdefault(point.group, {})
            if names.setdefault(point.name, point.value) != point.value:
                raise MarketplaceError(
                    f"{path.name}: entry point {point.name!r} of {point.group} is declared twice"
                )
    elif "pyproject.toml" in members:
        try:
            project = tomllib.loads(members["pyproject.toml"].decode("utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeError):
            raise MarketplaceError(f"{path.name}: pyproject.toml is invalid") from None
        table = project.get("project", {}).get("entry-points", {})
        for group, names in table.items():
            if group in groups and isinstance(names, dict):
                found[group] = {str(k): str(v) for k, v in names.items()}
    return {g: dict(sorted(found[g].items())) for g in sorted(found)}


def read_artifact_metadata(path: Path | str) -> dict[str, Any]:
    """Name, version, summary, author, licence, Python and dependency requirements and plugin
    entry points of a wheel or sdist."""
    path = Path(path)
    members = _members(path)
    raw = members.get("METADATA") or members.get("PKG-INFO")
    if raw is None:
        raise MarketplaceError(f"{path.name}: no METADATA or PKG-INFO inside")
    msg = Parser().parsestr(raw.decode("utf-8", "replace"))
    author = (msg.get("Author") or msg.get("Author-email") or "").strip()
    licence = (msg.get("License-Expression") or msg.get("License") or "").strip()
    return {
        "name": (msg.get("Name") or "").strip(),
        "version": (msg.get("Version") or "").strip(),
        "summary": (msg.get("Summary") or "").strip(),
        "author": author,
        "license": licence,
        "requires_python": (msg.get("Requires-Python") or "").strip(),
        "requires_dist": [str(x) for x in msg.get_all("Requires-Dist") or []],
        "entry_points": _entry_points(path, members),
    }


# --------------------------------------------------------------------------------- entries


def _printable(value: str, where: str) -> str:
    """``value`` unchanged, or an error: line breaks and escape sequences in a field would end
    up in the install plan (a text meant to be run) and in the user's terminal."""
    if not value.isprintable():
        raise MarketplaceError(f"{where}: printable characters only, no control characters")
    return value


def _text(raw: Mapping[str, Any], key: str, where: str, *, limit: int = 300) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise MarketplaceError(f"{where}.{key}: required text up to {limit} characters")
    return _printable(value.strip(), f"{where}.{key}")


def validate_entry(raw: Any, where: str = "entry") -> dict[str, Any]:
    """A cleaned copy of one index entry; raises :class:`MarketplaceError` naming the field."""
    if not isinstance(raw, Mapping):
        raise MarketplaceError(f"{where}: expected an object")
    unknown = sorted(set(raw) - set(_KEYS))
    if unknown:
        raise MarketplaceError(f"{where}: unknown field(s) {', '.join(unknown)}")
    name = _text(raw, "name", where, limit=100)
    version = _text(raw, "version", where, limit=64)
    if not _NAME.match(name):
        raise MarketplaceError(f"{where}.name: letters, digits, '.', '_' and '-' only")
    if not _VERSION.match(version):
        raise MarketplaceError(f"{where}.version: not a valid version string")
    art = raw.get("artifact")
    if not isinstance(art, Mapping):
        raise MarketplaceError(f"{where}.artifact: expected an object")
    filename = _text(art, "filename", f"{where}.artifact", limit=200)
    url = _text(art, "url", f"{where}.artifact", limit=500)
    sha = art.get("sha256")
    if not _FILE.match(filename):
        raise MarketplaceError(f"{where}.artifact.filename: a .whl or .tar.gz file name")
    if not _URL.match(url) or url.rsplit("?", 1)[0].rsplit("#", 1)[0].split("/")[-1] != filename:
        raise MarketplaceError(f"{where}.artifact.url: an https URL ending in {filename}")
    if not isinstance(sha, str) or not _HASH.fullmatch(sha):
        raise MarketplaceError(f"{where}.artifact.sha256: 64 lower-case hex digits")
    size = art.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise MarketplaceError(f"{where}.artifact.size: bytes, a positive whole number")
    kind = "wheel" if filename.endswith(".whl") else "sdist"
    if art.get("kind", kind) != kind:
        raise MarketplaceError(f"{where}.artifact.kind: {kind} for {filename}")
    source = _text(raw, "source", where, limit=500)
    if not _URL.match(source):
        raise MarketplaceError(f"{where}.source: an https URL of the source repository")
    eps = raw.get("entry_points")
    groups = set(plugin_groups())
    if not isinstance(eps, Mapping) or not eps:
        raise MarketplaceError(f"{where}.entry_points: at least one VietQuant entry point")
    clean_eps: dict[str, dict[str, str]] = {}
    for group, names in eps.items():
        if group not in groups:
            raise MarketplaceError(
                f"{where}.entry_points: {group!r} is not one of {sorted(groups)}"
            )
        if not isinstance(names, Mapping) or not names:
            raise MarketplaceError(f"{where}.entry_points.{group}: expected name: target pairs")
        clean_eps[group] = {}
        for ep_name, target in names.items():
            if (
                not _EP_NAME.fullmatch(str(ep_name))
                or not isinstance(target, str)
                or not _EP_TARGET.fullmatch(target)
            ):
                raise MarketplaceError(
                    f"{where}.entry_points.{group}: names match {_EP_NAME.pattern}, "
                    "targets are 'module:object'"
                )
            clean_eps[group][str(ep_name)] = target
    requires = raw.get("requires_dist", [])
    if not isinstance(requires, list) or not all(isinstance(x, str) for x in requires):
        raise MarketplaceError(f"{where}.requires_dist: a list of requirement strings")
    for requirement in requires:
        _printable(requirement, f"{where}.requires_dist")
    summary = _printable(str(raw.get("summary", "")).strip()[:300], f"{where}.summary")
    requires_python = _printable(
        str(raw.get("requires_python", "")).strip(), f"{where}.requires_python"
    )
    out: dict[str, Any] = {
        "name": name,
        "version": version,
        "summary": summary,
        "author": _text(raw, "author", where, limit=200),
        "license": _text(raw, "license", where, limit=200),
        "source": source,
        "artifact": {
            "kind": kind,
            "filename": filename,
            "url": url,
            "sha256": sha,
            "size": size,
        },
        "entry_points": {g: dict(sorted(clean_eps[g].items())) for g in sorted(clean_eps)},
        "requires_python": requires_python,
        "requires_dist": list(requires),
    }
    sig = raw.get("signature")
    if sig is not None:
        if not isinstance(sig, Mapping):
            raise MarketplaceError(f"{where}.signature: expected an object")
        try:
            principal = check_principal(sig.get("principal"))
            armored = check_armored(sig.get("ssh_signature"))
        except ValueError as exc:
            raise MarketplaceError(f"{where}.{exc}") from None
        if sig.get("namespace", NAMESPACE) != NAMESPACE:
            raise MarketplaceError(f"{where}.signature.namespace: must be {NAMESPACE}")
        out["signature"] = {
            "principal": principal,
            "namespace": NAMESPACE,
            "ssh_signature": armored,
        }
    return out


def make_entry(
    artifact: Path | str,
    *,
    url: str,
    source: str,
    author: str = "",
    license: str = "",
    signature_file: Path | str | None = None,
    principal: str = "",
) -> dict[str, Any]:
    """Build one index entry from a local wheel or sdist.

    ``author`` and ``license`` default to the artifact's own metadata and must exist in one of
    the two.  ``signature_file`` is the ``.sig`` file from ``ssh-keygen -Y sign`` and needs
    ``principal`` (the identity in the readers' ``allowed_signers``).
    """
    path = Path(artifact)
    meta = read_artifact_metadata(path)
    sha, size = _sha256(path)
    if not meta["entry_points"]:
        raise MarketplaceError(
            f"{path.name}: provides no entry point in {', '.join(plugin_groups())}"
        )
    entry: dict[str, Any] = {
        "name": meta["name"],
        "version": meta["version"],
        "summary": meta["summary"],
        "author": author or meta["author"],
        "license": license or meta["license"],
        "source": source,
        "artifact": {"filename": path.name, "url": url, "sha256": sha, "size": size},
        "entry_points": meta["entry_points"],
        "requires_python": meta["requires_python"],
        "requires_dist": meta["requires_dist"],
    }
    if signature_file is not None:
        entry["signature"] = {
            "principal": principal,
            "namespace": NAMESPACE,
            "ssh_signature": Path(signature_file).read_text(encoding="utf-8"),
        }
    elif principal:
        raise MarketplaceError("principal: given without a signature file")
    return validate_entry(entry)


# ------------------------------------------------------------------------------- the index


def load_index(path: Path | str) -> list[dict[str, Any]]:
    """Entries of an index file, validated and sorted by (name, version)."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        raise MarketplaceError(f"{path}: cannot read ({exc})") from None
    except json.JSONDecodeError as exc:
        raise MarketplaceError(f"{path}: invalid JSON ({exc.msg})") from None
    if not isinstance(raw, Mapping) or raw.get("schema") != SCHEMA:
        raise MarketplaceError(f"{path}: not a {SCHEMA} index")
    plugins = raw.get("plugins")
    if not isinstance(plugins, list):
        raise MarketplaceError(f"{path}: plugins must be a list")
    entries = [validate_entry(p, f"plugins[{i}]") for i, p in enumerate(plugins)]
    seen: set[tuple[str, str]] = set()
    for e in entries:
        key = (normalize(e["name"]), e["version"])
        if key in seen:
            raise MarketplaceError(f"{path}: {e['name']} {e['version']} appears twice")
        seen.add(key)
    return sorted(entries, key=lambda e: (normalize(e["name"]), e["version"]))


def save_index(path: Path | str, entries: list[dict[str, Any]]) -> Path:
    """Write ``entries`` as a sorted, byte-stable index file."""
    clean = sorted(
        (validate_entry(e) for e in entries), key=lambda e: (normalize(e["name"]), e["version"])
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema": SCHEMA, "plugins": clean}
    path.write_text(
        json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def add_entry(path: Path | str, entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Add ``entry`` to the index at ``path`` (created when missing).  A release is immutable:
    the same name and version with different content is refused."""
    path = Path(path)
    entries = load_index(path) if path.is_file() else []
    new = validate_entry(entry)
    for old in entries:
        if (normalize(old["name"]), old["version"]) == (normalize(new["name"]), new["version"]):
            if old == new:
                return entries
            raise MarketplaceError(
                f"{new['name']} {new['version']} is already in the index with different content; "
                "publish a new version"
            )
    entries.append(new)
    save_index(path, entries)
    return load_index(path)


def _version_key(version: str) -> tuple[Any, ...]:
    return tuple(
        (0, int(p)) if p.isdigit() else (-1, p) for p in re.split(r"[.+_!-]", version) if p
    )


def find_entry(
    entries: list[dict[str, Any]], name: str, version: str | None = None
) -> dict[str, Any]:
    """The entry for ``name`` (latest version unless ``version`` is given)."""
    matches = [e for e in entries if normalize(e["name"]) == normalize(name)]
    if version is not None:
        matches = [e for e in matches if e["version"] == version]
    if not matches:
        raise MarketplaceError(f"{name}{' ' + version if version else ''}: not in the index")
    return max(matches, key=lambda e: _version_key(e["version"]))


# -------------------------------------------------------------------------------- verifying


@dataclass(frozen=True)
class VerifyReport:
    """Outcome of :func:`verify_artifact`.  ``ok`` means no problem; an unsigned release is
    still ``ok`` unless ``require_signature`` was set."""

    name: str
    version: str
    sha256_expected: str
    sha256_actual: str
    signature: SignatureResult
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "ok": self.ok,
            "sha256_expected": self.sha256_expected,
            "sha256_actual": self.sha256_actual,
            "signature": self.signature.to_dict(),
            "problems": list(self.problems),
        }


def verify_artifact(
    entry: Mapping[str, Any],
    artifact: Path | str,
    *,
    allowed_signers: Path | str | None = None,
    require_signature: bool = False,
    ssh_keygen: str | None = None,
) -> VerifyReport:
    """Check a downloaded file against its index entry.

    Problems: SHA-256 or size differ, the file name differs, the name, version or entry points
    inside the file differ from the entry, the signature is ``invalid``, or (with
    ``require_signature``) the release is ``unsigned``.
    """
    entry = validate_entry(entry)
    path = Path(artifact)
    art = entry["artifact"]
    sha, size = _sha256(path)
    problems: list[str] = []
    if sha != art["sha256"]:
        problems.append(f"sha256 mismatch: index says {art['sha256']}, file is {sha}")
    if size != art["size"]:
        problems.append(f"size mismatch: index says {art['size']} bytes, file is {size}")
    if path.name != art["filename"]:
        problems.append(f"file name {path.name!r} differs from the index ({art['filename']!r})")
    if sha == art["sha256"]:
        try:
            meta = read_artifact_metadata(path)
        except MarketplaceError as exc:
            problems.append(str(exc))
        else:
            if normalize(meta["name"]) != normalize(entry["name"]) or (
                meta["version"] != entry["version"]
            ):
                problems.append(
                    f"the file is {meta['name']} {meta['version']}, "
                    f"the entry is {entry['name']} {entry['version']}"
                )
            if meta["entry_points"] != entry["entry_points"]:
                problems.append("entry points inside the file differ from the index entry")
    result = verify_signature(path, entry.get("signature"), allowed_signers, ssh_keygen=ssh_keygen)
    if result.status == "invalid":
        problems.append(f"signature invalid: {result.detail}")
    elif result.status == "unsigned" and require_signature:
        problems.append(f"unsigned: {result.detail}")
    return VerifyReport(entry["name"], entry["version"], art["sha256"], sha, result, problems)


# ------------------------------------------------------------------------------ install plan


def install_plan(
    entry: Mapping[str, Any],
    *,
    index_file: str = "marketplace.json",
    installer: str = "both",
    requirements_file: str = "plugin-requirements.txt",
) -> str:
    """The text ``vietquant marketplace install-plan`` prints: the warning, what the release
    provides, and hash-pinned commands.  Nothing is executed."""
    if installer not in ("uv", "pip", "both"):
        raise MarketplaceError("installer: uv, pip or both")
    entry = validate_entry(entry)
    art = entry["artifact"]
    name = entry["name"]
    eps = [f"  {group}: {', '.join(names)}" for group, names in entry["entry_points"].items()]
    sig = entry.get("signature")
    signed = f"signed by {sig['principal']}" if sig else "unsigned"
    lines = [
        WARNING,
        "",
        f"{name} {entry['version']}  ({entry['license']}, by {entry['author']})",
        f"source:     {entry['source']}",
        f"sha256:     {art['sha256']}",
        f"signature:  {signed} (checked by the verify command below, not by this plan)",
        "entry points it will register:",
        *eps,
        "",
        "# 1. Download, then check the hash and the signature. Stop if this fails.",
        f"curl -fLO {shlex.quote(art['url'])}",
        f"vietquant marketplace verify {shlex.quote(name)} --index {shlex.quote(index_file)} \\",
        f"  --artifact {shlex.quote(art['filename'])} --version {shlex.quote(entry['version'])}"
        + (" --allowed-signers ALLOWED_SIGNERS --require-signature" if sig else ""),
        "",
        "# 2. Pin the hash. The installer refuses a file whose hash differs.",
        f"cat > {requirements_file} <<'EOF'",
        f"{name}=={entry['version']} --hash=sha256:{art['sha256']}",
        "EOF",
        "",
        "# 3. Install. --no-deps because hash mode needs every dependency pinned; install the",
        "#    dependencies below yourself first, ideally pinned the same way.",
    ]
    if installer in ("uv", "both"):
        lines.append(
            f"uv pip install --require-hashes --no-deps --no-index --find-links . "
            f"-r {requirements_file}"
        )
    if installer in ("pip", "both"):
        lines.append(
            f"python -m pip install --require-hashes --no-deps --no-index --find-links . "
            f"-r {requirements_file}"
        )
    deps = entry["requires_dist"]
    lines += ["", "dependencies: " + (", ".join(deps) if deps else "none declared")]
    if entry["requires_python"]:
        lines.append(f"requires python: {entry['requires_python']}")
    lines += ["", WARNING]
    return "\n".join(lines) + "\n"
