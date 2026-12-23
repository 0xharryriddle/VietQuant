"""Publish a dataset or model folder to the Hugging Face Hub with the standard library only.

Request sequence (the Hub HTTP API as used by ``huggingface_hub``, see ``docs/publishing.md``):

1. ``POST /api/repos/create`` with ``{name, organization, type, visibility}``; ``409`` means the
   repository exists and is reused.
2. ``POST /api/{type}s/{repo_id}/preupload/{revision}`` with each file's path, size and first
   512 bytes (base64); the Hub answers ``regular`` or ``lfs`` per file.
3. For ``lfs`` files: ``POST /{datasets/}{repo_id}.git/info/lfs/objects/batch`` (Git LFS batch API,
   transfers ``basic`` and ``multipart``), then ``PUT`` the bytes to the returned address (one
   request, or one per part followed by a completion ``POST``) and the optional ``verify`` call.
4. ``POST /api/{type}s/{repo_id}/commit/{revision}`` with an NDJSON body: a ``header`` line,
   ``file`` lines (small files, base64) and ``lfsFile`` lines (``path``, ``algo``, ``oid``,
   ``size``).

The token comes from an environment variable only, goes only to the Hub's own origin over HTTPS
(plain HTTP is accepted for loopback test servers) and is scrubbed from error messages.  Redirects
are refused so a header can never follow a redirect to another host.  The default is a dry run
that prints the plan; nothing is sent without ``--yes``.

Licensed data: every data pack (``pack.json``) in the folder is checked before a plan exists.
A file it describes is uploaded only when :func:`vietquant.data.pack.export_refusals` allows it
and its bytes match the pack; lake partitions that no pack describes are refused.

Honest limits: tested against a local fake of the API, not against the live Hub (no account was
used); the Hub may add fields or change limits.  Xet storage is not used; the legacy LFS path
stays supported by the Hub.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from vietquant.studio.textcheck import compliance_issues

__all__ = [
    "DEFAULT_ENDPOINT",
    "FileEntry",
    "Plan",
    "PublishError",
    "execute",
    "format_plan",
    "plan_dataset",
    "plan_model",
]

DEFAULT_ENDPOINT = "https://huggingface.co"
LFS_THRESHOLD = 10 * 1024 * 1024
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_SKIP_DIRS = {"__pycache__"}
_LFS_JSON = {
    "Accept": "application/vnd.git-lfs+json",
    "Content-Type": "application/vnd.git-lfs+json",
}
_PREUPLOAD_CHUNK = 256


class PublishError(ValueError):
    """The folder, the plan or a Hub response is not acceptable; the token is never in the text."""


@dataclass(frozen=True)
class FileEntry:
    path: str
    source: Path
    size: int
    sha256: str

    @property
    def expected_mode(self) -> str:
        return "lfs" if self.size > LFS_THRESHOLD else "regular"


@dataclass(frozen=True)
class Plan:
    repo_type: str  # "dataset" or "model"
    repo_id: str
    private: bool
    revision: str
    endpoint: str
    files: tuple[FileEntry, ...]
    message: str
    notes: tuple[str, ...] = ()

    @property
    def api(self) -> str:
        return f"{self.endpoint}/api/{self.repo_type}s/{self.repo_id}"

    @property
    def lfs_batch_url(self) -> str:
        prefix = "datasets/" if self.repo_type == "dataset" else ""
        return f"{self.endpoint}/{prefix}{self.repo_id}.git/info/lfs/objects/batch"

    def requests(self) -> list[str]:
        """The Hub requests of a run, in order (LFS ones only when a file is expected on LFS)."""
        out = [
            f"POST {self.endpoint}/api/repos/create",
            f"POST {self.api}/preupload/{self.revision}",
        ]
        if any(f.expected_mode == "lfs" for f in self.files):
            out += [f"POST {self.lfs_batch_url}", "PUT <upload address from the batch response>"]
        out.append(f"POST {self.api}/commit/{self.revision}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_type": self.repo_type,
            "repo_id": self.repo_id,
            "visibility": "private" if self.private else "public",
            "revision": self.revision,
            "endpoint": self.endpoint,
            "message": self.message,
            "files": [
                {
                    "path": f.path,
                    "bytes": f.size,
                    "sha256": f.sha256,
                    "expected_upload": f.expected_mode,
                }
                for f in self.files
            ],
            "requests": self.requests(),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------- planning


def _endpoint(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme == "https" or (parsed.scheme == "http" and loopback):
        if parsed.hostname and not parsed.query and not parsed.fragment and not parsed.username:
            return value.rstrip("/")
    raise PublishError(f"endpoint: {value!r} must be an https:// URL (http:// only for localhost)")


def _file_entries(folder: Path) -> list[FileEntry]:
    if not folder.is_dir():
        raise PublishError(f"{folder}: not a directory")
    entries: list[FileEntry] = []
    root = folder.resolve()
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        parts = rel.parts
        if any(p.startswith(".") or p in _SKIP_DIRS for p in parts):
            continue
        if path.is_symlink():
            raise PublishError(f"{rel}: symbolic links are not uploaded; copy the file instead")
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):  # pragma: no cover - symlinks refused above
            raise PublishError(f"{rel}: resolves outside the folder")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        entries.append(FileEntry(rel.as_posix(), path, path.stat().st_size, digest.hexdigest()))
    return entries


def _is_pack(path: Path) -> bool:
    """A ``pack.json`` that declares a VietQuant data-pack schema (other JSON is not a pack)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and str(doc.get("schema", "")).startswith("vietquant.pack/")


def _data_rights(files: list[FileEntry]) -> tuple[list[str], list[str]]:
    """``(problems, notes)`` for the licensed data an upload would carry.

    Every ``pack.json`` in the folder is read with :func:`vietquant.data.pack.read_pack`; a
    file it describes may be uploaded only when :func:`~vietquant.data.pack.export_refusals`
    allows it and its bytes match the pack's SHA-256 (the pack's paths are relative to the
    directory of ``pack.json``).  Lake partitions (``kind=...`` directories) that no pack
    describes are refused: their licence is unknown.
    """
    from vietquant.data.pack import PackError, export_refusals, read_pack

    present = {f.path: f for f in files}
    problems: list[str] = []
    described: set[str] = set()
    packs = 0
    for entry in files:
        if PurePosixPath(entry.path).name != "pack.json" or not _is_pack(entry.source):
            continue
        packs += 1
        try:
            pack = read_pack(entry.source)
        except PackError as exc:
            problems.append(f"{entry.path}: not a valid data pack ({exc})")
            continue
        refused = export_refusals(pack)
        base = PurePosixPath(entry.path).parent
        for item in pack.files:
            rel = (base / item.path).as_posix()
            upload = present.get(rel)
            if upload is None:
                continue
            described.add(rel)
            if item.path in refused:
                problems.append(f"{rel}: may not be redistributed ({refused[item.path]})")
            elif upload.sha256 != item.sha256:
                problems.append(f"{rel}: differs from the SHA-256 in {entry.path}")
    for entry in files:
        lake = any(p.startswith("kind=") for p in PurePosixPath(entry.path).parts[:-1])
        if lake and entry.path not in described:
            problems.append(
                f"{entry.path}: lake data no data pack in the folder describes, so its licence "
                "is unknown; describe it with `vietquant data pack build`"
            )
    notes = []
    if packs:
        notes.append(
            f"{packs} data pack(s) checked: the {len(described)} file(s) they describe in this "
            "folder may be redistributed"
        )
    return problems, notes


def _plan(
    kind: str,
    folder: Path,
    repo: str,
    *,
    private: bool,
    revision: str,
    endpoint: str,
    message: str | None,
    notes: tuple[str, ...],
) -> Plan:
    if not _REPO.match(repo):
        raise PublishError(f"repo: {repo!r} must look like user-or-org/name")
    if not _REVISION.match(revision) or ".." in revision:
        raise PublishError(f"revision: {revision!r} is not a plain branch name")
    files = _file_entries(folder)
    problems, rights = _data_rights(files)
    if problems:
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        shown = "; ".join(problems[:5]) + more
        raise PublishError(f"{folder}: data that may not be published ({shown})")
    card = next((f for f in files if f.path == "README.md"), None)
    if card is None:
        raise PublishError(
            f"{folder}: README.md ({kind} card) is missing; the Hub shows it as the page"
        )
    text = card.source.read_text(encoding="utf-8", errors="replace")
    issues = compliance_issues(text, "vi") + compliance_issues(text, "en")
    if issues:
        raise PublishError(f"README.md: advisory or promise wording refused ({'; '.join(issues)})")
    return Plan(
        repo_type=kind,
        repo_id=repo,
        private=private,
        revision=revision,
        endpoint=_endpoint(endpoint),
        files=tuple(files),
        message=message or f"Upload {kind} from VietQuant",
        notes=(*notes, *rights),
    )


def plan_dataset(
    folder: Path | str,
    repo: str,
    *,
    private: bool = False,
    revision: str = "main",
    endpoint: str = DEFAULT_ENDPOINT,
    message: str | None = None,
) -> Plan:
    """Plan for a folder built by ``vietquant training build``: its manifest is verified first."""
    from vietquant.training.build import verify_build

    folder = Path(folder)
    problems = verify_build(folder)
    if problems:
        raise PublishError(
            f"{folder} fails the build manifest check ({'; '.join(problems[:5])}); "
            "rebuild it or run `vietquant training verify`"
        )
    return _plan(
        "dataset", folder, repo, private=private, revision=revision, endpoint=endpoint,
        message=message, notes=("manifest.json verified: every listed file matches its SHA-256",),
    )  # fmt: skip


def plan_model(
    folder: Path | str,
    repo: str,
    *,
    private: bool = False,
    revision: str = "main",
    endpoint: str = DEFAULT_ENDPOINT,
    message: str | None = None,
) -> Plan:
    """Plan for a model folder; it needs a ``README.md`` model card and at least one more file."""
    folder = Path(folder)
    plan = _plan(
        "model", folder, repo, private=private, revision=revision, endpoint=endpoint,
        message=message, notes=("model card README.md found",),
    )  # fmt: skip
    if len(plan.files) < 2:
        raise PublishError(f"{folder}: no model files besides README.md")
    return plan


def format_plan(plan: Plan, *, token_env: str, token_present: bool) -> str:
    """Human-readable dry-run text: files, sizes, hashes, endpoints; never the token."""
    width = max(len(f.path) for f in plan.files)
    lines = [
        f"plan: publish {plan.repo_type} {plan.repo_id} "
        f"({'private' if plan.private else 'public'}, revision {plan.revision})",
        f"endpoint: {plan.endpoint}",
        f"token: ${token_env} is {'set' if token_present else 'not set'} (value never shown)",
        f"files ({len(plan.files)}, {sum(f.size for f in plan.files)} bytes):",
    ]
    for f in plan.files:
        lines.append(
            f"  {f.path:<{width}}  {f.size:>12} B  sha256 {f.sha256[:16]}…  {f.expected_mode}"
        )
    lines.append("requests:")
    lines += [f"  {r}" for r in plan.requests()]
    lines += [f"note: {n}" for n in plan.notes]
    lines.append(
        f"note: files above {LFS_THRESHOLD} bytes go through LFS; the Hub decides for the rest"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------- HTTP


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


class _Client:
    def __init__(self, plan: Plan, token: str) -> None:
        self.plan = plan
        self.token = token
        self.origin = urllib.parse.urlsplit(plan.endpoint)[:2]

    def _scrub(self, text: str) -> str:
        return text.replace(self.token, "***") if self.token else text

    def call(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        json_body: Any = None,
        auth: bool | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        hdr = {"User-Agent": "vietquant-publish", **(headers or {})}
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            hdr.setdefault("Content-Type", "application/json")
        same_origin = urllib.parse.urlsplit(url)[:2] == self.origin
        if auth is True or (auth is None and same_origin):
            if not same_origin:
                raise PublishError("refusing to send the token to a different origin")
            hdr["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(url, data=body, method=method, headers=hdr)
        try:
            with _OPENER.open(request, timeout=300) as response:
                return (
                    response.status,
                    {k.lower(): v for k, v in response.headers.items()},
                    response.read(),
                )
        except urllib.error.HTTPError as err:
            try:
                data = err.read()
            except (OSError, http.client.HTTPException):
                data = b""  # its status says enough
            return err.code, {k.lower(): v for k, v in err.headers.items()}, data
        except (OSError, http.client.HTTPException) as exc:
            raise PublishError(self._scrub(f"{method} {url}: {exc}")) from None

    def ok(self, status: int, data: bytes, what: str, *, allow: tuple[int, ...] = ()) -> None:
        if 200 <= status < 300 or status in allow:
            return
        snippet = self._scrub(data[:300].decode("utf-8", "replace"))
        raise PublishError(f"{what}: HTTP {status} {snippet}".strip())

    def json(self, data: bytes, what: str) -> Any:
        try:
            return json.loads(data)
        except json.JSONDecodeError:
            raise PublishError(
                f"{what}: the Hub answered with something that is not JSON"
            ) from None


# ---------------------------------------------------------------------- execution


def execute(plan: Plan, token: str) -> dict[str, Any]:
    """Run the request sequence of ``plan``; returns ``{"commit_url", "commit_oid", ...}``."""
    if not token:
        raise PublishError("token: empty")
    client = _Client(plan, token)
    owner, _, name = plan.repo_id.partition("/")
    status, _, data = client.call(
        "POST",
        f"{plan.endpoint}/api/repos/create",
        json_body={
            "name": name,
            "organization": owner,
            "type": plan.repo_type,
            "visibility": "private" if plan.private else "public",
        },
    )
    client.ok(status, data, "create repository", allow=(409,))
    modes, ignored = _preupload(client, plan)
    lfs = [f for f in plan.files if f.path not in ignored and modes[f.path] == "lfs"]
    if lfs:
        _upload_lfs(client, plan, lfs)
    lines = [{"key": "header", "value": {"summary": plan.message, "description": ""}}]
    for f in plan.files:
        if f.path in ignored:
            continue
        if modes[f.path] == "lfs":
            lines.append(
                {
                    "key": "lfsFile",
                    "value": {"path": f.path, "algo": "sha256", "oid": f.sha256, "size": f.size},
                }
            )
        else:
            content = base64.b64encode(f.source.read_bytes()).decode("ascii")
            lines.append(
                {"key": "file", "value": {"content": content, "path": f.path, "encoding": "base64"}}
            )
    body = b"".join(json.dumps(line).encode("utf-8") + b"\n" for line in lines)
    status, _, data = client.call(
        "POST",
        f"{plan.api}/commit/{plan.revision}",
        body=body,
        headers={"Content-Type": "application/x-ndjson"},
    )
    client.ok(status, data, "commit")
    answer = client.json(data, "commit")
    return {
        "commit_url": answer.get("commitUrl"),
        "commit_oid": answer.get("commitOid"),
        "files": len(lines) - 1,
        "lfs_files": len(lfs),
        "ignored": sorted(ignored),
    }


def _preupload(client: _Client, plan: Plan) -> tuple[dict[str, str], set[str]]:
    modes: dict[str, str] = {}
    ignored: set[str] = set()
    for i in range(0, len(plan.files), _PREUPLOAD_CHUNK):
        chunk = plan.files[i : i + _PREUPLOAD_CHUNK]
        payload = {
            "files": [
                {
                    "path": f.path,
                    "sample": base64.b64encode(_head(f.source)).decode("ascii"),
                    "size": f.size,
                }
                for f in chunk
            ]
        }
        status, _, data = client.call(
            "POST", f"{plan.api}/preupload/{plan.revision}", json_body=payload
        )
        client.ok(status, data, "preupload")
        answer = client.json(data, "preupload")
        for item in answer.get("files", []):
            if item.get("uploadMode") not in ("regular", "lfs") or "path" not in item:
                raise PublishError("preupload: the Hub answered with an unknown file entry")
            modes[item["path"]] = item["uploadMode"]
            if item.get("shouldIgnore"):
                ignored.add(item["path"])
    for f in plan.files:
        if f.path not in modes:
            raise PublishError(f"preupload: the Hub gave no upload mode for {f.path}")
        if f.size == 0:
            modes[f.path] = "regular"  # object storage cannot hold empty files
    return modes, ignored


def _head(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read(512)


def _upload_lfs(client: _Client, plan: Plan, files: list[FileEntry]) -> None:
    payload = {
        "operation": "upload",
        "transfers": ["basic", "multipart"],
        "objects": [{"oid": f.sha256, "size": f.size} for f in files],
        "hash_algo": "sha256",
        "ref": {"name": plan.revision},
    }
    status, _, data = client.call("POST", plan.lfs_batch_url, json_body=payload, headers=_LFS_JSON)
    client.ok(status, data, "LFS batch")
    objects = client.json(data, "LFS batch").get("objects")
    if not isinstance(objects, list):
        raise PublishError("LFS batch: malformed response")
    by_oid = {f.sha256: f for f in files}
    for obj in objects:
        if "error" in obj:
            message = (
                obj["error"].get("message", "error") if isinstance(obj["error"], dict) else "error"
            )
            raise PublishError(f"LFS batch: object {str(obj.get('oid'))[:12]}: {message}")
        entry = by_oid.get(obj.get("oid"))
        if entry is None:
            raise PublishError("LFS batch: the Hub named an object that was not requested")
        actions = obj.get("actions")
        if not actions:  # already stored
            continue
        upload = actions["upload"]
        header = upload.get("header") or {}
        chunk_size = header.get("chunk_size")
        if chunk_size is None:
            with entry.source.open("rb") as handle:
                status, _, body = client.call(
                    "PUT",
                    upload["href"],
                    body=handle.read(),
                    headers={"Content-Type": "application/octet-stream"},
                )
            client.ok(status, body, f"upload {entry.path}")
        else:
            _multipart(client, entry, upload["href"], header, int(chunk_size))
        verify = actions.get("verify")
        if verify:
            status, _, body = client.call(
                "POST",
                verify["href"],
                json_body={"oid": entry.sha256, "size": entry.size},
                headers=verify.get("header") or {},
            )
            client.ok(status, body, f"verify {entry.path}")


def _multipart(
    client: _Client, entry: FileEntry, completion: str, header: dict[str, str], chunk: int
) -> None:
    urls = [u for _, u in sorted((int(k), v) for k, v in header.items() if k.isdigit())]
    if len(urls) * chunk < entry.size or (len(urls) - 1) * chunk >= entry.size:
        raise PublishError(
            f"upload {entry.path}: the Hub gave {len(urls)} part addresses for {entry.size} bytes"
        )
    parts = []
    with entry.source.open("rb") as handle:
        for number, url in enumerate(urls, 1):
            status, headers, body = client.call("PUT", url, body=handle.read(chunk))
            client.ok(status, body, f"upload {entry.path} part {number}")
            etag = headers.get("etag", "")
            if not etag:
                raise PublishError(f"upload {entry.path} part {number}: no etag in the answer")
            parts.append({"partNumber": number, "etag": etag})
    status, _, body = client.call(
        "POST", completion, json_body={"oid": entry.sha256, "parts": parts}, headers=_LFS_JSON
    )
    client.ok(status, body, f"complete {entry.path}")


def token_from_env(name: str) -> str:
    """The token in environment variable ``name``; the error names the variable only."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise PublishError(
            f"token: environment variable {name} is not set (never pass tokens as arguments)"
        )
    return value
