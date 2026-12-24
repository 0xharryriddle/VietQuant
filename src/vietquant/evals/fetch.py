"""Download the raw files of a benchmark into a local cache, verified and atomically written.

Layout: ``<cache>/<benchmark id>/<relative path>`` where the relative path is the entry of
``Source.paths`` (``hf`` and ``github``), the last segment of the URL (``url``) or
``rows/<config>/<split>.jsonl`` (``hf_rows``).  A fetched ``.zip`` is extracted next to itself into
the directory that holds it, keeping the member paths (``data.zip`` with ``data/dev.json`` gives
``data/dev.json``).  ``manifest.json``
records, per file, its url, path, size, SHA-256 and revision.

``hf_rows`` sources read parquet-only datasets through the datasets-server JSON API (100 rows per
request, up to ``num_rows_total``).  To keep one benchmark slice of a bigger table, add a filter to
``Source.config`` after a ``|``: ``"default|where=\"category\"='business'"`` is fetched through the
``/filter`` endpoint and still lands in ``rows/default/<split>.jsonl``.  Rows are stored as bare
JSON objects, one per line.  The datasets-server cannot be asked for a revision: it serves the
current one and names it in the ``X-Revision`` header of every answer, so a page whose header is not
``Source.revision`` is refused.

Only the standard library is used.  The transport is injectable: a callable
``(url, headers) -> bytes | Iterable[bytes]`` (an iterable with the response's ``headers`` for
``hf_rows``) that raises
:class:`~vietquant.evalbench.runners.TransportError` (with ``status``) on failure.  429 and 5xx
answers and dropped connections are retried with exponential backoff; 401/403 become an
:class:`~vietquant.evals.core.EvalError` that names the dataset page where the terms are accepted.
A file that ends early is noticed by its ``Content-Length``; a server that sends none gives no way
to tell a short file from a whole one, unless the source has a pinned ``sha256``.
"""

from __future__ import annotations

import hashlib
import http.client
import itertools
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from vietquant.evalbench.runners import TransportError
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Source

__all__ = [
    "ALL_SPLITS",
    "Transport",
    "cache_root",
    "fetch",
    "load_items",
    "sample_items",
    "urllib_get",
]

ALL_SPLITS = "*"
MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "vietquant.evals.raw/1"
ROWS_PAGE = 100
_CHUNK = 1 << 20
_RETRIES = 4
_BACKOFF = 1.0
_SPLIT_TOKENS = {
    "train": {"train"},
    "dev": {"dev", "val", "validation"},
    "validation": {"dev", "val", "validation"},
    "val": {"dev", "val", "validation"},
    "test": {"test"},
}
_ALL_SPLIT_TOKENS = frozenset().union(*_SPLIT_TOKENS.values())

Transport = Callable[[str, Mapping[str, str]], "bytes | Iterable[bytes]"]

_sleep = time.sleep


def cache_root() -> Path:
    """``$VIETQUANT_EVALS_CACHE`` or ``~/.cache/vietquant/evals``."""
    env = os.environ.get("VIETQUANT_EVALS_CACHE", "").strip()
    return Path(env).expanduser() if env else Path.home() / ".cache" / "vietquant" / "evals"


# ---------------------------------------------------------------------- transport


class _KeepAuthOnSameHost(urllib.request.HTTPRedirectHandler):
    """Drop the bearer token when a redirect leaves the original host (HF -> its CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if (
            new is not None
            and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc
        ):
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


class _Body:
    """The chunks of one answer, with the ``headers`` it came with."""

    def __init__(self, response: http.client.HTTPResponse) -> None:
        self.headers = response.headers
        self._chunks = _stream(response)

    def __iter__(self) -> Iterator[bytes]:
        return self._chunks


def _stream(response: http.client.HTTPResponse) -> Iterator[bytes]:
    try:
        while chunk := response.read(_CHUNK):
            yield chunk
        if response.length:  # a connection that closes early ends like a whole file
            raise TransportError(f"download interrupted ({response.length} bytes missing)")
    except (OSError, http.client.HTTPException) as exc:
        raise TransportError(f"download interrupted ({type(exc).__name__})") from None
    finally:
        response.close()


def urllib_get(timeout: float = 60.0) -> Transport:
    """The default transport: a streaming ``GET`` with ``urllib``."""
    opener = urllib.request.build_opener(_KeepAuthOnSameHost)

    def get(url: str, headers: Mapping[str, str]) -> _Body:
        request = urllib.request.Request(url, headers=dict(headers), method="GET")
        try:
            response = opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise TransportError(f"HTTP {exc.code}", status=exc.code) from None
        except (OSError, http.client.HTTPException) as exc:
            raise TransportError(f"request failed ({type(exc).__name__})") from None
        return _Body(response)

    return get


def _chunks(result: bytes | Iterable[bytes]) -> Iterable[bytes]:
    return [result] if isinstance(result, (bytes, bytearray)) else result


# ---------------------------------------------------------------------- urls


def _quote(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


def _host_page(source: Source) -> str:
    return f"https://huggingface.co/datasets/{source.repo}"


def _file_url(source: Source, path: str) -> str:
    if source.kind == "hf":
        return f"https://huggingface.co/datasets/{source.repo}/resolve/{source.revision}/{_quote(path)}"
    if source.kind == "github":
        return f"https://raw.githubusercontent.com/{source.repo}/{source.revision}/{_quote(path)}"
    return path  # url


def _local_path(source: Source, path: str) -> str:
    """Relative path under ``raw_dir`` of ``path`` of ``source``."""
    if source.kind == "url":
        name = urllib.parse.unquote(urllib.parse.urlsplit(path).path.rsplit("/", 1)[-1])
        if not name:
            raise EvalError(f"cannot derive a file name from {path}")
        return name
    return path


def _config_parts(config: str) -> tuple[str, str]:
    """``"name|where=EXPR"`` -> ``("name", "EXPR")``."""
    name, _, tail = config.partition("|")
    if tail and not tail.startswith("where="):
        raise EvalError(f"unknown hf_rows option {tail!r}; use 'config|where=<expression>'")
    return name, tail[len("where=") :]


def rows_path(source: Source) -> str:
    """Relative path of an ``hf_rows`` source under ``raw_dir``."""
    return f"rows/{_config_parts(source.config)[0]}/{source.split}.jsonl"


# ---------------------------------------------------------------------- requests


def _gated_error(source: Source, status: int, token: str | None) -> EvalError:
    if source.kind in {"hf", "hf_rows"}:
        have = "the token was rejected" if token else "no token given"
        return EvalError(
            f"{source.repo}: HTTP {status} ({have}); the dataset is gated or private.  Accept its "
            f"terms at {_host_page(source)} while logged in, then set HF_TOKEN to an access token "
            "of that account"
        )
    return EvalError(f"{source.repo}: HTTP {status} from {source.kind}")


def _request(
    source: Source,
    url: str,
    headers: Mapping[str, str],
    transport: Transport,
    consume: Callable[[Iterable[bytes]], Any],
    *,
    token: str | None,
    retries: int,
    backoff: float,
) -> Any:
    """``consume`` the chunks of ``url``; retry transient failures; map hard ones to EvalError."""
    for attempt in range(retries + 1):
        try:
            return consume(_chunks(transport(url, headers)))
        except TransportError as exc:
            status = exc.status
            if status in (401, 403):
                raise _gated_error(source, status, token) from None
            if status == 404:
                raise EvalError(f"{url}: not found (HTTP 404); check the pinned revision") from None
            transient = status is None or status == 429 or status >= 500
            if not transient:
                raise EvalError(f"{url}: HTTP {status}") from None
            if attempt < retries:
                _sleep(backoff * 2**attempt)
                continue
            if status is None:
                raise EvalError(
                    f"cannot reach {urllib.parse.urlsplit(url).netloc} ({exc}); check the network "
                    "or use offline mode with a populated cache"
                ) from None
            raise EvalError(f"{url}: HTTP {status} after {retries + 1} attempts") from None
    raise AssertionError("unreachable")  # pragma: no cover


def _atomic_write(dest: Path, chunks: Iterable[bytes]) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    digest, size = hashlib.sha256(), 0
    try:
        with tmp.open("wb") as handle:
            for chunk in chunks:
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return size, digest.hexdigest()


def _download(
    source: Source,
    path: str,
    root: Path,
    headers: Mapping[str, str],
    transport: Transport,
    token: str | None,
    retries: int,
    backoff: float,
) -> dict[str, Any]:
    url = _file_url(source, path)
    local = _local_path(source, path)
    dest = root / local
    tmp = dest.with_name(f".{dest.name}.part")
    expected = source.sha256.get(path)

    def consume(chunks: Iterable[bytes]) -> tuple[int, str]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest, size = hashlib.sha256(), 0
        with tmp.open("wb") as handle:
            for chunk in chunks:
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        return size, digest.hexdigest()

    try:
        size, sha = _request(
            source, url, headers, transport, consume, token=token, retries=retries, backoff=backoff
        )
        if expected and sha != expected:
            raise EvalError(
                f"{local}: sha256 mismatch (expected {expected[:12]}…, got {sha[:12]}…); "
                "the upstream file changed or the download is corrupt"
            )
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    entry: dict[str, Any] = {
        "url": url,
        "path": local,
        "bytes": size,
        "sha256": sha,
        "revision": source.revision,
    }
    if local.lower().endswith(".zip"):
        entry["members"] = _extract_zip(dest, dest.parent)
    return entry


def _extract_zip(archive: Path, target: Path) -> list[str]:
    """Extract ``archive`` into ``target``; refuse members that would land outside it."""
    base = target.resolve()
    written: list[str] = []
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("__MACOSX/") or name.endswith(".DS_Store"):
                continue
            out = (base / name).resolve()
            if (
                name.startswith(("/", "\\"))
                or re.match(r"^[A-Za-z]:", name)
                or not out.is_relative_to(base)
            ):
                raise EvalError(f"{archive.name}: unsafe member path {name!r}")

            def pieces(member: str = name) -> Iterator[bytes]:
                with bundle.open(member) as handle:
                    while chunk := handle.read(_CHUNK):
                        yield chunk

            _atomic_write(out, pieces())
            written.append(str(out.relative_to(base)))
    return sorted(written)


def _fetch_rows(
    source: Source,
    root: Path,
    headers: Mapping[str, str],
    transport: Transport,
    token: str | None,
    retries: int,
    backoff: float,
) -> dict[str, Any]:
    name, where = _config_parts(source.config)
    endpoint = "filter" if where else "rows"
    base = {"dataset": source.repo, "config": name, "split": source.split}
    if where:
        base["where"] = where
    local = rows_path(source)
    lines: list[bytes] = []
    offset, total = 0, None
    while total is None or offset < total:
        query = urllib.parse.urlencode({**base, "offset": offset, "length": ROWS_PAGE})
        url = f"https://datasets-server.huggingface.co/{endpoint}?{query}"

        def consume(chunks: Iterable[bytes]) -> Any:
            try:
                page = json.loads(b"".join(chunks))
            except json.JSONDecodeError:
                raise EvalError(
                    f"{source.repo}: the datasets-server returned invalid JSON"
                ) from None
            served = getattr(chunks, "headers", {}).get("X-Revision")
            if served != source.revision:
                raise EvalError(
                    f"{source.repo}: the datasets-server serves revision "
                    f"{served or '(not named)'}, not the pinned {source.revision}; its rows would "
                    "not be the benchmark's"
                )
            return page

        page = _request(
            source,
            url,
            headers,
            transport,
            consume,
            token=token,
            retries=retries,
            backoff=backoff,
        )
        rows = page.get("rows")
        if not isinstance(rows, list) or not isinstance(page.get("num_rows_total"), int):
            raise EvalError(f"{source.repo}: unexpected datasets-server answer ({sorted(page)})")
        total = page["num_rows_total"]
        if not rows and offset < total:
            raise EvalError(f"{source.repo}: the datasets-server stopped at row {offset}/{total}")
        for entry in rows:
            if entry.get("truncated_cells"):
                raise EvalError(
                    f"{source.repo}: row {entry.get('row_idx')} has truncated cells "
                    f"{entry['truncated_cells']}; the datasets-server cannot serve it whole"
                )
            lines.append(json.dumps(entry["row"], ensure_ascii=False).encode() + b"\n")
        offset += len(rows)
    size, sha = _atomic_write(root / local, lines)
    return {
        "url": f"https://datasets-server.huggingface.co/{endpoint}?" + urllib.parse.urlencode(base),
        "path": local,
        "bytes": size,
        "sha256": sha,
        "revision": source.revision,
        "rows": total,
    }


# ---------------------------------------------------------------------- selection and manifest


def _split_matches(tokens: Iterable[str], split: str) -> bool:
    wanted = _SPLIT_TOKENS.get(split, {split})
    return any(t in wanted for t in tokens)


def _wanted(source: Source, split: str | None) -> list[tuple[str, str]]:
    """``(path-as-listed, local path)`` of what ``source`` contributes for ``split``.

    With a ``split``, files whose name carries another split's token (``train``, ``dev``, ``val``,
    ``validation``, ``test``) are skipped; files with no such token are always kept.
    """
    if source.kind == "hf_rows":
        if split is not None and not _split_matches([source.split], split):
            return []
        return [(rows_path(source), rows_path(source))]
    out = []
    for path in source.paths:
        local = _local_path(source, path)
        if split is not None:
            tokens = re.split(r"[^a-z0-9]+", local.lower())
            named = _ALL_SPLIT_TOKENS.intersection(tokens)
            if named and not _split_matches(tokens, split):
                continue
        out.append((path, local))
    return out


def _read_manifest(root: Path) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        return {f["path"]: f for f in raw["files"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _write_manifest(root: Path, spec: BenchmarkSpec, files: Mapping[str, dict[str, Any]]) -> None:
    body = {
        "schema": MANIFEST_SCHEMA,
        "benchmark": spec.id,
        "files": [files[k] for k in sorted(files)],
    }
    _atomic_write(
        root / MANIFEST, [json.dumps(body, indent=2, ensure_ascii=False).encode() + b"\n"]
    )


def _cached(entry: dict[str, Any] | None, root: Path, revision: str) -> bool:
    if not entry or entry.get("revision") != revision:
        return False
    target = root / entry["path"]
    if not target.is_file() or target.stat().st_size != entry.get("bytes"):
        return False
    return all((target.parent / member).is_file() for member in entry.get("members", ()))


def fetch(
    spec: BenchmarkSpec,
    *,
    token: str | None = None,
    refresh: bool = False,
    offline: bool = False,
    transport: Transport | None = None,
    split: str | None = None,
    retries: int = _RETRIES,
    backoff: float = _BACKOFF,
) -> Path:
    """Make the raw files of ``spec`` present under the returned ``raw_dir``.

    ``split`` limits the download to the files of that split (see :func:`_wanted`); the default is
    the benchmark's ``eval_split`` (train sets can be gigabytes) and ``"*"`` fetches every split.
    Files already in the manifest with the same revision are kept unless ``refresh``.
    ``offline`` never opens a connection and raises :class:`EvalError` when a file is missing.
    The token is ``token`` or ``$HF_TOKEN`` and is only sent to huggingface.co.
    """
    root = cache_root() / spec.id
    if not spec.sources:
        return root
    chosen = spec.eval_split if split is None else (None if split == ALL_SPLITS else split)
    token = token or os.environ.get("HF_TOKEN") or None
    manifest = _read_manifest(root)
    todo: list[tuple[Source, str, str]] = []
    for source in spec.sources:
        for path, local in _wanted(source, chosen):
            stale = refresh and not offline
            if stale or not _cached(manifest.get(local), root, source.revision):
                todo.append((source, path, local))
    if not todo:
        return root
    if offline:
        missing = ", ".join(local for _, _, local in todo)
        raise EvalError(
            f"{spec.id}: offline and not in the cache ({root}): {missing}; run `fetch` online first"
        )
    send = transport or urllib_get()
    root.mkdir(parents=True, exist_ok=True)
    for source, path, local in todo:
        headers = {"User-Agent": "vietquant-evals"}
        if token and source.kind in {"hf", "hf_rows"}:
            headers["Authorization"] = f"Bearer {token}"
        if source.kind == "hf_rows":
            entry = _fetch_rows(source, root, headers, send, token, retries, backoff)
        else:
            entry = _download(source, path, root, headers, send, token, retries, backoff)
        manifest[local] = entry
        _write_manifest(root, spec, manifest)
    return root


def sample_items(items: Iterable[EvalItem], n: int, *, seed: int = 0) -> list[EvalItem]:
    """A seeded subset of at least ``n`` items, in the original order.

    Groups (the turns of a conversation, the languages of a problem) are kept whole: groups are
    ranked by a hash of ``seed`` and the group id and taken until ``n`` items are reached, so the
    subset can exceed ``n`` by part of the last group.  The choice depends only on the seed and
    the group ids, not on file order, so it survives a reordered upstream file.
    """
    if isinstance(n, bool) or n < 0:
        raise EvalError("sample must be >= 0")
    items = list(items)
    sizes: dict[str, int] = {}
    for item in items:
        sizes[item.group] = sizes.get(item.group, 0) + 1
    ranked = sorted(sizes, key=lambda group: hashlib.sha256(f"{seed}\x00{group}".encode()).digest())
    chosen: set[str] = set()
    total = 0
    for group in ranked:
        if total >= n:
            break
        chosen.add(group)
        total += sizes[group]
    return [item for item in items if item.group in chosen]


def load_items(
    benchmark_id: str,
    *,
    split: str | None = None,
    limit: int | None = None,
    sample: int | None = None,
    sample_seed: int = 0,
    offline: bool = False,
) -> list[EvalItem]:
    """Fetch (if needed) and adapt ``benchmark_id``; ``split`` defaults to its ``eval_split``.

    ``limit`` keeps the first N items in file order, which is fast but not representative (files
    are often sorted by type or source).  ``sample`` draws a seeded subset with
    :func:`sample_items`; use it to evaluate on part of a benchmark.  Give at most one of them.
    """
    from vietquant.evals import registry

    if limit is not None and sample is not None:
        raise EvalError("give limit or sample, not both")
    spec = registry.get(benchmark_id)
    chosen = split or spec.eval_split
    root = fetch(spec, offline=offline, split=chosen)
    items: Iterable[EvalItem] = registry.adapter(benchmark_id)(root, chosen)
    if limit is not None:
        if limit < 0:
            raise EvalError("limit must be >= 0")
        items = itertools.islice(items, limit)
    if sample is not None:
        return sample_items(items, sample, seed=sample_seed)
    return list(items)
