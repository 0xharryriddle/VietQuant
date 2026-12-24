"""Fetching raw benchmark files with a fake transport: manifest, integrity, errors, paging."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import threading
import urllib.parse
import zipfile
from pathlib import Path

import pytest

from vietquant.evalbench.runners import TransportError
from vietquant.evals import fetch as F
from vietquant.evals.core import BenchmarkSpec, EvalError, Source

REV = "a" * 40


def spec(*sources: Source, gated: bool = False) -> BenchmarkSpec:
    return BenchmarkSpec(
        id="toy",
        title="Toy",
        domain="finance",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="MIT",
        paper="",
        year=2025,
        sources=sources,
        eval_split="dev",
        metric="m",
        description="d",
        gated=gated,
        scorer="numeric",
    )


class Fake:
    """Serves ``routes`` (url -> bytes or exception) and records every request."""

    def __init__(self, routes: dict) -> None:
        self.routes, self.calls = routes, []

    def __call__(self, url: str, headers):
        self.calls.append((url, dict(headers)))
        out = self.routes[url]
        if isinstance(out, Exception):
            raise out
        if isinstance(out, list):  # successive answers
            out = out.pop(0)
            if isinstance(out, Exception):
                raise out
        return out


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETQUANT_EVALS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    sleeps: list[float] = []
    monkeypatch.setattr(F, "_sleep", sleeps.append)
    return sleeps


GH = f"https://raw.githubusercontent.com/o/r/{REV}/"
HF = f"https://huggingface.co/datasets/org/name/resolve/{REV}/"


def test_cache_root_follows_the_environment(tmp_path) -> None:
    assert F.cache_root() == tmp_path / "cache"


def test_fetch_writes_files_and_manifest() -> None:
    body = b'{"a": 1}'
    fake = Fake(
        {GH + "dataset/dev.json": [body[:3], body[3:]] and body, HF + "sub%20dir/f.csv": b"x,y\n"}
    )
    toy = spec(
        Source("github", "o/r", REV, ("dataset/dev.json",)),
        Source("hf", "org/name", REV, ("sub dir/f.csv",)),
    )
    root = F.fetch(toy, transport=fake)
    assert (root / "dataset/dev.json").read_bytes() == body
    assert (root / "sub dir/f.csv").read_bytes() == b"x,y\n"
    manifest = json.loads((root / "manifest.json").read_text())
    entry = {f["path"]: f for f in manifest["files"]}["dataset/dev.json"]
    assert entry == {
        "url": GH + "dataset/dev.json",
        "path": "dataset/dev.json",
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "revision": REV,
    }
    assert manifest["benchmark"] == "toy"
    assert not list(root.rglob("*.part"))
    # second call: everything cached, no request
    again = Fake({})
    assert F.fetch(toy, transport=again) == root and not again.calls
    # refresh downloads again
    F.fetch(toy, transport=fake, refresh=True)
    assert len(fake.calls) == 4


def test_streamed_chunks_are_joined() -> None:
    fake = Fake({GH + "a.bin": [iter([b"ab", b"cd", b"ef"])]})
    root = F.fetch(spec(Source("github", "o/r", REV, ("a.bin",))), transport=fake)
    assert (root / "a.bin").read_bytes() == b"abcdef"


def test_a_download_that_breaks_off_is_no_whole_file(monkeypatch) -> None:
    whole, asked = b'{"id": 1}\n{"id": 2}\n', []
    monkeypatch.setattr(F, "_sleep", lambda seconds: None)

    def serve(server: socket.socket) -> None:
        for sent in (10, len(whole)):  # the first connection closes after one of two lines
            connection, _ = server.accept()
            with connection:
                asked.append(connection.recv(65_536))
                head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(whole)}\r\n\r\n"
                connection.sendall(head.encode() + whole[:sent])

    with socket.create_server(("127.0.0.1", 0)) as server:
        thread = threading.Thread(target=serve, args=(server,), daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.getsockname()[1]}/items.jsonl"
        root = F.fetch(spec(Source("url", paths=(url,))), transport=F.urllib_get(5))
        thread.join(5)
    assert len(asked) == 2 and (root / "items.jsonl").read_bytes() == whole


def test_pinned_sha256_mismatch_is_rejected() -> None:
    good = hashlib.sha256(b"real").hexdigest()
    toy = spec(Source("github", "o/r", REV, ("a.json",), sha256={"a.json": good}))
    with pytest.raises(EvalError, match="sha256 mismatch"):
        F.fetch(toy, transport=Fake({GH + "a.json": b"tampered"}))
    root = F.cache_root() / "toy"
    assert not (root / "a.json").exists() and not list(root.rglob("*.part"))
    assert (
        F.fetch(toy, transport=Fake({GH + "a.json": b"real"})) / "a.json"
    ).read_bytes() == b"real"


def test_gated_dataset_error_names_the_terms_page() -> None:
    toy = spec(Source("hf", "org/name", REV, ("f.json",)), gated=True)
    fake = Fake({HF + "f.json": TransportError("HTTP 401", status=401)})
    with pytest.raises(EvalError) as err:
        F.fetch(toy, transport=fake)
    text = str(err.value)
    assert "https://huggingface.co/datasets/org/name" in text and "HF_TOKEN" in text
    assert len(fake.calls) == 1  # no retry on 401


def test_token_goes_only_to_huggingface(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "tok123")
    fake = Fake({GH + "a.json": b"1", HF + "b.json": b"2"})
    toy = spec(
        Source("github", "o/r", REV, ("a.json",)), Source("hf", "org/name", REV, ("b.json",))
    )
    F.fetch(toy, transport=fake)
    headers = {url: h for url, h in fake.calls}
    assert "Authorization" not in headers[GH + "a.json"]
    assert headers[HF + "b.json"]["Authorization"] == "Bearer tok123"
    explicit = Fake({HF + "b.json": b"2"})
    F.fetch(
        spec(Source("hf", "org/name", REV, ("b.json",))),
        transport=explicit,
        token="mine",
        refresh=True,
    )
    assert explicit.calls[0][1]["Authorization"] == "Bearer mine"


def test_offline_never_connects_and_names_what_is_missing() -> None:
    toy = spec(Source("github", "o/r", REV, ("a.json",)))
    boom = Fake({})
    with pytest.raises(EvalError, match=r"offline.*a\.json"):
        F.fetch(toy, offline=True, transport=boom)
    assert not boom.calls
    F.fetch(toy, transport=Fake({GH + "a.json": b"1"}))
    assert F.fetch(toy, offline=True, transport=boom).name == "toy" and not boom.calls


def test_unreachable_network_is_an_eval_error_after_retries(cache) -> None:
    toy = spec(Source("github", "o/r", REV, ("a.json",)))
    fake = Fake({GH + "a.json": TransportError("request failed (URLError)")})
    with pytest.raises(EvalError, match="cannot reach raw.githubusercontent.com"):
        F.fetch(toy, transport=fake, retries=3, backoff=0.5)
    assert len(fake.calls) == 4 and cache == [0.5, 1.0, 2.0]


def test_429_and_5xx_are_retried_then_succeed(cache) -> None:
    toy = spec(Source("github", "o/r", REV, ("a.json",)))
    fake = Fake(
        {GH + "a.json": [TransportError("x", status=429), TransportError("x", status=503), b"ok"]}
    )
    root = F.fetch(toy, transport=fake)
    assert (root / "a.json").read_bytes() == b"ok" and len(cache) == 2


def test_404_is_not_retried() -> None:
    toy = spec(Source("github", "o/r", REV, ("a.json",)))
    fake = Fake({GH + "a.json": TransportError("x", status=404)})
    with pytest.raises(EvalError, match="not found"):
        F.fetch(toy, transport=fake)
    assert len(fake.calls) == 1


def test_split_limits_the_download() -> None:
    paths = ("dataset/train.json", "dataset/dev.json", "dataset/test.json", "notes/readme.json")
    toy = spec(Source("github", "o/r", REV, paths))
    fake = Fake({GH + p: b"[]" for p in paths})
    root = F.fetch(toy, transport=fake)  # default: the eval split (dev) plus unnamed files
    assert sorted(p.rsplit("/", 2)[-1] for p, _ in [(u, 0) for u, _ in fake.calls]) == [
        "dev.json",
        "readme.json",
    ]
    F.fetch(toy, transport=fake, split="test")
    assert (root / "dataset/test.json").exists() and not (root / "dataset/train.json").exists()
    F.fetch(toy, transport=fake, split=F.ALL_SPLITS)
    assert (root / "dataset/train.json").exists()


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def test_zip_is_extracted_beside_itself() -> None:
    blob = _zip({"data/dev.json": b"[1]", "data/train.json": b"[2]", "__MACOSX/x": b""})
    toy = spec(Source("github", "o/r", REV, ("data.zip",)))
    root = F.fetch(toy, transport=Fake({GH + "data.zip": blob}))
    assert (root / "data/dev.json").read_bytes() == b"[1]"
    assert not (root / "__MACOSX").exists()
    members = json.loads((root / "manifest.json").read_text())["files"][0]["members"]
    assert members == ["data/dev.json", "data/train.json"]
    (root / "data/dev.json").unlink()  # a damaged cache is fetched again
    again = Fake({GH + "data.zip": blob})
    F.fetch(toy, transport=again)
    assert len(again.calls) == 1 and (root / "data/dev.json").exists()


@pytest.mark.parametrize("name", ["../evil.txt", "data/../../evil.txt", "/abs/evil.txt"])
def test_zip_path_traversal_is_refused(name, tmp_path) -> None:
    toy = spec(Source("github", "o/r", REV, ("data.zip",)))
    with pytest.raises(EvalError, match="unsafe member path"):
        F.fetch(toy, transport=Fake({GH + "data.zip": _zip({"ok.txt": b"1", name: b"x"})}))
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "cache" / "evil.txt").exists()
    assert not Path("/abs/evil.txt").exists()


# ---------------------------------------------------------------------- hf_rows


class Page(list):
    """One answer as chunks, with response headers."""

    def __init__(self, body: bytes, **headers: str) -> None:
        super().__init__([body])
        self.headers = {k.replace("_", "-"): v for k, v in headers.items()}


def rows_server(total: int, *, endpoint: str = "rows", truncated: int | None = None):
    def route(url: str, headers):
        parsed = urllib.parse.urlsplit(url)
        assert parsed.netloc == "datasets-server.huggingface.co"
        assert parsed.path == f"/{endpoint}"
        query = dict(urllib.parse.parse_qsl(parsed.query))
        offset, length = int(query["offset"]), int(query["length"])
        assert length == 100 and query["dataset"] == "org/name" and query["split"] == "test"
        rows = [
            {
                "row_idx": i,
                "row": {"n": i, "text": f"ligne é {i}"},
                "truncated_cells": ["text"] if i == truncated else [],
            }
            for i in range(offset, min(offset + length, total))
        ]
        body = json.dumps({"rows": rows, "num_rows_total": total, "features": []}).encode()
        return Page(body, X_Revision=REV)

    return route


class Rows(Fake):
    def __init__(self, route) -> None:
        super().__init__({})
        self.route = route

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        return self.route(url, headers)


def test_hf_rows_pages_through_num_rows_total() -> None:
    fake = Rows(rows_server(250))
    toy = spec(Source("hf_rows", "org/name", REV, config="default", split="test"))
    root = F.fetch(toy, transport=fake, split="test")
    lines = (root / "rows/default/test.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["n"] for x in lines] == list(range(250))
    assert "ligne é 7" in lines[7]
    offsets = [
        dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query))["offset"]
        for u, _ in fake.calls
    ]
    assert offsets == ["0", "100", "200"]
    entry = json.loads((root / "manifest.json").read_text())["files"][0]
    assert entry["path"] == "rows/default/test.jsonl" and entry["rows"] == 250


def test_hf_rows_refuses_rows_of_another_revision() -> None:
    toy = spec(Source("hf_rows", "org/name", REV, config="default", split="test"))
    body = json.dumps({"rows": [], "num_rows_total": 0}).encode()
    for answer in (Page(body, X_Revision="b" * 40), Page(body)):
        with pytest.raises(EvalError, match=f"not the pinned {REV}"):
            F.fetch(toy, transport=Rows(lambda u, h, a=answer: a), split="test")
        assert not (F.cache_root() / "toy/rows/default/test.jsonl").exists()


def test_hf_rows_where_uses_the_filter_endpoint() -> None:
    fake = Rows(rows_server(3, endpoint="filter"))
    where = "\"category\"='business'"
    toy = spec(Source("hf_rows", "org/name", REV, config=f"default|where={where}", split="test"))
    root = F.fetch(toy, transport=fake, split="test")
    url = fake.calls[0][0]
    assert "/filter?" in url
    assert dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))["where"] == where
    assert dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))["config"] == "default"
    assert (root / "rows/default/test.jsonl").is_file()
    with pytest.raises(EvalError, match="unknown hf_rows option"):
        F.rows_path(Source("hf_rows", "org/name", REV, config="default|limit=3", split="test"))


def test_hf_rows_skips_other_splits_and_refuses_truncated_cells() -> None:
    toy = spec(
        Source("hf_rows", "org/name", REV, config="default", split="train"),
        Source("hf_rows", "org/name", REV, config="default", split="test"),
    )
    fake = Rows(rows_server(2))
    F.fetch(toy, transport=fake, split="test")
    assert all("split=test" in u for u, _ in fake.calls)
    bad = Rows(rows_server(5, truncated=3))
    with pytest.raises(EvalError, match="truncated cells"):
        F.fetch(toy, transport=bad, split="test", refresh=True)
    # a failed fetch leaves no half-written file behind
    assert not list((F.cache_root() / "toy").rglob("*.jsonl.part"))


def test_hf_rows_gated_message() -> None:
    toy = spec(Source("hf_rows", "org/name", REV, config="default", split="test"), gated=True)
    fake = Rows(lambda u, h: (_ for _ in ()).throw(TransportError("HTTP 401", status=401)))
    with pytest.raises(EvalError, match="huggingface.co/datasets/org/name"):
        F.fetch(toy, transport=fake, split="test")


def test_url_source_uses_the_last_path_segment() -> None:
    url = "https://example.org/files/my%20data.json?x=1"
    toy = spec(Source("url", paths=(url,)))
    root = F.fetch(toy, transport=Fake({url: b"{}"}))
    assert (root / "my data.json").read_bytes() == b"{}"


def test_load_items_limit_and_split_for_a_builtin_benchmark() -> None:
    items = F.load_items("vietquant-bank-heldout", limit=4, offline=True)
    assert len(items) == 4
    with pytest.raises(EvalError, match="only the split 'test'"):
        F.load_items("vietquant-bank-heldout", split="train", limit=1)
    with pytest.raises(EvalError, match="limit"):
        F.load_items("vietquant-bank-heldout", limit=-1)


def test_sample_is_seeded_keeps_groups_whole_and_ignores_file_order() -> None:
    items = F.load_items("vietquant-bank-heldout")
    first = F.load_items("vietquant-bank-heldout", sample=40)
    again = F.load_items("vietquant-bank-heldout", sample=40)
    assert [i.id for i in first] == [i.id for i in again]
    assert 40 <= len(first) <= 41  # two languages per problem: at most one item over
    groups = {i.group for i in first}
    assert all((i.group in groups) == (i in first) for i in items)  # whole groups, file order
    assert [i.id for i in first] == [i.id for i in items if i.group in groups]
    # the first 40 items of the file are one answer type; the sample is not
    head = {i.target.value["type"] for i in items[:40]}
    assert "number" not in head and "number" in {i.target.value["type"] for i in first}
    assert {i.id for i in F.sample_items(reversed(items), 40)} == {i.id for i in first}
    other = F.load_items("vietquant-bank-heldout", sample=40, sample_seed=1)
    assert {i.id for i in other} != {i.id for i in first}
    assert F.sample_items(items, 0) == [] and len(F.sample_items(items, 10**6)) == len(items)


def test_sample_and_limit_are_exclusive() -> None:
    with pytest.raises(EvalError, match="limit or sample"):
        F.load_items("vietquant-bank-heldout", limit=5, sample=5)
    with pytest.raises(EvalError, match="sample must be"):
        F.sample_items([], -1)
