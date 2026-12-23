"""Hugging Face publishing against a local fake Hub: plans, request sequence, secrets, errors."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vietquant.cli.publish import add_publish_parser, run_publish_command
from vietquant.publish import hf
from vietquant.publish.hf import PublishError, execute, plan_dataset, plan_model

TOKEN = "hf_test_secret_token_123"


class FakeHub:
    """Records every request; answers like the Hub (create, preupload, LFS batch, commit)."""

    def __init__(
        self, *, repo_exists: bool = False, lfs_threshold: int = 1000, chunk: int = 0
    ) -> None:
        self.requests: list[dict] = []
        self.repo_exists = repo_exists
        self.lfs_threshold = lfs_threshold
        self.chunk = chunk
        self.fail: dict[str, int] = {}
        self.stored: dict[str, bytes] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _answer(
                self, status: int, body: object = None, headers: dict | None = None
            ) -> None:
                data = b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                rec = {"method": self.command, "path": self.path, "raw": raw,
                       "auth": self.headers.get("Authorization"),
                       "ctype": self.headers.get("Content-Type")}  # fmt: skip
                outer.requests.append(rec)
                for needle, status in outer.fail.items():
                    if needle in self.path:
                        return self._answer(status, {"error": f"boom {TOKEN}"})
                base = f"http://127.0.0.1:{outer.port}"
                if self.path == "/api/repos/create":
                    return self._answer(409 if outer.repo_exists else 200, {})
                if "/preupload/" in self.path:
                    files = json.loads(raw)["files"]
                    return self._answer(200, {"files": [
                        {"path": f["path"], "uploadMode": "lfs" if f["size"] > outer.lfs_threshold
                         else "regular", "shouldIgnore": f["path"] == "ignored.tmp"} for f in files
                    ]})  # fmt: skip
                if self.path.endswith("/info/lfs/objects/batch"):
                    objs = []
                    for o in json.loads(raw)["objects"]:
                        header = {}
                        if outer.chunk:
                            n = -(-o["size"] // outer.chunk)
                            parts = {str(i + 1): f"{base}/s3/{o['oid']}/{i + 1}" for i in range(n)}
                            header = {"chunk_size": str(outer.chunk), **parts}
                        objs.append({"oid": o["oid"], "size": o["size"], "actions": {
                            "upload": {"href": f"{base}/s3/{o['oid']}" if not outer.chunk
                                       else f"{base}/complete/{o['oid']}", "header": header},
                            "verify": {"href": f"{base}/verify/{o['oid']}"}}})  # fmt: skip
                    return self._answer(200, {"objects": objs})
                if self.path.startswith("/s3/"):
                    outer.stored[self.path] = raw
                    return self._answer(200, None, {"ETag": f'"etag{self.path[-1]}"'})
                if self.path.startswith(("/verify/", "/complete/")):
                    return self._answer(200, {})
                if "/commit/" in self.path:
                    return self._answer(200, {"commitUrl": f"{base}/c/1", "commitOid": "abc123"})
                return self._answer(404, {"error": "unknown"})

            do_POST = do_PUT = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def paths(self) -> list[str]:
        return [f"{r['method']} {r['path']}" for r in self.requests]


@pytest.fixture
def hub():
    server = FakeHub()
    yield server
    server.close()


def make_dataset(tmp_path: Path, *, big: bytes = b"x" * 3000) -> Path:
    folder = tmp_path / "ds"
    (folder / "sft").mkdir(parents=True)
    files = {
        "sft/train.jsonl": b'{"q": 1}\n',
        "big.bin": big,
        "README.md": b"# Dataset card\n\nSynthetic.\n",
    }
    infos = []
    for rel, data in sorted(files.items()):
        (folder / rel).write_bytes(data)
        infos.append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    (folder / "manifest.json").write_text(
        json.dumps({"name": "demo", "files": infos}), encoding="utf-8"
    )
    (folder / ".hidden").write_text("x", encoding="utf-8")
    return folder


def test_dataset_plan_lists_files_hashes_and_endpoints(tmp_path: Path) -> None:
    plan = plan_dataset(make_dataset(tmp_path), "me/demo", private=True)
    paths = [f.path for f in plan.files]
    assert paths == ["README.md", "big.bin", "manifest.json", "sft/train.jsonl"]  # hidden skipped
    big = plan.files[1]
    assert big.sha256 == hashlib.sha256(b"x" * 3000).hexdigest() and big.size == 3000
    d = plan.to_dict()
    assert d["visibility"] == "private" and d["repo_type"] == "dataset"
    assert d["requests"][0] == "POST https://huggingface.co/api/repos/create"
    assert d["requests"][1] == "POST https://huggingface.co/api/datasets/me/demo/preupload/main"
    assert d["requests"][-1] == "POST https://huggingface.co/api/datasets/me/demo/commit/main"
    model = plan_model(_model(tmp_path), "me/m")
    assert model.to_dict()["requests"][-1].endswith("/api/models/me/m/commit/main")
    text = hf.format_plan(plan, token_env="HF_TOKEN", token_present=True)
    assert "$HF_TOKEN is set" in text and "big.bin" in text and big.sha256[:16] in text


def _model(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "README.md").write_text(
        "---\nlicense: apache-2.0\n---\n# Model card\n", encoding="utf-8"
    )
    (folder / "weights.bin").write_bytes(b"w" * 50)
    return folder


def test_dataset_plan_refuses_a_broken_manifest(tmp_path: Path) -> None:
    folder = make_dataset(tmp_path)
    (folder / "sft/train.jsonl").write_text("tampered", encoding="utf-8")
    with pytest.raises(PublishError, match="manifest check.*train.jsonl"):
        plan_dataset(folder, "me/demo")
    with pytest.raises(PublishError, match="manifest"):
        plan_dataset(tmp_path / "empty", "me/demo")


def test_plan_input_validation(tmp_path: Path) -> None:
    folder = make_dataset(tmp_path)
    for repo in ("demo", "a/b/c", "me/ bad", "../x/y"):
        with pytest.raises(PublishError, match="repo"):
            plan_dataset(folder, repo)
    with pytest.raises(PublishError, match="revision"):
        plan_dataset(folder, "me/demo", revision="../main")
    with pytest.raises(PublishError, match="endpoint"):
        plan_dataset(folder, "me/demo", endpoint="http://example.com")
    with pytest.raises(PublishError, match="endpoint"):
        plan_dataset(folder, "me/demo", endpoint="ftp://localhost")
    (folder / "README.md").write_text("Guaranteed returns, buy now.", encoding="utf-8")
    # README is part of the manifest: rewrite it so verification passes and the lint refuses
    manifest = json.loads((folder / "manifest.json").read_text())
    for info in manifest["files"]:
        if info["path"] == "README.md":
            data = (folder / "README.md").read_bytes()
            info.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PublishError, match="advisory"):
        plan_dataset(folder, "me/demo")


def test_model_needs_a_card_and_files(tmp_path: Path) -> None:
    folder = _model(tmp_path)
    (folder / "README.md").unlink()
    with pytest.raises(PublishError, match="README.md"):
        plan_model(folder, "me/m")
    (folder / "README.md").write_text("# card", encoding="utf-8")
    (folder / "weights.bin").unlink()
    with pytest.raises(PublishError, match="no model files"):
        plan_model(folder, "me/m")


def test_licensed_data_in_the_folder_is_refused_before_anything_is_planned(
    tmp_path: Path,
) -> None:
    from vietquant.data.pack import build_pack, write_pack

    folder = _model(tmp_path)
    data = folder / "data"
    data.mkdir()
    (data / "own.csv").write_text("date,value\n2024-01-02,1\n", encoding="utf-8")
    (data / "vendor.csv").write_text("date,value\n2024-01-02,2\n", encoding="utf-8")
    vendor_terms = {"vendor.csv": {"redistribution": "check terms"}}
    pack = build_pack(
        "p", [data], licence="Synthetic, CC0", redistribution="allowed", overrides=vendor_terms
    )
    write_pack(pack, data)
    with pytest.raises(PublishError, match=r"data/vendor\.csv: may not be redistributed"):
        plan_model(folder, "me/m")
    (data / "vendor.csv").unlink()  # pack.json alone describes it; the bytes stay home
    plan = plan_model(folder, "me/m")
    paths = [f.path for f in plan.files]
    assert paths == ["README.md", "data/own.csv", "data/pack.json", "weights.bin"]
    assert any("the 1 file(s) they describe" in n for n in plan.notes)
    (data / "own.csv").write_text("date,value\n2024-01-02,9\n", encoding="utf-8")
    with pytest.raises(PublishError, match=r"data/own\.csv: differs from the SHA-256"):
        plan_model(folder, "me/m")


def test_lake_partitions_no_pack_describes_are_refused(tmp_path: Path) -> None:
    folder = _model(tmp_path)
    part = folder / "lake/kind=bars/interval=1d/venue=HOSE/symbol=HPG/year=2025"
    part.mkdir(parents=True)
    (part / "part-0.parquet").write_bytes(b"PAR1")
    (folder / "lake" / "pack.json").write_text('{"note": "not a data pack"}', encoding="utf-8")
    with pytest.raises(PublishError, match="lake data no data pack in the folder describes"):
        plan_model(folder, "me/m")


def test_symlinks_are_refused(tmp_path: Path) -> None:
    folder = _model(tmp_path)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (folder / "link.txt").symlink_to(outside)
    with pytest.raises(PublishError, match="symbolic link"):
        plan_model(folder, "me/m")


def test_request_sequence_regular_and_lfs_files(tmp_path: Path, hub: FakeHub) -> None:
    folder = make_dataset(tmp_path)
    plan = plan_dataset(folder, "me/demo", endpoint=hub.url, message="Add data")
    result = execute(plan, TOKEN)
    assert hub.paths() == [
        "POST /api/repos/create",
        "POST /api/datasets/me/demo/preupload/main",
        "POST /datasets/me/demo.git/info/lfs/objects/batch",
        f"PUT /s3/{plan.files[1].sha256}",
        f"POST /verify/{plan.files[1].sha256}",
        "POST /api/datasets/me/demo/commit/main",
    ]
    create = json.loads(hub.requests[0]["raw"])
    assert create == {
        "name": "demo",
        "organization": "me",
        "type": "dataset",
        "visibility": "public",
    }
    pre = json.loads(hub.requests[1]["raw"])["files"]
    big = next(f for f in pre if f["path"] == "big.bin")
    assert big["size"] == 3000 and base64.b64decode(big["sample"]) == b"x" * 512
    batch = json.loads(hub.requests[2]["raw"])
    assert batch["objects"] == [{"oid": plan.files[1].sha256, "size": 3000}]
    assert batch["transfers"] == ["basic", "multipart"] and batch["hash_algo"] == "sha256"
    assert hub.stored[f"/s3/{plan.files[1].sha256}"] == b"x" * 3000
    commit = hub.requests[-1]
    assert commit["ctype"] == "application/x-ndjson"
    lines = [json.loads(x) for x in commit["raw"].decode().splitlines()]
    assert lines[0] == {"key": "header", "value": {"summary": "Add data", "description": ""}}
    by_path = {ln["value"]["path"]: ln for ln in lines[1:]}
    lfs_value = {"path": "big.bin", "algo": "sha256", "oid": plan.files[1].sha256, "size": 3000}
    assert by_path["big.bin"] == {"key": "lfsFile", "value": lfs_value}
    small = by_path["sft/train.jsonl"]
    assert small["key"] == "file" and small["value"]["encoding"] == "base64"
    assert base64.b64decode(small["value"]["content"]) == b'{"q": 1}\n'
    assert set(by_path) == {"README.md", "big.bin", "manifest.json", "sft/train.jsonl"}
    assert result == {"commit_url": f"{hub.url}/c/1", "commit_oid": "abc123", "files": 4,
                      "lfs_files": 1, "ignored": []}  # fmt: skip


def test_token_goes_only_to_the_hub_and_never_into_errors(tmp_path: Path, hub: FakeHub) -> None:
    plan = plan_dataset(make_dataset(tmp_path), "me/demo", endpoint=hub.url)
    execute(plan, TOKEN)
    assert all(r["auth"] == f"Bearer {TOKEN}" for r in hub.requests)  # fake shares the hub origin
    hub.fail["/commit/"] = 500
    with pytest.raises(PublishError) as err:
        execute(plan, TOKEN)
    assert "HTTP 500" in str(err.value) and TOKEN not in str(err.value) and "***" in str(err.value)


def test_existing_repo_is_reused_and_errors_stop_the_run(tmp_path: Path) -> None:
    hub = FakeHub(repo_exists=True)
    try:
        plan = plan_model(_model(tmp_path), "me/m", endpoint=hub.url)
        execute(plan, TOKEN)
        assert hub.paths()[0] == "POST /api/repos/create" and hub.paths()[-1].endswith(
            "/commit/main"
        )
        assert json.loads(hub.requests[0]["raw"])["type"] == "model"
        hub.requests.clear()
        hub.fail["/api/repos/create"] = 403
        with pytest.raises(PublishError, match="create repository: HTTP 403"):
            execute(plan, TOKEN)
        assert hub.paths() == ["POST /api/repos/create"]
        with pytest.raises(PublishError, match="token"):
            execute(plan, "")
    finally:
        hub.close()


def test_multipart_upload_and_ignored_files(tmp_path: Path) -> None:
    hub = FakeHub(chunk=1000)
    try:
        folder = make_dataset(tmp_path, big=bytes(range(256)) * 11 + b"y" * 184)
        (folder / "ignored.tmp").write_bytes(b"i")
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["files"].append(
            {"path": "ignored.tmp", "bytes": 1, "sha256": hashlib.sha256(b"i").hexdigest()}
        )
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        plan = plan_dataset(folder, "me/demo", endpoint=hub.url)
        result = execute(plan, TOKEN)
        oid = next(f.sha256 for f in plan.files if f.path == "big.bin")
        puts = [r for r in hub.requests if r["method"] == "PUT"]
        assert [p["path"] for p in puts] == [f"/s3/{oid}/{i}" for i in (1, 2, 3)]
        assert [len(p["raw"]) for p in puts] == [1000, 1000, 1000]
        assert b"".join(p["raw"] for p in puts) == bytes(range(256)) * 11 + b"y" * 184
        done = next(r for r in hub.requests if r["path"] == f"/complete/{oid}")
        assert json.loads(done["raw"]) == {"oid": oid, "parts": [
            {"partNumber": i, "etag": f'"etag{i}"'} for i in (1, 2, 3)]}  # fmt: skip
        commit = [json.loads(x) for x in hub.requests[-1]["raw"].decode().splitlines()]
        assert "ignored.tmp" not in {ln["value"].get("path") for ln in commit[1:]}
        assert result["ignored"] == ["ignored.tmp"] and result["lfs_files"] == 1
    finally:
        hub.close()


def test_redirects_are_not_followed(tmp_path: Path) -> None:
    class Redirect(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(307)
            self.send_header("Location", "http://127.0.0.1:1/steal")
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        plan = plan_model(
            _model(tmp_path), "me/m", endpoint=f"http://127.0.0.1:{server.server_address[1]}"
        )
        with pytest.raises(PublishError, match="HTTP 307"):
            execute(plan, TOKEN)
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ CLI


def _cli(*argv: str) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    add_publish_parser(parser.add_subparsers(dest="command", required=True))
    return run_publish_command(parser.parse_args(["publish", *argv]))


def test_cli_defaults_to_a_dry_run_that_sends_nothing(
    tmp_path: Path, hub: FakeHub, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    folder = make_dataset(tmp_path)
    assert _cli("hf-dataset", str(folder), "--repo", "me/demo", "--endpoint", hub.url) == 0
    out = capsys.readouterr().out
    assert "plan: publish dataset me/demo" in out and "dry run: nothing was sent" in out
    assert TOKEN not in out and hub.requests == []
    assert _cli("hf-dataset", str(folder), "--repo", "me/demo", "--dry-run", "--json") == 0
    assert json.loads(capsys.readouterr().out)["files"][0]["path"] == "README.md"
    assert _cli("hf-dataset", str(folder), "--repo", "me/demo", "--yes", "--dry-run") == 2
    assert "exclude each other" in capsys.readouterr().err


def test_cli_yes_publishes_with_the_token_from_the_named_variable(
    tmp_path: Path, hub: FakeHub, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _model(tmp_path)
    args = ("hf-model", str(folder), "--repo", "me/m", "--endpoint", hub.url, "--yes",
            "--token-env", "MY_HF", "--private")  # fmt: skip
    monkeypatch.delenv("MY_HF", raising=False)
    assert _cli(*args) == 2
    err = capsys.readouterr().err
    assert "MY_HF is not set" in err and hub.requests == []
    monkeypatch.setenv("MY_HF", TOKEN)
    assert _cli(*args) == 0
    out = capsys.readouterr().out
    assert f"published: {hub.url}/c/1" in out and TOKEN not in out
    assert json.loads(hub.requests[0]["raw"])["visibility"] == "private"
    assert hub.requests[0]["auth"] == f"Bearer {TOKEN}"


def test_cli_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert _cli("hf-dataset", str(tmp_path / "none"), "--repo", "me/demo") == 2
    assert "vietquant: error" in capsys.readouterr().err
    assert _cli("hf-model", str(_model(tmp_path)), "--repo", "bad") == 2
