"""``vietquant evals``: the command line end to end against a local OpenAI-compatible server."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from test_evals_run import make_items, spec

from vietquant.card import load_card, verify_card
from vietquant.cli.evals import add_evals_parser, run_evals_command
from vietquant.evals import fetch as fetch_module
from vietquant.evals.core import EvalError, Target

SPECS = {
    "syn-num": spec("syn-num"),
    "syn-two": replace(spec("syn-two"), domain="finance"),
    "syn-env": replace(spec("syn-env"), tier="adapter", scorer="exact"),
    "syn-judged": replace(spec("syn-judged"), tier="extended", judge=True),
}


class Handler(BaseHTTPRequestHandler):
    """Item ``i`` (the number ``i + 1``) is answered right when ``server.right(i)``.  The model
    ``judge`` finds every answer right.  ``fail``: the models whose requests fail."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = self.server
        server.requests.append({"auth": self.headers.get("Authorization"), "body": body})
        if body["model"] in server.fail:
            self.send_response(server.fail[body["model"]])
            self.end_headers()
            self.wfile.write(b'{"error": "out of order"}')
            return
        try:
            number = int(body["messages"][-1]["content"].split()[-1].rstrip("."))
        except ValueError:  # a real benchmark prompt: answer with nothing gradable
            number = 0
        texts = [f"Final answer: {number if server.right(number - 1) else -1}"]
        if body["model"].endswith("judge"):
            texts = ['{"correct": true, "reason": "same"}']
        data = json.dumps(
            {
                "choices": [{"message": {"content": t}} for t in texts],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@contextmanager
def serving(right):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.fail, server.right = [], {}, right
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def endpoint():
    """Right on every second item."""
    with serving(lambda i: i % 2 == 0) as server:
        yield server


@pytest.fixture(autouse=True)
def registry(monkeypatch, tmp_path):
    """A registry of synthetic benchmarks; nothing is downloaded."""
    module = ModuleType("vietquant.evals.registry")
    suites = {"demo": ("syn-num", "syn-two", "syn-env")}

    def get(benchmark_id: str):
        if benchmark_id not in SPECS:
            raise EvalError(f"unknown benchmark {benchmark_id!r}")
        return SPECS[benchmark_id]

    def select(*, ids=None, suite=None, domain=None, tier=None, family=None):
        if suite is not None and suite not in suites:
            raise EvalError(f"unknown suite {suite!r}")
        chosen = [SPECS[i] for i in (suites[suite] if suite else SPECS)]
        return [
            s
            for s in chosen
            if (domain is None or s.domain == domain)
            and (tier is None or s.tier == tier)
            and (family is None or s.family == family)
        ]

    module.get, module.select, module.SUITES = get, select, suites
    monkeypatch.setitem(sys.modules, "vietquant.evals.registry", module)

    sample_items = fetch_module.sample_items

    def load_items(
        benchmark_id, *, split=None, limit=None, sample=None, sample_seed=0, offline=False
    ):
        items = [replace(i, benchmark=benchmark_id) for i in make_items(8, per_group=2)]
        if benchmark_id == "syn-judged":
            items = [replace(i, target=Target("judge", str(i.target.value))) for i in items]
        if sample is not None:
            return sample_items(items, sample, seed=sample_seed)
        return items[:limit] if limit is not None else items

    monkeypatch.setattr(fetch_module, "load_items", load_items)
    monkeypatch.setattr(
        fetch_module, "fetch", lambda s, offline=False, refresh=False, **k: tmp_path / s.id
    )
    monkeypatch.delenv("VIETQUANT_LLM_API_KEY", raising=False)
    monkeypatch.delenv("VIETQUANT_LLM_BASE_URL", raising=False)


def run(capsys, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="vietquant")
    add_evals_parser(parser.add_subparsers(dest="command", required=True))
    try:
        args = parser.parse_args(["evals", *argv])
    except SystemExit as exc:
        return int(exc.code or 0), "", capsys.readouterr().err
    code = run_evals_command(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- registry commands


def test_list_info_fetch_export(tmp_path, capsys) -> None:
    code, out, _ = run(capsys, "list", "--json", "--suite", "demo", "--domain", "finance")
    assert code == 0 and [s["id"] for s in json.loads(out)] == ["syn-two"]
    code, out, _ = run(capsys, "list", "--markdown", "--tier", "adapter")
    assert code == 0 and "`syn-env`" in out and "syn-num" not in out
    code, out, _ = run(capsys, "list")
    assert "syn-num" in out
    code, out, _ = run(capsys, "info", "syn-num", "--json")
    assert code == 0 and json.loads(out)["id"] == "syn-num"
    assert run(capsys, "info", "syn-num")[0] == 0
    code, out, _ = run(capsys, "fetch", "--suite", "demo", "--offline")
    assert code == 0 and "syn-two" in out

    target = tmp_path / "items.jsonl"
    code, out, _ = run(capsys, "export", "syn-num", "--out", str(target), "--limit", "3")
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert code == 0 and len(rows) == 3 and rows[0]["target"]["scorer"] == "numeric"
    run(capsys, "export", "syn-num", "--out", str(target), "--prompts-only")
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(rows) == 8 and all("target" not in r for r in rows)


def test_unknown_benchmark_and_missing_arguments_exit_2(capsys) -> None:
    assert run(capsys, "info", "nope")[0] == 2
    code, _, err = run(capsys, "fetch")
    assert code == 2 and "benchmark id or --suite" in err
    assert run(capsys, "list", "--suite", "nope")[0] == 2
    assert run(capsys, "run", "syn-num")[0] == 2  # --model and --out are required


def test_dispatcher_registers_evals(capsys) -> None:
    from vietquant.cli.main import main

    assert main(["evals", "list"]) == 0
    assert "syn-num" in capsys.readouterr().out


# ---------------------------------------------------------------------- run


def test_run_writes_result_card_and_metrics(tmp_path, endpoint, capsys, monkeypatch) -> None:
    monkeypatch.setenv("VIETQUANT_LLM_API_KEY", "sk-cli-secret-1")
    out_dir = tmp_path / "out"
    code, out, err = run(
        capsys, "run", "syn-num", "--model", "tiny", "--base-url", endpoint.url,
        "--n", "2", "--seed", "5", "--limit", "6", "--out", str(out_dir), "--card",
        "--cache", str(tmp_path / "cache.jsonl"), "--date", "2026-02-02",
    )  # fmt: skip
    assert code == 0, err
    result = read(out_dir / "syn-num.json")
    # even items right in both samples: 3 of 6 items -> mean 0.5, pass@2 0.5
    assert result["metrics"]["mean"] == 0.5 and result["metrics"]["pass@k"] == {"1": 0.5, "2": 0.5}
    assert result["n_items"] == 6 and result["date"] == "2026-02-02" and result["label"] == "tiny"
    assert "pass@2 50.0%" in out
    card = load_card(out_dir / "syn-num.card.json")
    assert verify_card(card) == [] and card.kind == "bench"
    assert "sk-cli-secret-1" not in (out_dir / "syn-num.json").read_text() + out + err
    assert {r["auth"] for r in endpoint.requests} == {"Bearer sk-cli-secret-1"}
    assert "--seed" in card.provenance["command"] and "sk-" not in card.provenance["command"]
    # n is not served: one probe, then seeded single requests (seed + sample index)
    assert {r["body"].get("seed") for r in endpoint.requests} >= {5, 6}


def test_run_has_no_api_key_flag(capsys) -> None:
    code, _, err = run(capsys, "run", "syn-num", "--model", "m", "--out", "x", "--api-key", "k")
    assert code == 2 and "--api-key" in err


def test_run_suite_aggregates_and_skips_adapters(tmp_path, endpoint, capsys) -> None:
    out_dir = tmp_path / "suite"
    code, out, err = run(
        capsys, "run", "--suite", "demo", "--model", "tiny", "--base-url", endpoint.url,
        "--out", str(out_dir),
    )  # fmt: skip
    assert code == 0, err
    assert "skipping syn-env" in err
    suite = read(out_dir / "suite.json")
    assert suite["schema"] == "vietquant.evals.suite/1" and suite["n_benchmarks"] == 2
    assert suite["macro"] == 0.5 and set(suite["domains"]) == {"quant", "finance"}
    assert (out_dir / "syn-two.json").exists() and not (out_dir / "syn-env.json").exists()
    code, _, err = run(capsys, "run", "syn-env", "--model", "m", "--base-url", endpoint.url,
                       "--out", str(out_dir))  # fmt: skip
    assert code == 2 and "no runnable benchmark" in err


def test_failed_requests_exit_1_but_write_the_result(tmp_path, endpoint, capsys) -> None:
    endpoint.fail = {"m": 503}
    out_dir = tmp_path / "bad"
    code, _, err = run(
        capsys, "run", "syn-num", "--model", "m", "--base-url", endpoint.url, "--retries", "0",
        "--limit", "2", "--out", str(out_dir),
    )  # fmt: skip
    assert code == 1 and "2 item(s) failed and scored 0" in err
    assert "syn-000: request failed: endpoint answered HTTP 503 after 1 attempt(s)\n" in err
    result = read(out_dir / "syn-num.json")
    assert result["missing"] == 2 and result["metrics"]["mean"] == 0.0


def test_a_judged_benchmark_without_a_judge_asks_nothing(tmp_path, endpoint, capsys) -> None:
    common = ("--model", "m", "--base-url", endpoint.url, "--out", str(tmp_path / "out"))
    code, _, err = run(capsys, "run", "syn-judged", *common)
    assert code == 2 and "set --judge-model" in err and endpoint.requests == []
    # nor does a sweep that would come to it later
    cps = tmp_path / "cps.json"
    cps.write_text('[{"label": "a", "model": "m"}, {"label": "b", "model": "m2"}]')
    code, _, err = run(
        capsys, "sweep", str(cps), "--benchmark", "syn-num", "--benchmark", "syn-judged",
        "--base-url", endpoint.url, "--out", str(tmp_path / "sweep"),
    )  # fmt: skip
    assert code == 2 and "set --judge-model" in err and endpoint.requests == []


def test_a_failing_judge_is_no_wrong_answer_and_its_verdicts_are_kept(
    tmp_path, endpoint, capsys
) -> None:
    replies = tmp_path / "replies.jsonl"
    replies.write_text(
        "".join(json.dumps({"id": i.id, "response": "yes"}) + "\n" for i in make_items(8))
    )
    out, cache = tmp_path / "judged.json", tmp_path / "cache.jsonl"
    score = (
        "score", "syn-judged", str(replies), "--model", "m", "--out", str(out),
        "--judge-model", "judge", "--judge-base-url", endpoint.url, "--cache", str(cache),
        "--card", str(tmp_path / "card.json"),
    )  # fmt: skip
    endpoint.fail = {"judge": 400}  # it refuses every prompt: no verdict at all, no result
    code, _, err = run(capsys, *score)
    assert code == 2 and "judge endpoint refused the request" in err and "out of order" in err
    assert not out.exists()
    endpoint.fail = {}
    assert run(capsys, *score, "--limit", "3", "--ignore-unknown")[0] == 0
    endpoint.fail = {"judge": 400}  # the three verdicts are kept, the other prompts refused
    code, text, err = run(capsys, *score)
    assert code == 1 and "5 item(s) failed and scored 0" in err
    assert "syn-003: judge failed: endpoint answered HTTP 400: out of order" in err
    result = read(out)
    assert result["metrics"]["mean"] == 3 / 8 and len(result["errors"]) == 5
    card = load_card(tmp_path / "card.json")
    assert "ungraded_responses" in {f["id"] for f in card.evidence["findings"]}
    assert "--judge-model judge" in card.provenance["command"]


def test_a_sweep_with_failed_requests_says_why_and_exits_1(
    tmp_path, endpoint, capsys, monkeypatch
) -> None:
    cps = tmp_path / "cps.json"
    cps.write_text('[{"label": "a", "model": "m1"}, {"label": "b", "model": "m2"}]')
    endpoint.fail = {"m2": 503}
    sweep = (
        "sweep", str(cps), "--benchmark", "syn-num", "--base-url", endpoint.url,
        "--retries", "0", "--out", str(tmp_path / "sweep"),
    )  # fmt: skip
    code, out, err = run(capsys, *sweep)
    assert code == 1 and "0.0% (8 failed)" in out
    assert "error: b syn-num: 8 item(s) failed and scored 0" in err
    assert "b syn-num: syn-000: request failed: endpoint answered HTTP 503" in err
    endpoint.fail = {"m2": 401}
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    code, _, err = run(capsys, *sweep)  # the error does not end up on the progress line
    assert code == 2 and "\rb syn-num 0/8 answered\nvietquant: error: endpoint answered" in err


def test_a_sweep_with_one_cache_keeps_its_servers_apart(tmp_path, endpoint, capsys) -> None:
    cps = tmp_path / "cps.json"
    with serving(lambda i: False) as weak:
        rows = [("a", endpoint.url), ("b", weak.url)]  # both answer to the name default_model
        cps.write_text(
            json.dumps([{"label": k, "model": "default_model", "base_url": url} for k, url in rows])
        )
        for asked in (8, 0):
            endpoint.requests.clear()
            weak.requests.clear()
            code, out, err = run(
                capsys, "sweep", str(cps), "--benchmark", "syn-num",
                "--cache", str(tmp_path / "cache.jsonl"), "--out", str(tmp_path / "sweep"),
            )  # fmt: skip
            assert code == 0, err
            assert (len(endpoint.requests), len(weak.requests)) == (asked, asked)
            assert "| 50.0% | 0.0% (-50.0" in out


def test_a_sweep_refuses_a_cache_that_cannot_tell_its_servers_apart(
    tmp_path, endpoint, capsys
) -> None:
    cache, cps = tmp_path / "cache.jsonl", tmp_path / "cps.json"
    sweep = ("sweep", str(cps), "--benchmark", "syn-num", "--cache", str(cache))
    sweep += ("--out", str(tmp_path / "sweep"))
    rows = [{"label": "a", "model": "m", "base_url": endpoint.url}]
    cps.write_text(json.dumps(rows))
    assert run(capsys, *sweep)[0] == 0
    lines = [json.loads(line) for line in cache.read_text().splitlines()]
    for line in lines:  # as an earlier version wrote them
        del line["server"]
    cache.write_text("".join(json.dumps(line) + "\n" for line in lines))
    endpoint.requests.clear()
    assert run(capsys, *sweep)[0] == 0 and endpoint.requests == []  # one server: still of use
    cps.write_text(json.dumps([*rows, {"label": "b", "model": "m", "base_url": "http://b.test"}]))
    code, _, err = run(capsys, *sweep)
    assert code == 2 and "use a new --cache file" in err and endpoint.requests == []


def test_the_command_on_a_card_runs_again_and_names_no_directory(
    tmp_path, endpoint, capsys, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VIETQUANT_LLM_BASE_URL", endpoint.url)
    monkeypatch.setenv("VIETQUANT_JUDGE_BASE_URL", endpoint.url)
    replies = tmp_path / "r.jsonl"
    replies.write_text(
        "".join(json.dumps({"id": i.id, "response": "yes"}) + "\n" for i in make_items(8))
    )
    for argv, result, label in (
        (("run", "syn-num", "--out", str(tmp_path / "o"), "--card"), "o/syn-num.json", "ckpt-9"),
        (
            ("score", "syn-judged", str(replies), "--out", str(tmp_path / "o.json"))
            + ("--card", str(tmp_path / "o" / "syn-num.card.json"), "--limit", "3")
            + ("--ignore-unknown", "--judge-model", "/home/me/judge", "--judge-max-tokens", "300")
            + ("--label", "tuned 9"),
            "o.json",
            "tuned 9",
        ),
    ):
        code, _, err = run(capsys, *argv, "--model", "/home/me/ckpt-9")
        assert code == 0, err
        first = read(tmp_path / result)
        card = tmp_path / "o" / "syn-num.card.json"
        text = card.read_text(encoding="utf-8")
        assert str(tmp_path) not in text and "/home/me" not in text and f"{label} scores" in text
        command = load_card(card).provenance["command"]
        assert run(capsys, *shlex.split(command)[2:])[0] == 0
        again = read(tmp_path / result)
        assert again["label"] == label and again["config_hash"] == first["config_hash"]
    asked = [(r["body"]["model"], r["body"]["max_tokens"]) for r in endpoint.requests]
    assert {name: limit for name, limit in asked if name.endswith("judge")} == {
        "/home/me/judge": 300,
        "judge": 300,
    }


def test_missing_base_url_is_invalid_input(tmp_path, capsys) -> None:
    code, _, err = run(capsys, "run", "syn-num", "--model", "m", "--out", str(tmp_path))
    assert code == 2 and "VIETQUANT_LLM_BASE_URL" in err


# ---------------------------------------------------------------------- score, reports, gate


@pytest.fixture
def two_runs(tmp_path, endpoint, capsys):
    paths = []
    for label in ("old", "new"):
        out = tmp_path / f"{label}.json"
        responses = tmp_path / f"{label}.jsonl"
        items = make_items(8, per_group=2)
        right = (lambda i: i % 2 == 0) if label == "old" else (lambda i: i < 6)
        responses.write_text(
            "\n".join(
                json.dumps({"id": it.id, "response": f"Final answer: {i + 1 if right(i) else 0}"})
                for i, it in enumerate(items)
            )
            + "\n"
        )
        code, text, err = run(
            capsys, "score", "syn-num", str(responses), "--model", "tiny", "--label", label,
            "--out", str(out), "--card", str(tmp_path / f"{label}.card.json"),
        )  # fmt: skip
        assert code == 0, err
        paths.append(out)
    return paths


def test_score_report_leaderboard_compare(tmp_path, two_runs, capsys) -> None:
    old, new = two_runs
    assert read(old)["metrics"]["mean"] == 0.5 and read(new)["metrics"]["mean"] == 0.75
    assert verify_card(load_card(tmp_path / "old.card.json")) == []
    code, out, _ = run(capsys, "report", str(old), str(new))
    assert code == 0 and "## old" in out and "## new" in out
    html = tmp_path / "board.html"
    code, out, _ = run(
        capsys, "leaderboard", str(old), str(new), "--html", str(html),
        "--markdown", str(tmp_path / "b.md"), "--json", str(tmp_path / "b.json"),
    )  # fmt: skip
    assert code == 0 and "<table>" in html.read_text()
    assert [m["label"] for m in read(tmp_path / "b.json")["models"]] == ["new", "old"]
    code, out, _ = run(capsys, "leaderboard", str(tmp_path))  # a directory of results
    assert code == 0 and "| 1 | new |" in out
    code, out, _ = run(capsys, "compare", str(old), str(new), "--json", str(tmp_path / "c.json"))
    assert code == 0 and "B - A = +25.0 pts" in out
    assert read(tmp_path / "c.json")["mcnemar"] == {"a_only": 1, "b_only": 3, "p": 0.625}
    run(
        capsys,
        "report",
        str(old),
        "--html",
        str(tmp_path / "r.html"),
        "--json",
        str(tmp_path / "r.json"),
    )
    assert read(tmp_path / "r.json")["suites"][0]["label"] == "old"


def test_score_rejects_foreign_ids_and_bad_files(tmp_path, capsys) -> None:
    responses = tmp_path / "r.jsonl"
    responses.write_text('{"id": "elsewhere", "response": "x"}\n')
    out = tmp_path / "o.json"
    code, _, err = run(
        capsys, "score", "syn-num", str(responses), "--model", "m", "--out", str(out)
    )
    assert code == 2 and "match no item" in err
    assert (
        run(
            capsys,
            "score",
            "syn-num",
            str(tmp_path / "none.jsonl"),
            "--model",
            "m",
            "--out",
            str(out),
        )[0]
        == 2
    )
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert run(capsys, "compare", str(bad), str(bad))[0] == 2


def test_gate_exit_codes(tmp_path, two_runs, capsys) -> None:
    old, new = two_runs
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps({"min": {"syn-num": 0.6}, "max_drop": {"syn-num": 5}, "baseline": str(old)})
    )
    code, out, _ = run(capsys, "gate", str(rules), str(new))
    assert code == 0 and "gate: passed" in out
    code, out, _ = run(capsys, "gate", str(rules), str(old))
    assert code == 1 and "FAIL syn-num" in out and "gate: FAILED" in out  # 50% < the 60% floor
    rules.write_text(json.dumps({"min": {"syn-num": 0.6}, "oops": 1}))
    code, _, err = run(capsys, "gate", str(rules), str(new))
    assert code == 2 and "unknown rule" in err
    rules.write_text(json.dumps({"max_drop": {"syn-num": 5}, "baseline": str(new)}))
    assert run(capsys, "gate", str(rules), str(old))[0] == 1  # 25 points lost


def test_leaderboard_refuses_different_items(tmp_path, two_runs, capsys) -> None:
    old, new = two_runs
    doc = read(new)
    doc["items_sha256"] = "0" * 64
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(doc))
    code, _, err = run(capsys, "leaderboard", str(old), str(changed))
    assert code == 2 and "different items" in err


# ---------------------------------------------------------------------- sweep, import


def test_sweep_writes_one_result_per_checkpoint_and_benchmark(tmp_path, endpoint, capsys) -> None:
    cps = tmp_path / "cps.json"
    cps.write_text(
        json.dumps(
            [
                {"label": "step-1", "model": "m1", "base_url": endpoint.url},
                {"label": "step-2", "model": "m2"},
            ]
        )
    )
    out_dir = tmp_path / "sweep"
    code, out, err = run(
        capsys, "sweep", str(cps), "--suite", "demo", "--base-url", endpoint.url,
        "--out", str(out_dir), "--limit", "4",
    )  # fmt: skip
    assert code == 0, err
    for label in ("step-1", "step-2"):
        for bench in ("syn-num", "syn-two"):
            assert read(out_dir / label / f"{bench}.json")["label"] == label
    table = read(out_dir / "sweep.json")
    assert table["reference"] == "step-1" and set(table["benchmarks"]) == {"syn-num", "syn-two"}
    assert (out_dir / "sweep.md").read_text().startswith("# Checkpoint sweep")
    assert {r["body"]["model"] for r in endpoint.requests} == {"m1", "m2"}
    cps.write_text("[]")
    assert run(capsys, "sweep", str(cps), "--suite", "demo", "--out", str(out_dir))[0] == 2


def test_import_calls_external_import_result(tmp_path, monkeypatch, capsys) -> None:
    from vietquant.evals import report

    external = ModuleType("vietquant.evals.external")
    seen = {}

    def import_result(spec, path, model, *, label=None):
        seen.update(spec=spec.id, path=Path(path).name, model=model)
        items = make_items(2)
        from vietquant.evals.run import evaluate

        return evaluate(items, {i.id: ["Final answer: 1"] for i in items}, spec=spec, model=model,
                        runner="external:demo", date="2026-03-03")  # fmt: skip

    external.import_result = import_result
    monkeypatch.setitem(sys.modules, "vietquant.evals.external", external)
    src = tmp_path / "harness.json"
    src.write_text("{}")
    out = tmp_path / "imported.json"
    code, text, _ = run(
        capsys, "import", "syn-num", str(src), "--model", "agent-x", "--out", str(out)
    )
    assert code == 0 and seen == {"spec": "syn-num", "path": "harness.json", "model": "agent-x"}
    assert report.load_result(out)["runner"] == "external:demo"


# ---------------------------------------------------------------------- built-in benchmark


def test_builtin_bank_heldout_runs_end_to_end(tmp_path, endpoint, capsys, monkeypatch) -> None:
    """Uses the real registry and data of ``vietquant-bank-heldout`` when it is available."""
    monkeypatch.undo()  # drop the synthetic registry and loader
    try:
        registry = import_module("vietquant.evals.registry")
        registry.get("vietquant-bank-heldout")
    except (ImportError, KeyError, EvalError):
        pytest.skip("vietquant-bank-heldout is not registered in this checkout")
    out_dir = tmp_path / "bank"
    code, out, err = run(
        capsys, "run", "vietquant-bank-heldout", "--model", "tiny", "--base-url", endpoint.url,
        "--limit", "5", "--n", "2", "--out", str(out_dir), "--offline",
    )  # fmt: skip
    assert code == 0, err
    result = read(out_dir / "vietquant-bank-heldout.json")
    assert result["n_items"] == 5 and result["metrics"]["n_samples"] == 2
    assert all(len(v) == 2 for v in result["samples"].values())


def _parse(*argv: str):
    import argparse

    from vietquant.cli import evals as cli

    parser = argparse.ArgumentParser()
    cli.add_evals_parser(parser.add_subparsers(dest="command"))
    return cli, parser.parse_args(["evals", *argv])


def test_judge_endpoint_and_votes_for_run_and_score(monkeypatch) -> None:
    monkeypatch.delenv("VIETQUANT_JUDGE_BASE_URL", raising=False)
    score = ("score", "syn-num", "r.jsonl", "--model", "m", "--out", "o.json")
    # score has no --base-url: the judge needs its own flag or the environment
    cli, args = _parse(*score, "--judge-model", "j", "--judge-base-url", "http://judge/v1")
    judge = cli._judge(args)
    assert (judge.model, judge.n, judge.endpoint.base_url) == ("j", 1, "http://judge/v1")
    assert judge.endpoint.max_tokens == 1024
    cli, args = _parse(*score)
    assert cli._judge(args) is None

    run_args = ("run", "syn-num", "--model", "m", "--out", "d", "--base-url", "http://model/v1")
    cli, args = _parse(*run_args, "--judge-model", "j", "--judge-n", "3")
    judge = cli._judge(args)
    assert (judge.n, judge.endpoint.base_url) == (3, "http://model/v1")  # falls back to the model
    monkeypatch.setenv("VIETQUANT_JUDGE_BASE_URL", "http://env-judge/v1")
    assert cli._judge(args).endpoint.base_url == "http://env-judge/v1"  # the judge's own wins
    cli, args = _parse(*run_args, "--judge-model", "j", "--judge-base-url", "http://flag/v1")
    assert cli._judge(args).endpoint.base_url == "http://flag/v1"


def test_sample_flags_reach_the_loader(tmp_path, capsys, monkeypatch) -> None:
    out_file = tmp_path / "s.jsonl"
    code, _, _ = run(capsys, "export", "syn-num", "--out", str(out_file), "--sample", "3")
    assert code == 0
    rows = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert len(rows) == 4 and len({r["group"] for r in rows}) == 2  # two whole groups of two
    code, _, _ = run(
        capsys, "export", "syn-num", "--out", str(out_file), "--sample", "3", "--sample-seed", "5"
    )
    assert code == 0

    monkeypatch.undo()  # the real loader refuses both at once
    bank = ("export", "vietquant-bank-heldout", "--out", str(out_file))
    code, _, err = run(capsys, *bank, "--sample", "2", "--limit", "2")
    assert code == 2 and "limit or sample" in err
