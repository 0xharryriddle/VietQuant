"""``vietquant evalbench``: command line behaviour with a local parser and a fake endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from evalbench_support import FakeEndpoint, oracle_reply

from vietquant.card import load_card, verify_card
from vietquant.cli.evalbench import add_evalbench_parser, run_evalbench_command
from vietquant.evalbench import runners
from vietquant.evalbench.tasks import VERSIONS, build, format_answer

SECRET = "sk-cli-secret-777"
LATEST = VERSIONS[-1]  # the task set every command uses without --set


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="vietquant")
    add_evalbench_parser(parser.add_subparsers(dest="command", required=True))
    try:
        args = parser.parse_args(["evalbench", *argv])
    except SystemExit as exc:  # argparse error
        err = capsys.readouterr().err
        return int(exc.code or 0), "", err
    code = run_evalbench_command(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_info_reports_counts_hash_and_seed_range(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "info", "--json", "--set", "v1")
    info = json.loads(out)
    full = build("v1")
    assert code == 0 and info["sha256"] == full.sha256 and info["items"] == len(full)
    assert info["by_category"] == full.counts()["by_category"]
    assert info["quant_seed_range"][1] - info["quant_seed_range"][0] == 1
    assert info["scorer_policy"] == "answer/1"
    code, text, _ = run(capsys, "info", "--set", "v1")
    assert code == 0 and full.sha256 in text and "held-out seeds" in text


def test_info_of_v2_states_policy_partition_and_family_overlap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = run(capsys, "info", "--json")
    info = json.loads(out)
    full = build("v2")
    assert code == 0 and info["version"] == "v2" and info["sha256"] == full.sha256
    assert info["scorer_policy"] == "answer/2" and "quant_seed_range" not in info
    assert info["family_overlap"]["quant"] == {"items": 136, "bank_family": 136}
    assert all(0 <= row["bank_family"] <= row["items"] for row in info["family_overlap"].values())
    code, text, _ = run(capsys, "info")
    assert code == 0 and "scorer answer/2" in text and "in a training-bank family" in text


def test_export_with_and_without_keys(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keyed, public = tmp_path / "k.jsonl", tmp_path / "p.jsonl"
    assert run(capsys, "export", "--out", str(keyed), "--lang", "vi", "--category", "traps")[0] == 0
    rows = [json.loads(line) for line in keyed.read_text(encoding="utf-8").splitlines()]
    assert (
        len(rows) == 30 and {r["lang"] for r in rows} == {"vi"} and all("answer" in r for r in rows)
    )
    assert run(capsys, "export", "--out", str(public), "--prompts-only", "--limit", "7")[0] == 0
    rows = [json.loads(line) for line in public.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 7 and all("answer" not in r for r in rows)


def test_oracle_run_writes_result_details_and_a_verified_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, card, details = tmp_path / "r.json", tmp_path / "c.html", tmp_path / "d.jsonl"
    code, text, _ = run(
        capsys,
        "run",
        "oracle",
        "--out",
        str(out),
        "--card",
        str(card),
        "--details",
        str(details),
        "--date",
        "2026-05-06",
        "--card-lang",
        "vi",
    )
    assert code == 0 and "100.0%" in text
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["model"] == "baseline-oracle" and result["date"] == "2026-05-06"
    assert result["scores"]["overall"]["mean"] == 1.0 and result["missing"] == 0
    loaded = load_card(card)
    assert verify_card(loaded) == [] and loaded.kind == "bench" and loaded.lang == "vi"
    assert loaded.provenance["command"] == f"vietquant evalbench run oracle --set {LATEST}"
    assert result["scorer_policy"] == build(LATEST).policy
    rows = [json.loads(line) for line in details.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(build(LATEST)) and all(r["score"] == 1.0 for r in rows)


def test_blank_and_first_option_baselines_score_near_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blank, first = tmp_path / "b.json", tmp_path / "f.json"
    assert run(capsys, "run", "blank", "--out", str(blank))[0] == 0
    assert run(capsys, "run", "first-option", "--out", str(first), "--model", "A-only")[0] == 0
    b = json.loads(blank.read_text(encoding="utf-8"))["scores"]["overall"]["mean"]
    f = json.loads(first.read_text(encoding="utf-8"))
    assert b == 0.0 and f["model"] == "A-only"
    assert 0.02 < f["scores"]["overall"]["mean"] < 0.25


def test_score_grades_a_responses_file_and_records_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    items = build(LATEST).select(lang="en", category="vn_rules")
    rows = [
        {"id": i.id, "response": format_answer(i.answer, "en") if k % 2 == 0 else "I do not know"}
        for k, i in enumerate(items.items)
    ]
    path = tmp_path / "resp.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out, card = tmp_path / "r.json", tmp_path / "c.json"
    code, text, _ = run(
        capsys,
        "score",
        str(path),
        "--model",
        "my-assistant",
        "--lang",
        "en",
        "--category",
        "vn_rules",
        "--out",
        str(out),
        "--card",
        str(card),
    )
    assert code == 0 and "my-assistant (answers)" in text
    result = json.loads(out.read_text(encoding="utf-8"))
    expected = sum(1 for k in range(len(items)) if k % 2 == 0) / len(items)
    assert result["scores"]["overall"]["mean"] == pytest.approx(expected, abs=1e-6)
    assert result["scores"]["overall"]["n"] == len(items)
    loaded = load_card(card)
    assert loaded.provenance["command"].startswith("vietquant evalbench score ")
    assert (
        "--lang en" in loaded.provenance["command"]
        and "--category vn_rules" in loaded.provenance["command"]
    )
    # unknown ids need a selection that matches: scoring the whole set rejects them
    code, _, err = run(capsys, "score", str(path), "--model", "x", "--lang", "vi")
    assert (
        code == 2 and "not among the selected items" in err and err.startswith("vietquant: error:")
    )
    argv = ("score", str(path), "--model", "~/me/ckpt-9", "--lang", "vi", "--ignore-unknown")
    assert run(capsys, *argv, "--card", str(card))[0] == 0
    assert "/me/" not in card.read_text(encoding="utf-8")
    assert load_card(card).provenance["command"] == (
        "vietquant evalbench score resp.jsonl --model ckpt-9 --ignore-unknown --lang vi "
        f"--set {LATEST}"
    )


@pytest.fixture
def fake_endpoint(monkeypatch: pytest.MonkeyPatch) -> FakeEndpoint:
    fake = FakeEndpoint(build(LATEST))
    monkeypatch.setattr(runners, "urllib_transport", lambda timeout: fake)
    monkeypatch.setenv("VIETQUANT_LLM_BASE_URL", "http://localhost:9/v1")
    monkeypatch.setenv("VIETQUANT_LLM_API_KEY", SECRET)
    return fake


def test_openai_run_uses_env_resumes_from_cache_and_never_leaks_the_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_endpoint: FakeEndpoint
) -> None:
    cache, out, card = tmp_path / "cache.jsonl", tmp_path / "r.json", tmp_path / "c.json"
    argv = (
        "run",
        "openai",
        "--model",
        "fake-model",
        "--limit",
        "12",
        "--cache",
        str(cache),
        "--out",
        str(out),
        "--card",
        str(card),
        "--date",
        "2026-01-02",
        "--concurrency",
        "3",
    )
    code, text, err = run(capsys, *argv)
    assert code == 0 and len(fake_endpoint.calls) == 12
    assert fake_endpoint.calls[0]["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert "100.0%" in text and "12/12 answered" in err
    first_result = json.loads(out.read_text(encoding="utf-8"))
    assert first_result["usage"]["calls"] == 12 and first_result["usage"]["tokens"] == 84
    loaded = load_card(card)
    assert loaded.cost.llm_calls == 12 and loaded.cost.llm_tokens == 84
    assert "--model fake-model" in loaded.provenance["command"]
    assert "localhost" not in loaded.to_json()  # the endpoint is not recorded in the card

    fake_endpoint.calls.clear()
    code, _, _ = run(capsys, *argv)
    assert code == 0 and fake_endpoint.calls == []  # served from the cache
    second = json.loads(out.read_text(encoding="utf-8"))
    assert second["scores"] == first_result["scores"] and second["usage"]["calls"] == 0
    for path in (cache, out, card):
        assert SECRET not in path.read_text(encoding="utf-8")


def test_openai_label_names_the_run_but_the_server_still_gets_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_endpoint: FakeEndpoint
) -> None:
    out = tmp_path / "r.json"
    argv = ("run", "openai", "--model", "default_model", "--label", "Tuned 0.5B", "--limit", "2")
    code, text, _ = run(capsys, *argv, "--out", str(out))
    assert code == 0 and text.startswith("Tuned 0.5B (openai)")
    assert {c["payload"]["model"] for c in fake_endpoint.calls} == {"default_model"}
    assert json.loads(out.read_text(encoding="utf-8"))["model"] == "Tuned 0.5B"


def test_openai_run_with_failures_writes_the_result_and_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_endpoint: FakeEndpoint
) -> None:
    from vietquant.evalbench.runners import TransportError

    bad = build(LATEST).select(limit=2).items[1].id
    fake_endpoint.fail = lambda item, n: (
        TransportError("HTTP 500", status=500) if item.id == bad else None
    )
    out = tmp_path / "r.json"
    code, _, err = run(
        capsys, "run", "openai", "--model", "m", "--limit", "3", "--retries", "0", "--out", str(out)
    )
    assert code == 1 and "1 item(s) failed" in err and bad in err
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["errors"] == [bad] and result["missing"] == 1
    assert 0.6 < result["scores"]["overall"]["mean"] < 0.7  # two of three right


def test_openai_run_needs_a_model_and_an_endpoint(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VIETQUANT_LLM_BASE_URL", raising=False)
    code, _, err = run(capsys, "run", "openai", "--limit", "1")
    assert code == 2 and "--model is required" in err
    code, _, err = run(capsys, "run", "openai", "--model", "m", "--limit", "1")
    assert code == 2 and "VIETQUANT_LLM_BASE_URL" in err


def test_invalid_options_exit_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(capsys, "export", "--out", "x", "--lang", "fr")[0] == 2
    code, _, err = run(capsys, "run", "oracle", "--limit", "0")
    assert code == 2 and "limit" in err
    code, _, err = run(capsys, "run", "oracle", "--date", "yesterday")
    assert code == 2 and "YYYY-MM-DD" in err


def test_leaderboard_command_writes_all_formats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = []
    for runner in ("oracle", "blank", "first-option"):
        path = tmp_path / f"{runner}.json"
        assert (
            run(
                capsys,
                "run",
                runner,
                "--out",
                str(path),
                "--category",
                "methods",
                "--date",
                "2026-02-03",
            )[0]
            == 0
        )
        paths.append(str(path))
    outs = {k: tmp_path / f"lb.{k}" for k in ("json", "md", "html")}
    code, text, _ = run(
        capsys,
        "leaderboard",
        *paths,
        "--json",
        str(outs["json"]),
        "--markdown",
        str(outs["md"]),
        "--html",
        str(outs["html"]),
    )
    assert code == 0 and text.count("wrote") == 3
    board = json.loads(outs["json"].read_text(encoding="utf-8"))
    assert [r["model"] for r in board["rows"]] == [
        "baseline-oracle",
        "baseline-first-option",
        "baseline-blank",
    ]
    assert "<table" in outs["html"].read_text(encoding="utf-8")
    code, text, _ = run(capsys, "leaderboard", *paths)
    assert code == 0 and text.startswith(f"# Evalbench {LATEST} leaderboard")
    mixed = tmp_path / "other.json"
    assert run(capsys, "run", "oracle", "--out", str(mixed), "--limit", "10")[0] == 0
    code, _, err = run(capsys, "leaderboard", *paths, str(mixed))
    assert code == 2 and "not comparable" in err
    # a v1 run (policy answer/1) never joins a v2 board (policy answer/2)
    old = tmp_path / "v1.json"
    argv = ("run", "oracle", "--set", "v1", "--category", "methods", "--date", "2026-02-03")
    assert run(capsys, *argv, "--out", str(old))[0] == 0
    code, _, err = run(capsys, "leaderboard", *paths, str(old))
    assert code == 2 and "not comparable" in err
    code, _, err = run(capsys, "leaderboard", str(tmp_path / "nope.json"))
    assert code == 2 and f"cannot read {tmp_path / 'nope.json'}: No such file" in err


def test_oracle_reply_matches_the_runner_baseline() -> None:
    item = build(LATEST).items[0]
    assert oracle_reply(item) == runners.run_baseline("oracle", [item]).responses[item.id]
