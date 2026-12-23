"""Rejection-sampling fine-tuning data (``vietquant.training.rft``) against a fake endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.cli.main import main
from vietquant.evalbench.runners import TransportError
from vietquant.evals.run import GenConfig
from vietquant.training import rft
from vietquant.training.build import verify_build
from vietquant.training.records import TrainingDataError


def write_prompts(path: Path) -> Path:
    """Three synthetic rlvr rows: two with an evals Target, one with a bank Answer."""
    rows = [
        {
            "id": "syn-a",
            "data_source": "vietquant/syn",
            "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps({"scorer": "numeric", "value": 4}),
            },
            "extra_info": {"benchmark": "syn", "license": "CC0"},
        },
        {
            "id": "syn-b",
            "data_source": "vietquant/syn",
            "prompt": [{"role": "user", "content": "What is 3 + 3?"}],
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps({"scorer": "numeric", "value": 6}),
            },
            "extra_info": {"benchmark": "syn", "license": "CC0"},
        },
        {
            "id": "bank-c",
            "prompt": [{"role": "user", "content": "Which letter?"}],
            "answer": {"type": "choice", "value": "B", "options": ["A", "B"]},
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def endpoint(replies: dict[str, list[str]]):
    """A server that ignores ``n`` and answers each prompt from a fixed list, in turn."""
    calls: dict[str, int] = {}

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        question = json.loads(body)["messages"][-1]["content"]
        index = calls.get(question, 0)
        calls[question] = index + 1
        text = replies[question][index % len(replies[question])]
        reply = {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {}}
        return json.dumps(reply).encode()

    return transport


REPLIES = {
    "What is 2 + 2?": ["Final answer: 4", "Final answer: 5", "2 + 2 = 4\nFinal answer: 4"],
    "What is 3 + 3?": ["Final answer: 7"],
    "Which letter?": ["B"],
}


def config() -> GenConfig:
    return GenConfig(base_url="http://fake/v1", model="m", temperature=0.8)


def test_load_prompts_reads_targets_and_bank_answers(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")])
    assert [i.id for i in items] == ["syn-a", "syn-b", "bank-c"]
    assert items[0].target.scorer == "numeric" and items[0].meta["license"] == "CC0"
    assert items[2].target.scorer == "answer" and items[2].benchmark == "bank"
    assert len(rft.load_prompts([tmp_path / "p.jsonl"], limit=1)) == 1


def test_rejection_sampling_keeps_accepted_and_pairs_them(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")])
    report = rft.rejection_sample(items, config(), n=3, transport=endpoint(REPLIES))
    assert [r for _, r in report.graded["syn-a"]] == [1.0, 0.0, 1.0]
    assert all(r == 0.0 for _, r in report.graded["syn-b"])
    summary = rft.write_rft(items, report, tmp_path / "out", keep=2, pairs=1)

    sft = [json.loads(x) for x in (tmp_path / "out/sft/train.chat.jsonl").read_text().splitlines()]
    # syn-a: two distinct accepted texts, the one that shows its working first; syn-b: none;
    # bank-c: a bare "B" states no final answer under policy answer/2, so it is not accepted
    assert [(r["id"], r["messages"][-1]["content"]) for r in sft] == [
        ("syn-a", "2 + 2 = 4\nFinal answer: 4"),
        ("syn-a", "Final answer: 4"),
    ]
    assert report.graded["bank-c"] == [("B", 0.0)] * 3
    assert sft[0]["license"] == "CC0" and sft[0]["messages"][0]["role"] == "user"
    dpo = [json.loads(x) for x in (tmp_path / "out/dpo/train.dpo.jsonl").read_text().splitlines()]
    assert len(dpo) == 1 and dpo[0]["chosen"][0]["content"] == "2 + 2 = 4\nFinal answer: 4"
    assert dpo[0]["rejected"][0]["content"] == "Final answer: 5"
    assert summary["selection"] == rft.SELECTION

    syn = summary["benchmarks"]["syn"]
    assert (syn["prompts"], syn["samples"], syn["accepted"], syn["solved"]) == (2, 6, 2, 1)
    assert syn["pass_at_n"] == 0.5 and syn["accept_rate"] == pytest.approx(2 / 6)
    assert verify_build(tmp_path / "out") == []


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("2 + 2 = 4\nFinal answer: 4", True),
        ("0.25 / 2 = 12.5\\%\n\nFinal answer: $\\boxed{12.5\\%}$", True),
        ('The band is 7%.\nFinal answer: {\n"floor": 1\n}', True),
        ("Final answer: 4", False),
        ("Final answer:\n4", False),
        ("<think>2 + 2 = 4\n</think>Final answer: 4", False),
        ("2 + 2 = 4", False),
    ],
)
def test_working_is_shown_when_a_line_stands_before_the_answer(text: str, shown: bool) -> None:
    assert rft._shows_working(text) is shown


def test_a_completion_cut_off_at_the_token_limit_is_no_training_text(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")], limit=1)
    texts = iter(["2 + 2 = 4\nFinal answer: 4\nThis is", "Final answer: 4", "Final answer: 5"])

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        text = next(texts)
        reason = "length" if text.endswith("This is") else "stop"
        choice = {"message": {"content": text}, "finish_reason": reason}
        return json.dumps({"choices": [choice]}).encode()

    report = rft.rejection_sample(items, config(), n=3, concurrency=1, transport=transport)
    row = rft.write_rft(items, report, tmp_path / "out", keep=2)["benchmarks"]["syn"]
    assert (row["samples"], row["cut_off"], row["accepted"], row["sft"]) == (3, 1, 1, 1)
    kept = (tmp_path / "out/sft/train.chat.jsonl").read_text(encoding="utf-8")
    assert "This is" not in kept and "Final answer: 4" in kept


def test_cache_makes_a_rerun_free(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")])
    cache = tmp_path / "cache.jsonl"
    first = rft.rejection_sample(items, config(), n=2, cache=cache, transport=endpoint(REPLIES))

    def refuse(url: str, headers: dict[str, str], body: bytes) -> bytes:
        raise AssertionError("the cache should answer every sample")

    again = rft.rejection_sample(items, config(), n=2, cache=cache, transport=refuse)
    assert again.graded == first.graded


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"prompt": "q"}, "ground truth"),
        ({"reward_model": {"ground_truth": "{}"}}, "prompt"),
    ],
)
def test_bad_rows_name_the_line(tmp_path: Path, row: dict, message: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(TrainingDataError, match=rf"bad.jsonl:1: .*{message}"):
        rft.load_prompts([path])


def test_the_command_writes_its_rows_and_names_what_failed(tmp_path, monkeypatch, capsys) -> None:
    answers = endpoint(REPLIES)

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        if json.loads(body)["messages"][-1]["content"] == "Which letter?":
            raise TransportError("HTTP 400: prompt too long", status=400, retryable=False)
        return answers(url, headers, body)

    monkeypatch.setattr("vietquant.evals.run.urllib_transport", lambda timeout: transport)
    code = main(
        ["training", "rft", str(write_prompts(tmp_path / "p.jsonl")), "--model", "m"]
        + ["--base-url", "http://fake/v1", "--n", "3", "--out", str(tmp_path / "out")]
    )
    out = capsys.readouterr().out
    assert code == 1 and "1 prompt(s) failed (HTTP 400: prompt too long)" in out
    assert "syn: 2 prompts, 6 samples, accepted 33.3%, solved 50.0% (pass@3)" in out
    assert len((tmp_path / "out/sft/train.chat.jsonl").read_text().splitlines()) == 1


def test_a_prompt_whose_request_failed_is_no_unsolved_prompt(tmp_path, capsys, monkeypatch) -> None:
    answers = endpoint(REPLIES)

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        if json.loads(body)["messages"][-1]["content"] == "What is 3 + 3?":
            raise TransportError("HTTP 400: prompt too long", status=400, retryable=False)
        return answers(url, headers, body)

    monkeypatch.setattr("vietquant.evals.run.urllib_transport", lambda timeout: transport)
    out = tmp_path / "out"
    code = main(
        ["training", "rft", str(write_prompts(tmp_path / "p.jsonl")), "--model", "m"]
        + ["--base-url", "http://fake/v1", "--n", "3", "--out", str(out)]
    )
    text = capsys.readouterr().out
    assert code == 1
    assert "syn: 2 prompts (1 failed), 3 samples, accepted 66.7%, solved 100.0% (pass@3)" in text
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))["benchmarks"]
    assert stats["syn"]["pass_at_n"] == 1.0 and stats["bank"]["failed"] == 0


def test_pass_at_n_leaves_out_a_prompt_that_lost_some_of_its_samples(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")], limit=2)
    first, second = (item.id for item in items)
    right, wrong = ("Final answer: 4", 1.0), ("Final answer: 5", 0.0)
    report = rft.RftReport({first: [right], second: [wrong, wrong]}, {first: "HTTP 503"})
    row = rft.write_rft(items, report, tmp_path / "out")["benchmarks"]["syn"]
    assert (row["prompts"], row["failed"], row["solved"], row["pass_at_n"]) == (2, 1, 0, 0.0)
    assert row["sft"] == 1  # the accepted sample is still of use


def test_write_rft_rejects_bad_settings(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")])
    report = rft.RftReport({i.id: [] for i in items})
    with pytest.raises(TrainingDataError, match="threshold"):
        rft.write_rft(items, report, tmp_path / "o", threshold=0)
    with pytest.raises(TrainingDataError, match="not both 0"):
        rft.write_rft(items, report, tmp_path / "o", keep=0, pairs=0)
