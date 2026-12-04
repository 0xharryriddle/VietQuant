"""Rejection-sampling fine-tuning data (``vietquant.training.rft``) against a fake endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    # syn-a: two distinct accepted texts, shortest first; syn-b: none; bank-c: the one-letter answer
    assert [(r["id"], r["messages"][-1]["content"]) for r in sft] == [
        ("syn-a", "Final answer: 4"),
        ("syn-a", "2 + 2 = 4\nFinal answer: 4"),
        ("bank-c", "B"),
    ]
    assert sft[0]["license"] == "CC0" and sft[0]["messages"][0]["role"] == "user"
    dpo = [json.loads(x) for x in (tmp_path / "out/dpo/train.dpo.jsonl").read_text().splitlines()]
    assert len(dpo) == 1 and dpo[0]["chosen"][0]["content"] == "Final answer: 4"
    assert dpo[0]["rejected"][0]["content"] == "Final answer: 5"

    syn = summary["benchmarks"]["syn"]
    assert (syn["prompts"], syn["samples"], syn["accepted"], syn["solved"]) == (2, 6, 2, 1)
    assert syn["pass_at_n"] == 0.5 and syn["accept_rate"] == pytest.approx(2 / 6)
    assert verify_build(tmp_path / "out") == []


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


def test_write_rft_rejects_bad_settings(tmp_path: Path) -> None:
    items = rft.load_prompts([write_prompts(tmp_path / "p.jsonl")])
    report = rft.RftReport({i.id: [] for i in items})
    with pytest.raises(TrainingDataError, match="threshold"):
        rft.write_rft(items, report, tmp_path / "o", threshold=0)
    with pytest.raises(TrainingDataError, match="not both 0"):
        rft.write_rft(items, report, tmp_path / "o", keep=0, pairs=0)
