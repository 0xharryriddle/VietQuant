"""Judge client: verdict parsing, prompts, votes, caching and failures (fake transport only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.evalbench.runners import OpenAIConfig, TransportError
from vietquant.evals.core import EvalError, EvalItem, Target, score
from vietquant.evals.judge import (
    JudgeConfig,
    build_prompt,
    grade_many,
    judge_settings,
    parse_verdict,
)


def reply(text: str, tokens: int = 7) -> bytes:
    body = {"choices": [{"message": {"content": text}}], "usage": {"total_tokens": tokens}}
    return json.dumps(body).encode()


def make_item(ident: str = "a", meta: dict | None = None, scorer: str = "judge") -> EvalItem:
    base = {"judge_kind": "generic", "reference": "42"}
    base.update(meta or {})
    return EvalItem(
        id=ident,
        benchmark="demo",
        split="test",
        messages=(
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "What is six times seven?"},
        ),
        target=Target(scorer, "42", meta=base),
        group=ident,
    )


def make_config(n: int = 1, retries: int = 2) -> JudgeConfig:
    endpoint = OpenAIConfig(base_url="http://judge.invalid/v1", model="judge-1", retries=retries)
    return JudgeConfig(endpoint, n=n)


class Script:
    """A transport answering with the given texts in order (the last one repeats)."""

    def __init__(self, *texts: str):
        self.texts = list(texts)
        self.calls: list[dict] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes) -> bytes:
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body)})
        index = min(len(self.calls) - 1, len(self.texts) - 1)
        return reply(self.texts[index])


# ---------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ('{"correct": true, "reason": "same number"}', 1.0),
        ('{"correct": false, "reason": "wrong"}', 0.0),
        ('Analysis first.\n```json\n{"correct": true, "reason": "ok"}\n```', 1.0),
        ('Scoring... final {"score":1}', 1.0),
        ('评分依据：不一致。\n```\n{"answer_score": 0}\n```', 0.0),
        ('{"a": 1} then {"correct": false}', 0.0),
        ('<think>{"correct": true}</think>{"correct": false}', 0.0),
        ('{"correct": "yes"}', 1.0),
        ('{"correct": "false"}', 0.0),
    ],
)
def test_parse_verdict_json(text, value):
    assert parse_verdict(text)[0] == value


def test_parse_verdict_keeps_reason():
    assert parse_verdict('{"correct": true, "reason": "matches"}') == (1.0, "matches")


def test_parse_verdict_abstains_on_null_score():
    assert parse_verdict('No data. {"score":"null"}')[0] is None


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ('{"correct": true, "reason": "unterminated', 1.0),  # malformed JSON, field still there
        ("verdict: score = 0 because wrong", 0.0),
        ("the score is high", None),  # prose is not a verdict
        ('"score": 1,', 1.0),
        ("I think so.\nCorrect.", 1.0),
        ("Reasoning...\nINCORRECT", 0.0),
        ("no idea", None),
        ("", None),
        ('{"correct": 7}', None),  # out of range is not a verdict
    ],
)
def test_parse_verdict_malformed(text, value):
    assert parse_verdict(text)[0] == value


def test_parse_verdict_vals_criteria_decide():
    ops = ["correctness", "correctness", "contradiction"]
    ok = '{"criteria": [{"id":1,"met":true},{"id":2,"met":true},{"id":3,"met":false}]}'
    assert parse_verdict(ok, ops)[0] == 1.0
    contradicted = '{"criteria": [{"id":1,"met":true},{"id":2,"met":true},{"id":3,"met":true}]}'
    # the reply's own "correct" field is wrong; the flags win
    assert parse_verdict(contradicted[:-1] + ', "correct": true}', ops)[0] == 0.0
    missing = '{"criteria": [{"id":1,"met":true},{"id":2,"met":false},{"id":3,"met":false}]}'
    assert parse_verdict(missing, ops)[0] == 0.0
    # wrong number of flags: fall back to the overall field
    assert parse_verdict('{"criteria": [{"met": true}], "correct": false}', ops)[0] == 0.0


# ---------------------------------------------------------------------- prompts


def test_finsearchcomp_prompt_uses_the_published_template():
    item = make_item(
        meta={
            "judge_kind": "finsearchcomp",
            "reference": "12.5%",
            "judge_system": "SYSTEM TEXT",
            "judge_template": "Q={prompt}|R={response_reference}|G={ground_truth}|S={response}",
            "ground_truth": '{"x": 1}',
        }
    )
    system, user = build_prompt(item, "<think>hidden</think>It is 12.5%")
    assert system == "SYSTEM TEXT"
    assert user == 'Q=What is six times seven?|R=12.5%|G={"x": 1}|S=It is 12.5%'


def test_vals_prompt_lists_operators_in_order():
    rubric = [
        {"operator": "correctness", "criteria": "revenue was 5"},
        {"operator": "contradiction", "criteria": "revenue was 5"},
    ]
    item = make_item(meta={"judge_kind": "vals", "rubric": rubric})
    system, user = build_prompt(item, "Revenue was 5.")
    assert "1. [correctness] revenue was 5" in user and "2. [contradiction]" in user
    assert user.endswith("Candidate response:\nRevenue was 5.")
    assert "contradiction" in system


def test_prompt_errors_name_the_item():
    with pytest.raises(EvalError, match="lacks judge_system"):
        build_prompt(make_item("x", {"judge_kind": "finsearchcomp"}), "r")
    with pytest.raises(EvalError, match="no rubric"):
        build_prompt(make_item("y", {"judge_kind": "vals"}), "r")
    with pytest.raises(EvalError, match="unknown judge_kind"):
        build_prompt(make_item("z", {"judge_kind": "magic"}), "r")


def test_plain_scorer_explains_the_endpoint_is_needed():
    with pytest.raises(EvalError, match="judge endpoint"):
        score(Target("judge", "42"), "42")


# ---------------------------------------------------------------------- grading


def test_grade_many_scores_and_records_the_judge():
    items = [make_item("a"), make_item("b"), make_item("skip", scorer="exact")]
    send = Script('{"correct": true, "reason": "ok"}')
    out = grade_many(items, {"a": "42", "skip": "42"}, make_config(), transport=send)
    assert set(out.scores) == {"a"}  # b has no response, skip is not a judge item
    assert out.scores["a"].value == 1.0 and out.scores["a"].read == "correct"
    assert "judge-1" in out.scores["a"].detail
    assert out.judge == judge_settings(make_config())
    assert out.judge["model"] == "judge-1" and out.judge["temperature"] == 0
    assert out.usage == {"calls": 1, "tokens": 7}
    sent = send.calls[0]
    assert sent["url"] == "http://judge.invalid/v1/chat/completions"
    assert sent["body"]["temperature"] == 0 and sent["body"]["model"] == "judge-1"
    assert "Authorization" not in sent["headers"]


def test_empty_response_scores_zero_without_a_call():
    send = Script('{"correct": true}')
    out = grade_many([make_item()], {"a": "<think>only thoughts</think>"}, make_config(), send)
    assert out.scores["a"].value == 0.0 and send.calls == []


def test_votes_take_the_mode_and_ties_go_to_the_stricter_value():
    item = make_item()
    send = Script('{"correct": true}', '{"correct": false}', '{"correct": true}')
    out = grade_many([item], {"a": "42"}, make_config(n=3), transport=send)
    assert out.scores["a"].value == 1.0 and "votes 1,0,1" in out.scores["a"].detail
    assert len(send.calls) == 3
    tie = Script('{"correct": true}', '{"correct": false}')
    out = grade_many([item], {"a": "42"}, make_config(n=2), transport=tie)
    assert out.scores["a"].value == 0.0


def test_unreadable_reply_is_reported_not_guessed():
    send = Script("I cannot say.")
    out = grade_many([make_item()], {"a": "42"}, make_config(), transport=send)
    assert out.scores == {} and "no verdict" in out.errors["a"]


def test_cache_reuses_verdicts_and_keys_on_the_judge_model(tmp_path: Path):
    cache = tmp_path / "judge.jsonl"
    first = Script('{"correct": true}')
    grade_many([make_item()], {"a": "42"}, make_config(), first, cache)
    again = Script('{"correct": false}')
    out = grade_many([make_item()], {"a": "42"}, make_config(), again, cache)
    assert again.calls == [] and out.scores["a"].value == 1.0
    other = JudgeConfig(OpenAIConfig(base_url="http://judge.invalid/v1", model="judge-2"))
    out = grade_many([make_item()], {"a": "42"}, other, again, cache)
    assert len(again.calls) == 1 and out.scores["a"].value == 0.0
    changed = grade_many([make_item()], {"a": "41"}, make_config(), again, cache)
    assert len(again.calls) == 2 and changed.scores["a"].value == 0.0


def test_transient_errors_retry_then_succeed():
    attempts = []

    def flaky(url, headers, body):
        attempts.append(1)
        if len(attempts) < 3:
            raise TransportError("busy", status=503)
        return reply('{"correct": true}')

    sleeps: list[float] = []
    out = grade_many([make_item()], {"a": "42"}, make_config(), flaky, sleep=sleeps.append)
    assert out.scores["a"].value == 1.0 and len(attempts) == 3 and sleeps == [1.0, 2.0]


def test_failed_item_is_reported_after_its_retries():
    def down(url, headers, body):
        raise TransportError("down", status=503)

    out = grade_many([make_item()], {"a": "42"}, make_config(retries=1), down, sleep=lambda s: None)
    assert out.scores == {} and "down" in out.errors["a"]


def test_rejected_credentials_stop_the_run_without_leaking_the_key():
    def denied(url, headers, body):
        raise TransportError("endpoint answered HTTP 401", status=401, retryable=False)

    endpoint = OpenAIConfig(base_url="http://judge.invalid/v1", model="j", api_key="sk-secret")
    with pytest.raises(EvalError, match="HTTP 401") as info:
        grade_many([make_item()], {"a": "42"}, JudgeConfig(endpoint), denied)
    assert "sk-secret" not in str(info.value)


def test_config_from_env(monkeypatch):
    monkeypatch.delenv("VIETQUANT_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("VIETQUANT_LLM_BASE_URL", raising=False)
    with pytest.raises(EvalError, match="VIETQUANT_JUDGE_BASE_URL"):
        JudgeConfig.from_env("m")
    monkeypatch.setenv("VIETQUANT_LLM_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("VIETQUANT_JUDGE_API_KEY", "k")
    config = JudgeConfig.from_env("m", n=3)
    assert config.model == "m" and config.n == 3 and config.endpoint.api_key == "k"
    assert "api_key" not in repr(config)
    with pytest.raises(EvalError, match="votes"):
        JudgeConfig(config.endpoint, n=0)
    with pytest.raises(EvalError, match="base URL"):
        JudgeConfig.from_env("m", base_url="ftp://x")
