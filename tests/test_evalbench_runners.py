"""Evalbench runners: answers file, baselines, and the OpenAI-compatible endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evalbench_support import FakeEndpoint, completion, oracle_reply, small_set

from vietquant.evalbench import runners
from vietquant.evalbench.runners import OpenAIConfig, TransportError
from vietquant.evalbench.score import grade
from vietquant.evalbench.tasks import BenchError

ITEMS = small_set(24)
SECRET = "sk-test-secret-123"


def config(**kw) -> OpenAIConfig:
    return OpenAIConfig(base_url="http://localhost:9/v1", model="m-1", api_key=SECRET, **kw)


def mean(items, responses) -> float:
    graded = grade(items.items, responses)
    return sum(g.score for g in graded) / len(graded)


# ------------------------------------------------------------------ baselines


def test_oracle_scores_one_blank_zero_first_option_only_on_choices() -> None:
    assert mean(ITEMS, runners.run_baseline("oracle", ITEMS.items).responses) == 1.0
    assert mean(ITEMS, runners.run_baseline("blank", ITEMS.items).responses) == 0.0
    first = runners.run_baseline("first-option", ITEMS.items).responses
    hits = [
        g.score
        for item, g in zip(ITEMS.items, grade(ITEMS.items, first), strict=True)
        if item.answer.type == "choice"
    ]
    others = [
        g.score
        for item, g in zip(ITEMS.items, grade(ITEMS.items, first), strict=True)
        if item.answer.type != "choice"
    ]
    assert set(hits) <= {0.0, 1.0} and 0 < sum(hits) < len(hits)  # some right, not all
    assert not any(others)  # non-choice items get no answer


def test_unknown_baseline_is_rejected() -> None:
    with pytest.raises(BenchError, match="baseline must be one of"):
        runners.run_baseline("random", ITEMS.items)


# ------------------------------------------------------------------ answers file


def write_rows(path: Path, rows: list[object]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_answers_file_is_graded_and_missing_items_are_counted(tmp_path: Path) -> None:
    half = ITEMS.items[: len(ITEMS) // 2]
    path = write_rows(
        tmp_path / "r.jsonl", [{"id": i.id, "response": oracle_reply(i)} for i in half]
    )
    out = runners.run_answers(ITEMS.items, path)
    assert set(out.responses) == {i.id for i in half}
    graded = grade(ITEMS.items, out.responses)
    assert sum(g.answered for g in graded) == len(half)
    assert mean(ITEMS, out.responses) == pytest.approx(len(half) / len(ITEMS))
    assert len(out.run["responses_sha256"]) == 64


def test_answers_file_errors_name_the_line(tmp_path: Path) -> None:
    ok = {"id": ITEMS.items[0].id, "response": "x"}
    bad_json = tmp_path / "a.jsonl"
    bad_json.write_text(json.dumps(ok) + "\n{nope\n", encoding="utf-8")
    with pytest.raises(BenchError, match=r"a\.jsonl:2: invalid JSON"):
        runners.run_answers(ITEMS.items, bad_json)
    with pytest.raises(BenchError, match=r":1: response must be text"):
        runners.run_answers(
            ITEMS.items, write_rows(tmp_path / "b.jsonl", [{"id": "x", "response": 3}])
        )
    with pytest.raises(BenchError, match=r":1: id must be"):
        runners.run_answers(ITEMS.items, write_rows(tmp_path / "c.jsonl", [{"response": "x"}]))
    conflict = write_rows(tmp_path / "d.jsonl", [ok, {**ok, "response": "y"}])
    with pytest.raises(BenchError, match="twice with different responses"):
        runners.run_answers(ITEMS.items, conflict)
    with pytest.raises(BenchError, match="cannot read"):
        runners.run_answers(ITEMS.items, tmp_path / "missing.jsonl")


def test_unknown_ids_are_an_error_unless_ignored(tmp_path: Path) -> None:
    rows = [{"id": ITEMS.items[0].id, "response": "a"}, {"id": "eb1_not_an_item", "response": "b"}]
    path = write_rows(tmp_path / "r.jsonl", rows)
    with pytest.raises(BenchError, match="1 id.*not among the selected items.*eb1_not_an_item"):
        runners.run_answers(ITEMS.items, path)
    out = runners.run_answers(ITEMS.items, path, ignore_unknown=True)
    assert list(out.responses) == [ITEMS.items[0].id]


def test_duplicate_identical_rows_are_accepted(tmp_path: Path) -> None:
    row = {"id": ITEMS.items[0].id, "response": "same"}
    out = runners.run_answers(ITEMS.items, write_rows(tmp_path / "r.jsonl", [row, row]))
    assert out.responses == {row["id"]: "same"}


# ------------------------------------------------------------------ config


def test_config_validation_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BenchError, match="http"):
        OpenAIConfig(base_url="ftp://x", model="m")
    with pytest.raises(BenchError, match="model"):
        OpenAIConfig(base_url="http://x", model=" ")
    with pytest.raises(BenchError, match="temperature"):
        OpenAIConfig(base_url="http://x", model="m", temperature=3)
    with pytest.raises(BenchError, match="max_tokens"):
        OpenAIConfig(base_url="http://x", model="m", max_tokens=1)
    monkeypatch.delenv("VIETQUANT_LLM_BASE_URL", raising=False)
    with pytest.raises(BenchError, match="VIETQUANT_LLM_BASE_URL"):
        OpenAIConfig.from_env("m")
    monkeypatch.setenv("VIETQUANT_LLM_BASE_URL", "http://localhost:1/v1")
    monkeypatch.setenv("VIETQUANT_LLM_API_KEY", SECRET)
    cfg = OpenAIConfig.from_env("m")
    assert cfg.base_url == "http://localhost:1/v1" and cfg.api_key == SECRET
    assert SECRET not in repr(cfg)
    assert OpenAIConfig.from_env("m", base_url="http://other/v1").base_url == "http://other/v1"


# ------------------------------------------------------------------ openai runner


def test_requests_have_the_chat_completions_shape_and_the_key_stays_in_the_header() -> None:
    fake = FakeEndpoint(ITEMS)
    runners.run_openai(ITEMS.items[:3], config(temperature=0.3, max_tokens=64), transport=fake)
    call = fake.calls[0]
    assert call["url"] == "http://localhost:9/v1/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {SECRET}"
    body = call["payload"]
    assert body["model"] == "m-1" and body["temperature"] == 0.3 and body["max_tokens"] == 64
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert SECRET not in json.dumps(body)


def test_no_authorization_header_without_a_key() -> None:
    fake = FakeEndpoint(ITEMS)
    cfg = OpenAIConfig(base_url="http://localhost:9/v1/", model="m")
    runners.run_openai(ITEMS.items[:1], cfg, transport=fake)
    assert "Authorization" not in fake.calls[0]["headers"]
    assert fake.calls[0]["url"] == "http://localhost:9/v1/chat/completions"  # trailing slash ok


def test_fake_endpoint_run_scores_as_expected() -> None:
    def wrong_every_third(item):
        return "no idea" if ITEMS.items.index(item) % 3 == 0 else oracle_reply(item)

    fake = FakeEndpoint(ITEMS, wrong_every_third)
    out = runners.run_openai(ITEMS.items, config(), concurrency=4, transport=fake)
    assert not out.errors and len(out.responses) == len(ITEMS)
    expected = sum(1 for i in range(len(ITEMS)) if i % 3 != 0) / len(ITEMS)
    assert mean(ITEMS, out.responses) == pytest.approx(expected)
    assert out.usage == {"calls": len(ITEMS), "tokens": 7 * len(ITEMS)}
    assert out.run == {"temperature": 0.0, "max_tokens": 1024}


def test_concurrency_is_limited_but_used() -> None:
    fake = FakeEndpoint(ITEMS, delay=0.01)
    runners.run_openai(ITEMS.items, config(), concurrency=3, transport=fake)
    assert 1 < fake.max_active <= 3
    serial = FakeEndpoint(ITEMS)
    runners.run_openai(ITEMS.items[:5], config(), concurrency=1, transport=serial)
    assert serial.max_active == 1
    for bad in (0, 65, True):
        with pytest.raises(BenchError, match="concurrency"):
            runners.run_openai(ITEMS.items[:1], config(), concurrency=bad, transport=serial)


def test_content_parts_and_token_fallback_are_read() -> None:
    def transport(url, headers, body):
        text = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "Final answer: "},
                                {"type": "text", "text": "A"},
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            }
        )
        return text.encode()

    out = runners.run_openai(ITEMS.items[:2], config(), transport=transport)
    assert set(out.responses.values()) == {"Final answer: A"}
    assert out.usage["tokens"] == 14


def test_transient_failures_are_retried_with_backoff() -> None:
    fake = FakeEndpoint(ITEMS)
    fake.fail = lambda item, n: TransportError("HTTP 503", status=503) if n < 3 else None
    sleeps: list[float] = []
    out = runners.run_openai(
        ITEMS.items[:1], config(retries=2, backoff=1.5), transport=fake, sleep=sleeps.append
    )
    assert not out.errors and len(out.responses) == 1
    assert sleeps == [1.5, 3.0] and out.usage["calls"] == 3


def test_failures_after_retries_are_reported_not_scored_silently() -> None:
    fake = FakeEndpoint(ITEMS)
    broken = {ITEMS.items[0].id, ITEMS.items[1].id}
    fake.fail = lambda item, n: (
        TransportError("HTTP 500", status=500) if item.id in broken else None
    )
    out = runners.run_openai(ITEMS.items, config(retries=1), transport=fake, sleep=lambda s: None)
    assert set(out.errors) == broken
    assert all("after 2 attempt(s)" in m for m in out.errors.values())
    assert set(out.responses) == {i.id for i in ITEMS.items} - broken


def test_a_malformed_reply_is_an_item_error_without_retry() -> None:
    calls = []

    def transport(url, headers, body):
        calls.append(1)
        return b'{"choices": []}'

    out = runners.run_openai(ITEMS.items[:2], config(retries=3), transport=transport, concurrency=1)
    assert len(out.errors) == 2 and not out.responses and len(calls) == 2


def test_an_auth_error_stops_the_run_and_never_prints_the_key(tmp_path: Path) -> None:
    fake = FakeEndpoint(ITEMS)
    fake.fail = lambda item, n: TransportError(
        "endpoint answered HTTP 401", status=401, retryable=False
    )
    cache = tmp_path / "cache.jsonl"
    with pytest.raises(BenchError, match="HTTP 401.*stopped after 0 of") as info:
        runners.run_openai(ITEMS.items, config(), cache=cache, concurrency=1, transport=fake)
    assert SECRET not in str(info.value)
    assert len(fake.calls) == 1  # no hammering once the first request is refused


def test_cache_resumes_and_requests_only_the_missing_items(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    failing = {i.id for i in ITEMS.items[:4]}
    first = FakeEndpoint(ITEMS)
    first.fail = lambda item, n: (
        TransportError("HTTP 500", status=500) if item.id in failing else None
    )
    out1 = runners.run_openai(
        ITEMS.items, config(retries=0), cache=cache, transport=first, sleep=lambda s: None
    )
    assert set(out1.errors) == failing
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(ITEMS) - 4 and not {r["id"] for r in rows} & failing
    assert SECRET not in cache.read_text(encoding="utf-8")

    second = FakeEndpoint(ITEMS)
    out2 = runners.run_openai(ITEMS.items, config(), cache=cache, transport=second)
    assert sorted(second.ids) == sorted(failing)  # only the failed items were asked again
    assert not out2.errors and len(out2.responses) == len(ITEMS)
    assert mean(ITEMS, out2.responses) == 1.0
    assert out2.usage["calls"] == 4

    third = FakeEndpoint(ITEMS)
    out3 = runners.run_openai(ITEMS.items, config(), cache=cache, transport=third)
    assert third.calls == [] and out3.responses == out2.responses


def test_cache_is_keyed_by_model_and_sampling_settings(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    runners.run_openai(ITEMS.items[:5], config(), cache=cache, transport=FakeEndpoint(ITEMS))
    for other in (
        OpenAIConfig(base_url="http://localhost:9/v1", model="m-2", api_key=SECRET),
        config(temperature=0.5),
        config(max_tokens=512),
    ):
        fake = FakeEndpoint(ITEMS)
        runners.run_openai(ITEMS.items[:5], other, cache=cache, transport=fake)
        assert len(fake.calls) == 5


def test_cache_tolerates_a_torn_last_line_but_not_corruption_in_the_middle(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    runners.run_openai(ITEMS.items[:3], config(), cache=cache, transport=FakeEndpoint(ITEMS))
    good = cache.read_text(encoding="utf-8")
    cache.write_text(good + '{"key": "abc", "resp', encoding="utf-8")
    fake = FakeEndpoint(ITEMS)
    runners.run_openai(ITEMS.items[:3], config(), cache=cache, transport=fake)
    assert fake.calls == []
    lines = good.splitlines()
    cache.write_text(lines[0] + "\nNOT JSON\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(BenchError, match=r"c\.jsonl:2: cache row is not valid JSON"):
        runners.run_openai(ITEMS.items[:3], config(), cache=cache, transport=FakeEndpoint(ITEMS))


def test_progress_callback_reaches_the_total(tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []
    runners.run_openai(
        ITEMS.items[:6],
        config(),
        transport=FakeEndpoint(ITEMS),
        on_progress=lambda d, t: seen.append((d, t)),
    )
    assert seen[0] == (0, 6) and seen[-1] == (6, 6)


def test_urllib_transport_maps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.error
    import urllib.request

    def raising(code: int):
        def opener(request, timeout):
            raise urllib.error.HTTPError(request.full_url, code, "x", {}, io.BytesIO(b""))

        return opener

    send = runners.urllib_transport(1.0)
    monkeypatch.setattr(urllib.request, "urlopen", raising(429))
    with pytest.raises(TransportError) as retry:
        send("http://x/y", {}, b"{}")
    assert retry.value.retryable and retry.value.status == 429
    monkeypatch.setattr(urllib.request, "urlopen", raising(401))
    with pytest.raises(TransportError) as fatal:
        send("http://x/y", {}, b"{}")
    assert not fatal.value.retryable and fatal.value.status == 401
    assert completion("x")  # helper sanity
