"""Evalbench runners: answers file, baselines, and the OpenAI-compatible endpoint."""

from __future__ import annotations

import http.client
import io
import json
import time
import urllib.error
import urllib.request
from dataclasses import replace
from email.message import Message
from pathlib import Path

import pytest
from evalbench_support import FakeEndpoint, completion, oracle_reply, small_set

from vietquant.ask.llm import _urllib_transport as ask_transport
from vietquant.evalbench import runners
from vietquant.evalbench.runners import OpenAIConfig, TransportError
from vietquant.evalbench.score import grade
from vietquant.evalbench.tasks import BenchError
from vietquant.studio.llm import _urllib_transport as studio_transport

ITEMS = small_set(24)
SECRET = "sk-test-secret-123"


def config(**kw) -> OpenAIConfig:
    return OpenAIConfig(base_url="http://localhost:9/v1", model="m-1", api_key=SECRET, **kw)


def mean(items, responses) -> float:
    graded = grade(items.items, responses, policy=items.policy)
    return sum(g.score for g in graded) / len(graded)


# ------------------------------------------------------------------ baselines


def test_oracle_scores_one_blank_zero_first_option_only_on_choices() -> None:
    assert mean(ITEMS, runners.run_baseline("oracle", ITEMS.items).responses) == 1.0
    assert mean(ITEMS, runners.run_baseline("blank", ITEMS.items).responses) == 0.0
    first = runners.run_baseline("first-option", ITEMS.items).responses
    graded = grade(ITEMS.items, first, policy=ITEMS.policy)
    hits = [
        g.score for item, g in zip(ITEMS.items, graded, strict=True) if item.answer.type == "choice"
    ]
    others = [
        g.score for item, g in zip(ITEMS.items, graded, strict=True) if item.answer.type != "choice"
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
    graded = grade(ITEMS.items, out.responses, policy=ITEMS.policy)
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


def test_an_answers_file_may_say_which_replies_were_cut_off(tmp_path: Path) -> None:
    first, second = (item.id for item in ITEMS.items[:2])
    rows = [
        {"id": first, "response": "Final answer: 12", "finish_reason": "length"},
        {"id": second, "response": "Final answer: 12", "finish_reason": "stop"},
    ]
    out = runners.run_answers(ITEMS.items, write_rows(tmp_path / "r.jsonl", rows))
    assert out.cut_off == {first}
    assert out.responses == {first: "Final answer: ", second: "Final answer: 12"}


def test_only_a_newline_ends_a_row_of_an_answers_file(tmp_path: Path) -> None:
    row = {"id": ITEMS.items[0].id, "response": "a\u2028b\u2029c\x85d"}  # legal in a JSON string
    path = tmp_path / "r.jsonl"
    path.write_text("\n" + json.dumps(row, ensure_ascii=False) + "\n\nnot json\n", encoding="utf-8")
    with pytest.raises(BenchError, match=r"r\.jsonl:4: invalid JSON"):
        runners.run_answers(ITEMS.items, path)
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert runners.run_answers(ITEMS.items, path).responses == {row["id"]: row["response"]}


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


def test_a_prompt_that_the_server_refuses_is_the_error_of_its_item_only(tmp_path: Path) -> None:
    # the first prompt is longer than the model's context: the server has answered nothing yet
    long, refusal = ITEMS.items[0].id, "endpoint answered HTTP 400: maximum context length is 4096"
    for _ in range(2):  # it is not cached, so the next run asks for it again
        fake = FakeEndpoint(ITEMS)
        fake.fail = lambda item, n: (
            TransportError(refusal, status=400, retryable=False) if item.id == long else None
        )
        out = runners.run_openai(
            ITEMS.items, config(), cache=tmp_path / "c.jsonl", concurrency=1, transport=fake
        )
        assert out.errors == {long: refusal} and fake.ids.count(long) == 1
        assert set(out.responses) == {i.id for i in ITEMS.items} - {long}
    assert fake.ids == [long]


@pytest.mark.parametrize("concurrency", [1, 4, 16])
def test_long_prompts_do_not_stop_a_run_whatever_comes_back_first(concurrency: int) -> None:
    # a refusal comes back at once, a reply takes time: with 16 workers 12 refusals come first
    items = sorted(ITEMS.items, key=lambda i: len(i.system) + len(i.prompt), reverse=True)
    long = {i.id for i in items[:12]}

    def refuse(item, n):
        if item.id in long:
            return TransportError("HTTP 400: too long", status=400, retryable=False)
        time.sleep(0.02)
        return None

    fake = FakeEndpoint(ITEMS)
    fake.fail = refuse
    out = runners.run_openai(items, config(), concurrency=concurrency, transport=fake)
    assert set(out.errors) == long and set(out.responses) == {i.id for i in items} - long


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_run_whose_prompts_are_all_refused_stops_after_a_few(status: int, tmp_path: Path) -> None:
    fake = FakeEndpoint(ITEMS)
    fake.fail = lambda item, n: TransportError(f"HTTP {status}", status=status, retryable=False)
    with pytest.raises(BenchError, match=f"HTTP {status}; stopped after 0 of"):
        runners.run_openai(ITEMS.items, config(), concurrency=1, transport=fake)
    assert len(fake.calls) == 5


@pytest.mark.parametrize("concurrency", [1, 16])
def test_another_failure_among_the_shortest_prompts_does_not_hide_a_refusal_of_all(
    concurrency: int,
) -> None:
    items = list(ITEMS.items)
    shortest = sorted(items, key=lambda i: len(i.system) + len(i.prompt))[:5]
    last = max(shortest, key=items.index)

    def fail(item, n):
        if item.id != last.id:
            return TransportError("HTTP 400: unknown field", status=400, retryable=False)
        time.sleep(0.05)  # the retries take longer than the refusals
        return TransportError("HTTP 503", status=503)

    fake = FakeEndpoint(ITEMS)
    fake.fail = fail
    with pytest.raises(BenchError, match="HTTP 400: unknown field; stopped after 0 of"):
        runners.run_openai(ITEMS.items, config(retries=0), concurrency=concurrency, transport=fake)
    # a server that is only down does not stop the run
    fake.fail = lambda item, n: TransportError("HTTP 503", status=503)
    out = runners.run_openai(
        ITEMS.items, config(retries=0), concurrency=concurrency, transport=fake
    )
    assert len(out.errors) == len(ITEMS)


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


def test_replies_cut_off_at_the_token_limit_are_named_and_lose_their_last_word(
    tmp_path: Path,
) -> None:
    items, calls = ITEMS.items[:2], []

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        calls.append(body)
        first = json.loads(body)["messages"][-1]["content"] == items[0].prompt
        choice = {
            "message": {"content": "Final answer: 12" if first else oracle_reply(items[1])},
            "finish_reason": "length" if first else "stop",
        }
        return json.dumps({"choices": [choice]}).encode()

    for _ in range(2):  # from the endpoint, then from the cache
        out = runners.run_openai(items, config(), cache=tmp_path / "c.jsonl", transport=transport)
        assert out.cut_off == {items[0].id}
        assert out.responses == {  # 12 may be the start of 12.5
            items[0].id: "Final answer: ",
            items[1].id: oracle_reply(items[1]),
        }
    assert len(calls) == 2


def test_a_reply_whose_reasoning_took_every_token_is_empty_and_cut_off() -> None:
    message = {"content": None, "reasoning_content": "First, the"}

    def transport(url: str, headers: dict[str, str], body: bytes, reason: str = "length") -> bytes:
        choice = {"message": message, "finish_reason": reason}
        return json.dumps({"choices": [choice]}).encode()

    items = ITEMS.items[:1]
    out = runners.run_openai(items, config(), transport=transport)
    assert (out.responses, out.cut_off, out.errors) == ({items[0].id: ""}, {items[0].id}, {})
    out = runners.run_openai(items, config(), transport=lambda *a: transport(*a, reason="stop"))
    assert out.responses == {} and "not a chat completion" in out.errors[items[0].id]


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("The growth is 12.", "The growth is "),
        ("The total is 1 23", "The total is "),  # of 1 234
        ("The total is 1\u202f234\u202f5", "The total is "),
        ("The total is 1\xa023", "The total is "),
        ("In 2019 5", "In 2019 "),
        ("= \\frac{1}{2", "= "),
        ("= 1{,}", "= "),
        ("净利润为12", "净利润为"),
        # a closing mark ends a word, and so does a space
        ("The growth is 12.5%", "The growth is 12.5%"),
        ("\\boxed{12}", "\\boxed{12}"),
        ("净利润为12。", "净利润为12。"),
        ("The growth is 12 ", "The growth is 12 "),
    ],
)
def test_the_last_word_of_a_cut_off_reply_is_dropped_whole(text: str, kept: str) -> None:
    assert runners.whole_words(text) == kept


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


@pytest.mark.parametrize("torn", ['{"key": "abc", "resp', '{"key": "abc", "response": "lã', '{"k'])
def test_a_cache_row_cut_short_by_a_crash_is_asked_again(tmp_path: Path, torn: str) -> None:
    cache = tmp_path / "c.jsonl"
    runners.run_openai(ITEMS.items[:2], config(), cache=cache, transport=FakeEndpoint(ITEMS))
    with cache.open("ab") as handle:
        handle.write(torn.encode()[:-1])  # "ã" is cut in half
    for expected in ([ITEMS.items[2].id], []):  # the new row does not end up on the torn line
        fake = FakeEndpoint(ITEMS)
        out = runners.run_openai(ITEMS.items[:3], config(), cache=cache, transport=fake)
        assert fake.ids == expected and len(out.responses) == 3


def test_a_cache_with_other_bad_rows_is_refused(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    runners.run_openai(ITEMS.items[:2], config(), cache=cache, transport=FakeEndpoint(ITEMS))
    first, second = cache.read_text(encoding="utf-8").splitlines()
    cache.write_text(f"{first}\nNOT JSON\n{second}\n", encoding="utf-8")
    with pytest.raises(BenchError, match=r"c\.jsonl:2: cache row is not valid JSON"):
        runners.run_openai(ITEMS.items[:3], config(), cache=cache, transport=FakeEndpoint(ITEMS))


def test_a_cached_answer_counts_only_for_the_server_that_gave_it(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    here, there = config(), replace(config(), base_url="http://localhost:10/v1")
    for cfg, says, calls in ((here, "here", 2), (there, "there", 2), (here, "?", 0)):
        fake = FakeEndpoint(ITEMS, lambda item, says=says: says)
        out = runners.run_openai(ITEMS.items[:2], cfg, cache=cache, transport=fake)
        assert len(fake.calls) == calls
        assert set(out.responses.values()) == {"there" if cfg is there else "here"}
    text = cache.read_text(encoding="utf-8")
    assert "localhost" not in text
    # the rows of an earlier version do not say where they are from
    rows = [json.loads(line) for line in text.splitlines()[:2]]
    cache.write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "server"}) + "\n" for r in rows)
    )
    fake = FakeEndpoint(ITEMS)
    out = runners.run_openai(ITEMS.items[:2], there, cache=cache, transport=fake)
    assert fake.calls == [] and set(out.responses.values()) == {"here"}


def test_a_cached_answer_may_hold_any_line_separator(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    text = "one\u2028two\u2029three\x85Final answer: 4"
    for calls in (2, 0):
        fake = FakeEndpoint(ITEMS, lambda item: text)
        out = runners.run_openai(ITEMS.items[:2], config(), cache=cache, transport=fake)
        assert len(fake.calls) == calls and set(out.responses.values()) == {text}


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


@pytest.mark.parametrize(
    ("status", "body", "said"),
    [
        (
            400,
            '{"error": {"message": "the context is 4096 tokens"}}',
            ": the context is 4096 tokens",
        ),
        (404, '{"error": "System role not supported"}', ": System role not supported"),
        (400, '{"object": "error", "message": "too long"}', ": too long"),
        (422, '{"detail": "n must be 1"}', ": n must be 1"),
        (400, '{"error": "two\\nlines \\u001b[31mred"}', ": two lines [31mred"),
        (400, json.dumps({"error": "x" * 900}), ": " + "x" * 300),
        (400, json.dumps({"error": f"unknown key {SECRET}."}), ": unknown key ***."),
        # a refused key or account is not quoted, and a page or an odd object says nothing
        (401, json.dumps({"error": f"wrong key {SECRET[:5]}***"}), ""),
        (429, '{"error": "limit reached for organization org-1"}', ""),
        (404, "<html>nothing here</html>", ""),
        (400, "[" * 60_000, ""),
        (400, '{"error": {"message": ["a", "list"]}}', ""),
        (422, '{"detail": [{"loc": ["body", "n"], "msg": "bad"}]}', ": bad ['body', 'n']"),
        (422, '{"detail": [{"msg": "bad"}]}', ": bad"),
    ],
)
def test_a_refusal_says_why_in_the_words_of_the_server(
    monkeypatch: pytest.MonkeyPatch, status: int, body: str, said: str
) -> None:
    def refuse(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, status, "x", Message(), io.BytesIO(body.encode())
        )

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    url, headers = "http://x/y", {"Authorization": f"Bearer {SECRET}"}
    for send in (
        runners.urllib_transport(1.0),
        studio_transport(1.0),
        lambda *request: ask_transport(*request, 1.0),
    ):
        with pytest.raises(Exception, match=f"answered HTTP {status}") as info:
            send(url, headers, b"{}")
        assert str(info.value).endswith(f" answered HTTP {status}{said}")


@pytest.mark.parametrize("error", [http.client.IncompleteRead(b"{"), http.client.BadStatusLine("")])
def test_a_reply_that_breaks_off_is_a_failure_that_is_tried_again(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def broken(request, timeout):
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", broken)
    with pytest.raises(TransportError, match=type(error).__name__) as info:
        runners.urllib_transport(1.0)("http://x/y", {}, b"{}")
    assert info.value.retryable
