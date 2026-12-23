"""Generation and grading: ``vietquant.evals.run`` against a fake OpenAI-compatible transport.

Items are synthetic.  The fake server answers with the oracle for some items and a wrong answer
for the others, per sample, so every expected metric can be computed by hand.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant.evalbench.runners import OpenAIConfig, TransportError
from vietquant.evals import judge as judge_module
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Score, Target, score
from vietquant.evals.run import (
    GenConfig,
    cut_off_from_file,
    evaluate,
    generate,
    items_sha256,
    responses_from_file,
)

SEED0 = 100


def spec(benchmark: str = "syn-num", scorer: str = "numeric") -> BenchmarkSpec:
    return BenchmarkSpec(
        id=benchmark,
        title="Synthetic",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="MIT",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric="accuracy",
        description="synthetic items",
        scorer=scorer,
    )


def make_items(n: int = 6, *, per_group: int = 1) -> list[EvalItem]:
    """Item ``i`` asks for the number ``i + 1``; ``per_group`` items share a group."""
    return [
        EvalItem(
            id=f"syn-{i:03d}",
            benchmark="syn-num",
            split="test",
            messages=(
                {"role": "system", "content": "End with 'Final answer: <number>'."},
                {"role": "user", "content": f"Give the number {i + 1}."},
            ),
            target=Target("numeric", float(i + 1)),
            group=f"g{i // per_group}",
        )
        for i in range(n)
    ]


def reply(texts: list[str], *, reasoning: str = "", completion: int = 7) -> bytes:
    choices = []
    for text in texts:
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if reasoning:
            message["reasoning_content"] = reasoning
        choices.append({"message": message})
    usage = {"prompt_tokens": 5, "completion_tokens": completion * len(texts)}
    usage["total_tokens"] = 5 + usage["completion_tokens"]
    return json.dumps({"choices": choices, "usage": usage}).encode()


class FakeServer:
    """``right(item_index, sample_index)`` says whether that sample is the oracle answer."""

    def __init__(
        self,
        right: Callable[[int, int], bool],
        *,
        serves_n: bool = True,
        reasoning: str = "",
        decorate: Callable[[str], str] = lambda text: text,
    ) -> None:
        self.right, self.serves_n, self.reasoning, self.decorate = (
            right,
            serves_n,
            reasoning,
            decorate,
        )
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes) -> bytes:
        data = json.loads(body)
        self.bodies.append(data)
        assert url.endswith("/chat/completions")
        number = int(data["messages"][-1]["content"].split()[-1].rstrip("."))
        item = number - 1
        count = data.get("n", 1) if self.serves_n else 1
        if count > 1 or "n" in data:
            samples = range(count)
        else:
            samples = [data["seed"] - SEED0] if "seed" in data else [0]
        texts = [
            self.decorate(f"Final answer: {number if self.right(item, k) else -1}") for k in samples
        ]
        return reply(texts, reasoning=self.reasoning)


def config(**kwargs: Any) -> GenConfig:
    return GenConfig(base_url="http://127.0.0.1:1/v1", model="fake-model", **kwargs)


def result_for(
    right: Callable[[int, int], bool],
    *,
    n: int = 1,
    items: list[EvalItem] | None = None,
    label: str | None = None,
    model: str = "fake-model",
    date: str = "2026-01-01",
) -> dict[str, Any]:
    """A full result through the fake server."""
    items = items or make_items()
    gen = generate(items, config(), n=n, seed=SEED0, concurrency=1, transport=FakeServer(right))
    return evaluate(
        items,
        gen.responses,
        spec=spec(),
        model=model,
        label=label,
        runner="openai",
        settings=gen.settings,
        date=date,
        reasoning=gen.reasoning,
        tokens=gen.tokens,
        usage=gen.usage,
        errors=gen.errors,
    )


# ---------------------------------------------------------------------- generate


def test_server_side_n_is_one_request_per_item_and_reasoning_is_not_graded() -> None:
    items = make_items(3)
    server = FakeServer(
        lambda i, k: True,
        reasoning="Final answer: -1 (thinking out loud)",
        decorate=lambda t: "<think>Final answer: -1</think>" + t,
    )
    gen = generate(
        items, config(top_p=0.9, reasoning_effort="low"), n=3, concurrency=1, transport=server
    )
    assert len(server.bodies) == 3 and all(b["n"] == 3 for b in server.bodies)
    assert server.bodies[0]["top_p"] == 0.9 and server.bodies[0]["reasoning_effort"] == "low"
    assert {len(v) for v in gen.responses.values()} == {3}
    assert gen.reasoning[items[0].id] == ["Final answer: -1 (thinking out loud)"] * 3
    result = evaluate(items, gen.responses, spec=spec(), model="m", reasoning=gen.reasoning)
    assert result["metrics"]["mean"] == 1.0  # the think block and the reasoning field are ignored
    assert result["samples"][items[0].id][0]["reasoning"].startswith("Final answer: -1")
    assert gen.settings["n"] == 3 and gen.settings["reasoning"] == "low"


def test_server_without_n_falls_back_to_seeded_repeats() -> None:
    items = make_items(2)
    server = FakeServer(lambda i, k: k == 1, serves_n=False)  # only sample 1 is right
    gen = generate(items, config(), n=3, seed=SEED0, concurrency=1, transport=server)
    seeds = [b.get("seed") for b in server.bodies if "n" not in b]
    # the first request probes with n; every other request is a single seeded one
    assert server.bodies[0]["n"] == 3
    assert sorted(seeds[:2]) == [SEED0 + 1, SEED0 + 2]
    assert all("n" not in b for b in server.bodies[1:])
    for item in items:
        assert len(gen.responses[item.id]) == 3
        wrong, right, wrong2 = gen.responses[item.id]
        assert "-1" in wrong and "-1" in wrong2 and "-1" not in right
    assert len(server.bodies) == 1 + 2 + 3  # probe + 2 repeats, then 3 repeats for item 2


def test_rejected_n_is_remembered() -> None:
    items = make_items(3)
    inner = FakeServer(lambda i, k: True, serves_n=False)
    calls = []

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        data = json.loads(body)
        calls.append(data)
        if "n" in data:
            raise TransportError("endpoint answered HTTP 422", status=422, retryable=False)
        return inner(url, headers, body)

    gen = generate(items, config(), n=2, seed=SEED0, concurrency=1, transport=transport)
    assert sum(1 for c in calls if "n" in c) == 1
    assert not gen.errors and all(len(v) == 2 for v in gen.responses.values())


def test_cache_is_per_sample_index(tmp_path) -> None:
    items = make_items(2)
    cache = tmp_path / "cache.jsonl"
    first = FakeServer(lambda i, k: True)
    generate(items, config(), n=1, seed=SEED0, cache=cache, concurrency=1, transport=first)
    assert len(first.bodies) == 2
    again = FakeServer(lambda i, k: True)
    generate(items, config(), n=1, seed=SEED0, cache=cache, concurrency=1, transport=again)
    assert again.bodies == []
    # asking for two samples only requests the missing second one, with seed + 1
    more = FakeServer(lambda i, k: True, serves_n=False)
    gen = generate(items, config(), n=2, seed=SEED0, cache=cache, concurrency=1, transport=more)
    assert [b["seed"] for b in more.bodies] == [SEED0 + 1, SEED0 + 1]
    assert all(len(v) == 2 for v in gen.responses.values())
    # other sampling settings do not reuse the cache
    other = FakeServer(lambda i, k: True)
    generate(items, config(temperature=0.7), n=1, seed=SEED0, cache=cache, transport=other)
    assert len(other.bodies) == 2


def test_retries_then_failure_is_reported_per_item() -> None:
    items = make_items(2)
    inner = FakeServer(lambda i, k: True)
    state = {"left": 2}
    sleeps: list[float] = []

    def flaky(url: str, headers: dict[str, str], body: bytes) -> bytes:
        number = json.loads(body)["messages"][-1]["content"]
        if "number 1." in number and state["left"]:
            state["left"] -= 1
            raise TransportError("endpoint answered HTTP 503", status=503, retryable=True)
        if "number 2." in number:
            raise TransportError("endpoint answered HTTP 503", status=503, retryable=True)
        return inner(url, headers, body)

    gen = generate(
        items, config(retries=2, backoff=0.5), concurrency=1, transport=flaky, sleep=sleeps.append
    )
    assert gen.responses[items[0].id] == ["Final answer: 1"]
    assert "after 3 attempt(s)" in gen.errors[items[1].id] and items[1].id not in gen.responses
    assert sleeps[:2] == [0.5, 1.0]


def test_a_refused_prompt_fails_alone_and_says_why_in_the_result() -> None:
    items = make_items(4)
    inner = FakeServer(lambda i, k: True)

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        if "number 2." in json.loads(body)["messages"][-1]["content"]:
            raise TransportError("HTTP 400: prompt too long", status=400, retryable=False)
        return inner(url, headers, body)

    gen = generate(items, config(), n=2, concurrency=1, transport=transport)
    assert gen.errors == {items[1].id: "HTTP 400: prompt too long"}
    # the server takes n = 2: the refusal of the long prompt does not say otherwise
    assert [body.get("n") for body in inner.bodies] == [2, 2, 2]
    result = evaluate(items, gen.responses, spec=spec(), model="m", errors=gen.errors)
    assert result["errors"] == [items[1].id] and result["missing"] == 1
    assert {s["detail"] for s in result["samples"][items[1].id]} == {
        "request failed: HTTP 400: prompt too long"
    }


@pytest.mark.parametrize("concurrency", [1, 4, 16])
def test_long_prompts_do_not_stop_a_run_whatever_comes_back_first(concurrency: int) -> None:
    # a refusal comes back at once, a reply takes time; the longest prompts stand first
    items = make_items(20)[::-1]
    long = {item.id for item in items[:8]}
    items = [
        replace(i, messages=({"role": "user", "content": "long " * 9 + i.messages[-1]["content"]},))
        if i.id in long
        else i
        for i in items
    ]
    inner = FakeServer(lambda i, k: True)

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        if "long" in json.loads(body)["messages"][-1]["content"]:
            raise TransportError("HTTP 400: prompt too long", status=400, retryable=False)
        time.sleep(0.02)
        return inner(url, headers, body)

    for n in (1, 3):
        gen = generate(items, config(), n=n, concurrency=concurrency, transport=transport)
        assert set(gen.errors) == long and len(gen.responses) == 12


def test_a_run_whose_prompts_are_all_refused_stops_after_a_few() -> None:
    calls = []

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        calls.append(body)
        raise TransportError("HTTP 400: unknown field top_p", status=400, retryable=False)

    with pytest.raises(EvalError, match="unknown field top_p; stopped after 0 of 12"):
        generate(make_items(12), config(), concurrency=1, transport=transport)
    assert len(calls) == 5


def test_a_run_with_cached_answers_goes_on_when_the_rest_is_refused(tmp_path: Path) -> None:
    items, cache = make_items(8), tmp_path / "cache.jsonl"
    generate(items[:1], config(), cache=cache, transport=FakeServer(lambda i, k: True))

    def refuse(url: str, headers: dict[str, str], body: bytes) -> bytes:
        raise TransportError("HTTP 400: too long", status=400, retryable=False)

    gen = generate(items, config(), cache=cache, concurrency=1, transport=refuse)
    assert set(gen.responses) == {items[0].id} and len(gen.errors) == 7


def test_fatal_status_aborts_with_a_message() -> None:
    def denied(url: str, headers: dict[str, str], body: bytes) -> bytes:
        raise TransportError("endpoint answered HTTP 401", status=401, retryable=False)

    with pytest.raises(EvalError, match="HTTP 401"):
        generate(make_items(3), config(), concurrency=1, transport=denied)


def test_a_cached_sample_counts_only_for_the_server_that_gave_it(tmp_path: Path) -> None:
    items, cache = make_items(2), tmp_path / "cache.jsonl"
    for host, right, calls in (("one", True, 2), ("two", False, 2), ("one", False, 0)):
        server = FakeServer(lambda i, k, right=right: right)
        endpoint = replace(config(), base_url=f"http://{host}.test/v1")
        gen = generate(items, endpoint, cache=cache, concurrency=1, transport=server)
        assert len(server.bodies) == calls
        texts = {text for replies in gen.responses.values() for text in replies}
        assert (texts == {"Final answer: -1"}) == (host == "two")
    assert ".test" not in cache.read_text(encoding="utf-8")


def test_a_reply_without_content_is_a_failure_unless_the_model_was_still_thinking() -> None:
    items = make_items(1)

    def ask(message: dict[str, Any], reason: str):
        choice = {"message": {"content": None, **message}, "finish_reason": reason}
        return generate(
            items,
            config(),
            concurrency=1,
            transport=lambda *request: json.dumps({"choices": [choice]}).encode(),
        )

    withheld = ask({}, "content_filter")
    assert withheld.responses == {} and "without content" in withheld.errors[items[0].id]
    for thinking in (ask({"reasoning": "First"}, "stop"), ask({}, "length")):
        assert thinking.errors == {} and thinking.responses == {items[0].id: [""]}


@pytest.mark.parametrize("serves_n", [True, False])
def test_one_withheld_reply_does_not_cost_the_other_samples(tmp_path: Path, serves_n: bool) -> None:
    items, cache, asked = make_items(2), tmp_path / "c.jsonl", []

    def transport(url: str, headers: dict[str, str], body: bytes, withhold: bool = True) -> bytes:
        data = json.loads(body)
        count = data.get("n", 1) if serves_n else 1
        asked.append(count)
        choices = [{"message": {"content": "Final answer: 1"}} for _ in range(count)]
        first = data["messages"][-1]["content"] == items[0].messages[-1]["content"]
        if withhold and first and (count == 4 or data.get("seed") == SEED0 + 2):
            choices[-1] = {"message": {"content": None}, "finish_reason": "content_filter"}
        return json.dumps({"choices": choices}).encode()

    options = {"n": 4, "seed": SEED0, "cache": cache, "concurrency": 1}
    gen = generate(items, config(), transport=transport, **options)
    assert [len(gen.responses[item.id]) for item in items] == [3, 4]
    assert gen.errors == {items[0].id: "the server sent a reply without content"}
    asked.clear()  # only the missing one is asked again
    gen = generate(items, config(), transport=lambda *a: transport(*a, False), **options)
    assert asked == [1] and gen.errors == {} and len(gen.responses[items[0].id]) == 4


def test_a_server_that_answered_one_sample_is_no_server_that_refuses_everything() -> None:
    taken = []

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        data = json.loads(body)
        if data["seed"] != SEED0:  # too many tokens this minute
            raise TransportError("HTTP 413", status=413, retryable=False)
        taken.append(data)
        return reply(["Final answer: 1"])

    gen = generate(make_items(10), config(), n=2, seed=SEED0, concurrency=1, transport=transport)
    assert len(taken) == len(gen.errors) == len(gen.responses) == 10


def test_api_key_is_sent_as_bearer_and_never_in_the_repr() -> None:
    seen: dict[str, str] = {}

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        seen.update(headers)
        return reply(["Final answer: 1"])

    cfg = GenConfig(base_url="http://h/v1", model="m", api_key="sk-secret-1")
    generate(make_items(1), cfg, transport=transport)
    assert seen["Authorization"] == "Bearer sk-secret-1" and "sk-secret-1" not in repr(cfg)


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"concurrency": 0}, {"seed": 1.5}])
def test_generate_validates_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(EvalError):
        generate(make_items(1), config(), transport=FakeServer(lambda i, k: True), **kwargs)


# ---------------------------------------------------------------------- responses file


def test_responses_from_file_shapes(tmp_path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(
        '{"id": "a", "response": "x"}\n\n{"id": "b", "responses": ["y", "z"]}\n', encoding="utf-8"
    )
    assert responses_from_file(path) == {"a": ["x"], "b": ["y", "z"]}
    for bad in ('{"id": "a"}', '{"id": "a", "response": 3}', "not json", "[1]"):
        path.write_text(bad + "\n", encoding="utf-8")
        with pytest.raises(EvalError):
            responses_from_file(path)
    path.write_text(
        '{"id": "a", "response": "x"}\n{"id": "a", "response": "y"}\n', encoding="utf-8"
    )
    with pytest.raises(EvalError, match="duplicate"):
        responses_from_file(path)
    path.write_text('{"id": "a", "response": "x\u2028y"}\n', encoding="utf-8")
    assert responses_from_file(path) == {"a": ["x\u2028y"]}


def test_a_responses_file_may_say_which_replies_were_cut_off(tmp_path) -> None:
    path, items = tmp_path / "r.jsonl", make_items(3)
    rows = [
        {"id": items[0].id, "response": "The growth is 1", "finish_reason": "length"},
        {
            "id": items[1].id,
            "responses": ["Final answer: 2", "It is 2"],
            "finish_reason": ["stop", "length"],
        },
        {"id": items[2].id, "response": "It is 3"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    cut_off = cut_off_from_file(path)
    assert cut_off == {items[0].id: [True], items[1].id: [False, True], items[2].id: [False]}
    r = evaluate(items, responses_from_file(path), spec=spec(), model="m", cut_off=cut_off)
    assert r["cut_off"] == 2  # the first may be the start of 1.5, so it does not count as 1
    assert [s["score"] for item in items for s in r["samples"][item.id]] == [0, 0, 1, 0, 1, 0]
    path.write_text('{"id": "a", "responses": ["x", "y"], "finish_reason": ["stop"]}\n')
    with pytest.raises(EvalError, match=r"r\.jsonl:1: finish_reason"):
        cut_off_from_file(path)


# ---------------------------------------------------------------------- evaluate


def hand_items() -> tuple[list[EvalItem], dict[str, list[str]]]:
    items = make_items(4)
    ans = lambda *xs: [f"Final answer: {x}" for x in xs]  # noqa: E731
    responses = {
        items[0].id: ans(1, 1, 1, 1),  # 4 of 4 right
        items[1].id: ans(2, 5, 5, 5),  # 1 right, majority wrong
        items[2].id: ans(3, 3, 9, 8),  # 2 right, majority right
        items[3].id: ans(0, 0, 0, 0),  # none right
    }
    return items, responses


def test_exact_metrics_against_hand_computation() -> None:
    items, responses = hand_items()
    r = evaluate(items, responses, spec=spec(), model="m", date="2026-01-01")
    m = r["metrics"]
    assert r["schema"] == "vietquant.evals.result/1" and r["n_items"] == 4 and r["missing"] == 0
    assert m["mean"] == pytest.approx(7 / 16)
    assert m["pass@k"]["1"] == pytest.approx(7 / 16)
    assert m["pass@k"]["4"] == pytest.approx(3 / 4)  # items with at least one right sample
    assert m["maj@n"] == pytest.approx(2 / 4)
    assert m["n_samples"] == 4
    assert m["ci_low"] <= m["mean"] <= m["ci_high"]
    assert [s["score"] for s in r["samples"][items[1].id]] == [1.0, 0.0, 0.0, 0.0]
    assert r["samples"][items[0].id][0]["read"] is not None
    assert r["items_sha256"] == items_sha256(items)


def test_missing_and_short_items_score_zero() -> None:
    items = make_items(3)
    responses = {
        items[0].id: ["Final answer: 1", "Final answer: 1"],
        items[1].id: ["Final answer: 2"],
    }
    r = evaluate(items, responses, spec=spec(), model="m", errors={items[1].id: "boom"})
    assert r["missing"] == 1 and r["errors"] == [items[1].id]
    assert [s["score"] for s in r["samples"][items[1].id]] == [1.0, 0.0]
    assert [s["score"] for s in r["samples"][items[2].id]] == [0.0, 0.0]
    assert r["metrics"]["mean"] == pytest.approx(3 / 6)


def test_a_reply_cut_off_at_the_token_limit_is_counted_and_half_a_number_is_not_graded(
    tmp_path: Path,
) -> None:
    items = make_items(2)
    calls = []

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        calls.append(body)
        first = json.loads(body)["messages"][-1]["content"] == items[0].messages[-1]["content"]
        choice = {
            "message": {"content": "The growth is 1" if first else "Final answer: 2"},
            "finish_reason": "length" if first else "stop",
        }
        return json.dumps({"choices": [choice]}).encode()

    for _ in range(2):  # from the server, then from the cache
        cache = tmp_path / "cache.jsonl"
        gen = generate(items, config(), cache=cache, concurrency=1, transport=transport)
        r = evaluate(items, gen.responses, spec=spec(), model="m", cut_off=gen.cut_off)
        assert (r["cut_off"], r["unread"], r["metrics"]["mean"]) == (1, 1, 0.5)
        cut, whole = (r["samples"][item.id][0] for item in items)
        assert (cut["response"], cut["cut_off"], cut["score"]) == ("The growth is 1", True, 0.0)
        assert "cut_off" not in whole and whole["score"] == 1.0
    assert len(calls) == 2
    # a cache of an older version does not say it, but the first reply used every token
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    for row, tokens in zip(rows, (config().max_tokens, 9), strict=True):
        del row["cut_off"]
        row["tokens"] = tokens
    cache.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    gen = generate(items, config(), cache=cache, concurrency=1, transport=transport)
    assert gen.cut_off == {items[0].id: [True], items[1].id: [False]} and len(calls) == 2


def test_a_judge_reads_a_reply_that_was_cut_off_without_its_last_word(monkeypatch) -> None:
    item = replace(make_items(1)[0], target=Target("judge", "12.5%"))
    seen = []

    def grade_many(items, responses, config, **kwargs):
        seen.extend(responses.values())
        return SimpleNamespace(scores={i.id: Score(1.0, None) for i in items}, errors={}, usage={})

    monkeypatch.setattr(judge_module, "grade_many", grade_many)
    monkeypatch.setattr(judge_module, "judge_settings", lambda judge: {"model": "j"})
    texts = {item.id: ["The growth is 12", "The growth is 12"]}
    cuts = {item.id: [True, False]}
    evaluate([item], texts, spec=spec(), judge="j", model="m", cut_off=cuts)
    assert seen == ["The growth is", "The growth is 12"]


def test_a_reply_with_no_readable_answer_is_counted_apart_from_wrong_and_missing_ones() -> None:
    items = make_items(4)
    responses = {
        items[0].id: ["Final answer: 1", "It depends on the rate."],
        items[1].id: ["Final answer: 7", "I cannot say."],
    }
    r = evaluate(items, responses, spec=spec(), model="m")
    assert (r["missing"], r["unread"]) == (2, 2)
    assert [s.get("unread", False) for s in r["samples"][items[1].id]] == [False, True]


@pytest.mark.parametrize(
    ("target", "unread", "wrong"),
    [
        (
            Target("choice", "B", options=("up", "down")),
            "Either could be right.",
            "The answer is A.",
        ),
        (Target("choice", ["A", "C"]), "none of them", "A, B"),
        (Target("label", "up", options=("up", "down")), "It is mixed.", "The price will go down."),
        (Target("numeric", 2.0), "The value is large.", "The value is 3."),
        (Target("answer", {"type": "number", "value": 2.0}), "The value is 2.", "Final answer: 3"),
    ],
)
def test_scorers_tell_an_unread_reply_from_a_wrong_one(
    target: Target, unread: str, wrong: str
) -> None:
    assert (score(target, unread).value, score(target, unread).unread) == (0.0, True)
    assert (score(target, wrong).value, score(target, wrong).unread) == (0.0, False)


def test_unknown_ids_are_refused_unless_ignored() -> None:
    items = make_items(1)
    responses = {items[0].id: ["Final answer: 1"], "other": ["x"]}
    with pytest.raises(EvalError, match="match no item"):
        evaluate(items, responses, spec=spec(), model="m")
    assert evaluate(items, responses, spec=spec(), model="m", ignore_unknown=True)["n_items"] == 1


def test_bootstrap_is_deterministic_and_clusters_groups() -> None:
    items = make_items(20, per_group=2)
    responses = {i.id: [f"Final answer: {j + 1 if j % 2 == 0 else 0}"] for j, i in enumerate(items)}
    a = evaluate(items, responses, spec=spec(), model="m")
    b = evaluate(items, responses, spec=spec(), model="m")
    assert a["metrics"] == b["metrics"] and a["config_hash"] == b["config_hash"]
    # a single group has no spread: the interval collapses onto the mean
    one = [EvalItem(i.id, i.benchmark, i.split, i.messages, i.target, "same-group") for i in items]
    single = evaluate(one, responses, spec=spec(), model="m")["metrics"]
    assert single["ci_low"] == single["ci_high"] == single["mean"]
    assert a["groups"][items[1].id] == "g0"


def test_label_benchmark_adds_macro_f1_and_mcc() -> None:
    gold = ["pos", "pos", "neg", "neg"]
    items = [
        EvalItem(
            f"lab-{i}",
            "syn-label",
            "test",
            ({"role": "user", "content": f"Classify {i}."},),
            Target("label", g, options=("pos", "neg")),
            group=f"lab-{i}",
        )
        for i, g in enumerate(gold)
    ]
    preds = ["pos", "neg", "neg", "neg"]
    responses = {i.id: [f"Final answer: {p}"] for i, p in zip(items, preds, strict=True)}
    m = evaluate(items, responses, spec=spec("syn-label", "label"), model="m")["metrics"]
    assert m["mean"] == 0.75
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert m["mcc"] == pytest.approx(2 / 12**0.5)
    assert "macro_f1" not in evaluate(*_numeric(), spec=spec(), model="m")["metrics"]


def _numeric() -> tuple[list[EvalItem], dict[str, list[str]]]:
    items = make_items(2)
    return items, {i.id: ["Final answer: 1"] for i in items}


def test_a_judge_grades_every_distinct_sample_and_is_needed(monkeypatch) -> None:
    items = [
        EvalItem(
            "j-1",
            "syn-judge",
            "test",
            ({"role": "user", "content": "Explain."},),
            Target("judge", "rubric"),
            group="j-1",
        )
    ]
    responses = {"j-1": ["<think>hmm</think>good", "bad", "good"]}
    with pytest.raises(EvalError, match="judge"):
        evaluate(items, responses, spec=spec("syn-judge", "judge"), model="m")
    asked: list[list[str]] = []

    def grade_many(batch, texts, config, **kwargs):
        asked.append([texts[item.id] for item in batch])
        return SimpleNamespace(
            scores={i.id: Score(1.0 if texts[i.id] == "good" else 0.0, "v") for i in batch},
            errors={},
            usage={"calls": len(batch), "tokens": 3},
        )

    monkeypatch.setattr(judge_module, "grade_many", grade_many)
    monkeypatch.setattr(judge_module, "judge_settings", lambda c: {"model": "j", "n": 1})
    r = evaluate(items, responses, spec=spec("syn-judge", "judge"), model="m", judge=object())
    assert asked == [["good", "bad"]]  # without the reasoning, and the same text once
    assert [s["score"] for s in r["samples"]["j-1"]] == [1.0, 0.0, 1.0]
    assert r["judge"] == {"model": "j", "n": 1} and r["usage"]["judge_calls"] == 2


def test_a_long_second_reply_does_not_stop_a_judge_that_graded_the_first_ones(monkeypatch) -> None:
    items = [replace(i, target=Target("judge", "x")) for i in make_items(12)]

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        if "long " in json.loads(body)["messages"][-1]["content"]:
            raise TransportError("HTTP 400: too long", status=400, retryable=False)
        return reply(['{"correct": true}'])

    monkeypatch.setattr(judge_module, "urllib_transport", lambda timeout: transport)
    judge = judge_module.JudgeConfig(OpenAIConfig(base_url="http://judge.test/v1", model="judge"))
    texts = {item.id: ["ok"] for item in items} | {items[0].id: ["ok", "long " * 99]}
    r = evaluate(items, texts, spec=spec(), judge=judge, model="m")
    assert r["errors"] == [items[0].id]
    assert [s["score"] for s in r["samples"][items[0].id]] == [1.0, 0.0]
    assert sum(rows[0]["score"] for rows in r["samples"].values()) == 12


def test_result_through_the_fake_server_matches_the_planned_policy() -> None:
    # item i is right on sample k iff (i + k) is even: 3 items x 2 samples -> 1/2 right samples
    r = result_for(lambda i, k: (i + k) % 2 == 0, n=2, items=make_items(4))
    assert r["metrics"]["mean"] == 0.5
    assert r["metrics"]["pass@k"] == {"1": 0.5, "2": 1.0}
    assert r["settings"]["n"] == 2 and r["usage"]["calls"] >= 4
