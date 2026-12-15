"""Generation and grading: ``vietquant.evals.run`` against a fake OpenAI-compatible transport.

Items are synthetic.  The fake server answers with the oracle for some items and a wrong answer
for the others, per sample, so every expected metric can be computed by hand.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant.evalbench.runners import TransportError
from vietquant.evals import judge as judge_module
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Score, Target
from vietquant.evals.run import (
    GenConfig,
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


def test_fatal_status_aborts_with_a_message() -> None:
    def denied(url: str, headers: dict[str, str], body: bytes) -> bytes:
        raise TransportError("endpoint answered HTTP 401", status=401, retryable=False)

    with pytest.raises(EvalError, match="HTTP 401"):
        generate(make_items(3), config(), concurrency=1, transport=denied)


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


def test_judge_items_use_grade_many_per_sample_and_need_a_judge(monkeypatch) -> None:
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
    responses = {"j-1": ["<think>hmm</think>good", "bad"]}
    with pytest.raises(EvalError, match="judge"):
        evaluate(items, responses, spec=spec("syn-judge", "judge"), model="m")
    asked: list[dict[str, str]] = []

    def grade_many(batch, texts, config, **kwargs):
        asked.append(dict(texts))
        value = 1.0 if texts["j-1"] == "good" else 0.0
        return SimpleNamespace(
            scores={"j-1": Score(value, "v")}, errors={}, usage={"calls": 1, "tokens": 3}
        )

    monkeypatch.setattr(judge_module, "grade_many", grade_many)
    monkeypatch.setattr(judge_module, "judge_settings", lambda c: {"model": "j", "n": 1})
    r = evaluate(items, responses, spec=spec("syn-judge", "judge"), model="m", judge=object())
    assert asked == [{"j-1": "good"}, {"j-1": "bad"}]  # one call per sample, reasoning stripped
    assert [s["score"] for s in r["samples"]["j-1"]] == [1.0, 0.0]
    assert r["judge"] == {"model": "j", "n": 1} and r["usage"]["judge_calls"] == 2


def test_result_through_the_fake_server_matches_the_planned_policy() -> None:
    # item i is right on sample k iff (i + k) is even: 3 items x 2 samples -> 1/2 right samples
    r = result_for(lambda i, k: (i + k) % 2 == 0, n=2, items=make_items(4))
    assert r["metrics"]["mean"] == 0.5
    assert r["metrics"]["pass@k"] == {"1": 0.5, "2": 1.0}
    assert r["settings"]["n"] == 2 and r["usage"]["calls"] >= 4
