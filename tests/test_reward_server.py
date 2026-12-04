"""The OpenRLHF reward server, end to end on an ephemeral port."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator

import pytest

from vietquant.evals.core import Target
from vietquant.training.reward_server import make_server

NUMERIC = json.dumps(Target("numeric", 42.0).to_dict())
CHATML = (
    "<|im_start|>user\nWhat is 6 times 7?<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
)


def _serve(**kwargs: object) -> Iterator[tuple[str, int]]:
    server = make_server("127.0.0.1", 0, **kwargs)  # type: ignore[arg-type]
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.02), daemon=True)
    thread.start()
    try:
        yield "127.0.0.1", server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def address() -> Iterator[tuple[str, int]]:
    yield from _serve()


def _post(
    address: tuple[str, int], body: bytes | dict, headers: dict[str, str] | None = None
) -> tuple[int, dict]:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    conn = http.client.HTTPConnection(*address, timeout=10)
    try:
        conn.request(
            "POST", "/get_reward", raw, {"Content-Type": "application/json", **(headers or {})}
        )
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def _request(*responses: str) -> dict:
    return {
        "query": [CHATML.format(response=r) for r in responses],
        "prompts": ["What is 6 times 7?"] * len(responses),
        "labels": [NUMERIC] * len(responses),
    }


def test_openrlhf_request_gets_rewards_scores_and_extra_logs(address) -> None:
    status, body = _post(address, _request("Final answer: 42", "Final answer: 41", "no idea"))
    assert status == 200
    assert body["rewards"] == [1.0, 0.0, 0.0]
    assert body["scores"] == [1.0, 0.0, 0.0]
    assert body["extra_logs"] == {"acc": [1.0, 0.0, 0.0], "format": [1.0, 1.0, 0.0]}


def test_single_query_and_reasoning_before_the_answer(address) -> None:
    payload = {
        "query": [CHATML.format(response="<think>6*7</think>Final answer: 42")],
        "prompts": ["What is 6 times 7?"],
        "labels": [NUMERIC],
    }
    assert _post(address, payload)[1]["rewards"] == [1.0]


def test_health_and_unknown_paths(address) -> None:
    conn = http.client.HTTPConnection(*address, timeout=10)
    conn.request("GET", "/health")
    response = conn.getresponse()
    assert (response.status, json.loads(response.read())) == (200, {"status": "ok"})
    conn.request("GET", "/nope")
    response = conn.getresponse()
    assert response.status == 404
    response.read()
    conn.close()
    assert _post(address, b"{}", None)[0] == 400  # a real path, empty request


@pytest.mark.parametrize(
    "body",
    [b"not json", b"[1, 2]", b'{"query": ["a"]}', b'{"query": ["a"], "labels": ["not json"]}'],
)
def test_bad_requests_are_400_with_a_message(address, body: bytes) -> None:
    status, payload = _post(address, body)
    assert status == 400
    assert payload["error"]


def test_mismatched_lengths_are_400(address) -> None:
    payload = _request("Final answer: 42")
    payload["labels"] = [NUMERIC, NUMERIC]
    assert _post(address, payload)[0] == 400


def test_bearer_token_is_required_when_set() -> None:
    for address in _serve(token="s3cret"):
        assert _post(address, _request("Final answer: 42"))[0] == 401
        assert _post(address, _request("x"), {"Authorization": "Bearer wrong"})[0] == 401
        ok = _post(address, _request("Final answer: 42"), {"Authorization": "Bearer s3cret"})
        assert ok[0] == 200 and ok[1]["rewards"] == [1.0]
        conn = http.client.HTTPConnection(*address, timeout=10)
        conn.request("GET", "/health")
        assert conn.getresponse().status == 200  # health needs no token
        conn.close()


def test_body_size_limit_is_413() -> None:
    for address in _serve(max_bytes=600):
        small = _post(address, _request("Final answer: 42"))
        assert small[0] == 200
        big = _request("Final answer: 42" + " padding" * 100)
        assert _post(address, big)[0] == 413


def test_missing_content_length_is_411(address) -> None:
    conn = http.client.HTTPConnection(*address, timeout=10)
    conn.putrequest("POST", "/get_reward")
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 411
    conn.close()


def test_concurrent_requests_are_served(address) -> None:
    results: list[int] = []

    def call() -> None:
        results.append(_post(address, _request("Final answer: 42"))[0])

    threads = [threading.Thread(target=call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert results == [200] * 8
