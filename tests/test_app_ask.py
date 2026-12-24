"""Ask page endpoints: plan, run, recipes, and the input rules of the local app."""

from __future__ import annotations

import http.client
import json

import pytest

from vietquant.app.server import AppServer

JSON_HEADERS = {"Content-Type": "application/json", "X-VietQuant": "1"}
QUESTION = "Hiệu ứng tháng 1 có thật không?"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = AppServer(port=0, workspace=tmp_path_factory.mktemp("ask-workspace")).start()
    yield app
    app.shutdown()


def call(server, method, path, body=None, headers=None):
    host, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=60)
    try:
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def post(server, path, body, headers=JSON_HEADERS):
    status, raw = call(server, "POST", path, body, headers)
    return status, json.loads(raw)


def test_plan_states_hypothesis_rejection_rule_and_budget_without_running(server):
    status, body = post(server, "/api/ask/plan", {"question": QUESTION})
    assert status == 200
    plan = body["plan"]
    assert plan["hypothesis"] and plan["rejection_rule"]
    assert plan["lang"] == "vi" and isinstance(plan["budget"], int) and plan["steps"]
    assert "card" not in body


def test_run_returns_a_sealed_card_and_exports_in_the_question_language(server):
    status, body = post(server, "/api/ask/run", {"question": QUESTION})
    assert status == 200
    card = body["card"]
    assert card["lang"] == "vi" and card["card_sha256"] and card["question"] == QUESTION
    report = body["assessment"]
    assert report["integrity"] == "sealed" and report["replay_supported"]
    assert report["reproductions"] == 0 and report["prose_unchecked"]
    assert "assessment" not in card
    assert set(body["exports"]) == {"json", "html", "md"}
    assert json.loads(body["exports"]["json"])["card_sha256"] == card["card_sha256"]
    assert "<html" in body["exports"]["html"] and QUESTION in body["exports"]["md"]
    # the same question gives the same card: the page can re-run it and compare hashes
    again = post(server, "/api/ask/run", {"question": QUESTION})[1]["card"]
    assert again["card_sha256"] == card["card_sha256"]


def test_vietnamese_audit_findings_are_displayed_without_translating_the_sealed_data(server):
    status, body = post(
        server,
        "/api/ask/run",
        {"question": "Chiến lược giao cắt SMA 20/50 có hiệu quả không?", "seed": 7},
    )
    assert status == 200
    assert any("giao dịch lớn nhất" in title for _, title, _ in body["findings"])
    assert all(title in body["exports"]["html"] for _, title, _ in body["findings"])
    raw = json.loads(body["exports"]["json"])
    assert raw == body["card"]
    assert raw["evidence"]["trials"] == {"n": 3, "budget": 3}
    for fmt in ("md", "html"):
        assert "Chưa niêm phong tập giữ lại." in body["exports"][fmt]
        assert "PBO vượt 50%." in body["exports"][fmt]
    assert any("top 3 trades" in f["title"] for f in raw["evidence"]["findings"])


def test_run_ignores_a_client_supplied_plan(server):
    forged = {"question": QUESTION, "plan": {"steps": [{"tool": "read_file", "args": {}}]}}
    status, body = post(server, "/api/ask/run", forged)
    assert status == 400 and "plan" in body["error"]["message"]


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({}, None),
        ({"question": "   "}, "question"),
        ({"question": 7}, "question"),
        ({"question": "x" * 2001}, "question"),
        ({"question": QUESTION, "lang": "fr"}, "lang"),
    ],
)
def test_invalid_requests_name_the_field(server, body, field):
    for path in ("/api/ask/plan", "/api/ask/run"):
        status, payload = post(server, path, body)
        assert status == 400, (path, body)
        if field:
            assert payload["error"]["field"] == field


@pytest.mark.parametrize("options", [{}, {"seed": 0, "max_trials": 1}])
def test_run_uses_the_budget_and_seed_shown_before_execution(server, options):
    data = {"question": "Does the 20/50 SMA crossover work?", **options}
    plan = post(server, "/api/ask/plan", data)[1]["plan"]
    status, body = post(server, "/api/ask/run", data)
    assert status == 200
    card = body["card"]
    assert card["provenance"]["seed"] == plan["seed"] == options.get("seed", 7)
    n = options.get("max_trials", 3)
    assert plan["budget"] == n and card["evidence"]["trials"] == {"n": n, "budget": n}
    assert "Eligibility" in body["exports"]["md"]
    assert "Eligibility" in body["exports"]["html"]


def test_the_trial_budget_is_capped(server):
    status, body = post(server, "/api/ask/run", {"question": QUESTION, "max_trials": 100000})
    assert status == 400 and body["error"]["code"] == "invalid_config"


def test_a_question_that_is_not_understood_comes_with_suggestions(server):
    status, body = post(server, "/api/ask/plan", {"question": "blah blah xyzzy"})
    assert status == 400
    error = body["error"]
    assert error["code"] == "not_understood" and error["field"] == "question"
    assert error["details"]["suggestions"]


def test_mutating_requests_need_the_app_header_and_json(server):
    assert call(server, "POST", "/api/ask/plan", {"question": QUESTION}, {})[0] in (400, 403, 415)
    status, _ = call(server, "POST", "/api/ask/run", b"not json", JSON_HEADERS)
    assert status == 400


def test_recipes_list_filters_by_category(server):
    status, raw = call(server, "GET", "/api/recipes")
    body = json.loads(raw)
    assert status == 200 and len(body["recipes"]) >= 50
    first = body["recipes"][0]
    assert {"id", "category", "title", "question"} <= set(first)
    assert set(first["title"]) == {"vi", "en"}
    status, raw = call(server, "GET", "/api/recipes?category=seasonality")
    only = json.loads(raw)["recipes"]
    assert only and {r["category"] for r in only} == {"seasonality"}
    assert call(server, "GET", "/api/recipes?category=nope")[0] == 400
