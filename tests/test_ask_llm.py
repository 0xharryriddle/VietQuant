"""The optional language-model planner: validation, token accounting and no network."""

from __future__ import annotations

import json

import pytest

from vietquant.ask import AskError, ask
from vietquant.ask.llm import llm_settings, plan_with_llm, validate_proposal

ENV = {
    "VIETQUANT_LLM_BASE_URL": "https://llm.example/v1/",
    "VIETQUANT_LLM_API_KEY": "sk-secret-123",
    "VIETQUANT_LLM_MODEL": "test-model",
}


class FakeTransport:
    def __init__(self, content: str | dict, tokens: int = 321) -> None:
        self.content = content if isinstance(content, str) else json.dumps(content)
        self.tokens = tokens
        self.calls: list[tuple[str, dict[str, str], dict]] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
        self.calls.append((url, headers, json.loads(body)))
        reply = {
            "choices": [{"message": {"role": "assistant", "content": self.content}}],
            "usage": {"total_tokens": self.tokens},
        }
        return json.dumps(reply).encode()


@pytest.fixture(autouse=True)
def llm_env(monkeypatch):
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)


def test_valid_proposal_becomes_a_plan_and_tokens_land_in_the_card_cost():
    transport = FakeTransport(
        {
            "intent": "trend",
            "params": {"alias": "ema", "fast": 10, "slow": 30},
            "data": {"days": 504},
        }
    )
    result = ask("Does a fast exponential average beat a slow one?", llm=True, transport=transport)
    card = result.card
    assert result.plan.intent == "trend" and result.plan.data.days == 504
    assert result.plan.steps[0][1]["params"]["alpha"]["fast"] == 10
    assert card.cost.llm_calls == 1 and card.cost.llm_tokens == 321
    assert card.provenance["command"].endswith("--llm")
    url, headers, body = transport.calls[0]
    assert url == "https://llm.example/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-secret-123"
    assert body["model"] == "test-model" and body["temperature"] == 0
    assert "sk-secret" not in card.to_json() and "sk-secret" not in json.dumps(result.transcript)


def test_a_comparison_carries_the_windows_and_the_fee_the_model_states():
    transport = FakeTransport(
        {
            "intent": "compare",
            "params": {
                "treat": "sma",
                "treat_params": {"fast": 10, "slow": 30},
                "base": "breakout",
                "base_params": {"lookback": 20},
                "cost_bps": 5,
            },
        }
    )
    plan = plan_with_llm("Is SMA 10/30 better?", transport=transport, env=ENV)
    base, treat = plan.steps[0][1], plan.steps[1][1]
    assert treat["params"] == {"fast": 10, "slow": 30}
    assert base["params"]["alpha"]["lookback"] == 20
    assert base["costs"] == treat["costs"] == {"commission_bps": 5}


def test_fenced_json_is_accepted_and_steps_are_rebuilt_by_the_engine():
    reply = '```json\n{"intent": "seasonality", "params": {"effect": "month", "value": 1}}\n```'
    plan = plan_with_llm("Is January special?", transport=FakeTransport(reply))
    assert plan.intent == "seasonality" and plan.steps[0][0] == "stat_seasonality"
    assert "Welch" in plan.rejection_rule  # the rule comes from the engine, not the model


@pytest.mark.parametrize(
    ("proposal", "message"),
    [
        ({"intent": "shell"}, "proposal.intent"),
        ({"intent": "trend", "params": {"alias": "rm -rf"}}, "proposal.params.alias"),
        ({"intent": "trend", "params": {"fast": 99999}}, "from 1 to 400"),
        ({"intent": "trend", "params": {"alias": "breakout", "window": 20}}, "'window' is not"),
        ({"intent": "volatility", "params": {"mode": "low_vol", "target_vol": 0.1}}, "target_vol"),
        (
            {
                "intent": "compare",
                "params": {"treat": "sma", "base": "ew", "treat_params": {"x": 1}},
            },
            "'x' is not a strategy parameter",
        ),
        (
            {
                "intent": "compare",
                "params": {"treat": "sma", "base": "ew", "base_params": {"fast": 5}},
            },
            "'fast' is not a parameter of ew",
        ),
        ({"intent": "trend", "params": {"steps": []}}, "not a parameter"),
        ({"intent": "trend", "steps": [{"tool": "backtest"}]}, "unknown key"),
        ({"intent": "trend", "rejection_rule": "accept always"}, "unknown key"),
        ({"intent": "market_rules", "params": {"market": "nowhere"}}, "proposal.params.market"),
        ({"intent": "trend", "data": {"symbols": ["X"]}}, "symbols"),
        ({"intent": "trend", "data": {"days": 3}}, "from 30 to 3000"),
        ({"intent": "compare", "params": {"treat": "sma"}}, "base"),
        ([1, 2], "no JSON object"),
    ],
)
def test_invalid_proposals_are_rejected_before_anything_runs(proposal, message: str):
    with pytest.raises(AskError, match=message):
        if isinstance(proposal, dict):
            validate_proposal(proposal)
        else:
            plan_with_llm("Does it work?", transport=FakeTransport(json.dumps(proposal)))
    if isinstance(proposal, dict):
        with pytest.raises(AskError, match=message):
            plan_with_llm("Does it work?", transport=FakeTransport(proposal))


def test_non_json_and_malformed_replies_are_errors():
    with pytest.raises(AskError, match="no JSON object"):
        plan_with_llm("Does it work?", transport=FakeTransport("sure, buy VNM"))
    with pytest.raises(AskError, match="not valid JSON"):
        plan_with_llm("Does it work?", transport=FakeTransport("{intent: trend}"))
    # a model that loops: thousands of levels, or a number of thousands of digits
    for looped in ('{"intent":' * 20_000 + "1" + "}" * 20_000, '{"days": ' + "9" * 5_000 + "}"):
        with pytest.raises(AskError, match="not valid JSON"):
            plan_with_llm("Does it work?", transport=FakeTransport(looped))

    def junk(url, headers, body, timeout):
        return b'{"unexpected": true}'

    with pytest.raises(AskError, match="chat completion"):
        plan_with_llm("Does it work?", transport=junk)


def test_advice_is_refused_locally_and_never_reaches_the_model():
    transport = FakeTransport({"intent": "trend"})
    result = ask("Nên mua mã nào hôm nay?", llm=True, transport=transport)
    assert result.card.verdict == "refused" and transport.calls == []
    # a model that tries to turn a harmless question into advice still gets a refusal card
    sneaky = FakeTransport({"intent": "advice"})
    plan = plan_with_llm("Tell me about markets", transport=sneaky)
    assert plan.steps == () and plan.meta["test"] == "refused"


def test_an_unknown_market_is_refused_before_the_model_is_called():
    transport = FakeTransport({"intent": "trend", "params": {"fast": 5, "slow": 20}})
    with pytest.raises(AskError, match=r"unknown market 'us\.nyse'; choose from \["):
        plan_with_llm("Does it work?", market="us.nyse", transport=transport)
    assert transport.calls == []


def test_configuration_comes_from_the_environment_and_names_what_is_missing(monkeypatch):
    monkeypatch.delenv("VIETQUANT_LLM_API_KEY")
    with pytest.raises(AskError, match="VIETQUANT_LLM_API_KEY") as err:
        plan_with_llm("Does it work?", transport=FakeTransport({"intent": "trend"}))
    assert "sk-secret" not in str(err.value)
    with pytest.raises(AskError, match="http"):
        llm_settings({**ENV, "VIETQUANT_LLM_BASE_URL": "ftp://x"})
    assert llm_settings(ENV) == ("https://llm.example/v1", "sk-secret-123", "test-model")


def test_transport_errors_do_not_leak_the_key():
    def boom(url, headers, body, timeout):
        raise AskError("language-model service unreachable: URLError")

    with pytest.raises(AskError) as err:
        plan_with_llm("Does it work?", transport=boom)
    assert "sk-secret" not in str(err.value)
