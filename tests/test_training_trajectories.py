"""Tool-use trajectories: real tool results, valid calls, traceable and clean answers."""

from __future__ import annotations

import json
import unicodedata

import pytest

from vietquant.studio.textcheck import compliance_issues
from vietquant.training import trajectories
from vietquant.training._trajkit import untraced_numbers
from vietquant.training.records import TrainingDataError


@pytest.fixture(scope="module")
def trajs():
    n = len(trajectories.list_scenarios()) * 2
    return trajectories.generate_trajectories(n=n, seed=4)


def test_deterministic(trajs) -> None:
    again = trajectories.generate_trajectories(n=len(trajs), seed=4)
    assert [t.to_dict() for t in trajs] == [t.to_dict() for t in again]
    assert {t.lang for t in trajs} == {"vi", "en"}


def test_calls_are_valid_and_answered_once(trajs) -> None:
    for traj in trajs:
        schemas = {s["function"]["name"]: s["function"]["parameters"] for s in traj.tools}
        pending: dict[str, str] = {}
        for message in traj.messages:
            for call in message.get("tool_calls", []):
                name = call["function"]["name"]
                assert name in schemas
                args = json.loads(call["function"]["arguments"])
                assert set(schemas[name].get("required", [])) <= set(args)
                pending[call["id"]] = name
            if message["role"] == "tool":
                assert pending.pop(message["tool_call_id"]) == message["name"]
        assert not pending
        assert traj.messages[-1]["role"] == "assistant"


def test_answers_trace_to_tools_and_are_clean(trajs) -> None:
    for traj in trajs:
        final = traj.messages[-1]["content"]
        assert untraced_numbers(final, traj.lang, traj.meta["outputs"]) == []
        assert compliance_issues(final, traj.lang) == []
        text = json.dumps(traj.to_dict(), ensure_ascii=False)
        assert unicodedata.is_normalized("NFC", text)
        assert "/var/" not in text and "/tmp/" not in text and "created_at" not in text


def test_hnx_rules_answer_says_when_hnx_stops_taking_orders() -> None:
    # the HNX rules hold up to its last share session; the first refused day comes from the
    # dated rulebook, and the date in the answer is traced to the tool output like any number
    from datetime import date, timedelta

    from vietquant.markets import get_rulebook
    from vietquant.markets.rulebook import halt_on
    from vietquant.studio.facts import format_value

    book = get_rulebook("vn.hnx")
    first = date(2026, 12, 1)
    while halt_on(book, first) is None:
        first += timedelta(days=1)
    seen = 0
    for traj in trajectories.generate_trajectories(n=16, seed=0, scenarios=["vn_rules"]):
        if "vn.hnx" not in traj.messages[1]["content"]:
            continue
        seen += 1
        final = traj.messages[-1]["content"]
        assert format_value(first, "date", traj.lang) in final
        assert untraced_numbers(final, traj.lang, traj.meta["outputs"]) == []
    assert seen


def test_untraced_number_is_reported() -> None:
    assert untraced_numbers("Sharpe 1.23", "en", [{"sharpe": 0.5}]) == ["1.23"]
    assert untraced_numbers("Sharpe 0.50", "en", [{"sharpe": 0.5}]) == []


def test_sharegpt_roles_and_unknown_scenario(trajs) -> None:
    row = trajectories.to_sharegpt(trajs[2])
    roles = {turn["from"] for turn in row["conversations"]}
    assert roles <= {"human", "gpt", "function_call", "observation"}
    assert "function_call" in roles
    with pytest.raises(TrainingDataError, match="unknown scenario"):
        trajectories.generate_trajectories(n=1, seed=0, scenarios=["nope"])
