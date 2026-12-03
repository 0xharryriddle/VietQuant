"""``card`` and ``ask`` commands, ``--card`` flags and reproduction of a card from its command."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

from vietquant.card import CardError, ResearchCard, load_card, verify_card
from vietquant.cli.ask import add_ask_parsers, run_ask_command
from vietquant.cli.card import add_card_parser, card_text, reproduce_card, run_card_command
from vietquant.cli.main import main


def cli(*argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="vietquant")
    commands = parser.add_subparsers(dest="command", required=True)
    add_ask_parsers(commands)
    add_card_parser(commands)
    args = parser.parse_args(argv)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = (run_card_command if args.command == "card" else run_ask_command)(args)
    return code, out.getvalue(), err.getvalue()


def quiet_main(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()):
        return main(list(argv))


@pytest.fixture(scope="module")
def jan_card(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("cards") / "jan.json"
    code, _, _ = cli("ask", "Is there a January effect?", "--card", str(path))
    assert code == 0
    return path


def test_ask_card_verifies_shows_renders_and_reproduces(jan_card: Path, tmp_path: Path):
    assert cli("card", "verify", str(jan_card))[0] == 0
    code, text, _ = cli("card", "show", str(jan_card))
    assert code == 0 and "Verdict: Not supported" in text and "hashes OK" in text
    for fmt, marker in (
        ("md", "<!-- vietquant-card"),
        ("html", "<!doctype html"),
        ("json", '"schema"'),
    ):
        out = tmp_path / f"card.{fmt}"
        assert cli("card", "render", str(jan_card), "--format", fmt, "--out", str(out))[0] == 0
        assert marker.lower() in out.read_text(encoding="utf-8").lower()
        assert verify_card(load_card(out)) == []
    code, out, _ = cli("card", "reproduce", str(jan_card))
    result = json.loads(out)
    assert code == 0 and result["ok"] and result["result_sha256"] == result["expected"]


def test_reproduce_fails_for_a_tampered_card(jan_card: Path, tmp_path: Path):
    data = json.loads(jan_card.read_text(encoding="utf-8"))
    data["claim"] = data["claim"].replace("not supported", "supported")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    code, out, _ = cli("card", "reproduce", str(bad))
    result = json.loads(out)
    assert code == 1 and not result["ok"] and result["result_sha256"] == ""
    assert any("result_sha256" in p for p in result["problems"])
    code, out, _ = cli("card", "verify", str(jan_card), str(bad))
    assert code == 1 and "FAIL" in out and "ok" in out


def test_a_rerun_that_differs_is_reported_not_trusted(jan_card: Path):
    card = load_card(jan_card)
    other_seed = card.provenance["command"].replace("--seed 7", "--seed 8")
    forged = replace(card, provenance={**card.provenance, "command": other_seed}).sealed()
    # sealing recomputes the result hash from the same content, so verify passes ...
    assert verify_card(forged) == []
    # ... but the command now reproduces a different result, and reproduce says so
    result = reproduce_card(forged)
    assert result["ok"] is False and result["result_sha256"] != result["expected"]
    assert result["problems"] == ["the rerun gives a different result_sha256"]


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("rm -rf /", "must start with `vietquant`"),
        ("vietquant serve --port 1", "cannot be reproduced"),
        ("vietquant ask 'x'; rm -rf /", "command in provenance"),
        ("vietquant ask 'x' --unknown 1", "command in provenance"),
        ("vietquant ask 'unterminated", "command in provenance"),
        ("vietquant fund run", "command in provenance"),
        ("", "no provenance.command"),
    ],
)
def test_reproduce_only_runs_allowed_commands_and_never_a_shell(jan_card: Path, command, message):
    card = load_card(jan_card)
    prov = {k: v for k, v in card.provenance.items() if k != "command"}
    if command:
        prov["command"] = command
    forged = replace(card, provenance=prov).sealed()
    with pytest.raises(CardError, match=message):
        reproduce_card(forged)


def test_card_commands_report_unusable_input_with_exit_status_2(tmp_path: Path):
    missing = tmp_path / "missing.json"
    code, _, err = cli("card", "show", str(missing))
    assert code == 2 and err.startswith("vietquant: error:")
    junk = tmp_path / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    code, _, err = cli("card", "verify", str(junk))
    assert code == 2 and "invalid JSON" in err


def test_ask_command_errors_and_plan_output():
    code, out, _ = cli("ask", "Does the 20/50 SMA crossover survive 25 bps of costs?", "--plan")
    plan = json.loads(out)
    assert code == 0 and plan["intent"] == "cost" and plan["budget"] == 2
    code, _, err = cli("ask", "blah blah")
    assert code == 2 and err.startswith("vietquant: error:") and "Closest questions" in err
    code, _, err = cli("ask", "Is there a January effect?", "--csv", "x.csv")
    assert code == 2 and "disabled" in err
    code, out, _ = cli("ask", "Should I buy VNM now?", "--json")
    assert code == 0 and json.loads(out)["verdict"] == "refused"


def test_recipes_commands(tmp_path: Path):
    code, out, _ = cli("recipes", "list", "--category", "vietnam", "--lang", "vi")
    assert code == 0 and "kịch trần" in out and "january-effect" not in out
    code, out, _ = cli("recipes", "list", "--json")
    assert len(json.loads(out)) >= 50
    code, out, _ = cli("recipes", "show", "vn-limit-up-continuation")
    assert code == 0 and "hypothesis:" in out and "rule:" in out
    target = tmp_path / "r.html"
    code, out, _ = cli("recipes", "run", "monday-effect", "--lang", "vi", "--card", str(target))
    assert code == 0 and "Kết luận" in out
    assert load_card(target).lang == "vi"
    assert cli("recipes", "run", "no-such-recipe")[0] == 2


def test_recipe_card_with_data_overrides_reproduces(tmp_path: Path):
    path = tmp_path / "sma.json"
    assert (
        cli("recipes", "run", "sma-20-50", "--seed", "11", "--days", "504", "--card", str(path))[0]
        == 0
    )
    card = load_card(path)
    assert (
        card.provenance["command"]
        == "vietquant recipes run sma-20-50 --lang en --seed 11 --days 504"
    )
    assert reproduce_card(card)["ok"] is True


def test_quickstart_writes_three_verifying_files_in_vietnamese_by_default(tmp_path: Path):
    code, out, _ = cli("quickstart", "--out", str(tmp_path / "q"))
    assert code == 0 and "Bước tiếp theo" in out
    for ext in ("html", "json", "md"):
        card = load_card(tmp_path / "q" / f"card.{ext}")
        assert verify_card(card) == [] and card.lang == "vi"
    assert reproduce_card(load_card(tmp_path / "q" / "card.json"))["ok"]
    code, out, _ = cli("quickstart", "--lang", "en", "--out", str(tmp_path / "e"))
    assert "Next steps:" in out


def test_research_auto_command_writes_cards(tmp_path: Path):
    question = "Does the 20/50 SMA crossover work?"
    code, out, _ = cli(
        "research-auto", question, "--out", str(tmp_path / "a"),
        "--max-hypotheses", "3", "--min-trials", "50",
    )  # fmt: skip
    assert code == 0 and "stopped: completed" in out
    assert verify_card(load_card(tmp_path / "a" / "summary.json")) == []
    code, _, err = cli("research-auto", "What is the settlement cycle on HOSE?", "--out",
                       str(tmp_path / "b"))  # fmt: skip
    assert code == 2 and "single answer" in err


# ------------------------------------------------------------------------- --card flags


def test_lab_backtest_card_carries_the_config_and_equity_series(tmp_path: Path):
    config = {
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 3}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    }
    path = tmp_path / "bt.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "bt.card.json"
    assert quiet_main("lab", "backtest", str(path), "--card", str(out)) == 0
    card = load_card(out)
    assert verify_card(card) == [] and card.kind == "backtest" and card.verdict == "descriptive"
    cfg = card.provenance["config"]
    assert cfg["data"] == config["data"] and cfg["strategy"] == config["strategy"]
    assert "account" in cfg and "costs" in cfg
    assert card.provenance["data"]["fingerprint"]
    roles = {a["role"] for a in card.artifacts}
    assert {"equity", "benchmark"} <= roles
    points = card.artifacts[0]["points"]
    assert points[0] == ["2019-01-01", 100.0] and len(points) <= 260
    assert [m.key for m in card.headline] == [
        "total_return",
        "sharpe",
        "max_drawdown",
        "volatility",
    ]
    assert reproduce_card(card)["ok"] is True
    vi = tmp_path / "vi.json"
    assert quiet_main("lab", "backtest", str(path), "--card", str(vi), "--lang", "vi") == 0
    assert load_card(vi).lang == "vi" and "Mô phỏng" in load_card(vi).claim


def test_fund_demo_card_reproduces(tmp_path: Path):
    out = tmp_path / "fund.json"
    assert quiet_main("fund", "demo", "--card", str(out)) == 0
    card = load_card(out)
    assert verify_card(card) == [] and card.kind == "fund"
    assert "simulated fund" in card.claim and card.evidence["trials"]["n"] == 4
    assert card.artifacts and card.artifacts[0]["kind"] == "series"
    assert card.provenance["command"] == "vietquant fund demo"
    assert reproduce_card(card)["ok"] is True
    seeded = tmp_path / "seeded.json"
    assert quiet_main("fund", "demo", "--seed", "3", "--card", str(seeded)) == 0
    assert load_card(seeded).result_sha256 != card.result_sha256


def test_video_and_training_cards(tmp_path: Path):
    brief = tmp_path / "brief.json"
    assert quiet_main("video", "example", "--out", str(brief)) == 0
    video = tmp_path / "video.json"
    assert (
        quiet_main(
            "video", "export", str(brief), "--out", str(tmp_path / "v"), "--card", str(video)
        )
        == 0
    )
    card = load_card(video)
    assert verify_card(card) == [] and card.kind == "video" and card.lang == "vi"
    assert next(m for m in card.metrics if m.key == "scenes").value >= 1
    assert card.provenance["data"]["fingerprint"] == card.provenance["config_hash"]
    recipe = tmp_path / "recipe.json"
    assert quiet_main("training", "recipe", "--out", str(recipe)) == 0
    training = tmp_path / "training.json"
    code = quiet_main(
        "training", "build", str(recipe), "--out", str(tmp_path / "t"), "--card", str(training)
    )
    assert code == 0
    card = load_card(training)
    assert verify_card(card) == [] and card.kind == "training"
    assert next(m for m in card.metrics if m.key == "records").value > 100


def test_card_text_marks_a_broken_card():
    card = ResearchCard(kind="ask", title="t", question="q", claim="c", verdict="descriptive")
    assert "HASH PROBLEM" in card_text(card)
    assert "hashes OK" in card_text(card.sealed())
