"""``vietquant registry …``: the command line over the store, in-process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from registry_support import make_card

from vietquant.cli.registry import add_registry_parser, run_registry_command


def run(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    commands = parser.add_subparsers(dest="command", required=True)
    add_registry_parser(commands)
    return run_registry_command(parser.parse_args(["registry", *argv]))


@pytest.fixture
def reg(tmp_path: Path) -> Path:
    return tmp_path / "registry"


@pytest.fixture
def card_file(tmp_path: Path) -> Path:
    return make_card(seed=7).write(tmp_path / "card.json")


def test_add_verify_list_round_trip(reg, card_file, capsys):
    assert (
        run("add", str(card_file), "--registry", str(reg), "--by", "alice", "--at", "2026-12-01")
        == 0
    )
    assert "added backtest-" in capsys.readouterr().out
    assert run("verify", "--registry", str(reg)) == 0
    assert "1 card(s) verified" in capsys.readouterr().out
    assert run("list", "--registry", str(reg)) == 0
    assert "badges=verified" in capsys.readouterr().out
    assert run("list", "--registry", str(reg), "--json", "--kind", "backtest") == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["kind"] for r in rows] == ["backtest"]
    assert run("list", "--registry", str(reg), "--badge", "reproduced") == 0
    assert "no cards match" in capsys.readouterr().out


def test_refusals_exit_2_with_a_message_and_write_nothing(reg, tmp_path, capsys):
    advice = make_card(claim="Buy now: Sharpe 0.9.").write(tmp_path / "advice.json")
    assert run("add", str(advice), "--registry", str(reg)) == 2
    assert "vietquant: error:" in capsys.readouterr().err
    raw = json.loads(make_card().to_json())
    raw["claim"] = "Edited."
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")
    assert run("add", str(bad), "--registry", str(reg)) == 2
    assert "refused" in capsys.readouterr().err
    assert run("add", str(tmp_path / "missing.json"), "--registry", str(reg)) == 2
    assert not reg.exists()


def test_verify_exits_1_and_names_the_problem_when_a_card_was_edited(reg, card_file, capsys):
    run("add", str(card_file), "--registry", str(reg))
    capsys.readouterr()
    victim = next((reg / "cards").glob("*.json"))
    victim.write_text(victim.read_text(encoding="utf-8").replace("Sharpe", "Sharpe!"), "utf-8")
    assert run("verify", "--registry", str(reg)) == 1
    err = capsys.readouterr().err
    assert "problem:" in err and "problem(s)" in err


def test_site_command_writes_the_site(reg, card_file, tmp_path, capsys):
    run("add", str(card_file), "--registry", str(reg))
    out = tmp_path / "site"
    assert run("site", "--registry", str(reg), "--out", str(out), "--lang", "vi") == 0
    assert (out / "index.html").is_file() and "Kho nghiên cứu" in (out / "index.html").read_text(
        "utf-8"
    )
    assert "wrote" in capsys.readouterr().out
    assert run("site", "--registry", str(tmp_path / "none"), "--out", str(out)) == 2


def test_reproduce_records_a_match_through_the_card_rerun(reg, tmp_path, monkeypatch, capsys):
    import vietquant.cli.card as card_cli
    from vietquant.recipes import run_recipe

    target = run_recipe("monday-effect", lang="en", seed=7).card
    run("add", str(target.write(tmp_path / "r.json")), "--registry", str(reg), "--by", "alice")
    capsys.readouterr()
    assert run("reproduce", "--registry", str(reg), "--by", "bob", "--at", "2026-12-02") == 0
    assert "match via vietquant card reproduce" in capsys.readouterr().out
    lines = (reg / "reproductions.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["by"] == "bob"
    assert run("list", "--registry", str(reg), "--badge", "reproduced") == 0
    assert target.id in capsys.readouterr().out
    # a rerun that disagrees exits 1
    monkeypatch.setattr(
        card_cli, "reproduce_card", lambda card: {"result_sha256": "0" * 64, "problems": []}
    )
    assert (
        run("reproduce", target.id, "--registry", str(reg), "--by", "carol", "--at", "2026-12-03")
        == 1
    )
    assert "MISMATCH" in capsys.readouterr().out


def test_reproduce_reports_not_reproducible_here_and_records_nothing(reg, tmp_path, capsys):
    card = make_card(provenance={"command": "python custom.py"}).write(tmp_path / "c.json")
    run("add", str(card), "--registry", str(reg))
    capsys.readouterr()
    cid = next((reg / "cards").glob("*.json")).stem
    assert run("reproduce", cid, "--registry", str(reg), "--by", "bob", "--at", "2026-12-02") == 1
    assert "not reproducible here" in capsys.readouterr().out
    assert not (reg / "reproductions.jsonl").exists()


def test_policy_previews_then_applies_the_current_badge_policy(reg, tmp_path, capsys):
    from vietquant.card.badge import LEGACY_POLICY
    from vietquant.registry import apply_badge_policy

    bench = make_card(provenance={"command": "vietquant evalbench run openai --model m"})
    run("add", str(bench.write(tmp_path / "b.json")), "--registry", str(reg), "--by", "alice")
    apply_badge_policy(reg, LEGACY_POLICY)
    capsys.readouterr()
    assert run("verify", "--registry", str(reg)) == 0
    assert "(badges stored under vietquant.badges/1)" in capsys.readouterr().out
    index = (reg / "index.json").read_bytes()
    assert run("policy", "--registry", str(reg)) == 0
    out = capsys.readouterr().out
    assert f"{bench.id}: verified -> -" in out and "replay_command:" in out
    assert "nothing written" in out and (reg / "index.json").read_bytes() == index
    assert run("policy", "--registry", str(reg), "--apply", "--json") == 0
    assert json.loads(capsys.readouterr().out)[0]["after"] == []
    assert run("verify", "--registry", str(reg)) == 0
    assert "(badges stored under vietquant.badges/2)" in capsys.readouterr().out


def test_reproduce_needs_who_and_when_and_a_verified_registry(reg, card_file, capsys):
    run("add", str(card_file), "--registry", str(reg))
    with pytest.raises(SystemExit):
        run("reproduce", "--registry", str(reg), "--by", "bob")
    capsys.readouterr()
    assert run("reproduce", "--registry", str(reg), "--by", "bob", "--at", "tomorrow") == 2
    victim = next((reg / "cards").glob("*.json"))
    victim.write_text("{}", encoding="utf-8")
    assert run("reproduce", "--registry", str(reg), "--by", "bob", "--at", "2026-12-02") == 2
    assert "does not verify" in capsys.readouterr().err
