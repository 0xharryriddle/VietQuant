"""Data packs as ask data: verified loading, pack hash in provenance, reproduce, containment."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from vietquant.ask import AskError, ask, plan_command, plan_question
from vietquant.ask.auto import research_auto
from vietquant.card import verify_card
from vietquant.cli.card import reproduce_card
from vietquant.data.bars import synthetic_universe
from vietquant.data.pack import build_pack, pack_sha256, write_pack
from vietquant.recipes import run_recipe

Q = "Does the 12/40 SMA crossover work?"


@pytest.fixture
def pack_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "mypack"
    folder.mkdir()
    _, bars = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=400, seed=5
    )
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    for b in bars:
        stamp = datetime.fromtimestamp(b.ts_ns / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines.append(f"{b.symbol},{stamp},{b.open},{b.high},{b.low},{b.close},{b.volume}")
    csv = folder / "bars.csv"
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pack = build_pack("demo", [csv], root=folder, licence="Synthetic", redistribution="allowed")
    write_pack(pack, folder)
    return folder


def test_plan_has_pack_data_and_command_carries_the_flag(pack_dir: Path):
    plan = plan_question(Q, pack=str(pack_dir))
    assert plan.data.kind == "pack" and plan.data.path == str(pack_dir)
    assert plan_command(plan).endswith(f"--pack {pack_dir}")
    with pytest.raises(AskError, match="either a CSV or a data pack"):
        plan_question(Q, pack=str(pack_dir), csv="x.csv")


def test_card_records_the_pack_hash_and_reproduces(pack_dir: Path, tmp_path: Path, monkeypatch):
    card = ask(Q, pack=str(pack_dir), roots=[tmp_path]).card
    assert verify_card(card) == []
    expected = pack_sha256(pack_dir)
    assert card.provenance["pack"] == expected and card.provenance["pack_name"] == "demo"
    assert "data pack" in card.claim and "data pack" in card.limits[0]
    assert card.provenance["data"]["source"] == "pack:demo"
    assert card.provenance["config"]["data"]["pack"]["sha256"] == expected
    monkeypatch.chdir(tmp_path)
    assert reproduce_card(card)["ok"] is True


def test_changing_a_pack_file_stops_the_run_and_changes_nothing_silently(
    pack_dir: Path, tmp_path: Path
):
    csv = pack_dir / "bars.csv"
    csv.write_text(csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(AskError, match="pack does not verify"):
        ask(Q, pack=str(pack_dir), roots=[tmp_path])


def test_pack_must_sit_under_an_allowed_root(pack_dir: Path, tmp_path: Path):
    with pytest.raises(AskError, match="not available here"):
        ask(Q, pack=str(pack_dir))
    with pytest.raises(AskError, match="not available here"):
        ask(Q, pack=str(pack_dir), roots=[tmp_path / "elsewhere"])
    (tmp_path / "elsewhere").mkdir()
    with pytest.raises(AskError, match="not available here"):
        ask(Q, pack=str(pack_dir), roots=[tmp_path / "elsewhere"])


def test_recipe_and_research_auto_accept_a_pack(pack_dir: Path, tmp_path: Path):
    result = run_recipe("sma-20-50", data={"pack": str(pack_dir)}, roots=[tmp_path])
    card = result.card
    assert card.provenance["pack"] == pack_sha256(pack_dir)
    assert card.provenance["command"].endswith(f"--pack {pack_dir}")
    auto = research_auto(Q, pack=str(pack_dir), roots=[tmp_path], max_hypotheses=3, min_trials=50)
    assert auto.summary.provenance["dataset"] and "--pack" in auto.summary.provenance["command"]
    assert all(c.provenance["pack"] == pack_sha256(pack_dir) for c in auto.cards)
