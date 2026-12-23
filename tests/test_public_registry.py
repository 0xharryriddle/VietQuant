"""The sealed cards and results the website publishes must verify on every change."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.cli.main import main

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "public" / "registry"
EVALBENCH = ROOT / "public" / "evalbench"
needs_data = pytest.mark.skipif(not REGISTRY.is_dir(), reason="public/ is not shipped in the sdist")


@needs_data
def test_every_public_registry_card_verifies() -> None:
    from vietquant.registry.store import list_cards, verify_registry

    assert verify_registry(REGISTRY) == []
    assert len(list_cards(REGISTRY)) > 100


@needs_data
def test_the_published_index_keeps_its_sealed_policy_and_the_preview_names_its_overclaims() -> None:
    from vietquant.card.badge import LEGACY_POLICY
    from vietquant.registry.store import badge_policy, preview_badge_policy

    index = json.loads((REGISTRY / "index.json").read_text(encoding="utf-8"))
    assert "badge_policy" not in index and badge_policy(REGISTRY) == LEGACY_POLICY
    changes = {row["id"]: row for row in preview_badge_policy(REGISTRY)}
    assert all(row["before"] == ["verified"] and row["after"] == [] for row in changes.values())
    unmet = {card_id: [r.split(":")[0] for r in row["reasons"]] for card_id, row in changes.items()}
    # the two benchmark cards record `evalbench run`, which `card reproduce` cannot rerun
    bench = {e["id"] for e in index["cards"] if e["kind"] == "bench"}
    assert len(bench) == 2 and all(unmet[i] == ["replay_command"] for i in bench)
    # every other change is a card that counted more trials than its recorded budget
    for card_id in set(changes) - bench:
        assert unmet[card_id] == ["evidence_consistent"]
        trials = json.loads((REGISTRY / "cards" / f"{card_id}.json").read_text("utf-8"))[
            "evidence"
        ]["trials"]
        assert trials["n"] > trials["budget"]


@needs_data
def test_no_published_claim_contradicts_its_own_figures() -> None:
    from vietquant.card import load_card
    from vietquant.card.claims import check_claim

    statuses = {
        path.stem: check_claim(load_card(path)).status
        for path in sorted((REGISTRY / "cards").glob("*.json"))
    }
    assert "contradicted" not in statuses.values()
    assert statuses["bench-9121e108ec36"] == "unchecked"  # free text stays unchecked


@needs_data
def test_registry_verify_command_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["registry", "verify", "--registry", str(REGISTRY)]) == 0
    assert "card(s) verified" in capsys.readouterr().out


@needs_data
def test_a_changed_card_fails_verification(tmp_path: Path) -> None:
    import shutil

    from vietquant.registry.store import verify_registry

    copy = tmp_path / "registry"
    shutil.copytree(REGISTRY, copy)
    card = sorted((copy / "cards").glob("*.json"))[0]
    data = json.loads(card.read_text(encoding="utf-8"))
    data["title"] = f"{data.get('title', '')} (edited)"
    card.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    assert verify_registry(copy)


@needs_data
def test_public_evalbench_results_build_a_leaderboard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = sorted(EVALBENCH.glob("*.json"))
    assert len(results) >= 3
    out = tmp_path / "leaderboard.json"
    assert main(["evalbench", "leaderboard", *map(str, results), "--json", str(out)]) == 0
    board = json.loads(out.read_text(encoding="utf-8"))
    assert board
    capsys.readouterr()
