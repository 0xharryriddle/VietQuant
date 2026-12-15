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
