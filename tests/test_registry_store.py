"""Registry store: admission, verification, tampering, determinism and reproduction records."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from registry_support import make_card

from vietquant.card import load_card
from vietquant.card.badge import LEGACY_POLICY, POLICY
from vietquant.registry import (
    NotReproducible,
    RegistryError,
    add_card,
    apply_badge_policy,
    badge_policy,
    card_badges,
    card_report,
    list_cards,
    load_registry_card,
    preview_badge_policy,
    read_reproductions,
    record_reproduction,
    reproduce_card,
    verify_registry,
)


@pytest.fixture
def reg(tmp_path: Path) -> Path:
    return tmp_path / "registry"


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_add_writes_card_and_sorted_index(reg):
    cards = [make_card(seed=s) for s in (9, 3, 7)]
    for card in cards:
        add_card(reg, card, by="alice", at="2026-12-01")
    assert (reg / "cards" / f"{cards[0].id}.json").is_file()
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    ids = [e["id"] for e in index["cards"]]
    assert ids == sorted(c.id for c in cards)
    entry = index["cards"][0]
    assert entry["added_by"] == "alice" and entry["added_at"] == "2026-12-01"
    assert entry["badges"] == ["verified"] and entry["reproductions"] == {"match": 0, "mismatch": 0}
    assert verify_registry(reg) == []
    assert load_registry_card(reg, cards[1].id) == cards[1]


def test_add_reads_card_files_in_every_written_format(reg, tmp_path):
    card = make_card()
    for name in ("c.json", "c.md", "c.html"):
        card.write(tmp_path / name)
        assert add_card(reg, tmp_path / name)["id"] == card.id
    assert [e["id"] for e in list_cards(reg)] == [card.id]


def test_index_is_deterministic_and_independent_of_insertion_order(tmp_path):
    cards = [make_card(seed=s) for s in (3, 7, 9)]
    a, b = tmp_path / "a", tmp_path / "b"
    for card in cards:
        add_card(a, card, by="x", at="2026-01-01")
    for card in reversed(cards):
        add_card(b, card, by="x", at="2026-01-01")
    assert snapshot(a) == snapshot(b)


def test_adding_the_same_card_twice_changes_nothing(reg):
    card = make_card()
    first = add_card(reg, card, by="alice", at="2026-12-01")
    before = snapshot(reg)
    assert add_card(reg, card, by="mallory", at="2027-01-01") == first
    assert snapshot(reg) == before


def test_an_id_is_never_overwritten_by_a_different_card(reg):
    card = make_card()
    add_card(reg, card)
    other = replace(card, limits=("Different limits.",), card_sha256="").sealed()
    assert other.id == card.id and other.card_sha256 != card.card_sha256
    with pytest.raises(RegistryError, match="never overwritten"):
        add_card(reg, other)


def test_unsealed_and_tampered_cards_are_refused(reg, tmp_path):
    card = make_card()
    with pytest.raises(RegistryError, match="not sealed"):
        add_card(reg, replace(card, card_sha256=""))
    tampered = tmp_path / "t.json"
    raw = json.loads(card.to_json())
    raw["claim"] = "Sharpe 9.99 over 1,260 bars."
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RegistryError, match="result_sha256"):
        add_card(reg, tampered)
    raw = json.loads(card.to_json())
    raw["limits"] = ["Edited after sealing."]
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RegistryError, match="card_sha256"):
        add_card(reg, tampered)
    assert not (reg / "cards").exists()


@pytest.mark.parametrize(
    "over",
    [
        {"claim": "Buy now: Sharpe 0.9 over 1,260 bars."},
        {"limits": ("Guaranteed profit.",)},
        {"title": "Strong buy signal"},
        {"lang": "vi", "claim": "Mua ngay, Sharpe 0,9.", "limits": ("Dữ liệu tổng hợp.",)},
    ],
)
def test_advisory_wording_is_refused(reg, over):
    with pytest.raises(RegistryError, match="advisory wording"):
        add_card(reg, make_card(**over))
    assert not (reg / "index.json").exists()


def test_invalid_who_and_when_are_refused(reg):
    with pytest.raises(RegistryError, match="by"):
        add_card(reg, make_card(), by="x" * 81)
    with pytest.raises(RegistryError, match="at"):
        add_card(reg, make_card(), at="yesterday")


def test_a_rendered_card_whose_visible_text_contradicts_its_json_is_refused(reg, tmp_path):
    card = make_card()
    page = card.write(tmp_path / "c.md")
    page.write_text(
        page.read_text(encoding="utf-8").replace(f"**{card.claim}**", "**Sharpe 2.00.**"),
        encoding="utf-8",
    )
    with pytest.raises(RegistryError, match="visible claim differs"):
        add_card(reg, page)
    assert not (reg / "cards").exists()


def test_missing_or_malformed_card_files_are_registry_errors(reg, tmp_path):
    with pytest.raises(RegistryError, match="cannot read"):
        add_card(reg, tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(RegistryError, match="invalid JSON"):
        add_card(reg, bad)


# --------------------------------------------------------------------------------- verify


def filled(reg: Path) -> list:
    cards = [make_card(seed=s) for s in (3, 7)]
    for card in cards:
        add_card(reg, card, by="alice", at="2026-12-01")
    return cards


def edit_card_file(reg: Path, card, mutate) -> None:
    path = reg / "cards" / f"{card.id}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    mutate(raw)
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_verify_detects_an_edited_claim(reg):
    cards = filled(reg)
    edit_card_file(reg, cards[0], lambda raw: raw.update(claim="Sharpe 5.00 over 1,260 bars."))
    problems = verify_registry(reg)
    assert any("result_sha256" in p for p in problems)
    assert any("file_sha256" in p for p in problems)


def test_verify_detects_an_edit_that_card_hashes_do_not_cover(reg):
    cards = filled(reg)
    edit_card_file(reg, cards[0], lambda raw: raw["cost"].update(wall_s=0.0))
    problems = verify_registry(reg)
    assert problems and all("file_sha256" in p or "canonical" in p for p in problems)


def test_verify_detects_a_swapped_card_file(reg):
    a, b = filled(reg)
    (reg / "cards" / f"{a.id}.json").write_text(b.to_json(), encoding="utf-8")
    assert any(f"holds card {b.id}" in p for p in verify_registry(reg))


def test_verify_detects_missing_stray_and_unsorted_entries(reg):
    a, b = filled(reg)
    (reg / "cards" / f"{a.id}.json").unlink()
    (reg / "cards" / "stray.json").write_text("{}", encoding="utf-8")
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    index["cards"].reverse()
    (reg / "index.json").write_text(json.dumps(index), encoding="utf-8")
    problems = " | ".join(verify_registry(reg))
    assert (
        "missing" in problems and "stray.json: not listed" in problems and "not sorted" in problems
    )


def test_verify_detects_an_index_that_lies_about_a_badge(reg):
    a, _ = filled(reg)
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    index["cards"][0]["badges"] = ["verified", "reproduced", "lockbox"]
    (reg / "index.json").write_text(json.dumps(index), encoding="utf-8")
    assert any("badges" in p for p in verify_registry(reg))


def test_verify_reports_a_directory_that_is_not_a_registry(tmp_path):
    assert "no index.json" in verify_registry(tmp_path / "nope")[0]
    (tmp_path / "index.json").write_text("[]", encoding="utf-8")
    assert "not a vietquant.registry/1 index" in verify_registry(tmp_path)[0]


# --------------------------------------------------------------------------- badge policy

BENCH_COMMAND = "vietquant evalbench run openai --model m"


def legacy_registry(reg: Path) -> list:
    """A registry whose index was written under vietquant.badges/1, with one card whose
    command card reproduce cannot replay (as the published benchmark cards)."""
    cards = [
        make_card(seed=3),
        make_card(seed=5, provenance={**make_card().provenance, "command": BENCH_COMMAND}),
    ]
    for card in cards:
        add_card(reg, card, by="alice", at="2026-12-01")
    apply_badge_policy(reg, LEGACY_POLICY)
    return cards


def test_a_new_registry_is_written_under_the_current_policy(reg):
    filled(reg)
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    assert index["badge_policy"] == POLICY == badge_policy(reg)


def test_a_legacy_index_keeps_its_bytes_and_badges_and_verifies_under_its_policy(reg):
    good, bench = legacy_registry(reg)
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    assert "badge_policy" not in index and badge_policy(reg) == LEGACY_POLICY
    assert [e["badges"] for e in index["cards"] if e["id"] == bench.id] == [["verified"]]
    assert verify_registry(reg) == []
    before = snapshot(reg)
    record_reproduction(reg, good.id, by="bob", at="2026-12-02", rerun=lambda c: c)
    after = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    assert "badge_policy" not in after and verify_registry(reg) == []
    assert snapshot(reg)[f"cards/{bench.id}.json"] == before[f"cards/{bench.id}.json"]
    assert card_badges(reg, bench.id)["verified"].earned  # under the index's own policy
    assert not card_badges(reg, bench.id, policy=POLICY)["verified"].earned


def test_the_policy_preview_writes_nothing_and_names_the_rule(reg):
    good, bench = legacy_registry(reg)
    before = snapshot(reg)
    (row,) = preview_badge_policy(reg)
    assert row["id"] == bench.id and row["before"] == ["verified"] and row["after"] == []
    assert [r.split(":")[0] for r in row["reasons"]] == ["replay_command"]
    assert snapshot(reg) == before
    shown = {e["id"]: e["badges"] for e in list_cards(reg, policy=POLICY)}
    assert shown == {good.id: ["verified"], bench.id: []} and snapshot(reg) == before


def test_applying_the_policy_rewrites_only_the_index(reg):
    _, bench = legacy_registry(reg)
    before = snapshot(reg)
    assert [r["id"] for r in apply_badge_policy(reg)] == [bench.id]
    after = snapshot(reg)
    assert {k for k in after if after[k] != before.get(k)} == {"index.json"}
    assert badge_policy(reg) == POLICY and verify_registry(reg) == []
    assert next(e for e in list_cards(reg) if e["id"] == bench.id)["badges"] == []
    assert preview_badge_policy(reg) == []


def test_an_index_with_an_unknown_policy_is_refused(reg):
    filled(reg)
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    index["badge_policy"] = "vietquant.badges/9"
    (reg / "index.json").write_text(json.dumps(index), encoding="utf-8")
    assert "badge_policy must be one of" in verify_registry(reg)[0]
    with pytest.raises(RegistryError, match="badge_policy"):
        list_cards(reg)


def test_an_index_cannot_claim_a_badge_its_policy_does_not_give(reg):
    legacy_registry(reg)
    index = json.loads((reg / "index.json").read_text(encoding="utf-8"))
    index["badge_policy"] = POLICY  # relabel the legacy badges as current ones
    (reg / "index.json").write_text(json.dumps(index), encoding="utf-8")
    assert any("index badges is ['verified'], expected []" in p for p in verify_registry(reg))


def test_card_report_keeps_the_checks_apart_and_counts_reproductions(reg):
    good, bench = legacy_registry(reg)
    record_reproduction(reg, good.id, by="bob", at="2026-12-02", rerun=lambda c: c)
    report = card_report(reg, good.id)
    assert report.integrity == "sealed" and report.replay_supported and report.reproductions == 1
    assert report.badges["reproduced"].earned
    other = card_report(reg, bench.id)
    assert not other.replay_supported and "cannot be reproduced" in other.replay_problem
    with pytest.raises(RegistryError, match="not in this registry"):
        card_report(reg, "backtest-000000000000")


# ------------------------------------------------------------------------- reproductions


def test_a_matching_independent_reproduction_earns_the_badge(reg):
    a, _ = filled(reg)
    record = record_reproduction(reg, a.id, by="bob", at="2026-12-02", rerun=lambda card: card)
    assert record["match"] is True and record["method"] == "custom"
    assert record["expected_result_sha256"] == record["got_result_sha256"] == a.result_sha256
    entry = next(e for e in list_cards(reg) if e["id"] == a.id)
    assert entry["badges"] == ["verified", "reproduced"]
    assert entry["reproductions"] == {"match": 1, "mismatch": 0}
    assert [e["id"] for e in list_cards(reg, badge="reproduced")] == [a.id]
    assert card_badges(reg, a.id)["reproduced"].earned
    assert verify_registry(reg) == []


def test_the_authors_own_rerun_is_recorded_but_does_not_earn_the_badge(reg):
    a, _ = filled(reg)
    record_reproduction(reg, a.id, by="alice", at="2026-12-02", rerun=lambda card: card)
    assert not card_badges(reg, a.id)["reproduced"].earned
    assert verify_registry(reg) == []


def test_a_mismatching_rerun_is_recorded_as_a_mismatch(reg):
    a, _ = filled(reg)
    other = make_card(seed=5)
    record = record_reproduction(reg, a.id, by="bob", at="2026-12-02", rerun=lambda card: other)
    assert record["match"] is False and record["got_result_sha256"] == other.result_sha256
    entry = next(e for e in list_cards(reg) if e["id"] == a.id)
    assert entry["badges"] == ["verified"] and entry["reproductions"] == {"match": 0, "mismatch": 1}
    assert verify_registry(reg) == []


def test_a_rerun_may_return_just_the_hash(reg):
    a, _ = filled(reg)
    record = record_reproduction(
        reg, a.id, by="bob", at="2026-12-02", rerun=lambda c: c.result_sha256
    )
    assert record["match"]


def test_reproduction_arguments_are_validated_and_nothing_is_recorded_on_failure(reg):
    a, _ = filled(reg)
    for kwargs in (
        {"by": "", "at": "2026-12-02"},
        {"by": "bob", "at": ""},
        {"by": "bob", "at": "x"},
    ):
        with pytest.raises(RegistryError):
            record_reproduction(reg, a.id, rerun=lambda c: c, **kwargs)
    with pytest.raises(RegistryError, match="not in this registry"):
        record_reproduction(reg, "backtest-000000000000", by="bob", at="2026-12-02")
    with pytest.raises(RegistryError, match="card id"):
        record_reproduction(reg, "../index", by="bob", at="2026-12-02")
    assert read_reproductions(reg) == []


def test_verify_detects_forged_reproduction_records(reg):
    a, _ = filled(reg)
    record_reproduction(reg, a.id, by="bob", at="2026-12-02", rerun=lambda c: "1" * 64)
    path = reg / "reproductions.jsonl"
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["match"] = True  # claims a match the hashes contradict
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert any("match disagrees" in p for p in verify_registry(reg))
    rec.update(match=False, expected_result_sha256="2" * 64, card_id="study-000000000000")
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert any("not in the index" in p for p in verify_registry(reg))


# ------------------------------------------------------------- the rerun implementations


def test_unknown_commands_are_not_reproducible_here():
    for command in ("python run.py", "vietquant lab backtest cfg.json", "vietquant ask", ""):
        card = make_card(provenance={"command": command})
        with pytest.raises(NotReproducible, match="not reproducible here"):
            reproduce_card(card)
    card = make_card(provenance={"command": "vietquant ask 'q' --data /etc/passwd"})
    with pytest.raises(NotReproducible, match="unrecognized arguments"):
        reproduce_card(card)


def test_a_real_recipe_card_is_rerun_and_matches(reg):
    from vietquant.recipes import run_recipe

    card = run_recipe("monday-effect", lang="en", seed=7).card
    add_card(reg, card, by="alice", at="2026-12-01")
    record = record_reproduction(reg, card.id, by="bob", at="2026-12-02")
    assert record["match"] is True and record["method"] == "vietquant card reproduce"
    assert record["got_result_sha256"] == card.result_sha256
    assert verify_registry(reg) == []


def test_a_rerun_that_returns_nothing_usable_is_not_reproducible():
    with pytest.raises(NotReproducible, match="did not return"):
        reproduce_card(make_card(), rerun=lambda card: None)


def test_loaded_registry_card_round_trips_through_load_card(reg):
    card = make_card()
    add_card(reg, card)
    assert load_card(reg / "cards" / f"{card.id}.json") == card
