"""Dataset build: recipe validation, byte-identical output, card, manifest and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.cli.main import main
from vietquant.training.build import build, example_recipe, parse_recipe, verify_build
from vietquant.training.records import TrainingDataError

SMALL = {
    "name": "tiny",
    "seed": 3,
    "langs": ["vi", "en"],
    "splits": {"validation": 0.2, "test": 0.2},
    "sft": {"n": 30, "formats": ["chat", "alpaca"]},
    "rlvr": {"n": 10},
    "preference": {"n": 10, "per_example": 2},
    "agentic": {"n": 4},
    "pretrain": {"builtin": True, "kinds": ["glossary"]},
}


def test_build_is_byte_identical_and_verified(tmp_path: Path) -> None:
    recipe = parse_recipe(SMALL)
    first = build(recipe, tmp_path / "a")
    build(recipe, tmp_path / "b")
    for info in first.manifest["files"]:
        assert (tmp_path / "a" / info["path"]).read_bytes() == (
            tmp_path / "b" / info["path"]
        ).read_bytes()
    assert verify_build(tmp_path / "a") == []
    assert first.manifest["counts"]["sft"] == {
        k: v for k, v in first.manifest["counts"]["sft"].items()
    }
    assert sum(first.manifest["counts"]["sft"].values()) == 60
    card = (tmp_path / "a" / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\n") and "config_name: sft_chat" in card
    row = json.loads((tmp_path / "a" / "rlvr" / "train.rlvr.jsonl").read_text().splitlines()[0])
    assert row["reward_model"]["style"] == "rule" and "answer" in row
    (tmp_path / "a" / "rlvr" / "train.rlvr.jsonl").write_text("tampered\n")
    assert any("rlvr/train" in p for p in verify_build(tmp_path / "a"))


def test_groups_never_straddle_splits(tmp_path: Path) -> None:
    build(parse_recipe(SMALL), tmp_path / "d")
    seen: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        path = tmp_path / "d" / "sft" / f"{split}.chat.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            group = json.loads(line)["meta"]["group"]
            assert seen.setdefault(group, split) == split


def test_decontamination_drops_overlapping_rows(tmp_path: Path) -> None:
    clean = build(parse_recipe({**SMALL, "agentic": {"n": 1}}), tmp_path / "clean")
    prompt = json.loads(
        (tmp_path / "clean" / "sft" / "train.chat.jsonl").read_text().splitlines()[0]
    )["messages"][1]["content"]
    (tmp_path / "eval.jsonl").write_text(json.dumps({"q": prompt}) + "\n", encoding="utf-8")
    recipe = {**SMALL, "agentic": {"n": 1}, "decontaminate": {"reference": ["eval.jsonl"]}}
    dirty = build(parse_recipe(recipe, base_dir=tmp_path), tmp_path / "dec")
    assert dirty.stats["decontaminated"]["sft"] >= 1
    assert sum(dirty.manifest["counts"]["sft"].values()) < sum(
        clean.manifest["counts"]["sft"].values()
    )


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"seed": -1}, "recipe.seed"),
        ({"langs": ["fr"]}, "lang"),
        ({"sft": {"n": 0}}, "recipe.sft.n"),
        ({"sft": {"n": 1, "generators": ["nope"]}}, "unknown nope"),
        ({"sft": {"n": 1, "formats": ["csv"]}}, "formats"),
        ({"pretrain": {"ingest": [{"path": "x"}]}}, "license"),
        ({"bogus": 1}, "unknown field"),
        ({"splits": {"validation": 0.6, "test": 0.5}}, "below 1"),
    ],
)
def test_recipe_rejections(patch: dict, match: str) -> None:
    with pytest.raises(TrainingDataError, match=match):
        parse_recipe({"name": "x", "seed": 1, "rlvr": {"n": 1}, **patch})


def test_cli_build_sample_and_errors(tmp_path: Path, capsys) -> None:
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({**SMALL, "agentic": {"n": 1}}), encoding="utf-8")
    assert main(["training", "build", str(recipe), "--out", str(tmp_path / "out")]) == 0
    assert main(["training", "build", str(recipe), "--out", str(tmp_path / "out")]) == 2
    assert "not empty" in capsys.readouterr().err
    assert main(["training", "verify", str(tmp_path / "out")]) == 0
    assert main(["training", "sample", "vn_tick_size", "--lang", "vi", "--format", "chat"]) == 0
    assert "Đáp án" in capsys.readouterr().out
    assert main(["training", "sample", "nope"]) == 2
    assert main(["training", "list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert len(listing["generators"]) >= 36 and listing["scenarios"]
    assert example_recipe()["name"]
