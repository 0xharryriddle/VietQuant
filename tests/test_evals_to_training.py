"""Eval train splits to RLVR / verl / TRL / SFT-prompt rows, decontamination and licences."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant.cli.main import main
from vietquant.evals import to_training
from vietquant.evals.core import BenchmarkSpec, EvalItem, Target
from vietquant.training.build import verify_build
from vietquant.training.records import TrainingDataError

SYSTEM = {"role": "system", "content": "Answer briefly. End with: Final answer: <answer>"}


def _spec(bid: str, *, license: str = "MIT", commercial: bool = True, **kwargs: Any) -> Any:
    fields: dict[str, Any] = {
        "id": bid,
        "title": bid.upper(),
        "domain": "finance",
        "family": "numeric_qa",
        "tier": "core",
        "languages": ("en",),
        "license": license,
        "paper": "",
        "year": 2024,
        "sources": (),
        "eval_split": "test",
        "metric": "accuracy",
        "description": "synthetic fixture",
        "train_splits": ("train",),
        "commercial": commercial,
        "scorer": "numeric",
    }
    fields.update(kwargs)
    return BenchmarkSpec(**fields)


def _item(bid: str, split: str, text: str, value: float, scorer: str = "numeric") -> EvalItem:
    return EvalItem(
        id=f"{bid}-{abs(hash((split, text))) % 10**8:08d}",
        benchmark=bid,
        split=split,
        messages=(SYSTEM, {"role": "user", "content": text}),
        target=Target(scorer, value),
        group=text,
    )


# Invented prompts (no real benchmark text).
OVERLAP = (
    "Quarterly revenue of Northwind Traders rose from 120 million to 150 million dollars "
    "while operating costs stayed flat at 80 million dollars so what is the revenue growth"
)
EVAL_TEXT = "Compute the duration of a two year zero coupon bond yielding four percent annually"
TRAIN_OK = [
    "A fund holds 40 percent in equities and 60 percent in bonds with volatilities of 18 and 6 "
    "percent and correlation 0.2 so what is the portfolio volatility at the end of the year",
    "Convert an annual rate of 12 percent compounded monthly into the effective annual rate "
    "using the standard formula and give the answer with two decimals please",
]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A registry of three benchmarks and an in-memory loader."""
    specs = {
        "alpha": _spec("alpha"),
        "beta": _spec("beta", license="CC-BY-4.0", train_splits=("train", "dev")),
        "evalonly": _spec("evalonly", train_splits=()),
        "nc": _spec("nc", license="CC-BY-NC-4.0", commercial=False),
        "judged": _spec("judged", judge=True, scorer="exact"),
    }
    data: dict[tuple[str, str], list[EvalItem]] = {
        ("alpha", "train"): [
            _item("alpha", "train", OVERLAP + " in percent", 25.0),
            _item("alpha", "train", TRAIN_OK[0], 9.2),
            _item("alpha", "train", TRAIN_OK[1], 12.68),
        ],
        ("alpha", "test"): [_item("alpha", "test", OVERLAP, 25.0)],
        ("beta", "train"): [_item("beta", "train", "What is 2 plus 2", 4.0)],
        ("beta", "dev"): [_item("beta", "dev", "What is 3 plus 3", 6.0)],
        ("beta", "test"): [_item("beta", "test", EVAL_TEXT, 4.0)],
        ("evalonly", "test"): [_item("evalonly", "test", "Another eval question", 1.0)],
        ("nc", "train"): [_item("nc", "train", "Non commercial training question here", 3.0)],
        ("nc", "test"): [_item("nc", "test", "Non commercial eval question here", 3.0)],
        ("judged", "train"): [_item("judged", "train", "Write an essay", 0.0, "exact")],
        ("judged", "test"): [_item("judged", "test", "Write another essay", 0.0, "exact")],
    }
    registry = SimpleNamespace(
        SUITES={"fin": ("alpha", "beta", "evalonly"), "all": tuple(specs)},
        get=lambda bid: specs[bid],
    )
    calls: list[tuple[str, str]] = []

    def load(bid: str, split: str, *, limit: int | None, offline: bool) -> list[EvalItem]:
        calls.append((bid, split))
        items = data[(bid, split)]
        return items[:limit] if limit else items

    monkeypatch.setattr(to_training, "_registry", lambda: registry)
    monkeypatch.setattr(to_training, "_load", load)
    return {"specs": specs, "data": data, "calls": calls}


def _rows(out: Path, fmt: str) -> list[dict[str, Any]]:
    lines = (out / fmt / f"train.{fmt}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_rows_in_every_format_carry_target_and_licence(fake, tmp_path: Path) -> None:
    out = tmp_path / "d"
    result = to_training.from_evals(
        "alpha,beta", out, formats=("rlvr", "verl", "trl", "sft_prompt"), against=None
    )
    rlvr = _rows(out, "rlvr")
    assert len(rlvr) == 5  # 3 alpha + beta train + beta dev
    first = rlvr[0]
    assert first["data_source"] == "vietquant/alpha"
    assert first["reward_model"]["style"] == "rule"
    assert json.loads(first["reward_model"]["ground_truth"]) == Target("numeric", 25.0).to_dict()
    assert first["extra_info"] == {
        "benchmark": "alpha",
        "split": "train",
        "id": first["id"],
        "license": "MIT",
    }
    assert first["prompt"][0]["role"] == "system"
    verl_rows = _rows(out, "verl")
    assert set(verl_rows[0]) == {"data_source", "prompt", "ability", "reward_model", "extra_info"}
    assert verl_rows[0]["ability"] == "finance_numeric_qa"
    assert [r["extra_info"]["index"] for r in verl_rows] == list(range(5))
    assert {r["extra_info"]["license"] for r in verl_rows} == {"MIT", "CC-BY-4.0"}
    trl_rows = _rows(out, "trl")
    assert json.loads(trl_rows[0]["ground_truth"])["scorer"] == "numeric"
    assert trl_rows[-1]["license"] == "CC-BY-4.0" and trl_rows[-1]["split"] == "dev"
    sft = _rows(out, "sft_prompt")
    assert all(m["role"] != "assistant" for r in sft for m in r["messages"])
    assert {r["license"] for r in sft} == {"MIT", "CC-BY-4.0"}
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "CC-BY-4.0" in card and "MIT" in card and "license: other" in card
    assert result.manifest["counts"]["rlvr"] == {"train": 5}
    assert verify_build(out) == []


def test_decontamination_drops_overlapping_rows_and_reports_them(fake, tmp_path: Path) -> None:
    out = tmp_path / "d"
    result = to_training.from_evals("alpha", out, against="alpha,beta", n=13)
    kept_ids = {r["id"] for r in _rows(out, "rlvr")}
    train = fake["data"][("alpha", "train")]
    assert train[0].id not in kept_ids  # contains the eval prompt verbatim
    assert {train[1].id, train[2].id} <= kept_ids
    stats = result.report["benchmarks"]["alpha"]
    assert (stats["read"], stats["kept"], stats["dropped"]) == (3, 2, 1)
    assert stats["overlaps"] == {"alpha": 1}
    assert stats["dropped_ids"] == [train[0].id]
    deco = result.report["decontamination"]
    assert deco["n"] == 13 and deco["against"] == ["alpha", "beta"]
    assert ("alpha", "test") in fake["calls"] and ("beta", "test") in fake["calls"]
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "13-grams" in card and "| `alpha` | 1 |" in card
    # system boilerplate is shared by every item but never counts as overlap
    assert len(kept_ids) == 2


def test_decontamination_threshold_and_off_switch(fake, tmp_path: Path) -> None:
    # the train prompt extends the eval prompt by three words: about 80% of its 13-grams overlap
    lenient = to_training.from_evals("alpha", tmp_path / "a", against="alpha", threshold=0.9)
    assert lenient.report["benchmarks"]["alpha"]["dropped"] == 0
    strict = to_training.from_evals("alpha", tmp_path / "s", against="alpha", threshold=0.5)
    assert strict.report["benchmarks"]["alpha"]["dropped"] == 1
    none = to_training.from_evals("alpha", tmp_path / "b", against=None)
    assert none.report["benchmarks"]["alpha"]["dropped"] == 0
    assert none.report["decontamination"] is None
    assert "Not decontaminated" in (tmp_path / "b" / "README.md").read_text(encoding="utf-8")


def test_noncommercial_benchmarks_are_refused_unless_allowed(fake, tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError, match="non-commercial.*nc"):
        to_training.from_evals("alpha,nc", tmp_path / "x", against=None)
    assert not (tmp_path / "x").exists()
    result = to_training.from_evals(
        "alpha,nc", tmp_path / "y", against=None, allow_noncommercial=True
    )
    assert result.report["benchmarks"]["nc"]["commercial"] is False
    nc_rows = [r for r in _rows(tmp_path / "y", "rlvr") if r["extra_info"]["benchmark"] == "nc"]
    assert nc_rows and nc_rows[0]["extra_info"]["license"] == "CC-BY-NC-4.0"
    assert "(non-commercial)" in (tmp_path / "y" / "README.md").read_text(encoding="utf-8")


def test_skipped_benchmarks_are_reported(fake, tmp_path: Path) -> None:
    result = to_training.from_evals("all", tmp_path / "d", against=None, allow_noncommercial=True)
    assert result.report["skipped"] == {
        "evalonly": "no train split",
        "judged": "scored by an LLM judge: no rule reward",
    }
    assert set(result.report["benchmarks"]) == {"alpha", "beta", "nc"}
    with pytest.raises(TrainingDataError, match="nothing to build"):
        to_training.from_evals("evalonly,judged", tmp_path / "e", against=None)


def test_unknown_selector_format_and_existing_output(fake, tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError, match="unknown benchmark or suite"):
        to_training.resolve("nope")
    with pytest.raises(TrainingDataError, match="formats"):
        to_training.from_evals("alpha", tmp_path / "f", formats=("csv",), against=None)
    out = tmp_path / "g"
    to_training.from_evals("alpha", out, against=None)
    with pytest.raises(TrainingDataError, match="not empty"):
        to_training.from_evals("alpha", out, against=None)
    to_training.from_evals("alpha", out, against=None, force=True)


def test_parquet_needs_pyarrow_with_a_clear_error(
    fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(TrainingDataError, match=r"pyarrow.*vietquant\[data\]"):
        to_training.from_evals("alpha", tmp_path / "p", against=None, parquet=True)
    assert not (tmp_path / "p").exists()  # refused before writing anything


def test_parquet_is_written_with_pyarrow(fake, tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    out = tmp_path / "p"
    to_training.from_evals("alpha", out, formats=("verl",), against=None, parquet=True)
    table = pq.read_table(out / "verl" / "train.verl.parquet")
    assert table.num_rows == 3
    assert {"data_source", "prompt", "ability", "reward_model", "extra_info"} <= set(
        table.column_names
    )
    assert verify_build(out) == []


def test_auto_n_follows_gpt3_rule() -> None:
    short = ["one two three four five"] * 20
    assert to_training.auto_n(short) == 8
    long = [" ".join(["w"] * 40)] * 20
    assert to_training.auto_n(long) == 13
    assert to_training.auto_n([" ".join(["w"] * 10)] * 20) == 10
    assert to_training.auto_n([]) == 13


def test_row_text_covers_every_dataset_format() -> None:
    assert (
        to_training.row_text({"prompt": [SYSTEM, {"role": "user", "content": "Q one"}]}) == "Q one"
    )
    assert (
        to_training.row_text(
            {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}
        )
        == "Q"
    )
    assert (
        to_training.row_text(
            {"conversations": [{"from": "human", "value": "H"}, {"from": "gpt", "value": "G"}]}
        )
        == "H"
    )
    assert to_training.row_text({"instruction": "I", "input": "J", "output": "O"}) == "I\nJ"
    assert to_training.row_text({"text": "doc"}) == "doc"
    assert to_training.row_text({"prompt": "plain"}) == "plain"


def test_decontaminate_a_built_dataset_directory(fake, tmp_path: Path) -> None:
    dataset = tmp_path / "ds"
    (dataset / "sft").mkdir(parents=True)
    rows = [
        {
            "id": "r1",
            "messages": [
                {"role": "user", "content": OVERLAP},
                {"role": "assistant", "content": "25"},
            ],
        },
        {
            "id": "r2",
            "messages": [
                {"role": "user", "content": TRAIN_OK[0]},
                {"role": "assistant", "content": "9"},
            ],
        },
        {"id": "r3", "meta": {"task": "x"}},  # nothing to compare
    ]
    (dataset / "sft" / "train.chat.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    reference = to_training.build_reference("fin")
    report = to_training.decontaminate_dir(dataset, reference)
    stats = report["files"]["sft/train.chat.jsonl"]
    assert (stats["rows"], stats["flagged"], stats["unreadable"]) == (3, 1, 1)
    assert stats["overlaps"] == {"alpha": 1}
    assert report["flagged"] == 1
    out = tmp_path / "clean"
    to_training.decontaminate_dir(dataset, reference, out_dir=out)
    kept = [json.loads(x)["id"] for x in (out / "sft/train.chat.jsonl").read_text().splitlines()]
    assert kept == ["r2", "r3"]
    assert (out / "decontamination.json").is_file()
    assert (dataset / "sft/train.chat.jsonl").read_text().count("\n") == 3  # input untouched
    with pytest.raises(TrainingDataError, match="differ"):
        to_training.decontaminate_dir(dataset, reference, out_dir=dataset)


def test_decontaminate_keeps_json_lines_that_are_not_objects(fake, tmp_path: Path) -> None:
    dataset = tmp_path / "ds"
    dataset.mkdir()
    lines = [{"id": "r1", "text": TRAIN_OK[0]}, ["a", "list"], "a string", 7]
    (dataset / "mixed.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8"
    )
    out = tmp_path / "clean"
    report = to_training.decontaminate_dir(dataset, to_training.build_reference("fin"), out_dir=out)
    stats = report["files"]["mixed.jsonl"]
    assert (stats["rows"], stats["flagged"], stats["unreadable"]) == (4, 0, 3)
    assert report["by_benchmark"] == {"?": {"rows": 4, "flagged": 0}}
    assert [json.loads(x) for x in (out / "mixed.jsonl").read_text().splitlines()] == lines


def test_unavailable_reference_is_an_error_unless_skipped(
    fake, monkeypatch, tmp_path: Path
) -> None:
    from vietquant.evals.core import EvalError

    real = to_training._load

    def flaky(bid: str, split: str, *, limit: int | None, offline: bool) -> list[EvalItem]:
        if bid == "beta":
            raise EvalError("gated: accept the terms")
        return real(bid, split, limit=limit, offline=offline)

    monkeypatch.setattr(to_training, "_load", flaky)
    with pytest.raises(TrainingDataError, match="beta.*gated"):
        to_training.build_reference("fin")
    reference = to_training.build_reference("fin", skip_unavailable=True)
    assert set(reference.indexes) == {"alpha", "evalonly"}
    assert "beta" in reference.missing


def test_cli_from_evals_and_decontam(fake, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "cli"
    assert (
        main(
            [
                "training",
                "from-evals",
                "--suite",
                "alpha",
                "--out",
                str(out),
                "--format",
                "rlvr,verl",
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "dropped 1" in text and "alpha" in text
    assert (out / "verl" / "train.verl.jsonl").is_file()
    assert main(["training", "verify", str(out)]) == 0
    # refusing NC benchmarks is exit code 2 with a message
    assert main(["training", "from-evals", "--suite", "nc", "--out", str(tmp_path / "nc")]) == 2
    assert "non-commercial" in capsys.readouterr().err
    assert (
        main(
            [
                "training",
                "from-evals",
                "--suite",
                "nc",
                "--out",
                str(tmp_path / "nc2"),
                "--allow-noncommercial",
                "--no-decontam",
            ]
        )
        == 0
    )
    # a dataset that overlaps the reference fails with --fail-on-overlap
    dataset = tmp_path / "ds"
    (dataset / "rlvr").mkdir(parents=True)
    (dataset / "rlvr" / "train.rlvr.jsonl").write_text(
        json.dumps({"id": "x", "prompt": [{"role": "user", "content": OVERLAP}]}) + "\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["training", "decontam", str(dataset), "--against-suite", "fin"]) == 0
    assert "1 of 1 rows overlap" in capsys.readouterr().out
    assert (
        main(["training", "decontam", str(dataset), "--against-suite", "fin", "--fail-on-overlap"])
        == 1
    )


# ------------------------------------------------------------------------ question scope

CONTEXT = (
    "Text before the table: the fair value of our grants receivable is determined using a "
    "discounted cash flow model which discounts future cash flows using an appropriate rate "
    "and all of this is shared filing boilerplate across several splits of the benchmark"
)


def _ctx_item(bid: str, split: str, question: str, context: str = CONTEXT) -> EvalItem:
    return EvalItem(
        id=f"{bid}-{split}-{abs(hash((question, context))) % 10**8:08d}",
        benchmark=bid,
        split=split,
        messages=(SYSTEM, {"role": "user", "content": f"{context}\nQuestion: {question}"}),
        target=Target("numeric", 1.0),
        group=question,
        meta={"question": question},
    )


@pytest.fixture
def ctx(fake) -> dict[str, EvalItem]:
    long_q = (
        "by what percentage did the reported net revenue change between the two fiscal years shown"
    )
    items = {
        "eval": _ctx_item("alpha", "test", long_q),
        "eval_short": _ctx_item("alpha", "test", "what was the change"),
        "shared_ctx": _ctx_item(
            "alpha", "train", "how many segments does the company report today"
        ),
        "same_q": _ctx_item(
            "alpha", "train", long_q, "A completely different filing about shipping"
        ),
        "dup": _ctx_item("alpha", "train", "what was the change"),
        "short_other_ctx": _ctx_item("alpha", "train", "what was the change", "Other filing text"),
    }
    fake["data"][("alpha", "train")] = [
        items["shared_ctx"],
        items["same_q"],
        items["dup"],
        items["short_other_ctx"],
    ]
    fake["data"][("alpha", "test")] = [items["eval"], items["eval_short"]]
    return items


def test_question_scope_ignores_shared_context(ctx, fake, tmp_path: Path) -> None:
    result = to_training.from_evals("alpha", tmp_path / "q", against="alpha")
    kept = {r["id"] for r in _rows(tmp_path / "q", "rlvr")}
    assert ctx["shared_ctx"].id in kept  # same filing context, different question
    assert ctx["short_other_ctx"].id in kept  # short question, other context: no evidence
    assert ctx["same_q"].id not in kept  # the question itself is an eval question
    assert ctx["dup"].id not in kept  # identical (context, question) pair
    stats = result.report["benchmarks"]["alpha"]
    assert (stats["kept"], stats["dropped"], stats["exact_duplicates"]) == (2, 2, 1)
    assert result.report["decontamination"]["scope"] == "question"
    assert "scope **question**" in (tmp_path / "q" / "README.md").read_text(encoding="utf-8")
    assert (
        json.loads(result.out_dir.joinpath("stats.json").read_text())["decontamination"]["scope"]
        == "question"
    )
    row = next(r for r in _rows(tmp_path / "q", "rlvr") if r["id"] == ctx["shared_ctx"].id)
    assert row["meta"]["question"] == "how many segments does the company report today"


def test_full_scope_drops_on_shared_context(ctx, fake, tmp_path: Path) -> None:
    result = to_training.from_evals("alpha", tmp_path / "f", against="alpha", scope="full")
    kept = {r["id"] for r in _rows(tmp_path / "f", "rlvr")}
    assert ctx["shared_ctx"].id not in kept  # the boilerplate overlaps
    assert result.report["decontamination"]["scope"] == "full"
    # exact pairs are dropped in every scope
    assert ctx["dup"].id not in kept


def test_dataset_directory_uses_row_questions(ctx, fake, tmp_path: Path) -> None:
    dataset = tmp_path / "ds"
    to_training.from_evals("alpha", dataset, against=None, formats=("rlvr", "trl"))
    question = to_training.build_reference("alpha")
    full = to_training.build_reference("alpha", scope="full")
    by_question = to_training.decontaminate_dir(dataset, question)["files"]["rlvr/train.rlvr.jsonl"]
    by_full = to_training.decontaminate_dir(dataset, full)["files"]["rlvr/train.rlvr.jsonl"]
    assert by_question["flagged"] == 2 and by_question["exact_duplicates"] == 1
    assert by_full["flagged"] == 3  # the short prompt with other context has no shared 13-gram
    assert (
        to_training.decontaminate_dir(dataset, question)["files"]["trl/train.trl.jsonl"]["flagged"]
        == 2
    )


def test_cli_scope_flag(ctx, fake, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["training", "from-evals", "--suite", "alpha", "--out", str(tmp_path / "a")]) == 0
    assert "kept 2" in capsys.readouterr().out
    argv = [
        "training",
        "from-evals",
        "--suite",
        "alpha",
        "--out",
        str(tmp_path / "b"),
        "--scope",
        "full",
    ]
    assert main(argv) == 0
    assert "kept 1" in capsys.readouterr().out
