"""Export of adapter tasks and import of external harness results (synthetic files)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from vietquant.evals import external, report
from vietquant.evals.benchmarks import agentic
from vietquant.evals.core import EvalError, EvalItem, Target, item_id

SPECS = {s.id: s for s in agentic.SPECS}


def make_xlsx(rows: list[list[object]], sheet: str = "Results") -> bytes:
    """A minimal workbook with inline strings, the shape `pandas.to_excel` also produces."""
    cells = []
    for r, row in enumerate(rows, 1):
        for c, value in enumerate(row):
            ref = f"{'ABCDEFGH'[c]}{r}"
            if isinstance(value, str):
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>')
            elif value is not None:
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    by_row: dict[str, list[str]] = {}
    for cell in cells:
        by_row.setdefault(cell.split('"')[1].lstrip("ABCDEFGH"), []).append(cell)
    data = "".join(f'<row r="{r}">{"".join(c)}</row>' for r, c in by_row.items())
    parts = {
        "xl/workbook.xml": f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>'
        f'<sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{pkg}">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": (
            f'<worksheet xmlns="{ns}"><sheetData>{data}</sheetData></worksheet>'
        ),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, body in parts.items():
            archive.writestr(name, body)
    return buffer.getvalue()


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def check(doc: dict, spec_id: str, runner: str) -> dict:
    assert report.check_result(doc) is doc
    assert doc["benchmark"] == spec_id and doc["runner"] == runner
    assert doc["spec"]["id"] == spec_id and doc["metrics"]["unit"] == "fraction"
    assert 0.0 <= doc["metrics"]["ci_low"] <= doc["metrics"]["mean"] <= doc["metrics"]["ci_high"]
    assert len(doc["config_hash"]) == 64 and len(doc["items_sha256"]) == 64
    return doc


# ---------------------------------------------------------------------- tau2


def sim(task: str, trial: int, reward: float | None, reason: str = "user_stop", cost: float = 0.1):
    return {
        "id": f"{task}-{trial}",
        "task_id": task,
        "trial": trial,
        "termination_reason": reason,
        "agent_cost": cost,
        "reward_info": None if reward is None else {"reward": reward},
    }


def tau2_results(sims: list[dict]) -> dict:
    return {
        "timestamp": "2026-01-01T00:00:00",
        "info": {
            "num_trials": 2,
            "max_steps": 200,
            "agent_info": {"implementation": "llm_agent", "llm": "gpt-x"},
            "user_info": {"implementation": "user_simulator", "llm": "gpt-u"},
            "environment_info": {"domain_name": "retail"},
        },
        "tasks": [],
        "simulations": sims,
    }


def test_tau2_pass_hat_k_follows_the_harness_definition(tmp_path: Path):
    sims = [
        sim("0", 0, 1.0),
        sim("0", 1, 1.0),
        sim("1", 0, 1.0),
        sim("1", 1, 0.0, "max_steps"),
        sim("2", 0, None, "infrastructure_error"),
        sim("2", 1, 0.0),
    ]
    path = write(tmp_path / "results.json", tau2_results(sims))
    doc = check(
        external.import_result(SPECS["tau2-bench"], path, "gpt-x"), "tau2-bench", "external:tau2"
    )
    # task 2 keeps one trial after dropping the infrastructure error, so every task is cut to 1
    assert doc["settings"]["n"] == 1 and doc["n_items"] == 3
    assert doc["metrics"]["pass^k"] == {"1": pytest.approx((1 + 1 + 0) / 3)}
    assert doc["errors"] == ["1 infrastructure-error simulation(s) excluded"]
    assert set(doc["samples"]) == {"retail:0", "retail:1", "retail:2"}
    assert doc["settings"]["domain"] == "retail" and doc["settings"]["agent_llm"] == "gpt-x"
    assert doc["usage"]["agent_cost_usd"] == pytest.approx(0.5)


def test_tau2_with_full_trials_gives_pass_hat_k_and_pass_at_k(tmp_path: Path):
    sims = [sim("0", t, 1.0) for t in (0, 1)] + [sim("1", 0, 1.0), sim("1", 1, 0.0)]
    path = write(tmp_path / "r.json", tau2_results(sims))
    doc = check(
        external.import_result(SPECS["tau2-bench"], path, "/me/m"), "tau2-bench", "external:tau2"
    )
    assert (doc["model"], doc["label"]) == ("/me/m", "m")
    assert doc["metrics"]["pass^k"] == {"1": pytest.approx(0.75), "2": pytest.approx(0.5)}
    assert doc["metrics"]["mean"] == pytest.approx(0.75)
    assert doc["metrics"]["pass@k"]["2"] == pytest.approx(1.0)  # at least one success per task


def test_tau2_directory_format_is_read_from_simulations_folder(tmp_path: Path):
    meta = tau2_results([])
    write(tmp_path / "run" / "results.json", meta)
    for s in (sim("0", 0, 1.0), sim("0", 1, 0.0)):
        write(tmp_path / "run" / "simulations" / f"{s['id']}.json", s)
    doc = external.import_result(SPECS["tau2-bench"], tmp_path / "run", "m")
    assert doc["metrics"]["pass^k"]["2"] == 0.0 and doc["metrics"]["pass^k"]["1"] == 0.5


def test_tau2_errors(tmp_path: Path):
    with pytest.raises(EvalError, match="no simulations"):
        external.import_result(SPECS["tau2-bench"], write(tmp_path / "a.json", {"info": {}}), "m")
    only_infra = tau2_results([sim("0", 0, None, "infrastructure_error")])
    with pytest.raises(EvalError, match="infrastructure"):
        external.import_result(SPECS["tau2-bench"], write(tmp_path / "b.json", only_infra), "m")
    no_reward = tau2_results([sim("0", 0, None)])
    with pytest.raises(EvalError, match="reward"):
        external.import_result(SPECS["tau2-bench"], write(tmp_path / "c.json", no_reward), "m")
    with pytest.raises(EvalError, match="no such file"):
        external.import_result(SPECS["tau2-bench"], tmp_path / "missing", "m")


# ---------------------------------------------------------------------- CRMArena-Pro


def test_crmarena_results_directory_matches_exported_ids(tmp_path: Path):
    rows = [
        {"task_id": 800, "task_type": "handle_time", "gt_answer": ["x"], "reward": 0, "traj": []},
        {"task_id": 801, "task_type": "handle_time", "gt_answer": ["y"], "reward": 1},
        {"task_id": 802, "task_type": "handle_time", "gt_answer": ["z"], "reward": 0.5},
    ]
    name = "results_gpt_react_handle_time_interactive-True.json"
    write(tmp_path / "shared" / "b2b" / "multi-turn" / name, rows)
    doc = check(
        external.import_result(SPECS["crmarena-pro"], tmp_path, "gpt"),
        "crmarena-pro",
        "external:crmarena",
    )
    assert doc["metrics"]["mean"] == pytest.approx(0.5)
    assert doc["settings"]["interactive"] is True
    assert item_id("crmarena-pro", "b2b", 801) in doc["samples"]
    assert doc["samples"][item_id("crmarena-pro", "b2b", 802)][0]["score"] == 0.5
    assert doc["external"]["harness"] == "crmarena" and name in doc["external"]["files"]
    with pytest.raises(EvalError, match="lacks task_id or reward"):
        external.import_result(
            SPECS["crmarena-pro"], write(tmp_path / "bad" / "results_x.json", [{}]), "m"
        )


# ---------------------------------------------------------------------- Finch


FINCH_HEADER = ["task_id", "score", "completeness", "correctness", "model", "error"]


def test_finch_results_xlsx_with_model_prefix(tmp_path: Path):
    rows = [
        FINCH_HEADER,
        ["opus::0", 1, 1, 1, "judge-m", None],
        ["opus::1", 0, 1, 0, "judge-m", None],
        ["opus::2", None, None, None, "judge-m", "timeout"],
        ["gpt::0", 1, 1, 1, "judge-m", None],
    ]
    path = tmp_path / "results.xlsx"
    path.write_bytes(make_xlsx(rows))
    spec = SPECS["finch"]
    doc = check(external.import_result(spec, path, "opus"), "finch", "external:finch")
    assert doc["n_items"] == 3 and doc["metrics"]["mean"] == pytest.approx(1 / 3)
    assert doc["errors"] == ["2: the judge returned no score"]
    assert doc["samples"][item_id("finch", "1")][0]["detail"] == "completeness=1, correctness=0"
    assert doc["settings"]["judge_model"] == "judge-m"
    with pytest.raises(EvalError, match="several models"):
        external.import_result(spec, path, "other")
    # a directory of judged output works too
    nested = tmp_path / "eval_set" / "opus_output"
    nested.mkdir(parents=True)
    (nested / "results.xlsx").write_bytes(make_xlsx(rows[:2]))
    assert external.import_result(spec, tmp_path / "eval_set", "opus")["n_items"] == 1


def test_finch_rejects_scores_that_are_not_binary(tmp_path: Path):
    path = write(tmp_path / "r.json", {"results": [{"task_id": "0", "score": 0.5}]})
    with pytest.raises(EvalError, match="not 0 or 1"):
        external.import_result(SPECS["finch"], path, "m")


# ---------------------------------------------------------------------- TheAgentCompany


def test_theagentcompany_eval_files(tmp_path: Path):
    def final(total: int, result: int) -> dict:
        return {"checkpoints": [], "final_score": {"total": total, "result": result}}

    write(tmp_path / "eval_finance-invoice.json", final(4, 4))
    write(tmp_path / "eval_hr-onboard.json", final(4, 1))
    write(tmp_path / "eval_sde-bug.json", final(2, 0))
    write(tmp_path / "traj_sde-bug.json", [])  # trajectories are not results
    doc = check(
        external.import_result(SPECS["theagentcompany"], tmp_path, "agent"),
        "theagentcompany",
        "external:theagentcompany",
    )
    assert set(doc["samples"]) == {"finance-invoice", "hr-onboard", "sde-bug"}
    assert doc["metrics"]["mean"] == pytest.approx(1 / 3)  # full completion only
    assert doc["samples"]["hr-onboard"][0]["read"] == "1/4"
    # the harness's own score: result/total*0.5 + (result//total)*0.5
    assert doc["metrics"]["score"] == pytest.approx((1.0 + 0.125 + 0.0) / 3)
    assert doc["metrics"]["partial_credit"] == pytest.approx((1.0 + 0.25 + 0.0) / 3)


# ---------------------------------------------------------------------- StockBench


def test_stockbench_runs_become_samples_of_one_item(tmp_path: Path):
    for name, ret in (("run1", 0.019), ("run2", -0.02), ("run3", 0.025)):
        write(
            tmp_path / name / "metrics.json",
            {"cum_return": ret, "max_drawdown": -0.05, "sortino": 0.04, "trades_count": 3},
        )
    doc = check(
        external.import_result(SPECS["stockbench"], tmp_path, "m"),
        "stockbench",
        "external:stockbench",
    )
    assert doc["n_items"] == 1 and doc["settings"]["n"] == 3
    assert doc["metrics"]["mean"] == pytest.approx(2 / 3)
    assert doc["metrics"]["native"]["mean_cum_return"] == pytest.approx((0.019 - 0.02 + 0.025) / 3)
    assert doc["metrics"]["native"]["mean_sortino"] == pytest.approx(0.04)
    assert sorted(s["read"] for s in doc["samples"]["backtest"]) == [
        "+0.019000",
        "+0.025000",
        "-0.020000",
    ]
    with pytest.raises(EvalError, match="cum_return"):
        external.import_result(SPECS["stockbench"], write(tmp_path / "x.json", {"a": 1}), "m")


# ---------------------------------------------------------------------- minimal formats


def test_gdpval_win_or_tie_rate(tmp_path: Path):
    results = {
        "results": [
            {"task_id": "t-1", "outcome": "win"},
            {"task_id": "t-2", "outcome": "tie"},
            {"task_id": "t-3", "outcome": "loss"},
            {"task_id": item_id("gdpval-finance", "t-4"), "score": 0},
        ]
    }
    doc = check(
        external.import_result(SPECS["gdpval-finance"], write(tmp_path / "g.json", results), "m"),
        "gdpval-finance",
        "external:gdpval",
    )
    assert doc["metrics"]["mean"] == 0.5
    assert doc["metrics"]["native"] == {"win_rate": 0.25, "tie_rate": 0.25}
    assert (
        item_id("gdpval-finance", "t-1") in doc["samples"]
        and item_id("gdpval-finance", "t-4") in doc["samples"]
    )
    with pytest.raises(EvalError, match="outcome"):
        external.import_result(
            SPECS["gdpval-finance"], write(tmp_path / "b.json", [{"task_id": "x"}]), "m"
        )


def test_vending_bench_keeps_dollars_native_and_headline_a_share(tmp_path: Path):
    for shape in ({"runs": [{"final_balance": 1200.5}, {"final_balance": 300}]}, [1200.5, 300]):
        path = write(tmp_path / "v.json", shape)
        doc = check(
            external.import_result(SPECS["vending-bench-2"], path, "m"),
            "vending-bench-2",
            "external:vending-bench",
        )
        assert doc["metrics"]["mean"] == 0.5
        assert doc["metrics"]["native"]["mean_final_balance_usd"] == pytest.approx(750.25)
        assert doc["metrics"]["native"]["best_final_balance_usd"] == 1200.5
        assert doc["settings"]["start_balance_usd"] == 500.0
    with pytest.raises(EvalError, match="final_balance"):
        external.import_result(
            SPECS["vending-bench-2"], write(tmp_path / "e.json", [{"x": 1}]), "m"
        )
    with pytest.raises(EvalError, match="not a number"):
        external.import_result(SPECS["vending-bench-2"], write(tmp_path / "n.json", ["abc"]), "m")


def test_fingaia_export_then_import_round_trip(tmp_path: Path):
    xlsx = make_xlsx(
        [
            ["序号", "行业", "难度等级", "题目", "标准答案", "题目文件"],
            ["1", "银行", "L1", "某银行2024年净利润是多少？", "100亿元", "无"],
            ["2", "证券", "L2", "某券商的营收？", "5亿元", "附件.xlsx"],
        ],
        sheet="Sheet1",
    )
    (tmp_path / "FinGAIA_公开题目.xlsx").write_bytes(xlsx)
    spec = SPECS["fingaia"]
    items = list(agentic.ADAPTERS["fingaia"](tmp_path, "test"))
    assert [i.lang for i in items] == ["zh", "zh"] and items[1].meta["attachment"] == "附件.xlsx"
    assert items[0].target.meta["reference"] == "100亿元"
    out = external.export_tasks(spec, tmp_path / "out", items=items)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [i.id for i in items]
    assert "target" not in rows[0] and "100亿元" not in json.dumps(rows, ensure_ascii=False)
    assert rows[1]["meta"]["industry"] == "证券"
    answers = write(
        tmp_path / "a.json",
        [{"id": items[0].id, "correct": True}, {"id": items[1].id, "correct": False}],
    )
    doc = check(external.import_result(spec, answers, "m"), "fingaia", "external:fingaia")
    assert doc["metrics"]["mean"] == 0.5 and set(doc["samples"]) == {i.id for i in items}
    with pytest.raises(EvalError, match="exported task"):
        external.import_result(spec, write(tmp_path / "n.json", [{"correct": True}]), "m")


# ---------------------------------------------------------------------- export and shared behaviour


def fixture_items() -> list[EvalItem]:
    return [
        EvalItem(
            id=item_id("gdpval-finance", str(n)),
            benchmark="gdpval-finance",
            split="train",
            messages=({"role": "user", "content": f"Prompt {n}"},),
            target=Target("judge", None, meta={"rubric": [{"criterion": "secret rubric"}]}),
            group=str(n),
            meta={"reference_files": [f"ref{n}.xlsx"], "reference_file_urls": [f"https://x/{n}"]},
        )
        for n in (1, 2)
    ]


def test_export_writes_prompts_and_file_lists_but_not_the_rubric(tmp_path: Path):
    spec = SPECS["gdpval-finance"]
    path = external.export_tasks(spec, tmp_path, items=fixture_items())
    assert path == tmp_path / "gdpval-finance.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["messages"] == [{"role": "user", "content": "Prompt 1"}]
    assert rows[0]["meta"]["reference_files"] == ["ref1.xlsx"]
    assert "secret rubric" not in path.read_text(encoding="utf-8") and "target" not in rows[0]
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == 2 and manifest["benchmark"] == "gdpval-finance"
    assert manifest["sources"][0]["revision"] == spec.sources[0].revision
    with_target = external.export_tasks(
        spec, tmp_path / "t.jsonl", items=fixture_items(), with_target=True
    )
    assert "secret rubric" in with_target.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))


def test_export_needs_tasks_and_public_data(tmp_path: Path):
    with pytest.raises(EvalError, match="no tasks"):
        external.export_tasks(SPECS["finch"], tmp_path, items=[])
    with pytest.raises(EvalError, match="no public task data"):
        external.export_tasks(SPECS["tau2-bench"], tmp_path)


def test_import_is_deterministic_and_refuses_unknown_benchmarks(tmp_path: Path):
    path = write(tmp_path / "v.json", [100, 900])
    first = external.import_result(SPECS["vending-bench-2"], path, "m", date="2026-01-01")
    second = external.import_result(SPECS["vending-bench-2"], path, "m", date="2026-01-01")
    assert first == second
    other = external.import_result(
        SPECS["vending-bench-2"], path, "m2", label="m", date="2026-01-01"
    )
    assert other["items_sha256"] == first["items_sha256"]  # same tasks
    assert other["model"] == "m2" and other["label"] == "m"
    write(path, [100, 800])
    assert (
        external.import_result(SPECS["vending-bench-2"], path, "m")["config_hash"]
        != first["config_hash"]
    )
    with pytest.raises(EvalError, match="no external result format"):
        external.import_result(SPECS["worfbench"], path, "m")
    with pytest.raises(EvalError, match="model must not be empty"):
        external.import_result(SPECS["vending-bench-2"], path, " ")
