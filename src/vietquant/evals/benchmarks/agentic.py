"""Agentic, finance-agent and business-workflow benchmarks.

In process (tier ``extended``, static prompts, no tools):

* ``vals-finance-agent``: the 50 public rows of the Finance Agent Benchmark, graded by an LLM
  judge against the published rubric.  Closed-book: the official harness gives the model web
  search and EDGAR tools, so scores here are not leaderboard scores.
* ``finsearchcomp``: FinSearchComp, closed-book, judge graded with the prompts the dataset
  ships.  Items that need live data (``T1`` time-sensitive) are flagged ``time_sensitive`` in
  ``meta`` and left out of the default ``test`` split; ``realtime`` holds only them and ``all``
  both.  Their reference data is a snapshot, so a score on them says little.
* ``worfbench``: workflow-graph generation scored with ``graph_f1``
  (:mod:`vietquant.evals.graph`).

Adapter tier (VietQuant exports the tasks, an outside harness runs them, and
:mod:`vietquant.evals.external` imports the results): ``gdpval-finance``, ``tau2-bench``,
``crmarena-pro``, ``finch``, ``vending-bench-2``, ``stockbench``, ``theagentcompany`` and
``fingaia``.  Their items (where the task data is public) carry ``Target("judge")`` with the
reference in ``meta``; nothing grades them in process.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from vietquant.evals import graph, judge  # noqa: F401  (they register the scorers specs name)
from vietquant.evals.core import (
    BenchmarkSpec,
    EvalError,
    EvalItem,
    ReportedScore,
    Source,
    Target,
    item_id,
)

__all__ = ["ADAPTERS", "SPECS"]

_CJK = re.compile(r"[\u3400-\u9fff]")

_VALS_SYSTEM = (
    "You are a financial analyst answering a research question without any tools or internet "
    "access. Answer from what you know, state the key figures and the calculation behind any "
    "number (two decimal places where it is calculated), and say what you are unsure of. "
    "Assume the current date is April 7, 2025. End with a last line `Final answer: <answer>`."
)
_FSC_SYSTEM = (
    "You are a financial analyst answering a question without any tools or internet access. "
    "Answer from what you know with the specific figures asked for (units and period included). "
    "End with a last line `Final answer: <answer>`."
)

# ---------------------------------------------------------------------- specs

_VALS = BenchmarkSpec(
    id="vals-finance-agent",
    title="Finance Agent Benchmark (public 50, closed-book)",
    domain="finance",
    family="agentic",
    tier="extended",
    languages=("en",),
    license="CC-BY-4.0",
    paper="arXiv:2508.00828",
    year=2025,
    sources=(
        Source(
            "hf",
            "vals-ai/finance_agent_benchmark",
            "9af00c23bb9450d29ba6c87b2a1b30364b7c9d52",
            ("finance_agent_benchmark.csv",),
        ),
    ),
    eval_split="public",
    metric="judge accuracy (all correctness criteria met, no contradiction)",
    description=(
        "50 public expert-written SEC-filing research questions with rubrics, run closed-book; "
        "the official harness uses tools (web search and EDGAR), so these scores are not "
        "comparable with the Vals leaderboard. Graded by an LLM judge with VietQuant's rubric "
        "prompt."
    ),
    scorer="judge",
    judge=True,
    reported=(
        ReportedScore(
            "Claude Opus 4.7 (with the official tools)",
            64.37,
            "https://www.vals.ai/benchmarks/finance_agent",
            "2026-06-04",
            "reported by Vals on the full benchmark, with tools; not comparable to closed-book",
        ),
        ReportedScore(
            "Claude Sonnet 4.6 (with the official tools)",
            63.33,
            "https://www.vals.ai/benchmarks/finance_agent",
            "2026-06-04",
            "reported by Vals on the full benchmark, with tools; not comparable to closed-book",
        ),
    ),
    homepage="https://github.com/vals-ai/finance-agent",
    tags=("closed-book", "judge", "sec-filings"),
)

_FSC = BenchmarkSpec(
    id="finsearchcomp",
    title="FinSearchComp (closed-book, static items)",
    domain="finance",
    family="agentic",
    tier="extended",
    languages=("en", "zh"),
    license="CC-BY-4.0",
    paper="arXiv:2509.13160",
    year=2025,
    sources=(
        Source(
            "hf",
            "ByteSeedXpert/FinSearchComp",
            "1fd1beea75482e2dd5e2be8f618195d9c6aff176",
            ("finsearchcomp_data.json",),
        ),
    ),
    eval_split="test",
    metric="judge accuracy",
    description=(
        "Financial search questions (simple and complex historical lookups, Global and Greater "
        "China). Run closed-book: the benchmark expects web search or financial plugins. The "
        "time-sensitive items need live data and are flagged `time_sensitive`; the default "
        "`test` split excludes them (`realtime` holds only them, `all` both). Graded with the "
        "judge prompts the dataset ships."
    ),
    scorer="judge",
    judge=True,
    homepage="https://randomtutu.github.io/FinSearchComp/",
    tags=("closed-book", "judge", "search"),
)

_WORF = BenchmarkSpec(
    id="worfbench",
    title="WorFBench (workflow graph generation)",
    domain="business",
    family="agentic",
    tier="extended",
    languages=("en",),
    license="Apache-2.0",
    paper="arXiv:2410.07869",
    year=2024,
    sources=(
        Source(
            "hf",
            "zjunlp/WorFBench_test",
            "d8fd8f9adb41d77ecb4f5a306b45daa1c759baa6",
            tuple(
                f"gold_traj/{name}/graph_eval.json"
                for name in (
                    "alfworld",
                    "intercodesql",
                    "lumos",
                    "os",
                    "seal_tools",
                    "toolalpaca",
                    "toolbench",
                    "webshop",
                    "wikihow",
                )
            ),
        ),
    ),
    eval_split="test",
    metric="graph F1 (lexical node matching)",
    description=(
        "Plan a task as a workflow graph of subtasks (nodes and START/END edges). Scored with "
        "graph F1 over a one-to-one node matching; node similarity is lexical token F1, not "
        "the official sentence embedding, so numbers are not comparable with WorfEval."
    ),
    scorer="graph_f1",
    homepage="https://github.com/zjunlp/WorfBench",
    tags=("planning", "workflow"),
)


def _adapter(
    id: str,
    title: str,
    domain: str,
    license: str,
    paper: str,
    year: int,
    metric: str,
    description: str,
    *,
    sources: tuple[Source, ...] = (),
    languages: tuple[str, ...] = ("en",),
    commercial: bool = True,
    homepage: str = "",
    tags: tuple[str, ...] = (),
    eval_split: str = "test",
) -> BenchmarkSpec:
    return BenchmarkSpec(
        id=id,
        title=title,
        domain=domain,
        family="agentic",
        tier="adapter",
        languages=languages,
        license=license,
        paper=paper,
        year=year,
        sources=sources,
        eval_split=eval_split,
        metric=metric,
        description=description,
        scorer="judge",
        judge=True,
        commercial=commercial,
        homepage=homepage,
        tags=("adapter", *tags),
    )


_GDPVAL = _adapter(
    "gdpval-finance",
    "GDPval (Finance and Insurance sector, 25 tasks)",
    "finance",
    "not stated on the dataset card",
    "https://cdn.openai.com/pdf/d5eb7428-c4e9-4a33-bd86-86dd4bcf12ce/GDPval.pdf",
    2025,
    "win-or-tie rate against the expert deliverable (human or judge)",
    "The 25 Finance and Insurance tasks of GDPval: a professional prompt plus reference files, "
    "answered with office-file deliverables. VietQuant exports the prompts and the reference "
    "file list; the pairwise win rate is imported from the human or judge grading.",
    sources=(
        Source(
            "hf_rows",
            "openai/gdpval",
            "11e7900cdcac61bc4daf59e65feb238acda98fbf",
            config="default|where=\"sector\"='Finance and Insurance'",
            split="train",
        ),
    ),
    homepage="https://openai.com/index/gdpval/",
    tags=("files", "win-rate"),
    eval_split="train",  # the dataset's only split; hf_rows files are chosen by split name
)
_TAU2 = _adapter(
    "tau2-bench",
    "tau2-bench (airline, retail, telecom, banking)",
    "business",
    "MIT",
    "arXiv:2506.07982",
    2025,
    "pass^k over tau2 trials",
    "Tool-using customer-service agents against an LLM user simulator. Run with the `tau2` CLI; "
    "VietQuant imports its results.json (or results directory) and reports mean reward and "
    "pass^k.",
    homepage="https://github.com/sierra-research/tau2-bench",
    tags=("simulator", "pass^k"),
)
_CRM = _adapter(
    "crmarena-pro",
    "CRMArena-Pro (b2b and b2c)",
    "business",
    "CC-BY-NC-4.0",
    "arXiv:2505.18878",
    2025,
    "task reward (exact match, fuzzy match or privacy rejection)",
    "CRM tasks answered by an agent querying a live Salesforce org. VietQuant exports the "
    "single-turn queries; results come from the CRMArena runner.",
    sources=(
        Source(
            "hf",
            "Salesforce/CRMArenaPro",
            "8c055f5b45f15f7d996ee99277c4d0ea5049c6a8",
            ("tasks_b2b.json", "tasks_b2c.json"),
        ),
    ),
    commercial=False,
    homepage="https://github.com/SalesforceAIResearch/CRMArena",
    tags=("salesforce",),
)
_FINCH = _adapter(
    "finch",
    "Finch (FinWorkBench, 172 finance workflows)",
    "finance",
    "CC-BY-3.0",
    "arXiv:2512.13168",
    2025,
    "workflow pass rate (GPT judge)",
    "Spreadsheet-centred finance and accounting workflows. VietQuant exports the instructions "
    "and file lists; the pass rate comes from the Finch judge's results.xlsx.",
    sources=(
        Source(
            "hf",
            "FinWorkBench/Finch",
            "530700c28f7eb68a66c7753d7857c5be80ca274d",
            ("finch_workflows_test.jsonl",),
        ),
    ),
    homepage="https://github.com/FinWorkBench/Finch",
    tags=("spreadsheets",),
)
_VENDING = _adapter(
    "vending-bench-2",
    "Vending-Bench 2",
    "business",
    "not stated",
    "arXiv:2502.15840",
    2025,
    "final bank balance (USD, start 500)",
    "A year-long vending-machine business simulation. There is no open harness: VietQuant "
    "imports a JSON of final balances (see vietquant.evals.external).",
    homepage="https://andonlabs.com/evals/vending-bench-2",
    tags=("long-horizon", "usd"),
)
_STOCK = _adapter(
    "stockbench",
    "StockBench (20 DJIA stocks, 2025-03 to 2025-06)",
    "finance",
    "Apache-2.0",
    "arXiv:2510.02209",
    2025,
    "cumulative return, max drawdown, Sortino",
    "A backtest of LLM trading agents. Run it with the StockBench repo (Polygon and Finnhub "
    "keys); VietQuant imports its metrics.json.",
    homepage="https://github.com/ChenYXxxx/stockbench",
    tags=("backtest", "return"),
)
_TAC = _adapter(
    "theagentcompany",
    "TheAgentCompany",
    "business",
    "MIT",
    "arXiv:2412.14161",
    2024,
    "task success (all checkpoints) and checkpoint score",
    "175 workplace tasks in a self-hosted company environment (Docker). VietQuant imports the "
    "eval_*.json files the harness writes.",
    homepage="https://github.com/TheAgentCompany/TheAgentCompany",
    tags=("docker", "checkpoints"),
)
_FINGAIA = _adapter(
    "fingaia",
    "FinGAIA (150 public questions, Chinese)",
    "finance",
    "not stated (no licence on the dataset card or the GitHub repository)",
    "arXiv:2507.17186",
    2025,
    "final-answer accuracy",
    "Chinese financial agent questions needing browsing, files, code and audio/video. "
    "VietQuant exports the public questions; accuracy is imported.",
    sources=(
        Source(
            "hf",
            "SUFE-AIFLM-Lab/FinGAIA",
            "432ed048097262522e6101b16a80bbabad8c19c1",
            ("FinGAIA_公开题目.xlsx",),
        ),
    ),
    languages=("zh",),
    homepage="https://github.com/SUFE-AIFLM-Lab/FinGAIA",
    tags=("browsing", "files"),
)

SPECS: tuple[BenchmarkSpec, ...] = (
    _VALS,
    _FSC,
    _WORF,
    _GDPVAL,
    _TAU2,
    _CRM,
    _FINCH,
    _VENDING,
    _STOCK,
    _TAC,
    _FINGAIA,
)

# ---------------------------------------------------------------------- helpers


def _path(raw_dir: Path, spec: BenchmarkSpec, index: int = 0) -> Path:
    path = Path(raw_dir) / spec.sources[0].paths[index]
    if not path.is_file():
        raise EvalError(f"{spec.id}: {path} is missing; fetch the benchmark first")
    return path


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise EvalError(f"{path}: not valid JSON ({exc})") from None


def _split(spec: BenchmarkSpec, split: str, allowed: tuple[str, ...] = ()) -> None:
    ok = allowed or (spec.eval_split,)
    if split not in ok:
        raise EvalError(f"{spec.id}: unknown split {split!r} (have {', '.join(ok)})")


def _lang(text: str) -> str:
    return "zh" if _CJK.search(text) else "en"


def _messages(user: str, system: str | None = None) -> tuple[dict[str, str], ...]:
    out = ({"role": "system", "content": system},) if system else ()
    return (*out, {"role": "user", "content": user})


def _rubric(raw: str) -> list[dict[str, Any]]:
    """The Vals rubric column: JSON, or a Python literal list of dicts (as the HF CSV holds)."""
    import ast

    for parse in (json.loads, ast.literal_eval):
        try:
            value = parse(raw)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, list):
            return [dict(v) for v in value if isinstance(v, dict)]
    raise EvalError("vals rubric is neither JSON nor a list literal")


# ---------------------------------------------------------------------- in-process adapters


def _vals(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _split(_VALS, split)
    text = _path(raw_dir, _VALS).read_text(encoding="utf-8-sig")
    for row in csv.DictReader(io.StringIO(text, newline="")):
        question = (row.get("Question") or "").strip()
        answer = (row.get("Answer") or "").strip()
        if not question or not answer:
            continue
        iid = item_id(_VALS.id, question)
        yield EvalItem(
            id=iid,
            benchmark=_VALS.id,
            split=split,
            messages=_messages(question, _VALS_SYSTEM),
            target=Target(
                "judge",
                answer,
                meta={
                    "judge_kind": "vals",
                    "reference": answer,
                    "rubric": _rubric(row.get("Rubric") or "[]"),
                },
            ),
            group=iid,
            meta={
                "question_type": (row.get("Question Type") or "").strip(),
                "expert_time_mins": (row.get("Expert time (mins)") or "").strip(),
                "mode": "closed-book",
                "note": "closed-book; the official harness uses tools",
            },
        )


def _finsearchcomp(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _split(_FSC, split, ("test", "realtime", "all"))
    rows = _json(_path(raw_dir, _FSC))
    if not isinstance(rows, list):
        raise EvalError("finsearchcomp: expected a JSON list of rows")
    interned: dict[str, str] = {}

    def keep(text: str) -> str:  # the judge prompts repeat across items; share one copy
        return interned.setdefault(text, text)

    for row in rows:
        label = str(row.get("label", ""))
        timely = label.startswith("Time-Sensitive")
        if (split == "test" and timely) or (split == "realtime" and not timely):
            continue
        prompt = str(row["prompt"]).strip()
        reference = str(row.get("response_reference", ""))
        meta: dict[str, Any] = {
            "judge_kind": "finsearchcomp",
            "reference": reference,
            "judge_system": keep(str(row["judge_system_prompt"])),
            "judge_template": keep(str(row["judge_prompt_template"])),
        }
        if row.get("ground_truth"):
            meta["ground_truth"] = str(row["ground_truth"])
        iid = item_id(_FSC.id, str(row["prompt_id"]))
        yield EvalItem(
            id=iid,
            benchmark=_FSC.id,
            split=split,
            messages=_messages(prompt, _FSC_SYSTEM),
            target=Target("judge", reference, meta=meta),
            group=iid,
            lang=_lang(prompt),
            meta={
                "prompt_id": str(row["prompt_id"]),
                "label": label,
                "region": "Greater China" if "Greater China" in label else "Global",
                "time_sensitive": timely,
                "date": str(row.get("time") or ""),
                "mode": "closed-book",
            },
        )


def _worfbench(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _split(_WORF, split)
    for index in range(len(_WORF.sources[0].paths)):
        rows = _json(_path(raw_dir, _WORF, index))
        if not isinstance(rows, list):
            raise EvalError("worfbench: expected a JSON list of rows")
        for row in rows:
            turns = row["conversations"]
            gold = graph.parse_workflow(turns[-1]["content"])
            if gold is None:
                raise EvalError(f"worfbench: gold workflow of {row.get('id')} does not parse")
            prompt = tuple({"role": t["role"], "content": t["content"]} for t in turns[:-1])
            iid = item_id(_WORF.id, str(row["id"]))
            yield EvalItem(
                id=iid,
                benchmark=_WORF.id,
                split=split,
                messages=prompt,
                target=Target("graph_f1", gold),
                group=iid,
                meta={
                    "source": str(row.get("source", "")),
                    "category": row.get("category"),
                    "worf_id": str(row["id"]),
                },
            )


# ---------------------------------------------------------------------- adapter-tier items


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    """Rows of a landed ``rows/<config>/<split>.jsonl`` (plain rows or datasets-server
    ``{"row_idx", "row"}`` wrappers)."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise EvalError(f"{path}:{number}: not valid JSON") from None
            if isinstance(row.get("row"), dict):
                row = row["row"]
            yield row


def _gdpval(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _split(_GDPVAL, split)
    path = Path(raw_dir) / "rows" / "default" / "train.jsonl"
    if not path.is_file():
        raise EvalError(f"gdpval-finance: {path} is missing; fetch the benchmark first")
    for row in _rows(path):
        if row.get("sector") != "Finance and Insurance":
            continue
        rubric = row.get("rubric_json")
        if isinstance(rubric, str):
            try:
                rubric = json.loads(rubric)
            except ValueError:
                pass
        iid = item_id(_GDPVAL.id, str(row["task_id"]))
        yield EvalItem(
            id=iid,
            benchmark=_GDPVAL.id,
            split=split,
            messages=_messages(str(row["prompt"])),
            target=Target("judge", None, meta={"judge_kind": "generic", "rubric": rubric}),
            group=iid,
            meta={
                "task_id": str(row["task_id"]),
                "sector": row["sector"],
                "occupation": row.get("occupation", ""),
                "reference_files": list(row.get("reference_files") or []),
                "reference_file_urls": list(row.get("reference_file_urls") or []),
                "reference_file_hf_uris": list(row.get("reference_file_hf_uris") or []),
            },
        )


def _crm(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _split(_CRM, split)
    for index, org in enumerate(("b2b", "b2c")):
        rows = _json(_path(raw_dir, _CRM, index))
        if not isinstance(rows, list):
            raise EvalError("crmarena-pro: expected a JSON list of tasks")
        for row in rows:
            iid = item_id(_CRM.id, org, row["idx"])
            answer = row.get("answer")
            yield EvalItem(
                id=iid,
                benchmark=_CRM.id,
                split=split,
                messages=_messages(str(row["query"])),
                target=Target(
                    "judge",
                    answer,
                    meta={
                        "judge_kind": "generic",
                        "reference": json.dumps(answer, ensure_ascii=False),
                        "reward_metric": row.get("reward_metric"),
                    },
                ),
                group=iid,
                meta={
                    "org": org,
                    "idx": row["idx"],
                    "task": row.get("task", ""),
                    "reward_metric": row.get("reward_metric"),
                    "persona": row.get("persona", ""),
                    "context": row.get("metadata", {}),
                },
            )


def _finch(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _split(_FINCH, split)
    with _path(raw_dir, _FINCH).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = str(row["instruction_en"]).strip()
            if row.get("task_constraints"):
                prompt += "\n\n" + str(row["task_constraints"]).strip()
            iid = item_id(_FINCH.id, str(row["id"]))
            outputs = row.get("reference_outputs") or {}
            yield EvalItem(
                id=iid,
                benchmark=_FINCH.id,
                split=split,
                messages=_messages(prompt),
                target=Target(
                    "judge",
                    None,
                    meta={"judge_kind": "generic", "reference": outputs.get("text", "")},
                ),
                group=iid,
                meta={
                    "finch_id": str(row["id"]),
                    "task_type": row.get("task_type", ""),
                    "business_type": row.get("business_type", ""),
                    "source_files": list(row.get("source_files") or []),
                    "source_file_urls": list(row.get("source_files_urls") or []),
                    "reference_files": list(outputs.get("files") or []),
                    "reference_file_urls": list(row.get("reference_file_urls") or []),
                },
            )


def _fingaia(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    from vietquant.evals.external import read_xlsx_rows

    _split(_FINGAIA, split)
    for row in read_xlsx_rows(_path(raw_dir, _FINGAIA).read_bytes()):
        question = row.get("题目", "").strip()
        if not question:
            continue
        number = row.get("序号", "").strip()
        answer = row.get("标准答案", "").strip()
        iid = item_id(_FINGAIA.id, number, question)
        yield EvalItem(
            id=iid,
            benchmark=_FINGAIA.id,
            split=split,
            messages=_messages(question),
            target=Target("judge", answer, meta={"judge_kind": "generic", "reference": answer}),
            group=iid,
            lang="zh",
            meta={
                "number": number,
                "industry": row.get("行业", "").strip(),
                "level": row.get("难度等级", "").strip(),
                "attachment": row.get("题目文件", "").strip(),
            },
        )


ADAPTERS: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {
    "vals-finance-agent": _vals,
    "finsearchcomp": _finsearchcomp,
    "worfbench": _worfbench,
    "gdpval-finance": _gdpval,
    "crmarena-pro": _crm,
    "finch": _finch,
    "fingaia": _fingaia,
}
