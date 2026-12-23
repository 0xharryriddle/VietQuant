"""Export tasks to, and import results from, outside harnesses (adapter-tier benchmarks).

Some benchmarks need an environment VietQuant does not run (a CRM org, a user simulator, a
Docker company, office-file graders).  For those, :func:`export_tasks` writes the public tasks as
JSONL for the harness, and :func:`import_result` reads what the harness produced into a
``vietquant.evals.result/1`` document with ``runner: "external:<harness>"``, so the number lands
on the same leaderboard and comparisons.  Standard library only.

Formats read (verified against each harness's source unless marked):

``tau2-bench`` (``external:tau2``)
    ``results.json`` of ``tau2 run`` (a file, or the directory of the ``dir`` format with a
    ``simulations/`` folder): ``info.agent_info.llm``, ``info.environment_info.domain_name``,
    ``simulations[].{task_id, trial, termination_reason, reward_info.reward}``.  Infrastructure
    errors are dropped as tau2 does; every task is cut to the smallest trial count; success is
    reward within 1e-6 of 1.  Besides the usual metrics, ``metrics["pass^k"]`` holds
    ``C(c,k)/C(n,k)`` averaged over tasks for k = 1..n.
``crmarena-pro`` (``external:crmarena``)
    ``results_*.json`` files of ``run_tasks.py`` (a file or a directory searched recursively):
    lists of ``{task_id, task_type, reward, gt_answer, ...}``.  A ``b2b`` or ``b2c`` path part
    names the org, which is how items match the exported task ids.
``finch`` (``external:finch``)
    ``results.xlsx`` of ``call_gpt_judge.py`` (sheet ``Results``; columns ``task_id``, ``score``
    0/1, ``completeness``, ``correctness``, ``over_edit_avoidance``, ``readability``); also the
    same columns as CSV, JSON or JSONL.  ``<model>::<id>`` task ids are filtered by ``model``.
``theagentcompany`` (``external:theagentcompany``)
    The ``eval_<task>.json`` files of the harness (a directory searched recursively, or one
    file): ``final_score.{total, result}``.  The headline is the share of tasks completed in
    full; ``metrics["score"]`` is the harness's checkpoint score, ``metrics["partial_credit"]``
    the mean ``result/total``.
``stockbench`` (``external:stockbench``)
    ``metrics.json`` of a backtest run (a file, a run directory, or a directory of runs):
    ``cum_return``, ``max_drawdown``, ``sortino``.  Each run is one sample of one item; the
    headline is the share of runs with a positive return, the native numbers are in
    ``metrics["native"]``.

Formats VietQuant defines (the harness has no published output file; unverified against any
tool, so a small converter may be needed):

``gdpval-finance`` (``external:gdpval``)
    JSON ``{"results": [{"task_id", "outcome": "win" | "tie" | "loss"}]}`` (a bare list or JSONL
    also works; ``"score"`` in [0, 1] replaces ``outcome``).  A win or tie scores 1, so the mean
    is the win-or-tie rate; ``metrics["win_rate"]`` counts wins alone.  Ids are the GDPval
    ``task_id`` or the exported item id.
``vending-bench-2`` (``external:vending-bench``)
    JSON ``{"runs": [{"final_balance": 1234.5}]}``, a list of such objects or of numbers.  The
    start balance is 500 USD; the headline is the share of runs ending above it, the balances
    are in ``metrics["native"]``.
``fingaia`` (``external:fingaia``)
    JSON/JSONL/CSV rows ``{"id": <exported item id>, "correct": true | false}`` (or ``"score"``).

Non-fraction native metrics (money, returns) are kept under ``metrics["native"]`` so that
``mean`` stays a share in [0, 1] and macro averages stay meaningful.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _json_lines
from vietquant.evalbench.runners import model_name
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Target, item_id

__all__ = ["HARNESSES", "export_tasks", "import_result", "read_xlsx_rows"]

SUCCESS_TOL = 1e-6
VENDING_START = 500.0

# ---------------------------------------------------------------------- file readers

_REF = re.compile(r"^([A-Z]+)(\d+)$")


def read_xlsx_rows(body: bytes, sheet: str | None = None) -> list[dict[str, str]]:
    """Rows of an xlsx sheet (default: the first visible) keyed by the header row's text."""
    from vietquant.adapters.base import AdapterError
    from vietquant.macro.providers._common import Workbook, col_index

    try:
        cells = Workbook(body, "xlsx").sheet(sheet)
    except AdapterError as exc:
        raise EvalError(str(exc)) from None
    grid: dict[int, dict[int, str]] = defaultdict(dict)
    for ref, text in cells.items():
        match = _REF.match(ref)
        if match:
            grid[int(match.group(2))][col_index(match.group(1))] = text
    if not grid:
        return []
    header_row = min(grid)
    header = {c: t.strip() for c, t in grid[header_row].items() if t.strip()}
    return [
        {name: grid[r].get(c, "") for c, name in header.items()}
        for r in sorted(grid)
        if r != header_row
    ]


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise EvalError(f"{path}: cannot read JSON ({exc})") from None


def _read_rows(path: Path, *, sheet: str | None = None) -> list[dict[str, Any]]:
    """Rows of a ``.json`` (list or ``{"results"|"rows"|"runs": [...]}``), ``.jsonl``, ``.csv`` or
    ``.xlsx`` file."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".xlsx":
            return list(read_xlsx_rows(path.read_bytes(), sheet))
        if suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))
        if suffix == ".jsonl":
            return [json.loads(line) for _, line in _json_lines(path.read_text(encoding="utf-8"))]
    except (ValueError, OSError) as exc:
        raise EvalError(f"{path}: cannot read rows ({exc})") from None
    doc = _read_json(path)
    if isinstance(doc, Mapping):
        for key in ("results", "rows", "runs", "tasks"):
            if isinstance(doc.get(key), list):
                doc = doc[key]
                break
    if not isinstance(doc, list):
        raise EvalError(f"{path}: expected a list of rows or an object with a 'results' list")
    return doc


def _files(path: Path, pattern: str) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise EvalError(f"{path}: no such file or directory")
    found = sorted(path.rglob(pattern))
    if not found:
        raise EvalError(f"{path}: no {pattern} files found")
    return found


def _sha(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(p.name.encode())
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def _number(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise EvalError(f"{what}: {value!r} is not a number") from None
    if not math.isfinite(number):
        raise EvalError(f"{what}: {value!r} is not finite")
    return number


# ---------------------------------------------------------------------- parsed runs


class _Parsed:
    """Samples by task id plus what the harness reported besides the headline."""

    def __init__(self, harness: str) -> None:
        self.harness = harness
        self.samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.order: dict[str, list[float]] = defaultdict(list)  # sort key per sample
        self.settings: dict[str, Any] = {}
        self.extra: dict[str, Any] = {}
        self.usage: dict[str, float] = {}
        self.errors: list[str] = []
        self.sources: list[Path] = []

    def add(
        self,
        task: str,
        score: float,
        *,
        read: str | None = None,
        detail: str = "",
        trial: float = 0.0,
    ) -> None:
        if not 0.0 <= score <= 1.0:
            raise EvalError(f"{task}: score {score} is outside [0, 1]")
        row: dict[str, Any] = {
            "response": "",
            "score": float(score),
            "read": read,
            "label": None,
            "tokens": 0,
        }
        if detail:
            row["detail"] = detail
        self.samples[task].append(row)
        self.order[task].append(trial)


# ---------------------------------------------------------------------- tau2


def _tau2_simulations(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_path = path / "results.json" if path.is_dir() else path
    meta = _read_json(meta_path)
    if not isinstance(meta, dict):
        raise EvalError(f"{meta_path}: not a tau2 results file")
    sims = meta.get("simulations")
    sim_dir = meta_path.parent / "simulations"
    if not sims and sim_dir.is_dir():  # the `dir` storage format
        sims = [_read_json(p) for p in sorted(sim_dir.glob("*.json"))]
    if not isinstance(sims, list) or not sims:
        raise EvalError(f"{meta_path}: no simulations (is this a tau2 results.json?)")
    return meta, sims


def _parse_tau2(path: Path) -> _Parsed:
    meta, sims = _tau2_simulations(path)
    info = meta.get("info") or {}
    domain = str((info.get("environment_info") or {}).get("domain_name") or "tau2")
    out = _Parsed("tau2")
    out.sources = [path / "results.json" if path.is_dir() else path]
    agent = info.get("agent_info") or {}
    user = info.get("user_info") or {}
    out.settings = {
        "domain": domain,
        "agent_llm": agent.get("llm"),
        "user_llm": user.get("llm"),
        "num_trials": info.get("num_trials"),
        "max_steps": info.get("max_steps"),
    }
    dropped = 0
    cost = 0.0
    for sim in sims:
        if sim.get("termination_reason") == "infrastructure_error":
            dropped += 1
            continue
        reward = (sim.get("reward_info") or {}).get("reward")
        if reward is None:
            raise EvalError(f"simulation {sim.get('id')}: no reward_info.reward")
        reward = _number(reward, f"simulation {sim.get('id')} reward")
        cost += float(sim.get("agent_cost") or 0.0)
        out.add(
            f"{domain}:{sim['task_id']}",
            min(max(reward, 0.0), 1.0),
            read=str(sim.get("termination_reason") or ""),
            trial=float(sim.get("trial") or 0),
        )
    if dropped:
        out.errors.append(f"{dropped} infrastructure-error simulation(s) excluded")
    out.usage["agent_cost_usd"] = cost
    if not out.samples:
        raise EvalError("every tau2 simulation ended in an infrastructure error")

    def extra(samples: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
        n = min(len(v) for v in samples.values())
        wins = {
            t: sum(1 for s in v[:n] if s["score"] >= 1 - SUCCESS_TOL) for t, v in samples.items()
        }
        return {
            "pass^k": {
                str(k): sum(math.comb(c, k) / math.comb(n, k) for c in wins.values()) / len(wins)
                for k in range(1, n + 1)
            }
        }

    out.extra["post"] = extra
    return out


# ---------------------------------------------------------------------- CRMArena


def _parse_crm(path: Path) -> _Parsed:
    from vietquant.evals.benchmarks.agentic import _CRM

    out = _Parsed("crmarena")
    out.sources = _files(path, "results_*.json")
    for file in out.sources:
        parts = {p.lower() for p in file.parts}
        org = "b2b" if "b2b" in parts else "b2c" if "b2c" in parts else None
        interactive = "interactive-true" in file.name.lower()
        out.settings.setdefault("interactive", interactive)
        rows = _read_json(file)
        if not isinstance(rows, list):
            raise EvalError(f"{file}: expected a list of task results")
        for row in rows:
            try:
                task_id = row["task_id"]
                reward = _number(row["reward"], f"{file.name} task {task_id} reward")
            except (KeyError, TypeError):
                raise EvalError(f"{file}: a result lacks task_id or reward") from None
            ident = (
                item_id(_CRM.id, org, task_id) if org else f"{row.get('task_type', '')}:{task_id}"
            )
            out.add(ident, min(max(reward, 0.0), 1.0), read=str(row.get("task_type") or ""))
    if not out.samples:
        raise EvalError(f"{path}: no task results")
    return out


# ---------------------------------------------------------------------- Finch


def _parse_finch(path: Path, model: str) -> _Parsed:
    from vietquant.evals.benchmarks.agentic import _FINCH

    out = _Parsed("finch")
    if path.is_dir():
        found = sorted([*path.rglob("results.xlsx"), *path.rglob("results.csv")])
        if not found:
            raise EvalError(f"{path}: no results.xlsx found")
        files = found
    else:
        files = [path]
    out.sources = files
    rows: list[dict[str, Any]] = []
    for file in files:
        rows.extend(_read_rows(file, sheet="Results" if file.suffix == ".xlsx" else None))
    prefixes = {
        str(r.get("task_id", "")).partition("::")[0]
        for r in rows
        if "::" in str(r.get("task_id", ""))
    }
    if prefixes:
        if model in prefixes:
            keep = f"{model}::"
        elif len(prefixes) == 1:
            keep = f"{next(iter(prefixes))}::"
        else:
            names = ", ".join(sorted(prefixes))
            raise EvalError(f"results hold several models ({names}); name one as the model")
        rows = [r for r in rows if str(r.get("task_id", "")).startswith(keep)]
    for row in rows:
        raw_id = str(row.get("task_id", "")).partition("::")[2] or str(row.get("task_id", ""))
        if not raw_id:
            continue
        raw = row.get("score")
        if raw in (None, ""):
            out.errors.append(f"{raw_id}: the judge returned no score")
            score = 0.0
        else:
            score = _number(raw, f"task {raw_id} score")
            if score not in (0.0, 1.0):
                raise EvalError(f"task {raw_id}: score {raw!r} is not 0 or 1")
        parts = [
            f"{k}={row[k]}"
            for k in ("completeness", "correctness", "over_edit_avoidance", "readability")
            if row.get(k) not in (None, "")
        ]
        out.add(item_id(_FINCH.id, raw_id), score, detail=", ".join(parts))
    if not out.samples:
        raise EvalError(f"{path}: no scored tasks")
    out.settings["judge_model"] = next(
        (str(r["model"]) for r in rows if r.get("model") not in (None, "")), None
    )
    return out


# ---------------------------------------------------------------------- TheAgentCompany


def _parse_tac(path: Path) -> _Parsed:
    out = _Parsed("theagentcompany")
    out.sources = _files(path, "eval_*.json")
    partial: list[float] = []
    official: list[float] = []
    for file in out.sources:
        match = re.fullmatch(r"eval_(.+)\.json", file.name)
        task = match.group(1) if match else file.stem
        final = (_read_json(file) or {}).get("final_score") or {}
        total = int(final.get("total", 0))
        result = int(final.get("result", 0))
        if total <= 0:
            out.errors.append(f"{task}: no checkpoints in final_score")
            out.add(task, 0.0, read="0/0")
            partial.append(0.0)
            official.append(0.0)
            continue
        out.add(task, 1.0 if result == total else 0.0, read=f"{result}/{total}")
        partial.append(result / total)
        official.append(result / total * 0.5 + (result // total) * 0.5)
    out.extra["native"] = {
        "score": sum(official) / len(official),
        "partial_credit": sum(partial) / len(partial),
    }
    out.extra["flat"] = dict(out.extra["native"])
    return out


# ---------------------------------------------------------------------- StockBench


def _stock_runs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    found = sorted(path.rglob("metrics.json"))
    if not found:
        raise EvalError(f"{path}: no metrics.json found")
    return found


def _parse_stockbench(path: Path) -> _Parsed:
    out = _Parsed("stockbench")
    out.sources = _stock_runs(path)
    native: dict[str, list[float]] = defaultdict(list)
    for number, file in enumerate(out.sources):
        doc = _read_json(file)
        if not isinstance(doc, dict) or "cum_return" not in doc:
            raise EvalError(f"{file}: not a StockBench metrics.json (no cum_return)")
        ret = _number(doc["cum_return"], f"{file} cum_return")
        out.add(
            "backtest",
            1.0 if ret > 0 else 0.0,
            read=f"{ret:+.6f}",
            detail=f"run {file.parent.name}",
            trial=float(number),
        )
        for key in ("cum_return", "max_drawdown", "sortino"):
            if doc.get(key) is not None:
                native[key].append(_number(doc[key], f"{file} {key}"))
        config = file.parent / "config.json"
        if config.is_file():
            out.settings.setdefault("config", _read_json(config).get("backtest", {}))
    out.extra["native"] = {f"mean_{k}": sum(v) / len(v) for k, v in native.items()}
    return out


# ---------------------------------------------------------------------- minimal formats


def _truthy(value: Any, what: str) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str) and value.strip().lower() in {"true", "yes", "correct", "pass"}:
        return 1.0
    if isinstance(value, str) and value.strip().lower() in {"false", "no", "incorrect", "fail"}:
        return 0.0
    score = _number(value, what)
    if not 0.0 <= score <= 1.0:
        raise EvalError(f"{what}: {value!r} is outside [0, 1]")
    return score


def _parse_gdpval(path: Path) -> _Parsed:
    from vietquant.evals.benchmarks.agentic import _GDPVAL

    out = _Parsed("gdpval")
    out.sources = [path]
    wins = ties = total = 0
    for row in _read_rows(path):
        raw = row.get("task_id") or row.get("id")
        if not raw:
            raise EvalError(f"{path}: a result has no task_id")
        ident = str(raw) if str(raw).startswith(f"{_GDPVAL.id}_") else item_id(_GDPVAL.id, str(raw))
        outcome = str(row.get("outcome", "")).strip().lower()
        if outcome in {"win", "tie", "loss"}:
            out.add(ident, 0.0 if outcome == "loss" else 1.0, read=outcome)
            wins += outcome == "win"
            ties += outcome == "tie"
        elif "score" in row:
            score = _truthy(row["score"], f"task {raw} score")
            out.add(ident, score)
            wins += score >= 1.0
        else:
            raise EvalError(f"task {raw}: needs 'outcome' (win/tie/loss) or 'score'")
        total += 1
    if not total:
        raise EvalError(f"{path}: no results")
    out.extra["native"] = {"win_rate": wins / total, "tie_rate": ties / total}
    return out


def _parse_vending(path: Path) -> _Parsed:
    out = _Parsed("vending-bench")
    out.sources = [path]
    balances: list[float] = []
    for number, row in enumerate(_read_rows(path)):
        if isinstance(row, Mapping):
            raw = next(
                (row[k] for k in ("final_balance", "net_worth", "balance") if k in row), None
            )
        else:
            raw = row
        if raw is None:
            raise EvalError(f"{path}: run {number} has no final_balance")
        balance = _number(raw, f"run {number} final_balance")
        balances.append(balance)
        out.add(
            "vending-bench-2",
            1.0 if balance > VENDING_START else 0.0,
            read=f"{balance:.2f}",
            trial=float(number),
        )
    if not balances:
        raise EvalError(f"{path}: no runs")
    out.settings["start_balance_usd"] = VENDING_START
    out.extra["native"] = {
        "mean_final_balance_usd": sum(balances) / len(balances),
        "best_final_balance_usd": max(balances),
        "worst_final_balance_usd": min(balances),
    }
    return out


def _parse_fingaia(path: Path) -> _Parsed:
    out = _Parsed("fingaia")
    out.sources = [path]
    for row in _read_rows(path):
        ident = row.get("id")
        if not ident:
            raise EvalError(f"{path}: a result has no id (use the id of the exported task)")
        raw = row["correct"] if "correct" in row else row.get("score")
        if raw is None:
            raise EvalError(f"task {ident}: needs 'correct' or 'score'")
        out.add(str(ident), _truthy(raw, f"task {ident}"))
    if not out.samples:
        raise EvalError(f"{path}: no results")
    return out


_HEADLINE = {
    "theagentcompany": "share of tasks with every checkpoint passed",
    "stockbench": "share of runs with a positive cumulative return",
    "vending-bench-2": "share of runs ending above the 500 USD start",
}

HARNESSES: dict[str, tuple[str, Callable[..., _Parsed]]] = {
    "tau2-bench": ("external:tau2", lambda path, model: _parse_tau2(path)),
    "crmarena-pro": ("external:crmarena", lambda path, model: _parse_crm(path)),
    "finch": ("external:finch", _parse_finch),
    "theagentcompany": ("external:theagentcompany", lambda path, model: _parse_tac(path)),
    "stockbench": ("external:stockbench", lambda path, model: _parse_stockbench(path)),
    "gdpval-finance": ("external:gdpval", lambda path, model: _parse_gdpval(path)),
    "vending-bench-2": ("external:vending-bench", lambda path, model: _parse_vending(path)),
    "fingaia": ("external:fingaia", lambda path, model: _parse_fingaia(path)),
}


# ---------------------------------------------------------------------- result document


def import_result(
    spec: BenchmarkSpec,
    path: Path | str,
    model: str,
    *,
    label: str | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    """Read the output of ``spec``'s harness at ``path`` into a ``vietquant.evals.result/1``
    document (``runner`` is ``external:<harness>``).  ``model`` names the assessed model."""
    from vietquant.evals import report

    if spec.id not in HARNESSES:
        raise EvalError(
            f"{spec.id}: no external result format; supported: {', '.join(sorted(HARNESSES))}"
        )
    if not model.strip():
        raise EvalError("model must not be empty")
    runner, parse = HARNESSES[spec.id]
    source = Path(path)
    if not source.exists():
        raise EvalError(f"{source}: no such file or directory")
    parsed = parse(source, model)

    n = min(len(v) for v in parsed.samples.values())
    samples: dict[str, list[dict[str, Any]]] = {}
    for task, rows in parsed.samples.items():
        ordered = sorted(zip(parsed.order[task], range(len(rows)), rows, strict=True))
        samples[task] = [row for _, _, row in ordered][:n]
    ids = sorted(samples)
    stubs = [EvalItem(i, spec.id, spec.eval_split, (), Target("judge", None), group=i) for i in ids]
    metrics = report.compute_metrics(stubs, samples)
    post = parsed.extra.get("post")
    if post:
        metrics.update(post(samples))
    if parsed.extra.get("native"):
        metrics["native"] = parsed.extra["native"]
    metrics.update(parsed.extra.get("flat", {}))
    metrics["unit"] = "fraction"
    metrics["headline"] = _HEADLINE.get(spec.id, spec.metric)

    sha = hashlib.sha256(
        json.dumps([spec.id, ids], separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    settings: dict[str, Any] = {
        "temperature": None,
        "top_p": None,
        "max_tokens": None,
        "seed": None,
    }
    settings.update({k: v for k, v in parsed.settings.items() if v is not None})
    settings["n"] = n
    source_sha = _sha(parsed.sources)
    name = label or model_name(model)
    body = json.dumps(
        {
            "items_sha256": sha,
            "model": name,
            "runner": runner,
            "settings": settings,
            "source_sha256": source_sha,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return {
        "schema": report.RESULT_SCHEMA,
        "benchmark": spec.id,
        "spec": spec.to_dict(),
        "split": spec.eval_split,
        "items_sha256": sha,
        "model": model,
        "label": name,
        "runner": runner,
        "settings": settings,
        "date": date or datetime.now(UTC).date().isoformat(),
        "config_hash": hashlib.sha256(body.encode()).hexdigest(),
        "samples": samples,
        "metrics": metrics,
        "n_items": len(ids),
        "missing": 0,
        "errors": sorted(parsed.errors),
        "usage": dict(parsed.usage),
        "external": {
            "harness": runner.partition(":")[2],
            "files": sorted(p.name for p in parsed.sources),
            "source_sha256": source_sha,
        },
    }


# ---------------------------------------------------------------------- export


def _export_rows(items: Iterable[EvalItem], with_target: bool) -> Iterator[dict[str, Any]]:
    for item in items:
        row = item.to_dict(with_target=with_target)
        row["meta"] = dict(item.meta)
        yield row


def export_tasks(
    spec: BenchmarkSpec,
    out: Path | str,
    *,
    items: Iterable[EvalItem] | None = None,
    with_target: bool = False,
) -> Path:
    """Write the tasks of ``spec`` as JSONL for an outside harness and return its path.

    ``out`` is a ``.jsonl`` file or a directory (then ``<id>.jsonl`` inside).  Each row has the
    item ``id`` (the id to use when importing results), ``messages``, ``lang`` and ``meta`` (file
    lists, task types, ...).  References and rubrics are left out unless ``with_target``.  A
    ``<name>.manifest.json`` next to it records the licence, source revisions and row count.
    ``items`` defaults to the cached public data (:func:`vietquant.evals.fetch.load_items`).
    """
    if items is None:
        if not spec.sources:
            raise EvalError(
                f"{spec.id} has no public task data to export; run its harness"
                f" ({spec.homepage}) and import the results"
            )
        from vietquant.evals.fetch import load_items

        items = load_items(spec.id)
    target = Path(out)
    if target.suffix.lower() != ".jsonl":
        target = target / f"{spec.id}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    digest = hashlib.sha256()
    tmp = target.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in _export_rows(items, with_target):
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            handle.write(line)
            digest.update(line.encode())
            count += 1
    if not count:
        tmp.unlink()
        raise EvalError(f"{spec.id}: no tasks to export")
    tmp.replace(target)
    manifest = {
        "benchmark": spec.id,
        "title": spec.title,
        "license": spec.license,
        "commercial": spec.commercial,
        "rows": count,
        "sha256": digest.hexdigest(),
        "with_target": with_target,
        "sources": [{"kind": s.kind, "repo": s.repo, "revision": s.revision} for s in spec.sources],
    }
    manifest_path = target.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target
