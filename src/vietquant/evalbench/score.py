"""Grade responses, summarise with bootstrap confidence intervals, write result files and cards.

Scores are means of per-item scores in [0, 1] from :func:`vietquant.training.verify.check` under
the task set's scorer policy (``answer/1`` for ``v1``, ``answer/2`` for ``v2``).  An item without
a response scores 0 and is counted in ``missing``.  Confidence intervals are percentile bootstrap
intervals that resample whole *problems* (the Vietnamese and English versions of one problem stay
together, since they share inputs), so they are wider than item-level intervals and honest about
the paired design.  The bootstrap seed is fixed and recorded; equal inputs give equal results.

A result file (``vietquant.evalbench.result/1``) holds the task-set hash, the scorer policy, the
model name, the run configuration and its hash, the date of the run *as recorded by the caller*
(never part of the hash), the scores by category, language and both, and the score of every item.
A ``v2`` result also holds ``task_set.family_overlap``: how many answered items belong to a family
of VietQuant's training bank (their inputs are held out of every training recipe).  A result
without ``scorer_policy`` was written before policies were recorded and was graded by
``answer/1``.  The optional ``training_relation`` says whether the evaluated model was trained
or tuned on VietQuant's training bank (``"bank"``: in-domain on the items of a bank family) or
not (``"none"``); the person who ran the evaluation states it, cards and leaderboards show it,
and a result without it says nothing either way.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from vietquant.card import Cost, Metric, ResearchCard
from vietquant.evalbench.tasks import CATEGORIES, BenchError, Item, TaskSet
from vietquant.training.records import LANGS
from vietquant.training.verify import POLICIES, check

__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "RESULT_SCHEMA",
    "TRAINING_RELATIONS",
    "Graded",
    "bootstrap_ci",
    "config_hash",
    "grade",
    "load_result",
    "make_card",
    "make_result",
    "result_policy",
    "validate_result",
]

RESULT_SCHEMA = "vietquant.evalbench.result/1"
#: Values of a result's optional ``training_relation`` (see the module docstring).
TRAINING_RELATIONS = ("bank", "none")
BOOTSTRAP_SEED = 20_260_607
BOOTSTRAP_RESAMPLES = 2_000
_LEVEL = 0.95


@dataclass(frozen=True)
class Graded:
    id: str
    score: float
    extracted: str | None
    reason: str
    answered: bool  # a response was supplied (it may still hold no final answer)
    policy: str  # the scorer policy that graded it


def grade(items: Iterable[Item], responses: Mapping[str, str], *, policy: str) -> list[Graded]:
    """Score ``responses`` (id to text) against ``items`` under scorer ``policy`` (the task
    set's :attr:`~vietquant.evalbench.tasks.TaskSet.policy`); absent responses score 0."""
    if policy not in POLICIES:
        raise BenchError(f"scorer policy must be one of {', '.join(POLICIES)}, got {policy!r}")
    out: list[Graded] = []
    for item in items:
        if item.id not in responses:
            out.append(Graded(item.id, 0.0, None, "no response", False, policy))
            continue
        text = responses[item.id]
        if not isinstance(text, str):
            raise BenchError(f"response for {item.id}: expected text")
        verdict = check(item.answer, text, policy=policy)
        out.append(Graded(item.id, verdict.score, verdict.extracted, verdict.reason, True, policy))
    return out


def result_policy(result: Mapping[str, Any]) -> str:
    """The scorer policy of a result document (``answer/1`` when it predates the field)."""
    return str(result.get("scorer_policy", "answer/1"))


def bootstrap_ci(
    groups: Sequence[tuple[float, int]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = _LEVEL,
) -> tuple[float, float]:
    """Percentile CI of the mean score when whole groups are resampled.

    ``groups`` holds ``(score sum, item count)`` per problem; the statistic of a resample is the
    total score over the total count.  A single group has no spread and gives ``(mean, mean)``.
    """
    if not groups:
        raise BenchError("cannot compute a confidence interval over zero items")
    if not 0 < level < 1 or n_resamples < 100:
        raise BenchError("level must be in (0, 1) and n_resamples at least 100")
    rng = random.Random(seed)
    k = len(groups)
    sums = [g[0] for g in groups]
    counts = [g[1] for g in groups]
    means = []
    for _ in range(n_resamples):
        picks = rng.choices(range(k), k=k)
        total = sum(sums[i] for i in picks)
        size = sum(counts[i] for i in picks)
        means.append(total / size)
    means.sort()
    lo = int(((1 - level) / 2) * n_resamples)
    hi = min(n_resamples - 1, int((1 - (1 - level) / 2) * n_resamples))
    return means[lo], means[hi]


def _summary(
    rows: Sequence[tuple[Item, Graded]], n_resamples: int, seed: int
) -> dict[str, float | int]:
    by_group: dict[str, list[float]] = defaultdict(list)
    for item, graded in rows:
        by_group[item.group].append(graded.score)
    total = sum(g.score for _, g in rows)
    mean = total / len(rows)
    groups = [(sum(v), len(v)) for v in by_group.values()]
    lo, hi = bootstrap_ci(groups, n_resamples=n_resamples, seed=seed)
    return {
        "mean": round(mean, 6),
        "ci_low": round(min(lo, mean), 6),
        "ci_high": round(max(hi, mean), 6),
        "n": len(rows),
    }


def config_hash(
    full: TaskSet, selection: TaskSet, *, model: str, runner: str, run: Mapping[str, Any]
) -> str:
    """Hash of what a result depends on: the items answered, the model, the runner settings.

    The date of the run, the machine and the credentials are not part of it."""
    body = {
        "task_set": full.version,
        "task_set_sha256": full.sha256,
        "subset_sha256": selection.subset_sha256(),
        "model": model,
        "runner": runner,
        "run": dict(run),
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_result(
    selection: TaskSet,
    graded: Sequence[Graded],
    *,
    model: str,
    runner: str,
    run: Mapping[str, Any],
    run_date: str,
    full: TaskSet,
    errors: Sequence[str] = (),
    usage: Mapping[str, int] | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    training_relation: str | None = None,
    cut_off: int = 0,
) -> dict[str, Any]:
    """The result document of one run over ``selection`` (a subset of ``full``);
    ``training_relation`` is recorded when given (one of :data:`TRAINING_RELATIONS`), and
    ``cut_off``, the number of replies that stopped at the token limit, when there are any."""
    if not model.strip():
        raise BenchError("model name must not be empty")
    if training_relation is not None and training_relation not in TRAINING_RELATIONS:
        raise BenchError(
            f"training relation must be one of {', '.join(TRAINING_RELATIONS)}, "
            f"got {training_relation!r}"
        )
    try:
        date.fromisoformat(run_date)
    except ValueError:
        raise BenchError(f"date must be YYYY-MM-DD, got {run_date!r}") from None
    if not selection.items:
        raise BenchError("no items selected")
    if any(g.policy != full.policy for g in graded):
        raise BenchError(
            f"task set {full.version} is graded with scorer policy {full.policy}; "
            "grade(..., policy=task_set.policy)"
        )
    pairs = list(zip(selection.items, graded, strict=True))
    by_category = {
        c: _summary([p for p in pairs if p[0].category == c], n_resamples, seed)
        for c in CATEGORIES
        if any(p[0].category == c for p in pairs)
    }
    by_language = {
        lang: _summary([p for p in pairs if p[0].lang == lang], n_resamples, seed)
        for lang in LANGS
        if any(p[0].lang == lang for p in pairs)
    }
    by_cell = {
        f"{c}/{lang}": _summary(
            [p for p in pairs if p[0].category == c and p[0].lang == lang], n_resamples, seed
        )
        for c in by_category
        for lang in by_language
        if any(p[0].category == c and p[0].lang == lang for p in pairs)
    }
    task_set: dict[str, Any] = {
        "version": full.version,
        "sha256": full.sha256,
        "subset_sha256": selection.subset_sha256(),
        "n": len(selection),
    }
    if full.version != "v1":
        task_set["family_overlap"] = selection.family_overlap()
    relation = {} if training_relation is None else {"training_relation": training_relation}
    cut = {"cut_off": cut_off} if cut_off else {}
    return {
        "schema": RESULT_SCHEMA,
        "task_set": task_set,
        "scorer_policy": full.policy,
        **relation,
        "model": model,
        "runner": runner,
        "run": dict(run),
        "config_hash": config_hash(full, selection, model=model, runner=runner, run=run),
        "date": run_date,
        "bootstrap": {
            "resamples": n_resamples,
            "seed": seed,
            "level": _LEVEL,
            "unit": "problem (both languages together)",
        },
        "scores": {
            "overall": _summary(pairs, n_resamples, seed),
            "by_category": by_category,
            "by_language": by_language,
            "by_category_language": by_cell,
        },
        "answered": sum(g.answered for g in graded),
        "missing": sum(not g.answered for g in graded),
        **cut,
        "errors": sorted(errors),
        "usage": dict(usage or {}),
        "items": {g.id: round(g.score, 6) for g in graded},
    }


def _score_ok(raw: Any, where: str) -> None:
    if not isinstance(raw, Mapping):
        raise BenchError(f"{where}: expected an object")
    for key in ("mean", "ci_low", "ci_high"):
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
            raise BenchError(f"{where}.{key}: expected a number in [0, 1]")
    if raw["ci_low"] > raw["mean"] or raw["mean"] > raw["ci_high"]:
        raise BenchError(f"{where}: ci_low <= mean <= ci_high does not hold")
    n = raw.get("n")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise BenchError(f"{where}.n: expected a whole number >= 1")


def validate_result(raw: Any, source: str = "result") -> dict[str, Any]:
    """Check the shape of a result document; the message names the offending field."""
    if not isinstance(raw, dict):
        raise BenchError(f"{source}: expected a JSON object")
    if raw.get("schema") != RESULT_SCHEMA:
        raise BenchError(f"{source}.schema: only {RESULT_SCHEMA} is supported")
    for key in ("model", "runner", "config_hash", "date"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise BenchError(f"{source}.{key}: expected text")
    try:
        date.fromisoformat(raw["date"])
    except ValueError:
        raise BenchError(f"{source}.date: expected YYYY-MM-DD") from None
    ts = raw.get("task_set")
    if not isinstance(ts, dict) or not all(
        isinstance(ts.get(k), str) and ts[k] for k in ("version", "sha256", "subset_sha256")
    ):
        raise BenchError(f"{source}.task_set: needs version, sha256 and subset_sha256")
    if result_policy(raw) not in POLICIES:
        raise BenchError(f"{source}.scorer_policy: one of {', '.join(POLICIES)}")
    if "training_relation" in raw and raw["training_relation"] not in TRAINING_RELATIONS:
        raise BenchError(f"{source}.training_relation: one of {', '.join(TRAINING_RELATIONS)}")
    scores = raw.get("scores")
    if not isinstance(scores, dict):
        raise BenchError(f"{source}.scores: expected an object")
    _score_ok(scores.get("overall"), f"{source}.scores.overall")
    for group in ("by_category", "by_language", "by_category_language"):
        block = scores.get(group)
        if not isinstance(block, dict) or not block:
            raise BenchError(f"{source}.scores.{group}: expected a non-empty object")
        for name, value in block.items():
            _score_ok(value, f"{source}.scores.{group}.{name}")
    for key in ("answered", "missing"):
        if isinstance(raw.get(key), bool) or not isinstance(raw.get(key), int):
            raise BenchError(f"{source}.{key}: expected a whole number")
    if not isinstance(raw.get("errors"), list):
        raise BenchError(f"{source}.errors: expected a list")
    return raw


def load_result(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchError(f"{path}: invalid JSON ({exc.msg})") from None
    return validate_result(raw, str(path))


# ---------------------------------------------------------------------- research card

_TEXT = {
    "en": {
        "title": "Evalbench {version}: {model}",
        "question": "How accurately does {model} answer the {n} items of VietQuant evalbench "
        "{version}?",
        "claim": "{model} scored {mean} (95% CI {lo} to {hi}) on {n} items; strongest category "
        "{best} at {best_v}, weakest {worst} at {worst_v}.",
        "claim_one": "{model} scored {mean} (95% CI {lo} to {hi}) on {n} items of {best}.",
        "overall": "Overall score",
        "ci": "95% CI {lo} to {hi}",
        "strongest": "Strongest category: {name}",
        "weakest": "Weakest category: {name}",
        "items": "Items scored",
        "missing": "Items without a response",
        "lang": "Score, {lang}",
        "category": "Score, {name}",
        "f_missing": "{n} item(s) had no response and scored 0",
        "f_missing_fix": "Run the remaining items before comparing this score with others.",
        "f_errors": "{n} item(s) failed after retries and scored 0",
        "f_errors_fix": "Rerun with the same cache file to retry only the failed items.",
        "in_domain": "{n} of {total} items belong to problem families of VietQuant's training "
        "bank; their inputs are held out of every training recipe, but a model tuned on the bank "
        "is in-domain on them. Graded under scorer policy {policy}.",
        "relation_bank": "The evaluated model was trained or tuned on VietQuant's training bank, "
        "as the evaluator states: its score on items of a bank family is in-domain.",
        "relation_none": "The evaluator states that the evaluated model was not trained on "
        "VietQuant's training bank.",
        "limits": (
            "The items are synthetic and templated; the score measures command of these "
            "conventions, not trading skill or profitability.",
            "Intervals resample whole problems (both languages of a problem together).",
            "Model output from a live endpoint varies between runs; the configuration hash "
            "identifies the settings, not the output.",
            "Keys follow the installed VietQuant rules; compare scores only for the same "
            "task-set hash.",
        ),
    },
    "vi": {
        "title": "Evalbench {version}: {model}",
        "question": "{model} trả lời chính xác đến đâu {n} câu của VietQuant evalbench {version}?",
        "claim": "{model} đạt {mean} (khoảng tin cậy 95% từ {lo} đến {hi}) trên {n} câu; nhóm "
        "mạnh nhất là {best} với {best_v}, yếu nhất là {worst} với {worst_v}.",
        "claim_one": "{model} đạt {mean} (khoảng tin cậy 95% từ {lo} đến {hi}) trên {n} câu "
        "thuộc nhóm {best}.",
        "overall": "Điểm tổng",
        "ci": "Khoảng tin cậy 95% từ {lo} đến {hi}",
        "strongest": "Nhóm mạnh nhất: {name}",
        "weakest": "Nhóm yếu nhất: {name}",
        "items": "Số câu đã chấm",
        "missing": "Số câu chưa có câu trả lời",
        "lang": "Điểm, {lang}",
        "category": "Điểm, {name}",
        "f_missing": "{n} câu chưa có câu trả lời và bị chấm 0",
        "f_missing_fix": "Hãy chạy nốt các câu còn lại trước khi so điểm này với kết quả khác.",
        "f_errors": "{n} câu lỗi sau khi thử lại và bị chấm 0",
        "f_errors_fix": "Chạy lại với cùng tệp cache để chỉ thử lại các câu lỗi.",
        "in_domain": "{n} trên {total} câu thuộc các họ bài toán có trong ngân hàng bài tập huấn "
        "luyện của VietQuant; đầu vào của chúng được giữ ngoài mọi công thức huấn luyện, nhưng mô "
        "hình đã tinh chỉnh trên ngân hàng này là trong miền ở các câu đó. Chấm theo chính sách "
        "{policy}.",
        "relation_bank": "Theo người chạy đánh giá, mô hình được đánh giá đã được huấn luyện hoặc "
        "tinh chỉnh trên ngân hàng bài tập của VietQuant: điểm ở các câu thuộc họ bài toán của "
        "ngân hàng là trong miền.",
        "relation_none": "Theo người chạy đánh giá, mô hình được đánh giá chưa được huấn luyện "
        "trên ngân hàng bài tập của VietQuant.",
        "limits": (
            "Các câu hỏi là dữ liệu mô phỏng theo mẫu; điểm đo mức nắm vững các quy ước này, "
            "không đo kỹ năng giao dịch hay khả năng sinh lời.",
            "Khoảng tin cậy lấy mẫu lại theo từng bài toán (hai ngôn ngữ của một bài toán đi "
            "cùng nhau).",
            "Kết quả của mô hình qua dịch vụ trực tuyến có thể khác nhau giữa các lần chạy; mã "
            "băm cấu hình xác định thiết lập chứ không xác định kết quả.",
            "Đáp án theo quy tắc VietQuant đang cài; chỉ so điểm khi mã băm bộ câu hỏi giống nhau.",
        ),
    },
}
_CATEGORY_NAMES = {
    "en": {
        "quant": "quantitative exercises",
        "methods": "research methods",
        "traps": "backtest traps",
        "vn_rules": "Vietnamese market rules",
    },
    "vi": {
        "quant": "bài tập định lượng",
        "methods": "phương pháp nghiên cứu",
        "traps": "bẫy backtest",
        "vn_rules": "quy tắc thị trường Việt Nam",
    },
}


def _pct(value: float, lang: str) -> str:
    from vietquant.studio.facts import format_value

    return format_value(value, "pct", lang, decimals=1)


def make_card(
    result: Mapping[str, Any],
    *,
    lang: str = "en",
    command: str = "",
    cost: Cost | None = None,
    code_version: str = "",
) -> ResearchCard:
    """A ``bench`` Research Card for one result (the date of the run is not part of the card)."""
    if lang not in _TEXT:
        raise BenchError(f"lang must be one of {', '.join(_TEXT)}, got {lang!r}")
    w = _TEXT[lang]
    names = _CATEGORY_NAMES[lang]
    scores = result["scores"]
    overall = scores["overall"]
    cats = scores["by_category"]
    best = max(cats, key=lambda c: (cats[c]["mean"], c))
    worst = min(cats, key=lambda c: (cats[c]["mean"], c))
    ts = result["task_set"]
    model, version = result["model"], ts["version"]
    n = overall["n"]
    claim = w["claim" if len(cats) > 1 else "claim_one"].format(
        model=model,
        mean=_pct(overall["mean"], lang),
        lo=_pct(overall["ci_low"], lang),
        hi=_pct(overall["ci_high"], lang),
        n=n,
        best=names[best],
        best_v=_pct(cats[best]["mean"], lang),
        worst=names[worst],
        worst_v=_pct(cats[worst]["mean"], lang),
    )
    metrics = [
        Metric(
            "overall",
            w["overall"],
            overall["mean"],
            "pct",
            1,
            w["ci"].format(lo=_pct(overall["ci_low"], lang), hi=_pct(overall["ci_high"], lang)),
            True,
        ),
        Metric("items", w["items"], n, "int", 0, "", True),
    ]
    if len(cats) > 1:
        metrics[1:1] = [
            Metric(
                "strongest",
                w["strongest"].format(name=names[best]),
                cats[best]["mean"],
                "pct",
                1,
                f"n = {cats[best]['n']}",
                True,
            ),
            Metric(
                "weakest",
                w["weakest"].format(name=names[worst]),
                cats[worst]["mean"],
                "pct",
                1,
                f"n = {cats[worst]['n']}",
                True,
            ),
        ]
    metrics += [
        Metric(
            f"cat_{c}", w["category"].format(name=names[c]), v["mean"], "pct", 1, f"n = {v['n']}"
        )
        for c, v in cats.items()
    ]
    metrics += [
        Metric(f"lang_{lang_}", w["lang"].format(lang=lang_), v["mean"], "pct", 1, f"n = {v['n']}")
        for lang_, v in scores["by_language"].items()
    ]
    metrics.append(Metric("missing", w["missing"], result["missing"], "int", 0))
    findings: list[dict[str, str]] = []
    if result["missing"]:
        findings.append(
            {
                "id": "missing_responses",
                "severity": "high",
                "title": w["f_missing"].format(n=result["missing"]),
                "fix": w["f_missing_fix"],
            }
        )
    if result["errors"]:
        findings.append(
            {
                "id": "request_errors",
                "severity": "high",
                "title": w["f_errors"].format(n=len(result["errors"])),
                "fix": w["f_errors_fix"],
            }
        )
    boot = result["bootstrap"]
    limits = w["limits"]
    evidence_extra: dict[str, Any] = {}
    overlap = ts.get("family_overlap")
    if overlap:
        in_domain = sum(row["bank_family"] for row in overlap.values())
        total = sum(row["items"] for row in overlap.values())
        policy = result_policy(result)
        limits = (*limits, w["in_domain"].format(n=in_domain, total=total, policy=policy))
        evidence_extra = {"scorer_policy": policy, "bank_family_items": in_domain}
    relation = result.get("training_relation")
    if relation is not None:
        limits = (*limits, w[f"relation_{relation}"])
        evidence_extra["training_relation"] = relation
    card = ResearchCard(
        kind="bench",
        title=w["title"].format(version=version, model=model),
        question=w["question"].format(model=model, n=n, version=version),
        claim=claim,
        verdict="descriptive",
        lang=lang,
        metrics=tuple(metrics),
        evidence={
            "n_obs": n,
            "runner": result["runner"],
            "task_set": version,
            "task_set_sha256": ts["sha256"],
            "subset_sha256": ts["subset_sha256"],
            "answered": result["answered"],
            "missing": result["missing"],
            "bootstrap_resamples": boot["resamples"],
            "findings": findings,
            **evidence_extra,
        },
        limits=limits,
        provenance={
            "data": {
                "source": f"vietquant evalbench {version}",
                "fingerprint": ts["sha256"],
            },
            "seed": boot["seed"],
            "config_hash": result["config_hash"],
            "code_version": code_version,
            "command": command,
        },
        cost=cost or Cost(),
        tags=("evalbench", result["runner"]),
    )
    return card.sealed()
