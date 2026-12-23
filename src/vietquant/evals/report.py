"""Result files, metrics, the suite aggregate, the leaderboard and the Research Card.

A result file (``vietquant.evals.result/1``) holds every graded sample of one model on one
benchmark.  This module computes what is reported from those samples:

* ``mean``: the score averaged over items and samples (partial credit counts, so it equals
  pass@1 only when every score is 0 or 1), with a 95% percentile interval from a cluster
  bootstrap over ``group`` (2,000 resamples, seed 0).
* ``pass@k``: the unbiased estimator of Chen et al. (2021), ``1 - C(n-c, k) / C(n, k)``, for
  k = 1 and k = n.  A sample counts as correct only when its score is 1.
* ``maj@n``: the score of the most common read answer among the n samples (reads are compared
  after normalisation; ties go to the answer sampled first).
* ``macro_f1`` and ``mcc`` over all samples of benchmarks that use the ``label`` scorer.

:func:`suite_result` aggregates one model's results (``vietquant.evals.suite/1``) and
:func:`build_leaderboard` ranks several models, refusing to put results on one board when they
were graded on different items (``items_sha256``).  Nothing here calls a model.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from vietquant.card import Cost, Metric, ResearchCard
from vietquant.card.page import (
    BOARD_CSS,
    BOARD_SCRIPT,
    NAV_CSS,
    cut,
    docs_links,
    head_tags,
    interval_html,
    tokens_css,
    top_nav,
)
from vietquant.evalbench.runners import model_name
from vietquant.evals.core import EvalError, EvalItem, macro_f1, mcc, normalize_text

__all__ = [
    "BOARD_SCHEMA",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "RESULT_SCHEMA",
    "SUITE_SCHEMA",
    "board_html",
    "board_json",
    "board_markdown",
    "build_leaderboard",
    "compute_metrics",
    "item_scores",
    "load_result",
    "make_card",
    "majority_score",
    "pass_at_k",
    "report_markdown",
    "suite_markdown",
    "suite_result",
    "write_json",
]

RESULT_SCHEMA = "vietquant.evals.result/1"
SUITE_SCHEMA = "vietquant.evals.suite/1"
BOARD_SCHEMA = "vietquant.evals.leaderboard/1"
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 0
_CORRECT = 1 - 1e-9


# ---------------------------------------------------------------------- files


def write_json(path: Path | str, document: Mapping[str, Any]) -> Path:
    """Write ``document`` as indented, key-sorted JSON (NaN and infinity are refused)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_result(path: Path | str) -> dict[str, Any]:
    """Read and check a ``vietquant.evals.result/1`` file."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError(f"{path}: invalid JSON ({exc.msg})") from None
    return check_result(doc, source=str(path))


def check_result(doc: Any, *, source: str = "result") -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema") != RESULT_SCHEMA:
        raise EvalError(f"{source}: not a {RESULT_SCHEMA} file")
    for key in ("benchmark", "items_sha256", "model", "samples", "metrics"):
        if key not in doc:
            raise EvalError(f"{source}: result is missing {key!r}")
    if not isinstance(doc["samples"], dict) or not isinstance(doc["metrics"], dict):
        raise EvalError(f"{source}: samples and metrics must be objects")
    return doc


def label_of(result: Mapping[str, Any]) -> str:
    return str(result.get("label") or result["model"])


def _check_names(results: Iterable[Mapping[str, Any]]) -> None:
    """Refuse two models that share a name because neither has a label, like the directories
    ``sft/checkpoint-500`` and ``dpo/checkpoint-500``: their results would be put together."""
    models: dict[str, str] = {}
    for r in results:
        name, model = label_of(r), r["model"]
        if name == model_name(model) and models.setdefault(name, model) != model:
            raise EvalError(f"{models[name]} and {model} are both called {name}; use --label")


def _unread(result: Mapping[str, Any]) -> float | None:
    """Share of the samples in which the scorer found no single answer; ``None`` for results
    that do not record it (imported ones, and files written before the field)."""
    count = result.get("unread")
    return None if count is None else count / sum(map(len, result["samples"].values()))


def item_scores(result: Mapping[str, Any]) -> dict[str, float]:
    """Per item: the mean score over its samples."""
    out = {}
    for ident, samples in result["samples"].items():
        out[ident] = sum(float(s["score"]) for s in samples) / len(samples) if samples else 0.0
    return out


def failed_items(result: Mapping[str, Any]) -> set[str]:
    """The items with a request that failed for good or without the judge's verdict.  Their missing
    samples score 0, which says nothing about the model.  (The ``errors`` of an imported result
    are notes about items that it leaves out.)"""
    return {i for i in result.get("errors") or () if i in result["samples"]}


# ---------------------------------------------------------------------- metrics


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k of Chen et al. (2021): ``n`` samples, ``c`` of them correct."""
    if not 1 <= k <= n or not 0 <= c <= n:
        raise EvalError(f"pass@k needs 1 <= k <= n and 0 <= c <= n (n={n}, c={c}, k={k})")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _norm_read(read: str) -> str:
    text = read.strip().rstrip("%").replace(",", "").replace(" ", "")
    try:
        value = float(text)
    except ValueError:
        return normalize_text(read)
    return f"{value:.9g}"


def majority_score(samples: Sequence[Mapping[str, Any]]) -> float:
    """Score of the most common read answer (first sampled wins a tie); an item with no readable
    answer takes the score of its first sample."""
    if not samples:
        return 0.0
    counts: Counter[str] = Counter()
    first: dict[str, float] = {}
    for sample in samples:
        read = sample.get("read")
        if not read:
            continue
        key = _norm_read(str(read))
        counts[key] += 1
        first.setdefault(key, float(sample["score"]))
    if not counts:
        return float(samples[0]["score"])
    best = max(counts.values())
    key = next(k for k in first if counts[k] == best)  # insertion order = sampling order
    return first[key]


def _gold_label(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return str(value)


def compute_metrics(
    items: Sequence[EvalItem],
    samples: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Metrics of one result; every item needs the same number of samples (pad missing ones)."""
    from vietquant.evalbench.score import bootstrap_ci

    if not items:
        raise EvalError("cannot score zero items")
    sizes = {len(samples[i.id]) for i in items}
    if len(sizes) != 1 or 0 in sizes:
        raise EvalError("every item needs the same, non-zero number of samples")
    n = sizes.pop()
    per_item = {i.id: sum(float(s["score"]) for s in samples[i.id]) / n for i in items}
    mean = sum(per_item.values()) / len(items)
    clusters: dict[str, list[float]] = {}
    for item in items:
        slot = clusters.setdefault(item.group, [0.0, 0])
        slot[0] += per_item[item.id]
        slot[1] += 1
    lo, hi = bootstrap_ci(
        [(s, int(c)) for s, c in clusters.values()], n_resamples=n_resamples, seed=seed
    )
    correct = {i.id: sum(1 for s in samples[i.id] if float(s["score"]) >= _CORRECT) for i in items}
    ks = sorted({1, n})
    pass_k = {str(k): sum(pass_at_k(n, correct[i.id], k) for i in items) / len(items) for k in ks}
    maj = sum(majority_score(samples[i.id]) for i in items) / len(items)
    by_lang: dict[str, list[float]] = {}
    for item in items:
        by_lang.setdefault(item.lang, []).append(per_item[item.id])
    metrics: dict[str, Any] = {
        "mean": mean,
        "ci_low": min(lo, mean),
        "ci_high": max(hi, mean),
        "pass@k": pass_k,
        "maj@n": maj,
        "n_samples": n,
        "by_lang": {k: sum(v) / len(v) for k, v in sorted(by_lang.items())},
        "bootstrap": {"resamples": n_resamples, "seed": seed, "level": 0.95},
    }
    pairs = [
        (_gold_label(item.target.value), s.get("label"))
        for item in items
        if item.target.scorer == "label"
        for s in samples[item.id]
    ]
    if pairs:
        metrics["macro_f1"] = macro_f1(pairs)
        metrics["mcc"] = mcc(pairs)
    return metrics


# ---------------------------------------------------------------------- formatting


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _short(text: str, n: int = 10) -> str:
    return text[:n]


def _table(header: Sequence[str], rows: Iterable[Sequence[str]], right_from: int = 2) -> list[str]:
    align = ["---" if i < right_from else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


# ---------------------------------------------------------------------- suite aggregate


def _result_row(result: Mapping[str, Any]) -> dict[str, Any]:
    m = result["metrics"]
    spec = result.get("spec") or {}
    k = m.get("pass@k", {})
    n = int(m.get("n_samples", 1))
    return {
        "benchmark": result["benchmark"],
        "domain": spec.get("domain"),
        "family": spec.get("family"),
        "metric": spec.get("metric"),
        "split": result.get("split"),
        "n_items": result.get("n_items", len(result["samples"])),
        "n_samples": n,
        "mean": m["mean"],
        "ci_low": m["ci_low"],
        "ci_high": m["ci_high"],
        "pass@1": k.get("1"),
        f"pass@{n}": k.get(str(n)),
        "maj@n": m.get("maj@n"),
        "macro_f1": m.get("macro_f1"),
        "mcc": m.get("mcc"),
        "missing": result.get("missing", 0),
        "failed": len(failed_items(result)),
        "unread": _unread(result),
        "items_sha256": result["items_sha256"],
        "date": result.get("date", ""),
        "config_hash": result.get("config_hash", ""),
    }


def _macro(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def suite_result(
    results: Sequence[Mapping[str, Any]],
    *,
    suite: str | None = None,
    paths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The ``vietquant.evals.suite/1`` aggregate of one model's results: per-benchmark means and
    the macro average (each benchmark counts once) overall and per domain."""
    if not results:
        raise EvalError("a suite result needs at least one benchmark result")
    labels = {label_of(r) for r in results}
    if len(labels) > 1:
        raise EvalError(f"a suite result covers one model; got {', '.join(sorted(labels))}")
    _check_names(results)
    seen = Counter(r["benchmark"] for r in results)
    dupes = sorted(b for b, c in seen.items() if c > 1)
    if dupes:
        raise EvalError(f"benchmark listed twice: {', '.join(dupes)}")
    rows = [_result_row(r) for r in sorted(results, key=lambda r: r["benchmark"])]
    for row in rows:
        if paths and row["benchmark"] in paths:
            row["file"] = paths[row["benchmark"]]
    domains: dict[str, dict[str, Any]] = {}
    for row in rows:
        domains.setdefault(row["domain"] or "unknown", {"means": []})["means"].append(row["mean"])
    return {
        "schema": SUITE_SCHEMA,
        "suite": suite,
        "model": results[0]["model"],
        "label": label_of(results[0]),
        "date": max((r.get("date", "") for r in results), default=""),
        "benchmarks": rows,
        "domains": {
            d: {"macro": _macro(v["means"]), "n_benchmarks": len(v["means"])}
            for d, v in sorted(domains.items())
        },
        "macro": _macro([r["mean"] for r in rows]),
        "n_benchmarks": len(rows),
    }


def suite_markdown(suite: Mapping[str, Any]) -> str:
    """One model's suite as Markdown: a table per benchmark and the macro averages."""
    title = f"{suite['label']}" + (f" on {suite['suite']}" if suite.get("suite") else "")
    lines = [f"## {title}", ""]
    header = ["Benchmark", "Domain", "Items", "Mean (95% CI)", "pass@1", "pass@n", "maj@n"]
    extra = any(r.get("macro_f1") is not None for r in suite["benchmarks"])
    if extra:
        header += ["macro-F1", "MCC"]
    counts = _counts(suite["benchmarks"])
    header += [_BOARD_WORDS["en"][name] for name in counts]
    body = []
    for r in suite["benchmarks"]:
        n = r["n_samples"]
        row = [
            f"`{r['benchmark']}`",
            r["domain"] or "—",
            str(r["n_items"]),
            f"{_pct(r['mean'])} ({_pct(r['ci_low'])} – {_pct(r['ci_high'])})",
            _pct(r.get("pass@1")),
            _pct(r.get(f"pass@{n}")) if n > 1 else "—",
            _pct(r.get("maj@n")) if n > 1 else "—",
        ]
        if extra:
            row += [_fmt(r.get("macro_f1")), _fmt(r.get("mcc"))]
        body.append(row + _count_cells(r, counts, "en"))
    lines += _table(header, body, right_from=2)
    lines += [
        "",
        f"Macro average over {suite['n_benchmarks']} benchmark(s): {_pct(suite['macro'])}",
    ]
    for domain, v in suite["domains"].items():
        lines.append(f"- {domain}: {_pct(v['macro'])} ({v['n_benchmarks']} benchmark(s))")
    lines.append("")
    return "\n".join(lines)


def report_markdown(results: Sequence[Mapping[str, Any]]) -> str:
    """A Markdown report: one section per model with its benchmarks and macro averages."""
    by_model: dict[str, list[Mapping[str, Any]]] = {}
    for r in results:
        by_model.setdefault(label_of(r), []).append(r)
    lines = ["# VietQuant evals report", ""]
    for rs in by_model.values():
        lines.append(suite_markdown(suite_result(rs)))
    lines += [
        "Means average the score over items and samples, so partial credit counts; intervals "
        "are 95% cluster-bootstrap percentile intervals over item groups (2,000 resamples, seed "
        "0).",
        "",
    ]
    for name in _counts([_result_row(r) for r in results]):
        lines += [_BOARD_WORDS["en"][f"{name}_note"], ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------- leaderboard


def _ranks(values: Sequence[float]) -> list[int]:
    """Competition ranks (1, 2, 2, 4) of values sorted best first."""
    ranks = []
    for i, v in enumerate(values):
        ranks.append(ranks[-1] if i and abs(v - values[i - 1]) < 1e-12 else i + 1)
    return ranks


def build_leaderboard(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rank models over the benchmarks present in ``results``.

    Results of one benchmark must share ``items_sha256``; a second result for the same model and
    benchmark is refused (give runs distinct ``--label`` values).  Models are ranked by the macro
    average over benchmarks, and only when they have a result for every benchmark on the board;
    the others are listed after the ranked models without a rank.
    """
    if not results:
        raise EvalError("a leaderboard needs at least one result")
    _check_names(results)
    by_bench: dict[str, list[Mapping[str, Any]]] = {}
    for r in results:
        by_bench.setdefault(r["benchmark"], []).append(r)
    boards: dict[str, Any] = {}
    for bench, rs in sorted(by_bench.items()):
        hashes = sorted({r["items_sha256"] for r in rs})
        if len(hashes) > 1:
            raise EvalError(
                f"{bench}: results were graded on different items "
                f"({', '.join(_short(h) for h in hashes)}); refusing to rank them together"
            )
        labels = Counter(label_of(r) for r in rs)
        dupes = sorted(x for x, c in labels.items() if c > 1)
        if dupes:
            raise EvalError(f"{bench}: more than one result for {', '.join(dupes)}; use --label")
        ordered = sorted(rs, key=lambda r: (-r["metrics"]["mean"], label_of(r)))
        ranks = _ranks([r["metrics"]["mean"] for r in ordered])
        boards[bench] = {
            "items_sha256": hashes[0],
            "n_items": ordered[0].get("n_items", len(ordered[0]["samples"])),
            "metric": (ordered[0].get("spec") or {}).get("metric"),
            "domain": (ordered[0].get("spec") or {}).get("domain"),
            "rows": [
                {"rank": rank, "label": label_of(r), **_result_row(r)}
                for rank, r in zip(ranks, ordered, strict=True)
            ],
        }
    models: dict[str, dict[str, Any]] = {}
    for bench, board in boards.items():
        for row in board["rows"]:
            m = models.setdefault(
                row["label"], {"label": row["label"], "benchmarks": {}, "domain_means": {}}
            )
            m["benchmarks"][bench] = {
                k: row[k] for k in ("mean", "ci_low", "ci_high", "n_items", "date", "config_hash")
            }
            m["domain_means"].setdefault(row["domain"] or "unknown", []).append(row["mean"])
    for r in results:
        models[label_of(r)].setdefault("model", r["model"])
    names = sorted(boards)
    for m in models.values():
        means = [m["benchmarks"][b]["mean"] for b in names if b in m["benchmarks"]]
        m["macro"] = _macro(means)
        m["complete"] = len(means) == len(names)
        m["domains"] = {d: _macro(v) for d, v in sorted(m.pop("domain_means").items())}
    ranked = sorted((m for m in models.values() if m["complete"]), key=lambda m: -m["macro"])
    for m, rank in zip(ranked, _ranks([m["macro"] for m in ranked]), strict=True):
        m["rank"] = rank
    rest = sorted((m for m in models.values() if not m["complete"]), key=lambda m: m["label"])
    for m in rest:
        m["rank"] = None
    return {
        "schema": BOARD_SCHEMA,
        "benchmarks": boards,
        "models": ranked + rest,
        "n_models": len(models),
        "date": max((r.get("date", "") for r in results), default=""),
    }


def board_json(board: Mapping[str, Any]) -> str:
    return json.dumps(board, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


_BOARD_WORDS: dict[str, dict[str, Any]] = {
    "en": {
        "title": "VietQuant evals leaderboard",
        "rank": "Rank",
        "model": "Model",
        "macro": "Macro",
        "mean": "Mean",
        "ci": "95% CI",
        "mean_ci": "Mean (95% CI)",
        "models": ("1 model", "{n} models"),
        "benchmarks": ("1 benchmark", "{n} benchmarks"),
        "items": ("1 item", "{n} items"),
        "leads": "{label} leads {benchmarks} with a macro average of {macro}; {models} compared.",
        "none": "{models} on {benchmarks}; none has a result for all.",
        "incomplete": "not on every benchmark",
        "unranked": "Models without a result for every benchmark are not ranked.",
        "unread": "Unread",
        "unread_note": "Unread is the share of replies in which the scorer found no single "
        "answer. They score 0, so a high share can mean that a model ignored the answer format "
        "rather than that it was wrong.",
        "failed": "Failed",
        "failed_note": "Failed counts the items with a request that failed or without the judge's "
        "verdict. They score 0 here, which says nothing about the model: rerun with the same "
        "--cache file to retry them.",
        "table": "Leaderboard",
        "notes": "Notes",
        "sort": "Sort by {name}",
        "limits": (
            "The mean is the score averaged over items and samples, so partial credit counts; "
            "pass@1 counts only fully correct samples. The interval is a 95% percentile interval "
            "from a cluster bootstrap over item groups (2,000 resamples, seed 0).",
            "The macro average counts every benchmark once, whatever its size.",
            "Models are only ranked on the same items (equal items sha256) and when they have a "
            "result for every benchmark on the page.",
            "Overlapping intervals mean the order is not established; use `vietquant evals "
            "compare` for a paired test.",
        ),
    },
    "vi": {
        "title": "Bảng xếp hạng VietQuant evals",
        "rank": "Hạng",
        "model": "Mô hình",
        "macro": "Trung bình",
        "mean": "Điểm",
        "ci": "Khoảng tin cậy 95%",
        "mean_ci": "Điểm (khoảng tin cậy 95%)",
        "models": ("1 mô hình", "{n} mô hình"),
        "benchmarks": ("1 bộ đánh giá", "{n} bộ đánh giá"),
        "items": ("1 câu", "{n} câu"),
        "leads": "{label} dẫn đầu trên {benchmarks} với điểm trung bình {macro}; đã so sánh "
        "{models}.",
        "none": "{models} trên {benchmarks}; không mô hình nào có kết quả cho mọi bộ.",
        "incomplete": "thiếu bộ đánh giá",
        "unranked": "Mô hình thiếu kết quả ở một bộ đánh giá thì không được xếp hạng.",
        "unread": "Không đọc được",
        "unread_note": "Không đọc được là tỷ lệ câu trả lời mà bộ chấm không tìm thấy một đáp "
        "án duy nhất. Các câu đó được 0 điểm, nên tỷ lệ cao có thể do mô hình không theo đúng "
        "mẫu trả lời chứ chưa chắc trả lời sai.",
        "failed": "Số câu lỗi",
        "failed_note": "Số câu lỗi gồm các câu gửi yêu cầu thất bại hoặc chưa có kết quả của mô "
        "hình chấm. Các câu đó đang tính 0 điểm, không phản ánh năng lực của mô hình: hãy chạy "
        "lại với cùng tệp --cache để thử lại.",
        "table": "Bảng xếp hạng",
        "notes": "Cách đọc bảng",
        "sort": "Sắp xếp theo {name}",
        "limits": (
            "Điểm là điểm trung bình trên các câu và các mẫu, nên câu đúng một phần vẫn được "
            "tính; pass@1 chỉ đếm các mẫu đúng hoàn toàn. Khoảng tin cậy là khoảng bootstrap "
            "phân vị 95%, lấy mẫu lại theo nhóm câu (2.000 lần, seed 0).",
            "Điểm trung bình tính mỗi bộ đánh giá một lần, bất kể số câu.",
            "Chỉ xếp hạng các mô hình chạy trên cùng các câu (cùng items sha256) và có kết quả "
            "cho mọi bộ đánh giá trên trang.",
            "Hai khoảng chồng lên nhau nghĩa là thứ tự chưa được xác lập; dùng `vietquant evals "
            "compare` để kiểm định theo cặp.",
        ),
    },
}


# The per-benchmark tables have plain headers (no sort button, which carries the padding).
_STATIC_CSS = """
table.static th { padding: var(--sp-2); vertical-align: bottom; }
h2 + .about { margin: 0 0 var(--sp-3); }
"""


def _board_words(lang: str) -> dict[str, Any]:
    if lang not in _BOARD_WORDS:
        raise EvalError(f"lang must be one of {', '.join(_BOARD_WORDS)}, got {lang!r}")
    return _BOARD_WORDS[lang]


def _count(w: Mapping[str, Any], kind: str, n: int) -> str:
    one, many = w[kind]
    return one if n == 1 else many.format(n=n)


def _pct_lang(value: float | None, lang: str) -> str:
    text = _pct(value)
    return text.replace(".", ",") if lang == "vi" else text


def _board_statement(board: Mapping[str, Any], lang: str) -> str:
    w = _board_words(lang)
    models = board["models"]
    counts = {
        "models": _count(w, "models", len(models)),
        "benchmarks": _count(w, "benchmarks", len(board["benchmarks"])),
    }
    ranked = [m for m in models if m["rank"]]
    if not ranked:
        return w["none"].format(**counts)
    top = ranked[0]
    return w["leads"].format(label=top["label"], macro=_pct_lang(top["macro"], lang), **counts)


def _counts(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """The columns that only a table with such replies has: ``unread`` and ``failed``."""
    rows = list(rows)
    return [name for name in ("unread", "failed") if any(r.get(name) for r in rows)]


def _count_cells(row: Mapping[str, Any], counts: Sequence[str], lang: str) -> list[str]:
    cells = {
        "unread": _pct_lang(row.get("unread"), lang),
        "failed": str(row["failed"]) if "failed" in row else "—",
    }
    return [cells[name] for name in counts]


def _board_notes(board: Mapping[str, Any], w: Mapping[str, Any]) -> list[str]:
    counts = _counts(r for data in board["benchmarks"].values() for r in data["rows"])
    return [*w["limits"], *(w[f"{name}_note"] for name in counts)]


def _bench_rows(data: Mapping[str, Any], lang: str) -> list[list[str]]:
    """Rank, model, mean, interval, pass@1, pass@n, maj@n and, where a model has any, the share
    of unread replies and the number of failed items of one benchmark, as text."""
    counts = _counts(data["rows"])
    rows = []
    for r in data["rows"]:
        n = r["n_samples"]
        rows.append(
            [
                str(r["rank"]),
                r["label"],
                _pct_lang(r["mean"], lang),
                f"{_pct_lang(r['ci_low'], lang)} – {_pct_lang(r['ci_high'], lang)}",
                _pct_lang(r.get("pass@1"), lang),
                _pct_lang(r.get(f"pass@{n}"), lang) if n > 1 else "—",
                _pct_lang(r.get("maj@n"), lang) if n > 1 else "—",
                *_count_cells(r, counts, lang),
            ]
        )
    return rows


def board_markdown(board: Mapping[str, Any], *, lang: str = "en") -> str:
    w = _board_words(lang)
    names = sorted(board["benchmarks"])
    lines = [f"# {w['title']}", "", _board_statement(board, lang), ""]
    header = [w["rank"], w["model"], w["macro"], *names]
    rows = []
    for m in board["models"]:
        cells = [str(m["rank"]) if m["rank"] else "—", m["label"], _pct_lang(m["macro"], lang)]
        for b in names:
            v = m["benchmarks"].get(b)
            cells.append(
                "—" if v is None else f"{_pct_lang(v['mean'], lang)} ± {_pct_lang(_half(v), lang)}"
            )
        rows.append(cells)
    lines += _table(header, rows, right_from=2)
    if any(not m["complete"] for m in board["models"]):
        lines += ["", w["unranked"]]
    for b in names:
        data = board["benchmarks"][b]
        lines += [
            "",
            f"## `{b}`",
            "",
            f"{_count(w, 'items', data['n_items'])}, items sha256 "
            f"`{_short(data['items_sha256'], 12)}`",
            "",
        ]
        sub = [[r[0], r[1], f"{r[2]} ({r[3]})", *r[4:]] for r in _bench_rows(data, lang)]
        heads = [w["rank"], w["model"], w["mean_ci"], "pass@1", "pass@n", "maj@n"]
        lines += _table([*heads, *(w[name] for name in _counts(data["rows"]))], sub, 2)
    lines += ["", *(f"- {text}" for text in _board_notes(board, w)), ""]
    return "\n".join(lines)


def _half(v: Mapping[str, Any]) -> float:
    return (v["ci_high"] - v["ci_low"]) / 2


def board_html(
    board: Mapping[str, Any],
    *,
    lang: str = "en",
    base_url: str | None = None,
    docs_url: str | None = None,
) -> str:
    """One self-contained page following ``docs/design.md``, in English or Vietnamese; its
    script sorts the first table."""
    e = escape
    w = _board_words(lang)
    names = sorted(board["benchmarks"])
    models = board["models"]
    title = w["title"]
    docs = docs_links(base_url, docs_url)
    statement = _board_statement(board, lang)
    columns = [(w["rank"], "num"), (w["model"], "text"), (w["macro"], "num")]
    columns += [(b, "num") for b in names]
    head_cells = []
    for i, (name, kind) in enumerate(columns):
        classes = ["num"] if kind == "num" else []
        if i == 1:
            classes.append("sticky")
        sort = ' aria-sort="descending"' if i == 2 else ""
        head_cells.append(
            f'<th scope="col" class="{" ".join(classes)}" data-kind="{kind}"{sort}>'
            f'<button type="button" title="{e(w["sort"].format(name=name), quote=True)}">'
            f"<span>{e(name)}</span>"
            f'<span class="dir" aria-hidden="true">{"▼" if i == 2 else ""}</span></button></th>'
        )
    body = []
    for m in models:
        rank = m["rank"]
        cells = [
            f'<td class="num" data-v="{rank if rank else 9999}">{rank if rank else "—"}</td>',
            f'<td class="model sticky" data-v="{e(m["label"], quote=True)}">{e(m["label"])}'
            + ("" if m["complete"] else f'<span class="flag">{e(w["incomplete"])}</span>')
            + "</td>",
            f'<td class="num" data-v="{m["macro"]:.6f}"><span class="score">'
            f'<span class="best">{_pct_lang(m["macro"], lang)}</span></span></td>',
        ]
        for b in names:
            v = m["benchmarks"].get(b)
            if v is None:
                cells.append('<td class="num" data-v="-1">—</td>')
            else:
                label = f"{_pct_lang(v['ci_low'], lang)} – {_pct_lang(v['ci_high'], lang)}"
                cells.append(
                    f'<td class="num" data-v="{v["mean"]:.6f}"><span class="score">'
                    f"{_pct_lang(v['mean'], lang)}</span>{interval_html(v, label)}</td>"
                )
        body.append("<tr>" + "".join(cells) + "</tr>")
    prov = [
        _count(w, "models", len(models)),
        _count(w, "benchmarks", len(names)),
        *(f"{b}: {_count(w, 'items', board['benchmarks'][b]['n_items'])}" for b in names),
    ]
    sections = []
    base_heads = (w["rank"], w["model"], w["mean"], w["ci"], "pass@1", "pass@n", "maj@n")
    for b in names:
        data = board["benchmarks"][b]
        heads = (*base_heads, *(w[name] for name in _counts(data["rows"])))
        rows = [
            "<tr>"
            + "".join(
                f'<td class="{"model" if i == 1 else "num"}">{e(cell)}</td>'
                for i, cell in enumerate(row)
            )
            + "</tr>"
            for row in _bench_rows(data, lang)
        ]
        sections.append(
            f"<h2>{e(b)}</h2>"
            f'<p class="about">{_count(w, "items", data["n_items"])} · items sha256 '
            f"{e(_short(data['items_sha256'], 12))}</p>"
            '<div class="table-wrap" tabindex="0"><table class="static"><thead><tr>'
            + "".join(
                f'<th scope="col" class="{"num" if i != 1 else ""}">{e(h)}</th>'
                for i, h in enumerate(heads)
            )
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )
    head = head_tags(lang=lang, title=title, description=cut(statement), docs=docs)
    nav = top_nav(docs=docs, trail=((title, None),))
    limits = "".join(f"<li>{e(t)}</li>" for t in _board_notes(board, w))
    return "\n".join(
        [
            "<!doctype html>",
            f'<html lang="{lang}"><head>{head}',
            f"<style>{tokens_css()}{BOARD_CSS}{_STATIC_CSS}{NAV_CSS}</style></head><body><main>",
            nav,
            f"<h1>{e(title)}</h1>",
            f'<p class="statement">{e(statement)}</p>',
            '<ul class="prov">' + "".join(f"<li>{e(p)}</li>" for p in prov) + "</ul>",
            f'<div class="table-wrap" role="region" aria-label="{e(w["table"], quote=True)}" '
            'tabindex="0">',
            "<table><thead><tr>" + "".join(head_cells) + "</tr></thead>",
            "<tbody>" + "".join(body) + "</tbody></table></div>",
            *sections,
            f'<h2>{e(w["notes"])}</h2><ul class="plain">{limits}</ul>',
            f"<script>{BOARD_SCRIPT}</script>",
            "</main></body></html>",
            "",
        ]
    )


# ---------------------------------------------------------------------- Research Card


def make_card(
    result: Mapping[str, Any],
    *,
    command: str = "",
    cost: Cost | None = None,
    code_version: str = "",
) -> ResearchCard:
    """A ``bench`` Research Card (verdict ``descriptive``) for one result file."""
    m = result["metrics"]
    spec = result.get("spec") or {}
    bench, model = result["benchmark"], label_of(result)
    n = int(m.get("n_samples", 1))
    n_items = result.get("n_items", len(result["samples"]))
    mean, lo, hi = m["mean"], m["ci_low"], m["ci_high"]
    claim = (
        f"{model} scores {_pct(mean)} on {bench} (95% CI {_pct(lo)} to {_pct(hi)}, "
        f"{n_items} items, {n} sample(s) each)."
    )
    ci = f"95% CI {_pct(lo)} to {_pct(hi)}"
    k = m.get("pass@k", {})
    metrics = [
        Metric("mean", "Mean score (pass@1)", mean, "pct", 1, ci, True),
        Metric("items", "Items", n_items, "int", 0, "", True),
    ]
    if n > 1:
        metrics += [
            Metric(
                f"pass_at_{n}", f"pass@{n}", k.get(str(n)), "pct", 1, "unbiased estimator", True
            ),
            Metric("maj_at_n", f"maj@{n}", m.get("maj@n"), "pct", 1, "majority read answer"),
        ]
    if "macro_f1" in m:
        metrics += [
            Metric("macro_f1", "Macro-F1", m["macro_f1"], "number", 3),
            Metric("mcc", "MCC", m["mcc"], "number", 3),
        ]
    metrics.append(
        Metric("missing", "Items without a response", result.get("missing", 0), "int", 0)
    )
    findings = []
    if result.get("missing"):
        findings.append(
            {
                "id": "missing_responses",
                "severity": "high",
                "title": f"{result['missing']} item(s) had no response and scored 0",
                "fix": "Rerun with the same --cache file to retry the failed requests.",
            }
        )
    ungraded = [i for i in failed_items(result) if any(s["response"] for s in result["samples"][i])]
    if ungraded:
        findings.append(
            {
                "id": "ungraded_responses",
                "severity": "high",
                "title": f"{len(ungraded)} item(s) lack the judge's verdict or some of their "
                "samples, which score 0",
                "fix": "Rerun with the same --cache file to retry what failed.",
            }
        )
    if result.get("unread"):
        findings.append(
            {
                "id": "unread_responses",
                "severity": "medium",
                "title": f"{_pct(_unread(result))} of the responses held no single answer that "
                "the scorer could read, and scored 0",
                "fix": "Read them in the result file. If the model answers in another form, ask "
                "for a last line `Final answer: ...` in its prompt, or raise --max-tokens when "
                "they are cut off.",
            }
        )
    if result.get("cut_off"):
        replies = sum(map(len, result["samples"].values()))
        findings.append(
            {
                "id": "cut_off_responses",
                "severity": "medium",
                "title": f"{_pct(result['cut_off'] / replies)} of the responses were cut off at "
                "the token limit",
                "fix": "Raise the token limit (--max-tokens) and rerun: a response that stops "
                "before its answer scores 0 whatever the model knows.",
            }
        )
    boot = m.get("bootstrap", {})
    card = ResearchCard(
        kind="bench",
        title=f"{bench}: {model}",
        question=f"How accurate is {model} on {spec.get('title') or bench} ({n_items} items)?",
        claim=claim,
        verdict="descriptive",
        metrics=tuple(metrics),
        evidence={
            "n_obs": n_items,
            "benchmark": bench,
            "split": result.get("split"),
            "runner": result.get("runner"),
            "items_sha256": result["items_sha256"],
            "n_samples": n,
            "missing": result.get("missing", 0),
            "bootstrap_resamples": boot.get("resamples"),
            "findings": findings,
        },
        limits=(
            "Descriptive: one model, one set of items; no hypothesis was tested.",
            "The interval is a cluster bootstrap over item groups; it does not cover "
            "sampling-temperature variation unless n > 1.",
            "Public benchmark items may be in a model's training data.",
        ),
        provenance={
            "data": {"source": f"vietquant evals {bench}", "fingerprint": result["items_sha256"]},
            "seed": boot.get("seed", BOOTSTRAP_SEED),
            "config_hash": result.get("config_hash", ""),
            "code_version": code_version,
            "command": command,
        },
        cost=cost or Cost(),
        tags=("evals", bench, str(spec.get("domain") or "")),
    )
    return card.sealed()
