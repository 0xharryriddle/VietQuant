"""Turn the train splits of evaluation benchmarks into post-training data, with decontamination.

``from_evals`` loads the ``train_splits`` of the selected benchmarks
(:func:`vietquant.evals.fetch.load_items`), drops every prompt whose word n-grams overlap the
*evaluation* splits of a chosen suite, and writes a dataset directory::

    <out>/rlvr/train.rlvr.jsonl          prompt + Target (reward_model.ground_truth) + extra_info
    <out>/verl/train.verl.jsonl          verl schema (data_source, prompt, ability, reward_model,
                                         extra_info); ``--parquet`` adds train.verl.parquet
    <out>/trl/train.trl.jsonl            prompt-only GRPO / RLOO rows with a ground_truth column
    <out>/sft_prompt/train.sft_prompt.jsonl   prompts without answers, for rejection sampling
    <out>/README.md  manifest.json  stats.json

Rows carry a target, not a solution: RLVR trains against the scorer, and the SFT-prompt rows
are inputs for sampling and filtering with a model.  Every row records its benchmark, split and
licence; the card lists each licence.  Benchmarks whose licence forbids commercial use
(``spec.commercial`` False) are refused unless ``allow_noncommercial``.  Judge-scored and
adapter-tier benchmarks have no rule reward and are skipped (and reported).

Decontamination compares the non-system messages of a training prompt with those of every
evaluation item, by word n-grams (:class:`vietquant.training.decontam.NgramIndex`).  The
default ``n`` is 13, the GPT-3 maximum.  GPT-3 actually used a variable N: the 5th percentile
of example length in words, clamped to 8..13; ``n="auto"`` does that.  A row is dropped when
more than ``threshold`` (default 0) of its n-grams occur in the reference.  Overlaps are
reported per training benchmark and per evaluation benchmark.

Nothing is imported from :mod:`vietquant.evals` until a function runs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _json_lines
from vietquant.distribution import extra_install_command
from vietquant.training import decontam
from vietquant.training.export import write_jsonl
from vietquant.training.records import TrainingDataError

__all__ = [
    "FORMATS",
    "FromEvalsResult",
    "Reference",
    "auto_n",
    "build_reference",
    "decontaminate_dir",
    "from_evals",
    "item_question",
    "item_text",
    "row_question",
    "SCOPES",
    "resolve",
    "row_text",
]

FORMATS = ("rlvr", "verl", "trl", "sft_prompt")
_SENSITIVITY = (0.0, 0.05, 0.1, 0.25, 0.5, 0.9)


# ---------------------------------------------------------------------- registry and loading


def _registry() -> Any:
    from vietquant.evals import registry

    return registry


def _load(benchmark_id: str, split: str, *, limit: int | None, offline: bool) -> list[Any]:
    from vietquant.evals.fetch import load_items

    return load_items(benchmark_id, split=split, limit=limit, offline=offline)


def resolve(selector: str | Sequence[str]) -> list[Any]:
    """Benchmark specs for ``selector``: comma-separated suite names and benchmark ids."""
    from vietquant.evals.core import EvalError
    from vietquant.plugins import PluginError

    tokens = selector.split(",") if isinstance(selector, str) else list(selector)
    registry = _registry()
    specs: list[Any] = []
    seen: set[str] = set()
    for token in (t.strip() for t in tokens):
        if not token:
            continue
        ids = registry.SUITES[token] if token in registry.SUITES else (token,)
        for benchmark_id in ids:
            if benchmark_id in seen:
                continue
            try:
                specs.append(registry.get(benchmark_id))
            except (KeyError, EvalError) as exc:
                if isinstance(exc.__cause__, PluginError):
                    raise TrainingDataError(str(exc)) from None
                suites = ", ".join(sorted(registry.SUITES))
                raise TrainingDataError(
                    f"unknown benchmark or suite {benchmark_id!r}; suites: {suites}"
                ) from None
            seen.add(benchmark_id)
    if not specs:
        raise TrainingDataError("no benchmark selected")
    return specs


# ---------------------------------------------------------------------- texts and references


def _user_text(messages: Iterable[Mapping[str, Any]]) -> str:
    return "\n".join(
        str(m.get("content", "")) for m in messages if m.get("role") in ("user", "human")
    )


def item_text(item: Any) -> str:
    """The text compared in decontamination: the user messages of an item (the system message
    is shared boilerplate, and answers are not compared)."""
    return _user_text(item.messages)


def row_text(row: Mapping[str, Any]) -> str:
    """The comparable text of a training row of any VietQuant format: user turns of
    ``prompt`` / ``messages`` / ``conversations``, a string ``prompt``, ``instruction`` +
    ``input``, or a corpus ``text``."""
    parts: list[str] = []
    for key in ("prompt", "messages", "conversations"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, Sequence):
            turns = [
                {
                    "role": m.get("role") or m.get("from"),
                    "content": m.get("content", m.get("value")),
                }
                for m in value
                if isinstance(m, Mapping)
            ]
            parts.append(_user_text(turns))
    for key in ("instruction", "input", "text"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(p for p in parts if p)


SCOPES = ("question", "full")


def _last_user(turns: Iterable[Mapping[str, Any]]) -> str:
    users = [str(t.get("content", "")) for t in turns if t.get("role") in ("user", "human")]
    return users[-1] if users else ""


def item_question(item: Any) -> str:
    """The question of an item without its context: ``meta["question"]`` when the adapter sets
    it, else the last user message."""
    question = (item.meta or {}).get("question")
    if isinstance(question, str) and question.strip():
        return question
    return _last_user(item.messages)


def row_question(row: Mapping[str, Any]) -> str:
    """The question of a training row: ``question`` in ``meta`` / ``extra_info`` / the row, else
    the last user turn of ``prompt`` / ``messages`` / ``conversations``, else its whole text."""
    for source in (row.get("meta"), row.get("extra_info"), row):
        if isinstance(source, Mapping):
            question = source.get("question")
            if isinstance(question, str) and question.strip():
                return question
    for key in ("prompt", "messages", "conversations"):
        value = row.get(key)
        if isinstance(value, Sequence) and not isinstance(value, str):
            turns = [
                {
                    "role": m.get("role") or m.get("from"),
                    "content": m.get("content", m.get("value")),
                }
                for m in value
                if isinstance(m, Mapping)
            ]
            if last := _last_user(turns):
                return last
    return row_text(row)


def pair_key(full: str, question: str) -> str:
    """Hash of (context, question): the normalised prompt minus the question, plus the question."""
    norm_full = " ".join(decontam.tokens(full))
    norm_question = " ".join(decontam.tokens(question))
    context = norm_full
    if norm_question and norm_question in norm_full:
        context = norm_full.replace(norm_question, "", 1)
    return hashlib.sha256(f"{context}\x00{norm_question}".encode()).hexdigest()


def auto_n(texts: Iterable[str], *, low: int = 8, high: int = decontam.DEFAULT_N) -> int:
    """GPT-3's variable N: the 5th percentile of the lengths (in words) of the reference
    examples, clamped to ``low..high`` (no texts: ``high``)."""
    lengths = sorted(len(decontam.tokens(t)) for t in texts)
    if not lengths:
        return high
    return max(low, min(high, lengths[int(0.05 * (len(lengths) - 1))]))


@dataclass
class Reference:
    """Evaluation prompts as n-gram indexes: one per benchmark plus a combined screen."""

    n: int
    indexes: dict[str, decontam.NgramIndex]
    combined: decontam.NgramIndex
    items: dict[str, int]
    missing: dict[str, str] = field(default_factory=dict)
    scope: str = "question"
    pairs: dict[str, str] = field(default_factory=dict)

    def check_row(
        self, full: str, question: str, threshold: float = 0.0
    ) -> tuple[float, list[str], bool]:
        """``(overlap, benchmarks hit, exact)`` for a prompt.  The n-gram overlap is taken on the
        question (scope ``question``; a question shorter than ``n`` words has no n-gram to
        compare and is left to the pair check) or on the whole prompt (``full``).  A prompt
        whose (context, question) pair equals an evaluation item's is always a hit (``exact``)."""
        owner = self.pairs.get(pair_key(full, question))
        if self.scope == "question":
            if len(decontam.tokens(question)) < self.n:
                fraction, hits = 0.0, []
            else:
                fraction, hits = self.check(question, threshold)
        else:
            fraction, hits = self.check(full, threshold)
        if owner is not None and owner not in hits:
            hits = [*hits, owner]
        return fraction, hits, owner is not None

    def check(self, text: str, threshold: float = 0.0) -> tuple[float, list[str]]:
        """``(overlap with the whole reference, [benchmarks whose index overlaps > threshold])``."""
        fraction = self.combined.overlap(text)
        if fraction <= threshold:
            return fraction, []
        return fraction, [b for b, index in self.indexes.items() if index.overlap(text) > threshold]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "scope": self.scope,
            "exact_pairs": len(self.pairs),
            "benchmarks": dict(self.items),
            "ngrams": len(self.combined),
            "unavailable": dict(self.missing),
        }


def build_reference(
    selector: str | Sequence[str],
    *,
    n: int | str = decontam.DEFAULT_N,
    offline: bool = False,
    skip_unavailable: bool = False,
    scope: str = "question",
    load: Callable[..., list[Any]] | None = None,
) -> Reference:
    """Index the evaluation split of every benchmark in ``selector``.

    A benchmark that cannot be loaded (gated without a token, no network) is an error, or with
    ``skip_unavailable`` is listed in ``Reference.missing`` and left out.  ``scope`` is
    ``question`` (index the questions, :func:`item_question`) or ``full`` (the whole prompt)."""
    from vietquant.evals.core import EvalError

    if scope not in SCOPES:
        raise TrainingDataError(f"scope must be one of {', '.join(SCOPES)}")
    pairs: dict[str, str] = {}

    load = load or _load
    texts: dict[str, list[str]] = {}
    missing: dict[str, str] = {}
    for spec in resolve(selector):
        try:
            items = load(spec.id, spec.eval_split, limit=None, offline=offline)
        except EvalError as exc:
            if not skip_unavailable:
                raise TrainingDataError(
                    f"cannot load {spec.id} for decontamination: {exc} "
                    "(pass --skip-unavailable to leave it out and report it)"
                ) from None
            missing[spec.id] = str(exc)
            continue
        texts[spec.id] = [item_question(i) if scope == "question" else item_text(i) for i in items]
        for i in items:
            pairs.setdefault(pair_key(item_text(i), item_question(i)), spec.id)
    if not texts:
        raise TrainingDataError("no reference benchmark could be loaded")
    size = auto_n(t for ts in texts.values() for t in ts) if n == "auto" else n
    if isinstance(size, str):
        raise TrainingDataError("n must be a positive integer or 'auto'")
    if scope == "question":  # shorter than n words: no n-gram to compare, the pair check covers it
        texts = {b: [t for t in ts if len(decontam.tokens(t)) >= size] for b, ts in texts.items()}
    indexes = {b: decontam.NgramIndex(ts, n=size) for b, ts in texts.items()}
    combined = decontam.NgramIndex((t for ts in texts.values() for t in ts), n=size)
    counts = {b: len(ts) for b, ts in texts.items()}
    return Reference(size, indexes, combined, counts, missing, scope, pairs)


# ---------------------------------------------------------------------- rows


def _ability(spec: Any) -> str:
    return f"{spec.domain}_{spec.family}"


def _target_json(item: Any) -> str:
    return json.dumps(item.target.to_dict(), ensure_ascii=False, sort_keys=True)


def _rlvr_row(item: Any, license: str) -> dict[str, Any]:
    return {
        "id": item.id,
        "prompt": [dict(m) for m in item.messages],
        "data_source": f"vietquant/{item.benchmark}",
        "reward_model": {"style": "rule", "ground_truth": _target_json(item)},
        "extra_info": {
            "benchmark": item.benchmark,
            "split": item.split,
            "id": item.id,
            "license": license,
        },
        "meta": {"question": item_question(item)},
    }


def _sft_prompt_row(item: Any, license: str) -> dict[str, Any]:
    return {
        "id": item.id,
        "messages": [dict(m) for m in item.messages],
        "benchmark": item.benchmark,
        "split": item.split,
        "license": license,
        "lang": item.lang,
        "question": item_question(item),
    }


def _row(fmt: str, item: Any, spec: Any, index: int) -> dict[str, Any]:
    from vietquant.training.integrations.trl import trl_row
    from vietquant.training.integrations.verl import verl_row

    license = spec.license
    if fmt == "rlvr":
        return _rlvr_row(item, license)
    if fmt == "sft_prompt":
        return _sft_prompt_row(item, license)
    target = item.target.to_dict()
    common = {
        "id": item.id,
        "benchmark": item.benchmark,
        "split": item.split,
        "license": license,
        "lang": item.lang,
    }
    if fmt == "trl":
        return trl_row(item.messages, target, question=item_question(item), **common)
    return verl_row(
        item.messages,
        target,
        index=index,
        ability=_ability(spec),
        question=item_question(item),
        **common,
    )


def write_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Write ``rows`` as one parquet file with pyarrow (the ``data`` extra)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise TrainingDataError(
            f"parquet output needs pyarrow: {extra_install_command('data')} "
            "(JSONL is always written)"
        ) from None
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([dict(r) for r in rows]), path)
    data = path.read_bytes()
    return {
        "path": path.name,
        "rows": len(rows),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


# ---------------------------------------------------------------------- from-evals


@dataclass
class FromEvalsResult:
    out_dir: Path
    manifest: dict[str, Any]
    report: dict[str, Any]


def _skip_reason(spec: Any) -> str | None:
    if spec.tier == "adapter":
        return "adapter benchmark: runs in an outside environment"
    if spec.judge:
        return "scored by an LLM judge: no rule reward"
    if not spec.train_splits:
        return "no train split"
    return None


def _fail_noncommercial(specs: Sequence[Any]) -> None:
    refused = [f"{s.id} ({s.license})" for s in specs if not s.commercial]
    if refused:
        raise TrainingDataError(
            "refusing non-commercial benchmarks: "
            + ", ".join(refused)
            + "; pass --allow-noncommercial to use them anyway, and keep the result non-commercial"
        )


def from_evals(
    selector: str | Sequence[str],
    out_dir: Path,
    *,
    formats: Sequence[str] = ("rlvr",),
    against: str | Sequence[str] | None = None,
    n: int | str = decontam.DEFAULT_N,
    threshold: float = 0.0,
    allow_noncommercial: bool = False,
    limit: int | None = None,
    offline: bool = False,
    parquet: bool = False,
    skip_unavailable: bool = False,
    scope: str = "question",
    force: bool = False,
    name: str = "vietquant-evals-train",
    command: str = "",
) -> FromEvalsResult:
    """Build the dataset directory described in the module docstring.

    ``against`` selects the benchmarks whose *evaluation* splits are the decontamination
    reference (suite names and ids); ``None`` disables decontamination."""
    from vietquant.evals.core import EvalError

    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        raise TrainingDataError(f"formats must be from {', '.join(FORMATS)}; got {unknown}")
    if parquet and not _have_pyarrow():
        raise TrainingDataError(
            f"--parquet needs pyarrow: {extra_install_command('data')} (or drop --parquet)"
        )
    specs = resolve(selector)
    skipped = {s.id: r for s in specs if (r := _skip_reason(s))}
    usable = [s for s in specs if s.id not in skipped]
    if not allow_noncommercial:
        _fail_noncommercial(usable)
    if not usable:
        raise TrainingDataError(
            "nothing to build: " + "; ".join(f"{b}: {r}" for b, r in skipped.items())
        )
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force:
            raise TrainingDataError(f"{out_dir} is not empty; pass --force to replace")
        shutil.rmtree(out_dir)

    reference = (
        build_reference(
            against, n=n, offline=offline, skip_unavailable=skip_unavailable, scope=scope
        )
        if against
        else None
    )

    rows: dict[str, list[dict[str, Any]]] = {fmt: [] for fmt in formats}
    per_benchmark: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    index = 0
    for spec in usable:
        stats = per_benchmark[spec.id] = {
            "license": spec.license,
            "commercial": spec.commercial,
            "splits": list(spec.train_splits),
            "read": 0,
            "unscorable": 0,
            "dropped": 0,
            "exact_duplicates": 0,
            "kept": 0,
            "overlaps": {},
            "dropped_ids": [],
        }
        overlaps: Counter[str] = Counter()
        fractions: list[float] = []
        for split in spec.train_splits:
            try:
                items = _load(spec.id, split, limit=limit, offline=offline)
            except EvalError as exc:
                raise TrainingDataError(f"cannot load {spec.id}/{split}: {exc}") from None
            for item in items:
                stats["read"] += 1
                if item.target.scorer == "judge":
                    stats["unscorable"] += 1
                    continue
                if item.id in seen:
                    continue
                if reference is not None:
                    fraction, hits, exact = reference.check_row(
                        item_text(item), item_question(item), threshold
                    )
                    fractions.append(fraction)
                    stats["exact_duplicates"] += exact
                    if hits:
                        stats["dropped"] += 1
                        stats["dropped_ids"].append(item.id)
                        overlaps.update(hits)
                        continue
                seen.add(item.id)
                stats["kept"] += 1
                for fmt in formats:
                    rows[fmt].append(_row(fmt, item, spec, index))
                index += 1
        stats["overlaps"] = dict(sorted(overlaps.items()))
        stats["dropped_ids"] = stats["dropped_ids"][:20]
        if reference is not None:
            stats["dropped_at"] = {f"{t:g}": sum(f > t for f in fractions) for t in _SENSITIVITY}

    files: list[dict[str, Any]] = []
    configs: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    for fmt in formats:
        rel = f"{fmt}/train.{fmt}.jsonl"
        info = write_jsonl(out_dir / rel, rows[fmt])
        info["path"] = rel
        files.append(info)
        configs[fmt] = {"train": rel}
        counts[fmt] = {"train": len(rows[fmt])}
        if parquet:
            prel = f"{fmt}/train.{fmt}.parquet"
            pinfo = write_parquet(out_dir / prel, rows[fmt])
            pinfo["path"] = prel
            files.append(pinfo)

    report = {
        "benchmarks": per_benchmark,
        "skipped": skipped,
        "decontamination": None
        if reference is None
        else {**reference.to_dict(), "threshold": threshold, "against": _ids(reference)},
        "licenses": sorted({s.license for s in usable}),
    }
    manifest = {
        "name": name,
        "kind": "evals-train",
        "files": sorted(files, key=lambda f: f["path"]),
        "counts": counts,
        "benchmarks": sorted(per_benchmark),
        "licenses": report["licenses"],
        "command": command,
    }
    (out_dir / "README.md").write_text(
        _card(name, usable, report, configs, counts, command, formats), encoding="utf-8"
    )
    (out_dir / "stats.json").write_text(
        json.dumps({"counts": counts, **report}, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return FromEvalsResult(out_dir, manifest, report)


def _ids(reference: Reference) -> list[str]:
    return sorted(reference.indexes)


def _have_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def _card(
    name: str,
    specs: Sequence[Any],
    report: Mapping[str, Any],
    configs: Mapping[str, Mapping[str, str]],
    counts: Mapping[str, Mapping[str, int]],
    command: str,
    formats: Sequence[str],
) -> str:
    licenses = report["licenses"]
    front = [
        "---",
        f"pretty_name: {json.dumps(name)}",
        "license: " + (licenses[0].lower().replace(" ", "-") if len(licenses) == 1 else "other"),
        "language:",
        "- en",
        "- vi",
        "task_categories:",
        "- question-answering",
        "tags:",
        "- finance",
        "- quantitative-finance",
        "- reinforcement-learning",
        "- rlvr",
        "configs:",
    ]
    for config, files in configs.items():
        front += [f"- config_name: {config}", "  data_files:"]
        for split, path in files.items():
            front += [f"  - split: {split}", f"    path: {json.dumps(path)}"]
    front += ["---", ""]
    lines = [
        f"# {name}",
        "",
        "Prompts with verifiable targets, built by [VietQuant](https://github.com/0xharryriddle/"
        "VietQuant) from the **train splits** of public benchmarks. This is not synthetic data: "
        "every row comes from a third-party dataset and keeps that dataset's licence. Rows "
        "carry a target for a rule-based scorer, not a worked solution.",
        "",
        "## Sources and licences",
        "",
        "| Benchmark | Train splits | Licence | Read | Kept | Dropped (overlap) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for spec in specs:
        s = report["benchmarks"][spec.id]
        flag = "" if spec.commercial else " (non-commercial)"
        lines.append(
            f"| `{spec.id}` | {', '.join(s['splits'])} | {spec.license}{flag} | {s['read']:,} | "
            f"{s['kept']:,} | {s['dropped']:,} |"
        )
    lines += [
        "",
        "Each row records its benchmark, split and licence (`extra_info` in `rlvr`/`verl`, "
        "top-level `license` in `trl`/`sft_prompt`). Check every licence before training or "
        "redistributing: the combined dataset is only as permissive as its most restrictive "
        "source.",
        "",
        "## Formats",
        "",
        "| Format | Rows | What it is |",
        "|---|---:|---|",
    ]
    meaning = {
        "rlvr": "prompt + Target JSON in `reward_model.ground_truth` (verl and TRL friendly)",
        "verl": "verl schema: `data_source`, `prompt`, `ability`, `reward_model`, `extra_info`",
        "trl": "prompt-only rows with a `ground_truth` column for GRPO / RLOO reward functions",
        "sft_prompt": "chat prompts without answers, for sampling and rejection filtering",
    }
    for fmt in formats:
        lines.append(f"| `{fmt}` | {counts[fmt]['train']:,} | {meaning[fmt]} |")
    deco = report["decontamination"]
    lines += ["", "## Decontamination", ""]
    if deco is None:
        lines.append("Not decontaminated against any evaluation split.")
    else:
        lines += [
            f"Training prompts were compared with the evaluation splits of "
            f"{', '.join(f'`{b}`' for b in deco['against'])} by word {deco['n']}-grams "
            f"(NFC, case-folded), scope **{deco['scope']}**: "
            + (
                "the question of each prompt, without its shared context (a question shorter "
                "than n words has no n-gram to compare)"
                if deco["scope"] == "question"
                else "the whole user prompt, context included"
            )
            + f". A row was dropped when more than "
            f"{deco['threshold']:.0%} of its n-grams occur in that reference "
            f"({deco['ngrams']:,} distinct n-grams from "
            f"{sum(deco['benchmarks'].values()):,} indexed items). Independently of scope, a row "
            f"whose (context, question) pair equals an evaluation item's was always dropped "
            f"({deco['exact_pairs']:,} evaluation pairs).",
            "",
            "| Training benchmark | Dropped | Overlapping evaluation benchmarks |",
            "|---|---:|---|",
        ]
        for bench, s in report["benchmarks"].items():
            hit = ", ".join(f"`{b}` {c}" for b, c in s["overlaps"].items()) or "none"
            lines.append(f"| `{bench}` | {s['dropped']:,} | {hit} |")
        lines += [
            "",
            "Rows that would be dropped at other thresholds (`--threshold`; the share of a "
            "row's n-grams found in the reference):",
            "",
            "| Training benchmark | " + " | ".join(f"> {t:g}" for t in _SENSITIVITY) + " |",
            "|---|" + "---:|" * len(_SENSITIVITY),
        ]
        for bench, s in report["benchmarks"].items():
            cells = " | ".join(f"{s['dropped_at'][f'{t:g}']:,}" for t in _SENSITIVITY)
            lines.append(f"| `{bench}` | {cells} |")
        if deco["unavailable"]:
            lines += [
                "",
                "Not available for decontamination (left out): "
                + ", ".join(f"`{b}`" for b in deco["unavailable"])
                + ".",
            ]
    if report["skipped"]:
        lines += ["", "## Skipped benchmarks", ""]
        lines += [f"- `{b}`: {why}" for b, why in report["skipped"].items()]
    lines += [
        "",
        "## Limits",
        "",
        "- N-gram decontamination catches verbatim and near-verbatim overlap, not paraphrases "
        "or the same problem from another source.",
        "- Targets are graded by VietQuant's scorers (`vietquant.training.rewards`); the "
        "scorers read the last `Final answer:` line, `<answer>` span or `\\boxed{}`.",
        "- Prompts and targets are third-party content; this card describes how they were "
        "selected, not their quality.",
        "",
        "Reproduce:",
        "",
        "```bash",
        command or "vietquant training from-evals --suite <suite> --out <dir>",
        "```",
        "",
    ]
    return "\n".join(front + lines)


# ---------------------------------------------------------------------- dataset decontamination


def _row_benchmark(row: Mapping[str, Any]) -> str:
    for source in (row, row.get("extra_info") or {}, row.get("meta") or {}):
        for key in ("benchmark", "task"):
            if isinstance(source, Mapping) and source.get(key):
                return str(source[key])
    return "?"


def decontaminate_dir(
    dataset_dir: Path,
    reference: Reference,
    *,
    threshold: float = 0.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Check every ``*.jsonl`` data file of ``dataset_dir`` against ``reference``.

    Returns ``{files: {path: {rows, flagged, unreadable, overlaps}}, rows, flagged,
    by_benchmark}``.  With ``out_dir`` the rows that pass are written to the same relative
    paths there (the report is written as ``decontamination.json``); the input is never
    modified."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise TrainingDataError(f"{dataset_dir} is not a directory")
    if out_dir is not None and Path(out_dir).resolve() == dataset_dir.resolve():
        raise TrainingDataError("--out must differ from the dataset directory")
    skip_root = Path(out_dir).resolve() if out_dir is not None else None
    files: dict[str, Any] = {}
    by_benchmark: dict[str, dict[str, Any]] = {}
    for path in sorted(dataset_dir.rglob("*.jsonl")):
        if skip_root is not None and path.resolve().is_relative_to(skip_root):
            continue
        rel = path.relative_to(dataset_dir).as_posix()
        kept: list[Any] = []  # the JSON values of the lines that pass, objects or not
        stats = {
            "rows": 0,
            "flagged": 0,
            "unreadable": 0,
            "exact_duplicates": 0,
            "overlaps": Counter(),
        }
        for number, line in _json_lines(path.read_text(encoding="utf-8")):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise TrainingDataError(f"{path}:{number}: invalid JSON line") from None
            stats["rows"] += 1
            record = row if isinstance(row, Mapping) else {}  # a JSON list or scalar: unreadable
            bench = by_benchmark.setdefault(_row_benchmark(record), {"rows": 0, "flagged": 0})
            bench["rows"] += 1
            text = row_text(record)
            if not text:
                stats["unreadable"] += 1
                kept.append(row)
                continue
            _, hits, exact = reference.check_row(text, row_question(record), threshold)
            stats["exact_duplicates"] += exact
            if hits:
                stats["flagged"] += 1
                bench["flagged"] += 1
                stats["overlaps"].update(hits)
            else:
                kept.append(row)
        stats["overlaps"] = dict(sorted(stats["overlaps"].items()))
        files[rel] = stats
        if out_dir is not None:
            write_jsonl(Path(out_dir) / rel, kept)
    if not files:
        raise TrainingDataError(f"no .jsonl files under {dataset_dir}")
    report = {
        "files": files,
        "rows": sum(f["rows"] for f in files.values()),
        "flagged": sum(f["flagged"] for f in files.values()),
        "by_benchmark": dict(sorted(by_benchmark.items())),
        "reference": reference.to_dict(),
        "threshold": threshold,
    }
    if out_dir is not None:
        (Path(out_dir) / "decontamination.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report
