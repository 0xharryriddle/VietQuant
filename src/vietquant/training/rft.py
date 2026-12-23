"""Rejection-sampling fine-tuning data: sample a model, keep what the reward accepts.

The loop behind STaR, RFT and on-policy preference data, with the same rewards as RL
(:mod:`vietquant.training.rewards`) and the same sampler as the evaluations
(:func:`vietquant.evals.run.generate`):

1. read prompts that carry a ground truth: the ``rlvr``, ``verl`` or ``trl`` files of
   ``vietquant training from-evals``, or the ``rlvr`` files of a ``vietquant training build``;
2. sample ``n`` completions per prompt from any OpenAI-compatible endpoint;
3. grade each completion; a completion is *accepted* when its reward is at least ``threshold``.
   One that was cut off at ``max_tokens`` is neither accepted nor rejected: as training text it
   would teach the model to stop in the middle of a sentence;
4. write

   * ``sft/train.chat.jsonl``: prompt plus an accepted completion (``keep`` accepted completions
     per prompt, distinct texts only, ranked by :data:`SELECTION`: completions that show
     working before the final answer first, then those nearest the median length of the
     accepted ones, so the loop does not drift towards bare guessed numbers);
   * ``dpo/train.dpo.jsonl``: TRL conversational pairs, an accepted completion as ``chosen`` and
     a rejected one as ``rejected`` (``pairs`` per prompt), from prompts with both;
   * ``stats.json``: per source benchmark, prompts, how many failed (a request error left them
     with fewer than ``n`` samples), samples, how many were cut off, the share of accepted samples,
     how many of the prompts that did not fail are solved (at least one accepted sample) and their
     share (pass@n), and rows written;
   * ``manifest.json``: every file with rows, bytes and SHA-256.

Rows keep the source row's ``id``, benchmark and licence.  Nothing is invented: every kept text is
a model sample, and every accept/reject is a scorer verdict.  Prompts whose model never succeeds
yield no SFT row; that is the point of the filter, and ``stats.json`` shows how many.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _json_lines
from vietquant.training.records import TrainingDataError

__all__ = ["SELECTION", "RftReport", "load_prompts", "rejection_sample", "write_rft"]

#: How ``write_rft`` ranks accepted completions (recorded in ``stats.json``).
SELECTION = "working shown first, then nearest the median accepted length, then shorter"


def _shows_working(text: str) -> bool:
    """True when ``text``, reasoning removed, has a non-empty line before the line that states
    its final answer."""
    from vietquant.training.verify import split_final

    found = split_final(text)
    return found is not None and bool(found[0].rpartition("\n")[0].strip())


def _rank_accepted(texts: Iterable[str]) -> list[str]:
    """Distinct accepted completions in :data:`SELECTION` order."""
    unique = sorted(set(texts))
    if not unique:
        return []
    lengths = sorted(len(t) for t in unique)
    median = lengths[len(lengths) // 2]
    return sorted(unique, key=lambda t: (not _shows_working(t), abs(len(t) - median), len(t), t))


def _json_field(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    prompt = _json_field(row.get("prompt") or row.get("messages"))
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    if isinstance(prompt, list) and all(isinstance(m, Mapping) for m in prompt):
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]
    raise TrainingDataError("row has no prompt (a string or a list of chat messages)")


def _ground_truth(row: Mapping[str, Any]) -> Any:
    reward_model = _json_field(row.get("reward_model"))
    if isinstance(reward_model, Mapping) and reward_model.get("ground_truth") is not None:
        return reward_model["ground_truth"]
    for key in ("ground_truth", "answer"):
        if row.get(key) is not None:
            return row[key]
    raise TrainingDataError("row has no ground truth (reward_model.ground_truth, ground_truth)")


def load_prompts(paths: Iterable[Path | str], *, limit: int | None = None) -> list[Any]:
    """Prompt rows with a ground truth, as :class:`~vietquant.evals.core.EvalItem` objects."""
    from vietquant.evals.core import EvalItem, item_id
    from vietquant.training.rewards import parse_ground_truth

    items: list[Any] = []
    seen: set[str] = set()
    for path in paths:
        path = Path(path)
        for number, line in _json_lines(path.read_text(encoding="utf-8")):
            try:
                row = json.loads(line)
                messages = _messages(row)
                target = parse_ground_truth(_ground_truth(row))
            except (json.JSONDecodeError, TrainingDataError, ValueError, KeyError) as exc:
                raise TrainingDataError(f"{path}:{number}: {exc}") from None
            info = _json_field(row.get("extra_info")) or {}
            meta = _json_field(row.get("meta")) or {}
            benchmark = str(
                (info.get("benchmark") if isinstance(info, Mapping) else None)
                or row.get("benchmark")
                or str(row.get("data_source", "bank")).removeprefix("vietquant/")
            )
            ident = str(row.get("id") or item_id("rft", messages, target.to_dict()))
            if ident in seen:
                continue
            seen.add(ident)
            items.append(
                EvalItem(
                    id=ident,
                    benchmark=benchmark,
                    split="train",
                    messages=tuple(messages),
                    target=target,
                    group=ident,
                    lang=str(row.get("lang") or "en"),
                    meta={
                        "license": str(
                            (info.get("license") if isinstance(info, Mapping) else None)
                            or row.get("license")
                            or ""
                        ),
                        "question": (meta.get("question") if isinstance(meta, Mapping) else None)
                        or "",
                    },
                )
            )
            if limit is not None and len(items) >= limit:
                return items
    return items


@dataclass(frozen=True)
class RftReport:
    """What :func:`rejection_sample` found: graded samples per item and summary counts."""

    graded: dict[str, list[tuple[str, float]]]  # item id -> [(complete completion, reward)]
    errors: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    cut_off: dict[str, int] = field(default_factory=dict)  # item id -> samples left out


def rejection_sample(
    items: Sequence[Any],
    config: Any,
    *,
    n: int = 4,
    seed: int | None = 0,
    cache: Path | str | None = None,
    concurrency: int = 4,
    transport: Any = None,
    on_progress: Any = None,
) -> RftReport:
    """Sample ``n`` completions per item from the endpoint in ``config`` and grade them."""
    from vietquant.evals.run import generate
    from vietquant.training.rewards import reward

    generation = generate(
        items,
        config,
        n=n,
        seed=seed,
        cache=cache,
        concurrency=concurrency,
        transport=transport,
        on_progress=on_progress,
    )
    graded: dict[str, list[tuple[str, float]]] = {}
    for item in items:
        samples = generation.responses.get(item.id, [])
        cuts = generation.cut_off.get(item.id, [])
        graded[item.id] = [
            (text, reward(text, item.target))
            for text, cut in zip(samples, cuts, strict=True)
            if not cut
        ]
    return RftReport(
        graded,
        dict(generation.errors),
        dict(generation.usage),
        {**generation.settings, "n": n, "seed": seed, "model": config.model},
        {ident: sum(cuts) for ident, cuts in generation.cut_off.items()},
    )


def write_rft(
    items: Sequence[Any],
    report: RftReport,
    out: Path | str,
    *,
    threshold: float = 1.0,
    keep: int = 1,
    pairs: int = 1,
) -> dict[str, Any]:
    """Write the SFT and DPO files, ``stats.json`` and ``manifest.json`` into ``out``."""
    from vietquant.training.export import write_jsonl

    if not 0 < threshold <= 1:
        raise TrainingDataError("threshold must be in (0, 1]")
    if keep < 0 or pairs < 0 or keep + pairs == 0:
        raise TrainingDataError("keep and pairs must be >= 0, and not both 0")
    out = Path(out)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    counts = ("prompts", "failed", "samples", "cut_off", "accepted", "solved", "sft", "dpo")
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: dict.fromkeys(counts, 0))
    for item in items:
        samples = report.graded.get(item.id, [])
        cut_off = report.cut_off.get(item.id, 0)
        row = stats[item.benchmark]
        row["prompts"] += 1
        row["failed"] += item.id in report.errors
        row["samples"] += len(samples) + cut_off
        row["cut_off"] += cut_off
        good = _rank_accepted(t for t, r in samples if r >= threshold)
        bad = sorted(
            {t for t, r in samples if r < threshold} - set(good), key=lambda t: (len(t), t)
        )
        row["accepted"] += sum(1 for _, r in samples if r >= threshold)
        row["solved"] += bool(good) and item.id not in report.errors
        prompt = [dict(m) for m in item.messages]
        source = {
            "id": item.id,
            "benchmark": item.benchmark,
            "license": item.meta.get("license", ""),
        }
        for text in good[:keep]:
            sft_rows.append(
                {"messages": [*prompt, {"role": "assistant", "content": text}], **source}
            )
            row["sft"] += 1
        for chosen, rejected in list(zip(good, bad, strict=False))[:pairs]:
            dpo_rows.append(
                {
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    **source,
                }
            )
            row["dpo"] += 1
    files = []
    if keep:
        files.append({"family": "sft", **write_jsonl(out / "sft" / "train.chat.jsonl", sft_rows)})
        files[-1]["path"] = "sft/train.chat.jsonl"
    if pairs:
        files.append({"family": "dpo", **write_jsonl(out / "dpo" / "train.dpo.jsonl", dpo_rows)})
        files[-1]["path"] = "dpo/train.dpo.jsonl"
    summary = {
        "settings": report.settings,
        "selection": SELECTION,
        "threshold": threshold,
        "keep": keep,
        "pairs": pairs,
        "errors": len(report.errors),
        "usage": report.usage,
        "benchmarks": {
            name: {
                **row,
                "accept_rate": row["accepted"] / row["samples"] if row["samples"] else 0.0,
                "pass_at_n": row["solved"] / max(row["prompts"] - row["failed"], 1),
            }
            for name, row in sorted(stats.items())
        },
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(
        json.dumps({"name": "vietquant-rft", "files": files}, indent=2) + "\n"
    )
    return summary
