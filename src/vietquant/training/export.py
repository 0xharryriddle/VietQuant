"""Write training records in the formats post-training frameworks read, plus a dataset card.

Formats (one JSON object per line, UTF-8, sorted keys, ``\\n``-terminated, so equal records give
byte-identical files):

=============  ===============================================================================
``chat``       ``{"id", "messages": [system?, user, assistant], "meta"}``: OpenAI / TRL SFT.
``sharegpt``   ``{"id", "system", "conversations": [{"from": "human"|"gpt", "value"}]}``:
               LLaMA-Factory, Axolotl.
``alpaca``     ``{"id", "instruction", "input", "output", "system"}``.
``rlvr``       ``{"id", "prompt": [messages], "answer": Answer, "data_source", "reward_model":
               {"style": "rule", "ground_truth": <answer JSON text>}, "meta"}``: TRL GRPO (pass
               :func:`vietquant.training.verify.trl_reward`) and verl.
``dpo``        ``{"id", "prompt": [messages], "chosen": [assistant], "rejected": [assistant],
               "defect", "meta"}``: TRL DPO/ORPO conversational form.
``kto``        two unpaired rows per pair, ``{"id", "prompt", "completion", "label"}``.
``openai``     ``{"id", "messages", "tools", "meta"}``: tool-calling SFT.
``sharegpt_tools``  LLaMA-Factory function-calling form of a trajectory.
``corpus``     :meth:`Document.to_dict` rows: pre-training text.
=============  ===============================================================================

The card (:func:`dataset_card`) follows the Hugging Face dataset card layout: YAML front matter
with ``configs`` pointing at the files, then what the data is, how it was made and verified, and
its limits.  It states plainly that the data is synthetic and computed, not market advice.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.training.records import (
    Document,
    Example,
    PreferencePair,
    TrainingDataError,
    Trajectory,
)

__all__ = [
    "EXAMPLE_FORMATS",
    "PAIR_FORMATS",
    "TRAJECTORY_FORMATS",
    "dataset_card",
    "format_example",
    "format_pair",
    "format_trajectory",
    "write_jsonl",
]

EXAMPLE_FORMATS = ("chat", "sharegpt", "alpaca", "rlvr")
PAIR_FORMATS = ("dpo", "kto")
TRAJECTORY_FORMATS = ("openai", "sharegpt_tools")


def _dumps(row: Mapping[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Write ``rows`` as JSON Lines; return ``{path, rows, bytes, sha256}``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    size = 0
    with path.open("wb") as handle:
        for row in rows:
            line = (_dumps(row) + "\n").encode("utf-8")
            handle.write(line)
            digest.update(line)
            size += len(line)
            count += 1
    return {"path": path.name, "rows": count, "bytes": size, "sha256": digest.hexdigest()}


def _meta(example: Example) -> dict[str, Any]:
    return {
        "task": example.task,
        "domain": example.domain,
        "difficulty": example.difficulty,
        "lang": example.lang,
        "group": example.group,
        "input_digest": example.meta.get("input_digest"),
    }


def format_example(example: Example, fmt: str, *, reasoning: bool = True) -> dict[str, Any]:
    """One :class:`Example` as a row of ``fmt`` (one of :data:`EXAMPLE_FORMATS`)."""
    if fmt == "chat":
        return {
            "id": example.id,
            "messages": example.messages(reasoning=reasoning),
            "meta": _meta(example),
        }
    if fmt == "sharegpt":
        return {
            "id": example.id,
            "system": example.system,
            "conversations": [
                {"from": "human", "value": example.prompt},
                {"from": "gpt", "value": example.response(reasoning=reasoning)},
            ],
        }
    if fmt == "alpaca":
        return {
            "id": example.id,
            "instruction": example.prompt,
            "input": "",
            "output": example.response(reasoning=reasoning),
            "system": example.system,
        }
    if fmt == "rlvr":
        answer = example.answer.to_dict()
        return {
            "id": example.id,
            "prompt": example.prompt_messages(),
            "answer": answer,
            "data_source": f"vietquant/{example.task}",
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps(answer, ensure_ascii=False, sort_keys=True),
            },
            "meta": _meta(example),
        }
    raise TrainingDataError(f"unknown example format {fmt!r}; use {', '.join(EXAMPLE_FORMATS)}")


def format_pair(pair: PreferencePair, fmt: str) -> list[dict[str, Any]]:
    """One :class:`PreferencePair` as rows of ``fmt`` (``dpo``: one row, ``kto``: two)."""
    meta = {
        "task": pair.task,
        "lang": pair.lang,
        "group": pair.group,
        "defect": pair.defect,
        "input_digest": pair.meta.get("input_digest"),
    }
    prompt = [dict(m) for m in pair.prompt]
    if fmt == "dpo":
        return [
            {
                "id": pair.id,
                "prompt": prompt,
                "chosen": [{"role": "assistant", "content": pair.chosen}],
                "rejected": [{"role": "assistant", "content": pair.rejected}],
                "defect": pair.defect,
                "explanation": pair.explanation,
                "meta": meta,
            }
        ]
    if fmt == "kto":
        return [
            {
                "id": f"{pair.id}_{label}",
                "prompt": prompt,
                "completion": [{"role": "assistant", "content": text}],
                "label": label == "good",
                "meta": meta,
            }
            for label, text in (("good", pair.chosen), ("bad", pair.rejected))
        ]
    raise TrainingDataError(f"unknown preference format {fmt!r}; use {', '.join(PAIR_FORMATS)}")


def format_trajectory(trajectory: Trajectory, fmt: str) -> dict[str, Any]:
    """One :class:`Trajectory` as a row of ``fmt`` (one of :data:`TRAJECTORY_FORMATS`)."""
    from vietquant.training import trajectories

    meta = {"task": trajectory.task, "lang": trajectory.lang, "group": trajectory.group}
    if fmt == "openai":
        return {"id": trajectory.id, **trajectories.to_openai(trajectory), "meta": meta}
    if fmt == "sharegpt_tools":
        return {"id": trajectory.id, **trajectories.to_sharegpt(trajectory)}
    raise TrainingDataError(
        f"unknown trajectory format {fmt!r}; use {', '.join(TRAJECTORY_FORMATS)}"
    )


def document_row(document: Document) -> dict[str, Any]:
    return document.to_dict()


# --------------------------------------------------------------------------- dataset card

_FAMILY_TEXT = {
    "sft": (
        "Supervised fine-tuning",
        "Worked quantitative tasks. Every final answer was computed by VietQuant code (the oracle "
        "is named in `meta.oracle` of the raw records), and the response shows the steps with "
        "intermediate values.",
    ),
    "rlvr": (
        "Reinforcement learning with verifiable rewards",
        "Prompts with a machine-gradable answer. Score completions with "
        "`vietquant.training.verify.score` or pass `vietquant.training.verify.trl_reward` to "
        "TRL's `GRPOTrainer`.",
    ),
    "preference": (
        "Preference pairs",
        "The chosen response is the verified one; the rejected response carries one named "
        "defect (`defect`): wrong arithmetic, look-ahead bias, advice, overclaiming, ignored "
        "costs, missing steps, wrong units or a misstated market rule.",
    ),
    "agentic": (
        "Agentic tool use",
        "Multi-turn conversations in which an assistant calls VietQuant's research tools. Every "
        "tool result was produced by running the tool; the final answers quote only numbers "
        "the tools returned and report the trial count.",
    ),
    "pretrain": (
        "Pre-training corpus",
        "Cleaned, deduplicated documents: a bilingual glossary, venue rulebooks rendered from "
        "VietQuant's market data, method notes and simulated market commentary, plus any files "
        "the recipe ingested under their stated licence.",
    ),
}


def _yaml_text(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def dataset_card(
    *,
    name: str,
    recipe_sha256: str,
    code_version: str,
    langs: Sequence[str],
    configs: Mapping[str, Mapping[str, str]],
    counts: Mapping[str, Mapping[str, int]],
    stats: Mapping[str, Any],
    licenses: Sequence[str],
    command: str,
) -> str:
    """Hugging Face style ``README.md`` for a built dataset directory.

    ``configs`` maps a config name to ``{split: relative data file}``; ``counts`` maps a family to
    ``{split: rows}``; ``stats`` holds per-family breakdowns (tasks, domains, defects, kinds).
    """
    spdx = sorted({lic.lower() for lic in licenses}) or ["apache-2.0"]
    lines = ["---", f"pretty_name: {_yaml_text(name)}"]
    lines.append("license: " + (spdx[0] if len(spdx) == 1 else "other"))
    lines.append("language:")
    lines.extend(f"- {lang}" for lang in langs)
    lines += [
        "task_categories:",
        "- text-generation",
        "- question-answering",
        "tags:",
        "- finance",
        "- quantitative-finance",
        "- vietnam",
        "- synthetic",
        "- tool-use",
        "configs:",
    ]
    for config, files in configs.items():
        lines.append(f"- config_name: {config}")
        lines.append("  data_files:")
        for split, path in files.items():
            lines.append(f"  - split: {split}")
            lines.append(f"    path: {_yaml_text(path)}")
    lines += ["---", "", f"# {name}", ""]
    lines.append(
        "Training data for language models that work in quantitative finance and the "
        "Vietnamese market, built by [VietQuant](https://github.com/0xharryriddle/VietQuant) "
        "from a recipe. The data is synthetic: inputs are seeded simulations, and every answer "
        "and tool result was computed by VietQuant code. Nothing here is investment advice."
    )
    lines += ["", "## Contents", "", "| Family | What it trains | Train | Validation | Test |"]
    lines.append("|---|---|---:|---:|---:|")
    for family, (title, _) in _FAMILY_TEXT.items():
        if family not in counts:
            continue
        split = counts[family]
        lines.append(
            f"| `{family}` | {title} | {split.get('train', 0):,} | "
            f"{split.get('validation', 0):,} | {split.get('test', 0):,} |"
        )
    for family, (title, text) in _FAMILY_TEXT.items():
        if family not in counts:
            continue
        lines += ["", f"### {title}", "", text]
        breakdown = stats.get(family, {})
        for label, table in breakdown.items():
            if not isinstance(table, Mapping) or not table:
                continue
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in table.values()):
                continue
            lines += ["", f"| {label.capitalize()} | Rows |", "|---|---:|"]
            for key in sorted(table):
                lines.append(f"| `{key}` | {table[key]:,} |")
    lines += [
        "",
        "## Configs and formats",
        "",
        "| Config | Files |",
        "|---|---|",
    ]
    for config, files in configs.items():
        lines.append(f"| `{config}` | " + ", ".join(f"`{p}`" for p in files.values()) + " |")
    lines += [
        "",
        "## How it was made",
        "",
        "- Splits are assigned per group (a template and its inputs), so the Vietnamese and "
        "English versions of one problem, and its preference pairs, always share a split.",
        "- Ids are content hashes; the same recipe and code version give byte-identical files "
        "(see `manifest.json`).",
        "- Vietnamese text is NFC-normalised. Numbers use Vietnamese separators in Vietnamese "
        "text (`1.234,5`) and English separators in English text (`1,234.5`).",
        "- Every response passed VietQuant's advisory-language lint "
        "(`vietquant.studio.textcheck.compliance_issues`), except the rejected side of `advice` "
        "preference pairs, which fails it on purpose.",
        "",
        "Reproduce:",
        "",
        "```bash",
        command,
        "```",
        "",
        f"Recipe SHA-256: `{recipe_sha256}`. Code version: `{code_version}`.",
        "",
        "## Limits",
        "",
        "- Synthetic inputs do not capture real market history; a model trained only on this "
        "data has learned methods and conventions, not market facts.",
        "- Templates repeat phrasings. Mix with natural data, and evaluate on held-out "
        "templates, not only the `test` split.",
        "- Market rules (bands, ticks, fees, settlement) are those VietQuant's rulebooks hold "
        "for the dates used; rules change, so check them against the exchange before relying "
        "on them.",
        "- The verifier grades the final answer line, not the reasoning.",
        "",
    ]
    return "\n".join(lines)


def rows_for(
    records: Iterable[Any], formatter: Callable[[Any], Iterable[Mapping[str, Any]]]
) -> Iterable[Mapping[str, Any]]:
    for record in records:
        yield from formatter(record)
