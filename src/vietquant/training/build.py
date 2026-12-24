"""Build a training dataset directory from a JSON recipe.

A recipe names the record families to produce, how many, in which languages and formats, and
the seed.  :func:`build` runs the generators, assigns splits per group, optionally removes
training rows that overlap reference evaluation texts, and writes::

    out/
      README.md            dataset card (Hugging Face layout)
      manifest.json        every file with rows, bytes and SHA-256; recipe and code version
      stats.json           counts per family, split, language, task, domain, defect, kind
      recipe.json          the recipe as parsed (canonical)
      sft/<split>.<fmt>.jsonl, rlvr/<split>.rlvr.jsonl, preference/<split>.<fmt>.jsonl,
      agentic/<split>.<fmt>.jsonl, pretrain/corpus-NNNNN.jsonl

Recipe fields (unknown fields are rejected; every family is optional, at least one is
required)::

    {
      "name": "vietquant-quant",            # dataset name, used in the card
      "seed": 7,                            # base seed for every generator
      "langs": ["vi", "en"],
      "splits": {"validation": 0.05, "test": 0.05},
      "sft": {"n": 2000, "generators": null, "domains": null, "reasoning": true,
              "formats": ["chat", "sharegpt", "alpaca"]},
      "rlvr": {"n": 1000, "generators": null, "domains": null},
      "preference": {"n": 500, "defects": null, "per_example": 1, "formats": ["dpo", "kto"]},
      "agentic": {"n": 48, "scenarios": null, "formats": ["openai", "sharegpt_tools"]},
      "pretrain": {"builtin": true, "kinds": null, "ingest": [{"path": "docs",
                   "license": "Apache-2.0"}], "dedup": "near", "shard_chars": 50000000},
      "decontaminate": {"reference": ["eval.jsonl"], "n": 13,
                        "benchmarks": ["vietquant-evalbench-v1"]}
    }

``n`` counts problems for ``sft`` and ``rlvr`` (each problem is emitted once per language),
source problems for ``preference`` and trajectories for ``agentic``.  ``rlvr`` uses seeds
disjoint from ``sft`` so the RL prompts are not the SFT prompts.  Relative ``ingest`` and
``reference`` paths resolve against the recipe's directory.

Bank problems never come from the held-out partition (:func:`vietquant.training.tasks.
generate_many`), so the held-out benchmarks are disjoint from every build.
``decontaminate.reference`` drops rows by n-gram overlap with reference texts;
``decontaminate.benchmarks`` drops bank problems that the named benchmarks pose (structural
match on generator and inputs, see :mod:`vietquant.training.identity`), for benchmarks built
before the partition such as ``vietquant-evalbench-v1``.  :func:`recipe_problems` returns the
bank problems a recipe trains on, which ``vietquant training overlap`` compares with benchmarks.

The manifest records the Python version: equal recipes and code give byte-identical files on the
same Python minor version (a few answer keys differ in the last bit between 3.11 and 3.12, whose
``sum`` is more exact).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _json_lines, _load_strict_json
from vietquant.training.export import (
    PAIR_FORMATS,
    TRAJECTORY_FORMATS,
    dataset_card,
    format_example,
    format_pair,
    format_trajectory,
    write_jsonl,
)
from vietquant.training.records import (
    LANGS,
    SPLITS,
    TrainingDataError,
    canonical,
    require_langs,
    split_of,
)

__all__ = [
    "BuildResult",
    "Recipe",
    "benchmark_problems",
    "build",
    "example_recipe",
    "load_recipe",
    "parse_recipe",
    "recipe_problems",
]

_RLVR_SEED_OFFSET = 1_000_003
_PREF_SEED_OFFSET = 2_000_003
_MAX_N = 1_000_000


@dataclass(frozen=True)
class Recipe:
    name: str
    seed: int
    langs: tuple[str, ...]
    validation: float
    test: float
    sft: Mapping[str, Any] | None = None
    rlvr: Mapping[str, Any] | None = None
    preference: Mapping[str, Any] | None = None
    agentic: Mapping[str, Any] | None = None
    pretrain: Mapping[str, Any] | None = None
    decontaminate: Mapping[str, Any] | None = None
    base_dir: Path = field(default=Path("."))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "seed": self.seed,
            "langs": list(self.langs),
            "splits": {"validation": self.validation, "test": self.test},
        }
        for key in ("sft", "rlvr", "preference", "agentic", "pretrain", "decontaminate"):
            value = getattr(self, key)
            if value is not None:
                out[key] = json.loads(canonical(value))
        return out

    def sha256(self) -> str:
        return hashlib.sha256(canonical(self.to_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BuildResult:
    out_dir: Path
    manifest: Mapping[str, Any]
    stats: Mapping[str, Any]


# --------------------------------------------------------------------------- recipe parsing


def _section(raw: Any, where: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise TrainingDataError(f"recipe.{where}: expected an object")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise TrainingDataError(f"recipe.{where}: unknown field(s) {', '.join(unknown)}")
    return dict(raw)


def _count(section: Mapping[str, Any], where: str, *, required: bool = True) -> None:
    if "n" not in section:
        if required:
            raise TrainingDataError(f"recipe.{where}.n: required (a whole number >= 1)")
        return
    n = section["n"]
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= _MAX_N:
        raise TrainingDataError(f"recipe.{where}.n: whole number from 1 to {_MAX_N:,}")


def _names(section: Mapping[str, Any], key: str, where: str, known: Sequence[str]) -> None:
    value = section.get(key)
    if value is None:
        return
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise TrainingDataError(f"recipe.{where}.{key}: a non-empty list of names, or null")
    unknown = sorted(set(value) - set(known))
    if unknown:
        raise TrainingDataError(
            f"recipe.{where}.{key}: unknown {', '.join(unknown)}; run `vietquant training list`"
        )


def _formats(section: dict[str, Any], where: str, known: Sequence[str]) -> None:
    value = section.setdefault("formats", list(known))
    if not isinstance(value, list) or not value or not set(value) <= set(known):
        raise TrainingDataError(f"recipe.{where}.formats: a non-empty list from {', '.join(known)}")


def parse_recipe(obj: Any, *, base_dir: Path = Path(".")) -> Recipe:
    """Validate a recipe dict; :class:`TrainingDataError` names the first bad field."""
    from vietquant.training import corpus, preference, tasks, trajectories

    top = _section(
        obj,
        "",
        {
            "name",
            "seed",
            "langs",
            "splits",
            "sft",
            "rlvr",
            "preference",
            "agentic",
            "pretrain",
            "decontaminate",
        },
    )
    name = top.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise TrainingDataError("recipe.name: required text of at most 120 characters")
    seed = top.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise TrainingDataError("recipe.seed: required whole number from 0 to 2^31 - 1")
    langs_raw = top.get("langs", list(LANGS))
    if not isinstance(langs_raw, list):
        raise TrainingDataError('recipe.langs: a list such as ["vi", "en"]')
    langs = require_langs(langs_raw)
    splits = _section(top.get("splits", {}), "splits", {"validation", "test"})
    validation = splits.get("validation", 0.05)
    test = splits.get("test", 0.05)
    for label, value in (("validation", validation), ("test", test)):
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value < 1:
            raise TrainingDataError(f"recipe.splits.{label}: a fraction in [0, 1)")
    if validation + test >= 1:
        raise TrainingDataError("recipe.splits: validation + test must be below 1")

    generators = tasks.list_generators()
    generator_names = [g.name for g in generators]
    domains = sorted({g.domain for g in generators})
    sections: dict[str, dict[str, Any] | None] = {}
    if "sft" in top:
        sft = _section(top["sft"], "sft", {"n", "generators", "domains", "reasoning", "formats"})
        _count(sft, "sft")
        _names(sft, "generators", "sft", generator_names)
        _names(sft, "domains", "sft", domains)
        if not isinstance(sft.setdefault("reasoning", True), bool):
            raise TrainingDataError("recipe.sft.reasoning: true or false")
        _formats(sft, "sft", ("chat", "sharegpt", "alpaca"))
        sections["sft"] = sft
    if "rlvr" in top:
        rlvr = _section(top["rlvr"], "rlvr", {"n", "generators", "domains"})
        _count(rlvr, "rlvr")
        _names(rlvr, "generators", "rlvr", generator_names)
        _names(rlvr, "domains", "rlvr", domains)
        sections["rlvr"] = rlvr
    if "preference" in top:
        pref = _section(
            top["preference"],
            "preference",
            {"n", "generators", "defects", "per_example", "formats"},
        )
        _count(pref, "preference")
        _names(pref, "generators", "preference", generator_names)
        _names(pref, "defects", "preference", list(preference.DEFECTS))
        per = pref.setdefault("per_example", 1)
        if (
            isinstance(per, bool)
            or not isinstance(per, int)
            or not 1 <= per <= len(preference.DEFECTS)
        ):
            raise TrainingDataError(
                f"recipe.preference.per_example: whole number from 1 to {len(preference.DEFECTS)}"
            )
        _formats(pref, "preference", PAIR_FORMATS)
        sections["preference"] = pref
    if "agentic" in top:
        agentic = _section(top["agentic"], "agentic", {"n", "scenarios", "formats"})
        _count(agentic, "agentic")
        _names(agentic, "scenarios", "agentic", list(trajectories.list_scenarios()))
        _formats(agentic, "agentic", TRAJECTORY_FORMATS)
        sections["agentic"] = agentic
    if "pretrain" in top:
        pre = _section(
            top["pretrain"], "pretrain", {"builtin", "kinds", "ingest", "dedup", "shard_chars"}
        )
        if not isinstance(pre.setdefault("builtin", True), bool):
            raise TrainingDataError("recipe.pretrain.builtin: true or false")
        _names(pre, "kinds", "pretrain", list(corpus.BUILTIN_KINDS))
        ingest = pre.setdefault("ingest", [])
        if not isinstance(ingest, list):
            raise TrainingDataError("recipe.pretrain.ingest: a list of {path, license, source?}")
        for i, item in enumerate(ingest):
            entry = _section(item, f"pretrain.ingest[{i}]", {"path", "license", "source"})
            if not isinstance(entry.get("path"), str) or not entry["path"]:
                raise TrainingDataError(f"recipe.pretrain.ingest[{i}].path: required")
            if not isinstance(entry.get("license"), str) or not entry["license"].strip():
                raise TrainingDataError(
                    f"recipe.pretrain.ingest[{i}].license: required (SPDX id or 'proprietary')"
                )
        if pre.setdefault("dedup", "near") not in ("near", "exact", "none"):
            raise TrainingDataError("recipe.pretrain.dedup: one of near, exact, none")
        shard = pre.setdefault("shard_chars", 50_000_000)
        if isinstance(shard, bool) or not isinstance(shard, int) or shard < 10_000:
            raise TrainingDataError("recipe.pretrain.shard_chars: whole number >= 10000")
        if not pre["builtin"] and not ingest:
            raise TrainingDataError("recipe.pretrain: enable builtin or list files to ingest")
        sections["pretrain"] = pre
    if "decontaminate" in top:
        dec = _section(top["decontaminate"], "decontaminate", {"reference", "n", "benchmarks"})
        if "reference" not in dec and "benchmarks" not in dec:
            raise TrainingDataError(
                "recipe.decontaminate: give reference files, benchmarks or both"
            )
        ref = dec.get("reference", ["(none)"])
        if not isinstance(ref, list) or not ref or not all(isinstance(p, str) for p in ref):
            raise TrainingDataError(
                "recipe.decontaminate.reference: a non-empty list of JSONL or text files"
            )
        benches = dec.get("benchmarks", ["(none)"])
        if (
            not isinstance(benches, list)
            or not benches
            or not all(isinstance(b, str) and b for b in benches)
        ):
            raise TrainingDataError(
                "recipe.decontaminate.benchmarks: a non-empty list of benchmark ids"
            )
        n = dec.setdefault("n", 13)
        if isinstance(n, bool) or not isinstance(n, int) or not 5 <= n <= 50:
            raise TrainingDataError("recipe.decontaminate.n: whole number from 5 to 50")
        sections["decontaminate"] = dec
    families = [k for k in ("sft", "rlvr", "preference", "agentic", "pretrain") if k in sections]
    if not families:
        raise TrainingDataError(
            "recipe: add at least one of sft, rlvr, preference, agentic, pretrain"
        )
    return Recipe(
        name=name.strip(),
        seed=seed,
        langs=langs,
        validation=float(validation),
        test=float(test),
        base_dir=Path(base_dir),
        **sections,  # type: ignore[arg-type]
    )


def load_recipe(path: Path) -> Recipe:
    """Read and validate a recipe file; relative paths in it resolve against its directory."""
    try:
        raw = _load_strict_json(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrainingDataError(f"{path}: invalid JSON ({exc.msg} at line {exc.lineno})") from None
    except ValueError as exc:
        raise TrainingDataError(f"{path}: {exc}") from None
    return parse_recipe(raw, base_dir=Path(path).resolve().parent)


def example_recipe() -> dict[str, Any]:
    """A small recipe covering every family (builds in seconds)."""
    return {
        "name": "vietquant-quant-starter",
        "seed": 7,
        "langs": ["vi", "en"],
        "splits": {"validation": 0.1, "test": 0.1},
        "sft": {"n": 200, "reasoning": True, "formats": ["chat", "sharegpt"]},
        "rlvr": {"n": 100},
        "preference": {"n": 60, "per_example": 2, "formats": ["dpo", "kto"]},
        "agentic": {"n": 12, "formats": ["openai", "sharegpt_tools"]},
        "pretrain": {"builtin": True, "dedup": "near"},
    }


# --------------------------------------------------------------------------- build


def _select(section: Mapping[str, Any]) -> list[str] | None:
    from vietquant.training import tasks

    names = section.get("generators")
    domains = section.get("domains")
    if names is None and domains is None:
        return None
    domain_of = {g.name: g.domain for g in tasks.list_generators()}
    pool = list(names) if names is not None else list(domain_of)
    if domains is not None:
        pool = [n for n in pool if domain_of[n] in set(domains)]
    if not pool:
        raise TrainingDataError("recipe: the generator and domain filters select nothing")
    return pool


def _split(recipe: Recipe, group: str) -> str:
    return split_of(group, validation=recipe.validation, test=recipe.test, salt=recipe.name)


def benchmark_problems(benchmarks: Sequence[str]) -> set[Any]:
    """The bank problems (:class:`~vietquant.training.identity.ProblemKey`) the evaluation
    items of ``benchmarks`` pose; items of no bank problem add nothing."""
    from vietquant.evals.core import EvalError
    from vietquant.evals.fetch import load_items
    from vietquant.training.identity import problem_key

    keys = set()
    for bench in benchmarks:
        try:
            items = load_items(bench, offline=True)
        except EvalError as exc:
            raise TrainingDataError(
                f"decontaminate: cannot load benchmark {bench}: {exc}"
            ) from None
        keys.update(k for k in (problem_key(i.meta) for i in items) if k is not None)
    return keys


def recipe_problems(recipe: Recipe) -> dict[str, list[Any]]:
    """The bank examples each family of ``recipe`` is built from (``sft``, ``rlvr`` and the
    source problems of ``preference``), after ``decontaminate.benchmarks`` is applied."""
    return _problems(recipe)[0]


def _problems(recipe: Recipe) -> tuple[dict[str, list[Any]], dict[str, int]]:
    """:func:`recipe_problems` and the number of examples ``decontaminate.benchmarks`` dropped
    per family."""
    from vietquant.training import decontam, tasks

    out: dict[str, list[Any]] = {}
    for family, section, offset in (
        ("sft", recipe.sft, 0),
        ("rlvr", recipe.rlvr, _RLVR_SEED_OFFSET),
        ("preference", recipe.preference, _PREF_SEED_OFFSET),
    ):
        if section is not None:
            out[family] = tasks.generate_many(
                _select(section), n=section["n"], seed=recipe.seed + offset, langs=recipe.langs
            )
    dropped: dict[str, int] = {}
    benches = (recipe.decontaminate or {}).get("benchmarks")
    if benches:
        reference = benchmark_problems(benches)
        for family, rows in out.items():
            out[family], removed = decontam.drop_problems(rows, reference)
            dropped[family] = len(removed)
    return out, dropped


def _reference_texts(recipe: Recipe) -> list[str]:
    texts: list[str] = []
    for entry in recipe.decontaminate.get("reference", ()):  # type: ignore[union-attr]
        path = Path(entry)
        if not path.is_absolute():
            path = recipe.base_dir / path
        try:
            content = path.read_text(encoding="utf-8")
        except OSError:
            raise TrainingDataError(f"decontaminate: cannot read reference file {entry}") from None
        if path.suffix == ".jsonl":
            for line_no, line in _json_lines(content):
                try:
                    texts.append(_flatten(json.loads(line)))
                except json.JSONDecodeError:
                    raise TrainingDataError(f"{entry}:{line_no}: invalid JSON line") from None
        else:
            texts.append(content)
    return texts


def _flatten(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return "\n".join(_flatten(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_flatten(v) for v in value)
    return ""


def build(recipe: Recipe, out_dir: Path, *, force: bool = False, command: str = "") -> BuildResult:
    """Run ``recipe`` and write the dataset directory ``out_dir`` (see the module docstring).

    ``out_dir`` must not exist or be empty unless ``force`` (then it is replaced).
    """
    from vietquant.experiments.registry import code_version
    from vietquant.training import corpus, decontam, identity, preference, trajectories

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force:
            raise TrainingDataError(f"{out_dir} is not empty; pass force=True (--force) to replace")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files: list[dict[str, Any]] = []
    configs: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    stats: dict[str, Any] = {}
    licenses: set[str] = {"Apache-2.0"}
    index = None
    if recipe.decontaminate is not None and "reference" in recipe.decontaminate:
        index = decontam.NgramIndex(_reference_texts(recipe), n=recipe.decontaminate["n"])
    dropped: dict[str, int] = {}
    bank, dropped_problems = _problems(recipe)

    def keep(family: str, records: list[Any], text_of) -> list[Any]:
        if index is None:
            return records
        kept, removed = decontam.decontaminate(
            records,
            index,
            text_of=text_of,
            n=recipe.decontaminate["n"],  # type: ignore[index]
        )
        dropped[family] = len(removed)
        return kept

    def emit(family: str, records: list[Any], fmts: Sequence[str], rows_of) -> None:
        by_split: dict[str, list[Any]] = {s: [] for s in SPLITS}
        for record in records:
            by_split[_split(recipe, record.group)].append(record)
        counts[family] = {s: len(v) for s, v in by_split.items()}
        for fmt in fmts:
            config = family if len(fmts) == 1 else f"{family}_{fmt}"
            configs[config] = {}
            for split in SPLITS:
                if not by_split[split]:
                    continue
                rel = f"{family}/{split}.{fmt}.jsonl"
                rows = (row for record in by_split[split] for row in rows_of(record, fmt))
                info = write_jsonl(out_dir / rel, rows)
                info["path"] = rel
                files.append(info)
                configs[config][split] = rel

    def breakdown(records: Sequence[Any], *attrs: str) -> dict[str, dict[str, int]]:
        return {a: dict(sorted(Counter(getattr(r, a) for r in records).items())) for a in attrs}

    if recipe.sft is not None:
        examples = keep("sft", bank["sft"], lambda e: e.prompt)
        reasoning = recipe.sft["reasoning"]
        emit(
            "sft",
            examples,
            recipe.sft["formats"],
            lambda e, fmt: [format_example(e, fmt, reasoning=reasoning)],
        )
        stats["sft"] = breakdown(examples, "lang", "domain", "task")
    if recipe.rlvr is not None:
        problems = keep("rlvr", bank["rlvr"], lambda e: e.prompt)
        emit("rlvr", problems, ["rlvr"], lambda e, fmt: [format_example(e, fmt)])
        stats["rlvr"] = breakdown(problems, "lang", "domain", "task")
    if recipe.preference is not None:
        pairs, graded_right = preference.make_pairs(
            bank["preference"],
            seed=recipe.seed,
            defects=recipe.preference.get("defects"),
            per_example=recipe.preference["per_example"],
        )
        pairs = keep("preference", pairs, lambda p: _flatten([dict(m) for m in p.prompt]))
        emit("preference", pairs, recipe.preference["formats"], format_pair)
        stats["preference"] = breakdown(pairs, "lang", "defect", "task")
        if graded_right:
            stats["preference"]["dropped_graded_right"] = graded_right
    if recipe.agentic is not None:
        trajs = trajectories.generate_trajectories(
            n=recipe.agentic["n"],
            seed=recipe.seed,
            langs=recipe.langs,
            scenarios=recipe.agentic.get("scenarios"),
        )
        trajs = keep("agentic", trajs, lambda t: _flatten([dict(m) for m in t.messages]))
        emit(
            "agentic",
            trajs,
            recipe.agentic["formats"],
            lambda t, fmt: [format_trajectory(t, fmt)],
        )
        stats["agentic"] = breakdown(trajs, "lang", "task")
    if recipe.pretrain is not None:
        docs = []
        if recipe.pretrain["builtin"]:
            docs.extend(
                corpus.builtin_documents(
                    langs=recipe.langs, seed=recipe.seed, kinds=recipe.pretrain.get("kinds")
                )
            )
        for entry in recipe.pretrain["ingest"]:
            path = Path(entry["path"])
            if not path.is_absolute():
                path = recipe.base_dir / path
            docs.extend(corpus.ingest([path], license=entry["license"], source=entry.get("source")))
            licenses.add(entry["license"])
        kept, report = corpus.prepare(docs, dedup=recipe.pretrain["dedup"])
        kept = keep("pretrain", kept, lambda d: d.text)
        manifest = corpus.write_shards(
            kept, out_dir / "pretrain", shard_chars=recipe.pretrain["shard_chars"]
        )
        shard_paths = []
        for info in manifest["files"]:
            rel = f"pretrain/{Path(info['path']).name}"
            files.append(
                {"path": rel, "rows": info["docs"], "bytes": None, "sha256": info["sha256"]}
            )
            shard_paths.append(rel)
        configs["pretrain"] = {"train": "pretrain/corpus-*.jsonl"} if shard_paths else {}
        counts["pretrain"] = {"train": len(kept), "validation": 0, "test": 0}
        stats["pretrain"] = {
            **breakdown(kept, "lang", "kind"),
            "prepare": json.loads(canonical(report)),
        }
    if dropped:
        stats["decontaminated"] = dropped
    if dropped_problems:
        stats["decontaminated_problems"] = dropped_problems

    for info in files:
        if info["bytes"] is None:
            info["bytes"] = (out_dir / info["path"]).stat().st_size
    version = code_version()
    command = command or "vietquant training build recipe.json --out <dir>"
    card = dataset_card(
        name=recipe.name,
        recipe_sha256=recipe.sha256(),
        code_version=version,
        langs=recipe.langs,
        configs={k: v for k, v in configs.items() if v},
        counts=counts,
        stats=stats,
        licenses=sorted(licenses),
        command=command,
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    (out_dir / "recipe.json").write_text(
        json.dumps(recipe.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "stats.json").write_text(
        json.dumps({"counts": counts, **stats}, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "name": recipe.name,
        "recipe_sha256": recipe.sha256(),
        "code_version": version,
        "python": "{}.{}".format(*sys.version_info[:2]),
        "task_identity": {
            "scheme": identity.SCHEME,
            "heldout_policy": identity.HELDOUT_POLICY,
            "heldout_share": identity.HELDOUT_SHARE,
        },
        "files": sorted(files, key=lambda f: f["path"]),
        "counts": counts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return BuildResult(out_dir=out_dir, manifest=manifest, stats={"counts": counts, **stats})


def verify_build(out_dir: Path) -> list[str]:
    """Problems found re-hashing the files listed in ``manifest.json`` (empty: intact)."""
    out_dir = Path(out_dir)
    try:
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ["manifest.json is missing or not valid JSON"]
    problems = []
    for info in manifest.get("files", []):
        path = out_dir / info["path"]
        try:
            data = path.read_bytes()
        except OSError:
            problems.append(f"{info['path']}: missing")
            continue
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            problems.append(f"{info['path']}: SHA-256 differs from the manifest")
    return problems
