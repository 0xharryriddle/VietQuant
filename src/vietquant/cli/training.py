"""``vietquant training …``: LLM training data for quantitative finance and the Vietnamese market.

``list`` shows the task generators, preference defects, agent scenarios and corpus kinds;
``sample`` prints one generated record; ``recipe`` writes a starter recipe; ``build`` writes a
dataset directory with a dataset card and manifest; ``verify`` re-hashes a built directory;
``score`` grades model completions against the verifiable answers; ``corpus`` cleans,
deduplicates and shards your own text files for pre-training.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any


def add_training_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``training`` and its subcommands on the top-level parser."""
    training = commands.add_parser(
        "training",
        help="LLM training data: verified tasks, preferences, tool use, pre-training corpus",
        description=(
            "Generate training data for language models from VietQuant's own computations. "
            "All inputs are synthetic and every answer is computed, not written by hand."
        ),
    )
    actions = training.add_subparsers(dest="training_command", required=True)

    listing = actions.add_parser("list", help="list generators, defects, scenarios, corpus kinds")
    listing.add_argument("--domain", help="only generators of this domain")
    listing.add_argument("--json", action="store_true", help="print JSON")

    sample = actions.add_parser("sample", help="print one generated example")
    sample.add_argument("generator", help="generator name (see `training list`)")
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--lang", choices=("vi", "en"), default="en")
    sample.add_argument(
        "--format",
        choices=("record", "chat", "sharegpt", "alpaca", "rlvr"),
        default="record",
        help="record (default) prints every field",
    )

    recipe = actions.add_parser("recipe", help="write a starter recipe covering every family")
    recipe.add_argument("--out", type=Path, help="file to write (default: print)")

    build = actions.add_parser("build", help="build a dataset directory from a recipe")
    build.add_argument("recipe", type=Path)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--force", action="store_true", help="replace a non-empty output directory")
    build.add_argument(
        "--card", type=Path, metavar="OUT", help="write a Research Card (.json, .md or .html)"
    )

    verify = actions.add_parser("verify", help="re-hash a built directory against its manifest")
    verify.add_argument("dir", type=Path)

    score = actions.add_parser("score", help="grade completions against rlvr/sft answers")
    score.add_argument("examples", type=Path, help="rlvr or raw-record JSONL with an answer")
    score.add_argument("completions", type=Path, help="JSONL rows {id, completion}")
    score.add_argument("--json", action="store_true", help="print JSON")

    corpus = actions.add_parser("corpus", help="clean, deduplicate and shard your own text files")
    corpus.add_argument("paths", nargs="+", type=Path, help="files or directories")
    corpus.add_argument("--license", required=True, help="SPDX id of the texts, or proprietary")
    corpus.add_argument("--source", help="source label recorded on every document")
    corpus.add_argument("--out", type=Path, required=True)
    corpus.add_argument("--dedup", choices=("near", "exact", "none"), default="near")
    corpus.add_argument("--builtin", action="store_true", help="also add the built-in documents")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _list(args: argparse.Namespace) -> int:
    from vietquant.training import corpus, preference, tasks, trajectories

    generators = tasks.list_generators(args.domain)
    if args.domain and not generators:
        domains = sorted({g.domain for g in tasks.GENERATORS.values()})
        return _fail(f"unknown domain {args.domain!r}; domains: {', '.join(domains)}")
    payload = {
        "generators": [
            {
                "name": g.name,
                "domain": g.domain,
                "difficulty": g.difficulty,
                "description": g.description,
            }
            for g in generators
        ],
        "defects": dict(preference.DEFECTS),
        "scenarios": list(trajectories.list_scenarios()),
        "corpus_kinds": list(corpus.BUILTIN_KINDS),
    }
    if args.json:
        _print_json(payload)
        return 0
    width = max(len(g["name"]) for g in payload["generators"])
    print(f"Generators ({len(generators)}):")
    for g in payload["generators"]:
        print(f"  {g['name']:<{width}}  {g['domain']:<18} d{g['difficulty']}  {g['description']}")
    print(f"\nPreference defects ({len(payload['defects'])}):")
    for name, text in payload["defects"].items():
        print(f"  {name:<{width}}  {text}")
    print(f"\nAgent scenarios ({len(payload['scenarios'])}): {', '.join(payload['scenarios'])}")
    print(f"Corpus kinds: {', '.join(payload['corpus_kinds'])}")
    return 0


def _sample(args: argparse.Namespace) -> int:
    from vietquant.training import tasks
    from vietquant.training.export import format_example

    example = tasks.generate(args.generator, seed=args.seed, lang=args.lang)
    if args.format == "record":
        _print_json(example.to_dict())
    else:
        _print_json(format_example(example, args.format))
    return 0


def _recipe(args: argparse.Namespace) -> int:
    from vietquant.training.build import example_recipe

    text = json.dumps(example_recipe(), ensure_ascii=False, indent=2) + "\n"
    if args.out is None:
        sys.stdout.write(text)
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _build(args: argparse.Namespace) -> int:
    from vietquant.training.build import build, load_recipe

    recipe = load_recipe(args.recipe)
    command = f"vietquant training build {shlex.quote(args.recipe.name)} --out <dir>"
    result = build(recipe, args.out, force=args.force, command=command)
    counts = result.manifest["counts"]
    print(f"Built {recipe.name} in {args.out}")
    for family, split in counts.items():
        parts = ", ".join(f"{name} {rows:,}" for name, rows in split.items() if rows)
        print(f"  {family:<11} {parts}")
    dropped = result.stats.get("decontaminated")
    if dropped:
        print("  decontaminated: " + ", ".join(f"{k} −{v:,}" for k, v in dropped.items()))
    print(f"  files {len(result.manifest['files'])}, card README.md, manifest.json")
    if args.card is not None:
        from vietquant.card.adapters import card_from_training_build

        card_command = (
            f"vietquant training build {shlex.quote(str(args.recipe))} "
            f"--out {shlex.quote(str(args.out))}"
        )
        card_from_training_build(result.manifest, command=card_command).write(args.card)
        print(f"wrote {args.card}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    from vietquant.training.build import verify_build

    problems = verify_build(args.dir)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    print(f"{args.dir}: every file matches manifest.json")
    return 0


def _score(args: argparse.Namespace) -> int:
    from vietquant.training.verify import score_file

    summary = score_file(args.examples, args.completions)
    if args.json:
        _print_json(summary)
        return 0
    print(f"Scored {summary['n']:,} completions: mean {summary['mean']:.3f}")
    for task, value in sorted(summary.get("by_task", {}).items()):
        print(f"  {task:<32} {value:.3f}")
    return 0


def _corpus(args: argparse.Namespace) -> int:
    from vietquant.training import corpus

    docs = corpus.ingest(args.paths, license=args.license, source=args.source)
    if args.builtin:
        docs = corpus.builtin_documents() + docs
    kept, report = corpus.prepare(docs, dedup=args.dedup)
    manifest = corpus.write_shards(kept, args.out)
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Kept {len(kept):,} of {len(docs):,} documents in {len(manifest['files'])} shard(s)")
    print(f"  report {args.out / 'report.json'}")
    return 0


_HANDLERS = {
    "list": _list,
    "sample": _sample,
    "recipe": _recipe,
    "build": _build,
    "verify": _verify,
    "score": _score,
    "corpus": _corpus,
}


def run_training_command(args: argparse.Namespace) -> int:
    """Dispatch a training subcommand; invalid input exits 2 with a short message."""
    from vietquant.training.records import TrainingDataError

    try:
        return _HANDLERS[args.training_command](args)
    except TrainingDataError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(f"unable to read or write {exc.filename or 'a local file'}")
