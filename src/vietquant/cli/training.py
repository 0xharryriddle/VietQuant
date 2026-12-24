"""``vietquant training …``: LLM training data for quantitative finance and the Vietnamese market.

``list`` shows the task generators, preference defects, agent scenarios and corpus kinds;
``sample`` prints one generated record; ``recipe`` writes a starter recipe; ``build`` writes a
dataset directory with a dataset card and manifest; ``verify`` re-hashes a built directory;
``score`` grades model completions against the verifiable answers; ``overlap`` counts the
evaluation items that pose a training problem or share its family; ``corpus`` cleans,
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
    score.add_argument(
        "--policy",
        choices=("answer/1", "answer/2"),
        default="answer/2",
        help="scorer policy (default answer/2, the policy of the rewards and Evalbench v2)",
    )
    score.add_argument("--json", action="store_true", help="print JSON")

    overlap = actions.add_parser(
        "overlap",
        help="count evaluation items that pose a training problem or share its family",
        description=(
            "Compare the bank problems of a recipe (or of a built dataset directory) with the "
            "items of evaluation benchmarks by structure (generator and inputs), not by text. "
            "'exact' items pose a training problem; 'family' items are the same kind of "
            "problem on other inputs."
        ),
    )
    overlap.add_argument("source", type=Path, help="recipe JSON file or built dataset directory")
    overlap.add_argument(
        "--against",
        metavar="IDS",
        default="vietquant-evalbench-v2,vietquant-bank-heldout-v2,"
        "vietquant-evalbench-v1,vietquant-bank-heldout",
        help="comma-separated benchmark ids (default: the built-in v2 and v1 benchmarks)",
    )
    overlap.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="exit 1 if any item poses a training problem",
    )
    overlap.add_argument("--json", action="store_true", help="print the report as JSON")

    corpus = actions.add_parser("corpus", help="clean, deduplicate and shard your own text files")
    corpus.add_argument("paths", nargs="+", type=Path, help="files or directories")
    corpus.add_argument("--license", required=True, help="SPDX id of the texts, or proprietary")
    corpus.add_argument("--source", help="source label recorded on every document")
    corpus.add_argument("--out", type=Path, required=True)
    corpus.add_argument("--dedup", choices=("near", "exact", "none"), default="near")
    corpus.add_argument("--builtin", action="store_true", help="also add the built-in documents")

    server = actions.add_parser(
        "reward-server",
        help="serve rewards over HTTP for OpenRLHF (--reward.remote_url http://host:port/get_reward)",
    )
    server.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    server.add_argument("--port", type=int, default=5000)
    server.add_argument(
        "--token", help="require 'Authorization: Bearer TOKEN' (or set VIETQUANT_REWARD_TOKEN)"
    )
    server.add_argument("--max-bytes", type=int, default=1 << 20, help="request body limit")
    server.add_argument("--marker", help="assistant header of your chat template, if not common")
    server.add_argument("--format-weight", type=float, default=0.0, help="bonus for a final answer")
    server.add_argument("--length-weight", type=float, default=0.0)
    server.add_argument("--length-target", type=int, default=0, help="words before the penalty")
    server.add_argument("--length-limit", type=int, default=0, help="words at full penalty")
    server.add_argument(
        "--compliance-weight",
        type=float,
        default=0.0,
        help="penalty for investment advice or promised returns in a completion",
    )
    server.add_argument(
        "--percent",
        choices=("either", "stated", "exact"),
        default="stated",
        help="numeric targets without a unit: 'stated' (default) counts a percent and its "
        "fraction as one only when the completion writes %%; 'either' always does",
    )
    server.add_argument("--verbose", action="store_true", help="log every request")

    from_evals = actions.add_parser(
        "from-evals",
        help="build RLVR / verl / TRL / SFT-prompt data from benchmark train splits",
        description=(
            "Load the train splits of evaluation benchmarks, drop prompts that overlap the "
            "evaluation splits (n-gram decontamination) and write a dataset directory. "
            "Non-commercial benchmarks are refused without --allow-noncommercial."
        ),
    )
    from_evals.add_argument(
        "--suite",
        required=True,
        metavar="SUITE|IDS",
        help="suite name(s) or benchmark ids, comma-separated",
    )
    from_evals.add_argument("--out", type=Path, required=True)
    from_evals.add_argument(
        "--format",
        default="rlvr",
        help="comma-separated: rlvr, verl, trl, sft_prompt (default rlvr)",
    )
    from_evals.add_argument(
        "--parquet", action="store_true", help="also write .parquet (needs pyarrow)"
    )
    from_evals.add_argument("--allow-noncommercial", action="store_true")
    from_evals.add_argument(
        "--against",
        metavar="SUITE|IDS",
        help="decontaminate against these benchmarks' eval splits (default: the --suite itself)",
    )
    from_evals.add_argument("--no-decontam", action="store_true", help="skip decontamination")
    _decontam_args(from_evals)
    from_evals.add_argument("--limit", type=int, help="first N items per split (testing)")
    from_evals.add_argument("--offline", action="store_true", help="never touch the network")
    from_evals.add_argument("--force", action="store_true", help="replace a non-empty output dir")
    from_evals.add_argument("--name", default="vietquant-evals-train", help="dataset name")
    from_evals.add_argument("--json", action="store_true", help="print the report as JSON")

    decontam = actions.add_parser(
        "decontam",
        help="check a built dataset (the bank included) against eval splits",
        description="Report, and optionally remove, rows that overlap the evaluation splits.",
    )
    decontam.add_argument("dataset", type=Path, help="dataset directory with .jsonl files")
    decontam.add_argument(
        "--against-suite", required=True, metavar="SUITE|IDS", help="suite name(s) or benchmark ids"
    )
    _decontam_args(decontam)
    decontam.add_argument("--offline", action="store_true", help="never touch the network")
    decontam.add_argument("--out", type=Path, help="write the rows that pass here")

    rft = actions.add_parser(
        "rft",
        help="rejection sampling: sample a model on rlvr prompts, keep what the reward accepts",
        description=(
            "Sample N completions per prompt from an OpenAI-compatible endpoint "
            "(VIETQUANT_LLM_BASE_URL or --base-url, key VIETQUANT_LLM_API_KEY), grade them with "
            "the training rewards, and write accepted completions as SFT rows and "
            "accepted-versus-rejected pairs as DPO rows (STaR / RFT / on-policy DPO)."
        ),
    )
    rft.add_argument("prompts", type=Path, nargs="+", help="rlvr, verl or trl JSONL files")
    rft.add_argument("--model", required=True)
    rft.add_argument("--base-url")
    rft.add_argument("--out", type=Path, required=True)
    rft.add_argument("--n", type=int, default=4, help="samples per prompt (default 4)")
    rft.add_argument("--temperature", type=float, default=0.8)
    rft.add_argument("--top-p", type=float, default=0.95)
    rft.add_argument("--max-tokens", type=int, default=1024)
    rft.add_argument("--seed", type=int, default=0)
    rft.add_argument("--concurrency", type=int, default=4)
    rft.add_argument("--cache", type=Path, help="resumable sample cache (JSONL)")
    rft.add_argument(
        "--threshold", type=float, default=1.0, help="reward that counts as accepted (default 1)"
    )
    rft.add_argument("--keep", type=int, default=1, help="SFT rows per solved prompt (default 1)")
    rft.add_argument("--pairs", type=int, default=1, help="DPO pairs per prompt (default 1)")
    rft.add_argument("--limit", type=int, help="first N prompts (testing)")
    rft.add_argument("--force", action="store_true", help="replace a non-empty output dir")
    decontam.add_argument(
        "--fail-on-overlap", action="store_true", help="exit 1 if any row overlaps"
    )
    decontam.add_argument("--json", action="store_true", help="print the report as JSON")

    integrate = actions.add_parser(
        "integrate",
        help="write the files that wire a built dataset into a post-training framework",
    )
    integrate.add_argument(
        "framework", choices=("trl", "verl", "openrlhf", "llamafactory", "axolotl", "verifiers")
    )
    integrate.add_argument("dataset", type=Path, help="built dataset directory")
    integrate.add_argument(
        "--out", type=Path, help="output directory (default: DATASET/integrations/FRAMEWORK)"
    )
    integrate.add_argument("--name", help="verifiers environment name (default vq-<dataset dir>)")
    integrate.add_argument("--limit", type=int, help="verifiers: only the first N tasks")
    integrate.add_argument("--marker", help="openrlhf: assistant header of your chat template")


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
    problems = result.stats.get("decontaminated_problems")
    if problems:
        print(
            "  same problem as a benchmark item: "
            + ", ".join(f"{k} −{v:,}" for k, v in problems.items())
        )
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

    summary = score_file(args.examples, args.completions, policy=args.policy)
    if args.json:
        _print_json(summary)
        return 0
    print(
        f"Scored {summary['n']:,} completions under {summary['policy']}: mean {summary['mean']:.3f}"
    )
    for task, value in sorted(summary.get("by_task", {}).items()):
        print(f"  {task:<32} {value:.3f}")
    return 0


def _dataset_rows(directory: Path) -> list[dict[str, Any]]:
    """Rows of every ``.jsonl`` file under a built dataset directory."""
    from vietquant.core.jsonio import _json_lines
    from vietquant.training.records import TrainingDataError

    rows = []
    for path in sorted(directory.rglob("*.jsonl")):
        for number, line in _json_lines(path.read_text(encoding="utf-8")):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise TrainingDataError(f"{path}:{number}: invalid JSON line") from None
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _overlap(args: argparse.Namespace) -> int:
    from vietquant.evals.core import EvalError
    from vietquant.evals.fetch import load_items
    from vietquant.training import decontam, identity
    from vietquant.training.build import load_recipe, recipe_problems
    from vietquant.training.records import TrainingDataError

    if args.source.is_dir():
        rows = _dataset_rows(args.source)
        keys = [identity.problem_key(r.get("meta") or {}, task=r.get("task")) for r in rows]
        train = {k for k in keys if k is not None}
        report: dict[str, Any] = {
            "source": str(args.source),
            "rows": len(rows),
            "rows_with_identity": sum(k is not None for k in keys),
        }
    else:
        recipe = load_recipe(args.source)
        problems = recipe_problems(recipe)
        train = identity.keys_of(e for family in problems.values() for e in family)
        report = {"source": str(args.source), "recipe": recipe.name}
    report["heldout_policy"] = identity.HELDOUT_POLICY
    report["benchmarks"] = {}
    for bench in [b.strip() for b in args.against.split(",") if b.strip()]:
        try:
            items = load_items(bench, offline=True)
        except EvalError as exc:
            raise TrainingDataError(f"cannot load {bench}: {exc}") from None
        report["benchmarks"][bench] = decontam.problem_overlap(train, items)
    if args.json:
        _print_json(report)
    else:
        print(f"{args.source}: {len(train):,} training problems")
        if "rows" in report:
            print(
                f"  {report['rows_with_identity']:,} of {report['rows']:,} rows carry a problem "
                "identity (other formats, trajectories and corpus rows have none; a dataset "
                "built before input digests has none at all)"
            )
        for bench, row in report["benchmarks"].items():
            print(
                f"  {bench}: {row['exact']:,} of {row['items']:,} items pose a training "
                f"problem; {row['family']:,} share a training family"
            )
            for item in row["exact_items"][:10]:
                print(f"    exact: {item}")
            if len(row["exact_items"]) > 10:
                print(f"    ... {len(row['exact_items']) - 10} more (use --json)")
    exact = sum(row["exact"] for row in report["benchmarks"].values())
    return 1 if args.fail_on_overlap and exact else 0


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


def _decontam_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--n",
        type=_ngram_size,
        default=13,
        metavar="N|auto",
        help="n-gram size (default 13; 'auto' = GPT-3's 5th-percentile length, clamped 8..13)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="drop a row when more than this fraction of its n-grams overlap (default 0)",
    )
    parser.add_argument(
        "--scope",
        choices=("question", "full"),
        default="question",
        help="compare the question (default; shared filing context is not contamination) "
        "or the whole prompt",
    )
    parser.add_argument(
        "--skip-unavailable",
        action="store_true",
        help="leave out reference benchmarks that cannot be loaded (listed in the report)",
    )


def _ngram_size(text: str) -> int | str:
    if text == "auto":
        return text
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer or 'auto'") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer or 'auto'")
    return value


def _reward_server(args: argparse.Namespace) -> int:
    import os

    from vietquant.training.reward_server import serve
    from vietquant.training.rewards import RewardConfig

    config = RewardConfig(
        format_weight=args.format_weight,
        length_weight=args.length_weight,
        length_target=args.length_target,
        length_limit=args.length_limit,
        compliance_weight=args.compliance_weight,
        percent=args.percent,
    )
    serve(
        args.host,
        args.port,
        token=args.token or os.environ.get("VIETQUANT_REWARD_TOKEN") or None,
        max_bytes=args.max_bytes,
        config=config,
        marker=args.marker,
        verbose=args.verbose,
    )
    return 0


def _from_evals(args: argparse.Namespace) -> int:
    from vietquant.evals.to_training import from_evals

    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    against = None if args.no_decontam else (args.against or args.suite)
    command = (
        f"vietquant training from-evals --suite {shlex.quote(args.suite)} --out <dir> "
        f"--format {args.format}"
        + (f" --against {shlex.quote(args.against)}" if args.against else "")
        + ("" if args.n == 13 else f" --n {args.n}")
        + ("" if args.scope == "question" else " --scope full")
        + (" --no-decontam" if args.no_decontam else "")
        + (" --allow-noncommercial" if args.allow_noncommercial else "")
        + (" --parquet" if args.parquet else "")
    )
    result = from_evals(
        args.suite,
        args.out,
        formats=formats,
        against=against,
        n=args.n,
        threshold=args.threshold,
        allow_noncommercial=args.allow_noncommercial,
        limit=args.limit,
        offline=args.offline,
        parquet=args.parquet,
        skip_unavailable=args.skip_unavailable,
        scope=args.scope,
        force=args.force,
        name=args.name,
        command=command,
    )
    if args.json:
        _print_json({"manifest": result.manifest, "report": result.report})
        return 0
    report = result.report
    print(f"Built {args.name} in {args.out}")
    deco = report["decontamination"]
    if deco:
        print(
            f"  decontaminated against {', '.join(deco['against'])} "
            f"(n={deco['n']}, {deco['ngrams']:,} n-grams)"
        )
    width = max(len(b) for b in report["benchmarks"])
    for bench, s in report["benchmarks"].items():
        overlaps = ", ".join(f"{b} {c}" for b, c in s["overlaps"].items())
        print(
            f"  {bench:<{width}}  read {s['read']:,}  kept {s['kept']:,}  "
            f"dropped {s['dropped']:,}  [{s['license']}]"
            + (f"  overlaps: {overlaps}" if overlaps else "")
        )
    for bench, why in report["skipped"].items():
        print(f"  {bench:<{width}}  skipped: {why}")
    for fmt, split in result.manifest["counts"].items():
        print(f"  {fmt:<10} {split['train']:,} rows")
    return 0


def _decontam(args: argparse.Namespace) -> int:
    from vietquant.evals.to_training import build_reference, decontaminate_dir

    reference = build_reference(
        args.against_suite,
        n=args.n,
        offline=args.offline,
        skip_unavailable=args.skip_unavailable,
        scope=args.scope,
    )
    report = decontaminate_dir(args.dataset, reference, threshold=args.threshold, out_dir=args.out)
    if args.json:
        _print_json(report)
    else:
        print(
            f"{args.dataset}: {report['flagged']:,} of {report['rows']:,} rows overlap "
            f"(n={reference.n}, reference {sum(reference.items.values()):,} items)"
        )
        for rel, stats in report["files"].items():
            overlaps = ", ".join(f"{b} {c}" for b, c in stats["overlaps"].items())
            print(
                f"  {rel}: {stats['flagged']:,} of {stats['rows']:,}"
                + (f"  [{overlaps}]" if overlaps else "")
            )
        for bench, stats in report["by_benchmark"].items():
            if stats["flagged"]:
                print(f"  benchmark {bench}: {stats['flagged']:,} of {stats['rows']:,}")
        for bench, why in reference.missing.items():
            print(f"  not checked: {bench} ({why})")
        if args.out is not None:
            print(f"wrote rows that pass to {args.out}")
    return 1 if args.fail_on_overlap and report["flagged"] else 0


def _integrate(args: argparse.Namespace) -> int:
    from vietquant.training.integrations import scan_dataset

    dataset = args.dataset
    out = args.out or dataset / "integrations" / args.framework
    written: list[Path] = []
    notes: list[str] = []
    if args.framework == "llamafactory":
        from vietquant.training.integrations.llamafactory import write_dataset_info

        written.append(write_dataset_info(dataset))
        notes.append(f"set dataset_dir: {dataset.resolve()} and dataset: <entry names>")
    elif args.framework == "axolotl":
        from vietquant.training.integrations.axolotl import write_integration

        written += write_integration(dataset, out)
        notes.append("merge an axolotl_*.yml into your config; keep vq_rewards.py on PYTHONPATH")
    elif args.framework == "verl":
        from vietquant.training.integrations.verl import (
            CONFIG_KEYS_CURRENT,
            CONFIG_KEYS_LEGACY,
            write_reward_file,
        )

        path = write_reward_file(out / "vq_reward.py")
        written.append(path)
        for title, keys in (
            ("current verl", CONFIG_KEYS_CURRENT),
            ("older verl", CONFIG_KEYS_LEGACY),
        ):
            notes.append(
                f"{title}: " + " ".join(k.format(path=path, name="compute_score") for k in keys)
            )
        for file in scan_dataset(dataset):
            if file.fmt == "verl":
                notes.append(f"data.train_files={(dataset / file.path).resolve()}")
    elif args.framework == "openrlhf":
        from vietquant.training.integrations.openrlhf import write_reward_func_file

        path = write_reward_func_file(out / "vq_reward_func.py", marker=args.marker)
        written.append(path)
        notes.append(f"--reward.remote_url {path}   (or: vietquant training reward-server)")
        notes.append("--data.label_key ground_truth")
    elif args.framework == "trl":
        from vietquant.training.integrations.trl import write_example

        train = next((f for f in scan_dataset(dataset) if f.fmt == "trl"), None)
        if train is None:
            return _fail("trl: the dataset has no trl-format file (from-evals --format trl)")
        written.append(write_example(out / "grpo_train.py", (dataset / train.path).resolve()))
    else:
        from vietquant.training.integrations.verifiers_env import write_environment

        rows = next(
            (f for fmt in ("rlvr", "trl", "verl") for f in scan_dataset(dataset) if f.fmt == fmt),
            None,
        )
        if rows is None:
            return _fail("verifiers: the dataset has no rlvr, trl or verl file")
        name = args.name or "vq-" + "".join(
            c if c.isalnum() else "-" for c in dataset.resolve().name.lower()
        ).strip("-")
        package = write_environment(out, dataset / rows.path, name=name, limit=args.limit)
        written.append(package)
        notes.append(f"uv pip install -e {package}   then   prime eval {name}")
    for path in written:
        print(f"wrote {path}")
    for note in notes:
        print(f"  {note}")
    return 0


def _rft(args: argparse.Namespace) -> int:
    from vietquant.evals.run import GenConfig
    from vietquant.training import rft

    if args.out.exists() and any(args.out.iterdir()) and not args.force:
        return _fail(f"{args.out} is not empty (pass --force to replace it)")
    items = rft.load_prompts(args.prompts, limit=args.limit)
    if not items:
        return _fail("no prompts found")
    config = GenConfig.from_env(
        args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    report = rft.rejection_sample(
        items, config, n=args.n, seed=args.seed, cache=args.cache, concurrency=args.concurrency
    )
    summary = rft.write_rft(
        items, report, args.out, threshold=args.threshold, keep=args.keep, pairs=args.pairs
    )
    for name, row in summary["benchmarks"].items():
        failed = f" ({row['failed']} failed)" if row["failed"] else ""
        print(
            f"{name}: {row['prompts']} prompts{failed}, {row['samples']} samples, "
            f"accepted {row['accept_rate']:.1%}, solved {row['pass_at_n']:.1%} "
            f"(pass@{args.n}); wrote {row['sft']} SFT rows, {row['dpo']} DPO pairs"
            + (f"; left out {row['cut_off']} cut off at --max-tokens" if row["cut_off"] else "")
        )
    if report.errors:
        print(
            f"{len(report.errors)} prompt(s) failed ({next(iter(report.errors.values()))}); "
            "rerun with the same --cache to retry"
        )
    print(f"wrote {args.out}")
    return 1 if report.errors else 0


_HANDLERS = {
    "list": _list,
    "sample": _sample,
    "recipe": _recipe,
    "build": _build,
    "verify": _verify,
    "score": _score,
    "overlap": _overlap,
    "corpus": _corpus,
    "reward-server": _reward_server,
    "from-evals": _from_evals,
    "decontam": _decontam,
    "integrate": _integrate,
    "rft": _rft,
}

_EVALS_ERRORS = ("vietquant.evals", "vietquant.training.rewards")


def run_training_command(args: argparse.Namespace) -> int:
    """Dispatch a training subcommand; invalid input exits 2 with a short message."""
    from vietquant.training.records import TrainingDataError

    try:
        return _HANDLERS[args.training_command](args)
    except TrainingDataError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(f"unable to read or write {exc.filename or 'a local file'}")
    except ValueError as exc:
        if type(exc).__module__.startswith(_EVALS_ERRORS):
            return _fail(str(exc))
        raise
