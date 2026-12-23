"""``vietquant evalbench …``: score AI assistants on VietQuant's research and market-rule items.

``info`` and ``export`` show the versioned task set; ``run`` asks an OpenAI-compatible endpoint
(or a baseline) for every answer; ``score`` grades a JSONL of responses from any assistant;
``leaderboard`` merges result files.  Not to be confused with ``vietquant bench`` (performance).
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _filters(parser: argparse.ArgumentParser) -> None:
    from vietquant.evalbench.tasks import CATEGORIES, VERSIONS

    parser.add_argument("--set", dest="task_set", default=VERSIONS[-1], choices=VERSIONS)
    parser.add_argument("--lang", choices=("vi", "en"), help="only items in this language")
    parser.add_argument("--category", choices=CATEGORIES, help="only this category")
    parser.add_argument("--limit", type=int, metavar="N", help="only the first N selected items")


def _outputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, metavar="FILE", help="write the result file (JSON)")
    parser.add_argument(
        "--card", type=Path, metavar="FILE", help="write a Research Card (.json, .md or .html)"
    )
    parser.add_argument(
        "--card-lang", choices=("vi", "en"), default="en", help="language of the card"
    )
    parser.add_argument(
        "--details", type=Path, metavar="FILE", help="write one JSON line per item verdict"
    )
    parser.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        help="run date to record in the result file (default: today, UTC)",
    )
    parser.add_argument(
        "--training-relation",
        choices=("bank", "none"),
        help="record whether the model was trained or tuned on VietQuant's training bank "
        "('bank') or not ('none'); shown on the card and the leaderboard",
    )


def add_evalbench_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``evalbench`` and its subcommands on the top-level parser."""
    from vietquant.evalbench.runners import BASELINES
    from vietquant.evalbench.tasks import VERSIONS

    bench = commands.add_parser(
        "evalbench",
        help="evaluation benchmark for AI assistants (quant, methods, traps, VN rules)",
        description=(
            "A versioned set of items with machine-gradable answers: computed quant exercises, "
            "research-method multiple choice, backtest traps with oracle answers and Vietnamese "
            "market rules computed from vietquant.markets. Scores come with bootstrap 95% "
            "intervals. For the performance benchmarks use 'vietquant bench'."
        ),
    )
    actions = bench.add_subparsers(dest="evalbench_command", required=True)

    info = actions.add_parser(
        "info", help="describe the task set: counts, hash, scorer policy, family overlap"
    )
    info.add_argument("--set", dest="task_set", default=VERSIONS[-1], choices=VERSIONS)
    info.add_argument("--json", action="store_true", help="print JSON")

    export = actions.add_parser("export", help="write the items as JSONL")
    _filters(export)
    export.add_argument("--out", type=Path, required=True, metavar="FILE")
    export.add_argument(
        "--prompts-only",
        action="store_true",
        help="leave out the answer keys (the file you give to an assistant)",
    )

    run = actions.add_parser("run", help="run an OpenAI-compatible endpoint or a baseline")
    run.add_argument("runner", choices=("openai", *BASELINES))
    _filters(run)
    run.add_argument("--model", help="model name (required for openai; default: the baseline)")
    run.add_argument(
        "--label",
        help="name recorded on the leaderboard (default: --model); for servers whose model "
        "name says nothing, such as a local server's default model",
    )
    run.add_argument(
        "--base-url", help="endpoint up to /chat/completions (or $VIETQUANT_LLM_BASE_URL)"
    )
    run.add_argument("--concurrency", type=int, default=4, help="parallel requests (1-64)")
    run.add_argument("--cache", type=Path, metavar="FILE", help="resumable JSONL cache of answers")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=1024)
    run.add_argument("--timeout", type=float, default=120.0, help="seconds per request")
    run.add_argument("--retries", type=int, default=2, help="retries per request")
    _outputs(run)

    score = actions.add_parser("score", help="grade a JSONL of {id, response} rows")
    score.add_argument("responses", type=Path)
    score.add_argument("--model", required=True, help="name to record for the assistant")
    score.add_argument("--ignore-unknown", action="store_true", help="skip rows with unknown ids")
    _filters(score)
    _outputs(score)

    board = actions.add_parser("leaderboard", help="merge result files into a leaderboard")
    board.add_argument("results", type=Path, nargs="+", metavar="RESULT.json")
    board.add_argument("--json", type=Path, metavar="OUT")
    board.add_argument("--markdown", type=Path, metavar="OUT")
    board.add_argument("--html", type=Path, metavar="OUT")
    board.add_argument("--lang", choices=("vi", "en"), default="en")
    board.add_argument(
        "--base-url",
        metavar="URL",
        help="absolute URL of the directory the English page (index.html) is published in: adds "
        "canonical, hreflang and og:url links to --html and points the VietQuant link at the "
        "docs (the Vietnamese page is vi.html beside it)",
    )
    board.add_argument(
        "--docs-url", metavar="URL", help="where the VietQuant documentation lives (a base URL)"
    )
    board.add_argument(
        "--registry-url",
        metavar="URL",
        help="add a link to the research registry on the --html page (absolute or relative)",
    )
    board.add_argument(
        "--allow-mixed", action="store_true", help="merge results of different task sets"
    )


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_evalbench_command(args: argparse.Namespace) -> int:
    """Dispatch an evalbench subcommand; invalid input exits 2 with a short message."""
    from vietquant.evalbench.tasks import BenchError
    from vietquant.training.records import TrainingDataError

    try:
        return _HANDLERS[args.evalbench_command](args)
    except (BenchError, TrainingDataError) as exc:
        return _fail(str(exc))
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))
    except (ValueError, TypeError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid evalbench input")


def _selection(args: argparse.Namespace) -> tuple[Any, Any]:
    from vietquant.evalbench.tasks import build

    full = build(args.task_set)
    return full, full.select(lang=args.lang, category=args.category, limit=args.limit)


def _info(args: argparse.Namespace) -> int:
    from vietquant.evalbench import tasks
    from vietquant.training import identity

    ts = tasks.build(args.task_set)
    info: dict[str, Any] = {
        "version": ts.version,
        "sha256": ts.sha256,
        "scorer_policy": ts.policy,
        **ts.counts(),
        "quant_generators": list(tasks.QUANT_GENERATORS),
    }
    if ts.version == "v1":
        info["quant_seed_range"] = [
            tasks.EVAL_SEED_BASE,
            tasks.EVAL_SEED_BASE + tasks.QUANT_SEEDS_PER_GENERATOR - 1,
        ]
    else:
        info["quant_heldout_policy"] = identity.HELDOUT_POLICY
        info["family_overlap"] = ts.family_overlap()
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    print(f"evalbench {ts.version}  sha256 {ts.sha256}  scorer {ts.policy}")
    print(
        f"{info['items']} items: " + ", ".join(f"{k} {v}" for k, v in info["by_category"].items())
    )
    print("languages: " + ", ".join(f"{k} {v}" for k, v in info["by_lang"].items()))
    if ts.version == "v1":
        lo, hi = info["quant_seed_range"]
        print(f"quant: {len(tasks.QUANT_GENERATORS)} generators, held-out seeds {lo}..{hi}")
        return 0
    print(
        f"quant: {len(tasks.QUANT_GENERATORS)} generators, inputs from the held-out partition "
        f"{identity.HELDOUT_POLICY} (no training recipe draws them)"
    )
    overlap = info["family_overlap"]
    print(
        "in a training-bank family: "
        + ", ".join(f"{k} {v['bank_family']}/{v['items']}" for k, v in overlap.items())
    )
    return 0


def _export(args: argparse.Namespace) -> int:
    _, selection = _selection(args)
    path = selection.export(args.out, answers=not args.prompts_only)
    print(f"wrote {path} ({len(selection)} items, sha256 {selection.sha256[:12]})")
    return 0


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _command(args: argparse.Namespace) -> str:
    """The command that reruns this evaluation (no endpoint, no credentials, no paths)."""
    from vietquant.evalbench.runners import model_name

    parts = ["vietquant", "evalbench", args.evalbench_command]
    if args.evalbench_command == "score":
        parts += [args.responses.name, "--model", model_name(args.model)]
        parts += ["--ignore-unknown"] if args.ignore_unknown else []
    else:
        parts.append(args.runner)
        if args.runner == "openai":
            parts += [
                "--model",
                model_name(args.model),
                *(["--label", args.label] if args.label else []),
                "--temperature",
                str(args.temperature),
                "--max-tokens",
                str(args.max_tokens),
            ]
    for flag, value in (("--lang", args.lang), ("--category", args.category)):
        if value:
            parts += [flag, value]
    if args.limit:
        parts += ["--limit", str(args.limit)]
    parts += ["--set", args.task_set]
    return shlex.join(parts)


def _evaluate(args: argparse.Namespace) -> int:
    """Shared by ``run`` and ``score``: produce responses, grade, write, print."""
    from importlib.metadata import version

    from vietquant.card import Meter
    from vietquant.evalbench import runners, score
    from vietquant.evalbench.tasks import BenchError

    full, selection = _selection(args)
    items = selection.items
    meter = Meter()
    with meter:
        if args.evalbench_command == "score":
            output = runners.run_answers(items, args.responses, ignore_unknown=args.ignore_unknown)
            runner, model = "answers", runners.model_name(args.model)
        elif args.runner == "openai":
            if not args.model:
                raise BenchError("--model is required for the openai runner")
            config = runners.OpenAIConfig.from_env(
                args.model,
                base_url=args.base_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                retries=args.retries,
            )

            def progress(done: int, total: int) -> None:
                print(f"\r{done}/{total} answered", end="", file=sys.stderr, flush=True)

            try:
                output = runners.run_openai(
                    items,
                    config,
                    cache=args.cache,
                    concurrency=args.concurrency,
                    on_progress=progress,
                )
            finally:
                print(file=sys.stderr)  # the end of the progress line
            runner, model = "openai", args.label or runners.model_name(args.model)
        else:
            output = runners.run_baseline(args.runner, items)
            runner, model = args.runner, args.label or args.model or f"baseline-{args.runner}"
        meter.add_llm(output.usage["calls"], output.usage["tokens"])
    graded = score.grade(items, output.responses, policy=full.policy)
    run_date = args.date or _today()
    result = score.make_result(
        selection,
        graded,
        model=model,
        runner=runner,
        run=output.run,
        run_date=run_date,
        full=full,
        errors=sorted(output.errors),
        usage=output.usage,
        training_relation=args.training_relation,
        cut_off=len(output.cut_off),
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        lines = (
            json.dumps(
                {"id": g.id, "score": g.score, "extracted": g.extracted, "reason": g.reason},
                ensure_ascii=False,
            )
            for g in graded
        )
        args.details.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.card:
        card = score.make_card(
            result,
            lang=args.card_lang,
            command=_command(args),
            cost=meter.cost(),
            code_version=version("vietquant"),
        )
        card.write(args.card)
    _print_summary(result, args)
    for ident, message in sorted(output.errors.items()):
        print(f"vietquant: warning: {ident}: {message}", file=sys.stderr)
    if output.errors:
        print(
            f"vietquant: error: {len(output.errors)} item(s) failed and scored 0; rerun with the "
            "same --cache file to retry them",
            file=sys.stderr,
        )
        return 1
    return 0


def _print_summary(result: dict[str, Any], args: argparse.Namespace) -> None:
    s = result["scores"]
    o = s["overall"]
    print(
        f"{result['model']} ({result['runner']}): {o['mean']:.1%} "
        f"(95% CI {o['ci_low']:.1%} to {o['ci_high']:.1%}) on {o['n']} items, "
        f"evalbench {result['task_set']['version']}, scorer {result['scorer_policy']}"
    )
    for name, v in s["by_category"].items():
        print(f"  {name:<9} {v['mean']:.1%}  n={v['n']}")
    for name, v in s["by_language"].items():
        print(f"  {name:<9} {v['mean']:.1%}  n={v['n']}")
    if result["missing"]:
        print(f"  {result['missing']} item(s) had no response and scored 0")
    if result.get("cut_off"):
        option = "--max-tokens" if args.evalbench_command == "run" else "it"
        print(f"  replies cut off at the token limit: {result['cut_off']}; raise {option}")
    for label, path in (("result", args.out), ("card", args.card), ("details", args.details)):
        if path:
            print(f"wrote {label} {path}")


def _leaderboard(args: argparse.Namespace) -> int:
    from vietquant.evalbench import leaderboard
    from vietquant.evalbench.score import load_result

    board = leaderboard.build_board(
        [load_result(p) for p in args.results], allow_mixed=args.allow_mixed
    )
    written = []
    for path, render in (
        (args.json, lambda: leaderboard.to_json(board)),
        (args.markdown, lambda: leaderboard.to_markdown(board, lang=args.lang)),
        (
            args.html,
            lambda: leaderboard.to_html(
                board,
                lang=args.lang,
                base_url=args.base_url,
                docs_url=args.docs_url,
                registry_url=args.registry_url,
            ),
        ),
    ):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render(), encoding="utf-8")
            written.append(path)
    if written:
        for path in written:
            print(f"wrote {path}")
    else:
        print(leaderboard.to_markdown(board, lang=args.lang), end="")
    return 0


_HANDLERS = {
    "info": _info,
    "export": _export,
    "run": _evaluate,
    "score": _evaluate,
    "leaderboard": _leaderboard,
}
