"""``vietquant evals …``: public quant, finance and business benchmarks for LLM post-training.

``list``, ``info``, ``fetch`` and ``export`` work on the registry; ``run`` samples an
OpenAI-compatible endpoint and grades it, ``score`` grades a JSONL of responses, ``import``
brings in results of an outside harness; ``report``, ``leaderboard``, ``compare`` and ``gate``
work on result files; ``sweep`` evaluates several checkpoints.  The API key is read from
``VIETQUANT_LLM_API_KEY`` only.  Exit codes: 0 ok, 1 a check failed (a gate rule, a failed
request), 2 invalid input.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from importlib import import_module
from pathlib import Path
from typing import Any


def _gen_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("sampling")
    g.add_argument(
        "--base-url", metavar="URL", help="OpenAI-compatible endpoint (or VIETQUANT_LLM_BASE_URL)"
    )
    g.add_argument("--n", type=int, default=1, metavar="N", help="samples per item (default 1)")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--top-p", type=float, default=None, metavar="P")
    g.add_argument("--max-tokens", type=int, default=1024)
    g.add_argument(
        "--reasoning-effort", default=None, metavar="LEVEL", help="passed to the server as is"
    )
    g.add_argument(
        "--seed", type=int, default=None, help="sample i uses seed+i when n is not served"
    )
    g.add_argument("--concurrency", type=int, default=4)
    g.add_argument("--timeout", type=float, default=120.0)
    g.add_argument("--retries", type=int, default=2)
    g.add_argument(
        "--cache", type=Path, metavar="FILE", help="per-sample cache (JSONL); reruns resume"
    )
    _judge_args(p)


def _judge_args(p: argparse.ArgumentParser) -> None:
    j = p.add_argument_group("judge (for benchmarks graded by an LLM)")
    j.add_argument("--judge-model", metavar="M")
    j.add_argument(
        "--judge-base-url",
        metavar="URL",
        help="judge endpoint (or VIETQUANT_JUDGE_BASE_URL; default: the model's endpoint)",
    )
    j.add_argument(
        "--judge-n", type=int, default=1, metavar="N", help="judge votes per answer (default 1)"
    )
    j.add_argument(
        "--judge-max-tokens",
        type=int,
        default=1024,
        metavar="N",
        help="token limit of a judge reply (default 1024); a judge that reasons needs more",
    )


def _data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--split", help="split to use (default: the benchmark's eval split)")
    p.add_argument("--limit", type=int, metavar="N", help="only the first N items in file order")
    p.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help="a seeded, representative subset of at least N items (whole groups)",
    )
    p.add_argument("--sample-seed", type=int, default=0, metavar="S", help="default 0")
    p.add_argument("--offline", action="store_true", help="never touch the network")


def add_evals_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``evals`` and its subcommands on the top-level parser."""
    top = commands.add_parser(
        "evals",
        help="LLM evaluation suite for quant, finance and business (post-training)",
        description=(
            "Public benchmarks, from classic to frontier, as one registry: fetch pinned data, "
            "run any OpenAI-compatible model, grade with rule or judge scorers, and compare "
            "checkpoints with paired bootstrap tests. For the research-assistant benchmark use "
            "'vietquant evalbench'."
        ),
    )
    act = top.add_subparsers(dest="evals_command", required=True)

    p = act.add_parser("list", help="list benchmarks")
    p.add_argument("--suite")
    p.add_argument("--domain")
    p.add_argument("--tier")
    p.add_argument("--family")
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true")
    fmt.add_argument("--markdown", action="store_true")

    p = act.add_parser("info", help="describe one benchmark")
    p.add_argument("benchmark")
    p.add_argument("--json", action="store_true")

    p = act.add_parser("fetch", help="download the pinned data of a benchmark or suite")
    p.add_argument("benchmark", nargs="?")
    p.add_argument("--suite")
    p.add_argument("--offline", action="store_true", help="only check that the cache is complete")
    p.add_argument("--refresh", action="store_true", help="download again")

    p = act.add_parser("export", help="write a benchmark's items as JSONL")
    p.add_argument("benchmark")
    p.add_argument("--out", type=Path, required=True, metavar="FILE")
    p.add_argument("--prompts-only", action="store_true", help="leave the targets out")
    _data_args(p)

    p = act.add_parser("run", help="sample a model on a benchmark or suite and grade it")
    p.add_argument("benchmark", nargs="?")
    p.add_argument("--suite")
    p.add_argument("--model", required=True, metavar="M")
    p.add_argument("--label", help="name of the run in reports (default: the model)")
    p.add_argument("--out", type=Path, required=True, metavar="DIR")
    p.add_argument("--card", action="store_true", help="also write <benchmark>.card.json")
    p.add_argument("--date", metavar="YYYY-MM-DD")
    _gen_args(p)
    _data_args(p)

    p = act.add_parser("score", help="grade a JSONL of {id, response|responses}")
    p.add_argument("benchmark")
    p.add_argument("responses", type=Path, metavar="RESPONSES.jsonl")
    p.add_argument("--model", required=True, metavar="M")
    p.add_argument("--label")
    p.add_argument("--out", type=Path, required=True, metavar="FILE")
    p.add_argument("--card", type=Path, metavar="FILE", help="write a Research Card")
    p.add_argument("--ignore-unknown", action="store_true", help="skip ids that match no item")
    p.add_argument("--date", metavar="YYYY-MM-DD")
    p.add_argument(
        "--cache", type=Path, metavar="FILE", help="the judge's verdicts (JSONL); reruns resume"
    )
    _judge_args(p)
    _data_args(p)

    p = act.add_parser("import", help="import a result produced by an outside harness")
    p.add_argument("benchmark")
    p.add_argument("file", type=Path)
    p.add_argument("--model", required=True, metavar="M")
    p.add_argument("--label")
    p.add_argument("--out", type=Path, required=True, metavar="FILE")

    p = act.add_parser("report", help="per-model tables with the suite aggregate")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--html", type=Path, metavar="FILE")
    p.add_argument("--markdown", type=Path, metavar="FILE")
    p.add_argument("--json", type=Path, metavar="FILE", help="write the suite aggregate(s)")

    p = act.add_parser("leaderboard", help="rank models over result files")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--html", type=Path, metavar="FILE")
    p.add_argument("--markdown", type=Path, metavar="FILE")
    p.add_argument("--json", type=Path, metavar="FILE")
    p.add_argument("--base-url", metavar="URL", help="published URL of the page (canonical link)")
    p.add_argument("--docs-url", metavar="URL")
    p.add_argument(
        "--lang", choices=("en", "vi"), default="en", help="language of the page and the table"
    )

    p = act.add_parser("compare", help="paired bootstrap of two results")
    p.add_argument("a", type=Path, metavar="A.json")
    p.add_argument("b", type=Path, metavar="B.json")
    p.add_argument("--json", type=Path, metavar="FILE")

    p = act.add_parser("gate", help="fail (exit 1) when results break the rules")
    p.add_argument("rules", type=Path, metavar="RULES.json")
    p.add_argument("results", nargs="+", type=Path)

    p = act.add_parser("sweep", help="evaluate several checkpoints over a suite")
    p.add_argument("checkpoints", type=Path, metavar="CHECKPOINTS.json")
    p.add_argument("--suite")
    p.add_argument("--benchmark", action="append", default=[], metavar="ID")
    p.add_argument("--out", type=Path, required=True, metavar="DIR")
    p.add_argument("--date", metavar="YYYY-MM-DD")
    _gen_args(p)
    _data_args(p)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_evals_command(args: argparse.Namespace) -> int:
    """Dispatch an evals subcommand; invalid input exits 2 with a short message."""
    from vietquant.card import CardError
    from vietquant.evalbench.tasks import BenchError
    from vietquant.evals.core import EvalError

    try:
        return _HANDLERS[args.evals_command](args)
    except (EvalError, BenchError, CardError) as exc:
        return _fail(str(exc))
    except KeyError as exc:
        return _fail(f"unknown benchmark or suite {exc}")
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))
    except (ValueError, TypeError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid evals input")


# ---------------------------------------------------------------------- helpers


def _registry() -> Any:
    return import_module("vietquant.evals.registry")


def _specs(args: argparse.Namespace, *, runnable: bool = False) -> list[Any]:
    """The benchmarks named by the positional id and/or ``--suite``."""
    from vietquant.evals.core import EvalError

    ids = [args.benchmark] if getattr(args, "benchmark", None) else []
    reg = _registry()
    specs = [reg.get(i) for i in ids]
    if getattr(args, "suite", None):
        specs += [s for s in reg.select(suite=args.suite) if s.id not in {x.id for x in specs}]
    if not specs:
        raise EvalError("name a benchmark id or --suite")
    if runnable:
        skipped = [s.id for s in specs if s.tier == "adapter"]
        specs = [s for s in specs if s.tier != "adapter"]
        for sid in skipped:
            print(f"skipping {sid}: needs an outside environment (export/import)", file=sys.stderr)
        if not specs:
            raise EvalError("no runnable benchmark selected (adapter benchmarks are export/import)")
    return specs


def _command(args: argparse.Namespace, spec_id: str, *files: Path) -> str:
    """The command of a result for its card, with the names of files instead of their paths."""
    from vietquant.evalbench.runners import model_name

    parts = ["vietquant", "evals", args.evals_command, spec_id, *(f.name for f in files)]
    parts += ["--model", model_name(args.model), "--out", args.out.name or "."]
    for flag, value, default in (
        ("--label", args.label, None),
        ("--n", getattr(args, "n", 1), 1),
        ("--temperature", getattr(args, "temperature", 0.0), 0.0),
        ("--top-p", getattr(args, "top_p", None), None),
        ("--reasoning-effort", getattr(args, "reasoning_effort", None), None),
        ("--max-tokens", getattr(args, "max_tokens", 1024), 1024),
        ("--seed", getattr(args, "seed", None), None),
        ("--limit", getattr(args, "limit", None), None),
        ("--sample", getattr(args, "sample", None), None),
        ("--sample-seed", getattr(args, "sample_seed", 0), 0),
        ("--split", getattr(args, "split", None), None),
        ("--judge-model", args.judge_model and model_name(args.judge_model), None),
        ("--judge-n", args.judge_n, 1),
        ("--judge-max-tokens", args.judge_max_tokens, 1024),
    ):
        if value != default:
            parts += [flag, str(value)]
    if getattr(args, "ignore_unknown", False):
        parts.append("--ignore-unknown")
    return shlex.join(parts)


def _judge(args: argparse.Namespace) -> Any:
    if not args.judge_model:
        return None
    mod = import_module("vietquant.evals.judge")
    # the judge's own endpoint wins (flag, then environment); else the endpoint of the model
    url = args.judge_base_url
    if not url and not os.environ.get("VIETQUANT_JUDGE_BASE_URL"):
        url = getattr(args, "base_url", None)
    return mod.JudgeConfig.from_env(
        args.judge_model, base_url=url, n=args.judge_n, max_tokens=args.judge_max_tokens
    )


def _gen_config(args: argparse.Namespace, model: str, base_url: str | None) -> Any:
    from vietquant.evals.run import GenConfig

    return GenConfig.from_env(model, base_url=base_url, **_gen_kwargs(args))


def _gen_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "timeout": args.timeout,
        "retries": args.retries,
    }


def _options(args: argparse.Namespace) -> Any:
    from vietquant.evals.run import RunOptions

    return RunOptions(
        n=args.n,
        seed=args.seed,
        split=args.split,
        limit=args.limit,
        sample=args.sample,
        sample_seed=args.sample_seed,
        cache=args.cache,
        concurrency=args.concurrency,
        offline=args.offline,
        date=args.date,
        judge=_judge(args),
    )


def _progress(done: int, total: int, what: str = "") -> None:
    if not sys.stderr.isatty():  # a redirected log gets the summary line, not one line per item
        return
    print(f"\r{what}{done}/{total} answered", end="", file=sys.stderr, flush=True)


def _load_results(paths: list[Path]) -> list[dict[str, Any]]:
    """Result files; a directory contributes every result file in it (other JSON is skipped)."""
    from vietquant.evals.core import EvalError
    from vietquant.evals.report import load_result

    out = []
    for path in paths:
        if path.is_dir():
            found = []
            for child in sorted(path.rglob("*.json")):
                try:
                    found.append(load_result(child))
                except EvalError:
                    continue
            if not found:
                raise EvalError(f"{path}: no result files")
            out += found
        else:
            out.append(load_result(path))
    return out


def _summary(result: dict[str, Any]) -> str:
    m = result["metrics"]
    n = m["n_samples"]
    text = (
        f"{result['benchmark']}: {result['label']} {m['mean']:.1%} "
        f"(95% CI {m['ci_low']:.1%} to {m['ci_high']:.1%}) on {result['n_items']} items"
    )
    if n > 1:
        text += f"; pass@{n} {m['pass@k'][str(n)]:.1%}, maj@{n} {m['maj@n']:.1%}"
    if "macro_f1" in m:
        text += f"; macro-F1 {m['macro_f1']:.3f}, MCC {m['mcc']:.3f}"
    if result["missing"]:
        text += f"; {result['missing']} item(s) without a response"
    replies = n * result["n_items"]
    if result.get("unread"):
        text += f"; no single answer read in {result['unread']} of {replies} replies"
    if result.get("cut_off"):
        limit = (result.get("settings") or {}).get("max_tokens")
        where, fix = ("the token limit", "raise it")
        if limit:  # not known for replies from a file
            where, fix = f"{limit} tokens", "raise --max-tokens"
        text += f"; cut off at {where}: {result['cut_off']} of {replies} replies ({fix})"
    return text


def _failures(result: dict[str, Any], where: str = "") -> int:
    """Print what failed; the exit code is 1 when anything did."""
    failed = result["errors"]
    for ident in failed[:5]:
        details = (sample.get("detail", "") for sample in result["samples"][ident])
        why = next(d for d in details if d.startswith(("request failed", "judge failed")))
        print(f"vietquant: warning: {where}{ident}: {why}", file=sys.stderr)
    if failed:
        print(
            f"vietquant: error: {where}{len(failed)} item(s) failed and scored 0; "
            "rerun with the same --cache file to retry them",
            file=sys.stderr,
        )
    return 1 if failed else 0


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


# ---------------------------------------------------------------------- registry commands


def _list(args: argparse.Namespace) -> int:
    reg = _registry()
    specs = reg.select(suite=args.suite, domain=args.domain, tier=args.tier, family=args.family)
    if args.json:
        print(json.dumps([s.to_dict() for s in specs], ensure_ascii=False, indent=2))
        return 0
    if args.markdown:
        from vietquant.evals.core import catalog_markdown

        print(catalog_markdown(specs), end="")
        return 0
    width = max((len(s.id) for s in specs), default=2)
    for s in specs:
        flags = ("gated " if s.gated else "") + ("" if s.commercial else "non-commercial")
        print(
            f"{s.id:<{width}}  {s.domain:<8} {s.family:<12} {s.tier:<8} {s.license}"
            + (f"  [{flags.strip()}]" if flags.strip() else "")
        )
    print(f"{len(specs)} benchmark(s)", file=sys.stderr)
    return 0


def _info(args: argparse.Namespace) -> int:
    spec = _registry().get(args.benchmark)
    if args.json:
        print(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2))
        return 0
    d = spec.to_dict()
    print(f"{d['id']}: {d['title']}")
    print(f"  {d['description']}")
    for key in (
        "domain",
        "family",
        "tier",
        "languages",
        "license",
        "commercial",
        "gated",
        "paper",
        "year",
        "eval_split",
        "train_splits",
        "metric",
        "scorer",
        "judge",
        "homepage",
    ):
        print(f"  {key}: {d[key]}")
    for s in d["sources"]:
        print(f"  source: {s['kind']} {s['repo']}@{s['revision'][:12]} {', '.join(s['paths'])}")
    for r in d["reported"]:
        print(f"  reported (not ours): {r['model']} {r['score']} [{r['source']}, {r['date']}]")
    return 0


def _fetch(args: argparse.Namespace) -> int:
    fetch = import_module("vietquant.evals.fetch")
    for spec in _specs(args):
        path = fetch.fetch(spec, offline=args.offline, refresh=args.refresh)
        print(f"{spec.id}: {path}")
    return 0


def _export(args: argparse.Namespace) -> int:
    from vietquant.training.export import write_jsonl

    fetch = import_module("vietquant.evals.fetch")
    items = fetch.load_items(
        args.benchmark,
        split=args.split,
        limit=args.limit,
        sample=args.sample,
        sample_seed=args.sample_seed,
        offline=args.offline,
    )
    info = write_jsonl(args.out, (i.to_dict(with_target=not args.prompts_only) for i in items))
    print(f"wrote {args.out} ({info['rows']} items, sha256 {info['sha256'][:12]})")
    return 0


# ---------------------------------------------------------------------- run, score, import


def _run(args: argparse.Namespace) -> int:
    from importlib.metadata import version

    from vietquant.card import Meter
    from vietquant.evals import report
    from vietquant.evals.core import EvalError
    from vietquant.evals.run import run_benchmark

    specs = _specs(args, runnable=True)
    options = _options(args)
    config = _gen_config(args, args.model, args.base_url)
    results, paths, failed = [], {}, 0
    for spec in specs:
        meter = Meter()
        try:
            with meter:
                result = run_benchmark(
                    spec.id, config, options, label=args.label, on_progress=_progress
                )
            print(file=sys.stderr)
        except EvalError as exc:
            print(file=sys.stderr)
            if len(specs) == 1:
                raise
            print(f"vietquant: error: {spec.id}: {exc}", file=sys.stderr)
            failed += 1
            continue
        path = args.out / f"{spec.id}.json"
        report.write_json(path, result)
        paths[spec.id] = path.name
        results.append(result)
        print(_summary(result))
        print(f"wrote {path}")
        if args.card:
            card_path = args.out / f"{spec.id}.card.json"
            report.make_card(
                result,
                command=_command(args, spec.id),
                cost=meter.cost(),
                code_version=version("vietquant"),
            ).write(card_path)
            print(f"wrote {card_path}")
        failed += _failures(result)
    if len(results) > 1 or args.suite:
        if results:
            suite = report.suite_result(results, suite=args.suite, paths=paths)
            report.write_json(args.out / "suite.json", suite)
            print(f"macro average {suite['macro']:.1%} over {suite['n_benchmarks']} benchmark(s)")
            print(f"wrote {args.out / 'suite.json'}")
    return 1 if failed else 0


def _score(args: argparse.Namespace) -> int:
    import hashlib
    from importlib.metadata import version

    from vietquant.card import Meter
    from vietquant.evals import report
    from vietquant.evals.run import cut_off_from_file, evaluate, responses_from_file

    responses = responses_from_file(args.responses)
    sha = hashlib.sha256(args.responses.read_bytes()).hexdigest()
    meter = Meter()
    with meter:
        result = evaluate(
            args.benchmark,
            responses,
            judge=_judge(args),
            model=args.model,
            label=args.label,
            runner="responses",
            settings={"responses_sha256": sha},
            split=args.split,
            limit=args.limit,
            sample=args.sample,
            sample_seed=args.sample_seed,
            offline=args.offline,
            date=args.date,
            ignore_unknown=args.ignore_unknown,
            cut_off=cut_off_from_file(args.responses),
            cache=args.cache,
        )
    report.write_json(args.out, result)
    print(_summary(result))
    print(f"wrote {args.out}")
    if args.card:
        report.make_card(
            result,
            command=_command(args, args.benchmark, args.responses),
            cost=meter.cost(),
            code_version=version("vietquant"),
        ).write(args.card)
        print(f"wrote {args.card}")
    return _failures(result)


def _import(args: argparse.Namespace) -> int:
    from vietquant.evals import report

    external = import_module("vietquant.evals.external")
    spec = _registry().get(args.benchmark)
    result = external.import_result(spec, args.file, args.model, label=args.label)
    report.write_json(args.out, result)
    print(_summary(result))
    print(f"wrote {args.out}")
    return 0


# ---------------------------------------------------------------------- result files


def _report(args: argparse.Namespace) -> int:
    from vietquant.evals import report

    results = _load_results(args.results)
    outputs = []
    if args.json:
        labels = sorted({report.label_of(r) for r in results})
        docs = [
            report.suite_result([r for r in results if report.label_of(r) == label])
            for label in labels
        ]
        report.write_json(args.json, {"suites": docs})
        outputs.append(args.json)
        print(f"wrote {args.json}")
    if args.html:
        _write(args.html, report.board_html(report.build_leaderboard(results)))
        outputs.append(args.html)
    text = report.report_markdown(results)
    if args.markdown:
        _write(args.markdown, text)
    elif not outputs:
        print(text, end="")
    return 0


def _leaderboard(args: argparse.Namespace) -> int:
    from vietquant.evals import report

    board = report.build_leaderboard(_load_results(args.results))
    written = False
    if args.html:
        page = report.board_html(
            board, lang=args.lang, base_url=args.base_url, docs_url=args.docs_url
        )
        _write(args.html, page)
        written = True
    if args.markdown:
        _write(args.markdown, report.board_markdown(board, lang=args.lang))
        written = True
    if args.json:
        _write(args.json, report.board_json(board))
        written = True
    if not written:
        print(report.board_markdown(board, lang=args.lang), end="")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from vietquant.evals import compare, report

    outcome = compare.compare(report.load_result(args.a), report.load_result(args.b))
    print(compare.compare_markdown(outcome), end="")
    if args.json:
        report.write_json(args.json, outcome)
        print(f"wrote {args.json}")
    return 0


def _gate(args: argparse.Namespace) -> int:
    from vietquant.evals import compare

    rules = compare.load_rules(args.rules)
    outcome = compare.gate(_load_results(args.results), rules)
    print(compare.gate_markdown(outcome), end="")
    return 0 if outcome["ok"] else 1


def _sweep(args: argparse.Namespace) -> int:
    from vietquant.evals import report, sweep
    from vietquant.evals.core import EvalError

    checkpoints = sweep.load_checkpoints(args.checkpoints)
    ids = list(args.benchmark)
    if args.suite:
        ids += [s.id for s in _registry().select(suite=args.suite) if s.tier != "adapter"]
    ids = list(dict.fromkeys(ids))
    if not ids:
        raise EvalError("name --suite or --benchmark")

    try:
        table = sweep.run_sweep(
            checkpoints,
            ids,
            args.out,
            base_url=args.base_url,
            gen=_gen_kwargs(args),
            options=_options(args),
            on_progress=lambda label, bench, done, total: _progress(
                done, total, f"{label} {bench} "
            ),
        )
    finally:
        print(file=sys.stderr)  # the end of the progress line
    print(sweep.sweep_markdown(table), end="")
    print(f"wrote {args.out / 'sweep.json'} and {args.out / 'sweep.md'}")
    failed = 0
    for bench, data in table["benchmarks"].items():
        for row in data["rows"]:
            if "failed" in row:
                result = report.load_result(args.out / row["label"] / f"{bench}.json")
                failed |= _failures(result, f"{row['label']} {bench}: ")
    return failed


_HANDLERS = {
    "list": _list,
    "info": _info,
    "fetch": _fetch,
    "export": _export,
    "run": _run,
    "score": _score,
    "import": _import,
    "report": _report,
    "leaderboard": _leaderboard,
    "compare": _compare,
    "gate": _gate,
    "sweep": _sweep,
}
