"""``vietquant ask``, ``recipes``, ``quickstart`` and ``research-auto``.

Ask a research question in Vietnamese or English and get a Research Card; run one of the classic
recipes; start with one command; or let ``research-auto`` try related hypotheses under one
shared trial budget.  Invalid input exits 2 as ``vietquant: error: ...``.
"""

# ruff: noqa: E501  (help text are kept on one line per sentence)

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

__all__ = ["add_ask_parsers", "run_ask_command"]


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _data_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--lang", choices=("vi", "en"), help="answer language (default: detected)")
    p.add_argument("--seed", type=int, help="seed of the synthetic data (default 7)")
    p.add_argument("--days", type=int, help="bars of synthetic data")
    p.add_argument("--market", help="venue id, e.g. vn.hose")


def _card_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--card", type=Path, metavar="OUT", help="write the card (.json, .md or .html)")
    p.add_argument("--json", action="store_true", help="print the card as JSON")


def add_ask_parsers(commands: argparse._SubParsersAction) -> None:
    """Register ``ask``, ``recipes``, ``quickstart`` and ``research-auto``."""
    ask = commands.add_parser(
        "ask",
        help="ask a research question (Vietnamese or English) and get a Research Card",
        description=(
            "Plan a falsifiable hypothesis with its rejection rule, run it on seeded synthetic "
            "data (or a CSV under --root) and print the card. Results are statistics and "
            "simulations, never advice."
        ),
    )
    ask.add_argument("question")
    _data_options(ask)
    ask.add_argument("--csv", metavar="FILE", help="bars CSV, read from under a --root directory")
    ask.add_argument(
        "--pack",
        metavar="DIR",
        help="data pack (pack.json or its directory) under a --root directory",
    )
    ask.add_argument("--root", type=Path, action="append", default=[], help="allowed CSV directory")
    ask.add_argument("--max-trials", type=int, help="trial budget (default: what the plan needs)")
    ask.add_argument("--llm", action="store_true",
                     help="let a language model propose the plan (needs VIETQUANT_LLM_* variables)")  # fmt: skip
    ask.add_argument("--plan", action="store_true", help="print the plan and stop; run nothing")
    _card_options(ask)

    recipes = commands.add_parser("recipes", help="classic research questions that run in seconds")
    acts = recipes.add_subparsers(dest="recipes_command", required=True)
    lst = acts.add_parser("list", help="list recipes")
    lst.add_argument("--category")
    lst.add_argument("--lang", choices=("vi", "en"), default="en")
    lst.add_argument("--json", action="store_true")
    show = acts.add_parser("show", help="show one recipe and the plan it runs")
    show.add_argument("id")
    show.add_argument("--lang", choices=("vi", "en"), default="en")
    run = acts.add_parser("run", help="run one recipe and print its card")
    run.add_argument("id")
    run.add_argument("--lang", choices=("vi", "en"), default="en")
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--days", type=int)
    run.add_argument("--market")
    run.add_argument("--pack", metavar="DIR", help="data pack to use instead of synthetic data")
    run.add_argument(
        "--root", type=Path, action="append", default=[], help="allowed pack directory"
    )
    run.add_argument("--max-trials", type=int)
    _card_options(run)

    quick = commands.add_parser(
        "quickstart", help="run one recipe on synthetic data and write the card (HTML, JSON, MD)"
    )
    quick.add_argument("--lang", choices=("vi", "en"), default="vi")
    quick.add_argument("--out", type=Path, default=Path("vietquant-quickstart"))
    quick.add_argument("--open", action="store_true", help="open the HTML card in a browser")

    auto = commands.add_parser(
        "research-auto",
        help="try related hypotheses under one study and one trial budget",
        description=(
            "Vary the question's family (parameters, siblings, other effects), count every trial "
            "in one study, stop at the budget or when the evidence stays insufficient, and write "
            "one card per hypothesis plus a summary card."
        ),
    )
    auto.add_argument("question")
    auto.add_argument("--budget", type=int, default=40, help="total trials (default 40)")
    auto.add_argument("--max-hypotheses", type=int, default=6)
    auto.add_argument("--min-trials", type=int, default=8,
                      help="trials before the early-stop check (default 8)")  # fmt: skip
    auto.add_argument("--dsr-threshold", type=float, default=0.5,
                      help="stop when the best deflated Sharpe probability is below this")  # fmt: skip
    auto.add_argument("--pack", metavar="DIR", help="data pack under a --root directory")
    auto.add_argument(
        "--root", type=Path, action="append", default=[], help="allowed pack directory"
    )
    auto.add_argument("--out", type=Path, required=True, metavar="DIR")
    _data_options(auto)


def run_ask_command(args: argparse.Namespace) -> int:
    """Dispatch ``ask``, ``recipes``, ``quickstart`` or ``research-auto`` by ``args.command``."""
    from vietquant.ask import AskError
    from vietquant.card import CardError

    try:
        return _HANDLERS[args.command](args)
    except AskError as exc:
        return _fail(str(exc))
    except (CardError, OSError, ValueError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid input")


def _emit(card: Any, args: argparse.Namespace) -> None:
    from vietquant.cli.card import card_text

    if getattr(args, "card", None) is not None:
        card.write(args.card)
    if args.json:
        print(card.to_json(), end="")
    else:
        print(card_text(card), end="")
    if getattr(args, "card", None) is not None:
        print(f"wrote {args.card}")


def _ask(args: argparse.Namespace) -> int:
    from vietquant.ask import ask, plan_question

    if args.plan:
        if args.llm:
            raise ValueError("--plan shows the rule-based plan; drop --llm")
        plan = plan_question(
            args.question, lang=args.lang, seed=args.seed, days=args.days, market=args.market,
            csv=args.csv, pack=args.pack, max_trials=args.max_trials,
        )  # fmt: skip
        print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
        return 0
    result = ask(
        args.question, lang=args.lang, seed=args.seed, days=args.days, market=args.market,
        csv=args.csv, pack=args.pack, max_trials=args.max_trials, roots=args.root, llm=args.llm,
    )  # fmt: skip
    _emit(result.card, args)
    return 0


def _recipes(args: argparse.Namespace) -> int:
    from vietquant.recipes import get_recipe, list_recipes, run_recipe

    if args.recipes_command == "list":
        rows = list_recipes(args.category)
        if args.json:
            print(json.dumps([
                {"id": r.id, "category": r.category, "title": r.title, "question": r.question,
                 "intent": r.intent} for r in rows
            ], ensure_ascii=False, indent=2))  # fmt: skip
            return 0
        width = max(len(r.id) for r in rows)
        for r in rows:
            print(f"{r.id:<{width}}  {r.category:<11}  {r.question[args.lang]}")
        return 0
    if args.recipes_command == "show":
        recipe = get_recipe(args.id)
        plan = recipe.plan(lang=args.lang, seed=7)
        print(f"{recipe.id} ({recipe.category}): {recipe.title[args.lang]}")
        print(f"question:   {recipe.question[args.lang]}")
        print(f"hypothesis: {plan.hypothesis}")
        print(f"rule:       {plan.rejection_rule}")
        print(f"budget:     {plan.budget} trial(s)")
        print(f"run:        vietquant recipes run {recipe.id} --lang {args.lang}")
        return 0
    if args.market is not None:
        from vietquant.ask.plan import AskError, _check_market

        _check_market(args.market)
        if not get_recipe(args.id).uses_market():
            raise AskError(
                f"--market: recipe {args.id} gives the same steps for every market (its analysis "
                "applies no market rules), so a market would change nothing; drop it"
            )
    data = {
        k: v
        for k, v in (("days", args.days), ("market", args.market), ("pack", args.pack))
        if v is not None
    }
    result = run_recipe(args.id, lang=args.lang, seed=args.seed, data=data or None,
                        max_trials=args.max_trials, roots=args.root)  # fmt: skip
    _emit(result.card, args)
    return 0


def _quickstart(args: argparse.Namespace) -> int:
    from vietquant.cli.card import QUICKSTART_RECIPE, card_text
    from vietquant.recipes import list_recipes, run_recipe

    out: Path = args.out
    result = run_recipe(QUICKSTART_RECIPE, lang=args.lang)
    card = result.card
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("html", "json", "md"):
        card.write(out / f"card.{ext}")
    print(card_text(card), end="")
    vi = args.lang == "vi"
    count = len(list_recipes())
    print("Bước tiếp theo:" if vi else "Next steps:")
    steps = [
        (
            f"vietquant card verify {out / 'card.json'}",
            "kiểm tra mã băm của thẻ",
            "check the card's hashes",
        ),
        (
            f"vietquant card reproduce {out / 'card.json'}",
            "chạy lại và so kết quả",
            "rerun it and compare results",
        ),
        (
            "vietquant recipes list",
            f"xem {count} câu hỏi mẫu",
            f"browse the {count} ready-made questions",
        ),
        (
            'vietquant ask "Hiệu ứng tháng 1 có tồn tại không?" --lang vi'
            if vi
            else 'vietquant ask "Is there a January effect?"',
            "tự hỏi câu của bạn",
            "ask your own question",
        ),
    ]
    for command, vi_text, en_text in steps:
        print(f"  {command}   # {vi_text if vi else en_text}")
    print(f"{'Thẻ HTML' if vi else 'HTML card'}: {out / 'card.html'}")
    if args.open:
        webbrowser.open((out / "card.html").resolve().as_uri())
    return 0


def _auto(args: argparse.Namespace) -> int:
    from vietquant.ask.auto import research_auto

    result = research_auto(
        args.question, budget=args.budget, max_hypotheses=args.max_hypotheses,
        min_trials=args.min_trials, dsr_threshold=args.dsr_threshold, out=args.out,
        lang=args.lang, seed=args.seed, days=args.days, market=args.market,
        pack=args.pack, roots=args.root,
    )  # fmt: skip
    for card in result.cards:
        print(f"{card.verdict:<14} {card.title}")
    print(f"stopped: {result.stopped}")
    print(result.summary.claim)
    print(f"wrote {result.out} (summary.html, summary.json, one card per hypothesis)")
    return 0


_HANDLERS = {
    "ask": _ask,
    "recipes": _recipes,
    "quickstart": _quickstart,
    "research-auto": _auto,
}
