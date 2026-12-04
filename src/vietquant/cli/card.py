"""``vietquant card show|verify|render|reproduce``: read, check, convert and rerun Research Cards.

``reproduce`` reads ``provenance.command``, accepts only the commands listed in
:data:`REPRODUCIBLE` (never a shell: the line is split with :mod:`shlex` and every option is
parsed by a small argparse parser), reruns it in-process into a temporary directory and compares
``result_sha256`` with the card's.  Exit status: 0 same, 1 different or tampered, 2 unusable.
"""

# ruff: noqa: E501  (messages are kept on one line per sentence)

from __future__ import annotations

import argparse
import json
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

from vietquant.card import (
    CardError,
    ResearchCard,
    format_metric,
    load_card,
    to_html,
    to_markdown,
    verify_card,
)
from vietquant.card.render import _WORDS

__all__ = [
    "REPRODUCIBLE",
    "add_card_parser",
    "card_text",
    "lab_card",
    "lab_card_from_run",
    "reproduce_card",
    "run_card_command",
    "write_card",
]

REPRODUCIBLE = (
    "ask",
    "recipes run",
    "quickstart",
    "lab backtest",
    "fund run",
    "fund demo",
)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


# ------------------------------------------------------------------------- output


def write_card(card: ResearchCard, target: Path | str) -> Path:
    """Write ``card`` to ``target`` (``.json``, ``.md`` or ``.html``)."""
    return card.write(target)


def _ratio(value: float, lang: str) -> str:
    text = f"{value:.2f}"
    return text.replace(".", ",") if lang == "vi" else text


def card_text(card: ResearchCard) -> str:
    """A terminal summary of ``card`` in its own language."""
    w = _WORDS[card.lang]
    lines = [card.title, "=" * min(len(card.title), 78), ""]
    lines.append(f"{w['verdict']}: {w[card.verdict]}")
    lines.append(f"{w['question']}: {card.question}")
    if card.hypothesis:
        lines.append(f"{w['hypothesis']}: {card.hypothesis}")
    rule = card.evidence.get("rejection_rule")
    if rule:
        lines.append(f"  → {rule}")
    lines += ["", card.claim, ""]
    for m in card.metrics:
        mark = "*" if m.headline else " "
        ctx = f"  ({m.context})" if m.context else ""
        lines.append(f" {mark} {m.label}: {format_metric(m, card.lang)}{ctx}")
    ev = card.evidence
    parts = []
    trials = ev.get("trials") or {}
    if trials.get("n"):
        parts.append(f"{w['trials']}: {trials['n']}")
    if ev.get("deflated_sharpe") is not None:
        parts.append(f"{w['dsr']}: {_ratio(ev['deflated_sharpe'], card.lang)}")
    if ev.get("pbo") is not None:
        parts.append(f"{w['pbo']}: {_ratio(ev['pbo'], card.lang)}")
    if ev.get("lookahead_audit") not in (None, "not_run"):
        audit = ev["lookahead_audit"]
        if card.lang == "vi":
            audit = {"pass": "đạt", "fail": "không đạt"}.get(audit, audit)
        parts.append(f"{w['audit']}: {audit}")
    if parts:
        lines += ["", " · ".join(parts)]
    if card.limits:
        lines += ["", f"{w['limits']}:"] + [f"  - {x}" for x in card.limits]
    problems = verify_card(card)
    lines += ["", f"result_sha256 {card.result_sha256[:16]}  card_sha256 {card.card_sha256[:16]}"]
    lines.append("hashes OK" if not problems else "HASH PROBLEM: " + "; ".join(problems))
    command = card.provenance.get("command")
    if command:
        lines.append(f"{w['reproduce']}: {command}")
    lines.append(w["disclaimer"])
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- reproduce


class _Quiet(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # noqa: ANN401
        raise CardError(f"command in provenance: {message}")

    def exit(self, status: int = 0, message: str | None = None) -> Any:  # noqa: ANN401
        raise CardError("command in provenance: unsupported option")


def _parsers() -> dict[str, _Quiet]:
    out: dict[str, _Quiet] = {}
    common = [("--lang", str), ("--seed", int), ("--days", int), ("--market", str),
              ("--max-trials", int)]  # fmt: skip

    def make(
        name: str, positional: list[str], extra: list[tuple[str, Any]], flags: list[str]
    ) -> None:
        p = _Quiet(prog=name, add_help=False)
        for pos in positional:
            p.add_argument(pos)
        for opt, kind in extra:
            p.add_argument(opt, type=kind)
        for flag in flags:
            p.add_argument(flag, action="store_true")
        out[name] = p

    make(
        "ask", ["question"], [*common, ("--csv", str), ("--pack", str), ("--root", str)], ["--llm"]
    )
    make("recipes run", ["id"], [*common, ("--pack", str)], [])
    make("quickstart", [], [("--lang", str), ("--out", str)], ["--open"])
    make("lab backtest", ["config"], [("--card", str), ("--lang", str)], [])
    make("fund run", ["spec"], [("--seed", int), ("--card", str), ("--lang", str)], [])
    make("fund demo", [], [("--seed", int), ("--card", str), ("--lang", str)], [])
    return out


def _split_command(command: str) -> tuple[str, argparse.Namespace]:
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise CardError(f"command in provenance: {exc}") from None
    if len(tokens) < 2 or tokens[0] != "vietquant":
        raise CardError("command in provenance must start with `vietquant`")
    parsers = _parsers()
    for name in sorted(parsers, key=lambda n: -len(n.split())):
        words = name.split()
        if tokens[1 : 1 + len(words)] == words:
            return name, parsers[name].parse_args(tokens[1 + len(words) :])
    raise CardError(
        f"command {' '.join(tokens[:3])!r} cannot be reproduced; only "
        f"{', '.join('vietquant ' + c for c in REPRODUCIBLE)} are rerun"
    )


def _rerun(name: str, args: argparse.Namespace, workdir: Path, roots: list[Path]) -> ResearchCard:
    if name == "ask":
        from vietquant.ask import ask

        csv_roots = [*roots, *([Path(args.root)] if args.root else []), Path.cwd()]
        return ask(
            args.question, lang=args.lang, seed=args.seed, days=args.days, market=args.market,
            csv=args.csv, pack=args.pack, max_trials=args.max_trials, roots=csv_roots, llm=args.llm,
        ).card  # fmt: skip
    if name in ("recipes run", "quickstart"):
        from vietquant.recipes import run_recipe

        recipe_id = args.id if name == "recipes run" else QUICKSTART_RECIPE
        lang = args.lang or ("vi" if name == "quickstart" else "en")
        data = {k: v for k, v in (("days", getattr(args, "days", None)),
                                  ("market", getattr(args, "market", None)),
                                  ("pack", getattr(args, "pack", None))) if v is not None}  # fmt: skip
        return run_recipe(
            recipe_id, lang=lang, seed=getattr(args, "seed", None) or 7, data=data or None,
            max_trials=getattr(args, "max_trials", None), roots=[*roots, Path.cwd()],
        ).card  # fmt: skip
    if name == "lab backtest":
        return lab_card(Path(args.config), lang=args.lang or "en")
    from vietquant.cli.fund import fund_card

    return fund_card(
        Path(args.spec) if name == "fund run" else None, seed=args.seed, lang=args.lang or "en"
    )


def reproduce_card(
    card: ResearchCard, *, roots: list[Path] | None = None, workdir: Path | None = None
) -> dict[str, Any]:
    """Rerun the command recorded in ``card.provenance`` and compare ``result_sha256``.

    Returns ``{"ok", "result_sha256", "expected", "command", "problems"}``.  A card that fails its
    own hash check is not rerun (``ok`` is False and ``problems`` says why).
    """
    expected = card.result_sha256
    problems = verify_card(card)
    command = str(card.provenance.get("command") or "")
    base = {"ok": False, "result_sha256": "", "expected": expected, "command": command,
            "problems": problems}  # fmt: skip
    if problems:
        return base
    if not command:
        raise CardError("the card records no provenance.command, so it cannot be reproduced")
    name, args = _split_command(command)
    with tempfile.TemporaryDirectory(prefix="vietquant-reproduce-") as tmp:
        rerun = _rerun(name, args, workdir or Path(tmp), list(roots or []))
    base["result_sha256"] = rerun.result_sha256
    base["ok"] = rerun.result_sha256 == expected
    if not base["ok"]:
        base["problems"] = ["the rerun gives a different result_sha256"]
    return base


# ------------------------------------------------------------------------- lab


QUICKSTART_RECIPE = "sma-20-50"


def lab_card_from_run(
    run: Any, config: Any, config_path: Path, *, lang: str = "en", meter: Any = None
) -> ResearchCard:
    """The ``backtest`` card of a finished ``lab backtest`` run."""
    from vietquant.card.adapters import card_from_lab_payload
    from vietquant.experiments.registry import fingerprint

    return card_from_lab_payload(
        run.payload, run.summary, config=config,
        command=f"vietquant lab backtest {shlex.quote(str(config_path))}"
        + (f" --lang {lang}" if lang != "en" else ""),
        data_fingerprint=fingerprint(run.data), lang=lang, meter=meter,
    )  # fmt: skip


def lab_card(config_path: Path, *, lang: str = "en") -> ResearchCard:
    """Run ``lab backtest CONFIG`` and return its ``backtest`` card."""
    from vietquant import lab
    from vietquant.card import Meter
    from vietquant.cli.lab import _read_config

    config = _read_config(config_path)
    with Meter() as meter:
        run = lab.run_backtest_config(config, base_dir=config_path.parent)
    return lab_card_from_run(run, config, config_path, lang=lang, meter=meter)


# ------------------------------------------------------------------------- commands


def add_card_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``card`` and its subcommands."""
    card = commands.add_parser(
        "card",
        help="show, verify, render or reproduce a Research Card",
        description="Research Cards carry their own hashes: verify checks them, reproduce reruns.",
    )
    actions = card.add_subparsers(dest="card_command", required=True)
    show = actions.add_parser("show", help="print a terminal summary of a card")
    show.add_argument("card", type=Path)
    verify = actions.add_parser("verify", help="re-hash cards; exit 1 when any was edited")
    verify.add_argument("cards", type=Path, nargs="+")
    render = actions.add_parser("render", help="write a card as md, html or json")
    render.add_argument("card", type=Path)
    render.add_argument("--format", choices=("md", "html", "json"), required=True)
    render.add_argument("--out", type=Path, required=True)
    repro = actions.add_parser("reproduce", help="rerun the card's command and compare hashes")
    repro.add_argument("card", type=Path)
    repro.add_argument("--root", type=Path, action="append", default=[],
                       help="directory CSV data may be read from")  # fmt: skip


def run_card_command(args: argparse.Namespace) -> int:
    """Dispatch a card subcommand; unusable input exits 2 as ``vietquant: error: ...``."""
    try:
        return _HANDLERS[args.card_command](args)
    except (CardError, OSError, ValueError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid card input")


def _show(args: argparse.Namespace) -> int:
    print(card_text(load_card(args.card)), end="")
    return 0


def _verify(args: argparse.Namespace) -> int:
    status = 0
    for path in args.cards:
        problems = verify_card(load_card(path))
        if problems:
            status = 1
            print(f"FAIL {path}: {'; '.join(problems)}")
        else:
            print(f"ok   {path}")
    return status


def _render(args: argparse.Namespace) -> int:
    card = load_card(args.card)
    text = {"md": to_markdown, "html": to_html}.get(args.format, lambda c: c.to_json())(card)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _reproduce(args: argparse.Namespace) -> int:
    card = load_card(args.card)
    result = reproduce_card(card, roots=list(args.root))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


_HANDLERS = {"show": _show, "verify": _verify, "render": _render, "reproduce": _reproduce}
