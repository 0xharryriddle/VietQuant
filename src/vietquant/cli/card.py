"""``vietquant card show|verify|check|render|reproduce``: read, check, convert and rerun cards.

``verify`` re-hashes cards and, for ``.md`` and ``.html``, compares the visible title, claim and
verdict with the sealed ones.  ``check`` prints the report of :func:`vietquant.card.badge.assess`:
integrity, replay support (parsed, not run), the structured claim check and the self-reported
lockbox, each on its own; it runs nothing.  ``reproduce`` is the only subcommand that runs a
command: it parses ``provenance.command`` with :func:`vietquant.card.command.parse_command`
(never a shell; only :data:`vietquant.card.command.REPLAYABLE`), reruns it in-process into a
temporary directory and compares ``result_sha256`` with the card's.  A seed recorded in the
command is passed on as written, ``--seed 0`` included; only a command without ``--seed`` uses
the command's own default.  Exit status: 0 same, 1 different or tampered, 2 unusable.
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
    check_display,
    format_metric,
    load_card,
    to_html,
    to_markdown,
    verify_card,
)
from vietquant.card.command import ReplayCommand, parse_command, replay_problem
from vietquant.card.render import _WORDS, _eligibility_suffix

__all__ = [
    "add_card_parser",
    "card_text",
    "lab_card",
    "lab_card_from_run",
    "reproduce_card",
    "run_card_command",
    "write_card",
]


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
    lines.append(f"{w['verdict']}: {w[card.verdict]}{_eligibility_suffix(card)}")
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
            audit = {"pass": "đạt", "fail": "không đạt", "inconclusive": "chưa đủ bằng chứng"}.get(
                audit, audit
            )
        if "lookahead_checked" in ev and "lookahead_candidates" in ev:
            audit = f"{audit} ({ev['lookahead_checked']}/{ev['lookahead_candidates']})"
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
        label = w["reproduce"] if replay_problem(command) is None else w["command"]
        lines.append(f"{label}: {command}")
    lines.append(w["disclaimer"])
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- reproduce


def _rerun(command: ReplayCommand, workdir: Path, roots: list[Path]) -> ResearchCard:
    name, opt = command.name, command.options
    if name == "ask":
        from vietquant.ask import ask

        csv_roots = [*roots, *([Path(opt["root"])] if opt["root"] else []), Path.cwd()]
        return ask(
            opt["question"], lang=opt["lang"], seed=opt["seed"], days=opt["days"],
            market=opt["market"], csv=opt["csv"], pack=opt["pack"], max_trials=opt["max_trials"],
            roots=csv_roots, llm=opt["llm"],
        ).card  # fmt: skip
    if name in ("recipes run", "quickstart"):
        from vietquant.recipes import run_recipe

        recipe_id = opt["id"] if name == "recipes run" else QUICKSTART_RECIPE
        lang = opt["lang"] or ("vi" if name == "quickstart" else "en")
        data = {k: opt[k] for k in ("days", "market", "pack") if opt.get(k) is not None}
        # A recorded seed is replayed as written, 0 included; without one the recipe default holds.
        seeded = {} if opt.get("seed") is None else {"seed": opt["seed"]}
        return run_recipe(
            recipe_id, lang=lang, data=data or None, max_trials=opt.get("max_trials"),
            roots=[*roots, Path.cwd()], **seeded,
        ).card  # fmt: skip
    if name == "lab backtest":
        return lab_card(Path(opt["config"]), lang=opt["lang"] or "en")
    from vietquant.cli.fund import fund_card

    spec = Path(opt["spec"]) if name == "fund run" else None
    return fund_card(spec, seed=opt["seed"], lang=opt["lang"] or "en")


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
    parsed = parse_command(command)
    with tempfile.TemporaryDirectory(prefix="vietquant-reproduce-") as tmp:
        rerun = _rerun(parsed, workdir or Path(tmp), list(roots or []))
    base["result_sha256"] = rerun.result_sha256
    base["ok"] = rerun.result_sha256 == expected
    if not base["ok"]:
        base["problems"] = ["the rerun gives a different result_sha256"]
        made, now = (c.provenance.get("code_version") for c in (card, rerun))
        if made != now:
            base["problems"].append(
                f"the card was made by VietQuant {made}, this is {now}: a later version may "
                "compute or word a result differently, so compare with the version of the card"
            )
    return base


# ------------------------------------------------------------------------- lab


QUICKSTART_RECIPE = "sma-20-50"


def lab_card_from_run(
    run: Any, config: Any, config_path: Path, *, lang: str = "en", meter: Any = None
) -> ResearchCard:
    """The ``backtest`` card of a finished ``lab backtest`` run; ``provenance.data.inputs``
    digests the files the config reads besides its bars, resolved against the config's folder
    as the run resolves them."""
    from vietquant.card.adapters import card_from_lab_payload
    from vietquant.experiments.registry import fingerprint
    from vietquant.research.optimize import _spec_inputs

    return card_from_lab_payload(
        run.payload, run.summary, config=config,
        command=f"vietquant lab backtest {shlex.quote(str(config_path))}"
        + (f" --lang {lang}" if lang != "en" else ""),
        data_fingerprint=fingerprint(run.data),
        inputs=_spec_inputs(config, config_path.parent), lang=lang, meter=meter,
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
        help="show, verify, check, render or reproduce a Research Card",
        description=(
            "Research Cards carry their own hashes: verify checks them, check reports what else "
            "was checked without running anything, reproduce reruns the recorded command."
        ),
    )
    actions = card.add_subparsers(dest="card_command", required=True)
    show = actions.add_parser("show", help="print a terminal summary of a card")
    show.add_argument("card", type=Path)
    verify = actions.add_parser("verify", help="re-hash cards; exit 1 when any was edited")
    verify.add_argument("cards", type=Path, nargs="+")
    check = actions.add_parser(
        "check",
        help="report integrity, replay support, the claim check and the lockbox; runs nothing",
        description=(
            "Each check on its own: the hashes, the visible text of .md and .html files, whether "
            "the recorded command can be replayed (parsed, never run), whether the claim agrees "
            "with the card's figures where it uses a phrasing VietQuant writes (the rest of the "
            "wording is not checked) and the lockbox state the card reports. Exit 1 when a card "
            "is unsealed, tampered or contradicts itself."
        ),
    )
    check.add_argument("cards", type=Path, nargs="+")
    check.add_argument("--json", action="store_true", help="print the reports as JSON")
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


_DISPLAY_NOTE = {
    "matches": "the visible text is this version's rendering of the sealed card",
    "partly_checked": "the visible title, claim and verdict are the sealed ones; other visible text is not checked",
    "unchecked": "the visible text is not checked; only the embedded JSON is sealed",
}


def _verify(args: argparse.Namespace) -> int:
    status = 0
    for path in args.cards:
        card = load_card(path)
        display = check_display(path, card)
        problems = [*verify_card(card), *display.problems]
        if problems:
            status = 1
            print(f"FAIL {path}: {'; '.join(problems)}")
        elif display.status == "not_applicable":
            print(f"ok   {path}")
        else:
            print(f"ok   {path} ({_DISPLAY_NOTE[display.status]})")
    return status


def _check_text(path: Path, report: Any, display: Any) -> str:
    lines = [str(path)]
    integrity = report.integrity
    if report.integrity_problems:
        integrity += ": " + "; ".join(report.integrity_problems)
    lines.append(f"  integrity: {integrity}")
    if display.status != "not_applicable":
        note = "; ".join(display.problems) or _DISPLAY_NOTE[display.status]
        lines.append(f"  display:   {display.status}: {note}")
    if report.replay_supported:
        needs = f"; a rerun reads {', '.join(report.replay_inputs)}" if report.replay_inputs else ""
        lines.append(f"  replay:    supported (the command was parsed, not run{needs})")
    else:
        lines.append(f"  replay:    not supported: {report.replay_problem}")
    claim = report.claim
    if claim.contradictions:
        lines.append(f"  claim:     contradicted: {'; '.join(claim.contradictions)}")
    elif claim.checked:
        lines.append(
            f"  claim:     partly checked: {len(claim.checked)} phrasing(s) agree with the card; the rest of the wording is not checked"
        )
    else:
        lines.append(
            "  claim:     unchecked: no phrasing VietQuant checks was found; the wording is not verified"
        )
    if report.evidence_contradictions:
        lines.append(f"  evidence:  contradicted: {'; '.join(report.evidence_contradictions)}")
    else:
        lines.append(
            "  evidence:  no contradiction in the recorded budget, eligibility, audit coverage or verdict"
        )
    lines.append(f"  lockbox:   {report.lockbox} (reported by the card itself)")
    names = {"verified": "checked", "reproduced": "reproduced", "lockbox": "lockbox"}
    for level, badge in report.badges.items():
        if badge.earned:
            outcome = "earned"
        elif level == "reproduced" and len(badge.reasons) == 1:
            outcome = "not earned (reproductions are recorded in a registry: vietquant registry reproduce)"
        else:
            outcome = "not earned: " + ", ".join(r.split(":")[0] for r in badge.reasons)
        lines.append(f"  badge {names[level]}: {outcome}")
    return "\n".join(lines) + "\n"


def _check(args: argparse.Namespace) -> int:
    from vietquant.card.badge import assess

    status, rows = 0, []
    for path in args.cards:
        card = load_card(path)
        report, display = assess(card), check_display(path, card)
        if report.integrity != "sealed" or display.status == "contradicted" or report.contradicted:
            status = 1
        rows.append((path, report, display))
    if args.json:
        out = [
            {"path": str(path), "display": {"status": display.status, "problems": list(display.problems)},
             **report.to_dict()}
            for path, report, display in rows
        ]  # fmt: skip
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print("\n".join(_check_text(*row) for row in rows), end="")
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


_HANDLERS = {
    "show": _show,
    "verify": _verify,
    "check": _check,
    "render": _render,
    "reproduce": _reproduce,
}
