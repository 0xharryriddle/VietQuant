"""Trust badges for Research Cards: rules as code, reasons for every failed rule.

Three levels, each a conjunction of named rules (:data:`RULES`).  ``docs/badges.md`` is
generated from the same table (:func:`rules_markdown`) and a test keeps them equal, so the
documentation cannot drift from the code.

* ``verified``: the card is sealed and both hashes verify, a card that tests a strategy counts
  its trials and carries a deflated Sharpe and a PBO and a passed look-ahead audit, it states
  its limits, contains no advisory wording and records the command that reproduces it.
* ``reproduced``: at least one *independent* reproduction with a matching result hash is on
  record (:func:`independent_reproductions`).
* ``lockbox``: the one-shot lockbox was opened on a frozen configuration.

A badge states what was checked mechanically.  It is not a statement that the method is right
or that the result will hold on new data.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from html import escape
from typing import Any

from vietquant.card.model import ResearchCard, verify_card

__all__ = [
    "LEVELS",
    "RULES",
    "Badge",
    "Rule",
    "badge_svg",
    "evaluate",
    "independent_reproductions",
    "rules_markdown",
    "is_strategy_card",
]

LEVELS = ("verified", "reproduced", "lockbox")
STRATEGY_KINDS = ("backtest", "study", "search")


def is_strategy_card(card: ResearchCard) -> bool:
    """True for cards that evaluate a trading rule: kinds ``backtest``, ``study``, ``search``,
    or any card whose evidence sets ``strategy`` to true."""
    return card.kind in STRATEGY_KINDS or bool(card.evidence.get("strategy"))


@dataclass(frozen=True)
class Context:
    """What a rule may look at besides the card: the reproductions on record."""

    reproductions: tuple[Mapping[str, Any], ...] = ()
    added_by: str = ""


Check = Callable[[ResearchCard, Context], str | None]


@dataclass(frozen=True)
class Rule:
    """One requirement.  ``check`` returns None when it passes, else the reason in English."""

    id: str
    level: str
    text: str  # what is required, as documented
    check: Check
    text_vi: str = ""  # the same requirement in Vietnamese, shown on Vietnamese pages


def _probability(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _sealed(card: ResearchCard, ctx: Context) -> str | None:
    problems = verify_card(card)
    return "; ".join(problems) if problems else None


def _trials(card: ResearchCard, ctx: Context) -> str | None:
    if not is_strategy_card(card):
        return None
    trials = card.evidence.get("trials")
    n = trials.get("n") if isinstance(trials, Mapping) else None
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return "evidence.trials.n is missing or below 1: the trials were not counted"
    budget = trials.get("budget")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)):
        return "evidence.trials.budget must be a whole number or null"
    return None


def _dsr_pbo(card: ResearchCard, ctx: Context) -> str | None:
    if not is_strategy_card(card):
        return None
    names = {"deflated_sharpe": "deflated Sharpe", "pbo": "PBO"}
    missing = [label for key, label in names.items() if not _probability(card.evidence.get(key))]
    if missing:
        return f"a strategy card needs {' and '.join(missing)} as probabilities in [0, 1]"
    return None


def _lookahead(card: ResearchCard, ctx: Context) -> str | None:
    if not is_strategy_card(card):
        return None
    state = card.evidence.get("lookahead_audit")
    if state != "pass":
        shown = "missing" if state is None else state
        return f"look-ahead audit is {shown}; a strategy card needs 'pass'"
    return None


def _limits(card: ResearchCard, ctx: Context) -> str | None:
    return None if any(x.strip() for x in card.limits) else "limits are empty"


def _advice(card: ResearchCard, ctx: Context) -> str | None:
    from vietquant.studio.textcheck import compliance_issues

    issues: list[str] = []
    for text in (card.title, card.claim, *card.limits):
        issues += compliance_issues(text, card.lang)
    return "advisory wording: " + "; ".join(sorted(set(issues))) if issues else None


def _command(card: ResearchCard, ctx: Context) -> str | None:
    command = card.provenance.get("command")
    if not isinstance(command, str) or "vietquant" not in command:
        return "provenance.command (the exact vietquant command that reruns the card) is missing"
    return None


def independent_reproductions(
    card: ResearchCard, reproductions: Iterable[Mapping[str, Any]], *, added_by: str = ""
) -> list[Mapping[str, Any]]:
    """Reproductions that count: the reproducer is named, differs from ``added_by``, and the
    recorded result hash is the card's own.  One per distinct reproducer."""
    out: dict[str, Mapping[str, Any]] = {}
    for rec in reproductions:
        by = str(rec.get("by", "")).strip()
        if (
            by
            and by != added_by
            and rec.get("match") is True
            and card.result_sha256
            and rec.get("got_result_sha256") == card.result_sha256
            and rec.get("expected_result_sha256") == card.result_sha256
        ):
            out.setdefault(by, rec)
    return [out[k] for k in sorted(out)]


def _reproduced(card: ResearchCard, ctx: Context) -> str | None:
    if independent_reproductions(card, ctx.reproductions, added_by=ctx.added_by):
        return None
    return (
        "no independent reproduction with a matching result hash is on record "
        "(the reproducer must differ from the person who added the card)"
    )


def _lockbox(card: ResearchCard, ctx: Context) -> str | None:
    state = card.evidence.get("lockbox")
    if state in (None, "not_used"):
        return "No lockbox was used for this card."
    if state != "opened":
        return f"lockbox is {state}; the badge needs 'opened' (once, on a frozen configuration)"
    if not str(card.provenance.get("config_hash", "")).strip():
        return "provenance.config_hash is missing: the opened configuration is not frozen"
    return None


def _needs_verified(card: ResearchCard, ctx: Context) -> str | None:
    return _sealed(card, ctx)


RULES: tuple[Rule, ...] = (
    Rule(
        "sealed",
        "verified",
        "The card is sealed and both of its hashes verify.",
        _sealed,
        text_vi="Thẻ đã niêm phong và cả hai mã băm đều khớp.",
    ),
    Rule(
        "trials",
        "verified",
        "A card that tests a strategy counts its trials: `evidence.trials.n` is at least 1.",
        _trials,
        text_vi=(
            "Thẻ kiểm định một chiến lược phải đếm số lần thử: `evidence.trials.n` từ 1 trở lên."
        ),
    ),
    Rule(
        "dsr_pbo",
        "verified",
        "A card that tests a strategy carries `deflated_sharpe` and `pbo`, "
        "both probabilities in [0, 1].",
        _dsr_pbo,
        text_vi=(
            "Thẻ kiểm định một chiến lược phải có `deflated_sharpe` và `pbo`, "
            "đều là xác suất trong [0, 1]."
        ),
    ),
    Rule(
        "lookahead",
        "verified",
        "A card that tests a strategy has `lookahead_audit` equal to `pass`.",
        _lookahead,
        text_vi="Thẻ kiểm định một chiến lược phải có `lookahead_audit` bằng `pass`.",
    ),
    Rule(
        "limits",
        "verified",
        "`limits` has at least one non-empty statement.",
        _limits,
        text_vi="`limits` có ít nhất một phát biểu không rỗng.",
    ),
    Rule(
        "no_advice",
        "verified",
        "Title, claim and limits contain no advisory or promise wording.",
        _advice,
        text_vi="Tiêu đề, phát biểu chính và giới hạn không chứa lời khuyên hay lời hứa lợi nhuận.",
    ),
    Rule(
        "command",
        "verified",
        "`provenance.command` records the exact `vietquant` command that reruns the card.",
        _command,
        text_vi="`provenance.command` ghi đúng lệnh `vietquant` chạy lại thẻ.",
    ),
    Rule(
        "sealed_repro",
        "reproduced",
        "The card is sealed and both of its hashes verify.",
        _needs_verified,
        text_vi="Thẻ đã niêm phong và cả hai mã băm đều khớp.",
    ),
    Rule(
        "reproductions",
        "reproduced",
        "At least one independent reproduction is recorded whose result hash equals the card's "
        "`result_sha256`; the reproducer is named and differs from the person who added the card.",
        _reproduced,
        text_vi=(
            "Có ít nhất một lần tái lập độc lập với mã băm kết quả trùng `result_sha256` của thẻ; "
            "người tái lập có tên và khác người thêm thẻ."
        ),
    ),
    Rule(
        "lockbox_opened",
        "lockbox",
        "`evidence.lockbox` is `opened` and `provenance.config_hash` is set. The lockbox is "
        "one-shot, so `opened` means it was opened once on a frozen configuration.",
        _lockbox,
        text_vi=(
            "`evidence.lockbox` là `opened` và `provenance.config_hash` có giá trị: "
            "lockbox chỉ mở một lần, trên cấu hình đã đóng băng."
        ),
    ),
)

_LEVEL_TEXT = {
    "verified": "A mechanical check of the card itself: integrity, accounting and honesty fields.",
    "reproduced": "Someone other than the author reran the card and got the same result hash.",
    "lockbox": "The held-out lockbox was opened once, on a configuration frozen beforehand.",
}


@dataclass(frozen=True)
class Badge:
    """The outcome for one level: earned, and the reason for each rule that failed."""

    level: str
    earned: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "earned": self.earned, "reasons": list(self.reasons)}


def evaluate(
    card: ResearchCard,
    *,
    reproductions: Iterable[Mapping[str, Any]] = (),
    added_by: str = "",
) -> dict[str, Badge]:
    """Every level for ``card``.  ``reproductions`` are the records on file for this card."""
    ctx = Context(tuple(reproductions), added_by)
    out: dict[str, Badge] = {}
    for level in LEVELS:
        reasons = []
        for rule in RULES:
            if rule.level != level:
                continue
            reason = rule.check(card, ctx)
            if reason:
                reasons.append(f"{rule.id}: {reason}")
        out[level] = Badge(level, not reasons, tuple(reasons))
    return out


def rules_markdown() -> str:
    """The rule table as Markdown; ``docs/badges.md`` embeds it between marker comments."""
    lines = ["| Level | Rule | Requirement |", "|---|---|---|"]
    for rule in RULES:
        lines.append(f"| `{rule.level}` | `{rule.id}` | {rule.text} |")
    lines += ["", "What each level means:", ""]
    lines += [f"- `{level}`: {_LEVEL_TEXT[level]}" for level in LEVELS]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- SVG

_LABELS = {
    "en": {
        "verified": ("verified", "not verified"),
        "reproduced": ("reproduced", "not reproduced"),
        "lockbox": ("lockbox opened", "lockbox not opened"),
    },
    "vi": {
        "verified": ("đã xác minh", "chưa xác minh"),
        "reproduced": ("đã tái lập", "chưa tái lập"),
        "lockbox": ("đã mở lockbox", "chưa mở lockbox"),
    },
}
# docs/design.md tokens, fixed because a badge file is shown on pages we do not control.
_EARNED = ("#155aa7", "#ffffff")  # accent and accent-fg
_PLAIN = ("#fcfdfc", "#19201d")  # surface and text
_EDGE = "#878e8b"  # line-strong
_CHAR = 6.6  # average glyph width at 11 px, a deliberate overestimate
_FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Arial,sans-serif"


def badge_svg(level: str, *, earned: bool = True, lang: str = "en") -> str:
    """A small deterministic SVG.  The state is in the words ("verified" or "not verified")
    and in the fill versus outline, so colour is never the only cue."""
    if level not in LEVELS:
        raise ValueError(f"badge level: one of {', '.join(LEVELS)}")
    if lang not in _LABELS:
        raise ValueError("badge lang: vi or en")
    right = _LABELS[lang][level][0 if earned else 1]
    left = "VietQuant"
    pad, mark_w = 8, (10 if earned else 0)
    lw = round(len(left) * _CHAR + 2 * pad)
    rw = round(len(right) * _CHAR + 2 * pad) + mark_w
    width, height = lw + rw, 22
    fill, ink = _EARNED if earned else _PLAIN
    label = f"{left}: {right}"
    mark = (
        f'<path d="M{lw + 6} 11.5l2.4 2.4L{lw + 12} 8.5" fill="none" stroke="{ink}" '
        'stroke-width="1.6"/>'
        if earned
        else ""
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">'
        f"<title>{escape(label)}</title>"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="4" '
        f'fill="{_PLAIN[0]}" stroke="{_EDGE}"/>'
        f'<rect x="{lw}" y="0.5" width="{rw - 0.5}" height="{height - 1}" rx="4" '
        f'fill="{fill}" stroke="{fill if earned else _EDGE}"/>'
        f'<g font-family="{_FONT}" font-size="11">'
        f'<text x="{pad}" y="15" fill="{_PLAIN[1]}">{escape(left)}</text>'
        f'<text x="{lw + pad + mark_w}" y="15" fill="{ink}">{escape(right)}</text></g>'
        f"{mark}</svg>\n"
    )
