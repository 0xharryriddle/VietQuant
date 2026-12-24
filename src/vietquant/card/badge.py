"""Trust badges for Research Cards: rules as code, reasons for every failed rule, one report.

Three levels, each a conjunction of named rules.  The rules belong to a versioned *badge policy*:
:data:`POLICY` (``vietquant.badges/2``) is current and :data:`LEGACY_POLICY`
(``vietquant.badges/1``) is kept unchanged so that registry indexes written under it still read
and verify.  ``docs/badges.md`` embeds the rule tables generated from the code
(:func:`rules_markdown`) and a test keeps them equal, so the documentation cannot drift.

Under the current policy:

* ``verified`` (shown as *checked*): the card is sealed and both hashes verify; a card that tests
  a strategy counts its trials and carries a deflated Sharpe, a PBO and a passed look-ahead audit;
  it states its limits and contains no advisory wording; its recorded command parses as one that
  ``vietquant card reproduce`` reruns (:mod:`vietquant.card.command`, parsed and never run);
  where its claim uses a phrasing VietQuant writes, the claim agrees with its own figures and
  verdict; and its evidence does not contradict itself (:mod:`vietquant.card.claims`).
* ``reproduced``: at least one *independent* reproduction with a matching result hash is on
  record (:func:`independent_reproductions`).
* ``lockbox``: the sealed card reports that its one-shot lockbox was opened on a frozen
  configuration.  The report is the card's own; nothing re-checks it.

A card that contradicts itself (claim against figures or verdict, or evidence against itself)
earns no level at all: reproducing a contradiction exactly does not make it a result.

:func:`assess` keeps the parts apart instead of folding them into a level: integrity, replay
support (parsed, not run), independent reproductions on record, the structured claim check, the
fact that the rest of the claim's wording is unchecked, and the self-reported lockbox state.  Every
caller (``vietquant card check``, the registry, its site) reads these semantics from here.

A badge states what was checked mechanically.  It is not a statement that the claim is true, that
the method is right or that the result will hold on new data.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from html import escape
from typing import Any

from vietquant.card.claims import ClaimCheck, check_claim, check_evidence
from vietquant.card.command import parse_command, replay_problem
from vietquant.card.model import CardError, ResearchCard, verify_card

__all__ = [
    "LEGACY_POLICY",
    "LEGACY_RULES",
    "LEVELS",
    "POLICIES",
    "POLICY",
    "RULES",
    "Assessment",
    "Badge",
    "Rule",
    "assess",
    "badge_svg",
    "evaluate",
    "independent_reproductions",
    "is_strategy_card",
    "rules_for",
    "rules_markdown",
]

LEVELS = ("verified", "reproduced", "lockbox")
STRATEGY_KINDS = ("backtest", "study", "search")
POLICY = "vietquant.badges/2"
LEGACY_POLICY = "vietquant.badges/1"
POLICIES = (LEGACY_POLICY, POLICY)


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
    if not isinstance(trials, Mapping) or isinstance(n, bool) or not isinstance(n, int) or n < 1:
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


def _legacy_command(card: ResearchCard, ctx: Context) -> str | None:
    command = card.provenance.get("command")
    if not isinstance(command, str) or "vietquant" not in command:
        return "provenance.command (the exact vietquant command that reruns the card) is missing"
    return None


def _replay_command(card: ResearchCard, ctx: Context) -> str | None:
    return replay_problem(card.provenance.get("command"))


def _claim_consistent(card: ResearchCard, ctx: Context) -> str | None:
    contradictions = check_claim(card).contradictions
    return "; ".join(contradictions) if contradictions else None


def _evidence_consistent(card: ResearchCard, ctx: Context) -> str | None:
    contradictions = check_evidence(card)
    return "; ".join(contradictions) if contradictions else None


def _consistent(card: ResearchCard, ctx: Context) -> str | None:
    contradictions = (*check_claim(card).contradictions, *check_evidence(card))
    if not contradictions:
        return None
    return "the card contradicts itself, so it earns no badge: " + "; ".join(contradictions)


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


_SEALED_TEXT = "The card is sealed and both of its hashes verify."
_SEALED_VI = "Thẻ đã niêm phong và cả hai mã băm đều khớp."
_SEALED = Rule("sealed", "verified", _SEALED_TEXT, _sealed, text_vi=_SEALED_VI)
_TRIALS = Rule(
    "trials",
    "verified",
    "A card that tests a strategy counts its trials: `evidence.trials.n` is at least 1.",
    _trials,
    text_vi="Thẻ kiểm định một chiến lược phải đếm số lần thử: `evidence.trials.n` từ 1 trở lên.",
)
_DSR_PBO = Rule(
    "dsr_pbo",
    "verified",
    "A card that tests a strategy carries `deflated_sharpe` and `pbo`, "
    "both probabilities in [0, 1].",
    _dsr_pbo,
    text_vi=(
        "Thẻ kiểm định một chiến lược phải có `deflated_sharpe` và `pbo`, "
        "đều là xác suất trong [0, 1]."
    ),
)
_LOOKAHEAD = Rule(
    "lookahead",
    "verified",
    "A card that tests a strategy has `lookahead_audit` equal to `pass`.",
    _lookahead,
    text_vi="Thẻ kiểm định một chiến lược phải có `lookahead_audit` bằng `pass`.",
)
_LIMITS = Rule(
    "limits",
    "verified",
    "`limits` has at least one non-empty statement.",
    _limits,
    text_vi="`limits` có ít nhất một phát biểu không rỗng.",
)
_NO_ADVICE = Rule(
    "no_advice",
    "verified",
    "Title, claim and limits contain no advisory or promise wording.",
    _advice,
    text_vi="Tiêu đề, phát biểu chính và giới hạn không chứa lời khuyên hay lời hứa lợi nhuận.",
)
_SEALED_REPRO = Rule("sealed_repro", "reproduced", _SEALED_TEXT, _sealed, text_vi=_SEALED_VI)
_CONSISTENT_TEXT = (
    "The card does not contradict itself (the `claim_consistent` and `evidence_consistent` "
    "checks). A self-contradicting card earns no badge at any level, whatever else it passes, "
    "including a matching rerun or an opened lockbox."
)
_CONSISTENT_VI = (
    "Thẻ không tự mâu thuẫn (theo các kiểm tra `claim_consistent` và `evidence_consistent`). Thẻ "
    "tự mâu thuẫn không nhận huy hiệu nào ở mọi cấp, dù đạt các điều kiện khác, kể cả khi lần "
    "chạy lại khớp hoặc lockbox đã mở."
)
_REPRODUCTIONS = Rule(
    "reproductions",
    "reproduced",
    "At least one independent reproduction is recorded whose result hash equals the card's "
    "`result_sha256`; the reproducer is named and differs from the person who added the card.",
    _reproduced,
    text_vi=(
        "Có ít nhất một lần tái lập độc lập với mã băm kết quả trùng `result_sha256` của thẻ; "
        "người tái lập có tên và khác người thêm thẻ."
    ),
)

RULES: tuple[Rule, ...] = (
    _SEALED,
    _TRIALS,
    _DSR_PBO,
    _LOOKAHEAD,
    _LIMITS,
    _NO_ADVICE,
    Rule(
        "replay_command",
        "verified",
        "`provenance.command` parses as one of the commands `vietquant card reproduce` reruns. "
        "It is parsed, never run: this says the card can be rerun here, not that a rerun matched.",
        _replay_command,
        text_vi=(
            "`provenance.command` phân tích được thành một lệnh mà `vietquant card reproduce` "
            "chạy lại. Lệnh chỉ được phân tích, không được chạy: điều này nói thẻ chạy lại được ở "
            "đây, không nói lần chạy lại đã khớp."
        ),
    ),
    Rule(
        "claim_consistent",
        "verified",
        "Where the claim uses a phrasing VietQuant writes (a metric's label and figure, a figure "
        "against a bar, the verdict phrase), it agrees with the card's metrics and verdict. The "
        "rest of the claim's wording is not checked.",
        _claim_consistent,
        text_vi=(
            "Ở chỗ phát biểu chính dùng mẫu câu VietQuant viết (nhãn và số của một chỉ số, một số "
            "so với ngưỡng, cụm từ kết luận), nó khớp với các chỉ số và kết luận của thẻ. Phần câu "
            "chữ còn lại không được kiểm tra."
        ),
    ),
    Rule(
        "evidence_consistent",
        "verified",
        "The evidence does not contradict itself: a whole-number `evidence.trials.n` is not above "
        "a whole-number `evidence.trials.budget`, and a `supported` verdict does not come with "
        "`evidence.eligibility` equal to `blocked`. Reported look-ahead counts must agree with "
        "the scope and a pass needs a nonempty check. Missing coverage is not inferred.",
        _evidence_consistent,
        text_vi=(
            "Bằng chứng không tự mâu thuẫn: `evidence.trials.n` (số nguyên) không vượt "
            "`evidence.trials.budget` (số nguyên), và kết luận `supported` không đi cùng "
            "`evidence.eligibility` bằng `blocked`. Số thời điểm đã kiểm phải khớp với phạm vi; "
            "nếu không kiểm thời điểm nào thì không thể đạt. Không suy đoán độ phủ bị thiếu."
        ),
    ),
    _SEALED_REPRO,
    Rule("consistent_repro", "reproduced", _CONSISTENT_TEXT, _consistent, text_vi=_CONSISTENT_VI),
    _REPRODUCTIONS,
    Rule(
        "sealed_lockbox",
        "lockbox",
        "Both hashes verify against this card, including its self-reported lockbox state.",
        _sealed,
        text_vi="Cả hai mã băm khớp với thẻ, bao gồm trạng thái lockbox do thẻ tự báo.",
    ),
    Rule("consistent_lockbox", "lockbox", _CONSISTENT_TEXT, _consistent, text_vi=_CONSISTENT_VI),
    Rule(
        "lockbox_opened",
        "lockbox",
        "`evidence.lockbox` is `opened` and `provenance.config_hash` is set. This is the card's "
        "own report: the lockbox is one-shot in `vietquant.research.study`, but nothing here "
        "re-checks that it was opened once on a frozen configuration.",
        _lockbox,
        text_vi=(
            "`evidence.lockbox` là `opened` và `provenance.config_hash` có giá trị. Đây là thẻ tự "
            "báo: lockbox chỉ mở được một lần trong `vietquant.research.study`, nhưng không có gì "
            "ở đây kiểm lại rằng nó được mở một lần trên cấu hình đã đóng băng."
        ),
    ),
)

# vietquant.badges/1: the same checks as before /2, so the badges of registry indexes written
# under it still verify.  The texts say what those checks did, which was less than they claimed.
LEGACY_RULES: tuple[Rule, ...] = (
    _SEALED,
    _TRIALS,
    _DSR_PBO,
    _LOOKAHEAD,
    _LIMITS,
    _NO_ADVICE,
    Rule(
        "command",
        "verified",
        "`provenance.command` is text that contains `vietquant`. It was neither parsed nor run, "
        "so a command `vietquant card reproduce` cannot rerun passed too.",
        _legacy_command,
        text_vi=(
            "`provenance.command` là chuỗi có chứa `vietquant`. Lệnh không được phân tích hay "
            "chạy, nên cả lệnh mà `vietquant card reproduce` không chạy lại được cũng đạt."
        ),
    ),
    _SEALED_REPRO,
    _REPRODUCTIONS,
    Rule(
        "lockbox_opened",
        "lockbox",
        "`evidence.lockbox` is `opened` and `provenance.config_hash` is set, as the card itself "
        "reports. The card's hashes were not required, so an unsealed card could earn it.",
        _lockbox,
        text_vi=(
            "`evidence.lockbox` là `opened` và `provenance.config_hash` có giá trị, theo thẻ tự "
            "báo. Mã băm của thẻ không bị yêu cầu, nên cả thẻ chưa niêm phong cũng đạt."
        ),
    ),
)

_LEVEL_TEXT = {
    POLICY: {
        "verified": "Shown as *checked*. Mechanical checks of the card: its hashes, its trial "
        "accounting and honesty fields, a recorded command that `vietquant card reproduce` can "
        "rerun (parsed, not run), no contradiction between the claim and the card's own figures "
        "where the claim uses a phrasing VietQuant writes, and no contradiction inside its "
        "evidence. The rest of the claim's wording is not checked, and the level does not mean "
        "anyone reran the card.",
        "reproduced": "Someone other than the author reran the card and got the same result hash, "
        "and the card does not contradict itself.",
        "lockbox": "The sealed card, which does not contradict itself, reports that its held-out "
        "lockbox was opened once, on a configuration frozen beforehand. The report is the card's "
        "own and is not re-checked.",
    },
    LEGACY_POLICY: {
        "verified": "Mechanical checks of the card's hashes and fields. The command was not "
        "parsed and the claim's wording was not compared with the card's figures.",
        "reproduced": "Someone other than the author reran the card and got the same result hash.",
        "lockbox": "The card reports that its lockbox was opened; nothing re-checked the report, "
        "not even the card's hashes.",
    },
}


def rules_for(policy: str = POLICY) -> tuple[Rule, ...]:
    """The rules of ``policy`` (one of :data:`POLICIES`)."""
    if policy == POLICY:
        return RULES
    if policy == LEGACY_POLICY:
        return LEGACY_RULES
    raise ValueError(f"badge policy: one of {', '.join(POLICIES)}")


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
    policy: str = POLICY,
) -> dict[str, Badge]:
    """Every level for ``card`` under ``policy``.  ``reproductions`` are the records on file for
    this card.  Pure: no command is run and nothing is read besides the arguments."""
    rules = rules_for(policy)
    ctx = Context(tuple(reproductions), added_by)
    out: dict[str, Badge] = {}
    for level in LEVELS:
        reasons = []
        for rule in rules:
            if rule.level != level:
                continue
            reason = rule.check(card, ctx)
            if reason:
                reasons.append(f"{rule.id}: {reason}")
        out[level] = Badge(level, not reasons, tuple(reasons))
    return out


@dataclass(frozen=True)
class Assessment:
    """Every check on one card, kept apart (see :func:`assess`).

    ``integrity`` is ``sealed`` (both hashes verify), ``unsealed`` (no hashes) or ``tampered``.
    ``replay_supported`` says the recorded command parses as one ``vietquant card reproduce``
    reruns; it was not run, and ``replay_inputs`` lists the local files a rerun would read.
    ``reproductions`` counts the independent matching reproductions on record.  ``claim`` is the
    structured claim check; the rest of the claim's wording is never checked.
    ``evidence_contradictions`` lists the fields of ``evidence`` that contradict each other or the
    verdict.  ``lockbox`` is the card's own ``evidence.lockbox`` (``not_used`` when absent):
    self-reported.  ``badges`` are the levels under :data:`POLICY`; a card with any contradiction
    earns none."""

    integrity: str
    integrity_problems: tuple[str, ...]
    replay_supported: bool
    replay_problem: str
    replay_inputs: tuple[str, ...]
    reproductions: int
    claim: ClaimCheck
    evidence_contradictions: tuple[str, ...]
    lockbox: str
    badges: Mapping[str, Badge]

    @property
    def contradicted(self) -> bool:
        """True when the claim or the evidence contradicts the card itself."""
        return bool(self.claim.contradictions or self.evidence_contradictions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": POLICY,
            "integrity": self.integrity,
            "integrity_problems": list(self.integrity_problems),
            "replay_supported": self.replay_supported,
            "replay_problem": self.replay_problem,
            "replay_inputs": list(self.replay_inputs),
            "reproductions": self.reproductions,
            "claim": self.claim.to_dict(),
            "evidence": {"contradictions": list(self.evidence_contradictions)},
            "contradicted": self.contradicted,
            "prose_unchecked": True,
            "lockbox": {"state": self.lockbox, "self_reported": True},
            "badges": {level: badge.to_dict() for level, badge in self.badges.items()},
        }


def assess(
    card: ResearchCard,
    *,
    reproductions: Iterable[Mapping[str, Any]] = (),
    added_by: str = "",
) -> Assessment:
    """Integrity, replay support, reproductions, the claim check and the lockbox report of
    ``card``, each on its own, plus its badges under :data:`POLICY`.  Nothing is run: the command
    is parsed, the claim is matched against fixed phrasings, and ``reproductions`` are records."""
    records = tuple(reproductions)
    problems = tuple(verify_card(card))
    if not card.result_sha256 or not card.card_sha256:
        integrity = "unsealed"
    else:
        integrity = "tampered" if problems else "sealed"
    try:
        inputs, why = parse_command(card.provenance.get("command")).inputs, ""
    except CardError as exc:
        inputs, why = (), str(exc)
    state = card.evidence.get("lockbox")
    return Assessment(
        integrity=integrity,
        integrity_problems=problems,
        replay_supported=not why,
        replay_problem=why,
        replay_inputs=inputs,
        reproductions=len(independent_reproductions(card, records, added_by=added_by)),
        claim=check_claim(card),
        evidence_contradictions=check_evidence(card),
        lockbox="not_used" if state in (None, "") else str(state),
        badges=evaluate(card, reproductions=records, added_by=added_by),
    )


def rules_markdown(policy: str = POLICY) -> str:
    """The rule table of ``policy`` as Markdown; ``docs/badges.md`` embeds the current and the
    legacy table between marker comments."""
    lines = ["| Level | Rule | Requirement |", "|---|---|---|"]
    for rule in rules_for(policy):
        lines.append(f"| `{rule.level}` | `{rule.id}` | {rule.text} |")
    lines += ["", "What each level means:", ""]
    lines += [f"- `{level}`: {_LEVEL_TEXT[policy][level]}" for level in LEVELS]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- SVG

_LABELS = {
    "en": {
        "verified": ("checked", "not checked"),
        "reproduced": ("reproduced", "not reproduced"),
        "lockbox": ("lockbox opened, self-reported", "lockbox not opened"),
    },
    "vi": {
        "verified": ("đã kiểm tra", "chưa kiểm tra"),
        "reproduced": ("đã tái lập", "chưa tái lập"),
        "lockbox": ("tự báo đã mở lockbox", "chưa mở lockbox"),
    },
}
# docs/design.md tokens, fixed because a badge file is shown on pages we do not control.
_EARNED = ("#155aa7", "#ffffff")  # accent and accent-fg
_PLAIN = ("#fcfdfc", "#19201d")  # surface and text
_EDGE = "#878e8b"  # line-strong
_CHAR = 6.6  # average glyph width at 11 px, a deliberate overestimate
_FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Arial,sans-serif"


def badge_svg(level: str, *, earned: bool = True, lang: str = "en") -> str:
    """A small deterministic SVG.  The state is in the words ("checked" or "not checked") and
    in the fill versus outline, so colour is never the only cue."""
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
