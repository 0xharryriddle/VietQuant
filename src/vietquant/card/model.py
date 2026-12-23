"""The Research Card: one self-checking record for every research result VietQuant produces.

A card answers one question with one sentence (``claim``) and carries what a reader needs to
trust or reject it: the hypothesis stated before the run, the verdict, headline metrics with
context, the evidence (trials counted, deflated Sharpe, PBO, look-ahead audit, diagnostics,
lockbox state), its limits, its provenance (data fingerprint, config hash, code version, seed,
command) and what it cost (wall and CPU time, trials, language-model tokens).

Two hashes make it checkable.  ``result_sha256`` covers everything that must reproduce exactly
(question, hypothesis, claim, verdict, metrics, evidence, provenance minus the code version) and
``card_sha256`` covers the whole card except ``cost`` (wall time varies between machines) and the
hash fields themselves.  :func:`verify_card` recomputes both; ``vietquant card reproduce`` reruns
the recorded command and compares ``result_sha256``.

Honest limits: matching self-hashes do not authenticate a card; an edit can be resealed.
Only a rerun can demonstrate replay, and neither proves the method is right.  In a
``.md`` or ``.html`` file the hashes cover the embedded JSON, not the visible text:
:func:`check_display` compares the two.  The verdict vocabulary is fixed (:data:`VERDICTS`) and
``descriptive`` is used whenever no hypothesis was tested.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

__all__ = [
    "DISPLAY_STATES",
    "KINDS",
    "SCHEMA",
    "VERDICTS",
    "CardError",
    "Cost",
    "DisplayCheck",
    "Metric",
    "ResearchCard",
    "check_display",
    "load_card",
    "verify_card",
]

SCHEMA = "vietquant.card/1"
VERDICTS = ("supported", "not_supported", "inconclusive", "descriptive", "refused")
KINDS = (
    "ask",
    "backtest",
    "study",
    "search",
    "factor",
    "portfolio",
    "event_study",
    "fund",
    "video",
    "training",
    "bench",
    "recipe",
    "feed",
)
METRIC_UNITS = ("pct", "pp", "number", "int", "ratio", "bps", "vnd", "usd", "days", "years", "text")
LANGS = ("vi", "en")
_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


class CardError(ValueError):
    """A card is malformed, fails its hash check, or cannot be reproduced."""


@dataclass(frozen=True)
class Metric:
    """One figure.  ``pct`` values are fractions (0.0123 is 1.23%)."""

    key: str
    label: str
    value: float | int | str | None
    unit: str = "number"
    decimals: int = 2
    context: str = ""  # comparison, period or sign that gives the figure meaning
    headline: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "value": self.value,
            "unit": self.unit,
            "decimals": self.decimals,
            "context": self.context,
            "headline": self.headline,
        }


@dataclass(frozen=True)
class Cost:
    """What the result cost to produce on the machine that made it."""

    wall_s: float = 0.0
    cpu_s: float = 0.0
    trials: int = 0
    llm_calls: int = 0
    llm_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_s": round(float(self.wall_s), 3),
            "cpu_s": round(float(self.cpu_s), 3),
            "trials": self.trials,
            "llm_calls": self.llm_calls,
            "llm_tokens": self.llm_tokens,
        }


@dataclass(frozen=True)
class ResearchCard:
    kind: str
    title: str
    question: str
    claim: str
    verdict: str
    lang: str = "en"
    hypothesis: str = ""
    metrics: tuple[Metric, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)
    limits: tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)
    cost: Cost = field(default_factory=Cost)
    artifacts: tuple[Mapping[str, Any], ...] = ()
    sources: tuple[Mapping[str, Any], ...] = ()
    tags: tuple[str, ...] = ()
    result_sha256: str = ""
    card_sha256: str = ""

    # ------------------------------------------------------------------ hashing

    def _result_body(self) -> dict[str, Any]:
        prov = {k: v for k, v in self.provenance.items() if k not in ("code_version", "command")}
        return {
            "kind": self.kind,
            "question": self.question,
            "hypothesis": self.hypothesis,
            "claim": self.claim,
            "verdict": self.verdict,
            "metrics": [m.to_dict() for m in self.metrics],
            "evidence": _plain(self.evidence),
            "provenance": _plain(prov),
        }

    def _card_body(self) -> dict[str, Any]:
        body = self.to_dict()
        for key in ("cost", "result_sha256", "card_sha256", "id"):
            body.pop(key, None)
        return body

    def sealed(self) -> ResearchCard:
        """Copy with both hashes computed (what writers store)."""
        result = _sha(self._result_body())
        card = replace(self, result_sha256=result, card_sha256="")
        return replace(card, card_sha256=_sha(card._card_body()))

    @property
    def id(self) -> str:
        """Short stable id: kind plus the first 12 hex digits of the result hash."""
        digest = self.result_sha256 or _sha(self._result_body())
        return f"{self.kind}-{digest[:12]}"

    @property
    def headline(self) -> tuple[Metric, ...]:
        heads = tuple(m for m in self.metrics if m.headline)
        return heads[:4]

    # ------------------------------------------------------------------ io

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "lang": self.lang,
            "question": self.question,
            "hypothesis": self.hypothesis,
            "claim": self.claim,
            "verdict": self.verdict,
            "metrics": [m.to_dict() for m in self.metrics],
            "evidence": _plain(self.evidence),
            "limits": list(self.limits),
            "provenance": _plain(self.provenance),
            "cost": self.cost.to_dict(),
            "artifacts": [_plain(a) for a in self.artifacts],
            "sources": [_plain(s) for s in self.sources],
            "tags": list(self.tags),
            "result_sha256": self.result_sha256,
            "card_sha256": self.card_sha256,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, raw: Any) -> ResearchCard:
        return _parse(raw)

    def write(self, path: Path | str) -> Path:
        """Seal and write by suffix: ``.json``, ``.md`` or ``.html``."""
        from vietquant.card.render import to_html, to_markdown

        path = Path(path)
        card = self if self.card_sha256 else self.sealed()
        suffix = path.suffix.lower()
        if suffix == ".json":
            text = card.to_json()
        elif suffix == ".md":
            text = to_markdown(card)
        elif suffix in (".html", ".htm"):
            text = to_html(card)
        else:
            raise CardError(f"{path}: card files end in .json, .md or .html")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


def _sha(body: Any) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    """JSON-safe copy: tuples to lists, non-finite floats to None, floats to 12 significant
    digits so that results hash identically across platforms."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, int | str):
        return value
    if isinstance(value, float):
        return float(f"{value:.12g}") if math.isfinite(value) else None
    return str(value)


# ---------------------------------------------------------------------- parsing


def _text(raw: Mapping[str, Any], key: str, *, required: bool = False, limit: int = 4000) -> str:
    value = raw.get(key, "")
    if not isinstance(value, str):
        raise CardError(f"card.{key}: expected text")
    if required and not value.strip():
        raise CardError(f"card.{key}: required")
    if len(value) > limit:
        raise CardError(f"card.{key}: longer than {limit} characters")
    return value


def _metric(raw: Any, i: int) -> Metric:
    if not isinstance(raw, Mapping):
        raise CardError(f"card.metrics[{i}]: expected an object")
    unit = raw.get("unit", "number")
    if unit not in METRIC_UNITS:
        raise CardError(f"card.metrics[{i}].unit: one of {', '.join(METRIC_UNITS)}")
    value = raw.get("value")
    if isinstance(value, float) and not math.isfinite(value):
        raise CardError(f"card.metrics[{i}].value: NaN or infinity; use null")
    key = raw.get("key")
    if not isinstance(key, str) or not _ID.match(key):
        raise CardError(f"card.metrics[{i}].key: lower-case id")
    decimals = raw.get("decimals", 2)
    if isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 8:
        raise CardError(f"card.metrics[{i}].decimals: whole number from 0 to 8")
    return Metric(
        key=key,
        label=_text(raw, "label", required=True, limit=120),
        value=value,
        unit=unit,
        decimals=decimals,
        context=_text(raw, "context", limit=200),
        headline=bool(raw.get("headline", False)),
    )


def _parse(raw: Any) -> ResearchCard:
    if not isinstance(raw, Mapping):
        raise CardError("card: expected a JSON object")
    if raw.get("schema", SCHEMA) != SCHEMA:
        raise CardError(f"card.schema: only {SCHEMA} is supported")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise CardError(f"card.kind: one of {', '.join(KINDS)}")
    verdict = raw.get("verdict")
    if verdict not in VERDICTS:
        raise CardError(f"card.verdict: one of {', '.join(VERDICTS)}")
    lang = raw.get("lang", "en")
    if lang not in LANGS:
        raise CardError("card.lang: vi or en")
    metrics = raw.get("metrics", [])
    if not isinstance(metrics, list):
        raise CardError("card.metrics: expected a list")
    for key in ("evidence", "provenance"):
        if not isinstance(raw.get(key, {}), Mapping):
            raise CardError(f"card.{key}: expected an object")
    for key in ("limits", "tags", "artifacts", "sources"):
        if not isinstance(raw.get(key, []), list):
            raise CardError(f"card.{key}: expected a list")
    cost_raw = raw.get("cost", {})
    if not isinstance(cost_raw, Mapping):
        raise CardError("card.cost: expected an object")
    try:
        cost = Cost(
            wall_s=float(cost_raw.get("wall_s", 0.0)),
            cpu_s=float(cost_raw.get("cpu_s", 0.0)),
            trials=int(cost_raw.get("trials", 0)),
            llm_calls=int(cost_raw.get("llm_calls", 0)),
            llm_tokens=int(cost_raw.get("llm_tokens", 0)),
        )
    except (TypeError, ValueError):
        raise CardError("card.cost: numbers only") from None
    parsed = [_metric(m, i) for i, m in enumerate(metrics)]
    keys = [m.key for m in parsed]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise CardError(f"card.metrics: duplicate key(s) {', '.join(dupes)}")
    return ResearchCard(
        kind=kind,
        title=_text(raw, "title", required=True, limit=200),
        question=_text(raw, "question", required=True),
        claim=_text(raw, "claim", required=True, limit=600),
        verdict=verdict,
        lang=lang,
        hypothesis=_text(raw, "hypothesis"),
        metrics=tuple(parsed),
        evidence=dict(raw.get("evidence", {})),
        limits=tuple(str(x) for x in raw.get("limits", [])),
        provenance=dict(raw.get("provenance", {})),
        cost=cost,
        artifacts=tuple(dict(a) for a in raw.get("artifacts", [])),
        sources=tuple(dict(s) for s in raw.get("sources", [])),
        tags=tuple(str(x) for x in raw.get("tags", [])),
        result_sha256=_text(raw, "result_sha256", limit=64),
        card_sha256=_text(raw, "card_sha256", limit=64),
    )


_EMBEDDED = re.compile(
    r'<script type="application/vnd\.vietquant\.card\+json"[^>]*>(.*?)</script>'
    r"|<!-- vietquant-card\n(.*?)\n-->",
    re.DOTALL,
)


def load_card(path: Path | str) -> ResearchCard:
    """Read a card written as ``.json`` (Markdown and HTML embed the JSON; both are read too).

    Only the embedded JSON is read from ``.md`` and ``.html``: the visible text is ignored, and
    :func:`check_display` says whether it shows the sealed card."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() != ".json":
        match = _EMBEDDED.search(text)
        if match is None:
            raise CardError(f"{path}: no embedded card JSON found")
        text = (match.group(1) or match.group(2)).replace("<\\/", "</").replace("--\\>", "-->")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CardError(f"{path}: invalid JSON ({exc.msg})") from None
    return _parse(raw)


DISPLAY_STATES = ("not_applicable", "matches", "partly_checked", "unchecked", "contradicted")


@dataclass(frozen=True)
class DisplayCheck:
    """Whether the visible text of a rendered card shows the card its embedded JSON seals.

    ``status``: ``not_applicable`` (a ``.json`` file has no separate visible text), ``matches``
    (the file is exactly this version's rendering of the sealed card), ``partly_checked`` (the
    title, claim and verdict shown are the sealed ones; the rest of the visible text differs and
    is not checked, as on a registry page or a card rendered by another version),
    ``unchecked`` (the layout is not recognised, so nothing visible was compared) or
    ``contradicted`` (the title, claim, verdict or HTML page description shown differ from the
    sealed ones; ``problems`` says which)."""

    status: str
    problems: tuple[str, ...] = ()


def check_display(path: Path | str, card: ResearchCard | None = None) -> DisplayCheck:
    """Compare the visible text of ``path`` (``.md`` or ``.html``) with its sealed card.

    ``card`` is the card read from ``path`` when the caller already has it.  The hashes of a
    rendered card cover its embedded JSON only, so an edit of the visible text alone passes
    :func:`verify_card`; this check is how such an edit is found."""
    from html import unescape

    from vietquant.card.render import _WORDS, to_html, to_markdown

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return DisplayCheck("not_applicable")
    text = path.read_text(encoding="utf-8")
    card = card if card is not None else load_card(path)
    if text == (to_markdown(card) if suffix == ".md" else to_html(card)):
        return DisplayCheck("matches")
    visible = _EMBEDDED.sub("", text)
    by_word = {_WORDS[card.lang][v]: v for v in VERDICTS}
    shown: dict[str, str | None]
    if suffix == ".md":
        lines = [*visible.split("\n"), "", "", "", "", ""]
        head = f"{_WORDS[card.lang]['verdict']}: "
        word = lines[4][len(head) :].split(" · ")[0]
        claim_line = len(lines[2]) > 4 and lines[2].startswith("**") and lines[2].endswith("**")
        shown = {
            "title": lines[0][2:] if lines[0].startswith("# ") else None,
            "claim": lines[2][2:-2] if claim_line else None,
            "verdict": by_word.get(word, word) if lines[4].startswith(head) else None,
        }
    else:
        title = re.search(r"<h1>(.*?)</h1>", visible, re.DOTALL)
        claim = re.search(r'<p class="claim">(.*?)</p>', visible, re.DOTALL)
        verdict = re.search(r'<div class="verdict v-([a-z_]+)">.*?<b>(.*?)</b>', visible, re.DOTALL)
        shown_verdict = None
        if verdict is not None and verdict.group(1) != card.verdict:  # the colour class
            shown_verdict = verdict.group(1)
        elif verdict is not None:  # the word a reader sees
            word = unescape(verdict.group(2))
            shown_verdict = by_word.get(word, word)
        shown = {
            "title": None if title is None else unescape(title.group(1)),
            "claim": None if claim is None else unescape(claim.group(1)),
            "verdict": shown_verdict,
        }
    sealed = {"title": card.title, "claim": card.claim, "verdict": card.verdict}
    problems = [
        f"the visible {key} differs from the sealed {key}"
        for key, value in shown.items()
        if value is not None and value != sealed[key]
    ]
    flat = " ".join(card.claim.split())
    for found in re.findall(
        r'<meta (?:name="description"|property="og:description") content="([^"]*)"', visible
    ):
        text = unescape(found)  # the claim, or its start cut at a word and ended with "…"
        if text != flat and not (text.endswith("…") and flat.startswith(text[:-1])):
            problems.append("the page description differs from the sealed claim")
            break
    if problems:
        return DisplayCheck("contradicted", tuple(problems))
    if any(value is None for value in shown.values()):
        return DisplayCheck("unchecked")
    return DisplayCheck("partly_checked")


def verify_card(card: ResearchCard) -> list[str]:
    """Problems found re-hashing ``card`` (empty: untouched since it was sealed)."""
    problems = []
    if not card.result_sha256 or not card.card_sha256:
        return ["card is not sealed (missing hashes)"]
    if _sha(card._result_body()) != card.result_sha256:
        problems.append("result_sha256 does not match the question, claim, metrics or evidence")
    resealed = replace(card, card_sha256="")
    if _sha(resealed._card_body()) != card.card_sha256:
        problems.append("card_sha256 does not match the card")
    return problems


def metric_lookup(metrics: Sequence[Metric], key: str) -> Metric | None:
    return next((m for m in metrics if m.key == key), None)
