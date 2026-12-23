"""Shared types of the evaluation suite: benchmarks, items, targets, scorers and samples.

Everything else in :mod:`vietquant.evals` is written against these types:

* :class:`BenchmarkSpec` describes one public benchmark: where its data lives (pinned to a
  revision), its licence, whether access is gated, which splits exist, how it is scored, which
  tier it belongs to, and scores reported elsewhere (always with their source and date).
* :class:`EvalItem` is one prompt with its :class:`Target`.  ``group`` clusters items that share
  an underlying problem (the turns of one conversation, two languages of one question); the
  bootstrap resamples groups, not items.
* :class:`Target` names a scorer and holds its reference.  Scorers are pure functions
  ``(target, response) -> Score`` registered in :data:`SCORERS`; a benchmark picks one per item.
* :func:`final_text` cuts a response down to what is graded: reasoning is removed
  (:func:`strip_reasoning`: ``<think>…</think>`` blocks, a leading block closed with no opening
  tag, and an unclosed ``<think>`` with everything after it) and the last ``Final answer:`` /
  ``Đáp án:`` line, ``<answer>`` span or ``\\boxed{}`` wins when present
  (:func:`~vietquant.training.verify.final_answer`, the reader of the training rewards).  A
  response without any of them is graded as a whole: the ``choice`` and ``label`` scorers then read
  the answer it states (:mod:`vietquant.evals.answers`), the ``numeric`` scorer the number it
  concludes with (:mod:`vietquant.evals.reply_numbers`).
* The ``answer`` scorer grades bank keys under the scorer policy named in ``target.meta``
  (``policy``, default ``answer/2``; see :mod:`vietquant.training.verify`), the same function
  Evalbench, ``vietquant training score`` and the training rewards use.
* The ``numeric`` scorer reads a percent and a fraction as the same quantity only when the unit
  is unknown: ``meta.unit`` ``percent`` or ``fraction`` fixes the key's unit and a slip by a
  factor of 100 scores 0; ``meta.percent`` ``stated`` accepts the conversion only when the
  response writes ``%``.

Scores are in [0, 1].  Label scorers also return the predicted label so that a report can add
macro-F1 and MCC over a whole benchmark.  Nothing here downloads, calls a model or writes files.
"""

from __future__ import annotations

import math
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from vietquant.evals.answers import read_answer
from vietquant.evals.reply_numbers import Number, read_number, read_numbers
from vietquant.plugins import PluginError, Registry, lazy
from vietquant.training.records import Answer, content_id
from vietquant.training.verify import (
    DEFAULT_POLICY,
    POLICIES,
    final_answer,
    negated_options,
    parse_number,
)
from vietquant.training.verify import check as _check_answer
from vietquant.training.verify import strip_reasoning as strip_reasoning

__all__ = [
    "DOMAINS",
    "FAMILIES",
    "SCORERS",
    "TIERS",
    "BenchmarkSpec",
    "EvalError",
    "EvalItem",
    "ReportedScore",
    "Score",
    "Source",
    "Target",
    "final_text",
    "item_id",
    "normalize_text",
    "register_scorer",
    "scorers",
    "scorer_for",
    "score",
    "strip_reasoning",
]

DOMAINS = ("quant", "finance", "business")
FAMILIES = ("numeric_qa", "knowledge", "nlp", "agentic", "long_context")
TIERS = ("core", "extended", "adapter")
SOURCE_KINDS = ("hf", "hf_rows", "github", "url")


class EvalError(ValueError):
    """Invalid benchmark, item, target or input file."""


# ---------------------------------------------------------------------- benchmark description


@dataclass(frozen=True)
class Source:
    """One downloadable piece of a benchmark.

    ``hf``: files of a Hugging Face dataset repository, fetched from
    ``https://huggingface.co/datasets/<repo>/resolve/<revision>/<path>``.
    ``hf_rows``: rows of a parquet-only dataset through the datasets-server JSON API
    (``config`` and ``split`` required, no ``paths``).
    ``github``: files of a GitHub repository at ``revision`` (a commit, never a branch).
    ``url``: one plain URL in ``paths[0]``.
    ``sha256`` maps a path to its expected digest; a fetched file that differs is rejected.
    """

    kind: str
    repo: str = ""
    revision: str = ""
    paths: tuple[str, ...] = ()
    config: str = ""
    split: str = ""
    sha256: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise EvalError(f"source kind must be one of {', '.join(SOURCE_KINDS)}")
        if self.kind in {"hf", "github", "hf_rows"} and not self.repo:
            raise EvalError(f"{self.kind} source needs repo")
        if self.kind in {"hf", "github"} and (not self.revision or not self.paths):
            raise EvalError(f"{self.kind} source {self.repo} needs a pinned revision and paths")
        if self.kind == "hf_rows" and not (self.config and self.split):
            raise EvalError(f"hf_rows source {self.repo} needs config and split")
        if self.kind == "url" and len(self.paths) != 1:
            raise EvalError("url source takes exactly one URL in paths")


@dataclass(frozen=True)
class ReportedScore:
    """A score published by someone else.  Shown for context, never mixed with own results."""

    model: str
    score: float  # in percent, as published
    source: str  # URL of the page, paper or leaderboard
    date: str  # ISO date the number was read or published
    note: str = ""


@dataclass(frozen=True)
class BenchmarkSpec:
    """A public benchmark and how VietQuant runs or imports it.

    ``tier``: ``core`` and ``extended`` run in process (static prompts, rule or judge scoring);
    ``adapter`` benchmarks need an outside environment (browsing, a CRM org, a simulator), so
    VietQuant exports their tasks and imports their results instead of running them.
    ``eval_split`` is what :func:`vietquant.evals.load_items` returns by default;
    ``train_splits`` are the splits that may feed training (after decontamination).
    ``gated``: the host asks for an accepted licence and a token (``HF_TOKEN``).
    ``commercial``: False when the licence forbids commercial use (NC licences).
    """

    id: str
    title: str
    domain: str
    family: str
    tier: str
    languages: tuple[str, ...]
    license: str
    paper: str
    year: int
    sources: tuple[Source, ...]
    eval_split: str
    metric: str
    description: str
    train_splits: tuple[str, ...] = ()
    gated: bool = False
    commercial: bool = True
    scorer: str = "answer"
    judge: bool = False
    reported: tuple[ReportedScore, ...] = ()
    homepage: str = ""
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", self.id):
            raise EvalError(f"benchmark id {self.id!r}: lower-case letters, digits, . _ -")
        if self.domain not in DOMAINS:
            raise EvalError(f"{self.id}: domain must be one of {', '.join(DOMAINS)}")
        if self.family not in FAMILIES:
            raise EvalError(f"{self.id}: family must be one of {', '.join(FAMILIES)}")
        if self.tier not in TIERS:
            raise EvalError(f"{self.id}: tier must be one of {', '.join(TIERS)}")
        if (
            self.tier != "adapter"
            and self.scorer not in _BUILTIN_SCORERS
            and self.scorer not in scorers.known()
        ):
            raise EvalError(f"{self.id}: unknown scorer {self.scorer!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "family": self.family,
            "tier": self.tier,
            "languages": list(self.languages),
            "license": self.license,
            "commercial": self.commercial,
            "gated": self.gated,
            "paper": self.paper,
            "year": self.year,
            "homepage": self.homepage,
            "eval_split": self.eval_split,
            "train_splits": list(self.train_splits),
            "metric": self.metric,
            "scorer": self.scorer,
            "judge": self.judge,
            "description": self.description,
            "tags": list(self.tags),
            "sources": [
                {
                    "kind": s.kind,
                    "repo": s.repo,
                    "revision": s.revision,
                    "paths": list(s.paths),
                    "config": s.config,
                    "split": s.split,
                }
                for s in self.sources
            ],
            "reported": [
                {
                    "model": r.model,
                    "score": r.score,
                    "source": r.source,
                    "date": r.date,
                    "note": r.note,
                }
                for r in self.reported
            ],
        }


# ---------------------------------------------------------------------- items and targets


@dataclass(frozen=True)
class Target:
    """What a response is graded against.

    ``scorer`` names an entry of :data:`SCORERS`; ``value`` is its reference (shape depends on
    the scorer, see each scorer's docstring); ``options`` lists the allowed labels or choices;
    ``rel``/``abs_tol`` are numeric tolerances; ``meta`` carries scorer settings such as
    ``{"percent": "either"}`` or a judge rubric.
    """

    scorer: str
    value: Any
    options: tuple[str, ...] = ()
    rel: float = 1e-2
    abs_tol: float = 1e-9
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scorer": self.scorer,
            "value": self.value,
            "options": list(self.options),
            "rel": self.rel,
            "abs_tol": self.abs_tol,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Target:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("scorer"), str):
            raise EvalError("target must be an object with a scorer name")
        return cls(
            scorer=raw["scorer"],
            value=raw.get("value"),
            options=tuple(raw.get("options", ())),
            rel=float(raw.get("rel", 1e-2)),
            abs_tol=float(raw.get("abs_tol", 1e-9)),
            meta=dict(raw.get("meta") or {}),
        )


@dataclass(frozen=True)
class EvalItem:
    """One prompt of one benchmark.  ``messages`` is the chat sent to the model."""

    id: str
    benchmark: str
    split: str
    messages: tuple[Mapping[str, str], ...]
    target: Target
    group: str
    lang: str = "en"
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self, *, with_target: bool = True) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": self.id,
            "benchmark": self.benchmark,
            "split": self.split,
            "lang": self.lang,
            "group": self.group,
            "messages": [dict(m) for m in self.messages],
        }
        if with_target:
            row["target"] = self.target.to_dict()
            row["meta"] = dict(self.meta)
        return row

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalItem:
        try:
            return cls(
                id=str(raw["id"]),
                benchmark=str(raw["benchmark"]),
                split=str(raw["split"]),
                messages=tuple(dict(m) for m in raw["messages"]),
                target=Target.from_dict(raw["target"]),
                group=str(raw.get("group") or raw["id"]),
                lang=str(raw.get("lang", "en")),
                meta=dict(raw.get("meta") or {}),
            )
        except (KeyError, TypeError) as exc:
            raise EvalError(f"item is missing a field ({exc})") from None


def item_id(benchmark: str, *parts: Any) -> str:
    """Stable content id of an item: ``<benchmark>-<12 hex>`` over its defining parts."""
    return content_id(benchmark, *parts)


# ---------------------------------------------------------------------- response handling


def final_text(response: str) -> str:
    """The part of ``response`` that is graded (see the module docstring)."""
    final = final_answer(response)
    return strip_reasoning(response) if final is None else final


_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_text(text: str) -> str:
    """SQuAD-style normalisation: case fold, accents kept, punctuation and articles removed,
    whitespace collapsed."""
    text = unicodedata.normalize("NFC", str(text)).casefold()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


# ---------------------------------------------------------------------- scorers


@dataclass(frozen=True)
class Score:
    """The grade of one response: ``value`` in [0, 1], what was read, and for label scorers the
    predicted label (``None`` when nothing usable was found).  ``unread``: the scorer found no
    single answer in the response, so the zero may be about its form rather than its content."""

    value: float
    read: str | None
    label: str | None = None
    detail: str = ""
    unread: bool = False


Scorer = Callable[[Target, str], Score]
#: The built-in scorers whose modules are imported; :data:`scorers` is the lookup table.
SCORERS: dict[str, Scorer] = {}

# Built-in scorers are imported on first use, so that a stored target (a training row, a reward
# request) can be graded without importing the whole suite first.
_BUILTIN_SCORERS: dict[str, Any] = {
    "answer": lazy("vietquant.evals.core:_score_answer"),
    "exact": lazy("vietquant.evals.core:_score_exact"),
    "token_f1": lazy("vietquant.evals.core:_score_token_f1"),
    "numeric": lazy("vietquant.evals.core:_score_numeric"),
    "choice": lazy("vietquant.evals.core:_score_choice"),
    "label": lazy("vietquant.evals.core:_score_label"),
    "program": lazy("vietquant.evals.program:_score_program"),
    "ner_f1": lazy("vietquant.evals.ner:_score_ner"),
    "rouge": lazy("vietquant.evals.rouge:_score_rouge"),
    "bizfin": lazy("vietquant.evals.bizfin:_score_bizfin"),
    "judge": lazy("vietquant.evals.judge:_needs_endpoint"),
    "graph_f1": lazy("vietquant.evals.graph:_score_graph_f1"),
}

#: The ``scorers`` slot: built-in, registered and installed scorers by name.
scorers: Registry[Scorer] = Registry(
    "scorer",
    "vietquant.scorers",
    callable,
    "a callable scorer(target: Target, response: str) -> Score with Score.value in [0, 1]",
    lambda: _BUILTIN_SCORERS,
    usage="Target(scorer=N, value=...) graded by score(); BenchmarkSpec(scorer=N)",
)


def scorer_for(name: str) -> Scorer:
    """The scorer called ``name``, importing its module when it lives outside core."""
    try:
        return scorers.get(name)
    except PluginError as exc:
        if name in scorers.known():
            raise EvalError(str(exc)) from None
        raise EvalError(f"unknown scorer {name!r}") from None


def register_scorer(name: str) -> Callable[[Scorer], Scorer]:
    """Decorator adding a scorer under ``name`` (an error if the name is taken)."""

    def add(fn: Scorer) -> Scorer:
        builtin = _BUILTIN_SCORERS.get(name)
        if builtin is not None and builtin.target == f"{fn.__module__}:{fn.__name__}":
            SCORERS[name] = fn
            return fn
        try:
            return scorers.register(name, fn)
        except PluginError as exc:
            raise EvalError(str(exc)) from None

    return add


def score(target: Target, response: str) -> Score:
    """Grade ``response`` with the scorer ``target`` names."""
    scorer = scorer_for(target.scorer)
    result = scorer(target, response or "")
    if not 0.0 <= result.value <= 1.0 or math.isnan(result.value):
        raise EvalError(f"scorer {target.scorer} returned {result.value}, outside [0, 1]")
    return result


def _refs(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


@register_scorer("answer")
def _score_answer(target: Target, response: str) -> Score:
    """``value`` is an :class:`~vietquant.training.records.Answer` as a dict; graded by
    :func:`vietquant.training.verify.check` under the scorer policy ``meta.policy`` (default
    ``answer/2``: a final-answer line, ``<answer>`` span or ``\\boxed{}`` outside the reasoning;
    a bare line is not an answer)."""
    answer = Answer.from_dict(target.value)
    policy = str(target.meta.get("policy", DEFAULT_POLICY))
    if policy not in POLICIES:
        raise EvalError(f"target meta policy must be one of {', '.join(POLICIES)}")
    verdict = _check_answer(answer, response, policy=policy)
    unread = verdict.extracted is None
    return Score(verdict.score, verdict.extracted, detail=verdict.reason, unread=unread)


@register_scorer("exact")
def _score_exact(target: Target, response: str) -> Score:
    """``value``: a reference string or a list of accepted strings; normalised exact match.  A
    yes/no answer (also true/false) is read like a label: ``Yes, revenue rose.``"""
    got = final_text(response)
    refs = {normalize_text(ref) for ref in _refs(target.value)}
    if refs <= _YES_NO.keys():
        plain = _TRUTH.sub(lambda word: _YES_NO[word.group().casefold()], got)
        said = read_answer(plain, {"yes": "yes", "no": "no"})
        ok = said in {_YES_NO[ref] for ref in refs}
        return Score(1.0 if ok else 0.0, got, label=said, unread=said is None)
    return Score(1.0 if normalize_text(got) in refs else 0.0, got)


_YES_NO = {"yes": "yes", "true": "yes", "no": "no", "false": "no"}
_TRUTH = re.compile(r"\b(?:true|false)\b", re.IGNORECASE)


def _f1(prediction: str, reference: str) -> float:
    pred, ref = normalize_text(prediction).split(), normalize_text(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def _same_numbers(got: Sequence[str], wanted: Sequence[str], target: Target) -> bool:
    """Whether the numbers that the parts of ``got`` start with are those of ``wanted``, in any
    order."""
    if len(got) != len(wanted):
        return False
    left = list(got)
    for want in wanted:
        for index, said in enumerate(left):
            stated = _states_percent(said)
            pairs = ((n, e) for n in _numbers(said, target) for e in _numbers(want, target))
            if any(_close(n, e, target, stated=stated) for n, e in pairs):
                del left[index]
                break
        else:
            return False
    return True


@register_scorer("token_f1")
def _score_token_f1(target: Target, response: str) -> Score:
    """``value``: reference string(s); best bag-of-words F1 after normalisation (SQuAD, TAT-QA
    spans).  A reference that is nothing but numbers (``$9 million; $13 million``) is also met by
    a response that states the same numbers, without a tolerance: 2018 is not 2019, and 740 is not
    7.4 (``7.4%`` may be)."""
    target = replace(target, rel=1e-9, meta={"percent": "stated", **target.meta})
    got = final_text(response)
    best = 0.0
    for ref in _refs(target.value):
        best = max(best, _f1(got, ref))
        wanted, only_numbers = read_numbers(ref)
        if best < 1.0 and wanted and only_numbers:
            readings = [read_numbers(got)[0]]
            if len(wanted) == 1:
                one = read_number(got) or Number("")
                readings = [[one.text]] + ([["-" + one.text]] if one.falls else [])
            if any(_same_numbers(said, wanted, target) for said in readings):
                best = 1.0
    return Score(best, got)


#: A final line without one answer: ``94 or 95``, ``3/4``, ``10-15%``, ``5 to 7``.  ``3 to 1`` is
#: the ratio 3.
_NOT_ONE = re.compile(
    r"\b(?:or|hoặc|hay|between)\b|或|\d\s?%?\s*[-−–+*/×÷^]\s*[$€£¥₫]?\(?\d"
    r"|\d\s?(?:%|x|[mb]n?\b|[mbtr]+illion|thousand|triệu|tỷ)?\s*"
    r"(?:to(?!\s+1(?:\.0+)?(?![.,]?\d|\s?%))|đến|至|到)\s*[$€£¥₫]?\d",
    re.IGNORECASE,
)
_EN_NUMBER = re.compile(r"[-−–+]?\s?\d[\d,]*(?:\.\d+)?(?:[eE][-+−]?\d+)?")
_ANY_NUMBER = re.compile(r"[-−–+]?\s?\d[\d.,\u00a0\u202f ]*")


def _states_percent(text: str) -> bool:
    """True when the first number of ``text`` is written with ``%``."""
    match = _ANY_NUMBER.search(text)
    return match is not None and text[match.end() :].lstrip().startswith("%")


def _english_number(text: str) -> float | None:
    """The first number read with the English convention (``.`` decimal, ``,`` thousands); a
    ``%`` right after it makes it a fraction, as :func:`parse_number` does."""
    match = _EN_NUMBER.search(text)
    if match is None:
        return None
    token = match.group(0).replace(" ", "").replace(",", "").replace("−", "-").replace("–", "-")
    try:
        value = float(token)
    except ValueError:
        return None
    if text[match.end() :].lstrip().startswith("%"):
        value /= 100.0
    return value


def _numbers(text: str, target: Target) -> list[float]:
    """Readings of the number in ``text`` under ``target.meta["decimal"]``: ``en`` (``7.636`` is
    seven point six), ``vi`` (``7.636`` is seven thousand, the in-house bank convention) or
    ``either`` (default; both readings are tried, for keys whose language is unknown)."""
    mode = target.meta.get("decimal", "either")
    if mode not in {"en", "vi", "either"}:
        raise EvalError(f"target meta decimal must be en, vi or either, not {mode!r}")
    found: list[float] = []
    if mode in {"en", "either"}:
        value = _english_number(text)
        if value is not None:
            found.append(value)
    if mode in {"vi", "either"}:
        value = parse_number(text)
        if value is not None and value not in found:
            found.append(value)
    return found


def _close(got: float, expected: float, target: Target, *, stated: bool = False) -> bool:
    """``got`` (a ``%`` already divided out; ``stated`` when the response wrote it) against the
    key ``expected`` under the target's unit and percent mode."""

    def near(value: float) -> bool:
        return math.isclose(value, expected, rel_tol=target.rel, abs_tol=target.abs_tol)

    unit = str(target.meta.get("unit") or "")
    if unit == "percent":  # the key is in percent points: 17.7 means 17.7%
        return near(got * 100.0 if stated else got)
    if unit:  # a declared unit fixes the scale: no factor-of-100 reading
        return near(got)
    if near(got):
        return True
    mode = target.meta.get("percent", "either")
    if mode == "either":  # unknown unit: 12.5 and 0.125 may be one quantity in two notations
        return any(near(got * factor) for factor in (100.0, 0.01))
    if mode == "stated" and stated:  # "12.5%" may answer a key written in percent points
        return near(got * 100.0)
    return False


@register_scorer("numeric")
def _score_numeric(target: Target, response: str) -> Score:
    """``value``: a number (or list of accepted numbers).  Correct within ``rel`` relative or
    ``abs_tol`` absolute error.

    ``meta.unit`` fixes the unit of the key: ``percent`` (``17.7`` is 17.7%; ``17.7%`` and
    ``17.7`` count, ``0.177`` does not) or any other unit such as ``fraction`` (no reading
    multiplied or divided by 100 counts).  Without a unit, ``meta.percent`` decides: ``either``
    (the default; a percentage and its fraction both count, as FinQA and TAT-QA keys mix them),
    ``stated`` (the conversion counts only when the response writes ``%``) or ``exact``.

    A fall (``decreased by 5%``) answers a key of 5 and one of -5: a question may ask for the
    decrease or for the change."""
    final = final_answer(response)
    text = strip_reasoning(response) if final is None else final
    got, falls = read_number(text) or Number("")
    if not got and final is not None and _NOT_ONE.search(final) is None:
        got = final  # "level 5", "5% in 2018, 6% in 2019": the first number is the answer
    numbers = _numbers(got, target)
    if falls:
        numbers += [-n for n in numbers]
    if not numbers:
        return Score(0.0, text, detail="no single number", unread=True)
    stated = _states_percent(got)
    for ref in target.value if isinstance(target.value, (list, tuple)) else [target.value]:
        if ref is not None and any(_close(n, float(ref), target, stated=stated) for n in numbers):
            return Score(1.0, got)
    return Score(0.0, got)


@register_scorer("choice")
def _score_choice(target: Target, response: str) -> Score:
    """``value``: the correct letter (``"B"``) or list of letters for multi-answer items, scored
    by exact set equality; ``options`` holds the option texts in order.  The option a response
    commits to is read by :func:`~vietquant.evals.answers.read_answer`; one that names two
    (``B or C``) or only rejects one (``not B``) commits to none and scores 0."""
    got = final_text(response)
    expected = sorted(_refs(target.value))
    if len(expected) > 1:
        named = set(re.findall(r"\b([A-Z])\b", got.upper())) - negated_options(got)
        letters = sorted(named)
        right, label = letters == expected, "".join(letters) or None
        return Score(1.0 if right else 0.0, got, label=label, unread=label is None)
    # an item that does not list its options takes any letter A to Z
    texts = target.options or [""] * len(string.ascii_uppercase)
    picked = read_answer(got, dict(zip(string.ascii_uppercase, texts, strict=False)))
    return Score(1.0 if picked == expected[0] else 0.0, got, label=picked, unread=picked is None)


@register_scorer("label")
def _score_label(target: Target, response: str) -> Score:
    """Classification: ``value`` is the gold label, ``options`` the label set.  The prediction is
    read as for a choice (:func:`~vietquant.evals.answers.read_answer`): ``Positive. Nothing
    negative here.`` is positive; a negated label (``not negative``) or two labels (``neutral or
    positive``) give no prediction.  Reports add macro-F1 and MCC from the returned labels."""
    got = final_text(response)
    predicted = read_answer(got, {label: label for label in target.options or _refs(target.value)})
    ok = predicted is not None and normalize_text(predicted) == normalize_text(target.value)
    return Score(1.0 if ok else 0.0, got, label=predicted, unread=predicted is None)


# ---------------------------------------------------------------------- aggregate helpers


def macro_f1(pairs: Iterable[tuple[str, str | None]]) -> float:
    """Macro-averaged F1 over ``(gold, predicted)`` pairs; an unreadable prediction is wrong."""
    pairs = list(pairs)
    labels = sorted({gold for gold, _ in pairs})
    if not labels:
        return 0.0
    total = 0.0
    for label in labels:
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        denominator = 2 * tp + fp + fn
        total += (2 * tp / denominator) if denominator else 0.0
    return total / len(labels)


def mcc(pairs: Iterable[tuple[str, str | None]]) -> float:
    """Multiclass Matthews correlation (Gorodkin's R_K); 0 when undefined."""
    pairs = list(pairs)
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs if p is not None})
    if len(labels) < 2:
        return 0.0
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    matrix = [[0] * k for _ in range(k)]
    for gold, predicted in pairs:
        if predicted is None:
            continue
        matrix[index[gold]][index[predicted]] += 1
    n = sum(sum(row) for row in matrix)
    if n == 0:
        return 0.0
    correct = sum(matrix[i][i] for i in range(k))
    true_counts = [sum(matrix[i]) for i in range(k)]
    pred_counts = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    cov = correct * n - sum(t * p for t, p in zip(true_counts, pred_counts, strict=True))
    left = n * n - sum(p * p for p in pred_counts)
    right = n * n - sum(t * t for t in true_counts)
    if left <= 0 or right <= 0:
        return 0.0
    return cov / math.sqrt(left * right)


__all__ += ["macro_f1", "mcc"]


# ---------------------------------------------------------------------- catalog


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


_ARXIV_ID = re.compile(r"arXiv:(\d{4}\.\d{4,5}(?:v\d+)?)")


def _paper_url(paper: str) -> str | None:
    """The link for a ``paper`` field: an arXiv id or a URL; any other citation has none."""
    match = _ARXIV_ID.fullmatch(paper)
    if match:
        return f"https://arxiv.org/abs/{match.group(1)}"
    return paper if paper.startswith(("https://", "http://")) else None


def catalog_markdown(specs: Sequence[BenchmarkSpec]) -> str:
    """The benchmark catalog as a Markdown table (``docs/evals.md`` embeds it verbatim)."""
    rows = [
        "| Benchmark | id | Domain | Family | Tier | Languages | Metric | Licence | Access |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in specs:
        url = _paper_url(s.paper) if s.paper else None
        title = f"[{_cell(s.title)}]({url})" if url else _cell(s.title)
        year = f"({s.year})" if url or not s.paper else f"({s.year}), {_cell(s.paper)}"
        access = "built in" if not s.sources else ("gated" if s.gated else "open")
        if not s.commercial:
            access += ", non-commercial"
        rows.append(
            f"| {title} {year} | `{s.id}` | {s.domain} | {s.family} | {s.tier} "
            f"| {', '.join(s.languages)} | {_cell(s.metric)} | {_cell(s.license)} | {access} |"
        )
    return "\n".join(rows) + "\n"


__all__ += ["catalog_markdown"]
