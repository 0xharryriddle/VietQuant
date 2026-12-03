"""Record types shared by every LLM training-data builder in :mod:`vietquant.training`.

Four record families leave the package, each a frozen dataclass with ``to_dict``:

* :class:`Example`: one supervised task (prompt, worked reasoning, final answer) whose answer was
  computed by VietQuant code, plus an :class:`Answer` a verifier can score (SFT and RLVR).
* :class:`PreferencePair`: the same prompt with a chosen and a rejected response, and the named
  defect of the rejected one (DPO, ORPO, KTO, reward models).
* :class:`Trajectory`: a multi-turn tool-use conversation in OpenAI tool-calling form whose tool
  results were produced by running the tool (agentic SFT).
* :class:`Document`: one cleaned pre-training document with language, kind, source and licence.

Every record carries ``group``: records that share a template and inputs share a group, and
splits are assigned per group (:func:`split_of`), so near-duplicates never straddle train and
test.  Ids are content hashes, so equal inputs give equal ids.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ANSWER_TYPES",
    "LANGS",
    "SPLITS",
    "Answer",
    "Document",
    "Example",
    "PreferencePair",
    "Trajectory",
    "TrainingDataError",
    "content_id",
    "split_of",
]

LANGS = ("vi", "en")
ANSWER_TYPES = ("number", "text", "choice", "set", "json", "date")
SPLITS = ("train", "validation", "test")


class TrainingDataError(ValueError):
    """Invalid recipe, generator request or input file; the message names the field."""


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_id(prefix: str, *parts: Any) -> str:
    """``prefix`` plus the first 16 hex digits of the SHA-256 of the canonical JSON of parts."""
    digest = hashlib.sha256(canonical(list(parts)).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:16]}"


def split_of(group: str, *, validation: float = 0.05, test: float = 0.05, salt: str = "") -> str:
    """Deterministic split for ``group``: a hash bucket in [0, 1) against the two fractions."""
    if not (0 <= validation < 1 and 0 <= test < 1 and validation + test < 1):
        raise TrainingDataError("split fractions must be in [0, 1) and sum below 1")
    digest = hashlib.sha256(f"{salt}\x00{group}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket < test:
        return "test"
    if bucket < test + validation:
        return "validation"
    return "train"


@dataclass(frozen=True)
class Answer:
    """A gradable final answer.

    ``number``: ``value`` is a float, correct when within ``rel`` relative or ``abs_tol``
    absolute error.  ``text``: exact after case/space/accents folding.  ``choice``: one label
    from ``options``.  ``set``: an unordered list of labels.  ``json``: an object whose listed
    keys are graded with the same rules (numbers with the tolerances).  ``date``: an ISO date;
    a response may write it as ``2027-01-05``, ``05/01/2027`` (day first) or ``5 Jan 2027``.
    """

    type: str
    value: Any
    rel: float = 1e-4
    abs_tol: float = 1e-9
    unit: str = ""
    options: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "value": self.value,
            "rel": self.rel,
            "abs_tol": self.abs_tol,
            "unit": self.unit,
            "options": list(self.options),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Answer:
        if raw.get("type") not in ANSWER_TYPES:
            raise TrainingDataError(f"answer.type must be one of {', '.join(ANSWER_TYPES)}")
        return cls(
            type=raw["type"],
            value=raw["value"],
            rel=float(raw.get("rel", 1e-4)),
            abs_tol=float(raw.get("abs_tol", 1e-9)),
            unit=str(raw.get("unit", "")),
            options=tuple(raw.get("options", ())),
        )


@dataclass(frozen=True)
class Example:
    """One worked task.  ``final`` is the answer line as the model should write it."""

    id: str
    task: str
    domain: str
    difficulty: int
    lang: str
    group: str
    system: str
    prompt: str
    reasoning: str
    final: str
    answer: Answer
    meta: Mapping[str, Any] = field(default_factory=dict)

    def response(self, *, reasoning: bool = True) -> str:
        """Assistant text: worked steps then the final line, or the final line alone."""
        return f"{self.reasoning}\n\n{self.final}" if reasoning and self.reasoning else self.final

    def messages(self, *, reasoning: bool = True, system: bool = True) -> list[dict[str, str]]:
        out = [{"role": "system", "content": self.system}] if system and self.system else []
        out.append({"role": "user", "content": self.prompt})
        out.append({"role": "assistant", "content": self.response(reasoning=reasoning)})
        return out

    def prompt_messages(self, *, system: bool = True) -> list[dict[str, str]]:
        return self.messages(system=system)[:-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "lang": self.lang,
            "group": self.group,
            "system": self.system,
            "prompt": self.prompt,
            "reasoning": self.reasoning,
            "final": self.final,
            "answer": self.answer.to_dict(),
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class PreferencePair:
    """Prompt, chosen and rejected assistant turns; ``defect`` names what is wrong in rejected."""

    id: str
    task: str
    lang: str
    group: str
    prompt: tuple[Mapping[str, str], ...]
    chosen: str
    rejected: str
    defect: str
    explanation: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "lang": self.lang,
            "group": self.group,
            "prompt": [dict(m) for m in self.prompt],
            "chosen": self.chosen,
            "rejected": self.rejected,
            "defect": self.defect,
            "explanation": self.explanation,
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class Trajectory:
    """Tool-use conversation: OpenAI-style ``messages`` (with ``tool_calls`` and ``tool`` turns)
    and the JSON schemas of the ``tools`` that were available."""

    id: str
    task: str
    lang: str
    group: str
    tools: tuple[Mapping[str, Any], ...]
    messages: tuple[Mapping[str, Any], ...]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "lang": self.lang,
            "group": self.group,
            "tools": [dict(t) for t in self.tools],
            "messages": [dict(m) for m in self.messages],
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class Document:
    """One pre-training document.  ``license`` is an SPDX id or ``"proprietary"``."""

    id: str
    text: str
    lang: str
    kind: str
    source: str
    license: str
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "lang": self.lang,
            "kind": self.kind,
            "source": self.source,
            "license": self.license,
            "sha256": self.sha256,
            "chars": len(self.text),
            "meta": dict(self.meta),
        }


def require_lang(lang: str) -> str:
    if lang not in LANGS:
        raise TrainingDataError(f"lang must be one of {', '.join(LANGS)}, got {lang!r}")
    return lang


def require_langs(langs: Sequence[str]) -> tuple[str, ...]:
    if not langs:
        raise TrainingDataError("at least one language is required")
    return tuple(require_lang(lang) for lang in langs)
