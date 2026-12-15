"""The evalbench task set: versioned, deterministic items with machine-gradable answers.

``build("v1")`` returns a :class:`TaskSet` of four categories, each item in Vietnamese and English:

* ``quant``: computed exercises from :mod:`vietquant.training.tasks`, a fixed list of generators
  on a held-out seed range (:data:`EVAL_SEED_BASE`), keys computed by VietQuant functions;
* ``methods``: multiple-choice research-method items (look-ahead, survivorship, multiple
  testing, costs, overfitting, Vietnamese market rules) whose keys are fixed by VietQuant's
  documented behaviour, plus items whose key is computed (deflated-Sharpe ranking);
* ``traps``: questions built from :mod:`vietquant.trapbench` worlds, keys from the world's
  independent oracle;
* ``vn_rules``: Vietnamese market-rule items computed from :mod:`vietquant.markets`.

Every item carries an :class:`~vietquant.training.records.Answer`; responses are graded by
:mod:`vietquant.training.verify`.  Item ids are content hashes, and :attr:`TaskSet.sha256` covers
every prompt and key, so two result files are comparable exactly when their task-set hashes match.

Honest limits: the keys follow the installed VietQuant version (market rules in particular), so a
VietQuant upgrade that changes a rule changes the hash and starts a new comparison group.  Items
are synthetic and templated; a high score shows command of these conventions, not trading skill.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from vietquant.training.records import LANGS, Answer, TrainingDataError

__all__ = [
    "CATEGORIES",
    "EVAL_SEED_BASE",
    "QUANT_GENERATORS",
    "VERSIONS",
    "BenchError",
    "Item",
    "TaskSet",
    "build",
    "format_answer",
    "load_items",
]

VERSIONS = ("v1",)
CATEGORIES = ("quant", "methods", "traps", "vn_rules")

#: First seed of the held-out range.  ``training.tasks.generate_many`` draws problem seeds as
#: ``seed * 1_000_003 + i``, so a build reaches this range only with a recipe seed of 4,000,000 or
#: more; the evalbench seeds are ``EVAL_SEED_BASE + k``.
EVAL_SEED_BASE = 4_000_000_000_000
QUANT_SEEDS_PER_GENERATOR = 2

#: Fixed generator list of the ``quant`` category (no Vietnamese-rule or concept generators: those
#: are covered by the other categories with their own items).
QUANT_GENERATORS = (
    "simple_return",
    "log_return",
    "compound_return",
    "annualized_return",
    "annualized_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "drawdown_length",
    "calmar_ratio",
    "historical_var",
    "historical_cvar",
    "parametric_var_vnd",
    "beta",
    "information_ratio",
    "correlation",
    "kelly_discrete",
    "kelly_leverage",
    "vol_target_size",
    "portfolio_volatility",
    "risk_contribution",
    "min_variance_weight",
    "risk_parity_weight",
    "bs_call_price",
    "bs_put_price",
    "bs_delta",
    "put_call_parity",
    "implied_volatility",
    "deflated_sharpe",
    "min_backtest_length",
    "management_fee",
    "performance_fee",
    "weighted_mid",
    "almgren_chriss_first",
)

FINAL_PREFIX = {"en": "Final answer:", "vi": "Đáp án:"}


class BenchError(ValueError):
    """Invalid task-set request, item file or response file; the message names the field."""


@dataclass(frozen=True)
class Item:
    """One question with its key.  ``group`` is shared by the languages of one problem."""

    id: str
    category: str
    lang: str
    prompt: str
    system: str
    answer: Answer
    group: str
    source: str  # the VietQuant function, module or document that fixes the key
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self, *, answer: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "category": self.category,
            "lang": self.lang,
            "group": self.group,
            "system": self.system,
            "prompt": self.prompt,
        }
        if answer:
            out["answer"] = self.answer.to_dict()
            out["source"] = self.source
            out["meta"] = dict(self.meta)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Item:
        for key in ("id", "category", "lang", "prompt", "answer"):
            if key not in raw:
                raise BenchError(f"item is missing {key!r}")
        if raw["category"] not in CATEGORIES:
            raise BenchError(f"item {raw['id']}: category must be one of {', '.join(CATEGORIES)}")
        if raw["lang"] not in LANGS:
            raise BenchError(f"item {raw['id']}: lang must be one of {', '.join(LANGS)}")
        try:
            answer = Answer.from_dict(raw["answer"])
        except (TrainingDataError, KeyError, TypeError, ValueError) as exc:
            raise BenchError(f"item {raw['id']}: invalid answer ({exc})") from None
        return cls(
            id=str(raw["id"]),
            category=raw["category"],
            lang=raw["lang"],
            prompt=str(raw["prompt"]),
            system=str(raw.get("system", "")),
            answer=answer,
            group=str(raw.get("group", raw["id"])),
            source=str(raw.get("source", "")),
            meta=dict(raw.get("meta", {})),
        )

    def messages(self) -> list[dict[str, str]]:
        out = [{"role": "system", "content": self.system}] if self.system else []
        out.append({"role": "user", "content": self.prompt})
        return out


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_of(items: Iterable[Item]) -> str:
    """Hash of every prompt, system text and key of ``items``, in order."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(_canonical(item.to_dict()).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class TaskSet:
    version: str
    items: tuple[Item, ...]

    @property
    def sha256(self) -> str:
        return sha256_of(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def by_id(self) -> dict[str, Item]:
        return {item.id: item for item in self.items}

    def counts(self) -> dict[str, Any]:
        by_category = {c: 0 for c in CATEGORIES}
        by_lang = {lang: 0 for lang in LANGS}
        for item in self.items:
            by_category[item.category] += 1
            by_lang[item.lang] += 1
        return {"items": len(self.items), "by_category": by_category, "by_lang": by_lang}

    def select(
        self,
        *,
        lang: str | None = None,
        category: str | None = None,
        limit: int | None = None,
    ) -> TaskSet:
        """A subset by language and category, then the first ``limit`` items in task-set order."""
        if lang is not None and lang not in LANGS:
            raise BenchError(f"lang must be one of {', '.join(LANGS)}, got {lang!r}")
        if category is not None and category not in CATEGORIES:
            raise BenchError(f"category must be one of {', '.join(CATEGORIES)}, got {category!r}")
        if limit is not None and (isinstance(limit, bool) or limit < 1):
            raise BenchError("limit must be a whole number >= 1")
        picked = [
            item
            for item in self.items
            if (lang is None or item.lang == lang)
            and (category is None or item.category == category)
        ]
        return TaskSet(self.version, tuple(picked[:limit] if limit else picked))

    def subset_sha256(self) -> str:
        """Hash of the item ids, so result files can tell whether they answered the same items."""
        return hashlib.sha256("\n".join(sorted(i.id for i in self.items)).encode()).hexdigest()

    def export(self, path: Path | str, *, answers: bool = True) -> Path:
        """Write one JSON object per line; ``answers=False`` leaves out keys and meta."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = (json.dumps(i.to_dict(answer=answers), ensure_ascii=False) for i in self.items)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def load_items(path: Path | str) -> list[Item]:
    """Read an exported item file that holds answers."""
    items = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            raise BenchError(f"{path}:{number}: invalid JSON line") from None
        if not isinstance(raw, dict):
            raise BenchError(f"{path}:{number}: each line must be a JSON object")
        if "answer" not in raw:
            raise BenchError(f"{path}:{number}: no answer key (exported with --prompts-only?)")
        items.append(Item.from_dict(raw))
    return items


def format_answer(answer: Answer, lang: str) -> str:
    """The key as a final-answer line a grader reads back as correct (the oracle's response)."""
    kind, value = answer.type, answer.value
    if kind == "number":
        text = f"{float(value):.12g}"
    elif kind == "set":
        text = "; ".join(str(v) for v in value)
    elif kind == "json":
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    return f"{FINAL_PREFIX[lang]} {text}"


@lru_cache(maxsize=2)
def build(version: str = "v1") -> TaskSet:
    """The task set of ``version`` (cached; items are immutable)."""
    if version not in VERSIONS:
        raise BenchError(f"unknown task-set version {version!r}; choose from {', '.join(VERSIONS)}")
    from vietquant.evalbench import _items_methods, _items_quant, _items_traps, _items_vn

    items: list[Item] = []
    for module in (_items_quant, _items_methods, _items_traps, _items_vn):
        items.extend(module.build_items())
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise RuntimeError("evalbench produced duplicate item ids")
    return TaskSet(version, tuple(items))
