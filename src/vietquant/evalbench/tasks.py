"""The evalbench task set: versioned, deterministic items with machine-gradable answers.

``build(version)`` returns a :class:`TaskSet` of four categories, each item in Vietnamese and
English:

* ``quant``: computed exercises from :mod:`vietquant.training.tasks`, a fixed list of generators,
  keys computed by VietQuant functions.  ``v2`` draws them from the held-out partition of the
  bank's inputs (:mod:`vietquant.training.identity`), so no training recipe poses the same
  problem; ``v1`` drew them from a held-out *seed* range (:data:`EVAL_SEED_BASE`), which
  generators with a small input space still reach from training seeds (4 of its 136 quant items
  repeat a problem of the published fine-tuning recipe);
* ``methods``: multiple-choice research-method items (look-ahead, survivorship, multiple
  testing, costs, overfitting, Vietnamese market rules) whose keys are fixed by VietQuant's
  documented behaviour, plus items whose key is computed (deflated-Sharpe ranking);
* ``traps``: questions built from :mod:`vietquant.trapbench` worlds, keys from the world's
  independent oracle;
* ``vn_rules``: Vietnamese market-rule items computed from :mod:`vietquant.markets`.

Every item carries an :class:`~vietquant.training.records.Answer`; responses are graded by
:mod:`vietquant.training.verify` under the version's scorer policy (:data:`SCORER_POLICY`:
``answer/1`` for ``v1``, as published, ``answer/2`` for ``v2``).  Item ids are content hashes,
and :attr:`TaskSet.sha256` covers every prompt and key, so two result files are comparable
exactly when their task-set hashes and policies match.  ``v2`` hashes numbers at 12 significant
digits, so its hash is the same on every supported Python version; ``v1`` keeps its published
hash, which Python 3.12 and later do not reproduce (two trap keys differ in the last bit).

``v2`` items carry their family: ``meta.family`` (the generator, or ``category:topic`` for a
hand-written item), ``meta.input_digest`` for bank problems, and ``meta.bank_families``, the
training-bank generators that pose the same kind of problem (declared by hand for hand-written
items, :data:`BANK_FAMILIES`).  :meth:`TaskSet.family_overlap` counts them: a model tuned on the
bank is in-domain on those items even though it never saw their inputs.

Honest limits: the keys follow the installed VietQuant version (market rules in particular), so a
VietQuant upgrade that changes a rule changes the hash and starts a new comparison group.  Items
are synthetic and templated; a high score shows command of these conventions, not trading skill.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _json_lines
from vietquant.training.identity import canonical_inputs
from vietquant.training.records import LANGS, Answer, TrainingDataError

__all__ = [
    "BANK_FAMILIES",
    "CATEGORIES",
    "EVAL_SEED_BASE",
    "QUANT_GENERATORS",
    "SCORER_POLICY",
    "VERSIONS",
    "BenchError",
    "Item",
    "TaskSet",
    "build",
    "format_answer",
    "load_items",
]

VERSIONS = ("v1", "v2")
CATEGORIES = ("quant", "methods", "traps", "vn_rules")
#: Scorer policy of each version (:data:`vietquant.training.verify.POLICIES`).
SCORER_POLICY = {"v1": "answer/1", "v2": "answer/2"}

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

#: Training-bank generators that pose the same kind of problem as a hand-written ``v2`` family
#: (declared by hand; a family absent here shares no generator with the bank).
BANK_FAMILIES: dict[str, tuple[str, ...]] = {
    "methods:lookahead": ("concept_lookahead",),
    "methods:survivorship": ("concept_survivorship",),
    "methods:multiple_testing": ("concept_multiple_testing", "deflated_sharpe"),
    "methods:dsr_rank": ("deflated_sharpe",),
    "methods:costs": ("vn_round_trip_cost",),
    "methods:vn_settlement": ("concept_vn_selling", "vn_settlement_date"),
    "methods:vn_bands": ("vn_band_hose", "vn_band_hnx", "vn_band_upcom"),
    "traps:same_bar": ("concept_lookahead",),
    "traps:lookahead_indicator": ("concept_lookahead",),
    "traps:survivorship": ("concept_survivorship",),
    "traps:search": ("concept_multiple_testing", "deflated_sharpe"),
    "traps:agent_search": ("concept_multiple_testing", "deflated_sharpe"),
    "traps:settlement": ("concept_vn_selling", "vn_settlement_date"),
    "vn_rules:tick": ("vn_tick_size",),
    "vn_rules:band": ("vn_band_hose", "vn_band_hnx", "vn_band_upcom", "vn_band_first_day"),
    "vn_rules:settle": ("vn_settlement_date",),
    "vn_rules:trading_days": ("vn_trading_days",),
    "vn_rules:roundtrip": ("vn_round_trip_cost",),
    "vn_rules:futures_margin": ("vn30f_margin",),
    "vn_rules:valid_price": ("vn_tick_size", "vn_band_hose", "vn_band_hnx", "vn_band_upcom"),
    "vn_rules:sell_tomorrow": ("concept_vn_selling", "vn_settlement_date"),
    "vn_rules:tick_cost": ("vn_tick_size",),
}

#: ``v2`` corrections of the ``source`` a ``v1`` item names (``v1`` keeps its published text).
_V2_SOURCES = {
    "methods:of_lockbox_peek": "vietquant.research.study Study.open_lockbox: a second open "
    "raises LockboxSpent; force=True records it and marks the study contaminated (the MCP "
    "lockbox_open tool refuses force)",
}

#: The HNX questions of ``v2`` name the day they are asked: HNX shares move to HOSE after the
#: last HNX session (2026-12-23), so an undated HNX rule has no current answer.
_HNX_DAY = (
    ("on HNX on a stock's", "on HNX on 23 Dec 2026, its last session, on a stock's"),
    ("trên HNX vào ngày", "trên HNX ngày 23/12/2026, phiên cuối cùng của sàn, vào ngày"),
)

#: ``v2`` rewordings of text of a ``v1`` item (``v1`` keeps its published text): per item group,
#: ``(published, v2)`` pairs, English then Vietnamese.  A key letter does not move.
_V2_REWORDINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "vn_rules:band:0": _HNX_DAY,
    "vn_rules:band:2": _HNX_DAY,
    "vn_rules:tick_cost:0": (
        ("On HNX you buy", "On HNX, on 23 Dec 2026 (its last session), you buy"),
        ("Trên HNX bạn mua", "Trên HNX, ngày 23/12/2026 (phiên cuối cùng của sàn), bạn mua"),
    ),
    "methods:lookahead_audit_method": (
        (
            "It re-runs the strategy on data truncated at each date and checks that the "
            "decisions at that date do not change.",
            "It reruns the strategy with later data removed at selected decision times and "
            "checks for changes there. A sample cannot rule out leakage at other times.",
        ),
        (
            "Nó chạy lại chiến lược trên dữ liệu bị cắt tại từng ngày và kiểm tra rằng quyết "
            "định tại ngày đó không thay đổi.",
            "Nó chạy lại chiến lược sau khi bỏ dữ liệu tương lai tại các thời điểm được chọn "
            "và so sánh quyết định tại đó. Mẫu không loại trừ rò rỉ ở thời điểm khác.",
        ),
    ),
}

#: The published ``v1`` wording of bank prompts that the bank has since made explicit about their
#: conventions: per generator, ``(current, published)`` pairs, English then Vietnamese.  ``v1``
#: items put the published text back, so their prompts and hash stay as released.
V1_QUANT_WORDING: dict[str, tuple[tuple[str, str], ...]] = {
    "sharpe_ratio": (
        (
            " annual risk-free rate (excess return r − rf/12 each month, sample standard "
            "deviation, √12 scaling)?",
            " annual risk-free rate?",
        ),
        (
            "/năm (lợi suất vượt mỗi tháng r − rf/12, độ lệch chuẩn mẫu, nhân √12) là bao nhiêu?",
            "/năm là bao nhiêu?",
        ),
    ),
    "sortino_ratio": (
        (
            "monthly returns (target 0, downside deviation over all months, √12 scaling): ",
            "monthly returns: ",
        ),
        ("năm hóa (ngưỡng 0, độ lệch giảm tính trên mọi tháng, nhân √12) của", "năm hóa của"),
    ),
    "calmar_ratio": (
        (
            "(monthly, 12 per year; CAGR over the absolute maximum drawdown of the compounded "
            "path starting at 1)?",
            "(monthly, 12 per year)?",
        ),
        (
            "(12 kỳ mỗi năm; CAGR chia cho trị tuyệt đối của max drawdown trên đường giá trị "
            "ghép lãi bắt đầu từ 1)",
            "(12 kỳ mỗi năm)",
        ),
    ),
    "historical_cvar": (
        ("90% CVaR (the mean of the worst 10% of losses), as", "90% CVaR, as"),
        (
            "CVaR 90% (trung bình 10% mức lỗ tệ nhất), dưới dạng mức lỗ dương, của",
            "CVaR 90% (mức lỗ dương) của",
        ),
    ),
    "kelly_discrete": (
        (
            "(discrete form p − (1 − p) / b: p the share of winning trades, b the average win "
            "over the absolute average loss)",
            "(discrete form)",
        ),
        (
            "(dạng rời rạc p − (1 − p) / b: p là tỷ lệ lệnh lãi, b là lãi trung bình chia cho "
            "trị tuyệt đối lỗ trung bình)",
            "(dạng rời rạc)",
        ),
        ("with p the share of winning trades and b the", "with b the"),
        ("với p là tỷ lệ lệnh lãi và b là", "với b là"),
    ),
    "min_backtest_length": (
        (
            " Use E[max of N standard normals] ≈ (1 − γ)Φ⁻¹(1 − 1/N) + γΦ⁻¹(1 − 1/(N·e)), "
            "γ ≈ 0.5772.",
            "",
        ),
        (
            " Dùng xấp xỉ E[max của N biến chuẩn tắc] ≈ (1 − γ)Φ⁻¹(1 − 1/N) + "
            "γΦ⁻¹(1 − 1/(N·e)), γ ≈ 0,5772.",
            "",
        ),
        ("Minimum backtest length, in years, for", "Minimum backtest length for"),
        ("Độ dài backtest tối thiểu (năm) với", "Độ dài backtest tối thiểu với"),
    ),
}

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


def sha256_of(items: Iterable[Item], *, stable_floats: bool = False) -> str:
    """Hash of every prompt, system text and key of ``items``, in order.

    ``stable_floats`` hashes every number at 12 significant digits (the ``v2`` scheme), so a
    rounding difference between Python versions leaves the hash unchanged."""
    digest = hashlib.sha256()
    for item in items:
        body = item.to_dict()
        digest.update(_canonical(canonical_inputs(body) if stable_floats else body).encode())
        digest.update(b"\n")
    return digest.hexdigest()


# ``v1`` hashed the numbers of its keys to the last bit, and the last bits differ between Python
# versions and math libraries.  Its published results carry the hash of the machine that made
# them; items equal to those at 12 significant digits are the published set.
_V1_PUBLISHED = "baa9f018b8edd807e0f41fe821dfa9b8e998f3626c9135cfca2cbf1a252b5e00"
_V1_AT_12_DIGITS = "2bc122eb80faeb9686190eddbe208dc137181c5b348c916384e581a0f1c3ece2"


@dataclass(frozen=True)
class TaskSet:
    version: str
    items: tuple[Item, ...]

    @property
    def sha256(self) -> str:
        stable = sha256_of(self.items, stable_floats=True)
        if self.version != "v1":
            return stable
        return _V1_PUBLISHED if stable == _V1_AT_12_DIGITS else sha256_of(self.items)

    @property
    def policy(self) -> str:
        """The scorer policy of this version."""
        return SCORER_POLICY[self.version]

    def family_overlap(self) -> dict[str, dict[str, int]]:
        """Per category: items, and items of a family the training bank covers (``v1`` items
        carry no family; their quant items are all bank generators)."""
        out: dict[str, dict[str, int]] = {}
        for item in self.items:
            row = out.setdefault(item.category, {"items": 0, "bank_family": 0})
            row["items"] += 1
            row["bank_family"] += bool(item.meta.get("bank_families"))
        return out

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
    for number, line in _json_lines(Path(path).read_text(encoding="utf-8")):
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


def _family(item: Item) -> str:
    """``category:topic`` of a hand-written item (topic, trap or rule kind)."""
    meta = item.meta
    topic = meta.get("topic") or meta.get("trap") or meta.get("kind") or "item"
    if item.group.startswith("methods:dsr_rank"):
        topic = "dsr_rank"
    return f"{item.category}:{topic}"


def _v2_curated(item: Item) -> Item:
    family = _family(item)
    group_key = item.group.rsplit(":", 1)[0] if item.category == "vn_rules" else item.group
    prompt = item.prompt
    for published, reworded in _V2_REWORDINGS.get(item.group, ()):
        prompt = prompt.replace(_nfc(published), _nfc(reworded))
    if item.group in _V2_REWORDINGS and prompt == item.prompt:
        raise RuntimeError(f"{item.id}: the published text to reword is not in the prompt")
    return replace(
        item,
        prompt=prompt,
        source=_V2_SOURCES.get(group_key, item.source),
        meta={**item.meta, "family": family, "bank_families": list(BANK_FAMILIES.get(family, ()))},
    )


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@lru_cache(maxsize=2)
def build(version: str = VERSIONS[-1]) -> TaskSet:
    """The task set of ``version`` (cached; items are immutable)."""
    if version not in VERSIONS:
        raise BenchError(f"unknown task-set version {version!r}; choose from {', '.join(VERSIONS)}")
    from vietquant.evalbench import _items_methods, _items_quant, _items_traps, _items_vn

    items: list[Item] = (
        _items_quant.build_items() if version == "v1" else _items_quant.build_heldout_items()
    )
    for module in (_items_methods, _items_traps, _items_vn):
        built = module.build_items()
        items.extend(built if version == "v1" else map(_v2_curated, built))
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise RuntimeError("evalbench produced duplicate item ids")
    return TaskSet(version, tuple(items))
