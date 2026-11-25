"""Fact sheets: the only source of numbers in Studio text.

A :class:`FactSheet` holds named, typed facts (and the tables behind them).  Writers reference
facts by key and :func:`format_value` renders each one identically in Vietnamese (``1.234,5``)
and English (``1,234.5``); :meth:`FactSheet.allowed_numbers` then lists every string a number in
the text may legally be, so :func:`vietquant.studio.textcheck.check_numbers` can prove that no
figure was invented, retyped or mangled by a human or a language model.

Honest limits: the allowed set is deliberately permissive in two ways: the magnitude of a
negative fact is allowed unsigned (a sentence like "giảm 1,2%" needs it) and calendar parts of
dates (day, month, year) are allowed on their own.  It proves a figure equals a formatted fact,
not that the sentence around it is true.  JSON round trips turn ISO date strings in table cells
back into dates, so a text column holding ISO-looking dates comes back as dates.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from vietquant.studio.textcheck import number_tokens
from vietquant.tables import Table

KINDS = ("pct", "pp", "number", "int", "vnd", "price", "ratio", "text", "date")
LANGS = ("vi", "en")
_EN_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_VI_SEPARATORS = {ord(","): ".", ord("."): ","}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)$")


@dataclass(frozen=True)
class Fact:
    """One named value with its display kind and optional bilingual labels."""

    key: str
    value: float | int | str | date | None
    kind: str
    label_vi: str = ""
    label_en: str = ""
    decimals: int = 2


def _number(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {value!r}")
    number = float(value)
    return number if math.isfinite(number) else None


def _digits(amount: float, decimals: int, lang: str) -> str:
    text = f"{abs(amount):,.{decimals}f}"
    return text.translate(_VI_SEPARATORS) if lang == "vi" else text


def _sign(amount: float, decimals: int, signed: bool) -> str:
    if round(abs(amount), decimals) == 0:
        return ""
    if amount < 0:
        return "-"
    return "+" if signed else ""


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"expected a date, got {value!r}")


def format_value(
    value: object, kind: str, lang: str, *, decimals: int = 2, signed: bool = False
) -> str:
    """Render ``value`` of ``kind`` for ``lang`` ('vi' or 'en'); ``None`` and NaN give '—'.

    ``pct`` takes a fraction (0.0123 -> 1,23%), ``pp`` percentage points already in percent
    units, ``vnd`` an amount in VND scaled to tỷ/bn or triệu/m, ``price`` and ``int`` ignore
    ``decimals``.  Negatives always carry '-'; ``signed`` adds '+' to positives.  A value that
    rounds to zero carries no sign.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown fact kind {kind!r}; use one of {KINDS}")
    if lang not in LANGS:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    if value is None:
        return "—"
    if kind == "text":
        return str(value)
    if kind == "date":
        day = _as_date(value)
        if lang == "vi":
            return f"{day.day:02d}/{day.month:02d}/{day.year}"
        return f"{day.day} {_EN_MONTHS[day.month - 1]} {day.year}"
    amount = _number(value)
    if amount is None:
        return "—"
    if kind == "pct":
        amount *= 100
        return f"{_sign(amount, decimals, signed)}{_digits(amount, decimals, lang)}%"
    if kind == "pp":
        sign = _sign(amount, decimals, signed)
        unit = "điểm %" if lang == "vi" else "pp"
        return f"{sign}{_digits(amount, decimals, lang)} {unit}"
    if kind in ("int", "price"):
        return f"{_sign(amount, 0, signed)}{_digits(amount, 0, lang)}"
    if kind == "vnd":
        return _format_vnd(amount, lang, decimals, signed)
    return f"{_sign(amount, decimals, signed)}{_digits(amount, decimals, lang)}"


def _format_vnd(amount: float, lang: str, decimals: int, signed: bool) -> str:
    magnitude = abs(amount)
    if magnitude >= 1e9:
        scaled, vi_unit, en_unit = amount / 1e9, " tỷ đồng", "bn"
    elif magnitude >= 1e6:
        scaled, vi_unit, en_unit = amount / 1e6, " triệu đồng", "m"
    else:
        scaled, vi_unit, en_unit, decimals = amount, " đồng", "", 0
    body = f"{_sign(scaled, decimals, signed)}{_digits(scaled, decimals, lang)}"
    return f"{body}{vi_unit}" if lang == "vi" else f"VND {body}{en_unit}"


def _encode(value: object) -> object:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _decode(value: object) -> object:
    if isinstance(value, str):
        if _DATE_RE.match(value):
            try:
                return date.fromisoformat(value)
            except ValueError:
                return value
        if _DATETIME_RE.match(value):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
    return value


@dataclass
class FactSheet:
    """Typed facts plus supporting tables, notes and provenance for one piece of work."""

    kind: str
    as_of: date
    title_vi: str
    title_en: str
    facts: dict[str, Fact] = field(default_factory=dict)
    tables: dict[str, Table] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def add(
        self,
        key: str,
        value: float | int | str | date | None,
        kind: str,
        *,
        label_vi: str = "",
        label_en: str = "",
        decimals: int = 2,
    ) -> None:
        """Register a fact; ``ValueError`` on a duplicate key or an unknown kind."""
        if kind not in KINDS:
            raise ValueError(f"unknown fact kind {kind!r}; use one of {KINDS}")
        if key in self.facts:
            raise ValueError(f"duplicate fact key {key!r}")
        self.facts[key] = Fact(key, value, kind, label_vi, label_en, decimals)

    def _fact(self, key: str) -> Fact:
        try:
            return self.facts[key]
        except KeyError:
            raise KeyError(f"unknown fact key {key!r}") from None

    def fmt(self, key: str, lang: str, *, signed: bool = False) -> str:
        """Format fact ``key`` for ``lang``; ``KeyError`` naming the key when unknown."""
        fact = self._fact(key)
        return format_value(fact.value, fact.kind, lang, decimals=fact.decimals, signed=signed)

    def value(self, key: str) -> Any:
        return self._fact(key).value

    def allowed_numbers(self, lang: str) -> set[str]:
        """Every string a number may take in ``lang`` text: formatted facts (plain, signed, and
        the unsigned magnitude of negatives), their bare numeric parts, and the as-of date."""
        allowed: set[str] = set()

        def add_text(text: str) -> None:
            allowed.add(text)
            allowed.update(number_tokens(text))

        def add_date(day: date) -> None:
            add_text(format_value(day, "date", lang))
            allowed.update({str(day.day), f"{day.day:02d}", str(day.month)})
            allowed.update({f"{day.month:02d}", str(day.year), day.isoformat()})

        add_date(self.as_of)
        for fact in self.facts.values():
            if fact.value is None:
                continue
            if fact.kind == "text":
                add_text(str(fact.value))
            elif fact.kind == "date":
                add_date(_as_date(fact.value))
            else:
                amount = _number(fact.value)
                if amount is None:
                    continue
                for candidate, signed in ((amount, False), (amount, True), (abs(amount), False)):
                    add_text(
                        format_value(
                            candidate, fact.kind, lang, decimals=fact.decimals, signed=signed
                        )
                    )
        return allowed

    def to_json(self) -> dict[str, Any]:
        """JSON-ready form; dates ISO strings, tables as ``{name: {column: [cells]}}``."""
        return {
            "kind": self.kind,
            "as_of": self.as_of.isoformat(),
            "title_vi": self.title_vi,
            "title_en": self.title_en,
            "facts": {
                key: {
                    "value": _encode(fact.value),
                    "kind": fact.kind,
                    "label_vi": fact.label_vi,
                    "label_en": fact.label_en,
                    "decimals": fact.decimals,
                }
                for key, fact in self.facts.items()
            },
            "tables": {
                name: {col: [_encode(cell) for cell in table[col]] for col in table.columns}
                for name, table in self.tables.items()
            },
            "notes": list(self.notes),
            "provenance": json.loads(json.dumps(self.provenance, default=str)),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> FactSheet:
        facts: dict[str, Fact] = {}
        for key, raw in data["facts"].items():
            value = raw["value"]
            if raw["kind"] == "date" and isinstance(value, str):
                value = date.fromisoformat(value)
            facts[key] = Fact(
                key,
                value,
                raw["kind"],
                raw.get("label_vi", ""),
                raw.get("label_en", ""),
                raw.get("decimals", 2),
            )
        tables = {
            name: Table(
                {col: [_decode(cell) for cell in cells] for col, cells in cols.items()}, name=name
            )
            for name, cols in data.get("tables", {}).items()
        }
        return cls(
            kind=data["kind"],
            as_of=date.fromisoformat(data["as_of"]),
            title_vi=data["title_vi"],
            title_en=data["title_en"],
            facts=facts,
            tables=tables,
            notes=list(data.get("notes", [])),
            provenance=dict(data.get("provenance", {})),
        )

    def sha256(self) -> str:
        """SHA-256 of the canonical JSON (sorted keys, compact, UTF-8)."""
        canonical = json.dumps(
            self.to_json(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
