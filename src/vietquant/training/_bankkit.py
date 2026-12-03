"""Formatting and key helpers shared by the exercise bank modules (private)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from vietquant.studio.facts import format_value
from vietquant.training.records import Answer


def t(lang: str, en: str, vi: str) -> str:
    """Pick the English or Vietnamese text."""
    return vi if lang == "vi" else en


def num(value: float, lang: str, decimals: int = 2, *, signed: bool = False) -> str:
    return format_value(value, "number", lang, decimals=decimals, signed=signed)


def pct(value: float, lang: str, decimals: int = 2, *, signed: bool = False) -> str:
    """A fraction shown as a percentage (0.0123 -> 1.23%)."""
    return format_value(value, "pct", lang, decimals=decimals, signed=signed)


def whole(value: float, lang: str) -> str:
    return format_value(value, "int", lang)


def vnd(value: float, lang: str) -> str:
    """Whole VND amount with its unit."""
    return f"{whole(value, lang)} {t(lang, 'VND', 'đồng')}"


def day(value: date, lang: str) -> str:
    return format_value(value, "date", lang)


def pct_list(values: Sequence[float], lang: str, decimals: int = 2) -> str:
    sep = "; " if lang == "vi" else ", "
    return sep.join(pct(v, lang, decimals, signed=True) for v in values)


def num_list(values: Sequence[float], lang: str, decimals: int = 2) -> str:
    sep = "; " if lang == "vi" else ", "
    return sep.join(num(v, lang, decimals) for v in values)


def number_key(value: float, decimals: int, *, percent: bool = False, unit: str = "") -> Answer:
    """Key for a number shown with ``decimals`` places (of percent when ``percent``)."""
    scale = 0.01 if percent else 1.0
    return Answer(
        "number",
        float(value),
        rel=0.0,
        abs_tol=0.51 * 10.0**-decimals * scale + 1e-12,
        unit="fraction" if percent else unit,
    )


def returns(rng, n: int, mu: float, sigma: float, decimals: int = 4) -> list[float]:
    """Gaussian returns rounded to ``decimals`` (the precision the question shows)."""
    return [round(rng.gauss(mu, sigma), decimals) for _ in range(n)]
