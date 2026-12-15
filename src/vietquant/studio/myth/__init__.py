"""Myth checks ("Kiểm chứng huyền thoại"): test popular Vietnamese trading beliefs honestly.

Each :class:`Myth` is a claim plus a signal that flags symbols at the close of day ``t`` using only
data up to ``t``.  :func:`run_myth` turns the flags into trades under Vietnamese market rules and
asks whether they beat entries chosen at random on the same days.

Trade model (per flagged symbol and day ``t``):

* **Entry** at the *next* session's open ``e``.  When that open equals (or exceeds) the ceiling the
  order sits in the limit-up queue and is counted **unfilled** (``unfilled``), not traded.
* **T+2**: shares can be sold only from the third session, so the earliest exit is the close of the
  ``hold``-th session *counting the entry day*; ``hold >= 3``, default 5.
* **Floor exit rolls**: if the exit close equals the floor nobody can sell, so the exit rolls to the
  next session's close (repeatedly; counted in ``floor_rolls``).  A trade that cannot exit before the
  data ends is ``unresolved`` and excluded.
* **Costs**: ``vietquant.markets.vn.EQUITY_FEES`` (commission both sides, personal income tax on
  sales): ``net = gross * (1 - sell_cost) / (1 + buy_cost) - 1`` with ``buy_cost`` = commission and
  ``sell_cost`` = commission + sale tax.  ``min_commission`` and ``per_contract`` are zero for equities.

Corporate actions: signals that need price *levels* (MA cross, RSI, breakouts) use
:func:`vietquant.studio.panel.adjusted_closes` (ref-chained).  Trade returns use the actual traded
open and close and chain day-to-day moves as ``close_k / ref_k`` (ref = exchange reference price, which
exchanges already adjust on ex-rights days; previous close when absent), so a dividend ex-date
never shows up as a fake loss.  Dividend cash itself is not credited (conservative).  Ceiling/floor
flags compare the actual close with the exchange band.

Statistics: mean/median net return per trade, hit rate, excess over the same-day equal-weight
universe of *all* fillable entries on that signal date (same rules and costs); a date-clustered t-stat
(average per signal date, then t over dates); a cluster block-bootstrap CI of the per-trade mean
(blocks of dates, length ``hold``); a same-date random-entry permutation p-value (two-sided, ``n_random``
draws with the same number of entries per signal date); Benjamini-Hochberg q-values across a
:func:`run_myths` batch; the daily equal-weight signal portfolio (net of costs) with Sharpe, PSR and
DSR from :mod:`vietquant.analytics` (Sharpe measured over sessions with at least one open position;
DSR uses ``n_trials`` = myths tested and the null Sharpe variance ``1 / (n - 1)``) and a yearly
breakdown.  The raw next-session close-to-close return addresses the literal claim; it is labelled
non-tradable (it needs buying at the signal close and T+2 forbids the matching sale).

Honest limits: overlapping holds make trades dependent (the clustering by date and the block
bootstrap only partly repair that); no market impact, queue position or slippage; a symbol's "next
session" is its own next row, so suspended days are skipped; fills at the open assume a limit order
at the opening price is matched.  Signals are flagged on the exact rows in the dataset: a
custom ``Myth`` that only supplies ``signal`` is evaluated with ``dataset.until(day)`` per day
(correct but slow, quadratic); built-ins supply an O(T) vectorised ``flags``.
"""

# ruff: noqa: E501  (bilingual post/article templates and fact labels read best unwrapped)
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vietquant.studio.bundle import write_bundle
from vietquant.studio.llm import LLMConfig, polish
from vietquant.studio.myth.facts import myth_facts
from vietquant.studio.myth.render import myth_carousel, myth_carousels, myth_charts
from vietquant.studio.myth.run import (
    ALPHA,
    CI_BLOCK_BOOT,
    DAILY_COLUMNS,
    MIN_FILLS,
    MIN_HOLD,
    TRADE_COLUMNS,
    MythResult,
    run_myth,
    run_myths,
)
from vietquant.studio.myth.signals import MYTHS, FlagFn, Myth
from vietquant.studio.myth.text import myth_article, myth_posts
from vietquant.studio.panel import MarketDataset
from vietquant.studio.textcheck import finalize_thread
from vietquant.studio.writer import Draft

__all__ = [
    "ALPHA",
    "CI_BLOCK_BOOT",
    "DAILY_COLUMNS",
    "FlagFn",
    "MIN_FILLS",
    "MIN_HOLD",
    "MYTHS",
    "Myth",
    "MythResult",
    "TRADE_COLUMNS",
    "build_myth_report",
    "myth_article",
    "myth_carousel",
    "myth_carousels",
    "myth_charts",
    "myth_facts",
    "myth_posts",
    "run_myth",
    "run_myths",
]


def build_myth_report(
    dataset: MarketDataset,
    name: str | Myth,
    out_dir: str | Path,
    *,
    langs: Sequence[str] = ("vi", "en"),
    llm: LLMConfig | None = None,
    brand: str = "VietQuant",
    **run_kw: Any,
) -> Path:
    """Run a myth, then write a verified bundle (threads, articles, charts, trades and daily CSV).

    Without matplotlib charts are skipped, with a note in the method block.
    """
    result = run_myth(dataset, name, **run_kw)
    sheet = myth_facts(result, dataset)
    try:
        charts = myth_charts(result, sheet, brand=brand, langs=langs)
        carousels = myth_carousels(result, sheet, brand=brand, langs=langs)
    except ImportError as exc:
        charts, carousels = {}, {}
        sheet.notes.append(f"Images skipped: {exc}")
    sheet.provenance["charts"] = sorted(charts)
    threads: dict[str, list[str]] = {}
    for lang in langs:
        draft = myth_posts(sheet, lang)
        if llm is None:
            threads[lang] = finalize_thread(draft, lang, sheet)
        else:
            threads[lang], notes = polish(draft, sheet, lang, llm)
            sheet.notes.extend(f"LLM ({lang}): {note}" for note in notes)
    articles = {lang: myth_article(sheet, lang) for lang in langs}
    files = {
        "trades.csv": result.trades.to_csv() or "",
        "daily.csv": result.daily.to_csv() or "",
    }
    return write_bundle(
        out_dir, sheet, Draft(threads, articles), charts=charts, carousels=carousels, files=files
    )
