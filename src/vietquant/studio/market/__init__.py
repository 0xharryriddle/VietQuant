"""Daily post-session market report: facts, X threads (vi/en), article and charts.

Everything is computed from ``dataset.until(as_of)``, so facts at day D never see later rows.
Numbers in the text come only from the :class:`~vietquant.studio.facts.FactSheet` built by
:func:`market_facts`; the content is descriptive statistics, never advice on any symbol.

Fact keys (``kind``).  Optional groups are ``None`` when the dataset lacks the input.

* ``as_of`` (date), ``index_name`` (text), ``n_stocks`` (int, stocks with a 1-day return),
  ``n_sessions`` (int, sessions in the dataset up to ``as_of``).
* Window constants for prose: ``win_5``, ``win_20``, ``win_60`` (int).
* Index: ``index_close`` (number), ``index_ret_1d`` / ``index_ret_5d`` / ``index_ret_20d`` (pct).
* Breadth (from the panel, close vs. reference price): ``advances``, ``declines``,
  ``unchanged`` (int), ``advance_share`` (pct of ``n_stocks``).
* Limit hits (close == ceiling / floor): ``ceiling_total``, ``ceiling_hose``, ``ceiling_hnx``,
  ``ceiling_upcom``, ``floor_total``, ``floor_hose``, ``floor_hnx``, ``floor_upcom`` (int).
* Trend: ``pct_above_ma20`` / ``pct_above_ma50`` / ``pct_above_ma200`` (pct of stocks whose
  adjusted close is above its simple moving average of that many sessions; only stocks with
  enough history count), ``new_highs_52w`` / ``new_lows_52w`` (int; adjusted close equals the
  max / min of the last 252 sessions; only stocks with a full 252-session history count) and
  ``n_52w_eligible`` (int).
* Liquidity: ``value_total`` (vnd, matched value), ``value_ratio_20d`` (ratio to the mean of the
  prior 20 sessions' totals).
* Foreign flow (net = buy - sell value): ``foreign_net_today``, ``foreign_net_5d`` (vnd);
  ``fbuy1..3_symbol`` (text) / ``fbuy1..3_value`` (vnd) for the largest net buyers and
  ``fsell1..3_symbol`` / ``fsell1..3_value`` for the largest net sellers (data, not advice).
* Sectors (median 1-day return of stocks, sectors with at least 3 stocks):
  ``n_sectors`` (int), ``sector_best1..3_name`` (text) / ``sector_best1..3_ret`` (pct) and
  ``sector_worst1..3_name`` / ``sector_worst1..3_ret``.
* Risk: ``vol_20d`` (pct, annualised 20-session realised volatility of the index),
  ``vol_percentile`` (pct, share of the last 252 sessions' 20-day vols at or below today's),
  ``dispersion`` (pct, cross-sectional sample std of 1-day stock returns), ``stock_median_ret``.
* Regime (two-state online statistical jump model from :func:`vietquant.regimes.jump_regimes`,
  centroids fitted on index history up to ``as_of`` only): ``regime_state`` (int, 1 =
  turbulent), ``regime_vi`` / ``regime_en`` (text), ``regime_spell`` (int sessions in the
  current state), ``regime_turb_share_60`` (pct of the last 60 sessions flagged turbulent).
  Skipped with a note when the history is too short.
Context for takeaway titles (``int`` unless noted; ``None`` when the history is too short):
``win_252`` (int); ``breadth_best_sessions`` / ``breadth_worst_sessions`` (number of prior
sessions in a row whose advancers-minus-decliners was not better / not worse than today's),
``value_high_sessions`` / ``value_low_sessions`` (same for matched value),
``foreign_buy_streak`` / ``foreign_sell_streak`` (sessions in a row of foreign net buying /
selling ending today; ``None`` when today is the other side), ``index_dd_252`` (pct, index close
versus its highest close of the last 252 sessions, 0 at a high).

Index points (estimated): ``index_points_1d`` (number, index close minus the previous close) and
the estimated contribution of each member stock: previous-day (reference price x listed shares)
weights of the index's venue members (``VNINDEX`` -> HOSE, ``HNXINDEX`` -> HNX, ``UPCOMINDEX`` ->
UPCOM), times the stock's 1-day return, scaled so that the contributions sum exactly to
``index_points_1d``.  ``contrib_up1..5_symbol`` / ``contrib_up1..5_points`` (largest positive)
and ``contrib_down1..5_symbol`` / ``contrib_down1..5_points`` (largest negative, most negative
first), ``contrib_n`` (int, members used).  Skipped with a note when ``listed_shares`` is
missing, the venue index is not defined, or the estimate and the index move disagree in sign.
It is an estimate: the real index uses free-float weights.

Tables: ``sector_returns`` (sector, median_return, n_stocks), ``foreign_top`` (side, rank,
symbol, net_value), ``breadth_history`` (last 60 sessions: date, advances, declines, unchanged,
net, ceilings, floors), ``foreign_history`` (last 20 sessions: date, net_value),
``above_ma_history`` (last 252 sessions: date, pct_above_ma20/50/200) and ``index_regime``
(last 252 sessions: date, close, state).
``contributions`` (symbol, points, ret: every member used, best first).

Images are referenced in threads as ``[ảnh: breadth (vi)]`` / ``[image: breadth (en)]``; every
language gets its own chart set, ``charts/<name>.<lang>.png`` (:func:`chart_name`).
``market_map`` and ``contributions`` are the new X charts (treemap and ranked bars); the daily
bundle also carries a TikTok photo carousel per language (:func:`market_carousels`).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from vietquant.studio.bundle import write_bundle
from vietquant.studio.market.compute import (
    BREADTH_DAYS,
    CHART_NAMES,
    CONTRIB_RATIO,
    CONTRIB_TOP,
    FOREIGN_DAYS,
    HISTORY_DAYS,
    INDEX_VENUE,
    MA_WINDOWS,
    MAP_MAX_TILES,
    MIN_SECTOR_STOCKS,
    RANK_MIN,
    VENUES,
    WINDOW_52W,
    chart_name,
    market_facts,
)
from vietquant.studio.market.render import market_carousels, market_charts
from vietquant.studio.market.text import market_article, market_posts, market_titles
from vietquant.studio.textcheck import finalize_thread
from vietquant.studio.writer import Draft

if TYPE_CHECKING:
    from vietquant.studio.llm import LLMConfig
    from vietquant.studio.panel import MarketDataset

__all__ = [
    "BREADTH_DAYS",
    "CHART_NAMES",
    "CONTRIB_RATIO",
    "CONTRIB_TOP",
    "FOREIGN_DAYS",
    "HISTORY_DAYS",
    "INDEX_VENUE",
    "MA_WINDOWS",
    "MAP_MAX_TILES",
    "MIN_SECTOR_STOCKS",
    "RANK_MIN",
    "VENUES",
    "WINDOW_52W",
    "build_market_report",
    "chart_name",
    "market_article",
    "market_carousels",
    "market_charts",
    "market_facts",
    "market_posts",
    "market_titles",
]


def build_market_report(
    dataset: MarketDataset,
    out_dir: str | Path,
    *,
    as_of: date | None = None,
    langs: Sequence[str] = ("vi", "en"),
    llm: LLMConfig | None = None,
    brand: str = "VietQuant",
) -> Path:
    """Write the daily market bundle (threads, articles, charts, facts) and return its path.

    Without matplotlib the report is written without charts and a note in ``facts.json`` says
    so; the articles show only the method notes of their own language.  With ``llm``
    each thread goes through :func:`vietquant.studio.llm.polish`; rejected rewrites keep the
    template draft and are recorded in ``sheet.notes``.
    """
    sheet = market_facts(dataset, as_of)
    charts: dict[str, bytes] = {}
    carousels: dict = {}
    try:
        charts = market_charts(dataset, sheet, brand=brand, langs=tuple(langs))
        carousels = market_carousels(dataset, sheet, brand=brand, langs=tuple(langs))
    except ImportError as exc:
        sheet.notes.append(f"Images skipped: {exc}")
    images = sorted({name.split(".")[0] for name in charts})
    threads: dict[str, list[str]] = {}
    for lang in langs:
        draft = market_posts(sheet, lang, images=images)
        if llm is None:
            threads[lang] = finalize_thread(draft, lang, sheet)
        else:
            from vietquant.studio.llm import polish

            threads[lang], llm_notes = polish(draft, sheet, lang, llm)
            sheet.notes.extend(f"LLM ({lang}): {note}" for note in llm_notes)
    articles = {lang: market_article(sheet, lang, charts=images) for lang in langs}
    return write_bundle(
        out_dir, sheet, Draft(threads, articles), charts=charts, carousels=carousels
    )
