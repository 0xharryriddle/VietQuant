"""Studio history report: hand-checked drawdown episodes, monthly compounding, causality, bundle."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import pytest

from vietquant.studio import history as history_mod
from vietquant.studio.bundle import verify_bundle
from vietquant.studio.history import (
    build_history_report,
    drawdown_episodes,
    history_article,
    history_facts,
    history_posts,
    monthly_returns,
)
from vietquant.studio.panel import PANEL_COLUMNS, MarketDataset, demo_dataset
from vietquant.studio.textcheck import finalize_thread
from vietquant.tables import Table

PATH = [100, 105, 110, 100, 90, 95, 108, 110, 112, 99, 95, 98, 97]


def _days(n: int, start: date = date(2025, 1, 6)) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _crafted(closes: list[float] = PATH, source: str = "synthetic") -> MarketDataset:
    days = _days(len(closes))
    panel_rows = [
        {
            **{c: None for c in PANEL_COLUMNS},
            "date": d,
            "symbol": "AAA",
            "venue": "HOSE",
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "volume": 1.0,
        }
        for d in days
    ]
    index_rows = [
        {"date": d, "index": "VNINDEX", "close": float(c)}
        for d, c in zip(days, closes, strict=True)
    ]
    return MarketDataset(
        Table.from_rows(panel_rows, PANEL_COLUMNS, name="panel"),
        Table.from_rows(index_rows, ("date", "index", "close"), name="indices"),
        {"source": source},
    )


@pytest.fixture(scope="module")
def demo() -> MarketDataset:
    return demo_dataset(seed=3, symbols=12, days=400)


def test_episodes_hand_checked_with_unrecovered_tail() -> None:
    days = _days(len(PATH))
    first, second = drawdown_episodes(days, PATH, 0.10)
    assert (first.peak_date, first.trough_date, first.recovered_date) == (days[2], days[4], days[7])
    assert first.depth == pytest.approx(90 / 110 - 1)
    assert (first.to_trough, first.to_recover) == (2, 3)
    assert (second.peak_date, second.trough_date) == (days[8], days[10])
    assert second.depth == pytest.approx(95 / 112 - 1)
    assert (second.to_trough, second.to_recover, second.recovered_date) == (2, None, None)
    # the threshold filters episodes
    assert len(drawdown_episodes(days, PATH, 0.16)) == 1
    assert drawdown_episodes(days, PATH, 0.20) == []
    with pytest.raises(ValueError):
        drawdown_episodes(days, PATH, 0.0)


def test_monthly_returns_match_daily_compounding(demo: MarketDataset) -> None:
    from vietquant.studio.history import _series

    series = _series(demo, "VNINDEX", None)
    dates = [d for d, _ in series]
    closes = [c for _, c in series]
    growth: dict[tuple[int, int], float] = defaultdict(lambda: 1.0)
    for i in range(1, len(closes)):
        growth[(dates[i].year, dates[i].month)] *= closes[i] / closes[i - 1]
    first = (dates[0].year, dates[0].month)
    got = monthly_returns(dates, closes)
    assert first not in {(y, m) for y, m, _ in got}
    for year, month, value in got:
        assert value == pytest.approx(growth[(year, month)] - 1.0, rel=1e-9, abs=1e-12)
    sheet = history_facts(demo)
    by_year: dict[int, float] = defaultdict(lambda: 1.0)
    for year, _, value in got:
        by_year[year] *= 1.0 + value
    for n in range(1, int(sheet.value("years_n")) + 1):
        year = int(sheet.value(f"yr{n}_label"))
        assert sheet.value(f"yr{n}_return") == pytest.approx(by_year[year] - 1.0)


def test_crafted_facts() -> None:
    sheet = history_facts(_crafted(), threshold=0.10)
    assert sheet.kind == "history"
    assert sheet.value("ep_count") == 2
    assert sheet.value("ep1_depth") == pytest.approx(90 / 110 - 1)
    assert sheet.value("ep2_to_recover") is None
    assert sheet.value("ep_deepest_depth") == pytest.approx(90 / 110 - 1)
    assert sheet.value("ep_recovered_n") == 1
    assert sheet.value("ep_median_recover") == 3
    assert sheet.value("dd_current") == pytest.approx(97 / 112 - 1)
    assert sheet.value("peak_close") == 112
    assert sheet.value("sessions_since_peak") == 4
    days = _days(len(PATH))
    assert sheet.value("peak_date") == days[8]
    assert sheet.value("up1_move") == pytest.approx(108 / 95 - 1)
    assert sheet.value("up1_date") == days[6]
    assert sheet.value("down1_move") == pytest.approx(99 / 112 - 1)
    moves = [PATH[i] / PATH[i - 1] - 1 for i in range(1, len(PATH))]
    assert sheet.value("up_share") == pytest.approx(sum(m > 0 for m in moves) / len(moves))
    assert sheet.value("avg_move") == pytest.approx(sum(moves) / len(moves))
    assert sheet.provenance["data_sha256"]
    assert math.isfinite(sheet.value("median_move"))


def test_as_of_selects_last_session_on_or_before() -> None:
    days = _days(len(PATH))
    sheet = history_facts(
        _crafted(), days[5] + timedelta(days=1) if days[5].weekday() < 4 else days[5]
    )
    assert sheet.as_of <= days[6]
    assert sheet.value("sessions") == [d <= sheet.as_of for d in days].count(True)
    with pytest.raises(ValueError):
        history_facts(_crafted(), days[0] - timedelta(days=30))


def test_causality_later_rows_are_ignored(demo: MarketDataset) -> None:
    days = demo.dates()
    cut = days[250]
    base = history_facts(demo, cut)
    idx = demo.indices
    altered_rows = [
        {**row, "close": row["close"] * 0.1 if row["date"] > cut else row["close"]}
        for row in idx.rows()
    ]
    altered = MarketDataset(
        demo.panel, Table.from_rows(altered_rows, idx.columns, name="indices"), demo.meta
    )
    again = history_facts(altered, cut)
    assert again.to_json() == base.to_json()
    assert base.as_of == cut


def test_threads_finalize_in_both_languages(demo: MarketDataset) -> None:
    for dataset, kw in ((demo, {}), (_crafted(), {}), (demo, {"threshold": 0.9})):
        sheet = history_facts(dataset, **kw)
        for lang in ("vi", "en"):
            posts = finalize_thread(history_posts(sheet, lang), lang, sheet)
            assert 4 <= len(posts) <= 8
            assert "mô phỏng" in posts[0] if lang == "vi" else "Synthetic" in posts[0]


def test_no_episode_wording(demo: MarketDataset) -> None:
    sheet = history_facts(demo, threshold=0.9)
    assert sheet.value("ep_count") == 0
    assert "ep_deepest_depth" not in sheet.facts
    assert "chưa có đợt giảm" in history_posts(sheet, "vi")[0]


def test_articles_pass_verification_via_report_without_images(
    demo: MarketDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> dict:
        raise ImportError("pip install 'vietquant-agents[studio]'")

    monkeypatch.setattr(history_mod, "history_charts", boom)
    root = build_history_report(demo, tmp_path / "h")
    assert verify_bundle(root) == []
    assert not (root / "charts").exists()
    assert "Images skipped" in (root / "facts.json").read_text(encoding="utf-8")
    assert "Images skipped" not in (root / "article.en.md").read_text(encoding="utf-8")
    assert "[ảnh:" not in (root / "thread.vi.txt").read_text(encoding="utf-8")
    assert "|" in history_article(history_facts(demo), "en")


def test_bundle_with_images_and_carousel_verifies(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    dataset = demo_dataset(seed=3, symbols=12, days=500)
    root = build_history_report(dataset, tmp_path / "h", threshold=0.08)
    assert verify_bundle(root) == []
    for lang in ("vi", "en"):
        for base in history_mod.CHART_NAMES:
            assert (root / "charts" / f"{base}.{lang}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        files = sorted(p.name for p in (root / "carousel" / lang).glob("*.jpg"))
        assert len(files) >= 5 and files[0].startswith("01-")
        assert (root / f"caption.{lang}.txt").exists()
