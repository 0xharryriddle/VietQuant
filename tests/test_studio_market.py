from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from vietquant.studio import market
from vietquant.studio.bundle import verify_bundle
from vietquant.studio.market import compute
from vietquant.studio.panel import PANEL_COLUMNS, MarketDataset, demo_dataset
from vietquant.studio.textcheck import finalize_thread
from vietquant.tables import Table

DAYS = [date(2026, 3, 2) + timedelta(days=i) for i in range(5)]  # Mon..Fri


def _panel_row(
    day, symbol, venue, close, ref, *, ceiling=None, floor=None, sector="Banks", buy=None, sell=None
):
    row = dict.fromkeys(PANEL_COLUMNS)
    row.update(
        date=day,
        symbol=symbol,
        venue=venue,
        open=close,
        high=close,
        low=close,
        close=close,
        volume=1000.0,
        value=close * 1000.0,
        ref=ref,
        ceiling=ceiling,
        floor=floor,
        sector=sector,
        foreign_buy_value=buy,
        foreign_sell_value=sell,
    )
    return row


def tiny_dataset() -> MarketDataset:
    """Five sessions, five stocks; the last session is hand-checkable.

    Last session (ref -> close): AAA 100 -> 107 (HOSE ceiling), BBB 100 -> 93 (HOSE floor),
    CCC 100 -> 100 (flat), DDD 100 -> 105 (HNX up), EEE 100 -> 90 (HNX floor).
    """
    rows = []
    # Four earlier sessions: all stocks flat at 100 except AAA climbing 1 per day.
    for i, day in enumerate(DAYS[:4]):
        for sym, venue in (
            ("AAA", "HOSE"),
            ("BBB", "HOSE"),
            ("CCC", "HOSE"),
            ("DDD", "HNX"),
            ("EEE", "HNX"),
        ):
            close = 99.0 + i if sym == "AAA" else 100.0
            ref = 99.0 + i - 1 if sym == "AAA" else 100.0
            rows.append(
                _panel_row(day, sym, venue, close, ref, ceiling=close * 1.1, floor=close * 0.9)
            )
    last = DAYS[4]
    spec = [
        ("AAA", "HOSE", 107.0, 100.0, 107.0, 93.0),
        ("BBB", "HOSE", 93.0, 100.0, 107.0, 93.0),
        ("CCC", "HOSE", 100.0, 100.0, 107.0, 93.0),
        ("DDD", "HNX", 105.0, 100.0, 110.0, 90.0),
        ("EEE", "HNX", 90.0, 100.0, 110.0, 90.0),
    ]
    for sym, venue, close, ref, ceiling, floor in spec:
        rows.append(_panel_row(last, sym, venue, close, ref, ceiling=ceiling, floor=floor))
    panel = Table.from_rows(rows, list(PANEL_COLUMNS), name="panel")
    index_rows = [
        {"date": d, "index": "VNINDEX", "close": 1000.0 + 10 * i} for i, d in enumerate(DAYS)
    ]
    indices = Table.from_rows(index_rows, ["date", "index", "close"], name="indices")
    return MarketDataset(panel, indices, {"source": "test"})


def test_tiny_breadth_and_limits():
    sheet = market.market_facts(tiny_dataset())
    assert sheet.as_of == DAYS[4]
    assert sheet.value("advances") == 2  # AAA, DDD
    assert sheet.value("declines") == 2  # BBB, EEE
    assert sheet.value("unchanged") == 1  # CCC
    assert sheet.value("n_stocks") == 5
    assert sheet.value("advance_share") == pytest.approx(0.4)
    assert sheet.value("ceiling_total") == 1
    assert sheet.value("ceiling_hose") == 1
    assert sheet.value("ceiling_hnx") == 0
    assert sheet.value("floor_total") == 2
    assert sheet.value("floor_hose") == 1
    assert sheet.value("floor_hnx") == 1
    assert sheet.value("floor_upcom") == 0
    assert sheet.value("index_close") == 1040.0
    assert sheet.value("index_ret_1d") == pytest.approx(1040 / 1030 - 1)
    assert sheet.value("index_ret_5d") is None  # only five index rows
    assert sheet.value("index_ret_20d") is None
    assert sheet.value("pct_above_ma200") is None  # not enough history


def test_tiny_pct_above_ma():
    sheet = market.market_facts(tiny_dataset())
    # MA20 needs 20 sessions: none eligible.  Check MA windows through the helper on a 3-day case.
    assert sheet.value("pct_above_ma20") is None
    series = {
        "UP": [(DAYS[0], 1.0), (DAYS[1], 2.0), (DAYS[2], 3.0)],  # 3 > mean(1,2,3)=2
        "DOWN": [(DAYS[0], 3.0), (DAYS[1], 2.0), (DAYS[2], 1.0)],  # 1 < 2
        "FLAT": [(DAYS[0], 2.0), (DAYS[1], 2.0), (DAYS[2], 2.0)],  # equal: not above
    }
    old = compute.MA_WINDOWS
    compute.MA_WINDOWS = (3,)
    try:
        out = compute._ma_above(series, {DAYS[2]}, DAYS[2])
    finally:
        compute.MA_WINDOWS = old
    assert out[3][DAYS[2]] == [1, 3]


def test_demo_trend_counts_match_exact_arithmetic():
    from fractions import Fraction

    data = demo_dataset()
    sheet = market.market_facts(data)
    rows: dict[str, list[dict]] = {}
    for row in data.panel.rows():
        rows.setdefault(row["symbol"], []).append(row)
    above = {20: [0, 0], 50: [0, 0], 200: [0, 0]}
    highs = lows = 0
    for items in rows.values():
        items.sort(key=lambda r: r["date"])
        if items[-1]["date"] != sheet.as_of:
            continue
        level = [Fraction(items[0]["close"])]  # exact close / ref chain
        for prev, row in zip(items, items[1:], strict=False):
            base = Fraction(row["ref"]) if row["ref"] else Fraction(prev["close"])
            level.append(level[-1] * Fraction(row["close"]) / base)
        for w, slot in above.items():
            if len(level) >= w:
                slot[1] += 1
                slot[0] += level[-1] > sum(level[-w:]) / w
        year = level[-252:]
        if len(level) >= 252 and max(year) != min(year):
            highs += year[-1] == max(year)
            lows += year[-1] == min(year)
    for w, (n_above, eligible) in above.items():
        assert sheet.value(f"pct_above_ma{w}") == pytest.approx(n_above / eligible, abs=1e-12)
    assert sheet.value("pct_above_ma20") == pytest.approx(31 / 60)  # UNV, flat, is not above
    assert (sheet.value("new_highs_52w"), sheet.value("new_lows_52w")) == (highs, lows)


def test_a_flat_year_is_neither_a_high_nor_a_low():
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(252)]
    rows = [_panel_row(d, "FLAT", "HOSE", 100.0, 100.0) for d in days]
    data = MarketDataset(
        Table.from_rows(rows, list(PANEL_COLUMNS), name="panel"),
        Table.from_rows(
            [{"date": d, "index": "VNINDEX", "close": 1000.0} for d in days],
            ["date", "index", "close"],
            name="indices",
        ),
        {"source": "test"},
    )
    sheet = market.market_facts(data)
    assert sheet.value("n_52w_eligible") == 1
    assert (sheet.value("new_highs_52w"), sheet.value("new_lows_52w")) == (0, 0)


def test_as_of_selects_last_session_on_or_before():
    data = tiny_dataset()
    sheet = market.market_facts(data, DAYS[4] + timedelta(days=2))
    assert sheet.as_of == DAYS[4]
    earlier = market.market_facts(data, DAYS[3])
    assert earlier.as_of == DAYS[3]
    assert (earlier.value("advances"), earlier.value("declines")) == (1, 0)  # only AAA moves
    with pytest.raises(ValueError):
        market.market_facts(data, DAYS[0] - timedelta(days=1))


def _alter_after(data: MarketDataset, day: date) -> MarketDataset:
    panel = data.panel
    cols = {c: list(panel[c]) for c in panel.columns}
    for i, d in enumerate(cols["date"]):
        if d > day:
            for c in ("open", "high", "low", "close"):
                cols[c][i] = cols[c][i] * 1.05 if c != "high" else cols["high"][i] * 1.2
            cols["foreign_buy_value"][i] = (cols["foreign_buy_value"][i] or 0.0) + 1e12
    idx = data.indices
    icols = {c: list(idx[c]) for c in idx.columns}
    for i, d in enumerate(icols["date"]):
        if d > day:
            icols["close"][i] *= 0.5
    return MarketDataset(Table(cols, name="panel"), Table(icols, name="indices"), dict(data.meta))


def test_causality_on_demo():
    data = demo_dataset(symbols=20, days=330)
    day = data.dates()[-20]
    before = market.market_facts(data, day)
    after = market.market_facts(_alter_after(data, day), day)
    assert before.to_json() == after.to_json()
    assert before.sha256() == after.sha256()
    later = market.market_facts(data)
    assert later.to_json() != before.to_json()


def test_demo_facts_are_sane():
    data = demo_dataset()
    sheet = market.market_facts(data)
    assert sheet.value("advances") + sheet.value("declines") + sheet.value("unchanged") == 60
    for key in ("pct_above_ma20", "pct_above_ma50", "pct_above_ma200", "advance_share"):
        assert 0 <= sheet.value(key) <= 1
    assert sheet.value("vol_20d") > 0
    assert 0 <= sheet.value("vol_percentile") <= 1
    assert sheet.value("regime_state") in (0, 1)
    assert sheet.value("regime_vi") in ("bình ổn", "biến động cao")
    assert sheet.value("value_ratio_20d") > 0
    assert (
        sheet.value("fbuy1_value") >= sheet.value("fbuy2_value") >= sheet.value("fbuy3_value") > 0
    )
    assert (
        sheet.value("fsell1_value")
        <= sheet.value("fsell2_value")
        <= sheet.value("fsell3_value")
        < 0
    )
    assert sheet.value("sector_best1_ret") >= sheet.value("sector_best2_ret")
    assert sheet.value("sector_worst1_ret") <= sheet.value("sector_worst2_ret")
    assert len(sheet.tables["breadth_history"]) == 60
    assert len(sheet.tables["foreign_history"]) == 20
    assert len(sheet.tables["sector_returns"]) >= 3
    assert sheet.provenance["data_sha256"] == data.sha256()
    json.dumps(sheet.to_json())


def test_short_history_skips_regime_with_note():
    sheet = market.market_facts(tiny_dataset())
    assert sheet.value("regime_state") is None
    assert any("regime" in n for n in sheet.notes)


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_threads_finalize(lang):
    sheet = market.market_facts(demo_dataset())
    posts = market.market_posts(sheet, lang)
    assert 4 <= len(posts) <= 8
    assert f"[{'ảnh' if lang == 'vi' else 'image'}: summary ({lang})]" in posts[0]
    assert f"summary.{lang}" not in posts[0]  # X would link "summary.vi" (.vi is a domain)
    final = finalize_thread(posts, lang, sheet)
    assert len(final) >= len(posts)
    no_images = market.market_posts(sheet, lang, images=())
    assert not any("[ảnh" in p or "[image" in p for p in no_images)
    finalize_thread(no_images, lang, sheet)


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_tiny_threads_finalize(lang):
    sheet = market.market_facts(tiny_dataset())
    finalize_thread(market.market_posts(sheet, lang), lang, sheet)


def test_article_checks_pass():
    from vietquant.studio.textcheck import check_numbers, compliance_issues
    from vietquant.studio.writer import METHOD_MARKER

    sheet = market.market_facts(demo_dataset())
    for lang in ("vi", "en"):
        body = market.market_article(sheet, lang).split(METHOD_MARKER)[0]
        assert check_numbers(body, sheet.allowed_numbers(lang)) == []
        assert compliance_issues(body, lang) == []
        assert "charts/breadth" in body


def test_build_report_without_charts(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise ImportError("pip install 'vietquant-agents[studio]'")

    monkeypatch.setattr(market, "market_charts", boom)
    out = market.build_market_report(demo_dataset(symbols=20, days=330), tmp_path / "m")
    assert verify_bundle(out) == []
    assert not (out / "charts").exists()
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    assert any(n.startswith("Images skipped") for n in facts["notes"])
    assert "[ảnh" not in (out / "thread.vi.txt").read_text(encoding="utf-8")
    assert "charts/" not in (out / "article.en.md").read_text(encoding="utf-8")
    # the developer note stays in facts.json; each article has the notes of its language only
    en_text = (out / "article.en.md").read_text(encoding="utf-8")
    vi_text = (out / "article.vi.md").read_text(encoding="utf-8")
    assert "skipped" not in en_text + vi_text and "pip install" not in en_text + vi_text
    en = [n.removeprefix("en: ") for n in facts["notes"] if n.startswith("en: ")]
    vi = [n.removeprefix("vi: ") for n in facts["notes"] if n.startswith("vi: ")]
    assert len(en) == len(vi) >= 4
    assert all(f"- {n}\n" in en_text and n not in vi_text for n in en)
    assert all(f"- {n}\n" in vi_text and n not in en_text for n in vi)


def test_build_report_with_charts(tmp_path):
    pytest.importorskip("matplotlib")
    out = market.build_market_report(
        demo_dataset(symbols=20, days=330), tmp_path / "m", langs=("vi", "en")
    )
    assert verify_bundle(out) == []
    names = {p.name for p in (out / "charts").glob("*.png")}
    assert {"breadth.vi.png", "breadth.en.png", "index_regime.vi.png", "summary.en.png"} <= names
    assert {"market_map.vi.png", "contributions.en.png", "sectors.en.png"} <= names
    for lang in ("vi", "en"):
        slides = sorted((out / "carousel" / lang).glob("*.jpg"))
        assert 7 <= len(slides) <= 10
        assert (out / f"caption.{lang}.txt").exists()
    assert "[image: market_map (en)]" in (out / "thread.en.txt").read_text(encoding="utf-8")
    assert "[image: contributions (en)]" in (out / "thread.en.txt").read_text(encoding="utf-8")
    assert "breadth.png" not in names
    for p in (out / "charts").glob("*.png"):
        assert p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "[image: breadth (en)]" in (out / "thread.en.txt").read_text(encoding="utf-8")
    assert "[ảnh: breadth (vi)]" in (out / "thread.vi.txt").read_text(encoding="utf-8")
    assert "charts/breadth.en.png" in (out / "article.en.md").read_text(encoding="utf-8")
    assert "charts/breadth.vi.png" in (out / "article.vi.md").read_text(encoding="utf-8")


def test_build_report_single_language_and_llm_note(tmp_path, monkeypatch):
    from vietquant.studio import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "polish",
        lambda posts, sheet, lang, config: (
            finalize_thread(posts, lang, sheet),
            ["LLM rewrite unavailable, kept template draft: test"],
        ),
    )
    monkeypatch.setattr(market, "market_charts", lambda *a, **k: {})
    cfg = llm_mod.LLMConfig("http://x", "k", "m")
    out = market.build_market_report(
        demo_dataset(symbols=20, days=330), Path(tmp_path) / "m", langs=("vi",), llm=cfg
    )
    assert verify_bundle(out) == []
    assert (out / "thread.vi.txt").exists() and not (out / "thread.en.txt").exists()
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    assert any(n.startswith("LLM (vi): LLM rewrite unavailable") for n in facts["notes"])
    assert "LLM rewrite" not in (out / "article.vi.md").read_text(encoding="utf-8")


def test_synthetic_source_is_disclosed():
    from vietquant.studio.panel import MarketDataset

    demo = demo_dataset(symbols=20, days=330)
    sheet = market.market_facts(demo)
    assert "mô phỏng" in sheet.title_vi and "Synthetic" in sheet.title_en
    vi = market.market_posts(sheet, "vi")
    en = market.market_posts(sheet, "en")
    assert vi[0].startswith("[Dữ liệu mô phỏng] ")
    assert en[0].startswith("[Synthetic data] ")
    finalize_thread(vi, "vi", sheet)
    finalize_thread(en, "en", sheet)
    assert "dữ liệu mô phỏng" in market.market_article(sheet, "vi")
    assert "synthetic data" in market.market_article(sheet, "en")

    real = MarketDataset(demo.panel, demo.indices, {"source": "ssi"})
    sheet = market.market_facts(real)
    assert not market.market_posts(sheet, "vi")[0].startswith("[")
    assert "mô phỏng" not in market.market_article(sheet, "vi").split("<!-- method -->")[0]
    assert "synthetic" not in market.market_article(sheet, "en").lower().split("<!-- method -->")[0]


# --------------------------------------------------------------------------- formats additions


def _with_shares(data: MarketDataset, shares: dict[str, float]) -> MarketDataset:
    cols = {c: list(data.panel[c]) for c in data.panel.columns}
    cols["listed_shares"] = [shares[s] for s in cols["symbol"]]
    return MarketDataset(Table(cols, name="panel"), data.indices, dict(data.meta))


def test_contributions_sum_to_index_points_hand_built():
    data = _with_shares(
        tiny_dataset(), {"AAA": 3000.0, "BBB": 1000.0, "CCC": 1000.0, "DDD": 500.0, "EEE": 500.0}
    )
    sheet = market.market_facts(data)
    rows = list(sheet.tables["contributions"].rows())
    assert {r["symbol"] for r in rows} == {"AAA", "BBB", "CCC"}  # HOSE members only
    assert sum(r["points"] for r in rows) == pytest.approx(10.0)
    assert sheet.value("index_points_1d") == pytest.approx(10.0)
    # Weights .6/.2/.2 on reference prices, returns +7%/-7%/0: weighted move 2.8%, index +10/1030.
    ratio = (10.0 / 1030.0) / 0.028
    by_symbol = {r["symbol"]: r["points"] for r in rows}
    assert by_symbol["AAA"] == pytest.approx(1030 * 0.6 * 0.07 * ratio)
    assert by_symbol["BBB"] == pytest.approx(-1030 * 0.2 * 0.07 * ratio)
    assert by_symbol["CCC"] == 0.0
    assert sheet.value("contrib_up1_symbol") == "AAA"
    assert sheet.value("contrib_up2_symbol") is None
    assert sheet.value("contrib_down1_symbol") == "BBB"
    assert sheet.value("contrib_n") == 3


def test_contributions_sum_on_demo():
    sheet = market.market_facts(demo_dataset())
    total = sum(r["points"] for r in sheet.tables["contributions"].rows())
    assert total == pytest.approx(sheet.value("index_points_1d"), abs=1e-6)
    ups = [sheet.value(f"contrib_up{i}_points") for i in range(1, 6)]
    assert ups == sorted(ups, reverse=True) and ups[0] > 0
    downs = [sheet.value(f"contrib_down{i}_points") for i in range(1, 6)]
    assert downs == sorted(downs) and downs[0] < 0


def test_contributions_skipped_without_listed_shares():
    sheet = market.market_facts(tiny_dataset())
    assert sheet.value("contrib_up1_symbol") is None
    assert sheet.value("contrib_n") is None
    assert len(sheet.tables["contributions"]) == 0
    assert any("listed_shares" in n for n in sheet.notes)
    assert "contributions" not in market.market_titles(sheet, "vi")
    assert not any("ước tính" in p for p in market.market_posts(sheet, "vi"))
    finalize_thread(market.market_posts(sheet, "vi"), "vi", sheet)


def test_contributions_skipped_for_undefined_index():
    data = tiny_dataset()
    idx = data.indices
    cols = {c: list(idx[c]) for c in idx.columns}
    cols["index"] = ["VN30"] * len(cols["index"])
    other = MarketDataset(data.panel, Table(cols, name="indices"), dict(data.meta))
    sheet = market.market_facts(other, index="VN30")
    assert sheet.value("contrib_up1_symbol") is None
    assert any("VN30" in n for n in sheet.notes)


def test_map_rows_are_stocks_with_value():
    rows = compute._map_rows(tiny_dataset().panel, DAYS[4])
    assert sorted(r[0] for r in rows) == ["AAA", "BBB", "CCC", "DDD", "EEE"]
    states = {r[0]: r[4] for r in rows}
    assert states == {"AAA": "ceiling", "BBB": "floor", "CCC": "", "DDD": "", "EEE": "floor"}
    data = demo_dataset()
    day = data.dates()[-1]
    panel = data.panel
    traded = {
        s
        for d, s, v in zip(panel["date"], panel["symbol"], panel["value"], strict=True)
        if d == day and v and v > 0
    }
    assert {r[0] for r in compute._map_rows(panel, day)} == traded


def test_rank_facts_and_titles():
    from dataclasses import replace

    from vietquant.studio.textcheck import check_numbers

    sheet = market.market_facts(demo_dataset())
    assert sheet.value("win_252") == 252
    assert -1 < sheet.value("index_dd_252") <= 0
    for lang in ("vi", "en"):
        titles = market.market_titles(sheet, lang)
        assert {"cover", "market_map", "contributions", "breadth", "sectors"} <= set(titles)
        for title in titles.values():
            assert check_numbers(title, sheet.allowed_numbers(lang)) == []
    sheet.facts["breadth_best_sessions"] = replace(sheet.facts["breadth_best_sessions"], value=12)
    vi = market.market_titles(sheet, "vi")["cover"]
    en = market.market_titles(sheet, "en")["cover"]
    assert vi.endswith("độ rộng tốt nhất trong 12 phiên")
    assert en.endswith("best breadth in 12 sessions")
    sheet.facts["breadth_best_sessions"] = replace(sheet.facts["breadth_best_sessions"], value=3)
    assert "tốt nhất" not in market.market_titles(sheet, "vi")["cover"]


def test_market_run_helpers():
    assert compute._run([5.0, 1.0, 2.0, 3.0], higher=True) == 2  # 2, 1 are <= 3; 5 is better
    assert compute._run([1.0, 4.0, 2.0, 3.0], higher=True) == 1
    assert compute._run([1.0, 4.0, 2.0, 3.0], higher=False) == 0  # 2 is worse than 3
    assert compute._run([3.0], higher=True) is None
    assert compute._streak([-1.0, 2.0, 3.0], True) == 2
    assert compute._streak([1.0, -2.0], True) == 0


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_carousel_slides_and_caption(lang):
    pytest.importorskip("matplotlib")
    from vietquant.studio.carousel import (
        DESCRIPTION_LIMIT,
        TITLE_LIMIT,
        check_carousel,
        jpeg_size,
        utf16_len,
    )

    data = demo_dataset()
    sheet = market.market_facts(data)
    carousels = market.market_carousels(data, sheet, langs=(lang,))
    car = carousels[lang]
    assert 7 <= len(car.slides) <= 10
    assert [s.name for s in car.slides][0] == "cover" and car.slides[-1].name == "closing"
    assert all(jpeg_size(s.image) == (1080, 1920) for s in car.slides)
    assert check_carousel(car, sheet) == []
    assert utf16_len(car.title) <= TITLE_LIMIT
    assert utf16_len(car.description) <= DESCRIPTION_LIMIT
    label = "[Dữ liệu mô phỏng]" if lang == "vi" else "[Synthetic data]"
    assert label in car.slides[0].text
    assert label in car.title and label in car.description
    assert "#VNINDEX" in car.description
    assert not any(
        ch.isdigit() for tag in car.description.split() if tag.startswith("#") for ch in tag
    )
