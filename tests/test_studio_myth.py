"""Studio myth checks: VN trade-model rules on hand-built panels, planted vs no edge, reports."""

from __future__ import annotations

import os
import random
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from vietquant.studio import myth as myth_mod
from vietquant.studio.bundle import verify_bundle
from vietquant.studio.myth import (
    MYTHS,
    Myth,
    build_myth_report,
    myth_article,
    myth_facts,
    myth_posts,
    run_myth,
    run_myths,
)
from vietquant.studio.myth import signals as myth_signals
from vietquant.studio.panel import PANEL_COLUMNS, MarketDataset, demo_dataset
from vietquant.studio.textcheck import finalize_thread
from vietquant.tables import Table

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

BUY = 0.0015
SELL = 0.0025
DAY0 = date(2025, 1, 6)


def _days(n: int) -> list[date]:
    out, day = [], DAY0
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _dataset(rows: list[dict[str, object]]) -> MarketDataset:
    panel = Table.from_rows(rows, PANEL_COLUMNS, name="panel")
    days = sorted({r["date"] for r in rows})
    indices = Table.from_rows(
        [{"date": d, "index": "VNINDEX", "close": 1000.0} for d in days],
        ("date", "index", "close"),
        name="indices",
    )
    return MarketDataset(panel, indices, {"source": "synthetic"})


def _bar(
    day: date, ref: float, open_: float, close: float, symbol: str = "AAA"
) -> dict[str, object]:
    ceiling, floor = ref * 1.07, ref * 0.93
    return {
        "date": day,
        "symbol": symbol,
        "venue": "HOSE",
        "open": open_,
        "high": max(open_, close, ref),
        "low": min(open_, close, ref),
        "close": close,
        "volume": 1000.0,
        "ref": ref,
        "ceiling": ceiling,
        "floor": floor,
    }


def _hand(
    opens_closes: list[tuple[float, float]], refs: list[float] | None = None
) -> MarketDataset:
    """One symbol; day 0 closes at the ceiling (100 -> 107). ``refs`` default to previous close."""
    days = _days(len(opens_closes) + 1)
    rows = [_bar(days[0], 100.0, 100.0, 100.0 * 1.07)]
    previous = rows[0]["close"]
    for k, (open_, close) in enumerate(opens_closes, 1):
        ref = refs[k - 1] if refs else previous
        rows.append(_bar(days[k], ref, open_, close))
        previous = close
    return _dataset(rows)


def _net(gross: float) -> float:
    return gross * (1 - SELL) / (1 + BUY) - 1


# --------------------------------------------------------------------------- trade rules


def test_registry_has_six_builtins() -> None:
    assert set(MYTHS) == {
        "ceiling_follow_through",
        "floor_rebound",
        "golden_cross",
        "rsi_oversold",
        "foreign_buy_streak",
        "volume_breakout",
    }
    assert all(isinstance(m, Myth) and m.claim_vi and m.claim_en for m in MYTHS.values())


def test_volume_breakout_needs_a_close_above_the_previous_highs() -> None:
    days = _days(23)
    rows = [_bar(d, 100.0, 100.0, 100.0) for d in days]  # flat: ref = close = 100
    rows[21]["volume"] = 5000.0  # heavy volume on a flat day is no breakout
    rows[22].update(close=101.0, high=101.0, volume=5000.0)  # a new 20-session high
    flags = MYTHS["volume_breakout"].flags(myth_signals._build(_dataset(rows)))
    assert [i for i, flag in enumerate(flags["AAA"]) if flag] == [22]


def test_golden_cross_on_demo_matches_exact_arithmetic() -> None:
    from fractions import Fraction

    data = demo_dataset()
    rows = sorted((r for r in data.panel.rows() if r["symbol"] == "FHP"), key=lambda r: r["date"])
    level = [Fraction(rows[0]["close"])]
    for prev, row in zip(rows, rows[1:], strict=False):
        base = Fraction(row["ref"]) if row["ref"] else Fraction(prev["close"])
        level.append(level[-1] * Fraction(row["close"]) / base)

    def sma(i: int, w: int) -> Fraction:
        return sum(level[i - w + 1 : i + 1]) / w

    expected = [
        i >= 200 and sma(i, 50) > sma(i, 200) and sma(i - 1, 50) <= sma(i - 1, 200)
        for i in range(len(level))
    ]
    flags = MYTHS["golden_cross"].flags(myth_signals._build(data))
    assert flags["FHP"] == expected


def test_entry_next_open_minimum_hold_and_costs() -> None:
    dataset = _hand([(108.0, 109.0), (109.0, 110.0), (110.0, 112.0), (112.0, 113.0), (113, 114)])
    result = run_myth(dataset, "ceiling_follow_through", hold=3, n_random=20)
    assert result.stats["signals"] == 1 and result.stats["fills"] == 1
    trade = next(result.trades.rows())
    days = dataset.dates()
    assert trade["entry_date"] == days[1] and trade["entry_price"] == 108.0
    # hold counts the entry day: entry d1, exit at the close of d3
    assert trade["exit_date"] == days[3] and trade["hold_sessions"] == 3
    assert trade["exit_price"] == 112.0
    gross = 112.0 / 108.0
    assert trade["gross_return"] == pytest.approx(gross - 1)
    assert trade["net_return"] == pytest.approx(_net(gross))
    # raw, non-tradable next-session close-to-close return: 109 / 107 - 1
    assert trade["raw_next_return"] == pytest.approx(109.0 / 107.0 - 1)
    assert result.stats["raw_mean"] == pytest.approx(109.0 / 107.0 - 1)


def test_default_hold_five_and_hold_below_three_rejected() -> None:
    dataset = _hand(
        [(108.0, 109.0)] * 1
        + [(109.0, 110.0), (110.0, 112.0), (112.0, 113.0), (113.0, 114.0), (114.0, 115.0)]
    )
    result = run_myth(dataset, "ceiling_follow_through", n_random=20)
    trade = next(result.trades.rows())
    assert trade["hold_sessions"] == 5 and trade["exit_price"] == 114.0
    with pytest.raises(ValueError, match="T\\+2"):
        run_myth(dataset, "ceiling_follow_through", hold=2)


def test_unfilled_when_next_open_is_at_ceiling() -> None:
    ceiling = 107.0 * 1.07
    dataset = _hand([(ceiling, ceiling), (ceiling, 120.0), (120.0, 121.0), (121.0, 122.0)])
    result = run_myth(dataset, "ceiling_follow_through", hold=3, n_random=20)
    assert result.stats["signals"] >= 1
    assert result.stats["unfilled"] == 1
    # the d1 close is also at the ceiling, which is a second (fillable) signal; d0's is unfilled
    assert all(d != dataset.dates()[0] for d in result.trades["signal_date"])
    assert result.stats["fills"] == result.stats["signals"] - 1
    assert result.stats["verdict"] == "insufficient"


def test_floor_exit_rolls_to_next_session() -> None:
    # entry d1, hold 3 -> exit d3 whose close is the floor (ref 110 * 0.93) -> rolls to d4
    floor = 110.0 * 0.93
    dataset = _hand(
        [(108.0, 109.0), (109.0, 110.0), (110.0, floor), (floor, floor * 1.01), (floor, floor)]
    )
    result = run_myth(dataset, "ceiling_follow_through", hold=3, n_random=20)
    trade = next(result.trades.rows())
    days = dataset.dates()
    assert trade["exit_date"] == days[4]
    assert trade["hold_sessions"] == 4 and trade["floor_rolls"] == 1
    assert result.stats["floor_rolls"] == 1
    assert trade["exit_price"] == pytest.approx(floor * 1.01)


def test_unresolved_when_floor_locked_until_data_ends() -> None:
    floor = 110.0 * 0.93
    dataset = _hand([(108.0, 109.0), (109.0, 110.0), (110.0, floor)])
    result = run_myth(dataset, "ceiling_follow_through", hold=3, n_random=20)
    assert result.stats["unresolved"] == 1 and result.stats["fills"] == 0


def test_ex_dividend_reference_does_not_fake_a_loss() -> None:
    # d2 is ex-dividend: reference drops to 100 (previous close 109); close 101 is +1% on the ref
    dataset = _hand(
        [(108.0, 109.0), (100.0, 101.0), (101.0, 102.0), (102.0, 103.0)],
        refs=[107.0, 100.0, 101.0, 102.0],
    )
    result = run_myth(dataset, "ceiling_follow_through", hold=3, n_random=20)
    trade = next(result.trades.rows())
    gross = (109.0 / 108.0) * (101.0 / 100.0) * (102.0 / 101.0)
    assert trade["gross_return"] == pytest.approx(gross - 1)
    assert trade["exit_price"] == 102.0


# --------------------------------------------------------------------------- planted edge


def _random_panel(
    *, edge: float, symbols: int = 30, days: int = 300, seed: int = 3
) -> MarketDataset:
    """Random walks with ceiling closes; ``edge`` is the daily drift for 4 sessions afterwards."""
    rng = random.Random(seed)
    calendar = _days(days)
    rows: list[dict[str, object]] = []
    for s in range(symbols):
        name = f"S{s:02d}"
        close = 100.0
        boost = 0
        for day in calendar:
            ref = close
            if rng.random() < 0.03:
                new_close = ref * 1.07
            else:
                move = rng.gauss(0.0, 0.01) + (edge if boost > 0 else 0.0)
                new_close = ref * (1 + max(-0.05, min(0.05, move)))
            boost = 4 if new_close == ref * 1.07 else max(0, boost - 1)
            open_ = ref * (1 + 0.1 * (new_close / ref - 1))
            rows.append(_bar(day, ref, open_, new_close, name))
            close = new_close
    return _dataset(rows)


def test_planted_edge_is_detected_and_no_edge_is_not() -> None:
    planted = run_myth(_random_panel(edge=0.03), "ceiling_follow_through", n_random=300, seed=1)
    plain = run_myth(_random_panel(edge=0.0), "ceiling_follow_through", n_random=300, seed=1)
    assert planted.stats["fills"] >= MYTH_MIN
    assert planted.stats["p_value"] < 0.01
    assert planted.stats["mean_excess"] > 0.02 and planted.stats["t_excess"] > 3
    assert planted.stats["ci_low"] > 0
    assert planted.stats["verdict"] == "supported"
    assert plain.stats["p_value"] > 0.05
    assert plain.stats["verdict"] == "no_evidence"
    assert len(planted.random_means) == 300


MYTH_MIN = myth_mod.MIN_FILLS


def test_yearly_breakdown_and_trade_table_are_consistent() -> None:
    result = run_myth(_random_panel(edge=0.0), "ceiling_follow_through", n_random=20)
    yearly = result.stats["yearly"]
    assert sum(y["trades"] for y in yearly) == result.stats["fills"] == len(result.trades)
    assert result.stats["mean_net"] == pytest.approx(
        sum(result.trades["net_return"]) / len(result.trades)
    )
    assert all(h >= 3 for h in result.trades["hold_sessions"])


# --------------------------------------------------------------------------- demo dataset


@pytest.fixture(scope="module")
def small() -> MarketDataset:
    return demo_dataset(symbols=30, days=320)


def test_builtin_signals_are_causal(small: MarketDataset) -> None:
    universe = myth_signals._build(small)
    days = small.dates()
    for name, myth in MYTHS.items():
        flags = myth.flags(universe)  # type: ignore[misc]
        for day in (days[260], days[319]):
            expected = sorted(
                symbol
                for symbol, stock in universe.stocks.items()
                if day in stock.dates and flags[symbol][stock.dates.index(day)]
            )
            assert myth.signal(small.until(day)) == expected, (name, day)


def test_custom_signal_runs_through_the_slow_path(small: MarketDataset) -> None:
    custom = Myth("custom", "c", "c", MYTHS["ceiling_follow_through"].signal)
    days = small.dates()
    kw = {"start": days[100], "end": days[110], "n_random": 20}
    slow = run_myth(small, custom, **kw)
    fast = run_myth(small, "ceiling_follow_through", **kw)
    assert slow.trades.to_dict() == fast.trades.to_dict()


def test_deterministic_by_seed(small: MarketDataset) -> None:
    a = run_myth(small, "ceiling_follow_through", n_random=50, seed=4)
    b = run_myth(small, "ceiling_follow_through", n_random=50, seed=4)
    c = run_myth(small, "ceiling_follow_through", n_random=50, seed=5)
    assert a.random_means == b.random_means and a.stats == b.stats
    assert a.trades.to_dict() == b.trades.to_dict()
    assert a.random_means != c.random_means
    assert a.stats["mean_net"] == c.stats["mean_net"]


def test_batch_adds_bh_q_values_and_deflates_sharpe(small: MarketDataset) -> None:
    results = run_myths(small, n_random=50)
    assert len(results) == len(MYTHS)
    ps = [r.stats["p_value"] for r in results]
    qs = [r.stats["q_value"] for r in results]
    assert all(q is not None and q <= 1.0 for q in qs)
    assert all(q >= p - 1e-12 for p, q in zip(ps, qs, strict=True) if p is not None)
    order = sorted(range(len(ps)), key=lambda i: ps[i] if ps[i] is not None else 2.0)
    assert [qs[i] for i in order] == sorted(qs[i] for i in order)
    assert all(r.stats["n_trials"] == len(MYTHS) for r in results)
    for r in results:
        if r.stats["dsr"] is not None:
            assert r.stats["dsr"] <= r.stats["psr"] + 1e-12


def test_threads_finalize_in_both_languages(small: MarketDataset) -> None:
    for result in run_myths(small, n_random=30):
        sheet = myth_facts(result, small)
        for lang in ("vi", "en"):
            posts = finalize_thread(myth_posts(sheet, lang), lang, sheet)
            assert 6 <= len(posts) <= 14
            assert "T+2" in " ".join(posts)


def test_bundle_verifies(small: MarketDataset, tmp_path: Path) -> None:
    out = build_myth_report(small, "rsi_oversold", tmp_path / "bundle", n_random=30)
    assert verify_bundle(out) == []
    assert (out / "thread.vi.txt").is_file() and (out / "article.en.md").is_file()
    assert (out / "trades.csv").is_file() and (out / "daily.csv").is_file()


def test_articles_pass_number_check_and_cover_sections(small: MarketDataset) -> None:
    result = run_myths(small, ["ceiling_follow_through", "floor_rebound"], n_random=30)[0]
    sheet = myth_facts(result, small)
    vi, en = myth_article(sheet, "vi"), myth_article(sheet, "en")
    assert "Thiết kế phép thử" in vi and "Test design" in en
    assert "q-value" in vi and "q-value" in en


def test_charts_are_png_and_report_includes_them(small: MarketDataset, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    result = run_myth(small, "ceiling_follow_through", n_random=30)
    sheet = myth_facts(result, small)
    charts = myth_mod.myth_charts(result, sheet)
    assert {"summary.vi", "trades.en", "random.vi", "equity.en", "yearly.vi"} <= set(charts)
    assert all(png.startswith(b"\x89PNG\r\n\x1a\n") for png in charts.values())
    out = build_myth_report(small, "ceiling_follow_through", tmp_path / "b", n_random=30)
    assert (out / "charts" / "summary.vi.png").is_file()
    assert "[ảnh: summary (vi)]" in (out / "thread.vi.txt").read_text(encoding="utf-8")
    assert "[image: summary (en)]" in (out / "thread.en.txt").read_text(encoding="utf-8")
    assert verify_bundle(out) == []


def test_carousel_slides_caption_and_bundle(small: MarketDataset, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from vietquant.studio.carousel import TITLE_LIMIT, check_carousel, utf16_len

    result = run_myth(small, "ceiling_follow_through", n_random=30)
    sheet = myth_facts(result, small)
    carousels = myth_mod.myth_carousels(result, sheet)
    for lang, car in carousels.items():
        assert [s.name for s in car.slides][:2] == ["cover", "design"]
        assert {"random", "equity", "verdict", "closing"} <= {s.name for s in car.slides}
        assert check_carousel(car, sheet) == []
        assert utf16_len(car.title) <= TITLE_LIMIT
        assert "mô phỏng" in car.title if lang == "vi" else "Synthetic" in car.title
        assert all(s.image[:2] == b"\xff\xd8" for s in car.slides)
    out = build_myth_report(small, "ceiling_follow_through", tmp_path / "c", n_random=30)
    assert verify_bundle(out) == []
    assert len(list((out / "carousel" / "vi").glob("*.jpg"))) == len(carousels["vi"].slides)
    assert (out / "caption.en.txt").is_file()


def test_every_builtin_myth_carousel_passes_gates(small: MarketDataset) -> None:
    pytest.importorskip("matplotlib")
    from vietquant.studio.carousel import check_carousel

    for result in run_myths(small, n_random=30):
        sheet = myth_facts(result, small)
        car = myth_mod.myth_carousel(result, sheet, "vi")
        assert check_carousel(car, sheet) == [], result.myth.name


def test_default_demo_runtime_is_small() -> None:
    dataset = demo_dataset()
    start = time.perf_counter()
    run_myth(dataset, "foreign_buy_streak")
    assert time.perf_counter() - start < 10.0 * _TIME_SCALE


def test_signal_accounting_adds_up(small: MarketDataset) -> None:
    results = [
        *run_myths(small, n_random=20),
        run_myth(_hand([(108.0, 109.0)]), "ceiling_follow_through", n_random=20),
    ]
    assert any(r.stats["no_next"] + r.stats["unresolved"] > 0 for r in results)
    for result in results:
        stats = result.stats
        assert (
            stats["fills"] + stats["unfilled"] + stats["no_next"] + stats["unresolved"]
            == stats["signals"]
        )
        sheet = myth_facts(result, small)
        total = sheet.value("fills") + sheet.value("unfilled") + sheet.value("dropped")
        assert total == sheet.value("signals")
