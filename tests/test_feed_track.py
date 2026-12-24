"""Realized track record: numbers on synthetic prices, card contract, input errors."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from feed_support import T0, add_signal, new_feed, write_prices

from vietquant.card import load_card, verify_card
from vietquant.feed import (
    FeedError,
    close_signal,
    compute_track,
    feed_state,
    load_prices,
    track_card,
)


def _metrics(card) -> dict:
    return {m.key: m.value for m in card.metrics}


def _demo(tmp_path: Path) -> tuple[Path, Path]:
    feed = new_feed(tmp_path)
    add_signal(feed, "s1", "AAA", 1.0, 5, T0)
    add_signal(feed, "s2", "BBB", 1.0, 5, T0)
    add_signal(feed, "s3", "BBB", -0.5, 30, "2026-01-05T10:00:00+07:00")
    add_signal(feed, "s4", "AAA", 1.0, 400, "2026-01-06T09:00:00+07:00")
    close_signal(feed, signal_id="s3", price=97.0, at="2026-01-08T15:00:00+07:00")
    return feed, write_prices(tmp_path / "prices.csv")


def test_track_numbers_match_hand_computation(tmp_path: Path) -> None:
    feed, prices_path = _demo(tmp_path)
    prices, _ = load_prices(prices_path)
    record = compute_track(feed_state(feed)["signals"], prices)
    r1 = 1.01**5 - 1  # AAA, entered 6 Jan close, exited 11 Jan close
    r2 = 0.99**5 - 1
    r3 = -0.5 * (0.99**3 - 1)  # closed 8 Jan, exited at the 9 Jan close
    rets = [r1, r2, r3]
    mean = sum(rets) / 3
    sd = math.sqrt(sum((x - mean) ** 2 for x in rets) / 2)
    assert [r.signal_id for r in record.results] == ["s1", "s2", "s3"]
    assert record.pending == ("s4",) and record.signals == 4
    assert record.hit_rate == pytest.approx(2 / 3)
    assert record.mean_return == pytest.approx(mean)
    assert record.t_stat == pytest.approx(mean / (sd / math.sqrt(3)))
    assert (record.start.isoformat(), record.end.isoformat()) == ("2026-01-06", "2026-01-11")
    assert record.max_drawdown <= 0
    assert record.results[2].exit_date.isoformat() == "2026-01-09"


def test_entry_is_after_the_publish_date_and_drawdown_on_a_falling_book(tmp_path: Path) -> None:
    feed = new_feed(tmp_path)
    add_signal(feed, "d1", "BBB", 1.0, 5, T0)
    prices, _ = load_prices(write_prices(tmp_path / "p.csv"))
    record = compute_track(feed_state(feed)["signals"], prices)
    assert record.results[0].entry_date.isoformat() == "2026-01-06"  # not 5 Jan, its own day
    assert record.max_drawdown == pytest.approx(0.99**5 - 1)
    assert record.cum_return == pytest.approx(0.99**5 - 1)
    assert record.hit_rate == 0.0 and record.t_stat is None  # one signal: no t-statistic


def test_timestamp_date_is_the_date_as_written(tmp_path: Path) -> None:
    feed = new_feed(tmp_path)
    # 2026-01-05 23:30 in +07:00 is 16:30 UTC on 5 Jan: 5 Jan as written and in UTC
    add_signal(feed, "z1", "AAA", 1.0, 5, "2026-01-05T23:30:00+07:00")
    prices, _ = load_prices(write_prices(tmp_path / "p.csv"))
    assert (
        compute_track(feed_state(feed)["signals"], prices).results[0].entry_date.isoformat()
        == "2026-01-06"
    )


def test_a_western_offset_never_enters_or_exits_at_a_close_already_printed(
    tmp_path: Path,
) -> None:
    """23:00 on 5 Jan in California is 07:00 UTC on 6 Jan, after the 6 Jan close of every
    Asian exchange (Tokyo 06:30 UTC): the first close the signal can take is 7 Jan.  The close
    entry, 23:00 on 9 Jan in California (07:00 UTC on 10 Jan), exits at the 11 Jan close."""
    feed = new_feed(tmp_path)
    add_signal(feed, "jp1", "AAA", 1.0, 30, "2026-01-05T23:00:00-08:00")
    close_signal(feed, signal_id="jp1", price=110.0, at="2026-01-09T23:00:00-08:00")
    prices, _ = load_prices(write_prices(tmp_path / "p.csv"))
    result = compute_track(feed_state(feed)["signals"], prices).results[0]
    assert (result.entry_date.isoformat(), result.exit_date.isoformat()) == (
        "2026-01-07",
        "2026-01-11",
    )
    assert result.ret == pytest.approx(1.01**4 - 1)  # AAA rises 1% a calendar day


def test_track_card_contract_and_determinism(tmp_path: Path) -> None:
    feed, prices = _demo(tmp_path)
    card = track_card(feed, prices)
    assert card.kind == "feed" and card.verdict == "descriptive" and verify_card(card) == []
    again = track_card(feed, prices)
    assert again.result_sha256 == card.result_sha256 and again.card_sha256 == card.card_sha256
    m = _metrics(card)
    assert m["signals"] == 4 and m["evaluated"] == 3 and m["pending"] == 1
    assert m["hit_rate"] == pytest.approx(2 / 3) and m["period"] == "2026-01-06/2026-01-11"
    assert card.claim.startswith("3 of 4 published signals evaluated over 2026-01-06/2026-01-11")
    ev = card.evidence
    assert ev["chain_verified"] is True and ev["n_obs"] == 3 and ev["lockbox"] == "not_used"
    assert ev["chain_head_sha256"] == feed_state(feed)["verification"].head
    ids = {f["id"] for f in ev["findings"]}
    assert {"small_sample", "pending", "close_price_mismatch"} <= ids  # s3 closed at 97.0 vs csv
    assert card.provenance["data"]["fingerprint"] and card.provenance["command"].startswith(
        "vietquant feed track"
    )
    assert any("not investment advice" in x for x in card.limits)
    path = card.write(tmp_path / "card.md")
    assert load_card(path).result_sha256 == card.result_sha256


def test_matching_close_price_has_no_mismatch_finding(tmp_path: Path) -> None:
    feed = new_feed(tmp_path)
    prices_path = write_prices(tmp_path / "p.csv")
    add_signal(feed, "m1", "AAA", 1.0, 5, T0)
    prices, _ = load_prices(prices_path)
    price = dict(prices["AAA"])[__import__("datetime").date(2026, 1, 8)]
    close_signal(feed, signal_id="m1", price=price, at="2026-01-08T15:00:00+07:00")
    ids = {f["id"] for f in track_card(feed, prices_path).evidence["findings"]}
    assert "close_price_mismatch" not in ids


def test_vietnamese_feed_gives_a_vietnamese_card(tmp_path: Path) -> None:
    feed = new_feed(tmp_path, "vi")
    add_signal(feed, "v1", "AAA", 1.0, 5, T0, rationale="Động lượng dương so với trung vị.")
    card = track_card(feed, write_prices(tmp_path / "p.csv"))
    assert card.lang == "vi" and card.claim.startswith("1 trên 1 tín hiệu đã đăng")
    assert "tỷ lệ đúng hướng 100,0%" in card.claim


def test_feed_without_evaluable_signals_says_so(tmp_path: Path) -> None:
    feed = new_feed(tmp_path)
    add_signal(feed, "p1", "AAA", 1.0, 900, T0)
    card = track_card(feed, write_prices(tmp_path / "p.csv"))
    assert card.claim.startswith("None of the 1 published signals can be evaluated")
    assert _metrics(card)["hit_rate"] is None and _metrics(card)["evaluated"] == 0


def test_long_and_wide_price_files_agree(tmp_path: Path) -> None:
    wide, _ = load_prices(write_prices(tmp_path / "w.csv", days=10))
    rows = ["timestamp,symbol,close"]
    for name, bars in wide.items():
        rows += [f"{d.isoformat()}T00:00:00,{name},{v}" for d, v in bars]
    long_path = tmp_path / "l.csv"
    long_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert load_prices(long_path)[0] == wide


def test_price_file_errors_name_the_problem(tmp_path: Path) -> None:
    feed = new_feed(tmp_path)
    add_signal(feed, "e1", "CCC", 1.0, 5, T0)
    prices = write_prices(tmp_path / "p.csv")
    with pytest.raises(FeedError, match="CCC"):
        track_card(feed, prices)
    cases = {
        "nodate.csv": "day,AAA\n2026-01-01,1\n",
        "dup.csv": "date,AAA\n2026-01-01,1\n2026-01-01,2\n",
        "neg.csv": "date,AAA\n2026-01-01,-1\n",
        "text.csv": "date,AAA\n2026-01-01,abc\n",
        "empty.csv": "date,AAA\n",
    }
    for name, body in cases.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
        with pytest.raises(FeedError):
            load_prices(tmp_path / name)
    with pytest.raises(FeedError, match="cannot read"):
        load_prices(tmp_path / "missing.csv")


def test_tampered_feed_refuses_to_track(tmp_path: Path) -> None:
    feed, prices = _demo(tmp_path)
    text = feed.read_text(encoding="utf-8").replace("Momentum", "Reversal")
    feed.write_text(text, encoding="utf-8")
    with pytest.raises(FeedError, match="fails verification"):
        track_card(feed, prices)
