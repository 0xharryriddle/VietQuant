"""The video bridge and the event-study command line, end to end."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from news_support import bar_day, make_market, write_bars_csv

from vietquant.card import load_card, verify_card
from vietquant.cli.news import add_news_parser, run_news_command
from vietquant.data.pack import build_pack, write_pack
from vietquant.news.brief import build_brief
from vietquant.news.store import NewsError, NewsStore, make_item
from vietquant.video.brief import parse_brief


def run_cli(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    add_news_parser(parser.add_subparsers(dest="command", required=True))
    return run_news_command(parser.parse_args(["news", *argv]))


@pytest.fixture(scope="module")
def market():
    return make_market(effect=0.03)


@pytest.fixture
def bars_csv(tmp_path: Path, market) -> Path:
    return write_bars_csv(market[0], tmp_path / "bars.csv")


@pytest.fixture
def store_path(tmp_path: Path, market) -> Path:
    """A news store with one tagged item per event, captured 5 minutes after publication."""
    path = tmp_path / "news.db"
    with NewsStore(path) as store:
        store.add_many(
            make_item(
                e.label,
                "Synthetic Wire",
                e.published_at,
                e.published_at + timedelta(minutes=5),
                tickers=[e.symbol],
                lang="en",
                summary=f"Synthetic item for {e.symbol}.",
            )
            for e in market[1]
        )
    return path


# ------------------------------------------------------------------ brief


def test_brief_passes_the_video_parser_and_cuts_both_halves_at_as_of(
    store_path: Path, bars_csv: Path
) -> None:
    as_of = bar_day(230).date()
    with NewsStore(store_path, create=False) as store:
        raw = build_brief(
            store, bars_csv, as_of=as_of, symbol="S00", days=60, max_news=5, any_ticker=True
        )
    brief = parse_brief(raw)  # the real parser accepts it
    assert brief.as_of == as_of and brief.lang == "en" and brief.template == "news_brief"
    subject = brief.subject()
    assert subject.id == "s00" and len(subject.points) == 60
    assert subject.points[-1][0] == as_of  # nothing after as_of
    assert all(date.fromisoformat(n.published[:10]) <= as_of for n in brief.news)
    assert len(brief.news) == 5 and brief.sources[0].id == "bars"
    assert any(s.name == "Synthetic Wire" for s in brief.sources)
    assert brief.sha256() == parse_brief(raw).sha256()


def test_brief_news_is_the_subjects_by_default_and_respects_capture_time(
    store_path: Path, bars_csv: Path
) -> None:
    as_of = bar_day(340).date()
    with NewsStore(store_path, create=False) as store:
        late = make_item(
            "S00 headline captured after the video date",
            "Synthetic Wire",
            bar_day(250),
            bar_day(400),
            tickers=["S00"],
            lang="en",
        )
        store.add(late)
        raw = build_brief(store, bars_csv, as_of=as_of, symbol="S00", max_news=40)
        other = build_brief(store, bars_csv, as_of=as_of, symbol="S01", max_news=40)
        everything = build_brief(
            store, bars_csv, as_of=as_of, symbol="S00", max_news=40, any_ticker=True
        )
    heads = {n["headline"] for n in raw["news"]}
    assert heads == {f"headline S00 {k}" for k in range(3)}  # tagged S00, captured by as_of
    assert all(n["series"] == ["s00"] for n in raw["news"])
    assert {n["headline"] for n in other["news"]} == {f"headline S01 {k}" for k in range(3)}
    assert len(everything["news"]) > len(raw["news"])
    assert all("captured after" not in n["headline"] for n in everything["news"])


def test_brief_language_benchmark_and_titles(store_path: Path, bars_csv: Path) -> None:
    with NewsStore(store_path, create=False) as store:
        vi = build_brief(
            store, bars_csv, as_of=bar_day(340).date(), symbol="S00", benchmark="S01", lang="vi"
        )
        none_vi = build_brief(store, bars_csv, as_of=bar_day(340).date(), symbol="S00", lang="vi")
        any_lang = build_brief(
            store, bars_csv, as_of=bar_day(340).date(), symbol="S00", lang="vi", any_lang=True
        )
    assert vi["title"].startswith("S00: tin tức và diễn biến giá đến")
    assert [s["role"] for s in vi["series"]] == ["subject", "benchmark"]
    assert vi["news"] == [] and none_vi["news"] == []  # the stored items are English
    assert "0 mục" in vi["notes"][0]
    assert len(any_lang["news"]) == 3


def test_brief_errors_name_the_problem(store_path: Path, bars_csv: Path, tmp_path: Path) -> None:
    with NewsStore(store_path, create=False) as store:
        day = bar_day(300).date()
        with pytest.raises(NewsError, match="choose one"):
            build_brief(store, bars_csv, as_of=day)
        with pytest.raises(NewsError, match="not in bars.csv"):
            build_brief(store, bars_csv, as_of=day, symbol="NOPE")
        with pytest.raises(NewsError, match="fewer than 2 daily bars"):
            build_brief(store, bars_csv, as_of=date(2000, 1, 1), symbol="S00")
        with pytest.raises(NewsError, match="must differ"):
            build_brief(store, bars_csv, as_of=day, symbol="S00", benchmark="S00")
        with pytest.raises(NewsError, match="brief: .*platform"):
            build_brief(store, bars_csv, as_of=day, symbol="S00", platform="myspace")
        intraday = tmp_path / "intraday.csv"
        intraday.write_text(
            "symbol,timestamp,open,high,low,close,volume\n"
            "A,2026-12-01T01:00:00+00:00,1,1,1,1,1\n"
            "A,2026-12-01T02:00:00+00:00,1,1,1,1,1\n",
            encoding="utf-8",
        )
        with pytest.raises(NewsError, match="more than one bar on 2026-12-01"):
            build_brief(store, intraday, as_of=date(2026, 12, 1))


def test_cli_brief_writes_a_file_the_video_parser_accepts(
    store_path: Path, bars_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out" / "brief.json"
    code = run_cli(
        "brief", "--db", str(store_path), "--series", str(bars_csv),
        "--as-of", bar_day(340).date().isoformat(), "--out", str(out),
        "--symbol", "S01", "--days", "90", "--data-source", "Synthetic data",
    )  # fmt: skip
    assert code == 0 and "2 news item(s), 90 daily point(s)" in capsys.readouterr().out
    brief = parse_brief(json.loads(out.read_text(encoding="utf-8")))
    assert brief.sources[0].name == "Synthetic data" and len(brief.news) == 2
    again = tmp_path / "again.json"
    run_cli(
        "brief", "--db", str(store_path), "--series", str(bars_csv),
        "--as-of", bar_day(340).date().isoformat(), "--out", str(again),
        "--symbol", "S01", "--days", "90", "--data-source", "Synthetic data",
    )  # fmt: skip
    assert again.read_bytes() == out.read_bytes()  # deterministic
    assert run_cli("brief", "--db", str(store_path), "--series", str(bars_csv),
                   "--as-of", "03/12/2026", "--out", str(out)) == 2  # fmt: skip
    assert "not a date" in capsys.readouterr().err


# ------------------------------------------------------------------ event study command


def study_args(store_path: Path, bars_csv: Path, out: Path, *extra: str) -> list[str]:
    return [
        "event-study", "--db", str(store_path), "--as-of", bar_day(415).date().isoformat(),
        "--data", str(bars_csv), "--out", str(out), "--min-events", "20", *extra,
    ]  # fmt: skip


def test_cli_refuses_to_write_over_its_inputs(
    store_path: Path, bars_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, bars = store_path.read_bytes(), bars_csv.read_bytes()
    assert run_cli(*study_args(store_path, bars_csv, bars_csv)) == 2
    assert f"--out {bars_csv} is an input of this command" in capsys.readouterr().err
    detail = study_args(store_path, bars_csv, bars_csv.with_name("card.json"))
    assert run_cli(*detail, "--detail-json", str(store_path)) == 2
    assert f"--detail-json {store_path} is an input" in capsys.readouterr().err
    day = bar_day(340).date().isoformat()
    brief = ("brief", "--db", str(store_path), "--series", str(bars_csv), "--as-of", day)
    assert run_cli(*brief, "--out", str(store_path)) == 2
    assert f"--out {store_path} is an input" in capsys.readouterr().err
    assert store_path.read_bytes() == store and bars_csv.read_bytes() == bars


def test_cli_event_study_writes_a_verifying_card(
    store_path: Path, bars_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "card.json"
    assert (
        run_cli(*study_args(store_path, bars_csv, out, "--detail-json", str(tmp_path / "d.json")))
        == 0
    )
    text = capsys.readouterr().out
    assert "verdict: supported" in text and "events: 36 used, 0 dropped" in text
    card = load_card(out)
    assert verify_card(card) == [] and card.kind == "event_study"
    assert card.provenance["command"].startswith("vietquant news event-study --db ")
    assert (
        "--as-of" in card.provenance["command"]
        and "--convention next_close" in card.provenance["command"]
    )
    assert card.cost.trials == 3
    detail = json.loads((tmp_path / "d.json").read_text())
    assert detail["events_used"] == 36
    # md and html outputs
    for suffix in (".md", ".html"):
        assert run_cli(*study_args(store_path, bars_csv, tmp_path / f"card{suffix}")) == 0
        assert (tmp_path / f"card{suffix}").read_text(encoding="utf-8")
    capsys.readouterr()


def test_cli_event_study_is_reproducible(store_path: Path, bars_csv: Path, tmp_path: Path) -> None:
    run_cli(*study_args(store_path, bars_csv, tmp_path / "a.json"))
    run_cli(*study_args(store_path, bars_csv, tmp_path / "b.json"))
    a, b = load_card(tmp_path / "a.json"), load_card(tmp_path / "b.json")
    assert a.result_sha256 == b.result_sha256


def test_cli_event_study_as_of_excludes_items_captured_later(
    store_path: Path, bars_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with NewsStore(store_path, create=False) as store:
        # published at an event time but only captured after the as-of date
        e = make_market(effect=0.0)[1][0]
        store.add(
            make_item(
                "S00 backfilled item", "Synthetic Wire", e.published_at - timedelta(days=20),
                bar_day(419), tickers=["S05"], lang="en",
            )
        )  # fmt: skip
    out = tmp_path / "card.json"
    run_cli(*study_args(store_path, bars_csv, out, "--tickers", "S05"))
    capsys.readouterr()
    assert load_card(out).evidence["events"]["given"] == 3  # the backfilled item is invisible
    code = run_cli(
        "event-study", "--db", str(store_path), "--as-of", bar_day(419).date().isoformat(),
        "--data", str(bars_csv), "--out", str(out), "--tickers", "S05",
    )  # fmt: skip
    assert code == 0 and load_card(out).evidence["events"]["given"] == 4


def test_cli_event_study_with_a_data_pack_records_the_pack_hash(
    store_path: Path, bars_csv: Path, tmp_path: Path
) -> None:
    pack = build_pack(
        "synthetic-news-bars", [bars_csv], licence="synthetic", redistribution="allowed"
    )
    manifest = write_pack(pack, bars_csv.parent)
    out = tmp_path / "card.json"
    code = run_cli(
        "event-study", "--db", str(store_path), "--as-of", bar_day(415).date().isoformat(),
        "--pack", str(manifest), "--out", str(out), "--lang", "vi",
    )  # fmt: skip
    assert code == 0
    card = load_card(out)
    assert card.provenance["pack"] == pack.sha256 and card.lang == "vi"
    assert card.provenance["dataset"] == "synthetic-news-bars"
    assert verify_card(card) == []
    bars_csv.write_text(bars_csv.read_text().replace("100.", "101.", 1), encoding="utf-8")
    assert run_cli(
        "event-study", "--db", str(store_path), "--as-of", bar_day(415).date().isoformat(),
        "--pack", str(manifest), "--out", str(out),
    ) == 2  # fmt: skip


def test_cli_event_study_from_an_events_file_and_errors(
    bars_csv: Path, store_path: Path, tmp_path: Path, market, capsys: pytest.CaptureFixture[str]
) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join(
            json.dumps({"symbol": e.symbol, "published_at": e.published_at.isoformat(), "id": e.id})
            for e in market[1]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "card.json"
    code = run_cli(
        "event-study", "--events", str(events), "--data", str(bars_csv), "--out", str(out),
        "--model", "mean", "--windows", "0:0", "--tickers", "S00,S01,S02,S03,S04,S05,S06",
        "--min-events", "10", "--json",
    )  # fmt: skip
    assert code == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "supported"
    assert run_cli("event-study", "--data", str(bars_csv)) == 2
    assert "exactly one of --db" in capsys.readouterr().err
    assert run_cli("event-study", "--db", str(store_path), "--data", str(bars_csv)) == 2
    assert "--as-of is required" in capsys.readouterr().err
    assert run_cli("event-study", "--events", str(events), "--data", str(bars_csv),
                   "--windows", "3:1") == 2  # fmt: skip
    assert "windows" in capsys.readouterr().err
