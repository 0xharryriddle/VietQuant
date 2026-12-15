"""News ingest: JSONL, CSV, RSS and Atom; DOCTYPE refusal; the one explicit network fetch."""

from __future__ import annotations

import argparse
import http.server
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from vietquant.cli.news import add_news_parser, run_news_command
from vietquant.news.ingest import (
    detect_language,
    fetch_feed,
    ingest_bytes,
    ingest_file,
    parse_feed,
)
from vietquant.news.store import NewsError, NewsStore

CAPTURED = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/">
 <channel>
  <title>Báo Mẫu</title><language>vi</language>
  <item>
   <title>VNM công bố lợi nhuận quý &amp; cổ tức</title>
   <description>&lt;p&gt;Lợi nhuận &lt;b&gt;tăng&lt;/b&gt; so với cùng kỳ.&lt;/p&gt;</description>
   <link>https://news.example/vnm-1</link>
   <pubDate>Wed, 02 Dec 2026 09:30:00 +0700</pubDate>
  </item>
  <item>
   <title>FPT ký hợp đồng mới</title>
   <link>https://news.example/fpt-1</link>
   <dc:date>2026-12-02T10:00:00+07:00</dc:date>
  </item>
 </channel>
</rss>
"""

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xml:lang="en">
 <title>Example Wire</title>
 <entry>
  <title>Central bank holds rates</title>
  <link rel="self" href="https://wire.example/self/1"/>
  <link rel="alternate" href="https://wire.example/a/1"/>
  <published>2026-12-02T08:00:00Z</published>
  <updated>2026-12-02T09:00:00Z</updated>
  <summary type="html">&lt;p&gt;Rates unchanged.&lt;/p&gt;</summary>
 </entry>
</feed>
"""


def load(text: str, fmt: str, **kw):
    store = NewsStore()
    kw.setdefault("captured_at", CAPTURED)
    report = ingest_bytes(store, text.encode("utf-8"), fmt, **kw)
    return store, report


def test_rss_items_dates_html_and_language() -> None:
    store, report = load(RSS, "feed", match_tickers=["VNM", "FPT", "HPG"])
    assert (report.rows, report.added) == (2, 2)
    a, b = store.query()
    assert a.headline == "VNM công bố lợi nhuận quý & cổ tức"
    assert a.summary == "Lợi nhuận tăng so với cùng kỳ."  # tags and entities reduced to text
    assert a.published_at == "2026-12-02T02:30:00.000000Z"  # RFC 822 with +0700
    assert b.published_at == "2026-12-02T03:00:00.000000Z"  # dc:date
    assert a.source == "Báo Mẫu" and a.lang == "vi" and a.tickers == ("VNM",)
    assert b.tickers == ("FPT",) and a.url == "https://news.example/vnm-1"
    assert a.captured_at == "2026-12-03T12:00:00.000000Z"


def test_atom_prefers_the_alternate_link_and_published_over_updated() -> None:
    store, _ = load(ATOM, "feed")
    (only,) = store.query()
    assert only.url == "https://wire.example/a/1"
    assert only.published_at == "2026-12-02T08:00:00.000000Z"
    assert only.summary == "Rates unchanged." and only.source == "Example Wire"
    assert only.lang == "en"


def test_explicit_source_and_lang_override_the_feed() -> None:
    store, _ = load(ATOM, "feed", source="My Desk", lang="vi")
    assert (store.query()[0].source, store.query()[0].lang) == ("My Desk", "vi")


def test_rdf_feed_is_read() -> None:
    rdf = """<?xml version="1.0"?>
    <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
             xmlns="http://purl.org/rss/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">
     <channel><title>Old Style</title></channel>
     <item><title>Hello world</title><link>https://x.example/1</link>
       <dc:date>2026-12-01T00:00:00Z</dc:date></item>
    </rdf:RDF>"""
    store, report = load(rdf, "feed")
    assert report.added == 1 and store.query()[0].source == "Old Style"


@pytest.mark.parametrize(
    "payload",
    [
        '<?xml version="1.0"?><!DOCTYPE rss [<!ENTITY x "boom">]><rss version="2.0"><channel>'
        "<title>t</title><item><title>&x;</title><pubDate>Wed, 02 Dec 2026 09:30:00 +0000"
        "</pubDate></item></channel></rss>",
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]>'
        '<rss version="2.0"><channel/></rss>',
        '<!DOCTYPE rss SYSTEM "http://127.0.0.1:1/evil.dtd"><rss version="2.0"><channel/></rss>',
    ],
)
def test_doctype_and_entities_are_rejected_before_anything_is_stored(payload: str) -> None:
    store = NewsStore()
    with pytest.raises(NewsError, match="DOCTYPE"):
        ingest_bytes(store, payload.encode(), "feed", captured_at=CAPTURED)
    assert store.count() == 0


def test_bad_feeds_are_rejected() -> None:
    with pytest.raises(NewsError, match="not well-formed"):
        parse_feed(b"<rss><channel>")
    with pytest.raises(NewsError, match="not RSS or Atom"):
        parse_feed(b"<html><body/></html>")
    with pytest.raises(NewsError, match="no <channel>"):
        parse_feed(b'<rss version="2.0"/>')


def test_an_entry_without_a_date_is_rejected_not_dated_by_capture_time() -> None:
    feed = (
        '<rss version="2.0"><channel><title>T</title><item><title>No date</title></item>'
        "</channel></rss>"
    )
    with pytest.raises(NewsError, match=r"published_at: missing.*capture time is never used"):
        load(feed, "feed")
    store, report = load(feed, "feed", on_error="skip")
    assert report.added == 0 and len(report.rejected) == 1 and store.count() == 0


JSONL = "\n".join(
    json.dumps(row, ensure_ascii=False)
    for row in (
        {
            "headline": "Giá vàng tăng",
            "source": "Tin A",
            "published_at": "2026-12-02T08:00:00+07:00",
            "tickers": ["SJC", "pnj"],
        },
        {"title": "Fed holds", "source": "Wire", "published": "2026-12-02T01:00:00Z",
         "description": "Unchanged", "link": "https://w.example/1", "tickers": "VNM, FPT",
         "lang": "en"},
    )
)  # fmt: skip


def test_jsonl_with_aliases_and_ticker_forms() -> None:
    store, report = load(JSONL, "jsonl")
    assert report.added == 2
    by_head = {i.headline: i for i in store.query()}
    assert by_head["Giá vàng tăng"].tickers == ("PNJ", "SJC")
    assert by_head["Giá vàng tăng"].lang == "vi"  # heuristic: Vietnamese-only letters
    fed = by_head["Fed holds"]
    assert fed.tickers == ("FPT", "VNM") and fed.summary == "Unchanged" and fed.lang == "en"


def test_csv_rows_and_unknown_columns() -> None:
    csv_text = (
        "headline,source,published_at,tickers,lang\n"
        'VNM tăng,Tin A,2026-12-02T08:00:00+07:00,"VNM,FPT",vi\n'
        "Fed holds,Wire,2026-12-02T01:00:00Z,,en\n"
    )
    store, report = load(csv_text, "csv")
    assert report.added == 2 and store.query(tickers=["FPT"])[0].headline == "VNM tăng"
    with pytest.raises(NewsError, match="unknown column 'colour'"):
        load("headline,source,published_at,colour\nh,s,2026-12-02T01:00:00Z,red\n", "csv")
    with pytest.raises(NewsError, match="line 2: expected 4 columns"):
        load("headline,source,published_at,lang\nh,s,2026-12-02T01:00:00Z\n", "csv")


def test_errors_name_the_row_and_nothing_is_stored_on_raise() -> None:
    rows = [
        {"headline": "ok", "source": "S", "published_at": "2026-12-02T01:00:00Z", "lang": "en"},
        {"headline": "naive", "source": "S", "published_at": "2026-12-02T01:00:00", "lang": "en"},
    ]
    text = "\n".join(json.dumps(r) for r in rows)
    store = NewsStore()
    with pytest.raises(NewsError, match=r"input line 2: published_at: .*no UTC offset"):
        ingest_bytes(store, text.encode(), "jsonl", captured_at=CAPTURED)
    assert store.count() == 0
    store, report = load(text, "jsonl", on_error="skip")
    assert report.added == 1 and report.rejected[0][0] == "input line 2"


def test_naive_times_are_read_in_the_zone_you_name() -> None:
    from zoneinfo import ZoneInfo

    text = json.dumps(
        {"headline": "h", "source": "S", "published_at": "2026-12-02T10:00:00", "lang": "vi"}
    )
    store, _ = load(text, "jsonl", tz=ZoneInfo("Asia/Ho_Chi_Minh"))
    assert store.query()[0].published_at == "2026-12-02T03:00:00.000000Z"


def test_capture_before_publication_is_refused_and_row_capture_wins() -> None:
    row = {"headline": "h", "source": "S", "published_at": "2026-12-05T01:00:00Z", "lang": "en"}
    with pytest.raises(NewsError, match="before published_at"):
        load(json.dumps(row), "jsonl")
    row["captured_at"] = "2026-12-06T00:00:00Z"
    store, _ = load(json.dumps(row), "jsonl")
    assert store.query()[0].captured_at == "2026-12-06T00:00:00.000000Z"
    assert store.query("2026-12-05") == []  # captured the next day: invisible on the 5th


def test_unknown_fields_and_bad_json_are_errors() -> None:
    with pytest.raises(NewsError, match="unknown field 'colour'"):
        load(
            '{"headline":"h","source":"s","published_at":"2026-12-02T01:00:00Z","colour":1}',
            "jsonl",
        )
    with pytest.raises(NewsError, match="line 1: not valid JSON"):
        load("{nope", "jsonl")
    with pytest.raises(NewsError, match="not UTF-8"):
        ingest_bytes(NewsStore(), b"\xff\xfe\x00", "jsonl", captured_at=CAPTURED)


def test_stored_items_round_trip_through_jsonl() -> None:
    store, _ = load(JSONL, "jsonl")
    dump = "\n".join(json.dumps(i.to_dict(), ensure_ascii=False) for i in store.query())
    again = NewsStore()
    report = ingest_bytes(again, dump.encode(), "jsonl", captured_at=CAPTURED)
    assert report.added == 2
    assert [i.sha256 for i in again.query()] == [i.sha256 for i in store.query()]


def test_reingesting_a_file_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text(JSONL, encoding="utf-8")
    store = NewsStore()
    first = ingest_file(store, path, captured_at=CAPTURED)
    second = ingest_file(store, path, captured_at=CAPTURED)
    assert (first.added, second.added, second.duplicates) == (2, 0, 2)
    with pytest.raises(NewsError, match="cannot tell the format"):
        ingest_file(store, tmp_path / "x.dat")
    with pytest.raises(NewsError, match="larger than"):
        ingest_file(store, path, max_bytes=10)


def test_language_heuristic() -> None:
    assert detect_language("Giá cổ phiếu tăng mạnh") == "vi"
    assert detect_language("Đà tăng tiếp tục") == "vi"
    assert detect_language("Stocks rise on strong earnings") == "en"
    assert detect_language("Café déjà vu") == "en"  # French accents are not Vietnamese


# ------------------------------------------------------------------ the one network path


class _Handler(http.server.BaseHTTPRequestHandler):
    seen: list[dict[str, str]] = []
    release = threading.Event()  # set when the test ends: lets a held ``/slow.xml`` handler go

    def do_GET(self) -> None:
        type(self).seen.append({"path": self.path, "agent": self.headers.get("User-Agent", "")})
        if self.path.startswith("/feed.xml"):
            body = RSS.encode("utf-8")
        elif self.path == "/big.xml":
            body = b"<rss>" + b"x" * 5000
        elif self.path == "/chunked-big.xml":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for _ in range(5):
                self.wfile.write(b"400\r\n" + b"y" * 1024 + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        elif self.path == "/slow.xml":
            # Never answers until the test is over, so any client timeout fires first.
            type(self).release.wait(30)
            self.close_connection = True
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/rss+xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # keep test output quiet
        pass


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.seen = []
    _Handler.release = threading.Event()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        _Handler.release.set()
        httpd.shutdown()
        httpd.server_close()


def test_fetch_downloads_one_feed_with_a_user_agent(server: str) -> None:
    body = fetch_feed(f"{server}/feed.xml?token=secret")
    assert body.startswith(b"<?xml")
    (seen,) = _Handler.seen
    assert seen["path"] == "/feed.xml?token=secret" and seen["agent"].startswith("VietQuant-news/")
    store = NewsStore()
    assert ingest_bytes(store, body, "feed", captured_at=CAPTURED).added == 2


def test_fetch_enforces_the_size_cap_by_header_and_by_reading(server: str) -> None:
    with pytest.raises(NewsError, match="over the 1000 cap"):
        fetch_feed(f"{server}/big.xml", max_bytes=1000)
    with pytest.raises(NewsError, match="over the 2048-byte cap"):
        fetch_feed(f"{server}/chunked-big.xml", max_bytes=2048)  # no Content-Length
    assert len(fetch_feed(f"{server}/big.xml", max_bytes=10_000)) == 5005


def test_fetch_errors_hide_the_query_string(server: str) -> None:
    with pytest.raises(NewsError, match=r"HTTP 404") as excinfo:
        fetch_feed(f"{server}/missing.xml?key=SECRET")
    assert "SECRET" not in str(excinfo.value)
    with pytest.raises(NewsError, match="request failed"):
        fetch_feed(f"{server}/slow.xml", timeout=0.05)
    with pytest.raises(NewsError, match="only http"):
        fetch_feed("file:///etc/passwd")
    with pytest.raises(NewsError, match="only http"):
        fetch_feed("ftp://example.invalid/feed.xml")
    with pytest.raises(NewsError, match="request failed"):
        fetch_feed("http://127.0.0.1:1/feed.xml", timeout=1)


# ------------------------------------------------------------------ the command line


def run_cli(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    add_news_parser(parser.add_subparsers(dest="command", required=True))
    return run_news_command(parser.parse_args(["news", *argv]))


def test_cli_ingest_query_stats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    feed = tmp_path / "feed.xml"
    feed.write_text(RSS, encoding="utf-8")
    db = str(tmp_path / "n.db")
    args = ["--db", db, "--captured-at", "2026-12-03T12:00:00Z", "--match-tickers", "VNM,FPT"]
    assert run_cli("ingest", str(feed), *args) == 0
    assert "2 added" in capsys.readouterr().out
    assert run_cli("ingest", str(feed), *args, "--json") == 0
    assert json.loads(capsys.readouterr().out)["duplicates"] == 2

    assert run_cli("query", "--db", db, "--as-of", "2026-12-03", "--tickers", "VNM") == 0
    out = capsys.readouterr().out
    assert "[VNM]" in out and "FPT" not in out.split("\n")[0]
    # captured on the 3rd: nothing is visible as of the 2nd
    assert run_cli("query", "--db", db, "--as-of", "2026-12-02", "--json") == 0
    assert json.loads(capsys.readouterr().out) == []
    assert run_cli("query", "--db", db, "--as-of", "2026-12-03", "--json") == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert run_cli("stats", "--db", db, "--as-of", "2026-12-03", "--json") == 0
    assert json.loads(capsys.readouterr().out)["tickers"] == {"FPT": 1, "VNM": 1}
    assert run_cli("stats", "--db", db) == 0 and "items 2" in capsys.readouterr().out


def test_cli_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_cli("query", "--db", str(tmp_path / "none.db")) == 2
    assert "no news store here" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"headline": "h"}\n', encoding="utf-8")
    assert run_cli("ingest", str(bad), "--db", str(tmp_path / "n.db")) == 2
    assert "published_at: missing" in capsys.readouterr().err
    assert run_cli("ingest", str(bad), "--db", str(tmp_path / "n.db"), "--tz", "Mars/Base") == 2
    assert "IANA" in capsys.readouterr().err
    assert run_cli("ingest", str(bad), "--db", str(tmp_path / "n.db"), "--skip-invalid") == 0
    assert "1 rejected" in capsys.readouterr().out


def test_cli_fetch_against_a_local_server(
    server: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "n.db")
    code = run_cli(
        "fetch", f"{server}/feed.xml", "--db", db, "--captured-at", "2026-12-03T00:00:00Z"
    )
    assert code == 0 and "2 added" in capsys.readouterr().out
    assert run_cli("fetch", f"{server}/big.xml", "--db", db, "--max-bytes", "100") == 2
    assert "cap" in capsys.readouterr().err
    assert run_cli("fetch", f"{server}/nope.xml", "--db", db) == 2
    assert "HTTP 404" in capsys.readouterr().err
