"""Product adapters: thread, article, video brief, paper config; gates, determinism, errors."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pytest
from products_support import make_card, series_artifacts

from vietquant import layers
from vietquant.cli.product import add_product_parser, run_product_command
from vietquant.plugins import PluginError
from vietquant.products import (
    PRODUCTS,
    ProductError,
    article_from_card,
    fact_sheet_from_card,
    make_product,
    runtime_config_from_card,
    thread_from_card,
    video_brief_from_card,
)
from vietquant.products.adapters import product_formats, product_kinds, products
from vietquant.studio.textcheck import DISCLAIMER, check_numbers, x_length


def test_thread_passes_gates_and_is_deterministic() -> None:
    card = make_card()
    posts = thread_from_card(card)
    assert posts == thread_from_card(card)
    assert all(x_length(p) <= 280 for p in posts)
    assert posts[0].startswith("The 10/40 crossover returned 12.5%")
    assert any(DISCLAIMER["en"] in p for p in posts)
    text = "\n".join(posts)
    assert "Trials counted: 3 of 20" in text and f"`{card.id}`" in text
    assert check_numbers(text, fact_sheet_from_card(card).allowed_numbers("en")) == []


def test_thread_vietnamese_card() -> None:
    posts = thread_from_card(make_card("vi"))
    text = "\n".join(posts)
    assert "Số lần thử được đếm: 3 trên 20" in text
    assert any(DISCLAIMER["vi"] in p for p in posts)
    with pytest.raises(ProductError, match="lang"):
        thread_from_card(make_card("vi"), lang="en")


def test_thread_and_article_refuse_advice_wording() -> None:
    card = make_card(claim="You should buy now: the crossover returned 12.5%.")
    with pytest.raises(ProductError) as err:
        thread_from_card(card)
    assert any("should buy" in issue for issue in err.value.issues)
    vi = make_card("vi", claim="Nên mua ngay: lợi suất 12,5%.")
    with pytest.raises(ProductError, match="nên mua"):
        article_from_card(vi)


def test_as_of_comes_from_period_or_must_be_given() -> None:
    card = make_card()
    assert "31 Dec 2025" in "\n".join(thread_from_card(card))
    assert "5 Mar 2026" in "\n".join(thread_from_card(card, as_of="2026-03-05"))
    bare = make_card(provenance={"command": "x"})
    with pytest.raises(ProductError, match="as_of"):
        thread_from_card(bare)
    with pytest.raises(ProductError, match="not an ISO date"):
        thread_from_card(card, as_of="03/05/2026")


def test_article_has_sections_method_block_and_numbers_from_the_card() -> None:
    card = make_card()
    text = article_from_card(card)
    assert text == article_from_card(card)
    for heading in ("## Result", "## Figures", "## Evidence", "## Limits", "## Method and data"):
        assert heading in text
    assert "| Total return | 12.50% | vs buy and hold 9.10% |" in text
    assert DISCLAIMER["en"] in text
    assert "Data (sha256): `" + "ab" * 32 + "`" in text
    body = text.split("<!-- method -->")[0]
    assert check_numbers(body, fact_sheet_from_card(card).allowed_numbers("en")) == []


def test_article_refuses_a_card_without_numbers_it_can_trust() -> None:
    card = make_card()
    broken = replace(card, limits=("Guaranteed returns of 40%.",)).sealed()
    with pytest.raises(ProductError, match="guaranteed"):
        article_from_card(broken)


def test_video_brief_from_series_artifacts_parses() -> None:
    from vietquant.video.brief import parse_brief

    card = make_card(artifacts=series_artifacts())
    brief = video_brief_from_card(card, target_seconds=60)
    assert brief == video_brief_from_card(card, target_seconds=60)
    parsed = parse_brief(brief)
    assert parsed.subject().id == "equity" and parsed.benchmark().id == "bench"
    assert parsed.target_seconds == 60.0 and parsed.lang == "en"
    assert any("Synthetic" in s["name"] for s in brief["sources"])


def test_video_brief_missing_series_says_what_is_missing() -> None:
    with pytest.raises(ProductError, match="stores no series"):
        video_brief_from_card(make_card())
    no_subject = tuple({**a, "role": "peer"} for a in series_artifacts())
    with pytest.raises(ProductError, match="subject"):
        video_brief_from_card(make_card(artifacts=no_subject))


@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\r"])
def test_video_brief_reads_csv_series_and_checks_the_hash(tmp_path: Path, line_end: str) -> None:
    import hashlib

    rows = line_end.join(["date,value", *(f"2025-03-{d:02d},{100 + d}" for d in range(3, 9))])
    (tmp_path / "eq.csv").write_bytes(rows.encode())
    sha = hashlib.sha256(rows.encode()).hexdigest()
    art = {"kind": "series", "id": "equity", "role": "subject", "path": "eq.csv", "sha256": sha}
    brief = video_brief_from_card(make_card(artifacts=(art,)), base_dir=tmp_path)
    assert len(brief["series"][0]["points"]) == 6
    bad = {**art, "sha256": "0" * 64}
    with pytest.raises(ProductError, match="differs"):
        video_brief_from_card(make_card(artifacts=(bad,)), base_dir=tmp_path)
    with pytest.raises(ProductError, match="relative"):
        video_brief_from_card(make_card(artifacts=(art,)))


def test_paper_config_builds_a_node_and_never_goes_live() -> None:
    from vietquant.runtime.node import TradingNode

    card = make_card()
    config = runtime_config_from_card(card)
    assert config["mode"] == "backtest"
    assert config["strategies"] == [
        {"name": "bar:sma_crossover", "params": {"fast": 10, "slow": 40}}
    ]
    assert config["venue"]["commission_bps"] == "10"
    assert "i_understand_this_sends_real_orders" not in config
    assert config == runtime_config_from_card(card)
    node = TradingNode(config)
    assert node.mode == "backtest"
    paper = runtime_config_from_card(
        card,
        provider="binance",
        symbols=["BTCUSDT"],
        instruments=["BINANCE:BTCUSDT"],
        duration_s=60,
    )
    assert paper["mode"] == "paper" and paper["venue"]["type"] == "paper"
    assert paper["feeds"][0]["channels"] == ["bars"] and paper["run"] == {"duration_s": 60}
    assert paper["strategies"][0]["instruments"] == ["BINANCE:BTCUSDT"]


def test_paper_config_errors_name_the_missing_piece() -> None:
    with pytest.raises(ProductError, match="backtest card"):
        runtime_config_from_card(make_card(kind="study"))
    with pytest.raises(ProductError, match="provenance.config.strategy"):
        runtime_config_from_card(make_card(provenance={"data": {"source": "x"}}))
    with pytest.raises(ProductError, match="symbols and instruments"):
        runtime_config_from_card(make_card(), provider="binance")
    odd = {"strategy": {"name": "x"}, "data": {"parquet": "p"}}
    with pytest.raises(ProductError, match="cannot be replayed"):
        runtime_config_from_card(make_card(provenance={"config": odd}))


def test_make_product_formats() -> None:
    card = make_card()
    assert json.loads(make_product(card, "thread", fmt="json"))["posts"]
    assert "\n\n---\n\n" in make_product(card, "thread")
    assert make_product(card, "pitch", fmt="html").startswith("<!doctype html>")
    with pytest.raises(ProductError, match="not available"):
        make_product(card, "article", fmt="html")
    with pytest.raises(ProductError, match="unknown product"):
        make_product(card, "podcast")
    assert set(PRODUCTS) == {"thread", "article", "video-brief", "paper", "pitch"}


def _cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    add_product_parser(parser.add_subparsers(dest="command", required=True))
    return run_product_command(parser.parse_args(argv))


def test_cli_make_writes_by_suffix_and_rejects_bad_input(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    card = make_card(artifacts=series_artifacts())
    path = card.write(tmp_path / "card.json")
    out = tmp_path / "out" / "brief.json"
    assert _cli(["product", "make", str(path), "--as", "video-brief", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["series"][0]["id"] == "equity"
    thread = tmp_path / "t.md"
    assert _cli(["product", "make", str(path), "--as", "thread", "--out", str(thread)]) == 0
    assert "(1/" in thread.read_text()
    assert _cli(["product", "make", str(path), "--as", "paper"]) == 0
    assert json.loads(capsys.readouterr().out.split("wrote")[-1].split("\n", 1)[1])["mode"]
    assert (
        _cli(["product", "make", str(path), "--as", "thread", "--out", str(tmp_path / "t.pdf")])
        == 2
    )
    assert "use a .json" in capsys.readouterr().err
    tampered = json.loads(path.read_text())
    tampered["claim"] = "Something else entirely."
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(tampered), encoding="utf-8")
    assert _cli(["product", "make", str(bad), "--as", "thread"]) == 2
    assert "hash check" in capsys.readouterr().err
    plain = make_card().write(tmp_path / "plain.json")
    assert _cli(["product", "make", str(plain), "--as", "video-brief"]) == 2
    assert "stores no series" in capsys.readouterr().err


@product_formats("md", "txt")
def _summary(card, *, fmt, as_of, base_dir, **options) -> str:
    prefix = "# " if fmt == "md" else ""
    return f"{prefix}{card.title}\n\n{card.claim}{options.get('suffix', '')}\n"


def test_products_slot_lists_exactly_the_built_in_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("products")
    assert registry is products and registry.slot == "products"
    assert registry.names() == sorted(PRODUCTS)
    assert product_kinds() == PRODUCTS


def test_plugged_in_product_is_made_like_a_built_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    card = make_card()
    layers.plug("products", "one-pager", _summary)
    try:
        assert product_kinds() == (*PRODUCTS, "one-pager")
        assert make_product(card, "one-pager") == f"# {card.title}\n\n{card.claim}\n"
        assert make_product(card, "one-pager", fmt="txt").startswith(card.title)
        with pytest.raises(ProductError, match="one-pager: format 'html' not available"):
            make_product(card, "one-pager", fmt="html")
        with pytest.raises(ProductError, match="forbidden phrase"):
            make_product(card, "one-pager", suffix=" You should buy it.")
        path = card.write(tmp_path / "card.json")
        out = tmp_path / "page.txt"
        assert _cli(["product", "make", str(path), "--as", "one-pager", "--out", str(out)]) == 0
        assert out.read_text(encoding="utf-8").startswith(card.title)
    finally:
        layers.unplug("products", "one-pager")
    with pytest.raises(ProductError, match="unknown product 'one-pager'"):
        make_product(card, "one-pager")
    with pytest.raises(SystemExit):
        _cli(["product", "make", str(path), "--as", "one-pager"])
    assert "unknown product 'one-pager'" in capsys.readouterr().err


def test_switched_off_product_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    card = make_card()
    path = card.write(tmp_path / "card.json")
    layers.disable("products", "article")
    try:
        assert "article" not in product_kinds()
        with pytest.raises(ProductError, match="switched off"):
            make_product(card, "article")
        with pytest.raises(SystemExit):
            _cli(["product", "make", str(path), "--as", "article"])
        assert "switched off" in capsys.readouterr().err
        assert make_product(card, "thread")
    finally:
        layers.enable("products", "article")
    assert make_product(card, "article") == article_from_card(card)


def test_products_slot_refuses_an_adapter_without_formats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    with pytest.raises(PluginError, match="is not a callable adapter"):
        layers.plug("products", "no-formats", lambda card, **options: "text")
    with pytest.raises(PluginError, match="is not a callable adapter"):
        layers.plug("products", "not-callable", "text")
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("products", "thread", _summary)
