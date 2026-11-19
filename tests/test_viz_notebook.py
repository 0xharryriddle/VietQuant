"""Notebook embedding: escaped ``srcdoc`` iframe, no external references."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.viz import notebook, render_dashboard


@pytest.fixture(scope="module")
def run() -> lab.BacktestRun:
    return lab.run_backtest_config(
        {
            "title": 'NB </script><img src=x onerror="boom()">',
            "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 1}},
            "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        }
    )


class _Frames(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.found: list[dict[str, str | None]] = []
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        if tag == "iframe":
            self.found.append(dict(attrs))


def test_repr_html_is_a_single_sandboxed_iframe(run: lab.BacktestRun) -> None:
    out = run._repr_html_()
    frames = _Frames()
    frames.feed(out)
    assert frames.tags == ["iframe"] and len(frames.found) == 1
    attrs = frames.found[0]
    assert attrs["sandbox"] == "allow-scripts"
    assert "height:720px" in (attrs["style"] or "")
    # the attribute round-trips to exactly the standalone page: nothing was lost or injected
    assert attrs["srcdoc"] == render_dashboard(run.payload).replace("\r", "")
    assert "<script" not in out and "<img" not in out and 'onerror="' not in out


def test_no_external_urls_in_embedded_page(run: lab.BacktestRun) -> None:
    out = run._repr_html_()
    outer = _Frames()
    outer.feed(out)
    inner_html = outer.found[0]["srcdoc"] or ""
    assert not re.search(r"https?://", html.unescape(out) + inner_html)
    inner = _Frames()
    inner.feed(inner_html)
    assert not {"link", "img", "iframe", "a"} & set(inner.tags)
    assert all(attrs.get("src") is None for attrs in inner.found)


def test_show_height_is_validated_and_applied(run: lab.BacktestRun) -> None:
    assert "height:300px" in notebook.show(run.payload, height=300)._repr_html_()
    for bad in (0, 199, 5001, -5):
        with pytest.raises(ValueError, match="height"):
            notebook.show(run.payload, height=bad)
    for wrong in (True, 720.5, "720"):
        with pytest.raises(TypeError, match="height"):
            notebook.show(run.payload, height=wrong)  # type: ignore[arg-type]


def test_show_validates_payload_before_embedding(run: lab.BacktestRun) -> None:
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        notebook.show({"kind": "backtest", "title": "x"})


def test_book_run_and_dataset_render_in_notebooks(tmp_path: Path) -> None:
    book = lab.simulate_book({"duration_s": 3, "seed": 1, "depth": 3})
    assert book.spec.depth == 3 and book.simulation.snapshots
    assert "<iframe" in book._repr_html_()
    saved = notebook.show(book.payload).save(tmp_path / "b" / "book.html")
    assert saved.read_text(encoding="utf-8").startswith("<!doctype html>")
