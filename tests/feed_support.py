"""Helpers for the signal-feed tests: a feed log builder and synthetic prices."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from products_support import make_card

from vietquant.feed import init_feed, publish_signal

T0 = "2026-01-05T09:00:00+07:00"


def write_prices(path: Path, days: int = 120) -> Path:
    """AAA rises 1% a day, BBB falls 1% a day, from 2026-01-01 (calendar days)."""
    lines = ["date,AAA,BBB"]
    for i in range(days):
        day = date(2026, 1, 1) + timedelta(days=i)
        lines.append(f"{day.isoformat()},{100 * 1.01**i:.6f},{100 * 0.99**i:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def new_feed(tmp_path: Path, lang: str = "en") -> Path:
    path = tmp_path / "feed.jsonl"
    init_feed(
        path,
        name="demo",
        lang=lang,
        description="Synthetic demo feed",
        at="2026-01-01T08:00:00+07:00",
    )
    return path


def add_signal(path: Path, sid: str, instrument: str, exposure: float, horizon: int, at: str, **kw):
    return publish_signal(
        path, signal_id=sid, instrument=instrument, exposure=exposure, horizon_days=horizon,
        rationale=kw.pop("rationale", "Momentum z-score above its trailing median."),
        card=kw.pop("card", make_card()), at=at, **kw,
    )  # fmt: skip
