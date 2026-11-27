"""Build a synthetic point-in-time macro store and HOSE-style bars for tutorial 27.

Everything is made up and deterministic. A fake provider named ``demo`` is registered in this
process and its series are ingested into ``macro.sqlite`` (the store ``vietquant macro`` reads):

``demo:VN_CPI_YOY``   monthly inflation, %. Provider-stated release dates (``pit="vintage"``): the
                      first release of a month on the 6th of the next one, and one revision of
                      2026-03 published on 2026-06-05, after the first release.
``demo:VN_PMI``       monthly activity index. No release dates, so the store estimates them from
                      the provider's ``publication_lag`` (``pit="estimated"``).
``demo:POLICY_RATE``  policy rate, % a year, one row per decision day (``pit="release"``).
``demo:VNDUSD``       VND per USD, one row per business day, known at 01:00 UTC (``pit="release"``).

``bars.csv`` holds two stocks on the tick ladder. The lab configs next to this script are copied
into the output directory so their relative paths (``macro.sqlite``, ``bars.csv``) resolve.

Run from the repository root:  python examples/macro/make_store.py OUT_DIR
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
import shutil
import sys
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo, register_macro_provider
from vietquant.macro.store import MacroStore

HERE = Path(__file__).resolve().parent
#: When the synthetic store was "fetched": after every date used below.
FETCHED_AT = datetime(2026, 11, 27, 6, 0, tzinfo=UTC)
FIRST_BAR, LAST_BAR = date(2025, 9, 1), date(2026, 10, 30)


def _months(first: tuple[int, int], last: tuple[int, int]) -> Iterable[tuple[int, int]]:
    year, month = first
    while (year, month) <= last:
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def _business_days(first: date, last: date) -> Iterable[date]:
    day = first
    while day <= last:
        if day.weekday() < 5:
            yield day
        day += timedelta(days=1)


def _dec(value: float) -> Decimal:
    return Decimal(f"{value:.2f}")


def _release(day: date, hour: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, tzinfo=UTC)


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _cpi_points() -> list[MacroPoint]:
    rng = random.Random(27)
    points = []
    for i, (year, month) in enumerate(_months((2023, 1), (2026, 10))):
        value = 3.6 + 1.6 * math.sin(2 * math.pi * i / 24 + 1.0) + rng.gauss(0, 0.12)
        ny, nm = _next_month(year, month)
        points.append(
            MacroPoint(f"{year}-{month:02d}", _dec(value), _release(date(ny, nm, 6)), "vintage")
        )
        if (year, month) == (2026, 3):  # the revision: published two months after the first value
            points.append(
                MacroPoint(
                    "2026-03",
                    _dec(value - 0.45),
                    _release(date(2026, 6, 5)),
                    "vintage",
                    revision="2026-06",
                )
            )
    return points


def _pmi_points() -> list[MacroPoint]:
    rng = random.Random(28)
    return [
        MacroPoint(
            f"{y}-{m:02d}", _dec(50 + 3.2 * math.sin(2 * math.pi * i / 18) + rng.gauss(0, 0.3))
        )
        for i, (y, m) in enumerate(_months((2023, 1), (2026, 10)))
    ]


def _rate_points() -> list[MacroPoint]:
    decisions = [
        (date(2023, 1, 1), "4.50"),
        (date(2025, 11, 14), "4.25"),
        (date(2026, 6, 15), "4.75"),
    ]
    return [
        MacroPoint(day.isoformat(), Decimal(rate), _release(day), "release")
        for day, rate in decisions
    ]


def _fx_points() -> list[MacroPoint]:
    rng = random.Random(29)
    rate, points = 25_300.0, []
    for day in _business_days(date(2025, 8, 1), LAST_BAR):
        rate *= math.exp(0.00012 + rng.gauss(0, 0.0012))
        points.append(
            MacroPoint(day.isoformat(), _dec(round(rate)), _release(day, hour=1), "release")
        )
    return points


_SERIES: dict[str, tuple[SeriesMeta, list[MacroPoint]]] = {}


def _build() -> None:
    meta = {
        "VN_CPI_YOY": SeriesMeta(
            "demo",
            "VN_CPI_YOY",
            "Synthetic Vietnam CPI, year on year",
            "M",
            "percent",
            "VNM",
            "cpi_yoy",
            "NSA",
            source_url="https://example.invalid/demo",
            license="synthetic",
        ),
        "VN_PMI": SeriesMeta(
            "demo",
            "VN_PMI",
            "Synthetic Vietnam manufacturing PMI",
            "M",
            "index",
            "VNM",
            "pmi",
            "SA",
            source_url="https://example.invalid/demo",
            license="synthetic",
        ),
        "POLICY_RATE": SeriesMeta(
            "demo",
            "POLICY_RATE",
            "Synthetic policy rate",
            "D",
            "percent_pa",
            "VNM",
            "policy_rate",
            source_url="https://example.invalid/demo",
            license="synthetic",
        ),
        "VNDUSD": SeriesMeta(
            "demo",
            "VNDUSD",
            "Synthetic VND per USD",
            "D",
            "VND per USD",
            "VNM",
            "fx_usd",
            source_url="https://example.invalid/demo",
            license="synthetic",
        ),
    }
    points = {
        "VN_CPI_YOY": _cpi_points(),
        "VN_PMI": _pmi_points(),
        "POLICY_RATE": _rate_points(),
        "VNDUSD": _fx_points(),
    }
    for code, item in meta.items():
        _SERIES[code] = (item, points[code])


class DemoProvider:
    """A fake macro provider: serves the series above from memory."""

    info = MacroProviderInfo(
        "demo",
        "Synthetic demo data",
        "four made-up Vietnam series",
        ("VNM",),
        False,
        "n/a",
        "https://example.invalid/terms",
        "https://example.invalid/docs",
        "synthetic",
    )
    #: PMI-style releases come a few days after the month ends (made up for the demo).
    publication_lag = {"M": 3, "D": 1}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        needle = query.lower()
        found = [
            m for m, _ in _SERIES.values() if needle in m.title.lower() or needle in m.code.lower()
        ]
        return found[:limit]

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        meta, points = _SERIES[code]
        digest = hashlib.sha256(repr([(p.period, str(p.value)) for p in points]).encode())
        cite = Citation("demo", f"/synthetic/{code}", {}, FETCHED_AT, digest.hexdigest())
        return FetchResult(meta, tuple(points), cite)


def _tick(price: float) -> int:
    return 10 if price < 10_000 else 50 if price < 50_000 else 100


def _snap(price: float) -> int:
    return max(_tick(price), round(price / _tick(price)) * _tick(price))


def write_bars(path: Path, seed: int = 5) -> None:
    rng = random.Random(seed)
    close = {"VNA": 42_000.0, "VNB": 27_500.0}
    with path.open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
        for day in _business_days(FIRST_BAR, LAST_BAR):
            stamp = datetime(day.year, day.month, day.day, 8, tzinfo=UTC).isoformat()
            for symbol in close:
                ref = close[symbol]
                r = max(-0.065, min(0.065, 0.0004 + rng.gauss(0, 0.014)))
                new = _snap(ref * math.exp(r))
                op = _snap(ref * math.exp(rng.gauss(0, 0.003)))
                hi = _snap(max(op, new) * (1 + abs(rng.gauss(0, 0.003))))
                lo = _snap(min(op, new) * (1 - abs(rng.gauss(0, 0.003))))
                out.writerow(
                    [symbol, stamp, op, hi, lo, new, int(900_000 * math.exp(rng.gauss(0, 0.4)))]
                )
                close[symbol] = new


def build(out_dir: Path) -> Path:
    """Write ``macro.sqlite``, ``bars.csv`` and the lab configs into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    store_path = out_dir / "macro.sqlite"
    if store_path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(f"{store_path}{suffix}").unlink(missing_ok=True)
    if not _SERIES:
        _build()
    try:
        register_macro_provider("demo", DemoProvider)
    except ValueError:  # already registered by an earlier call in this process
        pass
    provider = DemoProvider()
    with MacroStore(store_path) as store:
        for code in _SERIES:
            store.ingest(provider.fetch(code), lag=provider.publication_lag, fetched_at=FETCHED_AT)
    write_bars(out_dir / "bars.csv")
    for config in sorted(HERE.glob("*.json")):
        shutil.copy(config, out_dir / config.name)
    return store_path


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    path = build(target)
    print(f"wrote {path}, {target / 'bars.csv'} and the lab configs")
