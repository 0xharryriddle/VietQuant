"""Property test: the backtest macro feed never serves a value before its ``available_at``.

The oracle is a brute-force scan of every stored row (independent of the store's SQL and of
``panel._replay``): at instant ``t`` the visible rows are those with ``available_at <= t``;
per period the latest one wins; the served value is the one of the latest period end.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.core.domain import to_ns
from vietquant.data.provenance import Citation
from vietquant.macro.backtest import MacroFeed
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end
from vietquant.macro.store import MacroStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)] + [f"2024-{m:02d}" for m in range(1, 7)]


def _result(points: list[MacroPoint]) -> FetchResult:
    cite = Citation("fake", "/x", {}, T0, "0" * 64)
    return FetchResult(SeriesMeta("fake", "X", "X", "M"), tuple(points), cite)


def _oracle(rows: list[tuple[str, datetime, Decimal, str]], at: datetime, strict: bool):
    best: dict[str, tuple[datetime, Decimal, str]] = {}
    for period, avail, value, pit in rows:
        if avail > at or (strict and pit == "estimated"):
            continue
        if period not in best or avail > best[period][0]:
            best[period] = (avail, value, pit)
    if not best:
        return None, None
    top = max(best, key=lambda p: (period_end(p), p))
    return float(best[top][1]), best[top][2]


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("strict", [False, True])
def test_feed_matches_bruteforce_and_never_leaks(seed: int, strict: bool) -> None:
    rng = random.Random(seed)
    with MacroStore(":memory:") as store:
        # several fetches: provider-dated vintages, undated points (estimated / captured)
        fetch_time = datetime(2023, 3, 1, tzinfo=UTC)
        for _ in range(rng.randint(2, 5)):
            fetch_time += timedelta(days=rng.randint(10, 120), hours=rng.randint(0, 23))
            points = []
            for period in rng.sample(MONTHS, rng.randint(1, 8)):
                value = Decimal(rng.randint(1, 500)) / 10
                if rng.random() < 0.5:
                    lead = timedelta(days=rng.randint(1, 120), minutes=rng.randint(0, 1439))
                    avail = datetime.combine(period_end(period), datetime.min.time(), UTC) + lead
                    # a provider never states a future publication date
                    if avail > fetch_time:
                        avail = fetch_time
                    points.append(MacroPoint(period, value, avail, "vintage"))
                else:
                    points.append(MacroPoint(period, value))
            try:
                store.ingest(_result(sorted(points, key=lambda p: p.period)), fetched_at=fetch_time)
            except ValueError:
                continue  # conflicting identical instants are rejected atomically
        rows = [(r.period, r.available_at, r.value, r.pit) for r in store.history("fake:X")]
        feed = MacroFeed(store, [{"name": "x", "series": "fake:X"}], strict=strict)
        probes = [
            T0 - timedelta(days=700) + timedelta(hours=rng.randint(0, 24 * 900)) for _ in range(60)
        ]
        probes += [a for _, a, _, _ in rows] + [
            a - timedelta(microseconds=1) for _, a, _, _ in rows
        ]
        feed.prepare([to_ns(p) for p in probes])
        for at in probes:
            want_value, want_pit = _oracle(rows, at, strict)
            got = feed.value("x", to_ns(at))
            assert got == want_value, (seed, strict, at)
            if got is not None:
                # no served value may come from a row announced after `at`
                visible = [v for p, a, v, k in rows if a <= at and float(v) == got]
                assert visible, "feed returned a value no visible row carries"


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("transform", ["yoy", "pop", "diff"])
def test_transforms_use_only_rows_visible_at_the_instant(seed: int, transform: str) -> None:
    """``yoy``/``pop``/``diff`` compare the latest visible period with the *then-visible*
    comparison period: a later revision of that period must not reach back."""
    from vietquant.macro.panel import align

    rng = random.Random(1000 + seed)
    with MacroStore(":memory:") as store:
        points = []
        for period in MONTHS:
            end = datetime.combine(period_end(period), datetime.min.time(), UTC)
            first = end + timedelta(days=rng.randint(10, 40))
            points.append(MacroPoint(period, Decimal(rng.randint(50, 150)), first, "vintage", "v1"))
            if rng.random() < 0.6:  # a restatement months later
                later = first + timedelta(days=rng.randint(30, 400))
                points.append(
                    MacroPoint(period, Decimal(rng.randint(50, 150)), later, "vintage", "v2")
                )
        for p in points:  # one fetch per point keeps every revision (identical instants differ)
            store.ingest(_result([p]), fetched_at=datetime(2030, 1, 1, tzinfo=UTC))
        rows = [(r.period, r.available_at, r.value, r.pit) for r in store.history("fake:X")]
        instants = [datetime(2023, 1, 1, tzinfo=UTC) + timedelta(days=9 * k) for k in range(90)]
        got = align(store, "fake:X", instants, transform=transform)
        for at, value in zip(instants, got, strict=True):
            visible: dict[str, tuple[datetime, Decimal]] = {}
            for period, avail, val, _ in rows:
                if avail <= at and (period not in visible or avail > visible[period][0]):
                    visible[period] = (avail, val)
            if not visible:
                assert value is None
                continue
            top = max(visible, key=period_end)
            year, month = int(top[:4]), int(top[5:7])
            back = 12 if transform == "yoy" else 1
            index = year * 12 + month - 1 - back
            ref = f"{index // 12:04d}-{index % 12 + 1:02d}"
            if ref not in visible:
                assert value is None
                continue
            now, then = visible[top][1], visible[ref][1]
            want = now - then if transform == "diff" else (now - then) / abs(then) * 100
            assert value == want, (seed, transform, at)
