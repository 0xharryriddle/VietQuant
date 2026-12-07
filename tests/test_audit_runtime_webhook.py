"""Audit regressions: absurd alert numbers are refused at intake instead of crashing the node."""

from __future__ import annotations

import os
import time

import pytest
from test_runtimeops_webhook import NOW, SECRET, T0, WebhookIntake, make_runtime, market, sign

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

HUGE = {
    "qty": '{"symbol":"AAA","side":"buy","qty":1e999999,"ts":%d,"id":"q"}',
    "price": (
        '{"symbol":"AAA","side":"buy","qty":100,"type":"limit","price":1e999999,"ts":%d,"id":"q"}'
    ),
    "target": '{"symbol":"AAA","target_percent":1e999999,"ts":%d,"id":"q"}',
    "tiny": '{"symbol":"AAA","side":"buy","qty":1e-999999,"ts":%d,"id":"q"}',
}


@pytest.mark.parametrize("case", sorted(HUGE))
def test_out_of_range_numbers_are_refused_not_dispatched(case: str) -> None:
    raw = (HUGE[case] % T0).encode()
    intake = WebhookIntake(SECRET)
    with pytest.raises(Exception, match="range") as info:
        intake.check(raw, sign(SECRET, raw), now_ns=NOW)
    assert info.value.status == 422  # type: ignore[attr-defined]


def test_a_huge_quantity_alert_cannot_crash_the_node() -> None:
    rt, strategy = make_runtime()
    events = market()
    rt.start(events[0].ts_init)
    rt.process([events[0]])
    raw = (HUGE["qty"] % (events[0].ts_init // 10**9)).encode()
    answer = strategy.ingest(raw, sign(SECRET, raw), now_ns=events[0].ts_init)
    assert answer.status == 422 and answer.code == "bad_qty"
    rt.process([events[1]])  # no decimal.Overflow out of the dispatch
    assert not strategy.records


def test_a_gigantic_timestamp_is_refused_quickly() -> None:
    raw = b'{"symbol":"AAA","side":"buy","qty":100,"ts":1e1000000,"id":"q"}'
    started = time.perf_counter()
    with pytest.raises(Exception, match="range"):
        WebhookIntake(SECRET).check(raw, sign(SECRET, raw), now_ns=NOW)
    assert time.perf_counter() - started < 1.0 * _TIME_SCALE
