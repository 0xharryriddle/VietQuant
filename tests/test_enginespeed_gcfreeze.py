"""The engine's heap freeze must never disturb a collector state it did not create."""

from __future__ import annotations

import gc
from decimal import Decimal as D

import pytest

from vietquant.backtest import strategy as S
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.data.bars import MarketData, synthetic_universe


def _run(seen: list[int] | None = None):
    from datetime import UTC, datetime

    insts, bars = synthetic_universe(
        ["A"], start=datetime(2025, 1, 1, tzinfo=UTC), periods=30, seed=1
    )

    class Probe(S.BuyAndHold):
        def on_bar(self, ctx):
            if seen is not None:
                seen.append(gc.get_freeze_count())
            super().on_bar(ctx)

    return run_backtest(
        MarketData.from_bars(bars), insts, Probe(), BacktestConfig(initial_cash=D(100_000))
    )


@pytest.fixture(autouse=True)
def _clean_gc():
    gc.unfreeze()
    yield
    gc.unfreeze()


def test_freezes_during_the_run_and_thaws_after(monkeypatch):
    monkeypatch.delenv("VIETQUANT_GC_FREEZE", raising=False)
    seen: list[int] = []
    _run(seen)
    assert seen and min(seen) > 0
    assert gc.get_freeze_count() == 0


def test_a_heap_frozen_by_someone_else_stays_frozen(monkeypatch):
    monkeypatch.delenv("VIETQUANT_GC_FREEZE", raising=False)
    gc.freeze()
    before = gc.get_freeze_count()
    assert before > 0
    _run()
    # frozen objects are still freed when their last reference goes, so the count may fall a
    # little (another thread is enough); an unfreeze would bring it to zero
    assert gc.get_freeze_count() > before // 2


def test_env_zero_leaves_gc_untouched(monkeypatch):
    monkeypatch.setenv("VIETQUANT_GC_FREEZE", "0")
    seen: list[int] = []
    _run(seen)
    assert set(seen) == {0}
    assert gc.get_freeze_count() == 0
