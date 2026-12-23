"""Position sizers: quantities worked out by hand (lot-rounded down)."""

from __future__ import annotations

import statistics
from decimal import Decimal
from types import SimpleNamespace

import pytest

from vietquant import layers
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.sizers import (
    SIZERS,
    AllIn,
    FixedRisk,
    FixedSize,
    KellyCapped,
    PercentOfEquity,
    Sizer,
    VolatilityTarget,
    sizer_from_spec,
    sizers,
)
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData
from vietquant.plugins import PluginError

D = Decimal
LOT = Instrument("A", lot_size=D(100))


def ctx_with(price="25.5", equity=1_000_000, cash=800_000, closes=None, instrument=LOT):
    return SimpleNamespace(
        instruments={instrument.symbol: instrument},
        portfolio=SimpleNamespace(equity=D(equity), cash=D(cash)),
        price=lambda s: D(price),
        history=lambda s, n, field="close": [D(str(c)) for c in (closes or [])][-n:],
    )


def test_fixed_size_rounds_down_to_lots():
    assert FixedSize(250).quantity(ctx_with(), "A") == 200
    assert FixedSize(99).quantity(ctx_with(), "A") == 0


def test_fixed_size_respects_max_fraction_of_equity():
    # 1% of 1,000,000 = 10,000 / 25.5 = 392 shares -> 300
    assert FixedSize(1000, max_fraction=0.01).quantity(ctx_with(), "A") == 300


def test_percent_of_equity():
    # 10% of 1,000,000 = 100,000 / 25.5 = 3921.6 shares -> 3900
    assert PercentOfEquity(10).quantity(ctx_with(), "A") == 3900
    assert PercentOfEquity(150).quantity(ctx_with(), "A") == 58800  # leverage allowed: 1.5x


def test_all_in_uses_available_cash_and_ignores_negative_cash():
    assert AllIn().quantity(ctx_with(), "A") == 31300  # 800,000 / 25.5 = 31372.5
    assert AllIn(0.5).quantity(ctx_with(), "A") == 15600  # 400,000 / 25.5 = 15686.3
    assert AllIn().quantity(ctx_with(cash=-5), "A") == 0


def test_fixed_risk_from_a_stop_price_distance_or_percent():
    ctx = ctx_with()
    # risk 1% of 1,000,000 = 10,000; stop 1.00 below -> 10,000 shares
    assert FixedRisk(0.01).quantity(ctx, "A", stop=D("24.5")) == 10000
    # a stop above the entry (a short) uses the absolute distance
    assert FixedRisk(0.01).quantity(ctx, "A", stop=D("26.5")) == 10000
    assert FixedRisk(0.01, stop_distance=D("2")).quantity(ctx, "A") == 5000
    # 4% of 25.5 = 1.02 -> 9803.9 shares -> 9800
    assert FixedRisk(0.01, stop_pct=0.04).quantity(ctx, "A") == 9800
    # capped to 20% of equity: 200,000 / 25.5 = 7843 -> 7800
    assert FixedRisk(0.01, stop_pct=0.04, max_fraction=0.2).quantity(ctx, "A") == 7800


def test_fixed_risk_futures_multiplier():
    future = Instrument("F", multiplier=D(100))
    ctx = ctx_with(price="1000", instrument=future)
    # risk 10,000 / (10 points * 100 per point) = 10 contracts
    assert FixedRisk(0.01).quantity(ctx, "F", stop=D(990)) == 10


def test_fixed_risk_needs_a_stop():
    with pytest.raises(ValueError, match="stop"):
        FixedRisk(0.01).quantity(ctx_with(), "A")
    with pytest.raises(ValueError, match="positive"):
        FixedRisk(0.01).quantity(ctx_with(), "A", stop=D("25.5"))


def test_kelly_discrete_scale_and_cap():
    # f* = 0.6 - 0.4 / 1.5 = 1/3; half Kelly = 1/6 of equity
    half = KellyCapped(win_prob=0.6, payoff=1.5, scale=0.5)
    assert half.full_kelly == pytest.approx(1 / 3)
    assert half.fraction == pytest.approx(1 / 6)
    assert half.quantity(ctx_with(), "A") == 6500  # 166,667 / 25.5 = 6535.9
    full = KellyCapped(win_prob=0.6, payoff=1.5, cap=0.25)
    assert full.fraction == 0.25
    assert full.quantity(ctx_with(), "A") == 9800  # 250,000 / 25.5 = 9803.9
    assert KellyCapped(win_prob=0.3, payoff=1.0).quantity(ctx_with(), "A") == 0  # negative edge


def test_kelly_continuous_edge():
    sizer = KellyCapped(mu=0.001, variance=0.0100, scale=1.0, cap=1.0)
    assert sizer.full_kelly == pytest.approx(0.1)
    assert sizer.quantity(ctx_with(), "A") == 3900  # 100,000 / 25.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"win_prob": 0.6},
        {"win_prob": 1.0, "payoff": 1.0},
        {"win_prob": 0.6, "payoff": 0.0},
        {"win_prob": 0.6, "payoff": 1.0, "mu": 0.1, "variance": 1.0},
        {"mu": 0.1},
        {"mu": 0.1, "variance": 0.0},
        {"win_prob": 0.6, "payoff": 1.0, "scale": 0.0},
    ],
)
def test_kelly_rejects_inconsistent_inputs(kwargs):
    with pytest.raises(ValueError):
        KellyCapped(**kwargs)


def test_volatility_target_uses_the_sample_stdev_of_returns():
    closes = [100, 101, 100, 102, 101]
    rets = [b / a - 1 for a, b in zip(closes, closes[1:], strict=False)]
    vol = statistics.stdev(rets) * 252**0.5
    sizer = VolatilityTarget(target=0.10, window=4, max_leverage=1.0)
    ctx = ctx_with(closes=closes)
    assert sizer.volatility(ctx, "A") == pytest.approx(vol)
    weight = min(1.0, 0.10 / vol)
    expected = int(D(str(weight)) * D(1_000_000) / D("25.5") / 100) * 100
    assert weight < 1.0
    assert sizer.quantity(ctx, "A") == expected
    # too little history: no estimate, no position
    assert sizer.quantity(ctx_with(closes=closes[:3]), "A") == 0
    # a constant series has zero volatility: the leverage cap applies
    flat = ctx_with(closes=[100] * 5)
    assert VolatilityTarget(window=4, max_leverage=0.5).quantity(flat, "A") == 19600  # 500,000/25.5


def test_sizer_from_spec_and_validation():
    assert sizer_from_spec({"name": "percent", "percent": 5}) == PercentOfEquity(5)
    assert sizer_from_spec("all_in") == AllIn()
    assert isinstance(sizer_from_spec(FixedSize(100)), Sizer)
    with pytest.raises(ValueError, match="unknown sizer"):
        sizer_from_spec("nope")
    with pytest.raises(ValueError, match="invalid parameters"):
        sizer_from_spec({"name": "fixed", "bogus": 1})
    with pytest.raises(ValueError, match="percent"):
        PercentOfEquity(0)
    with pytest.raises(ValueError, match="float"):
        FixedSize(1.5)
    for spec in ({"name": "fixed", "size": True}, {"name": "fixed_risk", "stop_distance": True}):
        with pytest.raises(ValueError, match="not a bool"):  # JSON true is not one share
            sizer_from_spec(spec)
    with pytest.raises(ValueError, match="direction"):
        PercentOfEquity(10).order(ctx_with(), "A", "sideways")


class Enter(Strategy):
    name = "enter"

    def __init__(self, sizer, direction, bar=1, **order):
        super().__init__()
        self.sizer, self.direction, self.bar, self.order_kwargs = sizer, direction, bar, order
        self.ids = []

    def on_bar(self, ctx):
        if ctx.ts_ns // NS_PER_DAY == self.bar:
            self.ids.append(self.sizer.order(ctx, "A", self.direction, **self.order_kwargs))


def run_enter(sizer, direction, **order):
    bars = [
        Bar("A", (i + 1) * NS_PER_DAY, D(50), D(50), D(50), D(50), D(1_000_000)) for i in range(4)
    ]
    strategy = Enter(sizer, direction, **order)
    result = run_backtest(
        MarketData.from_bars(bars),
        {"A": Instrument("A", lot_size=D(100))},
        strategy,
        BacktestConfig(initial_cash=D(1_000_000)),
    )
    return strategy, result


def test_order_sends_the_signed_lot_rounded_quantity_through_the_engine():
    strategy, result = run_enter(PercentOfEquity(10), "long")
    assert [(f.side.value, f.quantity) for f in result.fills] == [("buy", D(2000))]  # 100,000 / 50
    strategy, result = run_enter(PercentOfEquity(10), "short")
    assert [(f.side.value, f.quantity) for f in result.fills] == [("sell", D(2000))]


def test_order_returns_zero_below_one_lot_and_passes_stop_and_limit():
    strategy, result = run_enter(FixedSize(50), 1)
    assert strategy.ids == [0] and result.fills == ()
    strategy, result = run_enter(FixedRisk(0.01), 1, stop=D(49), limit=D(50))
    # risk 10,000 / 1.00 = 10,000 shares (limit 50 fills at the 50 bar)
    assert [f.quantity for f in result.fills] == [D(10000)]


# ------------------------------------------------------------------ the sizers slot


class HalfOfCash(Sizer):
    name = "half_of_cash"

    def __init__(self, floor: int = 0) -> None:
        self.floor = floor

    def notional(self, ctx, symbol, price, stop):
        return max(ctx.portfolio.cash / 2, D(self.floor))


def test_sizers_slot_lists_the_built_ins():
    assert layers.slot("sizers") is sizers and sizers.group == "vietquant.sizers"
    fund = {"evidence_kelly", "drawdown_cushion"}  # registered by the fund layer, loaded lazily
    assert sizers.names() == sorted({*SIZERS, *fund})
    assert set(SIZERS) == {"fixed", "percent", "all_in", "fixed_risk", "kelly", "vol_target"}
    assert all(sizers.get(name) is cls for name, cls in SIZERS.items())
    from vietquant.fund.sizing import DrawdownCushion, EvidenceKelly

    assert sizers.get("evidence_kelly") is EvidenceKelly
    assert sizers.get("drawdown_cushion") is DrawdownCushion


def test_a_plugged_in_sizer_is_built_from_a_spec(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("sizers", "half_of_cash", HalfOfCash)
    try:
        assert "half_of_cash" in sizers.names()
        sizer = sizer_from_spec({"name": "half_of_cash", "floor": 10})
        assert isinstance(sizer, HalfOfCash) and sizer.floor == 10
        assert sizer_from_spec("half_of_cash").quantity(ctx_with(), "A") == 15600  # 400,000 / 25.5
        with pytest.raises(ValueError, match="invalid parameters for sizer half_of_cash"):
            sizer_from_spec({"name": "half_of_cash", "bogus": 1})
    finally:
        layers.unplug("sizers", "half_of_cash")
    with pytest.raises(ValueError, match="unknown sizer 'half_of_cash'"):
        sizer_from_spec("half_of_cash")


def test_a_switched_off_sizer_is_refused(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("sizers", "kelly")
    try:
        assert "kelly" not in sizers.names()
        with pytest.raises(ValueError, match="switched off"):
            sizer_from_spec({"name": "kelly", "win_prob": 0.6, "payoff": 1.5})
    finally:
        layers.enable("sizers", "kelly")
    assert isinstance(sizer_from_spec({"name": "kelly", "win_prob": 0.6, "payoff": 1.5}), Sizer)


@pytest.mark.parametrize("value", [FixedSize(100), Strategy, lambda **params: FixedSize(100)])
def test_only_sizer_classes_plug_into_the_slot(value):
    with pytest.raises(PluginError, match="Sizer subclass"):
        layers.plug("sizers", "not_a_sizer", value)
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("sizers", "fixed", HalfOfCash)
    assert "not_a_sizer" not in sizers.known()
