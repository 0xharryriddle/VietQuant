from __future__ import annotations

import random
from decimal import Decimal

import pytest

from vietquant.backtest.portfolio import Portfolio, Position
from vietquant.core.domain import AssetClass, Fill, Instrument, Side

D = Decimal
EQUITY = Instrument("AAA")
FUTURE = Instrument("FUT", asset_class=AssetClass.FUTURE, multiplier=D("50"))


def fill(symbol: str, side: Side, qty: str, price: str, fee: str = "0") -> Fill:
    return Fill(1, symbol, side, D(qty), D(price), 0, D(fee))


def portfolio(cash: str = "100000") -> Portfolio:
    return Portfolio(D(cash), {"AAA": EQUITY, "FUT": FUTURE})


def test_long_round_trip_with_fees_matches_hand_computation():
    p = portfolio()
    p.apply(fill("AAA", Side.BUY, "10", "100", fee="1"))
    assert p.cash == D("98999")
    assert p.position("AAA") == Position("AAA", D("10"), D("100"), D("0"))
    p.mark({"AAA": D("110")})
    assert p.unrealized_pnl == D("100")
    assert p.equity == D("100099")

    p.apply(fill("AAA", Side.BUY, "10", "120", fee="1"))  # average up: (1000 + 1200) / 20
    assert p.position("AAA").avg_price == D("110")

    p.apply(fill("AAA", Side.SELL, "5", "130", fee="1"))
    assert p.realized_pnl == D("100")
    assert p.position("AAA").quantity == D("15")
    assert p.position("AAA").avg_price == D("110")
    assert p.fees_paid == D("3")


def test_short_then_flip_to_long_resets_average_price():
    p = portfolio()
    p.apply(fill("AAA", Side.SELL, "10", "100"))
    assert p.position("AAA").quantity == D("-10")
    p.mark({"AAA": D("90")})
    assert p.unrealized_pnl == D("100")
    assert p.net_exposure == D("-900") and p.gross_exposure == D("900")

    p.apply(fill("AAA", Side.BUY, "15", "95"))  # covers 10 (+50 gain), opens long 5 at 95
    position = p.position("AAA")
    assert (position.quantity, position.avg_price) == (D("5"), D("95"))
    assert p.realized_pnl == D("50")
    p.mark({"AAA": D("100")})
    assert p.unrealized_pnl == D("25")


def test_long_to_short_flip_and_full_close():
    p = portfolio()
    p.apply(fill("AAA", Side.BUY, "10", "100"))
    p.apply(fill("AAA", Side.SELL, "14", "110"))  # +100 realized, short 4 at 110
    assert p.realized_pnl == D("100")
    assert (p.position("AAA").quantity, p.position("AAA").avg_price) == (D("-4"), D("110"))
    p.apply(fill("AAA", Side.BUY, "4", "112"))  # short loses 8
    assert p.realized_pnl == D("92")
    assert p.positions == ()
    assert p.position("AAA").avg_price == 0
    assert p.unrealized_pnl == 0
    assert p.equity == D("100092")


def test_multiplier_scales_cash_and_pnl():
    p = portfolio()
    p.apply(fill("FUT", Side.BUY, "2", "100"))
    assert p.cash == D("100000") - D("10000")
    p.mark({"FUT": D("101")})
    assert p.unrealized_pnl == D("100")
    assert p.market_value("FUT") == D("10100")
    p.apply(fill("FUT", Side.SELL, "2", "103"))
    assert p.realized_pnl == D("300")
    assert p.equity == D("100300")


def test_conservation_invariants_hold_over_random_fill_sequences():
    rng = random.Random(11)
    p = portfolio()
    tolerance = D("1e-18")
    for _ in range(400):
        symbol = rng.choice(["AAA", "FUT"])
        side = rng.choice([Side.BUY, Side.SELL])
        price = D(rng.randint(5_000, 15_000)) / 100
        p.apply(fill(symbol, side, str(rng.randint(1, 30)), str(price), fee=str(rng.randint(0, 5))))
        p.mark(
            {"AAA": D(rng.randint(5_000, 15_000)) / 100, "FUT": D(rng.randint(5_000, 15_000)) / 100}
        )
        by_value = p.cash + sum(p.market_value(pos.symbol) for pos in p.positions)
        assert abs(p.equity - by_value) <= tolerance
        by_pnl = p.initial_cash + p.realized_pnl + p.unrealized_pnl - p.fees_paid
        assert abs(p.equity - by_pnl) <= tolerance


def test_snapshot_reports_current_state():
    p = portfolio()
    p.apply(fill("AAA", Side.BUY, "3", "10", fee="0.5"))
    snap = p.snapshot(42)
    assert snap.ts_ns == 42
    assert snap.cash == D("99969.5") and snap.equity == D("99999.5")
    assert snap.fees_paid == D("0.5")
    assert snap.positions == p.positions


def test_copy_is_independent():
    p = portfolio()
    twin = p.copy()
    twin.apply(fill("AAA", Side.BUY, "1", "10"))
    assert p.positions == () and p.cash == D("100000")
    assert twin.cash == D("99990")


def test_rejects_invalid_usage():
    p = portfolio()
    with pytest.raises(ValueError):
        p.apply(fill("ZZZ", Side.BUY, "1", "10"))
    with pytest.raises(ValueError):
        p.mark({"AAA": D("0")})
    with pytest.raises(ValueError):
        p.position("ZZZ")
    with pytest.raises(ValueError):
        Portfolio(D("-1"), {"AAA": EQUITY})
    with pytest.raises(ValueError):
        Portfolio(D("1"), {"EUR": Instrument("EUR", currency="EUR")})
