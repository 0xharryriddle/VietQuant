"""Ledger: PnL identities, average cost, margin, T+n settlement, seeding and reconciliation."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import Side, to_ns
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.events import AccountEvent, FillEvent, PositionEvent

D = Decimal
CAL = TradingCalendar("test", UTC, ())  # always open, Monday-Friday


def rules(id_: str, **kw) -> MarketRules:
    base = dict(
        id=id_,
        name=id_,
        currency="USD",
        calendar=CAL,
        ticks=TickLadder.flat("0.01"),
        fees=FeeSchedule(commission_bps=D(10), sell_tax_bps=D(5)),
    )
    return MarketRules(**{**base, **kw})


BOOK = {
    "X:CASH": rules("t.cash"),
    "X:BIG": rules("t.big", multiplier=D(100)),
    "X:FUT": rules("t.fut", multiplier=D(10), margin=D("0.1"), fees=FeeSchedule(per_contract=D(1))),
    "X:T2": rules("t.t2", settlement_days=2, sell_unsettled=False, allow_short=False),
    "X:EUR": rules("t.eur", currency="EUR"),
}


def fill(instrument, side, qty, price, ts=0, fee="0") -> FillEvent:
    return FillEvent(
        ts_event=ts,
        ts_init=ts,
        client_order_id="C",
        instrument=instrument,
        side=side,
        price=D(price),
        quantity=D(qty),
        fee=D(fee),
    )


def ledger(cash="100000") -> Accounting:
    return Accounting(D(cash), "USD", BOOK.__getitem__)


def ns(year, month, day, hour=12) -> int:
    return to_ns(datetime(year, month, day, hour, tzinfo=UTC))


def assert_identities(acct: Accounting) -> None:
    value = sum(
        (p.market_value for p in acct.positions() if BOOK[p.instrument].margin is None), D(0)
    )
    margined = sum(
        (p.unrealized_pnl for p in acct.positions() if BOOK[p.instrument].margin is not None), D(0)
    )
    assert acct.equity == acct.cash + value + margined
    # average prices that are not exactly representable are rounded at the 28th digit
    pnl = acct.initial_cash + acct.realized_pnl + acct.unrealized_pnl - acct.fees_paid
    assert abs(acct.equity - pnl) < D("1e-15")


def test_average_cost_realized_pnl_and_flip():
    acct = ledger()
    acct.apply_fill(fill("X:CASH", Side.BUY, 10, "100"))
    acct.apply_fill(fill("X:CASH", Side.BUY, 10, "110"))
    pos = acct.position("X:CASH")
    assert pos.quantity == D(20) and pos.average_price == D(105)
    acct.apply_fill(fill("X:CASH", Side.SELL, 5, "120"))
    pos = acct.position("X:CASH")
    assert pos.quantity == D(15) and pos.average_price == D(105)  # average cost unchanged
    assert pos.realized_pnl == D(75)  # 5 * (120 - 105)
    acct.apply_fill(fill("X:CASH", Side.SELL, 25, "100"))  # closes 15, opens 10 short
    pos = acct.position("X:CASH")
    assert pos.quantity == D(-10) and pos.average_price == D(100)
    assert pos.realized_pnl == D(75) + 15 * (D(100) - 105)
    acct.mark("X:CASH", D(90))
    assert pos.unrealized_pnl == 0  # snapshots are immutable; re-read for the new mark
    assert acct.position("X:CASH").unrealized_pnl == D(100)  # short 10 gains 10 each
    acct.apply_fill(fill("X:CASH", Side.BUY, 10, "90"))
    assert acct.quantity("X:CASH") == 0 and acct.position("X:CASH").average_price == 0
    assert_identities(acct)


def test_random_fill_sequences_keep_the_accounting_identities():
    rng = random.Random(7)
    acct = ledger()
    prices = {i: D("100") for i in ("X:CASH", "X:BIG", "X:FUT")}
    for step in range(400):
        instrument = rng.choice(list(prices))
        prices[instrument] = max(D("1"), prices[instrument] + D(rng.randint(-300, 300)) / 100)
        side = rng.choice((Side.BUY, Side.SELL))
        qty = rng.randint(1, 20)
        fee = D(rng.randint(0, 200)) / 100
        acct.apply_fill(fill(instrument, side, qty, prices[instrument], ts=step, fee=fee))
        acct.mark(instrument, prices[instrument] + D(rng.randint(-100, 100)) / 100)
        if step % 7 == 0:
            assert_identities(acct)
    assert_identities(acct)
    assert acct.fees_paid > 0 and acct.gross_exposure >= abs(acct.net_exposure)


def test_events_report_position_and_account_after_each_fill():
    acct = ledger("1000")
    pos, account = acct.apply_fill(fill("X:CASH", Side.BUY, 4, "50", ts=5, fee="2"))
    assert isinstance(pos, PositionEvent) and isinstance(account, AccountEvent)
    assert (pos.quantity, pos.average_price, pos.settled) == (D(4), D(50), D(4))
    assert account.cash == D(1000) - 200 - 2 and account.equity == D(998)
    assert account.buying_power == account.cash and account.margin_used == 0
    assert account.currency == "USD" and pos.ts_init == 5


def test_margined_products_book_no_notional_and_report_margin():
    acct = ledger("10000")
    acct.apply_fill(fill("X:FUT", Side.BUY, 2, "100", fee="2"))
    assert acct.cash == D(10000) - 2  # no notional leaves cash
    acct.mark("X:FUT", D(105))
    assert acct.equity == D(10000) - 2 + 2 * 5 * 10
    assert acct.margin_used == D(2) * 105 * 10 * D("0.1")  # 210
    assert acct.buying_power == acct.cash + 100 - 210
    assert_identities(acct)

    events = acct.settle_variation({"X:FUT": D(105)}, ts_ns=9)  # daily mark-to-market
    assert acct.cash == D(10000) - 2 + 100 and acct.position("X:FUT").average_price == D(105)
    assert acct.equity == D(10000) - 2 + 100  # settling moves PnL into cash, not equity
    assert acct.position("X:FUT").realized_pnl == D(100)
    assert [e.kind for e in events] == ["position", "account"]
    acct.apply_fill(fill("X:FUT", Side.SELL, 2, "103", fee="2"))
    assert acct.position("X:FUT").realized_pnl == D(100) + 2 * (D(103) - 105) * 10
    assert_identities(acct)
    with pytest.raises(ValueError, match="not a margined"):
        acct.settle_variation({"X:CASH": D(1)}, 0)


def test_trial_fill_predicts_equity_and_gross_exactly():
    acct = ledger()
    acct.apply_fill(fill("X:BIG", Side.BUY, 3, "50"))
    acct.apply_fill(fill("X:FUT", Side.SELL, 2, "40", fee="2"))
    acct.mark("X:BIG", D(52))
    acct.mark("X:FUT", D(38))
    for instrument, side, qty, price in (
        ("X:BIG", Side.SELL, 5, "55"),  # flips long to short
        ("X:BIG", Side.BUY, 4, "51"),
        ("X:FUT", Side.BUY, 3, "37"),  # flips short to long
        ("X:CASH", Side.BUY, 7, "12"),
    ):
        before = (acct.equity, acct.cash, acct.fees_paid)
        predicted = acct.trial_fill(instrument, side, D(qty), D(price), D("1.5"))
        assert (acct.equity, acct.cash, acct.fees_paid) == before  # trial changes nothing
        twin = ledger()
        twin.apply_fill(fill("X:BIG", Side.BUY, 3, "50"))
        twin.apply_fill(fill("X:FUT", Side.SELL, 2, "40", fee="2"))
        twin.mark("X:BIG", D(52))
        twin.mark("X:FUT", D(38))
        twin.apply_fill(fill(instrument, side, qty, price, fee="1.5"))
        assert predicted == (twin.equity, twin.gross_exposure), instrument


def test_t_plus_2_settlement_ledger_locks_shares_and_proceeds_until_due():
    acct = ledger("10000")
    monday = ns(2025, 3, 3)  # T+2 -> Wednesday 2025-03-05 00:00 UTC
    acct.apply_fill(fill("X:T2", Side.BUY, 100, "10", ts=monday))
    pos = acct.position("X:T2")
    assert pos.quantity == D(100) and pos.settled == D(0)
    assert acct.settled_quantity("X:T2") == 0
    assert acct.next_settlement_ns == ns(2025, 3, 5, 0)
    assert acct.on_time(ns(2025, 3, 4, 23)) == []  # not yet
    events = acct.on_time(ns(2025, 3, 5, 0))
    assert [e.kind for e in events] == ["position", "account"]
    assert acct.settled_quantity("X:T2") == D(100) and acct.next_settlement_ns is None

    acct.apply_fill(fill("X:T2", Side.SELL, 40, "11", ts=ns(2025, 3, 5), fee="1"))
    proceeds = D(40) * 11 - 1
    assert acct.unsettled_cash == proceeds
    assert acct.cash == D(10000) - 1000 + proceeds  # cash includes unsettled proceeds ...
    assert acct.buying_power == acct.cash - proceeds  # ... buying power does not
    assert acct.position("X:T2").settled == D(60)
    acct.on_time(ns(2025, 3, 7, 0))  # Friday: T+2 of Wednesday
    assert acct.unsettled_cash == 0 and acct.buying_power == acct.cash


def test_settlement_skips_weekends_and_sells_consume_settled_shares_first():
    acct = ledger("10000")
    thursday = ns(2025, 3, 6)
    acct.apply_fill(fill("X:T2", Side.BUY, 50, "10", ts=ns(2025, 3, 3)))
    acct.on_time(ns(2025, 3, 5))
    acct.apply_fill(fill("X:T2", Side.BUY, 30, "10", ts=thursday))  # due Monday 2025-03-10
    assert acct.next_settlement_ns == ns(2025, 3, 10, 0)
    assert acct.position("X:T2").settled == D(50)
    acct.apply_fill(fill("X:T2", Side.SELL, 20, "10", ts=thursday))
    assert acct.position("X:T2").settled == D(30)  # 20 settled shares left, the 30 new ones locked
    assert acct.quantity("X:T2") == D(60)
    acct.on_time(ns(2025, 3, 10))
    assert acct.position("X:T2").settled == D(60)
    assert_identities(acct)


def test_seed_starts_from_an_existing_account_and_keeps_identities():
    acct = ledger("0")
    seeded = PositionEvent(
        ts_event=0,
        ts_init=0,
        instrument="X:CASH",
        quantity=D(10),
        average_price=D(20),
        settled=D(10),
    )
    acct.seed(D(500), [seeded])
    assert acct.cash == 500 and acct.equity == D(700) == acct.initial_cash
    acct.mark("X:CASH", D(25))
    assert acct.equity == D(750)
    assert_identities(acct)
    with pytest.raises(RuntimeError):
        acct.seed(D(1))


def test_reconcile_positions_reports_every_difference():
    acct = ledger()
    acct.apply_fill(fill("X:CASH", Side.BUY, 10, "10"))
    acct.apply_fill(fill("X:BIG", Side.BUY, 1, "10"))
    broker = [
        PositionEvent(
            ts_event=0,
            ts_init=0,
            instrument="X:CASH",
            quantity=D(10),
            average_price=D(10),
            settled=D(10),
        ),
        PositionEvent(
            ts_event=0,
            ts_init=0,
            instrument="X:BIG",
            quantity=D(2),
            average_price=D(10),
            settled=D(2),
        ),
        PositionEvent(
            ts_event=0,
            ts_init=0,
            instrument="X:FUT",
            quantity=D(1),
            average_price=D(1),
            settled=D(1),
        ),
    ]
    issues = acct.reconcile_positions(broker)
    assert issues == [
        "X:BIG: broker position 2, local position 1",
        "X:FUT: broker position 1, local position 0",
    ]
    matching = [broker[0], replace(broker[1], quantity=D(1))]
    assert acct.reconcile_positions(matching) == []


def test_currency_mismatch_and_bad_construction_are_rejected():
    acct = ledger()
    with pytest.raises(ValueError, match="multi-currency"):
        acct.apply_fill(fill("X:EUR", Side.BUY, 1, "10"))
    with pytest.raises(ValueError):
        Accounting(D(-1), "USD", BOOK.__getitem__)
    with pytest.raises(ValueError):
        Accounting(D(1), "", BOOK.__getitem__)
