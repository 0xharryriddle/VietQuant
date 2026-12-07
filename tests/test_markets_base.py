"""Contract tests of ``vietquant.markets.base`` and the market registry (synthetic rules)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from vietquant.core.domain import Side
from vietquant.markets import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
    get_market,
    list_markets,
    register_market,
    unregister_market,
)

D = Decimal
HANOI = ZoneInfo("Asia/Ho_Chi_Minh")


def _calendar(**kwargs) -> TradingCalendar:
    sessions = kwargs.pop(
        "sessions",
        (
            Session(Phase.CONTINUOUS, time(9, 0), time(11, 30)),
            Session(Phase.CONTINUOUS, time(13, 0), time(15, 0)),
        ),
    )
    return TradingCalendar("test", HANOI, sessions, **kwargs)


def _rules(**kwargs) -> MarketRules:
    defaults = {
        "id": "test.venue",
        "name": "Test",
        "currency": "USD",
        "calendar": _calendar(),
        "ticks": TickLadder.flat("0.05"),
        "lot_size": D(100),
    }
    return MarketRules(**{**defaults, **kwargs})


# --- sessions and calendars -------------------------------------------------------------------


def test_session_requires_start_before_end_and_a_phase() -> None:
    with pytest.raises(ValueError, match="start must be before"):
        Session(Phase.CONTINUOUS, time(10), time(10))
    with pytest.raises(ValueError, match="start must be before"):
        Session(Phase.CONTINUOUS, time(11), time(10))
    with pytest.raises(TypeError, match="Phase"):
        Session("continuous", time(9), time(10))  # type: ignore[arg-type]


def test_overlapping_sessions_are_rejected_but_touching_ones_are_fine() -> None:
    with pytest.raises(ValueError, match="overlap"):
        _calendar(
            sessions=(
                Session(Phase.CONTINUOUS, time(9), time(11)),
                Session(Phase.CLOSING_AUCTION, time(10, 59), time(11, 30)),
            )
        )
    touching = _calendar(
        sessions=(
            Session(Phase.CLOSING_AUCTION, time(14, 30), time(15)),
            Session(Phase.CONTINUOUS, time(9), time(14, 30)),  # given out of order
        )
    )
    assert [s.phase for s in touching.regular] == [Phase.CONTINUOUS, Phase.CLOSING_AUCTION]


def test_weekmask_must_be_weekdays() -> None:
    with pytest.raises(ValueError, match="weekmask"):
        _calendar(weekmask=(0, 1, 7))


def test_phase_at_uses_local_time_and_exclusive_end() -> None:
    cal = _calendar()
    # 2026-03-02 is a Monday.  02:00 UTC == 09:00 in Ho Chi Minh City (UTC+7).
    assert cal.phase_at(datetime(2026, 3, 2, 2, 0, tzinfo=UTC)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 3, 2, 1, 59, 59, tzinfo=UTC)) is Phase.CLOSED
    # The lunch gap is CLOSED and the session end (11:30 local) is exclusive.
    assert cal.phase_at(datetime(2026, 3, 2, 4, 30, tzinfo=UTC)) is Phase.CLOSED
    assert cal.phase_at(datetime(2026, 3, 2, 4, 29, 59, tzinfo=UTC)) is Phase.CONTINUOUS
    with pytest.raises(ValueError, match="timezone-aware"):
        cal.phase_at(datetime(2026, 3, 2, 9, 0))


def test_weekend_holiday_rule_and_special_days() -> None:
    half = (Session(Phase.CONTINUOUS, time(9), time(10)),)
    cal = _calendar(
        holidays=[date(2026, 3, 3)],
        special={date(2026, 3, 4): half},
        holiday_rule=lambda d: d == date(2026, 3, 5),
    )
    assert not cal.is_trading_day(date(2026, 2, 28))  # Saturday
    assert not cal.is_trading_day(date(2026, 3, 3))  # explicit holiday
    assert not cal.is_trading_day(date(2026, 3, 5))  # rule holiday
    assert cal.sessions(date(2026, 3, 3)) == ()
    assert cal.sessions(date(2026, 3, 4)) == half
    assert cal.sessions(date(2026, 3, 2)) == cal.regular
    # A special entry never revives a closed day.
    closed = _calendar(holidays=[date(2026, 3, 4)], special={date(2026, 3, 4): half})
    assert closed.sessions(date(2026, 3, 4)) == ()


def test_trading_day_arithmetic_skips_weekends_and_holidays() -> None:
    cal = _calendar(holidays=[date(2026, 3, 3)])
    assert cal.next_trading_day(date(2026, 2, 27)) == date(2026, 3, 2)  # Friday -> Monday
    assert cal.next_trading_day(date(2026, 3, 2)) == date(2026, 3, 4)  # skips the holiday
    assert cal.add_trading_days(date(2026, 3, 2), 0) == date(2026, 3, 2)
    assert cal.add_trading_days(date(2026, 3, 2), 2) == date(2026, 3, 5)
    assert cal.trading_days(date(2026, 2, 27), date(2026, 3, 6)) == [
        date(2026, 2, 27),
        date(2026, 3, 2),
        date(2026, 3, 4),
        date(2026, 3, 5),
        date(2026, 3, 6),
    ]
    with pytest.raises(ValueError, match="nonnegative"):
        cal.add_trading_days(date(2026, 3, 2), -1)


def test_empty_sessions_mean_always_open() -> None:
    cal = TradingCalendar("always", UTC, (), weekmask=range(7))
    (only,) = cal.sessions(date(2026, 3, 1))  # a Sunday
    assert only.phase is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 3, 1, 0, 0, tzinfo=UTC)) is Phase.CONTINUOUS


def test_no_trading_day_within_ten_years_raises() -> None:
    cal = _calendar(holiday_rule=lambda d: True)
    with pytest.raises(ValueError, match="no trading day"):
        cal.next_trading_day(date(2026, 3, 2))


# --- tick ladders ------------------------------------------------------------------------------


def test_ladder_validation() -> None:
    with pytest.raises(ValueError, match="start at price 0"):
        TickLadder(((D(1), D("0.01")),))
    with pytest.raises(ValueError, match="start at price 0"):
        TickLadder(())
    with pytest.raises(ValueError, match="strictly increasing"):
        TickLadder(((D(0), D("0.01")), (D(10), D("0.05")), (D(10), D("0.1"))))
    with pytest.raises(ValueError, match="strictly increasing"):
        TickLadder(((D(0), D("0.01")), (D(10), D("0.05")), (D(5), D("0.1"))))
    with pytest.raises(ValueError, match="positive"):
        TickLadder(((D(0), D("0")),))
    with pytest.raises(ValueError, match="positive"):
        TickLadder.flat("-0.01")


def test_ladder_tick_changes_exactly_at_the_bound() -> None:
    ladder = TickLadder(((D(0), D("0.0001")), (D(1), D("0.01"))))
    assert ladder.tick(D("0.9999")) == D("0.0001")
    assert ladder.tick(D(1)) == D("0.01")
    assert ladder.on_grid(D("0.9999"))
    assert ladder.on_grid(D("1.01"))
    assert not ladder.on_grid(D("1.005"))


def test_ladder_round_is_never_more_aggressive() -> None:
    ladder = TickLadder.flat("0.05")
    assert ladder.round(D("10.03"), Side.BUY) == D("10.00")
    assert ladder.round(D("10.03"), Side.SELL) == D("10.05")
    assert ladder.round(D("10.03")) == D("10.05")
    assert ladder.round(D("10.025")) == D("10.00")  # half-even on an exact tie
    assert ladder.round(D("10.05"), Side.BUY) == D("10.05")  # already on the grid
    assert ladder.round(D("10.05"), Side.SELL) == D("10.05")


# --- price band --------------------------------------------------------------------------------


def test_band_pct_must_be_a_fraction() -> None:
    for bad in ("0", "1", "-0.1", "1.5"):
        with pytest.raises(ValueError, match="pct"):
            PriceBand(D(bad))


def test_band_rounds_inward_to_the_tick_grid() -> None:
    ladder = TickLadder.flat("0.05")
    floor, ceiling = PriceBand(D("0.07")).limits(D("10.03"), ladder)
    # Raw limits are 9.3279 and 10.7321: the ceiling goes down and the floor goes up.
    assert (floor, ceiling) == (D("9.35"), D("10.70"))
    assert ladder.on_grid(floor) and ladder.on_grid(ceiling)
    assert floor > D("10.03") * D("0.93") and ceiling < D("10.03") * D("1.07")
    with pytest.raises(ValueError, match="reference"):
        PriceBand(D("0.07")).limits(D(0), ladder)


def test_band_uses_the_tick_of_the_limit_price_not_the_reference() -> None:
    ladder = TickLadder(((D(0), D("0.01")), (D(10), D("0.05"))))
    floor, ceiling = PriceBand(D("0.1")).limits(D("9.50"), ladder)
    assert ceiling == D("10.45")  # raw 10.45 lies in the 0.05 regime
    assert floor == D("8.55")


# --- fees --------------------------------------------------------------------------------------


def test_fee_schedule_components() -> None:
    fees = FeeSchedule(
        commission_bps=D(15), sell_tax_bps=D(10), per_contract=D("2.5"), min_commission=D(1)
    )
    # notional 100 * 20 * 2 = 4000: commission 6, tax only on sells, 100 contracts * 2.5.
    assert fees.fee(Side.BUY, D(100), D(20), D(2)) == D(6) + D(250)
    assert fees.fee(Side.SELL, D(100), D(20), D(2)) == D(6) + D(4) + D(250)
    # The minimum commission binds on small notionals.
    small = FeeSchedule(commission_bps=D(1), min_commission=D(1))
    assert small.fee(Side.BUY, D(1), D(10), D(1)) == D(1)
    # Short (negative) quantities are charged on their absolute size.
    assert fees.fee(Side.BUY, D(-100), D(20), D(2)) == fees.fee(Side.BUY, D(100), D(20), D(2))


# --- market rules ------------------------------------------------------------------------------


def test_rules_validation_names_the_field() -> None:
    with pytest.raises(ValueError, match="region.venue"):
        _rules(id="nodot")
    with pytest.raises(ValueError, match="lot_size"):
        _rules(lot_size=D(0))
    with pytest.raises(ValueError, match="settlement_days"):
        _rules(settlement_days=-1)
    with pytest.raises(ValueError, match="margin"):
        _rules(margin=D(0))
    with pytest.raises(ValueError, match="margin"):
        _rules(margin=D("1.5"))
    assert _rules(margin=D(1)).margin == D(1)


def test_check_order_enforces_each_rule_in_turn() -> None:
    rules = _rules(band=PriceBand(D("0.07")), max_order_quantity=D(1000))
    ref = D("10.00")
    assert rules.check_order(Side.BUY, D(100), D("10.00"), ref) is None
    assert rules.check_order(Side.BUY, D(100), None, None) is None  # market order
    assert "positive" in rules.check_order(Side.BUY, D(0), D("10"), ref)
    assert "positive" in rules.check_order(Side.BUY, D(-5), D("10"), ref)
    assert "lot size" in rules.check_order(Side.BUY, D(150), D("10"), ref)
    assert "maximum" in rules.check_order(Side.BUY, D(1100), D("10"), ref)
    assert "tick grid" in rules.check_order(Side.BUY, D(100), D("10.02"), ref)
    assert "band" in rules.check_order(Side.BUY, D(100), D("10.75"), ref)
    assert "band" in rules.check_order(Side.SELL, D(100), D("9.25"), ref)
    assert rules.check_order(Side.BUY, D(100), D("10.70"), ref) is None  # on the ceiling
    assert rules.check_order(Side.SELL, D(100), D("9.25"), None) is None  # no reference: no band


def test_odd_lots_skip_only_the_lot_check() -> None:
    rules = _rules(odd_lot_allowed=True, max_order_quantity=D(500))
    assert rules.check_order(Side.BUY, D(37), D("10"), None) is None
    assert "maximum" in rules.check_order(Side.BUY, D(501), D("10"), None)
    assert rules.limits(D(10)) is None  # no band


def test_describe_is_json_ready() -> None:
    rules = _rules(band=PriceBand(D("0.07")), margin=D("0.1"), notes=("hello",))
    described = rules.describe()
    json.dumps(described)
    assert described["band_pct"] == "0.07"
    assert described["margin"] == "0.1"
    first = {"phase": "continuous", "start": "09:00:00", "end": "11:30:00"}
    assert described["sessions"][0] == first
    assert described["notes"] == ["hello"]


# --- registry ----------------------------------------------------------------------------------


def test_builtin_ids_are_listed() -> None:
    ids = list_markets()
    assert ids == sorted(ids)
    for market_id in (
        "vn.hose",
        "vn.hnx",
        "vn.upcom",
        "vn.vn30f",
        "us.equity",
        "crypto.spot",
        "crypto.perp",
        "fx.spot",
        "futures.cme",
    ):
        assert market_id in ids


def test_register_get_unregister_custom_market() -> None:
    rules = _rules(id="test.custom")
    register_market(rules)
    try:
        assert get_market("test.custom") is rules
        assert "test.custom" in list_markets()
        with pytest.raises(ValueError, match="already registered"):
            register_market(_rules(id="test.custom"))
    finally:
        unregister_market("test.custom")
    assert "test.custom" not in list_markets()
    with pytest.raises(ValueError, match="unknown market"):
        get_market("test.custom")
    with pytest.raises(ValueError, match="not a registered custom market"):
        unregister_market("test.custom")


def test_registry_rejects_builtin_overrides_and_non_rules() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_market(_rules(id="us.equity"))
    with pytest.raises(ValueError, match="not a registered custom market"):
        unregister_market("us.equity")  # built-ins cannot be removed
    with pytest.raises(ValueError, match="MarketRules"):
        register_market(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown market"):
        get_market("nowhere.market")


# --- the markets slot -------------------------------------------------------------------------


def test_markets_slot_lists_the_builtins() -> None:
    from vietquant import layers

    registry = layers.slot("markets")
    assert registry.names() == sorted(
        [
            "vn.hose",
            "vn.hose.etf",
            "vn.hnx",
            "vn.upcom",
            "vn.vn30f",
            "us.equity",
            "crypto.spot",
            "crypto.perp",
            "fx.spot",
            "futures.cme",
        ]
    )
    assert registry.names() == list_markets() and registry.group == "vietquant.markets"
    assert {row.source for row in registry.describe()} == {"builtin"}


def test_markets_slot_plug_disable_and_type_check(monkeypatch: pytest.MonkeyPatch) -> None:
    from vietquant import layers
    from vietquant.markets import get_rulebook
    from vietquant.plugins import PluginError

    monkeypatch.setattr(layers, "_session", {})
    rules = _rules(id="plug.venue")
    calls: list[int] = []

    def factory() -> MarketRules:
        calls.append(1)
        return _rules(id="plug.factory")

    layers.plug("markets", "plug.venue", rules)
    layers.plug("markets", "plug.factory", factory)
    layers.plug("markets", "plug.misnamed", rules)
    try:
        assert get_market("plug.venue") is rules
        assert get_rulebook("plug.venue").latest.rules is rules
        assert get_market("plug.factory") is get_market("plug.factory") and calls == [1]
        assert get_market("plug.factory").id == "plug.factory"
        assert {"plug.venue", "plug.factory"} <= set(list_markets())
        with pytest.raises(RuntimeError, match="wrong rules"):
            get_market("plug.misnamed")
    finally:
        for name in ("plug.venue", "plug.factory", "plug.misnamed"):
            layers.unplug("markets", name)
    with pytest.raises(ValueError, match="unknown market 'plug.venue'"):
        get_market("plug.venue")

    current = get_market("fx.spot")
    layers.disable("markets", "fx.spot")
    try:
        with pytest.raises(ValueError, match="switched off"):
            get_market("fx.spot")
        with pytest.raises(ValueError, match="switched off"):
            get_rulebook("fx.spot")
        assert "fx.spot" not in list_markets()
    finally:
        layers.enable("markets", "fx.spot")
    assert get_market("fx.spot") is current and "fx.spot" in list_markets()

    for wrong in (3, "vn.hose", object()):
        with pytest.raises(PluginError, match="is not a vietquant.markets.MarketRules"):
            layers.plug("markets", "plug.wrong", wrong)
    assert "plug.wrong" not in layers.slot("markets").known()
