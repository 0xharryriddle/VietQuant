"""Stock-status timelines, restricted-stock periodic auctions and what-if scenario rulebooks."""

from __future__ import annotations

import io
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pytest

from vietquant.market.auction import AuctionOrder, uncross
from vietquant.markets import Phase, get_market, get_rulebook
from vietquant.markets.vn_history import (
    SCENARIOS,
    ScenarioRuleVersion,
    borrow_fee,
    official_versions,
    scenario_rulebook,
)
from vietquant.markets.vn_status import (
    HOSE_STATUS_CODES,
    Status,
    StatusSpell,
    StatusTimeline,
    can_amend,
    load_status_csv,
    parse_status,
    restricted_schedule,
    rules_for_status,
)

D = Decimal


def minutes(a: time, b: time) -> int:
    day = date(2026, 1, 1)
    return int((datetime.combine(day, b) - datetime.combine(day, a)) / timedelta(minutes=1))


def test_restricted_schedule_has_the_cited_number_of_auctions():
    schedule = restricted_schedule()
    periodic = [w for w in schedule if w.kind == "periodic"]
    assert len(periodic) == 15  # HOSE rulebook section 3: periodic auctions 1..15
    assert [w.index for w in periodic] == list(range(1, 16))
    assert len(schedule) == 17  # opening + 15 periodic + closing
    assert all(minutes(w.start, w.end) == 15 for w in schedule)
    assert schedule[0].start == time(9, 0) and schedule[0].order_types == ("LO", "ATO")
    assert schedule[-1].end == time(14, 45) and schedule[-1].order_types == ("LO", "ATC")
    assert all(w.order_types == ("LO",) for w in periodic)
    # nine before lunch (09:15-11:30), six after (13:00-14:30)
    assert sum(w.end <= time(11, 30) for w in periodic) == 9
    assert periodic[0].start == time(9, 15) and periodic[8].end == time(11, 30)
    assert periodic[9].start == time(13, 0) and periodic[-1].end == time(14, 30)
    # contiguous windows apart from the lunch break
    for a, b in zip(schedule, schedule[1:], strict=False):
        assert a.end == b.start or (a.end, b.start) == (time(11, 30), time(13, 0))


def test_amend_lock_windows():
    assert can_amend(time(9, 16)) and can_amend(time(9, 24, 59))
    assert not can_amend(time(9, 25))  # last 5 minutes of periodic auction 1
    assert not can_amend(time(9, 5))  # opening auction
    assert not can_amend(time(14, 35))  # closing auction
    assert not can_amend(time(12, 0))  # lunch break
    assert can_amend(time(13, 1)) and not can_amend(time(14, 26))
    w = restricted_schedule()[1]
    assert w.amend_locked_from == time(9, 25)


def test_restricted_rules_are_periodic_lo_only_without_odd_lots():
    hose = get_market("vn.hose")
    rules = rules_for_status(hose, Status.RESTRICTED)
    assert rules is not None and rules_for_status(hose, Status.CONTROL_RESTRICTED) is not None
    auctions = [
        s
        for s in rules.calendar.regular
        if s.phase in (Phase.OPENING_AUCTION, Phase.CLOSING_AUCTION)
    ]
    assert len(auctions) == 17
    assert not any(s.phase is Phase.CONTINUOUS for s in rules.calendar.regular)
    assert rules.order_types == ("LO", "ATO", "ATC") and "MTL" not in rules.order_types
    assert not rules.odd_lot_allowed
    assert rules.check_order("buy", D(150), D(20_000), D(20_000))  # odd quantity refused
    assert rules.check_order("buy", D(200), D(20_000), D(20_000)) is None
    assert any("rulebook" in n.lower() or "http" in n for n in rules.notes)
    # other statuses keep the profile; suspended stocks do not trade
    for s in (Status.NORMAL, Status.WARNING, Status.CONTROL, Status.DELISTING_PENDING):
        assert rules_for_status(hose, s) is hose
    assert rules_for_status(hose, Status.SUSPENDED) is None
    with pytest.raises(ValueError, match="HOSE only"):
        rules_for_status(get_market("vn.hnx"), Status.RESTRICTED)


def test_each_periodic_auction_uncrosses_at_the_closed_form_price():
    # a 3-order book: buy 300 @ 20,200, buy 200 @ 20,100, sell 250 @ 20,100; reference 20,000
    bids = [AuctionOrder(1, 300, D(20_200)), AuctionOrder(2, 200, D(20_100))]
    asks = [AuctionOrder(3, 250, D(20_100))]
    res = uncross(bids, asks, D(20_000), tick=D(50), floor=D(18_600), ceiling=D(21_400))
    # D(p) = 500 for p <= 20,100 and 300 up to 20,200; S(p) = 250 from 20,100: volume 250 on
    # [20,100, 20,200]; |imbalance| is 250 at 20,100 but 50 above it; among the tied 20,150 and
    # 20,200 the one closest to the reference 20,000 is 20,150.
    assert (res.price, res.volume, res.imbalance) == (D(20_150), 250, 50)
    assert [tuple(f) for f in res.fills] == [(1, 3, D(20_150), 250)]


def test_status_codes_and_parsing():
    assert HOSE_STATUS_CODES["C&R"] is Status.CONTROL_RESTRICTED
    assert parse_status("res") is Status.RESTRICTED and parse_status("SLS") is Status.SUSPENDED
    assert parse_status("delisting_pending") is Status.DELISTING_PENDING
    assert parse_status("WFR") is Status.WARNING and parse_status("NWE") is Status.NORMAL
    with pytest.raises(ValueError):
        parse_status("bogus")


CSV = """symbol,start,end,status,code
AAA,2026-03-02,2026-03-20,warning,WID
AAA,2026-03-20,2026-04-10,RES,
AAA,2026-06-01,,SUS,SLS
BBB,2026-01-05,,C&R,
"""


def test_timeline_loading_queries_and_rejection():
    tl = load_status_csv(io.StringIO(CSV))
    assert tl.symbols == ("AAA", "BBB")
    assert tl.status_on("AAA", date(2026, 3, 1)) is Status.NORMAL
    assert tl.status_on("AAA", date(2026, 3, 19)) is Status.WARNING
    assert tl.status_on("AAA", date(2026, 3, 20)) is Status.RESTRICTED  # half-open spells
    assert tl.status_on("AAA", date(2026, 4, 10)) is Status.NORMAL
    assert tl.status_on("AAA", date(2027, 1, 1)) is Status.SUSPENDED  # open-ended
    assert tl.status_on("CCC", date(2026, 1, 1)) is Status.NORMAL
    with pytest.raises(ValueError, match="overlap"):
        StatusTimeline(
            [
                StatusSpell("X", date(2026, 1, 1), date(2026, 2, 1), Status.WARNING),
                StatusSpell("X", date(2026, 1, 20), None, Status.CONTROL),
            ]
        )
    with pytest.raises(ValueError, match="after start"):
        StatusSpell("X", date(2026, 2, 1), date(2026, 2, 1), Status.WARNING)
    with pytest.raises(ValueError, match="line 2"):
        load_status_csv(io.StringIO("symbol,start,end,status\nX,2026-01-01,,nonsense\n"))


def test_status_rulebook_switches_sessions_on_the_spell_dates():
    tl = load_status_csv(io.StringIO(CSV))
    hose = get_market("vn.hose")
    book = tl.rulebook("AAA", hose)
    normal = book.at(date(2026, 3, 1)).rules
    assert normal is hose and book.at(date(2026, 3, 19)).rules is hose  # warning trades normally
    restricted = book.at(date(2026, 3, 25)).rules
    assert restricted.order_types == ("LO", "ATO", "ATC")
    assert book.at(date(2026, 4, 10)).rules is hose  # back to the board
    assert book.at(date(2026, 4, 9)).rules.order_types == ("LO", "ATO", "ATC")
    assert all(v.sources for v in book.versions[1:])


def test_scenarios_are_flagged_and_excluded_from_official_history():
    base = get_rulebook("vn.hose")
    before_ids = [v.effective for v in base.versions]
    book = scenario_rulebook(
        "controlled_short_t0", base, effective=date(2027, 1, 4), borrow_fee_apr="0.08"
    )
    last = book.latest
    assert isinstance(last, ScenarioRuleVersion) and last.scenario is True
    assert last.summary.startswith("[SCENARIO - not law]")
    assert last.rules.allow_short and last.rules.settlement_days == 0 and last.rules.sell_unsettled
    assert last.term("borrow_fee_apr") == "0.08" and last.term("locate_required") == "true"
    assert any("SCENARIO" in n for n in last.rules.notes)
    # before the effective date the official rules apply, unchanged
    assert book.at(date(2026, 12, 31)).rules is base.at(date(2026, 12, 31)).rules
    assert not book.at(date(2026, 12, 31)).rules.allow_short
    # official history excludes the what-if and the registry never contains one
    assert official_versions(book) == tuple(v for v in book.versions if v is not last)
    assert [v.effective for v in get_rulebook("vn.hose").versions] == before_ids
    assert all(not getattr(v, "scenario", False) for v in get_rulebook("vn.hose").versions)
    assert not get_market("vn.hose").allow_short and get_market("vn.hose").settlement_days == 2
    for name in SCENARIOS:
        assert scenario_rulebook(name, base, effective=date(2027, 1, 4)).latest.scenario
    short_only = scenario_rulebook(
        "controlled_short", base, effective=date(2027, 1, 4)
    ).latest.rules
    assert short_only.allow_short and short_only.settlement_days == 2
    t0_only = scenario_rulebook("t0", base, effective=date(2027, 1, 4)).latest
    assert not t0_only.rules.allow_short and t0_only.terms == ()
    with pytest.raises(ValueError):
        scenario_rulebook("moon", base, effective=date(2027, 1, 4))


def test_borrow_fee_closed_form():
    assert borrow_fee(1_000_000_000, "0.10", 30) == D(1_000_000_000) * D("0.10") * 30 / 365
    assert borrow_fee(D("250000"), D("0.12"), 365) == D(30_000)
    assert borrow_fee(1, 1, 0) == 0
    with pytest.raises(ValueError):
        borrow_fee(1, 1, -1)
