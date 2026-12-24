"""Effective-dated rulebooks and the encoded Vietnamese rule history."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from vietquant import lab, markets
from vietquant.lab import LabConfigError
from vietquant.markets import get_market, get_rulebook, list_rulebooks
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.markets.rulebook import (
    Rulebook,
    RulebookCoverageError,
    RulebookDateError,
    RuleVersion,
    as_rulebook,
    venue_transfer,
)
from vietquant.markets.vn_history import (
    HISTORY_SOURCES,
    HNX_TO_HOSE_DATE,
    hnx_to_hose,
    share_release,
)


def rules(market_id: str = "test.venue", **overrides: object) -> MarketRules:
    from datetime import UTC

    base = MarketRules(
        id=market_id,
        name="Test",
        currency="VND",
        calendar=TradingCalendar("t", UTC, ()),
        ticks=TickLadder.flat(1),
    )
    return replace(base, **overrides)


A, B, C = rules(lot_size=D(1)), rules(lot_size=D(10)), rules(lot_size=D(100))
D1, D2, D3 = date(2020, 1, 1), date(2021, 6, 1), date(2022, 9, 12)


def book() -> Rulebook:
    return Rulebook(
        "test.venue",
        [
            RuleVersion(D2, B, ("https://example.test/b",), "lot 10"),
            RuleVersion(D1, A, (), "lot 1"),
            RuleVersion(D3, C, (), "lot 100"),
        ],
    )


# --------------------------------------------------------------------------- Rulebook


def test_at_returns_the_latest_version_effective_on_or_before_the_day():
    rb = book()
    assert [v.effective for v in rb.versions] == [D1, D2, D3]  # sorted on construction
    assert rb.at(D1).rules is A
    assert rb.at(date(2021, 5, 31)).rules is A
    assert rb.at(D2).rules is B  # the effective date itself belongs to the new version
    assert rb.at(date(2022, 9, 11)).rules is B
    assert rb.at(D3).rules is C
    assert rb.at(date(2099, 1, 1)).rules is C
    assert rb.latest.rules is C


def test_at_before_the_first_version_names_the_first_date():
    with pytest.raises(ValueError, match=r"no rules in force on 2019-12-31.*effective 2020-01-01"):
        book().at(date(2019, 12, 31))


def test_construction_validates_versions():
    with pytest.raises(ValueError, match="share an effective date"):
        Rulebook("x.y", [RuleVersion(D1, A), RuleVersion(D1, B)])
    with pytest.raises(ValueError, match="at least one"):
        Rulebook("x.y", [])
    with pytest.raises(ValueError, match="currency changes"):
        Rulebook("x.y", [RuleVersion(D1, A), RuleVersion(D2, rules(currency="USD"))])
    with pytest.raises(ValueError, match="multiplier changes"):
        Rulebook("x.y", [RuleVersion(D1, A), RuleVersion(D2, rules(multiplier=D(2)))])
    with pytest.raises(TypeError):
        RuleVersion("2020-01-01", A)  # type: ignore[arg-type]


def test_single_is_in_force_for_all_time():
    rb = Rulebook.single(A)
    assert rb.id == "test.venue" and len(rb.versions) == 1
    assert rb.at(date.min).rules is A and rb.at(date(2999, 1, 1)).rules is A
    assert as_rulebook(A).latest.rules is A and as_rulebook(rb) is rb


def test_changes_between_is_exclusive_of_start_and_inclusive_of_end():
    rb = book()
    assert [v.effective for v in rb.changes_between(D1, D3)] == [D2, D3]
    assert [v.effective for v in rb.changes_between(date(2021, 5, 31), D2)] == [D2]
    assert rb.changes_between(D2, D2) == ()
    assert rb.changes_between(D3, date(2030, 1, 1)) == ()


def test_describe_is_json_ready_and_lists_what_changed():
    described = book().describe()
    json.dumps(described)
    assert [d["effective"] for d in described] == ["2020-01-01", "2021-06-01", "2022-09-12"]
    assert described[1]["changed"] == {"lot_size": ["1", "10"]}
    assert described[1]["sources"] == ["https://example.test/b"]
    assert Rulebook.single(A).describe()[0]["effective"] is None


def test_venue_transfer_switches_rules_on_the_transfer_date():
    old = Rulebook("a.old", [RuleVersion(D1, A), RuleVersion(D3, B)])
    new = Rulebook(
        "b.new", [RuleVersion(D1, rules("b.new"), summary="n1"), RuleVersion(date(2030, 1, 1), C)]
    )
    moved = venue_transfer(old, new, D2, id="sym")
    assert moved.id == "sym"
    assert moved.at(date(2021, 5, 31)).rules is A
    assert moved.at(D2).rules is new.at(D2).rules
    assert moved.at(D2).summary == "moves from a.old to b.new"
    # old's later version (D3) is dropped, new's later change still applies
    assert moved.at(D3).rules is new.at(D2).rules
    assert moved.at(date(2030, 1, 1)).rules is C
    with pytest.raises(ValueError, match="no rules in force before"):
        venue_transfer(old, new, D1)
    # plain MarketRules are accepted
    assert venue_transfer(A, B, D2).at(D2).rules is B


# --------------------------------------------------------------------------- coverage

SRC = ("https://example.test/s",)


def test_partial_versions_carry_every_undocumented_rule_field():
    v = RuleVersion.partial(D1, B, ("lot_size",), SRC, "lot 10")
    assert "lot_size" not in v.carried and "settlement_days" in v.carried
    assert not {"id", "name", "notes", "currency", "multiplier"} & set(v.carried)
    assert not v.certified and any("carried" in gap for gap in v.gaps())
    full = RuleVersion(D1, B, SRC, "lot 10", published=date(2019, 12, 1))
    assert full.certified and full.gaps() == ()
    assert not RuleVersion(D1, B).certified  # no source
    with pytest.raises(ValueError, match="does not have"):
        RuleVersion.partial(D1, B, ("lot",), SRC)
    with pytest.raises(ValueError, match="does not have"):
        RuleVersion(D1, B, carried=("nope",))
    with pytest.raises(ValueError, match="twice"):
        RuleVersion(D1, B, carried=("lot_size", "lot_size"))
    with pytest.raises(ValueError, match="say why"):
        RuleVersion(D1, B, simulable=False)
    with pytest.raises(TypeError):
        RuleVersion(D1, B, published="2020-01-01")  # type: ignore[arg-type]


def coverage_book() -> Rulebook:
    return Rulebook(
        "test.venue",
        [
            RuleVersion.partial(D1, A, ("lot_size",), SRC, "lot 1"),
            RuleVersion(D2, B, SRC, "lot 10", unsupported=("no negotiated trades",)),
            RuleVersion(D3, C, SRC, "fees", unsupported=("per-day fee",), simulable=False),
            RuleVersion(date(2023, 1, 2), C, SRC, "lot 100", published=date(2022, 12, 1)),
        ],
        before="Earlier rules are not encoded.",
    )


def test_dated_book_labels_gaps_and_refuses_versions_it_cannot_simulate():
    rb = coverage_book()
    assert issubclass(RulebookCoverageError, RulebookDateError)
    assert issubclass(RulebookDateError, ValueError)
    assert rb.at(D1).rules is A and "settlement_days" in rb.at(D1).carried
    assert rb.at(D2).unsupported == ("no negotiated trades",)
    with pytest.raises(RulebookCoverageError, match="cannot simulate 2022-10-03.*per-day fee"):
        rb.at(date(2022, 10, 3))
    assert rb.at(date(2023, 1, 2)).rules is C
    with pytest.raises(RulebookDateError, match="Earlier rules are not encoded") as info:
        rb.at(date(2019, 12, 31))
    assert not isinstance(info.value, RulebookCoverageError)
    described = rb.describe()
    assert [d["certified"] for d in described] == [False, False, False, True]
    assert [d["simulable"] for d in described] == [True, True, False, True]
    assert described[3]["published"] == "2022-12-01" and described[0]["published"] is None
    assert json.loads(json.dumps(described)) == described


def test_strict_book_refuses_every_version_that_is_not_certified():
    rb = coverage_book()
    strict = rb.strictly()
    assert strict.strict and not rb.strict and strict.strictly() is strict
    assert "strict" in repr(strict)
    with pytest.raises(RulebookCoverageError, match="no certified rules on 2020-01-01"):
        strict.at(D1)
    with pytest.raises(RulebookCoverageError, match="no negotiated trades"):
        strict.at(D2)
    with pytest.raises(RulebookCoverageError, match="per-day fee"):
        strict.at(D3)
    assert strict.at(date(2023, 1, 2)).rules is C
    with pytest.raises(RulebookCoverageError, match="no source is recorded"):
        Rulebook.single(A).strictly().at(D1)


def test_venue_transfer_can_restrict_the_first_session():
    old = Rulebook("a.old", [RuleVersion(D1, A, ("https://example.test/a",))])
    new = Rulebook(
        "b.new",
        [
            RuleVersion(D1, B, ("https://example.test/b",)),
            RuleVersion(date(2021, 6, 8), C, ("https://example.test/c",)),
        ],
    )
    friday, monday = date(2021, 6, 4), date(2021, 6, 7)  # the next trading day after a weekend

    def first(landing: RuleVersion) -> RuleVersion:
        restricted = replace(landing.rules, odd_lot_allowed=False)
        return replace(landing, rules=restricted, unsupported=("board lots by matching only",))

    move = ("https://example.test/move",)
    rb = venue_transfer(
        old, new, friday, "x", sources=move, published=date(2021, 5, 20), first_session=first
    )
    assert [v.effective for v in rb.versions] == [D1, friday, monday, date(2021, 6, 8)]
    assert rb.at(date(2021, 6, 3)).rules is A
    session = rb.at(friday)
    assert session.rules.lot_size == D(10) and session.rules.odd_lot_allowed is False
    assert (session.sources, session.published) == (move, date(2021, 5, 20))
    assert rb.at(monday).rules is B and rb.at(monday).unsupported == ()
    assert rb.at(date(2021, 6, 8)).rules is C
    with pytest.raises(RulebookCoverageError, match="board lots by matching only"):
        rb.strictly().at(friday)
    assert rb.strictly().at(monday).rules is B
    with pytest.raises(ValueError, match="first_session must return"):
        venue_transfer(old, new, friday, first_session=lambda v: replace(v, effective=monday))
    assert venue_transfer(old, new.strictly(), friday).strict


# --------------------------------------------------------------------------- registry


def test_rule_policies_choose_history_certified_rules_or_the_current_profile():
    with pytest.raises(ValueError, match="policy must be one of"):
        get_rulebook("vn.hose", policy="latest")
    current = get_rulebook("vn.hose", policy="current")
    assert len(current.versions) == 1 and current.at(date(2010, 1, 4)).rules is get_market(
        "vn.hose"
    )
    assert get_rulebook("vn.hose", policy="strict") is get_rulebook("vn.hose", policy="strict")
    with pytest.raises(RulebookCoverageError):
        get_rulebook("crypto.spot", policy="strict").at(date(2026, 1, 5))
    assert get_rulebook("crypto.spot").at(date(2026, 1, 5)).rules is get_market("crypto.spot")


def test_get_rulebook_for_profiles_without_history_and_custom_markets():
    for market_id in ("crypto.spot", "fx.spot", "futures.cme"):
        rb = get_rulebook(market_id)
        assert len(rb.versions) == 1 and rb.latest.rules is get_market(market_id)
        assert rb.at(date(1990, 1, 1)).rules is get_market(market_id)
    custom = rules("custom.venue")
    markets.register_market(custom)
    try:
        assert get_rulebook("custom.venue").latest.rules is custom
        assert "custom.venue" in list_rulebooks()
    finally:
        markets.unregister_market("custom.venue")
    with pytest.raises(ValueError, match="unknown market"):
        get_rulebook("nope.nope")


def test_every_rulebook_ends_at_the_current_market_rules():
    for market_id in list_rulebooks():
        assert get_rulebook(market_id).latest.rules is markets.resolve_market(market_id)
    assert markets.resolve_market("vn.hnx->vn.hose") is get_market("vn.hose")


# --------------------------------------------------------------------------- Vietnamese history


def test_hose_history_encodes_only_sourced_changes():
    hose = get_rulebook("vn.hose")
    assert [v.effective for v in hose.versions] == [
        date(2016, 9, 12),
        date(2021, 1, 4),
        date(2022, 8, 29),
        date(2022, 9, 12),
        date(2025, 5, 5),
    ]
    for version in hose.versions:
        assert version.sources and all(s.startswith("https://") for s in version.sources)
        assert version.summary
    by = {v.effective: v.rules for v in hose.versions}
    v2016, v2021, v2022a, v2022b, v2025 = by.values()
    assert (v2016.lot_size, v2021.lot_size) == (D(10), D(100))
    assert (v2021.settlement_days, v2022a.settlement_days) == (3, 2)
    assert (v2022a.odd_lot_allowed, v2022b.odd_lot_allowed) == (False, True)
    assert "MP" in v2022b.order_types and "MTL" in v2025.order_types
    assert v2016.max_order_quantity == D(500_000) and v2016.band is not None
    assert v2016.band.pct == D("0.07")
    # a day before the first documented rule set there is no record
    with pytest.raises(ValueError, match="first version is effective 2016-09-12"):
        hose.at(date(2016, 9, 11))


def test_hose_history_changes_are_exactly_the_documented_fields():
    changed = [set(d["changed"]) for d in get_rulebook("vn.hose").describe()]
    assert changed == [
        set(),
        {"lot_size"},
        {"settlement_days"},
        {"odd_lot_allowed"},
        {"order_types", "mtl_rest_ticks"},
    ]


def test_hnx_and_upcom_start_at_the_settlement_change():
    for market_id in ("vn.hnx", "vn.upcom"):
        rb = get_rulebook(market_id)
        assert rb.versions[0].effective == date(2022, 8, 29)
        assert HISTORY_SOURCES["chinhphu_t2_2022"] in rb.versions[0].sources
    # UPCoM has one version; HNX ends with its last share session (2026-12-23)
    assert len(get_rulebook("vn.upcom").versions) == 1
    hnx = get_rulebook("vn.hnx").versions
    assert [(v.effective, v.suspended) for v in hnx] == [
        (date(2022, 8, 29), False),
        (date(2026, 12, 24), True),
        (date(2026, 12, 28), True),
    ]
    assert all(v.rules is get_market("vn.hnx") for v in hnx)
    assert HISTORY_SOURCES["hnx_notice_vnx122_2026"] in hnx[2].sources
    assert HISTORY_SOURCES["mof_circular_139_2025"] in hnx[2].sources


def test_hnx_to_hose_transfer_book():
    rb = hnx_to_hose()
    hose = get_market("vn.hose")
    assert HNX_TO_HOSE_DATE == date(2026, 12, 28)
    assert rb.id == "vn.hnx->vn.hose" and hnx_to_hose("VNX:AAA").id == "VNX:AAA"
    assert rb.at(date(2026, 12, 23)).rules is get_market("vn.hnx")
    assert rb.at(date(2026, 12, 27)).rules is get_market("vn.hnx")
    # first HOSE session (HOSE notice of 2026-12-11): HOSE band 7% and ticks, board lots only
    first = rb.at(date(2026, 12, 28))
    assert first.rules.id == "vn.hose" and first.rules.odd_lot_allowed is False
    assert first.rules.band is not None and first.rules.band.pct == D("0.07")
    assert first.rules.lot_size == D(100) and first.published == date(2026, 12, 11)
    assert HISTORY_SOURCES["hose_transfer_2026"] in first.sources
    assert first.matching_only and not first.certified
    assert not rb.at(date(2026, 12, 29)).matching_only
    with pytest.raises(RulebookCoverageError, match="resting orders"):
        rb.strictly().at(date(2026, 12, 28))
    # from Tuesday 2026-12-29 the HOSE rules apply in full (odd lots again)
    assert rb.at(date(2026, 12, 29)).rules is hose and hose.odd_lot_allowed is True
    # no share stays on HNX: vn.hnx itself is suspended from 2026-12-24, the mover is not
    assert get_rulebook("vn.hnx").at(date(2026, 12, 28)).suspended
    assert not rb.at(date(2026, 12, 28)).suspended and rb.at(date(2026, 12, 24)).suspended
    assert "moving stock is suspended" in rb.at(date(2026, 12, 24)).summary
    other = hnx_to_hose(on=date(2027, 1, 4))
    assert other.at(date(2026, 12, 28)).rules.id == "vn.hnx"


def test_us_equity_settlement_cycle_follows_the_trade_date():
    us = get_rulebook("us.equity")
    expected = {
        date(1995, 6, 7): 3,
        date(2017, 9, 1): 3,
        date(2017, 9, 5): 2,
        date(2023, 8, 15): 2,
        date(2024, 5, 24): 2,
        date(2024, 5, 28): 1,
        date(2026, 12, 18): 1,
    }
    assert {d: us.at(d).rules.settlement_days for d in expected} == expected
    # SEC 2017 and 2024 cut-overs: both trades of each pair settle on the same day
    for trade, settles in (
        (date(2017, 9, 1), date(2017, 9, 7)),  # T+3 across Labor Day
        (date(2017, 9, 5), date(2017, 9, 7)),  # T+2
        (date(2024, 5, 24), date(2024, 5, 29)),  # T+2 across Memorial Day
        (date(2024, 5, 28), date(2024, 5, 29)),  # T+1
    ):
        assert share_release(us.at(trade).rules, trade).day == settles
    with pytest.raises(RulebookDateError, match=r"effective 1995-06-07.*T\+5") as info:
        us.at(date(1995, 6, 6))
    assert "policy='current'" in str(info.value)
    t1 = us.at(date(2025, 1, 2))
    assert "settlement_days" not in t1.carried and "fees" in t1.carried
    strict = get_rulebook("us.equity", policy="strict")
    with pytest.raises(RulebookCoverageError, match="carried"):
        strict.at(date(2026, 4, 3))
    assert strict.at(date(2026, 4, 4)).rules is get_market("us.equity")
    current = get_rulebook("us.equity", policy="current")
    assert current.at(date(2023, 8, 15)).rules.settlement_days == 1


def test_vn30f_has_no_silent_fallback_before_the_documented_margin_table():
    book = get_rulebook("vn.vn30f")
    with pytest.raises(RulebookDateError, match="13% until 2022-12-14") as info:
        book.at(date(2020, 6, 1))
    assert not isinstance(info.value, RulebookCoverageError)
    assert "policy='current'" in str(info.value)
    for day in (date(2023, 1, 3), date(2024, 9, 3), date(2025, 6, 2), date(2026, 12, 17)):
        with pytest.raises(RulebookCoverageError, match="cannot simulate"):
            book.at(day)
    current = book.at(date(2026, 12, 18))  # VSDC table effective 2026-12-18: 17%
    assert current.rules is get_market("vn.vn30f") and current.rules.margin == D("0.17")
    assert current.certified and "https://vsdc.vn/vi/ad/204054" in current.sources
    recorded = {v.effective: v.rules.margin for v in book.versions}
    assert recorded[date(2022, 12, 15)] == recorded[date(2024, 8, 16)] == D("0.17")
    explicit = get_rulebook("vn.vn30f", policy="current")
    assert explicit.at(date(2020, 6, 1)).rules is get_market("vn.vn30f")


def test_strict_vn_books_refuse_epochs_with_undocumented_fields():
    hose = get_rulebook("vn.hose")
    v2019 = hose.at(date(2019, 6, 3))
    assert "calendar" in v2019.carried and "lot_size" not in v2019.carried
    strict = get_rulebook("vn.hose", policy="strict")
    for day in (date(2019, 6, 3), date(2022, 8, 29), date(2024, 1, 2)):
        with pytest.raises(RulebookCoverageError, match="carried"):
            strict.at(day)
    assert strict.at(date(2026, 12, 18)).rules is get_market("vn.hose")
    for market_id in ("vn.hnx", "vn.upcom"):
        with pytest.raises(RulebookCoverageError, match="carried"):
            get_rulebook(market_id, policy="strict").at(date(2026, 12, 18))


def test_restricted_spells_before_the_krx_go_live_are_not_simulated():
    from vietquant.markets.vn_status import Status, StatusSpell, StatusTimeline, rules_for_status

    hose = get_rulebook("vn.hose")
    spell = StatusSpell("AAA", date(2022, 6, 1), date(2025, 6, 2), Status.RESTRICTED)
    book = StatusTimeline([spell]).rulebook("AAA", hose)
    assert book.at(date(2022, 5, 31)).rules is hose.at(date(2022, 5, 31)).rules
    for day in (date(2022, 6, 1), date(2022, 9, 12), date(2025, 5, 2)):
        with pytest.raises(RulebookCoverageError, match="afternoon session only"):
            book.at(day)
    krx = book.at(date(2025, 5, 5)).rules  # KRX go-live: periodic call auctions
    assert krx.order_types == ("LO", "ATO", "ATC") and krx.odd_lot_allowed is False
    assert book.at(date(2025, 6, 2)).rules is get_market("vn.hose")
    with pytest.raises(RulebookDateError):
        book.at(date(2016, 9, 9))
    with pytest.raises(RulebookCoverageError):  # the engine's path: pre-KRX HOSE rules
        rules_for_status(hose.at(date(2023, 3, 1)).rules, Status.RESTRICTED)
    with pytest.raises(RulebookCoverageError):
        rules_for_status(get_market("vn.hose"), Status.RESTRICTED, on=date(2024, 1, 2))
    assert rules_for_status(get_market("vn.hose"), Status.RESTRICTED, on=date(2025, 5, 5))


# --------------------------------------------------------------------------- wiring


def test_the_lab_builds_rulebooks_for_market_rules():
    config = lab.backtest_config({"market": "vn.hose"}, ["AAA"])
    book = config.markets["AAA"]
    assert isinstance(book, Rulebook) and book.latest.rules is get_market("vn.hose")
    from vietquant.core.domain import Instrument

    inst = lab.with_market_instruments({"AAA": Instrument("AAA", currency="USD")}, config.markets)[
        "AAA"
    ]
    # the odd-lot board exists in the latest version, so sizing is by single shares; the finest
    # tick is HOSE's 10 VND
    assert (inst.currency, inst.lot_size, inst.tick_size) == ("VND", D(1), D(10))


def test_the_lab_market_object_picks_the_rule_policy():
    config = lab.backtest_config({"market": {"id": "vn.vn30f", "rules": "current"}}, ["F1"])
    book = config.markets["F1"]
    assert len(book.versions) == 1 and book.at(date(2020, 6, 1)).rules is get_market("vn.vn30f")
    strict = lab.backtest_config({"market": {"id": "us.equity", "rules": "strict"}}, ["X"])
    assert strict.markets["X"].strict
    dated = lab.backtest_config({"market": {"id": "vn.hose"}}, ["AAA"])
    assert dated.markets["AAA"] is get_rulebook("vn.hose")
    with pytest.raises(LabConfigError, match="rules must be one of"):
        lab.backtest_config({"market": {"id": "vn.hose", "rules": "latest"}}, ["AAA"])
    with pytest.raises(LabConfigError):
        lab.backtest_config({"market": {"id": "vn.hose", "policy": "current"}}, ["AAA"])


def test_wide_band_fields_are_validated():
    with pytest.raises(ValueError, match="needs a wide_band"):
        rules(wide_band_after_days=25)
    from vietquant.markets.base import PriceBand

    with pytest.raises(ValueError, match="positive integer"):
        rules(wide_band=PriceBand(D("0.2")), wide_band_after_days=0)
    fees = FeeSchedule()
    assert rules(fees=fees).limits(D(100), wide=True) is None


def test_markets_cli_shows_history_and_the_rules_in_force_on_a_date(capsys) -> None:
    from vietquant.cli.main import main

    assert main(["markets", "vn.hose", "--history", "--json"]) == 0
    versions = json.loads(capsys.readouterr().out)
    assert [v["effective"] for v in versions] == [
        str(v.effective) for v in get_rulebook("vn.hose").versions
    ]
    assert all(v["sources"] for v in versions)

    assert main(["markets", "vn.hose", "--on", "2019-06-03", "--json"]) == 0
    in_2019 = json.loads(capsys.readouterr().out)
    assert (in_2019["lot_size"], in_2019["settlement_days"]) == ("10", 3)

    assert main(["markets", "vn.hose", "--on", "2015-01-05"]) == 2
    assert "first version is effective 2016-09-12" in capsys.readouterr().err
    assert main(["markets", "--history"]) == 2


def test_lab_cli_names_the_missing_rule_history(tmp_path, capsys) -> None:
    from vietquant.cli.main import main

    config = tmp_path / "old.json"
    config.write_text(
        json.dumps(
            {
                "data": {
                    "synthetic": {
                        "symbols": ["AAA"],
                        "periods": 30,
                        "seed": 1,
                        "start": "2015-01-05T00:00:00Z",
                    }
                },
                "market": "vn.hose",
                "strategy": {"name": "buy_and_hold"},
            }
        ),
        encoding="utf-8",
    )
    assert main(["lab", "backtest", str(config)]) == 2
    assert "no rules in force on 2015-01-05" in capsys.readouterr().err
