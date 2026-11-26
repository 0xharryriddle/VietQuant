"""Effective-dated rulebooks and the encoded Vietnamese rule history."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from vietquant import lab, markets
from vietquant.markets import get_market, get_rulebook, list_rulebooks
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.markets.rulebook import Rulebook, RuleVersion, as_rulebook, venue_transfer
from vietquant.markets.vn_history import HISTORY_SOURCES, HNX_TO_HOSE_DATE, hnx_to_hose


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


# --------------------------------------------------------------------------- registry


def test_get_rulebook_for_profiles_without_history_and_custom_markets():
    for market_id in ("vn.vn30f", "us.equity", "crypto.spot", "fx.spot", "futures.cme"):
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
        assert get_rulebook(market_id).latest.rules is get_market(market_id)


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
        {"order_types"},
    ]


def test_hnx_and_upcom_start_at_the_settlement_change_and_vn30f_has_no_history():
    for market_id in ("vn.hnx", "vn.upcom"):
        rb = get_rulebook(market_id)
        assert [v.effective for v in rb.versions] == [date(2022, 8, 29)]
        assert HISTORY_SOURCES["chinhphu_t2_2022"] in rb.versions[0].sources
    assert get_rulebook("vn.vn30f").versions[0].effective == date.min


def test_hnx_to_hose_transfer_book():
    rb = hnx_to_hose()
    assert HNX_TO_HOSE_DATE == date(2026, 12, 28)
    assert rb.id == "vn.hnx->vn.hose" and hnx_to_hose("VNX:AAA").id == "VNX:AAA"
    assert rb.at(date(2026, 12, 23)).rules is get_market("vn.hnx")
    assert rb.at(date(2026, 12, 27)).rules is get_market("vn.hnx")
    assert rb.at(date(2026, 12, 28)).rules is get_market("vn.hose")
    assert HISTORY_SOURCES["hnx_to_hose_2026"] in rb.at(date(2026, 12, 28)).sources
    other = hnx_to_hose(on=date(2027, 1, 4))
    assert other.at(date(2026, 12, 28)).rules.id == "vn.hnx"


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
