"""Event study: recovers an injected abnormal return, finds nothing in noise, keeps the clocks."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
from news_support import bar_day, make_market

from vietquant.card import verify_card
from vietquant.card.badge import LEGACY_POLICY, evaluate
from vietquant.news.events import (
    Event,
    StudyError,
    event_study_card,
    events_from_file,
    events_from_items,
    parse_windows,
    run_event_study,
)
from vietquant.news.store import format_time, make_item
from vietquant.studio.textcheck import compliance_issues


def test_recovers_an_injected_abnormal_return() -> None:
    data, events = make_market(effect=0.03)
    study = run_event_study(data, events, windows=[(0, 0), (0, 1), (0, 5)])
    day0 = study.windows[0]
    assert day0.n == 36 and not study.skipped
    assert day0.mean_car == pytest.approx(0.03, abs=0.006)
    assert day0.t_stat > 10 and day0.p_value < 1e-6
    assert day0.sign_p < 1e-6 and day0.positive == 36
    # the effect is one day long: later days add noise, not more drift
    assert study.windows[2].mean_car == pytest.approx(0.03, abs=0.02)
    # average abnormal return is concentrated on day 0
    by_day = {d: x for d, x, _, _ in study.aar}
    assert by_day[0] == pytest.approx(0.03, abs=0.006)
    assert all(abs(by_day[d]) < 0.006 for d in (1, 2, 3, 4, 5))
    assert study.lookahead_ok


def test_no_effect_gives_an_insignificant_t_statistic() -> None:
    for seed in (1, 2, 3):
        data, events = make_market(effect=0.0, seed=seed)
        w = run_event_study(data, events).windows[0]
        assert w.p_value > 0.01 and abs(w.mean_car) < 0.006
    study = run_event_study(*make_market(effect=0.0, seed=1))
    assert study.windows[0].sign_p > 0.05


def test_the_estimated_beta_tracks_the_market_exposure() -> None:
    data, events = make_market(effect=0.0)
    study = run_event_study(data, events)
    betas = {r.event.symbol: r.beta for r in study.results}
    assert betas["S11"] > betas["S00"]  # factor loadings rise with the symbol index
    assert all(r.n_estimation == 120 for r in study.results)


def test_mean_model_and_named_market_symbol_also_recover_the_effect() -> None:
    data, events = make_market(effect=0.03, symbols=13)
    mean = run_event_study(data, events, model="mean").windows[0]
    assert mean.mean_car == pytest.approx(0.03, abs=0.008)
    named = run_event_study(
        data, [e for e in events if e.symbol != "S12"], market="S12", windows=[(0, 0)]
    )
    assert named.windows[0].mean_car == pytest.approx(0.03, abs=0.008)
    only_market = run_event_study(data, events, market="S12", windows=[(0, 0)])
    assert any("is the market series" in reason for _, _, reason in only_market.skipped)


def test_convention_decides_which_bar_is_day_zero() -> None:
    # news published 9 h before the close; the shock sits in the bar that closes right after it
    data, events = make_market(effect=0.03)
    nxt = run_event_study(data, events, windows=[(-1, -1), (0, 0), (1, 1)])
    assert nxt.windows[1].mean_car == pytest.approx(0.03, abs=0.006)
    assert abs(nxt.windows[0].mean_car) < 0.006 and abs(nxt.windows[2].mean_car) < 0.006
    # following_close skips that bar, so the shock falls on day -1 and day 0 sees none of it
    fol = run_event_study(
        data, events, windows=[(-1, -1), (0, 0), (1, 1)], convention="following_close"
    )
    assert fol.windows[0].mean_car == pytest.approx(0.03, abs=0.006)
    assert abs(fol.windows[1].mean_car) < 0.006
    assert fol.lookahead_ok and nxt.lookahead_ok
    for r in fol.results:  # day 0 closes after the next close after the news
        assert r.day0 > format_time(r.event.published_at + timedelta(hours=9))


def test_after_hours_news_maps_to_the_next_session() -> None:
    data, _ = make_market(effect=0.0, days=300)
    published = bar_day(200) + timedelta(hours=1)  # just after the day-200 close
    study = run_event_study(
        data, [Event("late", "S00", published)], windows=[(0, 0)], min_estimation=60
    )
    assert study.results[0].day0 == bar_day(201).strftime("%Y-%m-%dT%H:%M:%S.000000Z")


def test_events_the_data_cannot_support_are_dropped_with_reasons() -> None:
    data, events = make_market(effect=0.0, days=300)
    extra = [
        Event("unknown", "ZZZ", bar_day(150)),
        Event("too-late", "S00", bar_day(299) + timedelta(hours=1)),
        Event("too-early", "S01", bar_day(20)),
        Event("edge", "S02", bar_day(297)),
    ]
    study = run_event_study(data, [*events[:3], *extra], windows=[(0, 5)])
    reasons = {e: r for e, _, r in study.skipped}
    assert reasons["unknown"] == "symbol is not in the data"
    assert reasons["too-late"] == "no bar closes after the news"
    assert "not enough history" in reasons["too-early"]
    assert "past the end of the data" in reasons["edge"]


def test_overlapping_events_of_one_symbol_keep_only_the_earliest() -> None:
    data, events = make_market(effect=0.03)
    first = events[0]
    twin = Event("twin", first.symbol, first.published_at + timedelta(hours=2))  # same session
    near = Event("near", first.symbol, first.published_at + timedelta(days=2))  # windows overlap
    study = run_event_study(data, [*events, twin, near], windows=[(0, 2)])
    assert {e for e, _, _ in study.skipped} == {"twin", "near"}
    assert all("overlaps an earlier event" in r for _, _, r in study.skipped)
    assert len(study.results) == len(events)


def test_clustered_dates_are_visible_in_the_date_clustered_test() -> None:
    data, _ = make_market(effect=0.0, symbols=12, per_symbol=0)
    day = bar_day(250) - timedelta(hours=9)
    same_day = [Event(f"e{s}", f"S{s:02d}", day) for s in range(12)]
    w = run_event_study(data, same_day, windows=[(0, 0)]).windows[0]
    assert w.n == 12 and w.dates == 1 and w.t_date is None  # one date: no cross-date t


def test_as_of_cuts_the_bars() -> None:
    data, events = make_market(effect=0.03)
    cut = bar_day(250)
    study = run_event_study(data, events, windows=[(0, 5)], as_of=cut)
    assert study.config["as_of"] == cut.strftime("%Y-%m-%dT%H:%M:%S.000000Z")
    assert study.data_period[1].startswith(cut.strftime("%Y-%m-%dT21"))
    # events whose window needs bars after the cut are dropped, earlier ones remain
    assert 0 < len(study.results) < len(events)
    assert all(r.day0 <= study.data_period[1] for r in study.results)
    full = run_event_study(data, events, windows=[(0, 5)])
    assert study.data_fingerprint != full.data_fingerprint


def test_settings_are_validated() -> None:
    data, events = make_market(effect=0.0, days=300)
    with pytest.raises(StudyError, match="model"):
        run_event_study(data, events, model="capm")
    with pytest.raises(StudyError, match="convention"):
        run_event_study(data, events, convention="open")
    with pytest.raises(StudyError, match="windows"):
        run_event_study(data, events, windows=[(2, 1)])
    with pytest.raises(StudyError, match="primary"):
        run_event_study(data, events, windows=[(0, 0)], primary=(0, 1))
    with pytest.raises(StudyError, match="estimation"):
        run_event_study(data, events, estimation=5)
    with pytest.raises(StudyError, match="events: none"):
        run_event_study(data, [])
    with pytest.raises(StudyError, match="not a symbol"):
        run_event_study(data, events, market="NOPE")
    single, one_event = make_market(effect=0.0, symbols=1, days=300)
    with pytest.raises(StudyError, match="needs a market series"):
        run_event_study(single, one_event)
    assert run_event_study(single, one_event, model="mean").results


def test_parse_windows() -> None:
    assert parse_windows("0:0, 0:1,-1:1") == ((0, 0), (0, 1), (-1, 1))
    for bad in ("1", "a:b", "3:1", "0:0,"):
        with pytest.raises(StudyError, match="windows"):
            parse_windows(bad)


# ------------------------------------------------------------------ the card


def test_card_for_an_effect_verifies_and_states_the_evidence() -> None:
    data, events = make_market(effect=0.03)
    study = run_event_study(data, events)
    card = event_study_card(
        study, command="vietquant news event-study --db n.db", data_source="synthetic"
    )
    assert card.kind == "event_study" and card.verdict == "supported"
    assert verify_card(card) == []
    assert load_card_roundtrip(card).result_sha256 == card.result_sha256
    ev = card.evidence
    assert ev["trials"] == {"n": 3, "budget": None}
    assert ev["lookahead_audit"] == "pass" and ev["lockbox"] == "not_used"
    assert ev["n_obs"] == 36 and ev["events"] == {"given": 36, "used": 36, "skipped": 0}
    assert ev["deflated_sharpe"] is None and ev["pbo"] is None
    assert ev["alpha_adjusted"] == pytest.approx(0.05 / 3)
    ids = {f["id"] for f in ev["findings"]}
    assert "multiple_windows" in ids and "few_events" not in ids
    assert any("Coincidence is not causation" in x for x in card.limits)
    assert any("overlapping" in x.lower() or "overlap" in x.lower() for x in card.limits)
    keys = {m.key for m in card.metrics}
    assert {"n_events", "car_primary", "t_stat", "p_value", "sign_p", "car_0_0", "car_0_5"} <= keys
    prov = card.provenance
    assert prov["command"].startswith("vietquant news event-study")
    assert prov["data"]["fingerprint"] == study.data_fingerprint and prov["data"]["source"]
    assert prov["events_sha256"] == study.events_sha256 and prov["config_hash"]
    assert "pack" not in prov


def load_card_roundtrip(card):
    from vietquant.card import ResearchCard

    return ResearchCard.from_dict(json.loads(card.to_json()))


def test_card_for_noise_is_not_supported_and_inconclusive_when_too_few() -> None:
    data, events = make_market(effect=0.0)
    study = run_event_study(data, events)
    card = event_study_card(study, command="vietquant x")
    assert card.verdict == "not_supported" and "cannot be told apart from zero" in card.claim
    few = event_study_card(study, command="vietquant x", min_events=100)
    assert few.verdict == "inconclusive" and "too few" in few.claim
    assert {f["id"]: f["severity"] for f in few.evidence["findings"]}["few_events"] == "high"
    empty = run_event_study(data, [Event("u", "ZZZ", bar_day(150))])
    nothing = event_study_card(empty, command="vietquant x")
    assert nothing.verdict == "inconclusive" and nothing.evidence["n_obs"] == 0
    assert verify_card(nothing) == []


def test_a_strong_effect_in_a_tiny_sample_is_still_inconclusive() -> None:
    data, events = make_market(effect=0.05, symbols=3, per_symbol=2)
    card = event_study_card(run_event_study(data, events), command="vietquant x")
    assert card.verdict == "inconclusive"


def test_card_is_deterministic_and_cost_is_outside_the_result_hash() -> None:
    from vietquant.card import Cost

    data, events = make_market(effect=0.03)
    a = event_study_card(run_event_study(data, events), command="vietquant x")
    b = event_study_card(
        run_event_study(data, list(reversed(events))),
        command="vietquant x",
        cost=Cost(wall_s=9.0, trials=3),
    )
    assert a.result_sha256 == b.result_sha256 and a.card_sha256 == b.card_sha256
    changed = event_study_card(run_event_study(data, events, estimation=100), command="vietquant x")
    assert changed.result_sha256 != a.result_sha256


def test_cards_in_both_languages_pass_the_compliance_check() -> None:
    data, events = make_market(effect=0.03)
    study = run_event_study(data, events, windows=[(-1, 1), (0, 1)], primary=(0, 1))
    for lang in ("en", "vi"):
        card = event_study_card(study, lang=lang, command="vietquant news event-study")
        for text in (card.title, card.question, card.claim, *card.limits):
            assert compliance_issues(text, lang) == [], text
        assert any(f["id"] == "pre_event_window" for f in card.evidence["findings"])
    vi = event_study_card(study, lang="vi", command="vietquant news event-study")
    assert "sự kiện" in vi.title and "Trùng hợp không phải nhân quả" in vi.limits[0]
    assert vi.claim.startswith("Trên 36 sự kiện")
    # every content rule passes; `card reproduce` cannot rerun `news event-study`, so the
    # current policy does not check the card off, while the legacy one did
    unmet = [r.split(":")[0] for r in evaluate(vi)["verified"].reasons]
    assert unmet == ["replay_command"], evaluate(vi)["verified"].reasons
    assert evaluate(vi, policy=LEGACY_POLICY)["verified"].earned


def test_the_pack_hash_enters_provenance_and_the_result_hash() -> None:
    data, events = make_market(effect=0.0)
    study = run_event_study(data, events)
    plain = event_study_card(study, command="vietquant x")
    packed = event_study_card(study, command="vietquant x", pack="ab" * 32, dataset="demo")
    assert packed.provenance["pack"] == "ab" * 32 and packed.provenance["dataset"] == "demo"
    assert packed.result_sha256 != plain.result_sha256


def test_study_details_are_json_serialisable() -> None:
    data, events = make_market(effect=0.03)
    detail = run_event_study(data, events[:12]).to_dict()
    text = json.dumps(detail, allow_nan=False)
    assert json.loads(text)["events_used"] == len(detail["events"])
    assert set(detail["events"][0]["car"]) == {"0:0", "0:1", "0:5"}


# ------------------------------------------------------------------ events in


def test_events_from_items_maps_tickers_to_data_symbols() -> None:
    t0 = bar_day(10)
    items = [
        make_item("a", "S", t0, t0, tickers=["S00", "S01", "XXX"], lang="en"),
        make_item("b", "S", t0, t0, tickers=["XXX"], lang="en"),
        make_item("c", "S", t0, t0, lang="en"),
        make_item("d", "S", t0, t0, tickers=["s02"], lang="en"),
    ]
    events, dropped = events_from_items(items, ["S00", "S01", "S02"])
    assert sorted(e.symbol for e in events) == ["S00", "S01", "S02"]
    assert {reason for _, reason in dropped} == {
        "no ticker is a symbol of the data (or in the filter)",
        "item has no tickers",
    }
    only, _ = events_from_items(items, ["S00", "S01", "S02"], tickers=["S01"])
    assert [e.symbol for e in only] == ["S01"] and only[0].label == "a"


def test_events_from_file_jsonl_and_csv(tmp_path: Path) -> None:
    jsonl = tmp_path / "e.jsonl"
    jsonl.write_text(
        '{"symbol": "S00", "published_at": "2026-12-01T03:00:00Z", "id": "x"}\n'
        '{"symbol": "S01", "published_at": "2026-12-02T03:00:00+07:00"}\n',
        encoding="utf-8",
    )
    first, second = events_from_file(jsonl)
    assert first.id == "x" and second.id == "e2"
    assert second.published_at.isoformat() == "2026-12-01T20:00:00+00:00"
    csv_path = tmp_path / "e.csv"
    csv_path.write_text("symbol,published_at\nS00,2026-12-01T03:00:00Z\n", encoding="utf-8")
    assert events_from_file(csv_path)[0].symbol == "S00"
    csv_path.write_text("symbol,published_at\nS00,2026-12-01T03:00:00\n", encoding="utf-8")
    with pytest.raises(StudyError, match="no UTC offset"):
        events_from_file(csv_path)
    jsonl.write_text('{"symbol": "S00", "when": 1}\n', encoding="utf-8")
    with pytest.raises(StudyError, match="unknown field"):
        events_from_file(jsonl)


def test_sign_test_is_exact() -> None:
    from vietquant.news.events import _sign_p

    assert _sign_p(10, 0) == pytest.approx(2 / 1024)
    assert _sign_p(5, 5) == 1.0
    assert _sign_p(0, 0) is None
    assert _sign_p(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024)
