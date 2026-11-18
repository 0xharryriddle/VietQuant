"""Causal point-in-time selection on caller-supplied synthetic observations."""

from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from vietquant import Observation, ResourceRef, latest_observations

SERIES = ResourceRef("series", "synthetic-macro", "CPI", "definition-v1")
OTHER = ResourceRef("series", "synthetic-macro", "GDP", "definition-v1")
T1 = datetime(2025, 1, 5, 10, tzinfo=UTC)
T2 = datetime(2025, 1, 7, 10, tzinfo=UTC)


def obs(
    revision: str,
    available_at: datetime,
    value: str,
    *,
    series: ResourceRef = SERIES,
    period: str = "2024-12",
) -> Observation:
    return Observation(series, period, revision, available_at, Decimal(value))


def test_cutoff_includes_equal_instant_and_returns_latest_revision_per_period() -> None:
    v1 = obs("v1", T1, "100")
    v2 = obs("v2", T2, "103")
    records = [v2, obs("first", T1, "99", period="2024-11"), v1]
    assert latest_observations(records, SERIES, T1 - timedelta(microseconds=1)) == ()
    assert latest_observations(records, SERIES, T1) == (records[1], v1)
    assert latest_observations(records, SERIES, T2) == (records[1], v2)
    assert latest_observations(records, SERIES, T2 + timedelta(days=1)) == (records[1], v2)


def test_future_revision_or_new_period_does_not_change_earlier_selection() -> None:
    past = [obs("v1", T1, "100"), obs("gdp", T1, "900", series=OTHER)]
    later = [obs("v2", T2, "103"), obs("new", T2, "110", period="2025-01")]
    earlier = latest_observations(past, SERIES, T1)
    assert earlier == (past[0],)
    assert latest_observations([*later, *past], SERIES, T1) == earlier
    assert latest_observations([*past, *later], SERIES, T2) == (later[0], later[1])
    assert latest_observations(past, OTHER, T1) == (past[1],)


def test_aware_offsets_are_compared_as_instants_not_wall_clocks() -> None:
    plus_seven = timezone(timedelta(hours=7))
    offset_time = datetime(2025, 1, 5, 17, tzinfo=plus_seven)
    record = obs("v1", offset_time, "100")
    assert latest_observations([record], SERIES, T1) == (record,)
    assert latest_observations([record], SERIES, T1 - timedelta(microseconds=1)) == ()


def test_unknown_series_and_empty_input_return_empty_without_creating_data() -> None:
    assert latest_observations([], SERIES, T1) == ()
    assert latest_observations([obs("a", T1, "1", series=OTHER)], SERIES, T1) == ()


def test_period_sort_is_identifier_order_not_a_calendar_claim() -> None:
    a = obs("v1", T1, "1", period="2024-Q4")
    b = obs("v1", T1, "2", period="2024-12")
    assert latest_observations([a, b], SERIES, T1) == (b, a)


def test_inputs_can_be_iterators_and_are_not_mutated() -> None:
    items = [obs("v1", T1, "100"), obs("v2", T2, "103")]
    before = list(items)
    assert latest_observations(iter(items), SERIES, T2) == (items[1],)
    assert items == before


@pytest.mark.parametrize("field", ["period", "revision"])
@pytest.mark.parametrize("value", ["", " ", " trailing ", "x\n"])
def test_period_and_revision_must_be_nonempty_exact_strings(field: str, value: str) -> None:
    fields = {"period": "2024-12", "revision": "v1"}
    fields[field] = value
    with pytest.raises(ValueError):
        Observation(SERIES, fields["period"], fields["revision"], T1, Decimal("1"))


@pytest.mark.parametrize("value", [None, date(2025, 1, 5), datetime(2025, 1, 5), "2025-01-05"])
def test_availability_must_be_an_aware_datetime(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        Observation(SERIES, "2024-12", "v1", value, Decimal("1"))


@pytest.mark.parametrize("value", [None, date(2025, 1, 5), datetime(2025, 1, 5), "2025-01-05"])
def test_cutoff_must_be_an_aware_datetime(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        latest_observations([], SERIES, value)


@pytest.mark.parametrize("value", [None, 1, 1.0, True, "1", Decimal("NaN"), Decimal("Infinity")])
def test_observation_value_requires_finite_decimal(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        Observation(SERIES, "2024-12", "v1", T1, value)


def test_future_duplicate_does_not_change_past_but_is_rejected_when_visible() -> None:
    first = obs("v1", T1, "100")
    conflicting_future = obs("v1", T2, "103")
    assert latest_observations([first, conflicting_future], SERIES, T1) == (first,)
    with pytest.raises(ValueError, match="duplicate"):
        latest_observations([first, conflicting_future], SERIES, T2)


def test_duplicate_availability_for_a_period_is_not_silently_tiebroken() -> None:
    plus_seven = timezone(timedelta(hours=7))
    equivalent = datetime(2025, 1, 5, 17, tzinfo=plus_seven)
    with pytest.raises(ValueError, match="availability"):
        latest_observations([obs("v1", T1, "100"), obs("v2", equivalent, "103")], SERIES, T1)


def test_same_revision_identifier_is_valid_for_distinct_periods_and_series() -> None:
    first = obs("v1", T1, "100")
    other_period = obs("v1", T1, "90", period="2024-11")
    other_series = obs("v1", T1, "80", series=OTHER)
    assert latest_observations([first, other_series, other_period], SERIES, T1) == (
        other_period,
        first,
    )


def test_invalid_items_and_series_are_rejected() -> None:
    with pytest.raises(TypeError):
        latest_observations([obs("v1", T1, "100"), object()], SERIES, T1)
    with pytest.raises(TypeError):
        latest_observations([], "not-a-reference", T1)
    with pytest.raises(TypeError):
        Observation("not-a-reference", "2024-12", "v1", T1, Decimal("1"))
