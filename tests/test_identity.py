"""Behavior of versioned, namespaced identity for user-provided resources."""

from dataclasses import FrozenInstanceError

import pytest

from vietquant import ResourceRef


def test_namespaced_versioned_references_distinguish_resource_and_revision() -> None:
    macro = ResourceRef("dataset", "macro-provider", "CPI", "v1")
    prices = ResourceRef("dataset", "market-provider", "CPI", "v1")
    revised = ResourceRef("dataset", "macro-provider", "CPI", "v2")
    artifact = ResourceRef("artifact", "macro-provider", "CPI", "v1")

    assert len({macro, prices, revised, artifact}) == 4
    assert macro == ResourceRef("dataset", "macro-provider", "CPI", "v1")
    assert macro.to_dict() == {
        "kind": "dataset",
        "namespace": "macro-provider",
        "name": "CPI",
        "version": "v1",
    }
    assert ResourceRef.from_dict(macro.to_dict()) == macro


def test_source_session_can_scope_an_identity_without_an_instrument() -> None:
    first_day = ResourceRef("source-record", "feed/2025-01-01", "locate-7", "1")
    second_day = ResourceRef("source-record", "feed/2025-01-02", "locate-7", "1")
    macro_observation = ResourceRef("observation", "public-macro", "CPI/2024-12", "v1")
    assert first_day != second_day
    assert macro_observation.kind == "observation"
    assert not hasattr(macro_observation, "instrument")


def test_reference_is_immutable_and_json_fields_do_not_mutate_it() -> None:
    ref = ResourceRef("dataset", "caller", "prices", "snapshot-1")
    exported = ref.to_dict()
    exported["version"] = "other"
    assert ref.version == "snapshot-1"
    with pytest.raises((FrozenInstanceError, AttributeError)):
        ref.version = "other"  # type: ignore[misc]


@pytest.mark.parametrize("field", ["kind", "namespace", "name", "version"])
@pytest.mark.parametrize("value", ["", " ", " leading", "trailing\n"])
def test_missing_or_ambiguous_identity_fields_are_rejected(field: str, value: str) -> None:
    values = {"kind": "dataset", "namespace": "source", "name": "series", "version": "v1"}
    values[field] = value
    with pytest.raises(ValueError):
        ResourceRef.from_dict(values)


@pytest.mark.parametrize("field", ["kind", "namespace", "name", "version"])
@pytest.mark.parametrize("value", [None, 0, False])
def test_reference_fields_must_be_strings(field: str, value: object) -> None:
    values: dict[str, object] = {
        "kind": "dataset",
        "namespace": "source",
        "name": "series",
        "version": "v1",
    }
    values[field] = value
    with pytest.raises(TypeError):
        ResourceRef.from_dict(values)


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {},
        {"kind": "dataset", "namespace": "source", "name": "series"},
        {"kind": "dataset", "namespace": "source", "name": "series", "version": "v1", "extra": 1},
    ],
)
def test_reference_from_dict_rejects_wrong_shape(value: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        ResourceRef.from_dict(value)


def test_reference_preserves_exact_case_and_values() -> None:
    a = ResourceRef("Dataset", "SOURCE", "A/B", "v1.0")
    b = ResourceRef("dataset", "source", "a/b", "v1.0")
    assert a != b
    assert ResourceRef.from_dict(a.to_dict()) == a
