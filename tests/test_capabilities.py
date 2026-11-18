"""Behavior of the experimental, side-effect-free capability assessment API."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from io import StringIO
from threading import Event, Thread

import pytest

from vietquant import (
    TEMPORAL_ADAPTER_INTERFACE,
    AdapterLoadCancelled,
    AdapterNegotiationError,
    Capability,
    CapabilityStatus,
    NegotiatedTemporalAdapterRegistry,
    ResourceRef,
    TemporalAdapterDeclaration,
    TemporalAdapterRegistry,
    assess_capabilities,
    load_temporal_csv,
    research_run,
)

S = CapabilityStatus


def test_macro_and_price_consumers_can_assess_different_capabilities() -> None:
    macro = assess_capabilities(
        ["observations", "revisions"],
        {
            "observations": Capability(S.SUPPORTED),
            "revisions": Capability(S.SUPPORTED, "provided by caller"),
            "orderbook": Capability(S.UNSUPPORTED, "not provided"),
        },
    )
    prices = assess_capabilities(
        ["price_series", "orderbook"],
        {
            "price_series": Capability(S.SUPPORTED),
            "orderbook": Capability(S.UNSUPPORTED, "depth unavailable"),
        },
    )
    assert macro.status is S.SUPPORTED
    assert [(item.name, item.status) for item in macro.findings] == [
        ("observations", S.SUPPORTED),
        ("revisions", S.SUPPORTED),
    ]
    assert prices.status is S.UNSUPPORTED
    assert prices.findings[1].reason == "depth unavailable"


def test_missing_declaration_is_unknown_not_supported() -> None:
    result = assess_capabilities(
        ["observations", "history"], {"observations": Capability(S.SUPPORTED)}
    )
    assert result.status is S.UNKNOWN
    assert [(item.name, item.status, item.reason) for item in result.findings] == [
        ("observations", S.SUPPORTED, ""),
        ("history", S.UNKNOWN, "not declared"),
    ]


def test_mapping_missing_lookup_does_not_create_a_supported_declaration() -> None:
    class DefaultingView(Mapping[str, Capability]):
        def __init__(self) -> None:
            self.data = defaultdict(lambda: Capability(S.SUPPORTED))
            self.data["existing"] = Capability(S.UNSUPPORTED, "not provided")

        def __getitem__(self, key: str) -> Capability:
            return self.data[key]

        def __iter__(self) -> Iterator[str]:
            return iter(self.data)

        def __len__(self) -> int:
            return len(self.data)

    declared = DefaultingView()
    before = dict(declared.data)
    result = assess_capabilities(["history", "existing"], declared)

    assert [(item.name, item.status, item.reason) for item in result.findings] == [
        ("history", S.UNKNOWN, "not declared"),
        ("existing", S.UNSUPPORTED, "not provided"),
    ]
    assert result.status is S.UNSUPPORTED
    assert dict(declared.data) == before


def test_assessment_uses_the_validated_mapping_value() -> None:
    class ChangingView(Mapping[str, Capability]):
        def __init__(self) -> None:
            self.reads = 0

        def __getitem__(self, key: str) -> Capability:
            if key != "data":
                raise KeyError(key)
            self.reads += 1
            if self.reads == 1:
                return Capability(S.UNKNOWN, "unqualified")
            return Capability(S.SUPPORTED)

        def __iter__(self) -> Iterator[str]:
            return iter(("data",))

        def __len__(self) -> int:
            return 1

    result = assess_capabilities(["data"], ChangingView())
    assert result.status is S.UNKNOWN
    assert result.findings[0].reason == "unqualified"


def test_unsupported_takes_precedence_over_unknown_without_losing_findings() -> None:
    result = assess_capabilities(
        ["missing", "blocked", "available"],
        {
            "blocked": Capability(S.UNSUPPORTED, "format incompatible"),
            "available": Capability(S.SUPPORTED),
        },
    )
    assert result.status is S.UNSUPPORTED
    assert [item.status for item in result.findings] == [S.UNKNOWN, S.UNSUPPORTED, S.SUPPORTED]


def test_explicit_unknown_preserves_reason() -> None:
    result = assess_capabilities(["data"], {"data": Capability(S.UNKNOWN, "not qualified")})
    assert result.status is S.UNKNOWN
    assert result.findings[0].reason == "not qualified"


def test_names_are_compared_exactly_without_case_or_whitespace_normalization() -> None:
    result = assess_capabilities(["Data"], {"data": Capability(S.SUPPORTED)})
    assert result.status is S.UNKNOWN
    with pytest.raises(ValueError):
        assess_capabilities([" Data "], {"data": Capability(S.SUPPORTED)})


def test_order_is_requirement_order_and_inputs_are_not_mutated() -> None:
    required = ["b", "a"]
    declared = {"a": Capability(S.SUPPORTED), "b": Capability(S.SUPPORTED)}
    result = assess_capabilities(iter(required), declared)
    assert [item.name for item in result.findings] == ["b", "a"]
    assert required == ["b", "a"]
    assert list(declared) == ["a", "b"]


def test_result_and_declaration_are_immutable() -> None:
    declaration = Capability(S.SUPPORTED)
    result = assess_capabilities(["data"], {"data": declaration})
    assert isinstance(result.findings, tuple)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        declaration.reason = "modified"  # type: ignore[misc]
    with pytest.raises((FrozenInstanceError, AttributeError)):
        result.findings[0].name = "modified"  # type: ignore[misc]
    with pytest.raises((FrozenInstanceError, AttributeError)):
        result.findings = ()  # type: ignore[misc]


@pytest.mark.parametrize("status", [S.UNKNOWN, S.UNSUPPORTED])
@pytest.mark.parametrize("reason", ["", " ", "\n"])
def test_non_supported_declaration_requires_a_reason(status: CapabilityStatus, reason: str) -> None:
    with pytest.raises(ValueError):
        Capability(status, reason)


@pytest.mark.parametrize("value", ["supported", None, True, 1])
def test_status_must_be_a_capability_status(value: object) -> None:
    with pytest.raises(TypeError):
        Capability(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, 1, False])
def test_reason_must_be_a_string(value: object) -> None:
    with pytest.raises(TypeError):
        Capability(S.SUPPORTED, value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "required",
    [[], (), ["data", "data"], [""], [" "], [" data"], ["data\n"]],
)
def test_invalid_required_names_are_rejected(required: list[str] | tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        assess_capabilities(required, {})


@pytest.mark.parametrize("required", ["data", b"data", None, [1], [None]])
def test_invalid_requirement_types_are_rejected(required: object) -> None:
    with pytest.raises(TypeError):
        assess_capabilities(required, {})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "declared",
    [
        None,
        [],
        {1: Capability(S.SUPPORTED)},
        {"data": "supported"},
        {" data": Capability(S.SUPPORTED)},
    ],
)
def test_invalid_declarations_are_rejected(declared: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        assess_capabilities(["data"], declared)  # type: ignore[arg-type]


def _adapter_declaration() -> TemporalAdapterDeclaration:
    return TemporalAdapterDeclaration(
        "fixture",
        "1",
        TEMPORAL_ADAPTER_INTERFACE,
        (
            ("temporal", Capability(S.SUPPORTED, "caller assertion")),
            ("revisions", Capability(S.SUPPORTED)),
            ("orderbook", Capability(S.UNSUPPORTED, "not provided")),
            ("adjustments", Capability(S.UNKNOWN, "not assessed")),
        ),
    )


def _temporal_csv() -> StringIO:
    return StringIO(
        "period,revision,effective_at,available_at,ingested_at,value\n"
        "2024-12,r1,2024-12-31T00:00:00Z,2025-01-05T00:00:00Z,"
        "2025-01-05T00:00:00Z,100\n"
    )


@pytest.mark.parametrize("series_kind", ["macro", "price"])
def test_negotiated_adapter_runs_real_research_only_after_supported_declarations(
    series_kind: str,
) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []

    def loader(stream, series):
        calls.append(series)
        return load_temporal_csv(stream, series)

    declaration = _adapter_declaration()
    registry.register(declaration, loader)
    required = ["temporal", "revisions"]
    assert registry.assess("fixture", "1", required).status is S.SUPPORTED
    assert calls == []
    series = ResourceRef("series", "synthetic", series_kind, "1")
    rows = registry.load("fixture", "1", _temporal_csv(), series, required=iter(required))
    report = research_run(
        rows,
        series,
        [datetime(2025, 1, 4, tzinfo=UTC), datetime(2025, 1, 6, tzinfo=UTC)],
        test_size=1,
    )
    assert calls == [series] and required == ["temporal", "revisions"]
    assert report["test"][0]["observations"][0]["value"] == "100"


def test_negotiation_refuses_unknown_and_unsupported_before_loader_or_stream() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []

    def loader(stream, series):
        calls.append("called")
        return load_temporal_csv(stream, series)

    registry.register(_adapter_declaration(), loader)
    series = ResourceRef("series", "synthetic", "macro", "1")
    stream = _temporal_csv()
    requirements = ["temporal", "missing", "adjustments", "orderbook"]
    with pytest.raises(AdapterNegotiationError) as exc:
        registry.load("fixture", "1", stream, series, required=requirements)
    assert exc.value.assessment.status is S.UNSUPPORTED
    assert [(finding.name, finding.status) for finding in exc.value.assessment.findings] == [
        ("temporal", S.SUPPORTED),
        ("missing", S.UNKNOWN),
        ("adjustments", S.UNKNOWN),
        ("orderbook", S.UNSUPPORTED),
    ]
    assert calls == [] and stream.tell() == 0
    with pytest.raises(AdapterNegotiationError) as missing:
        registry.load("fixture", "1", stream, series, required=["missing"])
    assert missing.value.assessment.findings[0].reason == "not declared"
    assert calls == [] and stream.tell() == 0


def test_adapter_interface_version_and_registration_are_exact_and_immutable() -> None:
    declaration = _adapter_declaration()
    with pytest.raises((FrozenInstanceError, AttributeError)):
        declaration.name = "other"  # type: ignore[misc]
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []

    def loader(stream, series):
        calls.append("called")
        return ()

    incompatible = TemporalAdapterDeclaration("fixture", "1", "other.v1", ())
    with pytest.raises(ValueError, match="interface version"):
        registry.register(incompatible, loader)
    with pytest.raises(TypeError, match="callable"):
        registry.register(declaration, None)  # type: ignore[arg-type]
    registry.register(declaration, loader)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(declaration, loader)
    with pytest.raises(ValueError, match="not registered"):
        registry.assess("fixture", "2", ["temporal"])
    with pytest.raises(ValueError, match="not registered"):
        registry.assess("Fixture", "1", ["temporal"])
    assert calls == []


@pytest.mark.parametrize(
    "capabilities",
    [
        [],
        (("ok", Capability(S.SUPPORTED)), ("ok", Capability(S.SUPPORTED))),
        (("ok", "supported"),),
        (("ok", Capability(S.SUPPORTED, "x" * 1025)),),
        tuple((f"capability-{i}", Capability(S.SUPPORTED)) for i in range(65)),
        (("x" * 129, Capability(S.SUPPORTED)),),
        (("bad\ud800", Capability(S.SUPPORTED)),),
        (("missing-value",),),
    ],
)
def test_adapter_declaration_rejects_invalid_or_duplicate_capabilities(
    capabilities: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        TemporalAdapterDeclaration("fixture", "1", TEMPORAL_ADAPTER_INTERFACE, capabilities)


@pytest.mark.parametrize("required", [[], ["temporal", "temporal"], "temporal", ["x" * 129]])
def test_negotiation_rejects_invalid_requirements_before_loader(required: object) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []
    registry.register(_adapter_declaration(), lambda stream, series: calls.append("called") or ())
    series = ResourceRef("series", "synthetic", "macro", "1")
    with pytest.raises((TypeError, ValueError)):
        registry.load("fixture", "1", _temporal_csv(), series, required=required)
    with pytest.raises(TypeError, match="ResourceRef"):
        registry.load("fixture", "1", _temporal_csv(), object(), required=["temporal"])
    assert calls == []


def test_adapter_output_validation_is_shared_with_legacy_registry() -> None:
    series = ResourceRef("series", "synthetic", "macro", "1")
    other = ResourceRef("series", "synthetic", "other", "1")
    other_rows = load_temporal_csv(_temporal_csv(), other)
    for output, exception, message in (
        ([object()], TypeError, "TemporalObservation"),
        (other_rows, ValueError, "another series"),
        (iter([other_rows[0]] * 100_001), ValueError, "too many"),
    ):
        # Construct a fresh iterator for each registry, including the oversized case.
        values = tuple(output)

        def loader(stream, requested, rows=values):
            return iter(rows)

        old = TemporalAdapterRegistry()
        old.register("fixture", "1", loader)
        new = NegotiatedTemporalAdapterRegistry()
        new.register(_adapter_declaration(), loader)
        with pytest.raises(exception, match=message):
            old.load("fixture", "1", _temporal_csv(), series)
        with pytest.raises(exception, match=message):
            new.load("fixture", "1", _temporal_csv(), series, required=["temporal"])


def test_assessment_and_loader_use_same_registration_during_requirement_iteration() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    original, replacement = [], []
    series = ResourceRef("series", "synthetic", "macro", "1")

    def original_loader(stream, requested):
        original.append("called")
        return load_temporal_csv(stream, requested)

    def replacement_loader(stream, requested):
        replacement.append("called")
        return ()

    registry.register(_adapter_declaration(), original_loader)

    def requirements():
        registry._adapters[("fixture", "1")] = (_adapter_declaration(), replacement_loader)
        yield "temporal"

    rows = registry.load("fixture", "1", _temporal_csv(), series, required=requirements())
    assert len(rows) == 1 and original == ["called"] and replacement == []


def test_requirement_iteration_is_bounded_and_never_invokes_loader() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []
    registry.register(_adapter_declaration(), lambda stream, series: calls.append("called") or ())
    consumed = []

    def requirements():
        for index in range(1_000):
            consumed.append(index)
            yield f"capability-{index}"

    with pytest.raises(ValueError, match="1 to 64"):
        registry.load(
            "fixture",
            "1",
            _temporal_csv(),
            ResourceRef("series", "synthetic", "macro", "1"),
            required=requirements(),
        )
    assert len(consumed) == 65 and calls == []


def test_adapter_loader_errors_propagate_and_input_stream_remains_caller_owned() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    stream = _temporal_csv()

    def loader(source, series):
        source.read(1)
        raise RuntimeError("fixture loader failed")

    registry.register(_adapter_declaration(), loader)
    with pytest.raises(RuntimeError, match="fixture loader failed"):
        registry.load(
            "fixture",
            "1",
            stream,
            ResourceRef("series", "synthetic", "macro", "1"),
            required=["temporal"],
        )
    assert not stream.closed and stream.tell() == 1


def test_cancellation_before_loading_does_not_iterate_requirements_or_call_loader() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []
    registry.register(_adapter_declaration(), lambda stream, series: calls.append("loader") or ())
    stream, cancel = _temporal_csv(), Event()
    series = ResourceRef("series", "synthetic", "macro", "1")

    def requirements():
        calls.append("requirements")
        yield "temporal"

    cancel.set()
    with pytest.raises(AdapterLoadCancelled):
        registry.load("fixture", "1", stream, series, required=requirements(), cancel=cancel)
    assert calls == [] and stream.tell() == 0 and not stream.closed
    with pytest.raises(TypeError, match="threading.Event"):
        registry.load("fixture", "1", stream, series, required=["temporal"], cancel=object())
    assert calls == [] and stream.tell() == 0


def test_cancellation_after_requirements_takes_precedence_before_loader() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    calls = []
    registry.register(_adapter_declaration(), lambda stream, series: calls.append("loader") or ())
    stream, cancel = _temporal_csv(), Event()
    series = ResourceRef("series", "synthetic", "macro", "1")

    def requirements():
        cancel.set()
        yield "orderbook"

    with pytest.raises(AdapterLoadCancelled):
        registry.load("fixture", "1", stream, series, required=requirements(), cancel=cancel)
    assert calls == [] and stream.tell() == 0
    cancel.clear()
    with pytest.raises(AdapterNegotiationError):
        registry.load("fixture", "1", stream, series, required=["orderbook"], cancel=cancel)
    assert calls == [] and stream.tell() == 0


@pytest.mark.parametrize("stage", ["loader", "iter", "next", "stop"])
def test_cancellation_observed_at_adapter_boundaries_returns_no_rows(stage: str) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    cancel, stream = Event(), _temporal_csv()
    series = ResourceRef("series", "synthetic", "macro", "1")
    row = load_temporal_csv(_temporal_csv(), series)[0]
    calls = []

    class Rows:
        def __iter__(self):
            calls.append("iter")
            if stage == "iter":
                cancel.set()
            return self

        def __next__(self):
            calls.append("next")
            cancel.set()
            if stage == "stop":
                raise StopIteration
            return row

        def close(self):
            calls.append("close")

    def loader(source, requested):
        calls.append("loader")
        if stage == "loader":
            cancel.set()
        return Rows()

    registry.register(_adapter_declaration(), loader)
    with pytest.raises(AdapterLoadCancelled):
        registry.load("fixture", "1", stream, series, required=["temporal"], cancel=cancel)
    assert (
        calls
        == {
            "loader": ["loader"],
            "iter": ["loader", "iter"],
            "next": ["loader", "iter", "next"],
            "stop": ["loader", "iter", "next"],
        }[stage]
    )
    assert not stream.closed and stream.tell() == 0


def test_cancelled_blocking_next_waits_for_loader_and_returns_no_partial_rows() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    cancel, entered, release = Event(), Event(), Event()
    stream = _temporal_csv()
    series = ResourceRef("series", "synthetic", "macro", "1")
    row = load_temporal_csv(_temporal_csv(), series)[0]
    calls = []

    def loader(source, requested):
        yield row
        calls.append("next-entered")
        entered.set()
        if not release.wait(10):
            raise RuntimeError("test did not release blocking iterator")
        calls.append("next-released")
        yield row
        calls.append("third-next")

    registry.register(_adapter_declaration(), loader)
    outcome = []

    def consume():
        try:
            outcome.append(
                registry.load("fixture", "1", stream, series, required=["temporal"], cancel=cancel)
            )
        except Exception as exc:
            outcome.append(exc)

    worker = Thread(target=consume)
    worker.start()
    try:
        assert entered.wait(10)
        cancel.set()
        worker.join(0.1)
        assert worker.is_alive(), "cancellation unexpectedly interrupted blocking next"
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], AdapterLoadCancelled)
    assert calls == ["next-entered", "next-released"] and not stream.closed


@pytest.mark.parametrize("stage", ["loader", "next"])
def test_adapter_errors_remain_visible_when_cancellation_is_set(stage: str) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    cancel = Event()

    def loader(source, requested):
        if stage == "loader":
            cancel.set()
            raise RuntimeError("loader failed")

        def rows():
            cancel.set()
            yield from _raise_next_error()

        return rows()

    registry.register(_adapter_declaration(), loader)
    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        registry.load(
            "fixture",
            "1",
            _temporal_csv(),
            ResourceRef("series", "fixture", "macro", "1"),
            required=["temporal"],
            cancel=cancel,
        )


def _raise_next_error() -> Iterator[object]:
    raise RuntimeError("next failed")


def test_cancellation_optional_path_keeps_parity_and_result_bounds() -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    registry.register(_adapter_declaration(), load_temporal_csv)
    series = ResourceRef("series", "synthetic", "macro", "1")
    regular = registry.load("fixture", "1", _temporal_csv(), series, required=["temporal"])
    guarded = registry.load(
        "fixture", "1", _temporal_csv(), series, required=["temporal"], cancel=Event()
    )
    assert guarded == regular and len(guarded) == 1

    bounded = NegotiatedTemporalAdapterRegistry()
    bounded.register(_adapter_declaration(), lambda source, requested: iter([guarded[0]] * 100_001))
    with pytest.raises(ValueError, match="too many"):
        bounded.load("fixture", "1", _temporal_csv(), series, required=["temporal"], cancel=Event())
