"""Canonical temporal snapshot envelopes and bounded in-memory group decoding.

Hashes bind bytes and caller-declared identity; they do not establish data rights,
source provenance, clock validity, or permission to persist or redistribute data.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from vietquant.core.identity import ResourceRef, TemporalObservation
from vietquant.core.jsonio import _unique_json_object
from vietquant.data.quality import (
    QualityPolicyError,
    evaluate_temporal_quality_policy,
    temporal_quality,
)
from vietquant.data.temporal import _TEMPORAL_FIELDS, load_temporal_csv

_MAX_CLI_INPUT_CHARS = 16 * 1024 * 1024
_GROUP_STRATEGY_WARNING = (
    "snapshot group rejects duplicate revision or availability across the full "
    "input, including future rows; group is not persisted as a merged dataset"
)


def encode_temporal_snapshot(
    raw: bytes,
    series: ResourceRef,
    mapping: Mapping[str, str],
    *,
    quality_policy: object | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Validate and bind raw CSV bytes to the declared identity and mapping."""
    if not isinstance(raw, bytes) or not raw or len(raw) > 8 * 1024 * 1024:
        raise ValueError("temporal CSV snapshot exceeds the 8 MiB byte limit")
    text = raw.decode("utf-8-sig")
    mapping_copy = dict(mapping)
    rows = load_temporal_csv(io.StringIO(text, newline=""), series, columns=mapping_copy)
    assessment = (
        evaluate_temporal_quality_policy(rows, quality_policy)
        if quality_policy is not None
        else None
    )
    if assessment is not None and assessment["status"] == "rejected":
        raise QualityPolicyError(assessment)
    quality = assessment["quality"] if assessment is not None else temporal_quality(rows)
    if quality["duplicate_revision_count"] or quality["duplicate_availability_count"]:
        raise ValueError("duplicate revision or availability in snapshot")
    envelope = {
        "schema": "vietquant.temporal-csv.v1",
        "series": series.to_dict(),
        "mapping": {name: mapping_copy.get(name, name) for name in _TEMPORAL_FIELDS},
        "csv_base64": base64.b64encode(raw).decode("ascii"),
    }
    encoded = json.dumps(envelope, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return encoded.encode("utf-8"), quality


def decode_temporal_snapshot(
    payload: bytes,
) -> tuple[ResourceRef, dict[str, str], bytes, tuple[TemporalObservation, ...]]:
    """Decode and revalidate a stored snapshot; verify its identity separately via store."""
    if not isinstance(payload, bytes) or len(payload) > _MAX_CLI_INPUT_CHARS:
        raise ValueError("invalid snapshot envelope")
    envelope = json.loads(payload, object_pairs_hook=_unique_json_object)
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"schema", "series", "mapping", "csv_base64"}
        or envelope["schema"] != "vietquant.temporal-csv.v1"
        or not isinstance(envelope["mapping"], dict)
        or not isinstance(envelope["csv_base64"], str)
    ):
        raise ValueError("invalid snapshot envelope")
    series = ResourceRef.from_dict(envelope["series"])
    mapping = envelope["mapping"]
    if set(mapping) != set(_TEMPORAL_FIELDS):
        raise ValueError("invalid snapshot mapping")
    try:
        raw = base64.b64decode(envelope["csv_base64"], validate=True)
    except (ValueError, UnicodeError):
        raise ValueError("invalid snapshot encoding") from None
    rebuilt, _ = encode_temporal_snapshot(raw, series, mapping)
    if rebuilt != payload:
        raise ValueError("noncanonical snapshot envelope")
    rows = load_temporal_csv(
        io.StringIO(raw.decode("utf-8-sig"), newline=""), series, columns=mapping
    )
    return series, mapping, raw, rows


def _decode_temporal_snapshot_group(
    payloads: list[bytes],
) -> tuple[ResourceRef, dict[str, str], tuple[TemporalObservation, ...]]:
    """Validate an ordered snapshot group without deduplicating conflicting records."""
    if not isinstance(payloads, list):
        raise ValueError("snapshot group requires an ordered list of envelopes")
    payloads = list(payloads)
    if not 2 <= len(payloads) <= 16 or any(
        not isinstance(item, bytes) or not item or len(item) > 16 * 1024 * 1024 for item in payloads
    ):
        raise ValueError("snapshot group requires 2 to 16 bounded envelopes")
    if sum(map(len, payloads)) > 32 * 1024 * 1024:
        raise ValueError("snapshot group exceeds the 32 MiB limit")
    digests = [sha256(item).hexdigest() for item in payloads]
    if len(set(digests)) != len(digests):
        raise ValueError("snapshot group digests must be unique")
    rows_list: list[TemporalObservation] = []
    series = None
    mapping = None
    for payload in payloads:
        current_series, current_mapping, _, current_rows = decode_temporal_snapshot(payload)
        if series is None:
            series, mapping = current_series, current_mapping
        elif series != current_series:
            raise ValueError("snapshot group series mismatch")
        elif mapping != current_mapping:
            raise ValueError("snapshot group mapping mismatch")
        if len(rows_list) + len(current_rows) > 100_000:
            raise ValueError("snapshot group exceeds 100000 observations")
        rows_list.extend(current_rows)
    if series is None or mapping is None:
        raise ValueError("snapshot group must not be empty")
    rows = tuple(rows_list)
    quality = temporal_quality(rows)
    if quality["duplicate_revision_count"] or quality["duplicate_availability_count"]:
        raise ValueError("snapshot group has duplicate revisions or availability instants")
    return series, mapping, rows
