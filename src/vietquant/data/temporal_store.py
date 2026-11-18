"""Validate caller-supplied temporal snapshots before local SQLite persistence.

Retention remains an explicit caller intent, not proof of rights. Backfill
progress is reconstructed from stored snapshot membership rather than a cursor.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

from vietquant.core.identity import ResourceRef
from vietquant.core.jsonio import _validate_json_unicode
from vietquant.data.snapshot import encode_temporal_snapshot
from vietquant.data.store import StoreError, put_snapshots, snapshot_presence
from vietquant.data.temporal import _TEMPORAL_FIELDS


def store_temporal_batch(
    path: Path,
    inputs: list[bytes],
    series: ResourceRef,
    mapping: Mapping[str, str],
    *,
    retain_local: bool = False,
    quality_policy: object | None = None,
) -> list[dict[str, object]]:
    """Validate every caller CSV, then atomically insert its snapshot envelopes.

    All payloads share one series, mapping and optional caller policy; this is
    not an incremental merge, backfill checkpoint, or data-rights verification.
    """
    if retain_local is not True:
        raise StoreError("explicit local retention intent is required")
    if not isinstance(inputs, list):
        raise ValueError("temporal batch must be a list of 1 to 16 CSV byte strings")
    inputs = list(inputs)
    if not 1 <= len(inputs) <= 16:
        raise ValueError("temporal batch must be a list of 1 to 16 CSV byte strings")
    if any(
        not isinstance(item, bytes) or not item or len(item) > 8 * 1024 * 1024 for item in inputs
    ):
        raise ValueError("each temporal batch input must contain 1 to 8388608 bytes")
    if sum(map(len, inputs)) > 16 * 1024 * 1024:
        raise ValueError("temporal batch exceeds the 16 MiB CSV input limit")
    if not isinstance(mapping, Mapping):
        raise ValueError("temporal batch mapping must be an object")
    mapping_copy = dict(mapping)
    if quality_policy is not None:
        if not isinstance(quality_policy, dict):
            raise ValueError("temporal batch quality policy must be an object")
        # Snapshot the supported mutable collections without coercing invalid
        # tuples into lists (the single-snapshot validator rejects those).
        quality_policy = {
            key: list(value) if isinstance(value, list) else value
            for key, value in quality_policy.items()
        }
        _validate_json_unicode(quality_policy)
    envelopes = []
    qualities = []
    for raw in inputs:
        envelope, quality = encode_temporal_snapshot(
            raw, series, mapping_copy, quality_policy=quality_policy
        )
        envelopes.append(envelope)
        qualities.append(quality)
    results = put_snapshots(path, envelopes, retain_local=True)
    return [
        {**result, "quality": quality} for result, quality in zip(results, qualities, strict=True)
    ]


def store_temporal_backfill(
    path: Path,
    manifest: object,
    inputs: list[bytes],
    *,
    retain_local: bool = False,
    inspect_only: bool = False,
) -> dict[str, Any]:
    """Import one atomic chunk from a pinned list, reconstructing progress from the store.

    Every invocation requires all original bytes and validates them and the
    whole policy before any insert. Existing matching snapshots are reused;
    there is no separate persisted cursor or cross-chunk transaction.
    """
    if type(inspect_only) is not bool or (inspect_only and retain_local is not False):
        raise ValueError("inspect_only cannot be combined with local retention")
    if not inspect_only and retain_local is not True:
        raise StoreError("explicit local retention intent is required")
    required = {"schema", "series", "inputs"}
    allowed = required | {"columns", "quality_policy", "batch_size"}
    if (
        not isinstance(manifest, dict)
        or not required <= manifest.keys()
        or manifest.keys() - allowed
    ):
        raise ValueError("invalid backfill manifest fields")
    if manifest["schema"] != "vietquant.temporal-backfill.v1":
        raise ValueError("unsupported backfill manifest schema")
    _validate_json_unicode(manifest)
    digests = manifest["inputs"]
    if (
        not isinstance(digests, list)
        or not 1 <= len(digests) <= 32
        or any(not isinstance(d, str) or re.fullmatch(r"[0-9a-f]{64}", d) is None for d in digests)
        or len(set(digests)) != len(digests)
    ):
        raise ValueError("backfill inputs must contain 1 to 32 unique lowercase SHA-256 digests")
    digests = list(digests)
    if not isinstance(inputs, list):
        raise ValueError("backfill CSV inputs must be a list")
    inputs = list(inputs)
    if len(inputs) != len(digests) or any(
        not isinstance(raw, bytes) or not raw or len(raw) > 8 * 1024 * 1024 for raw in inputs
    ):
        raise ValueError("backfill requires one nonempty CSV up to 8 MiB per digest")
    if sum(map(len, inputs)) > 16 * 1024 * 1024:
        raise ValueError("backfill CSV inputs exceed 16 MiB")
    if any(sha256(raw).hexdigest() != digest for raw, digest in zip(inputs, digests, strict=True)):
        raise ValueError("backfill CSV digest mismatch")
    series = ResourceRef.from_dict(manifest["series"])
    mapping = manifest.get("columns", {})
    if not isinstance(mapping, dict):
        raise ValueError("backfill columns must be an object")
    mapping = dict(mapping)
    batch_size = manifest.get("batch_size", 8)
    if type(batch_size) is not int or not 1 <= batch_size <= 16:
        raise ValueError("backfill batch_size must be an integer from 1 to 16")
    policy = manifest.get("quality_policy")
    if "quality_policy" in manifest:
        if not isinstance(policy, dict):
            raise ValueError("backfill quality_policy must be an object")
        policy = {
            key: list(value) if isinstance(value, list) else value for key, value in policy.items()
        }
    envelopes = [
        encode_temporal_snapshot(raw, series, mapping, quality_policy=policy)[0] for raw in inputs
    ]
    if (
        any(len(payload) > 16 * 1024 * 1024 for payload in envelopes)
        or sum(map(len, envelopes)) > 32 * 1024 * 1024
    ):
        raise ValueError("backfill snapshot envelopes exceed supported limits")
    resolved = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": series.to_dict(),
        "columns": {name: mapping.get(name, name) for name in _TEMPORAL_FIELDS},
        "inputs": digests,
        "batch_size": batch_size,
    }
    if policy is not None:
        resolved["quality_policy"] = policy
    canonical = json.dumps(resolved, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    if len(canonical) > 65_536:
        raise ValueError("resolved backfill manifest exceeds 65536 bytes")
    present = snapshot_presence(path, envelopes)
    start = next((index for index, found in enumerate(present) if not found), len(present))
    written: dict[int, bool] = {}
    if not inspect_only and start < len(envelopes):
        stop = min(start + batch_size, len(envelopes))
        inserted = put_snapshots(path, envelopes[start:stop], retain_local=True)
        written = {start + index: bool(item["created"]) for index, item in enumerate(inserted)}
        present[start:stop] = [True] * (stop - start)
    next_index = next((index for index, found in enumerate(present) if not found), len(present))
    return {
        "manifest_id": sha256(canonical.encode("ascii")).hexdigest(),
        "resolved_manifest": resolved,
        "complete": next_index == len(present),
        "next_index": next_index,
        "items": [
            {
                "snapshot_id": sha256(payload).hexdigest(),
                "stored": found,
                "created_this_call": written.get(index, False),
            }
            for index, (payload, found) in enumerate(zip(envelopes, present, strict=True))
        ],
        "warnings": [
            "progress is reconstructed from snapshot membership, not a durable job cursor",
            "progress reflects one read plus this chunk; concurrent writers may advance it",
            "snapshots are separate; no merged history, data rights or provenance is verified",
            "local storage is unencrypted; manifest and digests can reveal data equality",
        ],
    }
