"""Pinned in-memory research requests over caller-supplied temporal data.

A content digest identifies supplied bytes; it does not authenticate their source,
grant rights, freeze a software environment, or establish research validity.
"""

from __future__ import annotations

import io
import json
import re
from hashlib import sha256
from typing import Any

from vietquant.core.identity import ResourceRef
from vietquant.core.jsonio import _validate_json_unicode
from vietquant.data.snapshot import _decode_temporal_snapshot_group, decode_temporal_snapshot
from vietquant.data.temporal import _TEMPORAL_FIELDS, _parse_instant, load_temporal_csv
from vietquant.research.decision import research_run


def research_from_manifest(manifest: object, raw: bytes | list[bytes]) -> dict[str, Any]:
    """Run a pinned temporal CSV, snapshot, or snapshot group without local I/O.

    The checksum identifies exact supplied bytes; it does not authenticate the
    source or grant rights. The request and full report can be sensitive.
    """
    required = {"schema", "input", "series", "decisions", "test_size"}
    optional = {
        "columns",
        "gap",
        "validation_size",
        "validation_gap",
        "study_kind",
        "hypothesis",
        "unit",
        "normalize_mean",
        "causal_window",
        "quality_policy",
        "label_ends",
    }
    if not isinstance(manifest, dict) or not required <= set(manifest):
        raise ValueError("invalid research manifest fields")
    if set(manifest) - required - optional or manifest["schema"] != "vietquant.research-run.v1":
        raise ValueError("unsupported research manifest schema or fields")
    source = manifest["input"]
    if not isinstance(source, dict):
        raise ValueError("manifest input must be an object")
    kind = source.get("kind")
    payload = b""  # the supplied bytes of a single input, set once validated
    payloads: list[bytes] = []  # those of a snapshot group
    if kind == "temporal_snapshot_group":
        _validate_json_unicode(manifest)
        if set(source) != {"kind", "sha256s"}:
            raise ValueError("snapshot group input must contain kind and sha256s")
        digests = source["sha256s"]
        if not isinstance(digests, list) or not 2 <= len(digests) <= 16:
            raise ValueError("snapshot group must contain 2 to 16 unique digests")
        digests = list(digests)
        if any(not isinstance(d, str) or re.fullmatch(r"[0-9a-f]{64}", d) is None for d in digests):
            raise ValueError("snapshot group digests must be lowercase SHA-256")
        if len(set(digests)) != len(digests):
            raise ValueError("snapshot group digests must be unique")
        if not isinstance(raw, list):
            raise ValueError("snapshot group requires an ordered list of envelopes")
        payloads = list(raw)
        if len(payloads) != len(digests) or any(
            not isinstance(item, bytes) or not item or len(item) > 16 * 1024 * 1024
            for item in payloads
        ):
            raise ValueError("snapshot group requires one bounded envelope per digest")
        if sum(map(len, payloads)) > 32 * 1024 * 1024:
            raise ValueError("snapshot group exceeds the 32 MiB limit")
        if any(
            sha256(item).hexdigest() != digest
            for item, digest in zip(payloads, digests, strict=True)
        ):
            raise ValueError("snapshot group digest mismatch")
        input_descriptor = {"kind": kind, "sha256s": digests}
    else:
        if set(source) != {"kind", "sha256"}:
            raise ValueError("manifest input must contain kind and sha256")
        digest = source["sha256"]
        if (
            kind not in ("temporal_csv", "temporal_snapshot")
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("manifest input must declare a supported kind and lowercase SHA-256")
        byte_limit = 8 * 1024 * 1024 if kind == "temporal_csv" else 16 * 1024 * 1024
        if not isinstance(raw, bytes) or not raw or len(raw) > byte_limit:
            raise ValueError("manifest input is empty or exceeds its byte limit")
        if sha256(raw).hexdigest() != digest:
            raise ValueError("manifest input digest mismatch")
        payload = raw
        input_descriptor = {"kind": kind, "sha256": digest}
    series = ResourceRef.from_dict(manifest["series"])
    requested_mapping = manifest.get("columns", {})
    if not isinstance(requested_mapping, dict):
        raise ValueError("manifest columns must be an object")
    decisions = manifest["decisions"]
    if not isinstance(decisions, list) or not 2 <= len(decisions) <= 100:
        raise ValueError("manifest decisions must contain 2 to 100 timestamps")
    if "quality_policy" in manifest and not isinstance(manifest["quality_policy"], dict):
        raise ValueError("manifest quality_policy must be an object")
    if "causal_window" in manifest and type(manifest["causal_window"]) is not int:
        raise ValueError("manifest causal_window must be an integer")
    if "label_ends" in manifest and (
        not isinstance(manifest["label_ends"], list)
        or len(manifest["label_ends"]) != len(decisions)
    ):
        raise ValueError("manifest label_ends must contain one timestamp per decision")
    if kind == "temporal_csv":
        mapping = requested_mapping
        text = payload.decode("utf-8-sig")
        rows = load_temporal_csv(io.StringIO(text, newline=""), series, columns=mapping)
    elif kind == "temporal_snapshot":
        snapshot_series, mapping, _, rows = decode_temporal_snapshot(payload)
        if series != snapshot_series:
            raise ValueError("manifest series does not match snapshot")
        if "columns" in manifest:
            if set(requested_mapping) - set(_TEMPORAL_FIELDS):
                raise ValueError("unknown manifest column")
            declared_mapping = {
                name: requested_mapping.get(name, name) for name in _TEMPORAL_FIELDS
            }
            if declared_mapping != mapping:
                raise ValueError("manifest columns do not match snapshot mapping")
    else:
        group_series, mapping, rows = _decode_temporal_snapshot_group(payloads)
        if series != group_series:
            raise ValueError("snapshot group series mismatch")
        if "columns" in manifest:
            if set(requested_mapping) - set(_TEMPORAL_FIELDS):
                raise ValueError("unknown manifest column")
            declared_mapping = {
                name: requested_mapping.get(name, name) for name in _TEMPORAL_FIELDS
            }
            if declared_mapping != mapping:
                raise ValueError("manifest columns do not match snapshot mapping")

    parsed_decisions = [_parse_instant(value) for value in decisions]
    options = {
        key: manifest[key] for key in optional - {"columns", "label_ends"} if key in manifest
    }
    if "label_ends" in manifest:
        options["label_ends"] = [_parse_instant(value) for value in manifest["label_ends"]]
    result = research_run(
        rows,
        series,
        parsed_decisions,
        **options,
        test_size=manifest["test_size"],
    )
    resolved = {
        "schema": "vietquant.research-run.v1",
        "input": input_descriptor,
        "series": series.to_dict(),
        "columns": {name: mapping.get(name, name) for name in _TEMPORAL_FIELDS},
        "decisions": [
            step["decision_at"]
            for name in ("train", "validation_gap", "validation", "gap", "test")
            for step in result.get(name, [])
        ],
        "test_size": result["manifest"]["test_size"],
        "gap": result["manifest"]["gap"],
        "validation_size": manifest.get("validation_size", 0),
        "validation_gap": manifest.get("validation_gap", 0),
        "study_kind": result["manifest"]["study_kind"],
        "hypothesis": result["manifest"]["hypothesis"],
        "unit": result["manifest"]["unit"],
        "normalize_mean": manifest.get("normalize_mean", False),
    }
    if "causal_window" in manifest:
        resolved["causal_window"] = manifest["causal_window"]
    if "label_ends" in manifest:
        resolved["decisions"] = [instant.isoformat() for instant in parsed_decisions]
        resolved["label_ends"] = result["manifest"]["label_ends"]
    if "quality_policy" in result:
        resolved["quality_policy"] = result["quality_policy"]["policy"]
    try:
        json.dumps(resolved, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("manifest values must be valid UTF-8 text") from None
    if len(json.dumps(resolved, ensure_ascii=True, sort_keys=True)) > 65_536:
        raise ValueError("resolved manifest exceeds the local character limit")
    result["run_request"] = resolved
    result["input"] = {
        "source": (
            "caller-supplied temporal CSV bytes"
            if kind == "temporal_csv"
            else "caller-supplied temporal snapshot envelope"
            if kind == "temporal_snapshot"
            else "caller-supplied temporal snapshot group"
        ),
        **resolved["input"],
        "mapping": resolved["columns"],
    }
    result["warnings"].extend(
        [
            "input digest and run request are not proof of source, permission or research validity",
            "rerun requires the same input bytes and compatible software; no environment is frozen",
        ]
    )
    if kind == "temporal_snapshot_group":
        result["warnings"].extend(
            [
                "snapshot group admits only one caller-declared series and mapping",
                "duplicate revision or availability across the full group, "
                "including future rows, is refused",
            ]
        )
    return result
