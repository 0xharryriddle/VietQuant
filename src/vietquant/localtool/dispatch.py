"""Closed local JSON tool dispatch over caller-supplied, in-memory inputs.

This interface does not authenticate callers, sandbox code, grant data rights,
contact providers or authorize trading. Results may contain caller-supplied data.
"""

from __future__ import annotations

import base64
import io
import re
from hashlib import sha256
from typing import Any

from vietquant.core.identity import ResourceRef
from vietquant.core.jsonio import _validate_json_unicode
from vietquant.data.quality import evaluate_temporal_quality_policy
from vietquant.data.snapshot import _GROUP_STRATEGY_WARNING, _decode_temporal_snapshot_group
from vietquant.data.temporal import _parse_instant, load_temporal_csv
from vietquant.research.decision import research_run, walk_forward_folds
from vietquant.research.manifest import research_from_manifest
from vietquant.sim.quote_backtest import (
    cost_sensitivity,
    moving_average_backtest,
    select_backtest,
    walk_forward_backtest,
)
from vietquant.sim.stream import (
    replay_numeric_stream,
    replay_numeric_stream_chunk,
    replay_policy_tape,
    replay_stream_episode,
    simulate_scenario,
)
from vietquant.sim.temporal_backtest import (
    backtest_temporal_observations,
    select_temporal_backtest,
    walk_forward_temporal_backtest,
)

_MAX_CLI_INPUT_CHARS = 16 * 1024 * 1024


def _decode_base64_snapshot_group(encoded_items: object) -> list[bytes]:
    """Decode bounded canonical envelopes; identity and domain checks are separate."""
    if not isinstance(encoded_items, list) or not 2 <= len(encoded_items) <= 16:
        raise ValueError("snapshot group requires 2 to 16 base64 envelopes")
    if any(not isinstance(item, str) for item in encoded_items):
        raise ValueError("snapshot group base64 values must be strings")
    if sum(map(len, encoded_items)) > _MAX_CLI_INPUT_CHARS:
        raise ValueError("snapshot group base64 exceeds the tool limit")
    payloads = []
    for encoded in encoded_items:
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (ValueError, UnicodeError):
            raise ValueError("invalid snapshot group base64") from None
        if base64.b64encode(payload).decode("ascii") != encoded:
            raise ValueError("snapshot group base64 must be canonical")
        payloads.append(payload)
    return payloads


def _group_strategy(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Run a strategy on an ordered caller-supplied group without opening storage."""
    required = {
        "snapshot_ids",
        "snapshots_base64",
        "decisions",
        "initial_cash",
        "currency",
        "instrument",
        "quantity",
        "fee",
    }
    optional = {"profile", "slippage"}
    if method == "backtest_snapshot_group":
        required |= {"fast_window", "slow_window"}
        operation = backtest_temporal_observations
    else:
        required |= {"candidates", "test_size"}
        optional.add("gap")
        if method == "walk_forward_snapshot_group":
            required |= {"train_size", "holdout_size"}
            optional.add("step_size")
            operation = walk_forward_temporal_backtest
        else:
            operation = select_temporal_backtest
    if not required <= set(params) or set(params) - required - optional:
        raise ValueError("invalid snapshot group strategy params")
    digests = params["snapshot_ids"]
    if not isinstance(digests, list) or not 2 <= len(digests) <= 16:
        raise ValueError("snapshot group must contain 2 to 16 unique digests")
    if any(not isinstance(d, str) or re.fullmatch(r"[0-9a-f]{64}", d) is None for d in digests):
        raise ValueError("snapshot group digests must be lowercase SHA-256")
    if len(set(digests)) != len(digests):
        raise ValueError("snapshot group digests must be unique")
    payloads = _decode_base64_snapshot_group(params["snapshots_base64"])
    if len(payloads) != len(digests) or any(
        sha256(payload).hexdigest() != digest
        for payload, digest in zip(payloads, digests, strict=True)
    ):
        raise ValueError("snapshot group digest mismatch")
    decisions = params["decisions"]
    if not isinstance(decisions, list) or not 2 <= len(decisions) <= 100:
        raise ValueError("strategy decisions must contain 2 to 100 timestamps")
    series, mapping, rows = _decode_temporal_snapshot_group(payloads)
    report = operation(
        rows,
        series,
        [_parse_instant(value) for value in decisions],
        **{
            key: value
            for key, value in params.items()
            if key not in {"snapshot_ids", "snapshots_base64", "decisions"}
        },
    )
    report["input"].update(
        source="caller-supplied temporal snapshot group",
        snapshot_ids=list(digests),
        mapping=mapping,
    )
    report["warnings"].extend(
        [
            _GROUP_STRATEGY_WARNING,
            "snapshot digests identify supplied bytes, not verified source, rights or clocks",
        ]
    )
    return report


def _walk_forward_request(params: object) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise ValueError("fold parameters must be an object")
    required = {"decisions", "label_ends", "train_size", "test_size"}
    if not required <= set(params) or set(params) - required - {"gap", "step_size"}:
        raise ValueError("invalid fold parameters")
    if not isinstance(params["decisions"], list) or not isinstance(params["label_ends"], list):
        raise ValueError("decisions and label_ends must be lists")
    if len(params["decisions"]) > 100 or len(params["label_ends"]) > 100:
        raise ValueError("fold input exceeds 100 timestamps")
    return walk_forward_folds(
        [_parse_instant(value) for value in params["decisions"]],
        [_parse_instant(value) for value in params["label_ends"]],
        train_size=params["train_size"],
        test_size=params["test_size"],
        gap=params.get("gap", 0),
        step_size=params.get("step_size"),
    )


def invoke_local_tool(request: object) -> dict[str, Any]:
    """Dispatch a closed set of local, data-in/data-out tools.

    This function does not authenticate callers, execute arbitrary code, open
    paths, connect to providers or grant rights to supply data to an AI system.
    Results can contain input data and must be handled by the caller accordingly.
    """
    _validate_json_unicode(request)
    if not isinstance(request, dict) or set(request) != {"method", "params"}:
        raise ValueError("request must contain method and params")
    method, params = request["method"], request["params"]
    if not isinstance(method, str) or not isinstance(params, dict):
        raise ValueError("method must be a string and params must be an object")
    if method == "capabilities":
        if params:
            raise ValueError("capabilities takes no params")
        return {
            "methods": [
                "capabilities",
                "research",
                "research_from_manifest",
                "quality_policy",
                "folds",
                "backtest",
                "backtest_snapshot_group",
                "select_backtest",
                "select_temporal_backtest",
                "select_snapshot_group",
                "walk_forward_backtest",
                "walk_forward_temporal_backtest",
                "walk_forward_snapshot_group",
                "cost_sensitivity",
                "simulate",
                "stream_replay",
                "stream_chunk",
                "stream_episode",
                "episode",
                "lab_backtest",
                "lab_orderbook",
                "chart_render",
            ],
            "mode": "local_only",
            "warnings": [
                "caller controls I/O; no provider, sandbox, authorization or egress policy",
                "simulations and episodes use hypothetical assumptions, not live orders",
            ],
        }
    operations = {
        "backtest": moving_average_backtest,
        "select_backtest": select_backtest,
        "walk_forward_backtest": walk_forward_backtest,
        "cost_sensitivity": cost_sensitivity,
        "simulate": simulate_scenario,
        "stream_replay": replay_numeric_stream,
        "stream_chunk": replay_numeric_stream_chunk,
        "stream_episode": replay_stream_episode,
        "episode": replay_policy_tape,
        "folds": _walk_forward_request,
    }
    if method in operations:
        return operations[method](params)
    if method == "lab_backtest":
        return _lab_backtest(params)
    if method == "lab_orderbook":
        return _lab_orderbook(params)
    if method == "chart_render":
        return _chart_render(params)
    if method in {
        "backtest_snapshot_group",
        "select_snapshot_group",
        "walk_forward_snapshot_group",
    }:
        return _group_strategy(method, params)
    if method == "research_from_manifest":
        if set(params) == {"manifest", "csv"}:
            manifest = params["manifest"]
            if not isinstance(manifest, dict) or not isinstance(manifest.get("input"), dict):
                raise ValueError("invalid research manifest")
            if manifest["input"].get("kind") != "temporal_csv":
                raise ValueError("csv parameter requires temporal_csv manifest input")
            text = params["csv"]
            if not isinstance(text, str) or len(text) > 8 * 1024 * 1024:
                raise ValueError("manifest CSV must be a bounded UTF-8 string")
            return research_from_manifest(manifest, text.encode("utf-8"))
        if set(params) == {"manifest", "snapshot_base64"}:
            manifest = params["manifest"]
            if not isinstance(manifest, dict) or not isinstance(manifest.get("input"), dict):
                raise ValueError("invalid research manifest")
            if manifest["input"].get("kind") != "temporal_snapshot":
                raise ValueError("snapshot_base64 requires temporal_snapshot manifest input")
            encoded = params["snapshot_base64"]
            if not isinstance(encoded, str) or len(encoded) > 4 * ((16 * 1024 * 1024 + 2) // 3):
                raise ValueError("manifest snapshot must be bounded base64 text")
            try:
                payload = base64.b64decode(encoded, validate=True)
            except (ValueError, UnicodeError):
                raise ValueError("invalid manifest snapshot base64") from None
            if base64.b64encode(payload).decode("ascii") != encoded:
                raise ValueError("manifest snapshot base64 must be canonical")
            return research_from_manifest(manifest, payload)
        if set(params) == {"manifest", "snapshots_base64"}:
            manifest = params["manifest"]
            if (
                not isinstance(manifest, dict)
                or not isinstance(manifest.get("input"), dict)
                or manifest["input"].get("kind") != "temporal_snapshot_group"
            ):
                raise ValueError("snapshots_base64 requires a snapshot group manifest")
            return research_from_manifest(
                manifest, _decode_base64_snapshot_group(params["snapshots_base64"])
            )
        raise ValueError("research_from_manifest requires manifest and one input")
    if method == "quality_policy":
        required = {"series", "csv", "policy"}
        if not required <= set(params) or set(params) - required - {"columns"}:
            raise ValueError("invalid quality policy params")
        text = params["csv"]
        if not isinstance(text, str) or len(text) > _MAX_CLI_INPUT_CHARS:
            raise ValueError("quality CSV must be a bounded string")
        series = ResourceRef.from_dict(params["series"])
        rows = load_temporal_csv(
            io.StringIO(text, newline=""), series, columns=params.get("columns")
        )
        return evaluate_temporal_quality_policy(rows, params["policy"])
    if method in {"select_temporal_backtest", "walk_forward_temporal_backtest"}:
        required = {
            "series",
            "csv",
            "decisions",
            "candidates",
            "test_size",
            "initial_cash",
            "currency",
            "instrument",
            "quantity",
            "fee",
        }
        optional = {"columns", "gap", "profile", "slippage"}
        if method == "walk_forward_temporal_backtest":
            required |= {"train_size", "holdout_size"}
            optional.add("step_size")
        if not required <= set(params) or set(params) - required - optional:
            raise ValueError("invalid temporal selection params")
        text, decisions = params["csv"], params["decisions"]
        if not isinstance(text, str) or len(text) > _MAX_CLI_INPUT_CHARS:
            raise ValueError("selection CSV must be a bounded string")
        if not isinstance(decisions, list) or not 2 <= len(decisions) <= 100:
            raise ValueError("selection decisions must contain 2 to 100 timestamps")
        series = ResourceRef.from_dict(params["series"])
        rows = load_temporal_csv(
            io.StringIO(text, newline=""), series, columns=params.get("columns")
        )
        operation = (
            select_temporal_backtest
            if method == "select_temporal_backtest"
            else walk_forward_temporal_backtest
        )
        return operation(
            rows,
            series,
            [_parse_instant(value) for value in decisions],
            **{
                key: value
                for key, value in params.items()
                if key not in {"series", "csv", "decisions", "columns"}
            },
        )
    if method != "research":
        raise ValueError("unknown method")
    required = {"series", "csv", "decisions", "test_size"}
    optional = {
        "gap",
        "validation_size",
        "validation_gap",
        "study_kind",
        "hypothesis",
        "unit",
        "columns",
        "normalize_mean",
        "causal_window",
        "quality_policy",
        "label_ends",
    }
    if not required <= set(params) or set(params) - required - optional:
        raise ValueError("invalid research params")
    if "quality_policy" in params and not isinstance(params["quality_policy"], dict):
        raise ValueError("quality_policy must be an object when supplied")
    if "causal_window" in params and type(params["causal_window"]) is not int:
        raise ValueError("causal_window must be an integer when supplied")
    text, raw_decisions = params["csv"], params["decisions"]
    if not isinstance(text, str) or len(text) > _MAX_CLI_INPUT_CHARS:
        raise ValueError("research CSV must be a bounded string")
    if not isinstance(raw_decisions, list) or not 2 <= len(raw_decisions) <= 100:
        raise ValueError("research decisions must be a list with 2 to 100 timestamps")
    if "label_ends" in params and (
        not isinstance(params["label_ends"], list)
        or len(params["label_ends"]) != len(raw_decisions)
    ):
        raise ValueError("research label_ends must contain one timestamp per decision")
    series = ResourceRef.from_dict(params["series"])
    rows = load_temporal_csv(io.StringIO(text, newline=""), series, columns=params.get("columns"))
    return research_run(
        rows,
        series,
        [_parse_instant(value) for value in raw_decisions],
        test_size=params["test_size"],
        gap=params.get("gap", 0),
        validation_size=params.get("validation_size", 0),
        validation_gap=params.get("validation_gap", 0),
        study_kind=params.get("study_kind", "exploratory"),
        hypothesis=params.get("hypothesis"),
        unit=params.get("unit"),
        normalize_mean=params.get("normalize_mean", False),
        causal_window=params.get("causal_window"),
        quality_policy=params.get("quality_policy"),
        label_ends=(
            [_parse_instant(value) for value in params["label_ends"]]
            if "label_ends" in params
            else None
        ),
    )


def _chart_render(params: dict[str, Any]) -> dict[str, Any]:
    """Draw caller-supplied values as a chart; returns PNG (base64), SVG text and a description.

    ``params``: ``kind`` (line, area, bar, histogram, scatter, heatmap) and ``data`` as in
    :func:`vietquant.viz.agent_charts.data_chart`; optional ``width``, ``height``, ``scale``
    (1 to 3), ``theme`` and ``title``.  Nothing is read from or written to disk.
    """
    required = {"kind", "data"}
    optional = {"width", "height", "scale", "theme", "title"}
    if not required <= set(params) or set(params) - required - optional:
        raise ValueError("invalid chart params")
    from vietquant.viz.agent_charts import check_png_budget, data_chart

    width, height = params.get("width", 800), params.get("height", 420)
    scale = params.get("scale", 2)
    title = params.get("title")
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string")
    drawn = data_chart(
        params["kind"],
        params["data"],
        width=width,
        height=height,
        theme=params.get("theme", "light"),
        title=title,
    )
    check_png_budget(width, height, scale)
    return {
        "png_base64": base64.b64encode(drawn.chart.png(scale=float(scale))).decode("ascii"),
        "svg": drawn.chart.svg,
        "alt": drawn.alt,
        "width": drawn.chart.width,
        "height": drawn.chart.height,
    }


_LAB_TOOL_MAX_BOOK_SECONDS = 600


_LAB_BACKTEST_KEYS = frozenset(
    {
        "title", "data", "strategy", "account", "costs", "slippage", "execution", "exits",
        "market", "instruments", "financing", "margin", "cash_flows", "initial_positions",
        "futures", "foreign", "universe", "benchmark", "analysis", "sweep",
    }
)  # fmt: skip


def _lab_backtest(params: dict[str, Any]) -> dict[str, Any]:
    """Run a lab backtest on synthetic data only; the tool never opens caller paths.

    Only the documented config keys are accepted (never ``study`` or ``macro``) and any
    file-bearing key anywhere in the config (``*_file``, such as ``universe.listings_file``,
    ``path``, ``csv``, ``sql``, a nested strategy's, ``execution.detail.bars``...) is refused;
    a ``universe`` is given inline."""
    from vietquant import lab

    data = params.get("data")
    if not isinstance(data, dict) or set(data) != {"synthetic"}:
        raise ValueError("lab_backtest accepts synthetic data only")
    extra = sorted(set(params) - _LAB_BACKTEST_KEYS)
    if extra:
        raise ValueError(f"lab_backtest does not accept the keys {extra}")
    try:
        clean = lab.guard_untrusted_config(params, lab.refuse_files)
        return lab.run_backtest_config(clean).summary
    except lab.LabConfigError as exc:
        raise ValueError(str(exc)) from None


def _lab_orderbook(params: dict[str, Any]) -> dict[str, Any]:
    """Simulate a bounded synthetic order book and return its microstructure metrics."""
    from vietquant import lab
    from vietquant.market.spec import book_spec

    spec = book_spec(params, max_duration_s=_LAB_TOOL_MAX_BOOK_SECONDS)
    payload = lab.book_payload(spec, lab.run_book(spec))
    return {
        "title": payload["title"],
        "metrics": payload["metrics"],
        "warnings": payload["warnings"],
    }
