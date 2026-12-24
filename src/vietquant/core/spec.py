"""Strict config parsing shared by every layer: bounded numbers, decimals, timestamps,
text, plugin lookups and instruments, all raising :class:`LabConfigError`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from vietquant import plugins
from vietquant.core.domain import AssetClass, Instrument


class LabConfigError(ValueError):
    """A lab configuration is malformed or outside supported bounds."""


# --------------------------------------------------------------------------- config parsing


def _object(value: object, name: str, *, required: set[str], optional: set[str]) -> dict:
    if not isinstance(value, dict):
        raise LabConfigError(f"{name} must be an object")
    keys = set(value)
    if not required <= keys:
        raise LabConfigError(f"{name} is missing {sorted(required - keys)}")
    if keys - required - optional:
        raise LabConfigError(f"{name} has unknown keys {sorted(keys - required - optional)}")
    return value


def _decimal(value: object, name: str, *, minimum: Decimal | None = Decimal(0)) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise LabConfigError(f"{name} must be a decimal string or integer")
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise LabConfigError(f"{name} must be a decimal string or integer") from None
    if not result.is_finite() or (minimum is not None and result < minimum):
        raise LabConfigError(f"{name} must be finite and at least {minimum}")
    return result


def _int(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise LabConfigError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise LabConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise LabConfigError(f"{name} must be in [{low}, {high}]")
    return result


def _timestamp(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise LabConfigError(f"{name} must be an ISO-8601 string")
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise LabConfigError(f"{name} must be an ISO-8601 string") from None
    if moment.tzinfo is None:
        raise LabConfigError(f"{name} must include a UTC offset")
    return moment.astimezone(UTC)


# The longest path Linux accepts (``PATH_MAX``); names and labels are far shorter.
MAX_PATH_CHARS = 4_096


def _text(value: object, name: str, default: str = "", *, limit: int = 200) -> str:
    if value is None:
        return default
    if not isinstance(value, str) or len(value) > limit:
        raise LabConfigError(f"{name} must be a string of at most {limit} characters")
    return value


def _plugin(registry: plugins.Registry[Any], name: str, field: str) -> Any:
    """Resolve a plugin, surfacing registry errors as config errors on ``field``."""
    try:
        return registry.get(name)
    except plugins.PluginError as exc:
        raise LabConfigError(f"{field}: {exc}") from None


def _enabled(registry: plugins.Registry[Any], name: str, field: str) -> None:
    """Refuse a built-in that is switched off; the config parser implements those itself."""
    try:
        registry.require_enabled(name)
    except plugins.PluginError as exc:
        raise LabConfigError(f"{field}: {exc}") from None


def _params(spec: Mapping[str, Any], name: str) -> dict[str, Any]:
    params = spec.get("params", {})
    if not isinstance(params, dict):
        raise LabConfigError(f"{name}.params must be an object")
    return params


def _call_plugin(kind: str, name: str, factory: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a plugin factory; its own validation errors become config errors."""
    try:
        return factory(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"invalid {kind} {name!r}: {exc}") from None


def _instrument(spec: object, symbol: str | None = None) -> Instrument:
    spec = _object(
        spec,
        "instrument",
        required=set() if symbol else {"symbol"},
        optional={"symbol", "asset_class", "currency", "tick_size", "lot_size", "multiplier"},
    )
    try:
        asset_class = AssetClass(spec.get("asset_class", "equity"))
    except ValueError:
        raise LabConfigError("instrument.asset_class is not supported") from None
    return Instrument(
        symbol=_text(spec.get("symbol", symbol), "instrument.symbol"),
        asset_class=asset_class,
        currency=_text(spec.get("currency"), "instrument.currency", "USD"),
        tick_size=_decimal(spec.get("tick_size", "0.01"), "instrument.tick_size"),
        lot_size=_decimal(spec.get("lot_size", "1"), "instrument.lot_size"),
        multiplier=_decimal(spec.get("multiplier", "1"), "instrument.multiplier"),
    )


def resolve_file_params(params: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    """Resolve relative ``*_file`` strategy parameters against the config file's directory."""
    if base_dir is None:
        return params
    resolved = dict(params)
    for key, value in params.items():
        if key.endswith("_file") and isinstance(value, str) and not Path(value).is_absolute():
            resolved[key] = str(base_dir / value)
    return resolved
