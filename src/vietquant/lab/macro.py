"""Macro data in a lab run: the ``macro`` block, risk-free series and report-currency conversion."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

from vietquant import analytics as va
from vietquant.backtest.engine import BacktestResult
from vietquant.core.domain import from_ns, to_ms
from vietquant.core.spec import LabConfigError, _number, _object, _text
from vietquant.lab.summary import _equity_curve

# --------------------------------------------------------------------------- macro data

_RISK_FREE_UNITS = ("percent_pa", "fraction_pa")
_QUOTE = re.compile(r"([A-Z]{3}) per ([A-Z]{3})")


def _risk_free_spec(value: object) -> float | dict[str, str]:
    """``analysis.risk_free``: an annual rate (fraction) or ``{"series", "store", "unit"}``."""
    if not isinstance(value, dict):
        return _number(value, "analysis.risk_free", -1.0, 1.0)
    value = _object(value, "analysis.risk_free", required={"series", "store"}, optional={"unit"})
    unit = value.get("unit", "percent_pa")
    if unit not in _RISK_FREE_UNITS:
        raise LabConfigError(f"analysis.risk_free.unit must be one of {list(_RISK_FREE_UNITS)}")
    return {
        "series": _required_text(value["series"], "analysis.risk_free.series"),
        "store": _required_text(value["store"], "analysis.risk_free.store"),
        "unit": unit,
    }


def _report_currency_spec(value: object) -> dict[str, str] | None:
    """``analysis.report_currency``: ``{"currency", "series", "quote", "store"}``."""
    if value is None:
        return None
    value = _object(
        value,
        "analysis.report_currency",
        required={"currency", "series", "quote", "store"},
        optional=set(),
    )
    currency = _text(value["currency"], "analysis.report_currency.currency")
    quote = _text(value["quote"], "analysis.report_currency.quote")
    match = _QUOTE.fullmatch(quote)
    if match is None:
        raise LabConfigError(
            "analysis.report_currency.quote must look like 'VND per USD' (units of the first "
            "currency per one unit of the second)"
        )
    if currency not in match.groups():
        raise LabConfigError(
            f"analysis.report_currency.currency {currency!r} must be one of the quote's "
            f"currencies {list(match.groups())}"
        )
    return {
        "currency": currency,
        "series": _required_text(value["series"], "analysis.report_currency.series"),
        "quote": quote,
        "store": _required_text(value["store"], "analysis.report_currency.store"),
    }


def _required_text(value: object, name: str) -> str:
    text = _text(value, name)
    if not text:
        raise LabConfigError(f"{name} must not be empty")
    return text


def _macro_config(value: object) -> dict[str, Any] | None:
    """Parse the ``macro`` block: ``{"store", "series": [{"name", "series", "transform",
    "strict"}], "strict"}`` (``None`` when absent)."""
    if value is None:
        return None
    from vietquant.macro.panel import TRANSFORMS

    value = _object(value, "macro", required={"store", "series"}, optional={"strict"})
    strict = value.get("strict", False)
    if not isinstance(strict, bool):
        raise LabConfigError("macro.strict must be a boolean")
    items = value["series"]
    if not isinstance(items, list) or not 1 <= len(items) <= 64:
        raise LabConfigError("macro.series must be a list of 1-64 series")
    specs: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        where = f"macro.series[{i}]"
        item = _object(item, where, required={"name", "series"}, optional={"transform", "strict"})
        name = _required_text(item["name"], f"{where}.name")
        if any(s["name"] == name for s in specs):
            raise LabConfigError(f"{where}.name {name!r} is duplicated")
        transform = item.get("transform", "level")
        if transform not in TRANSFORMS:
            raise LabConfigError(f"{where}.transform must be one of {list(TRANSFORMS)}")
        spec_strict = item.get("strict", strict)
        if not isinstance(spec_strict, bool):
            raise LabConfigError(f"{where}.strict must be a boolean")
        specs.append(
            {
                "name": name,
                "series": _required_text(item["series"], f"{where}.series"),
                "transform": transform,
                "strict": spec_strict,
            }
        )
    return {
        "store": _required_text(value["store"], "macro.store"),
        "series": specs,
        "strict": strict,
    }


def _open_macro_store(location: str, name: str, base_dir: Path | None) -> Any:
    """Open an existing macro store file (relative paths resolve against ``base_dir``)."""
    import sqlite3

    from vietquant.macro.model import MacroError
    from vietquant.macro.store import MacroStore

    path = Path(location).expanduser()
    if base_dir is not None and not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise LabConfigError(f"{name}: no macro store file at {path} (see 'vietquant macro fetch')")
    try:
        return MacroStore.open_readonly(path)
    except (MacroError, sqlite3.Error) as exc:
        raise LabConfigError(f"{name}: {exc}") from None


def _open_macro_feed(spec: object, base_dir: Path | None, stack: ExitStack) -> Any:
    """A :class:`~vietquant.macro.backtest.MacroFeed` over the ``macro`` block; the store closes
    when ``stack`` does."""
    from vietquant.macro.backtest import MacroFeed
    from vietquant.macro.model import MacroError

    parsed = _macro_config(spec)
    assert parsed is not None
    store = stack.enter_context(_open_macro_store(parsed["store"], "macro.store", base_dir))
    try:
        return MacroFeed(store, parsed["series"], strict=parsed["strict"])
    except MacroError as exc:
        raise LabConfigError(f"macro: {exc}") from None


def _attach_macro_coverage(summary: dict[str, Any], coverage: Mapping[str, Any] | None) -> None:
    """``summary["macro_coverage"]`` plus a warning when estimated rows served any lookup."""
    assert coverage is not None
    lookups = sum(c["lookups"] for c in coverage.values())
    estimated = sum(c["estimated"] for c in coverage.values())
    summary["macro_coverage"] = {
        "series": dict(coverage),
        "lookups": lookups,
        "missing": sum(c["missing"] for c in coverage.values()),
        "estimated": estimated,
    }
    if estimated:
        names = [n for n, c in coverage.items() if c["estimated"]]
        summary["warnings"].append(
            f"macro: {estimated} of {lookups} lookups used estimated rows ({', '.join(names)}); "
            "their publication dates are assumed from a lag, not stated by the source. "
            "Set macro.strict to ignore them."
        )


def _macro_values(
    location: str, name: str, series: str, instants: Sequence[datetime], base_dir: Path | None
) -> tuple[list[float | None], int]:
    """Point-in-time values of ``series`` at ``instants`` and how many used estimated rows."""
    from vietquant.macro.backtest import aligned_floats
    from vietquant.macro.model import MacroError

    with _open_macro_store(location, f"{name}.store", base_dir) as store:
        try:
            found = aligned_floats(store, series, instants)
        except MacroError as exc:
            raise LabConfigError(f"{name}: {exc}") from None
    return [v for v, _ in found], sum(1 for _, pit in found if pit == "estimated")


def _risk_free_rates(
    analysis: Mapping[str, Any], timestamps: Sequence[int], base_dir: Path | None
) -> tuple[float | list[float], dict[str, Any] | None]:
    """The risk-free input of :func:`summarize`: the configured annual rate, or one simple
    return per period from the series value visible at that period's start (``rate / periods
    per year``, the convention of the constant rate).  Periods with no visible value count as
    0 and are warned about."""
    spec = analysis["risk_free"]
    if not isinstance(spec, dict):
        return spec, None
    ppy = analysis["periods_per_year"]
    starts = [from_ns(t) for t in timestamps[:-1]]
    values, estimated = _macro_values(
        spec["store"], "analysis.risk_free", spec["series"], starts, base_dir
    )
    scale = 0.01 if spec["unit"] == "percent_pa" else 1.0
    annual = [0.0 if v is None else v * scale for v in values]
    missing = sum(1 for v in values if v is None)
    info: dict[str, Any] = {
        "series": spec["series"],
        "unit": spec["unit"],
        "periods": len(values),
        "missing": missing,
        "estimated": estimated,
        "mean_annual_rate": math.fsum(annual) / len(annual) if annual else None,
        "warnings": [],
    }
    if missing:
        info["warnings"].append(
            f"analysis.risk_free: no {spec['series']} value was public at the start of {missing} "
            f"of {len(values)} periods; those periods use a rate of 0."
        )
    if estimated:
        info["warnings"].append(
            f"analysis.risk_free: {estimated} of {len(values)} periods used estimated rows "
            f"(assumed publication lag) of {spec['series']}."
        )
    return [rate / ppy for rate in annual], info


def _report_currency(
    spec: Mapping[str, str],
    result: BacktestResult,
    base_currency: str,
    base_dir: Path | None,
    analysis: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Equity and returns in the report currency: equity times the conversion factor of the FX
    rate visible at each bar (``value / rate`` when the report currency is the quote's second
    currency, ``value * rate`` when it is the first).  Presentation only: fills, fees and
    every other number of the run stay in the base currency.  Returns ``(summary block,
    payload block)``."""
    numerator, denominator = _QUOTE.fullmatch(spec["quote"]).groups()  # type: ignore[union-attr]
    currency = spec["currency"]
    other = numerator if currency == denominator else denominator
    if other != base_currency:
        raise LabConfigError(
            f"analysis.report_currency: quote {spec['quote']!r} and currency {currency!r} do not "
            f"convert the account currency {base_currency!r}"
        )
    stamps = list(result.timestamps)
    rates, estimated = _macro_values(
        spec["store"],
        "analysis.report_currency",
        spec["series"],
        [from_ns(t) for t in stamps],
        base_dir,
    )
    if any(r is not None and not r > 0 for r in rates):
        raise LabConfigError(f"analysis.report_currency: {spec['series']} has a non-positive rate")
    divide = currency == denominator
    factors = [None if r is None else (1.0 / r if divide else r) for r in rates]
    base_equity = _equity_curve(result)
    equity = [None if f is None else e * f for e, f in zip(base_equity, factors, strict=True)]
    first = next((i for i, e in enumerate(equity) if e is not None), None)
    warnings: list[str] = []
    block: dict[str, Any] = {
        "currency": currency,
        "quote": spec["quote"],
        "series": spec["series"],
        "base_currency": base_currency,
        "note": "presentation only: fills, fees and equity of the run stay in the base currency",
        "estimated_rates": estimated,
        "equity": equity,
        "returns": [],
        "performance": None,
        "total_return_base": None,
        "total_return": None,
        "fx_contribution": None,
        "fx_effect": None,
        "warnings": warnings,
    }
    if first is None:
        warnings.append(
            f"analysis.report_currency: no {spec['series']} value was public during the run; "
            f"no {currency} curve."
        )
        return block, {**block, "t": [to_ms(t) for t in stamps]}
    last = first
    while last + 1 < len(equity) and equity[last + 1] is not None:
        last += 1
    if first > 0 or last < len(equity) - 1:
        warnings.append(
            f"analysis.report_currency: {spec['series']} covers bars {first}..{last} of "
            f"{len(equity)}; the {currency} statistics use that window."
        )
    window = [e for e in equity[first : last + 1] if e is not None]
    returns = va.simple_returns(window)
    perf = va.performance_summary(
        stamps[first : last + 1], window, periods_per_year=analysis["periods_per_year"]
    )
    base_return = base_equity[last] / base_equity[first] - 1.0
    report_return = window[-1] / window[0] - 1.0
    block.update(
        returns=returns,
        performance={
            k: perf.get(k) for k in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown")
        },
        total_return_base=base_return,
        total_return=report_return,
        fx_contribution=report_return - base_return,
        fx_effect=(1.0 + report_return) / (1.0 + base_return) - 1.0,
        window=[first, last],
    )
    if estimated:
        warnings.append(
            f"analysis.report_currency: {estimated} bars used estimated rows (assumed "
            f"publication lag) of {spec['series']}."
        )
    return block, {**block, "t": [to_ms(t) for t in stamps]}
