"""Alpha158 written as expressions: the same 158 features as :mod:`vietquant.features.alpha158`.

The strings are those of ``qlib.contrib.data.loader.Alpha158DL.get_feature_config`` (Qlib main,
checked 2026-11), so ``evaluate_many(alpha158_expressions(), data)`` reproduces
:func:`~vietquant.features.alpha158.alpha158` to ``1e-12`` (``tests/test_expr_alpha158.py``) and
the expressions can be edited, hashed, cached or mined like any other.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.features.alpha158 import DEFAULT_CONFIG
from vietquant.features.expr import DEFAULT_FIELDS, compile_label, evaluate_many
from vietquant.tables import Table

__all__ = ["LABEL_EXPRESSION", "alpha158_expr", "alpha158_expressions"]

LABEL_EXPRESSION = "Ref($close, -2) / Ref($close, -1) - 1"
_DEFAULT_WINDOWS = (5, 10, 20, 30, 60)
_KBAR = {
    "KMID": "($close-$open)/$open",
    "KLEN": "($high-$low)/$open",
    "KMID2": "($close-$open)/($high-$low+1e-12)",
    "KUP": "($high-Greater($open, $close))/$open",
    "KUP2": "($high-Greater($open, $close))/($high-$low+1e-12)",
    "KLOW": "(Less($open, $close)-$low)/$open",
    "KLOW2": "(Less($open, $close)-$low)/($high-$low+1e-12)",
    "KSFT": "(2*$close-$high-$low)/$open",
    "KSFT2": "(2*$close-$high-$low)/($high-$low+1e-12)",
}
# name -> template over the window ``{d}``; Qlib's order.
_ROLLING: dict[str, str] = {
    "ROC": "Ref($close, {d})/$close",
    "MA": "Mean($close, {d})/$close",
    "STD": "Std($close, {d})/$close",
    "BETA": "Slope($close, {d})/$close",
    "RSQR": "Rsquare($close, {d})",
    "RESI": "Resi($close, {d})/$close",
    "MAX": "Max($high, {d})/$close",
    "LOW": "Min($low, {d})/$close",
    "QTLU": "Quantile($close, {d}, 0.8)/$close",
    "QTLD": "Quantile($close, {d}, 0.2)/$close",
    "RANK": "Rank($close, {d})",
    "RSV": "($close-Min($low, {d}))/(Max($high, {d})-Min($low, {d})+1e-12)",
    "IMAX": "IdxMax($high, {d})/{d}",
    "IMIN": "IdxMin($low, {d})/{d}",
    "IMXD": "(IdxMax($high, {d})-IdxMin($low, {d}))/{d}",
    "CORR": "Corr($close, Log($volume+1), {d})",
    "CORD": "Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), {d})",
    "CNTP": "Mean($close>Ref($close, 1), {d})",
    "CNTN": "Mean($close<Ref($close, 1), {d})",
    "CNTD": "Mean($close>Ref($close, 1), {d})-Mean($close<Ref($close, 1), {d})",
    "SUMP": (
        "Sum(Greater($close-Ref($close, 1), 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)"
    ),
    "SUMN": (
        "Sum(Greater(Ref($close, 1)-$close, 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)"
    ),
    "SUMD": (
        "(Sum(Greater($close-Ref($close, 1), 0), {d})-Sum(Greater(Ref($close, 1)-$close, 0), {d}))"
        "/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)"
    ),
    "VMA": "Mean($volume, {d})/($volume+1e-12)",
    "VSTD": "Std($volume, {d})/($volume+1e-12)",
    "WVMA": (
        "Std(Abs($close/Ref($close, 1)-1)*$volume, {d})"
        "/(Mean(Abs($close/Ref($close, 1)-1)*$volume, {d})+1e-12)"
    ),
    "VSUMP": (
        "Sum(Greater($volume-Ref($volume, 1), 0), {d})"
        "/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)"
    ),
    "VSUMN": (
        "Sum(Greater(Ref($volume, 1)-$volume, 0), {d})"
        "/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)"
    ),
    "VSUMD": (
        "(Sum(Greater($volume-Ref($volume, 1), 0), {d})"
        "-Sum(Greater(Ref($volume, 1)-$volume, 0), {d}))"
        "/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)"
    ),
}
_PREFIX = {"LOW": "MIN"}


def _windows(value: Any, where: str, floor: int) -> tuple[int, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence | range):
        raise ValueError(f"{where}: windows must be a sequence of integers")
    out = tuple(value)
    if not out or any(isinstance(d, bool) or not isinstance(d, int) or d < floor for d in out):
        raise ValueError(f"{where}: windows must be integers >= {floor}")
    return out


def alpha158_expressions(config: Mapping[str, Any] | None = None) -> dict[str, str]:
    """``{feature name: expression}`` in Qlib's order; ``config`` as in ``Alpha158DL``
    (``None``: the default 158 features)."""
    cfg = DEFAULT_CONFIG if config is None else config
    unknown = sorted(set(cfg) - {"kbar", "price", "volume", "rolling"})
    if unknown:
        raise ValueError(f"unknown alpha158 config section(s): {', '.join(unknown)}")
    out: dict[str, str] = {}
    if "kbar" in cfg:
        out.update(_KBAR)
    if "price" in cfg:
        windows = _windows(cfg["price"].get("windows", range(5)), "price", 0)
        for field in cfg["price"].get("feature", ["OPEN", "HIGH", "LOW", "CLOSE", "VWAP"]):
            low = field.lower()
            if low not in DEFAULT_FIELDS or low == "volume":
                raise ValueError(f"price: unknown field {field!r}")
            for d in windows:
                out[low.upper() + str(d)] = f"Ref(${low}, {d})/$close" if d else f"${low}/$close"
    if "volume" in cfg:
        for d in _windows(cfg["volume"].get("windows", range(5)), "volume", 0):
            out["VOLUME" + str(d)] = (
                f"Ref($volume, {d})/($volume+1e-12)" if d else "$volume/($volume+1e-12)"
            )
    if "rolling" in cfg:
        spec = cfg["rolling"]
        windows = _windows(spec.get("windows", _DEFAULT_WINDOWS), "rolling", 1)
        include, exclude = spec.get("include"), spec.get("exclude", [])
        bad = sorted((set(include or ()) | set(exclude)) - set(_ROLLING))
        if bad:
            raise ValueError(
                f"rolling: unknown operator(s) {', '.join(bad)}; use {tuple(_ROLLING)}"
            )
        for op, template in _ROLLING.items():
            if op not in exclude and (include is None or op in include):
                for d in windows:
                    out[_PREFIX.get(op, op) + str(d)] = template.format(d=d)
    if len({*out}) != len(out):  # pragma: no cover - dict keys are unique by construction
        raise ValueError("alpha158 config yields duplicate feature names")
    return out


def alpha158_expr(
    data: Any,
    *,
    symbols: Sequence[str] | None = None,
    config: Mapping[str, Any] | None = None,
    vwap: Mapping[str, Mapping[int, Any]] | str = "typical",
    label: bool = False,
    engine: str = "auto",
) -> Table:
    """Alpha158 through the expression engine: ``symbol, ts, <158 features>[, LABEL0]``.

    ``vwap`` is Qlib's ``$vwap`` field as ``{symbol: {ts_ns: value}}``; the default ``"typical"``
    is the same ``(high + low + close) / 3`` stand-in as :func:`alpha158.alpha158`.
    """
    exprs: dict[str, Any] = dict(alpha158_expressions(config))
    if label:
        exprs["LABEL0"] = compile_label(LABEL_EXPRESSION)
    return evaluate_many(exprs, data, symbols, vwap=vwap, engine=engine)
