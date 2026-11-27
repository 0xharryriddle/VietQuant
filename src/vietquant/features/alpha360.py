"""Qlib's Alpha360: the last 60 bars of every price field and the volume, normalised by today.

The definition is ``qlib.contrib.data.loader.Alpha360DL.get_feature_config`` (Qlib main, read
2026-11).  For each of ``CLOSE OPEN HIGH LOW VWAP`` and ``i = 59 .. 1`` Qlib uses
``Ref($field, i) / $close`` and ``$field / $close`` for ``i = 0``; volume is
``Ref($volume, i) / ($volume + 1e-12)`` and ``$volume / ($volume + 1e-12)`` for ``i = 0``.  So
``CLOSE0`` is 1 and ``VOLUME0`` is ``v / (v + 1e-12)`` (1 for any nonzero volume).  Columns run
in Qlib's order: ``CLOSE59 .. CLOSE0, OPEN59 .. OPEN0, HIGH.., LOW.., VWAP.., VOLUME59 ..
VOLUME0`` (360 for ``window=60``).  The default handler's processors are
:func:`default_processors` (infer: ``ProcessInf, ZScoreNorm, Fillna``; learn: ``DropnaLabel,
CSZScoreNorm`` on the label).

The window is a parameter (``window=60`` is Qlib's).  Warm-up bars (fewer than ``window - 1``
earlier bars) have ``None`` for the missing history, as Qlib has NaN.  ``$vwap`` is the
``(high + low + close) / 3`` stand-in unless you pass ``vwap={symbol: {ts_ns: value}}``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.features.alpha158_expr import LABEL_EXPRESSION
from vietquant.features.expr import compile_label, evaluate_many
from vietquant.tables import Table

__all__ = [
    "alpha360",
    "alpha360_expressions",
    "alpha360_names",
    "default_processors",
]

_PRICE_FIELDS = ("close", "open", "high", "low", "vwap")


def _check(window: int) -> int:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be an integer >= 1")
    return window


def alpha360_expressions(window: int = 60) -> dict[str, str]:
    """``{name: expression}`` in Qlib's order (``Ref($close, 59)/$close`` ... ``$volume/...``)."""
    window = _check(window)
    out: dict[str, str] = {}
    for field in _PRICE_FIELDS:
        for i in range(window - 1, 0, -1):
            out[f"{field.upper()}{i}"] = f"Ref(${field}, {i})/$close"
        out[f"{field.upper()}0"] = f"${field}/$close"
    for i in range(window - 1, 0, -1):
        out[f"VOLUME{i}"] = f"Ref($volume, {i})/($volume+1e-12)"
    out["VOLUME0"] = "$volume/($volume+1e-12)"
    return out


def alpha360_names(window: int = 60) -> tuple[str, ...]:
    """Feature names in Qlib's order."""
    return tuple(alpha360_expressions(window))


def alpha360(
    data: Any,
    *,
    symbols: Sequence[str] | None = None,
    window: int = 60,
    vwap: Mapping[str, Mapping[int, Any]] | str = "typical",
    label: bool = False,
    engine: str = "auto",
) -> Table:
    """Alpha360 as a long panel ``symbol, ts, CLOSE59 ... VOLUME0[, LABEL0]``.

    ``label=True`` appends ``LABEL0 = Ref($close, -2) / Ref($close, -1) - 1``, a target that
    reads two bars ahead and must never be an input.
    """
    exprs: dict[str, Any] = dict(alpha360_expressions(window))
    if label:
        exprs["LABEL0"] = compile_label(LABEL_EXPRESSION)
    return evaluate_many(exprs, data, symbols, vwap=vwap, engine=engine)


def default_processors() -> tuple[Any, Any]:
    """Qlib's default Alpha360 handler processors as ``(infer, learn)`` pipelines.

    ``infer`` = ``ProcessInf, ZScoreNorm, Fillna``; ``learn`` = ``DropnaLabel`` and a
    cross-sectional z-score of ``LABEL0``.  Fit ``infer`` on the training window only.
    """
    from vietquant.features.processors import (
        CSZScoreNorm,
        DropnaLabel,
        Fillna,
        Pipeline,
        ProcessInf,
        ZScoreNorm,
    )

    infer = Pipeline([ProcessInf(), ZScoreNorm(), Fillna()])
    learn = Pipeline([DropnaLabel(["LABEL0"]), CSZScoreNorm(["LABEL0"])])
    return infer, learn
