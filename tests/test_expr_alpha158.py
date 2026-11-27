"""Alpha158 / Alpha360 as expressions: equality with ``alpha158.py``, Qlib goldens, definitions."""

from __future__ import annotations

import io
import json
import math
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.core.domain import to_ns
from vietquant.data.bars import MarketData, load_bars_csv
from vietquant.features.alpha158 import alpha158, alpha158_names
from vietquant.features.alpha158_expr import alpha158_expr, alpha158_expressions
from vietquant.features.alpha360 import alpha360, alpha360_expressions, alpha360_names
from vietquant.features.expr import compile_expr

FIXTURES = Path(__file__).parent / "fixtures" / "alpha158"


@pytest.fixture(scope="module")
def data() -> MarketData:
    return MarketData.from_bars(load_bars_csv(io.StringIO((FIXTURES / "ohlcv.csv").read_text())))


@pytest.fixture(scope="module")
def vwap() -> dict[str, dict[int, Decimal]]:
    out: dict[str, dict[int, Decimal]] = {}
    for line in (FIXTURES / "vwap.csv").read_text().splitlines()[1:]:
        symbol, stamp, value = line.split(",")
        out.setdefault(symbol, {})[to_ns(datetime.fromisoformat(stamp))] = Decimal(value)
    return out


def _assert_tables_equal(got, ref, tol: float) -> None:
    assert got.columns == ref.columns
    assert list(got["symbol"]) == list(ref["symbol"]) and list(got["ts"]) == list(ref["ts"])
    for c in ref.columns[2:]:
        for i, (a, b) in enumerate(zip(ref[c], got[c], strict=True)):
            if a is None or b is None:
                assert a is None and b is None, (c, i, a, b)
            elif math.isinf(a):
                assert a == b, (c, i)
            else:
                assert abs(a - b) <= tol * (1 + abs(a)), (c, i, a, b)


@pytest.mark.parametrize("engine", ["python", "numpy"])
@pytest.mark.parametrize("with_vwap", [True, False])
def test_alpha158_expressions_equal_alpha158(data, vwap, engine, with_vwap):
    if engine == "numpy":
        pytest.importorskip("numpy")
    v = vwap if with_vwap else None
    ref = alpha158(data, vwap=v, label=True)
    got = alpha158_expr(data, vwap=v if v is not None else "typical", label=True, engine=engine)
    _assert_tables_equal(got, ref, 1e-12)


def test_alpha158_custom_config_equals_alpha158(data, vwap):
    golden = json.loads((FIXTURES / "golden.json").read_text())
    config = golden["custom"]["config"]
    assert tuple(alpha158_expressions(config)) == alpha158_names(config)
    _assert_tables_equal(
        alpha158_expr(data, config=config, vwap=vwap, engine="python"),
        alpha158(data, config=config, vwap=vwap),
        1e-12,
    )


def test_alpha158_expressions_match_qlib_golden(data, vwap):
    """The expression engine against values produced by Qlib's own engine (float32)."""
    golden = json.loads((FIXTURES / "golden.json").read_text())
    block = golden["default"]
    table = alpha158_expr(data, vwap=vwap, label=True, engine="python")
    rows: dict[str, list[dict]] = {}
    for r in table.rows():
        rows.setdefault(r["symbol"], []).append(r)
    checked = 0
    for symbol, sample in block["symbols"].items():
        for i, values in zip(sample["rows"], sample["values"], strict=True):
            for name, expected in zip(block["names"], values, strict=True):
                got = rows[symbol][i][name]
                if expected is None:
                    assert got is None
                    continue
                expected = float(expected)
                if math.isinf(expected):
                    assert got == expected
                    continue
                loose = name.startswith("CORD")
                rtol, atol = (2e-3, 2e-5) if loose else (1e-4, 1e-6)
                assert abs(got - expected) <= atol + rtol * abs(expected), (symbol, i, name)
                checked += 1
    assert checked > 15_000


def test_alpha158_expressions_are_qlib_strings():
    exprs = alpha158_expressions()
    assert len(exprs) == 158
    assert exprs["RSV5"] == "($close-Min($low, 5))/(Max($high, 5)-Min($low, 5)+1e-12)"
    assert exprs["MIN20"] == "Min($low, 20)/$close"
    assert exprs["IMXD60"] == "(IdxMax($high, 60)-IdxMin($low, 60))/60"
    for text in exprs.values():
        compile_expr(text)  # every definition parses as a feature (no future reference)


# ------------------------------------------------------------------ Alpha360
def test_alpha360_layout_and_normalisation(data, vwap):
    names = alpha360_names()
    assert len(names) == 360 and names[0] == "CLOSE59" and names[59] == "CLOSE0"
    assert names[60] == "OPEN59" and names[-1] == "VOLUME0" and names[-60] == "VOLUME59"
    exprs = alpha360_expressions()
    assert exprs["CLOSE0"] == "$close/$close"
    assert exprs["OPEN3"] == "Ref($open, 3)/$close"
    assert exprs["VOLUME2"] == "Ref($volume, 2)/($volume+1e-12)"
    table = alpha360(data, vwap=vwap, label=True, engine="python")
    assert table.columns == ("symbol", "ts", *names, "LABEL0")

    # independent oracle: direct arithmetic on the raw columns
    for symbol in ("AAA", "CCC"):
        cols = {
            f: [float(x) for x in data.series(symbol, f)[1]]
            for f in ("open", "high", "low", "close", "volume")
        }
        cols["vwap"] = [float(vwap[symbol][t]) for t in data.series(symbol, "close")[0]]
        rows = [r for r in table.rows() if r["symbol"] == symbol]
        for t in (0, 5, 59, 60, 100):
            row = rows[t]
            for f, col in cols.items():
                for lag in (0, 1, 7, 59):
                    name = f"{f.upper()}{lag}"
                    if t - lag < 0:
                        assert row[name] is None
                    elif f == "volume":
                        assert row[name] == pytest.approx(
                            col[t - lag] / (col[t] + 1e-12), rel=1e-13
                        )
                    else:
                        assert row[name] == pytest.approx(
                            col[t - lag] / cols["close"][t], rel=1e-13
                        )
            assert row["CLOSE0"] == 1.0


def test_alpha360_window_and_validation(data):
    small = alpha360(data, window=5, engine="python")
    assert small.columns[2] == "CLOSE4" and len(small.columns) == 2 + 30
    with pytest.raises(ValueError, match="window"):
        alpha360_names(0)


def test_alpha360_is_causal(data):
    full = alpha360(data, engine="python", window=10)
    cut = data.timeline[50]
    part = alpha360(data.between(data.timeline[0], cut), engine="python", window=10)
    assert list(part.rows()) == [r for r in full.rows() if to_ns(r["ts"]) <= cut]


def test_alpha360_definition_matches_installed_qlib():
    loader = pytest.importorskip("qlib.contrib.data.loader")
    fields, names = loader.Alpha360DL.get_feature_config()
    ours = alpha360_expressions()
    assert list(ours) == list(names)
    for field, name in zip(fields, names, strict=True):
        assert compile_expr(field).hash() == compile_expr(ours[name]).hash(), name


def test_alpha158_definition_matches_installed_qlib():
    loader = pytest.importorskip("qlib.contrib.data.loader")
    fields, names = loader.Alpha158DL.get_feature_config()
    ours = alpha158_expressions()
    assert list(ours) == list(names)
    for field, name in zip(fields, names, strict=True):
        assert compile_expr(field).hash() == compile_expr(ours[name]).hash(), name


def test_alpha360_matches_qlib_golden(data, vwap):
    """Alpha360 against values produced by Qlib 0.9.7's own engine (float32), same inputs as 158."""
    golden = json.loads((FIXTURES.parent / "alpha360" / "golden.json").read_text())
    assert golden["names"][:-1] == list(alpha360_names())
    for engine in ("python", "numpy"):
        if engine == "numpy":
            pytest.importorskip("numpy")
        table = alpha360(data, vwap=vwap, label=True, engine=engine)
        rows: dict[str, list[dict]] = {}
        for r in table.rows():
            rows.setdefault(r["symbol"], []).append(r)
        checked = 0
        for symbol, sample in golden["symbols"].items():
            for i, values in zip(sample["rows"], sample["values"], strict=True):
                for name, expected in zip(golden["names"], values, strict=True):
                    got = rows[symbol][i][name]
                    where = f"{engine} {symbol}[{i}].{name}"
                    if expected is None:
                        assert got is None, where
                        continue
                    expected = float(expected)
                    if math.isinf(expected):
                        assert got == expected, where
                        continue
                    assert got is not None, where
                    assert abs(got - expected) <= 1e-6 + 1e-4 * abs(expected), (
                        f"{where}: ours {got!r} vs qlib {expected!r}"
                    )
                    checked += 1
        assert checked > 15_000
