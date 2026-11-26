"""Alpha158 against golden values produced by Qlib's own expression engine.

``tests/fixtures/alpha158/golden.json`` is written by ``tools/gen_alpha158_golden.py`` (run in an
environment with ``pyqlib``); these tests need only the fixtures, not Qlib.

Tolerance.  Qlib stores and computes elementwise in float32 (24-bit mantissa, relative rounding
2**-24 ~ 6e-8); the golden values are float32 and ours are float64 on the same float32 inputs.
Every column must satisfy ``|ours - qlib| <= atol + rtol * |qlib|`` with ``rtol = 1e-4`` and
``atol = 1e-6``; measured maxima are ~1e-7 relative for all but the correlation families.
``CORD`` correlates ``close / Ref(close, 1)`` (about 1 +- 0.02, a float32 grid of 6e-8) with a
log volume ratio, so float32 quantisation of the ratio is amplified by ``1 / std`` (a few
1e-6 .. 1e-5 absolute); it gets ``atol = 2e-5`` and ``rtol = 2e-3``.  (Rounding the ratio and the
log to float32 reproduces Qlib's ``CORD5`` to 5e-8, confirming the cause.)
"""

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
from vietquant.features.alpha158 import DEFAULT_CONFIG, LABEL_NAME, alpha158, alpha158_names

FIXTURES = Path(__file__).parent / "fixtures" / "alpha158"
RTOL, ATOL = 1e-4, 1e-6
LOOSE = {"CORD": (2e-3, 2e-5)}  # family prefix -> (rtol, atol)


@pytest.fixture(scope="module")
def data() -> MarketData:
    text = (FIXTURES / "ohlcv.csv").read_text()
    return MarketData.from_bars(load_bars_csv(io.StringIO(text)))


@pytest.fixture(scope="module")
def vwap() -> dict[str, dict[int, Decimal]]:
    out: dict[str, dict[int, Decimal]] = {}
    for line in (FIXTURES / "vwap.csv").read_text().splitlines()[1:]:
        symbol, stamp, value = line.split(",")
        out.setdefault(symbol, {})[to_ns(datetime.fromisoformat(stamp))] = Decimal(value)
    return out


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads((FIXTURES / "golden.json").read_text())


def _by_symbol(table) -> dict[str, list[dict[str, object]]]:
    out: dict[str, list[dict[str, object]]] = {}
    for row in table.rows():
        out.setdefault(str(row["symbol"]), []).append(row)
    return out


def _family(name: str) -> str:
    return name.rstrip("0123456789")


def _compare(table, block: dict) -> int:
    rows, checked = _by_symbol(table), 0
    names = block["names"]
    for symbol, sample in block["symbols"].items():
        for i, values in zip(sample["rows"], sample["values"], strict=True):
            for name, expected in zip(names, values, strict=True):
                got = rows[symbol][i][name]
                where = f"{symbol}[{i}].{name}"
                if expected is None:
                    assert got is None, where
                    continue
                expected = float(expected)  # "inf" / "-inf" strings parse
                assert got is not None, where
                if math.isinf(expected):
                    assert got == expected, where
                    continue
                rtol, atol = LOOSE.get(_family(name), (RTOL, ATOL))
                assert abs(got - expected) <= atol + rtol * abs(expected), (
                    f"{where}: ours {got!r} vs qlib {expected!r}"
                )
                checked += 1
    return checked


def test_default_matches_qlib(data, vwap, golden):
    table = alpha158(data, vwap=vwap, label=True)
    assert table.columns == ("symbol", "ts", *golden["default"]["names"])
    assert _compare(table, golden["default"]) > 15_000


def test_custom_config_matches_qlib(data, vwap, golden):
    table = alpha158(data, vwap=vwap, config=golden["custom"]["config"])
    assert table.columns[2:] == tuple(golden["custom"]["names"])
    assert _compare(table, golden["custom"]) > 8_000


def test_names_follow_qlib_order(golden):
    names = alpha158_names()
    assert len(names) == len(set(names)) == 158
    assert names == tuple(golden["default"]["names"][:-1])  # last golden column is LABEL0
    assert names[:9] == (
        "KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2",
    )  # fmt: skip
    assert names[9:13] == ("OPEN0", "HIGH0", "LOW0", "VWAP0")
    assert names[13:18] == ("ROC5", "ROC10", "ROC20", "ROC30", "ROC60")
    assert names[-5:] == ("VSUMD5", "VSUMD10", "VSUMD20", "VSUMD30", "VSUMD60")
    assert alpha158_names(DEFAULT_CONFIG) == names
    assert golden["default"]["names"][-1] == LABEL_NAME


def test_warmup_is_none_where_qlib_is_nan(data, vwap):
    first = next(_by_symbol(alpha158(data, vwap=vwap))["AAA"].__iter__())
    assert first["ROC5"] is None and first["STD5"] is None and first["BETA5"] is None
    assert first["MA5"] == pytest.approx(1.0)  # min_periods=1: window of one bar
    assert first["CNTP5"] == 0.0  # close > NaN is False


def test_causal_prefix(data, vwap):
    full = _by_symbol(alpha158(data, vwap=vwap))
    cut = data.timeline[80]
    part = _by_symbol(alpha158(data.between(data.timeline[0], cut), vwap=vwap))
    for symbol, rows in part.items():
        assert len(rows) == 81
        assert rows == full[symbol][:81]


def test_label_uses_future_closes(data, vwap):
    rows = _by_symbol(alpha158(data, vwap=vwap, label=True))["AAA"]
    closes = [float(x) for x in data.series("AAA", "close")[1]]
    assert rows[3][LABEL_NAME] == pytest.approx(closes[5] / closes[4] - 1)
    assert rows[-1][LABEL_NAME] is None and rows[-2][LABEL_NAME] is None


def test_symbols_subset_and_unknown(data, vwap):
    table = alpha158(data, symbols=["CCC"], vwap=vwap)
    assert set(table["symbol"]) == {"CCC"}
    with pytest.raises(ValueError, match="unknown symbols"):
        alpha158(data, symbols=["ZZZ"])


@pytest.mark.parametrize(
    "config",
    [
        {"nope": {}},
        {"rolling": {"include": ["XYZ"]}},
        {"rolling": {"windows": [0]}},
        {"price": {"feature": ["bid"]}},
        {"volume": {"windows": [-1]}},
    ],
)
def test_bad_config_rejected(config):
    with pytest.raises(ValueError):
        alpha158_names(config)


def test_vwap_approximation_is_typical_price(data):
    """Without ``vwap=`` the ``$vwap`` field is the typical price (high + low + close) / 3."""
    table = alpha158(data, config={"price": {"windows": [0], "feature": ["VWAP"]}})
    rows = _by_symbol(table)["BBB"]
    for i in (0, 10, 90):
        ts = data.series("BBB", "close")[0][i]
        bar = data.bar("BBB", ts)
        want = float((bar.high + bar.low + bar.close) / 3 / bar.close)
        assert rows[i]["VWAP0"] == pytest.approx(want, rel=1e-12)
