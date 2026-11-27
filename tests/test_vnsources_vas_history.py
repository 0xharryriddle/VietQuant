"""DN accounting regimes and codes, and the sourced 2025 KRX version of the HOSE rulebook."""

from __future__ import annotations

from datetime import date

import pytest

from vietquant.data.vas import DN_REGIMES, by_code, dn_regime, item
from vietquant.markets import get_rulebook
from vietquant.markets.vn_history import HISTORY_SOURCES


def test_dn_regime_each_side_of_circular_99() -> None:
    with pytest.raises(ValueError, match="no DN accounting regime"):
        dn_regime(date(2014, 12, 31))
    assert dn_regime(date(2015, 1, 1)) == "200/2014/TT-BTC"
    assert dn_regime(date(2025, 12, 31)) == "200/2014/TT-BTC"
    assert dn_regime(date(2026, 1, 1)) == "99/2025/TT-BTC"
    assert dn_regime(date(2026, 11, 27)) == "99/2025/TT-BTC"
    assert [d for d, _ in DN_REGIMES] == sorted(d for d, _ in DN_REGIMES)


@pytest.mark.parametrize(
    ("item_id", "code"),
    [
        ("BS_CURRENT_ASSETS", "100"),
        ("BS_CASH", "110"),
        ("BS_ST_INVESTMENTS", "120"),
        ("BS_ST_RECEIVABLES", "130"),
        ("BS_INVENTORIES", "140"),
        ("BS_NONCURRENT_ASSETS", "200"),
        ("BS_FIXED_ASSETS", "220"),
        ("BS_TOTAL_ASSETS", "270"),
        ("BS_LIABILITIES", "300"),
        ("BS_CURRENT_LIABILITIES", "310"),
        ("BS_NONCURRENT_LIABILITIES", "330"),
        ("BS_EQUITY", "400"),
        ("BS_TOTAL_RESOURCES", "440"),
        ("CF_OPERATING", "20"),
        ("CF_INVESTING", "30"),
        ("CF_FINANCING", "40"),
        ("CF_NET_CHANGE", "50"),
        ("CF_FX_EFFECT", "61"),
    ],
)
def test_dn_codes_read_in_the_circular_200_forms(item_id: str, code: str) -> None:
    assert item("DN", item_id).code == code
    if item_id.startswith("BS_"):  # codes of different statements collide (20, 30, ...)
        assert by_code("DN", code).id == item_id


def test_hose_krx_version_is_dated_and_sourced() -> None:
    book = get_rulebook("vn.hose")
    krx = book.versions[-1]
    assert krx.effective == date(2025, 5, 5)
    for key in ("hose_krx_notice", "sgdcvn_qd22", "vndirect_krx", "phs_krx_2025"):
        assert HISTORY_SOURCES[key] in krx.sources
    assert "KRX" in krx.summary and "MTL" in krx.summary
    # the market order is MP up to the day before and MTL from the go-live
    assert "MP" in book.at(date(2025, 5, 4)).rules.order_types
    assert "MTL" not in book.at(date(2025, 5, 4)).rules.order_types
    assert "MTL" in book.at(date(2025, 5, 5)).rules.order_types
