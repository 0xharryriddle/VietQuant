"""Lab keys of the order boards, hedging and venue faults: valid shapes, errors naming the key."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant import lab
from vietquant.backtest.boards import BlockFill, Boards, NegotiatedBoard, OddLotBoard, PloBoard

D = Decimal
SYMBOLS = ["AAA"]


def config(**spec):
    return lab.backtest_config(spec, SYMBOLS)


def test_defaults_change_nothing() -> None:
    cfg = config()
    assert cfg.boards is None and cfg.oms == "netting"
    assert cfg.reject_prob == 0.0 and cfg.reject_seed == 0


def test_keys_build_the_boards() -> None:
    cfg = config(
        account={"oms": "hedging"},
        execution={
            "reject_prob": 0.25,
            "reject_seed": 9,
            "plo": {"participation": "0.5"},
            "negotiated": {
                "min_quantity": {"vn.hose": 30000},
                "discount_bps": "40",
                "cap_adv": "0.02",
                "tick": 1,
            },
            "odd_lot": {"discount_bps": 25, "participation": "0.01"},
        },
    )
    assert cfg.oms == "hedging" and cfg.reject_prob == 0.25 and cfg.reject_seed == 9
    assert cfg.boards == Boards(
        PloBoard(D("0.5")),
        NegotiatedBoard(BlockFill(D(40), D("0.02")), {"vn.hose": D(30000)}, D(1)),
        OddLotBoard(D(25), D("0.01")),
    )


def test_true_turns_a_board_on_with_defaults_and_false_leaves_it_off() -> None:
    cfg = config(execution={"plo": True, "negotiated": True, "odd_lot": False})
    assert cfg.boards == Boards(PloBoard(), NegotiatedBoard(), None)
    assert config(execution={"plo": False}).boards is None


@pytest.mark.parametrize(
    ("spec", "key"),
    [
        ({"account": {"oms": "mirror"}}, "account.oms"),
        ({"execution": {"reject_prob": 1.5}}, "execution.reject_prob"),
        ({"execution": {"reject_prob": "x"}}, "execution.reject_prob"),
        ({"execution": {"reject_seed": -1}}, "execution.reject_seed"),
        ({"execution": {"plo": {"participation": "2"}}}, "execution.plo.participation"),
        ({"execution": {"plo": {"fraction": "1"}}}, "execution.plo"),
        ({"execution": {"plo": 3}}, "execution.plo"),
        (
            {"execution": {"negotiated": {"discount_bps": "10000"}}},
            "execution.negotiated.discount_bps",
        ),
        ({"execution": {"negotiated": {"cap_adv": "0"}}}, "execution.negotiated.cap_adv"),
        ({"execution": {"negotiated": {"min_quantity": 5}}}, "execution.negotiated.min_quantity"),
        (
            {"execution": {"negotiated": {"min_quantity": {"vn.hose": "0"}}}},
            "execution.negotiated.min_quantity.vn.hose",
        ),
        ({"execution": {"negotiated": {"tick": "0"}}}, "execution.negotiated.tick"),
        ({"execution": {"odd_lot": {"participation": "1.5"}}}, "execution.odd_lot.participation"),
        ({"execution": {"odd_lot": {"discount_bps": "-1"}}}, "execution.odd_lot.discount_bps"),
    ],
)
def test_invalid_values_name_the_key(spec: dict, key: str) -> None:
    with pytest.raises(lab.LabConfigError, match=key.replace(".", r"\.")):
        config(**spec)
