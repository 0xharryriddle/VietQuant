"""Lab JSON keys for fill models, slippage models and intrabar detail."""

from __future__ import annotations

import copy

import pytest

from vietquant import lab

SPEC = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 5}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "account": {"initial_cash": "1000000"},
}


def spec(**changes):
    out = copy.deepcopy(SPEC)
    for key, value in changes.items():
        if key == "slippage":
            out["slippage"] = value
        else:
            out.setdefault("execution", {})[key] = value
    return out


@pytest.mark.parametrize(
    "slippage",
    [
        {"model": "fixed_spread", "spread": "0.02"},
        {"model": "volume_share", "volume_limit": "0.05", "price_impact": "0.2"},
        {"model": "almgren_chriss", "eta": "0.1", "gamma": "0.2", "shares_out": "1000000"},
        {"model": "transient", "kappa": "0.1", "resilience": "1"},
    ],
)
def test_new_slippage_models_run_and_cost_more_than_none(slippage):
    base = lab.run_backtest_config(spec()).result
    slipped = lab.run_backtest_config(spec(slippage=slippage)).result
    assert slipped.fills != base.fills


def test_execution_fill_slip_types_and_participation_keys_are_accepted():
    s = spec(
        fill={"policy": "queue", "queue_ratio": "0.5", "profile": "path"},
        type_participation={"market": "0.1", "limit": "0.2"},
        slip_types=["market"],
        auction_bps="5",
    )
    assert lab.run_backtest_config(s)


@pytest.mark.parametrize(
    "bad",
    [
        {"fill": {"policy": "nope"}},
        {"fill": {"polcy": "touch"}},
        {"type_participation": {"market": "2"}},
        {"slip_types": ["limit"]},
        {"auction_bps": "-1"},
    ],
)
def test_bad_execution_values_raise_lab_errors(bad):
    with pytest.raises(lab.LabConfigError):
        lab.run_backtest_config(spec(**bad))


def test_detail_equal_to_the_main_bars_gives_the_same_result():
    plain = lab.run_backtest_config(SPEC)
    same = lab.run_backtest_config({**copy.deepcopy(SPEC), "detail": {"bars": SPEC["data"]}})
    assert same.result.fills == plain.result.fills
    assert same.result.equity == plain.result.equity
