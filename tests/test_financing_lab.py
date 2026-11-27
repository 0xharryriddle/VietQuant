"""Lab JSON for the account-realism options and the public strategy-spec helpers."""

from __future__ import annotations

import copy
from datetime import date
from decimal import Decimal as D

import pytest

from vietquant import lab
from vietquant.backtest.account import ForeignAccount
from vietquant.backtest.financing import CashSettlement, Financing, FundingSchedule
from vietquant.backtest.margin import MarginPolicy

SPEC = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 5}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "account": {"initial_cash": "1000000"},
}
SYMBOLS = ("AAA", "BBB")


def config(**blocks: object):
    return lab.backtest_config({**SPEC, **blocks}, SYMBOLS)


def test_blocks_parse_into_engine_objects() -> None:
    cfg = config(
        financing={
            "margin_apr": "0.12",
            "cash_apr": {"2026-01-01": "0.01", "2026-06-01": "0.02"},
            "day_count": 360,
            "borrow": {"AAA": "0.03"},
            "default_borrow": "0.01",
            "locate": {"AAA": {"2026-01-01": "500"}},
            "funding": {
                "BBB": {"rate": "0.0001", "interval_hours": 4, "rates": {"3600000000000": "0.0005"}}
            },
            "cash_settlement": {"days": 2, "advance_fee_apr": "0.15"},
        },
        margin={"initial": "0.5", "maintenance": "0.3", "order": "pro_rata", "buffer": "0.2"},
        cash_flows={"2026-02-01": "100000", "2026-03-01": "-5000"},
        initial_positions={"AAA": {"quantity": "100", "cost": "50"}},
        futures={"symbols": ["BBB"], "investor_type": "individual", "roll": []},
        foreign={"rooms": {"AAA": 1000}},
        statuses={
            "spells": [
                {"symbol": "AAA", "start": "2026-02-01", "end": "2026-02-10", "status": "SUS"}
            ]
        },
        corporate_actions={"actions": [], "rights_policy": "sell"},
    )
    assert isinstance(cfg.financing, Financing) and cfg.financing.day_count == 360
    assert cfg.financing.borrow_rate("AAA", date(2026, 1, 1)) == D("0.03")
    assert cfg.financing.cash_apr.at(date(2026, 7, 1)) == D("0.02")
    assert cfg.financing.shortable("AAA", date(2026, 1, 2)) == D(500)
    schedule = cfg.financing.funding["BBB"]
    assert isinstance(schedule, FundingSchedule) and schedule.interval_hours == 4
    assert cfg.cash_settlement == CashSettlement(2, D("0.15"))
    assert cfg.margin == MarginPolicy(
        initial=D("0.5"), maintenance=D("0.3"), buffer=D("0.2"), order="pro_rata"
    )
    assert cfg.cash_flows == {date(2026, 2, 1): D(100000), date(2026, 3, 1): D(-5000)}
    assert cfg.initial_positions == {"AAA": (D(100), D(50))}
    assert cfg.futures is not None and cfg.futures.symbols == frozenset({"BBB"})
    assert isinstance(cfg.foreign, ForeignAccount)
    assert cfg.statuses is not None and cfg.statuses.symbols == ("AAA",)
    assert cfg.rights_policy == "sell"


def test_cash_settlement_true_and_alone_do_not_create_financing() -> None:
    cfg = config(financing={"cash_settlement": True})
    assert cfg.financing is None and cfg.cash_settlement == CashSettlement()
    assert config(financing={"cash_settlement": False}).cash_settlement is None


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"financing": {"margin_apr": "-1"}}, "margin_apr"),
        ({"financing": {"day_count": 364}}, "day_count"),
        ({"financing": {"borrow": {"ZZZ": "0.1"}}}, "not in the data"),
        ({"financing": {"cash_settlement": "yes"}}, "cash_settlement"),
        ({"financing": {"bogus": 1}}, "unknown keys"),
        ({"margin": {"initial": "0.2", "maintenance": "0.3"}}, "maintenance"),
        ({"margin": {"order": "random"}}, "order"),
        ({"cash_flows": {"01/02/2026": "1"}}, "ISO date"),
        ({"initial_positions": {"AAA": {"quantity": "1"}}}, "missing"),
        ({"initial_positions": {"ZZZ": {"quantity": "1", "cost": "1"}}}, "not in the data"),
        ({"futures": {"investor_type": "whale"}}, "investor_type"),
        ({"futures": {"roll": [{"day": "2026-01-01"}]}}, "missing"),
        ({"foreign": {"rooms": {"AAA": -1}}}, "foreign.rooms"),
        ({"statuses": {}}, "exactly one"),
        (
            {"statuses": {"spells": [{"symbol": "AAA", "start": "2026-01-01", "status": "nope"}]}},
            "status",
        ),
        ({"corporate_actions": {"actions": [], "rights_policy": "keep"}}, "rights_policy"),
    ],
)
def test_malformed_blocks_raise_lab_errors(block: dict, message: str) -> None:
    with pytest.raises(lab.LabConfigError, match=message):
        config(**block)


def test_a_run_with_cash_flows_reports_time_weighted_performance() -> None:
    plain = lab.run_backtest_config(SPEC)
    deposited = lab.run_backtest_config(
        {**copy.deepcopy(SPEC), "cash_flows": {"2019-03-02": "5000000"}}
    )
    assert deposited.result.flows and sum(deposited.result.flows) == D(5_000_000)
    equity = deposited.result.equity
    assert equity[-1] - plain.result.equity[-1] > D(4_000_000)  # the money is in the account...
    ratio = lambda run: run.summary["performance"]["total_return"]  # noqa: E731
    # ...but it is not performance: the deposit run's return stays in the plain run's range
    assert abs(ratio(deposited) - ratio(plain)) < 0.5
    curve = lab._equity_curve(deposited.result)  # noqa: SLF001
    assert curve[0] == float(equity[0]) and curve != [float(v) for v in equity]


def test_public_strategy_helpers_keep_their_private_aliases() -> None:
    name, params = lab.strategy_spec({"name": "sma_crossover", "params": {"fast": 3}})
    assert name == "sma_crossover" and params == {"fast": 3}
    assert lab.resolve_file_params({"x_file": "a.csv"}, None) == {"x_file": "a.csv"}
    assert lab._strategy_spec is lab.strategy_spec  # noqa: SLF001
    assert lab._resolve_file_params is lab.resolve_file_params  # noqa: SLF001
