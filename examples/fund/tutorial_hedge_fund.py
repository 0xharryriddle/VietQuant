"""Spec builder for tutorial 30 (docs/tutorials/30-global-hedge-fund.md).

A simulated global multi-strategy fund on the seeded synthetic global universe of
``vietquant.fund.data``: four pods (time-series momentum, FX/commodity carry, trend following and
crypto risk parity), a platform with a drawdown ladder, and three investors under annual
crystallisation, a fund-level gate and pass-through expenses.  Nothing here is real data or a
trading result.
"""

from __future__ import annotations

import copy
from typing import Any

SEED = 17
START = "2021-01-04"
PERIODS = 1000
SYMBOLS = ["ES", "NQ", "ZN", "ZB", "CL", "GC", "6E", "6J", "6B", "6A", "BTCUSDT", "ETHUSDT"]
POD_CAPITAL = 25_000_000


def fund_spec(
    *, method: str = "series", ladder: Any = "millennium", seed: int = SEED
) -> dict[str, Any]:
    """The tutorial's fund spec (a fresh dict each call, safe to edit)."""
    costs = {"commission_bps": "0.5"}
    return copy.deepcopy(
        {
            "title": "Tutorial global multi-strategy fund (simulation)",
            "seed": seed,
            "universe": {
                "synthetic_global": {"start": START, "periods": PERIODS, "symbols": SYMBOLS}
            },
            "pods": [
                {
                    "name": "tsmom_futures",
                    "strategy": {
                        "name": "tsmom",
                        "params": {
                            "lookback": 126,
                            "vol_target": 0.10,
                            "max_leverage": 4,
                            "rebalance_every": 21,
                        },
                    },
                    "symbols": ["ES", "NQ", "ZN", "ZB", "CL", "GC", "6E"],
                    "capital": POD_CAPITAL,
                    "costs": costs,
                },
                {
                    "name": "carry_fx_futures",
                    "strategy": {
                        "name": "carry",
                        "params": {
                            "carry": "universe",
                            "mode": "rank",
                            "gross": 1.5,
                            "rebalance_every": 21,
                        },
                    },
                    "symbols": ["6E", "6J", "6B", "6A", "CL", "ZN", "GC"],
                    "capital": POD_CAPITAL,
                    "costs": costs,
                },
                {
                    "name": "trend_following",
                    "strategy": {
                        "name": "trend_following",
                        "params": {
                            "lookbacks": [21, 63, 126],
                            "vol_target": 0.10,
                            "max_leverage": 4,
                        },
                    },
                    "symbols": ["ES", "NQ", "ZN", "ZB", "CL", "GC"],
                    "capital": POD_CAPITAL,
                    "costs": costs,
                },
                {
                    "name": "crypto_risk_parity",
                    "strategy": {
                        "name": "risk_parity_vol_target",
                        "params": {
                            "window": 63,
                            "method": "inverse_vol",
                            "target_vol": 0.15,
                            "max_leverage": 2,
                            "periods_per_year": 365,
                            "rebalance_every": 7,
                        },
                    },
                    "symbols": ["BTCUSDT", "ETHUSDT"],
                    "capital": POD_CAPITAL,
                    "costs": {"commission_bps": "4"},
                },
            ],
            "platform": {
                "allocation": {
                    "kind": "inverse_vol",
                    "window": 60,
                    "min_obs": 20,
                    "max_weight": 0.4,
                },
                "ladder": ladder,
                "vol_target": {"target": 0.10, "window": 60, "min_obs": 20, "max_leverage": 3},
                "costs": {"payout_rate": 0.15, "payout_period": 252, "pass_through_bps": 100},
            },
            "fund": {
                "terms": {
                    "management_rate": "0.02",
                    "performance_rate": "0.20",
                    "high_water_mark": True,
                    "crystallisation": "annual",
                    "day_count": "ACT/365",
                },
                "method": method,
                "initial_price": 100,
                "dealing": "quarterly",
                "fund_gate": "0.15",
                "notice_days": 45,
                "expenses": {"administration": 40000, "audit_and_legal": 25000},
                "investors": [
                    {
                        "name": "Alpha Pension",
                        "orders": [
                            {"date": "2021-06-30", "kind": "subscribe", "amount": 10_000_000}
                        ],
                    },
                    {
                        "name": "Beta Endowment",
                        "orders": [
                            {"date": "2021-09-30", "kind": "subscribe", "amount": 5_000_000},
                            {"date": "2022-12-30", "kind": "redeem", "fraction": 0.8},
                        ],
                    },
                    {
                        "name": "Gamma Family Office",
                        "orders": [
                            {"date": "2022-03-31", "kind": "subscribe", "amount": 7_500_000}
                        ],
                    },
                ],
            },
            "risk": {
                "level": 0.99,
                "method": "historical",
                "window": 250,
                "participation": 0.2,
                "limits": [
                    {"name": "gross leverage", "kind": "gross", "bound": 12},
                    {"name": "net leverage", "kind": "net", "bound": 4},
                    {"name": "99% one-day VaR", "kind": "var", "bound": 0.08},
                    {"name": "fund drawdown", "kind": "drawdown", "bound": 0.2},
                ],
            },
            "analysis": {"benchmark": "ES", "risk_free": 0.03},
        }
    )
