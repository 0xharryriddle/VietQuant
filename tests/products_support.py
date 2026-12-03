"""Synthetic Research Cards shared by the products and feed tests."""

from __future__ import annotations

from dataclasses import replace

from vietquant.card import Metric, ResearchCard

LAB_CONFIG = {
    "data": {
        "synthetic": {
            "symbols": ["AAA", "BBB"],
            "periods": 120,
            "seed": 7,
            "start": "2025-01-01T00:00:00+00:00",
        }
    },
    "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
    "account": {"initial_cash": "100000"},
    "costs": {"commission_bps": "10", "sell_tax_bps": "10"},
}


def make_card(lang: str = "en", **overrides) -> ResearchCard:
    vi = lang == "vi"
    card = ResearchCard(
        kind="backtest",
        title="Chiến lược SMA trên dữ liệu tổng hợp" if vi else "SMA crossover on synthetic stocks",
        question=(
            "Giao cắt SMA 10/40 có vượt mua và giữ không?"
            if vi
            else "Does a 10/40 SMA crossover beat buy and hold?"
        ),
        claim=(
            "Giao cắt 10/40 cho lợi suất 12,5% và Sharpe 0,84 trong 250 phiên; mua và giữ cho 9,1%."
            if vi
            else "The 10/40 crossover returned 12.5% with a Sharpe ratio of 0.84 over 250 bars; "
            "buy and hold returned 9.1%."
        ),
        verdict="inconclusive",
        lang=lang,
        hypothesis=(
            "Sharpe của giao cắt cao hơn mua và giữ."
            if vi
            else "Crossover Sharpe exceeds buy and hold."
        ),
        metrics=(
            Metric(
                "ret",
                "Lợi suất" if vi else "Total return",
                0.125,
                "pct",
                2,
                "so với mua và giữ 9,10%" if vi else "vs buy and hold 9.10%",
                True,
            ),
            Metric("sharpe", "Sharpe", 0.84, "number", 2, "annualised", True),
            Metric("dd", "Sụt giảm tối đa" if vi else "Max drawdown", -0.0731, "pct", 2),
        ),  # fmt: skip
        evidence={
            "trials": {"n": 3, "budget": 20},
            "deflated_sharpe": 0.41,
            "pbo": None,
            "lookahead_audit": "pass",
            "lockbox": "not_used",
            "n_obs": 250,
            "findings": [
                {"id": "short", "severity": "low", "title": "Short sample", "fix": "use more bars"}
            ],
        },
        limits=("Dữ liệu tổng hợp.",) if vi else ("Synthetic data.", "Costs of 10 bps assumed."),
        provenance={
            "data": {
                "source": "synthetic",
                "fingerprint": "ab" * 32,
                "period": "2025-01-01/2025-12-31",
            },
            "seed": 7,
            "config_hash": "cd" * 32,
            "command": "vietquant lab backtest lab.json",
            "config": LAB_CONFIG,
        },
    )
    return replace(card, **overrides).sealed()


def series_artifacts() -> tuple[dict, ...]:
    days = [f"2025-03-{d:02d}" for d in range(3, 15)]
    return (
        {"kind": "series", "id": "equity", "name": "Strategy equity", "unit": "index",
         "role": "subject", "points": [[d, 100 + i * 1.5] for i, d in enumerate(days)]},
        {"kind": "series", "id": "bench", "name": "Buy and hold", "unit": "index",
         "role": "benchmark", "points": [[d, 100 + i * 0.9] for i, d in enumerate(days)]},
    )  # fmt: skip
