"""Synthetic Research Cards shared by the registry, badge and site tests."""

from __future__ import annotations

from typing import Any

from vietquant.card import Cost, Metric, ResearchCard


def make_card(**over: Any) -> ResearchCard:
    """A sealed, strategy-testing card that earns ``verified``; override any field.  Its claim
    writes the Sharpe metric as displayed, so the claim check finds it consistent."""
    seed = over.pop("seed", 7)
    sharpe = float(f"0.{seed}2")
    fields: dict[str, Any] = {
        "kind": "backtest",
        "title": "Moving-average crossover on synthetic bars",
        "question": "Does a 20/100 moving-average crossover beat buy and hold?",
        "hypothesis": "The crossover has a positive Sharpe ratio after costs.",
        "claim": f"Sharpe 0.{seed}2 over 1,260 bars; the benchmark was 0.31.",
        "verdict": "inconclusive",
        "lang": "en",
        "metrics": (
            Metric("sharpe", "Sharpe", sharpe, "number", headline=True, context="vs 0.31"),
        ),
        "evidence": {
            "trials": {"n": 12, "budget": 50},
            "deflated_sharpe": 0.41,
            "pbo": 0.3,
            "lookahead_audit": "pass",
            "lockbox": "not_used",
            "findings": [],
            "n_obs": 1260,
        },
        "limits": ("Synthetic data; costs are illustrative.",),
        "provenance": {
            "data": {"source": "synthetic", "fingerprint": "ab" * 8, "period": "2020/2024"},
            "seed": seed,
            "config_hash": "cd" * 8,
            "command": f"vietquant recipes run ma-crossover --seed {seed}",
        },
        "cost": Cost(wall_s=0.5, trials=12),
        "tags": ("synthetic",),
    }
    fields.update(over)
    return ResearchCard(**fields).sealed()
