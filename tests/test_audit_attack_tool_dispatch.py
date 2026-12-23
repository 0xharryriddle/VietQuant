"""Security audit L1: the local ``lab_backtest`` tool never opens caller files or SQL."""

from __future__ import annotations

from pathlib import Path

import pytest

from vietquant.localtool.dispatch import invoke_local_tool

BASE = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
}
LEAK = "SELECT error(content) FROM read_text('/etc/hosts')"


def run(**extra):
    return invoke_local_tool({"method": "lab_backtest", "params": {**BASE, **extra}})


def test_l1_plain_config_runs():
    assert run()["performance"]["periods"] > 0


@pytest.mark.parametrize(
    "extra",
    [
        {"execution": {"detail": {"bars": {"sql": {"query": LEAK}}}}},
        {"execution": {"detail": {"bars": {"csv": "/etc/hosts"}}}},
        {"corporate_actions": {"path": "/etc/hosts"}},
        {"statuses": {"path": "/etc/hosts"}},
        {"universe": {"listings_file": "/etc/hosts"}},
        {"universe": {"listings": [], "memberships_file": "/etc/hosts"}},
        {"study": {"name": "x", "path": "/tmp/vq-l1-study.db"}},
        {"macro": {"store": "/etc/hosts"}},
        {"strategy": {"name": "ml", "params": {"model_file": "/etc/hosts"}}},
        {"analysis": {"risk_free": {"store": "/etc/hosts"}}},
        {"sweep": {"param": "execution.detail.bars.csv", "values": ["/etc/hosts"]}},
        {"unknown_key": 1},
    ],
)
def test_l1_file_bearing_keys_are_refused(extra):
    with pytest.raises(ValueError):
        run(**extra)
    assert not Path("/tmp/vq-l1-study.db").exists()
