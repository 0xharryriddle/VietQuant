"""Loaders for the Hyperliquid fixtures in ``tests/fixtures/hyperliquid`` (captured 2026-12-08).

* ``ws_market_btc_*.jsonl``: raw public websocket messages of BTC (``l2Book``, ``l2``, ``trades``,
  ``bbo``, ``activeAssetCtx`` and acknowledgements) with the local receive time ``recv_ns``;
* ``ws_user_*.jsonl``: ``orderUpdates`` and ``userFills`` of a public market-maker account, its
  address replaced by a placeholder;
* ``info_*.json``: public ``info`` responses, trimmed;
* ``signing_vectors.json``: reference outputs of the official SDK and eth-account.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent / "fixtures" / "hyperliquid"
CAPTURE_DATE = "2026-12-08"
# a published, valueless test key (hyperliquid-python-sdk tests/signing_test.py)
SDK_KEY = "0x0123456789012345678901234567890123456789012345678901234567890123"


def lines(name: str) -> list[tuple[int, dict[str, Any]]]:
    """``(recv_ns, message)`` rows of a ``.jsonl`` capture."""
    rows = []
    for text in (FIXTURES / name).read_text().splitlines():
        row = json.loads(text)
        rows.append((row["recv_ns"], row["message"]))
    return rows


def market() -> list[tuple[int, dict[str, Any]]]:
    return lines(f"ws_market_btc_{CAPTURE_DATE}.jsonl")


def user() -> list[tuple[int, dict[str, Any]]]:
    return lines(f"ws_user_{CAPTURE_DATE}.jsonl")


def info() -> dict[str, Any]:
    return json.loads((FIXTURES / f"info_{CAPTURE_DATE}.json").read_text())


def vectors() -> dict[str, Any]:
    return json.loads((FIXTURES / "signing_vectors.json").read_text())
