"""Security audit (mainnet gate): a testnet broker never signs for a real-money host."""

from __future__ import annotations

import pytest

from vietquant.adapters.binance import BinanceTestnetBroker


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": "https://api.binance.com"},
        {"base_url": "https://testnet.binance.vision@api.binance.com"},
        {"base_url": "http://testnet.binance.vision"},
        {"ws_api_url": "wss://ws-api.binance.com:443/ws-api/v3"},
        {"base_url": "https://testnet.binance.vision.evil.example"},
    ],
)
def test_binance_testnet_broker_refuses_a_real_money_host(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="only talks to"):
        BinanceTestnetBroker(**kwargs)


def test_binance_testnet_broker_default_hosts_are_accepted() -> None:
    broker = BinanceTestnetBroker(base_url="https://testnet.binance.vision/")
    assert broker._base == "https://testnet.binance.vision"
