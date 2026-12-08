"""Pure-Python Keccak-256, secp256k1 ECDSA and EIP-712 against reference implementations.

Every expected value comes from ``tests/fixtures/hyperliquid/signing_vectors.json``, produced by
``generate_signing_vectors.py`` with pycryptodome (Keccak) and eth-account (ECDSA, addresses,
EIP-712); the versions are recorded in the file.  No test here imports those packages.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.adapters import eth_sign

VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "hyperliquid" / "signing_vectors.json").read_text()
)


def test_vectors_record_their_reference_versions() -> None:
    assert VECTORS["versions"]["eth-account"]
    assert VECTORS["versions"]["pycryptodome"]
    assert VECTORS["generated"] >= "2026-12-08"


def test_keccak256_known_values() -> None:
    # the Keccak team's published empty-string and "abc" digests (original padding)
    assert eth_sign.keccak256(b"").hex() == (
        "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    )
    assert eth_sign.keccak256(b"abc").hex() == (
        "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"
    )


@pytest.mark.parametrize("vector", VECTORS["keccak"], ids=lambda v: f"{len(v['data']) // 2}B")
def test_keccak256_matches_reference_across_block_boundaries(vector: dict) -> None:
    assert "0x" + eth_sign.keccak256(bytes.fromhex(vector["data"])).hex() == vector["digest"]


@pytest.mark.parametrize("vector", VECTORS["ecdsa"], ids=lambda v: v["hash"][:10])
def test_ecdsa_signature_and_address_equal_eth_account(vector: dict) -> None:
    digest = bytes.fromhex(vector["hash"][2:])
    r, s, v = eth_sign.sign_hash(vector["key"], digest)
    assert (hex(r), hex(s), v) == (vector["r"], vector["s"], vector["v"])
    assert s <= eth_sign.SECP256K1_N // 2  # canonical low-s
    assert eth_sign.address_of(vector["key"]) == vector["address"]
    assert eth_sign.recover_address(digest, r, s, v) == vector["address"]


def test_recovery_rejects_a_changed_message() -> None:
    vector = VECTORS["ecdsa"][0]
    digest = bytes.fromhex(vector["hash"][2:])
    r, s, v = eth_sign.sign_hash(vector["key"], digest)
    other = bytes([digest[0] ^ 1]) + digest[1:]
    assert eth_sign.recover_address(other, r, s, v) != vector["address"]


@pytest.mark.parametrize("vector", VECTORS["typed_data"], ids=lambda v: v["name"])
def test_eip712_digest_and_signature_equal_eth_account(vector: dict) -> None:
    message = vector["full_message"]
    assert "0x" + eth_sign.typed_data_hash(message).hex() == vector["digest"]
    r, s, v = eth_sign.sign_typed_data(vector["key"], message)
    assert (hex(r), hex(s), v) == (vector["r"], vector["s"], vector["v"])


def test_eip712_spec_example_digest() -> None:
    """The ``Mail`` example of EIP-712 itself: 0xbe609aee... is the digest the EIP publishes."""
    mail = next(v for v in VECTORS["typed_data"] if v["name"] == "eip712-mail")
    assert eth_sign.typed_data_hash(mail["full_message"]).hex() == (
        "be609aee343fb3c4b28e1df9e632fca64fcfaede20f02e86244efddf30957bd2"
    )


def test_encode_type_orders_referenced_structs_alphabetically() -> None:
    types = {
        "Mail": [{"name": "to", "type": "Person"}, {"name": "from", "type": "Person"}],
        "Person": [{"name": "wallet", "type": "address"}],
    }
    assert (
        eth_sign.encode_type("Mail", types) == "Mail(Person to,Person from)Person(address wallet)"
    )


def test_checksum_address_of_the_eip55_examples() -> None:
    # EIP-55 test vectors
    for text in (
        "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
        "0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359",
        "0xdbF03B407c01E7cD3CBea99509d93f8DDDC8C6FB",
        "0xD1220A0cf47c7B9Be7A2E6BA89F429762e7b9aDb",
    ):
        assert eth_sign.to_checksum_address(text.lower()) == text


@pytest.mark.parametrize(
    "key", ["", "0x12", "0x" + "00" * 32, "0x" + "ff" * 32, 0, -1, 1 << 256, b"short", None]
)
def test_private_key_validation(key: object) -> None:
    with pytest.raises(eth_sign.SignatureError):
        eth_sign.private_key_bytes(key)  # type: ignore[arg-type]


def test_a_signature_is_deterministic_and_needs_a_32_byte_hash() -> None:
    key = VECTORS["sdk_key"]
    assert eth_sign.sign_hash(key, b"\x01" * 32) == eth_sign.sign_hash(key, b"\x01" * 32)
    with pytest.raises(eth_sign.SignatureError):
        eth_sign.sign_hash(key, b"\x01" * 31)


@pytest.mark.parametrize(
    "message_change",
    [
        {"flag": 1},  # a bool field given an int
        {"pair": [1]},  # fixed array of 2 given 1 item
        {"delta": 40000},  # int16 overflow
        {"word": "0x00"},  # bytes32 given 1 byte
    ],
)
def test_typed_data_refuses_values_that_do_not_fit_their_type(message_change: dict) -> None:
    kitchen = next(v for v in VECTORS["typed_data"] if v["name"] == "kitchen-sink")
    full = json.loads(json.dumps(kitchen["full_message"]))
    full["message"].update(message_change)
    with pytest.raises(eth_sign.SignatureError):
        eth_sign.typed_data_hash(full)
