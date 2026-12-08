"""Regenerate ``signing_vectors.json`` from the reference implementations (not run by pytest).

Usage, from the repository root (the pinned versions are recorded in the output)::

    uv run --no-project --with hyperliquid-python-sdk==0.24.1 --with pycryptodome==3.24.1 \
        python tests/fixtures/hyperliquid/generate_signing_vectors.py \
        > tests/fixtures/hyperliquid/signing_vectors.json

Sources of truth, none of them VietQuant code:

* Keccak-256: ``Crypto.Hash.keccak`` (pycryptodome) and ``eth_utils.keccak``, which must agree.
* secp256k1 ECDSA, addresses and EIP-712: ``eth_account`` (``Account.unsafe_sign_hash``,
  ``encode_typed_data``) as installed with the SDK.
* Hyperliquid L1 action signing and the msgpack action bytes: the official Python SDK,
  ``hyperliquid/utils/signing.py`` (``order_request_to_order_wire``, ``action_hash``,
  ``sign_l1_action``) at the version recorded below.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import sys
from datetime import date

import msgpack
from Crypto.Hash import keccak as pycrypto_keccak
from eth_account import Account
from eth_account.messages import _hash_eip191_message, encode_typed_data
from eth_utils import keccak, to_hex
from hyperliquid.utils.signing import (
    action_hash,
    float_to_wire,
    order_request_to_order_wire,
    order_wires_to_order_action,
    sign_l1_action,
)
from hyperliquid.utils.types import Cloid

N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SDK_KEY = "0x0123456789012345678901234567890123456789012345678901234567890123"
SECOND_KEY = "0x" + hashlib.sha256(b"vietquant-hyperliquid-vector-key").hexdigest()
VAULT = "0x1719884eb866cb12b2287399b15f7db5e7d775ea"


def keccak_vectors() -> list[dict]:
    inputs = [b"", b"abc", b"The quick brown fox jumps over the lazy dog"]
    inputs += [bytes(range(256))[:n] for n in (1, 55, 56, 135, 136, 137, 200, 255)]
    inputs += [bytes((i * 7 + 3) % 256 for i in range(n)) for n in (271, 272, 273, 1000)]
    out = []
    for data in inputs:
        reference = pycrypto_keccak.new(digest_bits=256, data=data).hexdigest()
        assert reference == keccak(data).hex()
        out.append({"data": data.hex(), "digest": "0x" + reference})
    return out


def ecdsa_vectors() -> list[dict]:
    cases: list[tuple[str, bytes]] = []
    for index in range(24):
        key = "0x" + hashlib.sha256(f"key-{index}".encode()).hexdigest()
        cases.append((key, hashlib.sha256(f"message-{index}".encode()).digest()))
    edges = [
        ("0x" + (1).to_bytes(32, "big").hex(), b"\x00" * 32),
        ("0x" + (N - 1).to_bytes(32, "big").hex(), b"\xff" * 32),
        (SDK_KEY, N.to_bytes(32, "big")),
        (SDK_KEY, (N + 1).to_bytes(32, "big")),
        (SDK_KEY, (N - 1).to_bytes(32, "big")),
        (SECOND_KEY, bytes.fromhex("00" * 31 + "01")),
    ]
    cases += edges
    out = []
    for key, digest in cases:
        signed = Account.unsafe_sign_hash(digest, key)
        out.append(
            {
                "key": key,
                "hash": "0x" + digest.hex(),
                "r": hex(signed.r),
                "s": hex(signed.s),
                "v": signed.v,
                "address": Account.from_key(key).address,
            }
        )
    return out


MAIL_TYPES = {
    "EIP712Domain": [
        {"name": "name", "type": "string"},
        {"name": "version", "type": "string"},
        {"name": "chainId", "type": "uint256"},
        {"name": "verifyingContract", "type": "address"},
    ],
    "Person": [{"name": "name", "type": "string"}, {"name": "wallet", "type": "address"}],
    "Mail": [
        {"name": "from", "type": "Person"},
        {"name": "to", "type": "Person"},
        {"name": "contents", "type": "string"},
    ],
}
KITCHEN_TYPES = {
    "EIP712Domain": [
        {"name": "name", "type": "string"},
        {"name": "version", "type": "string"},
        {"name": "chainId", "type": "uint256"},
    ],
    "Leg": [{"name": "id", "type": "uint8"}, {"name": "tag", "type": "bytes4"}],
    "Kitchen": [
        {"name": "flag", "type": "bool"},
        {"name": "delta", "type": "int16"},
        {"name": "big", "type": "uint256"},
        {"name": "blob", "type": "bytes"},
        {"name": "word", "type": "bytes32"},
        {"name": "owner", "type": "address"},
        {"name": "names", "type": "string[]"},
        {"name": "pair", "type": "uint8[2]"},
        {"name": "legs", "type": "Leg[]"},
        {"name": "first", "type": "Leg"},
    ],
}


def typed_data_vectors() -> list[dict]:
    messages = {
        "eip712-mail": {
            "domain": {
                "name": "Ether Mail",
                "version": "1",
                "chainId": 1,
                "verifyingContract": "0xCcCCccccCCCCcCCCCCCcCcCccCcCCCcCcccccccC",
            },
            "types": MAIL_TYPES,
            "primaryType": "Mail",
            "message": {
                "from": {"name": "Cow", "wallet": "0xCD2a3d9F938E13CD947Ec05AbC7FE734Df8DD826"},
                "to": {"name": "Bob", "wallet": "0xbBbBBBBbbBBBbbbBbbBbbbbBBbBbbbbBbBbbBBbB"},
                "contents": "Hello, Bob!",
            },
        },
        "kitchen-sink": {
            "domain": {"name": "VietQuant", "version": "2", "chainId": 31337},
            "types": KITCHEN_TYPES,
            "primaryType": "Kitchen",
            "message": {
                "flag": True,
                "delta": -1234,
                "big": 2**255 + 12345,
                "blob": "0x00ff10",
                "word": "0x" + "ab" * 32,
                "owner": "0x0123456789012345678901234567890123456789",
                "names": ["alpha", "", "gamma"],
                "pair": [7, 255],
                "legs": [{"id": 1, "tag": "0xdeadbeef"}, {"id": 2, "tag": "0x00000001"}],
                "first": {"id": 9, "tag": "0xcafebabe"},
            },
        },
        "hyperliquid-user-signed-usd-send": {
            "domain": {
                "name": "HyperliquidSignTransaction",
                "version": "1",
                "chainId": 0x66EEE,
                "verifyingContract": "0x0000000000000000000000000000000000000000",
            },
            "types": {
                "EIP712Domain": [
                    {"name": "name", "type": "string"},
                    {"name": "version", "type": "string"},
                    {"name": "chainId", "type": "uint256"},
                    {"name": "verifyingContract", "type": "address"},
                ],
                "HyperliquidTransaction:UsdSend": [
                    {"name": "hyperliquidChain", "type": "string"},
                    {"name": "destination", "type": "string"},
                    {"name": "amount", "type": "string"},
                    {"name": "time", "type": "uint64"},
                ],
            },
            "primaryType": "HyperliquidTransaction:UsdSend",
            "message": {
                "hyperliquidChain": "Testnet",
                "destination": "0x5e9ee1089755c3435139848e47e6635505d5a13a",
                "amount": "1",
                "time": 1716531066415,
            },
        },
    }
    out = []
    for name, message in messages.items():
        signable = encode_typed_data(full_message=message)
        digest = _hash_eip191_message(signable)
        signed = Account.unsafe_sign_hash(digest, SECOND_KEY)
        out.append(
            {
                "name": name,
                "full_message": message,
                "digest": to_hex(digest),
                "key": SECOND_KEY,
                "r": hex(signed.r),
                "s": hex(signed.s),
                "v": signed.v,
            }
        )
    return out


def msgpack_vectors() -> list[dict]:
    values = {
        "ints": [0, 1, 127, 128, 255, 256, 65535, 65536, 2**32 - 1, 2**32, 2**63, 2**64 - 1],
        "negative ints": [
            -1,
            -32,
            -33,
            -128,
            -129,
            -32768,
            -32769,
            -(2**31),
            -(2**31) - 1,
            -(2**63),
        ],
        "strings": ["", "a", "x" * 31, "x" * 32, "x" * 255, "x" * 256, "x" * 300, "é€😀"],
        "scalars": [None, True, False],
        "nested": {"b": [1, {"c": None}, [True, False]], "a": {"z": 1, "y": 2}},
        "big array": list(range(20)),
        "big map": {f"k{i}": i for i in range(20)},
    }
    return [{"name": n, "value": v, "hex": msgpack.packb(v).hex()} for n, v in values.items()]


def wire_float_vectors() -> list[dict]:
    values = [
        "0", "1", "100", "1670.1", "0.0147", "47041.0", "0.00001", "123456", "0.000001",
        "2412.7", "1e-8", "12345.678", "5", "1.50", "1000000.5",
    ]  # fmt: skip
    return [{"input": v, "wire": float_to_wire(float(v))} for v in values]


def _signatures(action, vault, nonce, expires_after) -> dict:
    out = {}
    for label, mainnet in (("mainnet", True), ("testnet", False)):
        out[label] = sign_l1_action(
            Account.from_key(SDK_KEY), action, vault, nonce, expires_after, mainnet
        )
    # a second signer proves nothing depends on one key
    out["testnet_second_key"] = sign_l1_action(
        Account.from_key(SECOND_KEY), action, vault, nonce, expires_after, False
    )
    return out


def l1_case(name, action, nonce, *, vault=None, expires_after=None, request=None) -> dict:
    digest = action_hash(action, vault, nonce, expires_after)
    return {
        "name": name,
        "request": request,
        "action": action,
        "nonce": nonce,
        "vault": vault,
        "expires_after": expires_after,
        "msgpack": msgpack.packb(action).hex(),
        "action_hash": to_hex(digest),
        "signatures": _signatures(action, vault, nonce, expires_after),
    }


def order_request(coin, asset, is_buy, sz, px, tif, reduce_only=False, cloid=None):
    """The SDK order request plus the plain-string inputs a VietQuant test feeds its builder."""
    sdk = {
        "coin": coin,
        "is_buy": is_buy,
        "sz": float(sz),
        "limit_px": float(px),
        "reduce_only": reduce_only,
        "order_type": {"limit": {"tif": tif}},
        "cloid": Cloid.from_str(cloid) if cloid else None,
    }
    plain = {
        "asset": asset, "is_buy": is_buy, "price": str(px), "size": str(sz), "tif": tif,
        "reduce_only": reduce_only, "cloid": cloid,
    }  # fmt: skip
    return sdk, plain


def l1_vectors() -> list[dict]:
    out = []
    dummy = {"type": "dummy", "num": 100000000000}
    out.append(l1_case("sdk-test-dummy", dummy, 0))
    out.append(l1_case("sdk-test-dummy-vault", dummy, 0, vault=VAULT))
    cases = [
        ("eth-ioc-sdk-test", ("ETH", 4, True, "0.0147", "1670.1", "Ioc"), 1677777606040),
        ("gtc-sdk-test", ("ETH", 1, True, "100", "100", "Gtc"), 0),
        (
            "gtc-cloid-sdk-test",
            ("ETH", 1, True, "100", "100", "Gtc", False, "0x00000000000000000000000000000001"),
            0,
        ),
        (
            "btc-alo-sell-cloid",
            (
                "BTC",
                0,
                False,
                "0.00123",
                "47041",
                "Alo",
                False,
                "0x0000000000000000000001a240858c03",
            ),
            1796702259317,
        ),
        ("btc-ioc-reduce-only", ("BTC", 0, False, "0.5", "46999", "Ioc", True), 1796702259318),
        ("spot-asset-10107", ("@107", 10107, True, "12.5", "18.62041381", "Gtc"), 1796702259319),
        (
            "tiny-size",
            (
                "ATOM",
                2,
                True,
                "1.25",
                "0.000001",
                "Alo",
                False,
                "0xffffffffffffffffffffffffffffffff",
            ),
            1796702259320,
        ),
    ]
    for name, spec, nonce in cases:
        sdk, plain = order_request(*spec)
        action = order_wires_to_order_action([order_request_to_order_wire(sdk, plain["asset"])])
        out.append(l1_case(name, action, nonce, request={"orders": [plain], "grouping": "na"}))
    batch = [
        order_request("BTC", 0, True, "0.01", "46000", "Alo", False, "0x" + "00" * 15 + "10"),
        order_request("ETH", 1, False, "2.5", "1500.5", "Gtc", True, "0x" + "00" * 15 + "11"),
    ]
    wires = [order_request_to_order_wire(sdk, plain["asset"]) for sdk, plain in batch]
    out.append(
        l1_case(
            "batch-two-orders-vault-expires",
            order_wires_to_order_action(wires),
            1796702259321,
            vault=VAULT,
            expires_after=1796702269321,
            request={"orders": [plain for _, plain in batch], "grouping": "na"},
        )
    )
    out.append(
        l1_case(
            "cancel-by-oid",
            {"type": "cancel", "cancels": [{"a": 0, "o": 628842044495}, {"a": 1, "o": 77738308}]},
            1796702259322,
        )
    )
    out.append(
        l1_case(
            "cancel-by-cloid",
            {
                "type": "cancelByCloid",
                "cancels": [{"asset": 0, "cloid": "0x0000000000000000000001a240858c03"}],
            },
            1796702259323,
            expires_after=1796702260323,
        )
    )
    out.append(
        l1_case("schedule-cancel", {"type": "scheduleCancel", "time": 1796702300000}, 1796702259324)
    )
    out.append(l1_case("schedule-cancel-clear", {"type": "scheduleCancel"}, 1796702259325))
    return out


def main() -> None:
    versions = {
        name: metadata.version(name)
        for name in (
            "hyperliquid-python-sdk",
            "eth-account",
            "eth-keys",
            "eth-hash",
            "eth-utils",
            "msgpack",
            "pycryptodome",
        )
    }
    payload = {
        "generated": date.today().isoformat(),
        "python": sys.version.split()[0],
        "versions": versions,
        "sdk_key": SDK_KEY,
        "second_key": SECOND_KEY,
        "sdk_reference": "hyperliquid-dex/hyperliquid-python-sdk hyperliquid/utils/signing.py "
        "(action_hash, sign_l1_action, order_request_to_order_wire) and tests/signing_test.py",
        "keccak": keccak_vectors(),
        "ecdsa": ecdsa_vectors(),
        "typed_data": typed_data_vectors(),
        "msgpack": msgpack_vectors(),
        "float_to_wire": wire_float_vectors(),
        "l1": l1_vectors(),
    }
    json.dump(payload, sys.stdout, indent=1, sort_keys=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
