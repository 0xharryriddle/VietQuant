"""Ethereum-style signing in pure Python: Keccak-256, secp256k1 ECDSA and EIP-712 hashing.

No dependency, no VietQuant import: the module can be copied into another project as is.

* :func:`keccak256`: the original Keccak padding (``0x01``) Ethereum uses, **not** NIST SHA3-256.
* :func:`sign_hash` / :func:`recover_hash`: ECDSA over secp256k1 with RFC 6979 deterministic
  nonces (HMAC-SHA256), low-``s`` canonical signatures and a recovery id, the same output as
  ``eth_account`` and libsecp256k1 for the same key and message hash.
* :func:`typed_data_hash` / :func:`sign_typed_data`: EIP-712 (``\\x19\\x01`` || domain separator
  || struct hash) for the atomic types ``bool``, ``address``, ``uintN``, ``intN``, ``bytesN``,
  ``bytes``, ``string``, nested structs and arrays.
* :func:`address_of` / :func:`to_checksum_address`: address from a private key (EIP-55 text).

Limits: the arithmetic is Python big-integer code and **not constant time**, so a process that
shares a machine with an attacker who can time it could leak key bits.  Use it for testnet and
small keys, keep API-wallet keys that can trade but not withdraw, and take the signing out of
process for anything larger.  A signature costs a few milliseconds.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterator, Mapping
from typing import Any

__all__ = [
    "SECP256K1_N",
    "SignatureError",
    "address_of",
    "encode_type",
    "hash_struct",
    "keccak256",
    "private_key_bytes",
    "public_key",
    "recover_address",
    "recover_hash",
    "sign_hash",
    "sign_typed_data",
    "to_checksum_address",
    "typed_data_hash",
]


class SignatureError(ValueError):
    """A key, hash or typed-data message is malformed."""


# ------------------------------------------------------------------------------------ Keccak
_MASK64 = (1 << 64) - 1
_ROUND_CONSTANTS = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)  # fmt: skip
# rotation offsets and the lane permutation of rho and pi, in the order the pi walk visits them
_ROTATIONS = (
    1,
    3,
    6,
    10,
    15,
    21,
    28,
    36,
    45,
    55,
    2,
    14,
    27,
    41,
    56,
    8,
    25,
    43,
    62,
    18,
    39,
    61,
    20,
    44,
)
_PI_LANES = (10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1)
_RATE = 136  # bytes absorbed per block for a 256-bit output


def _keccak_f(lanes: list[int]) -> None:
    for constant in _ROUND_CONSTANTS:
        c = [
            lanes[x] ^ lanes[x + 5] ^ lanes[x + 10] ^ lanes[x + 15] ^ lanes[x + 20]
            for x in range(5)
        ]
        for x in range(5):
            d = c[(x + 4) % 5] ^ (((c[(x + 1) % 5] << 1) | (c[(x + 1) % 5] >> 63)) & _MASK64)
            for y in range(0, 25, 5):
                lanes[y + x] ^= d
        carried = lanes[1]
        for rotation, target in zip(_ROTATIONS, _PI_LANES, strict=True):
            moved = lanes[target]
            lanes[target] = ((carried << rotation) | (carried >> (64 - rotation))) & _MASK64
            carried = moved
        for y in range(0, 25, 5):
            row = lanes[y : y + 5]
            for x in range(5):
                lanes[y + x] = row[x] ^ (~row[(x + 1) % 5] & row[(x + 2) % 5])
        lanes[0] ^= constant


def keccak256(data: bytes | bytearray | memoryview) -> bytes:
    """Keccak-256 (Ethereum's hash) of ``data``."""
    data = bytes(data)
    padded = bytearray(data)
    padded.append(0x01)
    padded.extend(b"\x00" * (-len(padded) % _RATE))
    padded[-1] |= 0x80
    lanes = [0] * 25
    for offset in range(0, len(padded), _RATE):
        block = padded[offset : offset + _RATE]
        for index in range(_RATE // 8):
            lanes[index] ^= int.from_bytes(block[index * 8 : index * 8 + 8], "little")
        _keccak_f(lanes)
    return b"".join(lane.to_bytes(8, "little") for lane in lanes[:4])


# --------------------------------------------------------------------------------- secp256k1
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_Point = tuple[int, int, int]  # Jacobian (X, Y, Z); Z == 0 is the point at infinity
_INFINITY: _Point = (1, 1, 0)


def _double(point: _Point) -> _Point:
    x, y, z = point
    if z == 0 or y == 0:
        return _INFINITY
    ysq = y * y % _P
    s = 4 * x * ysq % _P
    m = 3 * x * x % _P
    nx = (m * m - 2 * s) % _P
    return nx, (m * (s - nx) - 8 * ysq * ysq) % _P, 2 * y * z % _P


def _add(a: _Point, b: _Point) -> _Point:
    if a[2] == 0:
        return b
    if b[2] == 0:
        return a
    x1, y1, z1 = a
    x2, y2, z2 = b
    z1sq, z2sq = z1 * z1 % _P, z2 * z2 % _P
    u1, u2 = x1 * z2sq % _P, x2 * z1sq % _P
    s1, s2 = y1 * z2 * z2sq % _P, y2 * z1 * z1sq % _P
    if u1 == u2:
        return _double(a) if s1 == s2 else _INFINITY
    h, r = (u2 - u1) % _P, (s2 - s1) % _P
    hsq = h * h % _P
    hcu = hsq * h % _P
    v = u1 * hsq % _P
    nx = (r * r - hcu - 2 * v) % _P
    return nx, (r * (v - nx) - s1 * hcu) % _P, h * z1 * z2 % _P


def _affine(point: _Point) -> tuple[int, int]:
    x, y, z = point
    if z == 0:
        raise SignatureError("point at infinity")
    zinv = pow(z, -1, _P)
    zinv2 = zinv * zinv % _P
    return x * zinv2 % _P, y * zinv2 * zinv % _P


def _multiply(scalar: int, point: _Point) -> _Point:
    """``scalar * point`` with a 4-bit fixed window (not constant time)."""
    table: list[_Point] = [_INFINITY, point]
    for _ in range(14):
        table.append(_add(table[-1], point))
    result = _INFINITY
    for shift in range(252, -4, -4):
        for _ in range(4):
            result = _double(result)
        digit = (scalar >> shift) & 0xF
        if digit:
            result = _add(result, table[digit])
    return result


_G: _Point = (_GX, _GY, 1)


def _lift_x(x: int, odd: bool) -> _Point:
    if not 0 <= x < _P:
        raise SignatureError("x coordinate is out of range")
    y = pow((pow(x, 3, _P) + 7) % _P, (_P + 1) // 4, _P)
    if y * y % _P != (pow(x, 3, _P) + 7) % _P:
        raise SignatureError("x is not on the curve")
    if (y & 1) != int(odd):
        y = _P - y
    return x, y, 1


# ------------------------------------------------------------------------------------- keys
_HEX = re.compile(r"^(0x)?([0-9a-fA-F]*)$")


def private_key_bytes(key: str | bytes | int) -> bytes:
    """Validate a private key (hex text with or without ``0x``, 32 bytes or an int)."""
    if isinstance(key, int) and not isinstance(key, bool):
        raw = key.to_bytes(32, "big") if 0 <= key < 1 << 256 else b""
    elif isinstance(key, str):
        match = _HEX.match(key.strip())
        raw = bytes.fromhex(match.group(2)) if match and len(match.group(2)) == 64 else b""
    elif isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
    else:
        raw = b""
    if len(raw) != 32 or not 1 <= int.from_bytes(raw, "big") < SECP256K1_N:
        raise SignatureError("a private key is 32 bytes (64 hex digits) in [1, n-1]")
    return raw


def public_key(key: str | bytes | int) -> bytes:
    """The 64-byte uncompressed public key (X || Y) of a private key."""
    scalar = int.from_bytes(private_key_bytes(key), "big")
    x, y = _affine(_multiply(scalar, _G))
    return x.to_bytes(32, "big") + y.to_bytes(32, "big")


def _address_from_public(public: bytes) -> bytes:
    return keccak256(public)[-20:]


def to_checksum_address(address: str | bytes) -> str:
    """EIP-55 mixed-case ``0x`` address text."""
    raw = bytes(address) if not isinstance(address, str) else _address_bytes(address)
    digits = raw.hex()
    digest = keccak256(digits.encode()).hex()
    return "0x" + "".join(c.upper() if int(digest[i], 16) >= 8 else c for i, c in enumerate(digits))


def address_of(key: str | bytes | int) -> str:
    """Checksummed address (``0x`` + 40 hex digits) of a private key."""
    return to_checksum_address(_address_from_public(public_key(key)))


def _address_bytes(address: str) -> bytes:
    match = _HEX.match(address.strip())
    if match is None or len(match.group(2)) != 40:
        raise SignatureError(f"not a 20-byte hex address: {address!r}")
    return bytes.fromhex(match.group(2))


# ------------------------------------------------------------------------------------ ECDSA
def _rfc6979(private: bytes, digest: bytes) -> Iterator[int]:
    """Deterministic nonces of RFC 6979 section 3.2 (HMAC-SHA256, 256-bit curve)."""
    v = b"\x01" * 32
    k = b"\x00" * 32
    seed = private + (int.from_bytes(digest, "big") % SECP256K1_N).to_bytes(32, "big")
    k = hmac.new(k, v + b"\x00" + seed, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + seed, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        candidate = int.from_bytes(v, "big")
        if 1 <= candidate < SECP256K1_N:
            yield candidate
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


def sign_hash(key: str | bytes | int, digest: bytes) -> tuple[int, int, int]:
    """Sign a 32-byte hash; returns ``(r, s, v)`` with ``s`` in the low half and ``v`` 27 or 28.

    The nonce is deterministic (RFC 6979), so the same key and hash always give the same bytes.
    """
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
        raise SignatureError("the message hash must be 32 bytes")
    private = private_key_bytes(key)
    scalar = int.from_bytes(private, "big")
    z = int.from_bytes(digest, "big")
    for k in _rfc6979(private, bytes(digest)):
        x, y = _affine(_multiply(k, _G))
        r = x % SECP256K1_N
        if r == 0:
            continue
        s = pow(k, -1, SECP256K1_N) * (z + r * scalar) % SECP256K1_N
        if s == 0:
            continue
        recovery = (y & 1) | (2 if x >= SECP256K1_N else 0)
        if s > SECP256K1_N // 2:
            s = SECP256K1_N - s
            recovery ^= 1
        return r, s, 27 + recovery
    raise AssertionError("unreachable")  # pragma: no cover - the generator never ends


def recover_hash(digest: bytes, r: int, s: int, v: int) -> bytes:
    """The 64-byte public key that signed ``digest`` (``v`` is 27/28 or 0/1)."""
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
        raise SignatureError("the message hash must be 32 bytes")
    recovery = v - 27 if v >= 27 else v
    if recovery not in (0, 1, 2, 3) or not (1 <= r < SECP256K1_N and 1 <= s < SECP256K1_N):
        raise SignatureError("signature out of range")
    point = _lift_x(r + (SECP256K1_N if recovery >= 2 else 0), bool(recovery & 1))
    rinv = pow(r, -1, SECP256K1_N)
    z = int.from_bytes(digest, "big")
    combined = _add(
        _multiply(s * rinv % SECP256K1_N, point),
        _multiply((-z * rinv) % SECP256K1_N, _G),
    )
    x, y = _affine(combined)
    return x.to_bytes(32, "big") + y.to_bytes(32, "big")


def recover_address(digest: bytes, r: int, s: int, v: int) -> str:
    """Checksummed address that signed ``digest``."""
    return to_checksum_address(_address_from_public(recover_hash(digest, r, s, v)))


# ---------------------------------------------------------------------------------- EIP-712
_ARRAY = re.compile(r"^(.*)\[(\d*)\]$")
_INT = re.compile(r"^(u?)int(\d*)$")
_BYTES_N = re.compile(r"^bytes([1-9]|[12][0-9]|3[0-2])$")
Types = Mapping[str, list[Mapping[str, str]]]


def _dependencies(primary: str, types: Types, found: set[str]) -> set[str]:
    if primary in found or primary not in types:
        return found
    found.add(primary)
    for member in types[primary]:
        base = member["type"]
        while (match := _ARRAY.match(base)) is not None:
            base = match.group(1)
        _dependencies(base, types, found)
    return found


def encode_type(primary: str, types: Types) -> str:
    """``Name(type member,...)`` then the referenced structs in alphabetical order."""
    if primary not in types:
        raise SignatureError(f"type {primary!r} is not defined")
    others = sorted(_dependencies(primary, types, set()) - {primary})
    return "".join(
        f"{name}({','.join(m['type'] + ' ' + m['name'] for m in types[name])})"
        for name in (primary, *others)
    )


def _int_word(value: Any, bits: int, signed: bool) -> bytes:
    if isinstance(value, str):
        value = int(value, 16) if value.lower().startswith("0x") else int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SignatureError(f"expected an integer, got {value!r}")
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    if not low <= value <= high:
        raise SignatureError(f"{value} does not fit {'int' if signed else 'uint'}{bits}")
    return (value % (1 << 256)).to_bytes(32, "big")


def _as_bytes(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        match = _HEX.match(value)
        if match is not None and len(match.group(2)) % 2 == 0:
            return bytes.fromhex(match.group(2))
    raise SignatureError(f"expected bytes or a hex string, got {value!r}")


def _encode_value(kind: str, value: Any, types: Types) -> bytes:
    array = _ARRAY.match(kind)
    if array is not None:
        if not isinstance(value, (list, tuple)):
            raise SignatureError(f"{kind} needs a list")
        if array.group(2) and len(value) != int(array.group(2)):
            raise SignatureError(f"{kind} needs exactly {array.group(2)} items")
        return keccak256(b"".join(_encode_value(array.group(1), item, types) for item in value))
    if kind in types:
        return hash_struct(kind, value, types)
    if kind == "string":
        if not isinstance(value, str):
            raise SignatureError(f"expected a string, got {value!r}")
        return keccak256(value.encode())
    if kind == "bytes":
        return keccak256(_as_bytes(value))
    if kind == "bool":
        if not isinstance(value, bool):
            raise SignatureError(f"expected a bool, got {value!r}")
        return int(value).to_bytes(32, "big")
    if kind == "address":
        raw = _address_bytes(value) if isinstance(value, str) else _as_bytes(value)
        if len(raw) != 20:
            raise SignatureError("an address is 20 bytes")
        return raw.rjust(32, b"\x00")
    integer = _INT.match(kind)
    if integer is not None:
        bits = int(integer.group(2) or 256)
        if bits % 8 or not 8 <= bits <= 256:
            raise SignatureError(f"bad integer type {kind!r}")
        return _int_word(value, bits, signed=not integer.group(1))
    fixed = _BYTES_N.match(kind)
    if fixed is not None:
        raw = _as_bytes(value)
        if len(raw) != int(fixed.group(1)):
            raise SignatureError(f"{kind} needs exactly {fixed.group(1)} bytes")
        return raw.ljust(32, b"\x00")
    raise SignatureError(f"unknown type {kind!r}")


def hash_struct(primary: str, message: Mapping[str, Any], types: Types) -> bytes:
    """``keccak(typeHash || encodeData)`` of a struct instance."""
    parts = [keccak256(encode_type(primary, types).encode())]
    for member in types[primary]:
        if member["name"] not in message:
            raise SignatureError(f"{primary} message misses {member['name']!r}")
        parts.append(_encode_value(member["type"], message[member["name"]], types))
    return keccak256(b"".join(parts))


def typed_data_hash(full_message: Mapping[str, Any]) -> bytes:
    """EIP-712 digest of ``{"domain", "types", "primaryType", "message"}``.

    ``types`` must define ``EIP712Domain`` (the fields present in ``domain``), as the
    JSON ``eth_signTypedData_v4`` payload does.
    """
    types = full_message["types"]
    domain_hash = hash_struct("EIP712Domain", full_message["domain"], types)
    primary = full_message["primaryType"]
    return keccak256(
        b"\x19\x01" + domain_hash + hash_struct(primary, full_message["message"], types)
    )


def sign_typed_data(
    key: str | bytes | int, full_message: Mapping[str, Any]
) -> tuple[int, int, int]:
    """Sign an EIP-712 message; returns ``(r, s, v)``."""
    return sign_hash(key, typed_data_hash(full_message))
