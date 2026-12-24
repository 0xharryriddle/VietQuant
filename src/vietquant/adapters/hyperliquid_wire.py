"""Hyperliquid wire format, sans-IO: decoders to runtime events, request builders and signing.

Nothing here touches the network, asyncio or the clock; time is passed in.  The I/O shell
(:mod:`vietquant.adapters.hyperliquid`) opens the sockets and posts the requests, and calls this
module for everything that has a format.  The module imports only the standard library,
:mod:`vietquant.runtime.events`, :mod:`vietquant.diagnostics` and its sibling
:mod:`vietquant.adapters.eth_sign`, so it can be lifted into another project.

Sources (read 2026-12-08, all under https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/):
``websocket/subscriptions`` (``l2Book``, ``trades``, ``bbo``, ``activeAssetCtx``, ``l2``,
``orderUpdates``, ``userFills``), ``info-endpoint`` and ``info-endpoint/perpetuals`` (``meta``,
``l2Book``, ``candleSnapshot``, ``fundingHistory``, ``clearinghouseState``,
``frontendOpenOrders``, ``orderStatus``), ``exchange-endpoint`` (order, cancel, cancelByCloid,
scheduleCancel), ``asset-ids``, ``tick-and-lot-size``, ``nonces-and-api-wallets`` and ``signing``;
signing details from the official Python SDK, ``hyperliquid/utils/signing.py``
(``action_hash``, ``construct_phantom_agent``, ``l1_payload``, ``sign_l1_action``,
``float_to_wire``, ``order_request_to_order_wire``) and ``tests/signing_test.py``.  Behaviour the
documentation does not state (the first ``trades`` message after a subscription replays recent
trades; ``userFills`` and ``frontendOpenOrders`` rows carry ``cloid``) was observed on the public
API on 2026-12-08 and is marked as such where it matters.

Signing is the "L1 action" scheme: msgpack the action, append the nonce (8 bytes, big endian),
a vault flag (and the vault address) and an optional ``expiresAfter``, hash with Keccak-256, and
sign the EIP-712 ``Agent(source, connectionId)`` message of the domain ``Exchange`` (chain id
1337).  ``source`` is ``"a"`` on mainnet and ``"b"`` on testnet.  The msgpack encoder below is
the minimal subset the actions need, so signing needs no dependency.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import zlib
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from vietquant import diagnostics as diag
from vietquant.adapters import eth_sign
from vietquant.adapters._crypto import dec
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    NO_MATCH,
    SELF_TRADE,
    WOULD_TAKE,
    AccountEvent,
    BookDelta,
    BookLevel,
    BookSnapshot,
    Event,
    FillEvent,
    FundingEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
    instrument_id,
)

VENUE = "HYPERLIQUID"
API_URL = {
    "mainnet": "https://api.hyperliquid.xyz",
    "testnet": "https://api.hyperliquid-testnet.xyz",
}
WS_URL = {
    "mainnet": "wss://api.hyperliquid.xyz/ws",
    "testnet": "wss://api.hyperliquid-testnet.xyz/ws",
}
CHANNELS = ("trades", "quotes", "book", "funding")
BOOK_SOURCES = ("l2Book", "l2")
CANDLE_INTERVALS = (
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "8h", "12h", "1d", "3d", "1w", "1M",
)  # fmt: skip
FUNDING_INTERVAL_NS = 3_600_000_000_000  # funding is paid every hour (trading/funding)
MAX_CANDLES = 5000  # info-endpoint: "only the most recent 5000 candles are available"
MAX_FUNDING_ROWS = 500  # info-endpoint pagination: at most 500 elements per response
_NS_PER_MS = 1_000_000
_MS_PER_HOUR = 3_600_000
_COIN = re.compile(r"^[A-Za-z0-9]{1,24}$")
_CLOID = re.compile(r"^0x[0-9a-fA-F]{32}$")
_ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")

_DECODE = diag.probe(__name__, "decode")
_SIGN = diag.probe(__name__, "sign")


class WireError(ValueError):
    """A message, response or request does not have the documented shape."""


# ----------------------------------------------------------------------------------- helpers
def coin_of(symbol: str) -> str:
    """``"BTC"`` or ``"HYPERLIQUID:BTC"`` -> ``"BTC"`` (first-dex perpetuals only)."""
    text = symbol.strip() if isinstance(symbol, str) else ""
    if text.startswith(f"{VENUE}:"):
        text = text[len(VENUE) + 1 :]
    if not _COIN.match(text):
        raise ValueError(
            f"symbol {symbol!r} must be a Hyperliquid perpetual coin such as 'BTC' or 'kPEPE' "
            "(builder-deployed 'dex:COIN' perps and spot '@index' pairs are not supported)"
        )
    return text


def _ns(ms: Any) -> int:
    return int(ms) * _NS_PER_MS


def _log(level: str, message: str, ts: int, **data: object) -> LogEvent:
    return LogEvent(
        ts_event=ts,
        ts_init=ts,
        level=level,
        message=message,
        source="hyperliquid",
        data={key: str(value) for key, value in data.items()},
    )


def _side(code: Any) -> Side:
    if code == "B":
        return Side.BUY
    if code == "A":
        return Side.SELL
    raise WireError(f"unknown side code {code!r} (expected 'B' or 'A')")


def next_funding_ns(now_ns: int) -> int:
    """Next top of the UTC hour after ``now_ns`` (funding is paid hourly, on the hour)."""
    return ((now_ns // _NS_PER_MS // _MS_PER_HOUR) + 1) * _MS_PER_HOUR * _NS_PER_MS


def _levels(rows: Any, what: str) -> tuple[BookLevel, ...]:
    try:
        return tuple(BookLevel(price=dec(r["px"], "px"), size=dec(r["sz"], "sz")) for r in rows)
    except (KeyError, TypeError) as exc:
        raise WireError(f"malformed {what} level ({exc!r})") from None


def _check_book(bids: Sequence[BookLevel], asks: Sequence[BookLevel]) -> str:
    """``""`` if the two sides are ordered and uncrossed, else what is wrong with them."""
    if any(a.price <= b.price for a, b in zip(bids, bids[1:], strict=False)):
        return "bids are not strictly descending"
    if any(a.price >= b.price for a, b in zip(asks, asks[1:], strict=False)):
        return "asks are not strictly ascending"
    if bids and asks and bids[0].price >= asks[0].price:
        return f"crossed book: best bid {bids[0].price} >= best ask {asks[0].price}"
    return ""


# ------------------------------------------------------------------------------ market rules
@dataclass(frozen=True, slots=True)
class AssetInfo:
    """One perpetual from ``meta.universe``; ``asset`` is its index, the id orders use."""

    coin: str
    asset: int
    sz_decimals: int
    max_leverage: int
    delisted: bool = False


def parse_meta(meta: Mapping[str, Any]) -> dict[str, AssetInfo]:
    """``{"BTC": AssetInfo(...)}`` from a ``meta`` info response (first perp dex)."""
    try:
        return {
            str(item["name"]): AssetInfo(
                coin=str(item["name"]),
                asset=index,
                sz_decimals=int(item["szDecimals"]),
                max_leverage=int(item.get("maxLeverage", 0)),
                delisted=bool(item.get("isDelisted", False)),
            )
            for index, item in enumerate(meta["universe"])
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise WireError(f"meta: unexpected payload ({exc!r})") from None


MAX_DECIMALS_PERP = 6  # tick-and-lot-size: "MAX_DECIMALS is 6 for perps"
MAX_SIG_FIGS = 5


def price_error(price: Decimal, sz_decimals: int) -> str | None:
    """Why the venue rejects ``price`` (tick-and-lot-size), or ``None``.

    At most 5 significant figures and at most ``6 - szDecimals`` decimals; integer prices are
    always allowed.
    """
    if not price.is_finite() or price <= 0:
        return f"price {price} must be positive"
    if price == price.to_integral_value():
        return None
    digits = price.normalize().as_tuple()
    significant = len(digits.digits)
    decimals = max(-int(digits.exponent), 0)
    limit = max(MAX_DECIMALS_PERP - sz_decimals, 0)
    if significant > MAX_SIG_FIGS:
        return f"price {price} has more than {MAX_SIG_FIGS} significant figures"
    if decimals > limit:
        return f"price {price} has more than {limit} decimals (6 - szDecimals {sz_decimals})"
    return None


def size_error(size: Decimal, sz_decimals: int) -> str | None:
    """Why the venue rejects ``size`` (a multiple of ``10 ** -szDecimals``), or ``None``."""
    if not size.is_finite() or size <= 0:
        return f"size {size} must be positive"
    if size != size.quantize(Decimal(1).scaleb(-sz_decimals)):
        return f"size {size} has more than {sz_decimals} decimals (szDecimals)"
    return None


def price_steps(sz_decimals: int) -> tuple[tuple[Decimal, Decimal], ...]:
    """The price rule as ``(lower_bound, tick)`` steps: a price is valid when it is a multiple of
    the tick of its decade (5 significant figures, ``6 - szDecimals`` decimals, integers always).
    Same rule as :func:`price_error`; the shell wraps it in a ``TickLadder``."""
    decimal_tick = Decimal(1).scaleb(-max(MAX_DECIMALS_PERP - sz_decimals, 0))
    steps: list[tuple[Decimal, Decimal]] = [(Decimal(0), decimal_tick)]
    for exponent in range(-8, MAX_SIG_FIGS):  # decade 10**exponent, tick 10**(exponent - 4)
        tick = min(Decimal(1).scaleb(exponent - (MAX_SIG_FIGS - 1)), Decimal(1))
        if tick > steps[-1][1]:
            steps.append((Decimal(1).scaleb(exponent), tick))
    return tuple(steps)


# ------------------------------------------------------------------------------------- msgpack
def pack(value: Any) -> bytes:
    """Minimal MessagePack encoder, byte-identical to ``msgpack.packb`` for the types actions use:
    ``None``, ``bool``, ``int`` (up to 64 bits), ``str``, ``bytes``, lists and dicts (insertion
    order matters for the hash).  Floats are refused: convert to a wire string first."""
    out = bytearray()
    _pack(value, out)
    return bytes(out)


def _pack(value: Any, out: bytearray) -> None:
    if value is None:
        out.append(0xC0)
    elif value is True:
        out.append(0xC3)
    elif value is False:
        out.append(0xC2)
    elif isinstance(value, int):
        if value >= 0:
            if value < 128:
                out.append(value)
            elif value < 1 << 8:
                out += b"\xcc" + value.to_bytes(1, "big")
            elif value < 1 << 16:
                out += b"\xcd" + value.to_bytes(2, "big")
            elif value < 1 << 32:
                out += b"\xce" + value.to_bytes(4, "big")
            elif value < 1 << 64:
                out += b"\xcf" + value.to_bytes(8, "big")
            else:
                raise OverflowError("msgpack integers are at most 64 bits")
        elif value >= -32:
            out.append(value & 0xFF)
        elif value >= -(1 << 7):
            out += b"\xd0" + value.to_bytes(1, "big", signed=True)
        elif value >= -(1 << 15):
            out += b"\xd1" + value.to_bytes(2, "big", signed=True)
        elif value >= -(1 << 31):
            out += b"\xd2" + value.to_bytes(4, "big", signed=True)
        elif value >= -(1 << 63):
            out += b"\xd3" + value.to_bytes(8, "big", signed=True)
        else:
            raise OverflowError("msgpack integers are at most 64 bits")
    elif isinstance(value, str):
        data = value.encode()
        size = len(data)
        if size < 32:
            out.append(0xA0 | size)
        elif size < 1 << 8:
            out += b"\xd9" + size.to_bytes(1, "big")
        elif size < 1 << 16:
            out += b"\xda" + size.to_bytes(2, "big")
        else:
            out += b"\xdb" + size.to_bytes(4, "big")
        out += data
    elif isinstance(value, (bytes, bytearray)):
        size = len(value)
        if size < 1 << 8:
            out += b"\xc4" + size.to_bytes(1, "big")
        elif size < 1 << 16:
            out += b"\xc5" + size.to_bytes(2, "big")
        else:
            out += b"\xc6" + size.to_bytes(4, "big")
        out += value
    elif isinstance(value, (list, tuple)):
        size = len(value)
        if size < 16:
            out.append(0x90 | size)
        elif size < 1 << 16:
            out += b"\xdc" + size.to_bytes(2, "big")
        else:
            out += b"\xdd" + size.to_bytes(4, "big")
        for item in value:
            _pack(item, out)
    elif isinstance(value, Mapping):
        size = len(value)
        if size < 16:
            out.append(0x80 | size)
        elif size < 1 << 16:
            out += b"\xde" + size.to_bytes(2, "big")
        else:
            out += b"\xdf" + size.to_bytes(4, "big")
        for key, item in value.items():
            _pack(key, out)
            _pack(item, out)
    else:
        raise TypeError(f"cannot msgpack {type(value).__name__}: convert it to str or int first")


# ------------------------------------------------------------------------- orders and actions
def decimal_to_wire(value: Decimal) -> str:
    """Price or size text as the venue hashes it: at most 8 decimals, no trailing zeros, no
    exponent (SDK ``float_to_wire``).  Raises ``ValueError`` instead of rounding."""
    if isinstance(value, float) or not isinstance(value, Decimal):
        raise TypeError("prices and sizes must be Decimal, not float")
    if not value.is_finite():
        raise ValueError(f"not a finite number: {value}")
    try:
        rounded = value.quantize(Decimal("1E-8"))
    except InvalidOperation:
        raise ValueError(f"{value} is out of range") from None
    if rounded != value:
        raise ValueError(f"{value} has more than 8 decimals: it would be rounded")
    if rounded == 0:
        return "0"
    return format(rounded.normalize(), "f")


_TIF = {"gtc": "Gtc", "ioc": "Ioc", "post_only": "Alo"}


def tif_of(time_in_force: str) -> str:
    """VietQuant ``time_in_force`` -> Hyperliquid ``tif`` (``post_only`` is ``Alo``)."""
    try:
        return _TIF[time_in_force.lower()]
    except KeyError:
        raise ValueError(
            f"Hyperliquid limit orders support time_in_force 'gtc', 'ioc' and 'post_only', "
            f"not {time_in_force!r}"
        ) from None


def cloid_for(client_order_id: str) -> str:
    """The 128-bit hex ``cloid`` of a client order id.

    An id that already is ``0x`` + 32 hex digits is used (lower-cased); any other id maps to the
    first 16 bytes of its SHA-256 digest, so the same id always gives the same cloid.  The
    shell keeps the reverse map for the life of the process (:class:`OrderIndex`).
    """
    if _CLOID.match(client_order_id):
        return client_order_id.lower()
    return "0x" + hashlib.sha256(client_order_id.encode()).hexdigest()[:32]


def order_wire(
    asset: int,
    is_buy: bool,
    price: Decimal,
    size: Decimal,
    *,
    tif: str = "Gtc",
    reduce_only: bool = False,
    cloid: str | None = None,
) -> dict[str, Any]:
    """One limit order as in the exchange endpoint: keys ``a b p s r t`` then ``c``, in the
    order the SDK builds them (the msgpack hash depends on it)."""
    if tif not in ("Alo", "Ioc", "Gtc"):
        raise ValueError(f"tif must be 'Alo', 'Ioc' or 'Gtc', not {tif!r}")
    wire: dict[str, Any] = {
        "a": asset,
        "b": is_buy,
        "p": decimal_to_wire(price),
        "s": decimal_to_wire(size),
        "r": reduce_only,
        "t": {"limit": {"tif": tif}},
    }
    if cloid is not None:
        if not _CLOID.match(cloid):
            raise ValueError("cloid must be 0x followed by 32 hex digits")
        wire["c"] = cloid.lower()
    return wire


def order_action(orders: Sequence[Mapping[str, Any]], grouping: str = "na") -> dict[str, Any]:
    return {"type": "order", "orders": list(orders), "grouping": grouping}


def cancel_action(cancels: Iterable[tuple[int, int]]) -> dict[str, Any]:
    """Cancel by exchange order id: ``(asset, oid)`` pairs."""
    return {"type": "cancel", "cancels": [{"a": a, "o": o} for a, o in cancels]}


def cancel_by_cloid_action(cancels: Iterable[tuple[int, str]]) -> dict[str, Any]:
    """Cancel by client order id: ``(asset, cloid)`` pairs."""
    out = []
    for asset, cloid in cancels:
        if not _CLOID.match(cloid):
            raise ValueError("cloid must be 0x followed by 32 hex digits")
        out.append({"asset": asset, "cloid": cloid.lower()})
    return {"type": "cancelByCloid", "cancels": out}


def schedule_cancel_action(time_ms: int | None = None) -> dict[str, Any]:
    """Dead man's switch: cancel all open orders at ``time_ms`` (at least 5 s ahead); ``None``
    removes the schedule.  At most 10 triggers per UTC day (exchange-endpoint)."""
    action: dict[str, Any] = {"type": "scheduleCancel"}
    if time_ms is not None:
        action["time"] = int(time_ms)
    return action


class NonceSource:
    """Strictly increasing millisecond nonces (nonces-and-api-wallets: each nonce must be unused
    and above the smallest of the 100 highest; the counter fast-forwards to the clock)."""

    def __init__(self) -> None:
        self._last = 0

    def next(self, now_ms: int) -> int:
        self._last = max(int(now_ms), self._last + 1)
        return self._last


# ------------------------------------------------------------------------------------ signing
def is_address(value: str) -> bool:
    """Whether ``value`` is ``0x`` followed by 40 hex digits."""
    return isinstance(value, str) and _ADDRESS.match(value) is not None


def _address_bytes(address: str) -> bytes:
    if not _ADDRESS.match(address):
        raise ValueError("an address is 0x followed by 40 hex digits")
    return bytes.fromhex(address[2:])


def action_hash(
    action: Mapping[str, Any],
    nonce: int,
    *,
    vault_address: str | None = None,
    expires_after: int | None = None,
) -> bytes:
    """``keccak256(msgpack(action) || nonce || vault flag [vault] [0x00 || expiresAfter])``."""
    data = bytearray(pack(action))
    data += int(nonce).to_bytes(8, "big")
    if vault_address is None:
        data.append(0)
    else:
        data.append(1)
        data += _address_bytes(vault_address)
    if expires_after is not None:
        data.append(0)
        data += int(expires_after).to_bytes(8, "big")
    return eth_sign.keccak256(data)


def l1_typed_data(connection_id: bytes, *, mainnet: bool) -> dict[str, Any]:
    """The EIP-712 ``Agent`` message the exchange verifies (SDK ``l1_payload``)."""
    return {
        "domain": {
            "chainId": 1337,
            "name": "Exchange",
            "verifyingContract": "0x0000000000000000000000000000000000000000",
            "version": "1",
        },
        "types": {
            "Agent": [
                {"name": "source", "type": "string"},
                {"name": "connectionId", "type": "bytes32"},
            ],
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
        },
        "primaryType": "Agent",
        "message": {"source": "a" if mainnet else "b", "connectionId": connection_id},
    }


def sign_l1_action(
    private_key: str | bytes,
    action: Mapping[str, Any],
    nonce: int,
    *,
    mainnet: bool,
    vault_address: str | None = None,
    expires_after: int | None = None,
) -> dict[str, Any]:
    """Signature object ``{"r": "0x..", "s": "0x..", "v": 27|28}`` as the SDK produces it
    (``r`` and ``s`` without leading zeros)."""
    with _SIGN:
        digest = action_hash(
            action, nonce, vault_address=vault_address, expires_after=expires_after
        )
        r, s, v = eth_sign.sign_typed_data(private_key, l1_typed_data(digest, mainnet=mainnet))
        return {"r": f"0x{r:x}", "s": f"0x{s:x}", "v": v}


def recover_l1_signer(
    action: Mapping[str, Any],
    nonce: int,
    signature: Mapping[str, Any],
    *,
    mainnet: bool,
    vault_address: str | None = None,
    expires_after: int | None = None,
) -> str:
    """Address that signed an L1 action (what the exchange recovers; the API wallet or user)."""
    digest = action_hash(action, nonce, vault_address=vault_address, expires_after=expires_after)
    typed = eth_sign.typed_data_hash(l1_typed_data(digest, mainnet=mainnet))
    return eth_sign.recover_address(
        typed, int(signature["r"], 16), int(signature["s"], 16), int(signature["v"])
    )


def exchange_payload(
    action: Mapping[str, Any],
    nonce: int,
    signature: Mapping[str, Any],
    *,
    vault_address: str | None = None,
    expires_after: int | None = None,
) -> dict[str, Any]:
    """Body of ``POST /exchange`` (the SDK sends ``null`` for an absent vault or expiry)."""
    return {
        "action": dict(action),
        "nonce": nonce,
        "signature": dict(signature),
        "vaultAddress": vault_address.lower() if vault_address else None,
        "expiresAfter": expires_after,
    }


# -------------------------------------------------------------------------- subscriptions
def market_subscriptions(
    coins: Sequence[str], channels: Sequence[str], *, book_source: str = "l2Book"
) -> list[dict[str, Any]]:
    """Subscribe messages for the channels of :data:`CHANNELS` on each coin."""
    if book_source not in BOOK_SOURCES:
        raise ValueError(f"book_source must be one of {BOOK_SOURCES}")
    out: list[dict[str, Any]] = []
    for coin in coins:
        for channel in channels:
            if channel == "trades":
                sub: dict[str, Any] = {"type": "trades", "coin": coin}
            elif channel == "quotes":
                sub = {"type": "bbo", "coin": coin}
            elif channel == "book":
                sub = (
                    {"type": "l2Book", "coin": coin}
                    if book_source == "l2Book"
                    else {"type": "l2", "c": coin}
                )
            elif channel == "funding":
                sub = {"type": "activeAssetCtx", "coin": coin}
            else:
                raise ValueError(f"unknown channel {channel!r}; use one of {CHANNELS}")
            out.append({"method": "subscribe", "subscription": sub})
    return out


def user_subscriptions(user: str) -> list[dict[str, Any]]:
    """``orderUpdates`` and ``userFills`` of an account (its own address, not an agent's)."""
    if not _ADDRESS.match(user):
        raise ValueError("user must be a 0x address of 40 hex digits")
    return [
        {"method": "subscribe", "subscription": {"type": kind, "user": user.lower()}}
        for kind in ("orderUpdates", "userFills")
    ]


PING = {"method": "ping"}  # websocket/timeouts-and-heartbeats: send when a channel is quiet


# ------------------------------------------------------------------------------- market feed
class HyperliquidFeed:
    """Decoder of Hyperliquid market-data websocket messages (pure).

    ``feed(message, ts_init)`` returns ``(events, resync)``; ``resync`` asks the shell to
    reconnect for a fresh snapshot (a crossed or inconsistent book).  Per channel:

    * ``l2Book`` -> ``BookSnapshot`` (up to 20 levels a side; the exchange pushes a whole book,
      so there is no delta state to corrupt).  ``sequence`` is a local per-coin counter.  A book
      whose ``time`` goes backwards is dropped; a crossed book triggers ``resync``.
    * ``l2`` (``book_source="l2"``) -> the first ``BookSnapshot``, then ``BookDelta`` per changed
      level, applying each diff to the book as documented (remove ``r`` by index, upsert ``l``
      by price); an index out of range or a crossed result triggers ``resync``.
    * ``trades`` -> ``TradeTick`` (``aggressor`` is the taker side).  The first message after a
      subscription replays up to 30 recent trades (observed 2026-12-08 for every coin, even
      months-old ones): on the first connection they are skipped, after a reconnect the ones not
      yet seen are emitted, which fills the gap.  Duplicates by ``tid`` are dropped.
    * ``bbo`` -> ``QuoteTick``; ``activeAssetCtx`` -> ``FundingEvent`` when funding, mark,
      oracle or open interest changed (the message has no exchange time: ``ts_event`` is
      ``ts_init``; ``next_funding_ns`` is the next UTC hour).
    """

    def __init__(
        self,
        channels: Sequence[str],
        *,
        book_source: str = "l2Book",
        trade_memory: int = 4096,
    ) -> None:
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown:
            raise ValueError(f"unknown channels {unknown}; use {CHANNELS}")
        if book_source not in BOOK_SOURCES:
            raise ValueError(f"book_source must be one of {BOOK_SOURCES}")
        self.channels = frozenset(channels)
        self.book_source = book_source
        self._trade_memory = trade_memory
        self.generation = 0  # reconnects seen: 0 is the first connection
        self.sequence: dict[str, int] = {}
        self._book_time: dict[str, int] = {}
        self._books: dict[str, tuple[list[BookLevel], list[BookLevel]]] = {}  # l2 diff state
        self._snapshot_pending: set[str] = set()
        self._seen: dict[str, deque[int]] = {}
        self._seen_set: dict[str, set[int]] = {}
        self._ctx: dict[str, tuple[Any, ...]] = {}

    def reset(self) -> None:
        """Forget books and snapshot expectations after a reconnect; trade ids stay for dedup."""
        self.generation += 1
        self._book_time.clear()
        self._books.clear()
        self._snapshot_pending.clear()
        self._ctx.clear()

    def feed(self, message: Mapping[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        channel = message.get("channel")
        try:
            with _DECODE:
                if channel == "l2Book":
                    if self.book_source != "l2Book":
                        return [], False
                    return self._book(message["data"], ts_init)
                if channel == "bbo":
                    return self._bbo(message["data"], ts_init), False
                if channel == "trades":
                    return self._trades(message["data"], ts_init), False
                if channel == "activeAssetCtx":
                    return self._asset_ctx(message["data"], ts_init), False
                if channel == "l2":
                    if self.book_source != "l2":
                        return [], False
                    return self._l2(message["data"], ts_init)
                if channel == "subscriptionResponse":
                    sub = message["data"]["subscription"]
                    if sub.get("type") == "trades":
                        self._snapshot_pending.add(sub["coin"])
                    return [], False
                if channel == "error":
                    raise WireError(f"hyperliquid refused the request: {message.get('data')}")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            if isinstance(exc, WireError):
                raise
            raise WireError(f"malformed {channel} message ({exc!r})") from None
        return [], False  # pong and channels this feed did not subscribe to

    # ---------------------------------------------------------------------------- books
    def _next_sequence(self, coin: str) -> int:
        self.sequence[coin] = self.sequence.get(coin, 0) + 1
        return self.sequence[coin]

    def _book(self, data: Mapping[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        coin, time_ms = data["coin"], int(data["time"])
        bids, asks = _levels(data["levels"][0], "bid"), _levels(data["levels"][1], "ask")
        problem = _check_book(bids, asks)
        if problem:
            diag.count(__name__, "book_resync")
            diag.record_error(__name__, "book_sync", f"{coin}: {problem}")
            return [_log("warning", f"{coin} book rejected: {problem}", ts_init)], True
        if time_ms < self._book_time.get(coin, 0):
            diag.count(__name__, "book_out_of_order")
            return [], False
        self._book_time[coin] = time_ms
        if "book" not in self.channels:
            return [], False
        snapshot = BookSnapshot(
            ts_event=_ns(time_ms),
            ts_init=ts_init,
            instrument=instrument_id(VENUE, coin),
            bids=bids,
            asks=asks,
            sequence=self._next_sequence(coin),
        )
        diag.gauge(__name__, "feed_lag_ns", ts_init - snapshot.ts_event)
        return [snapshot], False

    def _l2(self, data: Mapping[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        if "s" in data:
            snap = data["s"]
            coin = snap["coin"]
            bids, asks = _levels(snap["levels"][0], "bid"), _levels(snap["levels"][1], "ask")
            problem = _check_book(bids, asks)
            if problem:
                diag.count(__name__, "book_resync")
                diag.record_error(__name__, "book_sync", f"{coin}: {problem}")
                return [_log("warning", f"{coin} l2 snapshot rejected: {problem}", ts_init)], True
            self._books[coin] = (list(bids), list(asks))
            self._book_time[coin] = int(snap["time"])
            if "book" not in self.channels:
                return [], False
            return [
                BookSnapshot(
                    ts_event=_ns(snap["time"]),
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, coin),
                    bids=bids,
                    asks=asks,
                    sequence=self._next_sequence(coin),
                )
            ], False
        if "c" in data:
            try:
                diff = json.loads(zlib.decompress(base64.b64decode(data["c"]), -15))
            except (ValueError, zlib.error) as exc:
                raise WireError(f"l2: undecodable compressed diff ({exc})") from None
        else:
            diff = data["u"]
        coin = diff["c"]
        book = self._books.get(coin)
        if book is None:  # a diff before its snapshot: nothing to apply it to
            return [], False
        time_ms = int(diff["t"])
        try:
            deltas, new_book = self._apply_diff(book, diff)
        except WireError as exc:
            diag.count(__name__, "book_resync")
            diag.record_error(__name__, "book_sync", f"{coin}: {exc}")
            self._books.pop(coin, None)
            return [_log("warning", f"{coin} l2 diff cannot be applied: {exc}", ts_init)], True
        problem = _check_book(*new_book)
        if problem:
            diag.count(__name__, "book_resync")
            diag.record_error(__name__, "book_sync", f"{coin}: {problem}")
            self._books.pop(coin, None)
            return [_log("warning", f"{coin} l2 book after diff: {problem}", ts_init)], True
        self._books[coin] = new_book
        self._book_time[coin] = time_ms
        if "book" not in self.channels or not deltas:
            return [], False
        sequence = self._next_sequence(coin)
        instrument = instrument_id(VENUE, coin)
        events: list[Event] = [
            BookDelta(
                ts_event=_ns(time_ms),
                ts_init=ts_init,
                instrument=instrument,
                side=side,
                price=price,
                size=size,
                sequence=sequence,
            )
            for side, price, size in deltas
        ]
        diag.gauge(__name__, "feed_lag_ns", ts_init - _ns(time_ms))
        return events, False

    @staticmethod
    def _apply_diff(
        book: tuple[list[BookLevel], list[BookLevel]], diff: Mapping[str, Any]
    ) -> tuple[list[tuple[Side, Decimal, Decimal]], tuple[list[BookLevel], list[BookLevel]]]:
        deltas: list[tuple[Side, Decimal, Decimal]] = []
        sides: list[list[BookLevel]] = []
        for index, (side, reverse) in enumerate(((Side.BUY, True), (Side.SELL, False))):
            previous = book[index]
            removed = diff["r"][index]
            if any(not isinstance(i, int) or not 0 <= i < len(previous) for i in removed):
                raise WireError(
                    f"removed index outside the previous book of {len(previous)} levels"
                )
            dropped = set(removed)
            kept = {lv.price: lv for i, lv in enumerate(previous) if i not in dropped}
            for i in removed:
                deltas.append((side, previous[i].price, Decimal(0)))
            for update in diff["l"][index]:
                price, size = dec(update["p"], "p"), dec(update["s"], "s")
                if size == 0:
                    raise WireError(f"level {price} added with size 0")
                if previous_level := kept.get(price):
                    if previous_level.size == size:
                        continue
                kept[price] = BookLevel(price=price, size=size)
                deltas.append((side, price, size))
            sides.append(sorted(kept.values(), key=lambda lv: lv.price, reverse=reverse))
        return deltas, (sides[0], sides[1])

    # ---------------------------------------------------------------------- quotes, trades
    def _bbo(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        if "quotes" not in self.channels:
            return []
        bid, ask = data["bbo"]
        event = QuoteTick(
            ts_event=_ns(data["time"]),
            ts_init=ts_init,
            instrument=instrument_id(VENUE, data["coin"]),
            bid=None if bid is None else dec(bid["px"], "px"),
            bid_size=Decimal(0) if bid is None else dec(bid["sz"], "sz"),
            ask=None if ask is None else dec(ask["px"], "px"),
            ask_size=Decimal(0) if ask is None else dec(ask["sz"], "sz"),
        )
        diag.gauge(__name__, "feed_lag_ns", ts_init - event.ts_event)
        return [event]

    def _trades(self, data: Sequence[Mapping[str, Any]], ts_init: int) -> list[Event]:
        if not data:
            return []
        coin = data[0]["coin"]
        is_snapshot = coin in self._snapshot_pending
        self._snapshot_pending.discard(coin)
        seen = self._seen.setdefault(coin, deque(maxlen=self._trade_memory))
        seen_set = self._seen_set.setdefault(coin, set())
        skip_all = is_snapshot and self.generation == 0
        out: list[Event] = []
        for trade in data:
            tid = int(trade["tid"])
            if tid in seen_set:
                diag.count(__name__, "trade_duplicates")
                continue
            if len(seen) == seen.maxlen:
                seen_set.discard(seen[0])
            seen.append(tid)
            seen_set.add(tid)
            event = TradeTick(  # decoded even when dropped, so a malformed history fails loudly
                ts_event=_ns(trade["time"]),
                ts_init=ts_init,
                instrument=instrument_id(VENUE, trade["coin"]),
                price=dec(trade["px"], "px"),
                size=dec(trade["sz"], "sz"),
                aggressor=_side(trade["side"]),
                trade_id=f"{trade['time']}:{tid}",
            )
            if skip_all:
                diag.count(__name__, "snapshot_trades_skipped")
                continue
            if "trades" not in self.channels:
                continue
            out.append(event)
        if out:
            diag.gauge(__name__, "feed_lag_ns", ts_init - out[-1].ts_event)
        return out

    def _asset_ctx(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        ctx = data["ctx"]
        if "funding" not in ctx:  # a spot context has no funding
            return []
        if "funding" not in self.channels:
            return []
        key = (ctx["funding"], ctx["markPx"], ctx["oraclePx"], ctx["openInterest"])
        if self._ctx.get(data["coin"]) == key:
            return []
        self._ctx[data["coin"]] = key
        return [decode_asset_ctx(data["coin"], ctx, ts_init)]


def decode_asset_ctx(coin: str, ctx: Mapping[str, Any], ts_init: int) -> FundingEvent:
    """``FundingEvent`` from a perpetuals asset context (websocket or ``metaAndAssetCtxs``).

    ``funding`` is the current hourly rate as a fraction; ``oraclePx`` is the index price.
    """
    try:
        return FundingEvent(
            ts_event=ts_init,
            ts_init=ts_init,
            instrument=instrument_id(VENUE, coin),
            rate=dec(ctx["funding"], "funding"),
            interval_ns=FUNDING_INTERVAL_NS,
            mark_price=dec(ctx["markPx"], "markPx"),
            index_price=dec(ctx["oraclePx"], "oraclePx"),
            open_interest=dec(ctx["openInterest"], "openInterest"),
            next_funding_ns=next_funding_ns(ts_init),
        )
    except (KeyError, TypeError) as exc:
        raise WireError(f"asset context of {coin}: missing field ({exc!r})") from None


# ---------------------------------------------------------------------------- info responses
def decode_book(data: Mapping[str, Any], ts_init: int, sequence: int = 0) -> BookSnapshot:
    """``BookSnapshot`` from an ``l2Book`` info response (same shape as the websocket data)."""
    try:
        bids, asks = _levels(data["levels"][0], "bid"), _levels(data["levels"][1], "ask")
        problem = _check_book(bids, asks)
        if problem:
            raise WireError(f"{data['coin']}: {problem}")
        return BookSnapshot(
            ts_event=_ns(data["time"]),
            ts_init=ts_init,
            instrument=instrument_id(VENUE, data["coin"]),
            bids=bids,
            asks=asks,
            sequence=sequence,
        )
    except (KeyError, TypeError, IndexError) as exc:
        raise WireError(f"l2Book: unexpected payload ({exc!r})") from None


@dataclass(frozen=True, slots=True)
class Candle:
    coin: str
    interval: str
    open_ms: int
    close_ms: int  # the first millisecond after the candle (``T`` + 1)
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal  # base units


def decode_candles(rows: Sequence[Mapping[str, Any]]) -> list[Candle]:
    """``candleSnapshot`` rows, oldest first.  ``T`` is the last millisecond of the candle."""
    try:
        return [
            Candle(
                coin=str(r["s"]),
                interval=str(r["i"]),
                open_ms=int(r["t"]),
                close_ms=int(r["T"]) + 1,
                open=dec(r["o"], "o"),
                high=dec(r["h"], "h"),
                low=dec(r["l"], "l"),
                close=dec(r["c"], "c"),
                volume=dec(r["v"], "v"),
            )
            for r in rows
        ]
    except (KeyError, TypeError) as exc:
        raise WireError(f"candleSnapshot: unexpected row ({exc!r})") from None


def decode_funding_history(
    coin: str, rows: Sequence[Mapping[str, Any]], ts_init: int
) -> list[FundingEvent]:
    """Settled hourly rates of ``fundingHistory`` (``time`` is the settlement time)."""
    try:
        return [
            FundingEvent(
                ts_event=_ns(r["time"]),
                ts_init=ts_init,
                instrument=instrument_id(VENUE, coin),
                rate=dec(r["fundingRate"], "fundingRate"),
                interval_ns=FUNDING_INTERVAL_NS,
                settled=True,
            )
            for r in rows
        ]
    except (KeyError, TypeError) as exc:
        raise WireError(f"fundingHistory: unexpected row ({exc!r})") from None


def decode_account(state: Mapping[str, Any], ts_init: int) -> AccountEvent:
    """``AccountEvent`` (USDC) from ``clearinghouseState``.

    ``equity`` is ``marginSummary.accountValue``; ``cash`` is the wallet balance, equity less the
    open positions' unrealised PnL; ``buying_power`` is ``withdrawable``; ``margin_used`` is
    ``totalMarginUsed``.
    """
    try:
        summary = state["marginSummary"]
        equity = dec(summary["accountValue"], "accountValue")
        unrealised = sum(
            (dec(p["position"]["unrealizedPnl"], "unrealizedPnl") for p in state["assetPositions"]),
            Decimal(0),
        )
        return AccountEvent(
            ts_event=_ns(state["time"]) if "time" in state else ts_init,
            ts_init=ts_init,
            currency="USDC",
            cash=equity - unrealised,
            equity=equity,
            buying_power=dec(state["withdrawable"], "withdrawable"),
            margin_used=dec(summary["totalMarginUsed"], "totalMarginUsed"),
        )
    except (KeyError, TypeError) as exc:
        raise WireError(f"clearinghouseState: unexpected payload ({exc!r})") from None


def decode_positions(state: Mapping[str, Any], ts_init: int) -> list[PositionEvent]:
    """Open perpetual positions of ``clearinghouseState``; ``quantity`` is the signed ``szi``.

    ``settled`` equals ``quantity`` (no settlement lag) and ``realized_pnl`` is 0: the state
    carries no realised PnL (fills carry ``closedPnl``).
    """
    out: list[PositionEvent] = []
    try:
        ts_event = _ns(state["time"]) if "time" in state else ts_init
        for entry in state["assetPositions"]:
            position = entry["position"]
            size = dec(position["szi"], "szi")
            if size == 0:
                continue
            out.append(
                PositionEvent(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, position["coin"]),
                    quantity=size,
                    average_price=dec(position["entryPx"], "entryPx"),
                    settled=size,
                )
            )
    except (KeyError, TypeError) as exc:
        raise WireError(f"clearinghouseState: unexpected position ({exc!r})") from None
    return out


# --------------------------------------------------------------------- orders and user stream
class OrderIndex:
    """Maps between VietQuant client order ids, Hyperliquid ``cloid`` and exchange ``oid``.

    ``cloid_for`` registers an id when an order is built; ``bind_oid`` records the ``oid`` the
    exchange assigned.  An event for an order this index does not know falls back to the
    ``cloid`` text (placed by another process) or the ``oid``.

    :meth:`retire` is called when an order finished: its ids stay resolvable for the ``keep``
    most recent finished orders (a fill can trail the cancel report), then they are forgotten,
    so the maps do not grow for the life of the process.
    """

    def __init__(self, keep: int = 2000) -> None:
        self._client_by_cloid: dict[str, str] = {}
        self._client_by_oid: dict[int, str] = {}
        self._oid_of: dict[str, int] = {}
        self._finished: OrderedDict[str, None] = OrderedDict()
        self._keep = keep

    def register(self, client_order_id: str) -> str:
        cloid = cloid_for(client_order_id)
        self._client_by_cloid[cloid] = client_order_id
        return cloid

    def bind_oid(self, oid: int, client_order_id: str) -> None:
        self._client_by_oid[int(oid)] = client_order_id
        self._oid_of[client_order_id] = int(oid)

    def retire(self, client_order_id: str) -> None:
        """The order finished: forget its ids once ``keep`` newer orders have finished."""
        self._finished[client_order_id] = None
        self._finished.move_to_end(client_order_id)
        while len(self._finished) > self._keep:
            old = self._finished.popitem(last=False)[0]
            self._client_by_cloid.pop(cloid_for(old), None)
            oid = self._oid_of.pop(old, None)
            if oid is not None:
                self._client_by_oid.pop(oid, None)

    @property
    def size(self) -> int:
        """Ids currently remembered (cloid and oid entries)."""
        return len(self._client_by_cloid) + len(self._client_by_oid)

    def resolve(self, cloid: str | None, oid: int | None) -> str | None:
        """The client order id of an order seen on the wire, or ``None`` if it is not known."""
        if cloid:
            known = self._client_by_cloid.get(cloid.lower())
            if known is not None:
                return known
        if oid is not None:
            return self._client_by_oid.get(int(oid))
        return None

    def fallback(self, cloid: str | None, oid: int | None) -> str:
        return (cloid or "").lower() or str(oid)


_CANCEL_STATUSES = frozenset(
    {
        "canceled", "marginCanceled", "vaultWithdrawalCanceled", "openInterestCapCanceled",
        "selfTradeCanceled", "reduceOnlyCanceled", "siblingFilledCanceled", "delistedCanceled",
        "liquidatedCanceled", "scheduledCancel",
    }
)  # fmt: skip
#: Statuses (info endpoint, order status by oid) of orders ended by their own conditions:
#: ``OrderEvent.reason_code``.  ``iocCancelRejected`` is left out: an ``Ioc`` order may be a
#: market order, which this adapter sends as an IOC limit.
_ANSWER_STATUSES = {"badAloPxRejected": WOULD_TAKE, "selfTradeCanceled": SELF_TRADE}
#: Per-order errors (exchange endpoint, "Error responses"): ``BadAloPx`` and ``IocCancel``.
_BAD_ALO_PX = "Post only order would have immediately matched"
_IOC_CANCEL = "Order could not immediately match against any resting orders"


def error_answer(error: str, tif: str, order_type: str) -> str:
    """``OrderEvent.reason_code`` of the per-order ``error`` of an order sent with ``tif``
    (``Alo``, ``Ioc``, ``Gtc``): a post-only order that would have matched, or an IOC limit order
    with nothing to match at its price.  ``""`` for every other error."""
    if tif == "Alo" and error.startswith(_BAD_ALO_PX):
        return WOULD_TAKE
    if tif == "Ioc" and order_type == "limit" and error.startswith(_IOC_CANCEL):
        return NO_MATCH
    return ""


def order_state(status: str, size: Decimal, original: Decimal) -> OrderState | None:
    """``OrderState`` of an ``orderUpdates`` / ``orderStatus`` status string; ``None`` if the
    status is not one of the documented ones."""
    if status == "open":
        return OrderState.PARTIALLY_FILLED if size < original else OrderState.ACCEPTED
    if status == "filled":
        return OrderState.FILLED
    if status == "triggered":
        return OrderState.TRIGGERED
    if status in _CANCEL_STATUSES or status.endswith("Canceled"):
        return OrderState.CANCELED
    if status == "rejected" or status.endswith("Rejected"):
        return OrderState.REJECTED
    return None


def decode_order_update(
    item: Mapping[str, Any], ts_init: int, index: OrderIndex
) -> OrderEvent | LogEvent:
    """``OrderEvent`` from a ``WsOrder`` (``{order, status, statusTimestamp}``).

    ``quantity`` is ``origSz`` and ``filled`` is ``origSz - sz`` (``sz`` is what remains).  A
    status outside the documented list becomes a warning ``LogEvent``.
    """
    try:
        order = item["order"]
        status = str(item["status"])
        size, original = dec(order["sz"], "sz"), dec(order["origSz"], "origSz")
        oid = int(order["oid"])
        cloid = order.get("cloid")
        client = index.resolve(cloid, oid)
        if client is None:
            client = index.fallback(cloid, oid)
        else:
            index.bind_oid(oid, client)
        state = order_state(status, size, original)
        ts_event = _ns(item.get("statusTimestamp", order.get("timestamp", 0))) or ts_init
        if state is None:
            return _log("warning", f"unknown order status {status!r}", ts_init, oid=oid)
        return OrderEvent(
            ts_event=ts_event,
            ts_init=ts_init,
            client_order_id=client,
            instrument=instrument_id(VENUE, order["coin"]),
            state=state,
            side=_side(order["side"]),
            quantity=original,
            order_type="limit",
            price=dec(order["limitPx"], "limitPx"),
            filled=original - size,
            venue_order_id=str(oid),
            reason=status if state in (OrderState.CANCELED, OrderState.REJECTED) else "",
            reason_code=_ANSWER_STATUSES.get(status, ""),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise WireError(f"order update: unexpected shape ({exc!r})") from None


def decode_open_orders(
    rows: Sequence[Mapping[str, Any]], ts_init: int, index: OrderIndex
) -> list[OrderEvent]:
    """Open orders of ``frontendOpenOrders`` as ``OrderEvent`` snapshots (``ACCEPTED`` or
    ``PARTIALLY_FILLED``)."""
    out: list[OrderEvent] = []
    try:
        for row in rows:
            size, original = dec(row["sz"], "sz"), dec(row["origSz"], "origSz")
            oid, cloid = int(row["oid"]), row.get("cloid")
            client = index.resolve(cloid, oid)
            if client is None:
                client = index.fallback(cloid, oid)
            else:
                index.bind_oid(oid, client)
            trigger = bool(row.get("isTrigger"))
            out.append(
                OrderEvent(
                    ts_event=_ns(row["timestamp"]),
                    ts_init=ts_init,
                    client_order_id=client,
                    instrument=instrument_id(VENUE, row["coin"]),
                    state=OrderState.PARTIALLY_FILLED if size < original else OrderState.ACCEPTED,
                    side=_side(row["side"]),
                    quantity=original,
                    order_type=str(row.get("orderType", "Limit")).lower() if trigger else "limit",
                    price=dec(row["limitPx"], "limitPx"),
                    filled=original - size,
                    venue_order_id=str(oid),
                    trigger_price=dec(row["triggerPx"], "triggerPx") if trigger else None,
                )
            )
    except (KeyError, TypeError) as exc:
        raise WireError(f"frontendOpenOrders: unexpected row ({exc!r})") from None
    return out


def decode_fill(fill: Mapping[str, Any], client_order_id: str, ts_init: int) -> FillEvent:
    """``FillEvent`` from a ``WsFill``.  ``fee`` is the exchange's, negative for a rebate;
    ``liquidity`` is ``taker`` when the order ``crossed`` the spread."""
    try:
        return FillEvent(
            ts_event=_ns(fill["time"]),
            ts_init=ts_init,
            client_order_id=client_order_id,
            instrument=instrument_id(VENUE, fill["coin"]),
            side=_side(fill["side"]),
            price=dec(fill["px"], "px"),
            quantity=dec(fill["sz"], "sz"),
            fee=dec(fill["fee"], "fee"),
            liquidity="taker" if fill["crossed"] else "maker",
            trade_id=str(fill["tid"]),
        )
    except (KeyError, TypeError) as exc:
        raise WireError(f"fill: unexpected shape ({exc!r})") from None


class HyperliquidUserFeed:
    """Decoder of the ``orderUpdates`` and ``userFills`` streams of one account (pure).

    A fill is matched to its order by ``cloid`` when the message has one and otherwise by the
    ``oid`` the shell bound from the order response.  A fill whose order is not known yet is
    parked and released by :meth:`bind` (the response to the order request may arrive after the
    fill); :meth:`expire` releases the rest under the ``oid`` text after ``max_age_ns``.

    The first ``userFills`` message of a subscription is a snapshot (``isSnapshot``): on the
    first connection its fills are remembered but not emitted (they are history); after a
    reconnect the ones not seen before are emitted, which recovers what was missed.
    """

    def __init__(self, index: OrderIndex, *, fill_memory: int = 20000) -> None:
        self.index = index
        self.generation = 0
        self._seen: deque[int] = deque(maxlen=fill_memory)
        self._seen_set: set[int] = set()
        self._parked: dict[int, list[tuple[Mapping[str, Any], int]]] = {}

    def reset(self) -> None:
        self.generation += 1

    def feed(self, message: Mapping[str, Any], ts_init: int) -> list[Event]:
        channel = message.get("channel")
        try:
            with _DECODE:
                if channel == "orderUpdates":
                    out: list[Event] = []
                    for item in message["data"]:
                        event = decode_order_update(item, ts_init, self.index)
                        out.append(event)
                        if isinstance(event, OrderEvent):
                            out.extend(
                                self._release(int(item["order"]["oid"]), event.client_order_id)
                            )
                    return out
                if channel == "userFills":
                    data = message["data"]
                    history = bool(data.get("isSnapshot")) and self.generation == 0
                    return self._fills(data["fills"], ts_init, history)
                if channel == "error":
                    raise WireError(f"hyperliquid refused the request: {message.get('data')}")
        except (KeyError, TypeError, AttributeError) as exc:
            raise WireError(f"malformed {channel} message ({exc!r})") from None
        return []

    def bind(self, oid: int, client_order_id: str) -> list[Event]:
        """Record the ``oid`` of an order and release the fills that were waiting for it."""
        self.index.bind_oid(oid, client_order_id)
        return self._release(oid, client_order_id)

    def expire(self, ts_init: int, max_age_ns: int) -> list[Event]:
        """Release parked fills older than ``max_age_ns`` under the ``oid`` text."""
        out: list[Event] = []
        for oid in list(self._parked):
            rows = self._parked[oid]
            if rows and ts_init - rows[0][1] >= max_age_ns:
                out.append(
                    _log(
                        "warning",
                        f"fills of oid {oid} matched no order of this process",
                        ts_init,
                        oid=oid,
                    )
                )
                out.extend(self._release(oid, str(oid)))
        return out

    def _release(self, oid: int, client_order_id: str) -> list[Event]:
        rows = self._parked.pop(oid, [])
        return [decode_fill(fill, client_order_id, seen_at) for fill, seen_at in rows]

    def _fills(
        self, fills: Sequence[Mapping[str, Any]], ts_init: int, history: bool
    ) -> list[Event]:
        out: list[Event] = []
        for fill in fills:
            tid = int(fill["tid"])
            if tid in self._seen_set:
                diag.count(__name__, "fill_duplicates")
                continue
            if len(self._seen) == self._seen.maxlen:
                self._seen_set.discard(self._seen[0])
            self._seen.append(tid)
            self._seen_set.add(tid)
            oid = int(fill["oid"])
            cloid = fill.get("cloid")
            client = self.index.resolve(cloid, oid)
            if client is None and cloid:
                client = self.index.fallback(cloid, oid)  # an order of another process or run
            if history:
                decode_fill(fill, client or "", ts_init)  # validate, then drop: it is history
                continue
            if client is None:
                self._parked.setdefault(oid, []).append((fill, ts_init))
                continue
            out.append(decode_fill(fill, client, ts_init))
        return out


# ----------------------------------------------------------------------- exchange responses
@dataclass(frozen=True, slots=True)
class OrderResult:
    """Outcome of one order of an ``order`` action.

    ``kind`` is ``resting`` (on the book), ``filled`` (``total_size`` at ``average_price``),
    ``waiting`` (a trigger order not yet triggered) or ``error`` (``error`` is the exchange's
    text, for example ``"Order must have minimum value of $10."``).
    """

    kind: str
    oid: int | None = None
    error: str = ""
    total_size: Decimal | None = None
    average_price: Decimal | None = None


def _statuses(response: Mapping[str, Any], kind: str) -> list[Any]:
    if response.get("status") != "ok":
        raise WireError(f"exchange refused the {kind} action: {response.get('response')}")
    try:
        body = response["response"]
        if body["type"] != kind:
            raise WireError(f"expected a {kind} response, got {body['type']!r}")
        return list(body["data"]["statuses"])
    except (KeyError, TypeError) as exc:
        raise WireError(f"{kind} response: unexpected shape ({exc!r})") from None


def parse_order_response(response: Mapping[str, Any], count: int) -> list[OrderResult]:
    """Per-order results of the response to an ``order`` action with ``count`` orders."""
    statuses = _statuses(response, "order")
    if len(statuses) != count:
        raise WireError(f"order response has {len(statuses)} statuses for {count} orders")
    out: list[OrderResult] = []
    for status in statuses:
        if isinstance(status, str):
            out.append(OrderResult("waiting"))
        elif "resting" in status:
            out.append(OrderResult("resting", oid=int(status["resting"]["oid"])))
        elif "filled" in status:
            filled = status["filled"]
            out.append(
                OrderResult(
                    "filled",
                    oid=int(filled["oid"]),
                    total_size=dec(filled["totalSz"], "totalSz"),
                    average_price=dec(filled["avgPx"], "avgPx"),
                )
            )
        elif "error" in status:
            out.append(OrderResult("error", error=str(status["error"])))
        else:
            raise WireError(f"unknown order status {status!r}")
    return out


def parse_cancel_response(response: Mapping[str, Any], count: int) -> list[str]:
    """Per-cancel error texts of a ``cancel`` / ``cancelByCloid`` response; ``""`` is success."""
    statuses = _statuses(response, "cancel")
    if len(statuses) != count:
        raise WireError(f"cancel response has {len(statuses)} statuses for {count} cancels")
    return ["" if s == "success" else str(s.get("error", s)) for s in statuses]


# --------------------------------------------------------------------------------- selftest
# Published vectors of the SDK test suite (tests/signing_test.py), private key
# 0x0123456789012345678901234567890123456789012345678901234567890123.
_SDK_KEY = "0x0123456789012345678901234567890123456789012345678901234567890123"
_SDK_DUMMY = {"type": "dummy", "num": 100000000000}  # float_to_int_for_hashing(1000)
_SDK_ORDER_HASH = "0x0fcbeda5ae3c4950a548021552a4fea2226858c4453571bf3f24ba017eac2908"
_SELFTEST_BOOK = {
    "channel": "l2Book",
    "data": {
        "coin": "BTC",
        "time": 1700000000000,
        "levels": [
            [{"px": "100.0", "sz": "2.0", "n": 1}, {"px": "99.0", "sz": "1.0", "n": 2}],
            [{"px": "101.0", "sz": "3.0", "n": 1}],
        ],
    },
}


def selftest() -> list[str]:
    """Offline checks of the sans-IO core against known vectors; returns the problems."""
    problems: list[str] = []

    def check(name: str, ok: bool) -> None:
        if not ok:
            problems.append(name)

    check(
        "keccak256('abc')",
        eth_sign.keccak256(b"abc").hex()
        == ("4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"),
    )
    check(
        "msgpack of the SDK dummy action",
        pack(_SDK_DUMMY) == bytes.fromhex("82a474797065a564756d6d79a36e756dcf000000174876e800"),
    )
    signature = sign_l1_action(_SDK_KEY, _SDK_DUMMY, 0, mainnet=True)
    check(
        "L1 signature of the SDK dummy action (mainnet)",
        signature["r"] == "0x53749d5b30552aeb2fca34b530185976545bb22d0b3ce6f62e31be961a59298"
        and signature["s"] == "0x755c40ba9bf05223521753995abb2f73ab3229be8ec921f350cb447e384d8ed8"
        and signature["v"] == 27,
    )
    check(
        "signer recovery",
        recover_l1_signer(_SDK_DUMMY, 0, signature, mainnet=True) == eth_sign.address_of(_SDK_KEY),
    )
    order = order_action(
        [order_wire(4, True, Decimal("1670.1"), Decimal("0.0147"), tif="Ioc", reduce_only=False)]
    )
    check(
        "SDK order action hash (phantom agent connectionId)",
        "0x" + action_hash(order, 1677777606040).hex() == _SDK_ORDER_HASH,
    )
    feed = HyperliquidFeed(("book",))
    events, resync = feed.feed(_SELFTEST_BOOK, 1700000000500000000)
    book = events[0] if events else None
    check(
        "l2Book decodes to a two-sided BookSnapshot",
        not resync
        and isinstance(book, BookSnapshot)
        and book.bids[0].price == Decimal("100.0")
        and book.asks[0].size == Decimal("3.0")
        and book.ts_event == 1700000000000 * _NS_PER_MS,
    )
    crossed = json.loads(json.dumps(_SELFTEST_BOOK))
    crossed["data"]["levels"][1][0]["px"] = "100.0"
    check("a crossed book asks for a resync", HyperliquidFeed(("book",)).feed(crossed, 0)[1])
    check(
        "price rule: 5 significant figures and 6 - szDecimals decimals",
        price_error(Decimal("1234.5"), 5) is None
        and price_error(Decimal("1234.56"), 5) is not None
        and price_error(Decimal("123456"), 5) is None
        and price_error(Decimal("0.001234"), 0) is None
        and price_error(Decimal("0.0012345"), 0) is not None
        and price_error(Decimal("0.01234"), 1) is None
        and price_error(Decimal("0.012345"), 1) is not None,
    )
    check("decimal_to_wire drops trailing zeros", decimal_to_wire(Decimal("47041.0")) == "47041")
    return problems
