"""TradingView-style webhook intake for a trading node.

A charting platform posts a JSON alert; :class:`WebhookIntake` authenticates and validates it and
:class:`WebhookStrategy` turns an accepted alert into an order (or hands it to your callback as a
signal).  An alert never reaches the venue except through ``Strategy.submit``, so the risk
engine's checks (limits, sessions, kill switch, protections) apply to it exactly as to any other
order; the intake only adds its own gates in front.

Alert body (a JSON object)::

    {"symbol": "AAA", "side": "buy", "qty": "100", "type": "market", "id": "a1b2",
     "ts": 1767225600}

* ``symbol`` -- a symbol (``AAA``, resolved with the strategy's ``venue``) or an instrument id
  (``HOSE:AAA``); required.
* ``side`` -- ``buy`` or ``sell``; required with ``qty``, optional with ``target_percent``.
* ``qty`` or ``target_percent`` -- exactly one.  ``qty`` is a number of shares/contracts;
  ``target_percent`` is the wanted position value as a percent of account equity (negative = short;
  with ``side`` the sign is taken from it), turned into the quantity that gets there, rounded down
  to the board lot.
* ``type`` -- ``market`` (default) or ``limit``; ``price`` is required for ``limit`` and is the
  sizing price of a ``target_percent`` alert (else the last price).
* ``id`` -- the idempotency key (``[A-Za-z0-9_.:-]{1,64}``); without it the SHA-256 of the body.
* ``ts`` -- when the alert was made: epoch seconds, milliseconds, microseconds or nanoseconds, or
  an ISO-8601 time with an offset (TradingView's ``{{timenow}}``).  Required unless
  ``require_timestamp=False``.
* ``tif``, ``tag`` -- optional time in force and a free label.
* ``secret`` -- the shared secret, in ``mode="secret"`` only.

Authentication (``mode``): ``"hmac"`` (default) expects ``hex(HMAC-SHA256(secret, raw body))`` in
the signature header (a leading ``sha256=`` is accepted); ``"secret"`` expects the secret in the
body's ``secret`` field, for senders that cannot sign (TradingView cannot).  Both compare in
constant time.  A shared secret travels with every alert: only send it over HTTPS.

Gates, in order: body size, JSON, authentication, rate limit (``rate_limit=(count, seconds)``
over authenticated requests), field validation, the timestamp window (``window_s``, both
directions: a stale or future alert is refused), ``allow_symbols``, ``max_qty`` /
``max_target_percent``, idempotency (a key seen inside the window is refused).  Every refusal
carries an HTTP-style ``status`` and a stable ``code`` (:class:`WebhookError`).

Limits / not modelled: the idempotency store lives in memory (a restart forgets it, so a replay
older than the restart but inside the window is accepted again); without timestamps
(``require_timestamp=False``) a key only blocks replays for ``window_s`` after it was first
seen; the server route that feeds :meth:`WebhookStrategy.ingest` is not part of this module.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from queue import Empty, SimpleQueue
from typing import Any

from vietquant.backtest.executors import board_quantity
from vietquant.core.domain import Side, to_ns
from vietquant.runtime.clock import LiveClock
from vietquant.runtime.events import TimerEvent, split_instrument
from vietquant.runtime.strategy import Strategy, to_decimal

_ZERO = Decimal(0)
_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_FIELDS = frozenset(
    {"symbol", "side", "qty", "target_percent", "type", "price", "id", "ts", "tif", "tag", "secret"}
)
_NS = 1_000_000_000
_MIN_SECRET = 16
_MAX_EXPONENT = 24  # alert numbers lie within 1e-24 .. 1e25


class WebhookError(Exception):
    """An alert was refused: ``status`` (HTTP-style), ``code`` (stable) and a readable
    ``message`` that never contains the secret."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class Alert:
    """A validated alert.  ``ts_ns`` is ``None`` only when timestamps are not required."""

    symbol: str
    side: Side | None
    quantity: Decimal | None
    target_percent: Decimal | None
    order_type: str
    price: Decimal | None
    key: str
    ts_ns: int | None
    tif: str = "day"
    tag: str = ""


@dataclass(frozen=True, slots=True)
class WebhookResponse:
    """What :meth:`WebhookStrategy.ingest` answers: an HTTP-style ``status`` (200 accepted),
    a stable ``code`` and a message; ``key`` is the alert's idempotency key when known."""

    status: int
    code: str
    message: str = ""
    key: str = ""

    @property
    def accepted(self) -> bool:
        return self.status == 200

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "code": self.code, "message": self.message, "key": self.key}


@dataclass(frozen=True, slots=True)
class AlertRecord:
    """The fate of one accepted alert after dispatch: ``outcome`` is ``order`` (``order_id`` set;
    the risk engine and venue may still reject it, see the order's events), ``signal`` (handed to
    ``on_alert``), ``no_change`` (a target already met) or ``refused`` (``reason``)."""

    alert: Alert
    instrument: str
    outcome: str
    order_id: str = ""
    reason: str = ""


def _secret_bytes(secret: str | bytes) -> bytes:
    raw = secret.encode() if isinstance(secret, str) else bytes(secret)
    if len(raw) < _MIN_SECRET:
        raise ValueError(f"secret must be at least {_MIN_SECRET} characters")
    return raw


def sign(secret: str | bytes, body: bytes | str) -> str:
    """``hex(HMAC-SHA256(secret, body))``: the signature a sender attaches in ``mode="hmac"``."""
    data = body.encode() if isinstance(body, str) else body
    return hmac.new(_secret_bytes(secret), data, hashlib.sha256).hexdigest()


class WebhookIntake:
    """Authenticate, validate and de-duplicate alerts (see the module docstring).

    ``secret`` (>= 16 characters); ``mode`` ``"hmac"`` or ``"secret"``; ``allow_symbols`` (symbols
    or instrument ids; ``None`` allows any); ``max_qty`` / ``max_target_percent`` caps;
    ``rate_limit=(count, seconds)``; ``window_s`` the replay window; ``require_timestamp``;
    ``max_body_bytes``; ``max_keys`` the idempotency store size (a full store refuses new alerts
    rather than forgetting keys).  ``check`` is thread-safe."""

    def __init__(
        self,
        secret: str | bytes,
        *,
        mode: str = "hmac",
        allow_symbols: Collection[str] | None = None,
        max_qty: Decimal | int | str | None = None,
        max_target_percent: Decimal | int | str | None = None,
        rate_limit: tuple[int, float] | None = None,
        window_s: float = 300.0,
        require_timestamp: bool = True,
        max_body_bytes: int = 16_384,
        max_keys: int = 100_000,
    ) -> None:
        self._secret = _secret_bytes(secret)
        if mode not in ("hmac", "secret"):
            raise ValueError("mode must be 'hmac' or 'secret'")
        self.mode = mode
        self.allow_symbols = None if allow_symbols is None else frozenset(allow_symbols)
        self.max_qty = None if max_qty is None else _positive(max_qty, "max_qty")
        self.max_target_percent = (
            None
            if max_target_percent is None
            else _positive(max_target_percent, "max_target_percent")
        )
        if rate_limit is not None:
            count, seconds = rate_limit
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("rate_limit count must be a positive integer")
            if not seconds > 0:
                raise ValueError("rate_limit seconds must be positive")
        self.rate_limit = rate_limit
        if not window_s > 0:
            raise ValueError("window_s must be positive")
        self.window_ns = int(window_s * _NS)
        self.require_timestamp = bool(require_timestamp)
        if max_body_bytes < 1 or max_keys < 1:
            raise ValueError("max_body_bytes and max_keys must be positive")
        self.max_body_bytes = max_body_bytes
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._keys: OrderedDict[str, int] = OrderedDict()  # key -> expiry (ns)
        self._hits: deque[int] = deque()
        self.stats: dict[str, int] = {}

    # -- public ----------------------------------------------------------------------------

    def check(
        self,
        body: bytes | str,
        signature: str | None = None,
        *,
        now_ns: int | None = None,
    ) -> Alert:
        """Return the validated :class:`Alert` or raise :class:`WebhookError`.  Accepting an alert
        records its key, so the same alert is refused the next time."""
        try:
            alert = self._check(body, signature, time.time_ns() if now_ns is None else now_ns)
        except WebhookError as exc:
            self._count(exc.code)
            raise
        self._count("accepted")
        return alert

    # -- internals -------------------------------------------------------------------------

    def permits(self, name: str) -> bool:
        """Whether ``allow_symbols`` admits ``name``: a bare symbol entry admits that symbol on
        any venue, an instrument-id entry (``HOSE:AAA``) that instrument (and, for a bare alert
        symbol not yet resolved to a venue, the symbol)."""
        allow = self.allow_symbols
        if allow is None or name in allow:
            return True
        if ":" in name:
            return name.split(":", 1)[1] in allow
        return any(entry.split(":", 1)[-1] == name for entry in allow)

    def _count(self, code: str) -> None:
        with self._lock:
            self.stats[code] = self.stats.get(code, 0) + 1

    def _check(self, body: bytes | str, signature: str | None, now: int) -> Alert:
        raw = body.encode() if isinstance(body, str) else bytes(body)
        if len(raw) > self.max_body_bytes:
            raise WebhookError(413, "body_too_large", f"body exceeds {self.max_body_bytes} bytes")
        try:
            payload = json.loads(raw, parse_float=Decimal)
        except (ValueError, RecursionError):
            raise WebhookError(400, "bad_json", "the body is not valid JSON") from None
        if not isinstance(payload, dict):
            raise WebhookError(400, "bad_json", "the alert must be a JSON object")
        self._authenticate(raw, payload, signature)
        self._rate(now)
        data = {k: v for k, v in payload.items() if k != "secret"}
        unknown = sorted(set(data) - _FIELDS)
        if unknown:
            raise WebhookError(422, "unknown_field", f"unknown fields {unknown}")
        alert = self._validate(data, raw, now)
        self._admit(alert, now)
        return alert

    def _authenticate(self, raw: bytes, payload: dict, signature: str | None) -> None:
        if self.mode == "hmac":
            if not signature:
                raise WebhookError(401, "missing_signature", "the signature is missing")
            given = signature.strip()
            if given.lower().startswith("sha256="):
                given = given[7:]
            expected = hmac.new(self._secret, raw, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(given.lower().encode(), expected.encode()):
                raise WebhookError(401, "bad_signature", "the signature does not match")
            return
        given_secret = payload.get("secret")
        if not isinstance(given_secret, str) or not hmac.compare_digest(
            given_secret.encode(), self._secret
        ):
            raise WebhookError(401, "bad_secret", "the shared secret is missing or wrong")

    def _rate(self, now: int) -> None:
        if self.rate_limit is None:
            return
        count, seconds = self.rate_limit
        horizon = now - int(seconds * _NS)
        with self._lock:
            hits = self._hits
            while hits and hits[0] <= horizon:
                hits.popleft()
            if len(hits) >= count:
                raise WebhookError(
                    429, "rate_limited", f"more than {count} alerts in {seconds:g} s"
                )
            hits.append(now)

    def _validate(self, data: dict, raw: bytes, now: int) -> Alert:
        symbol = data.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip():
            raise WebhookError(422, "bad_symbol", "symbol must be a nonempty string")
        side = _side(data.get("side"))
        has_qty, has_pct = "qty" in data, "target_percent" in data
        if has_qty == has_pct:
            raise WebhookError(422, "bad_size", "give exactly one of qty and target_percent")
        quantity = target = None
        if has_qty:
            if side is None:
                raise WebhookError(422, "bad_side", "side is required with qty")
            quantity = _number(data["qty"], "qty")
            if not quantity > 0:
                raise WebhookError(422, "bad_qty", "qty must be positive")
        else:
            target = _number(data["target_percent"], "target_percent")
            if side is not None:
                target = abs(target) * side.sign
        order_type = str(data.get("type", "market")).lower()
        if order_type not in ("market", "limit"):
            raise WebhookError(422, "bad_type", "type must be 'market' or 'limit'")
        price = None
        if "price" in data:
            price = _number(data["price"], "price")
            if not price > 0:
                raise WebhookError(422, "bad_price", "price must be positive")
        if order_type == "limit" and price is None:
            raise WebhookError(422, "bad_price", "a limit alert needs price")
        tif = data.get("tif", "day")
        tag = data.get("tag", "")
        if not isinstance(tif, str) or not isinstance(tag, str) or len(tag) > 64:
            raise WebhookError(422, "bad_field", "tif and tag must be short strings")
        ts_ns = self._timestamp(data.get("ts"), now)
        key = data.get("id")
        if key is None:
            key = hashlib.sha256(raw).hexdigest()
        elif not isinstance(key, str) or _KEY.fullmatch(key) is None:
            raise WebhookError(422, "bad_id", "id must match [A-Za-z0-9_.:-]{1,64}")
        if not self.permits(symbol):
            raise WebhookError(403, "symbol_not_allowed", f"{symbol} is not allowed")
        if self.max_qty is not None and quantity is not None and quantity > self.max_qty:
            raise WebhookError(422, "qty_too_large", f"qty exceeds max_qty {self.max_qty}")
        if (
            self.max_target_percent is not None
            and target is not None
            and abs(target) > self.max_target_percent
        ):
            raise WebhookError(
                422, "target_too_large", f"target_percent exceeds {self.max_target_percent}"
            )
        return Alert(symbol, side, quantity, target, order_type, price, key, ts_ns, tif, tag)

    def _timestamp(self, value: Any, now: int) -> int | None:
        if value is None:
            if self.require_timestamp:
                raise WebhookError(422, "missing_timestamp", "ts is required")
            return None
        ts_ns = _to_ns(value)
        if abs(now - ts_ns) > self.window_ns:
            raise WebhookError(
                409,
                "stale_timestamp",
                f"ts is more than {self.window_ns / _NS:g} s from the server clock",
            )
        return ts_ns

    def _admit(self, alert: Alert, now: int) -> None:
        with self._lock:
            keys = self._keys
            for key in [k for k, expiry in keys.items() if expiry <= now]:
                del keys[key]
            if alert.key in keys:
                raise WebhookError(409, "duplicate", f"alert {alert.key} was already accepted")
            if len(keys) >= self.max_keys:
                raise WebhookError(503, "store_full", "the idempotency store is full")
            base = alert.ts_ns if alert.ts_ns is not None else now
            keys[alert.key] = max(base, now) + self.window_ns


def _positive(value: Any, name: str) -> Decimal:
    out = to_decimal(value, name)
    if not out > 0:
        raise ValueError(f"{name} must be positive")
    return out


def _side(value: Any) -> Side | None:
    if value is None:
        return None
    try:
        return Side(str(value).lower())
    except ValueError:
        raise WebhookError(422, "bad_side", "side must be 'buy' or 'sell'") from None


def _number(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, int | Decimal | str):
        raise WebhookError(422, f"bad_{name}", f"{name} must be a number")
    try:
        out = Decimal(value) if not isinstance(value, Decimal) else value
    except InvalidOperation:
        raise WebhookError(422, f"bad_{name}", f"{name} must be a number") from None
    if not out.is_finite():
        raise WebhookError(422, f"bad_{name}", f"{name} must be finite")
    if out and not -_MAX_EXPONENT <= out.adjusted() <= _MAX_EXPONENT:
        # a 1e999999 quantity would overflow Decimal arithmetic inside the node's risk checks
        raise WebhookError(422, f"bad_{name}", f"{name} is out of range")
    return out


def _to_ns(value: Any) -> int:
    """Epoch s / ms / us / ns (a number or numeric string) or an ISO-8601 time with an offset."""
    if isinstance(value, bool):
        raise WebhookError(422, "bad_timestamp", "ts must be an epoch number or ISO-8601 time")
    text = value if isinstance(value, str) else None
    number: Decimal | None = None
    if text is None and isinstance(value, int | Decimal):
        number = Decimal(value)
    elif text is not None:
        try:
            number = Decimal(text)
        except InvalidOperation:
            number = None
    if number is not None:
        if not number.is_finite() or number < 0:
            raise WebhookError(422, "bad_timestamp", "ts must be a nonnegative epoch number")
        if number.adjusted() > 19:  # beyond any epoch in ns; int(1e1000000) would take minutes
            raise WebhookError(422, "bad_timestamp", "ts is out of range")
        for limit, scale in ((10**11, _NS), (10**14, 10**6), (10**17, 10**3)):
            if number < limit:
                return int(number * scale)
        return int(number)
    try:
        moment = datetime.fromisoformat(str(text))
    except ValueError:
        raise WebhookError(
            422, "bad_timestamp", "ts must be an epoch number or ISO-8601 time"
        ) from None
    if moment.tzinfo is None:
        raise WebhookError(422, "bad_timestamp", "an ISO-8601 ts needs a UTC offset")
    try:
        return to_ns(moment.astimezone(UTC))
    except OverflowError:  # 0001-01-01T00:00:00+14:00 is before year 1 in UTC
        raise WebhookError(422, "bad_timestamp", "ts is out of range") from None


# -- strategy ----------------------------------------------------------------------------


class WebhookStrategy(Strategy):
    """Runtime strategy that feeds accepted alerts to the node.

    :meth:`ingest` (callable from any thread, e.g. a server route) checks an alert with a
    :class:`WebhookIntake` and queues it; the node's thread dispatches queued alerts at the end
    of every instant and, in paper/live sessions, every ``poll_ms`` (:meth:`drain` does it by
    hand).  Dispatch submits the order through ``Strategy.submit`` (risk checks apply), or calls
    ``on_alert(alert, instrument)`` instead when given (the alert is then a signal for your
    code).  ``symbol``\\ s resolve to ``f"{venue}:{symbol}"`` (``venue``) or, without a venue, to
    the one of ``instruments`` with that symbol.  ``secret_env`` names an environment variable
    holding the secret (keeps it out of config files).  ``records`` keeps the last
    ``history`` dispatch outcomes.
    """

    name = "webhook"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        secret: str | None = None,
        secret_env: str | None = None,
        mode: str = "hmac",
        allow_symbols: Collection[str] | None = None,
        max_qty: Decimal | int | str | None = None,
        max_target_percent: Decimal | int | str | None = None,
        rate_limit: Sequence[float] | None = None,
        window_s: float = 300.0,
        require_timestamp: bool = True,
        venue: str | None = None,
        on_alert: Callable[[Alert, str], None] | None = None,
        poll_ms: int = 100,
        history: int = 1000,
    ) -> None:
        super().__init__(strategy_id, instruments)
        if (secret is None) == (secret_env is None):
            raise ValueError("give exactly one of secret and secret_env")
        if secret_env is not None:
            secret = os.environ.get(secret_env)
            if not secret:
                raise ValueError(f"environment variable {secret_env} is not set")
        assert secret is not None
        limit = None if rate_limit is None else (int(rate_limit[0]), float(rate_limit[1]))
        self.intake = WebhookIntake(
            secret,
            mode=mode,
            allow_symbols=allow_symbols,
            max_qty=max_qty,
            max_target_percent=max_target_percent,
            rate_limit=limit,
            window_s=window_s,
            require_timestamp=require_timestamp,
        )
        if venue is not None:
            split_instrument(f"{venue}:X")
        self.venue = venue
        self.on_alert = on_alert
        if isinstance(poll_ms, bool) or not isinstance(poll_ms, int) or poll_ms < 1:
            raise ValueError("poll_ms must be a positive integer")
        self.poll_ms = poll_ms
        self.records: deque[AlertRecord] = deque(maxlen=history)
        self._queue: SimpleQueue[tuple[Alert, str]] = SimpleQueue()

    # -- intake (any thread) ----------------------------------------------------------------

    def ingest(
        self, body: bytes | str, signature: str | None = None, *, now_ns: int | None = None
    ) -> WebhookResponse:
        """Check one alert and queue it for dispatch; never raises.  ``status`` 200 means queued
        (not that the venue accepted an order)."""
        try:
            alert = self.intake.check(body, signature, now_ns=now_ns)
            instrument = self._resolve(alert.symbol)
        except WebhookError as exc:
            return WebhookResponse(exc.status, exc.code, exc.message)
        self._queue.put((alert, instrument))
        return WebhookResponse(200, "accepted", "queued", alert.key)

    def _resolve(self, symbol: str) -> str:
        if ":" in symbol:
            instrument = symbol
        elif self.venue is not None:
            instrument = f"{self.venue}:{symbol}"
        else:
            matches = [i for i in self.instruments if split_instrument(i)[1] == symbol]
            if len(matches) != 1:
                raise WebhookError(
                    422, "unknown_symbol", f"cannot tell the instrument of {symbol}: set venue"
                )
            instrument = matches[0]
        if not self.intake.permits(instrument):
            raise WebhookError(403, "symbol_not_allowed", f"{instrument} is not allowed")
        return instrument

    # -- node thread ------------------------------------------------------------------------

    def on_start(self) -> None:
        if isinstance(self.clock, LiveClock):
            self.set_timer("drain", self.poll_ms * 1_000_000)

    def on_timer(self, event: TimerEvent) -> None:
        if event.name == "drain":
            self.drain()

    def on_instant(self, ts_ns: int) -> None:
        self.drain()

    def drain(self) -> int:
        """Dispatch every queued alert; returns how many were handled.  Call it from the
        node's thread only."""
        handled = 0
        while True:
            try:
                alert, instrument = self._queue.get_nowait()
            except Empty:
                return handled
            self.records.append(self._dispatch(alert, instrument))
            handled += 1

    def _dispatch(self, alert: Alert, instrument: str) -> AlertRecord:
        if self.on_alert is not None:
            self.on_alert(alert, instrument)
            return AlertRecord(alert, instrument, "signal")
        try:
            rules = self.rules(instrument)
        except (KeyError, ValueError) as exc:
            return self._refused(alert, instrument, f"no market rules for {instrument}: {exc}")
        side, quantity = alert.side, alert.quantity
        if alert.target_percent is not None:
            price = alert.price or self.cache.price(instrument)
            if price is None:
                return self._refused(alert, instrument, f"no price for {instrument} to size")
            equity = self.portfolio.equity
            wanted = alert.target_percent / 100 * equity / (price * rules.multiplier)
            delta = wanted - self.portfolio.quantity(instrument)
            side = Side.BUY if delta > 0 else Side.SELL
            quantity = board_quantity(delta, Decimal(1), rules.lot_size, rules.odd_lot_allowed)
            if quantity <= 0:
                return AlertRecord(alert, instrument, "no_change", reason="target already met")
        assert side is not None and quantity is not None
        cap = self.intake.max_qty
        if cap is not None and quantity > cap:
            return self._refused(alert, instrument, f"quantity {quantity} exceeds max_qty {cap}")
        order_id = self.submit(
            instrument,
            side,
            quantity,
            alert.order_type,
            alert.price if alert.order_type == "limit" else None,
            alert.tif,
            tags={
                "source": "webhook",
                "alert": alert.key,
                **({"tag": alert.tag} if alert.tag else {}),
            },
        )
        return AlertRecord(alert, instrument, "order", order_id)

    def _refused(self, alert: Alert, instrument: str, reason: str) -> AlertRecord:
        self.log(f"alert {alert.key} refused: {reason}", "warning")
        return AlertRecord(alert, instrument, "refused", reason=reason)


__all__ = [
    "Alert",
    "AlertRecord",
    "WebhookError",
    "WebhookIntake",
    "WebhookResponse",
    "WebhookStrategy",
    "sign",
]
