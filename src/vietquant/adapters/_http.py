"""Small stdlib HTTP client shared by adapters: JSON and text requests with timeouts.

It never logs headers (they may hold keys) and turns every failure into ``AdapterError`` with
the method, URL path and status, but not the query string, which can carry tokens.

TLS trusts the interpreter's default CA store and, when the optional ``certifi`` package is
installed, its bundle as well: some Python builds ship a CA file that lacks newer roots (on
2026-11-27 a uv-managed CPython 3.11 on macOS failed to verify ``api.imf.org`` and
``data-api.ecb.europa.eu``, whose chains end at a Sectigo root missing from that file).  The
union never trusts less than the default store, so a CA added through ``SSL_CERT_FILE`` keeps
working.

Connections are kept alive: an idle HTTP/1.1 connection per host (up to ``_MAX_IDLE``, dropped
after ``_IDLE_S`` seconds or when the server closed it) is reused by the next request, so an
order or a cancel does not pay a TCP and TLS handshake each time.  The pool is shared by every
thread.  Redirects of a GET, and requests that go through a proxy, use ``urllib`` instead.

A failure that leaves the outcome of a request open (timeout, reset, HTTP 5xx) is a
:class:`TransportError`; a success whose body is not valid JSON is an
:class:`InvalidResponse`.  Brokers treat both as "the order may or may not exist".
"""

from __future__ import annotations

import http.client
import io
import json
import re
import select
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from functools import cache
from typing import Any

from vietquant.adapters.base import AdapterError

USER_AGENT = "vietquant (+https://github.com/0xharryriddle/VietQuant)"
MAX_RESPONSE_BYTES = 256 << 20  # larger bodies are refused, not buffered
_DEFAULT_HEADERS = frozenset({"user-agent", "accept"})
_IDLE_S = 10.0  # an idle connection older than this is not reused (servers drop idle ones)
_MAX_IDLE = 4  # idle connections kept per host
_ERROR_BODY = 1 << 16  # bytes of an error body read (the message keeps 500)


class TransportError(AdapterError):
    """A request failed in transit or at the server: timeout, connection reset, malformed
    stream or HTTP 5xx.  A write (an order) may or may not have been applied."""


class InvalidResponse(AdapterError):
    """The server answered with success but its body cannot be decoded.  A write (an order)
    may or may not have been applied."""


_PoolKey = tuple[str, str, int, str | None]
_POOL: dict[_PoolKey, list[tuple[http.client.HTTPConnection, float]]] = {}
_POOL_LOCK = threading.Lock()


def _alive(conn: http.client.HTTPConnection) -> bool:
    """Whether an idle connection is still open: a socket that is readable while no request is
    pending holds the server's FIN (or a TLS alert), so the connection is gone."""
    sock = conn.sock
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return False
    return not readable


def _checkout(key: _PoolKey) -> tuple[http.client.HTTPConnection | None, bool]:
    """An idle connection of ``key`` (or ``None``) and whether it is a reused one."""
    now = time.monotonic()
    dead: list[http.client.HTTPConnection] = []
    found = None
    with _POOL_LOCK:
        idle = _POOL.get(key)
        while idle:
            conn, since = idle.pop()
            if now - since <= _IDLE_S and _alive(conn):
                found = conn
                break
            dead.append(conn)
    for conn in dead:
        conn.close()
    return found, found is not None


def _checkin(key: _PoolKey, conn: http.client.HTTPConnection) -> None:
    with _POOL_LOCK:
        idle = _POOL.setdefault(key, [])
        if len(idle) < _MAX_IDLE:
            idle.append((conn, time.monotonic()))
            return
    conn.close()


def close_idle_connections() -> None:
    """Close every pooled connection (tests, shutdown)."""
    with _POOL_LOCK:
        pooled = [conn for idle in _POOL.values() for conn, _ in idle]
        _POOL.clear()
    for conn in pooled:
        conn.close()


@cache
def _proxies() -> Mapping[str, str]:
    return urllib.request.getproxies()


def _proxied(scheme: str, host: str) -> bool:
    return scheme in _proxies() and not urllib.request.proxy_bypass(host)


@cache
def _tls_context(extra_ca_pem: str | None = None) -> ssl.SSLContext:
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(cafile=certifi.where())
    if extra_ca_pem is not None:
        context.load_verify_locations(cadata=extra_ca_pem)
    return context


class RateLimiter:
    """Allow at most ``per_second`` calls per second (blocking sleep between calls)."""

    def __init__(self, per_second: float) -> None:
        if not per_second > 0:
            raise ValueError("per_second must be positive")
        self._interval = 1.0 / per_second
        self._next = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        if now < self._next:
            time.sleep(self._next - now)
            now = self._next
        self._next = now + self._interval


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects without leaking credentials: custom headers (API keys, tokens) are
    dropped when the redirect leaves the original host, and https never falls back to http."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        old_parts = urllib.parse.urlsplit(req.full_url)
        new_parts = urllib.parse.urlsplit(newurl)
        if old_parts.scheme == "https" and new_parts.scheme != "https":
            raise urllib.error.HTTPError(
                req.full_url, code, "redirect from https to http refused", headers, fp
            )
        if (old_parts.scheme, old_parts.netloc.lower()) != (
            new_parts.scheme,
            new_parts.netloc.lower(),
        ):
            for store in (new.headers, new.unredirected_hdrs):
                for name in list(store):
                    if name.lower() not in _DEFAULT_HEADERS:
                        del store[name]
        return new


def _redacted(url: str) -> str:
    """``url`` for an error text: without its query, and with the account number of an
    ``/accounts/{number}`` path (DNSE, OANDA) masked."""
    parts = urllib.parse.urlsplit(url)
    path = re.sub(r"(/accounts/)[^/]+", r"\1***", parts.path)
    return f"{parts.scheme}://{parts.netloc}{path}"


def _urllib_request(
    method: str,
    url: str,
    data: bytes | None,
    headers: Mapping[str, str],
    timeout: float,
    extra_ca_pem: str | None,
) -> bytes:
    req = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_tls_context(extra_ca_pem)), _SafeRedirects()
    )
    with opener.open(req, timeout=timeout) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    return body


def _pooled_request(
    method: str,
    url: str,
    parts: urllib.parse.SplitResult,
    data: bytes | None,
    headers: Mapping[str, str],
    timeout: float,
    extra_ca_pem: str | None,
) -> bytes:
    """One request on a kept-alive connection.  Raises ``urllib.error.HTTPError`` for an error
    status (the caller words it) and ``OSError`` / ``http.client.HTTPException`` for a broken
    transfer."""
    host = parts.hostname or ""
    secure = parts.scheme == "https"
    port = parts.port or (443 if secure else 80)
    key: _PoolKey = (parts.scheme, host, port, extra_ca_pem)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    idempotent = method in ("GET", "HEAD")
    for attempt in (0, 1):
        conn, reused = _checkout(key)
        if conn is None:
            conn = (
                http.client.HTTPSConnection(
                    host, port, timeout=timeout, context=_tls_context(extra_ca_pem)
                )
                if secure
                else http.client.HTTPConnection(host, port, timeout=timeout)
            )
        else:
            conn.timeout = timeout
            if conn.sock is not None:
                conn.sock.settimeout(timeout)
        try:
            conn.request(method, target, body=data, headers=dict(headers))
            response = conn.getresponse()
            status = response.status
            payload = response.read(_ERROR_BODY if status >= 400 else MAX_RESPONSE_BYTES + 1)
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            # a reused connection the server closed between our liveness check and the send
            if reused and attempt == 0 and idempotent and isinstance(exc, ConnectionError):
                continue
            raise
        except BaseException:
            conn.close()
            raise
        if response.will_close or not response.isclosed() or len(payload) > MAX_RESPONSE_BYTES:
            conn.close()
        else:
            _checkin(key, conn)
        if status >= 400 or (300 <= status < 400 and not idempotent):
            raise urllib.error.HTTPError(
                url, status, response.reason, response.headers, io.BytesIO(payload)
            )
        if 300 <= status < 400:  # a GET redirect: urllib follows it without leaking headers
            return _urllib_request(method, url, data, headers, timeout, extra_ca_pem)
        return payload
    raise AssertionError("unreachable")  # pragma: no cover


def request(
    method: str,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    timeout: float = 15.0,
    limiter: RateLimiter | None = None,
    extra_ca_pem: str | None = None,
) -> bytes:
    """Send one request and return the raw body; ``body`` is JSON-encoded when not bytes.

    ``extra_ca_pem`` adds certificates (PEM text) to the trust store for this call, so a provider
    whose server omits a public intermediate certificate can ship that certificate instead of
    disabling verification.  Python 3.11 and 3.12 still require the chain to end at a trusted
    root; 3.13 and later also accept the added intermediate as an anchor
    (``VERIFY_X509_PARTIAL_CHAIN`` is in the default context there)."""
    if params:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        url = f"{url}{'&' if '?' in url else '?'}{query}"
    data: bytes | None
    all_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
    if body is None:
        data = None
    elif isinstance(body, bytes):
        data = body
    else:
        data = json.dumps(body).encode()
        all_headers.setdefault("Content-Type", "application/json")
    if limiter is not None:
        limiter.wait()
    try:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme in ("http", "https") and not _proxied(parts.scheme, parts.hostname or ""):
            body = _pooled_request(method, url, parts, data, all_headers, timeout, extra_ca_pem)
        else:
            body = _urllib_request(method, url, data, all_headers, timeout, extra_ca_pem)
        if len(body) > MAX_RESPONSE_BYTES:
            raise AdapterError(
                f"{method} {_redacted(url)} failed: response exceeds {MAX_RESPONSE_BYTES} bytes"
            )
        return body
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", "replace") if exc.fp else ""
        error = TransportError if exc.code >= 500 else AdapterError
        raise error(f"{method} {_redacted(url)} failed with HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise TransportError(f"{method} {_redacted(url)} failed: {exc}") from None
    except http.client.IncompleteRead:
        raise TransportError(f"{method} {_redacted(url)} failed: response cut short") from None
    except (ValueError, http.client.HTTPException) as exc:
        # their messages quote the whole request target (query: signature, token) or the
        # offending header value (API key), so only the type is kept
        raise AdapterError(
            f"{method} {_redacted(url)} failed: malformed request or response "
            f"({type(exc).__name__})"
        ) from None


def get_json(url: str, **kwargs: Any) -> Any:
    raw = request("GET", url, **kwargs)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidResponse(f"GET {_redacted(url)} returned invalid JSON: {exc}") from None


def post_json(url: str, body: Any, **kwargs: Any) -> Any:
    raw = request("POST", url, body=body, **kwargs)
    try:
        return json.loads(raw) if raw else None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidResponse(f"POST {_redacted(url)} returned invalid JSON: {exc}") from None
