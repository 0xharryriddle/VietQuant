"""Small stdlib HTTP client shared by adapters: JSON and text requests with timeouts.

It never logs headers (they may hold keys) and turns every failure into ``AdapterError`` with
the method, URL path and status, but not the query string, which can carry tokens.

TLS trusts the interpreter's default CA store and, when the optional ``certifi`` package is
installed, its bundle as well: some Python builds ship a CA file that lacks newer roots (on
2026-11-27 a uv-managed CPython 3.11 on macOS failed to verify ``api.imf.org`` and
``data-api.ecb.europa.eu``, whose chains end at a Sectigo root missing from that file).  The
union never trusts less than the default store, so a CA added through ``SSL_CERT_FILE`` keeps
working.
"""

from __future__ import annotations

import http.client
import json
import ssl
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
    parts = urllib.parse.urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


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
        req = urllib.request.Request(url, data=data, headers=all_headers, method=method)
        context = _tls_context(extra_ca_pem)
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=context), _SafeRedirects()
        )
        with opener.open(req, timeout=timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
        if len(body) > MAX_RESPONSE_BYTES:
            raise AdapterError(
                f"{method} {_redacted(url)} failed: response exceeds {MAX_RESPONSE_BYTES} bytes"
            )
        return body
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", "replace") if exc.fp else ""
        raise AdapterError(
            f"{method} {_redacted(url)} failed with HTTP {exc.code}: {detail}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AdapterError(f"{method} {_redacted(url)} failed: {exc}") from None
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
    except json.JSONDecodeError as exc:
        raise AdapterError(f"GET {_redacted(url)} returned invalid JSON: {exc}") from None


def post_json(url: str, body: Any, **kwargs: Any) -> Any:
    raw = request("POST", url, body=body, **kwargs)
    try:
        return json.loads(raw) if raw else None
    except json.JSONDecodeError as exc:
        raise AdapterError(f"POST {_redacted(url)} returned invalid JSON: {exc}") from None
