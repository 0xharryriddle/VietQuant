"""Small stdlib HTTP client shared by adapters: JSON and text requests with timeouts.

It never logs headers (they may hold keys) and turns every failure into ``AdapterError`` with
the method, URL path and status, but not the query string, which can carry tokens.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from vietquant.adapters.base import AdapterError

USER_AGENT = "vietquant (+https://github.com/0xharryriddle/VietQuant)"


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
) -> bytes:
    """Send one request and return the raw body; ``body`` is JSON-encoded when not bytes."""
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
    req = urllib.request.Request(url, data=data, headers=all_headers, method=method)
    if limiter is not None:
        limiter.wait()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 - https only
            return response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", "replace") if exc.fp else ""
        raise AdapterError(
            f"{method} {_redacted(url)} failed with HTTP {exc.code}: {detail}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AdapterError(f"{method} {_redacted(url)} failed: {exc}") from None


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
