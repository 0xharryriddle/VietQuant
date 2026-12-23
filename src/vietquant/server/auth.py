"""Bearer-token authentication, roles and per-principal rate limiting for the API server.

Tokens are never stored: the configuration holds ``sha256(token)`` digests.  A presented token
is hashed and compared with *every* configured digest using :func:`hmac.compare_digest`, so the
time taken does not reveal which (or whether any) digest matched a prefix.

Token specification (``VIETQUANT_SERVER_TOKENS`` or ``--tokens``): either the path of a file or
a comma-separated list; entries (or file lines, ``#`` comments allowed) are ``name:sha256hex``
(role ``read``) or ``name:role:sha256hex``.  Roles: ``read`` (GET + WebSocket subscriptions),
``trader`` (everything ``read`` can do, plus submit jobs and, once registered, start, stop and
halt nodes) and ``risk`` (``read``, halt and re-arm a node's kill switch; no jobs, no start).
Re-arming is the ``risk`` role's alone, so whoever trades cannot undo a stop (the anonymous
principal of a server without tokens is ``trader``).  A route names the permission it needs:
``read``, ``trader``, ``halt`` or ``rearm`` (:data:`PERMISSIONS`).
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "AuthError",
    "PERMISSIONS",
    "Principal",
    "RateLimiter",
    "ROLES",
    "TokenStore",
    "hash_token",
    "new_token",
    "role_allows",
]

ROLES = ("read", "trader", "risk")
_GRANTS = {
    "read": frozenset({"read"}),
    "trader": frozenset({"read", "trader", "halt"}),
    "risk": frozenset({"read", "halt", "rearm"}),
}
PERMISSIONS = ("read", "trader", "halt", "rearm")
_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_HEX_RE = re.compile(r"[0-9a-f]{64}")


class AuthError(ValueError):
    """Invalid token configuration (the message never contains a token)."""


@dataclass(frozen=True, slots=True)
class Principal:
    name: str
    role: str


def hash_token(token: str) -> str:
    """The lowercase sha256 hex digest to put in the token specification."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_token() -> str:
    """A fresh 256-bit URL-safe token (shown once; only its digest is stored)."""
    return secrets.token_urlsafe(32)


def role_allows(role: str, required: str) -> bool:
    """Whether ``role`` holds the permission ``required`` (one of :data:`PERMISSIONS`)."""
    return required in _GRANTS.get(role, frozenset())


class TokenStore:
    """Immutable set of ``(name, role, digest)`` entries."""

    def __init__(self, entries: list[tuple[str, str, str]]) -> None:
        names = [name for name, _, _ in entries]
        if len(set(names)) != len(names):
            raise AuthError("token names must be unique")
        digests = [digest for _, _, digest in entries]
        if len(set(digests)) != len(digests):
            raise AuthError("two token names share the same digest")
        self._entries = [(Principal(name, role), digest.encode()) for name, role, digest in entries]

    def __len__(self) -> int:
        return len(self._entries)

    @classmethod
    def parse(cls, spec: str) -> TokenStore:
        """Parse a spec string, or read it from a file when ``spec`` names an existing file."""
        spec = spec.strip()
        if not spec:
            return cls([])
        path = Path(spec)
        try:
            is_file = path.is_file()
        except OSError:
            is_file = False
        if is_file:
            items = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        else:
            items = [part.strip() for part in spec.split(",") if part.strip()]
        entries: list[tuple[str, str, str]] = []
        for number, item in enumerate(items, 1):
            parts = item.split(":")
            if len(parts) == 2:
                name, digest = parts
                role = "read"
            elif len(parts) == 3:
                name, role, digest = parts
            else:
                raise AuthError(f"token entry {number} must be name:sha256 or name:role:sha256")
            if not _NAME_RE.fullmatch(name):
                raise AuthError(f"token entry {number}: name must match {_NAME_RE.pattern}")
            if role not in ROLES:
                raise AuthError(f"token entry {number}: role must be one of {list(ROLES)}")
            digest = digest.lower()
            if not _HEX_RE.fullmatch(digest):
                raise AuthError(f"token entry {number}: digest must be 64 hex characters (sha256)")
            entries.append((name, role, digest))
        return cls(entries)

    def authenticate(self, token: str) -> Principal | None:
        """Return the principal owning ``token`` or ``None``; always scans every entry."""
        presented = hash_token(token).encode()
        found: Principal | None = None
        for principal, digest in self._entries:
            if hmac.compare_digest(presented, digest):
                found = principal
        return found


class RateLimiter:
    """Token bucket per key: ``per_minute`` sustained, ``burst`` instantaneous."""

    def __init__(
        self,
        per_minute: float,
        burst: int | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.rate = per_minute / 60.0
        self.burst = float(burst if burst is not None else max(1, int(per_minute)))
        if self.burst < 1:
            raise ValueError("burst must be at least 1")
        self._clock = clock
        self._max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def check(self, key: str) -> float:
        """Consume one token; returns ``0.0`` if allowed, else seconds until one is free."""
        now = self._clock()
        tokens, stamp = self._buckets.pop(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - stamp) * self.rate)
        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, now)
            wait = 0.0
        else:
            self._buckets[key] = (tokens, now)
            wait = (1.0 - tokens) / self.rate
        while len(self._buckets) > self._max_keys:
            self._buckets.popitem(last=False)
        return wait
