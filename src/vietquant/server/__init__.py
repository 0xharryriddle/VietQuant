"""Multi-user API server: REST + WebSocket on one port, bearer-token auth, stdlib only.

Separate from the loopback-only desktop app in :mod:`vietquant.app`.  Run it with
``vietquant serve``; embed it with :class:`ApiServer` / :class:`BackgroundServer`; add endpoints
with a ``register_routes(table, server)`` function (see :mod:`vietquant.server.routes`).
"""

from vietquant.server.app import (
    ApiServer,
    BackgroundServer,
    Hub,
    Job,
    JobManager,
    ServerConfig,
    ServerConfigError,
    serve,
)
from vietquant.server.auth import AuthError, Principal, RateLimiter, TokenStore, hash_token
from vietquant.server.routes import ApiError, Request, Response, Route, RouteTable, build_openapi

__all__ = [
    "ApiError",
    "ApiServer",
    "AuthError",
    "BackgroundServer",
    "Hub",
    "Job",
    "JobManager",
    "Principal",
    "RateLimiter",
    "Request",
    "Response",
    "Route",
    "RouteTable",
    "ServerConfig",
    "ServerConfigError",
    "TokenStore",
    "build_openapi",
    "hash_token",
    "serve",
]
