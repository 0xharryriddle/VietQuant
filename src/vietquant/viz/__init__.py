"""Self-contained HTML dashboards (inline CSS/JS, no network access at view time)."""

from vietquant.viz.builders import agents_payload, market_payload, node_payload, portfolio_payload
from vietquant.viz.dashboard import (
    METRIC_FORMATS,
    render_dashboard,
    render_index,
    render_live_page,
    validate_payload,
    write_dashboard,
)

__all__ = [
    "METRIC_FORMATS",
    "agents_payload",
    "market_payload",
    "node_payload",
    "portfolio_payload",
    "render_dashboard",
    "render_index",
    "render_live_page",
    "validate_payload",
    "write_dashboard",
]
