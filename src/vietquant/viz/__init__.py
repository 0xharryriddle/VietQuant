"""Self-contained HTML dashboards (inline CSS/JS, no network access at view time)."""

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
    "render_dashboard",
    "render_index",
    "render_live_page",
    "validate_payload",
    "write_dashboard",
]
