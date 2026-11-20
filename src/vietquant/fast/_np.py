"""The one place numpy is imported, so a missing extra fails with a clear message."""

from __future__ import annotations

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without numpy
    if exc.name != "numpy":
        raise
    raise ModuleNotFoundError(
        "vietquant.fast needs numpy; install vietquant[fast]", name="numpy"
    ) from None

__all__ = ["np"]
