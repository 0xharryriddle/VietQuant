"""World macro and micro data: providers, a point-in-time store, concepts, regions and panels.

See ``docs/macro.md``.  Submodules import lazily; this module only re-exports the contract.
"""

from __future__ import annotations

from vietquant.macro.model import (
    FREQUENCIES,
    PIT_KINDS,
    FetchResult,
    MacroError,
    MacroPoint,
    SeriesMeta,
    period_end,
    period_frequency,
    series_id,
    split_series_id,
)
from vietquant.macro.provider import (
    MacroProvider,
    MacroProviderInfo,
    get_macro_provider,
    list_macro_providers,
    macro_provider_info,
    register_macro_provider,
)

__all__ = [
    "FREQUENCIES",
    "PIT_KINDS",
    "FetchResult",
    "MacroError",
    "MacroPoint",
    "MacroProvider",
    "MacroProviderInfo",
    "SeriesMeta",
    "get_macro_provider",
    "list_macro_providers",
    "macro_provider_info",
    "period_end",
    "period_frequency",
    "register_macro_provider",
    "series_id",
    "split_series_id",
]
