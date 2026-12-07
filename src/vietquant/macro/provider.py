"""Macro and micro data providers: the protocol, static facts and the registry.

Every provider module defines a class with an ``info: MacroProviderInfo`` attribute, performs
HTTP through :func:`vietquant.adapters._http.request` (module-level name ``request`` so tests can
monkeypatch it) and reads keys from environment variables only.  Provider failures raise
:class:`vietquant.adapters.base.AdapterError`; ``list_macro_providers()`` imports each module
but performs no network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from vietquant.macro.model import FetchResult, SeriesMeta
from vietquant.plugins import Registry, lazy

__all__ = [
    "MacroProvider",
    "MacroProviderInfo",
    "get_macro_provider",
    "list_macro_providers",
    "macro_provider_info",
    "register_macro_provider",
]


@dataclass(frozen=True, slots=True)
class MacroProviderInfo:
    """Static facts shown by ``vietquant macro providers``.

    ``areas`` lists ISO3 or aggregate codes covered (``("WLD",)`` for global sources).
    ``vintages`` is true when the provider supplies publication instants (``pit="vintage"``).
    ``verified`` states what was exercised against the real service and when, for example
    ``"keyless search and fetch, 2026-11-27"``; empty means fixture-tested only.
    """

    name: str
    title: str
    coverage: str
    areas: tuple[str, ...]
    requires_key: bool
    free_tier: str
    terms_url: str
    docs_url: str
    license: str
    env: tuple[str, ...] = ()
    vintages: bool = False
    verified: str = ""
    notes: tuple[str, ...] = ()


@runtime_checkable
class MacroProvider(Protocol):
    info: MacroProviderInfo

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Series whose title or code matches ``query``, best first, at most ``limit``."""
        ...

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        """Observations of ``code`` for canonical periods in ``[start, end]`` (inclusive, either
        bound optional).  ``vintage`` asks for values as known at that instant; providers
        without vintages raise ``AdapterError`` when it is given."""
        ...


#: name -> "module:Class".
_BUILTIN: dict[str, str] = {
    # global aggregators
    "comtrade": "vietquant.macro.providers.comtrade:Comtrade",
    "dbnomics": "vietquant.macro.providers.dbnomics:DBnomics",
    "fred": "vietquant.macro.providers.fred:FredProvider",
    "worldbank": "vietquant.macro.providers.worldbank:WorldBank",
    "wb_commodities": "vietquant.macro.providers.wb_commodities:WbCommoditiesProvider",
    # Vietnam
    "vcb": "vietquant.macro.providers.vcb:Vcb",
    "vn_gso": "vietquant.macro.providers.vn_gso:VnGso",
    "vn_hnx": "vietquant.macro.providers.vn_bonds:VnHnxBonds",
    "vn_sbv": "vietquant.macro.providers.vn_sbv:VnSbv",
    # SDMX: international organisations and statistics offices
    "abs": "vietquant.macro.providers.abs:AbsProvider",
    "bis": "vietquant.macro.providers.bis:BisProvider",
    "ecb": "vietquant.macro.providers.ecb:EcbProvider",
    "eurostat": "vietquant.macro.providers.eurostat:EurostatProvider",
    "ilo": "vietquant.macro.providers.ilo:IloProvider",
    "imf": "vietquant.macro.providers.imf:ImfProvider",
    "insee": "vietquant.macro.providers.insee:InseeProvider",
    "oecd": "vietquant.macro.providers.oecd:OecdProvider",
    # national: Americas and Europe
    "banxico": "vietquant.macro.providers.banxico:BanxicoProvider",
    "bcb": "vietquant.macro.providers.bcb:BcbProvider",
    "bea": "vietquant.macro.providers.bea:BeaProvider",
    "bls": "vietquant.macro.providers.bls:BlsProvider",
    "boe": "vietquant.macro.providers.boe:BoeProvider",
    "snb": "vietquant.macro.providers.snb:SnbProvider",
    "treasury": "vietquant.macro.providers.treasury:TreasuryProvider",
    "cboe": "vietquant.macro.providers.cboe:CboeProvider",
    "fed": "vietquant.macro.providers.fed:FedProvider",
    "nyfed": "vietquant.macro.providers.nyfed:NyFedProvider",
    "philfed": "vietquant.macro.providers.philfed:PhilFedProvider",
    "boc": "vietquant.macro.providers.boc:BocProvider",
    "bundesbank": "vietquant.macro.providers.bundesbank:BundesbankProvider",
    "norges": "vietquant.macro.providers.norges:NorgesProvider",
    "riksbank": "vietquant.macro.providers.riksbank:RiksbankProvider",
    # national: Asia
    "bnm": "vietquant.macro.providers.bnm:Bnm",
    "boj": "vietquant.macro.providers.boj:Boj",
    "bok": "vietquant.macro.providers.bok:Bok",
    "estat_jp": "vietquant.macro.providers.estat_jp:EstatJp",
    "hkma": "vietquant.macro.providers.hkma:Hkma",
    # company filings (micro)
    "edinet": "vietquant.macro.providers.edinet:Edinet",
    "esef": "vietquant.macro.providers.esef:Esef",
    "sec": "vietquant.macro.providers.sec:SecEdgar",
}


def _is_provider(value: object) -> bool:
    return isinstance(value, type) and isinstance(getattr(value, "info", None), MacroProviderInfo)


_LAZY: dict[str, Any] = {name: lazy(target) for name, target in _BUILTIN.items()}

#: The ``macro_providers`` slot: every provider name, built in, registered or installed.
providers: Registry[type] = Registry(
    "macro provider",
    "vietquant.macro_providers",
    _is_provider,
    "a class with an 'info' attribute of type vietquant.macro.provider.MacroProviderInfo that "
    "implements the MacroProvider protocol (search(query, *, limit) -> list[SeriesMeta], "
    "fetch(code, *, start, end, vintage) -> FetchResult); it is built as cls(**options)",
    lambda: _LAZY,
    usage="get_macro_provider(N, **options); vietquant macro fetch N:CODE; series 'N:CODE'",
    name_pattern=r"[a-z][a-z0-9_-]{0,47}",
)
#: The in-process registrations of :data:`providers` (the same dict, kept for old callers).
_CUSTOM: dict[str, type] = providers._registered


def _resolve(name: str) -> type:
    cls = providers.get(name)
    if not _is_provider(cls):
        raise RuntimeError(f"macro provider {name!r} has no MacroProviderInfo")
    return cls


def macro_provider_info(name: str) -> MacroProviderInfo:
    return _resolve(name).info


def list_macro_providers() -> dict[str, MacroProviderInfo]:
    """``{name: info}`` for every registered provider, sorted by name."""
    return {name: macro_provider_info(name) for name in providers.names()}


def get_macro_provider(name: str, **options: Any) -> MacroProvider:
    """Build a provider; options are its constructor arguments (keys come from the env)."""
    return _resolve(name)(**options)


def register_macro_provider(name: str, cls: type) -> None:
    """Add a provider class (with a ``MacroProviderInfo`` ``info``) for this process."""
    if name in providers.known():
        raise ValueError(f"macro provider {name!r} is already registered")
    if not isinstance(getattr(cls, "info", None), MacroProviderInfo):
        raise ValueError("cls needs an 'info' attribute of type MacroProviderInfo")
    providers.register(name, cls)
