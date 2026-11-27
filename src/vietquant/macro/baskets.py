"""Named baskets: a list of concepts crossed with a list of areas, for ``sync``.

Areas may be ISO3 codes or :mod:`vietquant.macro.regions` group names; they are resolved on the
date given to :func:`vietquant.macro.concepts.sync`, so ``asean`` includes Timor-Leste only from
its accession on 2025-10-26.  The concept lists are the ones with candidates for the basket's
areas; a pair without a working source is reported by ``sync`` rather than hidden here.
"""

from __future__ import annotations

from dataclasses import dataclass

from vietquant.macro.model import MacroError

__all__ = ["Basket", "basket", "list_baskets"]


@dataclass(frozen=True, slots=True)
class Basket:
    name: str
    description: str
    concepts: tuple[str, ...]
    areas: tuple[str, ...]


#: Headline concepts every country usually has from at least one global source.
_CORE = (
    "cpi_yoy",
    "policy_rate",
    "fx_usd",
    "gdp_real_growth",
    "unemployment_rate",
)
_MARKETS = ("gov_bond_10y", "interbank_3m", "overnight_rate")
_EXTERNAL = (
    "exports_usd",
    "imports_usd",
    "reserves_usd",
    "current_account_gdp",
    "fdi_inflows_usd",
)
_REAL = ("industrial_production_yoy", "retail_sales_yoy", "core_cpi_yoy", "ppi_yoy")
_MONEY = ("m2_growth", "private_credit_gdp", "lending_rate")
_FISCAL = ("gov_debt_gdp", "fiscal_balance_gdp")
_SIZE = ("gdp_nominal_usd", "gdp_per_capita_usd", "population", "population_growth")

_BASKETS = (
    Basket(
        "vietnam",
        "Vietnam: every concept with a Vietnamese or global source",
        _CORE
        + _MARKETS
        + _EXTERNAL
        + _REAL
        + _MONEY
        + _FISCAL
        + _SIZE
        + ("cpi_index", "fx_usd_market"),
        ("VNM",),
    ),
    Basket(
        "asean",
        "ASEAN members on the sync date: headline concepts",
        _CORE + ("gdp_nominal_usd", "population"),
        ("ASEAN",),
    ),
    Basket(
        "east-asia",
        "China, Japan, Korea, Taiwan, Hong Kong, Mongolia",
        _CORE + _MARKETS + _REAL + ("m2_growth",),
        ("CHN", "JPN", "KOR", "TWN", "HKG", "MNG"),
    ),
    Basket(
        "us",
        "United States: wide set, national sources first",
        _CORE
        + _MARKETS
        + _EXTERNAL
        + _REAL
        + _MONEY
        + _FISCAL
        + ("core_cpi_index", "cpi_index", "vix"),
        ("USA",),
    ),
    Basket(
        "europe",
        "Euro area members, United Kingdom, Switzerland and the Nordics",
        _CORE + _MARKETS + _REAL + _FISCAL,
        ("EA", "GBR", "CHE", "NOR", "SWE", "DNK", "ISL"),
    ),
    Basket(
        "americas",
        "The Americas' large economies",
        _CORE + ("gov_bond_10y", "industrial_production_yoy"),
        (
            "USA",
            "CAN",
            "MEX",
            "BRA",
            "ARG",
            "CHL",
            "COL",
            "PER",
            "URY",
            "PRY",
            "BOL",
            "ECU",
            "CRI",
            "PAN",
            "DOM",
            "GTM",
        ),
    ),
    Basket("g20", "G20 members: headline and market concepts", _CORE + _MARKETS, ("G20",)),
    Basket(
        "world-core",
        "G20 plus ASEAN, core concepts",
        _CORE,
        ("G20", "ASEAN"),
    ),
    Basket(
        "commodities",
        "World Bank Pink Sheet gold and Brent, monthly (area WLD)",
        ("gold_usd", "brent_usd"),
        ("WLD",),
    ),
)
_BY_NAME = {b.name: b for b in _BASKETS}


def list_baskets() -> tuple[Basket, ...]:
    return _BASKETS


def basket(name: str) -> Basket:
    """The basket ``name``; unknown names raise ``MacroError`` listing the known ones."""
    try:
        return _BY_NAME[name.strip().lower()]
    except (KeyError, AttributeError):
        raise MacroError(f"unknown basket {name!r}; choose from {sorted(_BY_NAME)}") from None
