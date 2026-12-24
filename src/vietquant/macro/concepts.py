"""Canonical macro concepts, per-country source chains, world panels and sync.

A *concept* is a country-level quantity with one unit convention (``cpi_yoy`` is percent,
``fx_usd`` is local currency units per US dollar).  :func:`candidates` gives, for an ISO3 area,
the ordered list of series ids that can supply it, best first: national sources, then regional
ones (Eurostat/ECB for EU members), then global templates (IMF, OECD, BIS, ILO, World Bank).
:func:`sync` fetches the first candidate that works per (concept, area) into a
:class:`~vietquant.macro.store.MacroStore`; :func:`world_panel` reads one row per area back out.

Candidate grammar
    ``"provider:code"`` or ``"provider:code|transform"``.  The transform turns what the series
    stores into the concept's unit, computed point-in-time (only rows visible at ``as_of``, the
    comparison period included, as :func:`vietquant.macro.panel.align` does):

    ``yoy``      percent change against the same period one year earlier (index or level -> %;
                 a daily series falls back to the last value up to seven days earlier)
    ``pop``      percent change against the previous period
    ``diff``     difference against the previous period
    ``inv``      reciprocal (USD per unit -> units per USD)
    ``sub100``   value minus 100 (national statistics offices quoting "previous year = 100")

    ``Table`` values are ``float``.  Before any transform the stored value is multiplied by
    ``10**meta.scale`` so USD levels are in dollars whatever the source quoted.

:func:`world_panel` picks, by default (``prefer="fresh"``), the candidate whose newest visible
period is most recent, ties going to chain order; ``prefer="chain"`` takes the first candidate
present in the store.  The panel's ``period`` column shows how recent the value is.  Step
series (central-bank decision dates) show the date of the last change.  Candidates that need a
key (FRED, BEA, Banxico, BOK) sit after the keyless national sources; :func:`sync` skips them
with the env var named when the key is absent.  PMI is not offered: it is S&P Global licensed
and no official free source exists.

Live verification of every template and override is recorded in ``tests/test_macro_concepts.py``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from vietquant.adapters.base import AdapterError
from vietquant.macro import regions
from vietquant.macro.model import MacroError, period_frequency, split_series_id
from vietquant.macro.panel import _change, _previous, _year_earlier
from vietquant.macro.provider import get_macro_provider, macro_provider_info
from vietquant.macro.store import MacroRow, MacroStore
from vietquant.tables import Table

__all__ = [
    "TRANSFORMS",
    "Concept",
    "SyncReport",
    "WorldTable",
    "candidates",
    "concept",
    "list_concepts",
    "parse_candidate",
    "sync",
    "world_panel",
]

#: Transform suffixes a candidate may carry (see the module docstring).
TRANSFORMS = ("yoy", "pop", "diff", "inv", "sub100")


@dataclass(frozen=True, slots=True)
class Concept:
    """One canonical concept; ``unit`` is the convention every candidate must meet and
    ``frequencies`` the frequency letters its candidates deliver."""

    id: str
    title: str
    unit: str
    category: str
    frequencies: tuple[str, ...]
    description: str


def _c(id_: str, title: str, unit: str, category: str, freq: str, description: str) -> Concept:
    return Concept(id_, title, unit, category, tuple(freq), description)


_CONCEPTS: tuple[Concept, ...] = (
    # growth
    _c(
        "gdp_real_growth",
        "Real GDP growth",
        "percent",
        "growth",
        "QA",
        "Real GDP against the same period of the previous year (quarterly: year on year, not "
        "annualised quarter on quarter; annual: annual growth).",
    ),
    _c(
        "gdp_nominal_usd",
        "Nominal GDP",
        "USD",
        "growth",
        "A",
        "GDP at current prices converted to US dollars, whole dollars (annual).",
    ),
    _c(
        "gdp_per_capita_usd",
        "GDP per capita",
        "USD",
        "growth",
        "A",
        "Nominal GDP per head at current prices, US dollars.",
    ),
    _c(
        "industrial_production_yoy",
        "Industrial production, year on year",
        "percent",
        "growth",
        "MA",
        "Year-on-year change of the industrial production volume index (annual fallback: real "
        "growth of industry value added, a proxy).",
    ),
    _c(
        "retail_sales_yoy",
        "Retail sales, year on year",
        "percent",
        "growth",
        "M",
        "Year-on-year change of retail trade (volume where the source gives it, otherwise "
        "value; the series title says which).",
    ),
    # prices
    _c(
        "cpi_yoy",
        "Consumer prices, year on year",
        "percent",
        "prices",
        "MA",
        "Headline consumer price inflation over twelve months.",
    ),
    _c(
        "cpi_index",
        "Consumer price index",
        "index",
        "prices",
        "MA",
        "Headline CPI level.  Base year differs by source and country: compare changes, never "
        "levels across countries.",
    ),
    _c(
        "core_cpi_yoy",
        "Core consumer prices, year on year",
        "percent",
        "prices",
        "M",
        "Consumer price inflation excluding food and energy (all items non-food non-energy), "
        "twelve months.",
    ),
    _c(
        "core_cpi_index",
        "Core consumer price index",
        "index",
        "prices",
        "M",
        "CPI excluding food and energy, level (base differs by source).",
    ),
    _c(
        "ppi_yoy",
        "Producer prices, year on year",
        "percent",
        "prices",
        "M",
        "Producer (or wholesale) price inflation over twelve months.",
    ),
    _c(
        "ppi_index",
        "Producer price index",
        "index",
        "prices",
        "M",
        "Producer price index level (base differs by source).",
    ),
    # labour
    _c(
        "unemployment_rate",
        "Unemployment rate",
        "percent",
        "labour",
        "MQA",
        "Unemployed as a percent of the labour force (national or ILO definition; seasonal "
        "adjustment follows the source).",
    ),
    # rates
    _c(
        "policy_rate",
        "Central bank policy rate",
        "percent per annum",
        "rates",
        "DM",
        "Main policy rate (ECB main refinancing, Fed funds target, ...).  Decision-date step "
        "series show the date of the last change as their latest period.",
    ),
    _c(
        "overnight_rate",
        "Overnight interbank rate",
        "percent per annum",
        "rates",
        "DM",
        "Unsecured or secured overnight money-market rate (SONIA, SARON, call rate).",
    ),
    _c(
        "interbank_3m",
        "3-month interbank rate",
        "percent per annum",
        "rates",
        "DM",
        "Three-month money-market or interbank offered rate.",
    ),
    _c(
        "gov_bond_10y",
        "10-year government bond yield",
        "percent per annum",
        "rates",
        "DM",
        "Yield of the 10-year benchmark government bond.",
    ),
    _c(
        "lending_rate",
        "Bank lending rate",
        "percent per annum",
        "rates",
        "A",
        "Average rate banks charge prime customers (World Bank FR.INR.LEND).",
    ),
    # money and credit
    _c(
        "m2_growth",
        "Broad money growth",
        "percent",
        "money",
        "MA",
        "Year-on-year growth of broad money (M2; M3 where that is the national broad aggregate).",
    ),
    _c(
        "private_credit_gdp",
        "Private credit",
        "percent of GDP",
        "money",
        "QA",
        "Credit to the private non-financial sector as a percent of GDP.",
    ),
    # external
    _c(
        "fx_usd",
        "Exchange rate",
        "local currency per USD",
        "external",
        "DMA",
        "Units of local currency per one US dollar (a rise is a depreciation).  Monthly sources "
        "are period averages unless the title says end of period.",
    ),
    _c(
        "fx_reer",
        "Real effective exchange rate",
        "index",
        "external",
        "M",
        "BIS broad real effective exchange rate index (2020 = 100); a rise is an appreciation.",
    ),
    _c(
        "reserves_usd",
        "International reserves",
        "USD",
        "external",
        "A",
        "Total reserves including gold, current US dollars (annual).",
    ),
    _c(
        "current_account_gdp",
        "Current account balance",
        "percent of GDP",
        "external",
        "A",
        "Current account balance as a percent of GDP (annual).",
    ),
    _c(
        "exports_usd",
        "Exports",
        "USD",
        "external",
        "MA",
        "Exports in US dollars, whole dollars (goods monthly from the OECD; goods and services "
        "annual from the World Bank).",
    ),
    _c(
        "imports_usd",
        "Imports",
        "USD",
        "external",
        "MA",
        "Imports in US dollars, whole dollars (goods monthly from the OECD; goods and services "
        "annual from the World Bank).",
    ),
    _c(
        "fdi_inflows_usd",
        "Foreign direct investment inflows",
        "USD",
        "external",
        "A",
        "Net inflows of foreign direct investment, current US dollars (annual).",
    ),
    # fiscal
    _c(
        "gov_debt_gdp",
        "Government debt",
        "percent of GDP",
        "fiscal",
        "QA",
        "Government gross debt as a percent of GDP (general government where available, "
        "central government for the World Bank fallback).",
    ),
    _c(
        "fiscal_balance_gdp",
        "Fiscal balance",
        "percent of GDP",
        "fiscal",
        "A",
        "Government net lending (+) or borrowing (-) as a percent of GDP.",
    ),
    # population
    _c("population", "Population", "persons", "population", "A", "Total population (annual)."),
    _c(
        "population_growth",
        "Population growth",
        "percent",
        "population",
        "A",
        "Annual population growth.",
    ),
    _c(
        "vix",
        "CBOE volatility index",
        "index points",
        "markets",
        "D",
        "CBOE Volatility Index (VIX) close, USA.  Cboe content is for internal research only.",
    ),
    # markets (commodities use the area ``WLD``)
    _c(
        "gold_usd",
        "Gold price",
        "USD per troy ounce",
        "markets",
        "M",
        "World Bank Pink Sheet monthly average, nominal US dollars; area WLD.",
    ),
    _c(
        "brent_usd",
        "Brent crude oil price",
        "USD per barrel",
        "markets",
        "M",
        "World Bank Pink Sheet monthly average, nominal US dollars; area WLD.",
    ),
    _c(
        "fx_usd_market",
        "Exchange rate, commercial bank quote",
        "local currency per USD",
        "external",
        "D",
        "Retail or interbank commercial bank sell quote of local currency per US dollar (for "
        "Vietnam: Vietcombank), unlike the central bank rate of fx_usd.",
    ),
)
_BY_ID = {c.id: c for c in _CONCEPTS}


def list_concepts() -> tuple[Concept, ...]:
    """Every canonical concept, in category order."""
    return _CONCEPTS


def concept(id: str) -> Concept:
    """The concept ``id``; unknown ids raise ``MacroError`` listing the known ones."""
    try:
        return _BY_ID[id]
    except (KeyError, TypeError):
        raise MacroError(f"unknown concept {id!r}; choose from {sorted(_BY_ID)}") from None


# ------------------------------------------------------------------------------ candidates
_ISO2 = {
    iso3: iso2
    for iso3, iso2 in (
        pair.split("=")
        for pair in """
ABW=AW AFG=AF AGO=AO ALB=AL AND=AD ARE=AE ARG=AR ARM=AM ASM=AS ATG=AG AUS=AU AUT=AT AZE=AZ
BDI=BI BEL=BE BEN=BJ BFA=BF BGD=BD BGR=BG BHR=BH BHS=BS BIH=BA BLR=BY BLZ=BZ BMU=BM BOL=BO
BRA=BR BRB=BB BRN=BN BTN=BT BWA=BW CAF=CF CAN=CA CHE=CH CHL=CL CHN=CN CIV=CI CMR=CM
COD=CD COG=CG COL=CO COM=KM CPV=CV CRI=CR CUB=CU CUW=CW CYM=KY CYP=CY CZE=CZ DEU=DE DJI=DJ
DMA=DM DNK=DK DOM=DO DZA=DZ ECU=EC EGY=EG ERI=ER ESP=ES EST=EE ETH=ET FIN=FI FJI=FJ FRA=FR
FRO=FO FSM=FM GAB=GA GBR=GB GEO=GE GHA=GH GIB=GI GIN=GN GMB=GM GNB=GW GNQ=GQ GRC=GR GRD=GD
GRL=GL GTM=GT GUM=GU GUY=GY HKG=HK HND=HN HRV=HR HTI=HT HUN=HU IDN=ID IMN=IM IND=IN IRL=IE
IRN=IR IRQ=IQ ISL=IS ISR=IL ITA=IT JAM=JM JOR=JO JPN=JP KAZ=KZ KEN=KE KGZ=KG KHM=KH KIR=KI
KNA=KN KOR=KR KWT=KW LAO=LA LBN=LB LBR=LR LBY=LY LCA=LC LIE=LI LKA=LK LSO=LS LTU=LT LUX=LU
LVA=LV MAC=MO MAF=MF MAR=MA MCO=MC MDA=MD MDG=MG MDV=MV MEX=MX MHL=MH MKD=MK MLI=ML MLT=MT
MMR=MM MNE=ME MNG=MN MNP=MP MOZ=MZ MRT=MR MUS=MU MWI=MW MYS=MY NAM=NA NCL=NC NER=NE NGA=NG
NIC=NI NLD=NL NOR=NO NPL=NP NRU=NR NZL=NZ OMN=OM PAK=PK PAN=PA PER=PE PHL=PH PLW=PW PNG=PG
POL=PL PRI=PR PRK=KP PRT=PT PRY=PY PSE=PS PYF=PF QAT=QA ROU=RO RUS=RU RWA=RW SAU=SA SDN=SD
SEN=SN SGP=SG SLB=SB SLE=SL SLV=SV SMR=SM SOM=SO SRB=RS SSD=SS STP=ST SUR=SR SVK=SK SVN=SI
SWE=SE SWZ=SZ SXM=SX SYC=SC SYR=SY TCA=TC TCD=TD TGO=TG THA=TH TJK=TJ TKM=TM TLS=TL TON=TO
TTO=TT TUN=TN TUR=TR TUV=TV TWN=TW TZA=TZ UGA=UG UKR=UA URY=UY USA=US UZB=UZ VCT=VC VEN=VE
VGB=VG VIR=VI VNM=VN VUT=VU WSM=WS YEM=YE ZAF=ZA ZMB=ZM ZWE=ZW
""".split()
    )
}
#: Eurostat geo codes differ from ISO 3166 for Greece.
_EUROSTAT_GEO = {"GRC": "EL"}
_EUROSTAT_EXTRA = ("ISL", "NOR", "CHE")  # EFTA members that report to Eurostat

#: Area code of the world as a whole, used by commodity concepts.
WORLD = "WLD"

_KEI = "oecd:OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
_PRICES = "oecd:OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
_ILO = "ilo:DF_UNE_DEAP_SEX_AGE_RT/{c}.%s.UNE_DEAP_RT.SEX_T.AGE_YTHADULT_YGE15"


@dataclass(frozen=True, slots=True)
class _T:
    """A candidate template: ``pattern`` formatted with ``{c}`` (ISO3), ``{c2}`` (ISO2) and
    ``{es}`` (Eurostat geo) for the areas in ``scope`` (``any``, ``oecd``, ``eu``)."""

    pattern: str
    scope: str = "any"


def _in_scope(scope: str, area: str) -> bool:
    if scope == "any":
        return True
    if scope == "oecd":
        return area in _oecd_members()
    if scope == "eu":
        return area in _eurostat_members()
    raise AssertionError(scope)


def _oecd_members() -> frozenset[str]:
    # KEI also covers some partner economies; keep to members plus the partners seen live.
    return frozenset(regions.members("OECD")) | {"CHN", "IND", "IDN", "BRA", "ZAF"}


def _eurostat_members() -> frozenset[str]:
    return frozenset(regions.members("EU")) | frozenset(_EUROSTAT_EXTRA)


def _wb(indicator: str) -> _T:
    return _T(f"worldbank:{{c}}.{indicator}")


#: Global templates per concept, best first.  Regional chains (Eurostat) go before them.
_GLOBAL: dict[str, tuple[_T, ...]] = {
    "gdp_real_growth": (
        _T("imf:QNEA/{c}.B1GQ.Q.NSA.XDC.Q|yoy"),
        _wb("NY.GDP.MKTP.KD.ZG"),
    ),
    "gdp_nominal_usd": (_wb("NY.GDP.MKTP.CD"),),
    "gdp_per_capita_usd": (_wb("NY.GDP.PCAP.CD"),),
    "industrial_production_yoy": (
        _T(_KEI + "{c}.M.PRVM.GR.BTE.Y.GY", "oecd"),
        _wb("NV.IND.TOTL.KD.ZG"),
    ),
    "retail_sales_yoy": (_T(_KEI + "{c}.M.TOVM.GR.G47.Y.GY", "oecd"),),
    "cpi_yoy": (
        _T("imf:CPI/{c}.CPI._T.YOY_PCH_PA_PT.M"),
        _T("imf:CPI/{c}.CPI._T.IX.M|yoy"),
        _wb("FP.CPI.TOTL.ZG"),
    ),
    "cpi_index": (_T("imf:CPI/{c}.CPI._T.IX.M"), _wb("FP.CPI.TOTL")),
    "core_cpi_yoy": (_T(_PRICES + "{c}.M.N.CPI.PA._TXCP01_NRG.N.GY", "oecd"),),
    "ppi_yoy": (_T("imf:PPI/{c}.PPI.YOY_PCH_PT.M"), _T("imf:PPI/{c}.PPI.IX.M|yoy")),
    "ppi_index": (_T("imf:PPI/{c}.PPI.IX.M"),),
    "unemployment_rate": (
        _T(_KEI + "{c}.M.UNEMP.PT_LF._T.Y._Z", "oecd"),
        _T(_ILO % "Q"),
        _T(_ILO % "A"),
        _wb("SL.UEM.TOTL.ZS"),
    ),
    "policy_rate": (
        _T("bis:WS_CBPOL/M.{c2}"),
        _T("imf:MFS_IR/{c}.MFS166_RT_PT_A_PT.M"),
    ),
    "interbank_3m": (_T(_KEI + "{c}.M.IR3TIB.PA._Z._Z._Z", "oecd"),),
    "gov_bond_10y": (_T(_KEI + "{c}.M.IRLT.PA._Z._Z._Z", "oecd"),),
    "lending_rate": (_wb("FR.INR.LEND"),),
    "m2_growth": (_T(_KEI + "{c}.M.MABM.GR._Z.Y.GY", "oecd"), _wb("FM.LBL.BMNY.ZG")),
    "private_credit_gdp": (_T("bis:WS_TC/Q.{c2}.P.A.M.770.A"), _wb("FS.AST.PRVT.GD.ZS")),
    "fx_usd": (_T("imf:ER/{c}.XDC_USD.PA_RT.M"), _wb("PA.NUS.FCRF")),
    "fx_reer": (_T("bis:WS_EER/M.R.B.{c2}"),),
    "reserves_usd": (_wb("FI.RES.TOTL.CD"),),
    "current_account_gdp": (_wb("BN.CAB.XOKA.GD.ZS"),),
    "exports_usd": (_T(_KEI + "{c}.M.EX.USD._T.Y._Z", "oecd"), _wb("NE.EXP.GNFS.CD")),
    "imports_usd": (_T(_KEI + "{c}.M.IM.USD._T.Y._Z", "oecd"), _wb("NE.IMP.GNFS.CD")),
    "fdi_inflows_usd": (_wb("BX.KLT.DINV.CD.WD"),),
    "gov_debt_gdp": (_wb("GC.DOD.TOTL.GD.ZS"),),
    "fiscal_balance_gdp": (_wb("GC.NLD.TOTL.GD.ZS"),),
    "population": (_wb("SP.POP.TOTL"),),
    "population_growth": (_wb("SP.POP.GROW"),),
}

#: Eurostat templates for EU members (and EFTA reporters), before the global chain.
_EUROSTAT: dict[str, tuple[_T, ...]] = {
    "gdp_real_growth": (_T("eurostat:namq_10_gdp/Q.CLV_PCH_SM.SCA.B1GQ.{es}", "eu"),),
    "industrial_production_yoy": (_T("eurostat:sts_inpr_m/M.PRD.B-D.CA.PCH_SM.{es}", "eu"),),
    "retail_sales_yoy": (_T("eurostat:sts_trtu_m/M.VOL_SLS.G47.CA.PCH_SM.{es}", "eu"),),
    "cpi_yoy": (_T("eurostat:prc_hicp_minr/M.RCH_A.TOTAL.{es}", "eu"),),
    "core_cpi_yoy": (_T("eurostat:prc_hicp_minr/M.RCH_A.TOT_X_NRG_FOOD.{es}", "eu"),),
    "ppi_yoy": (_T("eurostat:sts_inpp_m/M.PRC_PRR.B-E36.NSA.PCH_SM.{es}", "eu"),),
    "unemployment_rate": (_T("eurostat:une_rt_m/M.SA.TOTAL.PC_ACT.T.{es}", "eu"),),
    "gov_bond_10y": (_T("eurostat:irt_lt_mcby_m/M.MCBY.{es}", "eu"),),
    "gov_debt_gdp": (_T("eurostat:gov_10q_ggdebt/Q.GD.S13.PC_GDP.{es}", "eu"),),
    "fiscal_balance_gdp": (_T("eurostat:gov_10dd_edpt1/A.PC_GDP.S13.B9.{es}", "eu"),),
}

#: Euro-area-wide series that serve every member (one monetary policy, one currency).
_EURO_AREA: dict[str, tuple[str, ...]] = {
    "policy_rate": ("ecb:FM/B.U2.EUR.4F.KR.MRR_FR.LEV",),
    "interbank_3m": ("ecb:FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA",),
    "fx_usd": ("ecb:EXR/D.USD.EUR.SP00.A|inv",),
    "m2_growth": ("ecb:BSI/M.U2.Y.V.M30.X.I.U2.2300.Z01.A",),
}

#: National overrides, first in the chain.  Key-needing providers (fred, bea, banxico, bok) come
#: after the keyless ones.
_NATIONAL: dict[str, dict[str, tuple[str, ...]]] = {
    "USA": {
        # 12-month changes from the not seasonally adjusted indexes, as BLS publishes them
        "cpi_yoy": ("bls:CUUR0000SA0|yoy", "fred:CPIAUCNS|yoy"),
        "cpi_index": ("bls:CUSR0000SA0", "fred:CPIAUCSL"),
        "core_cpi_yoy": ("bls:CUUR0000SA0L1E|yoy", "fred:CPILFENS|yoy"),
        "core_cpi_index": ("bls:CUSR0000SA0L1E", "fred:CPILFESL"),
        "ppi_yoy": ("bls:WPUFD4|yoy", "fred:PPIFID|yoy"),
        "ppi_index": ("bls:WPSFD4", "fred:PPIFIS"),
        "unemployment_rate": ("bls:LNS14000000", "fred:UNRATE"),
        "gdp_real_growth": ("bea:T10106/A191RX/Q|yoy", "fred:GDPC1|yoy"),
        # upper bound of the FOMC target range (the Fed funds target is a range, not a number);
        # BIS reports the midpoint, FRED the upper bound (key)
        "policy_rate": ("nyfed:EFFR:target_high", "fred:DFEDTARU"),
        "overnight_rate": ("nyfed:EFFR",),
        "gov_bond_10y": (
            "fed:H15/RIFLGFCY10_N.B",
            "treasury:yield_curve/10 Yr",
            "riksbank:USGVB10Y",
            "fred:DGS10",
        ),
        "vix": ("cboe:VIX",),
        "industrial_production_yoy": ("fred:INDPRO|yoy",),
        "retail_sales_yoy": ("fred:RSAFS|yoy",),
        "m2_growth": ("fred:M2SL|yoy",),
    },
    "JPN": {
        # DBnomics' STATJP mirror was fresher than the IMF CPI (2026-10 against 2026-09)
        "cpi_index": ("dbnomics:STATJP/CPIm/001",),
        "cpi_yoy": ("dbnomics:STATJP/CPIm/001|yoy",),
        "overnight_rate": ("boj:FM01/STRDCLUCON",),
        "fx_usd": ("boj:FM08/FXERD04",),
        "m2_growth": ("boj:MD02/MAM1YAM2M2MO",),
        "gov_bond_10y": ("riksbank:JPGVB10Y",),
    },
    "CAN": {
        "policy_rate": ("boc:V39079",),
        "overnight_rate": ("boc:AVG.INTWO",),
        "gov_bond_10y": ("boc:BD.CDN.10YR.DQ.YLD",),
        "fx_usd": ("boc:FXUSDCAD",),
    },
    "NOR": {
        "policy_rate": ("norges:IR/B.KPRA.SD.R",),
        "gov_bond_10y": ("norges:GOVT_GENERIC_RATES/B.10Y.GBON", "riksbank:NOGVB10Y"),
        "fx_usd": ("norges:EXR/B.USD.NOK.SP",),
    },
    "SWE": {
        "policy_rate": ("riksbank:SECBREPOEFF",),
        "gov_bond_10y": ("riksbank:SEGVB10YC",),
        "fx_usd": ("riksbank:SEKUSDPMI",),
    },
    "DEU": {
        "gov_bond_10y": (
            "bundesbank:BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A",
            "riksbank:DEGVB10Y",
        ),
    },
    "FRA": {"gov_bond_10y": ("riksbank:FRGVB10Y",)},
    "NLD": {"gov_bond_10y": ("riksbank:NLGVB10Y",)},
    "FIN": {"gov_bond_10y": ("riksbank:FIGVB10Y",)},
    "DNK": {"gov_bond_10y": ("riksbank:DKGVB10Y",)},
    "KOR": {
        "policy_rate": ("bok:722Y001/D/0101000",),
        "cpi_index": ("bok:901Y009/M/0",),
        "cpi_yoy": ("bok:901Y009/M/0|yoy",),
        "fx_usd": ("bok:731Y001/D/0000001",),
    },
    "GBR": {
        "policy_rate": ("boe:IUDBEDR",),
        "overnight_rate": ("boe:IUDSOIA",),
        "gov_bond_10y": ("boe:IUDMNPY", "riksbank:GBGVB10Y"),
        "fx_usd": ("boe:XUDLUSS|inv",),
    },
    "CHE": {
        "policy_rate": ("snb:snboffzisa/D0(LZ)",),
        "overnight_rate": ("snb:zimoma/D0(SARON)",),
        "gov_bond_10y": ("snb:rendoblim/D0(10J)",),
        "fx_usd": ("snb:devkum/D0(M0),D1(USD1)",),
    },
    "BRA": {
        "policy_rate": ("bcb:432",),
        "cpi_yoy": ("bcb:13522",),
        "unemployment_rate": ("bcb:24369",),
        "fx_usd": ("bcb:1",),
    },
    "MEX": {
        "policy_rate": ("banxico:SF61745",),
        "cpi_index": ("banxico:SP1",),
        "cpi_yoy": ("banxico:SP1|yoy",),
        "fx_usd": ("banxico:SF43718",),
    },
    "HKG": {
        "interbank_3m": ("hkma:monthly-statistical-bulletin/er-ir/hk-interbank-ir-daily.ir_3m",),
        "fx_usd": ("hkma:monthly-statistical-bulletin/er-ir/hkd-fer-daily.hkd_fer_spot",),
    },
    "MYS": {
        "policy_rate": ("bnm:opr",),
        "fx_usd": ("bnm:kl-usd-reference-rate",),
    },
    "CHN": {
        "unemployment_rate": ("dbnomics:NBS/M_A0E01/A0E0101",),
        "retail_sales_yoy": ("dbnomics:NBS/M_A0701/A070103",),
        "m2_growth": ("dbnomics:NBS/M_A0D01/A0D0102",),
        "ppi_yoy": ("dbnomics:NBS/M_A010H/A010H01|sub100",),
        "industrial_production_yoy": ("dbnomics:NBS/M_A0201/A020101",),
    },
    "VNM": {
        "cpi_yoy": ("vn_gso:cpi_yoy",),
        "cpi_index": ("vn_gso:cpi_index",),
        "core_cpi_yoy": ("vn_gso:core_cpi_yoy",),
        "industrial_production_yoy": ("vn_gso:iip_yoy",),
        "policy_rate": ("vn_sbv:policy_refinancing_rate",),
        "overnight_rate": ("vn_sbv:interbank_rate_on",),
        "interbank_3m": ("vn_sbv:interbank_rate_3m",),
        "fx_usd": ("vn_sbv:central_rate_usd",),
        "fx_usd_market": ("vcb:USD/sell",),
        "gov_bond_10y": ("vn_hnx:yield_par_10y",),
    },
    # World aggregates: World Bank Pink Sheet commodity prices (monthly, nominal USD).
    WORLD: {
        "gold_usd": ("wb_commodities:GOLD",),
        "brent_usd": ("wb_commodities:CRUDE_BRENT",),
    },
}

#: Federal Reserve H.10 daily noon buying rates (local currency per USD) by Fed country code,
#: a fresher fx_usd source than the IMF monthly average (H.10 trails by about a week).
_H10 = {
    "JPN": "JA",
    "CAN": "CA",
    "KOR": "KO",
    "CHN": "CH",
    "IND": "IN",
    "MEX": "MX",
    "BRA": "BZ",
    "THA": "TH",
    "SGP": "SI",
    "TWN": "TA",
    "CHE": "SZ",
    "MYS": "MA",
    "ZAF": "SF",
}
for _iso3, _fed in _H10.items():
    _entry = _NATIONAL.setdefault(_iso3, {})
    _entry["fx_usd"] = (*_entry.get("fx_usd", ()), f"fed:H10/RXI_N.B.{_fed}")


def parse_candidate(text: str) -> tuple[str, str]:
    """``(series id, transform)`` of a candidate string; the transform is ``""`` for a plain
    series.  Raises ``MacroError`` for an unknown transform or a malformed id."""
    body, bar, transform = text.rpartition("|")
    if not bar:
        body, transform = text, ""
    elif transform not in TRANSFORMS:
        raise MacroError(f"candidate {text!r}: unknown transform {transform!r}")
    split_series_id(body)
    return body, transform


def _expand(templates: Iterable[_T], area: str) -> list[str]:
    out: list[str] = []
    iso2 = _ISO2.get(area)
    geo = _EUROSTAT_GEO.get(area, iso2)
    for t in templates:
        if not _in_scope(t.scope, area):
            continue
        if ("{c2}" in t.pattern and iso2 is None) or ("{es}" in t.pattern and geo is None):
            continue
        out.append(t.pattern.format(c=area, c2=iso2, es=geo))
    return out


def candidates(concept_id: str, area: str, on: date | None = None) -> tuple[str, ...]:
    """Series ids (``"provider:code"``, optionally ``"|transform"``) that can supply
    ``concept_id`` for ISO3 ``area``, best first and without duplicates.

    Order: national overrides (keyless first), euro-area series for members of the euro area
    on ``on`` (default: today, UTC), Eurostat series for EU members, then the global templates.
    Areas without a country record raise ``MacroError``.
    """
    concept(concept_id)
    if area == WORLD:
        return tuple(dict.fromkeys(_NATIONAL[WORLD].get(concept_id, ())))
    code = regions.country(area).code if area not in _ISO2 else area
    national = list(_NATIONAL.get(code, {}).get(concept_id, ()))
    keyed = [n for n in national if _needs_key(n)]
    chain = [n for n in national if n not in keyed]
    if code in regions.members("EA", on):
        chain += _EURO_AREA.get(concept_id, ())
    chain += _expand(_EUROSTAT.get(concept_id, ()), code)
    chain += _expand(_GLOBAL.get(concept_id, ()), code)
    chain += keyed  # keys cannot be assumed: keyed sources only after every keyless one
    return tuple(dict.fromkeys(chain))


def _resolve(areas: str | Iterable[str], on: date | None) -> tuple[str, ...]:
    """:func:`regions.resolve`, keeping the literal ``WLD`` (the world, for commodities)."""
    items = [areas] if isinstance(areas, str) else list(areas)
    out: dict[str, None] = {}
    for item in items:
        if isinstance(item, str) and item.strip().upper() == WORLD:
            out[WORLD] = None
        else:
            for code in regions.resolve(item, on):
                out[code] = None
    return tuple(out)


def _needs_key(candidate: str) -> bool:
    provider = split_series_id(parse_candidate(candidate)[0])[0]
    try:
        return macro_provider_info(provider).requires_key
    except ValueError:
        return False


# ------------------------------------------------------------------------------ world panel
class WorldTable(Table):
    """A :class:`~vietquant.tables.Table` with ``missing``: ISO3 codes without data."""

    __slots__ = ("missing",)
    missing: tuple[str, ...]


_COLUMNS = (
    "area",
    "name",
    "series_id",
    "period",
    "period_end",
    "value",
    "unit",
    "frequency",
    "available_at",
    "pit",
)


def _transformed(
    rows: Sequence[MacroRow], frequency: str, scale: int, transform: str
) -> tuple[MacroRow, Decimal, datetime, str] | None:
    """``(row used, value, available_at, pit)`` for the newest period of ``rows`` (already the
    revisions visible at the decision instant), or ``None`` when no value can be formed."""
    if not rows:
        return None
    current = rows[-1]
    power = Decimal(10) ** scale
    value = current.value * power
    available, pit = current.available_at, current.pit
    if transform in ("yoy", "pop", "diff"):
        previous = _previous({r.period: r for r in rows}, current, frequency, transform)
        if previous is None:
            return None
        change = _change(value, previous.value * power, "diff" if transform == "diff" else "pct")
        if change is None:
            return None
        value = change
        available = max(available, previous.available_at)
        if "estimated" in (current.pit, previous.pit):
            pit = "estimated"
    elif transform == "inv":
        if value == 0:
            return None
        value = Decimal(1) / value
    elif transform == "sub100":
        value -= 100
    return current, value, available, pit


def world_panel(
    store: MacroStore,
    concept_id: str,
    areas: str | Iterable[str],
    *,
    as_of: datetime | None = None,
    strict: bool = False,
    on: date | None = None,
    prefer: str = "fresh",
) -> WorldTable:
    """One row per area from the candidates present in the store with a period visible at
    ``as_of`` (``None``: newest revisions, the look-ahead view).

    ``prefer="fresh"`` picks the candidate whose newest visible ``period_end`` is most recent,
    ties going to the earlier chain position; ``prefer="chain"`` takes the first candidate in
    chain order that has a value.  ``areas`` mixes ISO3 codes and group names (``ASEAN``,
    ``G20``) expanded with :func:`vietquant.macro.regions.resolve` on ``on``.  Columns: ``area,
    name, series_id, period, period_end, value, unit, frequency, available_at, pit``;
    ``series_id`` keeps the candidate's transform suffix and ``frequency`` is the chosen series'
    (so monthly and annual values are told apart).  ``value`` is in the concept's unit
    (``float``).  Areas without data are left out and listed in ``table.missing``.
    ``strict=True`` ignores ``estimated`` rows.  Euro-area series serve an area only if it was
    in the euro area on the day of ``as_of`` (UTC; today for the latest view).
    """
    if prefer not in ("fresh", "chain"):
        raise MacroError(f"prefer must be 'fresh' or 'chain', not {prefer!r}")
    spec = concept(concept_id)
    codes = _resolve(areas, on)
    cols: dict[str, list[object]] = {name: [] for name in _COLUMNS}
    missing: list[str] = []
    for code in codes:
        hit = _first_hit(store, concept_id, code, as_of, strict, prefer)
        if hit is None:
            missing.append(code)
            continue
        text, frequency, (row, value, available, pit) = hit
        for name, item in zip(
            _COLUMNS,
            (
                code,
                "World" if code == WORLD else regions.country(code).name,
                text,
                row.period,
                row.period_end,
                value,
                spec.unit,
                frequency,
                available,
                pit,
            ),
            strict=True,
        ):
            cols[name].append(item)
    table = WorldTable(cols, name=f"world_{concept_id}")
    table.missing = tuple(missing)
    return table


def _first_hit(
    store: MacroStore,
    concept_id: str,
    area: str,
    as_of: datetime | None,
    strict: bool,
    prefer: str,
) -> tuple[str, str, tuple[MacroRow, Decimal, datetime, str]] | None:
    """``(candidate, frequency, (row, value, available_at, pit))`` of the chosen candidate."""
    best: tuple[str, str, tuple[MacroRow, Decimal, datetime, str]] | None = None
    day = None if as_of is None else as_of.astimezone(UTC).date()
    for text in candidates(concept_id, area, day):
        sid, transform = parse_candidate(text)
        try:
            meta = store.meta(sid)
        except MacroError:
            continue
        rows = (
            store.latest(sid, strict=strict)
            if as_of is None
            else store.asof(sid, as_of, strict=strict)
        )
        found = _transformed(rows, meta.frequency, meta.scale, transform)
        if found is None:
            continue
        if prefer == "chain":
            return text, meta.frequency, found
        # fresh: strictly newer period_end wins, so ties keep the earlier chain position
        if best is None or found[0].period_end > best[2][0].period_end:
            best = (text, meta.frequency, found)
    return best


# ------------------------------------------------------------------------------ sync
@dataclass(frozen=True, slots=True)
class SyncReport:
    """Outcome of :func:`sync`: ``rows`` are ``(concept, area, series_id | None, status,
    message)`` with status ``ok``, ``failed`` (every candidate failed) or ``skipped`` (no
    candidate could run: keys missing or no candidates at all)."""

    rows: tuple[tuple[str, str, str | None, str, str], ...] = field(default=())

    def count(self, status: str) -> int:
        return sum(1 for r in self.rows if r[3] == status)

    @property
    def ok(self) -> int:
        return self.count("ok")

    @property
    def failed(self) -> int:
        return self.count("failed")

    @property
    def skipped(self) -> int:
        return self.count("skipped")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "failed": self.failed,
            "skipped": self.skipped,
            "rows": [
                {
                    "concept": c,
                    "area": a,
                    "series_id": s,
                    "status": st,
                    "message": m,
                }
                for c, a, s, st, m in self.rows
            ],
        }


def _widen(start: str | None) -> str | None:
    """One year earlier than ``start`` so a yoy transform has its comparison period."""
    if start is None:
        return None
    if period_frequency(start) == "D":
        return _year_earlier(date.fromisoformat(start)).isoformat()
    return f"{int(start[:4]) - 1:04d}{start[4:]}"


def _missing_key(provider: str) -> str:
    """The env var names when ``provider`` needs a key none of which is set, else ``""``."""
    info = macro_provider_info(provider)
    if info.requires_key and not any(os.environ.get(v) for v in info.env):
        return " or ".join(info.env) or "an API key"
    return ""


def sync(
    store: MacroStore,
    concept_ids: Iterable[str],
    areas: str | Iterable[str],
    *,
    start: str | None = None,
    on: date | None = None,
    progress: Callable[[int, int], None] | None = None,
    provider_factory: Callable[[str], Any] | None = None,
) -> SyncReport:
    """For each (concept, area) fetch the first candidate that works and ingest it.

    Candidates are tried in :func:`candidates` order; provider errors (``AdapterError``,
    ``MacroError``, ``ValueError``, ``OSError``) and empty answers move on to the next one, and a
    series fetched earlier in the same run is not fetched twice.  A missing API key skips that
    candidate and names the env var.  ``start`` is a canonical period; candidates with a
    ``yoy`` or ``pop`` transform are fetched from a year earlier.  Euro-area series are tried
    for areas in the euro area on ``on`` (default: today).  ``progress(done, total)`` is called
    after each pair.  ``provider_factory(name)`` replaces ``get_macro_provider``.
    """
    ids = [concept(c).id for c in ([concept_ids] if isinstance(concept_ids, str) else concept_ids)]
    codes = _resolve(areas, on)
    make = provider_factory or get_macro_provider
    total = len(ids) * len(codes)
    done = 0
    cache: dict[tuple[str, str | None], tuple[bool, str]] = {}
    rows: list[tuple[str, str, str | None, str, str]] = []
    for cid in ids:
        for code in codes:
            rows.append(_sync_pair(store, cid, code, start, on, make, cache))
            done += 1
            if progress is not None:
                progress(done, total)
    return SyncReport(tuple(rows))


def _sync_pair(
    store: MacroStore,
    cid: str,
    area: str,
    start: str | None,
    on: date | None,
    make: Callable[[str], Any],
    cache: dict[tuple[str, str | None], tuple[bool, str]],
) -> tuple[str, str, str | None, str, str]:
    chain = candidates(cid, area, on)
    if not chain:
        return cid, area, None, "skipped", "no candidate source for this concept and area"
    notes: list[str] = []
    keys: list[str] = []
    for text in chain:
        sid, transform = parse_candidate(text)
        provider_name, code = split_series_id(sid)
        var = _missing_key(provider_name)
        if var:
            keys.append(var)
            notes.append(f"{sid}: needs {var}")
            continue
        begin = _widen(start) if transform in ("yoy", "pop", "diff") else start
        ok, message = cache.get((sid, begin)) or _fetch_one(
            store, make, provider_name, code, sid, begin
        )
        cache[(sid, begin)] = (ok, message)
        if ok:
            note = f"; earlier: {'; '.join(notes)}" if notes else ""
            return cid, area, text, "ok", message + note
        notes.append(f"{sid}: {message}")
    status = "skipped" if len(keys) == len(chain) else "failed"
    return cid, area, None, status, "; ".join(notes)


def _fetch_one(
    store: MacroStore,
    make: Callable[[str], Any],
    provider_name: str,
    code: str,
    sid: str,
    begin: str | None,
) -> tuple[bool, str]:
    try:
        provider = make(provider_name)
        result = provider.fetch(code, start=begin)
        if not result.points:
            return False, "no observations"
        report = store.ingest(result, lag=getattr(type(provider), "publication_lag", None))
    except (AdapterError, MacroError, ValueError, OSError) as exc:
        return False, str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
    return True, f"{report.points} points, {report.new_periods} new, {report.revisions} revised"
