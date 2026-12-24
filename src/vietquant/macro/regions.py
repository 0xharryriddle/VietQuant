"""Countries, aggregates and dated group memberships.

Country table
    Every economy of the World Bank country list: ISO 3166-1 alpha-3 code, name, World Bank
    region and income group.  Source: ``https://api.worldbank.org/v2/country?format=json&per_page=400``,
    fetched once on 2026-11-27 and embedded below (296 rows: 217 economies, 79 aggregates).
    **Region and income labels are the classification as of that date**; the World Bank
    revises income groups every July, so using them for earlier years is look-ahead.  Taiwan
    (``TWN``) is not on the World Bank list; it is added with an empty region and income
    because APEC lists it as a member.

Dated memberships
    ``members(group, on)`` returns the ISO3 codes that belonged to ``group`` on ``on`` (default:
    today, UTC).  A stint ``(code, start, end)`` holds for ``start <= on <= end`` (``end``
    inclusive, ``None`` while a member).  Each table cites its source; a day that could not be
    verified is marked ``[unverified]``.  The World Bank region and income groups are static.

    Groups: ``ASEAN``, ``ASEAN+3``, ``EU``, ``EA`` (euro area; ``EA20`` etc. give the set when
    the euro area first had that many members), ``G7``, ``G20``, ``BRICS``, ``OECD``,
    ``APEC``, ``CPTPP``, ``RCEP``, the World Bank regions (``EAS`` ...) and income groups
    (``HIC`` ...).  ``EUU``, ``EMU`` and ``OED`` (World Bank aggregate codes) are aliases of
    ``EU``, ``EA`` and ``OECD``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime

from vietquant.macro.model import MacroError

__all__ = [
    "Country",
    "country",
    "disputed",
    "group_names",
    "is_aggregate",
    "members",
    "resolve",
]

SOURCE_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
SOURCE_FETCHED = date(2026, 11, 27)


@dataclass(frozen=True, slots=True)
class Country:
    """An economy: ISO3 ``code``, World Bank ``region`` and ``income`` (as of 2026-11-27)."""

    code: str
    name: str
    region: str
    income: str


# code|name|World Bank region id|World Bank income id (HIC, UMC, LMC, LIC)
_COUNTRIES = """\
ABW|Aruba|LCN|HIC
AFG|Afghanistan|MEA|LIC
AGO|Angola|SSF|LMC
ALB|Albania|ECS|UMC
AND|Andorra|ECS|HIC
ARE|United Arab Emirates|MEA|HIC
ARG|Argentina|LCN|UMC
ARM|Armenia|ECS|UMC
ASM|American Samoa|EAS|HIC
ATG|Antigua and Barbuda|LCN|HIC
AUS|Australia|EAS|HIC
AUT|Austria|ECS|HIC
AZE|Azerbaijan|ECS|UMC
BDI|Burundi|SSF|LIC
BEL|Belgium|ECS|HIC
BEN|Benin|SSF|LMC
BFA|Burkina Faso|SSF|LIC
BGD|Bangladesh|SAS|LMC
BGR|Bulgaria|ECS|HIC
BHR|Bahrain|MEA|HIC
BHS|Bahamas, The|LCN|HIC
BIH|Bosnia and Herzegovina|ECS|UMC
BLR|Belarus|ECS|UMC
BLZ|Belize|LCN|UMC
BMU|Bermuda|NAC|HIC
BOL|Bolivia|LCN|LMC
BRA|Brazil|LCN|UMC
BRB|Barbados|LCN|HIC
BRN|Brunei Darussalam|EAS|HIC
BTN|Bhutan|SAS|LMC
BWA|Botswana|SSF|UMC
CAF|Central African Republic|SSF|LIC
CAN|Canada|NAC|HIC
CHE|Switzerland|ECS|HIC
CHI|Channel Islands|ECS|HIC
CHL|Chile|LCN|HIC
CHN|China|EAS|UMC
CIV|Cote d'Ivoire|SSF|LMC
CMR|Cameroon|SSF|LMC
COD|Congo, Dem. Rep.|SSF|LIC
COG|Congo, Rep.|SSF|LMC
COL|Colombia|LCN|UMC
COM|Comoros|SSF|LMC
CPV|Cabo Verde|SSF|UMC
CRI|Costa Rica|LCN|HIC
CUB|Cuba|LCN|UMC
CUW|Curacao|LCN|HIC
CYM|Cayman Islands|LCN|HIC
CYP|Cyprus|ECS|HIC
CZE|Czechia|ECS|HIC
DEU|Germany|ECS|HIC
DJI|Djibouti|MEA|LMC
DMA|Dominica|LCN|UMC
DNK|Denmark|ECS|HIC
DOM|Dominican Republic|LCN|UMC
DZA|Algeria|MEA|UMC
ECU|Ecuador|LCN|UMC
EGY|Egypt, Arab Rep.|MEA|LMC
ERI|Eritrea|SSF|LIC
ESP|Spain|ECS|HIC
EST|Estonia|ECS|HIC
ETH|Ethiopia|SSF|LIC
FIN|Finland|ECS|HIC
FJI|Fiji|EAS|UMC
FRA|France|ECS|HIC
FRO|Faroe Islands|ECS|HIC
FSM|Micronesia, Fed. Sts.|EAS|UMC
GAB|Gabon|SSF|UMC
GBR|United Kingdom|ECS|HIC
GEO|Georgia|ECS|UMC
GHA|Ghana|SSF|LMC
GIB|Gibraltar|ECS|HIC
GIN|Guinea|SSF|LMC
GMB|Gambia, The|SSF|LIC
GNB|Guinea-Bissau|SSF|LIC
GNQ|Equatorial Guinea|SSF|UMC
GRC|Greece|ECS|HIC
GRD|Grenada|LCN|UMC
GRL|Greenland|ECS|HIC
GTM|Guatemala|LCN|UMC
GUM|Guam|EAS|HIC
GUY|Guyana|LCN|HIC
HKG|Hong Kong SAR, China|EAS|HIC
HND|Honduras|LCN|LMC
HRV|Croatia|ECS|HIC
HTI|Haiti|LCN|LMC
HUN|Hungary|ECS|HIC
IDN|Indonesia|EAS|UMC
IMN|Isle of Man|ECS|HIC
IND|India|SAS|LMC
IRL|Ireland|ECS|HIC
IRN|Iran, Islamic Rep.|MEA|UMC
IRQ|Iraq|MEA|UMC
ISL|Iceland|ECS|HIC
ISR|Israel|MEA|HIC
ITA|Italy|ECS|HIC
JAM|Jamaica|LCN|UMC
JOR|Jordan|MEA|UMC
JPN|Japan|EAS|HIC
KAZ|Kazakhstan|ECS|UMC
KEN|Kenya|SSF|LMC
KGZ|Kyrgyz Republic|ECS|LMC
KHM|Cambodia|EAS|LMC
KIR|Kiribati|EAS|LMC
KNA|St. Kitts and Nevis|LCN|HIC
KOR|Korea, Rep.|EAS|HIC
KWT|Kuwait|MEA|HIC
LAO|Lao PDR|EAS|LMC
LBN|Lebanon|MEA|LMC
LBR|Liberia|SSF|LIC
LBY|Libya|MEA|UMC
LCA|St. Lucia|LCN|UMC
LIE|Liechtenstein|ECS|HIC
LKA|Sri Lanka|SAS|UMC
LSO|Lesotho|SSF|LMC
LTU|Lithuania|ECS|HIC
LUX|Luxembourg|ECS|HIC
LVA|Latvia|ECS|HIC
MAC|Macao SAR, China|EAS|HIC
MAF|St. Martin (French part)|LCN|HIC
MAR|Morocco|MEA|LMC
MCO|Monaco|ECS|HIC
MDA|Moldova|ECS|UMC
MDG|Madagascar|SSF|LIC
MDV|Maldives|SAS|UMC
MEX|Mexico|LCN|UMC
MHL|Marshall Islands|EAS|UMC
MKD|North Macedonia|ECS|UMC
MLI|Mali|SSF|LIC
MLT|Malta|MEA|HIC
MMR|Myanmar|EAS|LMC
MNE|Montenegro|ECS|UMC
MNG|Mongolia|EAS|UMC
MNP|Northern Mariana Islands|EAS|HIC
MOZ|Mozambique|SSF|LIC
MRT|Mauritania|SSF|LMC
MUS|Mauritius|SSF|UMC
MWI|Malawi|SSF|LIC
MYS|Malaysia|EAS|UMC
NAM|Namibia|SSF|LMC
NCL|New Caledonia|EAS|HIC
NER|Niger|SSF|LIC
NGA|Nigeria|SSF|LMC
NIC|Nicaragua|LCN|LMC
NLD|Netherlands|ECS|HIC
NOR|Norway|ECS|HIC
NPL|Nepal|SAS|LMC
NRU|Naoero|EAS|HIC
NZL|New Zealand|EAS|HIC
OMN|Oman|MEA|HIC
PAK|Pakistan|MEA|LMC
PAN|Panama|LCN|HIC
PER|Peru|LCN|UMC
PHL|Philippines|EAS|UMC
PLW|Palau|EAS|HIC
PNG|Papua New Guinea|EAS|LMC
POL|Poland|ECS|HIC
PRI|Puerto Rico (US)|LCN|HIC
PRK|Korea, Dem. People's Rep.|EAS|LIC
PRT|Portugal|ECS|HIC
PRY|Paraguay|LCN|UMC
PSE|West Bank and Gaza|MEA|LMC
PYF|French Polynesia|EAS|HIC
QAT|Qatar|MEA|HIC
ROU|Romania|ECS|HIC
RUS|Russian Federation|ECS|HIC
RWA|Rwanda|SSF|LIC
SAU|Saudi Arabia|MEA|HIC
SDN|Sudan|SSF|LIC
SEN|Senegal|SSF|LMC
SGP|Singapore|EAS|HIC
SLB|Solomon Islands|EAS|LMC
SLE|Sierra Leone|SSF|LIC
SLV|El Salvador|LCN|UMC
SMR|San Marino|ECS|HIC
SOM|Somalia, Fed. Rep.|SSF|LIC
SRB|Serbia|ECS|UMC
SSD|South Sudan|SSF|LIC
STP|Sao Tome and Principe|SSF|LMC
SUR|Suriname|LCN|UMC
SVK|Slovak Republic|ECS|HIC
SVN|Slovenia|ECS|HIC
SWE|Sweden|ECS|HIC
SWZ|Eswatini|SSF|LMC
SXM|Sint Maarten (Dutch part)|LCN|HIC
SYC|Seychelles|SSF|HIC
SYR|Syrian Arab Republic|MEA|LIC
TCA|Turks and Caicos Islands|LCN|HIC
TCD|Chad|SSF|LIC
TGO|Togo|SSF|LMC
THA|Thailand|EAS|UMC
TJK|Tajikistan|ECS|LMC
TKM|Turkmenistan|ECS|UMC
TLS|Timor-Leste|EAS|LMC
TON|Tonga|EAS|UMC
TTO|Trinidad and Tobago|LCN|HIC
TUN|Tunisia|MEA|LMC
TUR|Turkiye|ECS|UMC
TUV|Tuvalu|EAS|UMC
TWN|Taiwan, China||
TZA|Tanzania|SSF|LMC
UGA|Uganda|SSF|LIC
UKR|Ukraine|ECS|UMC
URY|Uruguay|LCN|HIC
USA|United States|NAC|HIC
UZB|Uzbekistan|ECS|LMC
VCT|St. Vincent and the Grenadines|LCN|UMC
VEN|Venezuela, RB|LCN|LMC
VGB|British Virgin Islands|LCN|HIC
VIR|Virgin Islands (U.S.)|LCN|HIC
VNM|Viet Nam|EAS|UMC
VUT|Vanuatu|EAS|LMC
WSM|Samoa|EAS|UMC
XKX|Kosovo|ECS|UMC
YEM|Yemen, Rep.|MEA|LIC
ZAF|South Africa|SSF|UMC
ZMB|Zambia|SSF|LMC
ZWE|Zimbabwe|SSF|LMC
"""

# World Bank aggregates (code|name) from the same response.  Only the regions (EAS, ECS, LCN,
# MEA, NAC, SAS, SSF) and income groups (HIC, UMC, LMC, LIC) carry member lists here.
_AGGREGATES = """\
AFE|Africa Eastern and Southern
AFR|Africa
AFW|Africa Western and Central
ARB|Arab World
BEA|East Asia & Pacific (IBRD-only countries)
BEC|Europe & Central Asia (IBRD-only countries)
BHI|IBRD countries classified as high income
BLA|Latin America & the Caribbean (IBRD-only countries)
BMN|Middle East, North Africa, Afghanistan & Pakistan (IBRD only)
BSS|Sub-Saharan Africa (IBRD-only countries)
CAA|Sub-Saharan Africa (IFC classification)
CEA|East Asia and the Pacific (IFC classification)
CEB|Central Europe and the Baltics
CEU|Europe and Central Asia (IFC classification)
CLA|Latin America and the Caribbean (IFC classification)
CME|Middle East and North Africa (IFC classification)
CSA|South Asia (IFC classification)
CSS|Caribbean small states
DEA|East Asia & Pacific (IDA-eligible countries)
DEC|Europe & Central Asia (IDA-eligible countries)
DLA|Latin America & the Caribbean (IDA-eligible countries)
DMN|Middle East, North Africa, Afghanistan & Pakistan (IDA total)
DNS|IDA countries in Sub-Saharan Africa not classified as fragile situations
DSA|South Asia (IDA-eligible countries)
DSF|IDA countries in Sub-Saharan Africa classified as fragile situations
DSS|Sub-Saharan Africa (IDA-eligible countries)
EAP|East Asia & Pacific (excluding high income)
EAR|Early-demographic dividend
EAS|East Asia & Pacific
ECA|Europe & Central Asia (excluding high income)
ECS|Europe & Central Asia
EMU|Euro area
EUU|European Union
FCV|Fragility, Conflict, and Violence (FCV) situations
FXS|IDA countries classified as fragile situations, excluding Sub-Saharan Africa
HIC|High income
HPC|Heavily indebted poor countries (HIPC)
IBB|IBRD, including blend
IBD|IBRD only
IBT|IDA & IBRD total
IDA|IDA total
IDB|IDA blend
IDX|IDA only
INX|Not classified
LAC|Latin America & Caribbean (excluding high income)
LCN|Latin America & Caribbean
LDC|Least developed countries: UN classification
LIC|Low income
LMC|Lower middle income
LMY|Low & middle income
LTE|Late-demographic dividend
MDE|Middle East (developing only)
MEA|Middle East, North Africa, Afghanistan & Pakistan
MIC|Middle income
MNA|Middle East, North Africa, Afghanistan & Pakistan (excluding high income)
NAC|North America
NAF|North Africa
NRS|Non-resource rich Sub-Saharan Africa countries
NXS|IDA countries not classified as fragile situations, excluding Sub-Saharan Africa
OED|OECD members
OSS|Other small states
PRE|Pre-demographic dividend
PSS|Pacific island small states
PST|Post-demographic dividend
RRS|Resource rich Sub-Saharan Africa countries
SAS|South Asia
SSA|Sub-Saharan Africa (excluding high income)
SSF|Sub-Saharan Africa
SST|Small states
SXZ|Sub-Saharan Africa excluding South Africa
TEA|East Asia & Pacific (IDA & IBRD countries)
TEC|Europe & Central Asia (IDA & IBRD countries)
TLA|Latin America & the Caribbean (IDA & IBRD countries)
TMN|Middle East, North Africa, Afghanistan & Pakistan (IDA & IBRD)
TSA|South Asia (IDA & IBRD)
TSS|Sub-Saharan Africa (IDA & IBRD countries)
UMC|Upper middle income
WLD|World
XZN|Sub-Saharan Africa excluding South Africa and Nigeria
"""

#: Aggregate codes local to VietQuant (not on the World Bank list).
_LOCAL_AGGREGATES = {
    "AFU": "African Union (VietQuant code; no ISO or World Bank code exists)",
    "ASEAN": "Association of Southeast Asian Nations",
    "ASEAN+3": "ASEAN plus China, Japan and Korea",
    "EA": "Euro area (members as of the requested date)",
    "EU": "European Union (EEC/EC before 1993)",
    "G7": "Group of Seven",
    "G20": "Group of Twenty",
    "BRICS": "BRICS",
    "OECD": "OECD",
    "APEC": "Asia-Pacific Economic Cooperation",
    "CPTPP": "Comprehensive and Progressive Agreement for Trans-Pacific Partnership",
    "RCEP": "Regional Comprehensive Economic Partnership",
}

_ALIASES = {"EUU": "EU", "EMU": "EA", "OED": "OECD"}
_WB_GROUPS = ("EAS", "ECS", "LCN", "MEA", "NAC", "SAS", "SSF", "HIC", "UMC", "LMC", "LIC")

_COUNTRY: dict[str, Country] = {}
for _line in _COUNTRIES.splitlines():
    _code, _name, _region, _income = _line.split("|")
    _COUNTRY[_code] = Country(_code, _name, _region, _income)
_AGGREGATE_NAMES = {
    code: name for code, name in (line.split("|") for line in _AGGREGATES.splitlines())
}
_AGGREGATE_NAMES.update(_LOCAL_AGGREGATES)

# --------------------------------------------------------------------------------------------
# Dated memberships.  One line per stint: "CODE START [END]"; END inclusive.
# --------------------------------------------------------------------------------------------

# ASEAN.  Founders: ASEAN Declaration (Bangkok), 8 Aug 1967.  BRN 1984-01-08, VNM 1995-07-28,
# LAO and MMR 1997-07-23, KHM 1999-04-30 (https://asean.org/member-states/ ; ASEAN's own
# "Member States" page lists the same dates).  Timor-Leste: admitted at the 47th ASEAN Summit
# in Kuala Lumpur, instrument of accession signed 2025-10-26
# (https://agreement.asean.org/media/download/20251031093959.pdf ;
# https://asean.org/forging-a-new-era-timor-leste-admitted-into-asean).  The 1984, 1995-1999
# days are [unverified] against the ASEAN page, which could not be fetched on 2026-11-27.
_ASEAN = """\
IDN 1967-08-08
MYS 1967-08-08
PHL 1967-08-08
SGP 1967-08-08
THA 1967-08-08
BRN 1984-01-08
VNM 1995-07-28
LAO 1997-07-23
MMR 1997-07-23
KHM 1999-04-30
TLS 2025-10-26
"""

# ASEAN+3: ASEAN members plus China, Japan and Korea from the first ASEAN+3 summit, Kuala
# Lumpur, 15 Dec 1997 [unverified day; year from https://asean.org/ the ASEAN Plus Three
# cooperation page].  Timor-Leste is included from its ASEAN accession; whether it
# participates in ASEAN+3 mechanisms is [unverified].
_ASEAN_PLUS_3 = (
    _ASEAN
    + """\
CHN 1997-12-15
JPN 1997-12-15
KOR 1997-12-15
"""
)

# European Union (the EEC/EC before the 1993 Maastricht Treaty).  Accession dates:
# https://european-union.europa.eu/principles-countries-history/country-profiles_en ;
# the United Kingdom left at the end of 2020-01-31 (Withdrawal Agreement, OJ L 29, 31.1.2020).
_EU = """\
BEL 1958-01-01
FRA 1958-01-01
DEU 1958-01-01
ITA 1958-01-01
LUX 1958-01-01
NLD 1958-01-01
DNK 1973-01-01
IRL 1973-01-01
GBR 1973-01-01 2020-01-31
GRC 1981-01-01
ESP 1986-01-01
PRT 1986-01-01
AUT 1995-01-01
FIN 1995-01-01
SWE 1995-01-01
CYP 2004-05-01
CZE 2004-05-01
EST 2004-05-01
HUN 2004-05-01
LVA 2004-05-01
LTU 2004-05-01
MLT 2004-05-01
POL 2004-05-01
SVK 2004-05-01
SVN 2004-05-01
BGR 2007-01-01
ROU 2007-01-01
HRV 2013-07-01
"""

# Euro area: day each member adopted the euro (ECB, "Our currency" / euro area enlargement,
# https://www.ecb.europa.eu/euro/intro/html/index.en.html).  Bulgaria became the 21st member on
# 2026-01-01 (ECB press release 2026-01-01,
# https://www.ecb.europa.eu/press/pr/date/2026/html/ecb.pr260101~c830245e42.en.html).
_EA = """\
AUT 1999-01-01
BEL 1999-01-01
FIN 1999-01-01
FRA 1999-01-01
DEU 1999-01-01
IRL 1999-01-01
ITA 1999-01-01
LUX 1999-01-01
NLD 1999-01-01
PRT 1999-01-01
ESP 1999-01-01
GRC 2001-01-01
SVN 2007-01-01
CYP 2008-01-01
MLT 2008-01-01
SVK 2009-01-01
EST 2011-01-01
LVA 2014-01-01
LTU 2015-01-01
HRV 2023-01-01
BGR 2026-01-01
"""

# G7: Rambouillet summit 1975-11-15 (G6: USA, GBR, FRA, DEU, ITA, JPN); Canada joined at the
# 1976-06-27 Puerto Rico summit.  Source: G7 Research Group, https://www.g7.utoronto.ca/ ;
# exact days [unverified].  Russia's 1998-2014 G8 membership is not part of "G7".  The EU takes
# part but is not a member.
_G7 = """\
USA 1975-11-15
GBR 1975-11-15
FRA 1975-11-15
DEU 1975-11-15
ITA 1975-11-15
JPN 1975-11-15
CAN 1976-06-27
"""

# G20: first meeting of finance ministers and central bank governors, Berlin, 1999-12-16, with
# these 19 countries (https://www.g20.org/ "About G20").  The EU is the 20th member from the
# same date; the African Union joined as a member on 2023-09-09 (New Delhi Leaders'
# Declaration).  Both are non-countries: ``members("G20", include_blocs=True)`` adds ``EUU`` and
# ``AFU``.
_G20 = """\
ARG 1999-12-16
AUS 1999-12-16
BRA 1999-12-16
CAN 1999-12-16
CHN 1999-12-16
FRA 1999-12-16
DEU 1999-12-16
IND 1999-12-16
IDN 1999-12-16
ITA 1999-12-16
JPN 1999-12-16
KOR 1999-12-16
MEX 1999-12-16
RUS 1999-12-16
SAU 1999-12-16
ZAF 1999-12-16
TUR 1999-12-16
GBR 1999-12-16
USA 1999-12-16
"""
_G20_BLOCS = """\
EUU 1999-12-16
AFU 2023-09-09
"""

# BRICS (full members).  BRIC: first leaders' summit, Yekaterinburg, 2009-06-16 [unverified
# day; year per https://www.brics2026.gov.in/about-us].  South Africa was invited in December
# 2010 and first attended the Sanya summit on 2011-04-14; the later date is used.  Egypt,
# Ethiopia, Iran, UAE (and Saudi Arabia) from January 2024 and Indonesia from January 2025,
# both per the Indian BRICS 2026 chair (https://www.brics2026.gov.in/about-us); the Brazilian
# chair announced Indonesia on 2025-01-06 (https://brics.br/en/news/brazil-announces-indonesia-
# as-full-member-of-brics).  Day-of-month 2024-01-01 is the start of the 2024 membership as the
# chair puts it.  Saudi Arabia's status is disputed: it was invited and is listed by the 2026
# chair, but it has never publicly confirmed full membership [unverified current position]; see
# :func:`disputed`.  Argentina was invited in 2023 and declined in December 2023.  Partner
# countries (BLR, BOL, CUB, KAZ, MYS, NGA, THA, UGA, UZB, VNM, 2025) are not members.
_BRICS = """\
BRA 2009-06-16
RUS 2009-06-16
IND 2009-06-16
CHN 2009-06-16
ZAF 2011-04-14
EGY 2024-01-01
ETH 2024-01-01
IRN 2024-01-01
ARE 2024-01-01
SAU 2024-01-01
IDN 2025-01-06
"""
_DISPUTED = {
    "BRICS": {
        "SAU": "invited in 2023 and listed by the 2026 chair, but Saudi Arabia has not publicly "
        "confirmed full membership [unverified current position]",
    },
}

# OECD accession (deposit of the instrument).  Days for 2010-2021 and Japan's year follow the
# OECD history summarised at https://en.wikipedia.org/wiki/OECD (which cites oecd.org);
# founding members are dated at the Convention's entry into force 1961-09-30 though the
# Netherlands, Luxembourg and Italy ratified later; other days are [unverified] from the OECD
# "Ratification of the Convention" page (https://www.oecd.org/en/about/members-partners.html,
# not reachable on 2026-11-27).  West Germany is recorded as DEU.  Russia's accession process
# was terminated in 2022; it was never a member.
_OECD = """\
AUT 1961-09-30
BEL 1961-09-30
CAN 1961-09-30
DNK 1961-09-30
FRA 1961-09-30
DEU 1961-09-30
GRC 1961-09-30
ISL 1961-09-30
IRL 1961-09-30
ITA 1961-09-30
LUX 1961-09-30
NLD 1961-09-30
NOR 1961-09-30
PRT 1961-09-30
ESP 1961-09-30
SWE 1961-09-30
CHE 1961-09-30
TUR 1961-09-30
GBR 1961-09-30
USA 1961-09-30
JPN 1964-04-28
FIN 1969-01-28
AUS 1971-06-07
NZL 1973-05-29
MEX 1994-05-18
CZE 1995-12-21
HUN 1996-05-07
POL 1996-11-22
KOR 1996-12-12
SVK 2000-12-14
CHL 2010-05-07
SVN 2010-07-21
ISR 2010-09-07
EST 2010-12-09
LVA 2016-07-01
LTU 2018-07-05
COL 2020-04-28
CRI 2021-05-25
"""

# APEC: founding 12 economies at the Canberra ministerial meeting 1989-11-06; China, Hong Kong
# and Chinese Taipei 1991 (Seoul); Mexico and Papua New Guinea 1993; Chile 1994; Peru, Russia
# and Viet Nam 1998 (https://www.apec.org/ "About APEC").  Years are from that page; the days
# are the dates of the respective ministerial meetings and [unverified].  Hong Kong joined as
# "Hong Kong, China" and Taiwan as "Chinese Taipei" (code TWN).
_APEC = """\
AUS 1989-11-06
BRN 1989-11-06
CAN 1989-11-06
IDN 1989-11-06
JPN 1989-11-06
KOR 1989-11-06
MYS 1989-11-06
NZL 1989-11-06
PHL 1989-11-06
SGP 1989-11-06
THA 1989-11-06
USA 1989-11-06
CHN 1991-11-12
HKG 1991-11-12
TWN 1991-11-12
MEX 1993-11-17
PNG 1993-11-17
CHL 1994-11-11
PER 1998-11-14
RUS 1998-11-14
VNM 1998-11-14
"""

# CPTPP: date the agreement entered into force for each party, from the New Zealand MFAT
# treaty page https://www.mfat.govt.nz/en/about-us/who-we-are/treaties/comprehensive-and-
# progressive-agreement-for-tpp (read 2026-11-27).  That table prints Japan's date as
# 30/12/2019; Japan ratified on 2018-07-06 and the agreement entered into force for the first
# six ratifiers on 2018-12-30, so 2018-12-30 is used (the printed year looks like a typo).
# United Kingdom: "The Protocol entered into force on 15 December 2024" (MFAT page on the United
# Kingdom's accession).  The treaty table prints 22/02/2025 for the United Kingdom and has other
# typos (Australia's 2024 date is printed 24/12/2025), so the accession page is used.  Parties
# that have not yet completed accession (Costa Rica etc.) are excluded.
_CPTPP = """\
AUS 2018-12-30
CAN 2018-12-30
MEX 2018-12-30
NZL 2018-12-30
SGP 2018-12-30
JPN 2018-12-30
VNM 2019-01-14
PER 2021-09-19
MYS 2022-11-29
CHL 2023-02-21
BRN 2023-07-12
GBR 2024-12-15
"""

# RCEP: entry into force per party, RCEP Secretariat "List of RCEP Parties Implementing the
# Agreement" (https://rcepsec.org/wp-content/uploads/2024/08/4.-List-of-RCEP-Parties-
# Implementing-the-Agreement-updated.pdf, read 2026-11-27).
_RCEP = """\
AUS 2022-01-01
BRN 2022-01-01
KHM 2022-01-01
CHN 2022-01-01
JPN 2022-01-01
LAO 2022-01-01
NZL 2022-01-01
SGP 2022-01-01
THA 2022-01-01
VNM 2022-01-01
KOR 2022-02-01
MMR 2022-03-03
MYS 2022-03-18
IDN 2023-01-02
PHL 2023-06-02
"""


def _stints(text: str) -> tuple[tuple[str, date, date | None], ...]:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        code = parts[0]
        if code not in _COUNTRY and code not in _AGGREGATE_NAMES:
            raise RuntimeError(f"unknown code {code!r} in membership table")
        end = date.fromisoformat(parts[2]) if len(parts) > 2 else None
        rows.append((code, date.fromisoformat(parts[1]), end))
    return tuple(rows)


_DATED = {
    "ASEAN": _stints(_ASEAN),
    "ASEAN+3": _stints(_ASEAN_PLUS_3),
    "EU": _stints(_EU),
    "EA": _stints(_EA),
    "G7": _stints(_G7),
    "G20": _stints(_G20),
    "BRICS": _stints(_BRICS),
    "OECD": _stints(_OECD),
    "APEC": _stints(_APEC),
    "CPTPP": _stints(_CPTPP),
    "RCEP": _stints(_RCEP),
}
_G20_BLOC_STINTS = _stints(_G20_BLOCS)
_EA_N = re.compile(r"^EA(\d{2})$")


def _today() -> date:
    return datetime.now(UTC).date()


def _check_date(on: date | None) -> date:
    if on is None:
        return _today()
    if isinstance(on, datetime) or not isinstance(on, date):
        raise MacroError(f"on must be a datetime.date, not {type(on).__name__}")
    return on


def _active(stints: Iterable[tuple[str, date, date | None]], on: date) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for code, start, end in stints:
        if start <= on and (end is None or on <= end):
            seen[code] = None
    return tuple(sorted(seen))


def _canonical(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise MacroError("group or code must be a non-empty string")
    key = name.strip().upper()
    return _ALIASES.get(key, key)


def country(code: str) -> Country:
    """The :class:`Country` for an ISO3 code; aggregates raise ``MacroError``."""
    key = code.strip().upper() if isinstance(code, str) else ""
    try:
        return _COUNTRY[key]
    except KeyError:
        raise MacroError(f"unknown country code {code!r}") from None


def is_aggregate(code: str) -> bool:
    """True for World Bank aggregates (``WLD``, ``EAS``), VietQuant groups and ``EA<nn>``."""
    key = _canonical(code)
    return key in _AGGREGATE_NAMES or _EA_N.match(key) is not None


def group_names() -> tuple[str, ...]:
    """Groups for which :func:`members` returns countries, sorted."""
    return tuple(sorted({*_DATED, *_WB_GROUPS}))


def disputed(group: str) -> dict[str, str]:
    """Members of ``group`` whose membership is contested, with the reason."""
    return dict(_DISPUTED.get(_canonical(group), {}))


def _ea_snapshot(count: int) -> tuple[str, ...]:
    """Euro area as it stood from the day it first had ``count`` members until the next change."""
    for day in sorted({start for _, start, _ in _DATED["EA"]}):
        found = _active(_DATED["EA"], day)
        if len(found) == count:
            return found
    raise MacroError(f"the euro area never had exactly {count} members")


def members(group: str, on: date | None = None, *, include_blocs: bool = False) -> tuple[str, ...]:
    """ISO3 codes in ``group`` on ``on`` (default: today, UTC), sorted.

    Dated groups follow their accession and exit days; the World Bank region and income groups
    are today's classification whatever ``on`` is (so they are look-ahead for past dates).
    ``EA<nn>`` (``EA20``) is the euro area when it first had ``nn`` members.
    ``include_blocs`` adds the non-country members of ``G20`` (``EUU``, ``AFU``).
    """
    key = _canonical(group)
    day = _check_date(on)
    ea = _EA_N.match(key)
    if ea:
        return _ea_snapshot(int(ea.group(1)))
    if key in _DATED:
        found = _active(_DATED[key], day)
        if include_blocs and key == "G20":
            found = tuple(sorted((*found, *_active(_G20_BLOC_STINTS, day))))
        return found
    if key in _WB_GROUPS:
        field = "income" if key in ("HIC", "UMC", "LMC", "LIC") else "region"
        return tuple(sorted(c.code for c in _COUNTRY.values() if getattr(c, field) == key))
    if key in _AGGREGATE_NAMES:
        raise MacroError(f"aggregate {key!r} has no member list in this table")
    raise MacroError(f"unknown group {group!r}; choose from {list(group_names())}")


def resolve(codes_or_groups: str | Iterable[str], on: date | None = None) -> tuple[str, ...]:
    """Expand groups to ISO3 codes (members on ``on``); countries pass through.

    Order is first appearance, without duplicates.  Aggregates without a member list and
    unknown names raise ``MacroError``.
    """
    items = [codes_or_groups] if isinstance(codes_or_groups, str) else list(codes_or_groups)
    day = _check_date(on)
    out: dict[str, None] = {}
    for item in items:
        key = _canonical(item)
        if key in _COUNTRY:
            out[key] = None
        else:
            for code in members(key, day):
                out[code] = None
    return tuple(out)
