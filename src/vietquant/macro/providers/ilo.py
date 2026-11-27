"""ILOSTAT SDMX web service (``sdmx.ilo.org/rest``), keyless.

Series code: ``"<flow>/<key>"`` (agency ``ILO``) or ``"ILO,<flow>[,<version>]/<key>"``.  The
key must have one position per dimension (a wildcard is an empty position but the dots must
all be present), for example ``"DF_UNE_DEAP_SEX_AGE_RT/VNM.A.UNE_DEAP_RT.SEX_T.AGE_YTHADULT_YGE15"``
(unemployment rate, Viet Nam, annual, total sex, 15+).  ``dimensions()`` lists the positions.

Vintages: not offered; ``vintage=`` is refused.

Terms: https://www.ilo.org/rights-and-permissions (datasets and metadata published as of
3 May 2023 are CC BY 4.0; earlier datasets are not automatically licensed, check each).
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class IloProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="ilo",
        title="ILOSTAT (SDMX 2.1)",
        coverage="labour statistics for most countries: employment, unemployment, wages, hours",
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless; the service may answer 'The service is unavailable' under load",
        terms_url="https://www.ilo.org/rights-and-permissions",
        docs_url="https://ilostat.ilo.org/resources/sdmx-tools/",
        license="CC BY 4.0 for datasets published as of 2023-05-03 (ILO rights and permissions)",
        verified="keyless search and fetch, 2026-11-27 (unemployment rate VNM, 10 annual points)",
        notes=(
            "code '[ILO,]<flow>[,<version>]/<key>'; the key needs every dimension position",
            "no vintages offered",
        ),
    )
    service = SdmxService(
        base="https://sdmx.ilo.org/rest",
        data_accept="application/vnd.sdmx.data+csv",
        structure_accept="application/vnd.sdmx.structure+json; version=1.0; charset=utf-8",
        flows_path="dataflow/ILO",
        default_agency="ILO",
        per_second=0.5,
    )
    # [unverified] conservative: ILOSTAT updates follow national statistical offices; annual
    # labour force survey results often arrive more than a year after the period
    # (https://ilostat.ilo.org/resources/methods/ and the release calendar on the ILOSTAT site).
    publication_lag = {"M": 120, "Q": 150, "A": 540}
