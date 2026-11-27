"""Australian Bureau of Statistics Data API (SDMX 2.1 at ``data.api.abs.gov.au/rest``), keyless.

Series code: ``"<flow>/<key>"`` (agency ``ABS``) or ``"ABS,<flow>[,<version>]/<key>"``, for
example ``"CPI/1.10001.10.50.Q"`` (all groups CPI, original, Australia, quarterly).  The CPI
flow also has monthly series.  ``REGION`` etc. are ABS numeric codes, so metadata ``area`` is
left empty.

Vintages: the API has no vintage replay; ``vintage=`` is refused.

Terms: https://www.abs.gov.au/website-privacy-copyright-and-disclaimer (ABS content is CC BY 4.0
with attribution to the Australian Bureau of Statistics).
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class AbsProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="abs",
        title="ABS Data API (SDMX 2.1)",
        coverage="Australian CPI, national accounts, labour force, trade and population",
        areas=("AUS",),
        requires_key=False,
        free_tier="keyless",
        terms_url="https://www.abs.gov.au/website-privacy-copyright-and-disclaimer",
        docs_url="https://www.abs.gov.au/about/data-services/application-programming-interfaces-apis/data-api-user-guide",
        license="Creative Commons Attribution 4.0 International (ABS copyright notice)",
        verified="keyless search and fetch, 2026-11-27 (CPI/1.10001.10.50.Q, 8 quarterly points)",
        notes=(
            "code '[ABS,]<flow>[,<version>]/<key>'; agency defaults to ABS",
            "no vintages offered",
        ),
    )
    service = SdmxService(
        base="https://data.api.abs.gov.au/rest",
        data_accept="application/vnd.sdmx.data+csv",
        structure_accept="application/vnd.sdmx.structure+json",
        flows_path="dataflow/all",
        default_agency="ABS",
        per_second=1.0,
    )
    # Quarterly CPI is released about four weeks after quarter end and monthly CPI about a month
    # after the month, per the ABS release calendar https://www.abs.gov.au/release-calendar;
    # bounds below are [unverified] conservative.
    publication_lag = {"M": 45, "Q": 100, "A": 400}
