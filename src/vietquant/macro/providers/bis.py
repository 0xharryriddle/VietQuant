"""BIS statistics (SDMX at ``stats.bis.org/api/v2``), keyless.

Series code: ``"<flow>/<key>"`` (agency ``BIS``, latest version) or the full
``"BIS,<flow>,<version>/<key>"``, for example ``"WS_CBPOL/D.US"`` (central bank policy rate of
the United States, daily).  Dataflows of interest: ``WS_CBPOL`` policy rates, ``WS_XRU`` and
``WS_EER`` exchange rates, ``WS_CREDIT_GAP`` and ``WS_TC`` credit, ``WS_SPP`` / ``WS_CPP``
property prices, ``WS_DSR`` debt service ratios, ``WS_GLI`` global liquidity.  BIS policy rates
do not cover Vietnam.  Country codes in BIS keys are ISO 3166 alpha-2 (``US``), so ``area`` of
the metadata stays empty.

Vintages: the API offers none, so ``vintage=`` is refused.

Terms: https://data.bis.org/help/legal (unrestricted use if the BIS is cited, the statistics
are not presented misleadingly and no extra charge is made for them in a commercial product;
the API may be rate limited or suspended per IP at the BIS's discretion).
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class BisProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="bis",
        title="BIS Data Portal (SDMX v2)",
        coverage=(
            "policy rates, exchange rates, credit-to-GDP, property prices, debt service and "
            "global liquidity indicators"
        ),
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless; BIS may limit or suspend an IP without notice",
        terms_url="https://data.bis.org/help/legal",
        docs_url="https://stats.bis.org/api-doc/v2/",
        license="BIS terms of permitted use of statistics (cite BIS; unrestricted otherwise)",
        verified="keyless search and fetch, 2026-11-27 (WS_CBPOL/D.US, 90 daily points)",
        notes=(
            "code '[BIS,]<flow>[,<version>]/<key>'; agency defaults to BIS",
            "WS_CBPOL has no Vietnam; BIS area codes are ISO alpha-2",
            "no vintages offered",
        ),
    )
    service = SdmxService(
        base="https://stats.bis.org/api/v2",
        path="3.0",
        time="2.1",
        data_accept="application/vnd.sdmx.data+csv;version=1.0.0",
        structure_accept="application/vnd.sdmx.structure+json;version=1.0.0",
        structure_prefix="structure/",
        flows_path="structure/dataflow/BIS/*/*",
        default_agency="BIS",
        default_version="+",
        wildcard="*",
        per_second=1.0,
    )
    # BIS release calendar https://www.bis.org/statistics/relcal.htm (read 2026-12-23, releases
    # 2023-2027): quarterly credit, debt service and credit gaps come 156-171 days after quarter
    # end (2023-Q1 on 2023-09-18); monthly property prices up to 61 days (May 2026 on
    # 2026-07-31), cross-border claims 59, policy rates, exchange rates and CPI within 32.
    # Daily policy and exchange rates are updated weekly; D is [unverified].
    publication_lag = {"D": 45, "M": 65, "Q": 175, "A": 400}
