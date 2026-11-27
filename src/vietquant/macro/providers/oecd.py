"""OECD data explorer (SDMX 2.1 at ``sdmx.oecd.org/public/rest``), keyless.

Series code: ``"<agency>,<flow>[,<version>]/<key>"``; the agency is required because OECD
dataflows live under many agencies, for example
``"OECD.SDD.STES,DSD_STES@DF_CLI/JPN.M.LI.IX._Z.AA...H"`` (composite leading indicators for
Japan).  Flow ids contain ``@``.  Omit the version for the latest.  Periods arrive as ``2025``,
``2025-Q1`` and ``2025-03``.

Vintages: the public API has no revision or vintage dimension for most dataflows, so ``vintage=``
is refused; the store dates points by the first fetch or by a publication lag.

Terms: https://www.oecd.org/en/about/terms-conditions.html (data published as of 1 July 2024
are open under CC BY 4.0 unless stated otherwise; earlier data follow the OECD terms).
The OECD may cap anonymous data queries per hour per IP address [unverified]; calls are throttled.
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class OecdProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="oecd",
        title="OECD Data Explorer (SDMX 2.1)",
        coverage="OECD leading indicators, national accounts, prices, labour, trade, finance",
        areas=("WLD", "OECD"),
        requires_key=False,
        free_tier="keyless; [unverified] hourly per-IP caps; client waits 10 s per call",
        terms_url="https://www.oecd.org/en/about/terms-conditions.html",
        docs_url="https://sdmx.oecd.org/public/rest/",
        license="CC BY 4.0 for data published as of 2024-07-01 (OECD Terms & Conditions)",
        verified="keyless search and fetch, 2026-11-27 (DF_CLI JPN monthly 2025, 12 points)",
        notes=(
            "code '<agency>,<flow>[,<version>]/<key>'; agency required",
            "no vintages offered on the public API",
            "[unverified] anonymous per-IP hourly query caps may apply; client waits 10 s per call",
            "[unverified] licence read from OECD's 2024-07 open-access announcement; the terms "
            "page itself blocks automated fetches (HTTP 403) so check it before redistributing",
        ),
    )
    service = SdmxService(
        base="https://sdmx.oecd.org/public/rest",
        data_accept="application/vnd.sdmx.data+csv; charset=utf-8",
        structure_accept="application/vnd.sdmx.structure+json;version=1.0",
        flows_path="dataflow/all",
        per_second=0.1,
    )
    # [unverified] conservative: OECD MEI/CLI appear about 5-6 weeks after month end, quarterly
    # accounts about 3-4 months; release calendar https://www.oecd.org/en/data/insights.html
    publication_lag = {"D": 7, "M": 60, "Q": 120, "A": 400}
