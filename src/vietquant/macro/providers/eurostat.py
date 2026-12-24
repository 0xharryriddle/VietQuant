"""Eurostat dissemination API (SDMX 2.1), keyless.

Series code: ``"<flow>/<key>"`` (agency ``ESTAT``) or ``"ESTAT,<flow>[,<version>]/<key>"``, for
example ``"prc_hicp_midx/M.I15.CP00.EA"`` (HICP index, euro area, monthly).  Data are requested
with ``format=SDMX-CSV`` (Eurostat's ``Accept`` header ignores CSV and returns generic XML);
``LAST UPDATE`` is a dataset-level timestamp, not a per-observation release date, so points
carry no instant.  The full dataflow list is a 7 MB SDMX-ML download; it is cached per instance.

Vintages: not offered; ``vintage=`` is refused.

Terms: https://ec.europa.eu/eurostat/en/help/copyright-notice (reuse, also commercial, is
authorised with source acknowledgement; data for countries outside the EU/EFTA/candidates, such
as the United States or Japan, are non-commercial only).
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class EurostatProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="eurostat",
        title="Eurostat dissemination API (SDMX 2.1)",
        coverage="EU, euro area and member state statistics: prices, national accounts, labour",
        areas=("EU27", "EA20"),
        requires_key=False,
        free_tier="keyless",
        terms_url="https://ec.europa.eu/eurostat/en/help/copyright-notice",
        docs_url="https://ec.europa.eu/eurostat/web/user-guides/data-browser/api-data-access/api-getting-started/sdmx2.1",
        license=(
            "Eurostat copyright notice: reuse authorised with source acknowledged "
            "(Commission Decision 2011/833/EU)"
        ),
        verified="keyless search and fetch, 2026-11-27 (prc_hicp_midx EA, 12 monthly points)",
        notes=(
            "code '[ESTAT,]<flow>[,<version>]/<key>'; agency defaults to ESTAT",
            "no vintages offered; LAST UPDATE is dataset level and is not used as a release date",
            "geo codes are Eurostat's (EA, EA20, DE); metadata area is left empty",
        ),
    )
    service = SdmxService(
        base="https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1",
        data_accept="",
        data_params={"format": "SDMX-CSV"},
        structure_format="xml",
        structure_accept="application/xml",
        flows_path="dataflow/ESTAT/all/latest",
        flows_params={"detail": "allstubs"},
        default_agency="ESTAT",
        per_second=1.0,
        structure_max_bytes=64 * 1024 * 1024,
    )
    # Release pages of https://ec.europa.eu/eurostat/news/release-calendar (read 2026-12-23):
    # industrial production (sts_inpr_m) comes on day 45-46 after month end (February 2025 on
    # 2025-04-15, August 2025 on 2025-10-15); quarterly government debt (gov_10q_ggdebt) after
    # 113-114 days (2025-Q2 on 2025-10-21, 2025-Q3 on 2026-01-22).  HICP, unemployment and GDP
    # come earlier.  D is [unverified].
    publication_lag = {"D": 3, "M": 50, "Q": 125, "A": 400}
