"""ECB Data Portal (SDMX 2.1 at ``data-api.ecb.europa.eu/service``), keyless.

Series code: ``"<flow>/<key>"`` (agency ``ECB``, latest version) or ``"ECB,<flow>/<key>"``, for
example ``"EXR/D.USD.EUR.SP00.A"`` (euro reference rate, US dollar, daily).  Data are requested
as ``format=csvdata`` (the ECB's SDMX-CSV 1.0 flavour with a ``KEY`` column); dataflow and
structure lists are SDMX-ML, parsed with ``xml.etree``.  ``TITLE``, ``UNIT`` and ``UNIT_MULT``
columns fill the metadata.

Vintages: the web service has ``updatedAfter`` (changes since an instant) but no point-in-time
replay, so ``vintage=`` is refused.

Terms: https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html
(free reuse of ESCB statistics if the source is quoted and the statistics are not modified).
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class EcbProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="ecb",
        title="ECB Data Portal (SDMX 2.1)",
        coverage="euro area and ECB statistics: exchange rates, rates, money, prices, banking",
        areas=("EA20", "EU27"),
        requires_key=False,
        free_tier="keyless",
        terms_url=(
            "https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework"
            "/html/usage_policy.en.html"
        ),
        docs_url="https://data.ecb.europa.eu/help/api/overview",
        license="ESCB reuse policy: free reuse, source quoted, statistics not modified",
        verified="keyless search and fetch, 2026-11-27 (EXR/D.USD.EUR.SP00.A, 63 daily points)",
        notes=(
            "code '[ECB,]<flow>/<key>'; agency defaults to ECB",
            "area codes in keys are ECB specific (U2 = euro area); metadata area is left empty",
            "no vintages offered",
        ),
    )
    service = SdmxService(
        base="https://data-api.ecb.europa.eu/service",
        data_accept="",
        data_params={"format": "csvdata"},
        structure_format="xml",
        structure_accept="application/vnd.sdmx.structure+xml;version=2.1",
        flows_path="dataflow/ECB",
        default_agency="ECB",
        per_second=2.0,
    )
    # Euro reference rates are published each working day around 16:00 CET:
    # https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html
    # Other lags are [unverified] conservative (no per-frequency lag is stated by the ECB).
    publication_lag = {"D": 1, "W": 14, "M": 45, "Q": 100, "A": 400}
