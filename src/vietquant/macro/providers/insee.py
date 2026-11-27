"""INSEE BDM time series API (SDMX 2.1 at ``api.insee.fr/series/BDM``).

Series code: ``"SERIES_BDM/<idbank>"`` (agency ``FR1``) or a thematic flow
``"<flow>/<key>"``; an *idbank* is the numeric series id shown on insee.fr, for example
``"SERIES_BDM/001769682"`` (consumer price index, monthly).  INSEE answers only SDMX-ML structure
specific XML, parsed with ``xml.etree`` after rejecting DOCTYPE and entity declarations.

Key: probed on 2026-11-27, the endpoints answered without an API key or token (rate limit
header ``X-Rate-Limit-Limit: 100``), so ``requires_key`` is false; INSEE's developer portal may
change that, and a 401/403 would surface as an ``AdapterError``.

Vintages: not offered; ``vintage=`` is refused.

Terms: https://www.insee.fr/en/information/2409130 (public information is under Open Licence
2.0, Etalab, https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
"""

from __future__ import annotations

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService


class InseeProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="insee",
        title="INSEE BDM time series (SDMX 2.1)",
        coverage="French macro and micro time series: prices, accounts, labour, surveys",
        areas=("FRA",),
        requires_key=False,
        free_tier="keyless when probed 2026-11-27; 100 requests per minute reported",
        terms_url="https://www.insee.fr/en/information/2409130",
        docs_url="https://www.data.gouv.fr/dataservices/api-series-chronologiques",
        license="Open Licence 2.0 (Licence Ouverte, Etalab)",
        verified="keyless search and fetch, 2026-11-27 (SERIES_BDM idbank 001769682, 12 points)",
        notes=(
            "code '[FR1,]<flow>[,<version>]/<key>'; SERIES_BDM takes an idbank",
            "XML only; key requirement probed keyless on 2026-11-27",
            "no vintages offered; LAST_UPDATE is series level and is not used as a release date",
        ),
    )
    service = SdmxService(
        base="https://api.insee.fr/series/BDM",
        data_format="xml",
        data_accept="application/xml",
        structure_format="xml",
        structure_accept="application/xml",
        flows_path="dataflow/FR1/all/latest",
        default_agency="FR1",
        per_second=1.0,
    )
    # [unverified] conservative: INSEE publishes a calendar at
    # https://www.insee.fr/en/information/2410168 (CPI final about two weeks after month end,
    # quarterly accounts about 60 days).
    publication_lag = {"M": 45, "Q": 75, "A": 400}
