"""Deutsche Bundesbank time series database (SDMX REST at ``api.statistiken.bundesbank.de``),
keyless.

Series code: ``"<flow>/<key>"``, for example ``"BBEX3/D.USD.EUR.BB.AC.000"`` (ECB euro
reference rate, US dollar, daily).  Time-series ids shown on the Bundesbank site are the flow
and key joined by a dot (``BBEX3.D.USD.EUR.BB.AC.000``): put the first dot-separated part
before the slash.

Wire format (checked live 2026-11-27): the service rejects ``BBK,<flow>`` flow references, so
data URLs carry the bare flow (``SdmxService.versioned = False``).  Asking with
``Accept: application/vnd.sdmx.data+csv;version=1.0.0`` returns SDMX-CSV with a ``;``
delimiter, ISO ``TIME_PERIOD`` values and ``.`` decimals; ``BBK_TITLE``, ``BBK_UNIT``,
``BBK_UNIT_MULT`` and ``BBK_STD_FREQ`` columns fill the metadata.  The default ``format=csv``
(``bbk_csv``) is a different, German-formatted layout (decimal comma, a metadata block above
the data) and is not used.  The service rejects ``*`` in a key outside one flow, so give a full
key; empty positions (``D..EUR.BB.AC.000``) match several series and are refused here with a
list of matches.  The dataflow list is ``metadata/dataflow/BBK``; structures are
``metadata/dataflow/BBK/<flow>?references=descendants``.

Vintages: the real-time flows (``BBKRT``) have vintage parameters, but this client does not
use them; ``vintage=`` is refused.

Terms: ESCB statistics reuse policy, which the Bundesbank applies to its statistics
(https://www.bundesbank.de/en/homepage/user-information/terms-of-use-regarding-the-reuse-of-escb-statistics-621188):
free reuse when the source is quoted.  Documentation of the API:
https://statistiken.bundesbank.de/statistiken-en/help-991452?article=bundesbank-sdmx-web-service-api-991448
"""

from __future__ import annotations

from typing import ClassVar

from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService

__all__ = ["BundesbankProvider"]

_TERMS = (
    "https://www.bundesbank.de/en/homepage/user-information/"
    "terms-of-use-regarding-the-reuse-of-escb-statistics-621188"
)


class BundesbankProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="bundesbank",
        title="Deutsche Bundesbank time series database (SDMX)",
        coverage="German and euro-area exchange rates, rates, money, banking, balance of payments",
        areas=("DEU", "EA20"),
        requires_key=False,
        free_tier="keyless; replies are cached 180 s, so poll a series at most every 3 minutes",
        terms_url=_TERMS,
        docs_url=(
            "https://statistiken.bundesbank.de/statistiken-en/help-991452"
            "?article=bundesbank-sdmx-web-service-api-991448"
        ),
        license="ESCB statistics reuse policy: free reuse, source quoted",
        verified="keyless search, dimensions and fetch, 2026-11-27 (BBEX3/D.USD.EUR.BB.AC.000)",
        notes=(
            "code '<flow>/<key>' (BBEX3/D.USD.EUR.BB.AC.000); the bare flow is sent",
            "full keys only: the service allows the '*' wildcard in one flow only",
            "metadata area is left empty; titles are German or English as the Bundesbank has them",
            "no vintages offered (BBKRT real-time vintages are not used)",
        ),
    )
    service = SdmxService(
        base="https://api.statistiken.bundesbank.de/rest",
        data_accept="application/vnd.sdmx.data+csv;version=1.0.0",
        structure_format="xml",
        structure_accept="application/vnd.sdmx.structure+xml;version=2.1",
        structure_prefix="metadata/",
        flows_path="metadata/dataflow/BBK",
        default_agency="BBK",
        versioned=False,
        per_second=1.0,
    )
    # The euro reference rate (BBEX3) is published the afternoon of each working day
    # (series comment: ECB rates fixed at 14:15, series updated 15:58 on 2026-11-26).  Other lags
    # are [unverified] conservative: the Bundesbank states no per-frequency lag.
    publication_lag: ClassVar[dict[str, int]] = {"D": 1, "W": 14, "M": 45, "Q": 100, "A": 400}
    #: Replies carry ``cache-control: max-age=180`` (observed 2026-11-27).
    min_interval_s: ClassVar[float] = 180.0
