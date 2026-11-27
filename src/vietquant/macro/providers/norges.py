"""Norges Bank open data (SDMX REST at ``data.norges-bank.no/api``), keyless.

Series code: ``"<flow>/<key>"`` (agency ``NB``), for example ``"EXR/B.USD.NOK.SP"`` (USD in
NOK, business-daily spot, fixed against the ECB concertation at 14:15 CET).  Dataflows are
exchange rates (``EXR``), interest rates including the policy rate and Nowa (``IR``), government
debt, banks' liquidity and the regional network survey
(https://www.norges-bank.no/en/topics/statistics/open-data/guide-data-warehouse).

Wire format (checked live 2026-11-27): ``format=csv`` returns SDMX-CSV with a ``;`` delimiter,
``.`` decimals, and a label column after every code column; ``UNIT_MULT`` carries the power of
ten (``2`` for currencies quoted per 100 units).  With ``Accept: */*`` and no ``format`` the
service answers 406, so the format parameter is always sent.  Structures come from
``dataflow/NB/<flow>?references=descendants&detail=full``.

Vintages: none; ``vintage=`` is refused.

Terms: Norwegian Licence for Open Government Data (NLOD) 2.0, as listed for the dataset at
https://data.norge.no/nb/datasets/23076ce8-b442-407c-817f-0d4ec3cbe744/api-for-apne-data;
quote Norges Bank as the source (NLOD 2.0 asks for attribution: https://data.norge.no/nlod/en/2.0).
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import ClassVar

from vietquant.macro.model import FetchResult
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import SdmxProvider, SdmxService, parse_code

__all__ = ["NorgesProvider"]


class NorgesProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="norges",
        title="Norges Bank open data (SDMX)",
        coverage="Norwegian krone exchange rates, policy rate, Nowa, government securities",
        areas=("NOR",),
        requires_key=False,
        free_tier="keyless; no limit stated, so this client sends at most one request a second",
        terms_url="https://data.norge.no/nlod/en/2.0",
        docs_url="https://www.norges-bank.no/en/topics/statistics/open-data/",
        license="Norwegian Licence for Open Government Data (NLOD) 2.0: attribute Norges Bank",
        verified="keyless search, dimensions and fetch, 2026-11-27 (EXR spot, IR policy rate)",
        notes=(
            "code '<flow>/<key>' (EXR/B.USD.NOK.SP); agency NB",
            "UNIT_MULT is read as the scale (2 = quoted per 100 foreign units)",
            "the dataset page on data.norge.no lists the NLOD licence; Norges Bank's page does not",
            "no vintages offered",
        ),
    )
    service = SdmxService(
        base="https://data.norges-bank.no/api",
        data_accept="",
        data_params={"format": "csv"},
        structure_format="xml",
        structure_accept="application/xml",
        flows_path="dataflow/NB",
        default_agency="NB",
        per_second=1.0,
    )
    # Exchange rates are fixed at 14:15 CET and available the same afternoon
    # (collection indicator in the data: "ECB concertation time 14:15 CET").  Other lags are
    # [unverified] conservative; Norges Bank states no per-frequency lag.
    publication_lag: ClassVar[dict[str, int]] = {"D": 1, "W": 14, "M": 45, "Q": 100, "A": 400}
    #: No limit or cache time is stated; one minute is a polite [unverified] floor for rates
    #: that change once per business day.
    min_interval_s: ClassVar[float] = 60.0

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        """As the base class, then state units the way the dataflows mean them.

        ``EXR`` quotes ``UNIT_MULT`` 2 for currencies given per 100 foreign units, which is not
        a scale of the value: the unit becomes ``"NOK per 100 HUF"`` and the scale 0.  ``IR``
        uses the unit code ``R`` ("Rate"), which is a percentage rate.
        """
        result = super().fetch(code, start=start, end=end, vintage=vintage)
        _, flow, _, key = parse_code(code, self.service)
        parts = key.split(".")
        meta = result.meta
        if flow == "EXR" and len(parts) == 4 and parts[1].isalpha() and parts[2].isalpha():
            base, quote = parts[1], parts[2]
            units = 10**meta.scale
            meta = dataclasses.replace(
                meta,
                title=f"{base}/{quote} exchange rate ({parts[3]})",
                unit=f"{quote} per {units if units > 1 else 1} {base}",
                scale=0,
            )
        elif flow == "IR" and meta.unit == "R":
            meta = dataclasses.replace(meta, unit="Percent")
        return dataclasses.replace(result, meta=meta)
