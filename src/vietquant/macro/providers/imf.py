"""IMF data portal (SDMX 3.0): CPI, BOP, GFS, national accounts, WEO and more, keyless.

Series code: ``"<agency>,<flow>[,<version>]/<key>"`` with the key in the flow's dimension order,
for example ``"IMF.STA,CPI/VNM.CPI._T.IX.M"`` (the agency defaults to ``IMF.STA`` and the version
to the latest stable one, so ``"CPI/VNM.CPI._T.IX.M"`` works too).  Use ``dimensions()`` /
``codes()`` to build keys.  Time filters use ``c[TIME_PERIOD]`` and periods arrive as
``2025-M01``, ``2025-Q1`` or ``2025``.

Vintages: the portal publishes frozen snapshots as separate dataflows named
``<FLOW>_<YYYY>_<MON>_VINTAGE`` (for example ``WEO_2025_OCT_VINTAGE`` of ``IMF.RES:WEO``), each
carrying ``ORIGIN`` (the live flow) and ``REF_PERIOD`` annotations (``2025-10-14`` for WEO,
``2026-M02`` for CPI) in ``GET /structure/dataflow``.  ``fetch(..., vintage=t)`` reads the
latest snapshot whose reference period ended before ``t`` and stamps every point with
``pit="vintage"``, ``available_at`` = midnight UTC after the reference day (end of the reference
month for month-stamped vintages; the source gives no hour, so this is conservative) and
``revision`` = the vintage label.  Without ``vintage=`` the live flow is read and points carry
no instant.

Terms: https://www.imf.org/en/about/copyright-and-terms (special terms for statistical data:
reuse allowed with attribution and unaltered; systematic or bulk automated download and
commercial reuse need IMF permission, so keep calls few and targeted).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from vietquant.adapters.base import AdapterError
from vietquant.macro.model import period_end
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.sdmx import Flow, SdmxProvider, SdmxService, normalise_period

_WEO = "https://www.imf.org/en/Publications/WEO"


class ImfProvider(SdmxProvider):
    info = MacroProviderInfo(
        name="imf",
        title="IMF data portal (SDMX 3.0)",
        coverage=(
            "IMF CPI, balance of payments, government finance, national accounts, monetary and "
            "financial statistics, World Economic Outlook and frozen vintages"
        ),
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless; fair-use rate limits, no bulk automated download",
        terms_url="https://www.imf.org/en/about/copyright-and-terms",
        docs_url="https://portal.api.imf.org/",
        license=(
            "IMF Copyright and Usage: special terms for statistical data (attribution, "
            "unaltered; no systematic download or commercial reuse without permission)"
        ),
        vintages=True,
        verified=(
            "keyless search, fetch and WEO vintages, 2026-11-27 (CPI VNM monthly 2025, 12 "
            "points; WEO NGDP_RPCH VNM by Apr 2026 and Oct 2025 vintage)"
        ),
        notes=(
            "code '<agency>,<flow>[,<version>]/<key>'; agency defaults to IMF.STA",
            "vintage= selects a *_VINTAGE snapshot dataflow by its ORIGIN and REF_PERIOD",
            "month-stamped vintages are dated at the end of that month (no hour is published)",
            "search lists live dataflows only; vintage snapshots are hidden",
        ),
    )
    service = SdmxService(
        base="https://api.imf.org/external/sdmx/3.0",
        path="3.0",
        time="3.0-date",
        data_accept="application/vnd.sdmx.data+csv;version=2.0.0",
        structure_accept="application/vnd.sdmx.structure+json",
        structure_prefix="structure/",
        flows_path="structure/dataflow/*/*/*",
        default_agency="IMF.STA",
        default_version="+",
        wildcard="*",
        per_second=2.0,
    )
    # [unverified] conservative: IMF statistics follow national compilers' releases (see the
    # data release calendar https://www.imf.org/en/Data); the WEO is dated through vintages.
    publication_lag = {"D": 7, "M": 90, "Q": 150, "A": 400}

    def _skip_flow(self, flow: Flow) -> bool:
        return bool(flow.origin)

    def _vintage_flow(
        self, agency: str, flow: str, version: str, vintage: datetime
    ) -> tuple[str, str, str, datetime, str]:
        origin = f"{agency}:{flow}"
        best: dict[str, tuple[tuple[int, ...], Flow]] = {}
        for item in self.flows():
            if item.origin.partition("(")[0] != origin or not item.ref_period:
                continue
            rank = tuple(int(p) if p.isdigit() else 0 for p in item.version.split("."))
            if item.id not in best or rank > best[item.id][0]:
                best[item.id] = (rank, item)
        dated: list[tuple[datetime, Flow]] = []
        for _, item in best.values():
            try:
                day = period_end(normalise_period(item.ref_period))
            except ValueError:
                continue
            dated.append((datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(1), item))
        if not dated:
            raise AdapterError(f"imf: no vintage snapshots are published for {origin}")
        dated.sort(key=lambda pair: pair[0])
        usable = [pair for pair in dated if pair[0] <= vintage]
        if not usable:
            raise AdapterError(
                f"imf: no {origin} vintage was public by {vintage.isoformat()}; the earliest "
                f"is {dated[0][1].ref_period} ({dated[0][1].id})"
            )
        instant, chosen = usable[-1]
        return chosen.agency, chosen.id, chosen.version, instant, chosen.ref_period
