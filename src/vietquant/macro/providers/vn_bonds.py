"""Vietnam government bond yield curve published by the Hanoi Stock Exchange (HNX).

Source: the "Đường cong lợi suất" (yield curve) page of ``hnx.vn``
(https://hnx.vn/trai-phieu/duong-cong-loi-suat.html).  The page loads its table with an
ASP.NET MVC call that we repeat::

    POST https://hnx.vn/ModuleReportBonds/Bond_YieldCurve/SearchAndNextPageYieldCurveData
    pDate=dd/mm/yyyy        ->  HTML fragment with table #_tableDatas

One call returns the whole curve of a trading day: 11 remaining maturities (3, 6, 9 months and
1, 2, 3, 5, 7, 10, 15, 20 years) by three measures, taken from the table headers:

``spot``
    "Spot rate liên tục (%)": continuously compounded spot rate;
``par``
    "Par yield (%)": par yield (the page leaves it empty for 3, 6 and 9 months);
``spot_annual``
    "Spot rate theo năm (%)": annually compounded spot rate.

A day without a curve (weekend, holiday, or a date before the series starts) answers "Không tìm
thấy dữ liệu" and is skipped.  History reaches back at least to 2020-11-26 (checked
2026-11-27).  The page does not say when a curve became public; points carry no ``available_at``
and the store stamps them (``publication_lag`` below).  The method behind the curve is HNX's; the
page states none [unverified].

Access: ``https://hnx.vn/robots.txt`` answers 404, so no crawl rules are published (2026-11-27);
no terms of use were read [unverified].  The provider makes one request per weekday of the
requested range, at most 1 per second, and at most 260 weekdays per call; ask for the rest with a
later ``start``.  A day fetched once is kept in memory for the life of the provider object.

The parser checks the four table headers and raises ``AdapterError`` on anything else.
"""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from html.parser import HTMLParser

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end, period_start
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["VnHnxBonds"]

_INTERMEDIATE_URL = "http://secure.globalsign.com/cacert/gsgccr3evtlsca2025.crt"
# hnx.vn sends only its leaf certificate; stock Python cannot build the chain.  This is the
# missing public intermediate, fetched from the AIA URL of hnx.vn's leaf (GlobalSign's
# repository, https://secure.globalsign.com/cacert/gsgccr3evtlsca2025.crt, DER, converted to PEM):
#   subject:  C=BE, O=GlobalSign nv-sa, CN=GlobalSign GCC R3 EV TLS CA 2025
#   issuer:   OU=GlobalSign Root CA - R3, O=GlobalSign, CN=GlobalSign
#   SHA-256:  1B:29:28:02:1A:4B:89:CF:0F:57:2A:24:36:E9:14:E2:54:12:AD:58:ED:EE:22:1E:6C:7C:3C:54:37:17:9A:26  # noqa: E501
#   notAfter: 2027-07-16 00:00:00 GMT
# It is only an extra trust anchor path for this provider's requests; verification stays on.
_INTERMEDIATE_NOT_AFTER = date(2027, 7, 16)
_INTERMEDIATE_PEM = """-----BEGIN CERTIFICATE-----
MIIElzCCA3+gAwIBAgIRAIPahmyfUtUakxi40OfAMWkwDQYJKoZIhvcNAQELBQAw
TDEgMB4GA1UECxMXR2xvYmFsU2lnbiBSb290IENBIC0gUjMxEzARBgNVBAoTCkds
b2JhbFNpZ24xEzARBgNVBAMTCkdsb2JhbFNpZ24wHhcNMjUwNzE2MDMwNTQ2WhcN
MjcwNzE2MDAwMDAwWjBTMQswCQYDVQQGEwJCRTEZMBcGA1UEChMQR2xvYmFsU2ln
biBudi1zYTEpMCcGA1UEAxMgR2xvYmFsU2lnbiBHQ0MgUjMgRVYgVExTIENBIDIw
MjUwggEiMA0GCSqGSIb3DQEBAQUAA4IBDwAwggEKAoIBAQDEG4l4CpUk556CyXIA
B3ihV2b8sWMNGwnW0wCpuaHHA5rlXpSWE1AD6r9hyGhQOrc45nPOj6Fvsqw8dFZw
FpAJzlk6FxhYP1ve8KPJvIpt6f5v28jOlzfs8c7dJ8ZmqKHB0Zj6RbAvA9vAl2A3
j0mu+ooXN3/QaFvVihDV/SRyOfFBlhPAsRk8y97tLPWx7/4YzfE6NSLKsU1yF+tf
BTttbaXTH/cWY/KQE3ZHTFRo6XouemjPBP9CDXeTR11tm37Bgn3QOj93FHdi1JJp
eNBGEOGvM8qhTV/77kDiUyOvsp4jZOhas6kIRn8nWK7fCPNdFJYi1Ctvd7gnQ1gB
lW71AgMBAAGjggFrMIIBZzAOBgNVHQ8BAf8EBAMCAYYwHQYDVR0lBBYwFAYIKwYB
BQUHAwEGCCsGAQUFBwMCMBIGA1UdEwEB/wQIMAYBAf8CAQAwHQYDVR0OBBYEFGMQ
f+QoM5r4R2BZUn5XEMdN+BcWMB8GA1UdIwQYMBaAFI/wS3+oLkUkrk1Q+mOai97i
3Ru8MHsGCCsGAQUFBwEBBG8wbTAuBggrBgEFBQcwAYYiaHR0cDovL29jc3AyLmds
b2JhbHNpZ24uY29tL3Jvb3RyMzA7BggrBgEFBQcwAoYvaHR0cDovL3NlY3VyZS5n
bG9iYWxzaWduLmNvbS9jYWNlcnQvcm9vdC1yMy5jcnQwNgYDVR0fBC8wLTAroCmg
J4YlaHR0cDovL2NybC5nbG9iYWxzaWduLmNvbS9yb290LXIzLmNybDAtBgNVHSAE
JjAkMAcGBWeBDAEBMAwGCisGAQQBoDIKAQEwCwYJKwYBBAGgMgEBMA0GCSqGSIb3
DQEBCwUAA4IBAQCtcTjIgw+tiW7E+sCTJ36nrC0IOxMpwE+nTaUG1xQJb+QE18vF
cPvEiqv8OonEBkQJFQ1N5YdDu9kydDYXBmIheYD9Z//TlUBnLL7HBje1ugplB0xE
jpU52q0XLxe6nHfeEKnslZ/Q/eDEsjZKxwF51SlGO6ap+09hfdbfMXDkTsfa+yXg
dIxZRCud0QEBTZAow0iCs3rf5wVALhhh2ePEwqxEm1LkUhvkJMLSCobYcJ+vXprK
JijbpPM602H1kqxNcD/nE7aCNm7g5GTaT04SCGYiQJ32r9mhx34peuYz05pY+AA3
aVB22PDvfoNyGZyClRtNt4KKg8dGJlYEhc3D
-----END CERTIFICATE-----
"""
_NAME = "vn_hnx"
_ENDPOINT = "/ModuleReportBonds/Bond_YieldCurve/SearchAndNextPageYieldCurveData"
_URL = f"https://hnx.vn{_ENDPOINT}"
_PAGE = "https://hnx.vn/trai-phieu/duong-cong-loi-suat.html"
_MAX_BODY = 2 * 1024 * 1024
_MAX_DAYS = 260
_DEFAULT_DAYS = 10
_LICENSE = "Hanoi Stock Exchange (HNX) public web page; no licence stated, credit HNX"

# [unverified] conservative: HNX publishes the curve after the session; one day covers it.
publication_lag = {"D": 1}

_HEADERS = ["Kỳ hạn còn lại", "Spot rate liên tục (%)", "Par yield (%)", "Spot rate theo năm (%)"]
_MEASURES = {
    "spot": (1, "continuously compounded spot rate", "Spot rate liên tục"),
    "par": (2, "par yield", "Par yield"),
    "spot_annual": (3, "annually compounded spot rate", "Spot rate theo năm"),
}
_TENORS = {
    "3 tháng": ("3m", "3 months"),
    "6 tháng": ("6m", "6 months"),
    "9 tháng": ("9m", "9 months"),
    "1 năm": ("1y", "1 year"),
    "2 năm": ("2y", "2 years"),
    "3 năm": ("3y", "3 years"),
    "5 năm": ("5y", "5 years"),
    "7 năm": ("7y", "7 years"),
    "10 năm": ("10y", "10 years"),
    "15 năm": ("15y", "15 years"),
    "20 năm": ("20y", "20 years"),
}
_NO_DATA = "Không tìm thấy dữ liệu"


def _catalog() -> dict[str, SeriesMeta]:
    out: dict[str, SeriesMeta] = {}
    for measure, (_column, english, vietnamese) in _MEASURES.items():
        for _vi, (tenor, label) in _TENORS.items():
            code = f"yield_{measure}_{tenor}"
            out[code] = SeriesMeta(
                provider=_NAME,
                code=code,
                title=f"Vietnam government bond yield curve, {label}, {english}",
                frequency="D",
                unit="percent per annum",
                area="VNM",
                concept="gov_bond_10y" if (measure, tenor) == ("par", "10y") else "",
                source_url=_PAGE,
                license=_LICENSE,
                notes=(
                    "HTML parser; fragile if the site layout changes",
                    f"Vietnamese: Đường cong lợi suất trái phiếu Chính phủ, {vietnamese}, "
                    f"kỳ hạn {_vi}",
                    "no publication time stated; the store stamps the points",
                ),
            )
    return out


_SERIES = _catalog()


class _Table(HTMLParser):
    """Rows of the first ``<table>`` of a fragment as lists of cell texts (empty cells kept)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.text: list[str] = []
        self._cell: list[str] | None = None
        self._row: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)
        elif data.strip():
            self.text.append(" ".join(data.split()))


_NUMBER = re.compile(r"^\d+(?:,\d+)?$")


def _number(text: str) -> Decimal | None:
    """A rate with ``,`` as decimal mark and no digit grouping; empty cells are ``None``."""
    if not text:
        return None
    if not _NUMBER.match(text):
        raise AdapterError(f"{_NAME}: {text!r} is not a number; the page layout changed")
    return Decimal(text.replace(",", "."))


def parse_curve(body: bytes) -> dict[str, Decimal] | None:
    """``{code: percent}`` for one day, or ``None`` when HNX has no curve for that date."""
    common.check_size(body, _NAME, _MAX_BODY)
    parser = _Table()
    parser.feed(body.decode("utf-8", "replace"))
    parser.close()
    if not parser.rows:
        if any(_NO_DATA in part for part in parser.text):
            return None
        raise AdapterError(f"{_NAME}: no table in the response; the page layout changed")
    if parser.rows[0] != _HEADERS:
        raise AdapterError(
            f"{_NAME}: table headers are {parser.rows[0]}, expected {_HEADERS}; "
            "the page layout changed"
        )
    if len(parser.rows) == 1:
        if any(_NO_DATA in part for part in parser.text):
            return None
        raise AdapterError(f"{_NAME}: table without rows or notice; the page layout changed")
    out: dict[str, Decimal] = {}
    seen: set[str] = set()
    for row in parser.rows[1:]:
        if len(row) != 4:
            raise AdapterError(f"{_NAME}: row {row} has {len(row)} cells; the page layout changed")
        tenor = _TENORS.get(row[0])
        if tenor is None:
            raise AdapterError(f"{_NAME}: unknown maturity {row[0]!r}; the page layout changed")
        seen.add(tenor[0])
        for measure, (column, _english, _vi) in _MEASURES.items():
            value = _number(row[column])
            if value is not None:
                out[f"yield_{measure}_{tenor[0]}"] = value
    expected = {tenor for tenor, _label in _TENORS.values()}
    if seen != expected:
        raise AdapterError(
            f"{_NAME}: maturities {sorted(expected - seen)} missing; the page layout changed"
        )
    return out


def _weekdays(first: date, last: date) -> list[date]:
    days = []
    day = first
    while day <= last:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


class VnHnxBonds:
    """HNX government bond yield curve, one request per trading day."""

    info = MacroProviderInfo(
        name=_NAME,
        title="HNX government bond yield curve",
        coverage=(
            "Vietnam government bond yield curve by remaining maturity (3 months to 20 years): "
            "spot (continuous and annual) and par yields, daily"
        ),
        areas=("VNM",),
        requires_key=False,
        free_tier="public web page, no key; 1 request per second, one per weekday requested",
        terms_url="https://hnx.vn/",
        docs_url=_PAGE,
        license=_LICENSE,
        vintages=False,
        verified=(
            "keyless fetch of the curve, 2026-11-27, with the embedded GlobalSign intermediate "
            "certificate (hnx.vn omits it from its TLS chain); no environment setup"
        ),
        notes=(
            "HTML parser; fragile if the site layout changes",
            "No publication time is stated; points are stamped by the store",
            "Customs trade statistics and VBMA data are not covered: see the docs page",
        ),
    )

    publication_lag = publication_lag

    def __init__(self, *, today: Callable[[], date] | None = None) -> None:
        self._limiter = RateLimiter(1.0)
        self._days: dict[date, tuple[dict[str, Decimal] | None, bytes]] = {}
        self._today = today or (lambda: datetime.now(UTC).date())

    def _certificate_check(self) -> list[str]:
        """Fail once the embedded certificate has expired; warn during its last 60 days."""
        remaining = (_INTERMEDIATE_NOT_AFTER - self._today()).days
        if remaining < 0:
            raise AdapterError(
                f"{_NAME}: the embedded GlobalSign intermediate certificate expired on "
                f"{_INTERMEDIATE_NOT_AFTER.isoformat()}; update _INTERMEDIATE_PEM in vn_bonds.py "
                f"from {_INTERMEDIATE_URL} (hnx.vn does not send it)"
            )
        if remaining <= 60:
            return [
                f"the embedded GlobalSign intermediate certificate expires on "
                f"{_INTERMEDIATE_NOT_AFTER.isoformat()} ({remaining} days); update "
                "_INTERMEDIATE_PEM in vn_bonds.py"
            ]
        return []

    def _curve(self, day: date) -> tuple[dict[str, Decimal] | None, bytes]:
        cached = self._days.get(day)
        if cached is not None:
            return cached
        form = urllib.parse.urlencode({"pDate": day.strftime("%d/%m/%Y")}).encode()
        body = request(
            "POST",
            _URL,
            body=form,
            headers={
                "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "text/html",
            },
            timeout=30.0,
            limiter=self._limiter,
            extra_ca_pem=_INTERMEDIATE_PEM,
        )
        result = (parse_curve(body), body)
        # The last two days may still change, and a day without a curve may still get one in its
        # first week (published late); older days are final, with or without a curve.
        settled = timedelta(days=1 if result[0] is not None else 7)
        if day < self._today() - settled:
            self._days[day] = result
        return result

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        words = common.query_words(query)
        hits = [
            meta
            for meta in _SERIES.values()
            if common.matches(f"{meta.code} {meta.title} {' '.join(meta.notes)}", words)
        ]
        return hits[: max(limit, 0)]

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage(_NAME, vintage)
        meta = _SERIES.get(code)
        if meta is None:
            raise AdapterError(f"{_NAME}: unknown series {code!r}; use search()")
        today = self._today()
        last = min(period_end(end), today) if end else today
        first = period_start(start) if start else last - timedelta(days=_DEFAULT_DAYS * 2)
        days = _weekdays(first, last)
        warnings: list[str] = list(self._certificate_check())
        if not start:
            days = days[-_DEFAULT_DAYS:]
        if len(days) > _MAX_DAYS:
            # Keep the newest days: a sync or a world panel needs the latest curve; older days
            # are fetched by calling again with an earlier end.
            skipped = days[: len(days) - _MAX_DAYS]
            warnings.append(
                f"{len(days)} weekdays requested; fetched the latest {_MAX_DAYS}, "
                f"continue with end={skipped[-1].isoformat()}"
            )
            days = days[-_MAX_DAYS:]
        points: list[MacroPoint] = []
        bodies: list[bytes] = []
        for day in days:
            curve, body = self._curve(day)
            bodies.append(body)
            if curve is not None and code in curve:
                points.append(MacroPoint(day.isoformat(), curve[code]))
        citation = common.citation(_NAME, _ENDPOINT, {"start": start, "end": end}, bodies)
        return FetchResult(meta, tuple(points), citation, tuple(warnings))
