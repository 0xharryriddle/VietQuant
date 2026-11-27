"""State Bank of Vietnam (NHNN): central exchange rate, policy rates, interbank rates, OMO.

Source: the public pages of ``sbv.gov.vn`` (a Liferay portal).  The portal has no documented data
API, and the statistics portal ``data.sbv.gov.vn`` is a JavaScript application whose API we could
not reach.  Three server-rendered pages hold the numbers, and each shows *the latest publication
only* (no history):

``/vi/tỷ-giá``
    the central rate VND/USD for today with its notice number and issue date, the reference rates
    of the Foreign Exchange Department (buy/sell, 7 currencies) and the weekly cross rates used
    for customs tax valuation (27 currencies);
``/vi/lãi-suất1``
    the refinancing and rediscount rates with decision number and effective date, and the average
    interbank rates by tenor with turnover for the last published day;
``/vi/nghiệp-vụ-thị-trường-mở``
    the latest open market operations auction results.

History therefore builds up in the point-in-time store from repeated fetches; every call records
the current publication, dated by the source's own statement:

* central rate and reference rates: period = the day they apply to; ``available_at`` = end of the
  issue date (central rate, "Ngày ban hành") in Indochina Time, ``pit="vintage"``;
* policy rates: period = the effective date ("Ngày áp dụng"), ``available_at`` = end of the
  decision date ("... ngày dd/mm/yyyy"), ``pit="vintage"``.  An effective date earlier than the
  decision date is common; the point is dated by the decision, so a backtest never sees it earlier;
* interbank rates, OMO and cross rates carry no statement of when they became public, so they are
  left for the store to stamp ``captured``.

Parsers walk the page's text nodes and *validate every header* they rely on; a changed layout
raises ``AdapterError`` instead of being guessed.  Earlier history: load the SBV tables you hold
(for example the exported decisions) with ``vietquant macro import`` / the CSV import path.

Access: ``robots.txt`` of ``www.sbv.gov.vn`` allows all agents (``User-agent: *`` / ``Disallow:``,
fetched 2026-11-27).  The site sits behind a web application firewall that returns HTTP 403 or a
"Request Rejected" page for some client signatures and for bursts of requests (observed
2026-11-27: the plain ``vietquant`` User-Agent was refused intermittently, a ``Mozilla/5.0
(compatible; ...)`` one that still names the project was accepted).  This provider sends the
latter, at most one request every 5 seconds, and reuses a page for 60 seconds.  Terms of use: the
portal states no licence for the statistics; credit "Ngân hàng Nhà nước Việt Nam" when quoting
[unverified: no explicit licence found on the pages read].
"""

from __future__ import annotations

import re
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from html.parser import HTMLParser

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["VnSbv"]

_NAME = "vn_sbv"
_HOST = "https://sbv.gov.vn"
_RATES_PAGE = "/vi/t%E1%BB%B7-gi%C3%A1"
_INTEREST_PAGE = "/vi/l%C3%A3i-su%E1%BA%A5t1"
_OMO_PAGE = "/vi/nghi%E1%BB%87p-v%E1%BB%A5-th%E1%BB%8B-tr%C6%B0%E1%BB%9Dng-m%E1%BB%9F"
_USER_AGENT = "Mozilla/5.0 (compatible; vietquant; +https://github.com/0xharryriddle/VietQuant)"
_MAX_BODY = 4 * 1024 * 1024
_CACHE_SECONDS = 60.0
_ICT = timezone(timedelta(hours=7))
_LICENSE = (
    "Ngân hàng Nhà nước Việt Nam (SBV) public web pages; no licence stated, credit the source"
)

_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_NUMBER = re.compile(r"^-?\d[\d.]*(?:,\d+)?$")

_REF_CURRENCIES = ("USD", "EUR", "JPY", "GBP", "CHF", "AUD", "CAD")
_CROSS_CURRENCIES = (
    "EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "SEK", "NOK", "DKK", "RUB", "NZD", "HKD", "SGD",
    "MYR", "THB", "IDR", "KRW", "INR", "TWD", "CNY", "KHR", "LAK", "MOP", "TRY", "BRL", "PLN",
    "AED",
)  # fmt: skip
_TENORS = {
    "Qua đêm": ("on", "overnight"),
    "1 Tuần": ("1w", "1 week"),
    "2 Tuần": ("2w", "2 weeks"),
    "1 Tháng": ("1m", "1 month"),
    "3 Tháng": ("3m", "3 months"),
    "6 Tháng": ("6m", "6 months"),
    "9 Tháng": ("9m", "9 months"),
}
_POLICY = {
    "Lãi suất tái cấp vốn": ("refinancing_rate", "SBV refinancing rate"),
    "Lãi suất tái chiết khấu": ("rediscount_rate", "SBV rediscount rate"),
}
_OMO_SECTIONS = {
    "Mua kỳ hạn": ("buy", "term purchase of valuable papers"),
    "Bán kỳ hạn": ("sell", "term sale of valuable papers"),
    "Phát hành tín phiếu": ("bill", "SBV bill issuance"),
}
_OMO_ROW = re.compile(r"^- Kỳ hạn (\d+) ngày$")
_OMO_TENORS = ("7", "14", "28", "35", "91")


def _meta(
    code: str,
    title: str,
    frequency: str,
    unit: str,
    concept: str,
    source: str,
    notes: tuple[str, ...] = (),
    scale: int = 0,
) -> SeriesMeta:
    return SeriesMeta(
        provider=_NAME,
        code=code,
        title=title,
        frequency=frequency,
        unit=unit,
        area="VNM",
        concept=concept,
        scale=scale,
        source_url=f"{_HOST}{source}",
        license=_LICENSE,
        notes=("HTML parser; fragile if the site layout changes", *notes),
    )


def _catalog() -> dict[str, SeriesMeta]:
    out: dict[str, SeriesMeta] = {}

    def add(meta: SeriesMeta) -> None:
        out[meta.code] = meta

    add(
        _meta(
            "central_rate_usd",
            "SBV central exchange rate, VND per USD",
            "D",
            "VND per USD",
            "fx_usd",
            _RATES_PAGE,
            (
                "Vietnamese: Tỷ giá trung tâm của Đồng Việt Nam với Đô la Mỹ",
                "Latest published day only; period is the day the rate applies to, "
                "available_at the end of the notice's issue date (ICT)",
            ),
        )
    )
    for ccy in _REF_CURRENCIES:
        for side, vi in (("buy", "Mua"), ("sell", "Bán")):
            add(
                _meta(
                    f"ref_{ccy.lower()}_{side}",
                    f"SBV Foreign Exchange Department reference rate {ccy}/VND, {side}",
                    "D",
                    f"VND per {ccy}",
                    "",
                    _RATES_PAGE,
                    (
                        "Vietnamese: Tỷ giá tham khảo tại Cục Quản lý ngoại hối "
                        f"({vi}); latest published day only",
                    ),
                )
            )
    for ccy in _CROSS_CURRENCIES:
        add(
            _meta(
                f"cross_{ccy.lower()}",
                f"SBV cross rate {ccy}/VND for customs tax valuation",
                "D",
                f"VND per {ccy}",
                "",
                _RATES_PAGE,
                (
                    "Vietnamese: Tỷ giá tính chéo để xác định trị giá tính thuế; weekly rate, "
                    "period is its first valid day",
                ),
            )
        )
    add(
        _meta(
            "policy_refinancing_rate",
            "SBV refinancing rate (lãi suất tái cấp vốn)",
            "D",
            "percent per annum",
            "policy_rate",
            _INTEREST_PAGE,
            (
                "Step series: the page shows the rate in force, its effective date and the "
                "decision (number and date); history accumulates in the store",
                "Vietnamese: Lãi suất tái cấp vốn",
            ),
        )
    )
    add(
        _meta(
            "policy_rediscount_rate",
            "SBV rediscount rate (lãi suất tái chiết khấu)",
            "D",
            "percent per annum",
            "policy_rate",
            _INTEREST_PAGE,
            (
                "Step series: the page shows the rate in force, its effective date and the "
                "decision (number and date); history accumulates in the store",
                "Vietnamese: Lãi suất tái chiết khấu",
            ),
        )
    )
    for vi, (key, english) in _TENORS.items():
        add(
            _meta(
                f"interbank_rate_{key}",
                f"Average interbank rate, {english}",
                "D",
                "percent per annum",
                {"on": "overnight_rate", "3m": "interbank_3m"}.get(key, ""),
                _INTEREST_PAGE,
                (
                    f"Vietnamese: Lãi suất bình quân liên ngân hàng, {vi}; the page shows the "
                    "last published day (the day before the fetch, as a rule)",
                ),
            )
        )
        add(
            _meta(
                f"interbank_turnover_{key}",
                f"Interbank turnover, {english}",
                "D",
                "VND",
                "",
                _INTEREST_PAGE,
                (f"Vietnamese: Doanh số liên ngân hàng, {vi} (Tỷ đồng)",),
                scale=9,
            )
        )
    for key, english in _OMO_SECTIONS.values():
        for tenor in _OMO_TENORS:
            add(
                _meta(
                    f"omo_{key}_{tenor}d_rate",
                    f"SBV open market operation, {english}, {tenor}-day winning rate",
                    "D",
                    "percent per annum",
                    "",
                    _OMO_PAGE,
                    ("Vietnamese: Kết quả đấu thầu thị trường mở, lãi suất trúng thầu",),
                )
            )
            add(
                _meta(
                    f"omo_{key}_{tenor}d_volume",
                    f"SBV open market operation, {english}, {tenor}-day awarded volume",
                    "D",
                    "VND",
                    "",
                    _OMO_PAGE,
                    ("Vietnamese: Kết quả đấu thầu thị trường mở, khối lượng trúng thầu",),
                    scale=9,
                )
            )
    return out


_SERIES = _catalog()


class _TextNodes(HTMLParser):
    """Visible text of an HTML page as a list of whitespace-collapsed non-empty strings."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            text = " ".join(data.split())
            if text:
                self.nodes.append(text)


def _nodes(body: bytes, page: str) -> list[str]:
    common.check_size(body, f"{_NAME}: {page}", _MAX_BODY)
    text = body.decode("utf-8", "replace")
    if "Request Rejected" in text[:2000] or "<title>Error</title>" in text[:2000]:
        raise AdapterError(
            f"{_NAME}: {page} was rejected by the SBV web application firewall; "
            "wait a minute and retry (it refuses bursts and some clients)"
        )
    parser = _TextNodes()
    parser.feed(text)
    parser.close()
    return parser.nodes


def _layout(page: str, what: str) -> AdapterError:
    return AdapterError(f"{_NAME}: {page}: {what}; the page layout changed, parser needs an update")


def _find(nodes: list[str], text: str, page: str, *, start: int = 0, last: bool = False) -> int:
    hits = [i for i in range(start, len(nodes)) if nodes[i] == text]
    if not hits:
        raise _layout(page, f"missing {text!r}")
    return hits[-1] if last else hits[0]


def _expect(nodes: list[str], index: int, expected: list[str], page: str) -> int:
    """Check ``nodes[index:]`` starts with ``expected``; return the index after it."""
    if nodes[index : index + len(expected)] != expected:
        raise _layout(page, f"expected header {expected} at node {index}")
    return index + len(expected)


def _at(nodes: list[str], index: int, page: str) -> str:
    if index >= len(nodes):
        raise _layout(page, "page ends early")
    return nodes[index]


def _vn_date(text: str, page: str) -> date:
    match = _DATE.match(text.strip())
    if match is None:
        raise _layout(page, f"{text!r} is not a dd/mm/yyyy date")
    try:
        return date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
    except ValueError:
        raise _layout(page, f"{text!r} is not a valid date") from None


def _vn_decimal(text: str, page: str) -> Decimal:
    """Vietnamese number: ``.`` groups thousands, ``,`` is the decimal mark."""
    cleaned = text.replace("%", "").replace("VND", "").strip()
    if not _NUMBER.match(cleaned):
        raise _layout(page, f"{text!r} is not a number")
    value = common.finite_decimal(cleaned.replace(".", "").replace(",", "."))
    if value is None:
        raise _layout(page, f"{text!r} is not a number")
    return value


def _point(day: date, value: Decimal, issued: date | None = None) -> MacroPoint:
    if issued is None:
        return MacroPoint(day.isoformat(), value)
    return MacroPoint(day.isoformat(), value, common.end_of_day(issued, _ICT), "vintage")


# --- parsers: each returns {code: MacroPoint} for one page -----------------------------------


Parsed = tuple[dict[str, MacroPoint], list[str]]


def parse_rates_page(body: bytes) -> Parsed:
    """Central rate, reference rates and tax cross rates from ``/vi/tỷ-giá``."""
    page = "tỷ-giá"
    nodes = _nodes(body, page)
    out: dict[str, MacroPoint] = {}
    notes: list[str] = []

    intro = next(
        (n for n in nodes if n.startswith("Ngân hàng Nhà nước Việt Nam công bố tỷ giá trung tâm")),
        None,
    )
    if intro is None:
        raise _layout(page, "central rate sentence not found")
    applies = re.search(r"áp dụng cho ngày (\d{1,2}/\d{1,2}/\d{4})", intro)
    if applies is None:
        raise _layout(page, "central rate date not found")
    day = _vn_date(applies.group(1), page)
    i = _find(nodes, "1 Đô la Mỹ =", page)
    value = _vn_decimal(_at(nodes, i + 1, page), page)
    j = _find(nodes, "Ngày ban hành", page, start=i)
    issued = _vn_date(_at(nodes, j + 1, page), page)
    out["central_rate_usd"] = _point(day, value, issued)

    start = _find(nodes, "Tỷ giá áp dụng cho ngày", page)
    ref_day = _vn_date(_at(nodes, start + 1, page), page)
    k = _find(nodes, "Đơn vị: VND", page, start=start)
    k = _expect(nodes, k + 1, ["STT", "Ngoại tệ", "Tên ngoại tệ", "Mua", "Bán"], page)
    while k + 4 < len(nodes) and nodes[k].isdigit() and re.fullmatch(r"[A-Z]{3}", nodes[k + 1]):
        ccy = nodes[k + 1]
        if ccy in _REF_CURRENCIES:
            out[f"ref_{ccy.lower()}_buy"] = _point(ref_day, _vn_decimal(nodes[k + 3], page))
            out[f"ref_{ccy.lower()}_sell"] = _point(ref_day, _vn_decimal(nodes[k + 4], page))
        k += 5
    missing = [c for c in _REF_CURRENCIES if f"ref_{c.lower()}_buy" not in out]
    if missing:
        raise _layout(page, f"reference rate rows missing for {missing}")

    n = next(
        (
            at
            for at, text in enumerate(nodes)
            if text.startswith("Ngân hàng Nhà nước thông báo tỷ giá tính chéo")
        ),
        None,
    )
    if n is None:
        raise _layout(page, "cross rate notice not found")
    n = _find(nodes, "đến", page, start=n)
    valid_from = _vn_date(_at(nodes, n - 1, page), page)
    n = _expect(nodes, n + 2, ["STT", "Ngoại tệ", "Tên ngoại tệ", "Tỷ giá"], page)
    found = 0
    while n + 3 < len(nodes) and nodes[n].isdigit() and re.fullmatch(r"[A-Z]{3}", nodes[n + 1]):
        ccy = nodes[n + 1]
        if ccy in _CROSS_CURRENCIES:
            out[f"cross_{ccy.lower()}"] = _point(valid_from, _vn_decimal(nodes[n + 3], page))
            found += 1
        else:
            notes.append(f"cross rate row {ccy} is not mapped")
        n += 4
    if found < len(_CROSS_CURRENCIES) // 2:
        raise _layout(page, f"only {found} cross rate rows found")
    return out, notes


def _policy_row(nodes: list[str], k: int) -> bool:
    """Whether ``nodes[k:k+4]`` is a policy-rate row: a ``Lãi suất ...`` name and a ``%`` value."""
    return (
        k + 3 < len(nodes)
        and nodes[k].startswith("Lãi suất")
        and nodes[k + 1].endswith("%")
        and _NUMBER.match(nodes[k + 1].rstrip("%")) is not None
    )


def parse_interest_page(body: bytes) -> Parsed:
    """Policy rates and average interbank rates from ``/vi/lãi-suất1``."""
    page = "lãi-suất1"
    nodes = _nodes(body, page)
    out: dict[str, MacroPoint] = {}
    notes: list[str] = []

    i = _find(nodes, "Các mức lãi suất do Ngân hàng Nhà nước quy định", page)
    k = _expect(
        nodes, i + 1, ["Loại lãi suất", "Giá trị", "Văn bản quyết định", "Ngày áp dụng"], page
    )
    while _policy_row(nodes, k):
        name, rate, decision, effective = nodes[k : k + 4]
        if name in _POLICY:
            stamped = re.search(r"ngày (\d{1,2}/\d{1,2}/\d{4})$", decision)
            if stamped is None:
                raise _layout(page, f"decision {decision!r} has no date")
            out[f"policy_{_POLICY[name][0]}"] = _point(
                _vn_date(effective, page),
                _vn_decimal(rate, page),
                _vn_date(stamped.group(1), page),
            )
        else:
            notes.append(f"unmapped policy-rate row {name!r}")
        k += 4
    if not out:
        raise _layout(page, "no policy rate rows")

    j = _find(nodes, "Lãi suất thị trường liên ngân hàng", page, last=True)
    j = _find(nodes, "Ngày áp dụng:", page, start=j)
    day = _vn_date(_at(nodes, j + 1, page), page)
    j = _expect(
        nodes,
        j + 2,
        ["Thời hạn", "Lãi suất BQ liên Ngân hàng (% năm)", "Doanh số (Tỷ đồng)"],
        page,
    )
    seen = 0
    while j + 2 < len(nodes) and nodes[j] in _TENORS:
        key = _TENORS[nodes[j]][0]
        out[f"interbank_rate_{key}"] = _point(day, _vn_decimal(nodes[j + 1], page))
        out[f"interbank_turnover_{key}"] = _point(day, _vn_decimal(nodes[j + 2], page))
        seen += 1
        j += 3
    if seen < 4:
        raise _layout(page, f"only {seen} interbank tenors found")
    return out, notes


def parse_omo_page(body: bytes) -> Parsed:
    """Latest open market operation auction results from ``/vi/nghiệp-vụ-thị-trường-mở``."""
    page = "nghiệp-vụ-thị-trường-mở"
    nodes = _nodes(body, page)
    i = _find(nodes, "KẾT QUẢ ĐẤU THẦU THỊ TRƯỜNG MỞ", page)
    stamp = re.match(r"^Ngày (\d{1,2}) tháng (\d{1,2}) năm (\d{4})$", _at(nodes, i + 1, page))
    if stamp is None:
        raise _layout(page, "auction date not found")
    day = _vn_date(f"{stamp.group(1)}/{stamp.group(2)}/{stamp.group(3)}", page)
    k = _expect(
        nodes,
        i + 2,
        [
            "Loại hình giao dịch",
            "Số thành viên tham gia/trúng thầu",
            "Khối lượng trúng thầu",
            "(Tỷ đồng)",
            "Lãi suất trúng thầu",
            "(%/năm)",
        ],
        page,
    )
    out: dict[str, MacroPoint] = {}
    notes: list[str] = []
    section = ""
    while k < len(nodes) and nodes[k] != "Xem »":
        text = nodes[k]
        row = _OMO_ROW.match(text)
        if text == "Tổng cộng":
            k += 2
        elif row is not None:
            if not section:
                raise _layout(page, "auction row before a section label")
            tenor = row.group(1)
            if tenor not in _OMO_TENORS:
                notes.append(f"OMO row with unmapped tenor {tenor} days skipped")
                k += 4
                continue
            if k + 3 >= len(nodes):
                raise _layout(page, "auction row cut short")
            out[f"omo_{section}_{tenor}d_volume"] = _point(day, _vn_decimal(nodes[k + 2], page))
            out[f"omo_{section}_{tenor}d_rate"] = _point(day, _vn_decimal(nodes[k + 3], page))
            k += 4
        elif text in _OMO_SECTIONS:
            section = _OMO_SECTIONS[text][0]
            k += 1
        else:
            raise _layout(page, f"unknown auction section or row {text!r}")
    return out, notes


_PAGES = {
    "central_rate_usd": ("rates", _RATES_PAGE),
    "ref_": ("rates", _RATES_PAGE),
    "cross_": ("rates", _RATES_PAGE),
    "policy_": ("interest", _INTEREST_PAGE),
    "interbank_": ("interest", _INTEREST_PAGE),
    "omo_": ("omo", _OMO_PAGE),
}
_PARSERS = {"rates": parse_rates_page, "interest": parse_interest_page, "omo": parse_omo_page}


def _page_of(code: str) -> tuple[str, str]:
    for prefix, target in _PAGES.items():
        if code.startswith(prefix):
            return target
    raise AdapterError(f"{_NAME}: unknown series {code!r}")


class VnSbv:
    """State Bank of Vietnam published rates, parsed from its public web pages."""

    info = MacroProviderInfo(
        name=_NAME,
        title="State Bank of Vietnam (NHNN) rates",
        coverage=(
            "Central exchange rate VND/USD, reference and customs cross rates, "
            "refinancing/rediscount rates with decisions, average interbank rates by tenor, "
            "open market operations: the latest publication per fetch; history accumulates "
            "in the point-in-time store"
        ),
        areas=("VNM",),
        requires_key=False,
        free_tier="public web pages, no key; one request every 5 seconds",
        terms_url="https://sbv.gov.vn/",
        docs_url="https://sbv.gov.vn/vi/t%E1%BB%B7-gi%C3%A1",
        license=_LICENSE,
        vintages=True,
        verified=(
            "keyless fetch of central/reference/cross rates, policy and interbank rates "
            "and OMO results, 2026-11-27 (HTML pages; the firewall refuses some clients)"
        ),
        notes=(
            "HTML parser; fragile if the site layout changes",
            "Each page shows the latest publication only: no history, no deposit-rate caps, "
            "no overnight electronic interbank payment rate",
            "robots.txt allows all agents; the site's firewall refuses some clients and bursts",
        ),
    )
    #: The pages change at most a few times per business day (the central rate once each
    #: morning), so the watch loop polls a series at most hourly.
    min_interval_s = 3600.0

    def __init__(self) -> None:
        self._limiter = RateLimiter(0.2)
        self._cache: dict[str, tuple[float, bytes]] = {}

    def _page(self, path: str) -> bytes:
        cached = self._cache.get(path)
        if cached is not None and time.monotonic() - cached[0] < _CACHE_SECONDS:
            return cached[1]
        body = request(
            "GET",
            f"{_HOST}{path}",
            headers={"User-Agent": _USER_AGENT, "Accept": "text/html"},
            timeout=30.0,
            limiter=self._limiter,
        )
        self._cache[path] = (time.monotonic(), body)
        return body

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
        common.check_vintage(
            _NAME, vintage, detail="pages show the latest publication only; no vintages"
        )
        meta = _SERIES.get(code)
        if meta is None:
            raise AdapterError(f"{_NAME}: unknown series {code!r}; use search()")
        kind, path = _page_of(code)
        body = self._page(path)
        parsed, notes = _PARSERS[kind](body)
        warnings = list(notes)
        point = parsed.get(code)
        points: tuple[MacroPoint, ...] = ()
        if point is None:
            warnings.append(f"{code} is not on the page today (no operation or row published)")
        elif (code.startswith("policy_") or (start or "") <= point.period) and (
            point.period <= (end or "9999-99-99")
        ):
            # A policy rate is a step series: the decision in force at ``start`` is still in force.
            points = (point,)
        else:
            warnings.append(
                f"the page shows only {point.period}, outside [{start}, {end}]; "
                "history comes from earlier fetches kept in the store"
            )
        citation = common.citation(_NAME, path, {}, [body])
        return FetchResult(meta=meta, points=points, citation=citation, warnings=tuple(warnings))
