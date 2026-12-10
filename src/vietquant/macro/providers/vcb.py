"""Vietcombank (VCB) exchange rates, from the bank's public XML feed, keyless.

Source: ``https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx``.  The body
opens with the comment ``For reference only. Only one request every 5 minutes!`` and lists one
``<Exrate CurrencyCode Buy Transfer Sell>`` row per currency (VND per unit; ``Buy="-"`` where the
bank does not buy banknotes) under a ``<DateTime>`` quote time in the bank's local time (ICT,
UTC+7) formatted ``M/D/YYYY h:mm:ss AM|PM``.

Series ``<CCY>/buy_cash`` (``Buy``, banknotes), ``<CCY>/buy_transfer`` (``Transfer``, bank
transfer) and ``<CCY>/sell`` (``Sell``), for example ``vcb:USD/sell``.  These are *commercial
bank* quotes, not the State Bank of Vietnam central rate (``vn_sbv:central_rate_usd``).

Point in time.  The ``<DateTime>`` is the bank's own quote time: it stayed constant across
repeated fetches minutes apart (2026-11-27, 16:10:39 ICT seen at 16:12 and 16:14) and is not
the render time.  Each point is therefore ``pit="vintage"`` with ``available_at`` = the quote
instant and ``revision`` = that instant as ISO text in ICT; the period is the quote's local
date.  The store keeps one row per (quote instant, value), so polling builds intraday history
dated by the bank rather than by our fetch.  Consequences, accepted: a quote re-stamped with an
unchanged value adds a row (a re-publication, visible as a revision), and ``available_at`` can
precede our own fetch by the polling delay but never precedes the bank's own statement.

Rate limit.  One request per 5 minutes is the stated limit (``min_interval_s = 300``).  A
module-level throttle, shared by every instance in the process, serves a response younger than
300 seconds from memory, so fetching many currencies, or several provider objects, costs one
request.  A failed request is not cached and does not restart the interval.

Licence: none stated; the feed says "For reference only"; do not redistribute as a data product.
"""

from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

from vietquant.adapters._http import request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["Vcb", "parse_xml"]

_NAME = "vcb"
_URL = "https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx"
_USER_AGENT = "Mozilla/5.0 (compatible; vietquant; +https://github.com/0xharryriddle/VietQuant)"
_MAX_BODY = 1024 * 1024
_MIN_INTERVAL = 300.0
_ICT = timezone(timedelta(hours=7))
_LICENSE = "Vietcombank public feed, 'For reference only'; no redistribution licence stated"
_FIELDS = {"buy_cash": "Buy", "buy_transfer": "Transfer", "sell": "Sell"}
_SIDE_TEXT = {
    "buy_cash": "buys banknotes (cash)",
    "buy_transfer": "buys by bank transfer",
    "sell": "sells",
}
_CODE = re.compile(r"^([A-Z]{3})/(buy_cash|buy_transfer|sell)$")
_STAMP = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4}) (\d{1,2}):(\d\d):(\d\d) (AM|PM)$")
_CURRENCIES = (
    "AUD CAD CHF CNY DKK EUR GBP HKD INR JPY KRW KWD MYR NOK RUB SAR SEK SGD THB USD".split()
)

#: Seconds of ``time.monotonic`` source; tests patch it.
_monotonic = time.monotonic
_lock = threading.Lock()
#: Module-level throttle shared across instances: (monotonic time of the last good request, body).
_last: tuple[float, bytes] | None = None


def _reset_throttle() -> None:
    """Forget the cached response (tests)."""
    global _last
    with _lock:
        _last = None


def _body() -> bytes:
    global _last
    with _lock:
        now = _monotonic()
        if _last is not None and now - _last[0] < _MIN_INTERVAL:
            return _last[1]
        body = request(
            "GET",
            _URL,
            headers={"User-Agent": _USER_AGENT, "Accept": "text/xml"},
            timeout=30.0,
        )
        _last = (now, body)
        return body


def _quote_time(text: str) -> datetime:
    match = _STAMP.match(text.strip())
    if match is None:
        raise AdapterError(f"{_NAME}: <DateTime> {text!r} is not 'M/D/YYYY h:mm:ss AM|PM'")
    month, day, year, hour, minute, second, half = match.groups()
    if not 1 <= int(hour) <= 12:
        raise AdapterError(f"{_NAME}: <DateTime> {text!r} has an invalid hour")
    hour24 = int(hour) % 12 + (12 if half == "PM" else 0)
    try:
        return datetime(
            int(year), int(month), int(day), hour24, int(minute), int(second), tzinfo=_ICT
        )
    except ValueError:
        raise AdapterError(f"{_NAME}: <DateTime> {text!r} is not a valid time") from None


def parse_xml(body: bytes) -> tuple[datetime, dict[str, Decimal], dict[str, str], list[str]]:
    """``(quote time in ICT, {"USD/sell": rate, ...}, {"USD": name, ...}, notes)`` of a feed body.

    ``Buy="-"`` (not quoted) rows are skipped and named in ``notes``.  Any other malformed
    content raises ``AdapterError``.
    """
    common.check_size(body, f"{_NAME} feed", _MAX_BODY)
    try:
        root = common.parse_xml_no_dtd(body)
    except ET.ParseError as exc:
        raise AdapterError(f"{_NAME}: feed is not valid XML ({exc})") from None
    if root.tag != "ExrateList":
        raise AdapterError(f"{_NAME}: unexpected root element {root.tag!r}")
    stamp = root.findtext("DateTime")
    if stamp is None:
        raise AdapterError(f"{_NAME}: feed has no <DateTime>")
    quoted_at = _quote_time(stamp)
    rates: dict[str, Decimal] = {}
    names: dict[str, str] = {}
    notes: list[str] = []
    for row in root.findall("Exrate"):
        ccy = (row.get("CurrencyCode") or "").strip()
        if not re.fullmatch(r"[A-Z]{3}", ccy):
            raise AdapterError(f"{_NAME}: bad CurrencyCode {ccy!r}")
        names[ccy] = " ".join((row.get("CurrencyName") or ccy).split()).title()
        for side, attr in _FIELDS.items():
            raw = (row.get(attr) or "").strip()
            if raw in ("", "-"):
                notes.append(f"{ccy}/{side} is not quoted")
                continue
            value = common.finite_decimal(raw.replace(",", ""))
            if value is None or value <= 0:
                raise AdapterError(f"{_NAME}: {ccy} {attr}={raw!r} is not a positive number")
            rates[f"{ccy}/{side}"] = value
    if not rates:
        raise AdapterError(f"{_NAME}: feed holds no rates")
    return quoted_at, rates, names, notes


def _meta(ccy: str, side: str, name: str = "") -> SeriesMeta:
    label = f" ({name})" if name else ""
    return SeriesMeta(
        provider=_NAME,
        code=f"{ccy}/{side}",
        title=(
            f"Vietcombank {ccy}{label}/VND, bank {_SIDE_TEXT[side]}; commercial bank quote, "
            "not the SBV central rate"
        ),
        frequency="D",
        unit=f"VND per {ccy}",
        area="VNM",
        concept="fx_usd_market" if (ccy, side) == ("USD", "sell") else "",
        source_url=_URL,
        license=_LICENSE,
        notes=(
            "Commercial bank quote, not the State Bank of Vietnam central rate "
            "(vn_sbv:central_rate_usd)",
            "Licence: feed says 'For reference only'",
            "Period = local (ICT) date of the quote; each stored row is dated by the bank's "
            "quote time, so polling builds intraday history",
            "Stated limit: one request every 5 minutes",
        ),
    )


class Vcb:
    """Vietcombank exchange-rate quotes: a snapshot per fetch, dated by the bank's quote time."""

    min_interval_s = _MIN_INTERVAL

    info = MacroProviderInfo(
        name=_NAME,
        title="Vietcombank exchange rates (commercial bank quotes)",
        coverage=(
            "VND per foreign currency, banknote buy, transfer buy and sell, 20 currencies; "
            "intraday history accumulates in the point-in-time store by polling"
        ),
        areas=("VNM",),
        requires_key=False,
        free_tier="public XML feed, no key; one request every 5 minutes",
        terms_url="https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx",
        docs_url="https://www.vietcombank.com.vn/KHCN/Cong-cu-tien-ich/Ty-gia",
        license=_LICENSE,
        vintages=True,
        verified="keyless XML fetch and parse, 2026-11-27",
        notes=(
            "Commercial bank quotes, not the SBV central rate",
            "Licence: the feed says 'For reference only'",
            "<DateTime> is the bank's quote time (ICT) and dates each point as a vintage; "
            "a process-wide 300 s throttle serves repeated calls from one request",
        ),
    )

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        words = common.query_words(query)
        hits = [
            _meta(ccy, side)
            for ccy in _CURRENCIES
            for side in _FIELDS
            if common.matches(f"{ccy}/{side} {ccy} vietcombank {side}", words)
        ]
        wanted = query.strip().lower()
        hits.sort(key=lambda m: m.code.lower() != wanted)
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
            _NAME, vintage, detail="serves the current quote only; history comes from the store"
        )
        common.check_range(start, end)
        match = _CODE.match(code)
        if match is None:
            raise AdapterError(
                f"{_NAME}: series code {code!r} must be '<CCY>/buy_cash|buy_transfer|sell'"
            )
        ccy, side = match.groups()
        body = _body()
        quoted_at, rates, names, _notes = parse_xml(body)
        day = quoted_at.date().isoformat()
        warnings: list[str] = []
        points: tuple[MacroPoint, ...] = ()
        value = rates.get(code)
        if value is None:
            warnings.append(
                f"{code} is not quoted in the {quoted_at.isoformat()} feed"
                if ccy in names
                else f"{ccy} is not in the {quoted_at.isoformat()} feed"
            )
        elif common.in_range(day, start, end):
            points = (
                MacroPoint(day, value, quoted_at.astimezone(UTC), "vintage", quoted_at.isoformat()),
            )
        else:
            warnings.append(
                f"the feed shows only {day}, outside [{start}, {end}]; "
                "history comes from earlier fetches kept in the store"
            )
        citation = common.citation(_NAME, "/Usercontrols/TVPortal.TyGia/pXML.aspx", {}, [body])
        return FetchResult(
            meta=_meta(ccy, side, names.get(ccy, "")),
            points=points,
            citation=citation,
            warnings=tuple(warnings),
        )
