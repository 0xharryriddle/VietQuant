"""Corporate actions: records, price-adjustment factors, adjusted bars and a CSV loader.

A :class:`CorporateAction` is keyed by ``(symbol, ex_date)``.  Value conventions (all exact
``Decimal``; ``P`` is the last close before the ex-date):

* ``CASH_DIVIDEND``: ``value`` = cash per share.  Price factor ``(P - value) / P``.  An optional
  ``payment_date`` is when the cash is paid; the engine books a receivable on the ex-date and
  pays it then (without it, the cash is credited on the ex-date).
* ``STOCK_DIVIDEND`` (bonus shares): ``value`` = new shares per held share (``0.1`` = 10:1).
  Price factor ``1 / (1 + value)``.
* ``SPLIT``: ``value`` = new shares per old share (``2`` = 2-for-1, ``0.5`` = 1-for-2 reverse).
  Price factor ``1 / value``.
* ``RIGHTS``: ``value`` = new shares per held share, ``price`` = subscription price.  Price
  factor ``TERP / P`` with the theoretical ex-rights price
  ``TERP = (P + value * price) / (1 + value)``
  (``adjust_bars`` assumes the rights are fully subscribed; the engine instead follows the
  action's ``policy`` -- subscribe, sell or lapse -- with ``payment_date`` and ``listing_date``;
  a TERP above ``P`` is a deep-discount issue that raises the price and is rejected).

Backward adjustment (the default) leaves the latest prices untouched and multiplies every bar dated
*before* an ex-date by that action's factor, so the series is free of ex-date gaps and its return
is the standard (dividend-reinvested at the ex-date reference) total return.  Forward adjustment
anchors the first bar instead.  A bar belongs to its calendar date in the timezone given to
:func:`adjust_bars` (daily bars stamped at the venue close or midnight UTC for UTC venues work as
is).  Volumes are scaled inversely for splits, bonus and rights so that traded value is preserved;
cash dividends leave volume untouched.

Actions whose ex-date is not after a symbol's first bar have no earlier bar to adjust and are
ignored; actions for a symbol that is not in the data raise.  The engine in
:mod:`vietquant.backtest.engine` applies the same actions to a raw series, so raw + actions and
the adjusted series agree on total return (exactly for splits and bonus; for cash dividends when
``reinvest_dividends`` is on and the withholding tax is zero).
"""

from __future__ import annotations

import csv
import warnings
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, timedelta, tzinfo
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from vietquant.core.domain import Bar, from_ns
from vietquant.data.bars import MarketData

if TYPE_CHECKING:
    from vietquant.markets.base import TradingCalendar

_ONE = Decimal(1)


class ActionType(Enum):
    CASH_DIVIDEND = "cash_dividend"
    STOCK_DIVIDEND = "stock_dividend"
    SPLIT = "split"
    RIGHTS = "rights"


_ALIASES = {
    "cash_dividend": ActionType.CASH_DIVIDEND,
    "dividend": ActionType.CASH_DIVIDEND,
    "cash": ActionType.CASH_DIVIDEND,
    "stock_dividend": ActionType.STOCK_DIVIDEND,
    "bonus": ActionType.STOCK_DIVIDEND,
    "split": ActionType.SPLIT,
    "rights": ActionType.RIGHTS,
    "rights_issue": ActionType.RIGHTS,
}


RIGHTS_POLICIES = ("subscribe", "sell", "lapse")
_OPTIONAL_COLUMNS = ("price", "listing_date", "policy", "record_date", "payment_date")


@dataclass(frozen=True, slots=True)
class CorporateAction:
    """One action effective at the open of ``ex_date`` (see the module docstring for ``value``).

    ``listing_date`` (bonus shares, splits and rights) is the day the new shares start trading;
    the bar engine credits them on the ex-date (rights: on the payment date) but does not let
    them be sold before ``listing_date``.  ``None`` means they are sellable at once.

    ``payment_date`` (cash dividends and rights; default: the ex-date) is when a cash dividend
    is paid, or when a rights subscription is paid or the rights are sold.  The entitlement is
    fixed by the holding at the close before the ex-date either way: a cash dividend paid later
    is a receivable from the ex-date to ``payment_date``, in equity but not in cash.

    Rights issues only: ``policy`` is what the holder does with the entitlement (``subscribe``
    pays ``price`` per new share on ``payment_date``; ``sell`` sells the rights at their
    theoretical value on ``payment_date``; ``lapse`` lets them expire); ``None`` takes the
    engine's ``rights_policy``.  ``record_date`` is informational.  Dates must satisfy
    ``ex_date <= payment_date <= listing_date``."""

    symbol: str
    ex_date: date
    type: ActionType
    value: Decimal
    price: Decimal | None = None
    listing_date: date | None = None
    policy: str | None = None
    record_date: date | None = None
    payment_date: date | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must be a nonempty string")
        if not isinstance(self.ex_date, date):
            raise TypeError("ex_date must be a date")
        if not isinstance(self.type, ActionType):
            raise TypeError("type must be an ActionType")
        _positive(self.value, "value")
        if self.type is ActionType.SPLIT and self.value == 1:
            raise ValueError("split value 1 changes nothing")
        rights = self.type is ActionType.RIGHTS
        if rights:
            if self.price is None:
                raise ValueError("rights actions require price (the subscription price)")
            _positive(self.price, "price")
        elif self.price is not None:
            raise ValueError(f"{self.type.value} actions do not take a price")
        if not rights:
            names: tuple[str, ...] = ("policy", "record_date")
            if self.type is not ActionType.CASH_DIVIDEND:
                names += ("payment_date",)
            for name in names:
                if getattr(self, name) is not None:
                    raise ValueError(f"{self.type.value} actions do not take {name}")
        if self.policy is not None and self.policy not in RIGHTS_POLICIES:
            raise ValueError(f"policy must be one of {RIGHTS_POLICIES}")
        for name in ("record_date", "payment_date"):
            day = getattr(self, name)
            if day is not None:
                if not isinstance(day, date):
                    raise TypeError(f"{name} must be a date")
                if day < self.ex_date:
                    raise ValueError(f"{name} must be on or after ex_date")
        if self.listing_date is not None:
            if not isinstance(self.listing_date, date):
                raise TypeError("listing_date must be a date")
            if not (self.adds_shares or rights):
                raise ValueError(f"{self.type.value} actions do not take a listing_date")
            if self.listing_date < self.ex_date:
                raise ValueError("listing_date must be on or after ex_date")
            if self.payment_date is not None and self.listing_date < self.payment_date:
                raise ValueError("listing_date must be on or after payment_date")

    @property
    def pays_on(self) -> date:
        """Payment date of a cash dividend or rights issue (the ex-date unless ``payment_date``
        is set)."""
        return self.payment_date or self.ex_date

    @property
    def adds_shares(self) -> bool:
        return self.type in (ActionType.STOCK_DIVIDEND, ActionType.SPLIT)

    @property
    def share_ratio(self) -> Decimal:
        """Post-action shares per pre-action share (``1`` for cash dividends)."""
        if self.type is ActionType.STOCK_DIVIDEND:
            return _ONE + self.value
        if self.type is ActionType.SPLIT:
            return self.value
        if self.type is ActionType.RIGHTS:
            return _ONE + self.value
        return _ONE


def _positive(value: object, name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        raise ValueError(f"{name} must be a positive finite Decimal")


def price_factor(action: CorporateAction, previous_close: Decimal) -> Decimal:
    """Multiplier turning pre-ex prices into ex-date-comparable prices (``P_ex_ref / P``)."""
    _positive(previous_close, "previous_close")
    if action.type is ActionType.CASH_DIVIDEND:
        if action.value >= previous_close:
            raise ValueError(
                f"{action.symbol} {action.ex_date}: dividend {action.value} is not below the "
                f"previous close {previous_close}"
            )
        return (previous_close - action.value) / previous_close
    if action.type is ActionType.STOCK_DIVIDEND:
        return _ONE / (_ONE + action.value)
    if action.type is ActionType.SPLIT:
        return _ONE / action.value
    assert action.price is not None
    terp = (previous_close + action.value * action.price) / (_ONE + action.value)
    if terp > previous_close:
        raise ValueError(
            f"{action.symbol} {action.ex_date}: subscription price {action.price} is above the "
            f"previous close {previous_close}; rights factors above 1 are not supported"
        )
    return terp / previous_close


def volume_factor(action: CorporateAction) -> Decimal:
    """Multiplier for pre-ex volume under backward adjustment (share count change)."""
    return action.share_ratio


def _parse_date(record: Mapping[str, object], key: str, where: str) -> date | None:
    text = record.get(key)
    if text in (None, ""):
        return None
    try:
        return date.fromisoformat(str(text).strip())
    except ValueError:
        raise ValueError(f"{where}: {key} must be YYYY-MM-DD, got {text!r}") from None


def parse_action(record: Mapping[str, object], *, where: str = "action") -> CorporateAction:
    """Build an action from ``{"symbol", "ex_date", "type", "value", "price"?, "listing_date"?,
    "policy"?, "record_date"?, "payment_date"?}`` (strings)."""
    unknown = set(record) - {"symbol", "ex_date", "type", "value", *_OPTIONAL_COLUMNS}
    if unknown:
        raise ValueError(f"{where}: unknown fields {sorted(unknown)}")
    missing = {"symbol", "ex_date", "type", "value"} - set(record)
    if missing:
        raise ValueError(f"{where}: missing fields {sorted(missing)}")
    try:
        kind = _ALIASES[str(record["type"]).strip().lower()]
    except KeyError:
        raise ValueError(
            f"{where}: type must be one of {sorted(_ALIASES)}, got {record['type']!r}"
        ) from None
    ex_date = _parse_date(record, "ex_date", where)
    assert ex_date is not None
    price_text = record.get("price")
    try:
        value = Decimal(str(record["value"]).strip())
        price = None if price_text in (None, "") else Decimal(str(price_text).strip())
    except InvalidOperation:
        raise ValueError(f"{where}: value and price must be decimal numbers") from None
    policy_text = record.get("policy")
    policy = None if policy_text in (None, "") else str(policy_text).strip().lower()
    try:
        return CorporateAction(
            str(record["symbol"]).strip(),
            ex_date,
            kind,
            value,
            price,
            _parse_date(record, "listing_date", where),
            policy,
            _parse_date(record, "record_date", where),
            _parse_date(record, "payment_date", where),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {exc}") from None


def load_actions_csv(source: TextIO | str | Path) -> list[CorporateAction]:
    """Parse ``symbol,ex_date,type,value`` plus any of the optional columns ``price``,
    ``listing_date``, ``policy``, ``record_date``, ``payment_date`` (header required, ISO
    dates)."""
    if isinstance(source, str | Path):
        with open(source, newline="", encoding="utf-8") as handle:
            return load_actions_csv(handle)
    reader = csv.reader(source)
    header = [h.strip() for h in next(reader, [])]
    extra = header[4:]
    if (
        header[:4] != ["symbol", "ex_date", "type", "value"]
        or len(set(extra)) != len(extra)
        or not set(extra) <= set(_OPTIONAL_COLUMNS)
    ):
        raise ValueError(
            "corporate action csv header must be symbol,ex_date,type,value"
            "[,price][,listing_date][,policy][,record_date][,payment_date]"
        )
    actions = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"line {reader.line_num}: expected {len(header)} columns")
        actions.append(
            parse_action(dict(zip(header, row, strict=True)), where=f"line {reader.line_num}")
        )
    return actions


def action_order(action: CorporateAction) -> tuple[date, bool]:
    """Sort key for applying actions: by ex-date, and on one ex-date cash dividends first.

    A cash dividend is paid per share held *before* the ex-date, so it must act on the pre-ex
    price and share count.  Applying a bonus/split/rights action first would measure the cash
    against the already diluted price (or, in an engine, pay it on the enlarged position).
    Cash first gives the exchange reference price ``(P - D) / (1 + r)`` whatever the input order;
    other same-day actions keep their input order (stable sort).
    """
    return action.ex_date, action.type is not ActionType.CASH_DIVIDEND


def _by_symbol(actions: Iterable[CorporateAction]) -> dict[str, list[CorporateAction]]:
    grouped: dict[str, list[CorporateAction]] = defaultdict(list)
    for action in actions:
        grouped[action.symbol].append(action)
    for series in grouped.values():
        series.sort(key=action_order)
    return grouped


def check_symbols(actions: Iterable[CorporateAction], symbols: Iterable[str]) -> None:
    """Raise if an action names a symbol outside ``symbols``."""
    unknown = sorted({a.symbol for a in actions} - set(symbols))
    if unknown:
        raise ValueError(f"corporate actions for symbols not in the data: {', '.join(unknown)}")


def adjust_bars(
    data: MarketData,
    actions: Sequence[CorporateAction],
    method: str = "backward",
    *,
    tz: tzinfo = UTC,
    calendar: TradingCalendar | None = None,
) -> tuple[MarketData, dict[str, tuple[Decimal, ...]]]:
    """Adjusted bars plus, per symbol, the cumulative price factor applied to each bar.

    ``method="backward"`` (default) scales bars before each ex-date; ``"forward"`` scales bars on
    or after it by the inverse factor, anchoring the first bar.  Factors use the raw close of
    the last bar before the ex-date, applied sequentially for several actions on one day.

    When a session lies between that bar and the ex-date (a missing bar), the factor rests on a
    stale close and a ``UserWarning`` names the first such ex-date, once per symbol.  Sessions are
    the trading days of ``calendar`` (the venue's), else the dates on which any symbol of
    ``data`` has a bar.
    """
    if method not in ("backward", "forward"):
        raise ValueError("method must be 'backward' or 'forward'")
    check_symbols(actions, data.symbols)
    grouped = _by_symbol(actions)
    out: list[Bar] = []
    factors: dict[str, tuple[Decimal, ...]] = {}
    sessions: list[date] = []
    if calendar is None and grouped:
        sessions = sorted({from_ns(t).astimezone(tz).date() for t in data.timeline})

    def missed(after: date, before: date) -> list[date]:
        """Sessions strictly between two dates."""
        if calendar is not None:
            return calendar.trading_days(after + timedelta(days=1), before - timedelta(days=1))
        return sessions[bisect_right(sessions, after) : bisect_left(sessions, before)]

    for symbol in data.symbols:
        stamps, closes = data.series(symbol, "close")
        dates = [from_ns(t).astimezone(tz).date() for t in stamps]
        events, stale = _events(grouped.get(symbol, []), dates, closes, missed)
        if stale:
            action, used, skipped = stale[0]
            more = f"; {len(stale) - 1} later ex-date(s) likewise" if len(stale) > 1 else ""
            warnings.warn(
                f"{symbol} {action.type.value} {action.ex_date}: the factor uses the close of "
                f"{used}, not of the previous session {skipped} (no bar), so it rests on a stale "
                f"close{more}",
                UserWarning,
                stacklevel=2,
            )
        series: list[Decimal] = []
        for i, ts in enumerate(stamps):
            raw = data.bar(symbol, ts)
            assert raw is not None
            if method == "backward":
                hits = [(a, f) for a, f in events if a.ex_date > dates[i]]
            else:
                hits = [(a, f) for a, f in events if a.ex_date <= dates[i]]
            price_f, volume_f = _ONE, _ONE
            for action, factor in hits:
                if method == "backward":
                    price_f *= factor
                    volume_f *= volume_factor(action)
                else:
                    price_f /= factor
                    volume_f /= volume_factor(action)
            series.append(price_f)
            out.append(
                Bar(
                    symbol,
                    raw.ts_ns,
                    raw.open * price_f,
                    raw.high * price_f,
                    raw.low * price_f,
                    raw.close * price_f,
                    raw.volume * volume_f,
                )
            )
        factors[symbol] = tuple(series)
    return MarketData.from_bars(out), factors


def _events(
    actions: Sequence[CorporateAction],
    dates: Sequence[date],
    closes: Sequence[Decimal],
    missed: Callable[[date, date], Sequence[date]],
) -> tuple[list[tuple[CorporateAction, Decimal]], list[tuple[CorporateAction, date, date]]]:
    """Actions with at least one earlier bar, paired with their price factor; and the ex-dates
    whose earlier bar is not on the previous session, as ``(first action, date of that bar,
    latest session without a bar)`` (``missed(a, b)`` lists the sessions strictly between)."""
    events: list[tuple[CorporateAction, Decimal]] = []
    stale: list[tuple[CorporateAction, date, date]] = []
    running: dict[date, Decimal] = {}
    for action in actions:
        prior = [i for i, d in enumerate(dates) if d < action.ex_date]
        if not prior:
            continue
        if action.ex_date not in running:
            skipped = missed(dates[prior[-1]], action.ex_date)
            if skipped:
                stale.append((action, dates[prior[-1]], skipped[-1]))
        previous = running.get(action.ex_date, closes[prior[-1]])
        factor = price_factor(action, previous)
        running[action.ex_date] = previous * factor
        events.append((action, factor))
    return events, stale
