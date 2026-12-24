"""Market panel: the dataset every Studio analysis reads, plus a synthetic demo universe.

A :class:`MarketDataset` holds a *panel* (one row per trading day and symbol: OHLCV in VND,
the exchange reference price and price band, foreign flows, sector) and an *indices* table
(index closes and market breadth), with metadata about where the data came from.  It can be
saved to a directory with a manifest of SHA-256 hashes and loaded back with verification, so a
published number can always be traced to the exact bytes it was computed from.

Honest limits:

* The reference price is the exchange's own (already adjusted on ex-rights days).  Returns built
  from ``close / ref`` therefore ignore cash dividends and splits correctly, but only if the
  data source supplies ``ref``; without it the fallback ``close / previous close`` shows a fake
  drop on every ex-date.
* :func:`demo_dataset` is **synthetic**: a seeded random-walk universe with VN-like mechanics
  (venues, price bands, tick grid, 100-share lots, ex-dividend reference adjustments, foreign
  flows).  It exists to exercise the pipeline offline; it says nothing about any real stock.
  Ticker symbols are random letters and may coincide with real tickers by accident.
  Index highs and lows are noise around the open/close, not a real intraday index.
* Validation checks structure and obvious price errors, not data truth.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeGuard

from vietquant.data.io import read_table
from vietquant.markets import vn
from vietquant.markets.vn_calendar import vn_is_holiday
from vietquant.tables import Table

PANEL_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "venue",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "value",
    "ref",
    "ceiling",
    "floor",
    "foreign_buy_value",
    "foreign_sell_value",
    "foreign_room",
    "sector",
    "listed_shares",
)
INDEX_COLUMNS: tuple[str, ...] = (
    "date",
    "index",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "value",
    "advances",
    "declines",
    "unchanged",
    "ceilings",
    "floors",
    "foreign_net_value",
)

VENUES: tuple[str, ...] = ("HOSE", "HNX", "UPCOM")
_PANEL_REQUIRED = ("date", "symbol", "venue", "open", "high", "low", "close", "volume")
_PANEL_STR = frozenset({"symbol", "venue", "sector"})
_PANEL_PRICES = ("open", "high", "low", "close")
_INDEX_REQUIRED = ("date", "index", "close")
_INDEX_STR = frozenset({"index"})
_INDEX_INT = frozenset({"advances", "declines", "unchanged", "ceilings", "floors"})


# --------------------------------------------------------------------------- validation


def _is_day(value: object) -> TypeGuard[date]:
    return isinstance(value, date) and not isinstance(value, datetime)


def _is_number(value: object) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _need_columns(table: Table, required: tuple[str, ...], what: str) -> None:
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"{what} is missing required column(s): {', '.join(missing)}")


def validate_panel(panel: Table) -> None:
    """Raise ``ValueError`` naming the first problem found in a panel table.

    Checks: required columns, ``date`` is a ``date``, venue in HOSE/HNX/UPCOM, numeric prices
    that are positive, ``high >= low``, non-negative volume, optional numeric columns numeric,
    positive ``ref``/``ceiling``/``floor`` when present, and no duplicate ``(date, symbol)``.
    """
    _need_columns(panel, _PANEL_REQUIRED, "panel")
    optional_numeric = [
        c for c in PANEL_COLUMNS if c not in _PANEL_REQUIRED and c not in _PANEL_STR and c in panel
    ]
    cols = {c: panel[c] for c in panel.columns}
    seen: set[tuple[date, str]] = set()
    for i in range(len(panel)):
        where = f"panel row {i}"
        day, symbol, venue = cols["date"][i], cols["symbol"][i], cols["venue"][i]
        if not _is_day(day):
            raise ValueError(f"{where}: date must be a datetime.date, got {day!r}")
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(f"{where}: symbol must be a non-empty string, got {symbol!r}")
        where = f"panel row {i} ({symbol} {day})"
        if venue not in VENUES:
            raise ValueError(f"{where}: bad venue {venue!r}; expected one of {VENUES}")
        for name in _PANEL_PRICES:
            price = cols[name][i]
            if not _is_number(price):
                raise ValueError(f"{where}: {name} must be a number, got {price!r}")
            if price <= 0:
                raise ValueError(f"{where}: non-positive {name} {price!r}")
        if cols["high"][i] < cols["low"][i]:  # type: ignore[operator]
            raise ValueError(f"{where}: high {cols['high'][i]!r} < low {cols['low'][i]!r}")
        volume = cols["volume"][i]
        if not _is_number(volume) or volume < 0:
            raise ValueError(f"{where}: volume must be a non-negative number, got {volume!r}")
        for name in optional_numeric:
            value = cols[name][i]
            if value is None:
                continue
            if not _is_number(value):
                raise ValueError(f"{where}: {name} must be a number or None, got {value!r}")
            if name in ("ref", "ceiling", "floor") and value <= 0:
                raise ValueError(f"{where}: non-positive {name} {value!r}")
        key = (day, symbol)
        if key in seen:
            raise ValueError(f"duplicate (date, symbol) {symbol} {day} at {where}")
        seen.add(key)


def validate_indices(indices: Table) -> None:
    """Raise ``ValueError`` for an index table with missing columns, bad types or duplicates."""
    _need_columns(indices, _INDEX_REQUIRED, "indices")
    seen: set[tuple[date, str]] = set()
    for i, (day, name, close) in enumerate(
        zip(indices["date"], indices["index"], indices["close"], strict=True)
    ):
        where = f"indices row {i}"
        if not _is_day(day):
            raise ValueError(f"{where}: date must be a datetime.date, got {day!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: index must be a non-empty string, got {name!r}")
        if not _is_number(close) or close <= 0:
            raise ValueError(f"{where} ({name} {day}): close must be a positive number")
        if (day, name) in seen:
            raise ValueError(f"duplicate (date, index) {name} {day} at {where}")
        seen.add((day, name))


# --------------------------------------------------------------------------- dataset


def _convert(value: object, kind: str) -> object:
    if value is None:
        return None
    if kind == "str":
        return str(value)
    if kind == "int":
        return int(value)  # type: ignore[call-overload]
    number = float(value)  # type: ignore[arg-type]
    return None if math.isnan(number) else number


def _kinds(columns: tuple[str, ...], strs: frozenset[str], ints: frozenset[str]) -> dict[str, str]:
    out = {}
    for c in columns:
        out[c] = "date" if c == "date" else "str" if c in strs else "int" if c in ints else "float"
    return out


_PANEL_KINDS = _kinds(PANEL_COLUMNS, _PANEL_STR, frozenset())
_INDEX_KINDS = _kinds(INDEX_COLUMNS, _INDEX_STR, _INDEX_INT)


def _normalize(table: Table, columns: tuple[str, ...], kinds: dict[str, str], key: str) -> Table:
    """Canonical column order and value types, sorted by ``(date, key)``; absent columns -> None."""
    n = len(table)
    data: dict[str, list[object]] = {}
    for c in columns:
        if c in table:
            values = table[c]
            data[c] = (
                list(values) if kinds[c] == "date" else [_convert(v, kinds[c]) for v in values]
            )
        else:
            data[c] = [None] * n
    order = sorted(range(n), key=lambda i: (data["date"][i], data[key][i]))  # type: ignore[type-var]
    if order != list(range(n)):
        data = {c: [v[i] for i in order] for c, v in data.items()}
    return Table(data, name=table.name)


def _filter_until(table: Table, day: date) -> Table:
    keep = [i for i, d in enumerate(table["date"]) if d <= day]  # type: ignore[operator]
    return Table({c: [table[c][i] for i in keep] for c in table.columns}, name=table.name)


def _csv_bytes(table: Table) -> bytes:
    return (table.to_csv() or "").encode("utf-8")


@dataclass(frozen=True)
class MarketDataset:
    """Panel + index table + metadata.

    Construction validates both tables and canonicalises them (column order, numeric types,
    absent optional columns become ``None``, rows sorted), so equal data always hashes equally.
    ``meta`` carries ``source``, ``params``, ``fetched_at`` (ISO) and ``notes``.
    """

    panel: Table
    indices: Table
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_panel(self.panel)
        validate_indices(self.indices)
        object.__setattr__(
            self, "panel", _normalize(self.panel, PANEL_COLUMNS, _PANEL_KINDS, "symbol")
        )
        object.__setattr__(
            self, "indices", _normalize(self.indices, INDEX_COLUMNS, _INDEX_KINDS, "index")
        )

    def dates(self) -> list[date]:
        """Sorted unique panel dates."""
        return sorted(set(self.panel["date"]))  # type: ignore[type-var]

    def symbols(self) -> list[str]:
        """Sorted unique symbols."""
        return sorted(set(self.panel["symbol"]))  # type: ignore[type-var]

    def until(self, day: date) -> MarketDataset:
        """The dataset restricted to rows dated on or before ``day`` (no look-ahead)."""
        return MarketDataset(
            _filter_until(self.panel, day), _filter_until(self.indices, day), dict(self.meta)
        )

    def sha256(self) -> str:
        """SHA-256 over the canonical CSV bytes of the panel and the indices."""
        digest = hashlib.sha256()
        digest.update(_csv_bytes(self.panel))
        digest.update(b"\x00")
        digest.update(_csv_bytes(self.indices))
        return digest.hexdigest()

    def save(self, directory: str | Path) -> Path:
        """Write ``panel.csv``, ``indices.csv`` and ``manifest.json``; return the directory."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        files = {"panel.csv": _csv_bytes(self.panel), "indices.csv": _csv_bytes(self.indices)}
        for name, payload in files.items():
            (target / name).write_bytes(payload)
        manifest = {
            "meta": self.meta,
            "sha256": self.sha256(),
            "files": {name: hashlib.sha256(p).hexdigest() for name, p in files.items()},
        }
        (target / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, directory: str | Path) -> MarketDataset:
        """Read a saved dataset, parse types back and verify every hash.

        Raises ``ValueError`` when a file or the dataset hash differs from the manifest.
        """
        source = Path(directory)
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"{name} does not match the manifest hash (file was modified)")
        panel = _parse_text_table(read_table(source / "panel.csv"), _PANEL_KINDS)
        indices = _parse_text_table(read_table(source / "indices.csv"), _INDEX_KINDS)
        dataset = cls(panel, indices, manifest.get("meta", {}))
        if dataset.sha256() != manifest["sha256"]:
            raise ValueError("dataset hash does not match the manifest")
        return dataset


def _parse_text_table(table: Table, kinds: dict[str, str]) -> Table:
    """Turn a text-only CSV table into typed columns."""
    data: dict[str, list[object]] = {}
    for c in table.columns:
        kind = kinds.get(c, "str")
        if kind == "date":
            data[c] = [None if v is None else date.fromisoformat(str(v)) for v in table[c]]
        else:
            data[c] = [_convert(v, kind) for v in table[c]]
    return Table(data)


# --------------------------------------------------------------------------- returns


def _series(panel: Table, adjust: bool) -> dict[str, list[tuple[date, float]]]:
    _need_columns(panel, ("date", "symbol", "close"), "panel")
    refs = panel["ref"] if "ref" in panel else (None,) * len(panel)
    rows: dict[str, list[tuple[date, float, float | None]]] = defaultdict(list)
    for day, symbol, close, ref in zip(
        panel["date"], panel["symbol"], panel["close"], refs, strict=True
    ):
        rows[symbol].append((day, close, ref))  # type: ignore[index, arg-type]
    out: dict[str, list[tuple[date, float]]] = {}
    for symbol, items in rows.items():
        items.sort(key=lambda t: t[0])
        series: list[tuple[date, float]] = []
        level = items[0][1]
        previous = items[0][1]
        if adjust:
            series.append((items[0][0], level))
        for day, close, ref in items[1:]:
            base = ref if ref is not None and ref > 0 else previous
            level *= close / base
            series.append((day, level if adjust else close / base - 1.0))
            previous = close
        out[symbol] = series
    return out


def adjusted_closes(panel: Table) -> dict[str, list[tuple[date, float]]]:
    """Corporate-action-safe price levels per symbol, oldest first.

    ``adj_t = adj_{t-1} * close_t / ref_t`` when the exchange reference price is present (it is
    already adjusted on ex-rights days), else ``close_t / close_{t-1}``; the first value is the
    first close.
    """
    return _series(panel, adjust=True)


# a thousands group never starts with 0: "0,012" is a decimal comma, not 12
_GROUPED = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?%?")


def ungrouped(text: str) -> str:
    """``text`` with its thousands separators removed (``1,234,500`` gives ``1234500``).

    A comma is read only as a thousands separator.  Any other comma, such as the decimal comma
    of ``25,5``, raises ``ValueError`` rather than being dropped (which would read 255).
    """
    text = text.strip()
    if "," not in text:
        return text
    if not _GROUPED.fullmatch(text):
        raise ValueError(
            f"{text!r}: a comma is read only as a thousands separator (1,234,500); "
            "write decimals with a point (25.5, not 25,5)"
        )
    return text.replace(",", "")


# Vietnamese grouping; a number that starts with 0 is never it
_DOT_GROUPED = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+")


def _dot_grouped(cell: object) -> bool:
    return isinstance(cell, str) and _DOT_GROUPED.fullmatch(cell.strip()) is not None


def check_shares(
    cells: Sequence[object], numbers: Sequence[float | None], name: str, *, whole: bool = True
) -> None:
    """Refuse share counts that read as Vietnamese grouping, naming the row (the header is row 1).

    ``25.000`` writes 25,000 in Vietnamese, not 25, unless another cell of the column shows that
    its point is a decimal one (``1234567.000``).  With ``whole``, a fraction is refused too.
    """
    decimals = any(isinstance(c, str) and "." in c and not _dot_grouped(c) for c in cells)
    for i, (cell, number) in enumerate(zip(cells, numbers, strict=True)):
        if number is None or not math.isfinite(number):  # refused by the dataset's own check
            continue
        if (not decimals and _dot_grouped(cell)) or (whole and number != int(number)):
            raise ValueError(
                f"{name} row {i + 2}: {cell!r} is not a whole number of shares; write "
                "thousands as 25000 or 25,000, not 25.000"
            )


def check_vnd_prices(
    cells: Sequence[object], numbers: Sequence[float | None], name: str, advice: str
) -> None:
    """Refuse a column of VND prices that are all below 1,000 and hold a fraction (``25.5``, a
    price in thousands) or Vietnamese grouping (``25.500``).  ``900.0`` is a price."""
    present = [
        (c, n) for c, n in zip(cells, numbers, strict=True) if n is not None and math.isfinite(n)
    ]
    if (
        present
        and max(n for _, n in present) < 1000
        and any(isinstance(c, str) and (n % 1 or _dot_grouped(c)) for c, n in present)
    ):
        raise ValueError(
            f"{name}: every price is below 1,000, too small for prices in VND; {advice}"
        )


def above(a: float, b: float) -> bool:
    """``a > b`` by more than the rounding noise of adjusted levels and their averages.

    A flat price chained through ``close / ref`` ratios, or averaged, differs from itself in the
    last bits; a relative margin of 1e-9 keeps such ties from deciding a comparison.  Both
    values are positive price levels.
    """
    return a > b * (1.0 + 1e-9)


def daily_returns(panel: Table) -> dict[str, list[tuple[date, float]]]:
    """Per-symbol daily returns ``close / ref - 1`` (fallback previous close); first day omitted."""
    return _series(panel, adjust=False)


# --------------------------------------------------------------------------- demo universe

_BANDS = {"HOSE": 7, "HNX": 10, "UPCOM": 15}  # percent of the reference price
_HOSE_STEPS = tuple((int(b), int(t)) for b, t in vn.HOSE_STOCK_TICKS.steps)
_FLAT_STEPS = ((0, 100),)
_STEPS = {"HOSE": _HOSE_STEPS, "HNX": _FLAT_STEPS, "UPCOM": _FLAT_STEPS}
_SECTORS = (
    "Banks",
    "Real Estate",
    "Financial Services",
    "Basic Resources",
    "Food & Beverage",
    "Technology",
    "Retail",
    "Oil & Gas",
    "Utilities",
    "Construction & Materials",
    "Chemicals",
    "Insurance",
    "Personal & Household Goods",
    "Health Care",
    "Travel & Leisure",
)
_INDEX_BASE = {"VNINDEX": 1200.0, "VN30": 1250.0, "HNXINDEX": 230.0}
_EVENT_P = 0.006  # per stock-day chance of a limit-size shock
_LOG_LIQUIDITY = {"HOSE": 13.0, "HNX": 11.5, "UPCOM": 10.5}
_FOREIGN_SHARE = {"HOSE": 0.07, "HNX": 0.02, "UPCOM": 0.004}


def _tick(steps: tuple[tuple[int, int], ...], numerator: int) -> int:
    """Tick for the price ``numerator / 100``."""
    chosen = steps[0][1]
    for bound, tick in steps:
        if numerator >= bound * 100:
            chosen = tick
    return chosen


def _limits(ref: int, venue: str) -> tuple[int, int]:
    """``(floor, ceiling)`` in whole VND: band on the tick grid plus the tiny-price adjustment.

    Integer re-implementation of ``VNPriceBand.limits`` (checked against it in the tests) so a
    whole demo universe builds in well under a second.
    """
    steps, pct = _STEPS[venue], _BANDS[venue]
    up, down = ref * (100 + pct), ref * (100 - pct)
    t_up, t_down = _tick(steps, up), _tick(steps, down)
    ceiling = up // (100 * t_up) * t_up
    floor = -(-down // (100 * t_down)) * t_down
    own = _tick(steps, ref * 100)
    if ceiling <= ref:
        ceiling = ref + own
    if floor >= ref:
        floor = ref - own if ref - own > 0 else ref
    return floor, ceiling


def _clamp(price: int, floor: int, ceiling: int) -> int:
    return max(floor, min(ceiling, price))


def _snap(steps: tuple[tuple[int, int], ...], price: float) -> int:
    tick = _tick(steps, int(price * 100))
    return max(tick, round(price / tick) * tick)


def _trading_days(start: date, count: int) -> list[date]:
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5 and not vn_is_holiday(day):
            out.append(day)
        day += timedelta(days=1)
    return out


@dataclass
class _Spec:
    symbol: str
    venue: str
    sector: str
    price: int
    shares: float
    beta: float
    vol: float
    liquidity: float
    foreign_share: float
    room_limit: float
    room: float
    ex_days: dict[int, tuple[str, float]]


def _universe(rng: random.Random, count: int, days: int) -> list[_Spec]:
    n_hnx = round(0.2 * count) if count >= 3 else 0
    n_upcom = round(0.2 * count) if count >= 3 else 0
    n_hose = count - n_hnx - n_upcom
    venues = ["HOSE"] * n_hose + ["HNX"] * n_hnx + ["UPCOM"] * n_upcom
    rng.shuffle(venues)
    names: set[str] = set()
    specs: list[_Spec] = []
    for venue in venues:
        while True:
            name = "".join(rng.choice(string.ascii_uppercase) for _ in range(3))
            if name not in names:
                names.add(name)
                break
        raw = {"HOSE": (10.3, 0.7), "HNX": (9.5, 0.6), "UPCOM": (9.2, 0.8)}[venue]
        price = _snap(_STEPS[venue], max(5000.0, math.exp(rng.gauss(*raw))))
        shares = round(math.exp(rng.gauss(19.5, 0.9)), -3)
        limit = 0.30 if rng.random() < 0.2 else 0.49
        ex: dict[int, tuple[str, float]] = {}
        for _ in range(max(1, days // 250)):
            kind = "stock" if rng.random() < 0.3 else "cash"
            amount = rng.uniform(0.05, 0.2) if kind == "stock" else rng.uniform(0.01, 0.06)
            ex[rng.randrange(1, max(2, days))] = (kind, amount)
        specs.append(
            _Spec(
                symbol=name,
                venue=venue,
                sector=rng.choice(_SECTORS),
                price=price,
                shares=shares,
                beta=rng.uniform(0.6, 1.4),
                vol=rng.uniform(0.010, 0.028),
                liquidity=math.exp(rng.gauss(_LOG_LIQUIDITY[venue], 1.0)),
                foreign_share=_FOREIGN_SHARE[venue] * math.exp(rng.gauss(0, 0.5)),
                room_limit=limit,
                room=round(shares * limit * rng.uniform(0.2, 0.95)),
                ex_days=ex,
            )
        )
    specs.sort(key=lambda s: s.symbol)
    return specs


def demo_dataset(
    *, seed: int = 7, symbols: int = 60, days: int = 800, start: date = date(2023, 1, 3)
) -> MarketDataset:
    """Synthetic, VN-like market dataset (deterministic per ``seed``); not real data.

    A mix of HOSE/HNX/UPCOM stocks (bands +-7/10/15% around the reference price, prices on the
    exchange tick grid, volumes in 100-share lots) follows a market factor plus fat-tailed
    idiosyncratic moves; a small share of days are limit-size shocks, so ceilings and floors
    occur on every venue.  The reference price is the previous close, adjusted on random
    ex-dividend days (cash dividends and stock dividends).  Foreign buy/sell values and the
    remaining foreign room follow a slow market-wide foreign-flow regime.  ``VNINDEX``
    (HOSE), ``VN30`` (the 30 largest HOSE names by initial capitalisation) and ``HNXINDEX`` are
    chained cap-weighted index levels with breadth columns.  Weekends and Vietnamese public
    holidays are skipped.
    """
    if symbols < 1 or days < 1:
        raise ValueError("symbols and days must be at least 1")
    rng = random.Random(seed)
    calendar = _trading_days(start, days)
    specs = _universe(rng, symbols, days)

    cols: dict[str, list[Any]] = {c: [] for c in PANEL_COLUMNS}
    refs = [s.price for s in specs]  # reference prices of the next day
    members: dict[str, list[int]] = {
        "VNINDEX": [i for i, s in enumerate(specs) if s.venue == "HOSE"],
        "HNXINDEX": [i for i, s in enumerate(specs) if s.venue == "HNX"],
    }
    top = sorted(members["VNINDEX"], key=lambda i: -specs[i].shares * specs[i].price)
    members["VN30"] = sorted(top[:30])
    levels = {name: _INDEX_BASE[name] for name in members if members[name]}
    index_cols: dict[str, list[Any]] = {c: [] for c in INDEX_COLUMNS}

    market_sigma, volume_state, foreign_state = 0.009, 0.0, 0.0
    for d, day in enumerate(calendar):
        market = max(-0.05, min(0.05, rng.gauss(0.0004, market_sigma)))
        market_sigma = 0.006 + 0.5 * abs(market) + 0.3 * market_sigma
        volume_state = 0.85 * volume_state + rng.gauss(0, 0.15)
        foreign_state = 0.92 * foreign_state + rng.gauss(0, 0.012)
        day_rows: list[
            tuple[float, ...]
        ] = []  # per stock: ref, open, high, low, close, value, net, flag
        for i, s in enumerate(specs):
            steps = _STEPS[s.venue]
            if d in s.ex_days:
                kind, amount = s.ex_days[d]
                adjusted = refs[i] / (1 + amount) if kind == "stock" else refs[i] * (1 - amount)
                refs[i] = _snap(steps, adjusted)
            ref = refs[i]
            floor, ceiling = _limits(ref, s.venue)
            noise = rng.gauss(0, 1)
            if rng.random() < 0.06:
                noise *= 2.2
            move = s.beta * market + s.vol * noise
            if rng.random() < _EVENT_P:
                move = rng.choice((-1, 1)) * _BANDS[s.venue] / 100 * rng.uniform(0.6, 1.4)
            elif s.venue == "UPCOM" and rng.random() < 0.12:
                move = 0.0
            close = _clamp(_snap(steps, ref * (1 + move)), floor, ceiling)
            opened = _clamp(
                _snap(steps, ref * (1 + 0.3 * move + 0.004 * rng.gauss(0, 1))), floor, ceiling
            )
            swing = s.vol / 0.015 * 0.006
            top = _snap(steps, max(opened, close) * (1 + abs(rng.gauss(0, swing))))
            high = _clamp(max(top, opened, close), floor, ceiling)
            bottom = _snap(steps, min(opened, close) * (1 - abs(rng.gauss(0, swing))))
            low = _clamp(min(bottom, opened, close), floor, ceiling)
            ratio = abs(close / ref - 1) / s.vol
            volume = s.liquidity * math.exp(volume_state + rng.gauss(0, 0.35)) * (1 + 1.5 * ratio)
            if close in (floor, ceiling):
                volume *= 1.5
            volume = max(100.0, round(volume / 100) * 100.0)
            value = round(volume * (opened + high + low + close) / 4)
            tilt = 1 + 3 * foreign_state
            buy_frac = min(0.5, s.foreign_share * math.exp(0.3 * rng.gauss(0, 1)) * max(0.0, tilt))
            sell_frac = min(
                0.5, s.foreign_share * math.exp(0.3 * rng.gauss(0, 1)) * max(0.0, 2 - tilt)
            )
            buy, sell = float(round(value * buy_frac)), float(round(value * sell_frac))
            average = max(1.0, value / volume)
            s.room = max(0.0, min(s.shares * s.room_limit, s.room - (buy - sell) / average))
            row = (day, s.symbol, s.venue, opened, high, low, close, volume, float(value), ref,
                   ceiling, floor, buy, sell, float(round(s.room)), s.sector, s.shares)  # fmt: skip
            for c, v in zip(PANEL_COLUMNS, row, strict=True):
                cols[c].append(v if c in ("symbol", "venue", "sector", "date") else float(v))
            day_rows.append(
                (ref, opened, high, low, close, float(value), buy - sell, volume, ceiling, floor)
            )
            refs[i] = close
        for name, idxs in members.items():
            if not idxs:
                continue
            ref_cap = sum(day_rows[i][0] * specs[i].shares for i in idxs)
            close_cap = sum(day_rows[i][4] * specs[i].shares for i in idxs)
            open_cap = sum(day_rows[i][1] * specs[i].shares for i in idxs)
            before = levels[name]
            close_level = before * close_cap / ref_cap
            open_level = before * open_cap / ref_cap
            levels[name] = close_level
            span = max(open_level, close_level)
            lowest = min(open_level, close_level)
            rows = [day_rows[i] for i in idxs]
            index_cols["date"].append(day)
            index_cols["index"].append(name)
            index_cols["close"].append(round(close_level, 2))
            index_cols["open"].append(round(open_level, 2))
            index_cols["high"].append(round(span * (1 + abs(rng.gauss(0, 0.002))), 2))
            index_cols["low"].append(round(lowest * (1 - abs(rng.gauss(0, 0.002))), 2))
            index_cols["volume"].append(sum(r[7] for r in rows))
            index_cols["value"].append(sum(r[5] for r in rows))
            index_cols["advances"].append(sum(1 for r in rows if r[4] > r[0]))
            index_cols["declines"].append(sum(1 for r in rows if r[4] < r[0]))
            index_cols["unchanged"].append(sum(1 for r in rows if r[4] == r[0]))
            index_cols["ceilings"].append(sum(1 for r in rows if r[4] == r[8]))
            index_cols["floors"].append(sum(1 for r in rows if r[4] == r[9]))
            index_cols["foreign_net_value"].append(sum(r[6] for r in rows))

    meta = {
        "source": "synthetic",
        "params": {"seed": seed, "symbols": symbols, "days": days, "start": start.isoformat()},
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": [
            "SYNTHETIC data from vietquant.studio.panel.demo_dataset; not real market data.",
            "Tickers are random letters; any match with a real ticker is accidental.",
        ],
    }
    return MarketDataset(Table(cols, name="panel"), Table(index_cols, name="indices"), meta)
