"""Global multi-asset instrument catalogue for a fund: CME futures, G10 FX, crypto perps, US ETFs.

Everything here is *static reference data* wired into the existing market profiles; no prices.

* **CME Group futures** (:data:`FUTURES`): 24 product roots across equity index, interest rate,
  energy, metals, agriculture, FX and crypto.  Each :class:`FutureSpec` carries multiplier (dollars
  per one price point), minimum tick, tick value (= multiplier x tick), currency, exchange
  (CME / CBOT / NYMEX / COMEX), sector, ``source_url`` and a ``verified`` flag.  ``verified`` is
  ``"search-snippet"`` when a CME page snippet returned by a web search (2026-11-30) showed the
  contract unit (and for ES/6E/CL also the tick); else ``False``: the figure is the standard
  published one but no CME snippet displayed it (confirm at ``source_url`` before trading).
  CME pages answer HTTP 403 to scripted clients, so nothing here is scraped.
* **Quoting units**: grain futures quote cents per bushel, so one price point (1 cent) is worth
  ``$50`` (5,000 bu) and the tick is 0.25 cent = ``$12.50``.  Treasury futures quote points and
  fractions of 1/32 of ``$1,000`` face; ZN ticks 1/64 (``$15.625``), ZB 1/32 (``$31.25``), ZF 1/128
  (``$7.8125``), ZT 1/256 of 2,000 face (``$7.8125``).  FX futures quote USD per unit of foreign
  currency (6J: USD per JPY, hence the tiny tick).
* **Margin** (``margin`` fraction of notional) is a *placeholder by sector* (equity 6%, rates 2%,
  energy 8%, metals 7%, agriculture 5%, FX 3%, crypto 40%); CME sets dollar SPAN margins per
  contract and changes them, so pass the current figure to :func:`register_cme_markets`.
* **Market profiles**: :func:`register_cme_markets` registers ``futures.cme.<root>`` through
  :func:`vietquant.markets.futures.contract` (the sector is its ``group``, which picks the CME
  week and holiday rules) and :func:`vietquant.markets.register_market`.
* **FX**: USD-quoted G10 majors (EUR/USD, GBP/USD, AUD/USD, NZD/USD) through
  :func:`vietquant.markets.fx.pair`.  Pairs quoted in JPY/CAD/CHF/NOK/SEK are excluded because
  the engine has a single account currency (an instrument's currency must equal its rules'
  currency); exposure to those currencies enters through CME futures (6J, 6C) quoted in USD.
* **Crypto perps**: linear USDT-margined perpetuals through
  :func:`vietquant.markets.crypto.perpetual_for`; tick/lot are placeholders of the Binance
  USD-M symbol filters (``verified=False``), funding lives in data, not in the rules.
* **US equities / ETFs**: proxies on ``us.equity`` (tick $0.01, T+1).
* **Vietnam** stays one option: :func:`vietnam_member` maps VN30F and HOSE cash onto the existing
  ``vn.vn30f`` / ``vn.hose`` profiles (currency VND; mix them with USD books only in a separate
  VND account, because there is one account currency).

Sources: CME Group contract specifications at the per-product ``source_url`` values; CME rulebook
chapters; Binance USD-M futures exchange info (tick/lot placeholders); SEC Rule 612 (US ticks).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from vietquant import markets
from vietquant.core.domain import AssetClass, Instrument
from vietquant.markets import crypto as crypto_markets
from vietquant.markets import futures as futures_markets
from vietquant.markets import fx as fx_markets
from vietquant.markets.base import MarketRules

D = Decimal
Verified = Literal["search-snippet", False]

#: Placeholder initial-margin fraction of notional by sector (see module docstring).
SECTOR_MARGIN: dict[str, Decimal] = {
    "equity_index": D("0.06"),
    "rates": D("0.02"),
    "energy": D("0.08"),
    "metals": D("0.07"),
    "agriculture": D("0.05"),
    "fx": D("0.03"),
    "crypto": D("0.40"),
}
SECTORS = tuple(SECTOR_MARGIN)

_CME = "https://www.cmegroup.com/markets"


@dataclass(frozen=True, slots=True)
class FutureSpec:
    """One CME Group futures product.  ``multiplier`` = dollars per price point; ``tick`` in price
    points; ``tick_value`` = ``multiplier * tick`` in ``currency``."""

    root: str
    name: str
    exchange: str
    sector: str
    multiplier: Decimal
    tick: Decimal
    source_url: str
    verified: Verified = False
    currency: str = "USD"
    months: tuple[int, ...] = (3, 6, 9, 12)

    def __post_init__(self) -> None:
        if not self.root or not self.root.isalnum() or self.root != self.root.upper():
            raise ValueError("root must be an upper-case alphanumeric product code")
        if self.sector not in SECTOR_MARGIN:
            raise ValueError(f"sector must be one of {SECTORS}")
        if not self.multiplier > 0 or not self.tick > 0:
            raise ValueError("multiplier and tick must be positive")
        if not self.source_url.startswith("https://"):
            raise ValueError("source_url must be an https URL")
        if self.verified not in ("search-snippet", False):
            raise ValueError("verified must be 'search-snippet' or False")

    @property
    def tick_value(self) -> Decimal:
        return self.multiplier * self.tick


def _f(
    root: str,
    name: str,
    exchange: str,
    sector: str,
    mult: str,
    tick: str,
    path: str,
    verified: Verified = False,
    months: tuple[int, ...] = (3, 6, 9, 12),
) -> FutureSpec:
    return FutureSpec(
        root, name, exchange, sector, D(mult), D(tick), f"{_CME}/{path}", verified, "USD", months
    )


_ALL = tuple(range(1, 13))
FUTURES: dict[str, FutureSpec] = {
    s.root: s
    for s in (
        _f("ES", "E-mini S&P 500", "CME", "equity_index", "50", "0.25",
           "equities/sp/e-mini-sandp500.contractSpecs.html", "search-snippet"),
        _f("NQ", "E-mini Nasdaq-100", "CME", "equity_index", "20", "0.25",
           "equities/nasdaq/e-mini-nasdaq-100.contractSpecs.html", "search-snippet"),
        _f("RTY", "E-mini Russell 2000", "CME", "equity_index", "50", "0.10",
           "equities/russell/e-mini-russell-2000.contractSpecs.html", "search-snippet"),
        _f("YM", "E-mini Dow ($5)", "CBOT", "equity_index", "5", "1",
           "equities/dow-jones/e-mini-dow.contractSpecs.html"),
        _f("ZN", "10-Year T-Note", "CBOT", "rates", "1000", "0.015625",
           "interest-rates/us-treasury/10-year-us-treasury-note.contractSpecs.html",
           "search-snippet"),
        _f("ZB", "U.S. Treasury Bond", "CBOT", "rates", "1000", "0.03125",
           "interest-rates/us-treasury/us-treasury-bond.contractSpecs.html"),
        _f("ZF", "5-Year T-Note", "CBOT", "rates", "1000", "0.0078125",
           "interest-rates/us-treasury/5-year-us-treasury-note.contractSpecs.html"),
        _f("ZT", "2-Year T-Note", "CBOT", "rates", "2000", "0.00390625",
           "interest-rates/us-treasury/2-year-us-treasury-note.contractSpecs.html"),
        _f("CL", "WTI Crude Oil", "NYMEX", "energy", "1000", "0.01",
           "energy/crude-oil/light-sweet-crude.contractSpecs.html", "search-snippet", _ALL),
        _f("NG", "Henry Hub Natural Gas", "NYMEX", "energy", "10000", "0.001",
           "energy/natural-gas/natural-gas.contractSpecs.html", False, _ALL),
        _f("GC", "Gold", "COMEX", "metals", "100", "0.10",
           "metals/precious/gold/specs", False, (2, 4, 6, 8, 12)),
        _f("SI", "Silver", "COMEX", "metals", "5000", "0.005",
           "metals/precious/silver.contractSpecs.html", "search-snippet", (3, 5, 7, 9, 12)),
        _f("HG", "Copper", "COMEX", "metals", "25000", "0.0005",
           "metals/base/copper/specs", "search-snippet", (3, 5, 7, 9, 12)),
        _f("ZC", "Corn (cents/bu)", "CBOT", "agriculture", "50", "0.25",
           "agriculture/grains/corn.contractSpecs.html", "search-snippet", (3, 5, 7, 9, 12)),
        _f("ZS", "Soybeans (cents/bu)", "CBOT", "agriculture", "50", "0.25",
           "agriculture/oilseeds/soybean.contractSpecs.html", False, (1, 3, 5, 7, 8, 9, 11)),
        _f("ZW", "Chicago SRW Wheat (cents/bu)", "CBOT", "agriculture", "50", "0.25",
           "agriculture/grains/wheat.contractSpecs.html", "search-snippet", (3, 5, 7, 9, 12)),
        _f("6E", "Euro FX", "CME", "fx", "125000", "0.00005",
           "fx/g10/euro-fx.contractSpecs.html", "search-snippet"),
        _f("6J", "Japanese Yen", "CME", "fx", "12500000", "0.0000005",
           "fx/g10/japanese-yen/specs"),
        _f("6B", "British Pound", "CME", "fx", "62500", "0.0001",
           "fx/g10/british-pound/specs"),
        _f("6A", "Australian Dollar", "CME", "fx", "100000", "0.00005",
           "fx/g10/australian-dollar/specs"),
        _f("6C", "Canadian Dollar", "CME", "fx", "100000", "0.00005",
           "fx/g10/canadian-dollar/specs"),
        _f("BTC", "Bitcoin (5 BTC)", "CME", "crypto", "5", "5",
           "cryptocurrencies/bitcoin/bitcoin.contractSpecs.html", False, _ALL),
        _f("MBT", "Micro Bitcoin (0.1 BTC)", "CME", "crypto", "0.1", "5",
           "cryptocurrencies/bitcoin/micro-bitcoin/specs", False, _ALL),
        _f("ETH", "Ether (50 ETH)", "CME", "crypto", "50", "0.5",
           "cryptocurrencies/ether/ether/specs", "search-snippet", _ALL),
    )
}  # fmt: skip

#: Quote-currency foreign leg of each FX future / USD-quoted spot pair.
FX_FOREIGN: dict[str, str] = {
    "6E": "EUR",
    "6J": "JPY",
    "6B": "GBP",
    "6A": "AUD",
    "6C": "CAD",
    "EURUSD": "EUR",
    "GBPUSD": "GBP",
    "AUDUSD": "AUD",
    "NZDUSD": "NZD",
}

#: USD-quoted G10 majors tradable in a USD account.
FX_MAJORS: tuple[str, ...] = ("EURUSD", "GBPUSD", "AUDUSD", "NZDUSD")


@dataclass(frozen=True, slots=True)
class PerpSpec:
    """Linear USDT-margined perpetual; tick/lot are placeholders of exchange symbol filters."""

    symbol: str
    tick: Decimal
    lot: Decimal
    source_url: str = "https://www.binance.com/en/futures/trading-rules/perpetual"
    verified: Verified = False


PERPS: dict[str, PerpSpec] = {
    p.symbol: p
    for p in (
        PerpSpec("BTCUSDT", D("0.1"), D("0.001")),
        PerpSpec("ETHUSDT", D("0.01"), D("0.001")),
        PerpSpec("SOLUSDT", D("0.001"), D("1")),
    )
}

#: US equity / ETF proxies on ``us.equity`` (sector label for risk grouping only).
US_ETFS: dict[str, str] = {
    "SPY": "equity_index",
    "QQQ": "equity_index",
    "IWM": "equity_index",
    "EFA": "equity_index",
    "EEM": "equity_index",
    "VNM": "equity_index",
    "TLT": "rates",
    "IEF": "rates",
    "GLD": "metals",
    "DBC": "energy",
}


@dataclass(frozen=True, slots=True)
class Member:
    """One tradable catalogue entry: the engine ``Instrument`` and its market rules."""

    symbol: str
    kind: Literal["future", "fx", "crypto_perp", "etf", "vn_future", "vn_equity"]
    sector: str
    instrument: Instrument
    market: MarketRules
    source_url: str = ""
    verified: Verified = False


def future_spec(root: str) -> FutureSpec:
    try:
        return FUTURES[root.upper()]
    except KeyError:
        raise ValueError(f"unknown futures root {root!r}; choose from {sorted(FUTURES)}") from None


def cme_rules(root: str, *, margin: Decimal | str | None = None) -> MarketRules:
    """Rules ``futures.cme.<root>`` (not registered): spec multiplier/tick, sector margin, the
    sector's CME calendar."""
    spec = future_spec(root)
    chosen = SECTOR_MARGIN[spec.sector] if margin is None else Decimal(margin)
    return futures_markets.contract(
        spec.root, spec.multiplier, spec.tick, chosen, group=spec.sector
    )


def register_cme_markets(
    roots: Iterable[str] | None = None, *, margins: Mapping[str, Decimal | str] | None = None
) -> dict[str, MarketRules]:
    """Register ``futures.cme.<root>`` for ``roots`` (default all) and return them by root.

    Idempotent: an id already registered (same process) is returned as is, so a user-registered
    profile with a current SPAN margin wins.  ``margins`` overrides the sector placeholder."""
    out: dict[str, MarketRules] = {}
    margins = margins or {}
    for root in roots if roots is not None else FUTURES:
        market_id = f"futures.cme.{future_spec(root).root.lower()}"
        if market_id in markets.list_markets():
            out[root] = markets.get_market(market_id)
            continue
        rules = cme_rules(root, margin=margins.get(root))
        markets.register_market(rules)
        out[root] = rules
    return out


def future_member(root: str, *, margin: Decimal | str | None = None) -> Member:
    spec = future_spec(root)
    instrument = Instrument(
        spec.root,
        AssetClass.FUTURE,
        spec.currency,
        spec.tick,
        D(1),
        spec.multiplier,
        spec.exchange,
    )
    return Member(
        spec.root,
        "future",
        spec.sector,
        instrument,
        cme_rules(root, margin=margin),
        spec.source_url,
        spec.verified,
    )


def fx_member(symbol: str) -> Member:
    """USD-quoted spot pair, e.g. ``"EURUSD"``; lot 1 base unit, multiplier 1."""
    sym = symbol.upper().replace("/", "")
    if sym not in FX_MAJORS:
        raise ValueError(f"fx pair {symbol!r} must be one of {FX_MAJORS} (USD-quoted majors)")
    rules = fx_markets.pair(f"{sym[:3]}/{sym[3:]}")
    instrument = Instrument(sym, AssetClass.FX, "USD", rules.ticks.steps[0][1], D(1), D(1), "FX")
    return Member(sym, "fx", "fx", instrument, rules)


def perp_member(symbol: str, *, margin: Decimal | str = "0.1") -> Member:
    """Linear perpetual, e.g. ``"BTCUSDT"``; USD-denominated, multiplier 1."""
    try:
        spec = PERPS[symbol.upper()]
    except KeyError:
        raise ValueError(f"unknown perp {symbol!r}; choose from {sorted(PERPS)}") from None
    rules = crypto_markets.perpetual_for(spec.tick, spec.lot, symbol=spec.symbol, margin=margin)
    instrument = Instrument(
        spec.symbol, AssetClass.PERPETUAL, "USD", spec.tick, spec.lot, D(1), "PERP"
    )
    return Member(spec.symbol, "crypto_perp", "crypto", instrument, rules, spec.source_url)


def etf_member(symbol: str) -> Member:
    """US-listed ETF on ``us.equity`` (tick 0.01, lot 1)."""
    sym = symbol.upper()
    if sym not in US_ETFS:
        raise ValueError(f"unknown ETF {symbol!r}; choose from {sorted(US_ETFS)}")
    instrument = Instrument(sym, AssetClass.ETF, "USD", D("0.01"), D(1), D(1), "NYSE")
    return Member(sym, "etf", US_ETFS[sym], instrument, markets.get_market("us.equity"))


def vietnam_member(kind: Literal["vn30f", "hose"], symbol: str) -> Member:
    """The Vietnam option: a VN30F contract (``vn.vn30f``: multiplier 100,000 VND) or a HOSE cash
    equity (``vn.hose``: lot 100, tick 10 VND below 10,000).  Currency is VND."""
    if kind == "vn30f":
        rules = markets.get_market("vn.vn30f")
        instrument = Instrument(
            symbol, AssetClass.FUTURE, "VND", D("0.1"), D(1), rules.multiplier, "HNX"
        )
        return Member(symbol, "vn_future", "equity_index", instrument, rules)
    if kind == "hose":
        rules = markets.get_market("vn.hose")
        instrument = Instrument(
            symbol, AssetClass.EQUITY, "VND", D(10), rules.lot_size, D(1), "HOSE"
        )
        return Member(symbol, "vn_equity", "equity_index", instrument, rules)
    raise ValueError("kind must be 'vn30f' or 'hose'")


def member(symbol: str) -> Member:
    """Resolve a catalogue symbol: futures root, FX major, perp symbol or US ETF."""
    key = symbol.upper()
    if key in FUTURES:
        return future_member(key)
    if key in FX_MAJORS:
        return fx_member(key)
    if key in PERPS:
        return perp_member(key)
    if key in US_ETFS:
        return etf_member(key)
    raise ValueError(f"unknown catalogue symbol {symbol!r}")


def build_universe(
    symbols: Iterable[str],
) -> tuple[dict[str, Instrument], dict[str, MarketRules], dict[str, Member]]:
    """``(instruments, markets, members)`` keyed by symbol, ready for ``run_backtest`` (pass
    ``BacktestConfig(markets=markets)``).  Rules are *not* registered; call
    :func:`register_cme_markets` for the named ``futures.cme.<root>`` profiles."""
    names = list(symbols)
    if not names or len(set(names)) != len(names):
        raise ValueError("symbols must be nonempty and unique")
    members = {s: member(s) for s in names}
    return (
        {s: m.instrument for s, m in members.items()},
        {s: m.market for s, m in members.items()},
        members,
    )
