"""Publication lags: days between a period's end and the day its value is normally public.

The store uses them to date points that carry no ``available_at`` (``pit="estimated"``).  A
provider may define a class attribute ``publication_lag: Mapping[str, int]`` (frequency letter
to days) that overrides these generic defaults; :func:`lag_for` resolves the two.

The defaults are deliberately conservative: later than most statistics offices publish, so an
estimated row is rarely visible earlier than the real value was.  The price is that research on
estimated rows reacts late; reports mark such rows.  Sources for the practice they summarise:

* IMF Special Data Dissemination Standard (SDDS) timeliness requirements, per data category
  (monthly consumer prices within one month, monthly industrial production within about six
  weeks, quarterly national accounts within one quarter): https://dsbb.imf.org/sdds
* Eurostat release calendar (euro area flash estimates about 30 days after a quarter, full
  quarterly accounts about 65 days, monthly indicators 30-45 days):
  https://ec.europa.eu/eurostat/news/release-calendar
* US BLS release schedule (monthly CPI and employment about 2 weeks after month end):
  https://www.bls.gov/schedule/news_release/ ; BEA GDP schedule (advance about 30 days, third
  estimate about 90 days): https://www.bea.gov/news/schedule
* US DOL weekly claims (week ending Saturday, published the following Thursday):
  https://www.dol.gov/ui/data.pdf
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vietquant.macro.model import FREQUENCIES, MacroError

__all__ = ["DEFAULT_LAG", "default_lag", "lag_for", "validate_lag"]

#: frequency -> days after period end.
DEFAULT_LAG: Mapping[str, int] = {
    # [unverified] conservative: end-of-day market data is public the next day.
    "D": 1,
    # DOL claims: 5 days (see module docstring); 7 is conservative.
    "W": 7,
    # SDDS: CPI 1 month, industrial production about 6 weeks (42 days); BLS about 14 days.
    # 45 covers the slow end of the SDDS range.
    "M": 45,
    # SDDS: quarterly GDP within one quarter (about 92 days); Eurostat full accounts 65 days;
    # BEA third estimate about 90 days.  [unverified] conservative at 100.
    "Q": 100,
    # [unverified] conservative: half-yearly balance-of-payments style data, 4 months.
    "S": 120,
    # [unverified] conservative: annual national accounts are mostly out within 3-6 months,
    # international annual compilations (World Bank, UN) up to a year.
    "A": 365,
}


def _frequency(frequency: str) -> str:
    if frequency not in FREQUENCIES:
        raise MacroError(f"frequency must be one of {FREQUENCIES}, not {frequency!r}")
    return frequency


def validate_lag(lag: Mapping[str, int]) -> dict[str, int]:
    """A checked copy of a ``frequency -> days`` mapping (unknown letters, non-integers and
    negative days raise ``MacroError``)."""
    if not isinstance(lag, Mapping):
        raise MacroError("lag must be a mapping of frequency letter to days")
    out: dict[str, int] = {}
    for frequency, days in lag.items():
        _frequency(frequency)
        if isinstance(days, bool) or not isinstance(days, int) or days < 0:
            raise MacroError(f"lag for {frequency!r} must be a non-negative integer, got {days!r}")
        out[frequency] = days
    return out


def default_lag(frequency: str) -> int:
    """Conservative generic lag in days for ``frequency`` (``"A"``, ``"S"``, ``"Q"``, ...)."""
    return DEFAULT_LAG[_frequency(frequency)]


def lag_for(provider: Any, frequency: str) -> int:
    """Lag in days: the provider's ``publication_lag[frequency]`` when it has one (``provider``
    is a class, an instance or ``None``), else :func:`default_lag`."""
    _frequency(frequency)
    table = getattr(provider, "publication_lag", None) if provider is not None else None
    if table is not None:
        checked = validate_lag(table)
        if frequency in checked:
            return checked[frequency]
    return default_lag(frequency)
