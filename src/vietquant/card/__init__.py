"""Research Cards: the unit of output of every VietQuant research result.

``model`` holds the card, its hashes and validation; ``render`` writes Markdown and HTML;
``meter`` measures cost; ``command`` parses the replay command and ``claims`` checks the claim's
structured phrasings, both without running anything; ``badge`` turns the checks into badges and
a report.  See ``docs/research-cards.md`` and ``docs/badges.md``.
"""

from vietquant.card.meter import Meter
from vietquant.card.model import (
    KINDS,
    SCHEMA,
    VERDICTS,
    CardError,
    Cost,
    DisplayCheck,
    Metric,
    ResearchCard,
    check_display,
    load_card,
    verify_card,
)
from vietquant.card.render import format_metric, to_html, to_markdown

__all__ = [
    "KINDS",
    "SCHEMA",
    "VERDICTS",
    "CardError",
    "Cost",
    "DisplayCheck",
    "Meter",
    "Metric",
    "ResearchCard",
    "check_display",
    "format_metric",
    "load_card",
    "to_html",
    "to_markdown",
    "verify_card",
]
