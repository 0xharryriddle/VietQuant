"""Research Cards: the unit of output of every VietQuant research result.

``model`` holds the card, its hashes and validation; ``render`` writes Markdown and HTML;
``meter`` measures cost.  See ``docs/research-cards.md``.
"""

from vietquant.card.meter import Meter
from vietquant.card.model import (
    KINDS,
    SCHEMA,
    VERDICTS,
    CardError,
    Cost,
    Metric,
    ResearchCard,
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
    "Meter",
    "Metric",
    "ResearchCard",
    "format_metric",
    "load_card",
    "to_html",
    "to_markdown",
    "verify_card",
]
