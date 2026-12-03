"""Products made from a Research Card: thread, article, video brief, paper-trading config, pitch.

Every product is built from one :class:`~vietquant.card.ResearchCard`, is deterministic (equal
card and options give equal bytes), takes every number from the card (Studio number provenance)
and passes the compliance lint.  See ``docs/products.md``.
"""

from vietquant.products.adapters import (
    PRODUCTS,
    ProductError,
    article_from_card,
    fact_sheet_from_card,
    make_product,
    runtime_config_from_card,
    thread_from_card,
    video_brief_from_card,
)
from vietquant.products.pitch import pitch_html, pitch_markdown

__all__ = [
    "PRODUCTS",
    "ProductError",
    "article_from_card",
    "fact_sheet_from_card",
    "make_product",
    "pitch_html",
    "pitch_markdown",
    "runtime_config_from_card",
    "thread_from_card",
    "video_brief_from_card",
]
