"""Pre-registered, tamper-evident signal feed and its realized track record.

``log`` is the append-only hash-chained JSONL log (with optional ``ssh-keygen`` signature of its
head); ``track`` computes the track record from a price CSV and writes a Research Card of kind
``feed``.  Signals are statistical exposures, never advice.  See ``docs/signal-feed.md``.
"""

from vietquant.feed.log import (
    FeedError,
    Verification,
    close_signal,
    feed_state,
    init_feed,
    publish_signal,
    read_entries,
    sign_head,
    verify_feed,
    verify_signature,
)
from vietquant.feed.track import TrackRecord, compute_track, load_prices, track_card

__all__ = [
    "FeedError",
    "TrackRecord",
    "Verification",
    "close_signal",
    "compute_track",
    "feed_state",
    "init_feed",
    "load_prices",
    "publish_signal",
    "read_entries",
    "sign_head",
    "track_card",
    "verify_feed",
    "verify_signature",
]
