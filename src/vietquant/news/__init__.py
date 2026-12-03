"""News and events: a point-in-time news store, file ingest, event studies and a video bridge.

* :mod:`vietquant.news.store`: SQLite store; ``query(as_of)`` only returns what had been
  captured by then; deduplication by normalised headline and source.
* :mod:`vietquant.news.ingest`: JSONL, CSV and RSS/Atom files (DOCTYPE refused); one explicit
  ``fetch_feed`` download.
* :mod:`vietquant.news.events`: event study (abnormal returns, CAR, cross-sectional t, sign
  test) producing a Research Card of kind ``event_study``.
* :mod:`vietquant.news.brief`: build a :mod:`vietquant.video` brief from stored news and bars.

Importing this package does not import the submodules; see ``docs/news-events.md``.
"""
