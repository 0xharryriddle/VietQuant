"""Data, scenes and animation components for finance and quant explainer videos.

An agent collects market data and news, writes a brief, and VietQuant returns what a video
tool needs; it does not encode a video.  Modules (stdlib-only; import the one you need):

* ``brief`` / ``analyze``: the strict brief and its analysis (facts, ranked insights, news
  moves reported as coincidences, never causes).
* ``plan`` / ``storyboard``: templates that turn an analysis into a storyboard of typed scenes.
* ``narration`` / ``checks``: spoken text for TTS, captions (SRT, WebVTT), retiming, and the
  wording, number-provenance and pacing audit.
* ``design`` / ``layout`` / ``scenes`` / ``animation``: design tokens, text fitting, layout
  audit, SVG frames per build, animated SVG and HTML components and the animation spec.
* ``render`` / ``player`` / ``schema`` / ``guide``: the export bundle, the preview player, JSON
  Schemas and the agent workflow guide.

See ``docs/video.md`` and the design contract in ``docs/video-design.md``.
"""
