"""Chat bots that operate VietQuant: run, watch and steer trading sessions, and ask research
questions, from Telegram.  See ``docs/bot.md``.

``vietquant bot telegram CONFIG`` starts one.  The core (:mod:`vietquant.bot.core`) is
transport-neutral; :mod:`vietquant.bot.telegram` is the Telegram transport, built on the
standard library.
"""

from __future__ import annotations

__all__: list[str] = []
