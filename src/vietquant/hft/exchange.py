"""Exchange fill models, following hftbacktest's ``NoPartialFillExchange`` and
``PartialFillExchange`` (``hftbacktest/src/backtest/proc/*partialfillexchange.rs``).

Common rules.  A resting order fills as a *maker* at its own price when (a) a trade prints strictly
through its price, (b) a trade at its price exhausts the queue ahead of it (the queue model
decides),
or (c) the opposite best price moves through it (a bid that rises to or above a resting ask, an
ask that falls to or below a resting bid; only a *better* best triggers this, an unchanged crossed
book does not).  Depth changes by themselves never fill an order.  A marketable order is a *taker*.

* :class:`NoPartialFill`: every fill takes the whole remaining size.  A marketable order fills in
  full at the best opposite price whatever the displayed size (acknowledged by hftbacktest as
  unrealistic for large orders).
* :class:`PartialFill`: at a trade at the order's price the fill is the executable size the queue
  model reports (``round(-front)`` lots) capped by the order's remaining size; through-trades and
  crossings still fill the whole remainder.  A marketable order walks the displayed levels: IOC up
to
  its limit then expires, FOK only if the levels up to its limit hold its whole size, a marketable
  GTC sweeps the strictly better levels and trades the rest at its limit price (it never rests
  in the opposite book), a market order sweeps up to 100 ticks from the touch.
* ``PartialFill(liquidity_cap=True)`` is a VietQuant extension (not in hftbacktest): a trade's
  size is a budget shared by the orders it reaches (best price first, then time) and a crossing
  fills at most the crossed displayed size, so no more than the liquidity that exists is executed.

Neither models market impact: the replayed book is never changed by our orders (docs/hft.md).
"""

from __future__ import annotations


class NoPartialFill:
    partial = False
    liquidity_cap = False
    name = "no_partial"


class PartialFill:
    partial = True
    name = "partial"

    def __init__(self, liquidity_cap: bool = False) -> None:
        self.liquidity_cap = liquidity_cap


def make_exchange(spec: str | NoPartialFill | PartialFill | None) -> NoPartialFill | PartialFill:
    if spec is None:
        return NoPartialFill()
    if isinstance(spec, NoPartialFill | PartialFill):
        return spec
    key = str(spec).lower()
    if key in ("no_partial", "nopartial", "no_partial_fill"):
        return NoPartialFill()
    if key in ("partial", "partial_fill"):
        return PartialFill()
    if key in ("partial_capped", "partial_liquidity_cap"):
        return PartialFill(liquidity_cap=True)
    raise ValueError(
        f"unknown exchange model {spec!r}; use 'no_partial', 'partial' or 'partial_capped'"
    )
